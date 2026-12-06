//! The embedder runtime: ONNX Runtime plus the model's own tokenizer.
//!
//! The model loads on first use, not when the engine opens, and unloads after an idle timeout
//! (ADR-0008), so an idle engine holds no model memory. Tokenisation and pooling follow the
//! harness's fastembed exactly (truncation from `tokenizer_config.json`, padding to the longest
//! text of a batch, CLS or attention-masked mean pooling, L2 normalisation), so the vectors
//! match the ones the reference recipe was measured with.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use std::time::{Duration, Instant};

use ort::session::Session;
use ort::value::Tensor;
use tokenizers::{
    AddedToken, PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer, TruncationDirection,
    TruncationParams,
};

use super::fetch::{ensure, model_err};
use super::{ModelSpec, Pooling};
use crate::error::Result;

/// Texts per inference call (as the harness).
const BATCH: usize = 32;

/// What a text is, for models that embed queries and passages differently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    /// A search query.
    Query,
    /// Stored evidence.
    Passage,
}

/// How an [`Embedder`] runs.
#[derive(Debug, Clone)]
pub struct EmbedderOptions {
    /// Directory models are installed in ([`super::models_dir`]).
    pub models_dir: PathBuf,
    /// Fetch missing model files from the pinned revision.
    pub allow_download: bool,
    /// ONNX Runtime intra-op threads; 0 lets the runtime choose.
    pub threads: usize,
    /// Unload after this long unused; `None` keeps the model loaded.
    pub idle_unload: Option<Duration>,
}

/// A lazily loaded embedding model. Cheap to clone; clones share the loaded model.
#[derive(Debug, Clone)]
pub struct Embedder {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    spec: &'static ModelSpec,
    opts: EmbedderOptions,
    state: Mutex<State>,
}

#[derive(Debug)]
struct State {
    loaded: Option<Loaded>,
    last_used: Instant,
    loads: u64,
}

struct Loaded {
    session: Session,
    tokenizer: Tokenizer,
    mask: bool,
    type_ids: bool,
}

impl std::fmt::Debug for Loaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Loaded").finish_non_exhaustive()
    }
}

impl Embedder {
    /// An embedder for `spec`. Nothing is loaded or fetched until the first embedding. When
    /// `opts.idle_unload` is set, a background thread unloads the model after that long unused;
    /// the thread ends when the last clone of the embedder is dropped.
    pub fn new(spec: &'static ModelSpec, opts: EmbedderOptions) -> Self {
        let idle = opts.idle_unload;
        let inner = Arc::new(Inner {
            spec,
            opts,
            state: Mutex::new(State {
                loaded: None,
                last_used: Instant::now(),
                loads: 0,
            }),
        });
        if let Some(idle) = idle.filter(|d| !d.is_zero()) {
            spawn_reaper(Arc::downgrade(&inner), idle);
        }
        Self { inner }
    }

    /// The model this embedder runs.
    pub fn spec(&self) -> &'static ModelSpec {
        self.inner.spec
    }

    /// Output dimension.
    pub fn dim(&self) -> usize {
        self.inner.spec.dim
    }

    /// Whether the model is in memory now.
    pub fn is_loaded(&self) -> bool {
        self.state().loaded.is_some()
    }

    /// How many times the model has been loaded (reloads after idle unloads included).
    pub fn loads(&self) -> u64 {
        self.state().loads
    }

    /// Loads the model now (installing it if needed) instead of on first use.
    pub fn load(&self) -> Result<()> {
        let mut st = self.state();
        self.loaded(&mut st)?;
        Ok(())
    }

    /// Drops the model from memory; the next embedding loads it again.
    pub fn unload(&self) {
        let mut st = self.state();
        if st.loaded.take().is_some() {
            tracing::info!(model = self.inner.spec.name, "model unloaded");
        }
    }

    /// Unloads the model if it has not been used since `now - idle_unload`. Returns whether it
    /// unloaded.
    pub fn unload_if_idle(&self, now: Instant) -> bool {
        let Some(idle) = self.inner.opts.idle_unload else {
            return false;
        };
        let mut st = self.state();
        if st.loaded.is_some() && now.saturating_duration_since(st.last_used) >= idle {
            st.loaded = None;
            tracing::info!(
                model = self.inner.spec.name,
                "model unloaded after idle timeout"
            );
            return true;
        }
        false
    }

    /// Embeds one query: a unit vector of [`Embedder::dim`] floats.
    pub fn query(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.embed(&[text], Input::Query)?.pop().expect("one input"))
    }

    /// Embeds passages, in order: one unit vector each.
    pub fn passages(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.embed(texts, Input::Passage)
    }

    /// Embeds `texts` as `input`, in order: one unit vector each.
    pub fn embed(&self, texts: &[&str], input: Input) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let spec = self.inner.spec;
        let prefix = match input {
            Input::Query => spec.query_prefix,
            Input::Passage => spec.passage_prefix,
        };
        let texts: Vec<String> = texts.iter().map(|t| format!("{prefix}{t}")).collect();
        // Similar lengths batch together, so less padding is computed; results go back in order.
        let mut order: Vec<usize> = (0..texts.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(texts[i].len()));
        let mut out = vec![Vec::new(); texts.len()];
        let mut st = self.state();
        let model = self.loaded(&mut st)?;
        for batch in order.chunks(BATCH) {
            let inputs: Vec<&str> = batch.iter().map(|&i| texts[i].as_str()).collect();
            for (&i, v) in batch.iter().zip(run(spec, model, &inputs)?) {
                out[i] = v;
            }
        }
        st.last_used = Instant::now();
        Ok(out)
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn loaded<'a>(&self, st: &'a mut State) -> Result<&'a mut Loaded> {
        if st.loaded.is_none() {
            let t = Instant::now();
            let spec = self.inner.spec;
            let dir = ensure(
                spec,
                &self.inner.opts.models_dir,
                self.inner.opts.allow_download,
            )?;
            st.loaded = Some(load(spec, &dir, self.inner.opts.threads)?);
            st.loads += 1;
            tracing::info!(
                model = spec.name,
                ms = t.elapsed().as_millis() as u64,
                "model loaded"
            );
        }
        st.last_used = Instant::now();
        Ok(st.loaded.as_mut().expect("just loaded"))
    }
}

fn spawn_reaper(inner: Weak<Inner>, idle: Duration) {
    let tick = (idle / 4).clamp(Duration::from_millis(50), Duration::from_secs(5));
    let spawned = std::thread::Builder::new()
        .name("rr-model-reaper".into())
        .spawn(move || {
            loop {
                std::thread::sleep(tick);
                let Some(inner) = inner.upgrade() else { break };
                Embedder { inner }.unload_if_idle(Instant::now());
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "no idle-unload thread; models stay loaded");
    }
}

/// The process's ONNX Runtime environment. ONNX Runtime allows one per process, ever, so it is
/// built on first use and shared by every model; unloading a model drops only its session.
/// Telemetry is off: nothing about the user's use leaves the machine.
fn environment() -> std::result::Result<&'static ort::environment::Environment, String> {
    static ENV: OnceLock<std::result::Result<ort::environment::Environment, String>> =
        OnceLock::new();
    ENV.get_or_init(|| {
        ort::init()
            .with_name("recallrealm")
            .with_telemetry(false)
            .build()
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn load(spec: &ModelSpec, dir: &Path, threads: usize) -> Result<Loaded> {
    let ort_err = |e: &dyn std::fmt::Display| model_err(spec, format!("onnx runtime: {e}"));
    let env = environment().map_err(|e| ort_err(&e))?;
    let mut builder = Session::builder(env).map_err(|e| ort_err(&e))?;
    if threads > 0 {
        builder = builder
            .with_intra_threads(threads)
            .map_err(|e| ort_err(&e))?;
    }
    let session = builder
        .commit_from_file(dir.join(spec.onnx))
        .map_err(|e| ort_err(&e))?;
    let names: Vec<&str> = session.inputs().iter().map(|i| i.name()).collect();
    let mask = names.contains(&"attention_mask");
    let type_ids = names.contains(&"token_type_ids");
    Ok(Loaded {
        tokenizer: tokenizer(spec, dir)?,
        session,
        mask,
        type_ids,
    })
}

fn read_json(spec: &ModelSpec, path: &Path) -> Result<serde_json::Value> {
    let bytes = std::fs::read(path)?;
    serde_json::from_slice(&bytes).map_err(|e| model_err(spec, format!("{}: {e}", path.display())))
}

/// The model's tokenizer, configured as fastembed configures it.
fn tokenizer(spec: &ModelSpec, dir: &Path) -> Result<Tokenizer> {
    let tok_err = |e: tokenizers::Error| model_err(spec, format!("tokenizer: {e}"));
    let mut tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(tok_err)?;
    let cfg = read_json(spec, &dir.join("tokenizer_config.json"))?;
    let config = read_json(spec, &dir.join("config.json")).unwrap_or_default();
    let special = read_json(spec, &dir.join("special_tokens_map.json")).unwrap_or_default();

    let valid = |v: &serde_json::Value| v.as_u64().filter(|&n| n > 0 && n <= i64::MAX as u64);
    let max_len = [valid(&cfg["model_max_length"]), valid(&cfg["max_length"])]
        .into_iter()
        .flatten()
        .min()
        .ok_or_else(|| model_err(spec, "tokenizer_config.json sets no maximum length"))?;
    let truncation_left = match cfg["truncation_side"].as_str() {
        Some(side) => side == "left",
        None => tok
            .get_truncation()
            .is_some_and(|t| t.direction == TruncationDirection::Left),
    };
    tok.with_truncation(Some(TruncationParams {
        max_length: max_len as usize,
        direction: if truncation_left {
            TruncationDirection::Left
        } else {
            TruncationDirection::Right
        },
        ..Default::default()
    }))
    .map_err(tok_err)?;

    let mut added = Vec::new();
    if let Some(map) = special.as_object() {
        for v in map.values() {
            let items = v.as_array().cloned().unwrap_or_else(|| vec![v.clone()]);
            for item in items {
                let content = item.as_str().or_else(|| item["content"].as_str());
                if let Some(c) = content {
                    added.push(AddedToken::from(c.to_owned(), true));
                }
            }
        }
    }
    tok.add_special_tokens(&added);

    let current = tok.get_padding().cloned();
    let pad_token = current
        .as_ref()
        .map(|p| p.pad_token.clone())
        .or_else(|| cfg["pad_token"].as_str().map(str::to_owned))
        .ok_or_else(|| model_err(spec, "no pad token"))?;
    let pad_id = match &current {
        Some(p) => p.pad_id,
        None => match config["pad_token_id"].as_u64() {
            Some(id) => id as u32,
            None => tok
                .token_to_id(&pad_token)
                .ok_or_else(|| model_err(spec, format!("no id for pad token {pad_token:?}")))?,
        },
    };
    let pad_left = match cfg["padding_side"].as_str() {
        Some(side) => side == "left",
        None => current
            .as_ref()
            .is_some_and(|p| matches!(p.direction, PaddingDirection::Left)),
    };
    tok.with_padding(Some(PaddingParams {
        strategy: PaddingStrategy::BatchLongest,
        direction: if pad_left {
            PaddingDirection::Left
        } else {
            PaddingDirection::Right
        },
        pad_to_multiple_of: current.as_ref().and_then(|p| p.pad_to_multiple_of),
        pad_id,
        pad_type_id: current.as_ref().map_or(0, |p| p.pad_type_id),
        pad_token,
    }));
    Ok(tok)
}

/// One inference call: pooled, normalised vectors for `texts`.
fn run(spec: &ModelSpec, model: &mut Loaded, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
    let ort_err = |e: ort::Error| model_err(spec, format!("onnx runtime: {e}"));
    let enc = model
        .tokenizer
        .encode_batch(texts.to_vec(), true)
        .map_err(|e| model_err(spec, format!("tokenizer: {e}")))?;
    let (b, s) = (enc.len(), enc[0].len());
    let mut ids = Vec::with_capacity(b * s);
    let mut mask = Vec::with_capacity(b * s);
    for e in &enc {
        ids.extend(e.get_ids().iter().map(|&x| i64::from(x)));
        mask.extend(e.get_attention_mask().iter().map(|&x| i64::from(x)));
    }
    let mut inputs: Vec<(&str, ort::session::SessionInputValue<'_>)> = vec![(
        "input_ids",
        Tensor::from_array(([b, s], ids)).map_err(ort_err)?.into(),
    )];
    if model.mask {
        inputs.push((
            "attention_mask",
            Tensor::from_array(([b, s], mask.clone()))
                .map_err(ort_err)?
                .into(),
        ));
    }
    if model.type_ids {
        inputs.push((
            "token_type_ids",
            Tensor::from_array(([b, s], vec![0i64; b * s]))
                .map_err(ort_err)?
                .into(),
        ));
    }
    let outputs = model.session.run(inputs).map_err(ort_err)?;
    let (shape, data) = outputs[0].try_extract_tensor::<f32>().map_err(ort_err)?;
    let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    let mut vectors = Vec::with_capacity(b);
    match *dims.as_slice() {
        [bb, ss, d] if bb == b && ss == s => {
            for row in 0..b {
                let tokens = &data[row * s * d..(row + 1) * s * d];
                let mut v = vec![0f64; d];
                match spec.pooling {
                    Pooling::Cls => {
                        for (x, &t) in v.iter_mut().zip(&tokens[..d]) {
                            *x = f64::from(t);
                        }
                    }
                    Pooling::Mean => {
                        let m = &mask[row * s..(row + 1) * s];
                        let mut count = 0f64;
                        for (tok, &on) in tokens.chunks_exact(d).zip(m) {
                            if on != 0 {
                                count += 1.0;
                                for (x, &t) in v.iter_mut().zip(tok) {
                                    *x += f64::from(t);
                                }
                            }
                        }
                        let count = count.max(1e-9);
                        v.iter_mut().for_each(|x| *x /= count);
                    }
                }
                vectors.push(normalise(&v));
            }
        }
        [bb, d] if bb == b => {
            for row in data.chunks_exact(d) {
                let v: Vec<f64> = row.iter().map(|&x| f64::from(x)).collect();
                vectors.push(normalise(&v));
            }
        }
        _ => {
            return Err(model_err(spec, format!("unexpected output shape {dims:?}")));
        }
    }
    if let Some(v) = vectors.first().filter(|v| v.len() != spec.dim) {
        return Err(model_err(
            spec,
            format!(
                "output dimension {} differs from the catalogue's {}",
                v.len(),
                spec.dim
            ),
        ));
    }
    Ok(vectors)
}

fn normalise(v: &[f64]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let norm = if norm > 0.0 { norm } else { 1.0 };
    v.iter().map(|x| (x / norm) as f32).collect()
}
