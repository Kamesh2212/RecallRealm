//! The lazy model core shared by the embedder and the reranker (ADR-0008).
//!
//! A [`LazyModel`] holds a catalogued model's spec and options and loads its ONNX session and
//! tokenizer on first use, not when the engine opens. When `idle_unload` is set, a background
//! thread drops the loaded model after that long unused, so an idle engine holds no model memory.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use std::time::{Duration, Instant};

use ort::session::Session;
use tokenizers::{
    AddedToken, PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer, TruncationDirection,
    TruncationParams,
};

use super::ModelSpec;
use super::fetch::{ensure, model_err};
use crate::error::Result;

/// How a lazily loaded model ([`super::Embedder`] or [`super::Reranker`]) runs.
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

/// A loaded model: its ONNX session, its tokenizer, and which optional inputs the graph takes.
pub(super) struct Loaded {
    pub(super) session: Session,
    pub(super) tokenizer: Tokenizer,
    pub(super) mask: bool,
    pub(super) type_ids: bool,
}

impl std::fmt::Debug for Loaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Loaded").finish_non_exhaustive()
    }
}

/// A catalogued model that loads on first use and unloads when idle. Cheap to clone; clones
/// share the loaded model.
#[derive(Debug, Clone)]
pub(super) struct LazyModel {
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

impl LazyModel {
    /// A model for `spec`; nothing is loaded or fetched yet. When `opts.idle_unload` is set, a
    /// background thread unloads the model after that long unused; the thread ends when the
    /// last clone is dropped.
    pub(super) fn new(spec: &'static ModelSpec, opts: EmbedderOptions) -> Self {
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

    pub(super) fn spec(&self) -> &'static ModelSpec {
        self.inner.spec
    }

    pub(super) fn is_loaded(&self) -> bool {
        self.state().loaded.is_some()
    }

    pub(super) fn loads(&self) -> u64 {
        self.state().loads
    }

    pub(super) fn load(&self) -> Result<()> {
        self.with(|_| Ok(()))
    }

    pub(super) fn unload(&self) {
        let mut st = self.state();
        if st.loaded.take().is_some() {
            tracing::info!(model = self.inner.spec.name, "model unloaded");
        }
    }

    pub(super) fn unload_if_idle(&self, now: Instant) -> bool {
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

    /// Runs `f` on the loaded model (installing and loading it first if needed), holding the
    /// model lock for the duration, and marks the model used when `f` is done.
    pub(super) fn with<R>(&self, f: impl FnOnce(&mut Loaded) -> Result<R>) -> Result<R> {
        let mut st = self.state();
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
        let out = f(st.loaded.as_mut().expect("just loaded"));
        st.last_used = Instant::now();
        out
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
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
                LazyModel { inner }.unload_if_idle(Instant::now());
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "no idle-unload thread; models stay loaded");
    }
}

/// The process's ONNX Runtime environment. ONNX Runtime allows one per process, ever, so it is
/// built on first use and shared by every model; unloading a model drops only its session.
/// Telemetry is off: nothing about the user's use leaves the machine.
pub(super) fn environment() -> std::result::Result<&'static ort::environment::Environment, String> {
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

pub(super) fn load(spec: &ModelSpec, dir: &Path, threads: usize) -> Result<Loaded> {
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
pub(super) fn tokenizer(spec: &ModelSpec, dir: &Path) -> Result<Tokenizer> {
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
