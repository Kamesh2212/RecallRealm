//! The reranker runtime: a local ONNX cross-encoder that scores (query, passage) pairs
//! (ADR-0006 §3).
//!
//! It shares the lazy load / idle unload core with the embedder ([`super::lazy`]), the process's
//! one ONNX environment and `models.threads`. Each pair is tokenised as a sentence pair (query
//! first, segment 0; passage second, segment 1) and truncated longest-first to the model's
//! maximum length. The score is the model's raw relevance logit: only the order matters.

use std::time::Instant;

use ort::value::Tensor;
use tokenizers::{EncodeInput, Encoding, Tokenizer};

use super::ModelSpec;
use super::fetch::model_err;
use super::lazy::{EmbedderOptions, LazyModel, Loaded};
use crate::error::Result;

/// Pairs per inference call. A batch pads to its longest pair, so small batches of
/// length-sorted pairs waste less; 8 was fastest on real LoCoMo pairs (1-32 measured, #25).
const BATCH: usize = 8;

/// Scores passages against a query; higher is more relevant. [`Reranker`] is the real one; tests
/// use fakes.
pub trait PairScorer: Send + Sync {
    /// One score per passage, in order.
    fn score(&self, query: &str, passages: &[&str]) -> Result<Vec<f32>>;
}

/// A lazily loaded cross-encoder. Cheap to clone; clones share the loaded model.
#[derive(Debug, Clone)]
pub struct Reranker {
    model: LazyModel,
    /// Cap on tokens per pair (0: the model's own maximum).
    max_tokens: usize,
}

impl Reranker {
    /// A reranker for `spec` (a catalogued model of kind `reranker`). Nothing is loaded or
    /// fetched until the first scoring; `opts` work as for [`super::Embedder`].
    pub fn new(spec: &'static ModelSpec, opts: EmbedderOptions) -> Self {
        Self {
            model: LazyModel::new(spec, opts),
            max_tokens: 0,
        }
    }

    /// Truncates each pair to at most `max` tokens, longest side first: the passage is cut, and
    /// the query only if it is longer than half the cap. 0 keeps the model's maximum; a cap
    /// above it has no effect.
    pub fn with_max_tokens(mut self, max: usize) -> Self {
        self.max_tokens = max;
        self
    }

    /// The model this reranker runs.
    pub fn spec(&self) -> &'static ModelSpec {
        self.model.spec()
    }

    /// Whether the model is in memory now.
    pub fn is_loaded(&self) -> bool {
        self.model.is_loaded()
    }

    /// How many times the model has been loaded (reloads after idle unloads included).
    pub fn loads(&self) -> u64 {
        self.model.loads()
    }

    /// Loads the model now (installing it if needed) instead of on first use.
    pub fn load(&self) -> Result<()> {
        self.model.load()
    }

    /// Drops the model from memory; the next scoring loads it again.
    pub fn unload(&self) {
        self.model.unload()
    }

    /// Unloads the model if it has not been used since `now - idle_unload`. Returns whether it
    /// unloaded.
    pub fn unload_if_idle(&self, now: Instant) -> bool {
        self.model.unload_if_idle(now)
    }

    /// The relevance logit of each passage for `query`, in order.
    pub fn score(&self, query: &str, passages: &[&str]) -> Result<Vec<f32>> {
        if passages.is_empty() {
            return Ok(Vec::new());
        }
        let spec = self.model.spec();
        // Similar lengths batch together, so less padding is computed; scores go back in order.
        let mut order: Vec<usize> = (0..passages.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(passages[i].len()));
        let mut out = vec![0f32; passages.len()];
        self.model.with(|model| {
            cap_pairs(&mut model.tokenizer, self.max_tokens)
                .map_err(|e| model_err(spec, format!("tokenizer: {e}")))?;
            for batch in order.chunks(BATCH) {
                let texts: Vec<&str> = batch.iter().map(|&i| passages[i]).collect();
                for (&i, s) in batch.iter().zip(run(spec, model, query, &texts)?) {
                    out[i] = s;
                }
            }
            Ok(())
        })?;
        Ok(out)
    }
}

impl PairScorer for Reranker {
    fn score(&self, query: &str, passages: &[&str]) -> Result<Vec<f32>> {
        Reranker::score(self, query, passages)
    }
}

/// Lowers the tokenizer's truncation length to `max` if it is set and smaller; idempotent.
fn cap_pairs(tokenizer: &mut Tokenizer, max: usize) -> tokenizers::Result<()> {
    if let Some(t) = tokenizer
        .get_truncation()
        .filter(|t| max > 0 && t.max_length > max)
    {
        let mut t = t.clone();
        t.max_length = max;
        tokenizer.with_truncation(Some(t))?;
    }
    Ok(())
}

/// Tokenises `(query, passage)` pairs with special tokens, padding and truncation as the
/// tokenizer is configured.
fn encode_pairs(
    tokenizer: &Tokenizer,
    query: &str,
    passages: &[&str],
) -> tokenizers::Result<Vec<Encoding>> {
    let inputs: Vec<EncodeInput<'_>> = passages
        .iter()
        .map(|&p| EncodeInput::Dual(query.into(), p.into()))
        .collect();
    tokenizer.encode_batch(inputs, true)
}

/// Row-major `[b, s]` input ids, attention mask and token type ids of a padded batch. The type
/// ids are the encodings' own (0 for the query segment, 1 for the passage): a cross-encoder
/// needs them, unlike the embedder, which sends zeros.
struct PairTensors {
    b: usize,
    s: usize,
    ids: Vec<i64>,
    mask: Vec<i64>,
    type_ids: Vec<i64>,
}

fn pair_tensors(enc: &[Encoding]) -> PairTensors {
    let (b, s) = (enc.len(), enc.first().map_or(0, Encoding::len));
    let mut t = PairTensors {
        b,
        s,
        ids: Vec::with_capacity(b * s),
        mask: Vec::with_capacity(b * s),
        type_ids: Vec::with_capacity(b * s),
    };
    for e in enc {
        t.ids.extend(e.get_ids().iter().map(|&x| i64::from(x)));
        t.mask
            .extend(e.get_attention_mask().iter().map(|&x| i64::from(x)));
        t.type_ids
            .extend(e.get_type_ids().iter().map(|&x| i64::from(x)));
    }
    t
}

/// One inference call: the logit of each `(query, passage)` pair.
fn run(spec: &ModelSpec, model: &mut Loaded, query: &str, passages: &[&str]) -> Result<Vec<f32>> {
    let ort_err = |e: ort::Error| model_err(spec, format!("onnx runtime: {e}"));
    let enc = encode_pairs(&model.tokenizer, query, passages)
        .map_err(|e| model_err(spec, format!("tokenizer: {e}")))?;
    let PairTensors {
        b,
        s,
        ids,
        mask,
        type_ids,
    } = pair_tensors(&enc);
    let mut inputs: Vec<(&str, ort::session::SessionInputValue<'_>)> = vec![(
        "input_ids",
        Tensor::from_array(([b, s], ids)).map_err(ort_err)?.into(),
    )];
    if model.mask {
        inputs.push((
            "attention_mask",
            Tensor::from_array(([b, s], mask)).map_err(ort_err)?.into(),
        ));
    }
    if model.type_ids {
        inputs.push((
            "token_type_ids",
            Tensor::from_array(([b, s], type_ids))
                .map_err(ort_err)?
                .into(),
        ));
    }
    let outputs = model.session.run(inputs).map_err(ort_err)?;
    let (shape, data) = outputs[0].try_extract_tensor::<f32>().map_err(ort_err)?;
    let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    match *dims.as_slice() {
        [bb, 1] | [bb] if bb == b => Ok(data.to_vec()),
        _ => Err(model_err(
            spec,
            format!("unexpected reranker output shape {dims:?} (want [{b}, 1] or [{b}])"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{PaddingParams, TruncationParams};

    /// A tiny word-level BERT-style tokenizer: `[CLS] a [SEP] b [SEP]` for pairs.
    fn tiny_tokenizer() -> Tokenizer {
        let json = r#"{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [],
          "normalizer": null,
          "pre_tokenizer": {"type": "Whitespace"},
          "post_processor": {"type": "BertProcessing", "sep": ["[SEP]", 2], "cls": ["[CLS]", 1]},
          "decoder": null,
          "model": {"type": "WordLevel", "unk_token": "[UNK]",
                    "vocab": {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3,
                              "who": 4, "won": 5, "the": 6, "cup": 7, "bob": 8, "did": 9}}
        }"#;
        let mut tok: Tokenizer = json.parse().expect("tiny tokenizer");
        tok.with_truncation(Some(TruncationParams {
            max_length: 8,
            ..Default::default()
        }))
        .unwrap();
        tok.with_padding(Some(PaddingParams::default()));
        tok
    }

    #[test]
    fn pair_tokenisation_sets_type_ids() {
        let tok = tiny_tokenizer();
        let enc = encode_pairs(&tok, "who won", &["bob did", "the cup the cup"]).unwrap();
        let t = pair_tensors(&enc);
        // Row 0: [CLS] who won [SEP] bob did [SEP] [PAD]; row 1 is the longest at 8 tokens.
        assert_eq!((t.b, t.s), (2, 8));
        assert_eq!(&t.ids[..8], &[1, 4, 5, 2, 8, 9, 2, 0]);
        assert_eq!(&t.type_ids[..8], &[0, 0, 0, 0, 1, 1, 1, 0]);
        assert_eq!(&t.mask[..8], &[1, 1, 1, 1, 1, 1, 1, 0]);
        // Row 1: 2 + 4 + 3 specials = 9 > 8, truncated longest-first: the passage loses a token.
        assert_eq!(&t.ids[8..], &[1, 4, 5, 2, 6, 7, 6, 2]);
        assert_eq!(&t.type_ids[8..], &[0, 0, 0, 0, 1, 1, 1, 1]);
    }

    #[test]
    fn cap_pairs_cuts_the_passage_first_and_never_raises_the_limit() {
        let mut tok = tiny_tokenizer();
        cap_pairs(&mut tok, 0).unwrap();
        assert_eq!(tok.get_truncation().unwrap().max_length, 8);
        cap_pairs(&mut tok, 100).unwrap();
        assert_eq!(tok.get_truncation().unwrap().max_length, 8);
        cap_pairs(&mut tok, 7).unwrap();
        let enc = encode_pairs(&tok, "who won", &["the cup the cup"]).unwrap();
        // [CLS] who won [SEP] the cup [SEP]: the query (half the budget or less) stays whole.
        assert_eq!(enc[0].get_ids(), &[1, 4, 5, 2, 6, 7, 2]);
        cap_pairs(&mut tok, 7).unwrap();
        assert_eq!(tok.get_truncation().unwrap().max_length, 7);
    }

    /// Where reranking time goes (#25): tokenisation vs ONNX, int8 vs fp32, threads, graph
    /// optimisation, batch size and maximum pair length, on real pairs from `RR_PAIRS` (a JSON
    /// list of `{query, passages}`). Prints one line per setting; asserts nothing.
    #[test]
    #[ignore = "needs RR_PAIRS and the downloaded rerankers; run with --release --nocapture"]
    fn profile_reranker_settings() {
        use std::time::Instant;

        use ort::session::Session;
        use ort::session::builder::GraphOptimizationLevel as Opt;

        use crate::models::lazy::{environment, tokenizer};
        use crate::models::{ensure, models_dir, reranker_spec};

        let path = std::env::var("RR_PAIRS").expect("RR_PAIRS");
        let sets: Vec<serde_json::Value> =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let sets: Vec<(String, Vec<String>)> = sets
            .iter()
            .map(|s| {
                let q = s["query"].as_str().unwrap().to_owned();
                let p = s["passages"].as_array().unwrap();
                (
                    q,
                    p.iter().map(|x| x.as_str().unwrap().to_owned()).collect(),
                )
            })
            .collect();
        let reps: usize = std::env::var("RR_REPS")
            .ok()
            .map_or(50, |r| r.parse().unwrap());
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };

        let open = |name: &str, threads: usize, opt: Opt, max_len: usize| {
            let spec = reranker_spec(name).unwrap();
            let dir = ensure(spec, &models_dir(None), true).unwrap();
            let mut b = Session::builder(environment().unwrap())
                .unwrap()
                .with_optimization_level(opt)
                .map_err(|e| e.to_string())
                .unwrap();
            if threads > 0 {
                b = b
                    .with_intra_threads(threads)
                    .map_err(|e| e.to_string())
                    .unwrap();
            }
            let session = b.commit_from_file(dir.join(spec.onnx)).unwrap();
            let names: Vec<&str> = session.inputs().iter().map(|i| i.name()).collect();
            let (mask, type_ids) = (
                names.contains(&"attention_mask"),
                names.contains(&"token_type_ids"),
            );
            let mut tok = tokenizer(spec, &dir).unwrap();
            tok.with_truncation(Some(TruncationParams {
                max_length: max_len,
                ..Default::default()
            }))
            .unwrap();
            (
                spec,
                Loaded {
                    session,
                    tokenizer: tok,
                    mask,
                    type_ids,
                },
            )
        };

        // Token lengths per batch (unpadded), at the model's 512.
        let (_, m) = open("ms-minilm", 0, Opt::Level3, 512);
        let mut unpadded = m.tokenizer.clone();
        unpadded.with_padding(None);
        for (q, ps) in &sets {
            let refs: Vec<&str> = ps.iter().map(String::as_str).collect();
            let lens: Vec<usize> = encode_pairs(&unpadded, q, &refs)
                .unwrap()
                .iter()
                .map(Encoding::len)
                .collect();
            eprintln!(
                "tokens: max {} mean {:.0} min {}",
                lens.iter().max().unwrap(),
                lens.iter().sum::<usize>() as f64 / lens.len() as f64,
                lens.iter().min().unwrap()
            );
        }

        // `RR_GRID=batch` runs only the batch-size sweep of the int8 model.
        let batch_only = std::env::var("RR_GRID").is_ok_and(|g| g == "batch");
        let mut settings: Vec<(&str, usize, Opt, usize, usize)> = Vec::new();
        for name in ["ms-minilm", "ms-minilm-fp32"] {
            if batch_only && name != "ms-minilm" {
                continue;
            }
            if !batch_only {
                for threads in [0, 4, 6, 10] {
                    settings.push((name, threads, Opt::Level3, 32, 512));
                }
                settings.push((name, 0, Opt::Level1, 32, 512));
                settings.push((name, 0, Opt::Level3, 32, 256));
            }
            for batch in [1, 2, 4, 8, 16] {
                settings.push((name, 0, Opt::Level3, batch, 512));
            }
        }
        for (name, threads, opt, batch, max_len) in settings {
            let (spec, mut m) = open(name, threads, opt, max_len);
            let (mut tok_ms, mut total_ms) = (Vec::new(), Vec::new());
            for rep in 0..=reps {
                for (q, ps) in &sets {
                    let mut refs: Vec<&str> = ps.iter().map(String::as_str).collect();
                    refs.sort_by_key(|p| std::cmp::Reverse(p.len()));
                    let t = Instant::now();
                    for b in refs.chunks(batch) {
                        encode_pairs(&m.tokenizer, q, b).unwrap();
                    }
                    let tok = t.elapsed().as_secs_f64() * 1e3;
                    let t = Instant::now();
                    for b in refs.chunks(batch) {
                        run(spec, &mut m, q, b).unwrap();
                    }
                    if rep > 0 {
                        // rep 0 warms up
                        tok_ms.push(tok);
                        total_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                }
            }
            let (tok, total) = (median(tok_ms), median(total_ms));
            eprintln!(
                "{name:<15} threads {threads:>2} opt {opt:?} batch {batch:>2} max {max_len}: \
                 score {total:6.1} ms per 20 pairs (tokenise {tok:4.1} ms, onnx ~{:5.1} ms)",
                total - tok
            );
        }
    }
}
