//! The embedder runtime: ONNX Runtime plus the model's own tokenizer.
//!
//! The model loads on first use, not when the engine opens, and unloads after an idle timeout
//! (ADR-0008, via [`super::lazy`]), so an idle engine holds no model memory. Tokenisation and
//! pooling follow the harness's fastembed exactly (truncation from `tokenizer_config.json`,
//! padding to the longest text of a batch, CLS or attention-masked mean pooling, L2
//! normalisation), so the vectors match the ones the reference recipe was measured with.

use std::time::Instant;

use ort::value::Tensor;
use tokenizers::{PaddingDirection, PaddingParams, Tokenizer};

use super::fetch::model_err;
use super::lazy::{LazyModel, Loaded};
use super::{ModelSpec, Pooling};
use crate::error::Result;

pub use super::lazy::EmbedderOptions;

/// Texts per inference call. Small, so a batch of similar token counts carries little padding;
/// 4 measured fastest on CPU against 6 and 8 (bench/FINDINGS.md, "Scale").
const BATCH: usize = 4;

/// What a text is, for models that embed queries and passages differently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    /// A search query.
    Query,
    /// Stored evidence.
    Passage,
}

/// A lazily loaded embedding model. Cheap to clone; clones share the loaded model.
#[derive(Debug, Clone)]
pub struct Embedder {
    model: LazyModel,
}

impl Embedder {
    /// An embedder for `spec`. Nothing is loaded or fetched until the first embedding. When
    /// `opts.idle_unload` is set, a background thread unloads the model after that long unused;
    /// the thread ends when the last clone of the embedder is dropped.
    pub fn new(spec: &'static ModelSpec, opts: EmbedderOptions) -> Self {
        Self {
            model: LazyModel::new(spec, opts),
        }
    }

    /// The model this embedder runs.
    pub fn spec(&self) -> &'static ModelSpec {
        self.model.spec()
    }

    /// Output dimension.
    pub fn dim(&self) -> usize {
        self.model.spec().dim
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

    /// Drops the model from memory; the next embedding loads it again.
    pub fn unload(&self) {
        self.model.unload()
    }

    /// Unloads the model if it has not been used since `now - idle_unload`. Returns whether it
    /// unloaded.
    pub fn unload_if_idle(&self, now: Instant) -> bool {
        self.model.unload_if_idle(now)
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
        let spec = self.model.spec();
        let prefix = match input {
            Input::Query => spec.query_prefix,
            Input::Passage => spec.passage_prefix,
        };
        let texts: Vec<String> = texts.iter().map(|t| format!("{prefix}{t}")).collect();
        let mut out = vec![Vec::new(); texts.len()];
        self.model.with(|model| {
            let (encodings, padding) = tokenise(spec, &mut model.tokenizer, texts)?;
            // Similar token counts batch together, so less padding is computed; results go
            // back in order.
            let order = longest_first(&encodings);
            for batch in order.chunks(BATCH) {
                let rows: Vec<&[u32]> = batch.iter().map(|&i| encodings[i].as_slice()).collect();
                for (&i, v) in batch.iter().zip(run(spec, model, &pad(&rows, &padding))?) {
                    out[i] = v;
                }
            }
            Ok(())
        })?;
        Ok(out)
    }
}

/// Token ids of every text, truncated but not padded, and the padding the tokenizer would
/// apply to them.
fn tokenise(
    spec: &ModelSpec,
    tokenizer: &mut Tokenizer,
    texts: Vec<String>,
) -> Result<(Vec<Vec<u32>>, PaddingParams)> {
    let padding = tokenizer
        .get_padding()
        .cloned()
        .ok_or_else(|| model_err(spec, "tokenizer: no padding configured"))?;
    // Off only for this call: each inference batch is padded on its own.
    tokenizer.with_padding(None);
    let encodings = tokenizer.encode_batch(texts, true);
    tokenizer.with_padding(Some(padding.clone()));
    let ids = encodings
        .map_err(|e| model_err(spec, format!("tokenizer: {e}")))?
        .iter()
        .map(|e| e.get_ids().to_vec())
        .collect();
    Ok((ids, padding))
}

/// Indices by token count, longest first; equal counts keep their order.
fn longest_first(encodings: &[Vec<u32>]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..encodings.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(encodings[i].len()));
    order
}

/// One batch as the model takes it: `rows * width` ids and attention mask.
struct Padded {
    rows: usize,
    width: usize,
    ids: Vec<i64>,
    mask: Vec<i64>,
}

/// Pads `rows` to the longest of them, as the tokenizer's `BatchLongest` padding does.
fn pad(rows: &[&[u32]], padding: &PaddingParams) -> Padded {
    let mut width = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    if let Some(multiple) = padding.pad_to_multiple_of.filter(|&m| m > 0) {
        width = width.next_multiple_of(multiple);
    }
    let mut ids = Vec::with_capacity(rows.len() * width);
    let mut mask = Vec::with_capacity(rows.len() * width);
    for row in rows {
        let fill = width - row.len();
        let (before, after) = match padding.direction {
            PaddingDirection::Left => (fill, 0),
            PaddingDirection::Right => (0, fill),
        };
        let pad_id = i64::from(padding.pad_id);
        ids.extend(std::iter::repeat_n(pad_id, before));
        ids.extend(row.iter().map(|&x| i64::from(x)));
        ids.extend(std::iter::repeat_n(pad_id, after));
        mask.extend(std::iter::repeat_n(0, before));
        mask.extend(std::iter::repeat_n(1, row.len()));
        mask.extend(std::iter::repeat_n(0, after));
    }
    Padded {
        rows: rows.len(),
        width,
        ids,
        mask,
    }
}

/// One inference call: pooled, normalised vectors for the rows of `batch`.
fn run(spec: &ModelSpec, model: &mut Loaded, batch: &Padded) -> Result<Vec<Vec<f32>>> {
    let ort_err = |e: ort::Error| model_err(spec, format!("onnx runtime: {e}"));
    let (b, s) = (batch.rows, batch.width);
    let mask = &batch.mask;
    let mut inputs: Vec<(&str, ort::session::SessionInputValue<'_>)> = vec![(
        "input_ids",
        Tensor::from_array(([b, s], batch.ids.clone()))
            .map_err(ort_err)?
            .into(),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn params(direction: PaddingDirection, multiple: Option<usize>) -> PaddingParams {
        PaddingParams {
            direction,
            pad_id: 9,
            pad_to_multiple_of: multiple,
            ..Default::default()
        }
    }

    #[test]
    fn pads_to_the_longest_row_with_the_pad_id_and_a_zero_mask() {
        let p = pad(
            &[&[1, 2, 3], &[4], &[]],
            &params(PaddingDirection::Right, None),
        );
        assert_eq!((p.rows, p.width), (3, 3));
        assert_eq!(p.ids, [1, 2, 3, 4, 9, 9, 9, 9, 9]);
        assert_eq!(p.mask, [1, 1, 1, 1, 0, 0, 0, 0, 0]);

        let p = pad(&[&[1, 2], &[4]], &params(PaddingDirection::Left, None));
        assert_eq!(p.ids, [1, 2, 9, 4]);
        assert_eq!(p.mask, [1, 1, 0, 1]);
    }

    #[test]
    fn one_row_is_padded_only_to_the_multiple() {
        let p = pad(&[&[1, 2, 3]], &params(PaddingDirection::Right, None));
        assert_eq!((p.ids, p.mask), (vec![1, 2, 3], vec![1, 1, 1]));
        let p = pad(&[&[1, 2, 3]], &params(PaddingDirection::Right, Some(4)));
        assert_eq!((p.width, p.ids), (4, vec![1, 2, 3, 9]));
    }

    #[test]
    fn order_is_longest_first_and_keeps_ties_in_place() {
        let rows = vec![vec![1], vec![1, 2, 3], vec![], vec![1, 2, 3], vec![1, 2]];
        assert_eq!(longest_first(&rows), [1, 3, 4, 0, 2]);
    }
}
