//! Batching shared by the embedder and the reranker: tokenise once, unpadded, order by token
//! count, then pad each batch on its own.

use tokenizers::{EncodeInput, Encoding, PaddingDirection, PaddingParams, Tokenizer};

use super::ModelSpec;
use super::fetch::model_err;
use crate::error::Result;

/// Every input with special tokens, truncated but not padded, and the padding the tokenizer
/// would apply to them. The tokenizer's padding setting is left as it was.
pub(super) fn tokenise<'s, E>(
    spec: &ModelSpec,
    tokenizer: &mut Tokenizer,
    inputs: Vec<E>,
) -> Result<(Vec<Encoding>, PaddingParams)>
where
    E: Into<EncodeInput<'s>> + Send,
{
    let padding = tokenizer
        .get_padding()
        .cloned()
        .ok_or_else(|| model_err(spec, "tokenizer: no padding configured"))?;
    // Off only for this call: each inference batch is padded on its own.
    tokenizer.with_padding(None);
    let encodings = tokenizer.encode_batch(inputs, true);
    tokenizer.with_padding(Some(padding.clone()));
    let encodings = encodings.map_err(|e| model_err(spec, format!("tokenizer: {e}")))?;
    Ok((encodings, padding))
}

/// Indices by token count, longest first; equal counts keep their order.
pub(super) fn longest_first(lengths: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(lengths[i]));
    order
}

/// One batch as the model takes it: `rows * width` ids and attention mask.
pub(super) struct Padded {
    pub rows: usize,
    pub width: usize,
    pub ids: Vec<i64>,
    pub mask: Vec<i64>,
}

/// Pads `rows` to the longest of them, as the tokenizer's `BatchLongest` padding does.
pub(super) fn pad(rows: &[&[u32]], padding: &PaddingParams) -> Padded {
    let mut width = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    if let Some(multiple) = padding.pad_to_multiple_of.filter(|&m| m > 0) {
        width = width.next_multiple_of(multiple);
    }
    let ones: Vec<Vec<u32>> = rows.iter().map(|r| vec![1; r.len()]).collect();
    let ones: Vec<&[u32]> = ones.iter().map(Vec::as_slice).collect();
    Padded {
        rows: rows.len(),
        width,
        ids: column(rows, width, padding.pad_id, padding.direction),
        mask: column(&ones, width, 0, padding.direction),
    }
}

/// `rows` as one row-major array, each filled to `width` with `fill` on the padding side.
pub(super) fn column(
    rows: &[&[u32]],
    width: usize,
    fill: u32,
    direction: PaddingDirection,
) -> Vec<i64> {
    let mut out = Vec::with_capacity(rows.len() * width);
    for row in rows {
        let (before, after) = match direction {
            PaddingDirection::Left => (width - row.len(), 0),
            PaddingDirection::Right => (0, width - row.len()),
        };
        out.extend(std::iter::repeat_n(i64::from(fill), before));
        out.extend(row.iter().map(|&x| i64::from(x)));
        out.extend(std::iter::repeat_n(i64::from(fill), after));
    }
    out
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
        assert_eq!(longest_first(&[1, 3, 0, 3, 2]), [1, 3, 4, 0, 2]);
    }
}
