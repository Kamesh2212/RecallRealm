//! Source text codec (ADR-0002): normalised text stored once, losslessly, in independent zstd
//! frames of about 4–16 KB, so reading a chunk decompresses only the blocks it overlaps.
//!
//! - Blocks split on UTF-8 character boundaries, preferring a line break near the target size,
//!   so a block never cuts a character and usually not a line.
//! - Every block carries a checksum of its uncompressed bytes (first 16 bytes of BLAKE3),
//!   checked on every read. The whole text's SHA-256 is checked on a full read.
//! - A compression dictionary is optional and pluggable; which one (if any) is decided by
//!   measurement in #30. Deleted text must never survive in a dictionary.

use sha2::{Digest, Sha256};

use crate::error::{Error, Result};

/// Smallest block, except the last.
pub const MIN_BLOCK: usize = 4 * 1024;
/// Preferred block size.
pub const TARGET_BLOCK: usize = 8 * 1024;
/// Largest block.
pub const MAX_BLOCK: usize = 16 * 1024;
/// zstd compression level for blocks and raw files.
pub const LEVEL: i32 = 3;

/// One compressed block of a source's text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// Position of the block in the source.
    pub seq: u32,
    /// First byte of the text covered.
    pub byte_start: usize,
    /// One past the last byte covered.
    pub byte_end: usize,
    /// The zstd frame.
    pub zstd: Vec<u8>,
    /// Checksum of the uncompressed bytes.
    pub checksum: [u8; 16],
}

/// A compression dictionary for the codec, or none.
#[derive(Debug, Clone, Default)]
pub enum Dictionary {
    /// Plain zstd frames.
    #[default]
    None,
    /// A raw zstd dictionary (for example one trained on public text).
    Raw(Vec<u8>),
}

/// SHA-256 of `text`, as stored in `source.sha256`.
pub fn sha256(text: &str) -> [u8; 32] {
    Sha256::digest(text.as_bytes()).into()
}

fn checksum(bytes: &[u8]) -> [u8; 16] {
    let mut out = [0u8; 16];
    out.copy_from_slice(&blake3::hash(bytes).as_bytes()[..16]);
    out
}

fn corrupt(what: String) -> Error {
    Error::Corrupt(what)
}

/// Block boundaries: each block is MIN..=MAX bytes (the last may be shorter), ends on a char
/// boundary, and ends after a line break if there is one between MIN and MAX.
pub fn split_points(text: &str) -> Vec<usize> {
    let b = text.as_bytes();
    let mut cuts = Vec::new();
    let mut start = 0;
    while b.len() - start > MAX_BLOCK {
        let lo = start + MIN_BLOCK;
        let hi = start + MAX_BLOCK;
        // the last line break in [lo, hi), preferring one at or before the target
        let target = start + TARGET_BLOCK;
        let newline = |range: std::ops::Range<usize>| {
            b[range.clone()]
                .iter()
                .rposition(|&c| c == b'\n')
                .map(|i| range.start + i + 1)
        };
        let mut cut = newline(lo..target)
            .or_else(|| newline(target..hi))
            .unwrap_or(target);
        while !text.is_char_boundary(cut) {
            cut -= 1;
        }
        cuts.push(cut);
        start = cut;
    }
    cuts.push(b.len());
    cuts
}

/// Compresses `text` into blocks.
pub fn encode(text: &str, dict: &Dictionary) -> Result<Vec<Block>> {
    let mut comp = match dict {
        Dictionary::None => zstd::bulk::Compressor::new(LEVEL)?,
        Dictionary::Raw(d) => zstd::bulk::Compressor::with_dictionary(LEVEL, d)?,
    };
    let mut blocks = Vec::new();
    let mut start = 0;
    if text.is_empty() {
        return Ok(blocks);
    }
    for (seq, end) in split_points(text).into_iter().enumerate() {
        let raw = &text.as_bytes()[start..end];
        blocks.push(Block {
            seq: seq as u32,
            byte_start: start,
            byte_end: end,
            zstd: comp.compress(raw)?,
            checksum: checksum(raw),
        });
        start = end;
    }
    Ok(blocks)
}

/// Decompresses one block and checks its checksum.
pub fn decode_block(block: &Block, dict: &Dictionary) -> Result<Vec<u8>> {
    let cap = block.byte_end - block.byte_start;
    let raw = match dict {
        Dictionary::None => zstd::bulk::Decompressor::new()?.decompress(&block.zstd, cap),
        Dictionary::Raw(d) => {
            zstd::bulk::Decompressor::with_dictionary(d)?.decompress(&block.zstd, cap)
        }
    }
    .map_err(|e| corrupt(format!("block {}: {e}", block.seq)))?;
    if raw.len() != cap || checksum(&raw) != block.checksum {
        return Err(corrupt(format!("block {} fails its checksum", block.seq)));
    }
    Ok(raw)
}

/// The whole text, checked block by block and against `sha256`.
pub fn decode_all(blocks: &[Block], dict: &Dictionary, sha: &[u8; 32]) -> Result<String> {
    let mut out = Vec::with_capacity(blocks.last().map_or(0, |b| b.byte_end));
    for b in blocks {
        if b.byte_start != out.len() {
            return Err(corrupt(format!(
                "block {} starts at {}, expected {}",
                b.seq,
                b.byte_start,
                out.len()
            )));
        }
        out.extend(decode_block(b, dict)?);
    }
    if &Sha256::digest(&out)[..] != sha {
        return Err(corrupt("text fails its sha256".into()));
    }
    String::from_utf8(out).map_err(|_| corrupt("text is not UTF-8".into()))
}

/// `text[start..end]` from the blocks that overlap it (given in order). Only those blocks
/// are decompressed.
pub fn read_range(
    overlapping: &[Block],
    dict: &Dictionary,
    start: usize,
    end: usize,
) -> Result<String> {
    let (Some(first), Some(last)) = (overlapping.first(), overlapping.last()) else {
        return Err(Error::InvalidSpan { start, end, len: 0 });
    };
    if start >= end || start < first.byte_start || end > last.byte_end {
        return Err(Error::InvalidSpan {
            start,
            end,
            len: last.byte_end,
        });
    }
    let mut buf = Vec::with_capacity(end - start);
    let mut at = first.byte_start;
    for b in overlapping {
        if b.byte_start != at {
            return Err(corrupt(format!(
                "block {} starts at {}, expected {at}",
                b.seq, b.byte_start
            )));
        }
        let raw = decode_block(b, dict)?;
        let lo = start.max(b.byte_start) - b.byte_start;
        let hi = end.min(b.byte_end).saturating_sub(b.byte_start);
        if lo < hi {
            buf.extend_from_slice(&raw[lo..hi]);
        }
        at = b.byte_end;
    }
    String::from_utf8(buf).map_err(|_| Error::InvalidSpan {
        start,
        end,
        len: last.byte_end,
    })
}
