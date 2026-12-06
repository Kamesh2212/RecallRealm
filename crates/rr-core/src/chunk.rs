//! Chunker: groups adjacent spans into retrieval units sized for the embedding model.
//!
//! A chunk is a range of spans of one source. A span longer than the target is cut into pieces,
//! so a chunk also carries the byte range it covers. With the same settings the boundaries are
//! those of the reference recipe (`bench/rrbench/systems/recipe.py: chunk_parts`): pieces are
//! added while `size + len(piece) <= max` (each piece counting one extra for its line break),
//! and the text embedded is the pieces joined by `\n`.

use std::ops::Range;

use crate::normalise::{Span, time};

/// How chunk size is measured.
pub trait Measure {
    /// A name recorded with each chunk, so chunks made another way can be told apart.
    fn name(&self) -> String;
    /// Size of `text`.
    fn len(&self, text: &str) -> usize;
    /// Byte offsets cutting `text` into pieces of at most `max` (the last piece may be shorter).
    fn cuts(&self, text: &str, max: usize) -> Vec<usize>;
}

/// Size in Unicode scalar values (Python `len` of a `str`), as the reference recipe measures.
#[derive(Clone, Copy, Debug, Default)]
pub struct Chars;

impl Measure for Chars {
    fn name(&self) -> String {
        "chars".to_owned()
    }
    fn len(&self, text: &str) -> usize {
        text.chars().count()
    }
    fn cuts(&self, text: &str, max: usize) -> Vec<usize> {
        text.char_indices()
            .map(|(i, _)| i)
            .skip(max)
            .step_by(max)
            .collect()
    }
}

/// Chunker settings.
#[derive(Clone, Debug)]
pub struct Chunker<M: Measure = Chars> {
    /// Target size, in the measure's units.
    pub max: usize,
    /// Pieces from the end of one chunk repeated at the start of the next.
    pub overlap: usize,
    /// How size is measured.
    pub measure: M,
}

/// Version of the chunking rules; bump when boundaries change for the same settings.
pub const CHUNKER_VERSION: u32 = 1;

/// A retrieval unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// Indexes into the source's spans: first and last span the chunk touches.
    pub spans: Range<usize>,
    /// The pieces, as byte ranges of the normalised text, in order.
    pub pieces: Vec<Range<usize>>,
    /// Size in the measure's units, separators included.
    pub size: usize,
}

impl Chunk {
    /// Byte range of the normalised text the chunk covers.
    pub fn range(&self) -> Range<usize> {
        self.pieces[0].start..self.pieces[self.pieces.len() - 1].end
    }

    /// The text to embed: the pieces joined by line breaks, after an optional header.
    pub fn embed_text(&self, text: &str, header: &str) -> String {
        let mut out = header.to_owned();
        for (i, p) in self.pieces.iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            out.push_str(&text[p.clone()]);
        }
        out
    }
}

impl<M: Measure> Chunker<M> {
    /// The settings as recorded in `chunk.chunker`.
    pub fn describe(&self) -> String {
        format!(
            "v{CHUNKER_VERSION}:{}:max={}:overlap={}",
            self.measure.name(),
            self.max,
            self.overlap
        )
    }

    /// Chunks of a source's spans. Spans are expected in order (as normalisers produce them).
    pub fn chunk(&self, text: &str, spans: &[Span]) -> Vec<Chunk> {
        assert!(self.max > 0, "chunk size must be positive");
        // (span index, byte range, size) per piece
        let mut pieces: Vec<(usize, Range<usize>, usize)> = Vec::new();
        for (si, sp) in spans.iter().enumerate() {
            let s = &text[sp.start..sp.end];
            let mut start = 0;
            for cut in self.measure.cuts(s, self.max).into_iter().chain([s.len()]) {
                pieces.push((
                    si,
                    sp.start + start..sp.start + cut,
                    self.measure.len(&s[start..cut]),
                ));
                start = cut;
            }
        }
        let mut out = Vec::new();
        let mut cur: Vec<usize> = Vec::new();
        let mut size = 0;
        let emit = |cur: &[usize], out: &mut Vec<Chunk>| {
            let first = pieces[cur[0]].0;
            let last = pieces[cur[cur.len() - 1]].0;
            let size = cur.iter().map(|&i| pieces[i].2 + 1).sum::<usize>() - 1;
            out.push(Chunk {
                spans: first..last + 1,
                pieces: cur.iter().map(|&i| pieces[i].1.clone()).collect(),
                size,
            });
        };
        for i in 0..pieces.len() {
            let len = pieces[i].2;
            if !cur.is_empty() && size + len > self.max {
                emit(&cur, &mut out);
                // carry the last `overlap` pieces, as many as still fit with this one
                let mut keep = self.overlap.min(cur.len());
                loop {
                    size = cur[cur.len() - keep..]
                        .iter()
                        .map(|&j| pieces[j].2 + 1)
                        .sum();
                    if keep == 0 || size + len <= self.max {
                        break;
                    }
                    keep -= 1;
                }
                cur.drain(..cur.len() - keep);
            }
            cur.push(i);
            size += len + 1;
        }
        if !cur.is_empty() {
            emit(&cur, &mut out);
        }
        out
    }
}

/// The header prepended to a chunk before embedding (never stored): the source's date and its
/// named speakers, one line each. `user`, `assistant` and `?` are not names.
pub fn header(event_time: Option<i64>, spans: &[Span]) -> String {
    let mut named: Vec<&str> = Vec::new();
    for sp in spans {
        if let Some(s) = sp.speaker.as_deref()
            && !matches!(s, "user" | "assistant" | "?")
            && !named.contains(&s)
        {
            named.push(s);
        }
    }
    let mut out = String::new();
    if let Some(t) = event_time.and_then(time::format_date) {
        out.push_str(&format!("Date: {t}\n"));
    }
    if !named.is_empty() {
        out.push_str(&format!("Speakers: {}\n", named.join(", ")));
    }
    out
}
