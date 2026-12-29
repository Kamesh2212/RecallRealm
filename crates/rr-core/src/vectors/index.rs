//! Vector indexes (issue #20, ADR-0003): one trait, and exact search, the baseline every
//! approximate index (#21) is measured against and the fallback for small stores, selective
//! filters and an index that is missing or behind.
//!
//! Scores are dot products with the query; the engine's vectors are unit length, so they are
//! cosine similarities. Results are best first; equal scores order by chunk rowid, ascending,
//! so a search is deterministic. The filter is applied during the scan, never after it, so a
//! selective filter cannot leave fewer than `k` results while matches exist.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::OnceLock;

use half::slice::HalfFloatSliceExt;

use super::file::{FREE, VectorFile};
use crate::error::{Error, Result};

/// One search result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// Chunk rowid.
    pub rowid: i64,
    /// Similarity to the query (higher is closer).
    pub score: f32,
}

/// A predicate over chunk rowids: only chunks it accepts can be returned. `Sync`, because an
/// exact scan calls it from several threads.
pub type Filter<'a> = &'a (dyn Fn(i64) -> bool + Sync);

/// A store of vectors keyed by chunk rowid that can be searched.
pub trait VectorIndex {
    /// Dimensions per vector.
    fn dim(&self) -> usize;
    /// Live vectors.
    fn len(&self) -> usize;
    /// Whether there are no live vectors.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The highest chunk rowid the index has absorbed.
    fn high_water(&self) -> i64;
    /// Adds (or replaces) `(chunk rowid, chunker tag, vector)` items, then moves the high-water
    /// mark to `mark` if given.
    fn add(&mut self, items: &[(i64, u64, &[f32])], mark: Option<i64>) -> Result<()>;
    /// Removes the vectors of `rowids` that are present; returns how many.
    fn remove(&mut self, rowids: &[i64]) -> Result<usize>;
    /// The `k` best matches for `query` among the chunks `filter` accepts (all when `None`).
    fn search(&self, query: &[f32], k: usize, filter: Option<Filter<'_>>) -> Result<Vec<Hit>>;
}

/// Dot product, in 16 lanes so the compiler vectorises it.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (ac, ar) = a.as_chunks::<16>();
    let (bc, br) = b.as_chunks::<16>();
    let mut acc = [0f32; 16];
    for (x, y) in ac.iter().zip(bc) {
        for ((s, x), y) in acc.iter_mut().zip(x).zip(y) {
            *s += x * y;
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for (x, y) in ar.iter().zip(br) {
        sum += x * y;
    }
    sum
}

/// Best first: higher score, then lower rowid. Rowids are unique, so the order is total.
fn best_first(a: &Hit, b: &Hit) -> Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| a.rowid.cmp(&b.rowid))
}

/// The best `k` of what is pushed: hits gather in a buffer that is cut back to `k` when it
/// reaches `4 * k`, which costs less per push than a heap.
struct TopK {
    k: usize,
    buf: Vec<Hit>,
    /// The `k`-th best at the last cut: nothing behind it can make the top `k`.
    worst: Option<Hit>,
}

impl TopK {
    /// `k > 0`.
    fn new(k: usize) -> Self {
        Self {
            k,
            buf: Vec::new(),
            worst: None,
        }
    }

    #[inline]
    fn push(&mut self, rowid: i64, score: f32) {
        let hit = Hit { rowid, score };
        if self.worst.is_some_and(|w| best_first(&hit, &w).is_gt()) {
            return;
        }
        self.buf.push(hit);
        if self.buf.len() >= self.k.saturating_mul(4) {
            self.cut();
        }
    }

    /// Keeps the best `k`, in no particular order.
    fn cut(&mut self) {
        if self.buf.len() > self.k {
            self.buf.select_nth_unstable_by(self.k - 1, best_first);
            self.buf.truncate(self.k);
            self.worst = Some(self.buf[self.k - 1]);
        }
    }

    fn into_hits(mut self) -> Vec<Hit> {
        self.cut();
        self.buf.sort_unstable_by(best_first);
        self.buf
    }
}

pub(super) fn check_query(query: &[f32], dim: usize) -> Result<()> {
    if query.len() != dim {
        return Err(Error::Corrupt(format!(
            "query has {} dimensions, the index {dim}",
            query.len()
        )));
    }
    Ok(())
}

/// Exact search over f16 values: the vector file itself is the index, with no second copy.
impl VectorIndex for VectorFile {
    fn dim(&self) -> usize {
        VectorFile::dim(self)
    }
    fn len(&self) -> usize {
        VectorFile::len(self)
    }
    fn high_water(&self) -> i64 {
        VectorFile::high_water(self)
    }
    fn add(&mut self, items: &[(i64, u64, &[f32])], mark: Option<i64>) -> Result<()> {
        VectorFile::add(self, items, mark)
    }
    fn remove(&mut self, rowids: &[i64]) -> Result<usize> {
        VectorFile::remove(self, rowids)
    }
    fn search(&self, query: &[f32], k: usize, filter: Option<Filter<'_>>) -> Result<Vec<Hit>> {
        self.search_parts(query, k, filter, scan_threads(VectorFile::len(self), 0))
    }
}

/// Fewest live vectors each thread of an exact scan gets: below twice this, one thread.
const SLOTS_PER_THREAD: usize = 4000;
/// Most threads an exact scan uses when `vectors.search_threads` is 0.
const MAX_SCAN_THREADS: usize = 8;

/// Threads for an exact scan over `live` vectors: one per [`SLOTS_PER_THREAD`], at least one,
/// at most `max` (0: the smaller of [`MAX_SCAN_THREADS`] and the machine's parallelism).
pub fn scan_threads(live: usize, max: usize) -> usize {
    static CORES: OnceLock<usize> = OnceLock::new();
    let max = if max > 0 {
        max
    } else {
        *CORES.get_or_init(|| {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(MAX_SCAN_THREADS)
        })
    };
    (live / SLOTS_PER_THREAD).clamp(1, max)
}

impl VectorFile {
    /// Exact search with the slots split into `parts` contiguous ranges, each scanned on its own
    /// thread. The result is the same, bit for bit, for every `parts`.
    pub fn search_parts(
        &self,
        query: &[f32],
        k: usize,
        filter: Option<Filter<'_>>,
        parts: usize,
    ) -> Result<Vec<Hit>> {
        let dim = VectorFile::dim(self);
        check_query(query, dim)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let (data, owner) = self.slots();
        let scan = |start: usize, end: usize| {
            let mut top = TopK::new(k);
            let mut row = vec![0f32; dim];
            for (slot, &rowid) in (start..end).zip(&owner[start..end]) {
                if rowid == FREE || filter.is_some_and(|f| !f(rowid)) {
                    continue;
                }
                data[slot * dim..(slot + 1) * dim].convert_to_f32_slice(&mut row);
                top.push(rowid, dot(query, &row));
            }
            top
        };
        let per = owner.len().div_ceil(parts.max(1)).max(1);
        if per >= owner.len() {
            return Ok(scan(0, owner.len()).into_hits());
        }
        let top = std::thread::scope(|s| {
            let scan = &scan;
            let others: Vec<_> = (per..owner.len())
                .step_by(per)
                .map(|start| s.spawn(move || scan(start, (start + per).min(owner.len()))))
                .collect();
            // The first range runs here.
            let mut top = scan(0, per);
            for part in others {
                match part.join() {
                    Ok(part) => part.buf.iter().for_each(|h| top.push(h.rowid, h.score)),
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
            top
        });
        Ok(top.into_hits())
    }
}

/// Exact search over int8 codes (one scale per vector): a quarter of f32's memory, half of
/// f16's. For the footprint decision (#30); the f16 vector file stays the copy of record.
#[derive(Debug, Clone, Default)]
pub struct Int8Index {
    dim: usize,
    codes: Vec<i8>,
    scales: Vec<f32>,
    owner: Vec<i64>,
    slots: HashMap<i64, usize>,
    free: Vec<usize>,
    high_water: i64,
}

impl Int8Index {
    /// An empty index of `dim`-dimension vectors.
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            ..Self::default()
        }
    }

    /// Quantises every vector of `file`.
    pub fn from_file(file: &VectorFile) -> Self {
        let mut idx = Self::new(VectorFile::dim(file));
        let mut row = vec![0f32; idx.dim];
        for (rowid, _, h) in file.iter() {
            h.convert_to_f32_slice(&mut row);
            idx.put(rowid, &row);
        }
        idx.high_water = VectorFile::high_water(file);
        idx
    }

    fn put(&mut self, rowid: i64, v: &[f32]) {
        let max = v.iter().fold(0f32, |m, x| m.max(x.abs()));
        let scale = if max > 0.0 { max / 127.0 } else { 1.0 };
        let code = v
            .iter()
            .map(|x| (x / scale).round().clamp(-127.0, 127.0) as i8);
        let slot = match self.slots.get(&rowid).copied().or_else(|| self.free.pop()) {
            Some(slot) => {
                for (c, q) in self.codes[slot * self.dim..(slot + 1) * self.dim]
                    .iter_mut()
                    .zip(code)
                {
                    *c = q;
                }
                self.scales[slot] = scale;
                self.owner[slot] = rowid;
                slot
            }
            None => {
                self.codes.extend(code);
                self.scales.push(scale);
                self.owner.push(rowid);
                self.owner.len() - 1
            }
        };
        self.slots.insert(rowid, slot);
    }

    /// Bytes held by codes and scales.
    pub fn bytes(&self) -> usize {
        self.codes.len() + self.scales.len() * 4
    }
}

/// Dot product of f32 with int8 codes, in 16 lanes.
fn dot_i8(q: &[f32], c: &[i8]) -> f32 {
    let (qc, qr) = q.as_chunks::<16>();
    let (cc, cr) = c.as_chunks::<16>();
    let mut acc = [0f32; 16];
    for (x, y) in qc.iter().zip(cc) {
        for ((s, x), &y) in acc.iter_mut().zip(x).zip(y) {
            *s += x * f32::from(y);
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for (x, &y) in qr.iter().zip(cr) {
        sum += x * f32::from(y);
    }
    sum
}

impl VectorIndex for Int8Index {
    fn dim(&self) -> usize {
        self.dim
    }
    fn len(&self) -> usize {
        self.slots.len()
    }
    fn high_water(&self) -> i64 {
        self.high_water
    }
    fn add(&mut self, items: &[(i64, u64, &[f32])], mark: Option<i64>) -> Result<()> {
        for &(_, _, v) in items {
            check_query(v, self.dim)?;
        }
        for &(rowid, _, v) in items {
            self.put(rowid, v);
        }
        if let Some(m) = mark {
            self.high_water = self.high_water.max(m);
        }
        Ok(())
    }
    fn remove(&mut self, rowids: &[i64]) -> Result<usize> {
        let mut n = 0;
        for r in rowids {
            if let Some(slot) = self.slots.remove(r) {
                self.owner[slot] = FREE;
                self.free.push(slot);
                n += 1;
            }
        }
        Ok(n)
    }
    fn search(&self, query: &[f32], k: usize, filter: Option<Filter<'_>>) -> Result<Vec<Hit>> {
        check_query(query, self.dim)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let mut top = TopK::new(k);
        for (slot, &rowid) in self.owner.iter().enumerate() {
            if rowid == FREE || filter.is_some_and(|f| !f(rowid)) {
                continue;
            }
            let c = &self.codes[slot * self.dim..(slot + 1) * self.dim];
            top.push(rowid, dot_i8(query, c) * self.scales[slot]);
        }
        Ok(top.into_hits())
    }
}
