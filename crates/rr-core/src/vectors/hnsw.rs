//! The HNSW index (issue #21, ADR-0003): approximate search over int8 codes, built on usearch.
//!
//! The index is derived data and never the source of truth: the [`VectorFile`] is. Every search
//! rescores the candidates with the file's f16 vectors and drops any rowid the file no longer
//! holds, so a stale index can cost recall, never correctness (see `Vectors::search`).

use std::fmt;

use usearch::{Index, IndexOptions, MetricKind, ScalarKind, new_index};

use super::file::VectorFile;
use super::index::{Filter, Hit, VectorIndex, check_query, dot};
use crate::error::{Error, Result};

/// Graph connectivity (M).
const CONNECTIVITY: usize = 16;
/// Candidate list size while building.
const EXPANSION_ADD: usize = 128;
/// Smallest candidate list size while searching.
pub const MIN_EXPANSION_SEARCH: usize = 128;
/// Adds in one `add` call above this many run on several threads.
const PARALLEL_FROM: usize = 2048;

fn ux(e: impl fmt::Display) -> Error {
    Error::Corrupt(format!("hnsw index: {e}"))
}

/// An HNSW index over int8 codes of unit vectors, keyed by chunk rowid.
pub struct Hnsw {
    index: Index,
    dim: usize,
    high_water: i64,
}

impl fmt::Debug for Hnsw {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Hnsw")
            .field("dim", &self.dim)
            .field("len", &self.index.size())
            .field("high_water", &self.high_water)
            .finish()
    }
}

fn key(rowid: i64) -> u64 {
    debug_assert!(rowid >= 0, "chunk rowids are never negative");
    rowid as u64
}

impl Hnsw {
    /// An empty index of `dim`-dimension vectors.
    pub fn new(dim: usize) -> Result<Self> {
        let index = new_index(&IndexOptions {
            dimensions: dim,
            metric: MetricKind::IP,
            quantization: ScalarKind::I8,
            connectivity: CONNECTIVITY,
            expansion_add: EXPANSION_ADD,
            expansion_search: MIN_EXPANSION_SEARCH,
            multi: false,
        })
        .map_err(ux)?;
        Ok(Self {
            index,
            dim,
            high_water: 0,
        })
    }

    /// Bytes the index holds in memory.
    pub fn memory_usage(&self) -> usize {
        self.index.memory_usage()
    }

    /// Whether chunk `rowid` is in the index.
    pub fn contains(&self, rowid: i64) -> bool {
        rowid >= 0 && self.index.contains(key(rowid))
    }

    /// Moves the high-water mark (never backwards).
    pub fn set_high_water(&mut self, mark: i64) {
        self.high_water = self.high_water.max(mark);
    }

    fn reserve(&self, extra: usize) -> Result<()> {
        let need = self.index.size() + extra;
        if need > self.index.capacity() {
            self.index
                .reserve(need.max(self.index.capacity() * 2).max(1024))
                .map_err(ux)?;
        }
        Ok(())
    }

    fn put(&self, rowid: i64, v: &[f32]) -> Result<()> {
        let k = key(rowid);
        if self.index.contains(k) {
            self.index.remove(k).map_err(ux)?;
        }
        self.index.add(k, v).map_err(ux)
    }

    /// Up to `n` candidate rowids nearest to `query` among those `accept` allows, best first by
    /// the index's own (int8) distance. `expansion` is the search's candidate list size.
    pub fn candidates(
        &self,
        query: &[f32],
        n: usize,
        accept: impl Fn(i64) -> bool,
    ) -> Result<Vec<i64>> {
        check_query(query, self.dim)?;
        if n == 0 || self.index.size() == 0 {
            return Ok(Vec::new());
        }
        self.index
            .change_expansion_search(n.max(MIN_EXPANSION_SEARCH));
        let m = self
            .index
            .filtered_search(query, n, |k| accept(k as i64))
            .map_err(ux)?;
        Ok(m.keys.into_iter().map(|k| k as i64).collect())
    }
}

/// Scores `rowids` with the f16 vectors of `file` and keeps the best `k`; rowids `file` does not
/// hold are dropped. Ties order by rowid, as in exact search.
pub fn rescore(file: &VectorFile, query: &[f32], rowids: &[i64], k: usize) -> Vec<Hit> {
    let mut hits: Vec<Hit> = rowids
        .iter()
        .filter_map(|&r| {
            file.get(r).map(|(_, v)| Hit {
                rowid: r,
                score: dot(query, &v),
            })
        })
        .collect();
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.rowid.cmp(&b.rowid)));
    hits.truncate(k);
    hits
}

impl VectorIndex for Hnsw {
    fn dim(&self) -> usize {
        self.dim
    }
    fn len(&self) -> usize {
        self.index.size()
    }
    fn high_water(&self) -> i64 {
        self.high_water
    }
    /// Adds items (replacing any with the same rowid, so replaying a batch is harmless), on
    /// several threads for a large batch.
    fn add(&mut self, items: &[(i64, u64, &[f32])], mark: Option<i64>) -> Result<()> {
        for &(r, _, v) in items {
            check_query(v, self.dim)?;
            if r < 0 {
                return Err(Error::Corrupt(format!("negative chunk rowid {r}")));
            }
        }
        self.reserve(items.len())?;
        if items.len() < PARALLEL_FROM {
            for &(r, _, v) in items {
                self.put(r, v)?;
            }
        } else {
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
            let per = items.len().div_ceil(threads);
            let this = &*self;
            std::thread::scope(|s| {
                let handles: Vec<_> = items
                    .chunks(per)
                    .map(|part| {
                        s.spawn(move || -> Result<()> {
                            part.iter().try_for_each(|&(r, _, v)| this.put(r, v))
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .try_for_each(|h| h.join().expect("hnsw add thread panicked"))
            })?;
        }
        if let Some(m) = mark {
            self.set_high_water(m);
        }
        Ok(())
    }
    fn remove(&mut self, rowids: &[i64]) -> Result<usize> {
        let mut n = 0;
        for &r in rowids {
            if self.contains(r) {
                self.index.remove(key(r)).map_err(ux)?;
                n += 1;
            }
        }
        Ok(n)
    }
    /// The index's own answer: scores are `1 − distance` over int8 codes, so approximate.
    fn search(&self, query: &[f32], k: usize, filter: Option<Filter<'_>>) -> Result<Vec<Hit>> {
        check_query(query, self.dim)?;
        if k == 0 || self.index.size() == 0 {
            return Ok(Vec::new());
        }
        self.index
            .change_expansion_search(k.max(MIN_EXPANSION_SEARCH));
        let m = match filter {
            Some(f) => self.index.filtered_search(query, k, |x| f(x as i64)),
            None => self.index.search(query, k),
        }
        .map_err(ux)?;
        Ok(m.keys
            .iter()
            .zip(&m.distances)
            .map(|(&k, &d)| Hit {
                rowid: k as i64,
                score: 1.0 - d,
            })
            .collect())
    }
}
