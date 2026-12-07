//! The HNSW index (issue #21, ADR-0003): approximate search over int8 codes, built on usearch.
//!
//! On disk (`hnsw-<model id>.rri`, next to the `.rrv` file): a 32-byte header, then usearch's
//! own serialisation.
//!
//! ```text
//! header  "RRHNSW01" | model id i64 | dim u32 | high-water i64 | check u32     (32 bytes)
//! body    usearch `save_to_buffer` bytes
//! ```
//!
//! The check is the start of the BLAKE3 hash of the first 28 header bytes and the body. A save
//! writes `<name>.tmp`, syncs it and renames it over the file, then records the same mark in
//! SQLite (`index_state` row `hnsw-<model id>`). On open the mark is the smaller of the two; a
//! file that fails any check is deleted and the index starts empty at mark 0.
//!
//! The index is derived data and never the source of truth: the [`VectorFile`] is. Every search
//! rescores the candidates with the file's f16 vectors and drops any rowid the file no longer
//! holds, so a stale index can cost recall, never correctness (see `Vectors::search`).

use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, OptionalExtension, params};

use usearch::{Index, IndexOptions, MetricKind, ScalarKind, new_index};

use super::file::VectorFile;
use super::index::{Filter, Hit, VectorIndex, check_query, dot};
use crate::error::{Error, Result};
use crate::store::now_ms;

/// Graph connectivity (M).
const CONNECTIVITY: usize = 16;
/// Candidate list size while building.
const EXPANSION_ADD: usize = 128;
/// Smallest candidate list size while searching.
pub const MIN_EXPANSION_SEARCH: usize = 128;
/// Adds in one `add` call above this many run on several threads.
const PARALLEL_FROM: usize = 2048;

const MAGIC: &[u8; 8] = b"RRHNSW01";
const HEADER: usize = 32;

/// Deletes `path` if it exists.
pub(super) fn remove_if_exists(path: &Path) -> Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

fn ux(e: impl fmt::Display) -> Error {
    Error::Corrupt(format!("hnsw index: {e}"))
}

/// An HNSW index over int8 codes of unit vectors, keyed by chunk rowid.
pub struct Hnsw {
    index: Index,
    dim: usize,
    high_water: i64,
    /// Adds and removals since the last save.
    unsaved: usize,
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
            unsaved: 0,
        })
    }

    /// The index file's path for `model_id` in store directory `dir`.
    pub fn path(dir: &Path, model_id: i64) -> PathBuf {
        dir.join(format!("hnsw-{model_id}.rri"))
    }

    /// The `index_state` name of a model's HNSW mark.
    pub fn state_name(model_id: i64) -> String {
        format!("hnsw-{model_id}")
    }

    /// The mark recorded in SQLite for `model_id`'s index (0 when none).
    pub fn stored_mark(conn: &Connection, model_id: i64) -> Result<i64> {
        Ok(conn
            .query_row(
                "SELECT high_water FROM index_state WHERE name = ?1",
                [Self::state_name(model_id)],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0))
    }

    /// Records `mark` as `model_id`'s index mark in SQLite.
    pub fn store_mark(conn: &Connection, model_id: i64, mark: i64) -> Result<()> {
        conn.prepare_cached(
            "INSERT INTO index_state(name, high_water, updated_at) VALUES (?1, ?2, ?3)
             ON CONFLICT(name) DO UPDATE SET high_water = excluded.high_water,
                                             updated_at = excluded.updated_at",
        )?
        .execute(params![Self::state_name(model_id), mark, now_ms()])?;
        Ok(())
    }

    /// Opens `model_id`'s index in `dir`, ready to catch up from [`VectorIndex::high_water`]:
    /// the file's mark or SQLite's, whichever is lower. A missing file gives an empty index; a
    /// file that is damaged, for another model or dimension, or that usearch cannot load is
    /// deleted (it is only a cache of the vector file) and also gives an empty index.
    pub fn open(conn: &Connection, dir: &Path, model_id: i64, dim: usize) -> Result<Self> {
        let path = Self::path(dir, model_id);
        let mut h = match Self::load(&path, model_id, dim) {
            Ok(Some(h)) => h,
            Ok(None) => Self::new(dim)?,
            Err(why) => {
                tracing::warn!(%why, file = %path.display(), "hnsw index dropped; rebuilding from the vector file");
                remove_if_exists(&path)?;
                Self::new(dim)?
            }
        };
        h.high_water = h.high_water.min(Self::stored_mark(conn, model_id)?);
        Ok(h)
    }

    /// Loads the index file at `path`; `None` when there is none.
    pub fn load(path: &Path, model_id: i64, dim: usize) -> Result<Option<Self>> {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let bad = |why: &str| Error::Corrupt(format!("{}: {why}", path.display()));
        if bytes.len() < HEADER || &bytes[..8] != MAGIC {
            return Err(bad("not an hnsw index file"));
        }
        if bytes[8..16] != model_id.to_le_bytes() || bytes[16..20] != (dim as u32).to_le_bytes() {
            return Err(bad("built for another model or dimension"));
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(&bytes[..28]).update(&bytes[HEADER..]);
        if hasher.finalize().as_bytes()[..4] != bytes[28..32] {
            return Err(bad("check failed"));
        }
        let mut h = Self::new(dim)?;
        h.index.load_from_buffer(&bytes[HEADER..]).map_err(ux)?;
        if h.index.dimensions() != dim {
            return Err(bad("dimension mismatch inside the index"));
        }
        h.high_water = i64::from_le_bytes(bytes[20..28].try_into().expect("8 bytes"));
        Ok(Some(h))
    }

    /// Writes the index to `dir` (temporary file, sync, rename over the old one) and records its
    /// mark in SQLite.
    pub fn save(&mut self, conn: &Connection, dir: &Path, model_id: i64) -> Result<()> {
        let path = Self::path(dir, model_id);
        let mut bytes = vec![0u8; HEADER + self.index.serialized_length()];
        self.index
            .save_to_buffer(&mut bytes[HEADER..])
            .map_err(ux)?;
        bytes[..8].copy_from_slice(MAGIC);
        bytes[8..16].copy_from_slice(&model_id.to_le_bytes());
        bytes[16..20].copy_from_slice(&(self.dim as u32).to_le_bytes());
        bytes[20..28].copy_from_slice(&self.high_water.to_le_bytes());
        let mut hasher = blake3::Hasher::new();
        hasher.update(&bytes[..28]).update(&bytes[HEADER..]);
        let check: [u8; 4] = hasher.finalize().as_bytes()[..4]
            .try_into()
            .expect("4 bytes");
        bytes[28..32].copy_from_slice(&check);
        let tmp = path.with_extension("rri.tmp");
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, &path)?;
        Self::store_mark(conn, model_id, self.high_water)?;
        self.unsaved = 0;
        Ok(())
    }

    /// Adds and removals since the last save or load.
    pub fn unsaved(&self) -> usize {
        self.unsaved
    }

    /// Empties the index (the vectors stay in the [`VectorFile`]) and sets its mark to 0.
    pub fn clear(&mut self) -> Result<()> {
        self.index.reset().map_err(ux)?;
        self.high_water = 0;
        self.unsaved = 0;
        Ok(())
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
        expansion: usize,
        accept: impl Fn(i64) -> bool,
    ) -> Result<Vec<i64>> {
        check_query(query, self.dim)?;
        if n == 0 || self.index.size() == 0 {
            return Ok(Vec::new());
        }
        self.index
            .change_expansion_search(expansion.max(MIN_EXPANSION_SEARCH));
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
        self.unsaved += items.len();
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
        self.unsaved += n;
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
