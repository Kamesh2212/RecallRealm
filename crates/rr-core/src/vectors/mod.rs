//! Vector storage and the embedding pass (issue #18, ADR-0003, ADR-0005).
//!
//! Vectors are derived data: every one can be rebuilt by embedding its chunk's text again.
//! - **One copy by default**: the per-model [`VectorFile`] next to `memory.db`.
//! - **Optional f16 copy in SQLite** (`vectors.sqlite_copy`): the `vector` table, written in the
//!   same transaction as the high-water mark, so a lost or damaged vector file is restored from
//!   it without running the model.
//!
//! Every vector is tagged with its model (one file per model id, and `vector.model`) and with
//! the chunker that cut its chunk ([`chunker_tag`] of `chunk.chunker`).
//!
//! **Embedding is a catch-up from a high-water mark**, not one outbox job per chunk: chunk
//! rowids only grow (ingest inserts new chunks before deleting old ones), so "every chunk above
//! the mark" is exactly the work left. Batches of [`BATCH`] chunks are embedded, made durable in
//! the file, and then the mark moves in SQLite. The same pass serves a new store, a crash, a lost
//! file and a model change (a new model id starts at mark 0). Removed chunks reach the vectors
//! through the existing `unindex` job.

mod file;
mod hnsw;
mod index;
mod state;

use std::path::{Path, PathBuf};

use half::slice::HalfFloatSliceExt;

use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};

pub use file::{FREE, VectorFile, purge_file};
pub use hnsw::{Hnsw, rescore};
pub use index::{Filter, Hit, Int8Index, VectorIndex, dot, scan_threads};
pub use state::{EmbedderState, aside_model, embedder_state, gc, set_embedder_state};

use crate::codec::Dictionary;
use crate::config::VectorStorage;
use crate::error::{Error, Result};
use crate::models::Embedder;
use crate::store::{now_ms, text};

/// Search list of a filtered HNSW search over a filter that keeps everything; a filter that keeps
/// less gets proportionally more (`FILTER_EXPANSION * live / accepted`), as the graph walk passes
/// more rejected chunks per accepted one. With a filter that follows the vectors' clusters (a
/// namespace, say) this keeps recall@100 at 0.993 or more at 40-100% (1M vectors). Recall of all
/// 400 candidates the engine asks for is lower on synthetic clusters (0.981 at 40-50%); on 120k
/// real vectors it is 0.996 or more.
const FILTER_EXPANSION: usize = 1280;

/// Chunks embedded per batch (one inference batch set, one file write, one transaction).
pub const BATCH: usize = 64;

/// The first batch embedded under a deadline, before the model's speed is known.
pub const PROBE: usize = 8;

/// Turns chunk texts into unit vectors. Implemented by the ONNX [`Embedder`]; tests use fakes.
pub trait Encoder {
    /// Output dimension.
    fn dim(&self) -> usize;
    /// One vector per text, in order.
    fn encode(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;
}

impl Encoder for Embedder {
    fn dim(&self) -> usize {
        Embedder::dim(self)
    }
    fn encode(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.passages(texts)
    }
}

/// A short, stable tag for a chunker description (`chunk.chunker`), stored with each vector.
pub fn chunker_tag(chunker: &str) -> u64 {
    let h = blake3::hash(chunker.as_bytes());
    u64::from_le_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"))
}

/// The highest chunk rowid in the store (0 when there are no chunks): a model whose vectors'
/// mark reached it has embedded every chunk.
pub fn chunk_high_water(conn: &Connection) -> Result<i64> {
    Ok(
        conn.query_row("SELECT coalesce(max(rowid), 0) FROM chunk", [], |r| {
            r.get(0)
        })?,
    )
}

/// The `index_state` name of a model's vectors.
pub fn state_name(model_id: i64) -> String {
    format!("vector:{model_id}")
}

/// The store's high-water mark for `model_id`'s vectors (0 when none).
pub fn high_water(conn: &Connection, model_id: i64) -> Result<i64> {
    Ok(conn
        .query_row(
            "SELECT high_water FROM index_state WHERE name = ?1",
            [state_name(model_id)],
            |r| r.get(0),
        )
        .optional()?
        .unwrap_or(0))
}

fn set_high_water(conn: &Connection, model_id: i64, hw: i64) -> Result<()> {
    conn.prepare_cached(
        "INSERT INTO index_state(name, high_water, updated_at) VALUES (?1, ?2, ?3)
         ON CONFLICT(name) DO UPDATE SET high_water = excluded.high_water,
                                         updated_at = excluded.updated_at",
    )?
    .execute(params![state_name(model_id), hw, now_ms()])?;
    Ok(())
}

/// Creates the optional f16 `vector` table (ADR-0003: only stores that enable it have it).
pub fn ensure_table(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS vector (
             model   INTEGER NOT NULL,
             chunk   INTEGER NOT NULL,          -- chunk rowid
             chunker INTEGER NOT NULL,          -- chunker_tag(chunk.chunker)
             v       BLOB    NOT NULL,          -- dim × f16, little-endian
             PRIMARY KEY (model, chunk)
         ) WITHOUT ROWID;",
    )?;
    Ok(())
}

fn f16_blob(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
        .collect()
}

fn from_blob(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| half::f16::from_le_bytes(c).to_f32())
        .collect()
}

/// One model's vectors in a store: the file, and the SQLite copy when enabled.
#[derive(Debug)]
pub struct Vectors {
    file: VectorFile,
    model_id: i64,
    sqlite_copy: bool,
    dir: PathBuf,
    hnsw: Hnsw,
    cfg: VectorStorage,
    /// Rows the HNSW index has absorbed by catch-up since this was opened.
    index_added: usize,
    /// Seconds per chunk of the last batch embedded under a deadline: sizes the next one.
    chunk_secs: Option<f64>,
}

/// How a search was answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// Exact scan of the vector file (no index yet, a small store, or a selective filter).
    Exact,
    /// HNSW candidates rescored with the f16 vectors, plus a scan of rows the index lacks.
    Hnsw,
}

/// What the HNSW index holds and has done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexStats {
    /// Vectors in the index.
    pub len: usize,
    /// The highest chunk rowid the index has absorbed.
    pub high_water: i64,
    /// Rows catch-up has added since the store was opened.
    pub added_since_open: usize,
    /// Additions and removals not yet saved.
    pub unsaved: usize,
}

impl Vectors {
    /// The vector file's path for `model_id` in store directory `dir`.
    pub fn path(dir: &Path, model_id: i64) -> PathBuf {
        dir.join(format!("vectors-{model_id}.rrv"))
    }

    /// Opens `model_id`'s vectors in store directory `dir` and reconciles them with the store:
    /// a damaged file is set aside and rebuilt; a file behind the store's mark is completed from
    /// the SQLite copy when there is one, otherwise the mark moves back so the next pass
    /// re-embeds what is missing.
    pub fn open(
        conn: &Connection,
        dir: &Path,
        model_id: i64,
        dim: usize,
        cfg: &VectorStorage,
    ) -> Result<Self> {
        let path = Self::path(dir, model_id);
        let file = match VectorFile::open(&path, model_id, dim) {
            Ok(f) => f,
            Err(Error::Corrupt(why)) => {
                // Keep at most one aside file per model: older ones are stale derived data (vectors
                // are rebuilt by re-embedding), and each one would be another copy to purge.
                for entry in std::fs::read_dir(dir)? {
                    let old = entry?.path();
                    let name = old.file_name().and_then(|n| n.to_str());
                    if name.and_then(aside_model) == Some(model_id) {
                        std::fs::remove_file(&old)?;
                    }
                }
                let aside = path.with_extension(format!("rrv.corrupt-{}", now_ms()));
                tracing::warn!(%why, aside = %aside.display(), "vector file set aside; rebuilding");
                std::fs::rename(&path, &aside)?;
                VectorFile::open(&path, model_id, dim)?
            }
            Err(e) => return Err(e),
        };
        let sqlite_copy = cfg.sqlite_copy;
        let mut v = Self {
            file,
            model_id,
            sqlite_copy,
            dir: dir.to_path_buf(),
            hnsw: Hnsw::open(conn, dir, model_id, dim)?,
            cfg: cfg.clone(),
            index_added: 0,
            chunk_secs: None,
        };
        if sqlite_copy {
            ensure_table(conn)?;
        }
        v.reconcile(conn)?;
        if v.hnsw.high_water() > v.file.high_water() {
            // The index is ahead of the vector file (the file was lost or rebuilt): it cannot be
            // trusted to hold what the file will hold, so it starts over.
            v.drop_index(conn)?;
        }
        Ok(v)
    }

    fn reconcile(&mut self, conn: &Connection) -> Result<()> {
        let db = high_water(conn, self.model_id)?;
        if self.sqlite_copy {
            // The copy may have been switched on after vectors were made: fill it from the file.
            let n: i64 = conn.query_row(
                "SELECT count(*) FROM vector WHERE model = ?1",
                [self.model_id],
                |r| r.get(0),
            )?;
            if n as usize != self.file.len() {
                let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
                {
                    let mut ins = tx.prepare_cached(
                        "INSERT OR IGNORE INTO vector(model, chunk, chunker, v)
                         SELECT ?1, ?2, ?3, ?4 WHERE EXISTS (SELECT 1 FROM chunk WHERE rowid = ?2)",
                    )?;
                    for (rowid, tag, h) in self.file.iter() {
                        let blob: Vec<u8> = h.iter().flat_map(|x| x.to_le_bytes()).collect();
                        ins.execute(params![self.model_id, rowid, tag as i64, blob])?;
                    }
                }
                tx.commit()?;
            }
        }
        let fhw = self.file.high_water();
        if fhw >= db {
            return Ok(());
        }
        if self.sqlite_copy {
            let rows: Vec<(i64, i64, Vec<u8>)> = conn
                .prepare(
                    "SELECT chunk, chunker, v FROM vector WHERE model = ?1 AND chunk > ?2
                     ORDER BY chunk",
                )?
                .query_map(params![self.model_id, fhw], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                })?
                .collect::<rusqlite::Result<_>>()?;
            let vecs: Vec<(i64, u64, Vec<f32>)> = rows
                .into_iter()
                .map(|(c, t, b)| (c, t as u64, from_blob(&b)))
                .collect();
            let items: Vec<(i64, u64, &[f32])> = vecs
                .iter()
                .map(|(c, t, v)| (*c, *t, v.as_slice()))
                .collect();
            self.file.add(&items, Some(db))?;
            tracing::info!(
                restored = items.len(),
                "vector file completed from the SQLite copy"
            );
        } else {
            set_high_water(conn, self.model_id, fhw)?;
            tracing::info!(
                from = fhw,
                to = db,
                "vector file behind the store; will re-embed"
            );
        }
        Ok(())
    }

    /// Embeds every chunk above the high-water mark with `enc`, in batches; returns how many
    /// chunks were embedded. Safe to interrupt at any point.
    pub fn catch_up(&mut self, conn: &Connection, enc: &dyn Encoder) -> Result<usize> {
        self.catch_up_budget(conn, enc, 0, None)
    }

    /// Like [`Vectors::catch_up`], embedding at most `budget` chunks (0: no limit) and stopping
    /// after the batch that ends at or past `deadline`. Under a deadline, batches are sized from
    /// the measured time per chunk to fit the time left (a probe of [`PROBE`] chunks first, then
    /// 1 to [`BATCH`]), so a slow model overruns the deadline by at most about one chunk's time
    /// rather than a whole batch's. Each batch moves the mark as usual; at least one batch runs
    /// when there is work.
    pub fn catch_up_budget(
        &mut self,
        conn: &Connection,
        enc: &dyn Encoder,
        budget: usize,
        deadline: Option<std::time::Instant>,
    ) -> Result<usize> {
        if enc.dim() != self.file.dim() {
            return Err(Error::Corrupt(format!(
                "encoder has {} dimensions, the vectors of model {} have {}",
                enc.dim(),
                self.model_id,
                self.file.dim()
            )));
        }
        let mut done = 0;
        loop {
            let fit = match (deadline, self.chunk_secs) {
                (None, _) => BATCH,
                (Some(_), None) => PROBE,
                (Some(d), Some(per)) => {
                    let left = d
                        .saturating_duration_since(std::time::Instant::now())
                        .as_secs_f64();
                    ((left / per.max(1e-6)) as usize).clamp(1, BATCH)
                }
            };
            let limit = match budget {
                0 => fit,
                b => fit.min(b - done),
            };
            if limit == 0 {
                return Ok(done);
            }
            let hw = high_water(conn, self.model_id)?;
            let rows: Vec<(i64, i64, i64, i64, String)> = conn
                .prepare_cached(
                    "SELECT rowid, source_id, start, \"end\", chunker FROM chunk
                     WHERE rowid > ?1 ORDER BY rowid LIMIT ?2",
                )?
                .query_map(params![hw, limit as i64], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
                })?
                .collect::<rusqlite::Result<_>>()?;
            let Some(last) = rows.last().map(|r| r.0) else {
                return Ok(done);
            };
            let texts: Vec<String> = rows
                .iter()
                .map(|&(_, source, start, end, _)| {
                    text::read_range(
                        conn,
                        source,
                        start as usize,
                        end as usize,
                        &Dictionary::None,
                    )
                })
                .collect::<Result<_>>()?;
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            let started = std::time::Instant::now();
            let vecs = enc.encode(&refs)?;
            if deadline.is_some() {
                self.chunk_secs = Some(started.elapsed().as_secs_f64() / rows.len() as f64);
            }
            if vecs.len() != rows.len() {
                return Err(Error::Corrupt(format!(
                    "encoder returned {} vectors for {} texts",
                    vecs.len(),
                    rows.len()
                )));
            }
            let items: Vec<(i64, u64, &[f32])> = rows
                .iter()
                .zip(&vecs)
                .map(|(r, v)| (r.0, chunker_tag(&r.4), v.as_slice()))
                .collect();
            // Durable in the file first; only then does the store's mark move past the batch.
            self.file.add(&items, Some(last))?;
            let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
            if self.sqlite_copy {
                let mut ins = tx.prepare_cached(
                    "INSERT OR REPLACE INTO vector(model, chunk, chunker, v)
                     SELECT ?1, ?2, ?3, ?4 WHERE EXISTS (SELECT 1 FROM chunk WHERE rowid = ?2)",
                )?;
                for &(rowid, tag, v) in &items {
                    ins.execute(params![self.model_id, rowid, tag as i64, f16_blob(v)])?;
                }
            }
            set_high_water(&tx, self.model_id, last)?;
            tx.commit()?;
            done += rows.len();
            if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                return Ok(done);
            }
        }
    }

    /// Removes the vectors of chunks `rowids` (from both copies and the HNSW index); idempotent.
    pub fn remove(&mut self, conn: &Connection, rowids: &[i64]) -> Result<usize> {
        let n = self.file.remove(rowids)?;
        self.hnsw.remove(rowids)?;
        if self.sqlite_copy {
            let mut del =
                conn.prepare_cached("DELETE FROM vector WHERE model = ?1 AND chunk = ?2")?;
            for &r in rowids {
                del.execute(params![self.model_id, r])?;
            }
        }
        Ok(n)
    }

    /// Like [`Vectors::remove`], and erases the removed (and any earlier, replaced or removed)
    /// vectors from the vector file in place, for deletion.
    pub fn purge(&mut self, conn: &Connection, rowids: &[i64]) -> Result<usize> {
        let n = self.file.purge(rowids)?;
        // The index keeps the codes of removed vectors in its buffer: it goes, and is rebuilt
        // from the vector file by the next catch-up.
        self.drop_index(conn)?;
        if self.sqlite_copy {
            let mut del =
                conn.prepare_cached("DELETE FROM vector WHERE model = ?1 AND chunk = ?2")?;
            for &r in rowids {
                del.execute(params![self.model_id, r])?;
            }
        }
        Ok(n)
    }

    /// Forgets the HNSW index: empties it, deletes its file and resets its mark. Search is exact
    /// until [`Vectors::index_catch_up`] has rebuilt it.
    pub fn drop_index(&mut self, conn: &Connection) -> Result<()> {
        self.hnsw.clear()?;
        hnsw::remove_if_exists(&Hnsw::path(&self.dir, self.model_id))?;
        Hnsw::store_mark(conn, self.model_id, 0)
    }

    /// Adds every vector above the HNSW index's mark to it (no embedding), saving as often as
    /// `vectors.hnsw_save_every` says; returns how many were added. Does nothing while the store
    /// has fewer than `vectors.hnsw_min` vectors. Safe to interrupt at any point.
    pub fn index_catch_up(&mut self, conn: &Connection) -> Result<usize> {
        self.index_catch_up_with(conn, &mut |_| {})
    }

    /// Like [`Vectors::index_catch_up`], calling `after_batch` with the rows added so far after
    /// each batch (and its save, when one was due). For tests that interrupt the pass.
    pub fn index_catch_up_with(
        &mut self,
        conn: &Connection,
        after_batch: &mut dyn FnMut(usize),
    ) -> Result<usize> {
        if self.file.len() < self.cfg.hnsw_min {
            return Ok(0);
        }
        let mark = self.hnsw.high_water();
        let target = self.file.high_water();
        let mut rows: Vec<(i64, u64, &[half::f16])> =
            self.file.iter().filter(|r| r.0 > mark).collect();
        rows.sort_unstable_by_key(|r| r.0);
        let batch = self.cfg.hnsw_save_every.max(1);
        let mut done = 0;
        let mut buf = Vec::new();
        for part in rows.chunks(batch) {
            buf.clear();
            buf.resize(part.len() * self.file.dim(), 0f32);
            for (row, (_, _, h)) in buf.chunks_exact_mut(self.file.dim()).zip(part) {
                h.convert_to_f32_slice(row);
            }
            let items: Vec<(i64, u64, &[f32])> = part
                .iter()
                .zip(buf.chunks_exact(self.file.dim()))
                .map(|(&(r, t, _), v)| (r, t, v))
                .collect();
            let last = part.last().map(|r| r.0);
            self.hnsw.add(&items, last)?;
            done += part.len();
            self.index_added += part.len();
            if self.hnsw.unsaved() >= self.cfg.hnsw_save_every {
                self.hnsw.save(conn, &self.dir, self.model_id)?;
            }
            after_batch(done);
        }
        self.hnsw.set_high_water(target);
        Ok(done)
    }

    /// Closing: saves the HNSW index only when enough changed to be worth rewriting the file
    /// (`vectors.hnsw_save_every / 10` unsaved changes, or no file yet). What is left unsaved is
    /// exact-scanned by search and caught up from the vector file on the next open, which needs
    /// no embedding.
    pub fn close_index(&mut self, conn: &Connection) -> Result<()> {
        let worth = self.hnsw.unsaved() >= (self.cfg.hnsw_save_every / 10).max(1);
        let no_file = !Hnsw::path(&self.dir, self.model_id).exists();
        if !self.hnsw.is_empty() && self.hnsw.unsaved() > 0 && (worth || no_file) {
            self.hnsw.save(conn, &self.dir, self.model_id)?;
        }
        Ok(())
    }

    /// Saves the HNSW index if anything changed since the last save.
    pub fn save_index(&mut self, conn: &Connection) -> Result<()> {
        if self.hnsw.unsaved() > 0 && !self.hnsw.is_empty() {
            self.hnsw.save(conn, &self.dir, self.model_id)?;
        }
        Ok(())
    }

    /// The `k` best chunks for `query`, best first; ties order by chunk rowid. `filter` is a
    /// predicate with the number of live vectors it accepts. Routes to exact search or to HNSW
    /// (see [`Route`]); a result never holds a rowid the vector file lacks, and the index being
    /// missing, behind or emptied costs speed, never results.
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        filter: Option<(Filter<'_>, usize)>,
    ) -> Result<Vec<Hit>> {
        Ok(self.search_routed(query, k, filter)?.0)
    }

    /// Like [`Vectors::search`], also saying which route answered.
    pub fn search_routed(
        &self,
        query: &[f32],
        k: usize,
        filter: Option<(Filter<'_>, usize)>,
    ) -> Result<(Vec<Hit>, Route)> {
        let live = self.file.len();
        let f = filter.map(|(f, _)| f);
        let exact = filter.is_some_and(|(_, n)| {
            n <= self.cfg.exact_max || (n as f64) < self.cfg.exact_share * live as f64
        });
        if k == 0 || self.hnsw.is_empty() || live < self.cfg.hnsw_min || exact {
            let threads = scan_threads(live, self.cfg.search_threads);
            return Ok((self.file.search_parts(query, k, f, threads)?, Route::Exact));
        }
        let accept = |r: i64| self.file.contains(r) && f.is_none_or(|f| f(r));
        let n = self.cfg.hnsw_oversample.max(1) * k;
        // A filter thins the graph walk, so it needs a long search list to keep recall.
        let expansion = match filter {
            Some((_, accepted)) => n
                .max(FILTER_EXPANSION.saturating_mul(live) / accepted.max(1))
                .min(live),
            None => n,
        };
        let mut ids = self.hnsw.candidates(query, n, expansion, accept)?;
        let mark = self.hnsw.high_water();
        if self.file.high_water() > mark {
            // Rows the index has not absorbed yet are scanned, not skipped.
            let (_, owner) = self.file.slots();
            ids.extend(
                owner
                    .iter()
                    .copied()
                    .filter(|&r| r > mark && r != FREE && accept(r)),
            );
        }
        ids.sort_unstable();
        ids.dedup();
        Ok((hnsw::rescore(&self.file, query, &ids, k), Route::Hnsw))
    }

    /// What the HNSW index holds.
    pub fn index_stats(&self) -> IndexStats {
        IndexStats {
            len: self.hnsw.len(),
            high_water: self.hnsw.high_water(),
            added_since_open: self.index_added,
            unsaved: self.hnsw.unsaved(),
        }
    }

    /// The vector file.
    pub fn file(&self) -> &VectorFile {
        &self.file
    }

    /// The model these vectors belong to.
    pub fn model_id(&self) -> i64 {
        self.model_id
    }

    /// Whether the SQLite copy is kept.
    pub fn sqlite_copy(&self) -> bool {
        self.sqlite_copy
    }
}
