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

use std::path::{Path, PathBuf};

use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};

pub use file::{FREE, VectorFile, purge_file};
pub use hnsw::{Hnsw, rescore};
pub use index::{Filter, Hit, Int8Index, VectorIndex, dot};

use crate::codec::Dictionary;
use crate::error::{Error, Result};
use crate::models::Embedder;
use crate::store::{now_ms, text};

/// Chunks embedded per batch (one inference batch set, one file write, one transaction).
pub const BATCH: usize = 64;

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
        sqlite_copy: bool,
    ) -> Result<Self> {
        let path = Self::path(dir, model_id);
        let file = match VectorFile::open(&path, model_id, dim) {
            Ok(f) => f,
            Err(Error::Corrupt(why)) => {
                let aside = path.with_extension(format!("rrv.corrupt-{}", now_ms()));
                tracing::warn!(%why, aside = %aside.display(), "vector file set aside; rebuilding");
                std::fs::rename(&path, &aside)?;
                VectorFile::open(&path, model_id, dim)?
            }
            Err(e) => return Err(e),
        };
        let mut v = Self {
            file,
            model_id,
            sqlite_copy,
        };
        if sqlite_copy {
            ensure_table(conn)?;
        }
        v.reconcile(conn)?;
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
            let hw = high_water(conn, self.model_id)?;
            let rows: Vec<(i64, i64, i64, i64, String)> = conn
                .prepare_cached(
                    "SELECT rowid, source_id, start, \"end\", chunker FROM chunk
                     WHERE rowid > ?1 ORDER BY rowid LIMIT ?2",
                )?
                .query_map(params![hw, BATCH as i64], |r| {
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
            let vecs = enc.encode(&refs)?;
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
        }
    }

    /// Removes the vectors of chunks `rowids` (from both copies); idempotent.
    pub fn remove(&mut self, conn: &Connection, rowids: &[i64]) -> Result<usize> {
        let n = self.file.remove(rowids)?;
        if self.sqlite_copy {
            let mut del =
                conn.prepare_cached("DELETE FROM vector WHERE model = ?1 AND chunk = ?2")?;
            for &r in rowids {
                del.execute(params![self.model_id, r])?;
            }
        }
        Ok(n)
    }

    /// Like [`Vectors::remove`], and rewrites the vector file without any trace of the removed
    /// (or any earlier) vectors, for deletion.
    pub fn purge(&mut self, conn: &Connection, rowids: &[i64]) -> Result<usize> {
        let n = self.file.purge(rowids)?;
        if self.sqlite_copy {
            let mut del =
                conn.prepare_cached("DELETE FROM vector WHERE model = ?1 AND chunk = ?2")?;
            for &r in rowids {
                del.execute(params![self.model_id, r])?;
            }
        }
        Ok(n)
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
