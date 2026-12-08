//! Deletion (#15, ADR-0012): removes a source, every version of it and everything derived from
//! it, in one transaction.
//!
//! The transaction drops the source rows (foreign keys cascade to versions, text blocks, the raw
//! file, spans, chunks and redactions, so `redaction.original` goes too), takes the chunks out of
//! the keyword index, cancels their jobs and records their rowids in `pending_vector_removal`.
//! The vector files are not part of the SQLite transaction: the caller removes the vectors
//! afterwards and clears the table; [`pending`] lets `Engine::open` finish a removal a crash cut
//! short. Last, [`scrub`] compacts the full-text index and truncates the WAL, so no trace of the
//! text stays in free pages, tombstoned index leaves or the log (`secure_delete` zeroes the
//! pages the delete frees).

use std::path::Path;

use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};

use super::ingest::JOB_UNINDEX;
use crate::error::Result;
use crate::keyword;
use crate::vectors;

/// What a deletion removed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Deleted {
    /// Whether the source existed.
    pub found: bool,
    /// Rowids of the chunks removed, plus those of replaced chunks whose removal was still queued.
    pub chunks: Vec<i64>,
}

/// Deletes every version of source `identity` in `namespace`. Run [`finish`] with the result.
pub fn delete_source(conn: &Connection, namespace: &str, identity: &str) -> Result<Deleted> {
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let mut chunks: Vec<i64> = Vec::new();

    // Replaced chunks the append path already deleted but whose `unindex` job has not run can
    // no longer be traced to a source: flush them all first.
    let queued: Vec<i64> = {
        let mut st = tx.prepare("SELECT DISTINCT target_id FROM job WHERE kind = ?1")?;
        st.query_map([JOB_UNINDEX], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?
    };
    for &rowid in &queued {
        keyword::unindex_chunk(&tx, rowid)?;
    }
    tx.execute("DELETE FROM job WHERE kind = ?1", [JOB_UNINDEX])?;
    chunks.extend(queued);

    let sources: Vec<i64> = {
        let mut st = tx.prepare("SELECT id FROM source WHERE namespace = ?1 AND identity = ?2")?;
        st.query_map(params![namespace, identity], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?
    };
    let found = !sources.is_empty();
    for id in &sources {
        let mut st = tx.prepare("SELECT rowid FROM chunk WHERE source_id = ?1")?;
        let rows: Vec<i64> = st
            .query_map([id], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        for &rowid in &rows {
            keyword::unindex_chunk(&tx, rowid)?;
            // At-least-once handlers tolerate a missing target, but a job nobody needs is noise.
            tx.execute("DELETE FROM job WHERE target_id = ?1", [rowid])?;
        }
        // Rows of an older version were retired by its rewrite; logging them again is harmless.
        super::ingest::retire(&tx, rows.iter().copied())?;
        chunks.extend(rows);
    }
    if found {
        // One statement, so the foreign keys (source_version.previous_source_id) hold at its end.
        let ids = sources
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        tx.execute(&format!("DELETE FROM source WHERE id IN ({ids})"), [])?;
    }
    chunks.sort_unstable();
    chunks.dedup();
    if let Some(&max) = chunks.last() {
        tx.execute(
            "INSERT INTO rowid_floor(name, floor) VALUES ('chunk', ?1)
             ON CONFLICT(name) DO UPDATE SET floor = max(floor, excluded.floor)",
            [max],
        )?;
        let mut ins =
            tx.prepare("INSERT OR IGNORE INTO pending_vector_removal(chunk) VALUES (?1)")?;
        for &rowid in &chunks {
            ins.execute([rowid])?;
        }
    }
    tx.commit()?;
    Ok(Deleted { found, chunks })
}

/// The chunks whose vectors a deletion has not removed yet.
pub fn pending(conn: &Connection) -> Result<Vec<i64>> {
    let mut st = conn.prepare("SELECT chunk FROM pending_vector_removal ORDER BY chunk")?;
    Ok(st
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?)
}

/// Marks the vectors of `chunks` as removed.
pub fn clear_pending(conn: &Connection, chunks: &[i64]) -> Result<()> {
    let mut st = conn.prepare_cached("DELETE FROM pending_vector_removal WHERE chunk = ?1")?;
    for &c in chunks {
        st.execute([c])?;
    }
    Ok(())
}

/// Purges `chunks` from every vector file in `dir` except those in `skip` (the engine's own, which
/// it purges through its open handles), and from the SQLite vector copy of any model. Deletes every
/// HNSW index file and resets their marks. Deletes every vector file set aside as corrupt and
/// every leftover `.rrv.purge` temp file whole: they are derived data, and a corrupt file cannot be
/// parsed reliably to purge single records. Needs no encoder, so a deletion can finish without an
/// embedder.
///
/// No `.rrv.purge` file is in flight here: one engine owns the store, and its own purges (which
/// run before this) have finished.
pub fn purge_vectors(conn: &Connection, dir: &Path, skip: &[&Path], chunks: &[i64]) -> Result<()> {
    let mut derived = 0usize;
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().is_some_and(|e| e == "rrv") && !skip.contains(&path.as_path()) {
            vectors::purge_file(&path, chunks)?;
        }
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
        let Some(name) = name else { continue };
        // An HNSW index keeps the codes of removed vectors in its buffer, so it cannot survive a
        // deletion: it is rebuilt from the (purged) vector file by the next catch-up.
        if name.ends_with(".rri") || name.ends_with(".rri.tmp") {
            std::fs::remove_file(&path)?;
        } else if name.ends_with(".rrv.purge") || vectors::aside_model(&name).is_some() {
            std::fs::remove_file(&path)?;
            derived += 1;
        }
    }
    if derived > 0 {
        tracing::info!(files = derived, "removed aside and purge-temp vector files");
    }
    conn.execute(
        "UPDATE index_state SET high_water = 0 WHERE name LIKE 'hnsw-%'",
        [],
    )?;
    let has_copy = conn
        .query_row(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'vector'",
            [],
            |_| Ok(()),
        )
        .optional()?
        .is_some();
    if has_copy {
        let mut del = conn.prepare_cached("DELETE FROM vector WHERE chunk = ?1")?;
        for &c in chunks {
            del.execute([c])?;
        }
    }
    Ok(())
}

/// Compacts the full-text indexes (contentless-delete only tombstones a row, and a leaf page can
/// still hold whole words) and truncates the WAL, so the deleted text is gone from the files.
pub fn scrub(conn: &Connection) -> Result<()> {
    conn.execute("INSERT INTO kw(kw) VALUES ('optimize')", [])?;
    conn.execute("INSERT INTO kw_code(kw_code) VALUES ('optimize')", [])?;
    conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))?;
    Ok(())
}
