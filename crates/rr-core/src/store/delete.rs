//! Deletion (#15, ADR-0012): removes a source, every version of it and everything derived from
//! it, in one transaction.
//!
//! The transaction drops the source rows (foreign keys cascade to versions, text blocks, the raw
//! file, spans, chunks and redactions, so `redaction.original` goes too), takes the chunks out of
//! the keyword index, cancels their jobs and records their rowids in `pending_vector_removal`.
//! The vector files are not part of the SQLite transaction: the caller removes the vectors
//! afterwards and clears the table; [`pending`] lets `Engine::open` finish a removal a crash cut
//! short. Last, [`scrub`] truncates the WAL (and rewrites the keyword index only if a separator of a
//! deleted word could stay), so no trace of the text stays in free pages, index leaves or the log:
//! `secure_delete` zeroes the pages the delete frees and FTS5 `secure-delete` the postings it
//! removes.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};

use super::ingest::JOB_UNINDEX;
use crate::error::{Error, Result};
use crate::keyword;
use crate::vectors;

/// What a deletion removed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Deleted {
    /// Whether the source existed.
    pub found: bool,
    /// Rowids of the chunks removed, plus those of replaced chunks whose removal was still queued.
    pub chunks: Vec<i64>,
    /// What was taken out of the keyword tables that [`scrub`] checks.
    pub removed: keyword::Removed,
}

/// Deletes every version of source `identity` in `namespace`. Run [`finish`] with the result.
pub fn delete_source(conn: &Connection, namespace: &str, identity: &str) -> Result<Deleted> {
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let mut chunks: Vec<i64> = Vec::new();
    let mut removed = keyword::Removed::default();

    // Replaced chunks the append path already deleted but whose `unindex` job has not run can
    // no longer be traced to a source: flush them all first.
    let queued: Vec<i64> = {
        let mut st = tx.prepare("SELECT DISTINCT target_id FROM job WHERE kind = ?1")?;
        st.query_map([JOB_UNINDEX], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?
    };
    for &rowid in &queued {
        keyword::unindex_chunk_words(&tx, rowid, &mut removed)?;
    }
    tx.execute("DELETE FROM job WHERE kind = ?1", [JOB_UNINDEX])?;
    tx.execute("DELETE FROM chunk_unindex", [])?;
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
            keyword::unindex_chunk_words(&tx, rowid, &mut removed)?;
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
    removed.tidy();
    Ok(Deleted {
        found,
        chunks,
        removed,
    })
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

/// What one [`scrub`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Scrubbed {
    /// Separators moved in place.
    pub repaired: u64,
    /// Keyword tables rewritten (two segments, `optimize`).
    pub rewritten: u64,
}

/// Separators repaired in place and keyword tables rewritten by every [`scrub`], since the process
/// began. For the `scale` example only: tests that run in parallel must use what [`scrub`] returns.
static REPAIRED: AtomicU64 = AtomicU64::new(0);
static REWRITTEN: AtomicU64 = AtomicU64::new(0);

/// `(separators repaired, tables rewritten)` by every [`scrub`] of this process. For measuring.
#[doc(hidden)]
pub fn counters() -> (u64, u64) {
    (
        REPAIRED.load(Ordering::Relaxed),
        REWRITTEN.load(Ordering::Relaxed),
    )
}

/// Removes the last trace of the deleted keyword text, then truncates the WAL.
///
/// The keyword tables use FTS5 `secure-delete`, which zeroes the postings of a deleted row in
/// place. What stays is in the b-tree index of each table (`kw_idx`, `kw_code_idx`): a leaf's
/// first term is kept as the shortest prefix that tells it from the last term of the leaf before,
/// and a deleted word can be the source of a long one. For each piece of 8 bytes or more of what
/// `removed` lists that is still there and that no live term starts with, the separator is moved
/// in place to the first live term after it (valid: no live term lies between). If there is none,
/// or it would cross the next separator, the table is rewritten (`optimize` of two segments: a
/// one-segment index is left alone by `optimize`). With `removed` `None` (a deletion a crash cut
/// short: what was removed is unknown) both tables are rewritten. Everything runs in one
/// transaction before the checkpoint; a piece that is still there afterwards is an error.
pub fn scrub(conn: &Connection, removed: Option<&keyword::Removed>) -> Result<Scrubbed> {
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    tx.execute_batch(
        "CREATE VIRTUAL TABLE IF NOT EXISTS temp.rr_kw_v USING fts5vocab(main, kw, row);
         CREATE VIRTUAL TABLE IF NOT EXISTS temp.rr_code_v USING fts5vocab(main, kw_code, row);",
    )?;
    let kw = removed.map(|r| r.words.as_slice());
    let code = removed.map(|r| r.grams.as_slice());
    let mut did = Scrubbed::default();
    let done = repair(&tx, "kw", "kw_idx", "rr_kw_v", kw, &mut did)
        .and_then(|()| repair(&tx, "kw_code", "kw_code_idx", "rr_code_v", code, &mut did));
    tx.execute_batch("DROP TABLE IF EXISTS temp.rr_kw_v; DROP TABLE IF EXISTS temp.rr_code_v;")?;
    done?;
    tx.commit()?;
    checkpoint(conn)?;
    Ok(did)
}

/// Truncates the WAL.
pub fn checkpoint(conn: &Connection) -> Result<()> {
    conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))?;
    Ok(())
}

/// A separator row that keeps a piece of a deleted term: `(segid, term with its leading 0)`.
type Leak = (i64, Vec<u8>);

fn repair(
    tx: &Connection,
    table: &str,
    idx: &str,
    vocab: &str,
    pieces: Option<&[Vec<u8>]>,
    did: &mut Scrubbed,
) -> Result<()> {
    let Some(pieces) = pieces else {
        did.rewritten += 1;
        return rewrite(tx, table);
    };
    if pieces.is_empty() {
        return Ok(());
    }
    let leaks = find_leaks(tx, idx, vocab, pieces)?;
    let mut need_rewrite = false;
    for (seg, term) in &leaks {
        if move_separator(tx, idx, vocab, *seg, term)? {
            did.repaired += 1;
        } else {
            need_rewrite = true;
        }
    }
    if need_rewrite {
        rewrite(tx, table)?;
        did.rewritten += 1;
    }
    if !leaks.is_empty() && !find_leaks(tx, idx, vocab, pieces)?.is_empty() {
        return Err(Error::Corrupt(format!(
            "{table}: a separator of deleted text is still in {idx}"
        )));
    }
    Ok(())
}

/// The index rows that keep a piece of 8 bytes or more of a term in `pieces` that no live term
/// starts with.
fn find_leaks(
    tx: &Connection,
    idx: &str,
    vocab: &str,
    pieces: &[Vec<u8>],
) -> Result<BTreeSet<Leak>> {
    let segids: Vec<i64> = tx
        .prepare(&format!("SELECT DISTINCT segid FROM {idx}"))?
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    let mut rows = tx.prepare(&format!(
        "SELECT CAST(term AS BLOB) FROM {idx} WHERE segid = ?1 AND term >= ?2 AND term <= ?3"
    ))?;
    let mut live = tx.prepare(&format!(
        "SELECT CAST(term AS BLOB) FROM {vocab} WHERE term >= CAST(?1 AS TEXT) ORDER BY term LIMIT 1"
    ))?;
    let mut out = BTreeSet::new();
    for w in pieces.iter().filter(|w| w.len() >= 8) {
        // Index terms carry a leading `0`: the main index, as opposed to a prefix index.
        let lo: Vec<u8> = std::iter::once(b'0')
            .chain(w[..8].iter().copied())
            .collect();
        let hi: Vec<u8> = std::iter::once(b'0').chain(w.iter().copied()).collect();
        for &seg in &segids {
            let terms: Vec<Vec<u8>> = rows
                .query_map(params![seg, lo, hi], |r| r.get(0))?
                .collect::<rusqlite::Result<_>>()?;
            for term in terms {
                let piece = &term[1..];
                if !w.starts_with(piece) {
                    continue;
                }
                let next: Option<Vec<u8>> = live.query_row([piece], |r| r.get(0)).optional()?;
                if !next.is_some_and(|n| n.starts_with(piece)) {
                    out.insert((seg, term));
                }
            }
        }
    }
    Ok(out)
}

/// Replaces the separator `term` of segment `seg` by the first live term at or after it, if that
/// stays between the row's neighbours. Returns whether it did.
fn move_separator(tx: &Connection, idx: &str, vocab: &str, seg: i64, term: &[u8]) -> Result<bool> {
    let first: Option<Vec<u8>> = tx
        .query_row(
            &format!(
                "SELECT CAST(term AS BLOB) FROM {vocab} WHERE term >= CAST(?1 AS TEXT) ORDER BY term LIMIT 1"
            ),
            [&term[1..]],
            |r| r.get(0),
        )
        .optional()?;
    let Some(first) = first else {
        return Ok(false);
    };
    let new: Vec<u8> = std::iter::once(b'0').chain(first).collect();
    let next: Option<Vec<u8>> = tx
        .query_row(
            &format!(
                "SELECT CAST(term AS BLOB) FROM {idx} WHERE segid = ?1 AND term > ?2 ORDER BY term LIMIT 1"
            ),
            params![seg, term],
            |r| r.get(0),
        )
        .optional()?;
    if new.as_slice() <= term || next.is_some_and(|n| new >= n) {
        return Ok(false);
    }
    let n = tx.execute(
        &format!("UPDATE {idx} SET term = ?3 WHERE segid = ?1 AND term = ?2"),
        params![seg, term, new],
    )?;
    REPAIRED.fetch_add(n as u64, Ordering::Relaxed);
    Ok(n == 1)
}

/// Rewrites every segment of `table`: a dummy row makes a second segment, so `optimize` (which
/// leaves an index of one segment alone) merges and rewrites all of it; the row is then deleted.
fn rewrite(tx: &Connection, table: &str) -> Result<()> {
    const DUMMY: i64 = 1 << 62; // no chunk rowid is this large
    tx.execute(
        &format!("INSERT INTO {table}(rowid, body) VALUES (?1, 'aaa')"),
        [DUMMY],
    )?;
    tx.execute(
        &format!("INSERT INTO {table}({table}) VALUES ('optimize')"),
        [],
    )?;
    tx.execute(
        &format!("INSERT INTO {table}({table}, rowid, body) VALUES ('delete', ?1, 'aaa')"),
        [DUMMY],
    )?;
    REWRITTEN.fetch_add(1, Ordering::Relaxed);
    Ok(())
}
