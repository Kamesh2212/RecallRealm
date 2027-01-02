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
    /// The words of 8 bytes or more taken out of the keyword index; [`scrub`] checks them.
    pub words: Vec<String>,
}

/// Deletes every version of source `identity` in `namespace`. Run [`finish`] with the result.
pub fn delete_source(conn: &Connection, namespace: &str, identity: &str) -> Result<Deleted> {
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let mut chunks: Vec<i64> = Vec::new();
    let mut words: Vec<String> = Vec::new();

    // Replaced chunks the append path already deleted but whose `unindex` job has not run can
    // no longer be traced to a source: flush them all first.
    let queued: Vec<i64> = {
        let mut st = tx.prepare("SELECT DISTINCT target_id FROM job WHERE kind = ?1")?;
        st.query_map([JOB_UNINDEX], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?
    };
    for &rowid in &queued {
        keyword::unindex_chunk_words(&tx, rowid, &mut words)?;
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
            keyword::unindex_chunk_words(&tx, rowid, &mut words)?;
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
    words.sort_unstable();
    words.dedup();
    Ok(Deleted {
        found,
        chunks,
        words,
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

/// Truncates the WAL, so the deleted text is gone from the files. The keyword tables use FTS5
/// `secure-delete`, which zeroes the postings of a deleted row in place, so no `optimize` is
/// needed. One trace can stay: the b-tree index `kw_idx` keeps the shortest prefix that tells a
/// leaf's first word from the last of the leaf before it, and a deleted word can be the source of
/// a long one. If a piece of 8 bytes or more of a deleted word in `words` is in `kw_idx` and no
/// live word starts with it, the index is rewritten (`optimize`). With `words` `None` (a
/// deletion a crash cut short: the words are unknown) it is always rewritten.
pub fn scrub(conn: &Connection, words: Option<&[String]>) -> Result<()> {
    if separator_leaks(conn, words)? {
        conn.execute("INSERT INTO kw(kw) VALUES ('optimize')", [])?;
    }
    conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))?;
    Ok(())
}

/// Whether `kw_idx` holds a piece (8 bytes or more) of a deleted word that no live word starts with.
fn separator_leaks(conn: &Connection, words: Option<&[String]>) -> Result<bool> {
    let Some(words) = words else {
        return Ok(true);
    };
    if words.is_empty() {
        return Ok(false);
    }
    let segids: Vec<i64> = conn
        .prepare("SELECT DISTINCT segid FROM kw_idx")?
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    let mut idx =
        conn.prepare("SELECT term FROM kw_idx WHERE segid = ?1 AND term >= ?2 AND term <= ?3")?;
    let mut live =
        conn.prepare("SELECT 1 FROM kw_instance WHERE term >= ?1 AND term < ?2 LIMIT 1")?;
    for w in words {
        let b = w.as_bytes();
        // Index terms carry a leading `0`: the main index, as opposed to a prefix index.
        let lo: Vec<u8> = std::iter::once(b'0')
            .chain(b[..8].iter().copied())
            .collect();
        let hi: Vec<u8> = std::iter::once(b'0').chain(b.iter().copied()).collect();
        for &seg in &segids {
            let terms: Vec<Vec<u8>> = idx
                .query_map(params![seg, lo, hi], |r| r.get(0))?
                .collect::<rusqlite::Result<_>>()?;
            for term in terms {
                let piece = &term[1..];
                if !b.starts_with(piece) {
                    continue;
                }
                let piece = String::from_utf8_lossy(piece).into_owned();
                let upper = format!("{piece}\u{10FFFF}");
                if live
                    .query_row(params![piece, upper], |_| Ok(()))
                    .optional()?
                    .is_none()
                {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}
