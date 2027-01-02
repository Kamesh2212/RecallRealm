//! The write path (ADR-0008, ADR-0009, design §6): one transaction per source writes its
//! version, text blocks, spans, chunks and the jobs that index them.
//!
//! Sources are append-only logs. Ingesting a source again with the same identity:
//! - same text: nothing is written;
//! - the stored text is a prefix of the new text: only the new spans are added, the text's tail
//!   block is re-encoded and the last chunk is replaced (greedy chunking never changes a closed
//!   chunk, so the chunks equal those of ingesting the whole text at once);
//! - anything else: a new version is written and linked to the previous one, which stays.

use std::collections::BTreeMap;

use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};

use super::{now_ms, text};
use crate::chunk::{Chunk, Chunker, Measure};
use crate::codec::{self, Dictionary};
use crate::error::Result;
use crate::id::{ChunkId, ContentHash, Namespace, PrefixHasher, SpanId};
use crate::normalise::Source;
use crate::redact::Redaction;

/// Job kind: add a chunk to the keyword and vector indexes.
pub const JOB_INDEX: &str = "index";
/// Job kind: remove a replaced chunk from the indexes.
pub const JOB_UNINDEX: &str = "unindex";

/// What an ingest did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// A new source.
    Created,
    /// New text appended to the stored version.
    Appended,
    /// Same text as stored; nothing written.
    Unchanged,
    /// The text was rewritten; a new version was written.
    NewVersion,
}

/// Result of [`ingest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ingested {
    /// Row of the source version written to (or found).
    pub source_id: i64,
    /// Its version.
    pub version: u32,
    /// What happened.
    pub outcome: Outcome,
    /// Spans written.
    pub spans_added: usize,
    /// Chunks written.
    pub chunks_added: usize,
    /// Chunks replaced (removed) by an append.
    pub chunks_removed: usize,
}

struct Latest {
    id: i64,
    version: u32,
    sha256: Vec<u8>,
    length: usize,
}

/// Ingests one normalised source into namespace `ns`, atomically.
pub fn ingest<M: Measure>(
    conn: &Connection,
    ns: &Namespace,
    src: &Source,
    chunker: &Chunker<M>,
    dict: &Dictionary,
) -> Result<Ingested> {
    ingest_redacted(conn, ns, src, &[], chunker, dict)
}

/// [`ingest`] for a source whose secrets were masked (`redact::redact`): also records where.
pub fn ingest_redacted<M: Measure>(
    conn: &Connection,
    ns: &Namespace,
    src: &Source,
    redactions: &[Redaction],
    chunker: &Chunker<M>,
    dict: &Dictionary,
) -> Result<Ingested> {
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let sha = codec::sha256(&src.text);
    let latest = tx
        .query_row(
            "SELECT id, version, sha256, length FROM source
             WHERE namespace = ?1 AND identity = ?2 ORDER BY version DESC LIMIT 1",
            params![ns.as_str(), src.identity],
            |r| {
                Ok(Latest {
                    id: r.get(0)?,
                    version: r.get(1)?,
                    sha256: r.get(2)?,
                    length: r.get::<_, i64>(3)? as usize,
                })
            },
        )
        .optional()?;
    let done = match latest {
        None => create(&tx, ns, src, &sha, 1, None, chunker, dict)?,
        Some(l) if l.sha256 == sha[..] => {
            return Ok(Ingested {
                source_id: l.id,
                version: l.version,
                outcome: Outcome::Unchanged,
                spans_added: 0,
                chunks_added: 0,
                chunks_removed: 0,
            });
        }
        Some(l) if extends(&tx, &l, src)? => {
            put_redactions(&tx, l.id, redactions.iter().filter(|r| r.start >= l.length))?;
            append(&tx, ns, src, &sha, &l, chunker, dict)?
        }
        Some(l) => create(&tx, ns, src, &sha, l.version + 1, Some(l.id), chunker, dict)?,
    };
    if done.outcome != Outcome::Appended {
        put_redactions(&tx, done.source_id, redactions.iter())?;
    }
    tx.commit()?;
    Ok(done)
}

/// Whether `src` is the stored version plus more: same text up to the stored length, the same
/// number of spans inside it and no span crossing its end.
fn extends(conn: &Connection, l: &Latest, src: &Source) -> Result<bool> {
    let t = &src.text;
    if l.length >= t.len()
        || !t.is_char_boundary(l.length)
        || codec::sha256(&t[..l.length])[..] != l.sha256[..]
    {
        return Ok(false);
    }
    let stored: i64 = conn.query_row(
        "SELECT count(*) FROM span WHERE source_id = ?1",
        [l.id],
        |r| r.get(0),
    )?;
    let inside = src.spans.iter().take_while(|s| s.end <= l.length).count();
    let crossing = src.spans.get(inside).is_some_and(|s| s.start < l.length);
    Ok(inside as i64 == stored && !crossing)
}

#[allow(clippy::too_many_arguments)]
fn create<M: Measure>(
    tx: &Connection,
    ns: &Namespace,
    src: &Source,
    sha: &[u8; 32],
    version: u32,
    previous: Option<i64>,
    chunker: &Chunker<M>,
    dict: &Dictionary,
) -> Result<Ingested> {
    let recorded = now_ms();
    tx.execute(
        "INSERT INTO source(namespace, identity, version, kind, sha256, length, created_at, recorded_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            ns.as_str(),
            src.identity,
            version,
            src.kind.as_str(),
            &sha[..],
            src.text.len() as i64,
            src.created_at,
            recorded
        ],
    )?;
    let id = tx.last_insert_rowid();
    if let Some(prev) = previous {
        tx.execute(
            "INSERT INTO source_version(source_id, previous_source_id, reason) VALUES (?1, ?2, 'rewrite')",
            params![id, prev],
        )?;
        // The previous version's chunks stay as evidence (ADR-0002) but leave search, in this
        // transaction, so a crash never leaves both versions live.
        tx.execute(
            "INSERT INTO chunk_retired(chunk) SELECT rowid FROM chunk WHERE source_id = ?1 ORDER BY rowid",
            [prev],
        )?;
        prune_retired(tx)?;
    }
    if let Some(raw) = &src.raw {
        text::put_raw(tx, id, raw)?;
    }
    text::put_text(tx, id, &src.text, dict)?;
    let chunks = chunker.chunk(&src.text, &src.spans);
    let ends = src
        .spans
        .iter()
        .map(|s| s.end)
        .chain(chunks.iter().map(|c| c.range().end));
    let hashes = Prefixes::new(src, version, ends);
    let span_rows = put_spans(tx, ns, src, id, 0, &hashes)?;
    put_chunks(
        tx,
        ns,
        id,
        &chunks,
        &span_rows,
        &chunker.describe(),
        &hashes,
        recorded,
    )?;
    Ok(Ingested {
        source_id: id,
        version,
        outcome: if previous.is_some() {
            Outcome::NewVersion
        } else {
            Outcome::Created
        },
        spans_added: src.spans.len(),
        chunks_added: chunks.len(),
        chunks_removed: 0,
    })
}

#[allow(clippy::too_many_arguments)]
fn append<M: Measure>(
    tx: &Connection,
    ns: &Namespace,
    src: &Source,
    sha: &[u8; 32],
    l: &Latest,
    chunker: &Chunker<M>,
    dict: &Dictionary,
) -> Result<Ingested> {
    text::append_text(tx, l.id, &src.text, dict)?;
    tx.execute(
        "UPDATE source SET sha256 = ?2, length = ?3 WHERE id = ?1",
        params![l.id, &sha[..], src.text.len() as i64],
    )?;
    let first_new = src.spans.iter().take_while(|s| s.end <= l.length).count();
    let chunks = chunker.chunk(&src.text, &src.spans);
    let mut span_rows: Vec<i64> = {
        let mut stmt =
            tx.prepare_cached("SELECT rowid FROM span WHERE source_id = ?1 ORDER BY seq")?;
        stmt.query_map([l.id], |r| r.get(0))?
            .collect::<std::result::Result<_, _>>()?
    };

    // Chunks: keep the stored ones the new chunking reproduces, replace the rest.
    let stored: Vec<(i64, usize, usize)> = {
        let mut stmt = tx.prepare_cached(
            "SELECT rowid, start, \"end\" FROM chunk WHERE source_id = ?1 ORDER BY start, rowid",
        )?;
        stmt.query_map([l.id], |r| {
            Ok((
                r.get(0)?,
                r.get::<_, i64>(1)? as usize,
                r.get::<_, i64>(2)? as usize,
            ))
        })?
        .collect::<std::result::Result<_, _>>()?
    };
    let keep = stored
        .iter()
        .zip(&chunks)
        .take_while(|((_, s, e), c)| c.range() == (*s..*e))
        .count();
    let ends = src.spans[first_new..]
        .iter()
        .map(|s| s.end)
        .chain(chunks[keep..].iter().map(|c| c.range().end));
    let hashes = Prefixes::new(src, l.version, ends);
    span_rows.extend(put_spans(tx, ns, src, l.id, first_new, &hashes)?);
    // Insert the new chunks before deleting the old ones, so rowids keep growing and an index
    // never sees a rowid reused.
    put_chunks(
        tx,
        ns,
        l.id,
        &chunks[keep..],
        &span_rows,
        &chunker.describe(),
        &hashes,
        now_ms(),
    )?;
    for &(rowid, start, end) in &stored[keep..] {
        // The `unindex` job needs the text the chunk was indexed from: keep its range.
        tx.execute(
            "INSERT OR REPLACE INTO chunk_unindex(chunk, source_id, start, \"end\") VALUES (?1, ?2, ?3, ?4)",
            params![rowid, l.id, start as i64, end as i64],
        )?;
        tx.execute(
            "DELETE FROM job WHERE kind = ?1 AND target_id = ?2 AND state = 'pending'",
            params![JOB_INDEX, rowid],
        )?;
        tx.execute("DELETE FROM chunk WHERE rowid = ?1", [rowid])?;
        add_job(tx, JOB_UNINDEX, rowid)?;
    }
    retire(tx, stored[keep..].iter().map(|&(rowid, _, _)| rowid))?;
    Ok(Ingested {
        source_id: l.id,
        version: l.version,
        outcome: Outcome::Appended,
        spans_added: src.spans.len() - first_new,
        chunks_added: chunks.len() - keep,
        chunks_removed: stored.len() - keep,
    })
}

/// Prefix hashes of a source's text at every offset an id needs, computed in one pass.
struct Prefixes(BTreeMap<usize, ContentHash>);

impl Prefixes {
    fn new(src: &Source, version: u32, ends: impl IntoIterator<Item = usize>) -> Self {
        let ends: std::collections::BTreeSet<usize> = ends.into_iter().collect();
        let mut hasher = PrefixHasher::new(&src.identity, version);
        Self(
            ends.into_iter()
                .map(|e| (e, hasher.at(&src.text, e)))
                .collect(),
        )
    }

    fn get(&self, end: usize) -> &ContentHash {
        &self.0[&end]
    }
}

/// Writes spans `from..` of `src`; returns their rowids.
fn put_spans(
    tx: &Connection,
    ns: &Namespace,
    src: &Source,
    source_id: i64,
    from: usize,
    hashes: &Prefixes,
) -> Result<Vec<i64>> {
    let mut stmt = tx.prepare_cached(
        "INSERT INTO span(id, source_id, start, \"end\", role, speaker, seq, event_time, line_start, line_end, external_id)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
    )?;
    let mut rows = Vec::with_capacity(src.spans.len() - from);
    for (seq, s) in src.spans.iter().enumerate().skip(from) {
        let id = SpanId::derive(ns, hashes.get(s.end), s.end, s.start, s.end)?;
        stmt.execute(params![
            &id.as_bytes()[..],
            source_id,
            s.start as i64,
            s.end as i64,
            s.role,
            s.speaker,
            seq as i64,
            s.event_time,
            s.line_start,
            s.line_end,
            s.external_id
        ])?;
        rows.push(tx.last_insert_rowid());
    }
    Ok(rows)
}

/// Writes `chunks` and an index job for each.
#[allow(clippy::too_many_arguments)]
fn put_chunks(
    tx: &Connection,
    ns: &Namespace,
    source_id: i64,
    chunks: &[Chunk],
    span_rows: &[i64],
    chunker: &str,
    hashes: &Prefixes,
    recorded: i64,
) -> Result<()> {
    // Explicit rowids, past every rowid ever used (see `rowid_floor`).
    let first: i64 = tx.query_row(
        "SELECT max(coalesce((SELECT max(rowid) FROM chunk), 0),
                    coalesce((SELECT floor FROM rowid_floor WHERE name = 'chunk'), 0)) + 1",
        [],
        |r| r.get(0),
    )?;
    let mut stmt = tx.prepare_cached(
        "INSERT INTO chunk(rowid, id, source_id, span_first, span_last, token_count, chunker, start, \"end\", recorded_at)
         VALUES (?9, ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?10)",
    )?;
    for (i, c) in chunks.iter().enumerate() {
        let next = first + i as i64;
        let r = c.range();
        let id = ChunkId::derive(ns, hashes.get(r.end), chunker, r.start, r.end);
        stmt.execute(params![
            &id.as_bytes()[..],
            source_id,
            span_rows[c.spans.start],
            span_rows[c.spans.end - 1],
            c.size as i64,
            chunker,
            r.start as i64,
            r.end as i64,
            next,
            recorded
        ])?;
        add_job(tx, JOB_INDEX, next)?;
    }
    Ok(())
}

fn put_redactions<'r>(
    tx: &Connection,
    source_id: i64,
    rs: impl Iterator<Item = &'r Redaction>,
) -> Result<()> {
    let mut stmt = tx.prepare_cached(
        "INSERT INTO redaction(source_id, start, \"end\", kind, original) VALUES (?1, ?2, ?3, ?4, ?5)",
    )?;
    for r in rs {
        stmt.execute(params![
            source_id,
            r.start as i64,
            r.end as i64,
            r.kind,
            r.original
        ])?;
    }
    Ok(())
}

/// Rows of `chunk_retired` kept by [`prune_retired`]; a reader further behind reloads in full.
pub(crate) const RETIRED_KEEP: i64 = 100_000;

/// Logs `chunks` as gone from search (`chunk_retired`), then prunes the log. Call in the
/// transaction that removes or supersedes them.
pub(crate) fn retire(tx: &Connection, chunks: impl IntoIterator<Item = i64>) -> Result<()> {
    let mut any = false;
    {
        let mut st = tx.prepare_cached("INSERT INTO chunk_retired(chunk) VALUES (?1)")?;
        for c in chunks {
            st.execute([c])?;
            any = true;
        }
    }
    if any {
        prune_retired(tx)?;
    }
    Ok(())
}

/// Keeps the newest [`RETIRED_KEEP`] rows of `chunk_retired`. Seqs are contiguous (only a prefix is
/// ever pruned), so the size is `max - min + 1`, two lookups on the primary key.
fn prune_retired(tx: &Connection) -> Result<()> {
    let (lo, hi): (Option<i64>, Option<i64>) =
        tx.query_row("SELECT min(seq), max(seq) FROM chunk_retired", [], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })?;
    if let (Some(lo), Some(hi)) = (lo, hi)
        && hi - lo + 1 > RETIRED_KEEP
    {
        tx.execute(
            "DELETE FROM chunk_retired WHERE seq <= ?1",
            [hi - RETIRED_KEEP],
        )?;
    }
    Ok(())
}

fn add_job(tx: &Connection, kind: &str, target: i64) -> Result<()> {
    tx.prepare_cached("INSERT INTO job(kind, target_id, created_at) VALUES (?1, ?2, ?3)")?
        .execute(params![kind, target, now_ms()])?;
    Ok(())
}
