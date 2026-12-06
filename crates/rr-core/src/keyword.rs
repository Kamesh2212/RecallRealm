//! Keyword search (ADR-0004): a contentless FTS5 index scored with BM25.
//!
//! The engine tokenises text itself (lowercase, diacritics removed, runs of word characters and
//! `_`) and inserts the tokens joined by spaces into a contentless FTS5 table, so the index
//! holds tokens and positions only and a row is deleted by chunk rowid without its text. BM25 is
//! computed here from the index postings, with `k1`, `b` and the stop list taken from
//! [`config::Keyword`]; collection statistics are kept per namespace, so one namespace's
//! documents do not change another's scores.
//!
//! Chunks of code sources are also indexed as trigrams of their raw text, for substring search
//! of identifiers ([`search_code`]).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock};

use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

use crate::codec::Dictionary;
use crate::config;
use crate::error::Result;
use crate::jobs::{Handler, Handlers, Job, Outcome};
use crate::store::ingest::{JOB_INDEX, JOB_UNINDEX};
use crate::store::text;

/// Common English function words, left out of queries and document lengths when
/// [`config::Keyword::stop_words`] is on (the reference recipe's list).
pub const STOP_WORDS: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "for", "with", "by",
    "from", "is", "are", "was", "were", "be", "been", "being", "i", "you", "he", "she", "it", "we",
    "they", "me", "him", "her", "us", "them", "my", "your", "his", "its", "our", "their", "this",
    "that", "these", "those", "do", "does", "did", "have", "has", "had", "not", "no", "so", "as",
    "what", "which", "who", "whom", "when", "where", "why", "how", "can", "could", "would",
    "should", "will", "just", "about", "than", "then", "there", "here",
];

static STOP: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| STOP_WORDS.iter().copied().collect());

/// Whether `token` is a stop word.
pub fn is_stop(token: &str) -> bool {
    STOP.contains(token)
}

/// The tokens of `text`: lowercase, without diacritics, runs of letters, digits and `_`.
pub fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.nfd().filter(|&c| !is_combining_mark(c)) {
        if c.is_alphanumeric() || c == '_' {
            cur.extend(c.to_lowercase());
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Adds chunk `rowid` to the index. Returns false if the chunk no longer exists or is already
/// indexed (a chunk's text never changes, so indexing is idempotent).
pub fn index_chunk(conn: &Connection, rowid: i64) -> Result<bool> {
    let row: Option<(i64, i64, i64, String, String)> = conn
        .query_row(
            "SELECT c.source_id, c.start, c.\"end\", s.namespace, s.kind
             FROM chunk c JOIN source s ON s.id = c.source_id WHERE c.rowid = ?1",
            [rowid],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
        )
        .optional()?;
    let Some((source, start, end, ns, kind)) = row else {
        return Ok(false);
    };
    let indexed = conn
        .query_row("SELECT 1 FROM kw_doc WHERE rowid = ?1", [rowid], |_| Ok(()))
        .optional()?
        .is_some();
    if indexed {
        return Ok(false);
    }
    let text = text::read_range(
        conn,
        source,
        start as usize,
        end as usize,
        &Dictionary::None,
    )?;
    let toks = tokens(&text);
    let len = toks.len() as i64;
    let len_content = toks.iter().filter(|t| !is_stop(t)).count() as i64;
    conn.prepare_cached("INSERT INTO kw(rowid, body) VALUES (?1, ?2)")?
        .execute(params![rowid, toks.join(" ")])?;
    conn.prepare_cached(
        "INSERT INTO kw_doc(rowid, namespace, len, len_content) VALUES (?1, ?2, ?3, ?4)",
    )?
    .execute(params![rowid, ns, len, len_content])?;
    conn.prepare_cached(
        "INSERT INTO kw_stat(namespace, docs, len, len_content) VALUES (?1, 1, ?2, ?3)
         ON CONFLICT(namespace) DO UPDATE SET
             docs = docs + 1, len = len + excluded.len, len_content = len_content + excluded.len_content",
    )?
    .execute(params![ns, len, len_content])?;
    if kind == "code" {
        conn.prepare_cached("INSERT INTO kw_code(rowid, body) VALUES (?1, ?2)")?
            .execute(params![rowid, text])?;
    }
    Ok(true)
}

/// Removes chunk `rowid` from the index; needs no text. Returns false if it was not indexed.
pub fn unindex_chunk(conn: &Connection, rowid: i64) -> Result<bool> {
    let row: Option<(String, i64, i64)> = conn
        .query_row(
            "SELECT namespace, len, len_content FROM kw_doc WHERE rowid = ?1",
            [rowid],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .optional()?;
    let Some((ns, len, len_content)) = row else {
        return Ok(false);
    };
    conn.prepare_cached("DELETE FROM kw WHERE rowid = ?1")?
        .execute([rowid])?;
    conn.prepare_cached("DELETE FROM kw_code WHERE rowid = ?1")?
        .execute([rowid])?;
    conn.prepare_cached("DELETE FROM kw_doc WHERE rowid = ?1")?
        .execute([rowid])?;
    conn.prepare_cached(
        "UPDATE kw_stat SET docs = docs - 1, len = len - ?2, len_content = len_content - ?3
         WHERE namespace = ?1",
    )?
    .execute(params![ns, len, len_content])?;
    conn.prepare_cached("DELETE FROM kw_stat WHERE namespace = ?1 AND docs <= 0")?
        .execute([&ns])?;
    Ok(true)
}

/// BM25 inverse document frequency (the reference recipe's form, always positive).
fn idf(docs: f64, df: f64) -> f64 {
    ((docs - df + 0.5) / (df + 0.5) + 1.0).ln()
}

/// The best `k` chunks of namespace `ns` for `query` by BM25, as (chunk rowid, score), best
/// first; ties go to the lower rowid.
pub fn search(
    conn: &Connection,
    ns: &str,
    query: &str,
    k: usize,
    p: &config::Keyword,
) -> Result<Vec<(i64, f64)>> {
    let stat: Option<(i64, i64, i64)> = conn
        .prepare_cached("SELECT docs, len, len_content FROM kw_stat WHERE namespace = ?1")?
        .query_row([ns], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .optional()?;
    let Some((docs, len, len_content)) = stat else {
        return Ok(Vec::new());
    };
    let total = if p.stop_words { len_content } else { len };
    let avg = if docs > 0 && total > 0 {
        total as f64 / docs as f64
    } else {
        1.0
    };
    let mut terms: Vec<String> = tokens(query)
        .into_iter()
        .filter(|t| !(p.stop_words && is_stop(t)))
        .collect();
    terms.sort();
    terms.dedup();
    let dl_col = if p.stop_words {
        "d.len_content"
    } else {
        "d.len"
    };
    let mut postings = conn.prepare_cached(&format!(
        "SELECT i.doc, count(*), {dl_col} FROM kw_instance i JOIN kw_doc d ON d.rowid = i.doc
         WHERE i.term = ?1 AND d.namespace = ?2 GROUP BY i.doc"
    ))?;
    let mut scores: HashMap<i64, f64> = HashMap::new();
    for t in &terms {
        let rows: Vec<(i64, i64, i64)> = postings
            .query_map(params![t, ns], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<rusqlite::Result<_>>()?;
        if rows.is_empty() {
            continue;
        }
        let w = idf(docs as f64, rows.len() as f64);
        for (doc, f, dl) in rows {
            let f = f as f64;
            let norm = p.k1 * (1.0 - p.b + p.b * dl as f64 / avg);
            *scores.entry(doc).or_default() += w * f * (p.k1 + 1.0) / (f + norm);
        }
    }
    Ok(top_k(scores, k))
}

fn top_k(scores: HashMap<i64, f64>, k: usize) -> Vec<(i64, f64)> {
    let mut v: Vec<(i64, f64)> = scores.into_iter().collect();
    let by = |a: &(i64, f64), b: &(i64, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if v.len() > k && k > 0 {
        v.select_nth_unstable_by(k - 1, by);
        v.truncate(k);
    }
    v.sort_by(by);
    v.truncate(k);
    v
}

/// Chunks of code sources in `ns` whose raw text contains `needle` (case-insensitive, at
/// least 3 characters), best first by FTS5's BM25 over trigrams.
pub fn search_code(conn: &Connection, ns: &str, needle: &str, k: usize) -> Result<Vec<(i64, f64)>> {
    if needle.chars().count() < 3 {
        return Ok(Vec::new());
    }
    let phrase = format!("\"{}\"", needle.replace('"', "\"\""));
    let mut st = conn.prepare_cached(
        "SELECT c.rowid, -bm25(kw_code) FROM kw_code c JOIN kw_doc d ON d.rowid = c.rowid
         WHERE kw_code MATCH ?1 AND d.namespace = ?2 ORDER BY bm25(kw_code) LIMIT ?3",
    )?;
    let out = st
        .query_map(params![phrase, ns, k as i64], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })?
        .collect::<rusqlite::Result<_>>()?;
    Ok(out)
}

/// Runs `op` on each job of a batch in one transaction; if the batch fails, each job alone.
fn run_batch(
    conn: &Connection,
    jobs: &[Job],
    op: fn(&Connection, i64) -> Result<bool>,
) -> Vec<Outcome> {
    let all = || -> Result<()> {
        let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
        for j in jobs {
            op(&tx, j.target_id)?;
        }
        tx.commit()?;
        Ok(())
    };
    if all().is_ok() {
        return jobs.iter().map(|_| Ok(())).collect();
    }
    jobs.iter()
        .map(|j| {
            let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)
                .map_err(|e| e.to_string())?;
            op(&tx, j.target_id).map_err(|e| e.to_string())?;
            tx.commit().map_err(|e| e.to_string())
        })
        .collect()
}

struct IndexJob;
impl Handler for IndexJob {
    fn run(&self, conn: &Connection, jobs: &[Job]) -> Vec<Outcome> {
        run_batch(conn, jobs, index_chunk)
    }
}

struct UnindexJob;
impl Handler for UnindexJob {
    fn run(&self, conn: &Connection, jobs: &[Job]) -> Vec<Outcome> {
        run_batch(conn, jobs, unindex_chunk)
    }
}

/// Job handlers that keep the keyword index in step with the chunks.
pub fn handlers() -> Handlers {
    let mut h: Handlers = Handlers::new();
    h.insert(JOB_INDEX.to_owned(), Arc::new(IndexJob));
    h.insert(JOB_UNINDEX.to_owned(), Arc::new(UnindexJob));
    h
}
