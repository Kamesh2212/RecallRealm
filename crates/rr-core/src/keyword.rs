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
use crate::error::{Error, Result};
use crate::jobs::{Handler, Handlers, Job, Outcome};
use crate::postings::{self, Reader};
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

/// Where a chunk's indexed text is stored, and what it was indexed as.
struct Placed {
    source: i64,
    start: i64,
    end: i64,
    ns: String,
    kind: String,
}

/// Finds chunk `rowid`: in `chunk`, or (a replaced chunk whose `unindex` has not run) in
/// `chunk_unindex`. `None` if neither has it.
fn place(conn: &Connection, rowid: i64) -> Result<Option<Placed>> {
    let row = |r: &rusqlite::Row<'_>| {
        Ok(Placed {
            source: r.get(0)?,
            start: r.get(1)?,
            end: r.get(2)?,
            ns: r.get(3)?,
            kind: r.get(4)?,
        })
    };
    let live = conn
        .query_row(
            "SELECT c.source_id, c.start, c.\"end\", s.namespace, s.kind
             FROM chunk c JOIN source s ON s.id = c.source_id WHERE c.rowid = ?1",
            [rowid],
            row,
        )
        .optional()?;
    if live.is_some() {
        return Ok(live);
    }
    Ok(conn
        .query_row(
            "SELECT u.source_id, u.start, u.\"end\", s.namespace, s.kind
             FROM chunk_unindex u JOIN source s ON s.id = u.source_id WHERE u.chunk = ?1",
            [rowid],
            row,
        )
        .optional()?)
}

/// The text a chunk is indexed from, and its tokens: one function for adding and deleting, because
/// a delete from a plain contentless table must be given exactly what was added.
fn indexed_text(conn: &Connection, p: &Placed) -> Result<(String, Vec<String>)> {
    let text = text::read_range(
        conn,
        p.source,
        p.start as usize,
        p.end as usize,
        &Dictionary::None,
    )?;
    let toks = tokens(&text);
    Ok((text, toks))
}

/// Adds chunk `rowid` to the index. Returns false if the chunk no longer exists or is already
/// indexed (a chunk's text never changes, so indexing is idempotent).
pub fn index_chunk(conn: &Connection, rowid: i64) -> Result<bool> {
    let row: Option<Placed> = conn
        .query_row(
            "SELECT c.source_id, c.start, c.\"end\", s.namespace, s.kind
             FROM chunk c JOIN source s ON s.id = c.source_id WHERE c.rowid = ?1",
            [rowid],
            |r| {
                Ok(Placed {
                    source: r.get(0)?,
                    start: r.get(1)?,
                    end: r.get(2)?,
                    ns: r.get(3)?,
                    kind: r.get(4)?,
                })
            },
        )
        .optional()?;
    let Some(p) = row else {
        return Ok(false);
    };
    let indexed = conn
        .query_row("SELECT 1 FROM kw_doc WHERE rowid = ?1", [rowid], |_| Ok(()))
        .optional()?
        .is_some();
    if indexed {
        return Ok(false);
    }
    let (text, toks) = indexed_text(conn, &p)?;
    let ns = &p.ns;
    let len = toks.len() as i64;
    let len_content = toks.iter().filter(|t| !is_stop(t)).count() as i64;
    conn.prepare_cached("INSERT INTO kw(rowid, body) VALUES (?1, ?2)")?
        .execute(params![rowid, toks.join(" ")])?;
    let seq: i64 = conn
        .prepare_cached("UPDATE kw_gen SET seq = seq + 1 WHERE id = 1 RETURNING seq")?
        .query_row([], |r| r.get(0))?;
    conn.prepare_cached(
        "INSERT INTO kw_doc(rowid, namespace, len, len_content, seq) VALUES (?1, ?2, ?3, ?4, ?5)",
    )?
    .execute(params![rowid, ns, len, len_content, seq])?;
    conn.prepare_cached(
        "INSERT INTO kw_stat(namespace, docs, len, len_content) VALUES (?1, 1, ?2, ?3)
         ON CONFLICT(namespace) DO UPDATE SET
             docs = docs + 1, len = len + excluded.len, len_content = len_content + excluded.len_content",
    )?
    .execute(params![ns, len, len_content])?;
    if p.kind == "code" {
        conn.prepare_cached("INSERT INTO kw_code(rowid, body) VALUES (?1, ?2)")?
            .execute(params![rowid, text])?;
    }
    Ok(true)
}

/// Removes chunk `rowid` from the index, rebuilding what was indexed from the stored text (the
/// chunk's, or its `chunk_unindex` range once an append replaced it). Returns false if it was not
/// indexed. Fails, and deletes nothing, if the text no longer yields the indexed token count:
/// a delete with other tokens would corrupt the index.
pub fn unindex_chunk(conn: &Connection, rowid: i64) -> Result<bool> {
    unindex_chunk_words(conn, rowid, &mut Removed::default())
}

/// What an unindex took out of the keyword tables that is 8 bytes or more: `store::delete::scrub`
/// checks that no piece of it is left in the b-tree index of either table.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Removed {
    /// Words removed from `kw`.
    pub words: Vec<Vec<u8>>,
    /// Trigram terms removed from `kw_code`, as FTS5 folds them (non-ASCII text only: an ASCII
    /// trigram is 3 bytes).
    pub grams: Vec<Vec<u8>>,
}

impl Removed {
    /// Sorts and de-duplicates.
    pub fn tidy(&mut self) {
        for v in [&mut self.words, &mut self.grams] {
            v.sort_unstable();
            v.dedup();
        }
    }
}

/// [`unindex_chunk`], also recording in `removed` what it took out (see [`Removed`]).
pub fn unindex_chunk_words(conn: &Connection, rowid: i64, removed: &mut Removed) -> Result<bool> {
    let row: Option<(String, i64, i64)> = conn
        .query_row(
            "SELECT namespace, len, len_content FROM kw_doc WHERE rowid = ?1",
            [rowid],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .optional()?;
    let Some((ns, len, len_content)) = row else {
        forget_range(conn, rowid)?;
        return Ok(false);
    };
    let p = place(conn, rowid)?
        .ok_or_else(|| Error::Corrupt(format!("chunk {rowid} is indexed but its text is gone")))?;
    let (text, toks) = indexed_text(conn, &p)?;
    if toks.len() as i64 != len {
        return Err(Error::Corrupt(format!(
            "chunk {rowid}: {} tokens now, {len} indexed",
            toks.len()
        )));
    }
    conn.prepare_cached("INSERT INTO kw(kw, rowid, body) VALUES ('delete', ?1, ?2)")?
        .execute(params![rowid, toks.join(" ")])?;
    removed.words.extend(
        toks.into_iter()
            .filter(|w| w.len() >= 8)
            .map(String::into_bytes),
    );
    if p.kind == "code" {
        conn.prepare_cached("INSERT INTO kw_code(kw_code, rowid, body) VALUES ('delete', ?1, ?2)")?
            .execute(params![rowid, text])?;
        if !text.is_ascii() {
            removed.grams.extend(trigram_terms(conn, &text)?);
        }
    }
    conn.prepare_cached("DELETE FROM kw_doc WHERE rowid = ?1")?
        .execute([rowid])?;
    conn.prepare_cached(
        "UPDATE kw_stat SET docs = docs - 1, len = len - ?2, len_content = len_content - ?3
         WHERE namespace = ?1",
    )?
    .execute(params![ns, len, len_content])?;
    conn.prepare_cached("DELETE FROM kw_stat WHERE namespace = ?1 AND docs <= 0")?
        .execute([&ns])?;
    conn.prepare_cached("UPDATE kw_gen SET removed = removed + 1 WHERE id = 1")?
        .execute([])?;
    forget_range(conn, rowid)?;
    Ok(true)
}

/// The trigram terms of 8 bytes or more of `text`, as FTS5's tokenizer folds them: a scratch
/// table in the connection's temp schema is asked, so the engine does not copy the folding rules.
fn trigram_terms(conn: &Connection, text: &str) -> Result<Vec<Vec<u8>>> {
    conn.execute_batch(
        "CREATE VIRTUAL TABLE temp.rr_tg USING fts5(body, content = '', tokenize = 'trigram');
         CREATE VIRTUAL TABLE temp.rr_tgv USING fts5vocab(temp, rr_tg, row);",
    )?;
    let out = (|| -> Result<Vec<Vec<u8>>> {
        conn.execute("INSERT INTO temp.rr_tg(rowid, body) VALUES (1, ?1)", [text])?;
        let v = conn
            .prepare(
                "SELECT CAST(term AS BLOB) FROM temp.rr_tgv WHERE length(CAST(term AS BLOB)) >= 8",
            )?
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(v)
    })();
    conn.execute_batch("DROP TABLE temp.rr_tgv; DROP TABLE temp.rr_tg;")?;
    out
}

/// Drops the remembered text range of a replaced chunk.
fn forget_range(conn: &Connection, rowid: i64) -> Result<()> {
    conn.prepare_cached("DELETE FROM chunk_unindex WHERE chunk = ?1")?
        .execute([rowid])?;
    Ok(())
}

/// An indexed chunk's namespace (0 when not indexed) and token counts.
#[derive(Debug, Clone, Copy, Default)]
struct Doc {
    ns: u32,
    len: u32,
    len_content: u32,
}

/// Every indexed chunk's namespace and lengths, held in memory so a search reads postings
/// alone instead of joining each occurrence with `kw_doc`. [`DocTable::refresh`] loads what was
/// added since the last refresh (`kw_doc.seq`), and everything again after a removal.
#[derive(Debug, Default)]
pub struct DocTable {
    loaded: bool,
    seq: i64,
    removed: i64,
    names: HashMap<String, u32>,
    /// By chunk rowid.
    rows: Vec<Doc>,
    /// Score accumulator by chunk rowid, all zero between searches, and the rowids it touched.
    acc: Vec<f64>,
    touched: Vec<i64>,
    /// The store folder, for the postings file (#29); `None` keeps every search on FTS5.
    dir: Option<std::path::PathBuf>,
    pg: Pg,
}

/// The state of the postings file for searches (#29, [`postings`]).
#[derive(Debug, Default)]
enum Pg {
    /// Not looked at yet (or released after a rebuild or purge).
    #[default]
    Unchecked,
    /// Missing, damaged, out of step or with too long a tail: searches use FTS5.
    Off,
    On(Box<PgOn>),
}

/// A usable postings file and the chunks indexed after it.
#[derive(Debug)]
struct PgOn {
    reader: Reader,
    /// Every `kw_doc.seq` up to here is in the file or in `tail`.
    hi: i64,
    /// Postings of the chunks added after the file, by term.
    tail: HashMap<String, Vec<(i64, u32)>>,
    /// Chunks in `tail`.
    tail_n: usize,
}

impl PgOn {
    /// Reads the text of the chunks indexed since the last call into `tail`. `false` when
    /// there are more than `max` of them (the file is then too far behind to use).
    fn load_tail(&mut self, conn: &Connection, kw_seq: i64, max: usize) -> Result<bool> {
        if kw_seq <= self.hi {
            return Ok(true);
        }
        let budget = (max + 1).saturating_sub(self.tail_n);
        let new: Vec<(i64, i64)> = {
            let mut st = conn.prepare_cached(
                "SELECT rowid, seq FROM kw_doc WHERE seq > ?1 ORDER BY seq LIMIT ?2",
            )?;
            st.query_map(params![self.hi, budget as i64], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })?
            .collect::<rusqlite::Result<_>>()?
        };
        if self.tail_n + new.len() > max {
            return Ok(false);
        }
        let mut chunk =
            conn.prepare_cached("SELECT source_id, start, \"end\" FROM chunk WHERE rowid = ?1")?;
        for &(rowid, seq) in &new {
            self.hi = self.hi.max(seq);
            let Some((source, start, end)) = chunk
                .query_row([rowid], |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, i64>(1)?,
                        r.get::<_, i64>(2)?,
                    ))
                })
                .optional()?
            else {
                continue;
            };
            let text = text::read_range(
                conn,
                source,
                start as usize,
                end as usize,
                &Dictionary::None,
            )?;
            let mut tf: HashMap<String, u32> = HashMap::new();
            for t in tokens(&text) {
                if !is_stop(&t) {
                    *tf.entry(t).or_default() += 1;
                }
            }
            for (t, n) in tf {
                self.tail.entry(t).or_default().push((rowid, n));
            }
            self.tail_n += 1;
        }
        self.hi = self.hi.max(kw_seq);
        Ok(true)
    }
}

impl DocTable {
    /// An empty table; the first refresh loads it. Searches never use a postings file.
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty table that uses the store's postings file in `dir` when there is a good one.
    pub fn with_dir(dir: &std::path::Path) -> Self {
        Self {
            dir: Some(dir.to_path_buf()),
            ..Self::default()
        }
    }

    /// Closes the postings file (before it is replaced or purged); the next search looks again.
    pub fn release_postings(&mut self) {
        self.pg = Pg::Unchecked;
    }

    /// Whether searches are answered from the postings file right now (after a refresh).
    pub fn postings_in_use(&self) -> bool {
        matches!(self.pg, Pg::On(_))
    }

    /// Looks at the postings file if not yet done, and loads the tail. Never fails: any
    /// problem turns the file off and searches use FTS5. Call after [`DocTable::refresh`].
    pub fn prepare_postings(&mut self, conn: &Connection, p: &config::Keyword) {
        let Some(dir) = self.dir.clone() else {
            return;
        };
        if p.postings_min == 0 {
            self.pg = Pg::Off;
            return;
        }
        if matches!(self.pg, Pg::Unchecked) {
            self.pg = match open_postings(conn, &dir, self.seq) {
                Ok(on) => Pg::On(Box::new(on)),
                Err(e) => {
                    tracing::debug!(error = %e, "keyword postings not used");
                    Pg::Off
                }
            };
        }
        if let Pg::On(on) = &mut self.pg {
            let max = if p.postings_tail_max > 0 {
                p.postings_tail_max
            } else {
                let docs: i64 = conn
                    .query_row("SELECT coalesce(sum(docs), 0) FROM kw_stat", [], |r| {
                        r.get(0)
                    })
                    .unwrap_or(0);
                (docs / 50).clamp(2_000, 10_000) as usize
            };
            match on.load_tail(conn, self.seq, max) {
                Ok(true) => {}
                Ok(false) => self.pg = Pg::Off,
                Err(e) => {
                    tracing::warn!(error = %e, "keyword postings tail failed; using FTS5");
                    self.pg = Pg::Off;
                }
            }
        }
    }

    /// Brings the table up to date with the store.
    pub fn refresh(&mut self, conn: &Connection) -> Result<()> {
        // Read the counters first: rows written after this are loaded again next time, which
        // is harmless, and a removal after it forces a full reload.
        let (seq, removed): (i64, i64) = conn
            .prepare_cached("SELECT seq, removed FROM kw_gen WHERE id = 1")?
            .query_row([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        if self.loaded && seq == self.seq && removed == self.removed {
            return Ok(());
        }
        let full = !self.loaded || removed != self.removed;
        if full {
            self.rows.clear();
        }
        let mut st = conn.prepare_cached(
            "SELECT rowid, namespace, len, len_content FROM kw_doc WHERE seq > ?1",
        )?;
        let mut rows = st.query([if full { -1 } else { self.seq }])?;
        while let Some(r) = rows.next()? {
            let rowid = usize::try_from(r.get::<_, i64>(0)?).unwrap_or(0);
            let name: String = r.get(1)?;
            let next = self.names.len() as u32 + 1;
            let ns = *self.names.entry(name).or_insert(next);
            if rowid >= self.rows.len() {
                self.rows.resize(rowid + 1, Doc::default());
            }
            self.rows[rowid] = Doc {
                ns,
                len: r.get(2)?,
                len_content: r.get(3)?,
            };
        }
        self.seq = seq;
        self.removed = removed;
        self.loaded = true;
        Ok(())
    }
}

/// Opens the postings file in `dir` if it is whole and belongs to this store's current state:
/// the mark in `index_state` matches its header, and it is not newer than the index.
fn open_postings(conn: &Connection, dir: &std::path::Path, kw_seq: i64) -> Result<PgOn> {
    let reader = Reader::open(&postings::path(dir))?;
    let m = reader.meta();
    let bad = |why: &str| {
        crate::error::Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            why.to_owned(),
        ))
    };
    if postings::stored_mark(conn)? != Some((m.seq, m.check as i64)) {
        return Err(bad("mark does not match the file"));
    }
    if m.seq > kw_seq {
        return Err(bad("file is newer than the index"));
    }
    Ok(PgOn {
        reader,
        hi: m.seq,
        tail: HashMap::new(),
        tail_n: 0,
    })
}

/// The entry of chunk `rowid` (the default, namespace 0, when not indexed).
fn get(rows: &[Doc], rowid: i64) -> Doc {
    usize::try_from(rowid)
        .ok()
        .and_then(|i| rows.get(i))
        .copied()
        .unwrap_or_default()
}

/// BM25 inverse document frequency (the reference recipe's form, always positive).
fn idf(docs: f64, df: f64) -> f64 {
    ((docs - df + 0.5) / (df + 0.5) + 1.0).ln()
}

/// The best `k` chunks of namespace `ns` for `query` by BM25, as (chunk rowid, score), best
/// first; ties go to the lower rowid. Loads a [`DocTable`] for this one search: callers that
/// search repeatedly keep one and use [`search_with`].
pub fn search(
    conn: &Connection,
    ns: &str,
    query: &str,
    k: usize,
    p: &config::Keyword,
) -> Result<Vec<(i64, f64)>> {
    search_with(conn, &mut DocTable::new(), ns, query, k, p, &|_| true)
}

/// [`search`] with a [`DocTable`] kept between searches (refreshed here), among the chunks
/// `accept` keeps (#24). Term statistics stay those of the whole namespace (`kw_stat`, document
/// frequency over its indexed chunks), so a chunk's score does not depend on the filter.
pub fn search_with(
    conn: &Connection,
    table: &mut DocTable,
    ns: &str,
    query: &str,
    k: usize,
    p: &config::Keyword,
    accept: &dyn Fn(i64) -> bool,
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
    table.refresh(conn)?;
    table.prepare_postings(conn, p);
    let Some(&ns_id) = table.names.get(ns) else {
        return Ok(Vec::new());
    };
    // From the postings file (and the tail) when there is one, else one FTS5 row per
    // occurrence, grouped into (doc, tf) here. Same postings either way.
    let mut sql = conn.prepare_cached("SELECT doc FROM kw_instance WHERE term = ?1")?;
    let mut occ: Vec<i64> = Vec::new();
    let mut posts: Vec<(i64, u32)> = Vec::new();
    let DocTable {
        rows: doc_rows,
        acc,
        touched,
        pg,
        removed,
        ..
    } = table;
    acc.resize(doc_rows.len(), 0.0);
    // A search that failed part-way left its scores behind. Rows past a table that shrank
    // (a delete) were cut off by the resize and are zero again.
    for &d in touched.iter() {
        if let Some(a) = acc.get_mut(d as usize) {
            *a = 0.0;
        }
    }
    touched.clear();
    // `norm` depends on a chunk's length alone (for this query): computed once per length.
    let mut norms: Vec<f64> = Vec::new();
    let mut broken = false;
    for t in &terms {
        posts.clear();
        // Postings [0, nfile) come from the file; with nothing removed since it was built they
        // are all live chunks of `ns`, so no namespace check is needed for them.
        let mut nfile = 0usize;
        let mut from_file = false;
        if let Pg::On(on) = &*pg
            && !is_stop(t)
        {
            match on.reader.get(t, ns, &mut posts) {
                Ok(_) => {
                    if on.reader.meta().removed == *removed {
                        nfile = posts.len();
                    }
                    if let Some(extra) = on.tail.get(t) {
                        posts.extend_from_slice(extra);
                    }
                    from_file = true;
                }
                Err(e) => {
                    tracing::warn!(error = %e, "keyword postings unreadable; using FTS5");
                    broken = true;
                    posts.clear();
                }
            }
        }
        if !from_file {
            occ.clear();
            let mut rows = sql.query([t])?;
            while let Some(r) = rows.next()? {
                occ.push(r.get(0)?);
            }
            if !occ.is_sorted() {
                occ.sort_unstable();
            }
            posts.extend(
                occ.chunk_by(|a, b| a == b)
                    .map(|run| (run[0], run.len() as u32)),
            );
        }
        let live = |i: usize, rowid: i64| i < nfile || get(doc_rows, rowid).ns == ns_id;
        let df = nfile
            + posts[nfile..]
                .iter()
                .filter(|&&(rowid, _)| get(doc_rows, rowid).ns == ns_id)
                .count();
        if df == 0 {
            continue;
        }
        let w = idf(docs as f64, df as f64);
        for (i, &(rowid, tf)) in posts.iter().enumerate() {
            if !live(i, rowid) {
                continue;
            }
            let d = get(doc_rows, rowid);
            let dl = if p.stop_words { d.len_content } else { d.len };
            let at = dl as usize;
            if at >= norms.len() {
                norms.resize(at + 1, f64::NAN);
            }
            if norms[at].is_nan() {
                norms[at] = p.k1 * (1.0 - p.b + p.b * f64::from(dl) / avg);
            }
            let norm = norms[at];
            let f = f64::from(tf);
            let slot = &mut acc[rowid as usize];
            if *slot == 0.0 {
                touched.push(rowid);
            }
            *slot += w * f * (p.k1 + 1.0) / (f + norm);
        }
    }
    if broken {
        *pg = Pg::Off;
    }
    // The best `k` accepted chunks, by a bounded heap ordered as `top_k` orders (higher score,
    // then lower rowid). `accept` is only asked about a chunk that would enter the list.
    let mut heap: std::collections::BinaryHeap<Worst> = std::collections::BinaryHeap::new();
    for &d in touched.iter() {
        let score = std::mem::take(&mut acc[d as usize]);
        if k == 0 {
            continue;
        }
        let c = Worst(d, score);
        if heap.len() == k && heap.peek().is_some_and(|w| c >= *w) {
            continue;
        }
        if !accept(d) {
            continue;
        }
        if heap.len() == k {
            heap.pop();
        }
        heap.push(c);
    }
    Ok(heap
        .into_sorted_vec()
        .into_iter()
        .map(|w| (w.0, w.1))
        .collect())
}

/// A scored chunk ordered so the worst one is the greatest: lower score, then higher rowid.
/// `into_sorted_vec` then lists the best first.
#[derive(Clone, Copy, Debug)]
struct Worst(i64, f64);

impl PartialEq for Worst {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}
impl Eq for Worst {}
impl PartialOrd for Worst {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Worst {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.1.total_cmp(&self.1).then(self.0.cmp(&o.0))
    }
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
