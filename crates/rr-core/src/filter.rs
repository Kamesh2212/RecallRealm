//! Hard filters (#24, ADR-0006 §2, design §8.2): namespace, deletion, latest version and time
//! windows, applied inside each candidate list (vector and BM25) instead of after its top-n, so
//! a small namespace or a narrow window never loses results to other rows.
//!
//! [`ChunkMeta`] holds, for every chunk rowid, its namespace (0 when the chunk left search) and
//! its two times, so the predicate a list calls millions of times is one array lookup. It loads
//! in full once, then catches up from the chunks added since (rowids only grow) and the
//! `chunk_retired` log (chunks an append replaced, a rewrite superseded or a delete removed).
//! When the log was pruned past what it has applied, it loads in full again.

use std::collections::HashMap;

use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior};

use crate::error::Result;

/// A half-open window `[from, to)` of unix ms; a missing bound is open.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TimeRange {
    /// Inclusive lower bound.
    pub from: Option<i64>,
    /// Exclusive upper bound.
    pub to: Option<i64>,
}

impl TimeRange {
    /// Whether `t` lies in the window.
    pub fn contains(&self, t: i64) -> bool {
        self.from.is_none_or(|f| t >= f) && self.to.is_none_or(|e| t < e)
    }

    /// Whether the window has a bound.
    pub fn is_set(&self) -> bool {
        self.from.is_some() || self.to.is_some()
    }
}

/// Time windows a search keeps to. The default keeps everything.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SearchFilter {
    /// When the store learned the chunk (an appended chunk is newer than its source).
    pub recorded: TimeRange,
    /// When it happened: its first span's event time, else its source's. A chunk with neither is
    /// left out whenever this window is set.
    pub event: TimeRange,
}

impl SearchFilter {
    /// Whether any window is set.
    pub fn has_window(&self) -> bool {
        self.recorded.is_set() || self.event.is_set()
    }
}

/// No event time.
const NO_TIME: i64 = i64::MIN;

/// One chunk: namespace id (0 = absent or retired) and times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Meta {
    ns: u32,
    recorded: i64,
    event: i64,
}

const ABSENT: Meta = Meta {
    ns: 0,
    recorded: 0,
    event: NO_TIME,
};

/// Rows of every chunk, latest-version and namespace included.
const SELECT: &str = "SELECT c.rowid, s.namespace, coalesce(c.recorded_at, s.recorded_at), \
     coalesce(sp.event_time, s.created_at), \
     s.version = (SELECT max(v.version) FROM source v \
                  WHERE v.namespace = s.namespace AND v.identity = s.identity) \
     FROM chunk c JOIN source s ON s.id = c.source_id JOIN span sp ON sp.rowid = c.span_first \
     WHERE c.rowid > ?1";

/// Every chunk's filter fields, in memory, by chunk rowid (like `keyword::DocTable`).
#[derive(Debug, Default)]
pub(crate) struct ChunkMeta {
    loaded: bool,
    rows: Vec<Meta>,
    names: HashMap<String, u32>,
    live_per_ns: HashMap<u32, usize>,
    /// The highest chunk rowid loaded.
    max_rowid: i64,
    /// The last `chunk_retired` seq applied.
    seq: i64,
    /// Full loads so far, for tests.
    full_loads: u64,
}

impl ChunkMeta {
    /// An empty table; the first refresh loads it.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Brings the table up to date with the store, in one read transaction so the chunks and
    /// the log agree.
    pub(crate) fn refresh(&mut self, conn: &Connection) -> Result<()> {
        let tx = Transaction::new_unchecked(conn, TransactionBehavior::Deferred)?;
        let (lo, hi): (Option<i64>, Option<i64>) = tx
            .prepare_cached("SELECT min(seq), max(seq) FROM chunk_retired")?
            .query_row([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        // The log's last seq even when pruned empty.
        let last: i64 = tx
            .prepare_cached("SELECT seq FROM sqlite_sequence WHERE name = 'chunk_retired'")?
            .query_row([], |r| r.get(0))
            .optional()?
            .unwrap_or(0)
            .max(hi.unwrap_or(0));
        let gap = match lo {
            Some(lo) => lo > self.seq + 1,
            None => last > self.seq,
        };
        if !self.loaded || gap {
            self.load_full(&tx, last)?;
        } else {
            self.load_chunks(&tx, self.max_rowid)?;
            if last > self.seq {
                let mut st = tx.prepare_cached("SELECT chunk FROM chunk_retired WHERE seq > ?1")?;
                let mut rows = st.query([self.seq])?;
                while let Some(r) = rows.next()? {
                    self.retire(r.get(0)?);
                }
                self.seq = last;
            }
        }
        // A read: nothing to commit, and rollback cannot fail on a write.
        tx.finish()?;
        Ok(())
    }

    fn load_full(&mut self, tx: &Connection, last: i64) -> Result<()> {
        self.rows.clear();
        self.names.clear();
        self.live_per_ns.clear();
        self.max_rowid = 0;
        self.load_chunks(tx, 0)?;
        self.seq = last;
        self.loaded = true;
        self.full_loads += 1;
        Ok(())
    }

    /// Loads the chunks past rowid `after`. Chunks that are not their source's latest version
    /// are recorded as absent; the log retires the rest.
    fn load_chunks(&mut self, tx: &Connection, after: i64) -> Result<()> {
        let mut st = tx.prepare_cached(SELECT)?;
        let mut rows = st.query([after])?;
        while let Some(r) = rows.next()? {
            let rowid: i64 = r.get(0)?;
            let Ok(i) = usize::try_from(rowid) else {
                continue;
            };
            let live: bool = r.get(4)?;
            let meta = if live {
                let name: String = r.get(1)?;
                let next = self.names.len() as u32 + 1;
                let ns = *self.names.entry(name).or_insert(next);
                *self.live_per_ns.entry(ns).or_default() += 1;
                Meta {
                    ns,
                    recorded: r.get(2)?,
                    event: r.get::<_, Option<i64>>(3)?.unwrap_or(NO_TIME),
                }
            } else {
                ABSENT
            };
            if i >= self.rows.len() {
                self.rows.resize(i + 1, ABSENT);
            }
            self.rows[i] = meta;
            self.max_rowid = self.max_rowid.max(rowid);
        }
        Ok(())
    }

    /// Takes chunk `rowid` out of search; idempotent.
    fn retire(&mut self, rowid: i64) {
        let Some(m) = usize::try_from(rowid)
            .ok()
            .and_then(|i| self.rows.get_mut(i))
        else {
            return;
        };
        if m.ns != 0 {
            if let Some(n) = self.live_per_ns.get_mut(&m.ns) {
                *n = n.saturating_sub(1);
            }
            *m = ABSENT;
        }
    }

    /// The id of namespace `name`, if any chunk was ever loaded for it.
    pub(crate) fn ns_id(&self, name: &str) -> Option<u32> {
        self.names.get(name).copied()
    }

    /// Whether chunk `rowid` is in search, in namespace `ns`, and inside `f`'s windows. O(1).
    #[inline]
    pub(crate) fn accepts(&self, rowid: i64, ns: u32, f: &SearchFilter) -> bool {
        let Some(m) = usize::try_from(rowid).ok().and_then(|i| self.rows.get(i)) else {
            return false;
        };
        m.ns == ns
            && ns != 0
            && f.recorded.contains(m.recorded)
            && (!f.event.is_set() || (m.event != NO_TIME && f.event.contains(m.event)))
    }

    /// How many chunks [`ChunkMeta::accepts`] keeps for `ns` and `f`.
    pub(crate) fn count(&self, ns: u32, f: &SearchFilter) -> usize {
        if !f.has_window() {
            return self.live_per_ns.get(&ns).copied().unwrap_or(0);
        }
        (0..self.rows.len() as i64)
            .filter(|&r| self.accepts(r, ns, f))
            .count()
    }

    /// Bytes held by the per-chunk rows.
    pub(crate) fn bytes(&self) -> usize {
        self.rows.capacity() * std::mem::size_of::<Meta>()
    }

    /// Full loads so far.
    pub(crate) fn full_loads(&self) -> u64 {
        self.full_loads
    }

    /// The live chunks as (rowid, namespace, recorded, event) and the live count per namespace,
    /// by name, to compare two tables whatever order they met the namespaces in.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    fn snapshot(&self) -> (Vec<(i64, String, i64, i64)>, Vec<(String, usize)>) {
        let by_id: HashMap<u32, &str> = self.names.iter().map(|(k, &v)| (v, k.as_str())).collect();
        let rows = self
            .rows
            .iter()
            .enumerate()
            .filter(|(_, m)| m.ns != 0)
            .map(|(i, m)| (i as i64, by_id[&m.ns].to_owned(), m.recorded, m.event))
            .collect();
        let mut counts: Vec<(String, usize)> = self
            .live_per_ns
            .iter()
            .filter(|&(_, &n)| n > 0)
            .map(|(id, &n)| (by_id[id].to_owned(), n))
            .collect();
        counts.sort();
        (rows, counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::{Chars, Chunker};
    use crate::codec::Dictionary;
    use crate::id::Namespace;
    use crate::normalise::{self, Format, Options, Source};
    use crate::store::{Store, delete, ingest};

    fn chunker() -> Chunker {
        Chunker {
            max: 120,
            overlap: 0,
            measure: Chars,
        }
    }

    /// A transcript `id` of `n` turns, one minute apart; `salt` changes every turn (a rewrite).
    fn source(id: &str, n: usize, salt: &str) -> Source {
        let body: String = (0..n)
            .map(|i| {
                let role = if i % 2 == 0 { "user" } else { "assistant" };
                serde_json::json!({"type": role, "uuid": format!("u{i}"), "sessionId": id,
                    "timestamp": format!("2026-12-06T10:{:02}:00Z", i % 60),
                    "message": {"role": role,
                        "content": format!("turn {i}{salt} of {id}: ").repeat(1 + i % 4)}})
                .to_string()
                    + "\n"
            })
            .collect();
        normalise::normalise(Format::ClaudeCode, id, body.as_bytes(), Options::default())
            .expect("normalise")
            .remove(0)
    }

    /// A plain-text document: no event time anywhere.
    fn doc(id: &str) -> Source {
        let body = format!("a note called {id}\n\nwith two paragraphs");
        normalise::normalise(Format::Text, id, body.as_bytes(), Options::default())
            .expect("normalise")
            .remove(0)
    }

    fn put(store: &Store, ns: &str, src: &Source) {
        ingest::ingest(
            store.conn(),
            &Namespace::new(ns).unwrap(),
            src,
            &chunker(),
            &Dictionary::None,
        )
        .unwrap();
    }

    fn fresh(store: &Store) -> ChunkMeta {
        let mut m = ChunkMeta::new();
        m.refresh(store.conn()).unwrap();
        m
    }

    /// A small xorshift, so the sequence is the same on every run.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    #[test]
    fn time_range_is_half_open() {
        let r = TimeRange {
            from: Some(10),
            to: Some(20),
        };
        assert!(!r.contains(9) && r.contains(10) && r.contains(19) && !r.contains(20));
        assert!(TimeRange::default().contains(i64::MIN));
        assert!(!SearchFilter::default().has_window());
    }

    #[test]
    fn chunk_meta_incremental_matches_full_load() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("memory.db")).unwrap();
        let mut inc = ChunkMeta::new();
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut len: HashMap<(usize, usize), (usize, u32)> = HashMap::new();
        for step in 0..120 {
            let ns = ["a", "b", "c"][rng.next(3)];
            let ns_i = ["a", "b", "c"].iter().position(|&x| x == ns).unwrap();
            let s = rng.next(6);
            let id = format!("s{s}");
            let entry = len.entry((ns_i, s)).or_insert((0, 0));
            match rng.next(4) {
                // new or append
                0 | 1 => {
                    entry.0 += 1 + rng.next(4);
                    put(
                        &store,
                        ns,
                        &source(&id, entry.0, &"!".repeat(entry.1 as usize)),
                    );
                }
                // rewrite
                2 => {
                    entry.1 += 1;
                    entry.0 = 1 + rng.next(6);
                    put(
                        &store,
                        ns,
                        &source(&id, entry.0, &"!".repeat(entry.1 as usize)),
                    );
                }
                // delete
                _ => {
                    delete::delete_source(store.conn(), ns, &id).unwrap();
                    *entry = (0, 0);
                }
            }
            if step % 3 == 0 {
                inc.refresh(store.conn()).unwrap();
                assert_eq!(inc.snapshot(), fresh(&store).snapshot(), "step {step}");
            }
        }
        inc.refresh(store.conn()).unwrap();
        assert_eq!(inc.snapshot(), fresh(&store).snapshot());
        assert_eq!(inc.full_loads(), 1, "caught up without reloading");
        assert!(!inc.snapshot().0.is_empty());
    }

    #[test]
    fn chunk_meta_reloads_after_pruned_gap() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("memory.db")).unwrap();
        let mut m = ChunkMeta::new();
        put(&store, "a", &source("x", 4, ""));
        m.refresh(store.conn()).unwrap();
        // Two rewrites log retirements; prune past what the reader applied.
        put(&store, "a", &source("x", 5, "!"));
        put(&store, "a", &source("x", 6, "!!"));
        let hi: i64 = store
            .conn()
            .query_row("SELECT max(seq) FROM chunk_retired", [], |r| r.get(0))
            .unwrap();
        store
            .conn()
            .execute("DELETE FROM chunk_retired WHERE seq < ?1", [hi])
            .unwrap();
        m.refresh(store.conn()).unwrap();
        assert_eq!(m.full_loads(), 2, "a gap forces a full load");
        assert_eq!(m.snapshot(), fresh(&store).snapshot());
        // Pruned to nothing at all: still a gap.
        put(&store, "a", &source("x", 3, "!!!"));
        store
            .conn()
            .execute("DELETE FROM chunk_retired", [])
            .unwrap();
        m.refresh(store.conn()).unwrap();
        assert_eq!(m.full_loads(), 3);
        assert_eq!(m.snapshot(), fresh(&store).snapshot());
        // And with nothing new, no reload.
        m.refresh(store.conn()).unwrap();
        assert_eq!(m.full_loads(), 3);
    }

    /// A store written before migration 0010 (no `chunk.recorded_at`, no log) with a rewrite:
    /// after the upgrade the full load still leaves the old version out.
    #[test]
    fn migration_0010_keeps_old_rewrites_filtered() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("memory.db");
        let (old, new) = {
            let store = Store::open(&db).unwrap();
            put(&store, "a", &source("x", 4, ""));
            put(&store, "a", &source("x", 5, "!"));
            let rows = |v: i64| -> Vec<i64> {
                let mut st = store
                    .conn()
                    .prepare(
                        "SELECT c.rowid FROM chunk c JOIN source s ON s.id = c.source_id \
                         WHERE s.version = ?1 ORDER BY c.rowid",
                    )
                    .unwrap();
                st.query_map([v], |r| r.get(0))
                    .unwrap()
                    .collect::<rusqlite::Result<_>>()
                    .unwrap()
            };
            // Back to schema 9: what 0010 adds is gone.
            store
                .conn()
                .execute_batch(
                    "DROP TABLE chunk_unindex;
                     DROP INDEX chunk_span_first;
                     DROP INDEX chunk_span_last;
                     DROP TABLE keyword_postings;
                     DROP TABLE chunk_retired;
                     ALTER TABLE chunk DROP COLUMN recorded_at;
                     PRAGMA user_version = 9;",
                )
                .unwrap();
            (rows(1), rows(2))
        };
        assert!(!old.is_empty() && !new.is_empty());
        let store = Store::open(&db).unwrap();
        assert_eq!(
            store.schema_version().unwrap(),
            crate::store::SCHEMA_VERSION
        );
        assert!(store.backup_path().is_some());
        let m = fresh(&store);
        let a = m.ns_id("a").unwrap();
        let f = SearchFilter::default();
        assert!(
            old.iter().all(|&r| !m.accepts(r, a, &f)),
            "old version left out"
        );
        assert!(new.iter().all(|&r| m.accepts(r, a, &f)));
        assert_eq!(m.count(a, &f), new.len());
        // Old rows use the source's recorded time.
        let rec = SearchFilter {
            recorded: TimeRange {
                from: Some(1),
                to: None,
            },
            ..Default::default()
        };
        assert_eq!(m.count(a, &rec), new.len());
    }

    #[test]
    fn accepts_checks_namespace_liveness_and_windows() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("memory.db")).unwrap();
        put(&store, "a", &source("x", 3, ""));
        put(&store, "a", &doc("n"));
        put(&store, "b", &source("y", 3, ""));
        let m = fresh(&store);
        let (a, b) = (m.ns_id("a").unwrap(), m.ns_id("b").unwrap());
        let all = SearchFilter::default();
        let rows: Vec<i64> = (0..=m.max_rowid)
            .filter(|&r| m.accepts(r, a, &all))
            .collect();
        assert_eq!(rows.len(), m.count(a, &all));
        assert!(rows.iter().all(|&r| !m.accepts(r, b, &all)));
        assert!(!m.accepts(-1, a, &all) && !m.accepts(1 << 40, a, &all));
        // The note has no event time: any event window leaves it out, the transcript's are kept.
        let ev = |from, to| SearchFilter {
            event: TimeRange { from, to },
            ..Default::default()
        };
        let timed = m.count(a, &ev(None, Some(i64::MAX)));
        assert!(timed > 0 && timed < rows.len(), "{timed} of {}", rows.len());
        assert_eq!(m.count(a, &ev(Some(i64::MIN), None)), timed);
        assert_eq!(m.count(a, &ev(None, Some(0))), 0);
        let rec = SearchFilter {
            recorded: TimeRange {
                from: Some(0),
                to: None,
            },
            ..Default::default()
        };
        assert_eq!(m.count(a, &rec), rows.len());
    }
}
