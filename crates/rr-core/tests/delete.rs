//! Deletion (issue #15): a deleted source leaves nothing behind, in the database, its WAL and
//! shared-memory files, or the vector files. Every test runs twice: with the vector file only
//! and with the SQLite f16 copy as well. A deterministic fake encoder stands in for the model.

use std::collections::BTreeSet;
use std::path::Path;

use rr_core::store::{Store, delete};
use rr_core::vectors::{Encoder, VectorIndex};
use rr_core::{Config, Document, Engine};
use rusqlite::Connection;

const DIM: usize = 384;

struct Fake;

fn fake_vector(text: &str) -> Vec<f32> {
    let mut xof = blake3::Hasher::new().update(text.as_bytes()).finalize_xof();
    let mut b = [0u8; 2];
    let v: Vec<f32> = (0..DIM)
        .map(|_| {
            xof.fill(&mut b);
            f32::from(i16::from_le_bytes(b)) / 32768.0
        })
        .collect();
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / n).collect()
}

impl Encoder for Fake {
    fn dim(&self) -> usize {
        DIM
    }
    fn encode(&self, texts: &[&str]) -> rr_core::Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| fake_vector(t)).collect())
    }
}

fn config(sqlite_copy: bool, models: &Path) -> Config {
    let mut c = Config::default();
    c.models.reranker = None; // default `cargo test` loads no real model (#25)
    c.models.dir = Some(models.to_string_lossy().into_owned());
    c.models.download = false;
    c.chunking.max_chars = 120;
    c.vectors.sqlite_copy = sqlite_copy;
    c.redaction.keep_originals = true;
    c.keyword.postings_min = 1; // every store gets a keyword.rrk, so the scans cover it (#29)
    c
}

fn both(test: impl Fn(bool)) {
    test(false);
    test(true);
}

/// 16 hex digits that appear nowhere else: a word whose 8-byte windows identify its source.
fn word(tag: &str, i: usize) -> String {
    blake3::hash(format!("{tag}/{i}").as_bytes()).to_hex()[..16].to_owned()
}

/// A fake AWS access key unique to `tag`.
fn key(tag: &str) -> String {
    format!("AKIA{}", word(tag, 999).to_uppercase())
}

/// A conversation of `turns` parts, each made of words unique to `tag`; the first part also
/// carries a secret that redaction masks and keeps as an original.
fn convo(id: &str, tag: &str, turns: usize) -> (Document, Vec<String>) {
    let mut words = Vec::new();
    let parts: Vec<String> = (0..turns)
        .map(|i| {
            let (a, b) = (word(tag, 2 * i), word(tag, 2 * i + 1));
            words.extend([a.clone(), b.clone()]);
            if i == 0 {
                format!("My key is {} and also {a} then {b}.", key(tag))
            } else {
                format!("Turn {i} is about {a} and later {b}.")
            }
        })
        .collect();
    let doc = Document {
        id: id.into(),
        text: parts.join("\n\n"),
        time: String::new(),
        speakers: (0..turns)
            .map(|i| if i % 2 == 0 { "user" } else { "assistant" }.into())
            .collect(),
        parts,
    };
    (doc, words)
}

/// Every 8-byte window of the needles, to look for in files.
fn windows(needles: &[String]) -> BTreeSet<Vec<u8>> {
    needles
        .iter()
        .flat_map(|n| n.as_bytes().windows(8).map(<[u8]>::to_vec))
        .collect()
}

/// Every regular file of a store, whatever its name: any of them could hold text or vectors.
///
/// The one exception is `memory.lock`: Windows refuses to read it while the engine holds its
/// lock. The engine never writes to it, so it holds no data; this asserts it is empty instead.
fn store_files(dir: &Path) -> Vec<std::path::PathBuf> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| e.file_type().unwrap().is_file())
        .filter(|e| {
            if e.file_name() != "memory.lock" {
                return true;
            }
            assert_eq!(e.metadata().unwrap().len(), 0, "memory.lock holds data");
            false
        })
        .map(|e| e.path())
        .collect()
}

/// Files in `dir` containing any of the windows.
fn leaks(dir: &Path, wins: &BTreeSet<Vec<u8>>) -> Vec<String> {
    let mut out = Vec::new();
    for f in store_files(dir) {
        let bytes = std::fs::read(&f).unwrap();
        if wins.iter().any(|w| bytes.windows(8).any(|b| b == &w[..])) {
            out.push(f.file_name().unwrap().to_string_lossy().into_owned());
        }
    }
    out
}

/// Sample 16-byte windows of the f16 bytes of the vectors of `rowids`: what a scan for a
/// deleted chunk's embedding looks for.
fn vector_windows(eng: &Engine, rowids: &BTreeSet<i64>) -> BTreeSet<Vec<u8>> {
    let v = eng.vectors().unwrap();
    let mut out = BTreeSet::new();
    for (r, _, vals) in v.file().iter() {
        if rowids.contains(&r) {
            let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
            for at in [0, 64, 128, 256, 512] {
                out.insert(bytes[at..at + 16].to_vec());
            }
        }
    }
    out
}

fn found_in_rrv(dir: &Path, wins: &BTreeSet<Vec<u8>>) -> usize {
    let mut n = 0;
    for f in store_files(dir) {
        if f.extension().is_some_and(|e| e == "rrv") {
            let bytes = std::fs::read(&f).unwrap();
            n += wins
                .iter()
                .filter(|w| bytes.windows(16).any(|b| b == &w[..]))
                .count();
        }
    }
    n
}

/// How many of the 16-byte vector windows occur in any store file (each window counted once).
fn found_in_any_file(dir: &Path, wins: &BTreeSet<Vec<u8>>) -> usize {
    let files: Vec<Vec<u8>> = store_files(dir)
        .iter()
        .map(|f| std::fs::read(f).unwrap())
        .collect();
    wins.iter()
        .filter(|w| files.iter().any(|b| b.windows(16).any(|x| x == &w[..])))
        .count()
}

fn count(conn: &Connection, sql: &str) -> i64 {
    conn.query_row(sql, [], |r| r.get(0)).unwrap()
}

fn chunk_rowids(conn: &Connection) -> Vec<i64> {
    conn.prepare("SELECT rowid FROM chunk ORDER BY rowid")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

fn vector_rowids(eng: &Engine) -> Vec<i64> {
    let v = eng.vectors().unwrap();
    let mut r: Vec<i64> = v.file().iter().map(|(r, _, _)| r).collect();
    r.sort_unstable();
    r
}

/// Nothing of the store's derived state mentions a chunk that no longer exists.
fn assert_consistent(eng: &Engine) {
    let conn = eng.store().conn();
    let chunks = chunk_rowids(conn);
    assert_eq!(vector_rowids(eng), chunks, "vector file");
    let kw: Vec<i64> = conn
        .prepare("SELECT rowid FROM kw_doc ORDER BY rowid")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(kw, chunks, "keyword index");
    if eng.vectors().unwrap().sqlite_copy() {
        let v: Vec<i64> = conn
            .prepare("SELECT chunk FROM vector ORDER BY chunk")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(v, chunks, "sqlite vector copy");
    }
    assert_eq!(
        count(conn, "SELECT count(*) FROM pending_vector_removal"),
        0
    );
    let report = eng.store().doctor().unwrap();
    assert!(report.is_ok(), "{:?}", report.findings);
}

fn victim_chunks(eng: &Engine, identity: &str) -> BTreeSet<i64> {
    eng.store()
        .conn()
        .prepare(
            "SELECT c.rowid FROM chunk c JOIN source s ON s.id = c.source_id WHERE s.identity = ?1",
        )
        .unwrap()
        .query_map([identity], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

fn keyword_rowids(eng: &Engine, word: &str) -> Vec<i64> {
    eng.keyword_search("personal", word, 50)
        .unwrap()
        .into_iter()
        .map(|(r, _)| r)
        .collect()
}

#[test]
fn deleting_a_source_leaves_no_trace_in_any_file() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        let (victim, vwords) = convo("victim", "victim", 12);
        let (keeper, kwords) = convo("keeper", "keeper", 12);
        eng.ingest("personal", &[victim, keeper]).unwrap();
        eng.run_jobs_with(&Fake).unwrap();
        assert_consistent(&eng);

        let mut needles = vwords.clone();
        needles.push(key("victim"));
        let wins = windows(&needles);
        // The scan can see text at all: the keyword index holds it in the clear.
        assert!(!leaks(dir.path(), &wins).is_empty(), "scan finds nothing");
        assert!(
            leaks(dir.path(), &wins).contains(&"keyword.rrk".to_owned()),
            "the postings file holds the terms before the delete"
        );
        let before = keyword_rowids(&eng, &vwords[0]);
        assert!(!before.is_empty());

        let victim_rows: BTreeSet<i64> = victim_chunks(&eng, "victim");
        let vwins = vector_windows(&eng, &victim_rows);
        assert!(!vwins.is_empty());
        assert_eq!(found_in_rrv(dir.path(), &vwins), vwins.len());

        assert!(eng.delete("personal", "victim").unwrap());
        assert!(!eng.delete("personal", "victim").unwrap());
        assert_eq!(found_in_rrv(dir.path(), &vwins), 0, "vector bytes remain");
        assert_eq!(
            found_in_any_file(dir.path(), &vwins),
            0,
            "vector bytes remain"
        );

        assert_eq!(leaks(dir.path(), &wins), Vec::<String>::new());
        let conn = eng.store().conn();
        assert_eq!(count(conn, "SELECT count(*) FROM source"), 1);
        assert_eq!(count(conn, "SELECT count(*) FROM redaction"), 1); // the keeper's key
        for t in ["span", "source_block", "chunk"] {
            let n = count(conn, &format!("SELECT count(*) FROM {t}"));
            assert!(n > 0, "{t} lost the other source too");
        }
        assert!(keyword_rowids(&eng, &vwords[0]).is_empty());
        assert!(!keyword_rowids(&eng, &kwords[0]).is_empty());
        assert_consistent(&eng);
    });
}

#[test]
fn deleting_removes_vectors_from_aside_and_purge_temp_files() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        let (victim, vwords) = convo("victim", "victim", 12);
        let (keeper, kwords) = convo("keeper", "keeper", 12);
        eng.ingest("personal", &[victim, keeper]).unwrap();
        eng.run_jobs_with(&Fake).unwrap();

        // An aside file and a stray purge temp file, both holding the victim's vectors.
        let rrv = eng.vectors().unwrap().file().path().to_path_buf();
        let name = rrv.file_name().unwrap().to_string_lossy().into_owned();
        let aside = dir.path().join(format!("{name}.corrupt-1"));
        let temp = dir.path().join(format!("{name}.purge"));
        std::fs::copy(&rrv, &aside).unwrap();
        std::fs::copy(&rrv, &temp).unwrap();

        let mut needles = vwords.clone();
        needles.push(key("victim"));
        let wins = windows(&needles);
        let vwins = vector_windows(&eng, &victim_chunks(&eng, "victim"));
        assert!(!vwins.is_empty());
        assert_eq!(found_in_any_file(dir.path(), &vwins), vwins.len());
        assert!(!leaks(dir.path(), &wins).is_empty(), "scan finds nothing");

        assert!(eng.delete("personal", "victim").unwrap());
        assert!(!aside.exists(), "aside file left");
        assert!(!temp.exists(), "purge temp file left");
        assert_eq!(leaks(dir.path(), &wins), Vec::<String>::new());
        assert_eq!(
            found_in_any_file(dir.path(), &vwins),
            0,
            "vector bytes remain"
        );
        assert!(!keyword_rowids(&eng, &kwords[0]).is_empty());
        let v = eng.vectors().unwrap();
        assert!(
            !v.file()
                .search(&fake_vector(&kwords[0]), 10, None)
                .unwrap()
                .is_empty()
        );
        drop(v);
        assert_consistent(&eng);
    });
}

#[test]
fn searches_never_return_deleted_chunks_and_others_stay_intact() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        let (a, awords) = convo("a", "a", 10);
        let (b, bwords) = convo("b", "b", 10);
        eng.ingest("personal", &[a, b]).unwrap();
        eng.run_jobs_with(&Fake).unwrap();
        let gone: BTreeSet<i64> = chunk_rowids(eng.store().conn()).into_iter().collect();
        let a_rows: BTreeSet<i64> = awords
            .iter()
            .flat_map(|w| keyword_rowids(&eng, w))
            .collect();
        assert!(!a_rows.is_empty());

        eng.delete("personal", "a").unwrap();

        let left: BTreeSet<i64> = chunk_rowids(eng.store().conn()).into_iter().collect();
        let deleted: BTreeSet<i64> = gone.difference(&left).copied().collect();
        assert!(!deleted.is_empty() && !left.is_empty());
        for w in awords.iter().chain(&bwords) {
            for r in keyword_rowids(&eng, w) {
                assert!(!deleted.contains(&r), "keyword search returned {r}");
            }
        }
        for w in &bwords {
            assert!(!keyword_rowids(&eng, w).is_empty(), "{w} no longer found");
        }
        let v = eng.vectors().unwrap();
        for q in awords.iter().chain(&bwords) {
            let hits = v.file().search(&fake_vector(q), 1000, None).unwrap();
            assert_eq!(hits.len(), left.len());
            assert!(hits.iter().all(|h| !deleted.contains(&h.rowid)));
        }
        drop(v);
        assert_consistent(&eng);
    });
}

#[test]
fn rowids_keep_growing_after_the_newest_source_is_deleted() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        let (a, _) = convo("a", "a", 6);
        let (b, _) = convo("b", "b", 6);
        eng.ingest("personal", &[a, b]).unwrap();
        eng.run_jobs_with(&Fake).unwrap();
        let old_max = *chunk_rowids(eng.store().conn()).last().unwrap();

        eng.delete("personal", "b").unwrap();
        let (c, cwords) = convo("c", "c", 6);
        eng.ingest("personal", &[c]).unwrap();
        let rows = chunk_rowids(eng.store().conn());
        let new: Vec<i64> = rows.iter().copied().filter(|&r| r > old_max).collect();
        assert!(!new.is_empty());
        assert!(eng.store().doctor().unwrap().is_ok(),);
        let fake_encoded = {
            eng.run_jobs_with(&Fake).unwrap();
            vector_rowids(&eng)
        };
        for r in &new {
            assert!(fake_encoded.contains(r), "chunk {r} was never embedded");
        }
        assert!(!keyword_rowids(&eng, &cwords[0]).is_empty());
        assert_consistent(&eng);

        // Deleting everything and starting over still does not reuse a rowid.
        let top = *chunk_rowids(eng.store().conn()).last().unwrap();
        eng.delete("personal", "a").unwrap();
        eng.delete("personal", "c").unwrap();
        let (d, _) = convo("d", "d", 3);
        eng.ingest("personal", &[d]).unwrap();
        assert!(chunk_rowids(eng.store().conn())[0] > top);
        eng.run_jobs_with(&Fake).unwrap();
        assert_consistent(&eng);
    });
}

#[test]
fn deleting_right_after_an_append_leaves_nothing_behind() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut c = config(copy, models.path());
        c.chunking.max_chars = 250;
        let mut eng = Engine::open(dir.path(), c).unwrap();
        let (small, _) = convo("live", "live", 2);
        eng.ingest("personal", &[small]).unwrap();
        eng.run_jobs_with(&Fake).unwrap();
        let old_wins = vector_windows(&eng, &victim_chunks(&eng, "live"));
        assert_eq!(found_in_rrv(dir.path(), &old_wins), old_wins.len());
        // Append: the old tail chunk is replaced and its `unindex` job is still queued.
        let (big, words) = convo("live", "live", 9);
        eng.ingest("personal", &[big]).unwrap();
        let conn = eng.store().conn();
        assert!(count(conn, "SELECT count(*) FROM job WHERE kind = 'unindex'") > 0);

        eng.delete("personal", "live").unwrap();

        let conn = eng.store().conn();
        for t in ["source", "chunk", "kw_doc", "job", "span", "redaction"] {
            assert_eq!(count(conn, &format!("SELECT count(*) FROM {t}")), 0, "{t}");
        }
        assert_eq!(count(conn, "SELECT count(*) FROM kw_stat"), 0);
        let mut needles = words;
        needles.push(key("live"));
        assert_eq!(leaks(dir.path(), &windows(&needles)), Vec::<String>::new());
        // Even the vectors of the replaced chunk, still in the file as dead records.
        assert_eq!(found_in_rrv(dir.path(), &old_wins), 0);
        eng.run_jobs_with(&Fake).unwrap();
        assert_consistent(&eng);
        assert!(vector_rowids(&eng).is_empty());
    });
}

#[test]
fn every_version_of_a_rewritten_source_is_deleted() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        let (v1, w1) = convo("doc", "v1", 5);
        let (v2, w2) = convo("doc", "v2", 5); // not an append: a new version
        eng.ingest("personal", &[v1]).unwrap();
        eng.ingest("personal", &[v2]).unwrap();
        eng.run_jobs_with(&Fake).unwrap();
        let conn = eng.store().conn();
        assert_eq!(count(conn, "SELECT count(*) FROM source"), 2);
        assert_eq!(count(conn, "SELECT count(*) FROM source_version"), 1);

        assert!(eng.delete("personal", "doc").unwrap());

        let conn = eng.store().conn();
        for t in [
            "source",
            "source_version",
            "source_block",
            "chunk",
            "kw_doc",
        ] {
            assert_eq!(count(conn, &format!("SELECT count(*) FROM {t}")), 0, "{t}");
        }
        let needles: Vec<String> = w1.into_iter().chain(w2).collect();
        assert_eq!(leaks(dir.path(), &windows(&needles)), Vec::<String>::new());
        assert_consistent(&eng);
    });
}

#[test]
fn a_removal_cut_short_by_a_crash_is_finished_on_open() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        let (a, _) = convo("a", "a", 8);
        let (b, _) = convo("b", "b", 8);
        eng.ingest("personal", &[a, b]).unwrap();
        eng.run_jobs_with(&Fake).unwrap();
        drop(eng);

        // The transaction commits, then the process dies before the vectors are removed.
        let store = Store::open(dir.path().join("memory.db")).unwrap();
        let d = delete::delete_source(store.conn(), "personal", "a").unwrap();
        assert!(d.found && !d.chunks.is_empty());
        assert_eq!(delete::pending(store.conn()).unwrap(), d.chunks);
        drop(store);

        let eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        assert!(delete::pending(eng.store().conn()).unwrap().is_empty());
        assert_consistent(&eng);
    });
}

#[test]
fn deleting_without_an_embedder_purges_the_vector_files_too() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        let (a, words) = convo("a", "a", 6);
        let (b, bwords) = convo("b", "b", 6);
        eng.ingest("personal", &[a, b]).unwrap();
        eng.run_jobs_with(&Fake).unwrap();
        let wins = vector_windows(&eng, &victim_chunks(&eng, "a"));
        let kept = vector_windows(&eng, &victim_chunks(&eng, "b"));
        assert_eq!(found_in_rrv(dir.path(), &wins), wins.len());
        // A file set aside as corrupt, holding the deleted vectors.
        let rrv = eng.vectors().unwrap().file().path().to_path_buf();
        let aside = dir.path().join(format!(
            "{}.corrupt-1",
            rrv.file_name().unwrap().to_string_lossy()
        ));
        std::fs::copy(&rrv, &aside).unwrap();
        drop(eng);

        let mut c = Config::default();
        c.models.reranker = None; // default `cargo test` loads no real model (#25)
        c.models.embedder = None;
        let mut eng = Engine::open(dir.path(), c).unwrap();
        assert!(eng.delete("personal", "a").unwrap());
        assert!(keyword_rowids(&eng, &words[0]).is_empty());
        assert!(!keyword_rowids(&eng, &bwords[0]).is_empty());
        assert_eq!(leaks(dir.path(), &windows(&words)), Vec::<String>::new());
        assert_eq!(found_in_rrv(dir.path(), &wins), 0);
        assert!(!aside.exists(), "aside file left");
        assert_eq!(found_in_any_file(dir.path(), &wins), 0);
        assert_eq!(found_in_rrv(dir.path(), &kept), kept.len());
        let conn = eng.store().conn();
        assert_eq!(
            count(conn, "SELECT count(*) FROM pending_vector_removal"),
            0
        );
        if copy {
            let n = count(conn, "SELECT count(*) FROM vector");
            assert_eq!(n, victim_chunks_n(conn));
        }
        assert!(!eng.delete("personal", "a").unwrap());
        assert!(eng.store().doctor().unwrap().is_ok());
        drop(eng);

        // The embedder comes back and finds the other source's vectors intact.
        let eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        assert_consistent(&eng);
    });
}

fn victim_chunks_n(conn: &Connection) -> i64 {
    count(conn, "SELECT count(*) FROM chunk")
}

#[test]
fn a_source_without_chunks_is_still_scrubbed() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = Config::default();
    c.models.reranker = None; // default `cargo test` loads no real model (#25)
    c.models.embedder = None;
    let mut eng = Engine::open(dir.path(), c).unwrap();
    let marker = word("empty", 0);
    let doc = Document {
        id: "blank".into(),
        text: format!("my note {marker}"),
        ..Default::default()
    };
    eng.ingest("personal", &[doc]).unwrap();
    // No ingest path yields a chunkless source, so cut the chunks away (and their jobs).
    let conn = eng.store().conn();
    conn.execute_batch("DELETE FROM job; DELETE FROM chunk;")
        .unwrap();
    assert_eq!(count(conn, "SELECT count(*) FROM source"), 1);
    assert_eq!(count(conn, "SELECT count(*) FROM chunk"), 0);
    // The text is in the WAL until the deletion scrubs it.
    assert!(!leaks(dir.path(), &windows(std::slice::from_ref(&marker))).is_empty());
    assert!(eng.delete("personal", "blank").unwrap());
    assert_eq!(count(eng.store().conn(), "SELECT count(*) FROM source"), 0);
    assert_eq!(leaks(dir.path(), &windows(&[marker])), Vec::<String>::new());
}

#[test]
fn a_delete_drops_the_postings_file_and_a_crash_before_that_is_finished_on_open() {
    use rr_core::postings;
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        let (a, awords) = convo("a", "a", 8);
        let (b, bwords) = convo("b", "b", 8);
        let (c, cwords) = convo("c", "c", 8);
        eng.ingest("personal", &[a, b, c]).unwrap();
        eng.run_jobs_with(&Fake).unwrap();
        let file = postings::path(dir.path());
        assert!(file.exists());
        let wins = windows(&awords);
        assert!(leaks(dir.path(), &wins).contains(&"keyword.rrk".to_owned()));

        // A normal delete drops the file; searches use FTS5 until the next run_jobs.
        assert!(eng.delete("personal", "c").unwrap());
        assert!(!file.exists());
        assert_eq!(leaks(dir.path(), &windows(&cwords)), Vec::<String>::new());
        assert!(
            !eng.keyword_search("personal", &word("b", 0), 5)
                .unwrap()
                .is_empty()
        );
        assert!(!eng.keyword_postings_in_use());
        eng.run_jobs_with(&Fake).unwrap();
        assert!(file.exists());
        assert!(
            !eng.keyword_search("personal", &word("b", 0), 5)
                .unwrap()
                .is_empty()
        );
        assert!(eng.keyword_postings_in_use());
        drop(eng);

        // The transaction commits, then the process dies before anything is removed. A build
        // died too: its temp file holds terms as well.
        let store = Store::open(dir.path().join("memory.db")).unwrap();
        delete::delete_source(store.conn(), "personal", "a").unwrap();
        drop(store);
        std::fs::copy(&file, dir.path().join("keyword.rrk.tmp")).unwrap();
        assert!(leaks(dir.path(), &wins).contains(&"keyword.rrk".to_owned()));

        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        assert!(!file.exists());
        assert!(!dir.path().join("keyword.rrk.tmp").exists());
        assert_eq!(leaks(dir.path(), &wins), Vec::<String>::new());
        eng.run_jobs_with(&Fake).unwrap();
        assert!(postings::Reader::open(&file).is_ok());
        assert_eq!(leaks(dir.path(), &wins), Vec::<String>::new());
        assert!(
            !eng.keyword_search("personal", &bwords[0], 5)
                .unwrap()
                .is_empty()
        );
        assert_consistent(&eng);
    });
}

/// Words that share a 12-byte prefix: the keyword index keeps the shortest prefix that tells a
/// leaf's first word from the last of the leaf before it, so a deleted run of such words can leave
/// a 13-byte separator that FTS5 `secure-delete` does not zero. `scrub` must catch it (#29 F).
#[test]
fn a_separator_of_a_deleted_word_run_does_not_survive() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut c = config(false, models.path());
    c.chunking.max_chars = 600;
    let mut eng = Engine::open(dir.path(), c).unwrap();
    let make = |range: std::ops::Range<usize>| -> (String, Vec<String>) {
        let ws: Vec<String> = range.map(|i| format!("qzjxkwvbhmpt{i:05}")).collect();
        (ws.join(" "), ws)
    };
    let (keep_text, keep_words) = make(0..6000);
    let (gone_text, gone_words) = make(6000..6400);
    let doc = |id: &str, t: String| Document {
        id: id.into(),
        text: t.clone(),
        parts: vec![t],
        ..Default::default()
    };
    eng.ingest(
        "personal",
        &[doc("keep", keep_text), doc("gone", gone_text)],
    )
    .unwrap();
    eng.run_jobs_with(&Fake).unwrap();
    // The shared prefix is in the kept words too: scan for the windows only deleted words have.
    let kept = windows(&keep_words);
    let wins: BTreeSet<Vec<u8>> = windows(&gone_words).difference(&kept).cloned().collect();
    assert!(!wins.is_empty());
    assert!(!leaks(dir.path(), &wins).is_empty(), "scan finds nothing");
    assert!(eng.delete("personal", "gone").unwrap());
    assert_eq!(leaks(dir.path(), &wins), Vec::<String>::new());
    let c = eng.store().conn();
    c.execute("INSERT INTO kw(kw) VALUES ('integrity-check')", [])
        .unwrap();
}

// ---- review round 1: separators after the first optimize, kw_code, queued unindex jobs ----

fn ascii_doc(id: &str, ws: &[String]) -> Document {
    let t = ws.join(" ");
    Document {
        id: id.into(),
        text: t.clone(),
        parts: vec![t],
        ..Default::default()
    }
}

fn run_words(range: std::ops::Range<usize>) -> Vec<String> {
    range.map(|i| format!("qzjxkwvbhmpt{i:05}")).collect()
}

/// Windows only the deleted words have (the shared prefix is in the kept words too).
fn only_in(gone: &[String], kept: &[String]) -> BTreeSet<Vec<u8>> {
    windows(gone).difference(&windows(kept)).cloned().collect()
}

/// Several deletes in a row, each leaving separators behind, on an index that has already been
/// optimised: no 8-byte window of any deleted word may stay after any of them. (`optimize` does
/// nothing on an index of one segment, so a scrub that relies on it leaks from the second delete on.)
#[test]
fn separators_are_repaired_on_every_delete_not_only_the_first() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut c = config(false, models.path());
    c.chunking.max_chars = 600;
    let mut eng = Engine::open(dir.path(), c).unwrap();
    let keep = run_words(0..6000);
    let groups: Vec<Vec<String>> = (0..6)
        .map(|g| run_words(6000 + g * 300..6000 + (g + 1) * 300))
        .collect();
    let mut docs = vec![ascii_doc("keep", &keep)];
    for (g, ws) in groups.iter().enumerate() {
        docs.push(ascii_doc(&format!("gone{g}"), ws));
    }
    eng.ingest("personal", &docs).unwrap();
    eng.run_jobs_with(&Fake).unwrap();
    // Delete in an order that leaves neighbours live: middle groups first, the last group last.
    let mut alive = vec![true; groups.len()];
    for g in [2usize, 0, 4, 1, 3, 5] {
        // Windows that no live document has.
        let mut live = keep.clone();
        for (h, ws) in groups.iter().enumerate() {
            if h != g && alive[h] {
                live.extend(ws.iter().cloned());
            }
        }
        alive[g] = false;
        let wins = only_in(&groups[g], &live);
        assert!(
            !leaks(dir.path(), &wins).is_empty(),
            "group {g}: the scan finds nothing to start with"
        );
        assert!(eng.delete("personal", &format!("gone{g}")).unwrap());
        assert_eq!(
            leaks(dir.path(), &wins),
            Vec::<String>::new(),
            "group {g} left a trace"
        );
        eng.store()
            .conn()
            .execute("INSERT INTO kw(kw) VALUES ('integrity-check')", [])
            .unwrap();
    }
    // What is left still answers.
    assert!(!keyword_rowids(&eng, &keep[100]).is_empty());
}

/// A store with a multi-leaf `kw_idx`: 6,000 live words `qzjxkwvbhmptNNNNN`.
fn planted_store() -> (tempfile::TempDir, tempfile::TempDir, Engine, Vec<String>) {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut c = config(false, models.path());
    c.chunking.max_chars = 600;
    let mut eng = Engine::open(dir.path(), c).unwrap();
    let keep = run_words(0..6000);
    eng.ingest("personal", &[ascii_doc("keep", &keep)]).unwrap();
    eng.run_jobs_with(&Fake).unwrap();
    (dir, models, eng, keep)
}

/// Adjacent rows `(segid, term, next term)` of `kw_idx`, terms with their leading `0`.
fn idx_pairs(conn: &Connection) -> Vec<(i64, Vec<u8>, Vec<u8>)> {
    let rows: Vec<(i64, Vec<u8>)> = conn
        .prepare("SELECT segid, CAST(term AS BLOB) FROM kw_idx ORDER BY segid, term")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    rows.windows(2)
        .filter(|w| w[0].0 == w[1].0)
        .map(|w| (w[0].0, w[0].1.clone(), w[1].1.clone()))
        .collect()
}

fn idx_has(conn: &Connection, piece: &[u8]) -> bool {
    conn.prepare("SELECT CAST(term AS BLOB) FROM kw_idx")
        .unwrap()
        .query_map([], |r| r.get::<_, Vec<u8>>(0))
        .unwrap()
        .any(|t| t.unwrap().windows(piece.len()).any(|w| w == piece))
}

fn live_term(conn: &Connection, sql: &str, key: &[u8]) -> Option<Vec<u8>> {
    conn.query_row(
        &format!("SELECT CAST(term AS BLOB) FROM kw_instance WHERE {sql} LIMIT 1"),
        [key],
        |r| r.get(0),
    )
    .ok()
}

fn set_term(conn: &Connection, seg: i64, old: &[u8], new: &[u8]) {
    let n = conn
        .execute(
            "UPDATE kw_idx SET term = ?3 WHERE segid = ?1 AND term = ?2",
            rusqlite::params![seg, old, new],
        )
        .unwrap();
    assert_eq!(n, 1);
}

fn removed_word(w: &[u8]) -> rr_core::keyword::Removed {
    rr_core::keyword::Removed {
        words: vec![w.to_vec()],
        grams: Vec::new(),
    }
}

fn assert_sound_and_same(eng: &Engine, keep: &[String]) {
    let conn = eng.store().conn();
    conn.execute("INSERT INTO kw(kw) VALUES ('integrity-check')", [])
        .unwrap();
    for w in [&keep[0], &keep[2999], &keep[5999]] {
        assert_eq!(keyword_rowids(eng, w).len(), 1, "{w}");
    }
}

/// A separator past every live term has no live successor to move to: the table is rewritten.
/// (Built by hand: a real delete usually frees whole leaves instead.)
#[test]
fn a_separator_with_no_live_successor_forces_a_rewrite() {
    let (_dir, _models, eng, keep) = planted_store();
    let conn = eng.store().conn();
    let (seg, last, _) = idx_pairs(conn).pop().unwrap();
    let planted = b"0zzzzzzzzzzzz".to_vec();
    assert!(planted > last);
    set_term(conn, seg, &last, &planted);
    assert!(idx_has(conn, b"zzzzzzzzzzzz"));
    let did = delete::scrub(conn, Some(&removed_word(b"zzzzzzzzzzzz00001"))).unwrap();
    assert_eq!(
        did,
        delete::Scrubbed {
            repaired: 0,
            rewritten: 1
        }
    );
    assert!(
        !idx_has(conn, b"zzzzzzzzzzzz"),
        "the planted separator stayed"
    );
    assert_sound_and_same(&eng, &keep);
}

/// The first live term after a separator is at or past the next separator: moving it there would
/// break the order, so the table is rewritten.
#[test]
fn a_separator_whose_successor_crosses_the_next_one_forces_a_rewrite() {
    let (_dir, _models, eng, keep) = planted_store();
    let conn = eng.store().conn();
    let mut done = false;
    for (seg, prev, next) in idx_pairs(conn) {
        if prev.len() < 2 {
            continue; // the first row of a segment has no term
        }
        let next_piece = &next[1..];
        // The largest live term below `next`, and a piece just above it (no live term starts
        // with it, and the first live term at or after it is `next`'s or later).
        let below: Option<Vec<u8>> = conn
            .query_row(
                "SELECT CAST(term AS BLOB) FROM kw_instance WHERE term < CAST(?1 AS TEXT) ORDER BY term DESC LIMIT 1",
                [next_piece],
                |r| r.get(0),
            )
            .ok();
        let Some(below) = below else { continue };
        let mut piece = below.clone();
        piece.push(b'a');
        let planted: Vec<u8> = std::iter::once(b'0').chain(piece.iter().copied()).collect();
        if planted <= prev || planted >= next || piece.len() < 8 {
            continue;
        }
        if live_term(conn, "term >= CAST(?1 AS TEXT) ORDER BY term", &piece)
            .is_none_or(|n| !(n.as_slice() >= next_piece))
        {
            continue;
        }
        set_term(conn, seg, &prev, &planted);
        let mut word = piece.clone();
        word.push(b'x');
        let did = delete::scrub(conn, Some(&removed_word(&word))).unwrap();
        assert_eq!(
            did,
            delete::Scrubbed {
                repaired: 0,
                rewritten: 1
            }
        );
        assert!(!idx_has(conn, &piece), "the planted separator stayed");
        done = true;
        break;
    }
    assert!(done, "no pair of leaves to build the case on");
    assert_sound_and_same(&eng, &keep);
}

/// The ordinary case: the first live term after the separator is still below the next separator,
/// so it moves in place and nothing is rewritten. The state is valid, as after a real delete of a
/// leaf's first word: the separator of a leaf `cur` is replaced by the previous leaf's last term
/// plus a letter (above every live term before it, below the leaf's first term `f`), so the first
/// live term after it is `f` itself.
#[test]
fn a_separator_with_a_live_successor_is_moved_in_place() {
    let (_dir, _models, eng, keep) = planted_store();
    let conn = eng.store().conn();
    let rows: Vec<(i64, Vec<u8>)> = conn
        .prepare("SELECT segid, CAST(term AS BLOB) FROM kw_idx ORDER BY segid, term")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let mut done = false;
    for w in rows.windows(3) {
        let ((s0, prev), (s1, cur), (s2, next)) = (&w[0], &w[1], &w[2]);
        if s0 != s1 || s1 != s2 || prev.len() < 2 || cur.len() < 2 {
            continue;
        }
        let Some(last_before) = live_term(
            conn,
            "term < CAST(?1 AS TEXT) ORDER BY term DESC",
            &cur[1..],
        ) else {
            continue;
        };
        let mut piece = last_before.clone();
        piece.push(b'a');
        let planted: Vec<u8> = std::iter::once(b'0').chain(piece.iter().copied()).collect();
        let Some(f) = live_term(conn, "term >= CAST(?1 AS TEXT) ORDER BY term", &piece) else {
            continue;
        };
        let new: Vec<u8> = std::iter::once(b'0').chain(f.iter().copied()).collect();
        if planted <= *prev
            || planted >= *cur
            || piece.len() < 8
            || new >= *next
            || !f.starts_with(&cur[1..])
        {
            continue;
        }
        set_term(conn, *s1, cur, &planted);
        let mut word = piece.clone();
        word.push(b'x');
        let did = delete::scrub(conn, Some(&removed_word(&word))).unwrap();
        assert_eq!(
            did,
            delete::Scrubbed {
                repaired: 1,
                rewritten: 0
            }
        );
        assert!(!idx_has(conn, &piece), "the planted separator stayed");
        done = true;
        break;
    }
    assert!(done, "no leaf to build the case on");
    assert_sound_and_same(&eng, &keep);
}

/// Whether any window occurs in any store file: one hash set of each file's 8-byte windows, so a
/// big set of windows is not scanned once per window.
fn any_window(dir: &Path, wins: &BTreeSet<Vec<u8>>) -> bool {
    store_files(dir).iter().any(|f| {
        let bytes = std::fs::read(f).unwrap();
        let all: std::collections::HashSet<&[u8]> = bytes.windows(8).collect();
        wins.iter().any(|w| all.contains(&w[..]))
    })
}

/// `kw_code` holds trigrams of raw text: a deleted code source in CJK leaves 9-byte separators.
#[test]
fn a_deleted_cjk_code_source_leaves_no_separator_in_kw_code() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut c = config(false, models.path());
    c.chunking.max_chars = 600;
    let mut eng = Engine::open(dir.path(), c).unwrap();
    // 40 characters. The kept text never has a trigram that ends in the upper 20; the deleted text
    // does, so its trigrams are unique to it and sit among kept trigrams that share their first two
    // characters: the separators FTS5 keeps between leaves are then 8 to 9 bytes of a deleted term.
    let mut x = 0x2545F4914F6CDD1Du64;
    let mut cjk = |n: usize, restrict: bool| -> String {
        let mut v: Vec<u32> = Vec::new();
        for _ in 0..n {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let mut c = (x % 40) as u32;
            if restrict && v.len() >= 2 && c >= 20 {
                c -= 20;
            }
            v.push(c);
        }
        v.into_iter()
            .map(|c| char::from_u32(0x4e00 + c).unwrap())
            .collect()
    };
    let (keep, gone) = (cjk(30_000, true), cjk(15_000, false));
    let ns = rr_core::id::Namespace::new("personal").unwrap();
    for (id, t) in [("keep.rs", &keep), ("gone.rs", &gone)] {
        let mut src = rr_core::normalise::normalise(
            rr_core::normalise::Format::Text,
            id,
            t.as_bytes(),
            Default::default(),
        )
        .unwrap()
        .remove(0);
        src.kind = rr_core::normalise::Kind::Code;
        eng.ingest_source(&ns, &src).unwrap();
    }
    eng.run_jobs_with(&Fake).unwrap();
    let keep_w: Vec<String> = vec![keep.clone()];
    let wins: BTreeSet<Vec<u8>> = windows(std::slice::from_ref(&gone))
        .difference(&windows(&keep_w))
        .cloned()
        .collect();
    assert!(any_window(dir.path(), &wins), "scan finds nothing");
    assert!(eng.delete("personal", "gone.rs").unwrap());
    assert!(
        !any_window(dir.path(), &wins),
        "a window of the deleted code is left"
    );
    eng.store()
        .conn()
        .execute(
            "INSERT INTO kw_code(kw_code) VALUES ('integrity-check')",
            [],
        )
        .unwrap();
}

/// A crash after the deletion's transaction and before the scrub leaves `pending_vector_removal`
/// set, so the next open finishes both, separators included.
#[test]
fn a_crash_before_the_scrub_is_finished_on_open_separators_included() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut c = config(false, models.path());
    c.chunking.max_chars = 600;
    let keep = run_words(0..6000);
    let gone = run_words(6000..6400);
    {
        let mut eng = Engine::open(dir.path(), c.clone()).unwrap();
        eng.ingest(
            "personal",
            &[ascii_doc("keep", &keep), ascii_doc("gone", &gone)],
        )
        .unwrap();
        eng.run_jobs_with(&Fake).unwrap();
    }
    let wins = only_in(&gone, &keep);
    {
        let store = Store::open(dir.path().join("memory.db")).unwrap();
        let d = delete::delete_source(store.conn(), "personal", "gone").unwrap();
        assert!(d.found);
        assert!(!delete::pending(store.conn()).unwrap().is_empty());
    }
    assert!(
        !leaks(dir.path(), &wins).is_empty(),
        "crash state has no trace"
    );
    let eng = Engine::open(dir.path(), c).unwrap();
    assert!(delete::pending(eng.store().conn()).unwrap().is_empty());
    assert_eq!(leaks(dir.path(), &wins), Vec::<String>::new());
    drop(eng);
}

/// A store at schema 11 whose replaced chunk still has its `unindex` job queued: migrating must
/// keep the job, because it also removes the chunk's vector.
fn store_at_11_with_a_queued_unindex(
    copy: bool,
) -> (tempfile::TempDir, tempfile::TempDir, i64, BTreeSet<Vec<u8>>) {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut c = config(copy, models.path());
    c.chunking.max_chars = 250;
    let mut eng = Engine::open(dir.path(), c).unwrap();
    let (small, _) = convo("live", "live", 2);
    eng.ingest("personal", &[small]).unwrap();
    eng.run_jobs_with(&Fake).unwrap();
    let old = victim_chunks(&eng, "live");
    let wins = vector_windows(&eng, &old);
    let (big, _) = convo("live", "live", 9);
    eng.ingest("personal", &[big]).unwrap(); // replaces the tail chunk: an `unindex` job is queued
    let conn = eng.store().conn();
    assert!(count(conn, "SELECT count(*) FROM job WHERE kind = 'unindex'") > 0);
    let gone: i64 = conn
        .query_row(
            "SELECT target_id FROM job WHERE kind = 'unindex' LIMIT 1",
            [],
            |r| r.get(0),
        )
        .unwrap();
    // Back to schema 11.
    conn.execute_batch(
        "DROP TABLE kw_instance; DROP TABLE kw; DROP TABLE kw_code; DROP TABLE chunk_unindex;
         DROP INDEX chunk_span_first; DROP INDEX chunk_span_last;
         CREATE VIRTUAL TABLE kw USING fts5(body, content = '', contentless_delete = 1, tokenize = \"ascii tokenchars '_'\");
         CREATE VIRTUAL TABLE kw_instance USING fts5vocab(kw, instance);
         CREATE VIRTUAL TABLE kw_code USING fts5(body, content = '', contentless_delete = 1, tokenize = 'trigram');
         PRAGMA user_version = 11;",
    )
    .unwrap();
    drop(eng);
    (dir, models, gone, wins)
}

#[test]
fn migration_keeps_queued_unindex_jobs_and_run_jobs_removes_the_vector() {
    both(|copy| {
        let (dir, models, gone, wins) = store_at_11_with_a_queued_unindex(copy);
        let mut c = config(copy, models.path());
        c.chunking.max_chars = 250;
        let mut eng = Engine::open(dir.path(), c).unwrap();
        assert!(
            count(
                eng.store().conn(),
                "SELECT count(*) FROM job WHERE kind = 'unindex'"
            ) > 0
        );
        eng.run_jobs_with(&Fake).unwrap();
        assert!(
            !eng.vectors().unwrap().file().contains(gone),
            "the replaced chunk's vector stayed"
        );
        assert_consistent(&eng);
        let _ = wins;
    });
}

#[test]
fn deleting_after_migration_finds_the_vector_of_a_replaced_chunk() {
    both(|copy| {
        let (dir, models, gone, wins) = store_at_11_with_a_queued_unindex(copy);
        let mut c = config(copy, models.path());
        c.chunking.max_chars = 250;
        let mut eng = Engine::open(dir.path(), c).unwrap();
        assert!(eng.vectors().unwrap().file().contains(gone));
        assert!(eng.delete("personal", "live").unwrap());
        // Every file but the migration's backup, which keeps the old store by design (ADR-0012).
        for f in store_files(dir.path()) {
            if f.to_string_lossy().contains(".bak") {
                continue;
            }
            let b = std::fs::read(&f).unwrap();
            assert!(
                !wins.iter().any(|w| b.windows(16).any(|x| x == &w[..])),
                "vector bytes remain in {f:?}"
            );
        }
    });
}
