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
