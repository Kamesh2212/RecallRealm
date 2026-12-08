//! Write path: atomic, idempotent, append-only ingest with index jobs.

use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use rr_core::chunk::{Chars, Chunker};
use rr_core::codec::{self, Dictionary};
use rr_core::id::Namespace;
use rr_core::normalise::{self, Format, Options, Source};
use rr_core::store::ingest::{self, Ingested, JOB_INDEX, JOB_UNINDEX, Outcome};
use rr_core::store::{Store, text};
use rusqlite::Connection;

fn chunker() -> Chunker {
    Chunker {
        max: 300,
        overlap: 0,
        measure: Chars,
    }
}

fn ns(s: &str) -> Namespace {
    Namespace::new(s).unwrap()
}

/// A Claude Code transcript of `n` turns (turn `i` is the same in every transcript).
fn jsonl(n: usize, salt: &str) -> String {
    (0..n)
        .map(|i| {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            let body = format!("turn {i}{salt}: ").repeat(1 + (i * 7) % 23) + "ünïcödé";
            serde_json::json!({"type": role, "uuid": format!("u{i}"), "sessionId": "sess",
                "timestamp": format!("2026-12-06T10:{:02}:00Z", i % 60),
                "message": {"role": role, "content": body}})
            .to_string()
                + "\n"
        })
        .collect()
}

fn source(n: usize) -> Source {
    normalise::normalise(
        Format::ClaudeCode,
        "t",
        jsonl(n, "").as_bytes(),
        Options::default(),
    )
    .unwrap()
    .remove(0)
}

fn put(c: &Connection, ns_: &str, src: &Source) -> Ingested {
    ingest::ingest(c, &ns(ns_), src, &chunker(), &Dictionary::None).unwrap()
}

fn count(c: &Connection, sql: &str) -> i64 {
    c.query_row(sql, [], |r| r.get(0)).unwrap()
}

/// Rows per table, to show that a no-op wrote nothing.
fn census(c: &Connection) -> Vec<i64> {
    ["source", "source_block", "span", "chunk", "job"]
        .iter()
        .map(|t| count(c, &format!("SELECT count(*) FROM {t}")))
        .collect()
}

fn chunk_ranges(c: &Connection, source_id: i64) -> Vec<(i64, i64)> {
    let mut st = c
        .prepare("SELECT start, \"end\" FROM chunk WHERE source_id = ?1 ORDER BY start")
        .unwrap();
    st.query_map([source_id], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

fn span_rows(c: &Connection, source_id: i64) -> Vec<(Vec<u8>, i64, i64, Option<String>)> {
    let mut st = c
        .prepare(
            "SELECT id, start, \"end\", external_id FROM span WHERE source_id = ?1 ORDER BY seq",
        )
        .unwrap();
    st.query_map([source_id], |r| {
        Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
    })
    .unwrap()
    .map(Result::unwrap)
    .collect()
}

/// Store-wide invariants: doctor, readable text, exactly one index job per live chunk.
fn check(store: &Store) {
    let c = store.conn();
    let report = store.doctor().unwrap();
    assert!(report.is_ok(), "{:?}", report.findings);
    let ids: Vec<i64> = c
        .prepare("SELECT id FROM source")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    for id in ids {
        text::read_all(c, id, &Dictionary::None).unwrap();
    }
    assert_eq!(
        count(
            c,
            &format!(
                "SELECT count(*) FROM chunk c WHERE (SELECT count(*) FROM job WHERE kind = '{JOB_INDEX}' AND target_id = c.rowid) != 1"
            )
        ),
        0,
        "chunks without exactly one index job"
    );
    assert_eq!(
        count(
            c,
            &format!(
                "SELECT count(*) FROM job j WHERE kind = '{JOB_INDEX}' AND NOT EXISTS (SELECT 1 FROM chunk WHERE rowid = j.target_id)"
            )
        ),
        0,
        "index jobs for missing chunks"
    );
}

#[test]
fn identical_reingest_is_a_no_op() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("memory.db")).unwrap();
    let c = store.conn();
    let src = source(40);
    let first = put(c, "personal", &src);
    assert_eq!(first.outcome, Outcome::Created);
    assert_eq!((first.spans_added, first.version), (40, 1));
    let before = census(c);
    let again = put(c, "personal", &src);
    assert_eq!(again.outcome, Outcome::Unchanged);
    assert_eq!(census(c), before);
    // same text in another namespace is an independent record
    assert_eq!(put(c, "work", &src).outcome, Outcome::Created);
    check(&store);
}

#[test]
fn growing_transcript_stores_only_new_turns_and_matches_one_shot() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("memory.db")).unwrap();
    let c = store.conn();
    let mut n = 0;
    let mut removed = 0;
    for step in [1, 1, 2, 5, 1, 3, 10, 1, 1, 15] {
        n += step;
        let got = put(c, "personal", &source(n));
        assert_eq!(
            got.outcome,
            if n == step {
                Outcome::Created
            } else {
                Outcome::Appended
            }
        );
        assert_eq!(got.spans_added, step, "after {n} turns");
        assert!(got.chunks_removed <= 1);
        removed += got.chunks_removed as i64;
        check(&store);
    }
    assert_eq!(count(c, "SELECT count(*) FROM source"), 1);
    let id: i64 = c
        .query_row("SELECT id FROM source", [], |r| r.get(0))
        .unwrap();
    let full = source(n);
    assert_eq!(text::read_all(c, id, &Dictionary::None).unwrap(), full.text);
    assert_eq!(
        count(
            c,
            &format!("SELECT count(*) FROM job WHERE kind = '{JOB_UNINDEX}'")
        ),
        removed
    );

    // a one-shot ingest of the final transcript gives the same spans, ids and chunks
    let dir2 = tempfile::tempdir().unwrap();
    let other = Store::open(dir2.path().join("memory.db")).unwrap();
    let o = put(other.conn(), "personal", &full);
    assert_eq!(span_rows(c, id), span_rows(other.conn(), o.source_id));
    assert_eq!(chunk_ranges(c, id), chunk_ranges(other.conn(), o.source_id));
    let ids = |c: &Connection| -> Vec<Vec<u8>> {
        c.prepare("SELECT id FROM chunk ORDER BY start")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect()
    };
    assert_eq!(ids(c), ids(other.conn()));
    assert_eq!(span_rows(c, id)[3].3.as_deref(), Some("u3"));
}

#[test]
fn rewrite_creates_a_linked_version_and_keeps_the_old_one() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("memory.db")).unwrap();
    let c = store.conn();
    let v1 = put(c, "personal", &source(12));
    let edited = normalise::normalise(
        Format::ClaudeCode,
        "t",
        jsonl(12, "!").as_bytes(),
        Options::default(),
    )
    .unwrap()
    .remove(0);
    let v2 = put(c, "personal", &edited);
    assert_eq!((v2.outcome, v2.version), (Outcome::NewVersion, 2));
    let prev: i64 = c
        .query_row(
            "SELECT previous_source_id FROM source_version WHERE source_id = ?1",
            [v2.source_id],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(prev, v1.source_id);
    assert_eq!(
        text::read_all(c, v1.source_id, &Dictionary::None).unwrap(),
        source(12).text
    );
    // a shorter transcript is not an append either
    assert_eq!(put(c, "personal", &source(5)).outcome, Outcome::NewVersion);
    // and growing the latest version appends to it
    assert_eq!(put(c, "personal", &source(9)).outcome, Outcome::Appended);
    check(&store);
}

fn retired(c: &Connection) -> Vec<i64> {
    let mut st = c
        .prepare("SELECT chunk FROM chunk_retired ORDER BY seq")
        .unwrap();
    st.query_map([], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

fn chunk_rows(c: &Connection, source_id: i64) -> Vec<i64> {
    let mut st = c
        .prepare("SELECT rowid FROM chunk WHERE source_id = ?1 ORDER BY rowid")
        .unwrap();
    st.query_map([source_id], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

#[test]
fn ingest_and_delete_log_retired_chunks_and_record_time() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("memory.db")).unwrap();
    let c = store.conn();
    let v1 = put(c, "personal", &source(5));
    assert!(retired(c).is_empty(), "a new source retires nothing");
    let unset = count(c, "SELECT count(*) FROM chunk WHERE recorded_at IS NULL");
    assert_eq!(unset, 0, "every chunk records when it was learned");

    // An append retires exactly the chunks it deletes.
    let mut gone = Vec::new();
    for n in 6..=12 {
        let before = chunk_rows(c, v1.source_id);
        let grown = put(c, "personal", &source(n));
        assert_eq!(grown.outcome, Outcome::Appended);
        let after = chunk_rows(c, v1.source_id);
        let removed: Vec<i64> = before
            .iter()
            .copied()
            .filter(|r| !after.contains(r))
            .collect();
        assert_eq!(removed.len(), grown.chunks_removed);
        gone.extend(removed);
        assert_eq!(retired(c), gone);
    }
    assert!(!gone.is_empty(), "some append replaced a chunk");
    let after = chunk_rows(c, v1.source_id);

    // A rewrite retires every chunk of the previous version, which stays stored.
    let edited = normalise::normalise(
        Format::ClaudeCode,
        "t",
        jsonl(12, "!").as_bytes(),
        Options::default(),
    )
    .unwrap()
    .remove(0);
    let v2 = put(c, "personal", &edited);
    assert_eq!(v2.outcome, Outcome::NewVersion);
    let mut want = gone.clone();
    want.extend(&after);
    assert_eq!(retired(c), want);
    assert_eq!(
        chunk_rows(c, v1.source_id),
        after,
        "old version kept as evidence"
    );

    // A delete retires the chunks it removes.
    let latest = chunk_rows(c, v2.source_id);
    let identity: String = c
        .query_row(
            "SELECT identity FROM source WHERE id = ?1",
            [v2.source_id],
            |r| r.get(0),
        )
        .unwrap();
    let deleted = rr_core::store::delete::delete_source(c, "personal", &identity).unwrap();
    assert!(deleted.found);
    let log = retired(c);
    for r in &latest {
        assert!(log.contains(r), "deleted chunk {r} not logged");
    }
    check(&store);
}

#[test]
fn engine_ingests_documents() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = rr_core::Engine::open(dir.path(), rr_core::Config::default()).unwrap();
    let doc = rr_core::Document {
        id: "s1".into(),
        text: String::new(),
        time: "2023/05/30 (Tue) 23:40".into(),
        parts: vec!["I moved to Lisbon.".into(), "Nice!".into()],
        speakers: vec!["user".into(), "assistant".into()],
    };
    assert_eq!(
        eng.ingest("personal", std::slice::from_ref(&doc)).unwrap(),
        1
    );
    assert_eq!(eng.ingest("personal", &[doc]).unwrap(), 1);
    let c = eng.store().conn();
    assert_eq!(count(c, "SELECT count(*) FROM span"), 2);
    assert_eq!(count(c, "SELECT count(*) FROM span WHERE role = 'user'"), 1);
    assert_eq!(count(c, "SELECT created_at FROM source"), 1_685_490_000_000);
}

// ---- crash safety ------------------------------------------------------------------------

/// Every transcript state the worker can have written: text digest -> spans and chunks.
fn expected_states() -> HashMap<[u8; 32], Source> {
    let mut m = HashMap::new();
    for salt in ["", "!"] {
        for n in 0..=KILL_TURNS {
            let s = normalise::normalise(
                Format::ClaudeCode,
                "t",
                jsonl(n, salt).as_bytes(),
                Options::default(),
            )
            .unwrap()
            .remove(0);
            m.insert(codec::sha256(&s.text), s);
        }
    }
    m
}

const KILL_TURNS: usize = 40;

/// Child process for `kill_during_ingest_leaves_no_partial_rows`: ingests growing transcripts
/// (and rewrites) until killed.
#[test]
#[ignore = "child process of kill_during_ingest_leaves_no_partial_rows"]
fn kill_worker() {
    let Ok(dir) = std::env::var("RR_KILL_DIR") else {
        return;
    };
    let store = Store::open(Path::new(&dir).join("memory.db")).unwrap();
    let rounds: usize = std::env::var("RR_KILL_ROUND").unwrap().parse().unwrap();
    let mut round = rounds * 1000;
    loop {
        round += 1;
        let id = format!("t{round}");
        for n in 1..=KILL_TURNS {
            let mut s = normalise::normalise(
                Format::ClaudeCode,
                "t",
                jsonl(n, "").as_bytes(),
                Options::default(),
            )
            .unwrap()
            .remove(0);
            s.identity = id.clone();
            put(store.conn(), "personal", &s);
        }
        let mut s = normalise::normalise(
            Format::ClaudeCode,
            "t",
            jsonl(KILL_TURNS, "!").as_bytes(),
            Options::default(),
        )
        .unwrap()
        .remove(0);
        s.identity = id;
        put(store.conn(), "personal", &s);
    }
}

#[test]
fn kill_during_ingest_leaves_no_partial_rows() {
    let dir = tempfile::tempdir().unwrap();
    let states = expected_states();
    let exe = std::env::current_exe().unwrap();
    let mut sources_seen = 0;
    for round in 0..10u64 {
        let mut child = std::process::Command::new(&exe)
            .args([
                "kill_worker",
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("RR_KILL_DIR", dir.path())
            .env("RR_KILL_ROUND", round.to_string())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        std::thread::sleep(Duration::from_millis(150 + (round * 97) % 400));
        child.kill().unwrap();
        child.wait().unwrap();

        let store = Store::open(dir.path().join("memory.db")).unwrap();
        check(&store);
        let c = store.conn();
        let rows: Vec<(i64, Vec<u8>)> = c
            .prepare("SELECT id, sha256 FROM source")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        for (id, sha) in &rows {
            let sha: [u8; 32] = sha.as_slice().try_into().unwrap();
            // the stored text is a complete transcript state, with exactly its spans and chunks
            let want = states
                .get(&sha)
                .expect("stored text is not a state the worker wrote");
            let spans: Vec<(i64, i64)> =
                span_rows(c, *id).into_iter().map(|r| (r.1, r.2)).collect();
            let want_spans: Vec<(i64, i64)> = want
                .spans
                .iter()
                .map(|s| (s.start as i64, s.end as i64))
                .collect();
            assert_eq!(spans, want_spans, "source {id}");
            let want_chunks: Vec<(i64, i64)> = chunker()
                .chunk(&want.text, &want.spans)
                .iter()
                .map(|ch| (ch.range().start as i64, ch.range().end as i64))
                .collect();
            assert_eq!(chunk_ranges(c, *id), want_chunks, "source {id}");
        }
        let partial = rows
            .iter()
            .filter(|(_, sha)| {
                let sha: [u8; 32] = sha.as_slice().try_into().unwrap();
                states[&sha].spans.len() < KILL_TURNS
            })
            .count();
        eprintln!(
            "round {round}: {} source versions, {partial} cut off mid-transcript",
            rows.len()
        );
        sources_seen = rows.len();
    }
    assert!(
        sources_seen >= 10,
        "the worker never got going ({sources_seen} sources)"
    );
}

// ---- latency -----------------------------------------------------------------------------

/// A hook call: re-read the whole transcript file, normalise, redact and ingest (an append of two
/// turns). Run with `--release --ignored`.
#[test]
#[ignore = "timing; run with --release"]
fn hook_append_latency() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("memory.db")).unwrap();
    let c = store.conn();
    let file = dir.path().join("t.jsonl");
    let mut times = Vec::new();
    let mut norm: Vec<Duration> = Vec::new();
    let mut read: Vec<Duration> = Vec::new();
    let mut engine_times: Vec<Duration> = Vec::new();
    for n in (200..=600).step_by(2) {
        std::fs::write(&file, jsonl(n, "")).unwrap();
        let t = Instant::now();
        let bytes = std::fs::read(&file).unwrap();
        read.push(t.elapsed());
        let mut src = normalise::normalise(Format::ClaudeCode, "t", &bytes, Options::default())
            .unwrap()
            .remove(0);
        norm.push(t.elapsed());
        // the hook path redacts the whole text before writing
        let red = rr_core::redact::redact(&mut src, false);
        let got = ingest::ingest_redacted(
            c,
            &ns("personal"),
            &src,
            &red,
            &chunker(),
            &Dictionary::None,
        )
        .unwrap();
        times.push(t.elapsed());
        engine_times.push(t.elapsed() - read[read.len() - 1]);
        assert!(n == 200 || got.outcome == Outcome::Appended);
    }
    let created = times.remove(0);
    engine_times.remove(0);
    norm.remove(0);
    norm.sort();
    read.remove(0);
    read.sort();
    eprintln!(
        "  of which file read: p50 {:?}, p95 {:?}",
        read[read.len() / 2],
        read[read.len() * 95 / 100]
    );
    eprintln!(
        "  of which read + normalise: p50 {:?}, p95 {:?}",
        norm[norm.len() / 2],
        norm[norm.len() * 95 / 100]
    );
    times.sort();
    let p = |q: f64| times[((times.len() - 1) as f64 * q) as usize];
    let size = std::fs::metadata(&file).unwrap().len();
    eprintln!(
        "hook append ({} calls, transcript {}..600 turns, last file {} KB): first ingest {created:?}, p50 {:?}, p95 {:?}, max {:?}",
        times.len(),
        200,
        size / 1024,
        p(0.5),
        p(0.95),
        times[times.len() - 1]
    );
    // The engine's share (normalise + redact + write); the file read depends on the OS and disk.
    let mut engine: Vec<Duration> = engine_times;
    engine.sort();
    let e95 = engine[engine.len() * 95 / 100];
    eprintln!(
        "  engine (normalise + redact + write): p50 {:?}, p95 {e95:?}",
        engine[engine.len() / 2]
    );
    if !cfg!(debug_assertions) {
        assert!(e95 <= Duration::from_millis(10), "engine p95 {e95:?}");
    }
}
