//! The keyword postings file (#29 part B2): searches answered from `keyword.rrk` (plus the
//! in-memory tail) return the same chunks with bit-identical scores as the FTS5 path, whatever
//! happened to the store, and a bad file never fails anything.

use proptest::prelude::*;
use rr_core::keyword::{self, DocTable};
use rr_core::postings::{self, Stage};
use rr_core::{Config, Document, Engine};
use std::path::Path;

fn config(stop_words: bool) -> Config {
    let mut c = Config::default();
    c.models.reranker = None;
    c.models.embedder = None;
    c.keyword.stop_words = stop_words;
    c.keyword.postings_min = 5;
    c.keyword.postings_tail_max = 4;
    c.chunking.max_chars = 150;
    c
}

fn text(seed: u64) -> String {
    let stops = ["the", "and", "of", "is"];
    let mut x = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..30 + (seed % 40))
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = (x >> 33) as usize;
            if r.is_multiple_of(5) {
                stops[r / 5 % stops.len()].to_owned()
            } else {
                format!("w{}", (r % 25) * (r / 7 % 25) / 25)
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn doc(id: &str, seed: u64) -> Document {
    Document {
        id: id.into(),
        text: text(seed),
        ..Default::default()
    }
}

const NS: [&str; 3] = ["ns-0", "ns-1", "tiny"];
const QUERIES: [&str; 6] = [
    "w1 w2 w3",
    "w0 the w5 and",
    "w10 w11 w12 w13 w20",
    "the of is",
    "w24 zzz w7",
    "w2",
];

/// Every query in every namespace: the engine's answer (file + tail when usable) against the
/// FTS5 path from a table that has no file. Returns whether the file answered.
fn assert_parity(eng: &Engine) -> bool {
    let cfg = eng.config().keyword.clone();
    let conn = eng.store().conn();
    for ns in NS {
        for q in QUERIES {
            let got = eng.keyword_search(ns, q, 30).unwrap();
            let want = keyword::search_with(conn, &mut DocTable::new(), ns, q, 30, &cfg, &|_| true)
                .unwrap();
            let bits = |v: &[(i64, f64)]| -> Vec<(i64, u64)> {
                v.iter().map(|&(r, s)| (r, s.to_bits())).collect()
            };
            assert_eq!(bits(&got), bits(&want), "{ns} {q:?}");
        }
    }
    // Filters that reject many chunks, a small k with ties at the k-th place, and k = 1.
    let mut file_table = DocTable::with_dir(eng.dir());
    for ns in NS {
        for q in QUERIES {
            for (k, m) in [(3usize, 2i64), (1, 1), (5, 3), (30, 5)] {
                let accept = move |r: i64| r % m == 0;
                let got =
                    keyword::search_with(conn, &mut file_table, ns, q, k, &cfg, &accept).unwrap();
                let want =
                    keyword::search_with(conn, &mut DocTable::new(), ns, q, k, &cfg, &accept)
                        .unwrap();
                let bits = |v: &[(i64, f64)]| -> Vec<(i64, u64)> {
                    v.iter().map(|&(r, s)| (r, s.to_bits())).collect()
                };
                assert_eq!(bits(&got), bits(&want), "{ns} {q:?} k={k} 1/{m}");
            }
        }
    }
    eng.keyword_postings_in_use()
}

#[derive(Clone, Debug)]
enum Op {
    Add(u8, u8, u64),
    Delete(u8, u8),
    Run,
    Reopen,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        4 => (0u8..3, 0u8..12, any::<u64>()).prop_map(|(n, i, s)| Op::Add(n, i, s)),
        2 => (0u8..3, 0u8..12).prop_map(|(n, i)| Op::Delete(n, i)),
        3 => Just(Op::Run),
        1 => Just(Op::Reopen),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    #[test]
    fn postings_match_fts_after_random_changes(
        ops in proptest::collection::vec(op(), 5..40),
        stop_words in any::<bool>(),
    ) {
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(stop_words);
        let mut eng = Engine::open(dir.path(), cfg.clone()).unwrap();
        let mut used = false;
        for op in ops {
            match op {
                Op::Add(n, i, s) => {
                    // Few distinct texts, so several chunks tie on score.
                    eng.ingest(NS[n as usize], &[doc(&format!("d{i}"), s % 7)]).unwrap();
                }
                Op::Delete(n, i) => {
                    eng.delete(NS[n as usize], &format!("d{i}")).unwrap();
                }
                Op::Run => {
                    eng.run_jobs().unwrap();
                }
                Op::Reopen => {
                    drop(eng);
                    eng = Engine::open(dir.path(), cfg.clone()).unwrap();
                }
            }
            used |= assert_parity(&eng);
        }
        eng.run_jobs().unwrap();
        used |= assert_parity(&eng);
        // Small stores or an unlucky run may never build one; the case still compared FTS5.
        let _ = used;
    }
}

/// A store with enough chunks to get a file, and the file built.
fn built(dir: &Path, stop_words: bool) -> Engine {
    let mut eng = Engine::open(dir, config(stop_words)).unwrap();
    for i in 0..30u64 {
        eng.ingest(NS[(i % 3) as usize], &[doc(&format!("d{i}"), i * 7 + 1)])
            .unwrap();
    }
    eng.run_jobs().unwrap();
    assert!(
        postings::path(dir).exists(),
        "the file is built by run_jobs"
    );
    eng
}

#[test]
fn file_is_built_used_and_tail_covers_later_chunks() {
    let dir = tempfile::tempdir().unwrap();
    for stop_words in [true, false] {
        let mut eng = built(dir.path(), stop_words);
        assert!(assert_parity(&eng));
        // Three more chunks sit in the tail (limit 4): still the file.
        for i in 100..103u64 {
            eng.ingest(NS[(i % 3) as usize], &[doc(&format!("t{i}"), i)])
                .unwrap();
        }
        eng.run_jobs().unwrap();
        let before = std::fs::metadata(postings::path(dir.path()))
            .unwrap()
            .modified()
            .unwrap();
        assert!(assert_parity(&eng));
        assert_eq!(
            before,
            std::fs::metadata(postings::path(dir.path()))
                .unwrap()
                .modified()
                .unwrap()
        );
        // Past the limit the next run rebuilds.
        for i in 200..206u64 {
            eng.ingest(NS[(i % 3) as usize], &[doc(&format!("t{i}"), i)])
                .unwrap();
        }
        assert!(assert_parity(&eng));
        eng.run_jobs().unwrap();
        assert!(assert_parity(&eng));
        drop(eng);
        std::fs::remove_dir_all(dir.path()).unwrap();
        std::fs::create_dir_all(dir.path()).unwrap();
    }
}

#[test]
fn bad_postings_file_falls_back() {
    let dir = tempfile::tempdir().unwrap();
    let eng = built(dir.path(), true);
    drop(eng);
    let file = postings::path(dir.path());
    let good = std::fs::read(&file).unwrap();
    let mut cases: Vec<(&str, Option<Vec<u8>>)> = vec![
        ("missing", None),
        ("truncated", Some(good[..good.len() / 2].to_vec())),
        ("empty", Some(Vec::new())),
    ];
    for (name, at) in [
        ("header", 20),
        ("version", 9),
        ("term block or postings", 200),
        ("meta", good.len() - 3),
    ] {
        let mut b = good.clone();
        b[at] ^= 0x40;
        cases.push((name, Some(b)));
    }
    for (name, bytes) in cases {
        match &bytes {
            Some(b) => std::fs::write(&file, b).unwrap(),
            None => std::fs::remove_file(&file).unwrap(),
        }
        // Open never fails, searches answer as FTS5 does, and run_jobs rebuilds the file.
        let mut eng = Engine::open(dir.path(), config(true)).unwrap();
        assert!(!assert_parity(&eng), "{name}: not used");
        eng.run_jobs().unwrap();
        assert!(postings::Reader::open(&file).is_ok(), "{name}: rebuilt");
        assert!(assert_parity(&eng), "{name}");
    }
    // A mark that disagrees with the file (a restored or swapped database) is not trusted.
    let eng = Engine::open(dir.path(), config(true)).unwrap();
    eng.store()
        .conn()
        .execute("UPDATE keyword_postings SET token = token + 1", [])
        .unwrap();
    drop(eng);
    let mut eng = Engine::open(dir.path(), config(true)).unwrap();
    assert!(!assert_parity(&eng), "mark mismatch: not used");
    let before = std::fs::metadata(&file).unwrap().modified().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(30));
    eng.run_jobs().unwrap();
    assert!(
        std::fs::metadata(&file).unwrap().modified().unwrap() > before,
        "rebuilt"
    );
}

#[test]
fn failures_in_a_build_leave_the_old_file_or_none() {
    for stage in [Stage::BeforeSync, Stage::BeforeRename, Stage::BeforeMark] {
        let dir = tempfile::tempdir().unwrap();
        let mut eng = Engine::open(dir.path(), config(true)).unwrap();
        for i in 0..30u64 {
            eng.ingest(NS[(i % 3) as usize], &[doc(&format!("d{i}"), i + 1)])
                .unwrap();
        }
        postings::fail_at(Some(stage));
        eng.run_jobs().unwrap(); // a failed build only logs
        postings::fail_at(None);
        let file = postings::path(dir.path());
        // Before the rename there is no file; after it the mark is missing, so it is not used.
        assert_eq!(file.exists(), stage == Stage::BeforeMark, "{stage:?}");
        assert!(!assert_parity(&eng), "{stage:?}: not used");
        drop(eng);
        let mut eng = Engine::open(dir.path(), config(true)).unwrap();
        assert_parity(&eng);
        eng.run_jobs().unwrap();
        assert!(postings::Reader::open(&file).is_ok());
        assert!(assert_parity(&eng));
        assert!(!dir.path().join("keyword.rrk.tmp").exists());
    }
}

/// Every LoCoMo question, one namespace per conversation and one document per turn: the BM25
/// list from the postings file (plus a tail) is the FTS5 list, rowids and score bits, for
/// every query. Needs `RR_LOCOMO` (locomo10.json).
#[test]
#[ignore = "needs LoCoMo; set RR_LOCOMO"]
fn postings_match_fts_on_locomo() {
    let Ok(data) = std::env::var("RR_LOCOMO") else {
        return;
    };
    let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(&data).unwrap()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = Config::default();
    cfg.models.reranker = None;
    cfg.models.embedder = None;
    cfg.keyword.postings_min = 1000;
    let mut eng = Engine::open(dir.path(), cfg.clone()).unwrap();
    let mut queries = Vec::new();
    for (n, sample) in raw.as_array().unwrap().iter().enumerate() {
        let ns = format!("conv-{n}");
        let conv = sample["conversation"].as_object().unwrap();
        let mut keys: Vec<(u32, &String)> = conv
            .keys()
            .filter_map(|k| Some((k.strip_prefix("session_")?.parse().ok()?, k)))
            .collect();
        keys.sort();
        let docs: Vec<Document> = keys
            .iter()
            .filter_map(|(_, k)| conv[*k].as_array())
            .flatten()
            .filter_map(|t| t["text"].as_str())
            .filter(|t| !t.trim().is_empty())
            .enumerate()
            .map(|(i, t)| Document {
                id: format!("t{i}"),
                text: t.to_owned(),
                ..Default::default()
            })
            .collect();
        eng.ingest(&ns, &docs).unwrap();
        for q in sample["qa"].as_array().unwrap() {
            if let Some(q) = q["question"].as_str() {
                queries.push((ns.clone(), q.to_owned()));
            }
        }
    }
    eng.run_jobs().unwrap();
    let conn = eng.store().conn();
    let mut differ = 0;
    for (ns, q) in &queries {
        let got = eng.keyword_search(ns, q, 100).unwrap();
        let want = keyword::search_with(
            conn,
            &mut DocTable::new(),
            ns,
            q,
            100,
            &cfg.keyword,
            &|_| true,
        )
        .unwrap();
        let bits = |v: &[(i64, f64)]| -> Vec<(i64, u64)> {
            v.iter().map(|&(r, s)| (r, s.to_bits())).collect()
        };
        differ += usize::from(bits(&got) != bits(&want));
    }
    assert!(eng.keyword_postings_in_use(), "the file answered");
    println!("{} queries, {differ} differ", queries.len());
    assert_eq!(differ, 0);
}
