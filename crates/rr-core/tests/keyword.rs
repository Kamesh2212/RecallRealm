//! Keyword index: tokenising, BM25 equal to the formula computed from scratch, per-namespace
//! statistics, deletion by rowid without the text, the index following appends, and code
//! substring search.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use rr_core::codec::Dictionary;
use rr_core::config::Keyword;
use rr_core::keyword::{self, is_stop, tokens};
use rr_core::store::text;
use rr_core::{Config, Document, Engine};
use rusqlite::Connection;

/// The default configuration without an embedder: these tests need no model.
fn keyword_only() -> Config {
    let mut c = Config::default();
    c.models.reranker = None; // default `cargo test` loads no real model (#25)
    c.models.embedder = None;
    // Small limits, so these tests run through the postings file and its tail (#29).
    c.keyword.postings_min = 5;
    c.keyword.postings_tail_max = 8;
    c
}

fn doc(id: &str, text: &str) -> Document {
    Document {
        id: id.into(),
        text: text.into(),
        ..Default::default()
    }
}

/// Seeded generator shared by the corpus builder.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as usize
    }
}

/// A Zipf-like corpus: a few frequent words, many rare ones, some stop words.
fn corpus(n: usize, seed: u64) -> Vec<String> {
    let mut rng = Lcg(seed);
    let vocab: Vec<String> = (0..400).map(|i| format!("w{i}")).collect();
    let stops = ["the", "and", "of", "is", "it"];
    (0..n)
        .map(|_| {
            let len = 5 + rng.next(60);
            (0..len)
                .map(|_| {
                    if rng.next(5) == 0 {
                        stops[rng.next(stops.len())].to_owned()
                    } else {
                        // rank r with weight about 1/r
                        let r = (rng.next(1000) * rng.next(1000)) / 2500;
                        vocab[r.min(vocab.len() - 1)].clone()
                    }
                })
                .collect::<Vec<_>>()
                .join(if rng.next(3) == 0 { ", " } else { " " })
        })
        .collect()
}

/// Indexed chunks of a namespace and their text.
fn chunk_texts(c: &Connection, ns: &str) -> Vec<(i64, String)> {
    let rows: Vec<(i64, i64, i64, i64)> = c
        .prepare(
            "SELECT c.rowid, c.source_id, c.start, c.\"end\" FROM chunk c
             JOIN source s ON s.id = c.source_id WHERE s.namespace = ?1 ORDER BY c.rowid",
        )
        .unwrap()
        .query_map([ns], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    rows.into_iter()
        .map(|(id, s, a, b)| {
            (
                id,
                text::read_range(c, s, a as usize, b as usize, &Dictionary::None).unwrap(),
            )
        })
        .collect()
}

/// BM25 from scratch over the chunk texts (the reference recipe's formula).
fn brute_force(docs: &[(i64, String)], query: &str, p: &Keyword) -> HashMap<i64, f64> {
    let keep = |t: &String| !(p.stop_words && is_stop(t));
    let toks: Vec<Vec<String>> = docs
        .iter()
        .map(|(_, t)| tokens(t).into_iter().filter(keep).collect())
        .collect();
    let n = docs.len() as f64;
    let avg = toks.iter().map(Vec::len).sum::<usize>() as f64 / n;
    let terms: HashSet<String> = tokens(query).into_iter().filter(keep).collect();
    let mut out = HashMap::new();
    for t in &terms {
        let df = toks.iter().filter(|d| d.contains(t)).count() as f64;
        if df == 0.0 {
            continue;
        }
        let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
        for (i, d) in toks.iter().enumerate() {
            let f = d.iter().filter(|x| *x == t).count() as f64;
            if f > 0.0 {
                let norm = p.k1 * (1.0 - p.b + p.b * d.len() as f64 / avg);
                *out.entry(docs[i].0).or_default() += idf * f * (p.k1 + 1.0) / (f + norm);
            }
        }
    }
    out
}

#[test]
fn tokens_fold_case_and_diacritics() {
    assert_eq!(
        tokens("Café-Crème, naïve_Résumé x2! 東京タワー; ÅNGSTRÖM"),
        [
            "cafe",
            "creme",
            "naive_resume",
            "x2",
            "東京タワー",
            "angstrom"
        ]
    );
    assert!(tokens("  -- ,, ").is_empty());
}

#[test]
fn bm25_matches_the_formula_from_scratch() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = Engine::open(dir.path(), keyword_only()).unwrap();
    let texts = corpus(300, 1);
    let docs: Vec<Document> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| doc(&format!("d{i}"), t))
        .collect();
    eng.ingest("a", &docs).unwrap();
    let s = eng.run_jobs().unwrap();
    assert_eq!((s.done, s.dead), (s.claimed, 0));
    let c = eng.store().conn();
    let chunks = chunk_texts(c, "a");
    let mut rng = Lcg(9);
    for p in [
        Keyword::default(),
        Keyword {
            k1: 0.9,
            b: 0.4,
            stop_words: false,
            ..Keyword::default()
        },
        Keyword {
            k1: 2.0,
            b: 1.0,
            stop_words: true,
            ..Keyword::default()
        },
    ] {
        for q in 0..60 {
            let n = 1 + rng.next(4);
            let mut words = Vec::new();
            for _ in 0..n {
                let top = rng.next(400) + 1;
                words.push(format!("w{}", rng.next(top)));
            }
            if q % 3 == 0 {
                words.push("the".to_owned());
            }
            let query = words.join(" ");
            let want = brute_force(&chunks, &query, &p);
            let got = keyword::search(c, "a", &query, usize::MAX, &p).unwrap();
            assert_eq!(got.len(), want.len(), "{query:?} {p:?}");
            for w in got.windows(2) {
                assert!(w[0].1 > w[1].1 || w[0].1 == w[1].1 && w[0].0 < w[1].0);
            }
            for (id, score) in got {
                assert!((score - want[&id]).abs() < 1e-9, "{query:?} chunk {id}");
            }
        }
    }
}

#[test]
fn namespaces_keep_their_own_statistics() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = Engine::open(dir.path(), keyword_only()).unwrap();
    eng.ingest(
        "a",
        &[doc("1", "lisbon trip in may"), doc("2", "rent is due")],
    )
    .unwrap();
    let before = {
        eng.run_jobs().unwrap();
        keyword::search(eng.store().conn(), "a", "lisbon", 5, &Keyword::default()).unwrap()
    };
    // another namespace full of "lisbon" changes nothing in "a"
    let other: Vec<Document> = (0..50)
        .map(|i| doc(&format!("o{i}"), "lisbon lisbon lisbon"))
        .collect();
    eng.ingest("b", &other).unwrap();
    eng.run_jobs().unwrap();
    let c = eng.store().conn();
    let after = keyword::search(c, "a", "lisbon", 5, &Keyword::default()).unwrap();
    assert_eq!(before, after);
    assert_eq!(after.len(), 1);
    assert_eq!(
        keyword::search(c, "b", "lisbon", 100, &Keyword::default())
            .unwrap()
            .len(),
        50
    );
    assert!(
        keyword::search(c, "zzz", "lisbon", 5, &Keyword::default())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn delete_rebuilds_the_indexed_text() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = Engine::open(dir.path(), keyword_only()).unwrap();
    eng.ingest(
        "a",
        &[doc("1", "the quokka smiled"), doc("2", "a quiet afternoon")],
    )
    .unwrap();
    eng.run_jobs().unwrap();
    let c = eng.store().conn();
    let hit = keyword::search(c, "a", "quokka", 5, &Keyword::default()).unwrap();
    assert_eq!(hit.len(), 1);
    // A plain contentless table is deleted from with the text that was indexed: if the stored
    // text no longer gives the indexed token count, nothing is deleted and it is an error.
    c.execute_batch("SAVEPOINT lost").unwrap();
    c.execute("DELETE FROM source_block", []).unwrap();
    assert!(keyword::unindex_chunk(c, hit[0].0).is_err());
    assert_eq!(
        keyword::search(c, "a", "quokka", 5, &Keyword::default())
            .unwrap()
            .len(),
        1,
        "a failed delete leaves the index as it was"
    );
    c.execute_batch("ROLLBACK TO lost; RELEASE lost").unwrap();
    assert!(keyword::unindex_chunk(c, hit[0].0).unwrap());
    assert!(!keyword::unindex_chunk(c, hit[0].0).unwrap(), "idempotent");
    assert!(
        keyword::search(c, "a", "quokka", 5, &Keyword::default())
            .unwrap()
            .is_empty()
    );
    c.execute("INSERT INTO kw(kw) VALUES ('integrity-check')", [])
        .unwrap();
    let (docs, len): (i64, i64) = c
        .query_row(
            "SELECT docs, len_content FROM kw_stat WHERE namespace = 'a'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!((docs, len), (1, 2)); // "quiet afternoon"
}

#[test]
fn the_index_follows_appends_and_rewrites() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = Engine::open(dir.path(), keyword_only()).unwrap();
    let words = corpus(40, 3);
    // a conversation growing one turn at a time, then rewritten
    for n in 1..=words.len() {
        let d = Document {
            id: "t".into(),
            parts: words[..n].to_vec(),
            ..Default::default()
        };
        eng.ingest("a", &[d]).unwrap();
        if n % 7 == 0 {
            eng.run_jobs().unwrap();
        }
    }
    let d = Document {
        id: "t".into(),
        parts: words[5..].to_vec(),
        ..Default::default()
    };
    eng.ingest("a", &[d]).unwrap();
    eng.run_jobs().unwrap();
    let c = eng.store().conn();
    let chunks: HashSet<i64> = chunk_texts(c, "a").into_iter().map(|x| x.0).collect();
    let indexed: HashSet<i64> = c
        .prepare("SELECT rowid FROM kw_doc")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(indexed, chunks, "indexed rows are exactly the live chunks");
    let (docs,): (i64,) = c
        .query_row("SELECT docs FROM kw_stat WHERE namespace = 'a'", [], |r| {
            Ok((r.get(0)?,))
        })
        .unwrap();
    assert_eq!(docs as usize, chunks.len());
    let jobs: i64 = c
        .query_row("SELECT count(*) FROM job", [], |r| r.get(0))
        .unwrap();
    assert_eq!(jobs, 0);
    c.execute("INSERT INTO kw(kw) VALUES ('integrity-check')", [])
        .unwrap();
}

/// The engine keeps the per-chunk table between searches; after appends, rewrites (removals)
/// and writes to another namespace it still answers exactly as a freshly loaded table does.
#[test]
fn kept_doc_table_follows_every_change() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = Engine::open(dir.path(), keyword_only()).unwrap();
    let words = corpus(30, 8);
    let p = Keyword::default();
    let queries = ["w0 w3", "w1", "w7 w12 w40", "the w2"];
    let check = |eng: &Engine| {
        for ns in ["a", "b"] {
            for q in queries {
                let kept = eng.keyword_search(ns, q, 20).unwrap();
                let fresh = keyword::search(eng.store().conn(), ns, q, 20, &p).unwrap();
                assert_eq!(kept, fresh, "{ns} {q}");
            }
        }
    };
    check(&eng);
    for n in 1..=words.len() {
        let d = Document {
            id: "t".into(),
            parts: words[..n].to_vec(),
            ..Default::default()
        };
        eng.ingest("a", &[d]).unwrap();
        eng.ingest("b", &[doc(&format!("b{n}"), &words[n - 1])])
            .unwrap();
        if n % 4 == 0 {
            eng.run_jobs().unwrap();
            check(&eng);
        }
    }
    let d = Document {
        id: "t".into(),
        parts: words[10..].to_vec(),
        ..Default::default()
    };
    eng.ingest("a", &[d]).unwrap();
    eng.run_jobs().unwrap();
    check(&eng);
    assert!(!eng.keyword_search("a", "w0 w1 w2", 5).unwrap().is_empty());
    assert!(eng.keyword_search("nobody", "w0", 5).unwrap().is_empty());
}

#[test]
fn code_substring_search() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = Engine::open(dir.path(), keyword_only()).unwrap();
    let src = rr_core::normalise::normalise(
        rr_core::normalise::Format::Text,
        "lib.rs",
        b"fn parse_config_file(path: &Path) -> Result<Config> {\n    todo!()\n}\n",
        Default::default(),
    )
    .unwrap()
    .remove(0);
    let mut src = src;
    src.kind = rr_core::normalise::Kind::Code;
    let ns = rr_core::id::Namespace::new("a").unwrap();
    eng.ingest_source(&ns, &src).unwrap();
    eng.ingest(
        "a",
        &[doc("prose", "we should parse the config file later")],
    )
    .unwrap();
    eng.run_jobs().unwrap();
    let c = eng.store().conn();
    // an identifier fragment that word tokens cannot match
    assert!(
        keyword::search(c, "a", "config_fi", 5, &Keyword::default())
            .unwrap()
            .is_empty()
    );
    let hits = keyword::search_code(c, "a", "config_fi", 5).unwrap();
    assert_eq!(hits.len(), 1);
    assert!(
        keyword::search_code(c, "a", "Config_File", 5)
            .unwrap()
            .len()
            == 1
    );
    assert!(keyword::search_code(c, "a", "fi", 5).unwrap().is_empty());
    assert!(
        keyword::search_code(c, "b", "config_fi", 5)
            .unwrap()
            .is_empty()
    );
}

/// Spearman correlation of two score vectors (average ranks for ties).
fn spearman(a: &[f64], b: &[f64]) -> f64 {
    fn ranks(x: &[f64]) -> Vec<f64> {
        let mut idx: Vec<usize> = (0..x.len()).collect();
        idx.sort_by(|&i, &j| x[i].total_cmp(&x[j]));
        let mut r = vec![0.0; x.len()];
        let mut i = 0;
        while i < idx.len() {
            let mut j = i;
            while j + 1 < idx.len() && x[idx[j + 1]] == x[idx[i]] {
                j += 1;
            }
            for &k in &idx[i..=j] {
                r[k] = (i + j) as f64 / 2.0;
            }
            i = j + 1;
        }
        r
    }
    let (ra, rb) = (ranks(a), ranks(b));
    let n = a.len() as f64;
    let (ma, mb) = (ra.iter().sum::<f64>() / n, rb.iter().sum::<f64>() / n);
    let cov: f64 = ra.iter().zip(&rb).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = ra.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = rb.iter().map(|y| (y - mb).powi(2)).sum();
    cov / (va * vb).sqrt()
}

/// Rank agreement with the reference recipe's BM25 (Python) on LoCoMo: one namespace per
/// conversation, one document per turn, the conversation's questions as queries.
/// Needs `RR_LOCOMO` (locomo10.json), `RR_PY` (a Python with the bench installed) and
/// `RR_BENCH` (the bench directory).
#[test]
#[ignore = "needs LoCoMo and the bench's Python; set RR_LOCOMO, RR_PY, RR_BENCH"]
fn recipe_parity_on_locomo() {
    let (Ok(data), Ok(py), Ok(bench)) = (
        std::env::var("RR_LOCOMO"),
        std::env::var("RR_PY"),
        std::env::var("RR_BENCH"),
    ) else {
        return;
    };
    let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(&data).unwrap()).unwrap();
    let mut namespaces = Vec::new();
    for sample in raw.as_array().unwrap() {
        let conv = sample["conversation"].as_object().unwrap();
        let mut keys: Vec<(u32, &String)> = conv
            .keys()
            .filter_map(|k| Some((k.strip_prefix("session_")?.parse().ok()?, k)))
            .collect();
        keys.sort();
        let docs: Vec<String> = keys
            .iter()
            .filter_map(|(_, k)| conv[*k].as_array())
            .flatten()
            .filter_map(|t| t["text"].as_str())
            .filter(|t| !t.trim().is_empty())
            .map(str::to_owned)
            .collect();
        let queries: Vec<String> = sample["qa"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|q| q["question"].as_str().map(str::to_owned))
            .collect();
        namespaces.push((docs, queries));
    }
    let dir = tempfile::tempdir().unwrap();
    let job = serde_json::json!({
        "k": 1_000_000,
        "namespaces": namespaces.iter().map(|(d, q)| serde_json::json!({"docs": d, "queries": q})).collect::<Vec<_>>(),
    });
    let (inp, out) = (dir.path().join("in.json"), dir.path().join("out.json"));
    std::fs::write(&inp, job.to_string()).unwrap();
    let t = std::time::Instant::now();
    let st = std::process::Command::new(&py)
        .arg(Path::new(&bench).join("scripts/bm25_rank.py"))
        .arg(&inp)
        .arg(&out)
        .env("PYTHONPATH", &bench)
        .status()
        .unwrap();
    assert!(st.success());
    let py_time = t.elapsed();
    let want: serde_json::Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();

    let mut eng = Engine::open(dir.path().join("store"), keyword_only()).unwrap();
    let (mut queries, mut top1, mut overlap, mut rho_sum, mut max_diff) = (0, 0, 0.0, 0.0, 0f64);
    let mut multi_chunk = 0;
    let mut search_time = std::time::Duration::ZERO;
    for (n, (docs, qs)) in namespaces.iter().enumerate() {
        let ns = format!("s{n}");
        let d: Vec<Document> = docs
            .iter()
            .enumerate()
            .map(|(i, t)| doc(&i.to_string(), t))
            .collect();
        eng.ingest(&ns, &d).unwrap();
        eng.run_jobs().unwrap();
        let c = eng.store().conn();
        // chunk rowid -> document index
        let owner: HashMap<i64, usize> = c
            .prepare(
                "SELECT c.rowid, s.identity FROM chunk c JOIN source s ON s.id = c.source_id
                 WHERE s.namespace = ?1",
            )
            .unwrap()
            .query_map([&ns], |r| Ok((r.get(0)?, r.get::<_, String>(1)?)))
            .unwrap()
            .map(|r| {
                let (id, who) = r.unwrap();
                (id, who.parse().unwrap())
            })
            .collect();
        multi_chunk += owner.len() - docs.len();
        for (qi, q) in qs.iter().enumerate() {
            let t = std::time::Instant::now();
            let hits = keyword::search(c, &ns, q, usize::MAX, &Keyword::default()).unwrap();
            search_time += t.elapsed();
            let mut ours = vec![0.0; docs.len()];
            for (rowid, s) in hits {
                let i = owner[&rowid];
                ours[i] = f64::max(ours[i], s);
            }
            let mut theirs = vec![0.0; docs.len()];
            for pair in want["rankings"][n][qi].as_array().unwrap() {
                theirs[pair[0].as_u64().unwrap() as usize] = pair[1].as_f64().unwrap();
            }
            if theirs.iter().all(|&s| s == 0.0) && ours.iter().all(|&s| s == 0.0) {
                continue;
            }
            queries += 1;
            let top = |v: &[f64]| {
                let mut idx: Vec<usize> = (0..v.len()).filter(|&i| v[i] > 0.0).collect();
                idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]).then(a.cmp(&b)));
                idx.truncate(10);
                idx
            };
            let (a, b) = (top(&ours), top(&theirs));
            top1 += usize::from(a.first() == b.first());
            overlap += a.iter().filter(|i| b.contains(i)).count() as f64 / b.len().max(1) as f64;
            rho_sum += spearman(&ours, &theirs);
            for i in 0..docs.len() {
                max_diff = max_diff.max((ours[i] - theirs[i]).abs());
            }
        }
    }
    let q = queries as f64;
    eprintln!(
        "recipe parity on LoCoMo ({} conversations, {queries} queries, {multi_chunk} turns split into 2+ chunks):\n  \
         top-1 agreement {:.4}, top-10 overlap {:.4}, mean Spearman over all turns {:.4}, max |score diff| {max_diff:.2e}\n  \
         engine search {:.2} ms/query (Python recipe total {py_time:?})",
        namespaces.len(),
        top1 as f64 / q,
        overlap / q,
        rho_sum / q,
        search_time.as_secs_f64() * 1000.0 / q
    );
    assert!(rho_sum / q > 0.99);
}

/// Index throughput and query latency at 100k chunks in one namespace. Run with `--release`.
#[test]
#[ignore = "timing; run with --release"]
fn keyword_scale_100k() {
    let dir = tempfile::tempdir().unwrap();
    let mut eng = Engine::open(dir.path(), keyword_only()).unwrap();
    let texts = corpus(100_000, 5);
    let docs: Vec<Document> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| doc(&format!("d{i}"), t))
        .collect();
    let t = std::time::Instant::now();
    eng.ingest("a", &docs).unwrap();
    let ingest = t.elapsed();
    let t = std::time::Instant::now();
    let s = eng.run_jobs().unwrap();
    let index = t.elapsed();
    let mut rng = Lcg(11);
    let mut times = Vec::new();
    for _ in 0..300 {
        let n = 1 + rng.next(5);
        let mut words = Vec::new();
        for _ in 0..n {
            let top = rng.next(400) + 1;
            words.push(format!("w{}", rng.next(top)));
        }
        let t = std::time::Instant::now();
        eng.keyword_search("a", &words.join(" "), 50).unwrap();
        times.push(t.elapsed());
    }
    times.sort();
    eprintln!(
        "100k chunks: ingest {ingest:?}, index {index:?} ({} jobs, {:.0} chunks/s); query p50 {:?}, p95 {:?}, max {:?}",
        s.done,
        s.done as f64 / index.as_secs_f64(),
        times[150],
        times[285],
        times[299]
    );
}

/// Hash of every posting (term, chunk, offset) of an FTS5 table, in order.
fn posting_hash(c: &Connection, table: &str, vocab: &str) -> blake3::Hash {
    c.execute_batch(&format!(
        "DROP TABLE IF EXISTS temp.{vocab}; CREATE VIRTUAL TABLE temp.{vocab} USING fts5vocab(main, {table}, instance)"
    ))
    .unwrap();
    let mut h = blake3::Hasher::new();
    let mut st = c
        .prepare(&format!("SELECT term, doc, \"offset\" FROM temp.{vocab}"))
        .unwrap();
    let mut q = st.query([]).unwrap();
    while let Some(r) = q.next().unwrap() {
        h.update(r.get::<_, String>(0).unwrap().as_bytes());
        h.update(&r.get::<_, i64>(1).unwrap().to_le_bytes());
        h.update(&r.get::<_, i64>(2).unwrap().to_le_bytes());
    }
    h.finalize()
}

/// Random adds, appends, rewrites and deletes of conversations and code sources, with jobs run
/// at random points: the index stays sound (`integrity-check`) and its postings equal those of
/// an index built fresh from the live chunks (secure-delete on a plain contentless table, #29 F).
#[test]
fn churn_keeps_the_index_sound_and_equal_to_a_fresh_one() {
    for seed in 0..4u64 {
        let dir = tempfile::tempdir().unwrap();
        let mut eng = Engine::open(dir.path(), keyword_only()).unwrap();
        let mut rng = Lcg(seed + 1);
        let words = corpus(60, seed + 10);
        let mut parts: std::collections::BTreeMap<String, Vec<String>> = Default::default();
        let ns = rr_core::id::Namespace::new("a").unwrap();
        for step in 0..120 {
            let id = format!("s{}", rng.next(8));
            match rng.next(6) {
                0 if parts.contains_key(&id) => {
                    eng.delete("a", &id).unwrap();
                    parts.remove(&id);
                }
                1 | 2 if parts.contains_key(&id) => {
                    // append
                    let p = parts.get_mut(&id).unwrap();
                    p.push(words[rng.next(words.len())].clone());
                    let d = Document {
                        id: id.clone(),
                        parts: p.clone(),
                        ..Default::default()
                    };
                    eng.ingest("a", &[d]).unwrap();
                }
                3 if parts.contains_key(&id) => {
                    // rewrite: change an early part
                    let p = parts.get_mut(&id).unwrap();
                    p[0] = words[rng.next(words.len())].clone();
                    let d = Document {
                        id: id.clone(),
                        parts: p.clone(),
                        ..Default::default()
                    };
                    eng.ingest("a", &[d]).unwrap();
                }
                4 if !parts.contains_key(&id) => {
                    let body = format!("fn {}_{step}(x: u32) -> u32 {{ x + {step} }}\n", id);
                    let mut src = rr_core::normalise::normalise(
                        rr_core::normalise::Format::Text,
                        &id,
                        body.as_bytes(),
                        Default::default(),
                    )
                    .unwrap()
                    .remove(0);
                    src.kind = rr_core::normalise::Kind::Code;
                    eng.ingest_source(&ns, &src).unwrap();
                    parts.insert(id, vec![body]);
                }
                _ if !parts.contains_key(&id) => {
                    let p: Vec<String> = (0..1 + rng.next(4))
                        .map(|_| words[rng.next(words.len())].clone())
                        .collect();
                    let d = Document {
                        id: id.clone(),
                        parts: p.clone(),
                        ..Default::default()
                    };
                    eng.ingest("a", &[d]).unwrap();
                    parts.insert(id, p);
                }
                _ => {}
            }
            if rng.next(3) == 0 {
                eng.run_jobs().unwrap();
            }
        }
        eng.run_jobs().unwrap();
        let c = eng.store().conn();
        assert_eq!(
            c.query_row("SELECT count(*) FROM job WHERE state = 'failed'", [], |r| r
                .get::<_, i64>(0))
                .unwrap(),
            0,
            "seed {seed}: a job failed"
        );
        assert_eq!(
            c.query_row("SELECT count(*) FROM chunk_unindex", [], |r| r
                .get::<_, i64>(0))
                .unwrap(),
            0
        );
        c.execute("INSERT INTO kw(kw) VALUES ('integrity-check')", [])
            .unwrap();
        c.execute(
            "INSERT INTO kw_code(kw_code) VALUES ('integrity-check')",
            [],
        )
        .unwrap();
        // A fresh index of the live chunks, built the way `index_chunk` builds it.
        let fresh = Connection::open_in_memory().unwrap();
        fresh
            .execute_batch(
                "CREATE VIRTUAL TABLE kw USING fts5(body, content = '', tokenize = \"ascii tokenchars '_'\");
                 CREATE VIRTUAL TABLE kw_code USING fts5(body, content = '', tokenize = 'trigram');",
            )
            .unwrap();
        let rows: Vec<(i64, i64, i64, i64, String)> = c
            .prepare(
                "SELECT c.rowid, c.source_id, c.start, c.\"end\", s.kind FROM chunk c
                 JOIN source s ON s.id = c.source_id ORDER BY c.rowid",
            )
            .unwrap()
            .query_map([], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
            })
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        let indexed: i64 = c
            .query_row("SELECT count(*) FROM kw_doc", [], |r| r.get(0))
            .unwrap();
        assert_eq!(indexed as usize, rows.len(), "seed {seed}");
        for (rowid, source, start, end, kind) in rows {
            let t = text::read_range(c, source, start as usize, end as usize, &Dictionary::None)
                .unwrap();
            fresh
                .execute(
                    "INSERT INTO kw(rowid, body) VALUES (?1, ?2)",
                    rusqlite::params![rowid, tokens(&t).join(" ")],
                )
                .unwrap();
            if kind == "code" {
                fresh
                    .execute(
                        "INSERT INTO kw_code(rowid, body) VALUES (?1, ?2)",
                        rusqlite::params![rowid, t],
                    )
                    .unwrap();
            }
        }
        for (table, vocab) in [("kw", "vv1"), ("kw_code", "vv2")] {
            assert_eq!(
                posting_hash(c, table, vocab),
                posting_hash(&fresh, table, vocab),
                "seed {seed}: {table} postings differ from a fresh index"
            );
        }
    }
}

/// A store at schema 11 (keyword tables with `contentless_delete`, some chunks indexed, some
/// still queued) migrates to 12: the index is rebuilt from the queue and searches answer the same
/// once `run_jobs` has finished (#29 F).
#[test]
fn migration_12_rebuilds_the_index_and_keeps_results() {
    let dir = tempfile::tempdir().unwrap();
    let ask = ["w1 w2", "w3", "the w10 w20", "w5 w6 w7"];
    let mut before = Vec::new();
    {
        let mut eng = Engine::open(dir.path(), keyword_only()).unwrap();
        for (i, p) in corpus(30, 5).chunks(3).enumerate() {
            let d = Document {
                id: format!("d{i}"),
                parts: p.to_vec(),
                ..Default::default()
            };
            eng.ingest("a", &[d]).unwrap();
        }
        eng.run_jobs().unwrap();
        for q in ask {
            before.push(eng.keyword_search("a", q, 10).unwrap());
        }
        // Queued work at upgrade time: one more source, not indexed yet.
        eng.ingest("a", &[doc("late", "late tokens here")]).unwrap();
        let c = eng.store().conn();
        assert!(
            c.query_row("SELECT count(*) FROM job WHERE kind = 'index'", [], |r| r
                .get::<_, i64>(
                0
            ))
            .unwrap()
                > 0
        );
        // Back to 11: the old keyword tables, filled the old way.
        let rows: Vec<(i64, String)> = c
            .prepare("SELECT rowid FROM kw_doc")
            .unwrap()
            .query_map([], |r| r.get::<_, i64>(0))
            .unwrap()
            .map(|r| {
                let rowid = r.unwrap();
                let (s, a, b): (i64, i64, i64) = c
                    .query_row(
                        "SELECT source_id, start, \"end\" FROM chunk WHERE rowid = ?1",
                        [rowid],
                        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                    )
                    .unwrap();
                let t = text::read_range(c, s, a as usize, b as usize, &Dictionary::None).unwrap();
                (rowid, tokens(&t).join(" "))
            })
            .collect();
        c.execute_batch(
            "DROP TABLE kw_instance; DROP TABLE kw; DROP TABLE kw_code; DROP TABLE chunk_unindex;
             DROP INDEX chunk_span_first; DROP INDEX chunk_span_last;
             CREATE VIRTUAL TABLE kw USING fts5(body, content = '', contentless_delete = 1, tokenize = \"ascii tokenchars '_'\");
             CREATE VIRTUAL TABLE kw_instance USING fts5vocab(kw, instance);
             CREATE VIRTUAL TABLE kw_code USING fts5(body, content = '', contentless_delete = 1, tokenize = 'trigram');
             PRAGMA user_version = 11;",
        )
        .unwrap();
        for (rowid, body) in rows {
            c.execute(
                "INSERT INTO kw(rowid, body) VALUES (?1, ?2)",
                rusqlite::params![rowid, body],
            )
            .unwrap();
        }
    }
    let mut eng = Engine::open(dir.path(), keyword_only()).unwrap();
    assert_eq!(
        eng.store().schema_version().unwrap(),
        rr_core::store::SCHEMA_VERSION
    );
    eng.run_jobs().unwrap();
    for (q, want) in ask.iter().zip(&before) {
        // The ranked lists are the same; the scores move a little (one more document).
        let got: Vec<_> = eng.keyword_search("a", q, 10).unwrap();
        let ids = |v: &[(i64, f64)]| v.iter().map(|h| h.0).collect::<Vec<_>>();
        assert_eq!(ids(&got), ids(want), "{q}");
    }
    assert_eq!(eng.keyword_search("a", "late tokens", 5).unwrap().len(), 1);
    let c = eng.store().conn();
    c.execute("INSERT INTO kw(kw) VALUES ('integrity-check')", [])
        .unwrap();
    let (docs, chunks): (i64, i64) = c
        .query_row(
            "SELECT (SELECT count(*) FROM kw_doc), (SELECT count(*) FROM chunk)",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!(docs, chunks);
    // Secure-delete is on in the new tables: the setting persists.
    let cfg: i64 = c
        .query_row(
            "SELECT v FROM kw_config WHERE k = 'secure-delete'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(cfg, 1);
}
