//! Hard filters (#24): namespace, deletion, latest version and time windows applied inside the
//! vector and BM25 candidate lists. Each list is checked against a brute-force oracle: score every
//! chunk, keep those the filter accepts (worked out here from SQL), take the top n.

use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rr_core::vectors::Encoder;
use rr_core::{
    Config, Document, Engine, Hit, HitTrace, ListRank, SearchFilter, TimeRange, retrieval,
};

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

struct Fixture {
    _dir: tempfile::TempDir,
    _models: tempfile::TempDir,
    eng: Engine,
}

fn open_with(edit: impl FnOnce(&mut Config)) -> Fixture {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut c = Config::default();
    c.models.reranker = None; // default `cargo test` loads no real model (#25)
    c.models.dir = Some(models.path().to_string_lossy().into_owned());
    c.models.download = false;
    edit(&mut c);
    let eng = Engine::open(dir.path(), c).unwrap();
    Fixture {
        _dir: dir,
        _models: models,
        eng,
    }
}

fn drain(eng: &mut Engine) {
    while eng.run_jobs_with(&Fake).unwrap().done > 0 {}
}

fn conv(id: &str, parts: &[String], time: &str) -> Document {
    Document {
        id: id.into(),
        text: parts.join("\n\n"),
        time: time.into(),
        parts: parts.to_vec(),
        speakers: (0..parts.len())
            .map(|i| if i % 2 == 0 { "user" } else { "assistant" }.into())
            .collect(),
    }
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64
}

/// Waits until the clock has moved past `t`, so rows written after it are recorded later.
fn tick() -> i64 {
    let t = now_ms();
    while now_ms() <= t {
        std::thread::sleep(Duration::from_millis(1));
    }
    std::thread::sleep(Duration::from_millis(2));
    now_ms()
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

/// One chunk as the oracle sees it.
struct Row {
    ns: String,
    identity: String,
    live: bool,
    recorded: i64,
    event: Option<i64>,
}

/// Every chunk of the store, from SQL, with "latest version" worked out here.
fn oracle_rows(eng: &Engine) -> HashMap<i64, Row> {
    let conn = eng.store().conn();
    let mut st = conn
        .prepare(
            "SELECT c.rowid, s.namespace, s.identity, s.version, \
                    coalesce(c.recorded_at, s.recorded_at), coalesce(sp.event_time, s.created_at) \
             FROM chunk c JOIN source s ON s.id = c.source_id \
             JOIN span sp ON sp.rowid = c.span_first",
        )
        .unwrap();
    let all: Vec<(i64, String, String, i64, i64, Option<i64>)> = st
        .query_map([], |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
            ))
        })
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let mut latest: HashMap<(String, String), i64> = HashMap::new();
    for (_, ns, id, v, _, _) in &all {
        let e = latest.entry((ns.clone(), id.clone())).or_insert(0);
        *e = (*e).max(*v);
    }
    all.into_iter()
        .map(|(rowid, ns, identity, v, recorded, event)| {
            let live = latest[&(ns.clone(), identity.clone())] == v;
            (
                rowid,
                Row {
                    ns,
                    identity,
                    live,
                    recorded,
                    event,
                },
            )
        })
        .collect()
}

fn oracle_accepts(rows: &HashMap<i64, Row>, rowid: i64, ns: &str, f: &SearchFilter) -> bool {
    rows.get(&rowid).is_some_and(|r| {
        r.live
            && r.ns == ns
            && f.recorded.contains(r.recorded)
            && (!f.event.is_set() || r.event.is_some_and(|t| f.event.contains(t)))
    })
}

/// The oracle's two lists: every chunk scored (unfiltered vector scan, namespace-only BM25),
/// then filtered, then cut to `n`.
#[allow(clippy::type_complexity)]
fn oracle_lists(
    eng: &Engine,
    rows: &HashMap<i64, Row>,
    ns: &str,
    q: &str,
    f: &SearchFilter,
) -> (Vec<(i64, f64)>, Vec<(i64, f64)>) {
    let n = eng.config().retrieval.chunk_candidates;
    let vec: Vec<(i64, f64)> = eng
        .vector_search_vec(&fake_vector(q), 1 << 20)
        .unwrap()
        .into_iter()
        .filter(|h| oracle_accepts(rows, h.rowid, ns, f))
        .take(n)
        .map(|h| (h.rowid, f64::from(h.score)))
        .collect();
    let bm25: Vec<(i64, f64)> = eng
        .keyword_search(ns, q, 1 << 20)
        .unwrap()
        .into_iter()
        .filter(|&(r, _)| oracle_accepts(rows, r, ns, f))
        .take(n)
        .collect();
    (vec, bm25)
}

/// The oracle end to end: its lists aggregated to sources and fused as `Engine::search` does.
fn oracle_search(
    eng: &Engine,
    rows: &HashMap<i64, Row>,
    ns: &str,
    q: &str,
    k: usize,
    f: &SearchFilter,
) -> Vec<Hit> {
    let r = &eng.config().retrieval;
    let (vec, bm25) = oracle_lists(eng, rows, ns, q, f);
    if vec.is_empty() && bm25.is_empty() {
        return Vec::new();
    }
    let source_of: HashMap<i64, String> = vec
        .iter()
        .chain(&bm25)
        .map(|&(rowid, _)| (rowid, rows[&rowid].identity.clone()))
        .collect();
    let cut = r.pool.max(k);
    let ranked = |hits: &[(i64, f64)]| -> Vec<String> {
        retrieval::aggregate(hits, &source_of, r.aggregation)
            .into_iter()
            .take(cut)
            .map(|(s, _)| s)
            .collect()
    };
    let (vec_names, bm25_names) = (ranked(&vec), ranked(&bm25));
    let place = |hits: &[(i64, f64)], source: &str| {
        retrieval::aggregate(hits, &source_of, r.aggregation)
            .into_iter()
            .take(cut)
            .enumerate()
            .find(|(_, (s, _))| s == source)
            .map(|(i, (_, score))| ListRank {
                rank: i + 1,
                score: score as f32,
            })
    };
    let lists = [(r.w_vector, vec_names), (r.w_bm25, bm25_names)];
    retrieval::fuse(&lists, r.rrf_k)
        .into_iter()
        .take(k)
        .enumerate()
        .map(|(i, (source, score))| Hit {
            trace: HitTrace {
                vector: place(&vec, &source),
                bm25: place(&bm25, &source),
                fused_rank: i + 1,
            },
            source,
            score,
            rerank: None,
        })
        .collect()
}

const WORDS: &[&str] = &[
    "harbour", "crimson", "lantern", "basil", "budget", "walrus", "glacier", "violin", "orchard",
    "pepper", "comet", "saddle", "meadow", "copper", "falcon", "tundra", "marble", "willow",
    "thunder", "pebble", "ember", "quartz", "lagoon", "cedar",
];

fn sentence(rng: &mut Rng) -> String {
    (0..3 + rng.next(5))
        .map(|_| WORDS[rng.next(WORDS.len())])
        .collect::<Vec<_>>()
        .join(" ")
}

const DAY: i64 = 86_400_000;
/// 2026-01-01T00:00:00Z.
const BASE: i64 = 1_767_225_600_000;

/// A randomised store: three namespaces, new sources, appends, rewrites and deletes, some of
/// it not yet indexed. Returns the fixture and the clock readings between rounds.
fn random_store(seed: u64) -> (Fixture, Vec<i64>) {
    let mut f = open_with(|c| {
        c.retrieval.chunk_candidates = 8;
        c.retrieval.pool = 3;
    });
    let mut rng = Rng(seed);
    let mut docs: HashMap<(usize, usize), (Vec<String>, String)> = HashMap::new();
    let mut clock = vec![tick()];
    for round in 0..8 {
        for _ in 0..12 {
            let ns = rng.next(3);
            let j = rng.next(10);
            let name = format!("ns{ns}");
            let id = format!("d{j}");
            match (docs.get(&(ns, j)).cloned(), rng.next(5)) {
                (Some(_), 4) => {
                    f.eng.delete(&name, &id).unwrap();
                    docs.remove(&(ns, j));
                }
                (Some((mut parts, time)), 0..=1) => {
                    parts.push(sentence(&mut rng));
                    f.eng.ingest(&name, &[conv(&id, &parts, &time)]).unwrap();
                    docs.insert((ns, j), (parts, time));
                }
                _ => {
                    let parts: Vec<String> =
                        (0..1 + rng.next(4)).map(|_| sentence(&mut rng)).collect();
                    let time = match rng.next(3) {
                        0 => String::new(),
                        d => format!("2026-01-0{}T00:00:00Z", d + rng.next(6)),
                    };
                    f.eng.ingest(&name, &[conv(&id, &parts, &time)]).unwrap();
                    docs.insert((ns, j), (parts, time));
                }
            }
        }
        // Leave the last round's jobs pending: chunks not yet indexed are in neither list.
        if round < 7 {
            drain(&mut f.eng);
        }
        clock.push(tick());
    }
    (f, clock)
}

/// A random filter over the store's clock readings and event days.
fn random_filter(rng: &mut Rng, clock: &[i64]) -> SearchFilter {
    let mut f = SearchFilter::default();
    let pick = |rng: &mut Rng| clock[rng.next(clock.len())];
    match rng.next(4) {
        0 => {}
        1 => f.recorded.from = Some(pick(rng)),
        2 => {
            f.recorded = TimeRange {
                from: Some(pick(rng)),
                to: Some(pick(rng)),
            }
        }
        _ => f.recorded.to = Some(pick(rng)),
    }
    match rng.next(4) {
        0 | 1 => {}
        2 => f.event.from = Some(BASE + rng.next(8) as i64 * DAY),
        _ => {
            let from = BASE + rng.next(8) as i64 * DAY;
            f.event = TimeRange {
                from: Some(from),
                to: Some(from + (1 + rng.next(4) as i64) * DAY),
            }
        }
    }
    f
}

fn query(rng: &mut Rng) -> String {
    (0..1 + rng.next(3))
        .map(|_| WORDS[rng.next(WORDS.len())])
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn filtered_vector_list_equals_exact_oracle() {
    let (f, clock) = random_store(0x1234_5678_9abc_def1);
    let rows = oracle_rows(&f.eng);
    let mut rng = Rng(7);
    let mut nonempty = 0;
    for _ in 0..150 {
        let ns = format!("ns{}", rng.next(3));
        let q = query(&mut rng);
        let filter = random_filter(&mut rng, &clock);
        let (got, _) = f.eng.candidate_lists_with(&ns, &q, &filter, &Fake).unwrap();
        let (want, _) = oracle_lists(&f.eng, &rows, &ns, &q, &filter);
        assert_eq!(got, want, "{ns} {q:?} {filter:?}");
        nonempty += usize::from(!got.is_empty());
    }
    assert!(nonempty > 50, "only {nonempty} non-empty lists");
}

#[test]
fn filtered_bm25_list_equals_oracle() {
    let (f, clock) = random_store(0x0bad_cafe_f00d_1234);
    let rows = oracle_rows(&f.eng);
    let mut rng = Rng(11);
    let mut nonempty = 0;
    for _ in 0..150 {
        let ns = format!("ns{}", rng.next(3));
        let q = query(&mut rng);
        let filter = random_filter(&mut rng, &clock);
        let (_, got) = f.eng.candidate_lists_with(&ns, &q, &filter, &Fake).unwrap();
        let (_, want) = oracle_lists(&f.eng, &rows, &ns, &q, &filter);
        assert_eq!(got, want, "{ns} {q:?} {filter:?}");
        nonempty += usize::from(!got.is_empty());
    }
    assert!(nonempty > 50, "only {nonempty} non-empty lists");
}

#[test]
fn search_filtered_equals_oracle_end_to_end() {
    let (f, clock) = random_store(0x5eed_5eed_5eed_5eed);
    let rows = oracle_rows(&f.eng);
    let mut rng = Rng(3);
    let mut nonempty = 0;
    for _ in 0..150 {
        let ns = format!("ns{}", rng.next(3));
        let q = query(&mut rng);
        let filter = random_filter(&mut rng, &clock);
        let k = 1 + rng.next(6);
        let got = f.eng.search_with(&ns, &q, k, "", &filter, &Fake).unwrap();
        let want = oracle_search(&f.eng, &rows, &ns, &q, k, &filter);
        assert_eq!(got, want, "{ns} {q:?} k={k} {filter:?}");
        nonempty += usize::from(!got.is_empty());
    }
    assert!(nonempty > 50, "only {nonempty} non-empty searches");
    // The unfiltered entry point is the default filter.
    let plain = f
        .eng
        .search_with("ns0", "harbour", 5, "", &SearchFilter::default(), &Fake);
    assert_eq!(
        plain.unwrap(),
        oracle_search(&f.eng, &rows, "ns0", "harbour", 5, &SearchFilter::default())
    );
}

/// AC3: five matching sources in a small namespace next to 2,000 chunks of another namespace
/// that match the query better. With the filter after the top-n (main), the other namespace
/// filled all 50 vector candidates and the small one came back empty.
#[test]
fn small_namespace_not_crowded_out() {
    let mut f = open_with(|c| {
        c.retrieval.chunk_candidates = 50;
        c.retrieval.w_bm25 = 0.0;
    });
    let q = "where did the lighthouse keeper moor the crimson boat";
    let big: Vec<Document> = (0..2000)
        .map(|i| conv(&format!("big{i}"), &[q.to_string()], ""))
        .collect();
    f.eng.ingest("big", &big).unwrap();
    let small: Vec<Document> = (0..5)
        .map(|i| {
            conv(
                &format!("small{i}"),
                &[format!("note {i} about the boat")],
                "",
            )
        })
        .collect();
    f.eng.ingest("small", &small).unwrap();
    drain(&mut f.eng);
    let hits = f
        .eng
        .search_with("small", q, 10, "", &SearchFilter::default(), &Fake)
        .unwrap();
    let mut got: Vec<&str> = hits.iter().map(|h| h.source.as_str()).collect();
    got.sort_unstable();
    assert_eq!(got, ["small0", "small1", "small2", "small3", "small4"]);
    // The big namespace still sees its own.
    let big_hits = f
        .eng
        .search_with("big", q, 10, "", &SearchFilter::default(), &Fake)
        .unwrap();
    assert_eq!(big_hits.len(), 10);
    assert!(big_hits.iter().all(|h| h.source.starts_with("big")));
}

/// The HNSW route with a filter keeping ~60% of the vectors (above `exact_share`, so it does not
/// fall back to exact search) keeps recall@n against the oracle.
#[test]
fn hnsw_route_with_filter_keeps_recall() {
    let mut f = open_with(|c| {
        c.vectors.hnsw_min = 500;
        c.vectors.exact_max = 0;
        c.retrieval.chunk_candidates = 20;
        c.retrieval.w_bm25 = 0.0;
    });
    let mut rng = Rng(99);
    for ns in ["a", "b"] {
        let n = if ns == "a" { 900 } else { 600 };
        let docs: Vec<Document> = (0..n)
            .map(|i| conv(&format!("{ns}{i}"), &[sentence(&mut rng)], ""))
            .collect();
        f.eng.ingest(ns, &docs).unwrap();
    }
    drain(&mut f.eng);
    {
        let mut v = f.eng.vectors().unwrap();
        v.index_catch_up(f.eng.store().conn()).unwrap();
        assert_eq!(v.index_stats().len, 1500, "HNSW index built");
    }
    let rows = oracle_rows(&f.eng);
    let (mut hit, mut total) = (0usize, 0usize);
    for _ in 0..40 {
        let q = sentence(&mut rng);
        let (got, _) = f
            .eng
            .candidate_lists_with("a", &q, &SearchFilter::default(), &Fake)
            .unwrap();
        let (want, _) = oracle_lists(&f.eng, &rows, "a", &q, &SearchFilter::default());
        assert!(got.iter().all(|&(r, _)| rows[&r].ns == "a"));
        total += want.len();
        hit += want
            .iter()
            .filter(|w| got.iter().any(|g| g.0 == w.0))
            .count();
    }
    let recall = hit as f64 / total as f64;
    assert!(recall >= 0.95, "recall@20 {recall:.3}");
}

#[test]
fn event_window_excludes_unknown_times() {
    let mut f = open_with(|_| {});
    let text = vec!["the copper falcon over the tundra".to_string()];
    f.eng
        .ingest(
            "p",
            &[
                conv("jan3", &text, "2026-01-03T12:00:00Z"),
                conv("jan5", &text, "2026-01-05T12:00:00Z"),
                conv("undated", &text, ""),
            ],
        )
        .unwrap();
    drain(&mut f.eng);
    let search = |event: TimeRange| -> Vec<String> {
        let filter = SearchFilter {
            event,
            ..Default::default()
        };
        let mut v: Vec<String> = f
            .eng
            .search_with("p", &text[0], 10, "", &filter, &Fake)
            .unwrap()
            .into_iter()
            .map(|h| h.source)
            .collect();
        v.sort();
        v
    };
    let all = SearchFilter::default();
    assert_eq!(
        f.eng
            .search_with("p", &text[0], 10, "", &all, &Fake)
            .unwrap()
            .len(),
        3
    );
    let open = TimeRange {
        from: Some(i64::MIN),
        to: None,
    };
    assert_eq!(search(open), ["jan3", "jan5"], "unknown time left out");
    let jan4 = BASE + 3 * DAY;
    assert_eq!(
        search(TimeRange {
            from: None,
            to: Some(jan4)
        }),
        ["jan3"]
    );
    assert_eq!(
        search(TimeRange {
            from: Some(jan4),
            to: None
        }),
        ["jan5"]
    );
    // Half-open: `to` is excluded, `from` included.
    let jan5 = BASE + 4 * DAY + DAY / 2;
    assert_eq!(
        search(TimeRange {
            from: Some(jan5),
            to: Some(jan5 + 1)
        }),
        ["jan5"]
    );
    assert!(
        search(TimeRange {
            from: Some(jan5 - 1),
            to: Some(jan5)
        })
        .is_empty()
    );
}

#[test]
fn recorded_window_uses_append_time() {
    let mut f = open_with(|c| c.retrieval.chunk_candidates = 50);
    let first = vec!["the marble orchard by the lagoon".to_string()];
    f.eng.ingest("p", &[conv("x", &first, "")]).unwrap();
    f.eng
        .ingest(
            "p",
            &[conv("other", &["unrelated quartz ember".into()], "")],
        )
        .unwrap();
    drain(&mut f.eng);
    let t = tick();
    let mut grown = first.clone();
    grown.push("a cedar willow grew beside the meadow".into());
    f.eng.ingest("p", &[conv("x", &grown, "")]).unwrap();
    drain(&mut f.eng);

    let conn = f.eng.store().conn();
    let (source_rec, newest): (i64, i64) = conn
        .query_row(
            "SELECT s.recorded_at, max(c.recorded_at) FROM chunk c JOIN source s ON s.id = c.source_id \
             WHERE s.identity = 'x'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert!(
        newest >= t && newest > source_rec,
        "appended chunk is newer"
    );

    let since = SearchFilter {
        recorded: TimeRange {
            from: Some(t),
            to: None,
        },
        ..Default::default()
    };
    let hits = f
        .eng
        .search_with("p", "cedar willow meadow marble", 10, "", &since, &Fake)
        .unwrap();
    assert_eq!(
        hits.iter().map(|h| h.source.as_str()).collect::<Vec<_>>(),
        ["x"],
        "only the appended chunk is recorded after t"
    );
    let before = SearchFilter {
        recorded: TimeRange {
            from: None,
            to: Some(t),
        },
        ..Default::default()
    };
    let (v, b) = f
        .eng
        .candidate_lists_with("p", "cedar willow meadow", &before, &Fake)
        .unwrap();
    let rows = oracle_rows(&f.eng);
    for (r, _) in v.iter().chain(&b) {
        assert!(rows[r].recorded < t, "chunk {r} recorded after the window");
    }
    assert!(
        b.iter().all(|(r, _)| rows[r].identity != "x"),
        "x's new words are not in a chunk recorded before t"
    );
}

#[test]
fn deleted_source_never_returned_before_vector_purge() {
    let mut f = open_with(|_| {});
    let text = vec!["the violin pebble saddle".to_string()];
    f.eng
        .ingest(
            "p",
            &[
                conv("gone", &text, ""),
                conv("kept", &["comet glacier".into()], ""),
            ],
        )
        .unwrap();
    drain(&mut f.eng);
    // Delete in SQLite only: the vectors stay until the purge, listed in pending_vector_removal.
    let d = rr_core::store::delete::delete_source(f.eng.store().conn(), "p", "gone").unwrap();
    assert!(d.found);
    let pending = rr_core::store::delete::pending(f.eng.store().conn()).unwrap();
    assert!(!pending.is_empty());
    let still: Vec<i64> = f
        .eng
        .vector_search_vec(&fake_vector(&text[0]), 10)
        .unwrap()
        .iter()
        .map(|h| h.rowid)
        .collect();
    assert!(
        pending.iter().any(|r| still.contains(r)),
        "vector not purged yet"
    );
    let (v, b) = f
        .eng
        .candidate_lists_with("p", &text[0], &SearchFilter::default(), &Fake)
        .unwrap();
    assert!(v.iter().chain(&b).all(|(r, _)| !pending.contains(r)));
    let hits = f
        .eng
        .search_with("p", &text[0], 10, "", &SearchFilter::default(), &Fake)
        .unwrap();
    assert!(hits.iter().all(|h| h.source != "gone"), "{hits:?}");
}

#[test]
fn unknown_namespace_returns_nothing() {
    let mut f = open_with(|_| {});
    f.eng
        .ingest("p", &[conv("x", &["harbour lantern".into()], "")])
        .unwrap();
    drain(&mut f.eng);
    let none = SearchFilter::default();
    assert!(
        f.eng
            .search_with("nobody", "harbour", 5, "", &none, &Fake)
            .unwrap()
            .is_empty()
    );
    assert!(
        f.eng
            .search_with("Bad NS", "harbour", 5, "", &none, &Fake)
            .is_err()
    );
    let (bytes, loads) = f.eng.filter_table_stats().unwrap();
    assert!(bytes > 0);
    assert_eq!(loads, 1, "searches catch up without reloading");
}

/// The filter table's full load at scale: set `RR_STORE` to a store directory (an LME-S run's,
/// say) and run with `--release --ignored --nocapture`. Opens the store without an embedder.
#[test]
#[ignore = "needs a large store; set RR_STORE; run with --release"]
fn filter_table_full_load_at_scale() {
    let Ok(dir) = std::env::var("RR_STORE") else {
        return;
    };
    let mut c = Config::default();
    c.models.reranker = None; // default `cargo test` loads no real model (#25)
    c.models.embedder = None;
    let eng = Engine::open(Path::new(&dir), c).unwrap();
    let chunks: i64 = eng
        .store()
        .conn()
        .query_row("SELECT count(*) FROM chunk", [], |r| r.get(0))
        .unwrap();
    let t = std::time::Instant::now();
    let (bytes, _) = eng.filter_table_stats().unwrap();
    let el = t.elapsed();
    let t = std::time::Instant::now();
    eng.filter_table_stats().unwrap();
    println!(
        "chunks {chunks}: full load {:.2} ms, {:.2} MB; refresh with nothing new {:.3} ms",
        el.as_secs_f64() * 1e3,
        bytes as f64 / 1e6,
        t.elapsed().as_secs_f64() * 1e3
    );
}

/// The same at ~100k chunks on a synthetic store (no embedder, nothing indexed). Run with
/// `--release --ignored --nocapture`.
#[test]
#[ignore = "timing; run with --release"]
fn filter_table_full_load_100k() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = Config::default();
    c.models.reranker = None; // default `cargo test` loads no real model (#25)
    c.models.embedder = None;
    let mut eng = Engine::open(dir.path(), c).unwrap();
    let mut rng = Rng(5);
    for batch in 0..132 {
        let docs: Vec<Document> = (0..100)
            .map(|i| {
                let parts: Vec<String> = (0..10).map(|_| sentence(&mut rng).repeat(12)).collect();
                conv(&format!("d{batch}-{i}"), &parts, "2026-01-02T00:00:00Z")
            })
            .collect();
        eng.ingest(&format!("ns{}", batch % 10), &docs).unwrap();
    }
    let chunks: i64 = eng
        .store()
        .conn()
        .query_row("SELECT count(*) FROM chunk", [], |r| r.get(0))
        .unwrap();
    let t = std::time::Instant::now();
    let (bytes, _) = eng.filter_table_stats().unwrap();
    let el = t.elapsed();
    let t = std::time::Instant::now();
    eng.filter_table_stats().unwrap();
    println!(
        "chunks {chunks}: full load {:.1} ms, {:.2} MB; refresh with nothing new {:.3} ms",
        el.as_secs_f64() * 1e3,
        bytes as f64 / 1e6,
        t.elapsed().as_secs_f64() * 1e3
    );
}
