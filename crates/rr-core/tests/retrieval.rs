//! The default retrieval path behind `Engine::search` (issue #23): vector and BM25 chunk
//! candidates, chunk-to-source aggregation and weighted RRF. Uses a fake encoder (a hash of the
//! text) so a query equal to a chunk's text is that chunk's nearest vector.

use std::path::Path;

use rr_core::pack::estimate_tokens;
use rr_core::vectors::Encoder;
use rr_core::{
    Config, Document, Engine, Hit, ListRank, Off, PackOptions, Packed, Profile, SearchFilter,
    SearchOptions, Stage, TimeRange, Traced,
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

fn config(models: &Path) -> Config {
    let mut c = Config::default();
    c.models.reranker = None; // default `cargo test` loads no real model (#25)
    c.models.dir = Some(models.to_string_lossy().into_owned());
    c.models.download = false;
    c
}

fn doc(id: &str, text: &str) -> Document {
    Document {
        id: id.into(),
        text: text.into(),
        time: String::new(),
        parts: vec![text.into()],
        speakers: vec!["user".into()],
    }
}

const A: &str = "the lighthouse keeper painted the boat crimson";
const B: &str = "our quarterly budget meeting moved to thursday";
const C: &str = "she planted tomatoes and basil in the garden";

struct Fixture {
    _dir: tempfile::TempDir,
    _models: tempfile::TempDir,
    eng: Engine,
}

fn open_with(edit: impl FnOnce(&mut Config)) -> Fixture {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut c = config(models.path());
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

fn three_docs(edit: impl FnOnce(&mut Config)) -> Fixture {
    let mut f = open_with(edit);
    f.eng
        .ingest("personal", &[doc("a", A), doc("b", B), doc("c", C)])
        .unwrap();
    drain(&mut f.eng);
    f
}

fn search(eng: &Engine, ns: &str, q: &str, k: usize) -> Vec<Hit> {
    eng.search_with(ns, q, k, "", &SearchFilter::default(), &Fake)
        .unwrap()
}

fn ids(hits: &[Hit]) -> Vec<&str> {
    hits.iter().map(|h| h.source.as_str()).collect()
}

#[test]
fn search_ranks_sources_by_rrf() {
    let f = three_docs(|_| {});
    let hits = search(&f.eng, "personal", A, 10);
    assert_eq!(hits.len(), 3, "every source has a vector");
    assert_eq!(hits[0].source, "a");
    assert_eq!(hits[0].score, (2.0f64 / 61.0) as f32);
    assert!(hits.windows(2).all(|w| w[0].score >= w[1].score));
}

#[test]
fn bm25_only_without_embedder() {
    let mut f = open_with(|c| c.models.embedder = None);
    f.eng
        .ingest("personal", &[doc("a", A), doc("b", B), doc("c", C)])
        .unwrap();
    while f.eng.run_jobs().unwrap().done > 0 {}
    let hits = f
        .eng
        .search("personal", "lighthouse crimson", 10, "")
        .unwrap();
    assert_eq!(ids(&hits), vec!["a"]);
    assert_eq!(hits[0].score, (1.0f64 / 61.0) as f32);
    assert!(
        f.eng
            .search("personal", "zeppelin", 10, "")
            .unwrap()
            .is_empty()
    );
}

#[test]
fn vector_only_when_w_bm25_is_zero() {
    let f = three_docs(|c| c.retrieval.w_bm25 = 0.0);
    let hits = search(&f.eng, "personal", B, 10);
    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0].source, "b");
    assert_eq!(hits[0].score, (1.0f64 / 61.0) as f32);
}

#[test]
fn bm25_only_when_w_vector_is_zero() {
    let f = three_docs(|c| c.retrieval.w_vector = 0.0);
    let hits = search(&f.eng, "personal", "tomatoes basil", 10);
    assert_eq!(ids(&hits), vec!["c"]);
}

#[test]
fn no_list_returns_nothing() {
    let f = three_docs(|c| {
        c.retrieval.w_vector = 0.0;
        c.retrieval.w_bm25 = 0.0;
    });
    assert!(search(&f.eng, "personal", A, 10).is_empty());
}

#[test]
fn blank_query_returns_nothing() {
    let f = three_docs(|_| {});
    assert!(search(&f.eng, "personal", "", 10).is_empty());
    assert!(search(&f.eng, "personal", "  \n\t ", 10).is_empty());
    assert!(f.eng.search("personal", "   ", 10, "").unwrap().is_empty());
}

#[test]
fn replaced_and_deleted_chunks_never_returned() {
    let mut f = three_docs(|_| {});
    let old = "zeppelin harbour aquamarine";
    f.eng.ingest("personal", &[doc("x", old)]).unwrap();
    drain(&mut f.eng);
    assert_eq!(search(&f.eng, "personal", old, 10)[0].source, "x");

    // A new version of x; its old chunk is gone but still indexed until the unindex job runs.
    let new = "walrus tangerine observatory";
    f.eng.ingest("personal", &[doc("x", new)]).unwrap();
    let hits = search(&f.eng, "personal", old, 10);
    assert!(
        !ids(&hits).contains(&"x"),
        "stale chunk surfaced x: {hits:?}"
    );
    drain(&mut f.eng);
    let hits = search(&f.eng, "personal", new, 10);
    assert_eq!(hits[0].source, "x");
    assert_eq!(ids(&hits).iter().filter(|s| **s == "x").count(), 1);

    assert!(f.eng.delete("personal", "x").unwrap());
    for q in [old, new] {
        let hits = search(&f.eng, "personal", q, 10);
        assert!(!ids(&hits).contains(&"x"), "deleted x returned: {hits:?}");
    }
}

#[test]
fn appended_source_drops_its_replaced_chunk_before_unindex() {
    let mut f = three_docs(|_| {});
    let first = "zeppelin harbour aquamarine";
    f.eng.ingest("personal", &[doc("x", first)]).unwrap();
    drain(&mut f.eng);
    // The same text plus a turn: one chunk replaces the old one, whose unindex job is pending.
    let more = Document {
        id: "x".into(),
        text: format!("{first}\n\nwalrus tangerine"),
        time: String::new(),
        parts: vec![first.into(), "walrus tangerine".into()],
        speakers: vec!["user".into(), "assistant".into()],
    };
    f.eng.ingest("personal", &[more]).unwrap();
    let hits = search(&f.eng, "personal", first, 10);
    assert!(
        !ids(&hits).contains(&"x"),
        "replaced chunk surfaced x: {hits:?}"
    );
    drain(&mut f.eng);
    assert_eq!(
        search(&f.eng, "personal", "zeppelin walrus", 10)[0].source,
        "x"
    );
}

#[test]
fn other_namespaces_never_returned() {
    let mut f = open_with(|_| {});
    f.eng.ingest("a", &[doc("in-a", A)]).unwrap();
    f.eng.ingest("b", &[doc("in-b", A), doc("b2", B)]).unwrap();
    drain(&mut f.eng);
    assert_eq!(ids(&search(&f.eng, "a", A, 10)), vec!["in-a"]);
    let hits = search(&f.eng, "b", A, 10);
    assert_eq!(hits[0].source, "in-b");
    assert!(!ids(&hits).contains(&"in-a"));
}

#[test]
fn search_is_deterministic() {
    let f = three_docs(|_| {});
    for q in [A, "the garden meeting", "boat budget"] {
        assert_eq!(
            search(&f.eng, "personal", q, 10),
            search(&f.eng, "personal", q, 10)
        );
    }
}

#[test]
fn k_and_pool_cut() {
    let f = three_docs(|c| c.retrieval.pool = 1);
    let one = search(&f.eng, "personal", A, 1);
    assert_eq!(ids(&one), vec!["a"]);
    // pool < k: each list is still cut to k sources, not pool.
    assert_eq!(search(&f.eng, "personal", A, 3).len(), 3);
    assert!(search(&f.eng, "personal", A, 0).is_empty());
}

// --- Reranking (#25), with fake pair scorers instead of the cross-encoder. ---

use std::collections::HashMap;
use std::sync::Mutex;

use rr_core::models::PairScorer;

/// Scores a passage 1.0 if it contains `favourite`, else 0.0, and records every call.
struct Prefers {
    favourite: String,
    calls: Mutex<Vec<Vec<String>>>,
}

impl Prefers {
    fn new(favourite: &str) -> Self {
        Self {
            favourite: favourite.into(),
            calls: Mutex::new(Vec::new()),
        }
    }
}

impl PairScorer for Prefers {
    fn score(&self, _query: &str, passages: &[&str]) -> rr_core::Result<Vec<f32>> {
        self.calls
            .lock()
            .unwrap()
            .push(passages.iter().map(|p| (*p).to_owned()).collect());
        Ok(passages
            .iter()
            .map(|p| {
                if p.contains(&self.favourite) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect())
    }
}

/// Twelve one-chunk sources that all match the query "memo" by BM25 and by vector.
fn memo_docs(edit: impl FnOnce(&mut Config)) -> (Fixture, HashMap<String, String>) {
    let mut f = open_with(edit);
    let texts: HashMap<String, String> = (0..12)
        .map(|i| {
            (
                format!("m{i}"),
                format!("memo {i} about item{i} and topic{}", i * 7),
            )
        })
        .collect();
    let docs: Vec<Document> = (0..12)
        .map(|i| {
            let id = format!("m{i}");
            doc(&id, &texts[&id])
        })
        .collect();
    f.eng.ingest("personal", &docs).unwrap();
    drain(&mut f.eng);
    (f, texts)
}

fn reranked(eng: &Engine, k: usize, scorer: &dyn PairScorer, profile: Option<Profile>) -> Vec<Hit> {
    let opts = SearchOptions {
        profile,
        ..Default::default()
    };
    eng.search_with_scorer("personal", "memo", k, "", &Fake, scorer, &opts)
        .unwrap()
}

#[test]
fn rerank_reorders_head_and_keeps_tail() {
    for depth in [3, 10] {
        let (f, texts) = memo_docs(|c| c.retrieval.rerank_depth = depth);
        let base = search(&f.eng, "personal", "memo", 12);
        assert_eq!(base.len(), 12);
        assert!(base.iter().all(|h| h.rerank.is_none()));
        // The source fused at rank 5 (0-based) contains its own marker; the scorer prefers it.
        let fav = &base[5].source;
        let scorer = Prefers::new(&texts[fav]);
        let hits = reranked(&f.eng, 12, &scorer, None);
        let mut want: Vec<&str> = ids(&base);
        if depth > 5 {
            let s = want.remove(5);
            want.insert(0, s);
        }
        assert_eq!(ids(&hits), want, "depth {depth}");
        for (i, h) in hits.iter().enumerate() {
            assert_eq!(h.rerank.is_some(), i < depth, "depth {depth} rank {i}");
            // `score` stays the fused score.
            let fused = base.iter().find(|b| b.source == h.source).unwrap();
            assert_eq!(h.score, fused.score);
        }
        if depth > 5 {
            assert_eq!(hits[0].rerank, Some(1.0));
            // A source fused below k but inside the depth enters the top k.
            let top3 = reranked(&f.eng, 3, &scorer, None);
            assert_eq!(ids(&top3), vec![fav.as_str(), want[1], want[2]]);
        } else {
            assert_eq!(hits[0].rerank, Some(0.0));
        }
        // The scorer saw exactly the head, in fused order.
        let calls = scorer.calls.lock().unwrap();
        assert_eq!(calls[0].len(), depth);
        for (p, h) in calls[0].iter().zip(&base) {
            assert!(p.contains(&texts[&h.source]), "{p:?} is not {}", h.source);
        }
    }
}

#[test]
fn rerank_off_paths_equal_fused() {
    let (f, texts) = memo_docs(|c| c.retrieval.rerank_depth = 10);
    let base = search(&f.eng, "personal", "memo", 12);
    let scorer = Prefers::new(&texts[&base[5].source]);
    // Per-query `fast` beats the configured `quality`.
    assert_eq!(reranked(&f.eng, 12, &scorer, Some(Profile::Fast)), base);
    assert_ne!(reranked(&f.eng, 12, &scorer, Some(Profile::Quality)), base);

    // Depth 0.
    let (f0, _) = memo_docs(|c| c.retrieval.rerank_depth = 0);
    assert_eq!(reranked(&f0.eng, 12, &scorer, None), base);

    // Configured `fast`; a per-query `quality` turns reranking back on.
    let (ff, _) = memo_docs(|c| {
        c.retrieval.rerank_depth = 10;
        c.retrieval.profile = Profile::Fast;
    });
    assert_eq!(reranked(&ff.eng, 12, &scorer, None), base);
    assert_ne!(reranked(&ff.eng, 12, &scorer, Some(Profile::Quality)), base);
    assert!(
        scorer.calls.lock().unwrap().len() == 2,
        "only the two quality searches scored"
    );

    // No reranker configured: `search_opts` with `quality` is plain fused search.
    let mut fb = open_with(|c| c.models.embedder = None);
    fb.eng
        .ingest("personal", &[doc("a", A), doc("b", B), doc("c", C)])
        .unwrap();
    while fb.eng.run_jobs().unwrap().done > 0 {}
    let plain = fb
        .eng
        .search("personal", "lighthouse budget tomatoes", 10, "")
        .unwrap();
    let opts = SearchOptions {
        profile: Some(Profile::Quality),
        ..Default::default()
    };
    let with_opts = fb
        .eng
        .search_opts("personal", "lighthouse budget tomatoes", 10, "", &opts)
        .unwrap();
    assert!(!plain.is_empty());
    assert_eq!(with_opts, plain);
    assert!(with_opts.iter().all(|h| h.rerank.is_none()));
}

/// The place `source` has in `list`, worked out from the chunk candidates: a source scores its
/// best chunk (the default aggregation) and sources are ranked by that score.
fn expected_place(
    list: &[(i64, f64)],
    rows: &HashMap<i64, (String, String)>,
    source: &str,
) -> Option<ListRank> {
    let mut best: Vec<(&str, f64)> = Vec::new();
    for (rowid, score) in list {
        let s = rows[rowid].0.as_str();
        match best.iter_mut().find(|(b, _)| *b == s) {
            Some(b) => b.1 = b.1.max(*score),
            None => best.push((s, *score)),
        }
    }
    best.sort_by(|a, b| b.1.total_cmp(&a.1));
    let i = best.iter().position(|&(s, _)| s == source)?;
    Some(ListRank {
        rank: i + 1,
        score: best[i].1 as f32,
    })
}

#[test]
fn hit_trace_matches_hand_computed_ranks() {
    let f = three_docs(|_| {});
    let q = "lighthouse crimson";
    let (vec, bm25) = f
        .eng
        .candidate_lists_with("personal", q, &SearchFilter::default(), &Fake)
        .unwrap();
    let all: Vec<i64> = vec.iter().chain(&bm25).map(|&(r, _)| r).collect();
    let rows = chunk_rows(&f.eng, &all);
    let hits = search(&f.eng, "personal", q, 10);
    assert_eq!(hits.len(), 3);
    for (i, h) in hits.iter().enumerate() {
        assert_eq!(h.trace.fused_rank, i + 1);
        assert_eq!(h.trace.vector, expected_place(&vec, &rows, &h.source));
        assert_eq!(h.trace.bm25, expected_place(&bm25, &rows, &h.source));
    }
    // Only `a` has the query's words, so it alone is in both lists.
    assert_eq!(hits[0].source, "a");
    assert_eq!(hits[0].trace.bm25.unwrap().rank, 1);
    assert!(hits.iter().all(|h| h.trace.vector.is_some()));
    assert!(hits[1..].iter().all(|h| h.trace.bm25.is_none()));
}

/// Scores passages in increasing order, so reranking reverses the head.
struct Reverses;

impl PairScorer for Reverses {
    fn score(&self, _query: &str, passages: &[&str]) -> rr_core::Result<Vec<f32>> {
        Ok((0..passages.len()).map(|i| i as f32).collect())
    }
}

/// Scores only the first `.0` passages, later ones higher: a token budget's prefix.
struct Partial(usize);

impl PairScorer for Partial {
    fn score(&self, _query: &str, passages: &[&str]) -> rr_core::Result<Vec<f32>> {
        Ok((0..self.0.min(passages.len())).map(|i| i as f32).collect())
    }
}

#[test]
fn partial_scores_rerank_the_head_and_keep_the_tail_fused() {
    let (f, _) = memo_docs(|c| c.retrieval.rerank_depth = 10);
    let base = search(&f.eng, "personal", "memo", 12);
    let hits = reranked(&f.eng, 12, &Partial(3), None);
    let mut want = ids(&base);
    want[..3].reverse();
    assert_eq!(ids(&hits), want);
    for (i, h) in hits.iter().enumerate() {
        assert_eq!(h.rerank.is_some(), i < 3, "rank {i}");
    }
    assert_eq!(hits[0].rerank, Some(2.0));
    // k larger than the scored head takes the rest from the fused order; smaller cuts it.
    assert_eq!(ids(&reranked(&f.eng, 5, &Partial(3), None)), want[..5]);
    assert_eq!(ids(&reranked(&f.eng, 2, &Partial(3), None)), want[..2]);
}

#[test]
fn hit_trace_fused_rank_survives_rerank() {
    let (f, _) = memo_docs(|c| c.retrieval.rerank_depth = 12);
    let base = search(&f.eng, "personal", "memo", 12);
    let hits = reranked(&f.eng, 12, &Reverses, None);
    for (i, h) in hits.iter().enumerate() {
        assert_eq!(h.trace.fused_rank, 12 - i);
        assert_eq!(h.trace, base[11 - i].trace);
    }
}

#[test]
fn zero_weight_list_has_no_rank() {
    let f = three_docs(|c| c.retrieval.w_vector = 0.0);
    let hits = search(&f.eng, "personal", A, 10);
    assert!(!hits.is_empty());
    assert!(hits.iter().all(|h| h.trace.vector.is_none()));
    assert!(hits.iter().all(|h| h.trace.bm25.is_some()));

    let f = three_docs(|c| c.retrieval.w_bm25 = 0.0);
    let hits = search(&f.eng, "personal", A, 10);
    assert!(!hits.is_empty());
    assert!(hits.iter().all(|h| h.trace.bm25.is_none()));
    assert!(hits.iter().all(|h| h.trace.vector.is_some()));
}

fn traced(eng: &Engine, query: &str, k: usize, opts: &SearchOptions) -> Traced {
    eng.search_traced("personal", query, k, "", opts).unwrap()
}

/// [`traced`] with the fake encoder, for stores with vectors.
fn traced_fake(
    eng: &Engine,
    query: &str,
    k: usize,
    opts: &SearchOptions,
    scorer: Option<&dyn PairScorer>,
) -> Traced {
    eng.search_traced_with("personal", query, k, "", &Fake, scorer, opts)
        .unwrap()
}

#[test]
fn query_trace_reports_skipped_stages() {
    let mut f = open_with(|c| c.models.embedder = None);
    f.eng.ingest("personal", &[doc("a", A)]).unwrap();
    while f.eng.run_jobs().unwrap().done > 0 {}

    let q = traced(&f.eng, "lighthouse", 5, &SearchOptions::default()).query;
    assert_eq!(q.vector, Stage::Off(Off::NoModel));
    assert_eq!(q.bm25, Stage::Ran);
    assert_eq!(q.rerank, Stage::Off(Off::NoModel));
    assert_eq!((q.vector_candidates, q.bm25_candidates), (0, 1));
    assert_eq!(q.eligible_chunks, None);
    assert_eq!(
        (q.ms.encode, q.ms.vector, q.ms.rerank, q.ms.pack),
        (0.0, 0.0, 0.0, 0.0)
    );
    assert!(q.ms.total > 0.0);

    let fast = SearchOptions {
        profile: Some(Profile::Fast),
        ..Default::default()
    };
    let q = traced(&f.eng, "lighthouse", 5, &fast).query;
    assert_eq!(q.profile, Profile::Fast);
    assert_eq!(q.rerank, Stage::Off(Off::FastProfile));

    let none = traced(&f.eng, "lighthouse", 0, &SearchOptions::default());
    assert!(none.hits.is_empty());
    assert_eq!(none.query.bm25, Stage::Off(Off::NothingToRank));
    assert_eq!(none.query.vector, Stage::Off(Off::NoModel));
    assert_eq!(none.query.bm25_candidates, 0);

    let f = three_docs(|c| {
        c.retrieval.w_bm25 = 0.0;
        c.retrieval.rerank_depth = 0;
    });
    let q = traced_fake(&f.eng, "  ", 5, &SearchOptions::default(), None).query;
    assert_eq!(q.vector, Stage::Off(Off::NothingToRank));
    assert_eq!(q.bm25, Stage::Off(Off::ZeroWeight));
    assert_eq!(q.rerank, Stage::Off(Off::ZeroDepth));
}

#[test]
fn query_trace_reports_filter_and_count() {
    let f = three_docs(|c| c.retrieval.rerank_depth = 2);
    let filter = SearchFilter {
        recorded: TimeRange {
            from: Some(0),
            to: None,
        },
        ..Default::default()
    };
    let opts = SearchOptions {
        filter,
        ..Default::default()
    };
    let scorer = Prefers::new("tomatoes");
    let q = traced_fake(&f.eng, "lighthouse", 5, &opts, Some(&scorer)).query;
    assert_eq!(q.filter, filter);
    assert_eq!(q.eligible_chunks, Some(3));
    assert_eq!((q.vector_candidates, q.bm25_candidates), (3, 1));
    assert_eq!((q.vector, q.bm25), (Stage::Ran, Stage::Ran));
    assert_eq!(q.rerank, Stage::Ran);
    assert_eq!(q.profile, Profile::Quality);
    assert_eq!(q.aggregation, f.eng.config().retrieval.aggregation);
    assert_eq!(q.rrf_k, f.eng.config().retrieval.rrf_k);
    assert_eq!((q.w_vector, q.w_bm25), (1.0, 1.0));

    // A window in the past keeps nothing.
    let past = SearchOptions {
        filter: SearchFilter {
            recorded: TimeRange {
                from: None,
                to: Some(1),
            },
            ..Default::default()
        },
        ..Default::default()
    };
    let got = traced_fake(&f.eng, "lighthouse", 5, &past, Some(&scorer));
    assert!(got.hits.is_empty());
    assert_eq!(got.query.eligible_chunks, Some(0));
    assert_eq!(got.query.rerank, Stage::Off(Off::NothingToRank));
}

#[test]
fn search_traced_hits_equal_search_opts() {
    let f = three_docs(|_| {});
    let scorer = Prefers::new("tomatoes");
    let opts = SearchOptions::default();
    for q in ["lighthouse crimson", "the garden meeting", "zeppelin"] {
        let plain = f
            .eng
            .search_with_scorer("personal", q, 10, "", &Fake, &scorer, &opts)
            .unwrap();
        assert_eq!(traced_fake(&f.eng, q, 10, &opts, Some(&scorer)).hits, plain);
    }

    // The public entry points, without models.
    let mut f = open_with(|c| c.models.embedder = None);
    f.eng
        .ingest("personal", &[doc("a", A), doc("c", C)])
        .unwrap();
    while f.eng.run_jobs().unwrap().done > 0 {}
    let plain = f
        .eng
        .search_opts("personal", "lighthouse garden", 10, "", &opts)
        .unwrap();
    assert_eq!(plain.len(), 2);
    assert_eq!(traced(&f.eng, "lighthouse garden", 10, &opts).hits, plain);
}

#[test]
fn rerank_ties_keep_fused_order() {
    let (f, _) = memo_docs(|c| c.retrieval.rerank_depth = 10);
    let base = search(&f.eng, "personal", "memo", 12);
    let scorer = Prefers::new("no passage contains this");
    let hits = reranked(&f.eng, 12, &scorer, None);
    assert_eq!(ids(&hits), ids(&base));
    assert!(hits[..10].iter().all(|h| h.rerank == Some(0.0)));
    assert!(hits[10..].iter().all(|h| h.rerank.is_none()));
}

/// The text of every chunk in `rowids`, and the source it belongs to, read from the store.
fn chunk_rows(eng: &Engine, rowids: &[i64]) -> HashMap<i64, (String, String)> {
    let conn = eng.store().conn();
    rowids
        .iter()
        .map(|&rowid| {
            let (sid, identity, start, end): (i64, String, i64, i64) = conn
                .query_row(
                    "SELECT c.source_id, s.identity, c.start, c.\"end\" FROM chunk c \
                     JOIN source s ON s.id = c.source_id WHERE c.rowid = ?1",
                    [rowid],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
                )
                .unwrap();
            let text = rr_core::store::text::read_range(
                conn,
                sid,
                start as usize,
                end as usize,
                &rr_core::codec::Dictionary::None,
            )
            .unwrap();
            (rowid, (identity, text))
        })
        .collect()
}

#[test]
fn search_unchanged_by_pack_refactor() {
    let f = three_docs(|_| {});
    let got: Vec<(String, f32)> = search(&f.eng, "personal", "the garden boat", 10)
        .into_iter()
        .map(|h| (h.source, h.score))
        .collect();
    assert_eq!(
        format!("{got:?}"),
        r#"[("c", 0.032786883), ("a", 0.032258064), ("b", 0.015873017)]"#
    );
}

const TURNS: [&str; 3] = [
    "I moved to Lisbon in the spring — très heureux.",
    "The lighthouse keeper painted the boat crimson.",
    "She planted tomatoes and basil in the garden.",
];

/// Two sources of one-turn chunks.
fn turn_docs(edit: impl FnOnce(&mut Config)) -> Fixture {
    let mut f = open_with(|c| {
        c.chunking.max_chars = 60;
        edit(c);
    });
    let conversation = |id: &str, parts: &[&str]| Document {
        id: id.into(),
        text: parts.join("\n"),
        time: String::new(),
        parts: parts.iter().map(|p| (*p).to_owned()).collect(),
        speakers: vec!["user".into(); parts.len()],
    };
    f.eng
        .ingest(
            "personal",
            &[
                conversation("trip", &TURNS),
                conversation("work", &["The budget meeting moved to thursday."]),
            ],
        )
        .unwrap();
    drain(&mut f.eng);
    f
}

fn pack(eng: &Engine, query: &str, budget_tokens: usize) -> Packed {
    let opts = PackOptions {
        budget_tokens: Some(budget_tokens),
        ..Default::default()
    };
    eng.pack_with("personal", query, "", &opts, &Fake, None)
        .unwrap()
}

/// `read_range(start, end)` of the stored text of `source`.
fn stored_range(eng: &Engine, source: &str, start: usize, end: usize) -> String {
    let conn = eng.store().conn();
    let id: i64 = conn
        .query_row("SELECT id FROM source WHERE identity = ?1", [source], |r| {
            r.get(0)
        })
        .unwrap();
    rr_core::store::text::read_range(conn, id, start, end, &rr_core::codec::Dictionary::None)
        .unwrap()
}

#[test]
fn pack_text_is_verbatim_read_range() {
    for merge in [true, false] {
        let f = turn_docs(|c| c.retrieval.merge_spans = merge);
        let packed = pack(&f.eng, "lighthouse boat", 2000);
        assert_eq!(packed.passages.len(), if merge { 2 } else { 4 });
        for p in &packed.passages {
            assert_eq!(p.text, stored_range(&f.eng, &p.source, p.start, p.end));
            assert_eq!(p.tokens, estimate_tokens(&p.text));
            // The normaliser puts a blank line between turns; each turn is as it was given.
            if p.source == "trip" {
                let ingested = p.text.split("\n\n").all(|turn| TURNS.contains(&turn));
                assert!(ingested, "{:?}", p.text);
            }
            assert!(p.score > 0.0 && p.rerank.is_none());
        }
    }
}

#[test]
fn pack_merges_adjacent_turns_of_one_source() {
    let f = turn_docs(|_| {});
    let packed = pack(&f.eng, "lighthouse boat", 2000);
    let trip: Vec<_> = packed
        .passages
        .iter()
        .filter(|p| p.source == "trip")
        .collect();
    assert_eq!(trip.len(), 1);
    assert!(TURNS.iter().all(|t| trip[0].text.contains(t)));
}

#[test]
fn pack_respects_budget_on_real_store() {
    let f = turn_docs(|_| {});
    for budget in 0..60 {
        let packed = pack(&f.eng, "lighthouse boat", budget);
        let sum: usize = packed.passages.iter().map(|p| p.tokens).sum();
        assert_eq!(packed.tokens, sum);
        assert!(sum <= budget, "{sum} > {budget}");
        // The shortest turn is 10 tokens.
        assert_eq!(packed.passages.is_empty(), budget < 10, "budget {budget}");
    }
    assert!(pack(&f.eng, "  ", 2000).passages.is_empty());
    // No budget in the call: the configured one.
    let f = turn_docs(|c| c.retrieval.budget_tokens = 0);
    let opts = PackOptions::default();
    let packed = f
        .eng
        .pack_with("personal", "lighthouse", "", &opts, &Fake, None)
        .unwrap();
    assert!(packed.passages.is_empty());
}

#[test]
fn passage_trace_counts_merged_chunks() {
    let f = turn_docs(|_| {});
    let packed = pack(&f.eng, "lighthouse boat", 2000);
    let hits = search(&f.eng, "personal", "lighthouse boat", 50);
    for p in &packed.passages {
        let at = hits.iter().position(|h| h.source == p.source).unwrap();
        assert_eq!(p.trace.source_rank, at + 1);
        assert_eq!(p.trace.hit, hits[at].trace);
        assert_eq!(p.trace.chunks, if p.source == "trip" { 3 } else { 1 });
        assert!((1..=4).contains(&p.trace.chunk_rank), "{:?}", p.trace);
    }
    // The fused chunk list starts with the chunk that has the query's words, in `trip`.
    let trip = packed.passages.iter().find(|p| p.source == "trip").unwrap();
    assert_eq!(trip.trace.chunk_rank, 1);
    assert_eq!(packed.query.vector, Stage::Ran);
    assert!(packed.query.ms.total >= packed.query.ms.pack);
    assert!(packed.query.ms.pack > 0.0);

    // Unmerged, each passage is one chunk with its own place.
    let f = turn_docs(|c| c.retrieval.merge_spans = false);
    let packed = pack(&f.eng, "lighthouse boat", 2000);
    let mut ranks: Vec<usize> = packed.passages.iter().map(|p| p.trace.chunk_rank).collect();
    ranks.sort_unstable();
    assert_eq!(ranks, [1, 2, 3, 4]);
    assert!(packed.passages.iter().all(|p| p.trace.chunks == 1));
}

#[test]
fn pack_reports_the_sources_rerank_score() {
    let f = turn_docs(|_| {});
    let scorer = Prefers::new("tomatoes");
    let opts = PackOptions::default();
    let packed = f
        .eng
        .pack_with("personal", "lighthouse", "", &opts, &Fake, Some(&scorer))
        .unwrap();
    assert!(packed.passages.iter().all(|p| p.rerank.is_some()));
}

#[test]
fn rerank_passage_is_best_vector_chunk_else_bm25() {
    // Several short turns per source, one chunk each: a source has several candidate chunks.
    let turns = |id: &str, parts: &[&str]| Document {
        id: id.into(),
        text: parts.join("\n"),
        time: String::new(),
        parts: parts.iter().map(|p| (*p).to_owned()).collect(),
        speakers: vec!["user".into(); parts.len()],
    };
    let docs = [
        turns(
            "a",
            &[
                "the lighthouse keeper painted the old boat",
                "crimson lighthouse crimson lighthouse",
                "nothing relevant in this turn at all",
            ],
        ),
        turns(
            "b",
            &[
                "budget meeting moved to thursday",
                "a crimson scarf for the lighthouse trip",
            ],
        ),
        turns(
            "c",
            &[
                "she planted tomatoes in the back garden",
                "the crimson tomatoes were ripe",
            ],
        ),
    ];
    let query = "crimson lighthouse";
    for w_vector in [1.0, 0.0] {
        let mut f = open_with(|c| {
            c.chunking.max_chars = 50;
            c.retrieval.rerank_depth = 10;
            c.retrieval.w_vector = w_vector;
        });
        f.eng.ingest("personal", &docs).unwrap();
        drain(&mut f.eng);
        let (vec, bm25) = f
            .eng
            .candidate_lists_with("personal", query, &SearchFilter::default(), &Fake)
            .unwrap();
        assert_eq!(vec.is_empty(), w_vector == 0.0);
        let all: Vec<i64> = vec.iter().chain(&bm25).map(|&(r, _)| r).collect();
        let rows = chunk_rows(&f.eng, &all);
        if w_vector != 0.0 {
            // Every chunk is a vector candidate; each turn is its own chunk.
            assert_eq!(rows.len(), 7, "turns are separate chunks: {rows:?}");
        }
        // The oracle: the first chunk of each source in the vector list, then in the BM25 list.
        let mut want: HashMap<&str, &str> = HashMap::new();
        for r in &all {
            let (src, text) = &rows[r];
            want.entry(src.as_str()).or_insert(text.as_str());
        }
        let base = f
            .eng
            .search_with("personal", query, 10, "", &SearchFilter::default(), &Fake)
            .unwrap();
        let scorer = Prefers::new("unused");
        let opts = SearchOptions::default();
        f.eng
            .search_with_scorer("personal", query, 10, "", &Fake, &scorer, &opts)
            .unwrap();
        let calls = scorer.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].len(), base.len());
        for (passage, h) in calls[0].iter().zip(&base) {
            assert_eq!(passage, want[h.source.as_str()], "source {}", h.source);
        }
        if w_vector == 0.0 {
            // BM25 alone: a's passage is its keyword-dense turn, not its first.
            let a = base.iter().position(|h| h.source == "a").unwrap();
            assert!(
                calls[0][a].contains("crimson lighthouse crimson"),
                "{:?}",
                calls[0][a]
            );
        }
    }
}
