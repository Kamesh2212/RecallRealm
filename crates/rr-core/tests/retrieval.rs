//! The default retrieval path behind `Engine::search` (issue #23): vector and BM25 chunk
//! candidates, chunk-to-source aggregation and weighted RRF. Uses a fake encoder (a hash of the
//! text) so a query equal to a chunk's text is that chunk's nearest vector.

use std::path::Path;

use rr_core::vectors::Encoder;
use rr_core::{Config, Document, Engine, Hit, SearchFilter};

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
