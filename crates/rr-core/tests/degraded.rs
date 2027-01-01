//! Degraded modes (issue #28, design §8.3): search never fails because a model or a derived
//! file is broken. Real stores and files; a model is broken by leaving it out, a derived file by
//! deleting or damaging it.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rr_core::models::PairScorer;
use rr_core::vectors::{Encoder, Route};
use rr_core::{
    Config, Document, Engine, Error, Hit, Off, Profile, SearchFilter, SearchOptions, Stage, Traced,
};

const DIM: usize = 384;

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

struct Fake;

impl Encoder for Fake {
    fn dim(&self) -> usize {
        DIM
    }
    fn encode(&self, texts: &[&str]) -> rr_core::Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| fake_vector(t)).collect())
    }
}

/// Fails until `ok` is set; counts its calls.
struct Flaky {
    ok: AtomicBool,
    calls: AtomicUsize,
}

impl Flaky {
    fn new() -> Self {
        Self {
            ok: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
        }
    }
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
    fn fail(&self) -> rr_core::Result<()> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.ok.load(Ordering::SeqCst) {
            Ok(())
        } else {
            Err(Error::Model {
                model: "test-model".into(),
                detail: "not installed".into(),
            })
        }
    }
}

impl Encoder for Flaky {
    fn dim(&self) -> usize {
        DIM
    }
    fn encode(&self, texts: &[&str]) -> rr_core::Result<Vec<Vec<f32>>> {
        self.fail()?;
        Fake.encode(texts)
    }
}

impl PairScorer for Flaky {
    fn score(&self, _: &str, passages: &[&str]) -> rr_core::Result<Vec<f32>> {
        self.fail()?;
        Ok(passages.iter().map(|p| p.len() as f32).collect())
    }
}

/// Returns this many scores whatever it is asked for.
struct Count(usize);

impl PairScorer for Count {
    fn score(&self, _: &str, _: &[&str]) -> rr_core::Result<Vec<f32>> {
        Ok(vec![1.0; self.0])
    }
}

fn config(models: &Path) -> Config {
    let mut c = Config::default();
    c.models.reranker = None;
    c.models.dir = Some(models.to_string_lossy().into_owned());
    c.models.download = false;
    c.vectors.hnsw_min = 10;
    c.vectors.exact_max = 0;
    c
}

fn docs(n: usize) -> Vec<Document> {
    (0..n)
        .map(|i| {
            let text = format!("note {i} about lighthouse{i} and harbour{i} weather");
            Document {
                id: format!("d{i}"),
                text: text.clone(),
                time: String::new(),
                parts: vec![text],
                speakers: vec!["user".into()],
            }
        })
        .collect()
}

struct Store {
    dir: tempfile::TempDir,
    models: tempfile::TempDir,
}

impl Store {
    fn new(n: usize) -> Self {
        let s = Self {
            dir: tempfile::tempdir().unwrap(),
            models: tempfile::tempdir().unwrap(),
        };
        let mut eng = s.open();
        eng.ingest("personal", &docs(n)).unwrap();
        while eng.run_jobs_with(&Fake).unwrap().done > 0 {}
        drop(eng); // saves the index
        s
    }
    fn open(&self) -> Engine {
        self.open_with(|_| {})
    }
    fn open_with(&self, edit: impl FnOnce(&mut Config)) -> Engine {
        let mut c = config(self.models.path());
        edit(&mut c);
        Engine::open(self.dir.path(), c).unwrap()
    }
    fn file(&self, prefix: &str, ext: &str) -> std::path::PathBuf {
        std::fs::read_dir(self.dir.path())
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| {
                let n = p.file_name().unwrap().to_string_lossy().into_owned();
                n.starts_with(prefix) && n.ends_with(ext)
            })
            .unwrap_or_else(|| panic!("no {prefix}*{ext}"))
    }
}

fn opts() -> SearchOptions {
    SearchOptions::default()
}

fn traced(eng: &Engine, q: &str, scorer: Option<&dyn PairScorer>) -> Traced {
    eng.search_traced_with("personal", q, 10, "", &Fake, scorer, &opts())
        .unwrap()
}

fn ids(hits: &[Hit]) -> Vec<&str> {
    hits.iter().map(|h| h.source.as_str()).collect()
}

const Q: &str = "lighthouse3 harbour3";

#[test]
fn healthy_search_has_no_notes_and_no_stale() {
    let s = Store::new(30);
    let eng = s.open();
    let t = traced(&eng, Q, None);
    assert!(t.query.notes.is_empty());
    assert_eq!(t.query.vector_stale, 0);
    assert_eq!(t.query.vector, Stage::Ran);
    assert_eq!(t.query.vector_route, Some(Route::Hnsw));
}

#[test]
fn missing_model_search_uses_bm25() {
    let s = Store::new(30);
    let eng = s.open(); // the embedder is configured, its files are not installed
    let t = eng
        .search_traced("personal", Q, 10, "", &opts())
        .expect("search degrades, not fails");
    assert_eq!(ids(&t.hits)[0], "d3");
    assert_eq!(t.query.vector, Stage::Off(Off::Unavailable));
    assert_eq!(t.query.bm25, Stage::Ran);
    assert_eq!(t.query.vector_route, None);
    assert_eq!(t.query.vector_candidates, 0);
    assert_eq!(t.query.notes.len(), 1);
    assert!(
        t.query.notes[0].starts_with("vector: "),
        "{:?}",
        t.query.notes
    );
    assert!(
        t.query.notes[0].contains("bge-small"),
        "{:?}",
        t.query.notes
    );
    // The plain calls degrade the same way.
    assert_eq!(ids(&eng.search("personal", Q, 10, "").unwrap())[0], "d3");
    assert!(eng.pack("personal", Q, "", &Default::default()).is_ok());
}

#[test]
fn missing_reranker_keeps_fused_order() {
    let s = Store::new(30);
    let eng = s.open_with(|c| {
        c.models.embedder = None;
        c.models.reranker = Some("ms-minilm".into()); // not installed
    });
    let t = eng.search_traced("personal", Q, 10, "", &opts()).unwrap();
    assert_eq!(t.query.rerank, Stage::Off(Off::Unavailable));
    assert!(t.hits.iter().all(|h| h.rerank.is_none()));
    assert!(t.query.notes.iter().any(|n| n.starts_with("rerank: ")));
    let fast = SearchOptions {
        profile: Some(Profile::Fast),
        ..SearchOptions::default()
    };
    let f = eng.search_opts("personal", Q, 10, "", &fast).unwrap();
    assert_eq!(t.hits, f);
}

#[test]
fn wrong_score_count_keeps_fused_order() {
    let s = Store::new(30);
    let eng = s.open();
    let base = traced(&eng, Q, None);
    // None at all, and one more than the passages (30 sources, depth 100).
    drop(eng);
    for count in [0, 31] {
        let eng = s.open();
        let t = traced(&eng, Q, Some(&Count(count)));
        assert_eq!(t.query.rerank, Stage::Off(Off::Unavailable), "{count}");
        assert_eq!(t.hits, base.hits, "{count}");
    }
}

#[test]
fn failed_model_is_not_retried_until_backoff() {
    let s = Store::new(30);
    // A long backoff: one attempt, then none.
    let eng = s.open_with(|c| c.models.retry_secs = 3600);
    let (enc, rer) = (Flaky::new(), Flaky::new());
    let search = |eng: &Engine, enc: &Flaky, rer: &Flaky| {
        eng.search_traced_with("personal", Q, 10, "", enc, Some(rer), &opts())
            .unwrap()
    };
    let first = search(&eng, &enc, &rer);
    assert_eq!((enc.calls(), rer.calls()), (1, 1));
    assert_eq!(first.query.vector, Stage::Off(Off::Unavailable));
    assert_eq!(first.query.rerank, Stage::Off(Off::Unavailable));
    let second = search(&eng, &enc, &rer);
    assert_eq!(
        (enc.calls(), rer.calls()),
        (1, 1),
        "no attempt in the window"
    );
    assert_eq!(second.query.vector, Stage::Off(Off::Unavailable));
    assert!(second.query.notes.iter().any(|n| n.contains("retry in")));
    assert_eq!(second.hits, first.hits);

    drop(eng);
    // Zero retries on every search; a model that appears is used and clears the failure.
    let eng = s.open_with(|c| c.models.retry_secs = 0);
    let (enc, rer) = (Flaky::new(), Flaky::new());
    search(&eng, &enc, &rer);
    search(&eng, &enc, &rer);
    assert_eq!((enc.calls(), rer.calls()), (2, 2));
    enc.ok.store(true, Ordering::SeqCst);
    rer.ok.store(true, Ordering::SeqCst);
    let healed = search(&eng, &enc, &rer);
    assert_eq!(healed.query.vector, Stage::Ran);
    assert_eq!(healed.query.rerank, Stage::Ran);
    assert!(healed.query.notes.is_empty());
}

#[test]
fn deleted_index_file_searches_exact() {
    let s = Store::new(30);
    let healthy = {
        let eng = s.open();
        let t = traced(&eng, Q, None);
        assert_eq!(t.query.vector_route, Some(Route::Hnsw));
        t
    };
    std::fs::remove_file(s.file("hnsw-", ".rri")).unwrap();
    let eng = s.open();
    let t = traced(&eng, Q, None);
    assert_eq!(t.query.vector_route, Some(Route::Exact));
    assert_eq!(t.query.vector, Stage::Ran);
    assert_eq!(t.hits, healthy.hits);
    assert!(t.query.notes.is_empty());
}

#[test]
fn corrupted_index_file_searches_exact() {
    let s = Store::new(30);
    let healthy = traced(&s.open(), Q, None);
    let path = s.file("hnsw-", ".rri");
    let mut bytes = std::fs::read(&path).unwrap();
    for b in bytes.iter_mut().skip(16).step_by(7) {
        *b ^= 0xFF;
    }
    std::fs::write(&path, bytes).unwrap();
    let eng = s.open();
    let t = traced(&eng, Q, None);
    assert_eq!(t.query.vector, Stage::Ran);
    assert_eq!(t.query.vector_route, Some(Route::Exact));
    assert_eq!(t.hits, healthy.hits);
}

#[test]
fn corrupted_vector_file_still_searches() {
    let s = Store::new(30);
    let path = s.file("vectors-", ".rrv");
    let mut bytes = std::fs::read(&path).unwrap();
    for b in bytes.iter_mut().take(64) {
        *b ^= 0xFF;
    }
    std::fs::write(&path, bytes).unwrap();
    let eng = s.open();
    let t = traced(&eng, Q, None);
    assert_eq!(ids(&t.hits)[0], "d3", "BM25 still answers");
    assert!(t.query.vector_stale > 0, "{:?}", t.query);
    let aside = std::fs::read_dir(s.dir.path()).unwrap().any(|e| {
        e.unwrap()
            .file_name()
            .to_string_lossy()
            .contains(".rrv.corrupt-")
    });
    assert!(aside, "the damaged file is set aside");
}

#[test]
fn deleted_vector_file_reports_stale() {
    let s = Store::new(30);
    std::fs::remove_file(s.file("vectors-", ".rrv")).unwrap();
    let eng = s.open();
    let t = traced(&eng, Q, None);
    assert_eq!(ids(&t.hits)[0], "d3");
    assert_eq!(t.query.vector_stale, 30);
}

#[test]
fn store_errors_still_fail() {
    let s = Store::new(5);
    let eng = s.open();
    let bad = eng.search_traced_with("not a namespace!", Q, 10, "", &Fake, None, &opts());
    assert!(matches!(bad, Err(Error::InvalidNamespace { .. })));
    let bad = eng.search("not a namespace!", Q, 10, "");
    assert!(matches!(bad, Err(Error::InvalidNamespace { .. })));
    let locked = Engine::open(s.dir.path(), config(s.models.path()));
    assert!(matches!(locked, Err(Error::StoreLocked { .. })));
}

#[test]
fn query_text_never_in_notes() {
    let s = Store::new(30);
    let eng = s.open_with(|c| c.models.reranker = Some("ms-minilm".into()));
    let q = "zyxwvu-secret-query lighthouse3";
    let t = eng.search_traced("personal", q, 10, "", &opts()).unwrap();
    assert!(!t.query.notes.is_empty());
    for n in &t.query.notes {
        assert!(!n.contains("zyxwvu"), "{n}");
    }
    let _ = SearchFilter::default();
}

#[test]
fn config_without_retry_secs_loads() {
    let c: Config = serde_json::from_str(r#"{"models": {"idle_unload_secs": 5}}"#).unwrap();
    assert_eq!(c.models.retry_secs, 30);
    assert_eq!(c.models.idle_unload_secs, 5);
}
