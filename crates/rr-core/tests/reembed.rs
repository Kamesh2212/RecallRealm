//! Background re-embedding on a model change (issue #22). Fake encoders of the catalogue
//! models' dimensions stand in for bge-small (384) and bge-base (768); `minilm` (384) is the third
//! model of the config-change tests.

use std::cell::Cell;
use std::path::{Path, PathBuf};

use rr_core::vectors::{self, EmbedderState, Encoder, VectorIndex};
use rr_core::{BuildProgress, Config, Document, EmbedderStatus, Engine, Error};
use rusqlite::Connection;

/// A deterministic fake encoder of dimension `dim`; `salt` makes two models of the same
/// dimension give different vectors. Counts the texts it encodes.
struct Fake {
    dim: usize,
    salt: &'static str,
    encoded: Cell<usize>,
}

impl Fake {
    fn new(dim: usize, salt: &'static str) -> Self {
        Self {
            dim,
            salt,
            encoded: Cell::new(0),
        }
    }
    fn a() -> Self {
        Self::new(384, "a")
    }
    fn b() -> Self {
        Self::new(768, "b")
    }
    fn vector(&self, text: &str) -> Vec<f32> {
        fake_vector(self.salt, text, self.dim)
    }
}

fn fake_vector(salt: &str, text: &str, dim: usize) -> Vec<f32> {
    let mut xof = blake3::Hasher::new()
        .update(salt.as_bytes())
        .update(text.as_bytes())
        .finalize_xof();
    let mut b = [0u8; 2];
    let v: Vec<f32> = (0..dim)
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
        self.dim
    }
    fn encode(&self, texts: &[&str]) -> rr_core::Result<Vec<Vec<f32>>> {
        self.encoded.set(self.encoded.get() + texts.len());
        Ok(texts.iter().map(|t| self.vector(t)).collect())
    }
}

fn config(models: &Path, embedder: &str) -> Config {
    let mut c = Config::default();
    c.models.reranker = None; // default `cargo test` loads no real model (#25)
    c.models.dir = Some(models.to_string_lossy().into_owned());
    c.models.download = false;
    c.models.embedder = Some(embedder.into());
    // Deterministic builds: chunk caps only (the time budget has its own test).
    c.vectors.reembed_budget_ms = 0;
    c
}

fn docs(tag: &str, range: std::ops::Range<usize>) -> Vec<Document> {
    range
        .map(|i| Document {
            id: format!("{tag}-{i}"),
            text: format!("Document {i} of the {tag} series, about topic {}.", i * 7),
            ..Document::default()
        })
        .collect()
}

fn doc_text(tag: &str, i: usize) -> String {
    format!("Document {i} of the {tag} series, about topic {}.", i * 7)
}

fn state(eng: &Engine) -> Option<EmbedderState> {
    vectors::embedder_state(eng.store().conn()).unwrap()
}

fn model_id(conn: &Connection, name: &str) -> i64 {
    conn.query_row("SELECT id FROM model WHERE name = ?1", [name], |r| r.get(0))
        .unwrap()
}

/// The model files in `dir`, sorted by name.
fn model_files(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| (n.starts_with("vectors-") || n.starts_with("hnsw-")) && !n.contains("corrupt"))
        .collect();
    v.sort();
    v
}

fn index_state_names(conn: &Connection) -> Vec<String> {
    conn.prepare("SELECT name FROM index_state WHERE name <> 'fts' ORDER BY name")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

fn path_of(dir: &Path, name: &str) -> PathBuf {
    dir.join(name)
}

// ---- step 1: state and garbage collection ----

#[test]
fn a_new_store_makes_the_configured_model_active() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let eng = Engine::open(dir.path(), config(models.path(), "bge-small")).unwrap();
    let a = model_id(eng.store().conn(), "bge-small");
    assert_eq!(
        state(&eng),
        Some(EmbedderState {
            active: a,
            building: None
        })
    );
}

#[test]
fn a_pre_22_store_keeps_its_vectors() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    {
        let mut eng = Engine::open(dir.path(), config(models.path(), "bge-small")).unwrap();
        eng.ingest("ns", &docs("a", 0..20)).unwrap();
        eng.run_jobs_with(&Fake::a()).unwrap();
        // As a store written before #22: no state row.
        eng.store()
            .conn()
            .execute("DELETE FROM embedder_state", [])
            .unwrap();
    }
    let eng = Engine::open(dir.path(), config(models.path(), "bge-small")).unwrap();
    let a = model_id(eng.store().conn(), "bge-small");
    assert_eq!(state(&eng).unwrap().active, a);
    assert_eq!(eng.vectors().unwrap().file().len(), 20);
}

#[test]
fn no_embedder_changes_nothing() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut c = config(models.path(), "bge-small");
    c.models.embedder = None;
    let mut eng = Engine::open(dir.path(), c).unwrap();
    eng.ingest("ns", &docs("a", 0..5)).unwrap();
    eng.run_jobs().unwrap();
    assert_eq!(state(&eng), None);
    assert!(eng.embedder_status().unwrap().is_none());
    assert!(eng.vector_search("x", 5).unwrap().is_empty());
    assert!(
        eng.vector_search_vec(&Fake::a().vector("x"), 5)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn gc_removes_only_other_models() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    {
        let mut eng = Engine::open(dir.path(), config(models.path(), "bge-small")).unwrap();
        eng.ingest("ns", &docs("a", 0..10)).unwrap();
        eng.run_jobs_with(&Fake::a()).unwrap();
        let a = model_id(eng.store().conn(), "bge-small");
        // A kept model's file set aside as corrupt stays.
        std::fs::write(
            path_of(dir.path(), &format!("vectors-{a}.rrv.corrupt-1")),
            b"x",
        )
        .unwrap();
    }
    // Leftovers of a model id the state does not name, including a file set aside as corrupt.
    for name in [
        "vectors-77.rrv",
        "vectors-77.rrv.purge",
        "hnsw-77.rri",
        "hnsw-77.rri.tmp",
        "vectors-77.rrv.corrupt-1",
    ] {
        std::fs::write(path_of(dir.path(), name), b"x").unwrap();
    }
    {
        let conn = Connection::open(dir.path().join("memory.db")).unwrap();
        conn.execute(
            "INSERT INTO index_state(name, high_water, updated_at)
             VALUES ('vector:77', 5, 0), ('hnsw-77', 5, 0)",
            [],
        )
        .unwrap();
    }
    let eng = Engine::open(dir.path(), config(models.path(), "bge-small")).unwrap();
    let a = model_id(eng.store().conn(), "bge-small");
    assert_eq!(model_files(dir.path()), vec![format!("vectors-{a}.rrv")]);
    assert!(!path_of(dir.path(), "vectors-77.rrv.corrupt-1").exists());
    assert!(path_of(dir.path(), &format!("vectors-{a}.rrv.corrupt-1")).exists());
    assert_eq!(
        index_state_names(eng.store().conn()),
        vec![format!("vector:{a}")]
    );
}

// ---- step 2: two models ----

/// A store with `n` documents embedded by bge-small (fake A), reopened with bge-base configured.
fn changed_store(dir: &Path, models: &Path, n: usize) -> Engine {
    changed_store_with(dir, models, n, &|_| {})
}

/// Like [`changed_store`], with `tweak` applied to both configurations.
fn changed_store_with(dir: &Path, models: &Path, n: usize, tweak: &dyn Fn(&mut Config)) -> Engine {
    let mut c = config(models, "bge-small");
    tweak(&mut c);
    let mut eng = Engine::open(dir, c).unwrap();
    eng.ingest("ns", &docs("a", 0..n)).unwrap();
    eng.run_jobs_with(&Fake::a()).unwrap();
    drop(eng);
    let mut c = config(models, "bge-base");
    tweak(&mut c);
    Engine::open(dir, c).unwrap()
}

fn building(eng: &Engine) -> Option<BuildProgress> {
    eng.embedder_status().unwrap().unwrap().building
}

/// Vector search through the engine equals exact search over the active model's file, finds
/// `text` first, and returns `k` hits.
fn assert_search(eng: &Engine, enc: &Fake, text: &str, k: usize) {
    let q = enc.vector(text);
    let hits = eng.vector_search_vec(&q, k).unwrap();
    assert_eq!(hits.len(), k);
    let v = eng.vectors().unwrap();
    assert_eq!(v.file().dim(), enc.dim);
    assert_eq!(hits, v.file().search(&q, k, None).unwrap());
    assert!(hits[0].score > 0.999, "{text}: {:?}", hits[0]);
}

#[test]
fn a_model_change_opens_both_models() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let eng = changed_store(dir.path(), models.path(), 30);
    let conn = eng.store().conn();
    let (a, b) = (model_id(conn, "bge-small"), model_id(conn, "bge-base"));
    assert_eq!(
        state(&eng),
        Some(EmbedderState {
            active: a,
            building: Some(b)
        })
    );
    assert_eq!(
        eng.embedder_status().unwrap(),
        Some(EmbedderStatus {
            active: a,
            building: Some(BuildProgress {
                model: b,
                done: 0,
                total: 30
            })
        })
    );
    // The configured embedder is the new model; search uses the old one's vectors.
    assert_eq!(eng.embedder().unwrap().1, b);
    assert_eq!(eng.vectors().unwrap().model_id(), a);
    assert_eq!(eng.vectors().unwrap().file().dim(), 384);
    let bv = eng.building_vectors().unwrap();
    assert_eq!(
        (bv.model_id(), bv.file().dim(), bv.file().len()),
        (b, 768, 0)
    );
    drop(bv);
    let q = Fake::a().vector(&doc_text("a", 3));
    let hits = eng.vector_search_vec(&q, 5).unwrap();
    assert_eq!(hits.len(), 5);
    assert_eq!(
        hits,
        eng.vectors().unwrap().file().search(&q, 5, None).unwrap()
    );
    // The real (uninstalled) active model is tried for a text query, and fails as a load error.
    let err = eng.vector_search("hello", 5).unwrap_err();
    assert!(err.to_string().contains("downloads are off"), "{err}");
}

#[test]
fn unloadable_active_model_reports_an_error() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    drop(changed_store(dir.path(), models.path(), 10));
    {
        let conn = Connection::open(dir.path().join("memory.db")).unwrap();
        conn.execute(
            "UPDATE model SET name = 'retired-model' WHERE name = 'bge-small'",
            [],
        )
        .unwrap();
    }
    let eng = Engine::open(dir.path(), config(models.path(), "bge-base")).unwrap();
    let err = eng.vector_search("hello", 5).unwrap_err();
    match &err {
        Error::Model { model, detail } => {
            assert!(model.contains("retired-model"), "{model}");
            assert!(detail.contains("re-embedding in progress"), "{detail}");
        }
        other => panic!("expected Error::Model, got {other}"),
    }
    // The vectors are still there, and searchable with an encoded query.
    let q = Fake::a().vector(&doc_text("a", 3));
    assert_eq!(eng.vector_search_vec(&q, 3).unwrap().len(), 3);
}

// ---- step 3: budgeted build, swap, GC ----

#[test]
fn search_works_throughout_a_model_change() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut eng = changed_store_with(dir.path(), models.path(), 200, &|c| {
        c.vectors.reembed_budget = 50;
    });
    let (a, b) = (Fake::a(), Fake::b());
    let b_id = model_id(eng.store().conn(), "bge-base");
    let mut rounds = 0;
    let mut i = 0;
    while building(&eng).is_some() {
        eng.ingest("ns", &docs("n", i..i + 3)).unwrap();
        i += 3;
        eng.run_jobs_with_models(&a, &b).unwrap();
        if building(&eng).is_none() {
            break;
        }
        // The old model answers, including for the documents ingested during the build.
        assert_search(&eng, &a, &doc_text("a", 17), 10);
        assert_search(&eng, &a, &doc_text("n", i - 1), 10);
        rounds += 1;
        assert!(rounds < 20, "the build does not converge");
    }
    assert!(rounds >= 3, "the build took {rounds} rounds");
    assert_eq!(eng.embedder_status().unwrap().unwrap().active, b_id);
    assert_search(&eng, &b, &doc_text("a", 17), 10);
    assert_search(&eng, &b, &doc_text("n", i - 1), 10);
    // New documents now go to the new model, the only one left.
    eng.ingest("ns", &docs("m", 0..2)).unwrap();
    eng.run_jobs_with(&b).unwrap();
    assert!(eng.building_vectors().is_none());
    assert_search(&eng, &b, &doc_text("m", 1), 10);
}

#[test]
fn swap_waits_for_the_last_chunk() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let total = {
        let eng = changed_store(dir.path(), models.path(), 40);
        building(&eng).unwrap().total
    };
    let mut c = config(models.path(), "bge-base");
    c.vectors.reembed_budget = total - 1;
    let mut eng = Engine::open(dir.path(), c).unwrap();
    let (a, b) = (Fake::a(), Fake::b());
    eng.run_jobs_with_models(&a, &b).unwrap();
    let p = building(&eng).expect("one chunk short: no swap");
    assert_eq!((p.done, p.total), (total - 1, total));
    assert_eq!(b.encoded.get(), total - 1);
    eng.run_jobs_with_models(&a, &b).unwrap();
    assert!(
        building(&eng).is_none(),
        "swapped on the run that completed it"
    );
    assert_eq!(b.encoded.get(), total);
    assert_eq!(eng.vectors().unwrap().file().len(), total);
}

#[test]
fn old_model_is_removed_after_the_swap() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let tweak = |c: &mut Config| {
        c.vectors.sqlite_copy = true;
        c.vectors.hnsw_min = 10;
        c.vectors.reembed_budget = 0;
    };
    let mut eng = changed_store_with(dir.path(), models.path(), 30, &tweak);
    let conn = eng.store().conn();
    let (a, b) = (model_id(conn, "bge-small"), model_id(conn, "bge-base"));
    // Before: the old model has its vector file, index file, rows and marks.
    assert!(model_files(dir.path()).contains(&format!("hnsw-{a}.rri")));
    assert!(index_state_names(conn).contains(&format!("hnsw-{a}")));
    eng.run_jobs_with_models(&Fake::a(), &Fake::b()).unwrap();
    assert!(building(&eng).is_none());
    drop(eng); // saves the new model's index
    assert_eq!(
        model_files(dir.path()),
        vec![format!("hnsw-{b}.rri"), format!("vectors-{b}.rrv")]
    );
    let eng = Engine::open(dir.path(), config(models.path(), "bge-base")).unwrap();
    let conn = eng.store().conn();
    let models_in_copy: Vec<(i64, i64)> = conn
        .prepare("SELECT model, count(*) FROM vector GROUP BY model")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert_eq!(models_in_copy, vec![(b, 30)]);
    assert_eq!(
        index_state_names(conn),
        vec![format!("hnsw-{b}"), format!("vector:{b}")]
    );
    assert_eq!(
        state(&eng),
        Some(EmbedderState {
            active: b,
            building: None
        })
    );
}

#[test]
fn an_empty_store_swaps_at_once() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut eng = changed_store(dir.path(), models.path(), 0);
    assert!(building(&eng).is_some());
    let b = Fake::b();
    eng.run_jobs_with_models(&Fake::a(), &b).unwrap();
    assert!(building(&eng).is_none());
    assert_eq!(b.encoded.get(), 0);
    assert_eq!(eng.vectors().unwrap().file().dim(), 768);
}

#[test]
fn run_jobs_with_one_encoder_does_not_build() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut eng = changed_store(dir.path(), models.path(), 10);
    eng.ingest("ns", &docs("n", 0..2)).unwrap();
    eng.run_jobs_with(&Fake::a()).unwrap();
    assert_eq!(building(&eng).unwrap().done, 0);
    assert_search(&eng, &Fake::a(), &doc_text("n", 1), 5);
}

// ---- step 4: crashes and config changes ----

/// Encodes like [`Fake::b`] until its `stop_at`-th call, where it writes `marker` and parks
/// forever (the parent kills the process there).
struct Parking {
    inner: Fake,
    calls: Cell<usize>,
    stop_at: usize,
    marker: PathBuf,
}

impl Encoder for Parking {
    fn dim(&self) -> usize {
        self.inner.dim
    }
    fn encode(&self, texts: &[&str]) -> rr_core::Result<Vec<Vec<f32>>> {
        self.calls.set(self.calls.get() + 1);
        if self.calls.get() == self.stop_at {
            std::fs::write(&self.marker, b"x").unwrap();
            loop {
                std::thread::park();
            }
        }
        self.inner.encode(texts)
    }
}

fn kill_config(models: &Path) -> Config {
    let mut c = config(models, "bge-base");
    c.vectors.reembed_budget = 0;
    c
}

#[test]
fn reembed_kill_child() {
    // Run only as the child of `kill_mid_build_resumes_from_the_mark`.
    let (Ok(dir), Ok(models), Ok(marker)) = (
        std::env::var("RR_REEMBED_DIR"),
        std::env::var("RR_REEMBED_MODELS"),
        std::env::var("RR_REEMBED_MARKER"),
    ) else {
        return;
    };
    let mut eng = Engine::open(&dir, kill_config(Path::new(&models))).unwrap();
    let parking = Parking {
        inner: Fake::b(),
        calls: Cell::new(0),
        stop_at: 3,
        marker: marker.into(),
    };
    eng.run_jobs_with_models(&Fake::a(), &parking).unwrap();
    unreachable!("the build parks in its third batch");
}

#[test]
fn kill_mid_build_resumes_from_the_mark() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let marker = dir.path().join("paused");
    let total = {
        let eng = changed_store(dir.path(), models.path(), 300);
        building(&eng).unwrap().total
    };
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "reembed_kill_child", "--nocapture"])
        .env("RR_REEMBED_DIR", dir.path())
        .env("RR_REEMBED_MODELS", models.path())
        .env("RR_REEMBED_MARKER", &marker)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    // The child has committed two batches and parked in the third; wait for that, not a time.
    while !marker.exists() {
        assert!(
            child.try_wait().unwrap().is_none(),
            "the child exited before pausing"
        );
        std::thread::yield_now();
    }
    child.kill().unwrap();
    child.wait().unwrap();

    let mut eng = Engine::open(dir.path(), kill_config(models.path())).unwrap();
    let p = building(&eng).expect("still building after the kill");
    assert_eq!(p.done, 2 * vectors::BATCH, "resumes from the saved mark");
    let mark = vectors::high_water(eng.store().conn(), p.model).unwrap();
    let b = Fake::b();
    eng.run_jobs_with_models(&Fake::a(), &b).unwrap();
    assert_eq!(
        b.encoded.get(),
        total - p.done,
        "only the chunks above the mark"
    );
    assert!(building(&eng).is_none());
    let v = eng.vectors().unwrap();
    assert_eq!(v.file().len(), total);
    assert!(v.file().iter().filter(|r| r.0 <= mark).count() == p.done);
    drop(v);
    assert_search(&eng, &b, &doc_text("a", 299), 10);
}

#[test]
fn kill_after_swap_commit_is_cleaned_on_open() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let tweak = |c: &mut Config| {
        c.vectors.sqlite_copy = true;
        c.vectors.hnsw_min = 10;
    };
    let mut eng = changed_store_with(dir.path(), models.path(), 30, &tweak);
    let conn = eng.store().conn();
    let (a, b) = (model_id(conn, "bge-small"), model_id(conn, "bge-base"));
    let old_files = model_files(dir.path());
    let saved: Vec<(String, Vec<u8>)> = old_files
        .iter()
        .filter(|n| n.contains(&format!("-{a}.")))
        .map(|n| (n.clone(), std::fs::read(dir.path().join(n)).unwrap()))
        .collect();
    assert_eq!(saved.len(), 2);
    let copy_rows: i64 = conn
        .query_row("SELECT count(*) FROM vector WHERE model = ?1", [a], |r| {
            r.get(0)
        })
        .unwrap();
    eng.run_jobs_with_models(&Fake::a(), &Fake::b()).unwrap();
    assert!(building(&eng).is_none());
    drop(eng);
    // Put back what the swap's cleanup removed: the state after a crash right after the commit.
    for (n, bytes) in &saved {
        std::fs::write(dir.path().join(n), bytes).unwrap();
    }
    {
        let conn = Connection::open(dir.path().join("memory.db")).unwrap();
        conn.execute(
            "INSERT INTO index_state(name, high_water, updated_at) VALUES (?1, 30, 0), (?2, 30, 0)",
            [format!("vector:{a}"), format!("hnsw-{a}")],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO vector(model, chunk, chunker, v) SELECT ?1, chunk, chunker, v FROM vector",
            [a],
        )
        .unwrap();
        let n: i64 = conn
            .query_row("SELECT count(*) FROM vector WHERE model = ?1", [a], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(n, copy_rows);
    }
    let mut c = config(models.path(), "bge-base");
    tweak(&mut c);
    let eng = Engine::open(dir.path(), c).unwrap();
    assert_eq!(
        model_files(dir.path()),
        vec![format!("hnsw-{b}.rri"), format!("vectors-{b}.rrv")]
    );
    let conn = eng.store().conn();
    assert_eq!(
        index_state_names(conn),
        vec![format!("hnsw-{b}"), format!("vector:{b}")]
    );
    let left: i64 = conn
        .query_row("SELECT count(*) FROM vector WHERE model <> ?1", [b], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(left, 0);
}

/// A store mid-build: bge-small active, bge-base built for 50 of 120 chunks.
fn half_built(dir: &Path, models: &Path) -> (i64, i64) {
    let mut eng = changed_store_with(dir, models, 120, &|c| c.vectors.reembed_budget = 50);
    eng.run_jobs_with_models(&Fake::a(), &Fake::b()).unwrap();
    let p = building(&eng).unwrap();
    assert_eq!(p.done, 50);
    let conn = eng.store().conn();
    (model_id(conn, "bge-small"), p.model)
}

#[test]
fn switching_back_abandons_the_build() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let (a, _) = half_built(dir.path(), models.path());
    let mut eng = Engine::open(dir.path(), config(models.path(), "bge-small")).unwrap();
    assert_eq!(
        state(&eng),
        Some(EmbedderState {
            active: a,
            building: None
        })
    );
    assert!(eng.building_vectors().is_none());
    assert_eq!(model_files(dir.path()), vec![format!("vectors-{a}.rrv")]);
    assert_eq!(
        index_state_names(eng.store().conn()),
        vec![format!("vector:{a}")]
    );
    eng.ingest("ns", &docs("n", 0..2)).unwrap();
    eng.run_jobs_with(&Fake::a()).unwrap();
    assert_search(&eng, &Fake::a(), &doc_text("n", 1), 10);
}

#[test]
fn switching_to_a_third_model_replaces_the_build() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let (a, b) = half_built(dir.path(), models.path());
    let mut eng = Engine::open(dir.path(), config(models.path(), "minilm")).unwrap();
    let c = model_id(eng.store().conn(), "minilm");
    assert_eq!(
        state(&eng),
        Some(EmbedderState {
            active: a,
            building: Some(c)
        })
    );
    assert!(
        !model_files(dir.path())
            .iter()
            .any(|n| n.contains(&format!("-{b}.")))
    );
    assert!(
        !index_state_names(eng.store().conn())
            .iter()
            .any(|n| n.ends_with(&format!("{b}")))
    );
    let p = building(&eng).unwrap();
    assert_eq!((p.model, p.done), (c, 0), "the third model starts from 0");
    let third = Fake::new(384, "c");
    eng.run_jobs_with_models(&Fake::a(), &third).unwrap();
    assert!(building(&eng).is_none());
    assert_eq!(eng.vectors().unwrap().model_id(), c);
    assert_search(&eng, &third, &doc_text("a", 7), 10);
    assert_eq!(model_files(dir.path()), vec![format!("vectors-{c}.rrv")]);
}

// ---- step 5: deletion and unindex during a build ----

fn rowids_of(eng: &Engine, identity: &str) -> Vec<i64> {
    eng.store()
        .conn()
        .prepare(
            "SELECT c.rowid FROM chunk c JOIN source s ON s.id = c.source_id
             WHERE s.identity = ?1",
        )
        .unwrap()
        .query_map([identity], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

/// 16-byte windows of the f16 encoding of `v`, as a vector file stores it.
fn f16_windows(v: &[f32]) -> Vec<Vec<u8>> {
    let bytes: Vec<u8> = v
        .iter()
        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
        .collect();
    [0, 128, 512]
        .iter()
        .map(|&at| bytes[at..at + 16].to_vec())
        .collect()
}

fn windows_in(path: &Path, wins: &[Vec<u8>]) -> usize {
    let bytes = std::fs::read(path).unwrap();
    wins.iter()
        .filter(|w| bytes.windows(16).any(|b| b == &w[..]))
        .count()
}

/// A conversation of `turns` short turns.
fn convo(id: &str, turns: usize) -> Document {
    let parts: Vec<String> = (0..turns)
        .map(|i| format!("Turn {i} of {id}, about subject {}.", i * 11))
        .collect();
    Document {
        id: id.into(),
        text: parts.join(
            "

",
        ),
        speakers: (0..turns)
            .map(|i| if i % 2 == 0 { "user" } else { "assistant" }.into())
            .collect(),
        parts,
        ..Document::default()
    }
}

fn chunk_texts(eng: &Engine, rowids: &[i64]) -> Vec<String> {
    let conn = eng.store().conn();
    rowids
        .iter()
        .map(|&r| {
            let (src, start, end): (i64, i64, i64) = conn
                .query_row(
                    "SELECT source_id, start, \"end\" FROM chunk WHERE rowid = ?1",
                    [r],
                    |x| Ok((x.get(0)?, x.get(1)?, x.get(2)?)),
                )
                .unwrap();
            rr_core::store::text::read_range(
                conn,
                src,
                start as usize,
                end as usize,
                &rr_core::codec::Dictionary::None,
            )
            .unwrap()
        })
        .collect()
}

#[test]
fn delete_and_unindex_reach_both_models() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut c = config(models.path(), "bge-small");
    c.chunking.max_chars = 120;
    let mut eng = Engine::open(dir.path(), c.clone()).unwrap();
    // "gone" is deleted; "edited" grows, which re-cuts its last chunk (the replaced chunk goes by
    // the `unindex` job).
    eng.ingest("ns", &[convo("gone", 4), convo("edited", 2)])
        .unwrap();
    eng.ingest("ns", &docs("a", 0..200)).unwrap();
    eng.run_jobs_with(&Fake::a()).unwrap();
    drop(eng);
    c.models.embedder = Some("bge-base".into());
    c.vectors.reembed_budget = 50;
    let mut eng = Engine::open(dir.path(), c).unwrap();
    let (a, b) = (Fake::a(), Fake::b());
    eng.run_jobs_with_models(&a, &b).unwrap();
    assert_eq!(building(&eng).unwrap().done, 50);
    let conn = eng.store().conn();
    let (a_id, b_id) = (model_id(conn, "bge-small"), model_id(conn, "bge-base"));

    let deleted = rowids_of(&eng, "gone");
    let before = rowids_of(&eng, "edited");
    let deleted_texts = chunk_texts(&eng, &deleted);
    for r in deleted.iter().chain(&before) {
        assert!(eng.vectors().unwrap().file().contains(*r));
        assert!(eng.building_vectors().unwrap().file().contains(*r));
    }
    let wins_a: Vec<Vec<u8>> = deleted_texts
        .iter()
        .flat_map(|t| f16_windows(&a.vector(t)))
        .collect();
    let wins_b: Vec<Vec<u8>> = deleted_texts
        .iter()
        .flat_map(|t| f16_windows(&b.vector(t)))
        .collect();
    let (file_a, file_b) = (
        dir.path().join(format!("vectors-{a_id}.rrv")),
        dir.path().join(format!("vectors-{b_id}.rrv")),
    );
    assert_eq!(windows_in(&file_a, &wins_a), wins_a.len());
    assert_eq!(windows_in(&file_b, &wins_b), wins_b.len());

    assert!(eng.delete("ns", "gone").unwrap());
    eng.ingest("ns", &[convo("edited", 6)]).unwrap();
    let after = rowids_of(&eng, "edited");
    let replaced: Vec<i64> = before
        .iter()
        .copied()
        .filter(|r| !after.contains(r))
        .collect();
    assert!(!replaced.is_empty(), "the edit replaces chunks");
    let removed: Vec<i64> = deleted.iter().chain(&replaced).copied().collect();
    eng.run_jobs_with_models(&a, &b).unwrap();
    assert!(building(&eng).is_some(), "still building");

    // Deletion rewrote both vector files without the deleted vectors.
    assert_eq!(windows_in(&file_a, &wins_a), 0);
    assert_eq!(windows_in(&file_b, &wins_b), 0);
    // Neither model holds or returns the removed chunks.
    for r in &removed {
        assert!(!eng.vectors().unwrap().file().contains(*r), "{r}");
        assert!(!eng.building_vectors().unwrap().file().contains(*r), "{r}");
    }
    for t in &deleted_texts {
        let hits = eng.vector_search_vec(&a.vector(t), 200).unwrap();
        assert!(hits.iter().all(|h| !removed.contains(&h.rowid)));
        let hits = eng
            .building_vectors()
            .unwrap()
            .search(&b.vector(t), 200, None)
            .unwrap();
        assert!(hits.iter().all(|h| !removed.contains(&h.rowid)));
    }
    // The build completes without them.
    while building(&eng).is_some() {
        eng.run_jobs_with_models(&a, &b).unwrap();
    }
    let v = eng.vectors().unwrap();
    assert_eq!(v.model_id(), b_id);
    for r in &removed {
        assert!(!v.file().contains(*r));
    }
}

#[test]
fn reembed_budget_zero_builds_in_one_run() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut eng = changed_store_with(dir.path(), models.path(), 500, &|c| {
        c.vectors.reembed_budget = 0;
    });
    let b = Fake::b();
    eng.run_jobs_with_models(&Fake::a(), &b).unwrap();
    assert_eq!(b.encoded.get(), 500);
    assert!(building(&eng).is_none());
}

// ---- numbers: real models ----

fn p95(ms: Vec<f64>) -> f64 {
    p95_at(&ms, 95)
}

fn p95_at(xs: &[f64], pct: usize) -> f64 {
    let mut xs = xs.to_vec();
    xs.sort_by(f64::total_cmp);
    xs[(xs.len() * pct / 100).min(xs.len() - 1)]
}

/// p95 of `vector_search_vec` over `queries`, in ms.
fn search_p95(eng: &Engine, queries: &[Vec<f32>]) -> f64 {
    let ms = queries
        .iter()
        .map(|q| {
            let t = std::time::Instant::now();
            assert!(!eng.vector_search_vec(q, 10).unwrap().is_empty());
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    p95(ms)
}

/// bge-small → bge-base on a real corpus: re-embed rate, search p95 during and after the build,
/// and the swap. `RR_MODELS_SRC=bench/.cache/models RR_CORPUS=bench/data/corpora/corpus-10k
/// cargo test --release -p rr-core --test reembed real_ -- --ignored --nocapture`
#[test]
#[ignore = "embeds a corpus twice with real models: needs RR_MODELS_SRC and RR_CORPUS, takes minutes"]
fn real_reembed_on_a_corpus() {
    let (Ok(src), Ok(corpus)) = (std::env::var("RR_MODELS_SRC"), std::env::var("RR_CORPUS")) else {
        eprintln!("RR_MODELS_SRC and RR_CORPUS are not set; skipping");
        return;
    };
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let cfg = |name: &str| {
        let mut c = Config::default();
        c.models.reranker = None; // default `cargo test` loads no real model (#25)
        c.models.dir = Some(models.path().to_string_lossy().into_owned());
        c.models.download = false;
        c.models.embedder = Some(name.into());
        c
    };
    for name in ["bge-small", "bge-base"] {
        let spec = rr_core::models::embedder_spec(name).unwrap();
        rr_core::models::install_from(spec, Path::new(&src), models.path()).unwrap();
    }
    let mut eng = Engine::open(dir.path(), cfg("bge-small")).unwrap();
    let text = std::fs::read_to_string(Path::new(&corpus).join("sources.jsonl")).unwrap();
    for line in text.lines() {
        let d: serde_json::Value = serde_json::from_str(line).unwrap();
        let str_of = |k: &str| d[k].as_str().unwrap_or_default().to_owned();
        let mut doc = Document {
            id: str_of("id"),
            time: str_of("time"),
            ..Document::default()
        };
        if let Some(turns) = d["turns"].as_array() {
            for t in turns {
                doc.parts
                    .push(t["content"].as_str().unwrap_or_default().to_owned());
                doc.speakers
                    .push(t["role"].as_str().unwrap_or_default().to_owned());
            }
            doc.text = doc.parts.join(
                "

",
            );
        } else {
            doc.text = str_of("text");
        }
        eng.ingest(&str_of("namespace"), &[doc]).unwrap();
    }
    let t = std::time::Instant::now();
    eng.run_jobs().unwrap();
    let chunks = eng.vectors().unwrap().file().len();
    eprintln!(
        "bge-small: {chunks} chunks in {:.1} s",
        t.elapsed().as_secs_f64()
    );
    let qtext = std::fs::read_to_string(Path::new(&corpus).join("queries.jsonl")).unwrap();
    let qs: Vec<String> = qtext
        .lines()
        .take(200)
        .map(|l| {
            let d: serde_json::Value = serde_json::from_str(l).unwrap();
            d["text"].as_str().unwrap().to_owned()
        })
        .collect();
    let small: Vec<Vec<f32>> = {
        let (e, _) = eng.embedder().unwrap();
        qs.iter().map(|q| e.query(q).unwrap()).collect()
    };
    let before = search_p95(&eng, &small);
    drop(eng);

    let mut eng = Engine::open(dir.path(), cfg("bge-base")).unwrap();
    let budget = eng.config().vectors.reembed_budget_ms;
    let mut pauses = Vec::new();
    let (mut during, mut rates) = (Vec::new(), Vec::new());
    let mut last = (0.0, 0);
    while let Some(p) = building(&eng) {
        let t = std::time::Instant::now();
        eng.run_jobs().unwrap();
        let secs = t.elapsed().as_secs_f64();
        pauses.push(secs);
        match building(&eng) {
            Some(q) => {
                rates.push((q.done - p.done) as f64 / secs);
                during.push(search_p95(&eng, &small));
            }
            None => last = (secs, p.total - p.done),
        }
    }
    let rate = rates.iter().sum::<f64>() / rates.len() as f64;
    let base: Vec<Vec<f32>> = {
        let (e, _) = eng.embedder().unwrap();
        qs.iter().map(|q| e.query(q).unwrap()).collect()
    };
    let after = search_p95(&eng, &base);
    eprintln!(
        "re-embed bge-small -> bge-base: {chunks} chunks, budget {budget} ms, {} runs, {rate:.0} chunks/s",
        rates.len() + 1
    );
    let worst = pauses.iter().copied().fold(0.0, f64::max);
    eprintln!(
        "run_jobs pause: p50 {:.2} s, p95 {:.2} s, max {worst:.2} s",
        p95_at(&pauses, 50),
        p95_at(&pauses, 95)
    );
    eprintln!(
        "vector search p95 (k=10): before {before:.2} ms, during {:.2} ms (worst run), after {after:.2} ms",
        during.iter().copied().fold(0.0, f64::max)
    );
    eprintln!(
        "last run (embeds the rest, then swaps): {:.1} s for {} chunks",
        last.0, last.1
    );
    let conn = eng.store().conn();
    let t = std::time::Instant::now();
    vectors::gc(conn, dir.path(), &[model_id(conn, "bge-base")]).unwrap();
    eprintln!(
        "gc alone (nothing left to remove): {:.2} ms",
        t.elapsed().as_secs_f64() * 1e3
    );
}

/// The swap and garbage collection alone at about corpus-10k's size: the last run embeds one
/// chunk with a fake encoder, then swaps. `cargo test --release -p rr-core --test reembed
/// swap_time -- --ignored --nocapture`
#[test]
#[ignore = "timing; run with --release"]
fn swap_time_at_12k_chunks() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let n = 12_000;
    drop(changed_store_with(dir.path(), models.path(), n, &|c| {
        c.vectors.sqlite_copy = false;
    }));
    let mut c = config(models.path(), "bge-base");
    c.vectors.reembed_budget = n - 1;
    let mut eng = Engine::open(dir.path(), c).unwrap();
    let (a, b) = (Fake::a(), Fake::b());
    eng.run_jobs_with_models(&a, &b).unwrap();
    assert_eq!(building(&eng).unwrap().done, n - 1);
    let t = std::time::Instant::now();
    eng.run_jobs_with_models(&a, &b).unwrap();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    assert!(building(&eng).is_none());
    eprintln!("swap + gc at {n} chunks (384 -> 768, one chunk embedded first): {ms:.1} ms");
}

/// Encodes like [`Fake::b`], sleeping `per_chunk` for every text, and records the number of
/// chunks in each batch.
struct Slow {
    inner: Fake,
    per_chunk: std::time::Duration,
    batches: std::cell::RefCell<Vec<usize>>,
}

impl Encoder for Slow {
    fn dim(&self) -> usize {
        self.inner.dim
    }
    fn encode(&self, texts: &[&str]) -> rr_core::Result<Vec<Vec<f32>>> {
        std::thread::sleep(self.per_chunk * texts.len() as u32);
        self.batches.borrow_mut().push(texts.len());
        self.inner.encode(texts)
    }
}

/// Builds `n` chunks with an encoder taking `per_chunk` each under a 200 ms budget. Every call
/// that does not finish the build lasts at least the budget, and is bounded in chunks rather than
/// time, so a stalled runner cannot fail it: a sleep never returns early, so the measured time per
/// chunk is at least `per_chunk`, and each batch is sized to the time left. Returns the number of
/// calls.
fn bounded_build(n: usize, per_chunk: std::time::Duration) -> usize {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let total = {
        let eng = changed_store(dir.path(), models.path(), n);
        building(&eng).unwrap().total
    };
    let budget = std::time::Duration::from_millis(200);
    let mut c = config(models.path(), "bge-base");
    c.vectors.reembed_budget_ms = budget.as_millis() as u64;
    let mut eng = Engine::open(dir.path(), c).unwrap();
    let slow = Slow {
        inner: Fake::b(),
        per_chunk,
        batches: Default::default(),
    };
    let a = Fake::a();
    // The chunks that fit the budget at the model's speed.
    let fit = (budget.as_nanos() / per_chunk.as_nanos()) as usize;
    let max_batch = fit.clamp(1, vectors::BATCH);
    let mut calls = 0;
    let mut prev = 0;
    while building(&eng).is_some() {
        let t = std::time::Instant::now();
        eng.run_jobs_with_models(&a, &slow).unwrap();
        let took = t.elapsed();
        calls += 1;
        let done = building(&eng).map_or(total, |q| q.done);
        assert!(done > prev, "call {calls} made no progress");
        prev = done;
        assert!(
            done == total || took >= budget,
            "call {calls} stopped early: {took:?}"
        );
        let batches = slow.batches.take();
        // The first batch of all is a probe, sized before the model's speed is known.
        let probe = if calls == 1 { vectors::PROBE } else { 0 };
        for (i, &size) in batches.iter().enumerate() {
            let max = if i == 0 {
                max_batch.max(probe)
            } else {
                max_batch
            };
            assert!(
                size <= max,
                "call {calls}: batch {i} of {size} chunks, max {max}"
            );
        }
        // A batch starts only before the deadline and fits the time left (at least one chunk),
        // so a call overruns by at most one chunk.
        let encoded: usize = batches.iter().sum();
        assert!(
            encoded <= (fit + 1).max(probe),
            "call {calls} overran: {encoded} chunks in batches {batches:?}"
        );
        // The mark and the file agree after every call.
        if done < total {
            assert_eq!(eng.building_vectors().unwrap().file().len(), done);
        }
        assert!(calls < 200);
    }
    assert_eq!(eng.vectors().unwrap().file().len(), total);
    assert_eq!(slow.inner.encoded.get(), total);
    calls
}

#[test]
fn the_build_step_is_bounded_by_time() {
    // A fast model: about 2.5 batches per budget; unbounded, one call would take 6 s.
    let calls = bounded_build(3000, std::time::Duration::from_millis(2));
    assert!(calls >= 3, "the build took {calls} calls");
}

#[test]
fn a_slow_model_is_bounded_by_time_too() {
    // A model so slow that one full batch (64 × 25 ms = 1.6 s) is 8 budgets: batches shrink to
    // fit, so a call still overruns by about one chunk, not one batch.
    let calls = bounded_build(150, std::time::Duration::from_millis(25));
    assert!(calls >= 5, "the build took {calls} calls");
}
