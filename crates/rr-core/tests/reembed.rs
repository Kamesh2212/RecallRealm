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
    #[allow(dead_code)] // used from step 3 on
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
    c.models.dir = Some(models.to_string_lossy().into_owned());
    c.models.download = false;
    c.models.embedder = Some(embedder.into());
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

#[allow(dead_code)] // used from step 3 on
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
    }
    // Leftovers of a model id the state does not name, and a file set aside as corrupt.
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
    assert!(path_of(dir.path(), "vectors-77.rrv.corrupt-1").exists());
    assert_eq!(
        index_state_names(eng.store().conn()),
        vec![format!("vector:{a}")]
    );
}

// ---- step 2: two models ----

/// A store with `n` documents embedded by bge-small (fake A), reopened with bge-base configured.
fn changed_store(dir: &Path, models: &Path, n: usize) -> Engine {
    let mut eng = Engine::open(dir, config(models, "bge-small")).unwrap();
    eng.ingest("ns", &docs("a", 0..n)).unwrap();
    eng.run_jobs_with(&Fake::a()).unwrap();
    drop(eng);
    Engine::open(dir, config(models, "bge-base")).unwrap()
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
