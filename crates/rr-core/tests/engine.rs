//! Engine API: open/ingest/search/delete/close, the store lock, configuration.

use rr_core::config::Aggregation;
use rr_core::{Config, Document, Engine, Error, Profile};

#[test]
fn open_ingest_search_close() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = Config::default();
    c.models.reranker = None;
    let mut engine = Engine::open(dir.path(), c).unwrap();
    let doc = Document {
        id: "s1".into(),
        text: "I moved to Lisbon.".into(),
        ..Default::default()
    };
    assert_eq!(engine.ingest("personal", &[doc]).unwrap(), 1);
    assert!(
        engine
            .search("personal", "where do I live", 5, "")
            .unwrap()
            .is_empty()
    );
    assert!(engine.delete("personal", "s1").unwrap());
    assert!(!engine.delete("personal", "s1").unwrap());
    assert!(matches!(
        engine.search("Bad NS", "q", 5, ""),
        Err(Error::InvalidNamespace { .. })
    ));
    assert!(dir.path().join("memory.db").exists());
    engine.close();
}

#[test]
fn second_open_of_a_store_fails_until_the_first_closes() {
    let dir = tempfile::tempdir().unwrap();
    let first = Engine::open(dir.path(), Config::default()).unwrap();
    let err = Engine::open(dir.path(), Config::default()).unwrap_err();
    assert!(matches!(err, Error::StoreLocked { .. }), "{err:?}");
    let msg = err.to_string();
    assert!(
        msg.contains("in use by another RecallRealm engine"),
        "{msg}"
    );
    first.close();
    Engine::open(dir.path(), Config::default()).unwrap();
}

#[test]
fn config_overrides_are_partial_and_strict() {
    let c = Config::from_json(r#"{"retrieval": {"w_bm25": 0.5, "aggregation": "top2"}}"#).unwrap();
    assert_eq!(c.retrieval.w_bm25, 0.5);
    assert_eq!(c.retrieval.aggregation, Aggregation::Top2);
    assert_eq!(c.retrieval.pool, Config::default().retrieval.pool);
    assert_eq!(Config::from_json("{}").unwrap(), Config::default());
    assert_eq!(Config::from_json(&c.to_json()).unwrap(), c);
    let err = Config::from_json(r#"{"retrieval": {"w_bm52": 1}}"#).unwrap_err();
    assert!(err.to_string().contains("unknown field `w_bm52`"), "{err}");
}

#[test]
fn open_rejects_unknown_reranker() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = Config::default();
    c.models.reranker = Some("nope".into());
    let err = Engine::open(dir.path(), c).unwrap_err();
    assert!(matches!(err, Error::Model { .. }), "{err:?}");
    let msg = err.to_string();
    assert!(msg.contains("not in the catalogue"), "{msg}");
    assert!(msg.contains("ms-minilm"), "{msg}");
    // An embedder's name is not a reranker's.
    let mut c = Config::default();
    c.models.reranker = Some("bge-small".into());
    assert!(Engine::open(dir.path(), c).is_err());
    // A catalogued one opens without loading or fetching anything.
    let mut c = Config::default();
    c.models.reranker = Some("ms-minilm".into());
    c.models.download = false;
    Engine::open(dir.path(), c).unwrap();
}

#[test]
fn profile_parses_lowercase_and_defaults_to_quality() {
    assert_eq!(Config::default().retrieval.profile, Profile::Quality);
    let c = Config::from_json(r#"{"retrieval": {"profile": "fast"}}"#).unwrap();
    assert_eq!(c.retrieval.profile, Profile::Fast);
    assert!(Config::from_json(r#"{"retrieval": {"profile": "turbo"}}"#).is_err());
}
