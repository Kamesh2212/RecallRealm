//! Canonical store: pragmas, migrations, backups, doctor.

use rr_core::Error;
use rr_core::store::{SCHEMA_VERSION, Store};
use rusqlite::{Connection, params};

fn pragma(store: &Store, name: &str) -> String {
    store
        .conn()
        .query_row(&format!("PRAGMA {name}"), [], |r| {
            r.get::<_, rusqlite::types::Value>(0)
        })
        .map(|v| match v {
            rusqlite::types::Value::Integer(i) => i.to_string(),
            rusqlite::types::Value::Text(t) => t,
            other => format!("{other:?}"),
        })
        .unwrap()
}

fn add_source(conn: &Connection, length: i64) -> i64 {
    conn.execute(
        "INSERT INTO source(namespace, identity, kind, sha256, length, recorded_at)
         VALUES ('personal', ?1, 'conversation', x'00', ?2, 0)",
        params![format!("s{length}"), length],
    )
    .unwrap();
    conn.last_insert_rowid()
}

#[test]
fn new_store_is_migrated_without_backup() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("memory.db")).unwrap();
    assert_eq!(store.schema_version().unwrap(), SCHEMA_VERSION);
    assert!(
        store.backup_path().is_none(),
        "nothing to back up in a new store"
    );
    assert_eq!(pragma(&store, "journal_mode"), "wal");
    assert_eq!(pragma(&store, "foreign_keys"), "1");
    assert_eq!(pragma(&store, "secure_delete"), "1");
    let report = store.doctor().unwrap();
    assert!(report.is_ok(), "{report:?}");
}

#[test]
fn upgrade_from_previous_version_backs_up_first() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("memory.db");
    {
        let old = Store::open_at_version(&db, SCHEMA_VERSION - 1).unwrap();
        assert_eq!(old.schema_version().unwrap(), SCHEMA_VERSION - 1);
        add_source(old.conn(), 0);
    }
    let store = Store::open(&db).unwrap();
    assert_eq!(store.schema_version().unwrap(), SCHEMA_VERSION);
    let backup = store
        .backup_path()
        .expect("a store with data is backed up before migrating");
    let name = backup.file_name().unwrap().to_string_lossy().into_owned();
    assert!(
        name.starts_with(&format!("memory.db.v{}-", SCHEMA_VERSION - 1)),
        "{name}"
    );

    // The backup is the old store, data included.
    let copy = Connection::open(backup).unwrap();
    let v: u32 = copy
        .query_row("PRAGMA user_version", [], |r| r.get(0))
        .unwrap();
    let n: i64 = copy
        .query_row("SELECT count(*) FROM source", [], |r| r.get(0))
        .unwrap();
    assert_eq!((v, n), (SCHEMA_VERSION - 1, 1));

    // The upgraded store kept the data and gained the new table.
    let n: i64 = store
        .conn()
        .query_row("SELECT count(*) FROM source", [], |r| r.get(0))
        .unwrap();
    assert_eq!(n, 1);
    store
        .conn()
        .execute(
            "INSERT INTO index_state(name, updated_at) VALUES ('fts', 0)",
            [],
        )
        .unwrap();

    // Opening an up-to-date store again does nothing.
    drop(store);
    assert!(Store::open(&db).unwrap().backup_path().is_none());
}

#[test]
fn newer_schema_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("memory.db");
    Connection::open(&db)
        .unwrap()
        .pragma_update(None, "user_version", 99)
        .unwrap();
    match Store::open(&db) {
        Err(Error::NewerSchema {
            found: 99,
            supported,
        }) => assert_eq!(supported, SCHEMA_VERSION),
        other => panic!("expected NewerSchema, got {other:?}"),
    }
}

#[test]
fn doctor_reports_seeded_inconsistencies() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("memory.db")).unwrap();
    let c = store.conn();
    let s = add_source(c, 10);
    // blocks 0..4 and 5..10 leave a gap at byte 4
    for (seq, a, b) in [(0, 0, 4), (1, 5, 10)] {
        c.execute(
            "INSERT INTO source_block VALUES (?1, ?2, ?3, ?4, x'00', x'00')",
            params![s, seq, a, b],
        )
        .unwrap();
    }
    c.execute(
        "INSERT INTO span(id, source_id, start, \"end\", seq) VALUES (x'01', ?1, 2, 12, 0)",
        params![s],
    )
    .unwrap();
    c.execute(
        "INSERT INTO index_state(name, high_water, updated_at) VALUES ('fts', 5, 0)",
        [],
    )
    .unwrap();
    c.execute_batch("PRAGMA foreign_keys = OFF;").unwrap();
    c.execute(
        "INSERT INTO span(id, source_id, start, \"end\", seq) VALUES (x'02', 999, 0, 1, 0)",
        [],
    )
    .unwrap();

    let report = store.doctor().unwrap();
    let checks: Vec<_> = report.findings.iter().map(|f| f.check).collect();
    for want in ["foreign_keys", "blocks", "spans", "index_high_water"] {
        assert!(checks.contains(&want), "missing {want}: {report:#?}");
    }
    assert!(!report.is_ok());
}

#[test]
fn doctor_notes_an_index_that_is_behind() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("memory.db")).unwrap();
    let c = store.conn();
    add_source(c, 0);
    c.execute(
        "INSERT INTO index_state(name, high_water, updated_at) VALUES ('fts', 0, 0)",
        [],
    )
    .unwrap();
    let s2 = add_source(c, 5);
    c.execute(
        "INSERT INTO source_block VALUES (?1, 0, 0, 5, x'00', x'00')",
        params![s2],
    )
    .unwrap();
    c.execute(
        "INSERT INTO span(id, source_id, start, \"end\", seq) VALUES (x'03', ?1, 0, 5, 0)",
        params![s2],
    )
    .unwrap();
    let span = c.last_insert_rowid();
    c.execute(
        "INSERT INTO chunk(id, source_id, span_first, span_last, token_count, chunker)
         VALUES (x'04', ?1, ?2, ?2, 2, 'test')",
        params![s2, span],
    )
    .unwrap();
    let report = store.doctor().unwrap();
    assert!(report.is_ok(), "{report:#?}");
    assert_eq!(
        report.notes,
        ["index fts is 1 chunks behind; it will catch up"]
    );
}

/// Deleting a span checks the chunks that reference it: both foreign keys must be indexed, or the
/// check scans all of `chunk` once per deleted span (#29 part F).
#[test]
fn span_foreign_keys_are_indexed() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("memory.db")).unwrap();
    for col in ["span_first", "span_last"] {
        let plan: Vec<String> = store
            .conn()
            .prepare(&format!(
                "EXPLAIN QUERY PLAN SELECT 1 FROM chunk WHERE {col} = ?1"
            ))
            .unwrap()
            .query_map([1], |r| r.get::<_, String>(3))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert!(
            plan.iter().all(|p| !p.contains("SCAN chunk"))
                && plan.iter().any(|p| p.contains("INDEX")),
            "{col}: {plan:?}"
        );
    }
    let plan: Vec<String> = store
        .conn()
        .prepare("EXPLAIN QUERY PLAN DELETE FROM span WHERE source_id = ?1")
        .unwrap()
        .query_map([1], |r| r.get::<_, String>(3))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert!(plan.iter().all(|p| !p.contains("SCAN chunk")), "{plan:?}");
}
