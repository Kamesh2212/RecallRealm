//! HNSW index tests (issue #21).

use std::path::Path;

use rr_core::store::Store;
use rr_core::vectors::{Encoder, Hit, Hnsw, Route, VectorFile, VectorIndex, Vectors, rescore};
use rr_core::{Config, Document, Engine};

const DIM: usize = 384;
/// Candidates asked of the index per result wanted (tuned on the clustered synthetic set).
const OVERSAMPLE: usize = 16;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Roughly normal (sum of uniforms).
    fn gauss(&mut self) -> f32 {
        (0..4)
            .map(|_| (self.next_u64() % 20001) as f32 / 10000.0 - 1.0)
            .sum::<f32>()
    }
}

fn normalise(v: &mut [f32]) {
    let n = v.iter().map(|a| a * a).sum::<f32>().sqrt();
    v.iter_mut().for_each(|a| *a /= n);
}

/// `n` unit vectors in `clusters` clusters (rowids 1..=n), like embeddings of topical text.
fn clustered(n: usize, clusters: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = Rng::new(seed);
    let centres: Vec<Vec<f32>> = (0..clusters)
        .map(|_| (0..dim).map(|_| rng.gauss()).collect())
        .collect();
    (0..n)
        .map(|i| {
            let c = &centres[i % clusters];
            let mut v: Vec<f32> = c.iter().map(|x| x + 0.7 * rng.gauss()).collect();
            normalise(&mut v);
            v
        })
        .collect()
}

fn fill(path: &std::path::Path, vecs: &[Vec<f32>]) -> VectorFile {
    let mut file = VectorFile::open(path, 1, vecs[0].len()).unwrap();
    for (i, chunk) in vecs.chunks(4096).enumerate() {
        let items: Vec<(i64, u64, &[f32])> = chunk
            .iter()
            .enumerate()
            .map(|(j, v)| ((i * 4096 + j + 1) as i64, 0, v.as_slice()))
            .collect();
        let mark = items.last().map(|i| i.0);
        file.add(&items, mark).unwrap();
    }
    file
}

fn build(file: &VectorFile) -> Hnsw {
    let mut h = Hnsw::new(file.dim()).unwrap();
    let rows: Vec<(i64, u64, Vec<f32>)> = file
        .iter()
        .map(|(r, t, v)| (r, t, v.iter().map(|x| x.to_f32()).collect()))
        .collect();
    let items: Vec<(i64, u64, &[f32])> = rows
        .iter()
        .map(|(r, t, v)| (*r, *t, v.as_slice()))
        .collect();
    h.add(&items, Some(file.high_water())).unwrap();
    h
}

fn recall(exact: &[Hit], got: &[Hit]) -> f64 {
    let want: std::collections::HashSet<i64> = exact.iter().map(|h| h.rowid).collect();
    got.iter().filter(|h| want.contains(&h.rowid)).count() as f64 / want.len().max(1) as f64
}

/// The routed-path candidate step: HNSW candidates, rescored with the f16 file.
fn routed(h: &Hnsw, file: &VectorFile, q: &[f32], k: usize) -> Vec<Hit> {
    let c = h
        .candidates(q, OVERSAMPLE * k, |r| file.contains(r))
        .unwrap();
    rescore(file, q, &c, k)
}

#[test]
fn recall_at_100_matches_exact() {
    let dir = tempfile::tempdir().unwrap();
    let vecs = clustered(20_000, 200, DIM, 1);
    let file = fill(&dir.path().join("v.rrv"), &vecs);
    let h = build(&file);
    assert_eq!(VectorIndex::len(&h), 20_000);
    let queries = clustered(200, 200, DIM, 2);
    let mut total = 0.0;
    for q in &queries {
        let exact = file.search(q, 100, None).unwrap();
        total += recall(&exact, &routed(&h, &file, q, 100));
    }
    let avg = total / queries.len() as f64;
    assert!(avg >= 0.99, "recall@100 = {avg}");
}

#[test]
fn add_is_idempotent_and_remove_works() {
    let dir = tempfile::tempdir().unwrap();
    let vecs = clustered(500, 5, 32, 3);
    let file = fill(&dir.path().join("v.rrv"), &vecs);
    let mut h = build(&file);
    let again = build(&file);
    assert_eq!(h.len(), 500);
    // Replaying the same rows (and a changed vector for row 7) leaves one entry per rowid.
    let rows: Vec<(i64, u64, Vec<f32>)> = (1..=500)
        .map(|r| {
            (
                r,
                0,
                vecs[(if r == 7 { 8 } else { r - 1 }) as usize].clone(),
            )
        })
        .collect();
    let items: Vec<(i64, u64, &[f32])> = rows
        .iter()
        .map(|(r, t, v)| (*r, *t, v.as_slice()))
        .collect();
    h.add(&items, None).unwrap();
    assert_eq!(h.len(), 500);
    assert_eq!(again.len(), 500);
    let top = h.candidates(&vecs[8], 3, |_| true).unwrap();
    assert!(top.contains(&7) && top.contains(&9));
    assert_eq!(h.remove(&[7, 7, 9999]).unwrap(), 1);
    assert!(!h.contains(7) && h.len() == 499);
    assert!(!h.candidates(&vecs[6], 10, |_| true).unwrap().contains(&7));
}

#[test]
fn failure_paths() {
    let dir = tempfile::tempdir().unwrap();
    let vecs = clustered(50, 2, 32, 4);
    let file = fill(&dir.path().join("v.rrv"), &vecs);
    let empty = Hnsw::new(32).unwrap();
    assert!(empty.search(&vecs[0], 5, None).unwrap().is_empty());
    assert!(empty.candidates(&vecs[0], 5, |_| true).unwrap().is_empty());
    let h = build(&file);
    // k larger than the index returns everything.
    assert_eq!(h.candidates(&vecs[0], 500, |_| true).unwrap().len(), 50);
    // A filter that matches nothing.
    assert!(h.candidates(&vecs[0], 5, |_| false).unwrap().is_empty());
    // A query of the wrong dimension is an error, as in exact search.
    assert!(h.search(&vecs[0][..8], 5, None).is_err());
    assert!(h.candidates(&vecs[0][..8], 5, |_| true).is_err());
    assert!(file.search(&vecs[0][..8], 5, None).is_err());
    // rescore drops rowids the file does not hold.
    assert!(rescore(&file, &vecs[0], &[9999], 5).is_empty());
}

fn state_db() -> rusqlite::Connection {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE TABLE index_state (name TEXT PRIMARY KEY, high_water INTEGER NOT NULL DEFAULT 0,
                                   updated_at INTEGER NOT NULL);",
    )
    .unwrap();
    conn
}

#[test]
fn save_and_open_round_trip_with_the_lower_mark() {
    let dir = tempfile::tempdir().unwrap();
    let conn = state_db();
    let vecs = clustered(300, 3, 32, 5);
    let file = fill(&dir.path().join("v.rrv"), &vecs);
    let mut h = build(&file);
    assert_eq!(h.high_water(), 300);
    assert!(h.unsaved() > 0);
    h.save(&conn, dir.path(), 1).unwrap();
    assert_eq!(h.unsaved(), 0);
    assert!(!Hnsw::path(dir.path(), 1).with_extension("rri.tmp").exists());
    assert_eq!(Hnsw::stored_mark(&conn, 1).unwrap(), 300);

    let back = Hnsw::open(&conn, dir.path(), 1, 32).unwrap();
    assert_eq!((back.len(), back.high_water()), (300, 300));
    let q = &vecs[10];
    assert_eq!(
        back.candidates(q, 5, |_| true).unwrap(),
        h.candidates(q, 5, |_| true).unwrap()
    );

    // SQLite behind the file: the lower mark wins, and the rows stay (replaying them is harmless).
    Hnsw::store_mark(&conn, 1, 120).unwrap();
    let behind = Hnsw::open(&conn, dir.path(), 1, 32).unwrap();
    assert_eq!((behind.len(), behind.high_water()), (300, 120));
}

#[test]
fn damaged_or_foreign_index_files_are_dropped_on_open() {
    let dir = tempfile::tempdir().unwrap();
    let conn = state_db();
    let vecs = clustered(300, 3, 32, 6);
    let file = fill(&dir.path().join("v.rrv"), &vecs);
    let mut h = build(&file);
    let path = Hnsw::path(dir.path(), 1);
    h.save(&conn, dir.path(), 1).unwrap();
    let good = std::fs::read(&path).unwrap();

    let mut flipped = good.clone();
    let mid = flipped.len() / 2;
    flipped[mid] ^= 0xff;
    let mut bad_magic = good.clone();
    bad_magic[0] ^= 1;
    let cases: Vec<(&str, Vec<u8>, i64, usize)> = vec![
        ("flipped body byte", flipped, 1, 32),
        ("bad magic", bad_magic, 1, 32),
        ("truncated", good[..good.len() / 2].to_vec(), 1, 32),
        ("shorter than a header", good[..10].to_vec(), 1, 32),
        ("empty", Vec::new(), 1, 32),
        ("other model", good.clone(), 2, 32),
        ("other dimension", good.clone(), 1, 64),
    ];
    for (name, bytes, model, dim) in cases {
        let p = Hnsw::path(dir.path(), model);
        std::fs::write(&p, &bytes).unwrap();
        let h = Hnsw::open(&conn, dir.path(), model, dim).unwrap();
        assert_eq!((h.len(), h.high_water()), (0, 0), "{name}");
        assert!(!p.exists(), "{name}: the bad file is deleted");
    }
    // A missing file is simply an empty index.
    let none = Hnsw::open(&conn, dir.path(), 1, 32).unwrap();
    assert_eq!(none.len(), 0);
}

// ---- engine-level tests (a fake encoder stands in for the model) ----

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

/// A config with a small HNSW threshold and save cadence, and no model download.
fn config(models: &Path, hnsw_min: usize, save_every: usize) -> Config {
    let mut c = Config::default();
    c.models.dir = Some(models.to_string_lossy().into_owned());
    c.models.download = false;
    c.vectors.hnsw_min = hnsw_min;
    c.vectors.hnsw_save_every = save_every;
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

#[test]
fn kill_child() {
    // Run only as the child of `kill_during_indexing_catches_up`.
    let (Ok(dir), Ok(models), Ok(marker)) = (
        std::env::var("RR_KILL_DIR"),
        std::env::var("RR_KILL_MODELS"),
        std::env::var("RR_KILL_MARKER"),
    ) else {
        return;
    };
    let mut eng = Engine::open(&dir, config(Path::new(&models), 100, 500)).unwrap();
    eng.ingest("ns", &docs("b", 0..1300)).unwrap();
    let mut v = eng.vectors().unwrap();
    v.catch_up(eng.store().conn(), &Fake).unwrap();
    let conn = eng.store().conn();
    v.index_catch_up_with(conn, &mut |done| {
        if done >= 1000 {
            std::fs::write(&marker, b"x").unwrap();
            loop {
                std::thread::park();
            }
        }
    })
    .unwrap();
}

#[test]
fn kill_during_indexing_catches_up() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let marker = dir.path().join("paused");
    let before;
    {
        let mut eng = Engine::open(dir.path(), config(models.path(), 100, 500)).unwrap();
        eng.ingest("ns", &docs("a", 0..1500)).unwrap();
        eng.run_jobs_with(&Fake).unwrap();
        let v = eng.vectors().unwrap();
        before = v.index_stats();
        assert_eq!((before.len, before.added_since_open), (1500, 1500));
    }
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "kill_child", "--nocapture"])
        .env("RR_KILL_DIR", dir.path())
        .env("RR_KILL_MODELS", models.path())
        .env("RR_KILL_MARKER", &marker)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    // The child has saved after its second batch and is parked; wait for that, never for a time.
    while !marker.exists() {
        assert!(
            child.try_wait().unwrap().is_none(),
            "the child exited before pausing"
        );
        std::thread::yield_now();
    }
    child.kill().unwrap();
    child.wait().unwrap();

    let mut eng = Engine::open(dir.path(), config(models.path(), 100, 500)).unwrap();
    let (file_hw, file_len, opened) = {
        let v = eng.vectors().unwrap();
        (v.file().high_water(), v.file().len(), v.index_stats())
    };
    assert_eq!(file_len, 2800);
    // Reopened from the saved file: the 1500 + 1000 rows it held, at the mark it was saved at.
    assert_eq!(opened.len, 2500);
    assert!(opened.high_water > before.high_water && opened.high_water < file_hw);
    let above = eng
        .vectors()
        .unwrap()
        .file()
        .iter()
        .filter(|r| r.0 > opened.high_water)
        .count();
    assert_eq!(above, 300);
    eng.run_jobs_with(&Fake).unwrap();
    let after = eng.vectors().unwrap().index_stats();
    assert_eq!(
        after.added_since_open, above,
        "only the rows above the mark"
    );
    assert_eq!((after.len, after.high_water), (2800, file_hw));
    // The recovered index answers like exact search: each stored vector finds itself first.
    let v = eng.vectors().unwrap();
    for i in (0..1300).step_by(13) {
        let q = fake_vector(&format!(
            "Document {i} of the b series, about topic {}.",
            i * 7
        ));
        let (hits, route) = v.search_routed(&q, 10, None).unwrap();
        assert_eq!(route, Route::Hnsw);
        assert_eq!(hits[0], v.file().search(&q, 1, None).unwrap()[0]);
    }
}

// ---- routing (Vectors::search) ----

/// A store directory holding `vecs` (rowids 1..) as model 1's vector file, marked as embedded.
fn seeded(dir: &Path, vecs: &[Vec<f32>]) -> Store {
    let store = Store::open(dir.join("memory.db")).unwrap();
    let file = fill(&Vectors::path(dir, 1), vecs);
    store
        .conn()
        .execute(
            "INSERT INTO index_state(name, high_water, updated_at) VALUES ('vector:1', ?1, 0)",
            [file.high_water()],
        )
        .unwrap();
    store
}

fn routed_config(hnsw_min: usize) -> rr_core::config::VectorStorage {
    rr_core::config::VectorStorage {
        hnsw_min,
        ..Default::default()
    }
}

#[test]
fn filtered_recall_1_percent_uses_exact() {
    let dir = tempfile::tempdir().unwrap();
    let vecs = clustered(20_000, 200, DIM, 11);
    let store = seeded(dir.path(), &vecs);
    let mut v = Vectors::open(store.conn(), dir.path(), 1, DIM, &routed_config(1000)).unwrap();
    v.index_catch_up(store.conn()).unwrap();
    assert_eq!(v.index_stats().len, 20_000);
    let keep = |r: i64| r % 100 == 0;
    let queries = clustered(50, 200, DIM, 12);
    for q in &queries {
        let (hits, route) = v.search_routed(q, 100, Some((&keep, 200))).unwrap();
        assert_eq!(route, Route::Exact);
        let exact = v.file().search(q, 100, Some(&keep)).unwrap();
        assert_eq!(recall(&exact, &hits), 1.0);
        assert_eq!(hits, exact);
    }
}

#[test]
fn filtered_recall_10_percent() {
    let dir = tempfile::tempdir().unwrap();
    let vecs = clustered(20_000, 200, DIM, 13);
    let store = seeded(dir.path(), &vecs);
    let mut v = Vectors::open(store.conn(), dir.path(), 1, DIM, &routed_config(1000)).unwrap();
    v.index_catch_up(store.conn()).unwrap();
    let keep = |r: i64| r % 10 == 0;
    let queries = clustered(200, 200, DIM, 14);
    let mut total = 0.0;
    for q in &queries {
        let (hits, route) = v.search_routed(q, 100, Some((&keep, 2000))).unwrap();
        assert_eq!(route, Route::Hnsw);
        assert!(hits.iter().all(|h| keep(h.rowid)));
        total += recall(&v.file().search(q, 100, Some(&keep)).unwrap(), &hits);
    }
    let avg = total / queries.len() as f64;
    assert!(avg >= 0.99, "filtered recall@100 = {avg}");
}

#[test]
fn search_never_returns_removed_or_unindexed_rows() {
    let dir = tempfile::tempdir().unwrap();
    let vecs = clustered(3000, 30, DIM, 15);
    let store = seeded(dir.path(), &vecs[..2500]);
    let cfg = routed_config(500);
    // The index is saved, and only then are rows 1..=200 removed: the file on disk is stale.
    {
        let mut v = Vectors::open(store.conn(), dir.path(), 1, DIM, &cfg).unwrap();
        v.index_catch_up(store.conn()).unwrap();
        v.save_index(store.conn()).unwrap();
        v.remove(store.conn(), &(1..=200).collect::<Vec<i64>>())
            .unwrap();
    }
    // Rows 2501..=3000 reach the vector file but not the index.
    {
        let mut f = VectorFile::open(Vectors::path(dir.path(), 1), 1, DIM).unwrap();
        let items: Vec<(i64, u64, &[f32])> = (2500..3000)
            .map(|i| (i as i64 + 1, 0, vecs[i].as_slice()))
            .collect();
        f.add(&items, Some(3000)).unwrap();
        store
            .conn()
            .execute(
                "UPDATE index_state SET high_water = 3000 WHERE name = 'vector:1'",
                [],
            )
            .unwrap();
    }
    let v = Vectors::open(store.conn(), dir.path(), 1, DIM, &cfg).unwrap();
    let stats = v.index_stats();
    assert_eq!(stats.len, 2500, "the stale saved index, removals included");
    for (i, q) in vecs.iter().enumerate().step_by(7) {
        let (hits, route) = v.search_routed(q, 50, None).unwrap();
        assert_eq!(route, Route::Hnsw);
        assert!(hits.iter().all(|h| v.file().contains(h.rowid)), "query {i}");
        assert!(hits.iter().all(|h| h.rowid > 200), "removed rows returned");
        let exact = v.file().search(q, 50, None).unwrap();
        assert!(recall(&exact, &hits) >= 0.9, "query {i}");
        if i >= 2500 {
            assert_eq!(
                hits[0].rowid,
                i as i64 + 1,
                "an unindexed row is still found"
            );
        }
    }
}

// ---- deletion ----

fn victim_doc(parts: usize) -> Document {
    let parts: Vec<String> = (0..parts)
        .map(|i| format!("Victim turn {i} mentions secret thing {}.", i * 13))
        .collect();
    Document {
        id: "victim".into(),
        text: parts.join("\n\n"),
        speakers: (0..parts.len())
            .map(|i| if i % 2 == 0 { "user" } else { "assistant" }.into())
            .collect(),
        parts,
        ..Document::default()
    }
}

fn del_config(models: &Path) -> Config {
    let mut c = config(models, 50, 200);
    c.chunking.max_chars = 120;
    c
}

fn index_files(dir: &Path) -> Vec<std::path::PathBuf> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "rri"))
        .collect()
}

fn victim_rowids(eng: &Engine) -> Vec<i64> {
    eng.store()
        .conn()
        .prepare(
            "SELECT c.rowid FROM chunk c JOIN source s ON s.id = c.source_id
             WHERE s.identity = 'victim'",
        )
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

/// 16-byte windows of the int8 codes the index would hold for the vectors of `rowids`.
fn code_windows(eng: &Engine, rowids: &[i64]) -> Vec<Vec<u8>> {
    let v = eng.vectors().unwrap();
    let mut out = Vec::new();
    for &r in rowids {
        let (_, vec) = v.file().get(r).unwrap();
        let codes: Vec<u8> = vec.iter().map(|x| (x * 127.0) as i8 as u8).collect();
        for at in [0, 64, 128, 256] {
            out.push(codes[at..at + 16].to_vec());
        }
    }
    out
}

fn count_found(dir: &Path, wins: &[Vec<u8>]) -> usize {
    let mut n = 0;
    for f in std::fs::read_dir(dir).unwrap() {
        let path = f.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if name.starts_with("hnsw-") || name.starts_with("memory.db") {
            let bytes = std::fs::read(&path).unwrap();
            n += wins
                .iter()
                .filter(|w| bytes.windows(16).any(|b| b == &w[..]))
                .count();
        }
    }
    n
}

#[test]
fn delete_drops_the_index_file_and_search_stays_exact() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut eng = Engine::open(dir.path(), del_config(models.path())).unwrap();
    eng.ingest("ns", &docs("f", 0..600)).unwrap();
    eng.ingest("ns", &[victim_doc(40)]).unwrap();
    eng.run_jobs_with(&Fake).unwrap();
    drop(eng);

    let mut eng = Engine::open(dir.path(), del_config(models.path())).unwrap();
    let victims = victim_rowids(&eng);
    assert!(victims.len() >= 3, "{} victim chunks", victims.len());
    let wins = code_windows(&eng, &victims);
    let qs: Vec<Vec<f32>> = victims
        .iter()
        .map(|&r| eng.vectors().unwrap().file().get(r).unwrap().1)
        .collect();
    let live = eng.vectors().unwrap().file().len();
    assert_eq!(eng.vectors().unwrap().index_stats().len, live);
    assert_eq!(index_files(dir.path()).len(), 1);
    assert_eq!(
        count_found(dir.path(), &wins),
        wins.len(),
        "the scan sees the codes"
    );

    assert!(eng.delete("ns", "victim").unwrap());
    assert!(
        index_files(dir.path()).is_empty(),
        "no index file survives a deletion"
    );
    assert_eq!(count_found(dir.path(), &wins), 0, "no trace of the codes");
    {
        let v = eng.vectors().unwrap();
        assert_eq!(v.index_stats().len, 0);
        for q in &qs {
            let (hits, route) = v.search_routed(q, 20, None).unwrap();
            assert_eq!(route, Route::Exact);
            assert!(hits.iter().all(|h| !victims.contains(&h.rowid)));
            assert_eq!(hits, v.file().search(q, 20, None).unwrap());
        }
    }
    // The next catch-up rebuilds the index from the purged vector file, without the victims.
    eng.run_jobs_with(&Fake).unwrap();
    let v = eng.vectors().unwrap();
    let stats = v.index_stats();
    assert_eq!(stats.len, v.file().len());
    assert_eq!(stats.len, live - victims.len());
    for q in &qs {
        let (hits, route) = v.search_routed(q, 20, None).unwrap();
        assert_eq!(route, Route::Hnsw);
        assert!(hits.iter().all(|h| !victims.contains(&h.rowid)));
    }
    drop(v);
    drop(eng);
    assert_eq!(index_files(dir.path()).len(), 1, "saved again on close");
    assert_eq!(count_found(dir.path(), &wins), 0);
}

#[test]
fn delete_leftover_drops_index_on_open() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut eng = Engine::open(dir.path(), del_config(models.path())).unwrap();
    eng.ingest("ns", &docs("f", 0..600)).unwrap();
    eng.ingest("ns", &[victim_doc(40)]).unwrap();
    eng.run_jobs_with(&Fake).unwrap();
    let wins = code_windows(&eng, &victim_rowids(&eng));
    drop(eng);
    assert_eq!(index_files(dir.path()).len(), 1);
    assert_eq!(
        count_found(dir.path(), &wins),
        wins.len(),
        "the scan sees the codes"
    );

    // The deletion commits, then the process dies before the derived files are cleaned.
    let store = Store::open(dir.path().join("memory.db")).unwrap();
    let d = rr_core::store::delete::delete_source(store.conn(), "ns", "victim").unwrap();
    assert!(d.found);
    drop(store);

    let eng = Engine::open(dir.path(), del_config(models.path())).unwrap();
    assert!(index_files(dir.path()).is_empty());
    assert_eq!(eng.vectors().unwrap().index_stats().len, 0);
    assert_eq!(count_found(dir.path(), &wins), 0);
}

// ---- a damaged index costs speed, never correctness ----

struct Counting<'a>(&'a std::sync::atomic::AtomicUsize);

impl Encoder for Counting<'_> {
    fn dim(&self) -> usize {
        DIM
    }
    fn encode(&self, texts: &[&str]) -> rr_core::Result<Vec<Vec<f32>>> {
        self.0
            .fetch_add(texts.len(), std::sync::atomic::Ordering::SeqCst);
        Fake.encode(texts)
    }
}

#[test]
fn corrupt_truncated_or_wrong_model_file_is_rebuilt() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let cfg = || config(models.path(), 50, 200);
    let mut eng = Engine::open(dir.path(), cfg()).unwrap();
    eng.ingest("ns", &docs("f", 0..600)).unwrap();
    eng.run_jobs_with(&Fake).unwrap();
    let model = eng.vectors().unwrap().model_id();
    let live = eng.vectors().unwrap().file().len();
    drop(eng);
    let path = Hnsw::path(dir.path(), model);
    let good = std::fs::read(&path).unwrap();

    // An index built for another model, under this model's name.
    let other = {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE index_state (name TEXT PRIMARY KEY, high_water INTEGER, updated_at INTEGER);",
        )
        .unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let mut h = Hnsw::new(DIM).unwrap();
        h.add(&[(1, 0, fake_vector("x").as_slice())], Some(1))
            .unwrap();
        h.save(&conn, tmp.path(), model + 100).unwrap();
        std::fs::read(Hnsw::path(tmp.path(), model + 100)).unwrap()
    };
    let mut flipped = good.clone();
    let mid = flipped.len() / 2;
    flipped[mid] ^= 0xff;
    let cases = [
        ("flipped byte", flipped),
        ("truncated", good[..good.len() / 3].to_vec()),
        ("wrong model", other),
        ("garbage", vec![7u8; 100]),
    ];
    for (name, bytes) in cases {
        std::fs::write(&path, &bytes).unwrap();
        let mut eng = Engine::open(dir.path(), cfg()).unwrap();
        {
            let v = eng.vectors().unwrap();
            let s = v.index_stats();
            assert_eq!((s.len, s.high_water), (0, 0), "{name}: dropped on open");
            for i in (0..live).step_by(97) {
                let q = fake_vector(&format!(
                    "Document {i} of the f series, about topic {}.",
                    i * 7
                ));
                let (hits, route) = v.search_routed(&q, 10, None).unwrap();
                assert_eq!(route, Route::Exact, "{name}");
                assert_eq!(hits, v.file().search(&q, 10, None).unwrap(), "{name}");
            }
        }
        let calls = std::sync::atomic::AtomicUsize::new(0);
        eng.run_jobs_with(&Counting(&calls)).unwrap();
        assert_eq!(calls.into_inner(), 0, "{name}: nothing is re-embedded");
        assert_eq!(eng.vectors().unwrap().index_stats().len, live, "{name}");
        drop(eng);
        let back = Hnsw::load(&path, model, DIM).unwrap().expect("rewritten");
        assert_eq!(back.len(), live, "{name}: the file is rewritten");
    }
}
