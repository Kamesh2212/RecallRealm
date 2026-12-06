//! HNSW index tests (issue #21).

use rr_core::vectors::{Hnsw, VectorFile, VectorIndex, rescore};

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

fn recall(exact: &[rr_core::vectors::Hit], got: &[rr_core::vectors::Hit]) -> f64 {
    let want: std::collections::HashSet<i64> = exact.iter().map(|h| h.rowid).collect();
    got.iter().filter(|h| want.contains(&h.rowid)).count() as f64 / want.len().max(1) as f64
}

/// The routed-path candidate step: HNSW candidates, rescored with the f16 file.
fn routed(h: &Hnsw, file: &VectorFile, q: &[f32], k: usize) -> Vec<rr_core::vectors::Hit> {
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
