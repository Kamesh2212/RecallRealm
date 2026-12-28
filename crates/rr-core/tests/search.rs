//! Exact vector search (issue #20): the f16 vector file and the int8 index against a naive
//! brute force, with and without filters; an ignored numpy parity check (`RR_PY` names a Python
//! with numpy) and an ignored timing run.

use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use rr_core::vectors::{FREE, Hit, Int8Index, VectorFile, VectorIndex, dot, scan_threads};

/// xorshift64*, so the tests need no RNG crate and are the same on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f32 {
        let u = self.unit().max(1e-12);
        let v = self.unit();
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    }
    fn vector(&mut self, dim: usize) -> Vec<f32> {
        normalise((0..dim).map(|_| self.gauss()).collect())
    }
}

fn normalise(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter_mut().for_each(|x| *x /= n);
    v
}

/// `n` unit vectors: isotropic, or around `clusters` centres (closer to real embeddings).
fn corpus(rng: &mut Rng, n: usize, dim: usize, clusters: usize) -> Vec<Vec<f32>> {
    let centres: Vec<Vec<f32>> = (0..clusters).map(|_| rng.vector(dim)).collect();
    (0..n)
        .map(|i| {
            if clusters == 0 {
                return rng.vector(dim);
            }
            let c = &centres[i % clusters];
            normalise(c.iter().map(|x| x + 0.08 * rng.gauss()).collect())
        })
        .collect()
}

/// A vector file holding `vs` as rowids 1..=n, with `removed` taken out again.
fn file(dir: &Path, vs: &[Vec<f32>], removed: &[i64]) -> VectorFile {
    let mut f = VectorFile::open(dir.join("v.rrv"), 1, vs[0].len()).unwrap();
    for (b, batch) in vs.chunks(500).enumerate() {
        let items: Vec<(i64, u64, &[f32])> = batch
            .iter()
            .enumerate()
            .map(|(i, v)| ((b * 500 + i + 1) as i64, 7, v.as_slice()))
            .collect();
        let last = items.last().unwrap().0;
        f.add(&items, Some(last)).unwrap();
    }
    f.remove(removed).unwrap();
    f
}

/// Brute force in f64 over what `f` stores: every live slot's score, best first.
fn brute(f: &VectorFile, q: &[f32], filter: &dyn Fn(i64) -> bool) -> Vec<(i64, f64)> {
    let dim = f.dim();
    let (data, owner) = f.slots();
    let mut all: Vec<(i64, f64)> = owner
        .iter()
        .enumerate()
        .filter(|&(_, &r)| r != FREE && filter(r))
        .map(|(s, &r)| {
            let row = &data[s * dim..(s + 1) * dim];
            let score = row
                .iter()
                .zip(q)
                .map(|(a, &b)| f64::from(a.to_f32()) * f64::from(b))
                .sum();
            (r, score)
        })
        .collect();
    all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    all
}

const EPS: f64 = 1e-5;

/// `hits` is a correct top-`k` of `truth`: the right length, distinct, best first, each score
/// right, and nothing left out that beats the worst returned (ties within `EPS` may go either way).
fn assert_top_k(hits: &[Hit], truth: &[(i64, f64)], k: usize) {
    assert_eq!(hits.len(), k.min(truth.len()));
    let scores: std::collections::HashMap<i64, f64> = truth.iter().copied().collect();
    let mut seen = HashSet::new();
    for w in hits.windows(2) {
        assert!(w[0].score >= w[1].score, "not best first: {w:?}");
    }
    for h in hits {
        assert!(seen.insert(h.rowid), "rowid {} twice", h.rowid);
        let t = scores
            .get(&h.rowid)
            .expect("hit the filter rejects or a removed vector");
        assert!(
            (f64::from(h.score) - t).abs() < EPS,
            "{} scored {} not {t}",
            h.rowid,
            h.score
        );
    }
    if let Some(worst) = hits.last() {
        for &(r, s) in truth.iter().filter(|(r, _)| !seen.contains(r)) {
            assert!(
                s <= f64::from(worst.score) + EPS,
                "{r} ({s}) left out, worse {} kept",
                worst.score
            );
        }
    }
    // Where scores are clearly apart the order is exactly the brute force's.
    let exact: Vec<i64> = truth.iter().take(hits.len()).map(|t| t.0).collect();
    let got: Vec<i64> = hits.iter().map(|h| h.rowid).collect();
    let apart = truth
        .windows(2)
        .take(hits.len())
        .all(|w| w[0].1 - w[1].1 > 2.0 * EPS);
    if apart {
        assert_eq!(got, exact);
    }
}

#[test]
fn f16_search_is_the_brute_force_top_k() {
    let dir = tempfile::tempdir().unwrap();
    for (dim, clusters, seed) in [(384, 0, 1), (384, 20, 2), (768, 5, 3), (37, 3, 4)] {
        let mut rng = Rng(seed);
        let vs = corpus(&mut rng, 3000, dim, clusters);
        let removed: Vec<i64> = (1..=3000).filter(|r| r % 7 == 0).collect();
        let sub = dir.path().join(format!("{dim}-{clusters}"));
        std::fs::create_dir(&sub).unwrap();
        let f = file(&sub, &vs, &removed);
        for qi in 0..20 {
            let q = if qi % 2 == 0 {
                rng.vector(dim)
            } else {
                vs[rng.next() as usize % vs.len()].clone()
            };
            for k in [1, 10, 100] {
                let hits = f.search(&q, k, None).unwrap();
                assert_top_k(&hits, &brute(&f, &q, &|_| true), k);
            }
        }
    }
}

#[test]
fn filters_apply_during_the_scan() {
    let dir = tempfile::tempdir().unwrap();
    let mut rng = Rng(9);
    let vs = corpus(&mut rng, 2000, 384, 10);
    let f = file(dir.path(), &vs, &[5, 6, 7]);
    let q = rng.vector(384);
    // Selective: 1 in 100 rows passes, so a post-filter over the top 10 would return nothing.
    let rare = |r: i64| r % 100 == 3;
    let hits = f.search(&q, 10, Some(&rare)).unwrap();
    assert_top_k(&hits, &brute(&f, &q, &rare), 10);
    assert!(hits.iter().all(|h| rare(h.rowid)));
    // Fewer matches than k: all of them.
    let few = |r: i64| (1..=4).contains(&r);
    let hits = f.search(&q, 10, Some(&few)).unwrap();
    assert_eq!(hits.len(), 4);
    assert_top_k(&hits, &brute(&f, &q, &few), 10);
    // Nothing passes; removed rows never come back.
    assert!(f.search(&q, 10, Some(&|_| false)).unwrap().is_empty());
    let removed = |r: i64| (5..=7).contains(&r);
    assert!(f.search(&q, 10, Some(&removed)).unwrap().is_empty());
}

#[test]
fn ties_order_by_rowid_and_edge_cases() {
    let dir = tempfile::tempdir().unwrap();
    let mut f = VectorFile::open(dir.path().join("v.rrv"), 1, 4).unwrap();
    assert!(f.search(&[1.0, 0.0, 0.0, 0.0], 5, None).unwrap().is_empty());
    let a = [1.0f32, 0.0, 0.0, 0.0];
    let b = [0.0f32, 1.0, 0.0, 0.0];
    f.add(&[(9, 0, &a), (3, 0, &a), (5, 0, &b), (4, 0, &a)], None)
        .unwrap();
    let hits = f.search(&a, 3, None).unwrap();
    let ids: Vec<i64> = hits.iter().map(|h| h.rowid).collect();
    assert_eq!(ids, [3, 4, 9]);
    assert!(f.search(&a, 0, None).unwrap().is_empty());
    assert!(f.search(&[1.0, 0.0], 3, None).is_err(), "wrong dimension");
    // A replaced vector is searched with its new value; a reused slot with its new owner.
    f.add(&[(9, 0, &b)], None).unwrap();
    f.remove(&[3]).unwrap();
    f.add(&[(11, 0, &a)], None).unwrap();
    let ids: Vec<i64> = f
        .search(&a, 4, None)
        .unwrap()
        .iter()
        .map(|h| h.rowid)
        .collect();
    assert_eq!(ids[..2], [4, 11]);
    let top_b: Vec<i64> = f
        .search(&b, 2, None)
        .unwrap()
        .iter()
        .map(|h| h.rowid)
        .collect();
    assert_eq!(top_b, [5, 9]);
}

/// The top `k` as `main` computed it: one thread, `dot` of each f16 row widened to f32, ties by
/// rowid. Scores as bits.
fn reference(f: &VectorFile, q: &[f32], k: usize, filter: &dyn Fn(i64) -> bool) -> Vec<(i64, u32)> {
    let dim = f.dim();
    let (data, owner) = f.slots();
    let mut all: Vec<(i64, f32)> = owner
        .iter()
        .enumerate()
        .filter(|&(_, &r)| r != FREE && filter(r))
        .map(|(s, &r)| {
            let row: Vec<f32> = data[s * dim..(s + 1) * dim]
                .iter()
                .map(|x| x.to_f32())
                .collect();
            (r, dot(q, &row))
        })
        .collect();
    all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    all.truncate(k);
    all.into_iter().map(|(r, s)| (r, s.to_bits())).collect()
}

fn bits(hits: &[Hit]) -> Vec<(i64, u32)> {
    hits.iter().map(|h| (h.rowid, h.score.to_bits())).collect()
}

#[test]
fn parallel_scan_equals_the_reference_bit_for_bit() {
    const DIM: usize = 24;
    for seed in 1..=20 {
        let mut rng = Rng(seed);
        let n = 1 + (rng.next() % 1500) as usize;
        // A small pool of vectors, so many rows tie.
        let pool: Vec<Vec<f32>> = (0..1 + rng.next() % 300).map(|_| rng.vector(DIM)).collect();
        let vs: Vec<Vec<f32>> = (0..n)
            .map(|_| pool[(rng.next() % pool.len() as u64) as usize].clone())
            .collect();
        let removed: Vec<i64> = (1..=n as i64)
            .filter(|_| rng.next().is_multiple_of(7))
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let mut f = file(dir.path(), &vs, &removed);
        // Re-used slots, so slot order is not rowid order.
        let late: Vec<(i64, u64, &[f32])> = (0..removed.len() / 2)
            .map(|i| ((n + i + 1) as i64, 7, pool[i % pool.len()].as_slice()))
            .collect();
        f.add(&late, None).unwrap();

        let q = rng.vector(DIM);
        let modulus = 1 + (rng.next() % 9) as i64;
        let under = rng.next() as i64 & i64::MAX;
        let keep = move |r: i64| r.wrapping_mul(2_654_435_761) % modulus <= under % modulus;
        let filters: [Option<&(dyn Fn(i64) -> bool + Sync)>; 3] =
            [None, Some(&keep), Some(&|_| false)];
        for filter in filters {
            for k in [0, 1, 100, n + 10, usize::MAX] {
                let want = reference(&f, &q, k, &|r| filter.is_none_or(|f| f(r)));
                for parts in [1, 2, 3, 8] {
                    let got = f.search_parts(&q, k, filter, parts).unwrap();
                    assert_eq!(bits(&got), want, "seed {seed} k {k} parts {parts}");
                }
                assert_eq!(bits(&f.search(&q, k, filter).unwrap()), want);
            }
        }
    }
}

#[test]
fn scan_threads_grow_with_the_store() {
    assert_eq!(scan_threads(0, 8), 1);
    assert_eq!(scan_threads(7_999, 8), 1);
    assert_eq!(scan_threads(8_000, 8), 2);
    assert_eq!(scan_threads(20_000, 8), 5);
    assert_eq!(scan_threads(1_000_000, 8), 8);
    assert_eq!(scan_threads(1_000_000, 3), 3);
    let auto = scan_threads(1_000_000, 0);
    assert!((1..=8).contains(&auto), "{auto}");
}

#[test]
fn a_panic_in_a_scan_thread_reaches_the_caller() {
    let dir = tempfile::tempdir().unwrap();
    let vs = corpus(&mut Rng(3), 100, 16, 0);
    let f = file(dir.path(), &vs, &[]);
    let q = vs[0].clone();
    for bad in [1, 99] {
        let filter = move |r: i64| {
            assert!(r != bad, "boom");
            true
        };
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            f.search_parts(&q, 5, Some(&filter), 4)
        }));
        assert!(caught.is_err());
    }
    assert_eq!(f.search_parts(&q, 5, None, 4).unwrap().len(), 5);
}

#[test]
fn search_survives_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let mut rng = Rng(11);
    let vs = corpus(&mut rng, 1200, 64, 4);
    let q = rng.vector(64);
    let before = file(dir.path(), &vs, &[1, 2, 3])
        .search(&q, 25, None)
        .unwrap();
    let f = VectorFile::open(dir.path().join("v.rrv"), 1, 64).unwrap();
    assert_eq!(f.search(&q, 25, None).unwrap(), before);
}

#[test]
fn int8_recalls_the_f16_top_k() {
    let dir = tempfile::tempdir().unwrap();
    let mut rng = Rng(21);
    let vs = corpus(&mut rng, 5000, 384, 50);
    let f = file(dir.path(), &vs, &[10, 20, 30]);
    let mut idx = Int8Index::from_file(&f);
    assert_eq!(idx.len(), f.len());
    assert_eq!(VectorIndex::high_water(&idx), f.high_water());
    assert!(idx.bytes() < f.len() * 384 * 2, "int8 is smaller than f16");
    let mut recall = 0.0;
    let queries = 50;
    for _ in 0..queries {
        let q = normalise(
            vs[rng.next() as usize % vs.len()]
                .iter()
                .map(|x| x + 0.05 * rng.gauss())
                .collect(),
        );
        let exact: HashSet<i64> = f
            .search(&q, 10, None)
            .unwrap()
            .iter()
            .map(|h| h.rowid)
            .collect();
        let approx = idx.search(&q, 10, None).unwrap();
        recall += approx.iter().filter(|h| exact.contains(&h.rowid)).count() as f64 / 10.0;
        // Scores stay close to the f16 ones.
        for h in &approx {
            let (_, v) = f.get(h.rowid).unwrap();
            let s: f32 = v.iter().zip(&q).map(|(a, b)| a * b).sum();
            assert!((s - h.score).abs() < 0.02, "{} vs {}", s, h.score);
        }
    }
    let recall = recall / f64::from(queries);
    assert!(recall >= 0.95, "int8 recall@10 {recall}");
    // Removal, reuse and filters behave as in the f16 index.
    assert_eq!(idx.remove(&[1, 2, 999_999]).unwrap(), 2);
    assert!(
        !idx.search(&vs[0], 5, None)
            .unwrap()
            .iter()
            .any(|h| h.rowid == 1)
    );
    idx.add(&[(6000, 0, &vs[0])], Some(6000)).unwrap();
    assert_eq!(idx.search(&vs[0], 1, None).unwrap()[0].rowid, 6000);
    assert_eq!(VectorIndex::high_water(&idx), 6000);
    let odd = |r: i64| r % 2 == 1;
    assert!(
        idx.search(&vs[0], 20, Some(&odd))
            .unwrap()
            .iter()
            .all(|h| odd(h.rowid))
    );
}

/// Writes the stored vectors and queries for `bench/scripts/exact_topk.py` and compares its
/// numpy top-k with ours.
#[test]
#[ignore = "needs RR_PY: a Python with numpy"]
fn parity_with_numpy() {
    let py = std::env::var("RR_PY").expect("RR_PY");
    let dir = tempfile::tempdir().unwrap();
    let mut rng = Rng(31);
    let (n, dim, k) = (20_000, 384, 10);
    let vs = corpus(&mut rng, n, dim, 40);
    let f = file(dir.path(), &vs, &[]);
    let queries: Vec<Vec<f32>> = (0..100).map(|_| rng.vector(dim)).collect();
    let mut base = Vec::with_capacity(n * dim * 2);
    for r in 1..=n as i64 {
        for x in f.get(r).unwrap().1 {
            base.extend_from_slice(&half::f16::from_f32(x).to_le_bytes());
        }
    }
    std::fs::write(dir.path().join("base.f16"), base).unwrap();
    let qb: Vec<u8> = queries
        .iter()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    std::fs::write(dir.path().join("queries.f32"), qb).unwrap();
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/scripts/exact_topk.py");
    let out = std::process::Command::new(py)
        .arg(&script)
        .arg(dir.path())
        .args([dim.to_string(), k.to_string()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let mut same = 0;
    for (q, line) in queries.iter().zip(text.lines()) {
        let theirs: Vec<(i64, f64)> = line
            .split(' ')
            .map(|p| {
                let (r, s) = p.split_once(':').unwrap();
                (r.parse().unwrap(), s.parse().unwrap())
            })
            .collect();
        let ours = f.search(q, k, None).unwrap();
        let truth = brute(&f, q, &|_| true);
        assert_top_k(&ours, &truth, k);
        for (h, t) in ours.iter().zip(&theirs) {
            assert!((f64::from(h.score) - t.1).abs() < EPS, "{h:?} vs {t:?}");
        }
        same += usize::from(ours.iter().map(|h| h.rowid).eq(theirs.iter().map(|t| t.0)));
    }
    println!("identical ranked lists: {same} of {}", queries.len());
    assert!(same >= queries.len() - 2, "only {same} identical");
}

#[test]
#[ignore = "timing; run with --release"]
fn timing() {
    let dir = tempfile::tempdir().unwrap();
    let mut rng = Rng(41);
    for n in [10_000, 100_000] {
        let vs = corpus(&mut rng, n, 384, 100);
        let sub = dir.path().join(n.to_string());
        std::fs::create_dir(&sub).unwrap();
        let f = file(&sub, &vs, &[]);
        let idx = Int8Index::from_file(&f);
        let qs: Vec<Vec<f32>> = (0..50).map(|_| rng.vector(384)).collect();
        for (name, index) in [("f16", &f as &dyn VectorIndex), ("int8", &idx)] {
            let mut ms: Vec<f64> = qs
                .iter()
                .map(|q| {
                    let t = Instant::now();
                    index.search(q, 10, None).unwrap();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            ms.sort_by(f64::total_cmp);
            println!(
                "{name} n={n}: p50 {:.2} ms, p95 {:.2} ms",
                ms[ms.len() / 2],
                ms[ms.len() * 95 / 100]
            );
        }
    }
}
