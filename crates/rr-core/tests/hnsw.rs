//! HNSW index tests (issue #21).

use usearch::{IndexOptions, MetricKind, ScalarKind, new_index};

fn unit(seed: u64, dim: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut v: Vec<f32> = (0..dim)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 2001) as f32 / 1000.0 - 1.0
        })
        .collect();
    let n = v.iter().map(|a| a * a).sum::<f32>().sqrt();
    v.iter_mut().for_each(|a| *a /= n);
    v
}

#[test]
fn usearch_builds_adds_and_filters() {
    let opts = IndexOptions {
        dimensions: 32,
        metric: MetricKind::IP,
        quantization: ScalarKind::I8,
        connectivity: 16,
        expansion_add: 128,
        expansion_search: 128,
        multi: false,
    };
    let index = new_index(&opts).unwrap();
    index.reserve(500).unwrap();
    for k in 1..=500u64 {
        index.add(k, &unit(k, 32)).unwrap();
    }
    let q = unit(7, 32);
    let top = index.search(&q, 5).unwrap();
    assert_eq!(top.keys[0], 7);
    let even = index.filtered_search(&q, 5, |k| k % 2 == 0).unwrap();
    assert!(!even.keys.is_empty() && even.keys.iter().all(|k| k % 2 == 0));
    index.remove(7).unwrap();
    assert!(!index.search(&q, 5).unwrap().keys.contains(&7));
}
