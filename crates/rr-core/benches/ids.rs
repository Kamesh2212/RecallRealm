//! Span id derivation cost (it runs once per span at ingest).

use criterion::{Criterion, criterion_group, criterion_main};
use rr_core::id::{ContentHash, Namespace, SpanId};
use std::hint::black_box;

fn bench(c: &mut Criterion) {
    let text = "a typical chat turn about plans for the weekend ".repeat(16);
    let ns = Namespace::new("personal").unwrap();
    let h = ContentHash::of(text.as_bytes());
    c.bench_function("content_hash_800b", |b| {
        b.iter(|| ContentHash::of(black_box(text.as_bytes())))
    });
    c.bench_function("span_id", |b| {
        b.iter(|| SpanId::derive(&ns, &h, text.len(), black_box(10), 400))
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
