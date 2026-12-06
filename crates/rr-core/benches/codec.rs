//! Chunk read latency: one 800-byte chunk out of a stored source, through SQLite and zstd.

use criterion::{Criterion, criterion_group, criterion_main};
use rr_core::codec::{self, Dictionary};
use rr_core::store::{Store, text};
use rusqlite::params;
use std::hint::black_box;

fn bench(c: &mut Criterion) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("memory.db")).unwrap();
    let conn = store.conn();
    // ~1 MB conversation: about 128 blocks
    let body: String = (0..12_000)
        .map(|i| {
            format!(
                "[{i}] user: we moved the review to Thursday at {} pm\n",
                i % 12
            )
        })
        .collect();
    conn.execute(
        "INSERT INTO source(namespace, identity, kind, sha256, length, recorded_at)
         VALUES ('personal', 'bench', 'conversation', ?1, ?2, 0)",
        params![&codec::sha256(&body)[..], body.len() as i64],
    )
    .unwrap();
    let id = conn.last_insert_rowid();
    text::put_text(conn, id, &body, &Dictionary::None).unwrap();

    let mid = body.len() / 2;
    let start = (mid..).find(|&i| body.is_char_boundary(i)).unwrap();
    let end = (start + 800..).find(|&i| body.is_char_boundary(i)).unwrap();
    c.bench_function("chunk_read_800b", |b| {
        b.iter(|| {
            text::read_range(
                conn,
                id,
                black_box(start),
                black_box(end),
                &Dictionary::None,
            )
            .unwrap()
        })
    });
    // worst case: the chunk straddles a block boundary
    let blocks = codec::encode(&body, &Dictionary::None).unwrap();
    let edge = blocks[blocks.len() / 2].byte_end;
    let (s2, e2) = (edge - 400, edge + 400);
    c.bench_function("chunk_read_800b_two_blocks", |b| {
        b.iter(|| {
            text::read_range(conn, id, black_box(s2), black_box(e2), &Dictionary::None).unwrap()
        })
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
