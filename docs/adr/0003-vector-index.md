# ADR-0003: Vector index — usearch sidecar, exact search fallback

**Status:** Accepted (amended in review, issue #1) — quantisation and storage defaults confirmed by issue #30; implemented by #18, #20, #21

## Context
Approximate nearest-neighbour search is the hottest part of retrieval. MemPalace's HNSW index can drift from its SQLite metadata and must then fall back to BM25. Vectors also dominate disk and RAM.

## Decision
- **Vectors are derived data.** The canonical data is the text; every vector can be rebuilt by re-embedding it.
- **One vector copy by default,** inside a **usearch** HNSW index in a separate memory-mapped file. The index stores int8 (or binary) codes for search and f16 values for rescoring the top candidates.
- **Optional f16 copy in SQLite** (`vector` table) for stores where a fast rebuild matters more than disk. Defaults are chosen by issue #30.
- **High-water mark.** The index file and SQLite both record the last chunk the index contains. On open, the engine compares them and indexes only the missing chunks. A full rebuild is needed only after a model change or a corrupt file.
- **Filters are applied during the search,** not after it. Namespace, deletion and time filters are passed to the index as a predicate. When a filter keeps only a small share of the store, the engine uses exact search over the matching rows instead. If usearch's predicate search proves unsuitable, the fallback is one index per namespace.
- **Exact search** (SIMD over the stored codes) is used for small stores, highly selective filters, and while the index is missing or behind.
- Both sit behind one `VectorIndex` trait.

## Consequences
- A broken or missing index costs speed, never correctness.
- Filtering after the search would silently drop results for small namespaces; filtering during it does not.
- Quantisation and Matryoshka truncation (ADR-0005) cut RAM and disk several-fold. Rescoring with f16 keeps quality.
- Without the optional f16 copy, a rebuild re-embeds text, which is slower. That trade is measured.

## Alternatives considered
- **sqlite-vec as the fallback.** Possible, but a second extension for what an in-process exact scan already does.
- **Chroma.** Heavier, Python-centric, and has the divergence problem noted above.
- **LanceDB.** Strong, but a larger dependency than we need.
- **Qdrant (embedded).** Good, but a second database.
- **FAISS.** Excellent, but awkward to ship cross-platform from Rust.

## Implementation notes (issue #18)
- Until the HNSW index (#21), the per-model "index file" is `vectors-<model id>.rrv`: an append-only log of checksummed f16 records (add, remove, high-water mark) behind a header naming the model and dimension. A torn tail is cut off on open; a file for another model is set aside and rebuilt.
- Embedding is a catch-up from the high-water mark (`index_state` `vector:<model id>`) in batches of 64 chunks, not one outbox job per chunk: chunk rowids only grow, so "above the mark" is exactly the work left. The batch is made durable in the file before the mark moves in SQLite. A lost or behind file is completed from the SQLite copy when it is on, otherwise the mark moves back and the chunks are embedded again.
- Every vector carries its model (file and `vector.model`) and a tag of its chunk's chunker (`vectors::chunker_tag(chunk.chunker)`).

## Implementation notes (issue #20)
- `vectors::VectorIndex` is the trait: `add`, `remove`, `search(query, k, filter)`, `high_water`, `len`, `dim`. Scores are dot products (cosine for the engine's unit vectors); results are best first, equal scores by chunk rowid ascending.
- The exact f16 index is the vector file itself: it scans its contiguous slots, widening each row to f32 and taking the dot product in 16 lanes so the compiler vectorises it. No second copy in memory.
- `Int8Index` holds int8 codes with one scale per vector (half the memory of f16), built from the vector file, for the footprint decision in #30.
- The filter predicate runs inside the scan, so a filter that keeps 1 row in 100 still returns the best `k` of those rows.
- Measured (release, one thread, 384 dimensions, k = 10): f16 p50 1.8 ms / p95 2.7 ms at 10k vectors and 18.7 / 28.2 ms at 100k; int8 1.1 / 1.5 ms and 11.0 / 14.8 ms. On a clustered corpus int8 recall@10 against f16 is at least 0.95. Against numpy brute force over the same f16 values, 100 of 100 queries gave identical ranked lists at 20k vectors (`tests/search.rs`, `bench/scripts/exact_topk.py`).

## Implementation notes (issue #21)
- The HNSW index is usearch with int8 codes, inner product, M = 16 and expansion_add 128. Search rescores the top candidates with the f16 values from the `.rrv` file (`hnsw_oversample` 8). Its file `hnsw-<model id>.rri` has a 32-byte header with the high-water mark and a BLAKE3 check, then the usearch buffer. The buffer is loaded into RAM; mmap is not used yet, and #30 decides footprint and mmap.
- On open, the index is loaded and caught up from the `.rrv` log using the lower of its own mark and the mark in SQLite (`index_state` `hnsw-<model>`). No re-embedding is needed. Every search also requires the row to be live in the `.rrv` file.
- Routing: exact search below `hnsw_min` (20,000 vectors), or for a filtered search as in part D of #29 below. The index saves every `hnsw_save_every` (10,000) adds; close saves only when at least 1,000 adds are unsaved.
- Deletion deletes the `.rri` file, because usearch keeps removed codes. Search stays exact until the index is rebuilt.
- At most one aside file per model: before a damaged `.rrv` is set aside, older `vectors-<id>.rrv.corrupt-*` files of the same model are removed (#56). `gc` removes other models' aside files.
- Measured on 1M synthetic vectors: recall@100 0.994 and p95 3.1 ms unfiltered. Worst filtered p95 is about 74 ms (filter keeps 50–60%). On 120k real bge-small vectors recall is 0.992. Build takes 87–135 s, the file is 533 MB, RSS grows by 635 MB, and open takes 0.6–2 s.

## Implementation notes (issue #29, part D)
- The exact f16 scan is split over up to min(8, available cores) scoped threads (`vectors.search_threads`, 0 = that default), at least 4,000 slots each. Results are identical to the one-thread scan, bit for bit.
- A filtered search is exact when the filter accepts at most `exact_max` (250,000) chunks, or less than `exact_share` (0.4) of the live ones. Otherwise it uses HNSW with a search list of `max(candidates, 1280 * live / accepted)`, capped at `live`; the engine's 400 candidates with oversample 8 make it at least 3,200.
- Why 0.4: on 1M synthetic vectors a list that passes recall@100 0.99 is slower than the parallel scan below about 40-50%. At 50% and more the index is faster on the real 1M store.
