# ADR-0003: Vector index — usearch sidecar, exact search fallback

**Status:** Accepted (amended in review, issue #1) — quantisation and storage defaults confirmed by issue #30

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
