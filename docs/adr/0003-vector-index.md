# ADR-0003: Vector index — usearch sidecar, sqlite-vec fallback

**Status:** Proposed — final choice confirmed by phase-1 benchmarks

## Context
Approximate nearest-neighbour search is the hottest part of retrieval. The reference system's HNSW index can drift from its SQLite metadata and must then fall back to BM25. Vectors also dominate disk and RAM.

## Decision
- **Source of truth:** f16 vectors stored in SQLite (`vector` table), tagged with the model that made them.
- **Index:** a **usearch** HNSW index in a separate memory-mapped file, using int8 (or binary + rescoring) quantisation. It is always rebuildable from the SQLite vectors.
- **Fallback and small stores:** exact search with **sqlite-vec**, used when the store is small, or the index is missing or stale.
- Both sit behind one `VectorIndex` trait.

## Consequences
- A broken or missing index costs speed, never correctness.
- Quantisation and Matryoshka truncation (ADR-0005) cut RAM and disk several-fold. Rescoring the top candidates with f16 vectors keeps quality.
- The index is updated by background jobs. Recall during the brief lag is covered by BM25 and exact search over not-yet-indexed rows.

## Alternatives considered
- **Chroma.** Heavier, Python-centric, and has the divergence problem noted above.
- **LanceDB.** Strong, but a larger dependency than we need.
- **Qdrant (embedded).** Good, but a second database.
- **FAISS.** Excellent, but awkward to ship cross-platform from Rust.
