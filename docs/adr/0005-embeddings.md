# ADR-0005: Embeddings — ONNX Runtime, versioned, chosen by benchmark

**Status:** Accepted (issue #1) — model choice made by issues #4 and #17; implemented by #17, #22

## Context
MemPalace defaults to all-MiniLM-L6-v2 (384 dimensions, English-trained). Newer small models are stronger and multilingual. Changing models later must not require downtime.

## Decision
- Run embedding models through **ONNX Runtime** (Rust `ort` crate, or fastembed-rs). CPU by default; CUDA, DirectML and CoreML optional.
- Choose the default model by benchmark from these candidates:
  - bge-small / bge-m3
  - EmbeddingGemma-300M
  - nomic-embed-text v1.5
  - Qwen3-Embedding-0.6B
- Prefer **Matryoshka** models, whose vectors still work when cut to fewer dimensions (for example 256), to save space.
- Record the producing model and version on **every vector**. A model change re-embeds in the background. Search uses the old vectors until the new ones are complete.
- Models are downloaded on first run, verified by checksum, and stored locally. No content leaves the machine.
- Models load on first use and unload after an idle timeout (ADR-0008).
- Query and passage inputs use the prefixes or instructions each model expects.

## Consequences
- Model upgrades are routine and safe.
- A "fast" and a "quality" profile can coexist.
- The download is one-time; offline install bundles are possible.

## Implementation notes (issue #17)
- The catalogue (`rr_core::models`) pins each model to a repository commit and the SHA-256 of every file. Files are written under a temporary name and moved into place only when the checksum matches; a `.verified` manifest spares re-hashing on later loads. Offline install copies from any directory holding the files, including a Hugging Face cache.
- The first catalogued models are the ONNX exports the harness runs through fastembed (bge-small, bge-base, MiniLM-L6), with the same tokenisation, truncation and pooling, so engine vectors match the recipe's.
- ONNX Runtime allows one environment per process, ever. The engine builds it once, with telemetry off, and shares it; unloading a model drops its session only, so idle memory after an unload is the runtime itself (about 35 MiB RSS).

## Implementation notes (issue #22)
- Migration 0009 adds table `embedder_state` (active model, building model). On open: a new store, or one from before #22, uses the configured model as active. If the active model differs from the configured one, the configured model starts building. An abandoned build is dropped. `vectors::gc` then removes every other model's `.rrv` and `.rri` files, `vector` rows and `index_state` rows.
- Two model slots exist. Search (`Engine::vector_search`) always uses the active model. Each `run_jobs` re-embeds with the building model for about `vectors.reembed_budget_ms` (default 2000 ms; batch sizes come from the measured time per chunk). An optional chunk cap `vectors.reembed_budget` (default 0 = no cap) also applies.
- The swap happens when the building model's mark reaches the store's chunk high-water mark and its index has caught up. It runs in one transaction, then `gc`. Deletion and `unindex` reach both models. If the active model has left the catalogue, vector search returns an error until the swap.
- Measured on Windows, release build, corpus-10k (11,987 chunks): bge-small first embed about 26 chunks/s; re-embedding bge-small to bge-base about 10 chunks/s. Median `run_jobs` pause with bge-base is 2.15 s. Vector search p95 (k = 10, 768 dimensions) is 1.72 ms before, 1.98 ms during and 2.31 ms after the re-embed. Swap plus gc takes 2.4 ms at 12k chunks.
