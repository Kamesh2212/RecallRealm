# ADR-0005: Embeddings — ONNX Runtime, versioned, chosen by benchmark

**Status:** Accepted (issue #1) — model choice made by issues #4 and #17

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
