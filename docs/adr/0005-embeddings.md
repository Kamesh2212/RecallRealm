# ADR-0005: Embeddings — ONNX Runtime, versioned, chosen by benchmark

**Status:** Proposed — model choice made in phase 1

## Context
The reference system defaults to all-MiniLM-L6-v2 (384 dimensions, English-trained). Newer small models are stronger and multilingual. Changing models later must not require downtime.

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

## Consequences
- Model upgrades are routine and safe.
- A "fast" and a "quality" profile can coexist.
- The download is one-time; offline install bundles are possible.
