# ADR-0001: Rust core with Python at the edges

**Status:** Accepted (issue #1)

## Context
RecallRealm must beat every comparable memory system, most of which are written in Python, on hook latency, cold start, idle RAM and throughput. Interpreter start-up plus importing a vector-database client costs more than the whole hook budget we are targeting (≤ 50 ms p95).

## Decision
- Write the core engine in **Rust**: the daemon, storage, indexing, retrieval and graph algorithms.
- Use Python only at the edges:
  - a **Python SDK** built with PyO3/maturin;
  - the **benchmark harness**;
  - model export and evaluation scripts.

## Consequences
- **Gains:** single static binaries, predictable latency with no garbage-collector pauses, low idle memory, and safe concurrency.
- **Costs:** slower iteration on ranking ideas, and a thinner ML ecosystem. Mitigations:
  - run models through ONNX Runtime rather than native Rust ML;
  - prototype new ranking ideas in the Python harness and port them once a benchmark shows they help.

## Alternatives considered
- **Python core with Rust hot paths.** Faster to prototype, but cold start and RAM would struggle to beat the Python-based systems.
- **Go.** Good concurrency, but weaker ONNX and embedding tooling, and GC pauses.
