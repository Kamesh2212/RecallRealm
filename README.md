# RecallRealm

A local-first memory system for people and AI agents. It combines semantic, episodic, temporal, associative, contextual and procedural memory over one store of original, word-for-word evidence.

**Status:** design phase. No code yet.

## Goal

Outperform every comparable memory system for AI (MemPalace, Mem0, Zep/Graphiti, Letta, Cognee, LangMem, Supermemory, MemOS and others) on every measurable axis:

- retrieval quality;
- latency and throughput;
- storage and memory footprint;
- capability.

It must stay lightweight, run locally, and make zero external API calls by default.

## Documents

| Document | What it is |
|---|---|
| [docs/design/system-design.md](docs/design/system-design.md) | The current design: architecture, data model, write and read paths, enrichment, retention, security, interfaces, tech stack, roadmap |
| [docs/review/project-report-review.md](docs/review/project-report-review.md) | Gaps found in the initial project report, and where the design addresses each one |
| [docs/benchmarks/scorecard.md](docs/benchmarks/scorecard.md) | Targets, competitor list and method for comparing against every comparable system |
| [docs/adr/](docs/adr/) | Architecture decision records, one per major decision |

## Architecture decisions

| ADR | Decision |
|---|---|
| [0001](docs/adr/0001-rust-core.md) | Rust core, Python at the edges |
| [0002](docs/adr/0002-sqlite-canonical-store.md) | SQLite as the single canonical store |
| [0003](docs/adr/0003-vector-index.md) | usearch vector index, rebuildable; sqlite-vec fallback |
| [0004](docs/adr/0004-keyword-search.md) | FTS5 with external content (no duplicated text) |
| [0005](docs/adr/0005-embeddings.md) | ONNX embeddings, versioned, chosen by benchmark |
| [0006](docs/adr/0006-ranking.md) | RRF fusion, hard filters, local reranker |
| [0007](docs/adr/0007-activation-ppr.md) | Spreading activation as Personalized PageRank (push) |
| [0008](docs/adr/0008-single-writer-daemon.md) | Single-writer daemon with an outbox job queue |
| [0009](docs/adr/0009-granularity.md) | Source → Span → Chunk → derived items |
| [0010](docs/adr/0010-extraction.md) | Local extraction first; LLM only for selected chunks |
| [0011](docs/adr/0011-retention.md) | Retention as a ranking prior, never deletion |
| [0012](docs/adr/0012-security.md) | Redaction, poisoning defence, crypto-shredding, namespaces |

All ADRs are **Proposed** until reviewed.
