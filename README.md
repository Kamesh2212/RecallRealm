# RecallRealm

A local-first memory system for people and AI agents. It combines semantic, episodic, temporal, associative, contextual and procedural memory over one store of original, word-for-word evidence.

**Status:** design approved ([#1](https://github.com/Kamesh2212/RecallRealm/issues/1)) and benchmark harness ([bench/](bench/)) in place. Built and merged in the engine (`rr-core`):

- canonical SQLite store and migrations ([#8](https://github.com/Kamesh2212/RecallRealm/issues/8), [#10](https://github.com/Kamesh2212/RecallRealm/issues/10)); normalisers ([#11](https://github.com/Kamesh2212/RecallRealm/issues/11)); chunker ([#12](https://github.com/Kamesh2212/RecallRealm/issues/12));
- ingest ([#13](https://github.com/Kamesh2212/RecallRealm/issues/13), [PR #42](https://github.com/Kamesh2212/RecallRealm/pull/42)); redaction ([#14](https://github.com/Kamesh2212/RecallRealm/issues/14), [PR #43](https://github.com/Kamesh2212/RecallRealm/pull/43)); job runner ([#16](https://github.com/Kamesh2212/RecallRealm/issues/16), [PR #44](https://github.com/Kamesh2212/RecallRealm/pull/44));
- ONNX embedder and model catalogue ([#17](https://github.com/Kamesh2212/RecallRealm/issues/17), [PR #47](https://github.com/Kamesh2212/RecallRealm/pull/47)); vector storage ([#18](https://github.com/Kamesh2212/RecallRealm/issues/18), [PR #48](https://github.com/Kamesh2212/RecallRealm/pull/48));
- keyword index ([#19](https://github.com/Kamesh2212/RecallRealm/issues/19), [PR #45](https://github.com/Kamesh2212/RecallRealm/pull/45); scale fix [PR #50](https://github.com/Kamesh2212/RecallRealm/pull/50)); exact vector search ([#20](https://github.com/Kamesh2212/RecallRealm/issues/20), [PR #49](https://github.com/Kamesh2212/RecallRealm/pull/49));
- HNSW vector index ([#21](https://github.com/Kamesh2212/RecallRealm/issues/21), [PR #52](https://github.com/Kamesh2212/RecallRealm/pull/52));
- real deletion ([#15](https://github.com/Kamesh2212/RecallRealm/issues/15), [PR #51](https://github.com/Kamesh2212/RecallRealm/pull/51));
- re-embedding on model change ([#22](https://github.com/Kamesh2212/RecallRealm/issues/22), [PR #53](https://github.com/Kamesh2212/RecallRealm/pull/53)).

Remaining engine work is planned in issues #2–#31.

## Goal

Outperform MemPalace, the main competitor, on every measurable axis, **without any LLM**:

- retrieval quality;
- latency and throughput;
- storage and memory footprint;
- capability.

It must stay lightweight and run locally with zero external API calls. Like MemPalace, it uses no generative language model anywhere; the only models are small local encoders (embedder, reranker, entity tagger). LLM-based memory systems (Mem0, Zep/Graphiti, Letta and similar) are out of scope.

## Building

The engine is a Rust workspace: `crates/rr-core` (library) and `crates/rr-py` (Python binding,
`import recallrealm`). CI runs fmt, clippy, tests and a maturin build on Windows, Linux and macOS.

```
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
maturin build --release -m crates/rr-py/Cargo.toml
```

## Documents

| Document | What it is |
|---|---|
| [docs/design/system-design.md](docs/design/system-design.md) | The current design: architecture, data model, write and read paths, enrichment, retention, security, interfaces, tech stack, roadmap |
| [docs/review/project-report-review.md](docs/review/project-report-review.md) | Gaps found in the initial project report, and where the design addresses each one |
| [docs/benchmarks/scorecard.md](docs/benchmarks/scorecard.md) | Targets and method for comparing against MemPalace |
| [docs/adr/](docs/adr/) | Architecture decision records, one per major decision |
| [bench/](bench/) | Benchmark harness (rrbench) and step 0 findings |

## Architecture decisions

| ADR | Decision |
|---|---|
| [0001](docs/adr/0001-rust-core.md) | Rust core, Python at the edges |
| [0002](docs/adr/0002-sqlite-canonical-store.md) | SQLite as the single canonical store |
| [0003](docs/adr/0003-vector-index.md) | usearch vector index: one vector copy, filtered search, catch-up; exact fallback |
| [0004](docs/adr/0004-keyword-search.md) | Contentless FTS5 (no duplicated text, deletable) |
| [0005](docs/adr/0005-embeddings.md) | ONNX embeddings, versioned, chosen by benchmark |
| [0006](docs/adr/0006-ranking.md) | Weighted RRF, pushed-down filters, local reranker |
| [0007](docs/adr/0007-activation-ppr.md) | Spreading activation as Personalized PageRank (push) |
| [0008](docs/adr/0008-single-writer-daemon.md) | One engine per store (embedded or daemon), lazy models, outbox jobs |
| [0009](docs/adr/0009-granularity.md) | Normalised-text sources as append-only logs → Span → Chunk → derived items |
| [0010](docs/adr/0010-extraction.md) | Extraction with local encoders and rules; no LLM |
| [0011](docs/adr/0011-retention.md) | Retention as a ranking prior, never deletion |
| [0012](docs/adr/0012-security.md) | Redaction, poisoning defence, real deletion via secure_delete, namespaces |

ADRs 0001–0006, 0008, 0009 and 0012 are **Accepted** (amended in review, issue #1). ADRs 0007, 0010 and 0011 belong to later phases and stay **Proposed**.

## License

MIT, see [LICENSE](LICENSE).
