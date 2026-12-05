# ADR-0008: Single-writer engine, daemon for warm models, outbox job queue

**Status:** Accepted (amended in review, issue #1)

## Context
Several agents, hooks and MCP clients write at the same time. In MemPalace this causes lock files, a vector index that drifts from metadata, and BM25-only fallbacks.

Review corrected the reason for a resident process. SQLite in WAL mode already handles writers that take turns, so writes alone do not need a daemon. What does need one is latency: loading the ONNX models and the vector index takes seconds, and the hook budget is 50 ms. A resident process also costs idle RAM, which the scorecard measures.

## Decision
- **One engine owns a store at a time,** enforced by an exclusive lock file next to `memory.db`. The engine runs in one of two modes:
  - **Embedded:** the engine runs inside the caller's process (Python SDK, benchmark harness, CLI one-off commands). It takes the lock.
  - **Daemon:** a long-running process takes the lock and serves clients (MCP server, hooks, CLI) over a named pipe (Windows) or a Unix socket. If no daemon is running, the first client starts it.
  - A daemon refuses to start while an embedded engine holds the lock, and an embedded open fails while a daemon holds it; clients then connect to the daemon instead.
- **Models load lazily and unload after an idle timeout** (configurable). The daemon's idle footprint without models is small; the scorecard reports idle RAM with models loaded and unloaded.
- **Synchronous path:** redact, normalise, then append the source and spans and **enqueue jobs in the same transaction** (transactional outbox). Then return.
- **Background workers** take jobs (embed, index, extract, enrich). Jobs are idempotent, keyed by content hash, and retried with backoff.
- **Without a running engine,** a client may open SQLite read-only and run keyword search directly. Vector search needs the query embedded, so it goes through the engine.

## Consequences
- No lost writes, no duplicated work, no index divergence after a crash.
- The hook path is one IPC round-trip plus one small transaction (target ≤ 10 ms).
- Restarting the daemon or upgrading it is safe because the queue is persistent.
- The first query after a model unload pays the model load time; the idle timeout trades that against idle RAM.
