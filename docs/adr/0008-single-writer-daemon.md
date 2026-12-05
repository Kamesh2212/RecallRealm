# ADR-0008: Single-writer daemon with an outbox job queue

**Status:** Proposed

## Context
Several agents, hooks and MCP clients write at the same time. In the reference system this causes lock files, a vector index that drifts from metadata, and BM25-only fallbacks.

## Decision
- One long-running **daemon** per store owns all writes.
- Clients (MCP server, CLI, hooks, SDK) talk to it over a named pipe (Windows) or a Unix socket. If no daemon is running, the first client starts it.
- **Synchronous path:** redact, normalise, then append the source and spans and **enqueue jobs in the same transaction** (transactional outbox). Then return.
- **Background workers** take jobs (embed, index, extract, enrich). Jobs are idempotent, keyed by content hash, and retried with backoff.
- Readers may open SQLite read-only directly for the lowest-latency queries.

## Consequences
- No lost writes, no duplicated work, no index divergence after a crash.
- The hook path is one IPC round-trip plus one small transaction (target ≤ 10 ms).
- Restarting the daemon or upgrading it is safe because the queue is persistent.
