# ADR-0002: SQLite as the canonical store

**Status:** Proposed

## Context
The project report requires one source of truth and no separate database per memory type. It must hold sources, spans, entities, typed edges, events, facts, three time fields, context, provenance and a job queue, with transactions across all of them.

## Decision
- Use one **SQLite** database (`memory.db`), via `rusqlite` with SQLite bundled, in WAL mode.
- Only the daemon writes to it; readers open it read-only.
- The graph is stored as relational tables (`entity`, `edge`, `evidence`) and traversed in application code (ADR-0007).
- No separate graph database.

## Consequences
- One file to back up, copy and inspect.
- Transactions across all memory types, so derived data cannot half-commit.
- Write throughput is limited to one writer. That is acceptable because the daemon batches writes (ADR-0008).
- Large graphs are traversed in memory from a compact adjacency structure loaded from SQLite, not with recursive SQL.

## Alternatives considered
- **Separate graph, document and vector databases.** Rejected: duplication and operational weight.
- **DuckDB.** Excellent for analytics, but weaker for many small transactional writes.
- **LMDB / RocksDB.** Fast key-value stores, but they would push query logic and indexing into our code.
