# ADR-0002: SQLite as the canonical store

**Status:** Proposed

## Context
The project report requires one source of truth and no separate database per memory type. It must hold sources, spans, entities, typed edges, events, facts, three time fields, context, provenance and a job queue, with transactions across all of them.

## Decision
- Use one **SQLite** database (`memory.db`), via `rusqlite` with SQLite bundled, in WAL mode.
- Only the daemon writes to it; readers open it read-only.
- The graph is stored as relational tables (`entity`, `edge`, `evidence`) and traversed in application code (ADR-0007).
- No separate graph database.
- **Source text is stored verbatim, losslessly compressed in small blocks.** Each source is split into independent zstd frames of about 4–16 KB (`source_block(source_id, seq, byte_start, byte_end, zstd_blob)`), compressed with a dictionary trained on the user's own data so small blocks still compress well. `source.sha256` is the hash of the original bytes and is checked on read. A chunk read decompresses only the one or two blocks it overlaps, so reading a chunk costs microseconds, not a whole-transcript decompression. Per-source encryption (ADR-0012) is applied per block.

## Consequences
- One file to back up, copy and inspect.
- Transactions across all memory types, so derived data cannot half-commit.
- Write throughput is limited to one writer. That is acceptable because the daemon batches writes (ADR-0008).
- Decompression is lossless: every read returns the exact original bytes. Chunks, spans and the FTS index are offsets into this text, never copies.
- Large graphs are traversed in memory from a compact adjacency structure loaded from SQLite, not with recursive SQL.

## Alternatives considered
- **Separate graph, document and vector databases.** Rejected: duplication and operational weight.
- **DuckDB.** Excellent for analytics, but weaker for many small transactional writes.
- **LMDB / RocksDB.** Fast key-value stores, but they would push query logic and indexing into our code.
