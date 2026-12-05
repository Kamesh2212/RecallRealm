# ADR-0002: SQLite as the canonical store

**Status:** Accepted (amended in review, issue #1)

## Context
The project report requires one source of truth and no separate database per memory type. It must hold sources, spans, entities, typed edges, events, facts, three time fields, context, provenance and a job queue, with transactions across all of them.

## Decision
- Use one **SQLite** database (`memory.db`), via `rusqlite` with SQLite bundled, in WAL mode.
- Only one process writes to it at a time (ADR-0008). Other processes may open it read-only.
- The graph is stored as relational tables (`entity`, `edge`, `evidence`) and traversed in application code (ADR-0007).
- No separate graph database.
- **Source text is stored once, losslessly compressed in small blocks.** The stored text is the source's normalised text (ADR-0009). It is split into independent zstd frames of about 4–16 KB on UTF-8 boundaries (`source_block(source_id, seq, byte_start, byte_end, zstd_blob)`). `source.sha256` is the hash of the normalised text and is checked on full reads; each block carries its own checksum for partial reads. A chunk read decompresses only the one or two blocks it overlaps.
- **Compression dictionary.** A dictionary trained on user data contains fragments of that data and would survive deletion. The choice between no dictionary, a dictionary trained on public data, and a per-namespace dictionary that is rebuilt after deletions is made by measurement (issue #30). Whatever is chosen, deleted text must not survive in any dictionary.
- `PRAGMA secure_delete=ON`, so deleted rows are overwritten in the file (ADR-0012).
- Schema changes use forward-only migrations, with an automatic backup copy taken before each migration.

## Consequences
- One file to back up, copy and inspect.
- Transactions across all memory types, so derived data cannot half-commit.
- Write throughput is limited to one writer. That is acceptable because writes are batched (ADR-0008).
- Decompression is lossless: every read returns the exact stored text. Chunks, spans and the keyword index refer to this text by offset; they never copy it.
- `secure_delete` makes deletes slightly slower; the cost is measured on the scorecard.
- Large graphs are traversed in memory from a compact adjacency structure loaded from SQLite, not with recursive SQL.

## Alternatives considered
- **Separate graph, document and vector databases.** Rejected: duplication and operational weight.
- **DuckDB.** Excellent for analytics, but weaker for many small transactional writes.
- **LMDB / RocksDB.** Fast key-value stores, but they would push query logic and indexing into our code.
