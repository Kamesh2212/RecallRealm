# ADR-0004: Keyword search — SQLite FTS5 with external content

**Status:** Proposed

## Context
BM25 is essential for names, identifiers, code symbols and rare terms. The reference system stores each chunk's text twice: once as the document, once in the full-text content table.

## Decision
- Use **SQLite FTS5 with `content=` (external content)**, reading chunk text through a view over sources and spans. Text is stored once.
- Tokeniser: `unicode61` with `remove_diacritics`, plus a trigram index only for code and identifier-heavy sources.
- Stop words are per language and optional.

## Consequences
- No duplicated text; keyword indexing stays in the same transaction as writes.
- If phase-1 benchmarks show FTS5 is a latency bottleneck at 1M chunks, switch to **Tantivy** behind a `KeywordIndex` trait. Tantivy is rebuildable from SQLite like every other index.
