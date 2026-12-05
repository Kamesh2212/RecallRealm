# ADR-0004: Keyword search — contentless SQLite FTS5

**Status:** Accepted (amended in review, issue #1)

## Context
BM25 is essential for names, identifiers, code symbols and rare terms. MemPalace stores each chunk's text twice: once as the document, once in the full-text content table.

The first draft chose FTS5 *external content*. Review found two problems with it:
- To remove a row from an external-content index, FTS5 needs the row's original text. After the text is deleted (ADR-0012), its index entries could no longer be removed cleanly.
- The external-content view would have to decompress source blocks inside SQL on every reindex.

## Decision
- Use **contentless FTS5 with `contentless_delete=1`** (SQLite 3.43 or later, bundled). The index stores only tokens and positions, keyed by chunk rowid. Text is stored once, in the source blocks.
- Rows are inserted by the indexing job and deleted by rowid, with no need for the original text.
- Tokeniser: `unicode61` with `remove_diacritics`, plus a trigram index only for code and identifier-heavy sources.
- Stop words are per language and optional.
- Snippets and highlights come from the source text, not from FTS5.

## Consequences
- No duplicated text, and deletion works without the original text.
- If benchmarks show FTS5 is a latency bottleneck at 1M chunks, switch to **Tantivy** behind a `KeywordIndex` trait. Tantivy is rebuildable from SQLite like every other index.
