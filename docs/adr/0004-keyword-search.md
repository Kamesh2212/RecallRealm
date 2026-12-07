# ADR-0004: Keyword search — contentless SQLite FTS5

**Status:** Accepted (amended in review, issue #1); implemented by #19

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

## Implementation notes (issue #19, scale fix in #50)
- A search reads the FTS5 postings alone (`kw_instance` by term) and groups occurrences into (chunk, term frequency) in Rust. Each chunk's namespace and lengths come from `keyword::DocTable`, an in-memory copy of `kw_doc` that the engine keeps between searches (`Engine::keyword_search`). It loads the rows added since its last refresh (`kw_doc.seq`) and everything again after a removal (`kw_gen.removed`). Scores go into a dense accumulator by rowid.
- Synthetic worst case (100k chunks in one namespace, 400-word Zipf vocabulary, so every query term hits a large share of chunks), measured with the bench grid running alongside: p50 31 → 10.5 ms and p95 70 → 36 ms. Reading the postings alone takes p95 19 ms under the same load, so FTS5's per-occurrence `fts5vocab` read is now most of the cost. LoCoMo parity is unchanged (identical rankings, max score difference 7e-15).
- If #23 measures this as the bottleneck at 1M chunks, the next step is the Tantivy (or in-memory postings) path above. An in-memory postings prototype ran these queries at p95 0.12 ms at 100k.

## Implementation notes (issue #19, parity)
- Keyword search uses two contentless FTS5 tables, `kw` and `kw_code`. Rankings match the Python recipe's BM25 on LoCoMo (1,986 questions): identical rankings, maximum score difference 7e-15.
- Open question: if #23 shows keyword search is the bottleneck at 1M chunks, the next step is in-memory postings or Tantivy (the prototype ran at p95 0.12 ms at 100k).
