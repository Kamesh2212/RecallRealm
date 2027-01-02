# ADR-0004: Keyword search — contentless SQLite FTS5

**Status:** Accepted (amended in review, issue #1); implemented by #19

## Context
BM25 is essential for names, identifiers, code symbols and rare terms. MemPalace stores each chunk's text twice: once as the document, once in the full-text content table.

The first draft chose FTS5 *external content*. Review found two problems with it:
- To remove a row from an external-content index, FTS5 needs the row's original text. After the text is deleted (ADR-0012), its index entries could no longer be removed cleanly.
- The external-content view would have to decompress source blocks inside SQL on every reindex.

## Decision
- Use **contentless FTS5** (SQLite 3.43 or later, bundled). The index stores only tokens and positions, keyed by chunk rowid. Text is stored once, in the source blocks.
- Rows are inserted by the indexing job. Since migration 0012 (#29 F) the tables are plain contentless with FTS5 `secure-delete`, not `contentless_delete=1`; a row is deleted with the exact body that was indexed, which the engine rebuilds from the stored text (see Notes).
- Tokeniser: `unicode61` with `remove_diacritics`, plus a trigram index only for code and identifier-heavy sources.
- Stop words are per language and optional.
- Snippets and highlights come from the source text, not from FTS5.

## Consequences
- No duplicated text, and deletion works without the original text.
- If benchmarks show FTS5 is a latency bottleneck at 1M chunks, switch to **Tantivy** behind a `KeywordIndex` trait. Tantivy is rebuildable from SQLite like every other index.

## Implementation notes (issue #19, scale fix in #50)
- Parity: keyword search uses two contentless FTS5 tables, `kw` and `kw_code`. On LoCoMo (1,986 questions) rankings are identical to the Python recipe's BM25, with a maximum score difference of 7e-15.
- A search reads the FTS5 postings alone (`kw_instance` by term) and groups occurrences into (chunk, term frequency) in Rust. Each chunk's namespace and lengths come from `keyword::DocTable`, an in-memory copy of `kw_doc` that the engine keeps between searches (`Engine::keyword_search`). It loads the rows added since its last refresh (`kw_doc.seq`) and everything again after a removal (`kw_gen.removed`). Scores go into a dense accumulator by rowid.
- Synthetic worst case (100k chunks in one namespace, 400-word Zipf vocabulary, so every query term hits a large share of chunks), measured with the bench grid running alongside: p50 31 → 10.5 ms and p95 70 → 36 ms. Reading the postings alone takes p95 19 ms under the same load, so FTS5's per-occurrence `fts5vocab` read is now most of the cost. LoCoMo parity is unchanged (identical rankings, max score difference 7e-15).
- If #23 measures this as the bottleneck at 1M chunks, the next step is the Tantivy (or in-memory postings) path above. An in-memory postings prototype ran these queries at p95 0.12 ms at 100k.

## Implementation note (issue #29 part B2: postings file)
At 1M chunks the FTS5 read cost p95 150 to 365 ms: the engine stepped one `kw_instance` row per word occurrence (about 85 to 100 ns each, up to 1.7M rows per query). The fix is a derived file, `keyword.rrk` (`crates/rr-core/src/postings.rs`), not Tantivy.
- **File.** Per term (sorted by bytes), per namespace: (rowid delta, tf) varints, a checksum per section and per term directory. Terms sit in blocks of 64; only each block's first term is in memory, so a lookup is one block read plus the byte ranges needed (positioned reads, no mmap, no `unsafe`). Stop words are not in the file. 160 MB at 1M chunks (380k terms), 19.7 MB at 100k.
- **FTS5 stays the source of truth.** The header records `seq` and `kw_gen.removed` of the snapshot it was built in (one read transaction); the table `keyword_postings` (migration 0011, not `index_state`, whose rows `doctor` reads as chunk marks) holds the same `seq` and a random token. The file is used only when both agree. Missing, corrupt, truncated, other version or out of step: FTS5 answers (same results, slower) and the next `run_jobs` rebuilds it. It never fails a search or an open.
- **Tail.** Chunks indexed after the file (`kw_doc.seq > seq`) are tokenised into memory by `DocTable::prepare_postings` and merged in. Over `keyword.postings_tail_max` (default 2% of indexed chunks, 2,000 to 10,000) the file is not used until `run_jobs` rebuilds it.
- **Exactness.** Same formula, same per-chunk accumulator, additions in the same term order, so scores are bit-identical to the FTS5 path (`postings_match_fts_after_random_changes` compares `f64::to_bits`, with filters and ties). A removed or replaced chunk is hidden by the existing `doc_rows[rowid].ns` check (rowids are never reused); while `kw_gen.removed` equals the header's, nothing was removed, so the check and the per-term count are skipped and a section's count is the document frequency. `accept` is asked only about chunks that would enter the top k, which a bounded heap selects.
- **Build** at the end of `run_jobs` once the store has `keyword.postings_min` (20,000) chunks: stream `kw_instance` to a temp file, fsync, rename, then store the mark. A failure before the rename leaves the old file or none; between rename and mark leaves a file the mark does not match, which is ignored.
- **Delete.** `Engine::delete` removes the file, its temp file and its mark (as for the `.rri`); searches use FTS5 until the next `run_jobs` rebuilds it. A crash before that is finished by the removal pass at open. A purge-by-rewrite was tried first: it cost +4.6 s per delete at 100k and +64 s at 1M, for no benefit over a rebuild.
- **Why not Tantivy** (the fallback named above): its deletes are tombstones until a merge (against "deletion removes every trace"), its quantised lengths break bit-identical BM25, and it is a large dependency.
- Numbers: FINDINGS "Scale", "Keyword postings file (#29 part B2)". Possible saving for #30 (not tried): the file only needs per-chunk term counts, so a counts-only FTS5 (`detail=column`) would shrink the store, but the fallback and the rebuild read `kw_instance`, which needs positions.

## Notes: fast delete (#29 part F)
- **Why.** `contentless_delete=1` only tombstones a row, so every delete ran `optimize` (a rewrite of the whole index: 0.6 s at 100k, 8.5 s at 1M) to erase the words. Migration 0012 recreates `kw` and `kw_code` as plain contentless tables and sets `INSERT INTO kw(kw, rank) VALUES ('secure-delete', 1)` (persistent): a delete zeroes the postings it removes in place, in 94-123 ms for 15 chunks at 943k chunks.
- **Delete needs the indexed text.** `keyword::unindex_chunk` rebuilds the body from the chunk's stored text with the same code as `index_chunk` (`indexed_text`), and fails without deleting if the token count differs from `kw_doc.len` (wrong tokens would corrupt the index). `kw_code` is given the raw text, for code sources.
- **Replaced chunks.** An append deletes the `chunk` row before its `unindex` job runs, so the same transaction stores `(chunk, source_id, start, end)` in `chunk_unindex`; the job reads the range from there and removes the row. An append only extends the text, so the old range reads the same bytes (`churn_keeps_the_index_sound_and_equal_to_a_fresh_one`).
- **Separators.** The FTS5 b-tree index `kw_idx` keeps the shortest prefix that tells a leaf's first term from the last of the leaf before it, and secure-delete leaves it. `delete::scrub` looks up the 8-byte-or-longer prefixes of the deleted words there; if one is present and no live word starts with it, it runs `optimize` for that delete. 8 bytes is the window the leak tests scan for. After a crash the words are unknown, so the recovery pass always runs `optimize`.
- **Reliance on the bundled SQLite.** Integrity and postings equal to a fresh index were checked with the engine's SQLite 3.53.2; Python's 3.43.1 reported corruption in one run of the same kind. Keep the tests.
- **Migration.** Empties `kw_doc` / `kw_stat`, drops the queued `index` and `unindex` jobs, queues an `index` job for every chunk that was indexed or waiting, and clears `keyword_postings` so the postings file is stale. Search is incomplete until `run_jobs` has finished.
