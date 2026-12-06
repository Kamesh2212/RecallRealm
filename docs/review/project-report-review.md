# Review of the initial project report

**Reviewed:** "Hybrid Cognitive Memory System — Project Requirements, Design Principles, Architecture and Technical Decisions".
**Outcome:** The report's concepts are kept. The gaps below are addressed in the RecallRealm design, [../design/system-design.md](../design/system-design.md).

The report is strong on concepts:

- one canonical record with derived views;
- bounded spreading activation;
- retrieval that adapts to the query;
- separate event, recorded and valid times;
- enrichment only where it pays off.

As an engineering plan for a system that must beat MemPalace on every axis, it has gaps in five areas.

## A. The goal is not measurable

1. **No targets or baseline.** "Better in all aspects" needs fixed numbers measured on the same hardware. MemPalace publishes:
   - LongMemEval R@5: 96.6%, with no API calls
   - LoCoMo R@10: 88.9%
   - ConvoMem average recall: 92.9%
   - MemBench R@5: 80.3%

   It also enforces a 500 ms hook budget and a 100 ms wake-up budget. The report lists metrics (§14.3) but sets no targets. → Design §3 and [the scorecard](../benchmarks/scorecard.md).
2. **MemPalace is under-described.** The report's description is a simplified summary. MemPalace also has:
   - several storage backends, plus an exact-match search written in Rust;
   - hallways that already carry strength, stability and last-activation fields;
   - atomic fact supersession;
   - a diary, an event log, multi-machine sync, media search and a fact checker;
   - about 48 MCP tools and agent hooks.

   RecallRealm must match this feature set, not only the core pipeline. → Design §12.
3. **Missing benchmark families.** The report's own goals need tests for:
   - multi-hop questions;
   - current-vs-past state;
   - abstention ("I don't know");
   - contradictions;
   - context leakage;
   - scale (10k / 100k / 1M).

   → Scorecard.

## B. Retrieval quality: the biggest wins are not in the report

4. **No reranker.** A local cross-encoder over the top 30–50 candidates is usually the cheapest large quality gain. MemPalace's best published numbers use no reranker by default. → ADR-0006.
5. **The seven-signal weighted sum is fragile.** Seven uncalibrated scores with weights per query type mean many hand-tuned parameters. Replace it with:
   - Reciprocal Rank Fusion for merging candidate lists;
   - a reranker for final order;
   - hard filters for context and valid time;
   - learning-to-rank later. → ADR-0006.
6. **The activation formula floods hub nodes.** `Aⱼ(t+1) = λAⱼ(t) + Σ Aᵢwᵢⱼ` has no out-degree normalisation, so generic nodes such as "user" or the project name collect most activation. Use Personalized PageRank (push method), which has degree normalisation, a restart probability and a provable bound on work. Add a specificity penalty for hubs. → ADR-0007.
7. **The query router is not designed.** It must be rules plus a small classifier, never an LLM, with a safe default path when unsure. → Design §8.1.
8. **No packing step.** Something must choose what fits the caller's token budget. That needs diversity (MMR) and merging of adjacent spans. → Design §8.2.

## C. Data model gaps

9. **Granularity is left open, but everything depends on it.** Proposal: immutable Source → Span (byte offsets) → Chunk (span range) → derived items. Text is stored once. The keyword index reads it through FTS5 external content. MemPalace stores each chunk's text twice. → ADR-0009.
10. **Entity resolution has no method.** It needs:
    - candidate grouping;
    - string, embedding and context similarity;
    - an alias table;
    - reversible, logged merges and splits. → Design §5.2, §15.
11. **No starting ontology.** Start with about 15 relationship types and a labelled `related_to` escape hatch. → Design §5.4.
12. **Confidence has no model.** Combine extraction method, number of agreeing sources, source reliability and later confirmation. Procedures use a Beta estimate over outcomes. → Design §5.2, §10.
13. **No retention model.** Proposal: never delete for relevance. Use the ACT-R base-level activation `B = ln Σ tⱼ^(−d)` as a ranking prior only. → ADR-0011.

## D. Engineering and operations gaps

14. **No concurrent-writer model.** Many agents writing at once is normal. MemPalace's lock files and "index diverged" fallback come from this. Proposal: a single-writer daemon, thin clients over IPC, an outbox job queue in the same database. → ADR-0008.
15. **No index versioning.** Each vector records the model that made it. Changing models re-embeds in the background with no downtime. → ADR-0005.
16. **Security is only an open question.** These are requirements:
    - secret redaction at ingest;
    - memory-poisoning defence (results labelled as data);
    - real deletion via per-source keys (crypto-shredding);
    - optional encryption at rest;
    - namespaces. → ADR-0012.
17. **Content types are missing:** code (syntax-aware splitting), PDFs, images. → Design §6.
18. **No adoption path.** Users need a one-command importer for MemPalace palaces and a compatible MCP tool set. → Design §12.
19. **No explainability.** Every result needs a ranking trace and the cost of the query. → Design §8.2.

## E. Smaller points

- **Roadmap order.** The report starts with the knowledge graph. The design starts with the benchmark harness and improved default retrieval. Without them, nobody can tell whether the graph helps.
- **The extraction method was not specified.** The design uses:
  - a fast local entity model and a rule-based date parser at L1;
  - rules and small local classifiers at L2, only for chunks a cheap classifier selects (no LLM; see ADR-0010).
- **Contradiction detection** runs a small natural-language-inference model, only on facts with the same subject and relationship type.
- **No tech stack.** Added in design §13 and the ADRs.

## F. Review of the design before approval (issue #1)

A second review, of the design itself, changed these decisions. Points 9 and 16 above describe the first draft; the ADRs hold the current decisions.

| Finding | Change | ADR |
|---|---|---|
| Spans were byte offsets into raw files, but JSON transcripts store message text escaped | Sources are normalised text; "verbatim" means each message's exact content; raw file optional | 0009 |
| Re-ingesting a growing transcript would store it again each turn | Sources are append-only logs; rewrites become linked versions | 0009 |
| Content-hash IDs collided across namespaces | IDs include the namespace | 0009, 0012 |
| External-content FTS5 needs the original text to delete a row | Contentless FTS5 with `contentless_delete=1` | 0004 |
| A dictionary trained on user data keeps fragments after deletion | Dictionary choice measured; deleted text must not survive in it | 0002 |
| Vectors stored twice (f16 in SQLite and in the index) | One copy by default, in the index; f16 copy optional | 0003 |
| Filters after the vector search drop results for small namespaces | Filters applied during search; exact search for selective filters | 0003, 0006 |
| No way to detect a stale vector index | High-water mark in index and SQLite; catch up instead of rebuild | 0003 |
| The daemon was justified by writes; its idle RAM was not counted | Justified by warm models; lazy load and idle unload; RAM measured both ways | 0008 |
| Embedded engine and daemon could both write | Exclusive lock file decides the mode | 0008 |
| Per-source keys add read cost but do not protect data at rest (FTS tokens and vectors stay readable) | Deletion via `secure_delete` and removing derived rows; crypto-shredding deferred to backups/sync | 0012 |
| Equal-weight BM25 fusion hurt LoCoMo (−6.2 pts R@10) | Weighted RRF, weights tuned on the dev split | 0006 |
| Tuning and reporting on the same questions | Fixed dev/test split; test split only at release gates | scorecard |
| LongMemEval-S is too easy to separate systems | Add LongMemEval-M; report R@1 and MRR | scorecard |
| Packing choices need more than top-k recall | Budget track: evidence recall inside a fixed token budget (no LLM answerer or judge) | scorecard |
| No plan for schema upgrades | Forward-only migrations with automatic backup, `doctor` | 0002 |
