# Review of the initial project report

**Reviewed:** "Hybrid Cognitive Memory System — Project Requirements, Design Principles, Architecture and Technical Decisions".
**Outcome:** The report's concepts are kept. The gaps below are addressed in the RecallRealm design, [../design/system-design.md](../design/system-design.md).

The report is strong on concepts:

- one canonical record with derived views;
- bounded spreading activation;
- retrieval that adapts to the query;
- separate event, recorded and valid times;
- enrichment only where it pays off.

As an engineering plan for a system that must beat the reference system (MemPalace) on every axis, it has gaps in five areas.

## A. The goal is not measurable

1. **No targets or baseline.** "Better in all aspects" needs fixed numbers measured on the same hardware. The reference system publishes:
   - LongMemEval R@5: 96.6%, with no API calls
   - LoCoMo R@10: 88.9%
   - ConvoMem average recall: 92.9%
   - MemBench R@5: 80.3%

   It also enforces a 500 ms hook budget and a 100 ms wake-up budget. The report lists metrics (§14.3) but sets no targets. → Design §3 and [the scorecard](../benchmarks/scorecard.md).
2. **The reference system is under-described.** The report's description is a simplified summary. The reference system also has:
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

4. **No reranker.** A local cross-encoder over the top 30–50 candidates is usually the cheapest large quality gain. The reference system's best published numbers use no reranker by default. → ADR-0006.
5. **The seven-signal weighted sum is fragile.** Seven uncalibrated scores with weights per query type mean many hand-tuned parameters. Replace it with:
   - Reciprocal Rank Fusion for merging candidate lists;
   - a reranker for final order;
   - hard filters for context and valid time;
   - learning-to-rank later. → ADR-0006.
6. **The activation formula floods hub nodes.** `Aⱼ(t+1) = λAⱼ(t) + Σ Aᵢwᵢⱼ` has no out-degree normalisation, so generic nodes such as "user" or the project name collect most activation. Use Personalized PageRank (push method), which has degree normalisation, a restart probability and a provable bound on work. Add a specificity penalty for hubs. → ADR-0007.
7. **The query router is not designed.** It must be rules plus a small classifier, never an LLM, with a safe default path when unsure. → Design §8.1.
8. **No packing step.** Something must choose what fits the caller's token budget. That needs diversity (MMR) and merging of adjacent spans. → Design §8.2.

## C. Data model gaps

9. **Granularity is left open, but everything depends on it.** Proposal: immutable Source → Span (byte offsets) → Chunk (span range) → derived items. Text is stored once. The keyword index reads it through FTS5 external content. The reference system stores each chunk's text twice. → ADR-0009.
10. **Entity resolution has no method.** It needs:
    - candidate grouping;
    - string, embedding and context similarity;
    - an alias table;
    - reversible, logged merges and splits. → Design §5.2, §15.
11. **No starting ontology.** Start with about 15 relationship types and a labelled `related_to` escape hatch. → Design §5.4.
12. **Confidence has no model.** Combine extraction method, number of agreeing sources, source reliability and later confirmation. Procedures use a Beta estimate over outcomes. → Design §5.2, §10.
13. **No retention model.** Proposal: never delete for relevance. Use the ACT-R base-level activation `B = ln Σ tⱼ^(−d)` as a ranking prior only. → ADR-0011.

## D. Engineering and operations gaps

14. **No concurrent-writer model.** Many agents writing at once is normal. The reference system's lock files and "index diverged" fallback come from this. Proposal: a single-writer daemon, thin clients over IPC, an outbox job queue in the same database. → ADR-0008.
15. **No index versioning.** Each vector records the model that made it. Changing models re-embeds in the background with no downtime. → ADR-0005.
16. **Security is only an open question.** These are requirements:
    - secret redaction at ingest;
    - memory-poisoning defence (results labelled as data);
    - real deletion via per-source keys (crypto-shredding);
    - optional encryption at rest;
    - namespaces. → ADR-0012.
17. **Content types are missing:** code (syntax-aware splitting), PDFs, images. → Design §6.
18. **No adoption path.** Users need a one-command importer for reference-system palaces and a compatible MCP tool set. → Design §12.
19. **No explainability.** Every result needs a ranking trace and the cost of the query. → Design §8.2.

## E. Smaller points

- **Roadmap order.** The report starts with the knowledge graph. The design starts with the benchmark harness and improved default retrieval. Without them, nobody can tell whether the graph helps.
- **The extraction method was not specified.** The design uses:
  - a fast local entity model and a rule-based date parser at L1;
  - a JSON-schema-constrained local LLM at L2, only for chunks a cheap classifier selects.
- **Contradiction detection** runs a small natural-language-inference model, only on facts with the same subject and relationship type.
- **No tech stack.** Added in design §13 and the ADRs.
