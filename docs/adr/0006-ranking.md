# ADR-0006: Ranking — weighted RRF fusion, pushed-down filters, local reranker

**Status:** Accepted (amended in review, issue #1) — default weights and reranker chosen by issue #4

## Context
The project report proposed `S = w₁V + w₂B + w₃G + w₄A + w₅T + w₆C + w₇R` with weights per query type. The seven signals have different scales, and tuning about 7 × (number of query types) weights by hand is fragile. MemPalace's default path uses no reranker.

The step 0 findings (bench/FINDINGS.md) showed that adding BM25 with equal weight helped on LongMemEval (+2 pts R@5, not significant) but hurt on LoCoMo dialog level (−6.2 pts R@10, p < 0.001). Equal-weight fusion is therefore not a safe default.

## Decision
1. **Fuse candidate lists** (vector, BM25, entity/graph, time window) with **weighted Reciprocal Rank Fusion**: `score = Σ wᵢ / (k + rankᵢ)`, k ≈ 60. Weights per list are configuration, chosen on the dev split (issue #4), never on the test split.
2. **Hard filters** for namespace, context scope, valid-time window and deletion are **pushed down into each candidate list** (FTS query, vector index predicate, ADR-0003). They are not applied after fusion, where they would silently shrink the candidate pool.
3. **Rerank** the top 30–50 with a local **cross-encoder** (ONNX, int8). It becomes the default only if it improves the dev split significantly. Small, bounded adjustments for the retention prior (ADR-0011) and time relevance come after it.
4. Once enough labelled data exists, replace the hand-set adjustments with a **learning-to-rank** model (LambdaMART class) over all signals.

## Consequences
- Few parameters to tune, and each is tuned on held-in data only.
- The reranker adds about 50–100 ms on CPU. It is skippable per query, and a "fast" profile disables it.
- Every result carries a trace: which lists it came from, its ranks, weights, filter decisions and reranker score.
