# ADR-0006: Ranking — RRF fusion, hard filters, local reranker

**Status:** Proposed

## Context
The project report proposed `S = w₁V + w₂B + w₃G + w₄A + w₅T + w₆C + w₇R` with weights per query type. The seven signals have different scales, and tuning about 7 × (number of query types) weights by hand is fragile. The reference system's default path uses no reranker.

## Decision
1. **Fuse candidate lists** (vector, BM25, entity/graph, time window) with **Reciprocal Rank Fusion**: `score = Σ 1 / (k + rankᵢ)`, k ≈ 60. It needs no score calibration.
2. Apply **hard filters**, not score terms, for namespace, context scope, valid-time window and deletion.
3. **Rerank** the top 30–50 with a local **cross-encoder** (ONNX, int8). Add small, bounded adjustments for the retention prior (ADR-0011) and time relevance.
4. Once enough labelled data exists, replace the hand-set adjustments with a **learning-to-rank** model (LambdaMART class) over all signals.

## Consequences
- Far fewer parameters to tune.
- The reranker adds about 50–100 ms on CPU. It is skippable per query, and a "fast" profile disables it.
- Every result carries a trace: which lists it came from, its ranks, filter decisions and reranker score.
