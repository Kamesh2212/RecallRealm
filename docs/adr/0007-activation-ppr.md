# ADR-0007: Spreading activation — Personalized PageRank (push method)

**Status:** Proposed

## Context
The project report's activation formula `Aⱼ(t+1) = λAⱼ(t) + Σᵢ Aᵢwᵢⱼ` lacks out-degree normalisation and a restart term. Activation therefore piles up on hub nodes ("user", project names), and its cost has no clean bound.

## Decision
- Implement activation as **Personalized PageRank using the push method** (Andersen–Chung–Lang). It works over an in-memory compressed adjacency structure (CSR) of entities, events, chunks and facts, loaded from SQLite.
- **Seeds:** entities found in the query, plus the top fused candidates, weighted by rank.
- **Edge weights:** relationship-type weight × confidence × target-node specificity. Specificity is an IDF-like penalty, `log(N / degree)`, so hubs pass on less.
- **Bounds:** restart probability α (≈ 0.15–0.3), residual threshold ε, a node budget (default 2,000), and a time budget.
- Co-occurrence edges are a separate, low-weight edge type and never outrank typed, evidenced edges.
- Run only when the router asks for association, multi-hop or "why" retrieval.

## Consequences
- Work is bounded by roughly 1/(α·ε), independent of graph size.
- This is the method behind HippoRAG-style retrieval and is well studied.
- Parameters are tuned on the multi-hop benchmark, not by hand.
