# ADR-0011: Retention — a ranking prior, never deletion

**Status:** Proposed

## Context
The project report asks whether forgetting means deletion, archival, lower priority or consolidation. Deleting for relevance breaks the verbatim-evidence principle.

## Decision
- Never delete for relevance. Only the user deletes (ADR-0012).
- Rank with **ACT-R base-level activation**: `B = ln Σⱼ tⱼ^(−d)`, where tⱼ is the time since the j-th use and d ≈ 0.5.
- A "use" is a retrieval that the caller actually used, recorded in the `usage` table.
- B enters ranking as a small, bounded adjustment after reranking (ADR-0006). It never acts as a filter.
- Consolidation (L3) adds derived index nodes for recurring facts. Those nodes point to evidence and never replace it.

## Consequences
- Recency, frequency and spacing are all captured with no decay job.
- Old memories stay fully retrievable whenever the query is specific enough.
