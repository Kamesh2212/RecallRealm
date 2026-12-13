//! Why a result ranked where it did (ADR-0006). Plain data: built by the engine, never logged.

/// A source's place in one candidate list.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ListRank {
    /// 1-based position in the list.
    pub rank: usize,
    /// The source's score in the list, aggregated from its chunks.
    pub score: f32,
}

/// Why a source is where it is in the hit list.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HitTrace {
    /// `None` when the source is not in the vector list, or the list did not run.
    pub vector: Option<ListRank>,
    /// `None` when the source is not in the BM25 list, or the list did not run.
    pub bm25: Option<ListRank>,
    /// 1-based position after fusion, before reranking.
    pub fused_rank: usize,
}
