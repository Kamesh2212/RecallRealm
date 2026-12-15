//! Why a result ranked where it did (ADR-0006). Plain data: built by the engine, never logged.

use crate::config::{Aggregation, Profile};
use crate::filter::SearchFilter;
pub use crate::vectors::Route;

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

/// Why a passage is in the packed result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PassageTrace {
    /// The trace of the passage's source.
    pub hit: HitTrace,
    /// 1-based place of the source in the final hit list.
    pub source_rank: usize,
    /// 1-based place of the best member chunk in the fused chunk lists.
    pub chunk_rank: usize,
    /// Chunks merged into the passage.
    pub chunks: usize,
}

/// Why a part of a search did not run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Off {
    /// The list's weight is 0.
    ZeroWeight,
    /// No model is configured for it.
    NoModel,
    /// The effective profile is `fast`.
    FastProfile,
    /// `retrieval.rerank_depth` is 0.
    ZeroDepth,
    /// There was nothing to search or rerank: `k = 0`, a blank query, an unknown namespace or
    /// no candidates.
    NothingToRank,
    /// It was tried and failed (a model that cannot load, a damaged vector file), or it is
    /// waiting out `models.retry_secs` after failing; the search answered without it.
    Unavailable,
}

/// Whether a part of a search ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// It ran.
    Ran,
    /// It did not, and why.
    Off(Off),
}

/// Wall-clock milliseconds per stage; 0 for a stage that did not run.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StageMs {
    /// Embedding the query.
    pub encode: f32,
    /// Bringing the filter table up to date and counting the chunks inside the filter.
    pub filter: f32,
    /// The vector search.
    pub vector: f32,
    /// The BM25 search.
    pub bm25: f32,
    /// Mapping chunks to sources, aggregating and fusing.
    pub fuse: f32,
    /// Reading the passages to rerank and scoring them.
    pub rerank: f32,
    /// Packing into the token budget ([`crate::Engine::pack`] only).
    pub pack: f32,
    /// The whole call.
    pub total: f32,
}

/// How one search was answered.
#[derive(Debug, Clone, PartialEq)]
pub struct QueryTrace {
    /// Weight of the vector list in fusion.
    pub w_vector: f32,
    /// Weight of the BM25 list in fusion.
    pub w_bm25: f32,
    /// The RRF constant.
    pub rrf_k: f32,
    /// How chunk scores made a source's score.
    pub aggregation: Aggregation,
    /// The profile in effect (the per-search override, else the configured one).
    pub profile: Profile,
    /// The time windows the evidence had to fall in.
    pub filter: SearchFilter,
    /// Chunks inside the namespace and filter; counted only when the vector list ran.
    pub eligible_chunks: Option<usize>,
    /// Chunks in the vector candidate list.
    pub vector_candidates: usize,
    /// Chunks in the BM25 candidate list.
    pub bm25_candidates: usize,
    /// The vector list.
    pub vector: Stage,
    /// The BM25 list.
    pub bm25: Stage,
    /// Reranking.
    pub rerank: Stage,
    /// Time taken.
    pub ms: StageMs,
    /// One entry per stage that failed, `"<stage>: <error text>"`. Model and path text only:
    /// never the query or stored text.
    pub notes: Vec<String>,
    /// Which route answered the vector list; `None` when it did not run.
    pub vector_route: Option<Route>,
    /// Chunks the vector list cannot see because the active model's vectors are behind (0 when
    /// current).
    pub vector_stale: usize,
}
