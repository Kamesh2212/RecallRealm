//! Engine configuration: every tunable of the retrieval recipe (issue #4), with defaults.
//!
//! Serialised as JSON, so the harness and the Python binding can pass partial overrides;
//! missing fields keep their defaults and unknown fields are refused (a typo must not be
//! silently ignored in an experiment).

use serde::{Deserialize, Serialize};

use crate::error::Result;

/// Complete engine configuration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// How sources are cut into chunks.
    pub chunking: Chunking,
    /// Models used for embedding and reranking.
    pub models: Models,
    /// Candidate lists, fusion and reranking.
    pub retrieval: Retrieval,
    /// Secret redaction at ingest.
    pub redaction: Redaction,
    /// BM25 keyword scoring.
    pub keyword: Keyword,
    /// Where vectors are kept.
    pub vectors: VectorStorage,
}

/// Vector storage (ADR-0003). The vector file next to the store is always kept.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VectorStorage {
    /// Also keep an f16 copy in SQLite, so a lost vector file is rebuilt without the model.
    pub sqlite_copy: bool,
    /// Fewest live vectors for which the HNSW index is built and used (below it, exact search
    /// is fast enough and there is no index file).
    pub hnsw_min: usize,
    /// A filter that accepts at most this many chunks is answered by exact search: the scan is
    /// parallel and takes about as long as the HNSW search up to here, with no recall loss.
    pub exact_max: usize,
    /// A filter keeping less than this share of the live vectors is answered by exact search,
    /// however many it accepts: the HNSW walk then passes so many rejected chunks that it needs
    /// a longer list than it is worth (1M vectors).
    pub exact_share: f64,
    /// Most threads an exact scan uses (0: up to 8, as many as the machine has). Small stores
    /// use one.
    pub search_threads: usize,
    /// Candidates the HNSW search asks for per result wanted, before f16 rescoring.
    pub hnsw_oversample: usize,
    /// Save the HNSW index after this many unsaved additions (and on close).
    pub hnsw_save_every: usize,
    /// After `models.embedder` changes, how long one `run_jobs` call may spend re-embedding with
    /// the new model, in milliseconds, while search keeps using the old one (0: no limit). The
    /// build stops after the batch in which the time runs out, so a call takes about this long
    /// plus one batch, whatever the model's speed.
    pub reembed_budget_ms: u64,
    /// Optional cap on the chunks one `run_jobs` call re-embeds, on top of the time budget
    /// (0: no cap).
    pub reembed_budget: usize,
}

impl Default for VectorStorage {
    fn default() -> Self {
        Self {
            sqlite_copy: false,
            hnsw_min: 20_000,
            exact_max: 250_000,
            exact_share: 0.4,
            search_threads: 0,
            hnsw_oversample: 8,
            hnsw_save_every: 10_000,
            reembed_budget_ms: 2000,
            reembed_budget: 0,
        }
    }
}

/// BM25 settings (ADR-0004). The defaults match the reference recipe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Keyword {
    /// Term-frequency saturation.
    pub k1: f64,
    /// Length normalisation, 0 (none) to 1 (full).
    pub b: f64,
    /// Leave common English function words out of queries and document lengths.
    pub stop_words: bool,
    /// Keep the postings in their own file (`keyword.rrk`) once the store has this many indexed
    /// chunks; 0 never builds it. Searches use FTS5 until then (#29).
    pub postings_min: u64,
    /// Most chunks indexed since the postings file was built that searches may hold in memory
    /// before it is rebuilt. 0 = 2% of the indexed chunks, between 2,000 and 10,000.
    pub postings_tail_max: usize,
}

impl Default for Keyword {
    fn default() -> Self {
        Self {
            k1: 1.2,
            b: 0.75,
            stop_words: true,
            postings_min: 20_000,
            postings_tail_max: 0,
        }
    }
}

/// Secret redaction settings (ADR-0012).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Redaction {
    /// Mask secrets before anything is stored.
    pub enabled: bool,
    /// Also keep each original secret in the store, so redaction can be reversed.
    pub keep_originals: bool,
}

impl Default for Redaction {
    fn default() -> Self {
        Self {
            enabled: true,
            keep_originals: false,
        }
    }
}

/// Chunking settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Chunking {
    /// Target chunk size in characters; chunks break on span (turn) boundaries.
    pub max_chars: usize,
    /// Prepend the source date and named speakers to each chunk before embedding.
    pub headers: bool,
    /// Pieces from the end of a chunk repeated at the start of the next (0 = none).
    pub overlap: usize,
}

impl Chunking {
    /// The chunker these settings describe.
    pub fn chunker(&self) -> crate::chunk::Chunker {
        crate::chunk::Chunker {
            max: self.max_chars,
            overlap: self.overlap,
            measure: crate::chunk::Chars,
        }
    }
}

/// Model choices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Models {
    /// Embedding model name; `None` disables the vector list.
    pub embedder: Option<String>,
    /// Cross-encoder reranker; `None` disables reranking. Default `ms-minilm` (int8): on the dev
    /// split it adds 9-10 points of LoCoMo R@10 and leaves LongMemEval-S R@5 unchanged (#25).
    pub reranker: Option<String>,
    /// Unload models after this many idle seconds (ADR-0008); 0 keeps them loaded.
    pub idle_unload_secs: u64,
    /// After a model fails to load or run, search does not call it again for this many seconds
    /// (it answers without it); 0 retries on every search. Embedder and reranker back off
    /// separately.
    pub retry_secs: u64,
    /// Models directory; `None` uses `RR_MODELS_DIR` or the per-user default
    /// ([`crate::models::models_dir`]).
    pub dir: Option<String>,
    /// Fetch a missing model from its pinned revision on first use. Off: models must be
    /// installed offline first.
    pub download: bool,
    /// ONNX Runtime intra-op threads per model; 0 lets the runtime choose.
    pub threads: usize,
}

/// How a document's score is built from its chunk scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Aggregation {
    /// Best chunk.
    Max,
    /// Mean of the best two chunks.
    Top2,
}

/// How much work a search does (ADR-0006 §3).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
    /// Fused lists, then the cross-encoder reranker over the head (when one is configured).
    #[default]
    Quality,
    /// Fused lists only: the reranker is skipped.
    Fast,
}

/// Retrieval settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Retrieval {
    /// Candidates taken from each list.
    pub pool: usize,
    /// Chunks each list fetches before aggregation; must cover `pool` sources.
    pub chunk_candidates: usize,
    /// RRF constant k in `w / (k + rank)`.
    pub rrf_k: f32,
    /// Weight of the vector list.
    pub w_vector: f32,
    /// Weight of the BM25 list; 0 turns it off.
    pub w_bm25: f32,
    /// Chunk-to-document score aggregation.
    pub aggregation: Aggregation,
    /// How many fused sources the reranker rescores (with `profile` `quality` and a
    /// `models.reranker`); 0 turns reranking off. Default 100: at `pool` 50 that is the whole
    /// fused list, and it beat 50, 30 and 20 on LoCoMo dev (#25).
    pub rerank_depth: usize,
    /// Tokens per (query, passage) pair the reranker reads, cut longest side first (the passage;
    /// the query only if longer than half the cap). 0 keeps the model's maximum (512 for
    /// `ms-minilm`). Default 256: no measurable loss on either dev set (#25), and it bounds the
    /// cost of a long chunk.
    pub rerank_max_tokens: usize,
    /// Tokens the reranker reads per search, special tokens included, after the
    /// `rerank_max_tokens` cut: sources are scored in fused order until their pairs would pass
    /// it, but never fewer than the first 10; the rest keep their fused order. 0 is no budget;
    /// `rerank_depth` still caps the count. Default 3500, which bounds rerank time (#29).
    /// Unlike `budget_tokens`, it has nothing to do with packing.
    pub rerank_budget_tokens: usize,
    /// Default retrieval profile; a search can override it ([`crate::engine::SearchOptions`]).
    pub profile: Profile,
    /// Token budget of [`crate::engine::Engine::pack`] when the call sets none; a passage's
    /// tokens are `ceil(chars / 4)`.
    pub budget_tokens: usize,
    /// MMR trade-off when packing: `λ·relevance − (1−λ)·similarity`. 1 is relevance order.
    pub mmr_lambda: f32,
    /// Merge overlapping or adjacent chunks of one source into one packed passage.
    pub merge_spans: bool,
    /// How many of the most relevant chunks packing chooses from.
    pub pack_candidates: usize,
}

impl Default for Chunking {
    fn default() -> Self {
        Self {
            max_chars: 800,
            headers: false,
            overlap: 0,
        }
    }
}

impl Default for Models {
    fn default() -> Self {
        Self {
            embedder: Some("bge-small".into()),
            reranker: Some("ms-minilm".into()),
            idle_unload_secs: 300,
            retry_secs: 30,
            dir: None,
            download: true,
            threads: 0,
        }
    }
}

impl Default for Retrieval {
    fn default() -> Self {
        Self {
            pool: 50,
            chunk_candidates: 400,
            rrf_k: 60.0,
            w_vector: 1.0,
            w_bm25: 1.0,
            aggregation: Aggregation::Max,
            rerank_depth: 100,
            rerank_max_tokens: 256,
            rerank_budget_tokens: 3500,
            profile: Profile::Quality,
            budget_tokens: 2000,
            mmr_lambda: 0.9,
            merge_spans: true,
            pack_candidates: 200,
        }
    }
}

impl Config {
    /// Defaults overridden by a JSON object (possibly partial, possibly empty).
    pub fn from_json(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }

    /// The full configuration as JSON, for run records.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("config always serialises")
    }
}
