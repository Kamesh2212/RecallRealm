//! The engine API (issue #9): the one interface the harness uses now and the daemon later.
//! Shaped like the harness's `MemorySystem`: open → ingest → search → delete → close.
//!
//! A store directory holds `memory.db` and `memory.lock`. Opening takes an exclusive lock on
//! `memory.lock` for as long as the engine is open (ADR-0008): a second engine on the same store,
//! embedded or daemon, fails with [`Error::StoreLocked`] instead of writing next to the first.
//! The operating system releases the lock if the process dies.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use rusqlite::{Connection, Transaction, TransactionBehavior};

use crate::codec::Dictionary;
use crate::config::{Config, Profile};
use crate::error::{Error, Result};
use crate::filter::{ChunkMeta, SearchFilter};
use crate::id::Namespace;
use crate::models::{self, Embedder, EmbedderOptions, PairScorer, Reranker};
use crate::normalise::{self, Builder, Format, Kind, Meta, Options, time};
use crate::pack;
use crate::quote;
use crate::redact;
use crate::retrieval;
use crate::store::Store;
use crate::store::delete;
use crate::store::ingest::JOB_UNINDEX;
use crate::store::ingest::{self, Ingested};
use crate::trace::{HitTrace, ListRank, Off, PassageTrace, QueryTrace, Stage, StageMs};
use crate::vectors::{self, Encoder, Vectors};
use crate::{jobs, keyword, postings};

/// A candidate list: (chunk rowid, score), best first.
pub type Candidates = Vec<(i64, f64)>;

/// A document to ingest: the harness's `Doc`.
#[derive(Debug, Clone, Default)]
pub struct Document {
    /// Stable identity of the source within its namespace.
    pub id: String,
    /// Full text.
    pub text: String,
    /// Event time as given by the source (free text for now; parsed in #11).
    pub time: String,
    /// The text's parts (turns), in order.
    pub parts: Vec<String>,
    /// Speaker of each part.
    pub speakers: Vec<String>,
}

/// One search result.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    /// Identity of the source the evidence comes from.
    pub source: String,
    /// Score after fusion (RRF).
    pub score: f32,
    /// The cross-encoder's score when this source was reranked; `None` when reranking was off
    /// or the source fell below `retrieval.rerank_depth` or past
    /// `retrieval.rerank_budget_tokens`.
    pub rerank: Option<f32>,
    /// Where the source stood in each list and after fusion.
    pub trace: HitTrace,
}

/// Per-search options for [`Engine::search_opts`].
#[derive(Debug, Clone, Default)]
pub struct SearchOptions {
    /// Time windows the evidence must fall in.
    pub filter: SearchFilter,
    /// Overrides `retrieval.profile` for this search; `None` uses the configured one.
    pub profile: Option<Profile>,
}

/// The hits of a search and how it was answered.
#[derive(Debug, Clone, PartialEq)]
pub struct Traced {
    /// As [`Engine::search_opts`] returns them.
    pub hits: Vec<Hit>,
    /// What ran, and how long it took.
    pub query: QueryTrace,
}

/// Options for [`Engine::pack`].
#[derive(Debug, Clone, Default)]
pub struct PackOptions {
    /// Filter and profile of the underlying search.
    pub search: SearchOptions,
    /// Most tokens the passages may take together; `None` uses `retrieval.budget_tokens`.
    pub budget_tokens: Option<usize>,
}

/// Evidence packed into a token budget (design §8.2 step 6).
#[derive(Debug, Clone)]
pub struct Packed {
    /// In the order their first chunk was selected.
    pub passages: Vec<Passage>,
    /// Sum of the passages' tokens.
    pub tokens: usize,
    /// How the underlying search was answered. It holds timings, so two packings of the same
    /// store are compared by `passages` and `tokens`, not as a whole.
    pub query: QueryTrace,
}

impl Packed {
    /// The passages as quoted data for an AI: a `<recalled_memory>` block in which every line of
    /// stored text starts with `> ` and is otherwise byte for byte the passage (ADR-0012). Scores
    /// and traces are left out. The token budget counts passage text only, not the wrapper.
    pub fn quoted(&self) -> String {
        let quotes: Vec<quote::Quote<'_>> = self
            .passages
            .iter()
            .map(|p| quote::Quote {
                source: &p.source,
                start: p.start,
                end: p.end,
                text: &p.text,
            })
            .collect();
        quote::render(&quotes)
    }
}

/// A verbatim stretch of one source.
#[derive(Debug, Clone, PartialEq)]
pub struct Passage {
    /// Identity of the source.
    pub source: String,
    /// Byte offset of the passage in the source's normalised text.
    pub start: usize,
    /// End byte offset (exclusive).
    pub end: usize,
    /// The source's normalised text in `start..end`.
    pub text: String,
    /// `ceil(chars / 4)` of `text` ([`crate::pack::estimate_tokens`]).
    pub tokens: usize,
    /// Relevance of the passage's best chunk (not comparable with [`Hit::score`]).
    pub score: f32,
    /// The cross-encoder's score of the source, as in [`Hit::rerank`].
    pub rerank: Option<f32>,
    /// Where the source and the passage's chunks stood.
    pub trace: PassageTrace,
}

/// Where a model change stands (#22).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbedderStatus {
    /// The model whose vectors search uses.
    pub active: i64,
    /// The model being built in the background, if any.
    pub building: Option<BuildProgress>,
}

/// How far the background build of a new model's vectors is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildProgress {
    /// The model being built.
    pub model: i64,
    /// Chunks embedded with it so far.
    pub done: usize,
    /// Chunks in the store.
    pub total: usize,
}

/// A search's final hits and what produced them.
#[derive(Debug)]
struct Ranked {
    query: QueryTrace,
    hits: Vec<Hit>,
    vec_hits: Candidates,
    bm25_hits: Candidates,
    /// Source identity of every chunk in the two lists.
    source_of: HashMap<i64, String>,
}

fn elapsed_ms(start: Instant) -> f32 {
    start.elapsed().as_secs_f32() * 1e3
}

/// Each source's place in an aggregated, cut list.
fn places(list: &[(String, f64)]) -> HashMap<&str, ListRank> {
    list.iter()
        .enumerate()
        .map(|(i, (source, score))| {
            let rank = ListRank {
                rank: i + 1,
                score: *score as f32,
            };
            (source.as_str(), rank)
        })
        .collect()
}

/// One model's embedder and vectors.
#[derive(Debug)]
struct Slot {
    id: i64,
    /// `None` when the model can no longer be loaded (it left the catalogue).
    embedder: Option<Embedder>,
    vectors: Arc<Mutex<Vectors>>,
}

impl Slot {
    fn lock(&self) -> MutexGuard<'_, Vectors> {
        self.vectors.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// The active model (search uses it) and the model being built after a change, if any.
#[derive(Debug)]
struct VectorModels {
    active: Slot,
    building: Option<Slot>,
}

impl VectorModels {
    fn slots(&self) -> impl Iterator<Item = &Slot> {
        std::iter::once(&self.active).chain(&self.building)
    }
}

/// Index of the embedder in `Engine::failed`.
const EMBEDDER: usize = 0;
/// Index of the reranker in `Engine::failed`.
const RERANKER: usize = 1;

/// Whether a search may carry on without the stage that failed with `e` (#28): a model that
/// cannot be found, verified or run (`Model`), a damaged derived file (`Corrupt`) or a model or
/// vector file that cannot be read (`Io`: the store's own data is SQLite, which reports
/// `Sqlite`). Store errors, invalid namespaces and config errors are not degraded.
fn is_derived(e: &Error) -> bool {
    matches!(e, Error::Model { .. } | Error::Corrupt(_) | Error::Io(_))
}

/// An open engine over one store.
#[derive(Debug)]
pub struct Engine {
    store: Store,
    config: Config,
    models: Option<VectorModels>,
    /// The cross-encoder over the head of the fused list (#25); `None` when not configured.
    reranker: Option<Reranker>,
    keyword_docs: Mutex<keyword::DocTable>,
    /// Every chunk's namespace, liveness and times, for the hard filters (#24).
    chunk_meta: Mutex<ChunkMeta>,
    /// When the embedder and the reranker last failed in a search, until one succeeds (#28):
    /// `models.retry_secs` decides when each is tried again.
    failed: Mutex<[Option<Instant>; 2]>,
    dir: PathBuf,
    _lock: File,
}

impl Engine {
    /// Opens the store in `dir` (created if missing) with `config`.
    pub fn open(dir: impl AsRef<Path>, config: Config) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let lock_path = dir.join("memory.lock");
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                return Err(Error::StoreLocked { path: lock_path });
            }
            Err(std::fs::TryLockError::Error(e)) => return Err(e.into()),
        }
        let store = Store::open(dir.join("memory.db"))?;
        let models = match &config.models.embedder {
            Some(name) => {
                let spec =
                    models::embedder_spec(name).ok_or_else(|| uncatalogued(name, "embedder"))?;
                let id = models::register(store.conn(), spec)?;
                let state = settle_embedder_state(store.conn(), &dir, id)?;
                let opts = model_options(&config);
                let open = |id, embedder, dim| -> Result<Slot> {
                    let v = Vectors::open(store.conn(), &dir, id, dim, &config.vectors)?;
                    Ok(Slot {
                        id,
                        embedder,
                        vectors: Arc::new(Mutex::new(v)),
                    })
                };
                let configured = open(id, Some(Embedder::new(spec, opts.clone())), spec.dim)?;
                Some(if state.active == id {
                    VectorModels {
                        active: configured,
                        building: None,
                    }
                } else {
                    let (embedder, dim) = stored_embedder(store.conn(), state.active, &opts)?;
                    VectorModels {
                        active: open(state.active, embedder, dim)?,
                        building: Some(configured),
                    }
                })
            }
            None => None,
        };
        let reranker = match &config.models.reranker {
            Some(name) => {
                let spec =
                    models::reranker_spec(name).ok_or_else(|| uncatalogued(name, "reranker"))?;
                models::register(store.conn(), spec)?;
                Some(
                    Reranker::new(spec, model_options(&config))
                        .with_max_tokens(config.retrieval.rerank_max_tokens)
                        .with_budget(config.retrieval.rerank_budget_tokens),
                )
            }
            None => None,
        };
        tracing::info!(store = %dir.display(), "engine opened");
        let engine = Self {
            store,
            config,
            models,
            reranker,
            keyword_docs: Mutex::new(keyword::DocTable::with_dir(&dir)),
            chunk_meta: Mutex::new(ChunkMeta::new()),
            failed: Mutex::new([None; 2]),
            dir,
            _lock: lock,
        };
        // A crash between a deletion's commit and the vector removal leaves work behind.
        if !delete::pending(engine.store.conn())?.is_empty() {
            engine.finish_removals(None)?;
        }
        Ok(engine)
    }

    /// The configuration in use.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The configured embedder and its id in the store's model registry, if any. The model
    /// loads on first use and unloads after `models.idle_unload_secs` unused. During a model
    /// change this is the model being built, not the one search uses.
    pub fn embedder(&self) -> Option<(&Embedder, i64)> {
        let m = self.models.as_ref()?;
        let s = m.building.as_ref().unwrap_or(&m.active);
        s.embedder.as_ref().map(|e| (e, s.id))
    }

    /// The active model's vectors (the ones search uses), if an embedder is configured.
    pub fn vectors(&self) -> Option<MutexGuard<'_, Vectors>> {
        self.models.as_ref().map(|m| m.active.lock())
    }

    /// The vectors of the model being built after a model change, if any.
    pub fn building_vectors(&self) -> Option<MutexGuard<'_, Vectors>> {
        self.models.as_ref()?.building.as_ref().map(Slot::lock)
    }

    /// The active model and the progress of a background build, if an embedder is configured.
    pub fn embedder_status(&self) -> Result<Option<EmbedderStatus>> {
        let Some(m) = &self.models else {
            return Ok(None);
        };
        let building = match &m.building {
            Some(b) => {
                let conn = self.store.conn();
                let mark = vectors::high_water(conn, b.id)?;
                let (done, total): (i64, i64) = conn.query_row(
                    "SELECT count(*) FILTER (WHERE rowid <= ?1), count(*) FROM chunk",
                    [mark],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )?;
                Some(BuildProgress {
                    model: b.id,
                    done: done as usize,
                    total: total as usize,
                })
            }
            None => None,
        };
        Ok(Some(EmbedderStatus {
            active: m.active.id,
            building,
        }))
    }

    /// The `k` chunks nearest to `query` by the active model's vectors, best first. Empty when no
    /// embedder is configured. While a new model is built, the old (active) model answers; if it
    /// can no longer be loaded, this fails with [`Error::Model`] until the new model takes over.
    /// Unfiltered: every vector in the file, whatever its namespace or version.
    pub fn vector_search(&self, query: &str, k: usize) -> Result<Vec<vectors::Hit>> {
        let Some(m) = &self.models else {
            return Ok(Vec::new());
        };
        let Some(embedder) = &m.active.embedder else {
            return Err(self.unloadable_active(m));
        };
        self.vector_search_vec(&embedder.query(query)?, k)
    }

    /// Like [`Engine::vector_search`] with a query vector already encoded by the active model.
    pub fn vector_search_vec(&self, query: &[f32], k: usize) -> Result<Vec<vectors::Hit>> {
        Ok(self.vector_search_in(query, k, None)?.0)
    }

    /// [`Engine::vector_search_vec`] among the chunks `filter` accepts, with their count (which
    /// routes between exact and HNSW search).
    fn vector_search_in(
        &self,
        query: &[f32],
        k: usize,
        filter: Option<(vectors::Filter<'_>, usize)>,
    ) -> Result<(Vec<vectors::Hit>, vectors::Route)> {
        match &self.models {
            Some(m) => m.active.lock().search_routed(query, k, filter),
            None => Ok((Vec::new(), vectors::Route::Exact)),
        }
    }

    /// Seconds until a model that failed may be tried again, if it is still backing off.
    fn backoff_left(&self, which: usize) -> Option<u64> {
        let secs = self.config.models.retry_secs;
        if secs == 0 {
            return None;
        }
        let at = self.failed.lock().unwrap_or_else(|p| p.into_inner())[which]?;
        let window = Duration::from_secs(secs);
        let left = window.checked_sub(at.elapsed())?;
        Some(left.as_secs_f64().ceil() as u64)
    }

    /// Records that a stage failed with `err` and starts its backoff; the note for the trace.
    /// Logs once per failure, not once per search.
    fn degrade(&self, which: usize, stage: &str, err: &Error) -> String {
        let first = {
            let mut failed = self.failed.lock().unwrap_or_else(|p| p.into_inner());
            failed[which].replace(Instant::now()).is_none()
        };
        if first {
            tracing::warn!(stage, error = %err, "stage unavailable, searching without it");
        }
        format!("{stage}: {err}")
    }

    /// The note for a stage skipped while its model backs off.
    fn backoff_note(stage: &str, left: u64) -> String {
        format!("{stage}: unavailable, retry in {left}s")
    }

    /// A stage that ran: clears its failure.
    fn recover(&self, which: usize) {
        let mut failed = self.failed.lock().unwrap_or_else(|p| p.into_inner());
        if failed[which].take().is_some() {
            tracing::info!(stage = which, "stage available again");
        }
    }

    /// Chunks the active model's vectors have not reached (above their high-water mark).
    fn stale_chunks(&self) -> Result<usize> {
        let Some(m) = &self.models else {
            return Ok(0);
        };
        let conn = self.store.conn();
        let mark = vectors::high_water(conn, m.active.id)?;
        if mark >= vectors::chunk_high_water(conn)? {
            return Ok(0);
        }
        let n: i64 =
            conn.query_row("SELECT count(*) FROM chunk WHERE rowid > ?1", [mark], |r| {
                r.get(0)
            })?;
        Ok(n as usize)
    }

    /// The active model's vector for `query`.
    fn query_vector(&self, query: &str) -> Result<Vec<f32>> {
        let Some(m) = &self.models else {
            return Ok(Vec::new());
        };
        let Some(embedder) = &m.active.embedder else {
            return Err(self.unloadable_active(m));
        };
        embedder.query(query)
    }

    fn unloadable_active(&self, m: &VectorModels) -> Error {
        let name: String = self
            .store
            .conn()
            .query_row(
                "SELECT name || ' ' || version FROM model WHERE id = ?1",
                [m.active.id],
                |r| r.get(0),
            )
            .unwrap_or_else(|_| format!("model {}", m.active.id));
        Error::Model {
            model: name,
            detail: "the active model cannot be loaded (not in the catalogue); re-embedding in \
                     progress, vector search is unavailable until the configured model takes over"
                .into(),
        }
    }

    /// The store directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The canonical store.
    pub fn store(&self) -> &Store {
        &self.store
    }

    /// Ingests documents into `namespace`, one source each. Returns how many were accepted.
    ///
    /// A document with parts becomes a conversation (one span per part; `user`/`assistant`
    /// speakers become roles); one without becomes a plain-text document.
    pub fn ingest(&mut self, namespace: &str, docs: &[Document]) -> Result<usize> {
        let ns = Namespace::new(namespace)?;
        for doc in docs {
            self.ingest_source(&ns, &document_source(doc)?)?;
        }
        Ok(docs.len())
    }

    /// Ingests one normalised source into `ns`: the write path (`store::ingest`).
    pub fn ingest_source(&mut self, ns: &Namespace, src: &normalise::Source) -> Result<Ingested> {
        let chunker = self.config.chunking.chunker();
        let conn = self.store.conn();
        if !self.config.redaction.enabled {
            return ingest::ingest(conn, ns, src, &chunker, &Dictionary::None);
        }
        let mut src = src.clone();
        let redactions = redact::redact(&mut src, self.config.redaction.keep_originals);
        ingest::ingest_redacted(conn, ns, &src, &redactions, &chunker, &Dictionary::None)
    }

    /// Runs the background jobs that are due now (keyword indexing, removals) until none is
    /// left, then embeds every chunk not embedded yet with the configured embedder (loading it
    /// if needed). Hooks leave this to a worker pool; batch callers (the SDK, the harness) call
    /// it after ingest.
    ///
    /// After a model change, each call also re-embeds with the new model for about
    /// `vectors.reembed_budget_ms` (and at most `vectors.reembed_budget` chunks, if set) while
    /// search keeps using the old one, and once the new model has every chunk and its index has
    /// caught up, makes it the active model and removes the old one.
    pub fn run_jobs(&mut self) -> Result<jobs::Stats> {
        let stats = self.drain_jobs()?;
        let Some(m) = &self.models else {
            return Ok(stats);
        };
        let active = m.active.embedder.clone();
        let building = m.building.as_ref().and_then(|s| s.embedder.clone());
        self.embed(
            active.as_ref().map(|e| e as &dyn Encoder),
            building.as_ref().map(|e| e as &dyn Encoder),
        )?;
        Ok(stats)
    }

    /// Like [`Engine::run_jobs`], embedding with `encoder` instead of the configured embedder
    /// (it must have the configured model's dimension). For tests and for callers that bring
    /// their own encoder.
    /// During a model change only the active model is embedded with it; nothing is rebuilt.
    pub fn run_jobs_with(&mut self, encoder: &dyn Encoder) -> Result<jobs::Stats> {
        let stats = self.drain_jobs()?;
        self.embed(Some(encoder), None)?;
        Ok(stats)
    }

    /// Like [`Engine::run_jobs`] with `active` standing in for the active model's embedder and
    /// `building` for the new model's during a model change. For tests.
    pub fn run_jobs_with_models(
        &mut self,
        active: &dyn Encoder,
        building: &dyn Encoder,
    ) -> Result<jobs::Stats> {
        let stats = self.drain_jobs()?;
        self.embed(Some(active), Some(building))?;
        Ok(stats)
    }

    fn drain_jobs(&mut self) -> Result<jobs::Stats> {
        let mut handlers = keyword::handlers();
        if let Some(m) = &self.models {
            let keyword = handlers[JOB_UNINDEX].clone();
            handlers.insert(
                JOB_UNINDEX.to_owned(),
                Arc::new(Unindex {
                    keyword,
                    vectors: m.slots().map(|s| s.vectors.clone()).collect(),
                }),
            );
        }
        let stats = jobs::drain(
            self.store.conn(),
            "engine",
            &handlers,
            crate::store::now_ms(),
            &jobs::Policy::default(),
        )?;
        self.maintain_postings();
        Ok(stats)
    }

    /// Builds the keyword postings file when the store is big enough and has no usable one
    /// (missing, damaged, out of step, or too far behind the index). The file is derived data:
    /// a failure is logged and searches keep using FTS5.
    fn maintain_postings(&self) {
        let p = &self.config.keyword;
        let conn = self.store.conn();
        let docs: i64 = conn
            .query_row("SELECT coalesce(sum(docs), 0) FROM kw_stat", [], |r| {
                r.get(0)
            })
            .unwrap_or(0);
        if p.postings_min == 0 || (docs as u64) < p.postings_min {
            return;
        }
        let mut t = self
            .keyword_docs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Err(e) = t.refresh(conn) {
            tracing::warn!(error = %e, "keyword table refresh failed");
            return;
        }
        t.prepare_postings(conn, p);
        if t.postings_in_use() {
            return;
        }
        // Windows cannot replace a file that is open.
        t.release_postings();
        match postings::rebuild(conn, &self.dir) {
            Ok(m) => tracing::info!(terms = m.terms, chunks = m.docs, "keyword postings built"),
            Err(e) => tracing::warn!(error = %e, "keyword postings build failed; using FTS5"),
        }
    }

    /// Embeds the chunks above the active model's mark with `active` (all of them: only new
    /// chunks), then up to the budget of the building model's with `building`, catches both HNSW
    /// indexes up, and swaps the models when the new one is complete.
    fn embed(
        &mut self,
        active: Option<&dyn Encoder>,
        building: Option<&dyn Encoder>,
    ) -> Result<()> {
        let Some(m) = &self.models else {
            return Ok(());
        };
        let conn = self.store.conn();
        if let Some(enc) = active {
            let mut v = m.active.lock();
            v.catch_up(conn, enc)?;
            v.index_catch_up(conn)?;
        }
        let Some(b) = &m.building else {
            return Ok(());
        };
        let complete = {
            let mut v = b.lock();
            if let Some(enc) = building {
                let cfg = &self.config.vectors;
                let deadline = (cfg.reembed_budget_ms > 0).then(|| {
                    std::time::Instant::now()
                        + std::time::Duration::from_millis(cfg.reembed_budget_ms)
                });
                v.catch_up_budget(conn, enc, cfg.reembed_budget, deadline)?;
            }
            v.index_catch_up(conn)?;
            let embedded = vectors::high_water(conn, b.id)? >= vectors::chunk_high_water(conn)?;
            let indexed = v.file().len() < self.config.vectors.hnsw_min
                || v.index_stats().high_water >= v.file().high_water();
            embedded && indexed
        };
        if complete {
            self.swap()?;
        }
        Ok(())
    }

    /// Makes the building model the active one: commits the state, drops the old model's handles,
    /// then removes its files and rows. A crash after the commit leaves files that the next open's
    /// garbage collection removes.
    fn swap(&mut self) -> Result<()> {
        let conn = self.store.conn();
        let Some(m) = &mut self.models else {
            return Ok(());
        };
        let Some(new) = m.building.as_ref().map(|s| s.id) else {
            return Ok(());
        };
        let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
        vectors::set_embedder_state(
            &tx,
            vectors::EmbedderState {
                active: new,
                building: None,
            },
        )?;
        tx.commit()?;
        let old = std::mem::replace(&mut m.active, m.building.take().expect("checked above"));
        let old_id = old.id;
        // The old model's files must be closed before they can be removed (Windows).
        drop(old);
        vectors::gc(conn, &self.dir, &[new])?;
        tracing::info!(
            from = old_id,
            to = new,
            "re-embedding complete; model swapped"
        );
        Ok(())
    }

    /// The best `k` chunks of `namespace` for `query` by BM25 alone, as (chunk rowid, score),
    /// best first. Keeps the keyword index's per-chunk table in memory between calls. Unfiltered
    /// beyond the namespace: replaced and superseded chunks still indexed are included.
    pub fn keyword_search(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
    ) -> Result<Vec<(i64, f64)>> {
        Namespace::new(namespace)?;
        self.keyword_list(namespace, query, k, &|_| true)
    }

    /// Whether keyword searches are answered from the postings file (`keyword.rrk`) right now.
    /// Only known after a search or `run_jobs` has looked at it.
    pub fn keyword_postings_in_use(&self) -> bool {
        self.keyword_docs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .postings_in_use()
    }

    fn keyword_list(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
        accept: &dyn Fn(i64) -> bool,
    ) -> Result<Vec<(i64, f64)>> {
        let mut docs = self
            .keyword_docs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        keyword::search_with(
            self.store.conn(),
            &mut docs,
            namespace,
            query,
            k,
            &self.config.keyword,
            accept,
        )
    }

    /// Searches `namespace` for `query`, best first, at most `k` hits. `query_time` is the
    /// time the question is asked, for relative dates ("last week").
    ///
    /// The default path (#23, ADR-0006): the best `retrieval.chunk_candidates` chunks by vector
    /// and by BM25, each list aggregated to sources and cut to `max(pool, k)`, then fused with
    /// weighted RRF. The vector list is skipped without an embedder or when `w_vector` is 0, the
    /// BM25 list when `w_bm25` is 0. Both lists hold only live chunks of `namespace` (#24).
    pub fn search(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
        query_time: &str,
    ) -> Result<Vec<Hit>> {
        self.search_filtered(namespace, query, k, query_time, &SearchFilter::default())
    }

    /// [`Engine::search`] inside the time windows of `filter`. The windows apply inside each
    /// candidate list, before its top-n, like the namespace and liveness filters.
    pub fn search_filtered(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
        query_time: &str,
        filter: &SearchFilter,
    ) -> Result<Vec<Hit>> {
        self.search_by(
            namespace,
            query,
            k,
            query_time,
            filter,
            None,
            self.reranker.as_ref().map(|r| r as &dyn PairScorer),
            |q| self.query_vector(q),
        )
    }

    /// [`Engine::search`] with per-search options: time windows, and a profile that overrides
    /// `retrieval.profile` (`fast` skips the reranker).
    pub fn search_opts(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
        query_time: &str,
        opts: &SearchOptions,
    ) -> Result<Vec<Hit>> {
        self.search_by(
            namespace,
            query,
            k,
            query_time,
            &opts.filter,
            opts.profile,
            self.reranker.as_ref().map(|r| r as &dyn PairScorer),
            |q| self.query_vector(q),
        )
    }

    /// [`Engine::search_opts`] with how the search was answered.
    pub fn search_traced(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
        query_time: &str,
        opts: &SearchOptions,
    ) -> Result<Traced> {
        self.traced_by(
            namespace,
            query,
            k,
            query_time,
            opts,
            self.reranker.as_ref().map(|r| r as &dyn PairScorer),
            |q| self.query_vector(q),
        )
    }

    /// [`Engine::search_traced`] with query vectors from `encoder` and `scorer` in place of the
    /// configured reranker (`None` does not rerank). For tests.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn search_traced_with(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
        query_time: &str,
        encoder: &dyn Encoder,
        scorer: Option<&dyn PairScorer>,
        opts: &SearchOptions,
    ) -> Result<Traced> {
        self.traced_by(namespace, query, k, query_time, opts, scorer, |q| {
            Ok(encoder.encode(&[q])?.pop().expect("one input"))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn traced_by(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
        query_time: &str,
        opts: &SearchOptions,
        scorer: Option<&dyn PairScorer>,
        encode: impl FnOnce(&str) -> Result<Vec<f32>>,
    ) -> Result<Traced> {
        let start = Instant::now();
        let mut found = self.ranked(
            namespace,
            query,
            k,
            query_time,
            &opts.filter,
            opts.profile,
            scorer,
            encode,
        )?;
        found.query.ms.total = elapsed_ms(start);
        Ok(Traced {
            hits: found.hits,
            query: found.query,
        })
    }

    /// Like [`Engine::search_filtered`], with query vectors from `encoder` instead of the active
    /// model. For tests and tools that bring their own encoder (as [`Engine::run_jobs_with`] does).
    /// Never reranks; [`Engine::search_with_scorer`] does.
    pub fn search_with(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
        query_time: &str,
        filter: &SearchFilter,
        encoder: &dyn Encoder,
    ) -> Result<Vec<Hit>> {
        self.search_by(namespace, query, k, query_time, filter, None, None, |q| {
            Ok(encoder.encode(&[q])?.pop().expect("one input"))
        })
    }

    /// Like [`Engine::search_opts`], with query vectors from `encoder` and `scorer` in place of
    /// the configured reranker. For tests.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn search_with_scorer(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
        query_time: &str,
        encoder: &dyn Encoder,
        scorer: &dyn PairScorer,
        opts: &SearchOptions,
    ) -> Result<Vec<Hit>> {
        self.search_by(
            namespace,
            query,
            k,
            query_time,
            &opts.filter,
            opts.profile,
            Some(scorer),
            |q| Ok(encoder.encode(&[q])?.pop().expect("one input")),
        )
    }

    /// The best verbatim evidence for `query` that fits the token budget: chunks of the top
    /// `retrieval.pool` sources of a search, chosen by MMR (`retrieval.mmr_lambda`), with
    /// overlapping or adjacent chunks of one source merged (`retrieval.merge_spans`). A chunk
    /// is never cut; if none fits, there are no passages.
    pub fn pack(
        &self,
        namespace: &str,
        query: &str,
        query_time: &str,
        opts: &PackOptions,
    ) -> Result<Packed> {
        self.pack_by(
            namespace,
            query,
            query_time,
            opts,
            self.reranker.as_ref().map(|r| r as &dyn PairScorer),
            |q| self.query_vector(q),
        )
    }

    /// [`Engine::pack`] with query vectors from `encoder` and `scorer` in place of the
    /// configured reranker (`None` does not rerank). For tests.
    #[doc(hidden)]
    pub fn pack_with(
        &self,
        namespace: &str,
        query: &str,
        query_time: &str,
        opts: &PackOptions,
        encoder: &dyn Encoder,
        scorer: Option<&dyn PairScorer>,
    ) -> Result<Packed> {
        self.pack_by(namespace, query, query_time, opts, scorer, |q| {
            Ok(encoder.encode(&[q])?.pop().expect("one input"))
        })
    }

    fn pack_by(
        &self,
        namespace: &str,
        query: &str,
        query_time: &str,
        opts: &PackOptions,
        scorer: Option<&dyn PairScorer>,
        encode: impl FnOnce(&str) -> Result<Vec<f32>>,
    ) -> Result<Packed> {
        let begin = Instant::now();
        let r = &self.config.retrieval;
        let found = self.ranked(
            namespace,
            query,
            r.pool,
            query_time,
            &opts.search.filter,
            opts.search.profile,
            scorer,
            encode,
        )?;
        let pack_start = Instant::now();
        let budget = opts.budget_tokens.unwrap_or(r.budget_tokens);
        let source_rank: HashMap<&str, usize> = found
            .hits
            .iter()
            .enumerate()
            .map(|(i, h)| (h.source.as_str(), i))
            .collect();

        // rel = RRF of the source's rank in the hit list and the chunk's rank in the fused
        // chunk lists.
        let rowids = |hits: &Candidates| hits.iter().map(|&(id, _)| id).collect::<Vec<i64>>();
        let chunk_lists = [
            (r.w_vector, rowids(&found.vec_hits)),
            (r.w_bm25, rowids(&found.bm25_hits)),
        ];
        let reciprocal = |rank: usize| 1.0 / (r.rrf_k + rank as f32);
        // Each chunk's place (0-based) in the fused chunk lists.
        let mut chunk_rank: HashMap<i64, usize> = HashMap::new();
        let mut rel: Vec<(i64, f32)> = retrieval::fuse(&chunk_lists, r.rrf_k)
            .into_iter()
            .enumerate()
            .filter_map(|(crank, (rowid, _))| {
                let srank = *source_rank.get(found.source_of.get(&rowid)?.as_str())?;
                chunk_rank.insert(rowid, crank);
                Some((rowid, reciprocal(srank) + reciprocal(crank)))
            })
            .collect();
        // Stable sort: equal relevance keeps the chunk-list order.
        rel.sort_by(|a, b| b.1.total_cmp(&a.1));
        rel.truncate(r.pack_candidates);

        let cands = self.pack_cands(&rel)?;
        let mut members: Vec<usize> = pack::select(&cands, budget, r.mmr_lambda, r.merge_spans)
            .iter()
            .flat_map(|p| p.members.iter().copied())
            .collect();
        let conn = self.store.conn();
        loop {
            let mut passages = Vec::new();
            for group in pack::group(&cands, &members, r.merge_spans) {
                let first = &cands[group.members[0]];
                let text = crate::store::text::read_range(
                    conn,
                    first.source_ix,
                    group.start,
                    group.end,
                    &Dictionary::None,
                )?;
                let source = &found.source_of[&first.rowid];
                // Every candidate's source is a hit and has a fused chunk rank.
                let srank = source_rank[source.as_str()];
                let hit = &found.hits[srank];
                let best_chunk = group.members.iter().map(|&c| chunk_rank[&cands[c].rowid]);
                passages.push(Passage {
                    source: source.clone(),
                    start: group.start,
                    end: group.end,
                    tokens: pack::estimate_tokens(&text),
                    text,
                    score: group
                        .members
                        .iter()
                        .map(|&c| cands[c].rel)
                        .fold(0.0, f32::max),
                    rerank: hit.rerank,
                    trace: PassageTrace {
                        hit: hit.trace,
                        source_rank: srank + 1,
                        chunk_rank: best_chunk.min().expect("a passage has a chunk") + 1,
                        chunks: group.members.len(),
                    },
                });
            }
            let tokens = passages.iter().map(|p| p.tokens).sum();
            // Selection counts a gap between merged chunks in bytes, so the real text is
            // never longer than estimated; should that ever fail, drop the weakest chunk.
            debug_assert!(
                tokens <= budget,
                "{tokens} tokens over a budget of {budget}"
            );
            if tokens <= budget {
                let mut query = found.query;
                query.ms.pack = elapsed_ms(pack_start);
                query.ms.total = elapsed_ms(begin);
                return Ok(Packed {
                    passages,
                    tokens,
                    query,
                });
            }
            let weakest = (0..members.len())
                .min_by(|&a, &b| cands[members[a]].rel.total_cmp(&cands[members[b]].rel))
                .expect("over budget means a member");
            members.remove(weakest);
        }
    }

    /// The chunks of `rel` as packing candidates, in the same order; chunks that no longer
    /// exist are left out.
    fn pack_cands(&self, rel: &[(i64, f32)]) -> Result<Vec<pack::Cand>> {
        const BATCH: usize = 900;
        let rowids: Vec<i64> = rel.iter().map(|&(id, _)| id).collect();
        let mut texts = self.chunk_texts(&rowids)?;
        let conn = self.store.conn();
        let mut spans = HashMap::with_capacity(rowids.len());
        for batch in rowids.chunks(BATCH) {
            let marks = vec!["?"; batch.len()].join(",");
            let sql = format!(
                "SELECT c.rowid, c.source_id, c.start, c.\"end\", a.seq, b.seq FROM chunk c \
                 JOIN span a ON a.rowid = c.span_first JOIN span b ON b.rowid = c.span_last \
                 WHERE c.rowid IN ({marks})"
            );
            let mut stmt = conn.prepare_cached(&sql)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(batch), |r| {
                let place: (i64, i64, i64, i64, i64) =
                    (r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?);
                Ok((r.get::<_, i64>(0)?, place))
            })?;
            for row in rows {
                let (rowid, place) = row?;
                spans.insert(rowid, place);
            }
        }
        Ok(rel
            .iter()
            .filter_map(|&(rowid, rel)| {
                let (source_ix, start, end, span_first_seq, span_last_seq) = *spans.get(&rowid)?;
                Some(pack::Cand {
                    rowid,
                    source_ix,
                    span_first_seq,
                    span_last_seq,
                    start: start as usize,
                    end: end as usize,
                    text: texts.remove(&rowid)?,
                    rel,
                })
            })
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn search_by(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
        query_time: &str,
        filter: &SearchFilter,
        profile: Option<Profile>,
        scorer: Option<&dyn PairScorer>,
        encode: impl FnOnce(&str) -> Result<Vec<f32>>,
    ) -> Result<Vec<Hit>> {
        self.ranked(
            namespace, query, k, query_time, filter, profile, scorer, encode,
        )
        .map(|r| r.hits)
    }

    /// The final hit list of a search, with the candidate lists it came from.
    #[allow(clippy::too_many_arguments)]
    fn ranked(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
        query_time: &str,
        filter: &SearchFilter,
        profile: Option<Profile>,
        scorer: Option<&dyn PairScorer>,
        encode: impl FnOnce(&str) -> Result<Vec<f32>>,
    ) -> Result<Ranked> {
        // Relative dates in `query_time` are routing, not filtering: not used yet.
        let _ = query_time;
        let r = &self.config.retrieval;
        let mut trace = self.query_trace(filter, profile);
        // Why reranking is off, if the settings alone decide it.
        let rerank_off = if trace.profile != Profile::Quality {
            Some(Off::FastProfile)
        } else if r.rerank_depth == 0 {
            Some(Off::ZeroDepth)
        } else if scorer.is_none() {
            Some(Off::NoModel)
        } else {
            None
        };
        trace.rerank = Stage::Off(rerank_off.unwrap_or(Off::NothingToRank));
        let nothing = |query| Ranked {
            query,
            hits: Vec::new(),
            vec_hits: Vec::new(),
            bm25_hits: Vec::new(),
            source_of: HashMap::new(),
        };
        if k == 0 {
            Namespace::new(namespace)?;
            return Ok(nothing(trace));
        }
        let (vec_hits, bm25_hits) = self.lists(namespace, query, filter, encode, &mut trace)?;
        if vec_hits.is_empty() && bm25_hits.is_empty() {
            return Ok(nothing(trace));
        }
        let start = Instant::now();
        let rowids: Vec<i64> = vec_hits
            .iter()
            .chain(&bm25_hits)
            .map(|&(rowid, _)| rowid)
            .collect();
        let source_of = self.sources_of(namespace, &rowids)?;
        let cut = r.pool.max(k);
        let ranked = |hits: &[(i64, f64)]| -> Vec<(String, f64)> {
            let mut list = retrieval::aggregate(hits, &source_of, r.aggregation);
            list.truncate(cut);
            list
        };
        // A list with weight 0 is not searched (`lists`), so it gives no rank here.
        let (vec_ranked, bm25_ranked) = (ranked(&vec_hits), ranked(&bm25_hits));
        let (vec_places, bm25_places) = (places(&vec_ranked), places(&bm25_ranked));
        let trace_of = |source: &str, i: usize| HitTrace {
            vector: vec_places.get(source).copied(),
            bm25: bm25_places.get(source).copied(),
            fused_rank: i + 1,
        };
        let names = |list: &[(String, f64)]| list.iter().map(|(s, _)| s.clone()).collect();
        let lists: [(f32, Vec<String>); 2] = [
            (r.w_vector, names(&vec_ranked)),
            (r.w_bm25, names(&bm25_ranked)),
        ];
        let fused = retrieval::fuse(&lists, r.rrf_k);
        trace.ms.fuse = elapsed_ms(start);
        let depth = r.rerank_depth.min(fused.len());
        let mut scorer = scorer.filter(|_| rerank_off.is_none() && depth > 0);
        if scorer.is_some()
            && let Some(left) = self.backoff_left(RERANKER)
        {
            trace.rerank = Stage::Off(Off::Unavailable);
            trace.notes.push(Self::backoff_note("rerank", left));
            scorer = None;
        }
        // The fused order, unreranked: also the answer when the reranker fails.
        let unreranked = |fused: Vec<(String, f32)>| -> Vec<Hit> {
            fused
                .into_iter()
                .take(k)
                .enumerate()
                .map(|(i, (source, score))| Hit {
                    trace: trace_of(&source, i),
                    source,
                    score,
                    rerank: None,
                })
                .collect()
        };
        let Some(scorer) = scorer else {
            let hits = unreranked(fused);
            return Ok(Ranked {
                query: trace,
                hits,
                vec_hits,
                bm25_hits,
                source_of,
            });
        };
        let start = Instant::now();
        // The chunk lists are best first, so the first chunk seen of a source is its best: in
        // the vector list if it is there, else in the BM25 list (the harness's rule).
        let mut passage_of: HashMap<&str, i64> = HashMap::with_capacity(depth);
        let head: std::collections::HashSet<&str> =
            fused[..depth].iter().map(|(s, _)| s.as_str()).collect();
        for &(rowid, _) in vec_hits.iter().chain(&bm25_hits) {
            let source = source_of.get(&rowid).map(String::as_str);
            if let Some(source) = source.filter(|s| head.contains(s)) {
                passage_of.entry(source).or_insert(rowid);
            }
        }
        let rowids: Vec<i64> = fused[..depth]
            .iter()
            .map(|(s, _)| passage_of.get(s.as_str()).copied().unwrap_or(-1))
            .collect();
        let texts = self.chunk_texts(&rowids)?;
        let passages: Vec<&str> = rowids
            .iter()
            .map(|r| texts.get(r).map_or("", String::as_str))
            .collect();
        let scored = scorer.score(query, &passages).and_then(|scores| {
            // A prefix is fine (the reranker's token budget).
            if (1..=depth).contains(&scores.len()) {
                Ok(scores)
            } else {
                Err(Error::Model {
                    model: "reranker".into(),
                    detail: format!("{} scores for {depth} passages", scores.len()),
                })
            }
        });
        let scores = match scored {
            Ok(scores) => {
                self.recover(RERANKER);
                scores
            }
            Err(e) if is_derived(&e) => {
                trace.rerank = Stage::Off(Off::Unavailable);
                trace.notes.push(self.degrade(RERANKER, "rerank", &e));
                let hits = unreranked(fused);
                return Ok(Ranked {
                    query: trace,
                    hits,
                    vec_hits,
                    bm25_hits,
                    source_of,
                });
            }
            Err(e) => return Err(e),
        };
        // Stable sort: equal scores keep their fused order.
        let scored = scores.len();
        let mut order: Vec<usize> = (0..scored).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let mut fused: Vec<Option<(String, f32)>> = fused.into_iter().map(Some).collect();
        let mut hits = Vec::with_capacity(k.min(fused.len()));
        for i in order.into_iter().chain(scored..fused.len()).take(k) {
            let (source, score) = fused[i].take().expect("each index once");
            hits.push(Hit {
                trace: trace_of(&source, i),
                source,
                score,
                // Only the scored head has a score.
                rerank: scores.get(i).copied(),
            });
        }
        trace.rerank = Stage::Ran;
        trace.ms.rerank = elapsed_ms(start);
        Ok(Ranked {
            query: trace,
            hits,
            vec_hits,
            bm25_hits,
            source_of,
        })
    }

    /// The trace of a search before anything ran: the settings in effect, the lists off with
    /// the reason the settings give, else [`Off::NothingToRank`] until they run.
    fn query_trace(&self, filter: &SearchFilter, profile: Option<Profile>) -> QueryTrace {
        let r = &self.config.retrieval;
        let off = |weight: f32, model: bool| {
            Stage::Off(if weight == 0.0 {
                Off::ZeroWeight
            } else if !model {
                Off::NoModel
            } else {
                Off::NothingToRank
            })
        };
        QueryTrace {
            w_vector: r.w_vector,
            w_bm25: r.w_bm25,
            rrf_k: r.rrf_k,
            aggregation: r.aggregation,
            profile: profile.unwrap_or(r.profile),
            filter: *filter,
            eligible_chunks: None,
            vector_candidates: 0,
            bm25_candidates: 0,
            vector: off(r.w_vector, self.models.is_some()),
            bm25: off(r.w_bm25, true),
            rerank: Stage::Off(Off::NothingToRank),
            ms: StageMs::default(),
            notes: Vec::new(),
            vector_route: None,
            vector_stale: 0,
        }
    }

    /// The stored text of each chunk in `rowids`, by rowid; chunks that no longer exist are
    /// left out.
    fn chunk_texts(&self, rowids: &[i64]) -> Result<HashMap<i64, String>> {
        const BATCH: usize = 900;
        let conn = self.store.conn();
        let mut out = HashMap::with_capacity(rowids.len());
        for batch in rowids.chunks(BATCH) {
            let marks = vec!["?"; batch.len()].join(",");
            let sql = format!(
                "SELECT rowid, source_id, start, \"end\" FROM chunk WHERE rowid IN ({marks})"
            );
            let rows: Vec<(i64, i64, i64, i64)> = conn
                .prepare_cached(&sql)?
                .query_map(rusqlite::params_from_iter(batch), |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
                })?
                .collect::<rusqlite::Result<_>>()?;
            for (rowid, source, start, end) in rows {
                let text = crate::store::text::read_range(
                    conn,
                    source,
                    start as usize,
                    end as usize,
                    &Dictionary::None,
                )?;
                out.insert(rowid, text);
            }
        }
        Ok(out)
    }

    /// The two candidate lists [`Engine::search_with`] fuses, as (chunk rowid, score), best
    /// first: the best `retrieval.chunk_candidates` live chunks of `namespace` inside `filter`'s
    /// windows, by vector (with `encoder`) and by BM25. For tests and diagnostics.
    #[doc(hidden)]
    pub fn candidate_lists_with(
        &self,
        namespace: &str,
        query: &str,
        filter: &SearchFilter,
        encoder: &dyn Encoder,
    ) -> Result<(Candidates, Candidates)> {
        let encode = |q: &str| Ok(encoder.encode(&[q])?.pop().expect("one input"));
        let mut unused = self.query_trace(filter, None);
        self.lists(namespace, query, filter, encode, &mut unused)
    }

    /// The vector and BM25 candidate lists, each filtered inside its own search (#24).
    fn lists(
        &self,
        namespace: &str,
        query: &str,
        filter: &SearchFilter,
        encode: impl FnOnce(&str) -> Result<Vec<f32>>,
        trace: &mut QueryTrace,
    ) -> Result<(Candidates, Candidates)> {
        Namespace::new(namespace)?;
        if query.trim().is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let r = &self.config.retrieval;
        let n = r.chunk_candidates;
        // Encoded before the lock, so the embedder never runs while the filter table is held.
        let vector_on = self.models.is_some() && r.w_vector != 0.0;
        let query_vec = if !vector_on {
            None
        } else if let Some(left) = self.backoff_left(EMBEDDER) {
            trace.vector = Stage::Off(Off::Unavailable);
            trace.notes.push(Self::backoff_note("vector", left));
            None
        } else {
            let start = Instant::now();
            match encode(query) {
                Ok(vector) => {
                    trace.ms.encode = elapsed_ms(start);
                    Some(vector)
                }
                Err(e) if is_derived(&e) => {
                    trace.vector = Stage::Off(Off::Unavailable);
                    trace.notes.push(self.degrade(EMBEDDER, "vector", &e));
                    None
                }
                Err(e) => return Err(e),
            }
        };
        let start = Instant::now();
        // Held for both lists. Lock order: chunk_meta, then a vector slot or keyword_docs.
        let mut guard = self
            .chunk_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.refresh(self.store.conn())?;
        let meta: &ChunkMeta = &guard;
        let Some(ns_id) = meta.ns_id(namespace) else {
            return Ok((Vec::new(), Vec::new()));
        };
        let accept = |rowid: i64| meta.accepts(rowid, ns_id, filter);
        let count = query_vec.is_some().then(|| meta.count(ns_id, filter));
        trace.eligible_chunks = count;
        trace.ms.filter = elapsed_ms(start);
        // Lists run one after the other; parallel lists and time budgets are #29.
        let vec_hits: Vec<(i64, f64)> = if let Some((q, count)) = query_vec.zip(count) {
            let start = Instant::now();
            match self.vector_search_in(&q, n, Some((&accept, count))) {
                Ok((found, route)) => {
                    self.recover(EMBEDDER);
                    trace.vector = Stage::Ran;
                    trace.vector_route = Some(route);
                    trace.ms.vector = elapsed_ms(start);
                    found
                        .into_iter()
                        .map(|h| (h.rowid, f64::from(h.score)))
                        .collect()
                }
                Err(e) if is_derived(&e) => {
                    trace.vector = Stage::Off(Off::Unavailable);
                    trace.notes.push(self.degrade(EMBEDDER, "vector", &e));
                    Vec::new()
                }
                Err(e) => return Err(e),
            }
        } else {
            Vec::new()
        };
        let bm25_hits = if r.w_bm25 != 0.0 {
            let start = Instant::now();
            let hits = self.keyword_list(namespace, query, n, &accept)?;
            trace.bm25 = Stage::Ran;
            trace.ms.bm25 = elapsed_ms(start);
            hits
        } else {
            Vec::new()
        };
        if vector_on {
            trace.vector_stale = self.stale_chunks()?;
        }
        trace.vector_candidates = vec_hits.len();
        trace.bm25_candidates = bm25_hits.len();
        Ok((vec_hits, bm25_hits))
    }

    /// Bytes and full loads of the in-memory filter table, after bringing it up to date. For
    /// diagnostics and the footprint report.
    #[doc(hidden)]
    pub fn filter_table_stats(&self) -> Result<(usize, u64)> {
        let mut m = self
            .chunk_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        m.refresh(self.store.conn())?;
        Ok((m.bytes(), m.full_loads()))
    }

    /// The source identity of each chunk in `rowids` that still exists in `namespace` and
    /// belongs to its source's latest version. The candidate lists already hold only such
    /// chunks (#24); this maps them to sources and checks again against the store.
    fn sources_of(&self, namespace: &str, rowids: &[i64]) -> Result<HashMap<i64, String>> {
        source_lookup(self.store.conn(), namespace, rowids)
    }

    /// Deletes a source and everything derived from it: every version, its text, spans, chunks,
    /// redactions, keyword-index entries and vectors (`store::delete`). Returns whether the
    /// source existed. The deleted vectors are erased from the vector files, with or without
    /// a configured embedder.
    pub fn delete(&mut self, namespace: &str, source: &str) -> Result<bool> {
        Namespace::new(namespace)?;
        let d = delete::delete_source(self.store.conn(), namespace, source)?;
        if d.found || !d.chunks.is_empty() {
            self.finish_removals(Some(&d.removed))?;
        }
        Ok(d.found)
    }

    /// Purges the vectors of deleted chunks from every vector file (erasing them), then scrubs the database files.
    fn finish_removals(&self, removed: Option<&keyword::Removed>) -> Result<()> {
        let conn = self.store.conn();
        let pending = delete::pending(conn)?;
        if !pending.is_empty() {
            let mut own = Vec::new();
            for s in self.models.iter().flat_map(VectorModels::slots) {
                let mut v = s.lock();
                v.purge(conn, &pending)?;
                own.push(v.file().path().to_path_buf());
            }
            let own: Vec<&Path> = own.iter().map(PathBuf::as_path).collect();
            delete::purge_vectors(conn, &self.dir, &own, &pending)?;
            // The postings file holds the deleted text's terms. Drop it (like the HNSW index);
            // the next `run_jobs` rebuilds it, and searches use FTS5 until then. A crash before
            // this reruns it at open.
            self.keyword_docs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .release_postings();
            postings::remove(conn, &self.dir)?;
        }
        // Scrub before the removal is recorded as done: a crash in between is finished at open.
        delete::scrub(conn, removed)?;
        if !pending.is_empty() {
            delete::clear_pending(conn, &pending)?;
            delete::checkpoint(conn)?;
        }
        Ok(())
    }

    /// Closes the engine and releases the store lock. Dropping it does the same.
    pub fn close(self) {}
}

impl Drop for Engine {
    /// Saves the HNSW index if enough changed since its last save (see `Vectors::close_index`).
    fn drop(&mut self) {
        for s in self.models.iter().flat_map(VectorModels::slots) {
            if let Err(e) = s.lock().close_index(self.store.conn()) {
                tracing::warn!(error = %e, "could not save the hnsw index");
            }
        }
    }
}

/// The `unindex` job: drops a removed chunk from the keyword index, then from the vectors.
struct Unindex {
    keyword: Arc<dyn jobs::Handler>,
    vectors: Vec<Arc<Mutex<Vectors>>>,
}

impl jobs::Handler for Unindex {
    fn run(&self, conn: &Connection, batch: &[jobs::Job]) -> Vec<jobs::Outcome> {
        let mut out = self.keyword.run(conn, batch);
        let ok: Vec<i64> = batch
            .iter()
            .zip(&out)
            .filter(|(_, o)| o.is_ok())
            .map(|(j, _)| j.target_id)
            .collect();
        for v in &self.vectors {
            let mut v = v.lock().unwrap_or_else(|p| p.into_inner());
            if let Err(e) = v.remove(conn, &ok) {
                let e = e.to_string();
                for o in out.iter_mut().filter(|o| o.is_ok()) {
                    *o = Err(e.clone());
                }
            }
        }
        out
    }
}

/// The error for a model name the catalogue has no `kind` model for.
fn uncatalogued(name: &str, kind: &str) -> Error {
    Error::Model {
        model: name.to_owned(),
        detail: format!(
            "not in the catalogue (known {kind}s: {})",
            models::CATALOGUE
                .iter()
                .filter(|m| m.kind == kind)
                .map(|m| m.name)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// How the configured models load: shared by the embedders and the reranker.
fn model_options(config: &Config) -> EmbedderOptions {
    let m = &config.models;
    EmbedderOptions {
        models_dir: models::models_dir(m.dir.as_deref()),
        allow_download: m.download,
        threads: m.threads,
        idle_unload: (m.idle_unload_secs > 0)
            .then(|| std::time::Duration::from_secs(m.idle_unload_secs)),
    }
}

/// Brings the store's embedder state in line with the configured model `configured` (#22): a
/// new or pre-#22 store makes it active; a store whose active model differs builds it in the
/// background; a build of any other model is abandoned. Then removes the vectors of every model
/// that is neither active nor building.
fn settle_embedder_state(
    conn: &Connection,
    dir: &Path,
    configured: i64,
) -> Result<vectors::EmbedderState> {
    let state = match vectors::embedder_state(conn)? {
        None => vectors::EmbedderState {
            active: configured,
            building: None,
        },
        Some(s) if s.active == configured => vectors::EmbedderState {
            building: None,
            ..s
        },
        Some(s) => vectors::EmbedderState {
            building: Some(configured),
            ..s
        },
    };
    vectors::set_embedder_state(conn, state)?;
    let keep: Vec<i64> = std::iter::once(state.active)
        .chain(state.building)
        .collect();
    vectors::gc(conn, dir, &keep)?;
    Ok(state)
}

/// The embedder of a model recorded in the store (the active model during a change) and its
/// dimension. The embedder is `None` when the model is no longer in the catalogue at the
/// recorded revision: its vectors stay searchable by vector, but queries cannot be encoded.
fn stored_embedder(
    conn: &Connection,
    id: i64,
    opts: &EmbedderOptions,
) -> Result<(Option<Embedder>, usize)> {
    let (name, version, dim): (String, String, Option<i64>) = conn.query_row(
        "SELECT name, version, dim FROM model WHERE id = ?1",
        [id],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )?;
    let spec = models::embedder_spec(&name).filter(|s| s.revision == version);
    if spec.is_none() {
        tracing::warn!(model = %name, %version, "active model is not in the catalogue; vector search is unavailable until re-embedding completes");
    }
    let dim = dim
        .map(|d| d as usize)
        .or(spec.map(|s| s.dim))
        .ok_or_else(|| Error::Model {
            model: name.clone(),
            detail: "the model registry does not record its dimension".into(),
        })?;
    Ok((spec.map(|s| Embedder::new(s, opts.clone())), dim))
}

fn parse_time(t: &str) -> Option<i64> {
    time::iso8601(t)
        .or_else(|| time::longmemeval(t))
        .or_else(|| time::locomo(t))
}

/// A harness document as a normalised source.
fn document_source(doc: &Document) -> Result<normalise::Source> {
    let when = parse_time(&doc.time);
    if doc.parts.is_empty() {
        let mut src = normalise::normalise(
            Format::Text,
            &doc.id,
            doc.text.as_bytes(),
            Options::default(),
        )?
        .remove(0);
        src.created_at = when;
        return Ok(src);
    }
    let mut b = Builder::default();
    for (i, part) in doc.parts.iter().enumerate() {
        let who = doc
            .speakers
            .get(i)
            .map(String::as_str)
            .filter(|s| !s.is_empty() && *s != "?");
        let (role, speaker) = match who {
            Some(r @ ("user" | "assistant")) => (Some(r.to_owned()), None),
            other => (None, other.map(str::to_owned)),
        };
        b.message(
            part,
            Meta {
                role,
                speaker,
                event_time: when,
                external_id: None,
            },
        );
    }
    Ok(b.finish(doc.id.clone(), Kind::Conversation, when))
}

/// The SQL of [`source_lookup`] for `n` chunk rowids: `?1` is the namespace, `?2..` the rowids.
///
/// It is `CROSS JOIN` on purpose. In SQLite that fixes the join order, so the candidate chunks
/// (by integer primary key) drive it. With a plain `JOIN` the planner starts from `source` through
/// its `(namespace, identity, version)` index, runs the `max(version)` subquery for every source in
/// the namespace and only then probes `chunk`: search time grew with the store (#29). Do not
/// "clean it up".
fn source_lookup_sql(n: usize) -> String {
    let marks = (0..n)
        .map(|i| format!("?{}", i + 2))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "SELECT c.rowid, s.identity FROM chunk c CROSS JOIN source s ON s.id = c.source_id \
         WHERE s.namespace = ?1 AND c.rowid IN ({marks}) \
         AND s.version = (SELECT max(v.version) FROM source v \
                          WHERE v.namespace = ?1 AND v.identity = s.identity)"
    )
}

/// The identity of each chunk's source, for the chunks of `namespace` whose source is the latest
/// version. Foreign-namespace, old-version and missing rowids are left out.
fn source_lookup(
    conn: &Connection,
    namespace: &str,
    rowids: &[i64],
) -> Result<HashMap<i64, String>> {
    // Under SQLite's default limit of 999 bound parameters, with one for the namespace.
    const BATCH: usize = 900;
    let mut out = HashMap::with_capacity(rowids.len());
    for batch in rowids.chunks(BATCH) {
        let mut stmt = conn.prepare_cached(&source_lookup_sql(batch.len()))?;
        let params = std::iter::once(rusqlite::types::Value::from(namespace.to_string()))
            .chain(batch.iter().map(|&r| rusqlite::types::Value::from(r)));
        let rows = stmt.query_map(rusqlite::params_from_iter(params), |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
        })?;
        for row in rows {
            let (rowid, identity) = row?;
            out.insert(rowid, identity);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::{Chars, Chunker};
    use crate::normalise::{Format, Options, Source};

    fn put(store: &Store, ns: &str, id: &str, body: &str) {
        let src: Source =
            normalise::normalise(Format::Text, id, body.as_bytes(), Options::default())
                .expect("normalise")
                .remove(0);
        ingest::ingest(
            store.conn(),
            &Namespace::new(ns).unwrap(),
            &src,
            &Chunker {
                max: 120,
                overlap: 0,
                measure: Chars,
            },
            &Dictionary::None,
        )
        .unwrap();
    }

    fn rowids(store: &Store, ns: &str, id: &str) -> Vec<i64> {
        let mut st = store
            .conn()
            .prepare(
                "SELECT c.rowid FROM chunk c JOIN source s ON s.id = c.source_id \
                 WHERE s.namespace = ?1 AND s.identity = ?2 ORDER BY c.rowid",
            )
            .unwrap();
        st.query_map([ns, id], |r| r.get(0))
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
    }

    #[test]
    fn source_lookup_is_driven_by_chunk_rowids() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("memory.db")).unwrap();
        for i in 0..300 {
            put(
                &store,
                "ns",
                &format!("src-{i}"),
                &format!("note number {i}"),
            );
        }
        // 700 rowids, like a real candidate set: a plain JOIN only goes wrong from a few hundred up.
        let sql = source_lookup_sql(700);
        let mut st = store
            .conn()
            .prepare(&format!("EXPLAIN QUERY PLAN {sql}"))
            .unwrap();
        let n = 700usize + 1;
        let params: Vec<rusqlite::types::Value> = std::iter::once("ns".to_string().into())
            .chain((1..n as i64).map(rusqlite::types::Value::from))
            .collect();
        let plan: Vec<String> = st
            .query_map(rusqlite::params_from_iter(params), |r| {
                r.get::<_, String>(3)
            })
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        let first = plan.first().expect("plan has steps");
        assert!(
            first.starts_with("SEARCH c ") && first.contains("INTEGER PRIMARY KEY"),
            "chunk rowids must drive the lookup: {plan:?}"
        );
        for step in &plan {
            let on_s = step.contains(" s ") || step.ends_with(" s");
            assert!(
                !(on_s && (step.contains("namespace") || step.starts_with("SCAN"))),
                "source must not be searched or scanned by namespace: {plan:?}"
            );
        }
    }

    #[test]
    fn source_lookup_drops_foreign_old_and_missing_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("memory.db")).unwrap();
        put(&store, "a", "keep", "kept text");
        put(&store, "b", "other", "foreign text");
        put(&store, "a", "rewritten", "first version text");
        let old = rowids(&store, "a", "rewritten");
        put(&store, "a", "rewritten", "second version text, changed");
        let all = rowids(&store, "a", "rewritten");
        let new: Vec<i64> = all.iter().copied().filter(|r| !old.contains(r)).collect();
        assert!(!old.is_empty() && !new.is_empty());
        let keep = rowids(&store, "a", "keep");
        let foreign = rowids(&store, "b", "other");

        let mut ask: Vec<i64> = [&keep, &foreign, &old, &new]
            .into_iter()
            .flatten()
            .copied()
            .collect();
        ask.push(9_999_999);
        let got = source_lookup(store.conn(), "a", &ask).unwrap();

        let mut want = HashMap::new();
        for r in &keep {
            want.insert(*r, "keep".to_string());
        }
        for r in &new {
            want.insert(*r, "rewritten".to_string());
        }
        assert_eq!(got, want);
    }
}
