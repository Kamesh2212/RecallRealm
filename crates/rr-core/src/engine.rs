//! The engine API (issue #9): the one interface the harness uses now and the daemon later.
//! Shaped like the harness's `MemorySystem`: open → ingest → search → delete → close.
//!
//! A store directory holds `memory.db` and `memory.lock`. Opening takes an exclusive lock on
//! `memory.lock` for as long as the engine is open (ADR-0008): a second engine on the same store,
//! embedded or daemon, fails with [`Error::StoreLocked`] instead of writing next to the first.
//! The operating system releases the lock if the process dies.

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use rusqlite::Connection;

use crate::codec::Dictionary;
use crate::config::Config;
use crate::error::{Error, Result};
use crate::id::Namespace;
use crate::models::{self, Embedder, EmbedderOptions};
use crate::normalise::{self, Builder, Format, Kind, Meta, Options, time};
use crate::redact;
use crate::store::Store;
use crate::store::delete;
use crate::store::ingest::JOB_UNINDEX;
use crate::store::ingest::{self, Ingested};
use crate::vectors::{self, Encoder, Vectors};
use crate::{jobs, keyword};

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
    /// Score after fusion (and reranking, when on).
    pub score: f32,
}

/// An open engine over one store.
#[derive(Debug)]
pub struct Engine {
    store: Store,
    config: Config,
    embedder: Option<(Embedder, i64)>,
    vectors: Option<Arc<Mutex<Vectors>>>,
    keyword_docs: Mutex<keyword::DocTable>,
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
        let embedder = match &config.models.embedder {
            Some(name) => {
                let spec = models::embedder_spec(name).ok_or_else(|| Error::Model {
                    model: name.clone(),
                    detail: format!(
                        "not in the catalogue (known: {})",
                        models::CATALOGUE
                            .iter()
                            .map(|m| m.name)
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                })?;
                let id = models::register(store.conn(), spec)?;
                settle_embedder_state(store.conn(), &dir, id)?;
                let m = &config.models;
                let opts = EmbedderOptions {
                    models_dir: models::models_dir(m.dir.as_deref()),
                    allow_download: m.download,
                    threads: m.threads,
                    idle_unload: (m.idle_unload_secs > 0)
                        .then(|| std::time::Duration::from_secs(m.idle_unload_secs)),
                };
                Some((Embedder::new(spec, opts), id))
            }
            None => None,
        };
        let vectors = match &embedder {
            Some((e, id)) => Some(Arc::new(Mutex::new(Vectors::open(
                store.conn(),
                &dir,
                *id,
                e.dim(),
                &config.vectors,
            )?))),
            None => None,
        };
        tracing::info!(store = %dir.display(), "engine opened");
        let engine = Self {
            store,
            config,
            embedder,
            vectors,
            keyword_docs: Mutex::new(keyword::DocTable::new()),
            dir,
            _lock: lock,
        };
        // A crash between a deletion's commit and the vector removal leaves work behind.
        if !delete::pending(engine.store.conn())?.is_empty() {
            engine.finish_removals()?;
        }
        Ok(engine)
    }

    /// The configuration in use.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The configured embedder and its id in the store's model registry, if any. The model
    /// loads on first use and unloads after `models.idle_unload_secs` unused.
    pub fn embedder(&self) -> Option<(&Embedder, i64)> {
        self.embedder.as_ref().map(|(e, id)| (e, *id))
    }

    /// The configured embedder's vectors, if any.
    pub fn vectors(&self) -> Option<MutexGuard<'_, Vectors>> {
        self.vectors
            .as_ref()
            .map(|v| v.lock().unwrap_or_else(|p| p.into_inner()))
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
    pub fn run_jobs(&mut self) -> Result<jobs::Stats> {
        let stats = self.drain_jobs()?;
        if let Some((embedder, _)) = &self.embedder {
            let embedder = embedder.clone();
            self.embed_pending(&embedder)?;
        }
        Ok(stats)
    }

    /// Like [`Engine::run_jobs`], embedding with `encoder` instead of the configured embedder
    /// (it must have the configured model's dimension). For tests and for callers that bring
    /// their own encoder.
    pub fn run_jobs_with(&mut self, encoder: &dyn Encoder) -> Result<jobs::Stats> {
        let stats = self.drain_jobs()?;
        self.embed_pending(encoder)?;
        Ok(stats)
    }

    fn drain_jobs(&mut self) -> Result<jobs::Stats> {
        let mut handlers = keyword::handlers();
        if let Some(v) = &self.vectors {
            let keyword = handlers[JOB_UNINDEX].clone();
            handlers.insert(
                JOB_UNINDEX.to_owned(),
                Arc::new(Unindex {
                    keyword,
                    vectors: v.clone(),
                }),
            );
        }
        jobs::drain(
            self.store.conn(),
            "engine",
            &handlers,
            crate::store::now_ms(),
            &jobs::Policy::default(),
        )
    }

    /// Embeds the chunks above the vectors' high-water mark; returns how many.
    fn embed_pending(&mut self, encoder: &dyn Encoder) -> Result<usize> {
        let Some(v) = &self.vectors else {
            return Ok(0);
        };
        let mut v = v.lock().unwrap_or_else(|p| p.into_inner());
        let n = v.catch_up(self.store.conn(), encoder)?;
        v.index_catch_up(self.store.conn())?;
        Ok(n)
    }

    /// The best `k` chunks of `namespace` for `query` by BM25 alone, as (chunk rowid, score),
    /// best first. Keeps the keyword index's per-chunk table in memory between calls.
    pub fn keyword_search(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
    ) -> Result<Vec<(i64, f64)>> {
        Namespace::new(namespace)?;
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
        )
    }

    /// Searches `namespace` for `query`, best first, at most `k` hits. `query_time` is the
    /// time the question is asked, for relative dates ("last week").
    ///
    /// Stub until retrieval lands (#23): returns no hits.
    pub fn search(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
        query_time: &str,
    ) -> Result<Vec<Hit>> {
        Namespace::new(namespace)?;
        let _ = (query, k, query_time);
        Ok(Vec::new())
    }

    /// Deletes a source and everything derived from it: every version, its text, spans, chunks,
    /// redactions, keyword-index entries and vectors (`store::delete`). Returns whether the
    /// source existed. The vector files are rewritten without the deleted vectors, with or without
    /// a configured embedder.
    pub fn delete(&mut self, namespace: &str, source: &str) -> Result<bool> {
        Namespace::new(namespace)?;
        let d = delete::delete_source(self.store.conn(), namespace, source)?;
        if d.found || !d.chunks.is_empty() {
            self.finish_removals()?;
        }
        Ok(d.found)
    }

    /// Purges the vectors of deleted chunks from every vector file (rewriting them without any
    /// trace of the chunks), then scrubs the database files.
    fn finish_removals(&self) -> Result<()> {
        let conn = self.store.conn();
        let pending = delete::pending(conn)?;
        if !pending.is_empty() {
            let own = match &self.vectors {
                Some(v) => {
                    let mut v = v.lock().unwrap_or_else(|p| p.into_inner());
                    v.purge(conn, &pending)?;
                    Some(v.file().path().to_path_buf())
                }
                None => None,
            };
            delete::purge_vectors(conn, &self.dir, own.as_deref(), &pending)?;
            delete::clear_pending(conn, &pending)?;
        }
        delete::scrub(conn)
    }

    /// Closes the engine and releases the store lock. Dropping it does the same.
    pub fn close(self) {}
}

impl Drop for Engine {
    /// Saves the HNSW index if enough changed since its last save (see `Vectors::close_index`).
    fn drop(&mut self) {
        if let Some(v) = &self.vectors {
            let mut v = v.lock().unwrap_or_else(|p| p.into_inner());
            if let Err(e) = v.close_index(self.store.conn()) {
                tracing::warn!(error = %e, "could not save the hnsw index");
            }
        }
    }
}

/// The `unindex` job: drops a removed chunk from the keyword index, then from the vectors.
struct Unindex {
    keyword: Arc<dyn jobs::Handler>,
    vectors: Arc<Mutex<Vectors>>,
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
        let mut v = self.vectors.lock().unwrap_or_else(|p| p.into_inner());
        if let Err(e) = v.remove(conn, &ok) {
            let e = e.to_string();
            for o in out.iter_mut().filter(|o| o.is_ok()) {
                *o = Err(e.clone());
            }
        }
        out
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
