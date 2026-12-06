//! The engine API (issue #9): the one interface the harness uses now and the daemon later.
//! Shaped like the harness's `MemorySystem`: open → ingest → search → delete → close.
//!
//! A store directory holds `memory.db` and `memory.lock`. Opening takes an exclusive lock on
//! `memory.lock` for as long as the engine is open (ADR-0008): a second engine on the same store,
//! embedded or daemon, fails with [`Error::StoreLocked`] instead of writing next to the first.
//! The operating system releases the lock if the process dies.

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

use crate::codec::Dictionary;
use crate::config::Config;
use crate::error::{Error, Result};
use crate::id::Namespace;
use crate::models::{self, Embedder, EmbedderOptions};
use crate::normalise::{self, Builder, Format, Kind, Meta, Options, time};
use crate::redact;
use crate::store::Store;
use crate::store::ingest::{self, Ingested};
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
        tracing::info!(store = %dir.display(), "engine opened");
        Ok(Self {
            store,
            config,
            embedder,
            dir,
            _lock: lock,
        })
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

    /// Runs the background jobs that are due now (keyword indexing) until none is left. Hooks
    /// leave this to a worker pool; batch callers (the SDK, the harness) call it after ingest.
    pub fn run_jobs(&mut self) -> Result<jobs::Stats> {
        jobs::drain(
            self.store.conn(),
            "engine",
            &keyword::handlers(),
            crate::store::now_ms(),
            &jobs::Policy::default(),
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

    /// Deletes a source and everything derived from it.
    ///
    /// Stub until deletion lands (#15): returns whether anything was deleted (never, yet).
    pub fn delete(&mut self, namespace: &str, source: &str) -> Result<bool> {
        Namespace::new(namespace)?;
        let _ = source;
        Ok(false)
    }

    /// Closes the engine and releases the store lock. Dropping it does the same.
    pub fn close(self) {}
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
