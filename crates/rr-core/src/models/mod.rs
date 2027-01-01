//! Local models (ADR-0005, ADR-0008): a catalogue of pinned, checksummed ONNX encoders, their
//! installation into a models directory, and the embedder runtime.
//!
//! No model is generative: the catalogue holds small encoders only. Model files are fetched
//! once from a pinned revision and verified by SHA-256, or installed offline from a directory
//! that already holds them; after that nothing leaves the machine. Every model in use is
//! recorded in the store's `model` table, so each vector can name the model that produced it.

mod batch;
mod catalogue;
mod embedder;
mod fetch;
mod lazy;
mod reranker;

use std::path::PathBuf;

use rusqlite::{Connection, OptionalExtension, params};

pub use catalogue::{CATALOGUE, embedder_spec, reranker_spec};
pub use embedder::{Embedder, EmbedderOptions, Input};
pub use fetch::{download, ensure, install_from, is_installed, verify};
pub use reranker::{PairScorer, Reranker};

use crate::error::Result;

/// How token vectors become one text vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    /// The first token's vector (BGE).
    Cls,
    /// The mean of the token vectors under the attention mask (sentence-transformers).
    Mean,
}

/// One file of a model, as published at its pinned revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileSpec {
    /// Path within the repository.
    pub path: &'static str,
    /// SHA-256 of the content, lowercase hex.
    pub sha256: &'static str,
    /// Size in bytes.
    pub size: u64,
}

/// A catalogued model: where it comes from, what it is, and how to run it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelSpec {
    /// The name used in configuration (`models.embedder`).
    pub name: &'static str,
    /// `embedder` or `reranker`, as stored in `model.kind`.
    pub kind: &'static str,
    /// Hugging Face repository the files come from.
    pub repo: &'static str,
    /// Pinned commit of that repository; stored as the model version.
    pub revision: &'static str,
    /// Every file needed to run the model.
    pub files: &'static [FileSpec],
    /// Which of `files` is the ONNX graph.
    pub onnx: &'static str,
    /// Output dimension.
    pub dim: usize,
    /// Pooling of token vectors.
    pub pooling: Pooling,
    /// Prepended to queries (empty when the model expects none).
    pub query_prefix: &'static str,
    /// Prepended to passages (empty when the model expects none).
    pub passage_prefix: &'static str,
}

impl ModelSpec {
    /// Total download size in bytes.
    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

/// The models directory: `configured` if given, else `RR_MODELS_DIR`, else the platform's
/// per-user data directory. Shared by every store of the user, so a model is fetched once.
pub fn models_dir(configured: Option<&str>) -> PathBuf {
    if let Some(d) = configured.filter(|d| !d.is_empty()) {
        return PathBuf::from(d);
    }
    if let Some(d) = std::env::var_os("RR_MODELS_DIR").filter(|d| !d.is_empty()) {
        return PathBuf::from(d);
    }
    let env = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let base = if cfg!(windows) {
        env("LOCALAPPDATA").map(|d| d.join("RecallRealm"))
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|d| d.join("Library/Application Support/RecallRealm"))
    } else {
        env("XDG_DATA_HOME")
            .map(|d| d.join("recallrealm"))
            .or_else(|| env("HOME").map(|d| d.join(".local/share/recallrealm")))
    };
    base.unwrap_or_else(|| PathBuf::from(".recallrealm"))
        .join("models")
}

/// Records `spec` in the store's model registry (the `model` table) and returns its id.
/// Idempotent: the same name, revision and kind always map to the same id.
pub fn register(conn: &Connection, spec: &ModelSpec) -> Result<i64> {
    let find = |conn: &Connection| {
        conn.query_row(
            "SELECT id FROM model WHERE name = ?1 AND version = ?2 AND kind = ?3",
            params![spec.name, spec.revision, spec.kind],
            |r| r.get::<_, i64>(0),
        )
        .optional()
    };
    if let Some(id) = find(conn)? {
        return Ok(id);
    }
    conn.execute(
        "INSERT OR IGNORE INTO model (name, version, dim, kind) VALUES (?1, ?2, ?3, ?4)",
        params![spec.name, spec.revision, spec.dim as i64, spec.kind],
    )?;
    Ok(find(conn)?.expect("row just inserted"))
}
