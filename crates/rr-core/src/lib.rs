//! RecallRealm core engine.
//!
//! The engine stores sources verbatim and derives everything else from them (see the design,
//! `docs/design/system-design.md`). This crate is the library; the Python binding (`rr-py`)
//! and later the daemon, CLI and MCP server are thin layers over it.

pub mod chunk;
pub mod codec;
pub mod config;
pub mod engine;
pub mod error;
pub mod filter;
pub mod id;
pub mod jobs;
pub mod keyword;
pub mod models;
pub mod normalise;
pub mod pack;
pub mod postings;
mod quote;
pub mod redact;
pub mod retrieval;
pub mod store;
pub mod trace;
pub mod vectors;

pub use config::{Config, Profile};
pub use engine::{
    BuildProgress, Document, EmbedderStatus, Engine, Hit, PackOptions, Packed, Passage,
    SearchOptions, Traced,
};
pub use error::{Error, Result};
pub use filter::{SearchFilter, TimeRange};
pub use trace::{HitTrace, ListRank, Off, PassageTrace, QueryTrace, Stage, StageMs};

/// The engine version, as built.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
