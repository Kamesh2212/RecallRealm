//! The engine's error type. Every public function returns [`Result`].

/// Errors the engine reports to callers.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A namespace name that breaks the naming rules.
    #[error("invalid namespace {name:?}: {reason}")]
    InvalidNamespace {
        /// The name as given.
        name: String,
        /// Which rule it breaks.
        reason: &'static str,
    },
    /// A span whose offsets do not fit the text it points into.
    #[error("invalid span {start}..{end} for text of {len} bytes")]
    InvalidSpan {
        /// Start offset in bytes.
        start: usize,
        /// End offset in bytes (exclusive).
        end: usize,
        /// Length of the text in bytes.
        len: usize,
    },
    /// The store was written by a newer engine; this one will not touch it.
    #[error(
        "store schema version {found} is newer than this engine supports ({supported}); \
         upgrade RecallRealm"
    )]
    NewerSchema {
        /// Schema version found in the store.
        found: u32,
        /// Newest schema version this engine knows.
        supported: u32,
    },
    /// Another engine (embedded or daemon) has this store open.
    #[error(
        "store is in use by another RecallRealm engine (lock held on {path}); \
         connect to that engine instead, or close it first"
    )]
    StoreLocked {
        /// The lock file.
        path: std::path::PathBuf,
    },
    /// An input that does not match the format it was given as.
    #[error("{format} input: {detail}")]
    Format {
        /// The format expected.
        format: String,
        /// What is wrong.
        detail: String,
    },
    /// A configuration that cannot be parsed or has unknown fields.
    #[error("config: {0}")]
    Config(#[from] serde_json::Error),
    /// A model that is unknown, not installed, fails its checksum or fails to run.
    #[error("model {model}: {detail}")]
    Model {
        /// The model's catalogue name.
        model: String,
        /// What went wrong.
        detail: String,
    },
    /// Stored data failed a checksum or does not fit together.
    #[error("corrupt store data: {0}")]
    Corrupt(String),
    /// An error from SQLite.
    #[error("store: {0}")]
    Sqlite(#[from] rusqlite::Error),
    /// A file system error.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

/// Result type of the engine.
pub type Result<T> = std::result::Result<T, Error>;
