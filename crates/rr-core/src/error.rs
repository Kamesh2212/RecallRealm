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
    /// An error from SQLite.
    #[error("store: {0}")]
    Sqlite(#[from] rusqlite::Error),
    /// A file system error.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

/// Result type of the engine.
pub type Result<T> = std::result::Result<T, Error>;
