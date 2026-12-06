//! The engine's error type. Every public function returns [`Result`].

/// Errors the engine reports to callers.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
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
}

/// Result type of the engine.
pub type Result<T> = std::result::Result<T, Error>;
