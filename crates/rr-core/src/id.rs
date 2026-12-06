//! Content-derived identifiers (ADR-0009).
//!
//! An id is `H(namespace, content hash, offsets)`: re-ingesting the same content is a no-op,
//! and the same text in two namespaces stays two independent records. `H` is BLAKE3 in
//! derive-key mode with a fixed context string, over length-prefixed fields, so no two
//! different inputs can produce the same byte stream.

use std::fmt;

use crate::error::{Error, Result};

const SPAN_CONTEXT: &str = "recallrealm 2026-12 span id";
const MAX_NAMESPACE_BYTES: usize = 64;

/// A validated namespace name: 1 to 64 bytes of `a-z`, `0-9`, `.`, `_` or `-`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Namespace(String);

impl Namespace {
    /// Validates and wraps a namespace name.
    pub fn new(name: &str) -> Result<Self> {
        let bad = |reason| Error::InvalidNamespace {
            name: name.to_owned(),
            reason,
        };
        if name.is_empty() {
            return Err(bad("empty"));
        }
        if name.len() > MAX_NAMESPACE_BYTES {
            return Err(bad("longer than 64 bytes"));
        }
        if !name
            .bytes()
            .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-'))
        {
            return Err(bad("only a-z, 0-9, '.', '_' and '-' are allowed"));
        }
        Ok(Self(name.to_owned()))
    }

    /// The name.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// BLAKE3 hash of a source's normalised text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContentHash([u8; 32]);

impl ContentHash {
    /// Hashes `text`.
    pub fn of(text: &[u8]) -> Self {
        Self(*blake3::hash(text).as_bytes())
    }

    /// The raw hash bytes.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Identifier of a span: a byte range of one source's normalised text in one namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SpanId([u8; 16]);

impl SpanId {
    /// Derives the id of `text[start..end]` for a source whose normalised text hashes to
    /// `content`. Fails if the range is empty, reversed or past the end of the text.
    pub fn derive(
        ns: &Namespace,
        content: &ContentHash,
        text_len: usize,
        start: usize,
        end: usize,
    ) -> Result<Self> {
        if start >= end || end > text_len {
            return Err(Error::InvalidSpan {
                start,
                end,
                len: text_len,
            });
        }
        let mut h = blake3::Hasher::new_derive_key(SPAN_CONTEXT);
        h.update(&(ns.as_str().len() as u64).to_le_bytes());
        h.update(ns.as_str().as_bytes());
        h.update(content.as_bytes());
        h.update(&(start as u64).to_le_bytes());
        h.update(&(end as u64).to_le_bytes());
        let mut id = [0u8; 16];
        id.copy_from_slice(&h.finalize().as_bytes()[..16]);
        tracing::trace!(namespace = ns.as_str(), start, end, "derived span id");
        Ok(Self(id))
    }

    /// The raw id bytes.
    pub fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }
}

impl fmt::Display for SpanId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}
