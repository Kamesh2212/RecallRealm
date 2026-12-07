//! Which model's vectors search uses, and which model is being built (issue #22, ADR-0005).
//!
//! The `embedder_state` row names the `active` model (search uses its vectors) and the model
//! being `building` after `models.embedder` changed, or none. Everything else on disk or in the
//! database that belongs to another model is garbage: [`gc`] removes it.

use std::path::Path;

use rusqlite::{Connection, OptionalExtension, params};

use super::{Hnsw, hnsw, state_name};
use crate::error::Result;

/// The store's embedder state: (active model id, building model id).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbedderState {
    /// The model whose vectors search uses.
    pub active: i64,
    /// The model being built, if any.
    pub building: Option<i64>,
}

/// Reads the embedder state, `None` when no engine with an embedder has opened the store yet.
pub fn embedder_state(conn: &Connection) -> Result<Option<EmbedderState>> {
    Ok(conn
        .query_row(
            "SELECT active, building FROM embedder_state WHERE id = 1",
            [],
            |r| {
                Ok(EmbedderState {
                    active: r.get(0)?,
                    building: r.get(1)?,
                })
            },
        )
        .optional()?)
}

/// Writes the embedder state.
pub fn set_embedder_state(conn: &Connection, s: EmbedderState) -> Result<()> {
    conn.execute(
        "INSERT INTO embedder_state(id, active, building) VALUES (1, ?1, ?2)
         ON CONFLICT(id) DO UPDATE SET active = excluded.active, building = excluded.building",
        params![s.active, s.building],
    )?;
    Ok(())
}

/// The model id a store file belongs to, if it is one of a model's vector or index files
/// (`vectors-<id>.rrv`, `vectors-<id>.rrv.purge`, `hnsw-<id>.rri`, `hnsw-<id>.rri.tmp`).
fn file_model(name: &str) -> Option<i64> {
    let (rest, exts): (&str, &[&str]) = match name.strip_prefix("vectors-") {
        Some(r) => (r, &[".rrv", ".rrv.purge"]),
        None => (name.strip_prefix("hnsw-")?, &[".rri", ".rri.tmp"]),
    };
    exts.iter()
        .find_map(|e| rest.strip_suffix(e))
        .and_then(|id| id.parse().ok())
}

/// The model id of a vector file set aside as corrupt (`vectors-<id>.rrv.corrupt-<digits>`).
/// Aside files are derived data: deletion and [`gc`] remove them whole.
pub fn aside_model(name: &str) -> Option<i64> {
    let (id, ms) = name.strip_prefix("vectors-")?.split_once(".rrv.corrupt-")?;
    if ms.is_empty() || !ms.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    id.parse().ok()
}

/// Removes every model's vectors except those of `keep`: their vector and HNSW files (and the
/// temporary files of an interrupted write), their `vector` rows and their `index_state` rows.
/// Returns how many files were removed. Their vector files set aside as corrupt are removed too;
/// those of kept models stay.
pub fn gc(conn: &Connection, dir: &Path, keep: &[i64]) -> Result<usize> {
    let mut removed = 0;
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        let model = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| file_model(n).or_else(|| aside_model(n)));
        if model.is_some_and(|m| !keep.contains(&m)) {
            hnsw::remove_if_exists(&path)?;
            removed += 1;
        }
    }
    let keep_state: Vec<String> = keep
        .iter()
        .flat_map(|&m| [state_name(m), Hnsw::state_name(m)])
        .collect();
    let stale: Vec<String> = conn
        .prepare("SELECT name FROM index_state WHERE name LIKE 'vector:%' OR name LIKE 'hnsw-%'")?
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<Vec<String>>>()?
        .into_iter()
        .filter(|n| !keep_state.contains(n))
        .collect();
    for n in &stale {
        conn.execute("DELETE FROM index_state WHERE name = ?1", [n])?;
    }
    let has_copy = conn
        .query_row(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'vector'",
            [],
            |_| Ok(()),
        )
        .optional()?
        .is_some();
    if has_copy {
        let models: Vec<i64> = conn
            .prepare("SELECT DISTINCT model FROM vector")?
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        for m in models.into_iter().filter(|m| !keep.contains(m)) {
            conn.execute("DELETE FROM vector WHERE model = ?1", [m])?;
        }
    }
    if removed > 0 || !stale.is_empty() {
        tracing::info!(files = removed, keep = ?keep, "removed other models' vectors");
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::{aside_model, file_model};

    #[test]
    fn file_names() {
        assert_eq!(file_model("vectors-3.rrv"), Some(3));
        assert_eq!(file_model("vectors-3.rrv.purge"), Some(3));
        assert_eq!(file_model("hnsw-12.rri"), Some(12));
        assert_eq!(file_model("hnsw-12.rri.tmp"), Some(12));
        assert_eq!(file_model("vectors-3.rrv.corrupt-123"), None);
        assert_eq!(file_model("vectors-x.rrv"), None);
        assert_eq!(file_model("memory.db"), None);
    }

    #[test]
    fn aside_names() {
        assert_eq!(aside_model("vectors-3.rrv.corrupt-123"), Some(3));
        assert_eq!(aside_model("vectors-3.rrv.corrupt-"), None);
        assert_eq!(aside_model("vectors-3.rrv.corrupt-12x"), None);
        assert_eq!(aside_model("vectors-3.rrv"), None);
        assert_eq!(aside_model("vectors-3.rrv.purge"), None);
        assert_eq!(aside_model("vectors-x.rrv.corrupt-1"), None);
        assert_eq!(aside_model("hnsw-3.rri"), None);
    }
}
