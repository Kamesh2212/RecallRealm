//! The canonical store: one SQLite database in WAL mode (ADR-0002).
//!
//! [`Store::open`] applies the pragmas, then brings the schema up to date with forward-only
//! migrations. Before migrating a store that already has data, it writes a backup copy next to
//! the database. [`Store::doctor`] checks the store for damage and inconsistencies.

pub mod delete;
mod doctor;
pub mod ingest;
pub mod text;

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::Connection;

pub use doctor::{Finding, Report};

use crate::error::{Error, Result};

/// Schema migrations, in order. Migration `i` (0-based) moves the store to version `i + 1`.
/// Never edit or reorder an entry that has shipped: add a new one.
const MIGRATIONS: &[&str] = &[
    include_str!("migrations/0001_core.sql"),
    include_str!("migrations/0002_index_state.sql"),
    include_str!("migrations/0003_write_path.sql"),
    include_str!("migrations/0004_redaction.sql"),
    include_str!("migrations/0005_job_runner.sql"),
    include_str!("migrations/0006_keyword.sql"),
    include_str!("migrations/0007_keyword_seq.sql"),
    include_str!("migrations/0008_deletion.sql"),
    include_str!("migrations/0009_embedder_state.sql"),
    include_str!("migrations/0010_chunk_filter.sql"),
    include_str!("migrations/0011_keyword_postings.sql"),
    include_str!("migrations/0012_fast_delete.sql"),
];

/// The schema version this engine writes.
pub const SCHEMA_VERSION: u32 = MIGRATIONS.len() as u32;

const PRAGMAS: &str = "
    PRAGMA journal_mode = WAL;
    PRAGMA synchronous = NORMAL;
    PRAGMA foreign_keys = ON;
    PRAGMA secure_delete = ON;
    PRAGMA temp_store = MEMORY;
    PRAGMA cache_size = -32768;
    PRAGMA mmap_size = 268435456;
    PRAGMA busy_timeout = 5000;
";

/// An open canonical store.
#[derive(Debug)]
pub struct Store {
    conn: Connection,
    path: PathBuf,
    backup: Option<PathBuf>,
}

impl Store {
    /// Opens (or creates) the store at `path` and migrates it to [`SCHEMA_VERSION`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_at_version(path, SCHEMA_VERSION)
    }

    /// Opens the store and migrates it only up to `target`. For upgrade tests.
    #[doc(hidden)]
    pub fn open_at_version(path: impl AsRef<Path>, target: u32) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut conn = Connection::open(&path)?;
        conn.execute_batch(PRAGMAS)?;
        let backup = migrate(&mut conn, &path, target)?;
        Ok(Self { conn, path, backup })
    }

    /// The schema version of the open store.
    pub fn schema_version(&self) -> Result<u32> {
        user_version(&self.conn)
    }

    /// The backup written before this open's migration, if one was needed.
    pub fn backup_path(&self) -> Option<&Path> {
        self.backup.as_deref()
    }

    /// The database file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The underlying connection, for the engine's own modules.
    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    /// Checks the store; see [`Report`].
    pub fn doctor(&self) -> Result<Report> {
        doctor::run(&self.conn)
    }
}

fn user_version(conn: &Connection) -> Result<u32> {
    Ok(conn.query_row("PRAGMA user_version", [], |r| r.get(0))?)
}

fn has_data(conn: &Connection) -> Result<bool> {
    let tables: i64 = conn.query_row(
        "SELECT count(*) FROM sqlite_schema WHERE type = 'table' AND name NOT LIKE 'sqlite_%'",
        [],
        |r| r.get(0),
    )?;
    Ok(tables > 0)
}

/// Unix time in milliseconds.
pub(crate) fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Brings `conn` from its version up to `target`, one transaction per migration. Returns the
/// backup path if a backup was taken.
fn migrate(conn: &mut Connection, path: &Path, target: u32) -> Result<Option<PathBuf>> {
    let target = target.min(SCHEMA_VERSION);
    let found = user_version(conn)?;
    if found > SCHEMA_VERSION {
        return Err(Error::NewerSchema {
            found,
            supported: SCHEMA_VERSION,
        });
    }
    if found >= target {
        return Ok(None);
    }
    let backup = if has_data(conn)? {
        Some(backup(conn, path, found)?)
    } else {
        None
    };
    for v in found..target {
        let tx = conn.transaction()?;
        tx.execute_batch(MIGRATIONS[v as usize])?;
        tx.pragma_update(None, "user_version", v + 1)?;
        tx.commit()?;
        tracing::info!(from = v, to = v + 1, "migrated store schema");
    }
    Ok(backup)
}

/// Copies the live database (WAL included) to `<db>.v<version>-<unix ms>.bak`.
fn backup(conn: &Connection, path: &Path, version: u32) -> Result<PathBuf> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let dest = path.with_file_name(format!("{name}.v{version}-{}.bak", now_ms()));
    let mut out = Connection::open(&dest)?;
    rusqlite::backup::Backup::new(conn, &mut out)?.run_to_completion(
        256,
        std::time::Duration::ZERO,
        None,
    )?;
    tracing::info!(backup = %dest.display(), "backed up store before migration");
    Ok(dest)
}
