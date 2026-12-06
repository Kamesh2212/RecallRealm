//! `doctor`: finds damage and inconsistencies in a store. It only reads.

use rusqlite::Connection;

use crate::error::Result;

/// One problem found by [`super::Store::doctor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    /// Which check found it.
    pub check: &'static str,
    /// What is wrong, with the ids involved.
    pub detail: String,
}

/// The result of a doctor run.
#[derive(Debug, Clone, Default)]
pub struct Report {
    /// Problems found; empty when the store is consistent.
    pub findings: Vec<Finding>,
    /// Facts worth knowing that are not errors (an index that is behind and will catch up).
    pub notes: Vec<String>,
}

impl Report {
    /// True when no problem was found.
    pub fn is_ok(&self) -> bool {
        self.findings.is_empty()
    }
}

/// At most this many rows are listed per check.
const LIMIT: usize = 20;

fn rows(conn: &Connection, sql: &str) -> Result<Vec<String>> {
    let mut stmt = conn.prepare(sql)?;
    let out = stmt
        .query_map([], |r| r.get::<_, String>(0))?
        .take(LIMIT)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(out)
}

pub(super) fn run(conn: &Connection) -> Result<Report> {
    let mut report = Report::default();
    let mut add = |check, found: Vec<String>| {
        report
            .findings
            .extend(found.into_iter().map(|detail| Finding { check, detail }));
    };

    let integrity = rows(conn, "PRAGMA integrity_check")?;
    if integrity != ["ok"] {
        add("integrity", integrity);
    }
    add(
        "foreign_keys",
        rows(
            conn,
            "SELECT 'table ' || \"table\" || ' row ' || rowid || ' points to missing ' || parent
             FROM pragma_foreign_key_check",
        )?,
    );
    // Blocks must tile each source's text: start at 0, no gaps or overlaps, end at its length.
    add(
        "blocks",
        rows(
            conn,
            "WITH b AS (
                 SELECT source_id, seq, byte_start, byte_end,
                        lag(byte_end, 1, 0) OVER (PARTITION BY source_id ORDER BY seq) AS prev_end
                 FROM source_block)
             SELECT 'source ' || source_id || ' block ' || seq || ' starts at ' || byte_start
                    || ', expected ' || prev_end
             FROM b WHERE byte_start != prev_end OR byte_end <= byte_start
             UNION ALL
             SELECT 'source ' || s.id || ' text ends at ' || coalesce(max(b.byte_end), 0)
                    || ', expected ' || s.length
             FROM source s LEFT JOIN source_block b ON b.source_id = s.id
             GROUP BY s.id HAVING coalesce(max(b.byte_end), 0) != s.length",
        )?,
    );
    add(
        "spans",
        rows(
            conn,
            "SELECT 'span ' || sp.rowid || ' ends at ' || sp.\"end\" || ' past source '
                    || s.id || ' length ' || s.length
             FROM span sp JOIN source s ON s.id = sp.source_id WHERE sp.\"end\" > s.length",
        )?,
    );
    add(
        "chunks",
        rows(
            conn,
            "SELECT 'chunk ' || c.rowid || ' spans ' || c.span_first || '..' || c.span_last
                    || ' do not belong to source ' || c.source_id
             FROM chunk c
             LEFT JOIN span a ON a.rowid = c.span_first
             LEFT JOIN span b ON b.rowid = c.span_last
             WHERE a.source_id IS NOT c.source_id OR b.source_id IS NOT c.source_id
                OR a.seq > b.seq",
        )?,
    );
    // An index that claims chunks the store does not have belongs to another store.
    // Deleted chunks keep their rowids reserved (`rowid_floor`), so the marks may sit above the
    // last chunk that still exists.
    let max_chunk: i64 = conn.query_row(
        "SELECT max(coalesce((SELECT max(rowid) FROM chunk), 0),
                    coalesce((SELECT floor FROM rowid_floor WHERE name = 'chunk'), 0))",
        [],
        |r| r.get(0),
    )?;
    let mut stmt = conn.prepare("SELECT name, high_water FROM index_state ORDER BY name")?;
    let marks = stmt
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    for (name, hw) in marks {
        if hw > max_chunk {
            add(
                "index_high_water",
                vec![format!(
                    "index {name} high-water mark {hw} is past the last chunk {max_chunk}"
                )],
            );
        } else if hw < max_chunk {
            report.notes.push(format!(
                "index {name} is {} chunks behind; it will catch up",
                max_chunk - hw
            ));
        }
    }
    Ok(report)
}
