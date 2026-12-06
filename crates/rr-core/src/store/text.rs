//! Source text in the store: blocks written and read through the codec.

use rusqlite::{Connection, OptionalExtension, params};

use crate::codec::{self, Block, Dictionary};
use crate::error::{Error, Result};

fn block_rows(conn: &Connection, sql: &str, args: impl rusqlite::Params) -> Result<Vec<Block>> {
    let mut stmt = conn.prepare_cached(sql)?;
    let rows = stmt.query_map(args, |r| {
        let checksum: Vec<u8> = r.get(4)?;
        Ok((
            r.get::<_, u32>(0)?,
            r.get::<_, i64>(1)?,
            r.get::<_, i64>(2)?,
            r.get(3)?,
            checksum,
        ))
    })?;
    rows.map(|row| {
        let (seq, start, end, zstd, sum) = row?;
        let checksum = sum
            .try_into()
            .map_err(|_| Error::Corrupt(format!("block {seq} checksum size")))?;
        Ok(Block {
            seq,
            byte_start: start as usize,
            byte_end: end as usize,
            zstd,
            checksum,
        })
    })
    .collect()
}

/// Writes `text` as the blocks of `source_id` (which must have no blocks yet).
pub fn put_text(conn: &Connection, source_id: i64, text: &str, dict: &Dictionary) -> Result<()> {
    let mut stmt = conn.prepare_cached(
        "INSERT INTO source_block(source_id, seq, byte_start, byte_end, zstd_blob, checksum)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
    )?;
    for b in codec::encode(text, dict)? {
        stmt.execute(params![
            source_id,
            b.seq,
            b.byte_start as i64,
            b.byte_end as i64,
            b.zstd,
            &b.checksum[..]
        ])?;
    }
    Ok(())
}

/// Rewrites the tail of a source's text after it grew to `text`: the last stored block is
/// re-encoded together with the new bytes, so blocks stay near their target size.
pub fn append_text(conn: &Connection, source_id: i64, text: &str, dict: &Dictionary) -> Result<()> {
    let last: Option<(u32, i64)> = conn
        .query_row(
            "SELECT seq, byte_start FROM source_block WHERE source_id = ?1 ORDER BY seq DESC LIMIT 1",
            [source_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    let (seq, from) = last.map_or((0, 0), |(seq, start)| (seq, start as usize));
    conn.execute(
        "DELETE FROM source_block WHERE source_id = ?1 AND seq >= ?2",
        params![source_id, seq],
    )?;
    let mut stmt = conn.prepare_cached(
        "INSERT INTO source_block(source_id, seq, byte_start, byte_end, zstd_blob, checksum)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
    )?;
    for b in codec::encode(&text[from..], dict)? {
        stmt.execute(params![
            source_id,
            seq + b.seq,
            (from + b.byte_start) as i64,
            (from + b.byte_end) as i64,
            b.zstd,
            &b.checksum[..]
        ])?;
    }
    Ok(())
}

/// `text[start..end]` of a source, decompressing only the blocks that overlap the range.
pub fn read_range(
    conn: &Connection,
    source_id: i64,
    start: usize,
    end: usize,
    dict: &Dictionary,
) -> Result<String> {
    let blocks = block_rows(
        conn,
        "SELECT seq, byte_start, byte_end, zstd_blob, checksum FROM source_block
         WHERE source_id = ?1 AND byte_end > ?2 AND byte_start < ?3 ORDER BY seq",
        params![source_id, start as i64, end as i64],
    )?;
    codec::read_range(&blocks, dict, start, end)
}

/// The whole text of a source, checked against its stored SHA-256.
pub fn read_all(conn: &Connection, source_id: i64, dict: &Dictionary) -> Result<String> {
    let sha: Vec<u8> = conn.query_row(
        "SELECT sha256 FROM source WHERE id = ?1",
        [source_id],
        |r| r.get(0),
    )?;
    let sha: [u8; 32] = sha
        .try_into()
        .map_err(|_| Error::Corrupt(format!("source {source_id} sha256 size")))?;
    let blocks = block_rows(
        conn,
        "SELECT seq, byte_start, byte_end, zstd_blob, checksum FROM source_block
         WHERE source_id = ?1 ORDER BY seq",
        [source_id],
    )?;
    codec::decode_all(&blocks, dict, &sha)
}

/// Keeps the input file of a source, compressed, for exact export.
pub fn put_raw(conn: &Connection, source_id: i64, raw: &[u8]) -> Result<()> {
    let blob = zstd::bulk::compress(raw, codec::LEVEL)?;
    conn.execute(
        "INSERT INTO source_raw(source_id, zstd_blob) VALUES (?1, ?2)",
        params![source_id, blob],
    )?;
    Ok(())
}

/// The input file of a source as given, if it was kept.
pub fn read_raw(conn: &Connection, source_id: i64) -> Result<Option<Vec<u8>>> {
    let mut stmt = conn.prepare_cached("SELECT zstd_blob FROM source_raw WHERE source_id = ?1")?;
    let mut rows = stmt.query([source_id])?;
    let Some(row) = rows.next()? else {
        return Ok(None);
    };
    let blob: Vec<u8> = row.get(0)?;
    let raw = zstd::stream::decode_all(&blob[..])
        .map_err(|e| Error::Corrupt(format!("source {source_id} raw blob: {e}")))?;
    Ok(Some(raw))
}
