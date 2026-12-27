//! `keyword.rrk`: the keyword postings as one file (#29 part B2, ADR-0004).
//!
//! Derived data: FTS5 stays the source of truth. The file holds, per term, per namespace, the
//! chunks that contain it and their term frequency, so a BM25 search reads a few byte ranges
//! instead of stepping a SQLite row per word occurrence.
//!
//! ```text
//! header (96 B)   magic, version, seq, store check, counts, meta range, file length, hash
//! postings        per term, in byte order: directory, then one section per namespace
//! term blocks     64 terms each: (term, record offset, directory length, record length)
//! meta            namespace names, then the first term and range of every block
//! ```
//!
//! A section is `(rowid delta, term frequency)` varints, with a checksum in the term's
//! directory. Everything is checksummed; any mismatch is an error and the caller falls back to
//! FTS5. The reader uses positioned reads: no mmap, no whole-file load.

use std::fs::File;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"RRKEYWD\x01";
/// Bump when the layout changes: an older file is then ignored and rebuilt.
pub const VERSION: u32 = 1;
const HEADER: usize = 96;
const BLOCK_TERMS: usize = 64;

fn bad(what: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("keyword postings: {what}"),
    )
}

fn hash8(bytes: &[u8]) -> [u8; 8] {
    let h = blake3::hash(bytes);
    h.as_bytes()[..8].try_into().expect("8 bytes")
}

fn hash4(bytes: &[u8]) -> [u8; 4] {
    let h = blake3::hash(bytes);
    h.as_bytes()[..4].try_into().expect("4 bytes")
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// A cursor over a checked byte slice.
struct Cur<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Cur<'a> {
    fn new(b: &'a [u8]) -> Self {
        Cur { b, at: 0 }
    }

    fn varint(&mut self) -> io::Result<u64> {
        let mut v = 0u64;
        let mut shift = 0;
        loop {
            let byte = *self.b.get(self.at).ok_or_else(|| bad("short varint"))?;
            self.at += 1;
            if shift > 63 {
                return Err(bad("long varint"));
            }
            v |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return Ok(v);
            }
            shift += 7;
        }
    }

    fn bytes(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self.at.checked_add(n).ok_or_else(|| bad("overflow"))?;
        let s = self
            .b
            .get(self.at..end)
            .ok_or_else(|| bad("short record"))?;
        self.at = end;
        Ok(s)
    }
}

#[cfg(unix)]
fn read_at(f: &File, buf: &mut [u8], off: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(f, buf, off)
}

#[cfg(windows)]
fn read_at(f: &File, buf: &mut [u8], off: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(f, buf, off)
}

fn read_exact_at(f: &File, mut buf: &mut [u8], mut off: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let n = read_at(f, buf, off)?;
        if n == 0 {
            return Err(bad("truncated"));
        }
        buf = &mut buf[n..];
        off += n as u64;
    }
    Ok(())
}

/// What the header records about the snapshot the file was built from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Meta {
    /// Every chunk with `kw_doc.seq <= seq` is in the file (and nothing newer).
    pub seq: i64,
    /// Identifies the store the file belongs to (checked against `index_state`).
    pub check: u64,
    /// Terms in the file.
    pub terms: u64,
    /// Chunks covered.
    pub docs: u64,
}

/// One chunk of one term, as the writer takes it: the file's namespace index, rowid, frequency.
pub type Posting = (u32, i64, u32);

/// Streams a postings file. Terms must come in byte order, postings in rowid order.
pub struct Writer {
    out: BufWriter<File>,
    pos: u64,
    names: Vec<String>,
    block: Vec<u8>,
    block_n: usize,
    block_first: Vec<u8>,
    blocks: Vec<(Vec<u8>, u64, u64)>,
    last_term: Vec<u8>,
    terms: u64,
}

impl Writer {
    /// Creates `path` (truncating it) for `names`, the namespaces the postings refer to by index.
    pub fn create(path: &Path, names: Vec<String>) -> io::Result<Writer> {
        let mut out = BufWriter::with_capacity(1 << 20, File::create(path)?);
        out.write_all(&[0u8; HEADER])?;
        Ok(Writer {
            out,
            pos: HEADER as u64,
            names,
            block: Vec::new(),
            block_n: 0,
            block_first: Vec::new(),
            blocks: Vec::new(),
            last_term: Vec::new(),
            terms: 0,
        })
    }

    /// Adds `term` with its `postings`, sorted by (namespace index, rowid). A term without
    /// postings is skipped.
    pub fn push(&mut self, term: &[u8], postings: &[Posting]) -> io::Result<()> {
        if postings.is_empty() {
            return Ok(());
        }
        if self.terms > 0 && term <= self.last_term.as_slice() {
            return Err(bad("terms out of order"));
        }
        let mut dir = Vec::new();
        let mut data = Vec::new();
        let mut sections: Vec<(u32, u64, usize, [u8; 4])> = Vec::new();
        for run in postings.chunk_by(|a, b| a.0 == b.0) {
            let start = data.len();
            let mut prev = 0i64;
            for &(_, rowid, tf) in run {
                if rowid <= prev && prev != 0 {
                    return Err(bad("rowids out of order"));
                }
                put_varint(&mut data, (rowid - prev) as u64);
                put_varint(&mut data, u64::from(tf));
                prev = rowid;
            }
            sections.push((
                run[0].0,
                run.len() as u64,
                data.len() - start,
                hash4(&data[start..]),
            ));
        }
        put_varint(&mut dir, sections.len() as u64);
        for (ns, n, len, h) in &sections {
            put_varint(&mut dir, u64::from(*ns));
            put_varint(&mut dir, *n);
            put_varint(&mut dir, *len as u64);
            dir.extend_from_slice(h);
        }
        let h = hash4(&dir);
        dir.extend_from_slice(&h);

        let off = self.pos;
        self.out.write_all(&dir)?;
        self.out.write_all(&data)?;
        self.pos += (dir.len() + data.len()) as u64;

        if self.block_n == 0 {
            self.block_first = term.to_vec();
        }
        put_varint(&mut self.block, term.len() as u64);
        self.block.extend_from_slice(term);
        put_varint(&mut self.block, off);
        put_varint(&mut self.block, dir.len() as u64);
        put_varint(&mut self.block, (dir.len() + data.len()) as u64);
        self.block_n += 1;
        self.terms += 1;
        self.last_term.clear();
        self.last_term.extend_from_slice(term);
        if self.block_n == BLOCK_TERMS {
            self.flush_block()?;
        }
        Ok(())
    }

    fn flush_block(&mut self) -> io::Result<()> {
        if self.block_n == 0 {
            return Ok(());
        }
        let mut b = Vec::with_capacity(self.block.len() + 8);
        put_varint(&mut b, self.block_n as u64);
        b.extend_from_slice(&self.block);
        let h = hash4(&b);
        b.extend_from_slice(&h);
        self.out.write_all(&b)?;
        self.blocks.push((
            std::mem::take(&mut self.block_first),
            self.pos,
            b.len() as u64,
        ));
        self.pos += b.len() as u64;
        self.block.clear();
        self.block_n = 0;
        Ok(())
    }

    /// Writes the term index, the meta and the header, and syncs the file.
    pub fn finish(mut self, mut meta: Meta) -> io::Result<Meta> {
        self.flush_block()?;
        let mut m = Vec::new();
        put_varint(&mut m, self.names.len() as u64);
        for n in &self.names {
            put_varint(&mut m, n.len() as u64);
            m.extend_from_slice(n.as_bytes());
        }
        put_varint(&mut m, self.blocks.len() as u64);
        for (first, off, len) in &self.blocks {
            put_varint(&mut m, first.len() as u64);
            m.extend_from_slice(first);
            put_varint(&mut m, *off);
            put_varint(&mut m, *len);
        }
        let meta_off = self.pos;
        self.out.write_all(&m)?;
        let file_len = meta_off + m.len() as u64;
        meta.terms = self.terms;

        let mut h = Vec::with_capacity(HEADER);
        h.extend_from_slice(MAGIC);
        h.extend_from_slice(&VERSION.to_le_bytes());
        h.extend_from_slice(&0u32.to_le_bytes());
        h.extend_from_slice(&meta.seq.to_le_bytes());
        h.extend_from_slice(&meta.check.to_le_bytes());
        h.extend_from_slice(&meta.terms.to_le_bytes());
        h.extend_from_slice(&meta.docs.to_le_bytes());
        h.extend_from_slice(&meta_off.to_le_bytes());
        h.extend_from_slice(&(m.len() as u64).to_le_bytes());
        h.extend_from_slice(&hash8(&m));
        h.extend_from_slice(&file_len.to_le_bytes());
        let hh = hash8(&h);
        h.extend_from_slice(&hh);
        h.resize(HEADER, 0);

        self.out.flush()?;
        let mut file = self
            .out
            .into_inner()
            .map_err(io::IntoInnerError::into_error)?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&h)?;
        inject(Stage::BeforeSync)?;
        file.sync_all()?;
        Ok(meta)
    }
}

/// An open postings file. Only the header, the namespace names and the first term of each
/// block are held in memory.
#[derive(Debug)]
pub struct Reader {
    file: File,
    meta: Meta,
    names: Vec<String>,
    blocks: Vec<(Vec<u8>, u64, u64)>,
    len: u64,
}

impl Reader {
    /// Opens and validates `path`: magic, version, header and meta checksums, length.
    pub fn open(path: &Path) -> io::Result<Reader> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        if len < HEADER as u64 {
            return Err(bad("shorter than its header"));
        }
        let mut h = [0u8; HEADER];
        read_exact_at(&file, &mut h, 0)?;
        if &h[..8] != MAGIC {
            return Err(bad("not a postings file"));
        }
        if h[8..12] != VERSION.to_le_bytes() {
            return Err(bad("other version"));
        }
        if h[80..88] != hash8(&h[..80]) {
            return Err(bad("header checksum"));
        }
        let u = |a: usize| u64::from_le_bytes(h[a..a + 8].try_into().expect("8 bytes"));
        let meta = Meta {
            seq: i64::from_le_bytes(h[16..24].try_into().expect("8 bytes")),
            check: u(24),
            terms: u(32),
            docs: u(40),
        };
        let (meta_off, meta_len, file_len) = (u(48), u(56), u(72));
        if file_len != len
            || meta_off.checked_add(meta_len) != Some(len)
            || meta_off < HEADER as u64
        {
            return Err(bad("length"));
        }
        let mut m = vec![0u8; usize::try_from(meta_len).map_err(|_| bad("meta size"))?];
        read_exact_at(&file, &mut m, meta_off)?;
        if h[64..72] != hash8(&m) {
            return Err(bad("meta checksum"));
        }
        let mut c = Cur::new(&m);
        let mut names = Vec::new();
        for _ in 0..c.varint()? {
            let n = c.varint()? as usize;
            names.push(String::from_utf8(c.bytes(n)?.to_vec()).map_err(|_| bad("namespace name"))?);
        }
        let mut blocks = Vec::new();
        for _ in 0..c.varint()? {
            let n = c.varint()? as usize;
            let first = c.bytes(n)?.to_vec();
            let (off, l) = (c.varint()?, c.varint()?);
            if off < HEADER as u64 || off.saturating_add(l) > meta_off {
                return Err(bad("block range"));
            }
            blocks.push((first, off, l));
        }
        Ok(Reader {
            file,
            meta,
            names,
            blocks,
            len,
        })
    }

    /// The header's record of what the file covers.
    pub fn meta(&self) -> Meta {
        self.meta
    }

    /// The file's size in bytes.
    pub fn size(&self) -> u64 {
        self.len
    }

    /// Appends the (rowid, frequency) postings of `term` in namespace `ns` to `out`, rowids
    /// ascending. `Ok(false)` when the term is not in the file (or the namespace has none).
    pub fn get(&self, term: &str, ns: &str, out: &mut Vec<(i64, u32)>) -> io::Result<bool> {
        let t = term.as_bytes();
        let i = self.blocks.partition_point(|b| b.0.as_slice() <= t);
        if i == 0 {
            return Ok(false);
        }
        let (_, boff, blen) = &self.blocks[i - 1];
        let mut b = vec![0u8; *blen as usize];
        read_exact_at(&self.file, &mut b, *boff)?;
        let Some((body, sum)) = b.split_last_chunk::<4>() else {
            return Err(bad("short block"));
        };
        if *sum != hash4(body) {
            return Err(bad("block checksum"));
        }
        let mut c = Cur::new(body);
        let mut found = None;
        for _ in 0..c.varint()? {
            let n = c.varint()? as usize;
            let name = c.bytes(n)?;
            let (off, dlen, rlen) = (c.varint()?, c.varint()?, c.varint()?);
            if name == t {
                found = Some((off, dlen, rlen));
                break;
            }
        }
        let Some((off, dlen, rlen)) = found else {
            return Ok(false);
        };
        if dlen > rlen || off.saturating_add(rlen) > self.len {
            return Err(bad("record range"));
        }
        let Some(want) = self.names.iter().position(|n| n == ns) else {
            return Ok(false);
        };
        let mut d = vec![0u8; dlen as usize];
        read_exact_at(&self.file, &mut d, off)?;
        let Some((dbody, dsum)) = d.split_last_chunk::<4>() else {
            return Err(bad("short directory"));
        };
        if *dsum != hash4(dbody) {
            return Err(bad("directory checksum"));
        }
        let mut c = Cur::new(dbody);
        let mut at = off + dlen;
        for _ in 0..c.varint()? {
            let (ns_i, n, len) = (c.varint()?, c.varint()?, c.varint()?);
            let sum = c.bytes(4)?;
            if ns_i as usize == want {
                if at.saturating_add(len) > off + rlen {
                    return Err(bad("section range"));
                }
                let mut s = vec![0u8; len as usize];
                read_exact_at(&self.file, &mut s, at)?;
                if sum != hash4(&s) {
                    return Err(bad("section checksum"));
                }
                let mut c = Cur::new(&s);
                let mut prev = 0i64;
                out.reserve(n as usize);
                for _ in 0..n {
                    prev += c.varint()? as i64;
                    out.push((prev, c.varint()? as u32));
                }
                return Ok(true);
            }
            at += len;
        }
        Ok(false)
    }
}

/// Builds `path` from the keyword index of `conn`, in one read transaction so the postings and
/// the recorded `seq` describe the same snapshot. The file is complete and synced when this
/// returns; the caller renames it into place. Stop words are left out.
pub fn build(conn: &rusqlite::Connection, path: &Path, check: u64) -> crate::error::Result<Meta> {
    conn.execute_batch("BEGIN")?;
    let r = build_in_tx(conn, path, check);
    let _ = conn.execute_batch("ROLLBACK");
    r
}

fn build_in_tx(conn: &rusqlite::Connection, path: &Path, check: u64) -> crate::error::Result<Meta> {
    let seq: i64 = conn.query_row("SELECT seq FROM kw_gen WHERE id = 1", [], |r| r.get(0))?;
    let mut names: Vec<String> = Vec::new();
    let mut by_name = std::collections::HashMap::new();
    let mut ns_of: Vec<u32> = Vec::new();
    let mut docs = 0u64;
    {
        let mut st = conn.prepare("SELECT rowid, namespace FROM kw_doc")?;
        let mut rows = st.query([])?;
        while let Some(r) = rows.next()? {
            let rowid = usize::try_from(r.get::<_, i64>(0)?).unwrap_or(0);
            let name: String = r.get(1)?;
            let next = names.len() as u32;
            let ns = *by_name.entry(name.clone()).or_insert_with(|| {
                names.push(name);
                next
            });
            if rowid >= ns_of.len() {
                ns_of.resize(rowid + 1, u32::MAX);
            }
            ns_of[rowid] = ns;
            docs += 1;
        }
    }
    let mut w = Writer::create(path, names)?;
    let mut st = conn.prepare("SELECT term, doc FROM kw_instance")?;
    let mut rows = st.query([])?;
    let mut term = String::new();
    let mut list: Vec<Posting> = Vec::new();
    let mut cur: Option<(i64, u32)> = None; // (doc, count) of the open run
    let mut last_doc = 0i64;
    while let Some(r) = rows.next()? {
        let t = r.get_ref(0)?.as_str().map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(e))
        })?;
        let doc: i64 = r.get(1)?;
        if t != term {
            flush_run(&mut cur, &ns_of, &mut list);
            flush_term(&mut w, &term, &mut list)?;
            term.clear();
            term.push_str(t);
            last_doc = 0;
        }
        match &mut cur {
            Some((d, n)) if *d == doc => *n += 1,
            _ => {
                flush_run(&mut cur, &ns_of, &mut list);
                if doc < last_doc {
                    return Err(bad("instance rows out of order").into());
                }
                last_doc = doc;
                cur = Some((doc, 1));
            }
        }
    }
    flush_run(&mut cur, &ns_of, &mut list);
    flush_term(&mut w, &term, &mut list)?;
    Ok(w.finish(Meta {
        seq,
        check,
        terms: 0,
        docs,
    })?)
}

fn flush_run(cur: &mut Option<(i64, u32)>, ns_of: &[u32], list: &mut Vec<Posting>) {
    if let Some((doc, n)) = cur.take() {
        let ns = usize::try_from(doc)
            .ok()
            .and_then(|i| ns_of.get(i))
            .copied()
            .unwrap_or(u32::MAX);
        if ns != u32::MAX {
            list.push((ns, doc, n));
        }
    }
}

fn flush_term(w: &mut Writer, term: &str, list: &mut Vec<Posting>) -> io::Result<()> {
    if !term.is_empty() && !crate::keyword::is_stop(term) {
        list.sort_by_key(|p| (p.0, p.1));
        w.push(term.as_bytes(), list)?;
    }
    list.clear();
    Ok(())
}

// ------------------------------------------------------------------ files, marks, failures

/// The postings file's name in the store folder.
pub const FILE: &str = "keyword.rrk";
const TEMP: &str = "keyword.rrk.tmp";

/// Where [`fail_at`] makes a build or purge fail, for crash tests.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// After the temp file is written, before it is synced.
    BeforeSync,
    /// After the sync, before the rename.
    BeforeRename,
    /// After the rename, before the mark is stored.
    BeforeMark,
}

thread_local! {
    static FAIL: std::cell::Cell<Option<Stage>> = const { std::cell::Cell::new(None) };
}

/// Makes the next build or purge on this thread fail at `stage` (`None` to stop). The temp
/// file and the files already renamed stay as they are, as after a crash.
#[doc(hidden)]
pub fn fail_at(stage: Option<Stage>) {
    FAIL.with(|f| f.set(stage));
}

fn inject(stage: Stage) -> io::Result<()> {
    if FAIL.with(std::cell::Cell::get) == Some(stage) {
        return Err(io::Error::other(format!("injected failure at {stage:?}")));
    }
    Ok(())
}

/// The postings file of the store in `dir`.
pub fn path(dir: &Path) -> std::path::PathBuf {
    dir.join(FILE)
}

/// The (seq, token) recorded by the last build, if any.
pub fn stored_mark(conn: &rusqlite::Connection) -> crate::error::Result<Option<(i64, i64)>> {
    use rusqlite::OptionalExtension;
    Ok(conn
        .query_row(
            "SELECT seq, token FROM keyword_postings WHERE id = 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?)
}

fn store_mark(conn: &rusqlite::Connection, seq: i64, id: i64) -> crate::error::Result<()> {
    conn.execute(
        "INSERT INTO keyword_postings(id, seq, token) VALUES (1, ?1, ?2)
         ON CONFLICT(id) DO UPDATE SET seq = excluded.seq, token = excluded.token",
        rusqlite::params![seq, id],
    )?;
    Ok(())
}

fn clear_mark(conn: &rusqlite::Connection) -> crate::error::Result<()> {
    conn.execute("DELETE FROM keyword_postings", [])?;
    Ok(())
}

/// Removes the postings file, its temp file and its mark. Never fails a caller that only needs
/// the file gone: a failure to remove is returned for the caller to decide.
pub fn remove(conn: &rusqlite::Connection, dir: &Path) -> crate::error::Result<()> {
    clear_mark(conn)?;
    for f in [FILE, TEMP] {
        match std::fs::remove_file(dir.join(f)) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

/// Builds the file from the keyword index and puts it in place: temp file, sync, rename, mark.
/// The caller must have closed any open [`Reader`] on it (Windows cannot replace an open file).
/// A crash or failure before the rename leaves the old file (or none) and a temp file; between
/// the rename and the mark leaves a file the mark disagrees with, which readers ignore.
pub fn rebuild(conn: &rusqlite::Connection, dir: &Path) -> crate::error::Result<Meta> {
    let tmp = dir.join(TEMP);
    let _ = std::fs::remove_file(&tmp);
    let id = nonce();
    let meta = build(conn, &tmp, id as u64)?;
    install(conn, dir, &tmp, meta)?;
    Ok(meta)
}

fn nonce() -> i64 {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let h = blake3::hash(
        &[
            t.to_le_bytes().as_slice(),
            &std::process::id().to_le_bytes(),
        ]
        .concat(),
    );
    i64::from_le_bytes(h.as_bytes()[..8].try_into().expect("8 bytes")) >> 1
}

/// Renames the finished temp file over the live one, then records its mark.
fn install(
    conn: &rusqlite::Connection,
    dir: &Path,
    tmp: &Path,
    meta: Meta,
) -> crate::error::Result<()> {
    inject(Stage::BeforeRename)?;
    std::fs::rename(tmp, dir.join(FILE))?;
    inject(Stage::BeforeMark)?;
    store_mark(conn, meta.seq, meta.check as i64)
}

/// Rewrites the file without the chunks that are no longer in `kw_doc`, and without terms left
/// empty, so deleted text leaves no trace (#15). Any failure removes the file (it is derived
/// data and the FTS5 path answers); leftover temp files go too. A missing file is fine.
/// The caller must have closed any open [`Reader`] on it.
pub fn purge(conn: &rusqlite::Connection, dir: &Path) -> crate::error::Result<()> {
    let tmp = dir.join(TEMP);
    let _ = std::fs::remove_file(&tmp);
    if !path(dir).exists() {
        return Ok(());
    }
    match purge_inner(conn, dir, &tmp) {
        Ok(()) => Ok(()),
        Err(e) => {
            tracing::warn!(error = %e, "keyword postings purge failed; removing the file");
            let _ = std::fs::remove_file(&tmp);
            remove(conn, dir)?;
            Ok(())
        }
    }
}

fn purge_inner(conn: &rusqlite::Connection, dir: &Path, tmp: &Path) -> crate::error::Result<()> {
    let r = Reader::open(&path(dir))?;
    let mut live: Vec<bool> = Vec::new();
    {
        let mut st = conn.prepare("SELECT rowid FROM kw_doc")?;
        let mut rows = st.query([])?;
        while let Some(row) = rows.next()? {
            let i = usize::try_from(row.get::<_, i64>(0)?).unwrap_or(0);
            if i >= live.len() {
                live.resize(i + 1, false);
            }
            live[i] = true;
        }
    }
    let mut w = Writer::create(tmp, r.names.clone())?;
    let mut seen = vec![false; live.len()];
    let mut docs = 0u64;
    let mut keep: Vec<Posting> = Vec::new();
    r.for_each_term(|term, per_ns| {
        keep.clear();
        for (ns, list) in per_ns.iter().enumerate() {
            for &(rowid, tf) in list {
                if usize::try_from(rowid).ok().and_then(|i| live.get(i)) == Some(&true) {
                    keep.push((ns as u32, rowid, tf));
                    let i = rowid as usize;
                    docs += u64::from(!seen[i]);
                    seen[i] = true;
                }
            }
        }
        w.push(term, &keep)
    })?;
    let meta = Meta { docs, ..r.meta() };
    let meta = w.finish(meta)?;
    drop(r);
    install(conn, dir, tmp, meta)
}

impl Reader {
    /// Calls `f` for every term in byte order with its postings per namespace index (empty
    /// where the term has none there). Used to rewrite the file.
    fn for_each_term(
        &self,
        mut f: impl FnMut(&[u8], &[Vec<(i64, u32)>]) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut per_ns: Vec<Vec<(i64, u32)>> = vec![Vec::new(); self.names.len()];
        for (_, boff, blen) in &self.blocks {
            let mut b = vec![0u8; *blen as usize];
            read_exact_at(&self.file, &mut b, *boff)?;
            let Some((body, sum)) = b.split_last_chunk::<4>() else {
                return Err(bad("short block"));
            };
            if *sum != hash4(body) {
                return Err(bad("block checksum"));
            }
            let mut c = Cur::new(body);
            let mut entries = Vec::new();
            for _ in 0..c.varint()? {
                let n = c.varint()? as usize;
                let term = c.bytes(n)?;
                let (off, dlen, rlen) = (c.varint()?, c.varint()?, c.varint()?);
                if dlen > rlen || off.saturating_add(rlen) > *boff || off < HEADER as u64 {
                    return Err(bad("record range"));
                }
                entries.push((term, off, dlen, rlen));
            }
            // The block's records are contiguous and end where the block starts: one read.
            let Some(&(_, base, _, _)) = entries.first() else {
                continue;
            };
            let mut span = vec![0u8; (*boff - base) as usize];
            read_exact_at(&self.file, &mut span, base)?;
            for (term, off, dlen, rlen) in entries {
                let at = (off - base) as usize;
                let rec = span
                    .get(at..at + rlen as usize)
                    .ok_or_else(|| bad("record range"))?;
                let (dir, data) = rec.split_at(dlen as usize);
                let Some((dbody, dsum)) = dir.split_last_chunk::<4>() else {
                    return Err(bad("short directory"));
                };
                if *dsum != hash4(dbody) {
                    return Err(bad("directory checksum"));
                }
                per_ns.iter_mut().for_each(Vec::clear);
                let mut d = Cur::new(dbody);
                let mut at = 0usize;
                for _ in 0..d.varint()? {
                    let (ns, cnt, len) = (d.varint()? as usize, d.varint()?, d.varint()? as usize);
                    let sum = d.bytes(4)?;
                    let sec = data.get(at..at + len).ok_or_else(|| bad("section range"))?;
                    at += len;
                    if sum != hash4(sec) {
                        return Err(bad("section checksum"));
                    }
                    let list = per_ns.get_mut(ns).ok_or_else(|| bad("namespace index"))?;
                    let mut s = Cur::new(sec);
                    let mut prev = 0i64;
                    for _ in 0..cnt {
                        prev += s.varint()? as i64;
                        list.push((prev, s.varint()? as u32));
                    }
                }
                f(term, &per_ns)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(dir: &Path) -> std::path::PathBuf {
        let p = dir.join("keyword.rrk");
        let mut w = Writer::create(&p, vec!["a".into(), "b".into()]).unwrap();
        for i in 0..200u32 {
            let t = format!("term{i:04}");
            let l: Vec<Posting> = vec![(0, 3, 1), (0, 900, 2), (1, 5, 7), (1, 6, 1)];
            w.push(t.as_bytes(), &l).unwrap();
        }
        w.finish(Meta {
            seq: 9,
            check: 4,
            terms: 0,
            docs: 4,
        })
        .unwrap();
        p
    }

    #[test]
    fn round_trip() {
        let d = tempfile::tempdir().unwrap();
        let r = Reader::open(&sample(d.path())).unwrap();
        assert_eq!((r.meta().seq, r.meta().check, r.meta().terms), (9, 4, 200));
        let mut out = Vec::new();
        assert!(r.get("term0137", "a", &mut out).unwrap());
        assert_eq!(out, [(3, 1), (900, 2)]);
        out.clear();
        assert!(r.get("term0199", "b", &mut out).unwrap());
        assert_eq!(out, [(5, 7), (6, 1)]);
        out.clear();
        assert!(!r.get("term0200", "a", &mut out).unwrap());
        assert!(!r.get("aaa", "a", &mut out).unwrap());
        assert!(!r.get("term0001", "zzz", &mut out).unwrap());
    }

    #[test]
    fn every_flipped_byte_and_truncation_is_an_error_or_harmless() {
        let d = tempfile::tempdir().unwrap();
        let p = sample(d.path());
        let good = std::fs::read(&p).unwrap();
        // A truncated file never opens.
        for cut in [0, 10, HEADER, good.len() / 2, good.len() - 1] {
            std::fs::write(&p, &good[..cut]).unwrap();
            assert!(Reader::open(&p).is_err(), "cut at {cut}");
        }
        // A flipped byte is caught on open or on the read that touches it.
        for at in (0..good.len()).step_by(7) {
            let mut b = good.clone();
            b[at] ^= 0x55;
            std::fs::write(&p, &b).unwrap();
            let caught = match Reader::open(&p) {
                Err(_) => true,
                Ok(r) => (0..200u32).any(|i| {
                    let t = format!("term{i:04}");
                    ["a", "b"]
                        .iter()
                        .any(|ns| r.get(&t, ns, &mut Vec::new()).is_err())
                }),
            };
            // Header padding (bytes 88..96) is not covered by any checksum.
            assert!(
                caught || (88..96).contains(&at),
                "flip at {at} went unnoticed"
            );
        }
    }
}
