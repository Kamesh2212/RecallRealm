//! The vector file: one per model, the default (and only required) copy of the vectors.
//!
//! An append-only log of checksummed records after a fixed header:
//!
//! ```text
//! header  "RRVECT01" | model id i64 | dim u32 | 0u32 | check u64          (32 bytes)
//! add     1 | chunk rowid i64 | chunker tag u64 | dim × f16 | check u32
//! remove  2 | chunk rowid i64 | check u32
//! mark    3 | high-water rowid i64 | check u32
//! ```
//!
//! All integers are little-endian; a check is the start of the BLAKE3 hash of the bytes before
//! it. A batch is written with one `write` and made durable before the store records it, so the
//! file is never behind the store's high-water mark except after a lost or damaged file. On
//! open, a torn or damaged tail (a crash mid-write) is cut off; everything before it stands.
//! Adding a chunk again replaces its vector, so replaying a batch is harmless. The whole file is
//! read into memory on open: the exact search (#20) scans it, and the HNSW index (#21) builds
//! from it.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use half::f16;

use crate::error::{Error, Result};

const MAGIC: &[u8; 8] = b"RRVECT01";
const HEADER: usize = 32;
const ADD: u8 = 1;
const REMOVE: u8 = 2;
const MARK: u8 = 3;
/// Owner of a free slot (no chunk rowid is negative).
pub const FREE: i64 = i64::MIN;
/// Kind byte, rowid, check.
const SHORT: usize = 1 + 8 + 4;

fn check(bytes: &[u8]) -> [u8; 4] {
    let h = blake3::hash(bytes);
    h.as_bytes()[..4].try_into().expect("4 bytes")
}

/// One model's vectors, keyed by chunk rowid.
#[derive(Debug)]
pub struct VectorFile {
    path: PathBuf,
    file: File,
    model_id: i64,
    dim: usize,
    /// rowid → (chunker tag, slot in `data`).
    slots: HashMap<i64, (u64, usize)>,
    data: Vec<f16>,
    /// slot → rowid of the vector in it, or [`FREE`].
    owner: Vec<i64>,
    free: Vec<usize>,
    high_water: i64,
    /// Records in the file that are no longer live (replaced or removed), for a later compaction.
    dead: usize,
}

impl VectorFile {
    /// Opens the file at `path` for `model_id` vectors of `dim` floats, creating it if missing.
    /// A header for another model or dimension is [`Error::Corrupt`].
    pub fn open(path: impl AsRef<Path>, model_id: i64, dim: usize) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        // A purge that crashed before its rename leaves its half-written copy behind.
        let _ = std::fs::remove_file(purge_path(&path));
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        let mut vf = Self {
            path,
            file,
            model_id,
            dim,
            slots: HashMap::new(),
            data: Vec::new(),
            owner: Vec::new(),
            free: Vec::new(),
            high_water: 0,
            dead: 0,
        };
        if bytes.len() < HEADER {
            // New, or torn while the header was written: nothing was ever recorded.
            vf.file.set_len(0)?;
            vf.file.seek(SeekFrom::Start(0))?;
            vf.file.write_all(&vf.header())?;
            vf.file.sync_all()?;
            return Ok(vf);
        }
        if bytes[..HEADER] != vf.header() {
            return Err(Error::Corrupt(format!(
                "{} is not a vector file for model {model_id} with {dim} dimensions",
                vf.path.display()
            )));
        }
        let end = vf.replay(&bytes);
        if end < bytes.len() {
            tracing::warn!(
                file = %vf.path.display(),
                dropped = bytes.len() - end,
                "vector file had a torn or damaged tail; cut it off"
            );
            vf.file.set_len(end as u64)?;
            vf.file.sync_all()?;
        }
        vf.file.seek(SeekFrom::End(0))?;
        Ok(vf)
    }

    fn header(&self) -> [u8; HEADER] {
        let mut h = [0u8; HEADER];
        h[..8].copy_from_slice(MAGIC);
        h[8..16].copy_from_slice(&self.model_id.to_le_bytes());
        h[16..20].copy_from_slice(&(self.dim as u32).to_le_bytes());
        let c = blake3::hash(&h[..24]);
        h[24..32].copy_from_slice(&c.as_bytes()[..8]);
        h
    }

    fn add_len(&self) -> usize {
        1 + 8 + 8 + 2 * self.dim + 4
    }

    /// Applies the records in `bytes`; returns where the valid part ends.
    fn replay(&mut self, bytes: &[u8]) -> usize {
        let mut at = HEADER;
        while at < bytes.len() {
            let len = match bytes[at] {
                ADD => self.add_len(),
                REMOVE | MARK => SHORT,
                _ => break,
            };
            let Some(rec) = bytes.get(at..at + len) else {
                break;
            };
            if rec[len - 4..] != check(&rec[..len - 4]) {
                break;
            }
            let rowid = i64::from_le_bytes(rec[1..9].try_into().expect("8 bytes"));
            match rec[0] {
                ADD => {
                    let tag = u64::from_le_bytes(rec[9..17].try_into().expect("8 bytes"));
                    let v: Vec<f16> = rec[17..len - 4]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| f16::from_le_bytes(b))
                        .collect();
                    self.put(rowid, tag, &v);
                }
                REMOVE => self.take(rowid),
                _ => self.high_water = self.high_water.max(rowid),
            }
            at += len;
        }
        at
    }

    fn put(&mut self, rowid: i64, tag: u64, v: &[f16]) {
        let slot = match self.slots.get(&rowid) {
            Some(&(_, slot)) => {
                self.dead += 1;
                slot
            }
            None => match self.free.pop() {
                Some(slot) => slot,
                None => {
                    self.data.extend_from_slice(v);
                    self.owner.push(rowid);
                    self.slots.insert(rowid, (tag, self.owner.len() - 1));
                    return;
                }
            },
        };
        self.data[slot * self.dim..(slot + 1) * self.dim].copy_from_slice(v);
        self.owner[slot] = rowid;
        self.slots.insert(rowid, (tag, slot));
    }

    fn take(&mut self, rowid: i64) {
        if let Some((_, slot)) = self.slots.remove(&rowid) {
            self.owner[slot] = FREE;
            self.free.push(slot);
            self.dead += 2; // the add and the remove
        }
    }

    fn write(&mut self, buf: &[u8]) -> Result<()> {
        self.file.write_all(buf)?;
        self.file.sync_data()?;
        Ok(())
    }

    /// Adds (or replaces) vectors as `(chunk rowid, chunker tag, vector)`, then records
    /// `mark` as the new high-water mark if given. Durable when this returns.
    pub fn add(&mut self, items: &[(i64, u64, &[f32])], mark: Option<i64>) -> Result<()> {
        let mut buf = Vec::with_capacity(items.len() * self.add_len() + SHORT);
        let mut halves = Vec::with_capacity(items.len());
        for &(rowid, tag, v) in items {
            if v.len() != self.dim {
                return Err(Error::Corrupt(format!(
                    "vector of {} dimensions for a {}-dimension file",
                    v.len(),
                    self.dim
                )));
            }
            let h: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
            let start = buf.len();
            buf.push(ADD);
            buf.extend_from_slice(&rowid.to_le_bytes());
            buf.extend_from_slice(&tag.to_le_bytes());
            for x in &h {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            let c = check(&buf[start..]);
            buf.extend_from_slice(&c);
            halves.push((rowid, tag, h));
        }
        if let Some(m) = mark {
            short(&mut buf, MARK, m);
        }
        self.write(&buf)?;
        for (rowid, tag, h) in halves {
            self.put(rowid, tag, &h);
        }
        if let Some(m) = mark {
            self.high_water = self.high_water.max(m);
        }
        Ok(())
    }

    /// Removes the vectors of `rowids` that are present; returns how many. Durable when this
    /// returns.
    pub fn remove(&mut self, rowids: &[i64]) -> Result<usize> {
        let present: Vec<i64> = rowids
            .iter()
            .copied()
            .filter(|r| self.slots.contains_key(r))
            .collect();
        if present.is_empty() {
            return Ok(0);
        }
        let mut buf = Vec::with_capacity(present.len() * SHORT);
        for &r in &present {
            short(&mut buf, REMOVE, r);
        }
        self.write(&buf)?;
        for &r in &present {
            self.take(r);
        }
        Ok(present.len())
    }

    /// Removes the vectors of `rowids` and rewrites the file without any trace of them: the
    /// live records go to a new file, which is made durable and then renamed over the old one.
    /// Unlike [`VectorFile::remove`] it also drops the bytes of every earlier, replaced or
    /// removed record, so nothing of a deleted chunk's vector stays. A crash leaves either the
    /// old file or the new one, never a mix. Returns how many live vectors it removed.
    pub fn purge(&mut self, rowids: &[i64]) -> Result<usize> {
        let removed = rowids.iter().filter(|r| self.slots.contains_key(r)).count();
        if removed == 0 && self.dead == 0 {
            return Ok(0);
        }
        for r in rowids {
            self.take(*r);
        }
        let mut live: Vec<(i64, u64, usize)> =
            self.slots.iter().map(|(&r, &(t, s))| (r, t, s)).collect();
        live.sort_unstable();
        let mut buf = self.header().to_vec();
        let mut data = Vec::with_capacity(live.len() * self.dim);
        let mut owner = Vec::with_capacity(live.len());
        let mut slots = HashMap::with_capacity(live.len());
        for (i, &(rowid, tag, slot)) in live.iter().enumerate() {
            let v = &self.data[slot * self.dim..(slot + 1) * self.dim];
            let start = buf.len();
            buf.push(ADD);
            buf.extend_from_slice(&rowid.to_le_bytes());
            buf.extend_from_slice(&tag.to_le_bytes());
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            let c = check(&buf[start..]);
            buf.extend_from_slice(&c);
            data.extend_from_slice(v);
            owner.push(rowid);
            slots.insert(rowid, (tag, i));
        }
        if self.high_water > 0 {
            short(&mut buf, MARK, self.high_water);
        }
        let tmp = purge_path(&self.path);
        let mut next = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)?;
        next.write_all(&buf)?;
        next.sync_all()?;
        // Release the old file before the rename (Windows cannot replace an open file).
        drop(std::mem::replace(&mut self.file, next));
        std::fs::rename(&tmp, &self.path)?;
        self.file.seek(SeekFrom::End(0))?;
        (self.data, self.owner, self.slots) = (data, owner, slots);
        self.free.clear();
        self.dead = 0;
        Ok(removed)
    }

    /// The vector of chunk `rowid` (as stored, f16 widened) and its chunker tag.
    pub fn get(&self, rowid: i64) -> Option<(u64, Vec<f32>)> {
        let &(tag, slot) = self.slots.get(&rowid)?;
        let v = self.data[slot * self.dim..(slot + 1) * self.dim]
            .iter()
            .map(|x| x.to_f32())
            .collect();
        Some((tag, v))
    }

    /// Every live vector as `(chunk rowid, chunker tag, f16 values)`, in no particular order.
    pub fn iter(&self) -> impl Iterator<Item = (i64, u64, &[f16])> + '_ {
        self.slots.iter().map(|(&rowid, &(tag, slot))| {
            (
                rowid,
                tag,
                &self.data[slot * self.dim..(slot + 1) * self.dim],
            )
        })
    }

    /// The storage, slot by slot: `dim` f16 values per slot, and each slot's chunk rowid
    /// ([`FREE`] for an empty slot). For scans that want contiguous memory.
    pub fn slots(&self) -> (&[f16], &[i64]) {
        (&self.data, &self.owner)
    }

    /// Whether chunk `rowid` has a vector.
    pub fn contains(&self, rowid: i64) -> bool {
        self.slots.contains_key(&rowid)
    }

    /// Live vectors.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether there are no live vectors.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Records in the file that no longer count (replaced or removed vectors).
    pub fn dead_records(&self) -> usize {
        self.dead
    }

    /// The highest chunk rowid the file has absorbed.
    pub fn high_water(&self) -> i64 {
        self.high_water
    }

    /// Dimensions per vector.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The model whose vectors these are (its id in the store's model registry).
    pub fn model_id(&self) -> i64 {
        self.model_id
    }

    /// Where the file is.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Where [`VectorFile::purge`] writes the new file before it replaces the old one.
fn purge_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".purge");
    path.with_file_name(name)
}

/// [`VectorFile::purge`] for the vector file at `path`, whatever model it belongs to (read from
/// its header), without an encoder or an engine. A file that is not a vector file is left alone.
pub fn purge_file(path: &Path, rowids: &[i64]) -> Result<usize> {
    let mut head = [0u8; HEADER];
    if File::open(path)?.read_exact(&mut head).is_err() || &head[..8] != MAGIC {
        return Ok(0);
    }
    let model = i64::from_le_bytes(head[8..16].try_into().expect("8 bytes"));
    let dim = u32::from_le_bytes(head[16..20].try_into().expect("4 bytes")) as usize;
    VectorFile::open(path, model, dim)?.purge(rowids)
}

fn short(buf: &mut Vec<u8>, kind: u8, rowid: i64) {
    let start = buf.len();
    buf.push(kind);
    buf.extend_from_slice(&rowid.to_le_bytes());
    let c = check(&buf[start..]);
    buf.extend_from_slice(&c);
}
