//! Vector storage and the embedding pass (issue #18). Every engine-level test runs twice: with
//! the vector file only (the default) and with the SQLite f16 copy as well.
//!
//! A deterministic fake encoder stands in for the model, so these tests need no model files;
//! `real_model_embeds_every_chunk` runs the real embedder when `RR_MODELS_SRC` is set.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::Path;

use rr_core::codec::Dictionary;
use rr_core::store::text;
use rr_core::vectors::{self, Encoder, VectorFile};
use rr_core::{Config, Document, Engine, Error};
use rusqlite::Connection;

const DIM: usize = 384; // bge-small, the configured model

/// A deterministic unit vector per text; counts the texts it encodes.
#[derive(Default)]
struct Fake {
    encoded: Cell<usize>,
    dim: usize,
}

impl Fake {
    fn new() -> Self {
        Self {
            encoded: Cell::new(0),
            dim: DIM,
        }
    }
}

fn fake_vector(text: &str, dim: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    let mut h = blake3::Hasher::new();
    h.update(text.as_bytes());
    let mut xof = h.finalize_xof();
    let mut b = [0u8; 2];
    for _ in 0..dim {
        xof.fill(&mut b);
        v.push(f32::from(i16::from_le_bytes(b)) / 32768.0);
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / n).collect()
}

impl Encoder for Fake {
    fn dim(&self) -> usize {
        self.dim
    }
    fn encode(&self, texts: &[&str]) -> rr_core::Result<Vec<Vec<f32>>> {
        self.encoded.set(self.encoded.get() + texts.len());
        Ok(texts.iter().map(|t| fake_vector(t, self.dim)).collect())
    }
}

fn config(sqlite_copy: bool, models: &Path) -> Config {
    let mut c = Config::default();
    c.models.reranker = None; // default `cargo test` loads no real model (#25)
    c.models.dir = Some(models.to_string_lossy().into_owned());
    c.models.download = false;
    c.chunking.max_chars = 120;
    c.vectors.sqlite_copy = sqlite_copy;
    c
}

fn convo(id: &str, turns: usize) -> Document {
    let parts: Vec<String> = (0..turns)
        .map(|i| {
            format!("Turn {i} of {id}: we talked about the garden, the bike and Lisbon trip {i}.")
        })
        .collect();
    Document {
        id: id.into(),
        text: parts.join("\n\n"),
        time: String::new(),
        speakers: (0..turns)
            .map(|i| if i % 2 == 0 { "user" } else { "assistant" }.into())
            .collect(),
        parts,
    }
}

/// Every chunk: rowid → (text, chunker).
fn chunks(conn: &Connection) -> BTreeMap<i64, (String, String)> {
    let rows: Vec<(i64, i64, i64, i64, String)> = conn
        .prepare("SELECT rowid, source_id, start, \"end\", chunker FROM chunk")
        .unwrap()
        .query_map([], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
        })
        .unwrap()
        .map(Result::unwrap)
        .collect();
    rows.into_iter()
        .map(|(rowid, s, a, b, ch)| {
            let t = text::read_range(conn, s, a as usize, b as usize, &Dictionary::None).unwrap();
            (rowid, (t, ch))
        })
        .collect()
}

/// The engine's vectors are exactly the chunks' vectors, tagged with their chunker, in both
/// copies when the SQLite copy is on.
fn assert_complete(eng: &Engine) {
    let conn = eng.store().conn();
    let want = chunks(conn);
    let v = eng.vectors().unwrap();
    let f = v.file();
    let mut have: Vec<i64> = f.iter().map(|(r, _, _)| r).collect();
    have.sort();
    assert_eq!(have, want.keys().copied().collect::<Vec<_>>());
    for (rowid, (text, chunker)) in &want {
        let (tag, got) = f.get(*rowid).unwrap();
        assert_eq!(tag, vectors::chunker_tag(chunker));
        let exp = fake_vector(text, DIM);
        let err = got
            .iter()
            .zip(&exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(err < 1e-3, "chunk {rowid}: f16 error {err}");
    }
    let max = want.keys().max().copied().unwrap_or(0);
    assert!(vectors::high_water(conn, v.model_id()).unwrap() >= max);
    if v.sqlite_copy() {
        let rows: Vec<(i64, i64, Vec<u8>)> = conn
            .prepare("SELECT chunk, chunker, v FROM vector WHERE model = ?1 ORDER BY chunk")
            .unwrap()
            .query_map([v.model_id()], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(
            rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            want.keys().copied().collect::<Vec<_>>()
        );
        for (rowid, tag, blob) in rows {
            let (ftag, fv) = f.get(rowid).unwrap();
            assert_eq!(tag as u64, ftag);
            let tv: Vec<f32> = blob
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| half::f16::from_le_bytes(c).to_f32())
                .collect();
            assert_eq!(tv, fv, "the two copies differ for chunk {rowid}");
        }
    }
}

fn both(test: impl Fn(bool)) {
    test(false);
    test(true);
}

#[test]
fn all_chunks_embedded_after_ingest() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        let docs: Vec<Document> = (0..12).map(|i| convo(&format!("s{i}"), 9)).collect();
        eng.ingest("personal", &docs).unwrap();
        eng.ingest("work", &docs[..3]).unwrap();
        let fake = Fake::new();
        eng.run_jobs_with(&fake).unwrap();
        let n = chunks(eng.store().conn()).len();
        assert!(
            n > vectors::BATCH * 2,
            "want several batches, got {n} chunks"
        );
        assert_eq!(fake.encoded.get(), n);
        assert_complete(&eng);
        // Nothing left: a second pass embeds nothing.
        eng.run_jobs_with(&fake).unwrap();
        assert_eq!(fake.encoded.get(), n);
        // A new source: only its chunks are embedded.
        eng.ingest("personal", &[convo("new", 3)]).unwrap();
        eng.run_jobs_with(&fake).unwrap();
        assert_eq!(fake.encoded.get(), chunks(eng.store().conn()).len());
        assert_complete(&eng);
    });
}

#[test]
fn replaced_chunks_lose_their_vectors() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        let fake = Fake::new();
        // A growing transcript: each re-ingest appends turns and re-cuts the last chunk.
        for turns in [2, 5, 6, 11] {
            eng.ingest("personal", &[convo("live", turns)]).unwrap();
            eng.run_jobs_with(&fake).unwrap();
            assert_complete(&eng);
        }
        // A changed document replaces all its chunks.
        let mut d = convo("doc", 4);
        eng.ingest("personal", std::slice::from_ref(&d)).unwrap();
        eng.run_jobs_with(&fake).unwrap();
        d.parts[0] = "Completely different opening.".into();
        d.text = d.parts.join("\n\n");
        eng.ingest("personal", &[d]).unwrap();
        eng.run_jobs_with(&fake).unwrap();
        assert_complete(&eng);
    });
}

#[test]
fn vectors_survive_reopen_without_re_embedding() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        eng.ingest("personal", &[convo("a", 20)]).unwrap();
        eng.run_jobs_with(&Fake::new()).unwrap();
        drop(eng);
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        let fake = Fake::new();
        eng.run_jobs_with(&fake).unwrap();
        assert_eq!(fake.encoded.get(), 0);
        assert_complete(&eng);
    });
}

fn vector_file(dir: &Path) -> std::path::PathBuf {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "rrv"))
        .collect();
    assert_eq!(files.len(), 1, "{files:?}");
    files.remove(0)
}

#[test]
fn a_lost_vector_file_is_rebuilt() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        eng.ingest("personal", &[convo("a", 30)]).unwrap();
        eng.run_jobs_with(&Fake::new()).unwrap();
        let n = chunks(eng.store().conn()).len();
        drop(eng);
        std::fs::remove_file(vector_file(dir.path())).unwrap();

        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        let fake = Fake::new();
        eng.run_jobs_with(&fake).unwrap();
        // With the SQLite copy no model runs; without it every chunk is embedded again.
        assert_eq!(fake.encoded.get(), if copy { 0 } else { n });
        assert_complete(&eng);
    });
}

#[test]
fn a_torn_tail_is_cut_off_and_completed() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        eng.ingest("personal", &[convo("a", 40)]).unwrap();
        eng.run_jobs_with(&Fake::new()).unwrap();
        drop(eng);
        // A crash mid-write: the last record is half there, then garbage.
        let path = vector_file(dir.path());
        let len = std::fs::metadata(&path).unwrap().len();
        let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(len - 300).unwrap();
        drop(f);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.extend_from_slice(&[1, 2, 3, 4, 5]);
        std::fs::write(&path, bytes).unwrap();

        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        let fake = Fake::new();
        eng.run_jobs_with(&fake).unwrap();
        if copy {
            assert_eq!(fake.encoded.get(), 0);
        } else {
            assert!(fake.encoded.get() > 0);
        }
        assert_complete(&eng);
    });
}

#[test]
fn a_file_for_another_model_is_set_aside() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        eng.ingest("personal", &[convo("a", 10)]).unwrap();
        eng.run_jobs_with(&Fake::new()).unwrap();
        drop(eng);
        let path = vector_file(dir.path());
        drop(VectorFile::open(dir.path().join("other.bin"), 99, 8).unwrap());
        std::fs::copy(dir.path().join("other.bin"), &path).unwrap();

        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        eng.run_jobs_with(&Fake::new()).unwrap();
        assert_complete(&eng);
        let aside = std::fs::read_dir(dir.path())
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .contains("corrupt")
            })
            .count();
        assert_eq!(aside, 1);
    });
}

#[test]
fn only_one_aside_file_is_kept_per_model() {
    let dir = tempfile::tempdir().unwrap();
    let store = rr_core::store::Store::open(dir.path().join("memory.db")).unwrap();
    let path = vectors::Vectors::path(dir.path(), 1);
    let older = dir.path().join("vectors-1.rrv.corrupt-1");
    let other = dir.path().join("vectors-2.rrv.corrupt-1");
    std::fs::write(&older, b"older").unwrap();
    std::fs::write(&other, b"other").unwrap();
    // A file written for another model: damaged from model 1's point of view.
    drop(VectorFile::open(&path, 99, 8).unwrap());

    let cfg = rr_core::config::VectorStorage::default();
    drop(vectors::Vectors::open(store.conn(), dir.path(), 1, 8, &cfg).unwrap());
    let asides: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("vectors-1.rrv.corrupt-"))
        .collect();
    assert_eq!(asides.len(), 1, "{asides:?}");
    assert!(!older.exists(), "older aside file left");
    assert_eq!(std::fs::read(&other).unwrap(), b"other");
}

#[test]
fn a_batch_replayed_after_a_crash_is_harmless() {
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        eng.ingest("personal", &[convo("a", 40)]).unwrap();
        eng.run_jobs_with(&Fake::new()).unwrap();
        // The file got the last batch but the store's mark did not move (crash in between).
        let model = eng.vectors().unwrap().model_id();
        eng.store()
            .conn()
            .execute(
                "UPDATE index_state SET high_water = high_water - 20 WHERE name = ?1",
                [vectors::state_name(model)],
            )
            .unwrap();
        drop(eng);
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        let fake = Fake::new();
        eng.run_jobs_with(&fake).unwrap();
        assert!(fake.encoded.get() > 0 && fake.encoded.get() <= 20);
        assert_complete(&eng);
        assert!(eng.vectors().unwrap().file().dead_records() > 0);
    });
}

#[test]
fn turning_the_sqlite_copy_on_later_fills_it() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut eng = Engine::open(dir.path(), config(false, models.path())).unwrap();
    eng.ingest("personal", &[convo("a", 25)]).unwrap();
    eng.run_jobs_with(&Fake::new()).unwrap();
    drop(eng);
    let eng = Engine::open(dir.path(), config(true, models.path())).unwrap();
    assert_complete(&eng);
}

#[test]
fn an_encoder_of_the_wrong_dimension_is_refused() {
    let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut eng = Engine::open(dir.path(), config(false, models.path())).unwrap();
    eng.ingest("personal", &[convo("a", 3)]).unwrap();
    let wrong = Fake {
        encoded: Cell::new(0),
        dim: 768,
    };
    let err = eng.run_jobs_with(&wrong).unwrap_err();
    assert!(matches!(err, Error::Corrupt(_)), "{err}");
    assert_eq!(wrong.encoded.get(), 0);
}

#[test]
fn no_embedder_means_no_vectors() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = Config::default();
    c.models.reranker = None; // default `cargo test` loads no real model (#25)
    c.models.embedder = None;
    let mut eng = Engine::open(dir.path(), c).unwrap();
    eng.ingest("personal", &[convo("a", 3)]).unwrap();
    eng.run_jobs().unwrap();
    assert!(eng.vectors().is_none());
    let files = std::fs::read_dir(dir.path())
        .unwrap()
        .filter(|e| {
            e.as_ref()
                .unwrap()
                .path()
                .extension()
                .is_some_and(|x| x == "rrv")
        })
        .count();
    assert_eq!(files, 0);
}

#[test]
fn vector_file_add_replace_remove_and_replay() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.rrv");
    let a = fake_vector("a", 4);
    let b = fake_vector("b", 4);
    {
        let mut f = VectorFile::open(&path, 7, 4).unwrap();
        f.add(&[(1, 10, &a), (2, 10, &b)], Some(2)).unwrap();
        f.add(&[(1, 11, &b)], None).unwrap(); // replace
        assert_eq!(f.remove(&[2, 3]).unwrap(), 1);
        f.add(&[(3, 12, &a)], Some(3)).unwrap(); // reuses the freed slot
        assert_eq!(f.len(), 2);
    }
    let f = VectorFile::open(&path, 7, 4).unwrap();
    assert_eq!(f.len(), 2);
    assert_eq!(f.high_water(), 3);
    let (tag, v) = f.get(1).unwrap();
    assert_eq!(tag, 11);
    for (x, y) in v.iter().zip(&b) {
        assert!((x - y).abs() < 1e-3);
    }
    assert!(f.get(2).is_none());
    assert_eq!(f.get(3).unwrap().0, 12);
    assert_eq!(f.dead_records(), 3);
    // Wrong model or dimension: refused, file untouched.
    assert!(matches!(
        VectorFile::open(&path, 8, 4),
        Err(Error::Corrupt(_))
    ));
    assert!(matches!(
        VectorFile::open(&path, 7, 5),
        Err(Error::Corrupt(_))
    ));
    // A vector of the wrong length is refused before anything is written.
    let mut f = VectorFile::open(&path, 7, 4).unwrap();
    assert!(f.add(&[(9, 0, &[1.0, 0.0])], None).is_err());
    assert!(!f.contains(9));
}

/// The real model end to end: ingest, `run_jobs`, every chunk has a 384-dim unit vector.
#[test]
#[ignore = "needs the harness model cache; set RR_MODELS_SRC"]
fn real_model_embeds_every_chunk() {
    let Ok(src) = std::env::var("RR_MODELS_SRC") else {
        return;
    };
    both(|copy| {
        let (dir, models) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let spec = rr_core::models::embedder_spec("bge-small").unwrap();
        rr_core::models::install_from(spec, Path::new(&src), models.path()).unwrap();
        let mut eng = Engine::open(dir.path(), config(copy, models.path())).unwrap();
        eng.ingest("personal", &[convo("a", 30), convo("b", 30)])
            .unwrap();
        eng.run_jobs().unwrap();
        let want = chunks(eng.store().conn());
        let v = eng.vectors().unwrap();
        assert_eq!(v.file().len(), want.len());
        for (_, _, h) in v.file().iter() {
            let n: f32 = h.iter().map(|x| x.to_f32().powi(2)).sum::<f32>().sqrt();
            assert!((n - 1.0).abs() < 1e-2, "norm {n}");
        }
    });
}

// ---- in-place erase (#29 part F) ----

const ED: usize = 8; // dimension of the erase tests' files
const EHEAD: usize = 32;
const EADD: usize = 1 + 8 + 8 + 2 * ED + 4;

/// The f16 bytes of a vector as the file stores them: what a scan for it looks for.
fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
        .collect()
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

/// A file of vectors for rowids 1..=n, one add each, with high-water mark n.
fn erase_file(path: &Path, n: i64) -> Vec<Vec<f32>> {
    let vs: Vec<Vec<f32>> = (1..=n).map(|i| fake_vector(&format!("e{i}"), ED)).collect();
    let mut f = VectorFile::open(path, 5, ED).unwrap();
    let items: Vec<(i64, u64, &[f32])> = vs
        .iter()
        .enumerate()
        .map(|(i, v)| (i as i64 + 1, 7, v.as_slice()))
        .collect();
    f.add(&items, Some(n)).unwrap();
    vs
}

fn assert_intact(path: &Path, vs: &[Vec<f32>], gone: &[i64]) {
    let f = VectorFile::open(path, 5, ED).unwrap();
    assert_eq!(f.len(), vs.len() - gone.len());
    for (i, v) in vs.iter().enumerate() {
        let r = i as i64 + 1;
        if gone.contains(&r) {
            assert!(!f.contains(r), "{r} came back");
        } else {
            let (_, got) = f.get(r).unwrap_or_else(|| panic!("{r} lost"));
            for (a, b) in got.iter().zip(v) {
                assert!((a - b).abs() < 1e-3);
            }
        }
    }
}

#[test]
fn purge_erases_first_middle_and_last_records_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.rrv");
    let vs = erase_file(&path, 100);
    let size = std::fs::metadata(&path).unwrap().len();
    let mut f = VectorFile::open(&path, 5, ED).unwrap();
    assert_eq!(f.purge(&[1, 50, 100]).unwrap(), 3);
    assert_eq!(f.high_water(), 100);
    drop(f);
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(bytes.len() as u64, size, "erased in place, not rewritten");
    for r in [1usize, 50, 100] {
        assert!(!contains(&bytes, &f16_bytes(&vs[r - 1])), "vector {r} left");
        let at = EHEAD + (r - 1) * EADD;
        assert_eq!(bytes[at], 4);
        assert!(bytes[at + 1..at + EADD].iter().all(|&b| b == 0));
    }
    assert!(contains(&bytes, &f16_bytes(&vs[1])));
    assert_intact(&path, &vs, &[1, 50, 100]);
    assert_eq!(VectorFile::open(&path, 5, ED).unwrap().high_water(), 100);
}

#[test]
fn purge_erases_replaced_and_removed_records_too() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.rrv");
    let mut vs = erase_file(&path, 100);
    let old = vs[9].clone(); // chunk 10, about to be replaced
    let (gone, newer) = (vs[19].clone(), fake_vector("newer", ED));
    {
        let mut f = VectorFile::open(&path, 5, ED).unwrap();
        f.add(&[(10, 8, &newer)], None).unwrap(); // replace
        f.remove(&[20]).unwrap(); // remove (a dead add stays in the file)
        vs[9] = newer.clone();
    }
    let bytes = std::fs::read(&path).unwrap();
    assert!(contains(&bytes, &f16_bytes(&old)) && contains(&bytes, &f16_bytes(&gone)));
    let mut f = VectorFile::open(&path, 5, ED).unwrap();
    // Purging an unrelated chunk still erases the dead records.
    assert_eq!(f.purge(&[30]).unwrap(), 1);
    drop(f);
    let bytes = std::fs::read(&path).unwrap();
    for v in [&old, &gone, &vs[29]] {
        assert!(!contains(&bytes, &f16_bytes(v)));
    }
    assert!(contains(&bytes, &f16_bytes(&newer)));
    assert_intact(&path, &vs, &[20, 30]);
}

#[test]
fn add_after_erase_and_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.rrv");
    let mut vs = erase_file(&path, 100);
    let mut f = VectorFile::open(&path, 5, ED).unwrap();
    f.purge(&[40, 41]).unwrap();
    let (a, b) = (fake_vector("after-a", ED), fake_vector("after-b", ED));
    f.add(&[(101, 7, &a), (102, 7, &b)], Some(102)).unwrap(); // reuses the freed slots
    f.add(&[(5, 9, &b)], None).unwrap(); // replaces a live one after an erase
    assert_eq!(f.len(), 100);
    assert!(!f.slots().0.is_empty());
    // A free slot holds no vector in memory either.
    let (data, owner) = f.slots();
    for (i, &o) in owner.iter().enumerate() {
        if o == vectors::FREE {
            assert!(data[i * ED..(i + 1) * ED].iter().all(|x| x.to_f32() == 0.0));
        }
    }
    drop(f);
    vs.push(a);
    vs.push(b.clone());
    vs[4] = b;
    let f = VectorFile::open(&path, 5, ED).unwrap();
    assert_eq!(f.len(), 100);
    assert_eq!(f.high_water(), 102);
    assert_eq!(f.get(101).unwrap().0, 7);
    assert_eq!(f.get(5).unwrap().0, 9);
    assert!(!f.contains(40) && !f.contains(41));
    assert!(f.contains(102) && f.contains(39) && f.contains(42));
}

#[test]
fn a_crash_after_the_kind_byte_finishes_the_erase_on_open() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.rrv");
    let vs = erase_file(&path, 100);
    // Step (a) done for chunks 3 and 60, step (b) not started.
    let mut bytes = std::fs::read(&path).unwrap();
    for r in [3usize, 60] {
        bytes[EHEAD + (r - 1) * EADD] = 4;
    }
    std::fs::write(&path, &bytes).unwrap();
    let f = VectorFile::open(&path, 5, ED).unwrap();
    assert_eq!(f.len(), 98);
    drop(f);
    let after = std::fs::read(&path).unwrap();
    assert_eq!(after.len(), bytes.len());
    for r in [3usize, 60] {
        assert!(!contains(&after, &f16_bytes(&vs[r - 1])));
    }
    assert_intact(&path, &vs, &[3, 60]);
}

#[test]
fn a_crash_in_the_middle_of_the_zeroing_finishes_on_open() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.rrv");
    let vs = erase_file(&path, 100);
    // Chunk 10: kind byte set, half of the body zeroed. Chunk 11: untouched.
    let mut bytes = std::fs::read(&path).unwrap();
    let at = EHEAD + 9 * EADD;
    bytes[at] = 4;
    bytes[at + 1..at + EADD / 2].fill(0);
    std::fs::write(&path, &bytes).unwrap();
    assert_intact_after_open(&path, &vs, &[10]);
    let after = std::fs::read(&path).unwrap();
    assert!(after[at + 1..at + EADD].iter().all(|&b| b == 0));
    assert!(!contains(&after, &f16_bytes(&vs[9])));
}

fn assert_intact_after_open(path: &Path, vs: &[Vec<f32>], gone: &[i64]) {
    assert_intact(path, vs, gone);
}

#[test]
fn a_small_file_is_rewritten_once_a_quarter_is_dead() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.rrv");
    let vs = erase_file(&path, 8);
    let size = std::fs::metadata(&path).unwrap().len();
    let mut f = VectorFile::open(&path, 5, ED).unwrap();
    // 3 of 8 records: over a quarter, so the file is rewritten and shrinks.
    f.purge(&[2, 4, 6]).unwrap();
    assert_eq!(f.high_water(), 8);
    drop(f);
    let after = std::fs::read(&path).unwrap();
    assert!((after.len() as u64) < size);
    for r in [2usize, 4, 6] {
        assert!(!contains(&after, &f16_bytes(&vs[r - 1])));
    }
    assert_intact(&path, &vs, &[2, 4, 6]);
    // And it still takes in-place erases afterwards.
    let mut f = VectorFile::open(&path, 5, ED).unwrap();
    f.add(&[(9, 1, &vs[0])], Some(9)).unwrap();
    f.purge(&[9]).unwrap();
}

#[test]
fn erases_pile_up_until_a_rewrite_drops_them() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.rrv");
    let vs = erase_file(&path, 200);
    let size = std::fs::metadata(&path).unwrap().len();
    let mut f = VectorFile::open(&path, 5, ED).unwrap();
    let mut gone = Vec::new();
    for r in (1..=60).step_by(3) {
        f.purge(&[r]).unwrap();
        gone.push(r);
    }
    drop(f);
    // 20 erased of 200: still in place.
    assert_eq!(std::fs::metadata(&path).unwrap().len(), size);
    assert_intact(&path, &vs, &gone);
    // A reopened file remembers its erased records: more purges reach the threshold and rewrite.
    let mut f = VectorFile::open(&path, 5, ED).unwrap();
    for r in 61..=100 {
        f.purge(&[r]).unwrap();
        gone.push(r);
    }
    drop(f);
    assert!(std::fs::metadata(&path).unwrap().len() < size);
    assert_intact(&path, &vs, &gone);
}
