//! Latency and throughput on the scale corpora (issue #29, part A). It only measures.
//!
//! ```text
//! cargo run --release -p rr-core --example scale -- <command> --corpus <dir> --work <dir>
//!   ingest    ingest and embed with the real model into a fresh store (chunks/s)
//!   build     build the store through the vector cache <work>/embed.cache
//!             (--synthetic-misses: never embed, a miss gets a noisy copy of a cached vector)
//!   postings  one run_jobs on the store (builds the keyword postings file)
//!   delete    on a copy of the store: open (migrates an old one), N deletes (--deletes, 30), the
//!             largest source, searches right after the first delete, then run_jobs (#29 F)
//!   measure   searches in fresh processes (--runs, --queries, --variants a,b, --rerank),
//!             then rebuild, delete and ingest on a copy of the store
//!             (--pause-ms N: sleep before each timed search, outside the timing)
//! ```
//!
//! Every command prints one JSON object. Stores live in `<work>/<corpus name>/`.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rr_core::config::Profile;
use rr_core::engine::SearchOptions;
use rr_core::filter::{SearchFilter, TimeRange};
use rr_core::models::{self, Embedder, EmbedderOptions};
use rr_core::trace::{Route, Stage};
use rr_core::vectors::Encoder;
use rr_core::{Config, Document, Engine, Result};
use serde_json::{Map, Value, json};

/// Results asked of every search.
const K: usize = 10;
/// The filters of the no-reranker measurements.
pub const VARIANTS: [&str; 5] = ["unfiltered", "ns-tiny", "ns-0", "ns-1", "window"];
/// The `window` variant: events from 2023-06-01 to 2024-01-01 (unix ms).
const WINDOW: (i64, i64) = (1_685_577_600_000, 1_704_067_200_000);
/// Sources deleted, and small documents ingested, by the write measurements.
const DELETES: usize = 5;
const INGESTS: usize = 20;
/// Largest change per dimension of a synthetic vector (noise norm about 0.1 at 384 dimensions).
const NOISE: f32 = 0.009;

type Hash = [u8; 32];

/// The configuration measured: the defaults.
pub fn config() -> Config {
    Config::default()
}

// --------------------------------------------------------------------------- corpus

/// One source of a corpus as a namespace and a document.
fn document(line: &str) -> Result<(String, Document)> {
    let v: Value = serde_json::from_str(line)?;
    let text = |v: &Value| v.as_str().unwrap_or_default().to_owned();
    let turns = v["turns"].as_array().map(Vec::as_slice).unwrap_or_default();
    // The corpora give plain dates, which the engine does not read as an event time (it wants a
    // time of day), and the `window` variant needs one.
    let mut time = text(&v["time"]);
    if time.len() == 10 {
        time.push_str("T00:00:00Z");
    }
    let doc = Document {
        id: text(&v["id"]),
        text: text(&v["text"]),
        time,
        parts: turns.iter().map(|t| text(&t["content"])).collect(),
        speakers: turns.iter().map(|t| text(&t["role"])).collect(),
    };
    Ok((text(&v["namespace"]), doc))
}

fn lines(path: &Path) -> Result<impl Iterator<Item = std::io::Result<String>>> {
    Ok(BufReader::new(File::open(path)?).lines())
}

/// `(namespace, text)` of the first `n` queries.
fn queries(corpus: &Path, n: usize) -> Result<Vec<(String, String)>> {
    let mut out = Vec::new();
    for line in lines(&corpus.join("queries.jsonl"))?.take(n) {
        let v: Value = serde_json::from_str(&line?)?;
        let text = |k: &str| v[k].as_str().unwrap_or_default().to_owned();
        out.push((text("namespace"), text("text")));
    }
    Ok(out)
}

// --------------------------------------------------------------------------- vector cache

/// Vectors by blake3 of their text, appended to a file as they are made.
struct Cache {
    at: HashMap<Hash, usize>,
    vectors: Vec<Vec<f32>>,
    file: BufWriter<File>,
}

impl Cache {
    fn open(path: &Path, dim: usize) -> Result<Self> {
        let record = 32 + 4 * dim;
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)?;
        // A record cut short by an interrupted run is dropped.
        let whole = file.metadata()?.len() / record as u64;
        file.set_len(whole * record as u64)?;
        let (mut at, mut vectors) = (HashMap::new(), Vec::new());
        let mut reader = BufReader::new(&file);
        let mut buf = vec![0u8; record];
        for i in 0..whole as usize {
            reader.read_exact(&mut buf)?;
            let hash: Hash = buf[..32].try_into().expect("32 bytes");
            at.insert(hash, i);
            vectors.push(
                buf[32..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect(),
            );
        }
        let mut file = BufWriter::new(file);
        file.seek(SeekFrom::Start(whole * record as u64))?;
        Ok(Self { at, vectors, file })
    }

    fn add(&mut self, hash: Hash, v: &[f32]) -> Result<()> {
        self.file.write_all(&hash)?;
        for x in v {
            self.file.write_all(&x.to_le_bytes())?;
        }
        self.at.insert(hash, self.vectors.len());
        self.vectors.push(v.to_vec());
        Ok(())
    }
}

/// A cached vector picked by the text's hash, plus noise from the same hash, renormalised.
fn synthetic(vectors: &[Vec<f32>], text: &str) -> Vec<f32> {
    let mut xof = blake3::Hasher::new()
        .update(b"synthetic")
        .update(text.as_bytes())
        .finalize_xof();
    let mut pick = [0u8; 8];
    xof.fill(&mut pick);
    let base = &vectors[(u64::from_le_bytes(pick) % vectors.len() as u64) as usize];
    let mut noise = vec![0u8; 2 * base.len()];
    xof.fill(&mut noise);
    let mut v: Vec<f32> = base
        .iter()
        .zip(noise.as_chunks::<2>().0)
        .map(|(x, b)| {
            let u = f32::from(u16::from_le_bytes(*b)) / f32::from(u16::MAX);
            x + NOISE * (2.0 * u - 1.0)
        })
        .collect();
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

/// An encoder that keeps what `inner` returns, so a text is embedded once across builds. With
/// `synthetic_misses`, `inner` is never called: a text not cached gets a synthetic vector.
pub struct CachingEncoder<'a> {
    inner: &'a dyn Encoder,
    synthetic_misses: bool,
    cache: RefCell<Cache>,
    /// Vectors handed out that are real (embedded or cached) and synthetic.
    counts: RefCell<(u64, u64)>,
}

impl<'a> CachingEncoder<'a> {
    /// Over `inner`, keeping vectors in the file at `path`.
    pub fn open(path: &Path, inner: &'a dyn Encoder, synthetic_misses: bool) -> Result<Self> {
        Ok(Self {
            cache: RefCell::new(Cache::open(path, inner.dim())?),
            inner,
            synthetic_misses,
            counts: RefCell::new((0, 0)),
        })
    }

    /// `(real, synthetic)` vectors handed out.
    pub fn counts(&self) -> (u64, u64) {
        *self.counts.borrow()
    }
}

impl Encoder for CachingEncoder<'_> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn encode(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let hashes: Vec<Hash> = texts
            .iter()
            .map(|t| *blake3::hash(t.as_bytes()).as_bytes())
            .collect();
        let mut cache = self.cache.borrow_mut();
        let missing: Vec<usize> = (0..texts.len())
            .filter(|&i| !cache.at.contains_key(&hashes[i]))
            .collect();
        let mut made = 0;
        if self.synthetic_misses {
            assert!(
                missing.is_empty() || !cache.vectors.is_empty(),
                "--synthetic-misses needs a filled cache: build a smaller corpus first"
            );
            made = missing.len();
        } else if !missing.is_empty() {
            let asked: Vec<&str> = missing.iter().map(|&i| texts[i]).collect();
            for (&i, v) in missing.iter().zip(self.inner.encode(&asked)?) {
                cache.add(hashes[i], &v)?;
            }
            cache.file.flush()?;
        }
        let mut counts = self.counts.borrow_mut();
        counts.0 += (texts.len() - made) as u64;
        counts.1 += made as u64;
        Ok(texts
            .iter()
            .zip(&hashes)
            .map(|(text, hash)| match cache.at.get(hash) {
                Some(&i) => cache.vectors[i].clone(),
                None => synthetic(&cache.vectors, text),
            })
            .collect())
    }
}

// --------------------------------------------------------------------------- build

fn count(eng: &Engine, table: &str) -> Result<i64> {
    let sql = format!("SELECT count(*) FROM {table}");
    Ok(eng.store().conn().query_row(&sql, [], |r| r.get(0))?)
}

fn ingest_corpus(eng: &mut Engine, corpus: &Path) -> Result<usize> {
    let mut sources = 0;
    for line in lines(&corpus.join("sources.jsonl"))? {
        let (ns, doc) = document(&line?)?;
        eng.ingest(&ns, std::slice::from_ref(&doc))?;
        sources += 1;
        if sources % 2000 == 0 {
            eprintln!("ingested {sources} sources");
        }
    }
    Ok(sources)
}

/// Builds `store` from the corpus with `encoder`'s vectors, unless it was built already.
pub fn build(
    store: &Path,
    corpus: &Path,
    config: Config,
    encoder: &CachingEncoder,
) -> Result<Value> {
    let done = store.with_extension("built.json");
    if let Ok(text) = std::fs::read_to_string(&done) {
        return Ok(serde_json::from_str(&text)?);
    }
    if store.exists() {
        std::fs::remove_dir_all(store)?;
    }
    let start = Instant::now();
    let mut eng = Engine::open(store, config)?;
    let sources = ingest_corpus(&mut eng, corpus)?;
    let ingest_s = start.elapsed().as_secs_f64();
    eprintln!("ingested all {sources} sources in {ingest_s:.0} s; indexing and embedding");
    while eng.run_jobs_with(encoder)?.done > 0 {}
    let chunks = count(&eng, "chunk")?;
    eng.close();
    let (real, synth) = encoder.counts();
    let report = json!({
        "sources": sources,
        "chunks": chunks,
        "ingest_s": ingest_s,
        "build_s": start.elapsed().as_secs_f64(),
        "real_vectors": real,
        "synthetic_vectors": synth,
        "synthetic_share": synth as f64 / (real + synth).max(1) as f64,
    });
    std::fs::write(&done, report.to_string())?;
    Ok(report)
}

/// Ingests and embeds the corpus with the configured model into a fresh store: throughput.
fn ingest_throughput(store: &Path, corpus: &Path, config: Config) -> Result<Value> {
    if store.exists() {
        std::fs::remove_dir_all(store)?;
    }
    let start = Instant::now();
    let mut eng = Engine::open(store, config)?;
    let sources = ingest_corpus(&mut eng, corpus)?;
    let ingest_s = start.elapsed().as_secs_f64();
    // Synchronous ingest of small notes while the corpus's jobs are still queued (#29 F: AC5).
    let mut note_ms = Vec::new();
    for i in 0..200 {
        let doc = Document {
            id: format!("scale-note-{i}"),
            text: format!("Note {i}: the deploy window moved to Thursday afternoon."),
            ..Default::default()
        };
        let s = Instant::now();
        eng.ingest("ns-0", std::slice::from_ref(&doc))?;
        note_ms.push(s.elapsed().as_secs_f64() * 1e3);
    }
    let start = Instant::now() - std::time::Duration::from_secs_f64(ingest_s);
    while eng.run_jobs()?.done > 0 {}
    let total_s = start.elapsed().as_secs_f64();
    let chunks = count(&eng, "chunk")?;
    Ok(json!({
        "sources": sources,
        "chunks": chunks,
        "ingest_s": ingest_s,
        "ingest_note_ms": spread(note_ms),
        "total_s": total_s,
        "chunks_per_s": chunks as f64 / total_s,
    }))
}

// --------------------------------------------------------------------------- search

/// Nearest-rank percentile.
fn percentile(sorted: &[f64], p: f64) -> f64 {
    let rank = (p / 100.0 * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len().max(1)) - 1]
}

fn spread(mut ms: Vec<f64>) -> Value {
    ms.sort_by(f64::total_cmp);
    if ms.is_empty() {
        return Value::Null;
    }
    json!({"p50": percentile(&ms, 50.0), "p95": percentile(&ms, 95.0), "p99": percentile(&ms, 99.0)})
}

/// Peak resident memory of this process in MiB (the current one where no peak is to be had).
fn peak_rss_mb() -> Option<f64> {
    let peak = if cfg!(windows) {
        let cmd = format!("(Get-Process -Id {}).PeakWorkingSet64", std::process::id());
        std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command", &cmd])
            .output()
            .ok()
            .and_then(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .trim()
                    .parse::<f64>()
                    .ok()
            })
    } else {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                let kb = s.lines().find_map(|l| l.strip_prefix("VmHWM:"))?;
                kb.split_whitespace().next()?.parse::<f64>().ok()
            })
            .map(|kb| kb * 1024.0)
    };
    peak.or_else(|| memory_stats::memory_stats().map(|m| m.physical_mem as f64))
        .map(|b| b / 1_048_576.0)
}

/// One process's measurement of `variant`: open, a cold pass over the queries, a warm one.
/// `encoder` stands in for the configured embedder and reranker (tests).
#[allow(clippy::too_many_arguments)]
pub fn search_run(
    store: &Path,
    corpus: &Path,
    config: Config,
    variant: &str,
    rerank: bool,
    n: usize,
    pause: Duration,
    encoder: Option<&dyn Encoder>,
) -> Result<Value> {
    let queries = queries(corpus, n)?;
    let mut opts = SearchOptions {
        profile: Some(if rerank {
            Profile::Quality
        } else {
            Profile::Fast
        }),
        ..Default::default()
    };
    if variant == "window" {
        opts.filter = SearchFilter {
            event: TimeRange {
                from: Some(WINDOW.0),
                to: Some(WINDOW.1),
            },
            ..Default::default()
        };
    }
    let start = Instant::now();
    let eng = Engine::open(store, config)?;
    let open_ms = start.elapsed().as_secs_f64() * 1e3;

    let mut first_search_ms = None;
    let mut passes = Map::new();
    let mut routes = BTreeMap::<&str, u64>::new();
    let (mut eligible, mut hits, mut notes) = (0u64, 0u64, Vec::<String>::new());
    let (mut vector_off, mut rerank_ran, mut stale) = (0u64, 0u64, 0usize);
    for pass in ["cold", "warm"] {
        let mut total = Vec::with_capacity(queries.len());
        let mut stages: [(&str, Vec<f64>); 6] = [
            ("encode", Vec::new()),
            ("filter", Vec::new()),
            ("vector", Vec::new()),
            ("bm25", Vec::new()),
            ("fuse", Vec::new()),
            ("rerank", Vec::new()),
        ];
        for (own, text) in &queries {
            let ns = match variant {
                "ns-tiny" | "ns-0" | "ns-1" => variant,
                _ => own,
            };
            std::thread::sleep(pause);
            let start = Instant::now();
            let found = match encoder {
                Some(e) => eng.search_traced_with(ns, text, K, "", e, None, &opts)?,
                None => eng.search_traced(ns, text, K, "", &opts)?,
            };
            let ms = start.elapsed().as_secs_f64() * 1e3;
            first_search_ms.get_or_insert(ms);
            total.push(ms);
            let q = found.query;
            let t = q.ms;
            for ((_, list), v) in stages
                .iter_mut()
                .zip([t.encode, t.filter, t.vector, t.bm25, t.fuse, t.rerank])
            {
                list.push(f64::from(v));
            }
            let route = match q.vector_route {
                Some(Route::Exact) => "exact",
                Some(Route::Hnsw) => "hnsw",
                #[allow(unreachable_patterns)]
                Some(_) => "other",
                None => "none",
            };
            *routes.entry(route).or_default() += 1;
            eligible += q.eligible_chunks.unwrap_or(0) as u64;
            hits += found.hits.len() as u64;
            vector_off += u64::from(q.vector != Stage::Ran);
            rerank_ran += u64::from(q.rerank == Stage::Ran);
            stale = stale.max(q.vector_stale);
            for note in q.notes {
                if notes.len() < 5 && !notes.contains(&note) {
                    notes.push(note);
                }
            }
        }
        let stages: Map<String, Value> = stages
            .into_iter()
            .map(|(name, ms)| (name.to_owned(), spread(ms)))
            .collect();
        passes.insert(
            pass.to_owned(),
            json!({"total_ms": spread(total), "stages_ms": stages}),
        );
    }
    let searches = (2 * queries.len()).max(1) as f64;
    passes.extend([
        ("open_ms".to_owned(), json!(open_ms)),
        ("first_search_ms".to_owned(), json!(first_search_ms)),
        ("peak_rss_mb".to_owned(), json!(peak_rss_mb())),
        ("routes".to_owned(), json!(routes)),
        (
            "mean_eligible_chunks".to_owned(),
            json!(eligible as f64 / searches),
        ),
        ("mean_hits".to_owned(), json!(hits as f64 / searches)),
        ("vector_not_run".to_owned(), json!(vector_off)),
        ("rerank_ran".to_owned(), json!(rerank_ran)),
        ("vector_stale".to_owned(), json!(stale)),
        ("notes".to_owned(), json!(notes)),
    ]);
    Ok(Value::Object(passes))
}

/// The median of each number over the runs (of everything else, the first run's value).
pub fn median(runs: &[Value]) -> Value {
    match &runs[0] {
        Value::Object(first) => Value::Object(
            first
                .keys()
                .map(|k| {
                    let values: Vec<Value> = runs.iter().map(|r| r[k].clone()).collect();
                    (k.clone(), median(&values))
                })
                .collect(),
        ),
        Value::Number(_) => {
            let mut all: Vec<f64> = runs.iter().filter_map(Value::as_f64).collect();
            all.sort_by(f64::total_cmp);
            json!(all[(all.len() - 1) / 2])
        }
        other => other.clone(),
    }
}

// --------------------------------------------------------------------------- writes

fn copy_dir(from: &Path, to: &Path) -> Result<()> {
    if to.exists() {
        std::fs::remove_dir_all(to)?;
    }
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            std::fs::copy(entry.path(), to.join(entry.file_name()))?;
        }
    }
    Ok(())
}

fn dir_bytes(dir: &Path) -> Result<BTreeMap<String, u64>> {
    let mut files = BTreeMap::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        files.insert(
            entry.file_name().to_string_lossy().into_owned(),
            entry.metadata()?.len(),
        );
    }
    Ok(files)
}

/// Store size, then on a copy in `scratch`: HNSW rebuild, ingest of small documents, delete of
/// one source.
pub fn writes(store: &Path, scratch: &Path, corpus: &Path, config: Config) -> Result<Value> {
    let files = dir_bytes(store)?;
    let bytes: u64 = files.values().sum();
    copy_dir(store, scratch)?;
    let hnsw_min = config.vectors.hnsw_min;
    let mut eng = Engine::open(scratch, config)?;

    let rebuild_s = match eng.vectors() {
        Some(mut v) if v.file().len() >= hnsw_min => {
            let conn = eng.store().conn();
            v.drop_index(conn)?;
            let start = Instant::now();
            v.index_catch_up(conn)?;
            v.save_index(conn)?;
            Some(start.elapsed().as_secs_f64())
        }
        // Below `vectors.hnsw_min` there is no index.
        _ => None,
    };

    let mut ingest_ms = Vec::new();
    for i in 0..INGESTS {
        let doc = Document {
            id: format!("scale-note-{i}"),
            text: format!("Note {i}: the deploy window moved to Thursday afternoon."),
            ..Default::default()
        };
        let start = Instant::now();
        eng.ingest("ns-0", std::slice::from_ref(&doc))?;
        ingest_ms.push(start.elapsed().as_secs_f64() * 1e3);
    }

    let mut victims = Vec::new();
    for line in lines(&corpus.join("sources.jsonl"))? {
        let (ns, doc) = document(&line?)?;
        if ns == "ns-0" {
            victims.push(doc.id);
            if victims.len() == DELETES {
                break;
            }
        }
    }
    let mut delete_ms = Vec::new();
    for id in &victims {
        let start = Instant::now();
        eng.delete("ns-0", id)?;
        delete_ms.push(start.elapsed().as_secs_f64() * 1e3);
    }
    eng.close();
    std::fs::remove_dir_all(scratch)?;
    Ok(json!({
        "store_bytes": bytes,
        "store_files": files,
        "hnsw_rebuild_s": rebuild_s,
        "ingest_one_ms": spread(ingest_ms),
        "delete_one_source_ms": spread(delete_ms),
    }))
}

/// Deletes on a copy of the store in `scratch`: the open (which migrates a store of an older
/// schema), `n` sources of `ns-0` one after the other, then the largest source of the corpus,
/// with searches right after the first delete and before any job has run, and the time of the
/// `run_jobs` that follows.
pub fn deletes(
    store: &Path,
    scratch: &Path,
    corpus: &Path,
    config: Config,
    n: usize,
) -> Result<Value> {
    let start = Instant::now();
    copy_dir(store, scratch)?;
    let copy_s = start.elapsed().as_secs_f64();
    let mut victims = Vec::new();
    let mut largest = (0usize, String::new(), String::new());
    for line in lines(&corpus.join("sources.jsonl"))? {
        let (ns, doc) = document(&line?)?;
        let size = doc.text.len() + doc.parts.iter().map(String::len).sum::<usize>();
        if size > largest.0 {
            largest = (size, ns.clone(), doc.id.clone());
        }
        if ns == "ns-0" && victims.len() < n {
            victims.push((ns, doc.id));
        }
    }
    let start = Instant::now();
    let mut eng = Engine::open(scratch, config)?;
    let open_s = start.elapsed().as_secs_f64();
    let schema = eng.store().schema_version()?;
    // Jobs queued by a migration (0012 re-indexes the keyword tables), before any delete.
    let start = Instant::now();
    eng.run_jobs()?;
    let jobs_after_open_s = start.elapsed().as_secs_f64();
    let queries = queries(corpus, 30)?;
    let opts = SearchOptions {
        profile: Some(Profile::Fast),
        ..Default::default()
    };
    let mut delete_ms = Vec::new();
    let mut after_search_ms = Vec::new();
    let (mut repaired_deletes, mut rewritten_deletes) = (0usize, 0usize);
    for (i, (ns, id)) in victims.iter().enumerate() {
        let before = rr_core::store::delete::counters();
        let start = Instant::now();
        eng.delete(ns, id)?;
        delete_ms.push(start.elapsed().as_secs_f64() * 1e3);
        let after = rr_core::store::delete::counters();
        repaired_deletes += usize::from(after.0 > before.0);
        rewritten_deletes += usize::from(after.1 > before.1);
        if i == 0 {
            for (own, text) in &queries {
                let start = Instant::now();
                eng.search_traced(own, text, K, "", &opts)?;
                after_search_ms.push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
    let start = Instant::now();
    eng.delete(&largest.1, &largest.2)?;
    let largest_ms = start.elapsed().as_secs_f64() * 1e3;
    let start = Instant::now();
    eng.run_jobs()?;
    let run_jobs_s = start.elapsed().as_secs_f64();
    eng.close();
    std::fs::remove_dir_all(scratch)?;
    Ok(json!({
        "copy_s": copy_s,
        "open_s": open_s,
        "schema": schema,
        "run_jobs_after_open_s": jobs_after_open_s,
        "deletes": delete_ms.len(),
        "delete_ms": spread(delete_ms.clone()),
        "delete_ms_all": delete_ms,
        "deletes_with_a_separator_repaired": repaired_deletes,
        "deletes_with_a_table_rewritten": rewritten_deletes,
        "separators_repaired": rr_core::store::delete::counters().0,
        "largest_source_bytes": largest.0,
        "delete_largest_ms": largest_ms,
        "search_after_first_delete_ms": spread(after_search_ms),
        "run_jobs_after_s": run_jobs_s,
    }))
}

// --------------------------------------------------------------------------- command line

struct Args {
    command: String,
    flags: HashMap<String, String>,
}

impl Args {
    fn parse(mut argv: impl Iterator<Item = String>) -> Self {
        let command = argv.next().unwrap_or_default();
        let mut flags = HashMap::new();
        let mut argv = argv.peekable();
        while let Some(a) = argv.next() {
            let name = a.trim_start_matches("--").to_owned();
            let value = argv.next_if(|v| !v.starts_with("--")).unwrap_or_default();
            flags.insert(name, value);
        }
        Self { command, flags }
    }

    fn path(&self, name: &str) -> PathBuf {
        PathBuf::from(
            self.flags
                .get(name)
                .unwrap_or_else(|| panic!("--{name} is required")),
        )
    }

    fn pause(&self) -> Duration {
        Duration::from_millis(self.number("pause-ms", 0) as u64)
    }

    fn number(&self, name: &str, default: usize) -> usize {
        self.flags
            .get(name)
            .map_or(default, |v| v.parse().expect("a number"))
    }
}

fn embedder(config: &Config) -> Embedder {
    let name = config.models.embedder.as_deref().expect("an embedder");
    Embedder::new(
        models::embedder_spec(name).expect("in the catalogue"),
        EmbedderOptions {
            models_dir: models::models_dir(config.models.dir.as_deref()),
            allow_download: config.models.download,
            threads: config.models.threads,
            idle_unload: None,
        },
    )
}

/// The finished search runs of a measurement that is not finished, so an interrupted one
/// resumes where it was.
pub struct Checkpoint {
    path: PathBuf,
    /// What a saved file must match to be resumed: the build, `runs` and `queries`.
    stamp: Value,
    done: Map<String, Value>,
}

impl Checkpoint {
    /// Reads `path`, ignoring a file left by another build or with other `runs` or `queries`.
    pub fn load(path: PathBuf, build: &str, runs: usize, queries: usize) -> Checkpoint {
        let stamp = json!({"build": build, "runs": runs, "queries": queries});
        let done = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .filter(|v| v["stamp"] == stamp)
            .and_then(|v| v["done"].as_object().cloned())
            .unwrap_or_default();
        Checkpoint { path, stamp, done }
    }

    /// The runs of `variant`: the saved ones, then `run` for the rest, saving after each.
    pub fn runs(
        &mut self,
        variant: &str,
        runs: usize,
        mut run: impl FnMut() -> Result<Value>,
    ) -> Result<Vec<Value>> {
        let mut all: Vec<Value> = self
            .done
            .get(variant)
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for n in all.len() + 1..=runs {
            let start = Instant::now();
            all.push(run()?);
            eprintln!("{variant} run {n}: {:.0} s", start.elapsed().as_secs_f64());
            self.done
                .insert(variant.to_owned(), Value::Array(all.clone()));
            let saved = json!({"stamp": self.stamp, "done": self.done});
            std::fs::write(&self.path, serde_json::to_string(&saved)?)?;
        }
        Ok(all)
    }

    /// Writes the finished measurement to `report_path` and removes the checkpoint.
    pub fn finish(self, report_path: &Path, report: &Value) -> Result<()> {
        std::fs::write(report_path, serde_json::to_string_pretty(report)?)?;
        if self.path.exists() {
            std::fs::remove_file(&self.path)?;
        }
        Ok(())
    }
}

/// A hash of this executable, which changes when the tool or the engine does.
fn build_id() -> Result<String> {
    let exe = std::fs::read(std::env::current_exe()?)?;
    Ok(blake3::hash(&exe).to_hex().to_string())
}

/// `search_run` in a fresh process, so nothing is loaded or cached in it.
fn child(args: &Args, variant: &str, rerank: bool) -> Result<Value> {
    let mut cmd = std::process::Command::new(std::env::current_exe()?);
    cmd.arg("search")
        .arg("--corpus")
        .arg(args.path("corpus"))
        .arg("--work")
        .arg(args.path("work"))
        .args(["--queries", &args.number("queries", 1000).to_string()])
        .args(["--variants", variant])
        .args(["--pause-ms", &args.number("pause-ms", 0).to_string()]);
    if rerank {
        cmd.arg("--rerank");
    }
    let out = cmd.stderr(std::process::Stdio::inherit()).output()?;
    assert!(out.status.success(), "search run failed: {}", out.status);
    Ok(serde_json::from_slice(&out.stdout)?)
}

fn main() -> Result<()> {
    let args = Args::parse(std::env::args().skip(1));
    let corpus = args.path("corpus");
    let name = corpus.file_name().expect("a corpus directory").to_owned();
    let work = args.path("work").join(&name);
    std::fs::create_dir_all(&work)?;
    let store = work.join("store");
    let rerank = args.flags.contains_key("rerank");
    let report = match args.command.as_str() {
        "ingest" => ingest_throughput(&work.join("ingest"), &corpus, config())?,
        "build" => {
            let inner = embedder(&config());
            let cache = args.path("work").join("embed.cache");
            let synth = args.flags.contains_key("synthetic-misses");
            let encoder = CachingEncoder::open(&cache, &inner, synth)?;
            build(&store, &corpus, config(), &encoder)?
        }
        "postings" => {
            // One run_jobs on the store: builds keyword.rrk when there is none (#29 B2).
            let mut eng = Engine::open(&store, config())?;
            let start = Instant::now();
            eng.run_jobs()?;
            let build_s = start.elapsed().as_secs_f64();
            let file = rr_core::postings::path(&store);
            json!({
                "run_jobs_s": build_s,
                "file_bytes": std::fs::metadata(&file).map(|m| m.len()).ok(),
                "peak_rss_mb": peak_rss_mb(),
            })
        }
        "delete" => deletes(
            &store,
            &work.join("delete"),
            &corpus,
            config(),
            args.number("deletes", 30),
        )?,
        "search" => search_run(
            &store,
            &corpus,
            config(),
            args.flags
                .get("variants")
                .map_or("unfiltered", String::as_str),
            rerank,
            args.number("queries", 1000),
            args.pause(),
            None,
        )?,
        "measure" => {
            let runs = args.number("runs", 5).max(1);
            let chosen = match args.flags.get("variants") {
                Some(v) => v.split(',').map(str::to_owned).collect(),
                None if rerank => vec!["unfiltered".to_owned()],
                None => VARIANTS.map(str::to_owned).to_vec(),
            };
            let queries = args.number("queries", 1000);
            let stem = if rerank { "rerank" } else { "measure" };
            // The pause is in the name, so a paced run does not resume a back-to-back one.
            let pause_ms = args.number("pause-ms", 0);
            let path = work.join(format!("{stem}-{pause_ms}ms.partial.json"));
            let mut checkpoint = Checkpoint::load(path, &build_id()?, runs, queries);
            let mut search = Map::new();
            for variant in &chosen {
                let all = checkpoint.runs(variant, runs, || child(&args, variant, rerank))?;
                search.insert(
                    variant.clone(),
                    json!({"median": median(&all), "runs": all}),
                );
            }
            let mut report = json!({
                "rerank": rerank,
                "runs": runs,
                "queries": args.number("queries", 1000),
                "pause_ms": pause_ms,
                "search": search,
            });
            if !rerank {
                report["writes"] = writes(&store, &work.join("scratch"), &corpus, config())?;
            }
            checkpoint.finish(&work.join(format!("{stem}.json")), &report)?;
            report
        }
        other => panic!("unknown command {other:?}: ingest, build or measure"),
    };
    println!("{report}");
    Ok(())
}
