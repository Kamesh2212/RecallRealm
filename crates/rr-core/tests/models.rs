//! Model catalogue, verified installation and the embedder runtime (issue #17).
//!
//! The default tests need no network and no real model: they install a small fake model from
//! a directory and from a local HTTP server. The ignored tests run the catalogued models,
//! installed offline from the benchmark harness's model cache.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::Path;
use std::time::{Duration, Instant};

use rr_core::models::{self, FileSpec, ModelSpec, Pooling};
use rr_core::{Config, Engine, Error};
use sha2::{Digest, Sha256};

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn sha(bytes: &[u8]) -> &'static str {
    leak(
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
    )
}

/// A fake model whose files are `files` (path, content).
fn fake(name: &str, files: &[(&str, &[u8])]) -> &'static ModelSpec {
    let files: Vec<FileSpec> = files
        .iter()
        .map(|(p, c)| FileSpec {
            path: leak((*p).to_owned()),
            sha256: sha(c),
            size: c.len() as u64,
        })
        .collect();
    Box::leak(Box::new(ModelSpec {
        name: leak(name.to_owned()),
        kind: "embedder",
        repo: "test/fake-model",
        revision: "0123456789abcdef",
        files: Box::leak(files.into_boxed_slice()),
        onnx: "model.onnx",
        dim: 4,
        pooling: Pooling::Cls,
        query_prefix: "",
        passage_prefix: "",
    }))
}

const FILES: &[(&str, &[u8])] = &[
    ("model.onnx", b"not really a graph"),
    ("tokenizer.json", b"{}"),
    ("sub/extra.txt", b"nested path"),
];

fn write_files(dir: &Path, files: &[(&str, &[u8])]) {
    for (p, c) in files {
        let path = dir.join(p);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, c).unwrap();
    }
}

#[test]
fn catalogue_is_well_formed() {
    let mut names = std::collections::HashSet::new();
    for m in models::CATALOGUE {
        assert!(names.insert((m.kind, m.name)), "duplicate {}", m.name);
        assert_eq!(m.revision.len(), 40, "{}: pin a full commit", m.name);
        assert!(m.files.iter().any(|f| f.path == m.onnx), "{}", m.name);
        for f in m.files {
            assert_eq!(f.sha256.len(), 64, "{} {}", m.name, f.path);
            assert!(
                f.sha256
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            );
            assert!(f.size > 0);
        }
        for need in ["tokenizer.json", "tokenizer_config.json", "config.json"] {
            assert!(
                m.files.iter().any(|f| f.path == need),
                "{} lacks {need}",
                m.name
            );
        }
    }
    assert_eq!(models::embedder_spec("bge-small").unwrap().dim, 384);
    assert!(models::embedder_spec("nope").is_none());
}

#[test]
fn install_from_directory_verifies_every_file() {
    let spec = fake("dir-install", FILES);
    let src = tempfile::tempdir().unwrap();
    let models_dir = tempfile::tempdir().unwrap();
    write_files(src.path(), FILES);

    assert!(!models::is_installed(spec, models_dir.path()));
    let dir = models::install_from(spec, src.path(), models_dir.path()).unwrap();
    assert!(dir.starts_with(models_dir.path()));
    assert!(models::is_installed(spec, models_dir.path()));
    models::verify(spec, models_dir.path()).unwrap();
    assert_eq!(
        std::fs::read(dir.join("sub/extra.txt")).unwrap(),
        b"nested path"
    );
    // Installed: no download needed, even with downloads off.
    assert_eq!(models::ensure(spec, models_dir.path(), false).unwrap(), dir);

    // Tampering after install is caught by a full verify.
    std::fs::write(dir.join("model.onnx"), b"not really a grapH").unwrap();
    let err = models::verify(spec, models_dir.path()).unwrap_err();
    assert!(err.to_string().contains("model.onnx has checksum"), "{err}");
}

#[test]
fn install_from_hugging_face_cache_layout() {
    let spec = fake("hf-cache", FILES);
    let cache = tempfile::tempdir().unwrap();
    let snapshot = cache
        .path()
        .join("models--test--fake-model/snapshots/0123456789abcdef");
    write_files(&snapshot, FILES);
    let models_dir = tempfile::tempdir().unwrap();
    models::install_from(spec, cache.path(), models_dir.path()).unwrap();
    assert!(models::is_installed(spec, models_dir.path()));
}

#[test]
fn a_bad_file_is_never_installed() {
    let spec = fake("bad-file", FILES);
    let src = tempfile::tempdir().unwrap();
    write_files(src.path(), FILES);
    std::fs::write(src.path().join("tokenizer.json"), b"{ }").unwrap(); // same size, wrong bytes
    let models_dir = tempfile::tempdir().unwrap();
    let err = models::install_from(spec, src.path(), models_dir.path()).unwrap_err();
    assert!(matches!(err, Error::Model { .. }), "{err}");
    assert!(err.to_string().contains("tokenizer.json"), "{err}");
    assert!(!models::is_installed(spec, models_dir.path()));
    // Neither the bad file nor its temporary copy is left behind.
    let dir = models_dir.path().join("bad-file/0123456789abcdef");
    let left: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        !left.iter().any(|n| n.starts_with("tokenizer.json")),
        "{left:?}"
    );
}

#[test]
fn downloads_off_names_the_offline_path() {
    let spec = fake("offline", FILES);
    let models_dir = tempfile::tempdir().unwrap();
    let err = models::ensure(spec, models_dir.path(), false).unwrap_err();
    assert!(err.to_string().contains("downloads are off"), "{err}");
    assert!(err.to_string().contains("install_from"), "{err}");
}

/// Serves `files` at `/test/fake-model/resolve/<rev>/<path>` until `requests` were answered.
/// Returns the endpoint URL and a log of requested paths.
fn serve(
    files: HashMap<String, Vec<u8>>,
    requests: usize,
) -> (String, std::sync::mpsc::Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for stream in listener.incoming().take(requests) {
            let mut stream = stream.unwrap();
            let mut line = String::new();
            BufReader::new(&stream).read_line(&mut line).unwrap();
            let path = line.split_whitespace().nth(1).unwrap_or("").to_owned();
            let key = path
                .strip_prefix("/test/fake-model/resolve/0123456789abcdef/")
                .unwrap_or("");
            let _ = tx.send(key.to_owned());
            let resp = match files.get(key) {
                Some(body) => {
                    let mut r = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .into_bytes();
                    r.extend_from_slice(body);
                    r
                }
                None => b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    .to_vec(),
            };
            let _ = stream.write_all(&resp);
        }
    });
    (url, rx)
}

#[test]
fn download_fetches_pinned_files_and_verifies_them() {
    let spec = fake("download", FILES);
    let served: HashMap<String, Vec<u8>> = FILES
        .iter()
        .map(|(p, c)| ((*p).to_owned(), c.to_vec()))
        .collect();
    let (url, log) = serve(served, FILES.len());
    let models_dir = tempfile::tempdir().unwrap();
    let dir = models::download(spec, models_dir.path(), &url).unwrap();
    assert!(models::is_installed(spec, models_dir.path()));
    models::verify(spec, models_dir.path()).unwrap();
    let mut asked: Vec<String> = log.try_iter().collect();
    asked.sort();
    assert_eq!(asked, ["model.onnx", "sub/extra.txt", "tokenizer.json"]);
    // Installed now: a second call fetches nothing (the server is gone).
    assert_eq!(models::ensure(spec, models_dir.path(), true).unwrap(), dir);
}

#[test]
fn a_tampered_download_is_refused() {
    let spec = fake("tampered", FILES);
    let mut served: HashMap<String, Vec<u8>> = FILES
        .iter()
        .map(|(p, c)| ((*p).to_owned(), c.to_vec()))
        .collect();
    served.insert("model.onnx".into(), b"a different graph!".to_vec());
    let (url, _log) = serve(served, FILES.len());
    let models_dir = tempfile::tempdir().unwrap();
    let err = models::download(spec, models_dir.path(), &url).unwrap_err();
    assert!(err.to_string().contains("model.onnx"), "{err}");
    assert!(!models::is_installed(spec, models_dir.path()));
    assert!(
        !models_dir
            .path()
            .join("tampered/0123456789abcdef/model.onnx")
            .exists()
    );
}

#[test]
fn engine_registers_its_embedder_without_loading_it() {
    let dir = tempfile::tempdir().unwrap();
    let models_dir = tempfile::tempdir().unwrap();
    let mut config = Config::default();
    config.models.dir = Some(models_dir.path().to_string_lossy().into_owned());
    config.models.download = false;
    let eng = Engine::open(dir.path().join("store"), config.clone()).unwrap();
    let (embedder, id) = eng.embedder().unwrap();
    assert_eq!(embedder.spec().name, "bge-small");
    assert!(!embedder.is_loaded());
    assert_eq!(embedder.loads(), 0);
    let row: (String, String, i64, String) = eng
        .store()
        .conn()
        .query_row(
            "SELECT name, version, dim, kind FROM model WHERE id = ?1",
            [id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )
        .unwrap();
    assert_eq!(
        row,
        (
            "bge-small".into(),
            models::embedder_spec("bge-small").unwrap().revision.into(),
            384,
            "embedder".into()
        )
    );
    // Not installed and downloads off: the first embedding fails cleanly, saying why.
    let err = embedder.query("hello").unwrap_err();
    assert!(err.to_string().contains("downloads are off"), "{err}");
    assert!(!embedder.is_loaded());
    drop(eng);

    // Reopening maps to the same registry row.
    let eng = Engine::open(dir.path().join("store"), config).unwrap();
    assert_eq!(eng.embedder().unwrap().1, id);
    let n: i64 = eng
        .store()
        .conn()
        .query_row(
            "SELECT count(*) FROM model WHERE kind = 'embedder'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(n, 1);
    // The default reranker is registered too, and also not loaded.
    let n: i64 = eng
        .store()
        .conn()
        .query_row(
            "SELECT count(*) FROM model WHERE kind = 'reranker' AND name = 'ms-minilm'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(n, 1);
}

#[test]
fn engine_without_embedder_and_unknown_embedder() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = Config::default();
    config.models.embedder = None;
    let eng = Engine::open(dir.path().join("a"), config.clone()).unwrap();
    assert!(eng.embedder().is_none());

    config.models.embedder = Some("bge-smal".into());
    let err = Engine::open(dir.path().join("b"), config).unwrap_err();
    assert!(err.to_string().contains("not in the catalogue"), "{err}");
    assert!(err.to_string().contains("bge-small"), "{err}");
}

#[test]
fn models_dir_prefers_configuration() {
    assert_eq!(
        models::models_dir(Some("/x/models")),
        Path::new("/x/models")
    );
    assert!(models::models_dir(None).ends_with("models"));
}

// --- Real models. `RR_MODELS_SRC`: the harness's model cache (`bench/.cache/models`). ---

fn installed(name: &str) -> Option<(tempfile::TempDir, &'static ModelSpec)> {
    let src = std::env::var("RR_MODELS_SRC").ok()?;
    let spec = models::embedder_spec(name).unwrap();
    let dir = tempfile::tempdir().unwrap();
    models::install_from(spec, Path::new(&src), dir.path()).unwrap();
    Some((dir, spec))
}

fn embedder(dir: &Path, spec: &'static ModelSpec, idle: Option<Duration>) -> models::Embedder {
    models::Embedder::new(
        spec,
        models::EmbedderOptions {
            models_dir: dir.to_path_buf(),
            allow_download: false,
            threads: 0,
            idle_unload: idle,
        },
    )
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

/// Texts for the parity test: LoCoMo turns and questions (`RR_LOCOMO`), plus edge cases.
fn parity_texts() -> (Vec<String>, Vec<String>) {
    let mut passages = vec![
        "x".to_owned(),
        "Ünïcödé, emoji 🎉 and CJK 記憶 in one line.".to_owned(),
        "word ".repeat(2000), // far past the 512-token limit: truncation must match
    ];
    let mut queries = vec!["where do I live?".to_owned()];
    if let Ok(path) = std::env::var("RR_LOCOMO") {
        let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        for sample in raw.as_array().unwrap().iter().take(3) {
            for (k, v) in sample["conversation"].as_object().unwrap() {
                if k.starts_with("session_") && !k.ends_with("date_time") {
                    let turns = v.as_array().into_iter().flatten();
                    let texts: Vec<&str> = turns.filter_map(|t| t["text"].as_str()).collect();
                    passages.extend(texts.iter().take(40).map(|t| (*t).to_owned()));
                    // Whole sessions too: long, multi-turn passages.
                    passages.push(texts.join("\n\n"));
                }
            }
            let qa = sample["qa"].as_array().unwrap();
            queries.extend(
                qa.iter()
                    .take(80)
                    .filter_map(|q| Some(q["question"].as_str()?.to_owned())),
            );
        }
    }
    (passages, queries)
}

/// The engine's vectors against fastembed's, on the same files. Needs `RR_MODELS_SRC`, `RR_PY`
/// (the bench's Python) and `RR_BENCH`; `RR_LOCOMO` adds real conversation text.
#[test]
#[ignore = "needs the harness model cache and Python; set RR_MODELS_SRC, RR_PY, RR_BENCH"]
fn parity_with_fastembed() {
    let (Ok(src), Ok(py), Ok(bench)) = (
        std::env::var("RR_MODELS_SRC"),
        std::env::var("RR_PY"),
        std::env::var("RR_BENCH"),
    ) else {
        return;
    };
    let (passages, queries) = parity_texts();
    for name in ["bge-small", "bge-base", "minilm"] {
        let (dir, spec) = installed(name).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let (inp, out) = (tmp.path().join("in.json"), tmp.path().join("out.json"));
        let job = serde_json::json!({"model": name, "cache": src, "passages": passages, "queries": queries});
        std::fs::write(&inp, job.to_string()).unwrap();
        let st = std::process::Command::new(&py)
            .arg(Path::new(&bench).join("scripts/fastembed_vectors.py"))
            .arg(&inp)
            .arg(&out)
            .env("PYTHONPATH", &bench)
            .status()
            .unwrap();
        assert!(st.success());
        let want: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
        let as_vecs = |v: &serde_json::Value| -> Vec<Vec<f32>> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|r| {
                    r.as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_f64().unwrap() as f32)
                        .collect()
                })
                .collect()
        };

        let e = embedder(dir.path(), spec, None);
        let t = Instant::now();
        let refs: Vec<&str> = passages.iter().map(String::as_str).collect();
        let got_p = e.passages(&refs).unwrap();
        let p_time = t.elapsed();
        let got_q: Vec<Vec<f32>> = queries.iter().map(|q| e.query(q).unwrap()).collect();
        let mut worst = (1.0f64, String::new());
        let mut sum = 0.0;
        let pairs = got_p
            .iter()
            .zip(as_vecs(&want["passages"]))
            .zip(&passages)
            .chain(got_q.iter().zip(as_vecs(&want["queries"])).zip(&queries));
        let mut n = 0;
        for ((g, w), text) in pairs {
            assert_eq!(g.len(), spec.dim);
            let c = cosine(g, &w);
            sum += c;
            n += 1;
            if c < worst.0 {
                worst = (c, text.chars().take(60).collect());
            }
        }
        println!(
            "{name}: {n} texts ({} passages in {p_time:?}), min cosine {:.6} on {:?}, mean {:.7}",
            passages.len(),
            worst.0,
            worst.1,
            sum / n as f64
        );
        assert!(
            worst.0 >= 0.999,
            "{name}: min cosine {} on {:?}",
            worst.0,
            worst.1
        );
    }
}

/// Batching never changes a vector: each text embedded among 40 mixed ones equals the text
/// embedded alone, in the order given. A CLS model and a mean-pooling one. Needs `RR_MODELS_SRC`.
#[test]
#[ignore = "needs the harness model cache; set RR_MODELS_SRC; run with --release"]
fn batched_vectors_equal_one_at_a_time() {
    let mut texts: Vec<String> = vec![
        String::new(),
        "x".into(),
        "Where do I live?".into(),
        "記憶は大切です。東京に住んでいます。".into(),
        "Party 🎉🎂 tonight, bring snacks 🍕".into(),
        "word ".repeat(2000), // past the token limit
        "記".repeat(900),     // past it too, with few bytes per token
        "the cat sat".into(),
        "the dog ran".into(), // equal lengths
    ];
    for i in texts.len()..40 {
        texts.push(format!(
            "Note {i}: {}",
            "we met in the park and talked. ".repeat(i % 11 * i % 37)
        ));
    }
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    for name in ["bge-small", "minilm"] {
        let Some((dir, spec)) = installed(name) else {
            return;
        };
        let e = embedder(dir.path(), spec, None);
        let batched = e.passages(&refs).unwrap();
        assert_eq!(batched.len(), texts.len());
        for (i, (got, text)) in batched.iter().zip(&refs).enumerate() {
            let alone = e.passages(&[text]).unwrap().pop().unwrap();
            let c = cosine(got, &alone);
            assert!(c >= 0.999_999, "{name}: text {i}: cosine {c}");
        }
    }
}

/// Process memory with the model unloaded, loaded, and unloaded again (issue #17's report), and
/// the idle timeout unloading on its own. Needs `RR_MODELS_SRC`.
#[test]
#[ignore = "needs the harness model cache; set RR_MODELS_SRC; run with --release"]
fn idle_ram_with_models_loaded_and_unloaded() {
    let rss = || memory_stats::memory_stats().unwrap().physical_mem as f64 / 1048576.0;
    for name in ["bge-small", "bge-base", "minilm"] {
        let Some((dir, spec)) = installed(name) else {
            return;
        };
        let idle = Duration::from_millis(300);
        let e = embedder(dir.path(), spec, Some(idle));
        let before = rss();
        let t = Instant::now();
        e.load().unwrap();
        let load_time = t.elapsed();
        e.passages(&["warm up the session with one passage"; 32])
            .unwrap();
        let loaded = rss();
        // The reaper unloads after the idle timeout: wait on the state, not on a fixed sleep.
        let deadline = Instant::now() + Duration::from_secs(20);
        while e.is_loaded() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!e.is_loaded(), "{name}: idle unload did not happen");
        let after = rss();
        // The next use loads it again.
        e.query("back again").unwrap();
        assert_eq!(e.loads(), 2);
        println!(
            "{name}: RSS unloaded {before:.0} MiB, loaded {loaded:.0} MiB (+{:.0}), after idle \
             unload {after:.0} MiB (+{:.0} over start); load {load_time:?}",
            loaded - before,
            after - before
        );
    }
}

// --- Real rerankers (#25). Fetched once into the user's models directory (`RR_MODELS_DIR`). ---

fn reranker(name: &str, idle: Option<Duration>) -> models::Reranker {
    // Tests run in parallel: install once, under a lock, so two never write the same files.
    static FETCH: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let spec = models::reranker_spec(name).unwrap();
    {
        let _g = FETCH.lock().unwrap_or_else(|p| p.into_inner());
        models::ensure(spec, &models::models_dir(None), true).unwrap();
    }
    models::Reranker::new(
        spec,
        models::EmbedderOptions {
            models_dir: models::models_dir(None),
            allow_download: true,
            threads: 0,
            idle_unload: idle,
        },
    )
}

#[test]
#[ignore = "downloads the ms-marco reranker; run with --release"]
fn real_reranker_orders_relevant_first() {
    let query = "Where did Caroline move from four years ago?";
    let passages = [
        "We need to buy milk, eggs and bread before the weekend.",
        "Caroline said she moved here from Sweden four years ago.",
        "The match ended two all after extra time.",
    ];
    for name in ["ms-minilm", "ms-minilm-fp32"] {
        let r = reranker(name, None);
        let s = r.score(query, &passages).unwrap();
        assert_eq!(s.len(), 3, "{name}");
        assert!(s[1] > s[0] && s[1] > s[2], "{name}: {s:?}");
        // Scoring one pair alone gives the same logit, up to padding and (int8) dynamic
        // quantisation, which depends on the batch.
        let one = r.score(query, &passages[1..2]).unwrap();
        assert!(
            (one[0] - s[1]).abs() <= 0.02 * s[1].abs().max(1.0),
            "{name}: {one:?} vs {s:?}"
        );
        assert!(r.score(query, &[]).unwrap().is_empty());
    }
}

#[test]
#[ignore = "downloads the ms-marco reranker; run with --release"]
fn real_reranker_batch_of_one_equals_the_pair_alone() {
    let query = "Where did Caroline move from four years ago?";
    let passage = "Caroline said she moved here from Sweden four years ago.";
    let r = reranker("ms-minilm", None);
    // The second passage's batch of one (a fifth pair) runs with the same padding as alone.
    let long = "We need to buy milk, eggs and bread before the weekend. ".repeat(4);
    let five = [long.as_str(), &long, &long, &long, passage];
    let got = r.score(query, &five).unwrap();
    assert_eq!(got[4], r.score(query, &[passage]).unwrap()[0]);
}

#[test]
#[ignore = "downloads the ms-marco reranker; run with --release"]
fn real_reranker_budget_scores_a_prefix() {
    let query = "Where did Caroline move from four years ago?";
    // About 300 words, so each pair is cut at 256 tokens.
    let long = "The match ended two all after extra time and the crowd went home. ".repeat(22);
    let passages = vec![long.as_str(); 30];
    let budget = |tokens| {
        let r = reranker("ms-minilm", None)
            .with_max_tokens(256)
            .with_budget(tokens);
        r.score(query, &passages).unwrap().len()
    };
    assert_eq!(budget(0), 30);
    assert_eq!(budget(3500), 13);
    assert_eq!(budget(100), 10);
}

#[test]
#[ignore = "downloads the ms-marco reranker; run with --release"]
fn real_reranker_unloads_after_idle() {
    let rss = || memory_stats::memory_stats().unwrap().physical_mem as f64 / 1048576.0;
    let idle = Duration::from_millis(300);
    let r = reranker("ms-minilm", Some(idle));
    let before = rss(); // the helper installed the files; nothing is loaded yet
    let t = Instant::now();
    r.load().unwrap();
    let load_time = t.elapsed();
    let loaded = rss();
    assert!(r.is_loaded());
    let deadline = Instant::now() + Duration::from_secs(20);
    while r.is_loaded() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(!r.is_loaded(), "idle unload did not happen");
    r.score("q", &["p"]).unwrap();
    assert!(r.is_loaded());
    assert_eq!(r.loads(), 2);
    eprintln!(
        "ms-minilm: load {load_time:?}, RSS {before:.0} -> {loaded:.0} MiB (+{:.0})",
        loaded - before
    );
}
