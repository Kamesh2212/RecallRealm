//! Smoke test of the scale measurement tool (#29) on a tiny generated corpus, with a fake
//! encoder, so it needs no model files.

#[allow(dead_code)]
#[path = "../examples/scale.rs"]
mod scale;

use std::cell::Cell;
use std::path::Path;

use rr_core::Config;
use rr_core::vectors::Encoder;
use serde_json::{Value, json};

struct Fake(Cell<usize>);

impl Encoder for Fake {
    fn dim(&self) -> usize {
        384
    }
    fn encode(&self, texts: &[&str]) -> rr_core::Result<Vec<Vec<f32>>> {
        self.0.set(self.0.get() + texts.len());
        Ok(texts
            .iter()
            .map(|t| {
                let mut v = vec![0.0; 384];
                for (i, b) in t.bytes().enumerate() {
                    v[(i + b as usize) % 384] += 1.0;
                }
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1.0);
                v.iter_mut().for_each(|x| *x /= n);
                v
            })
            .collect())
    }
}

fn config(models: &Path) -> Config {
    let mut config = scale::config();
    config.models.dir = Some(models.to_string_lossy().into_owned());
    config.models.download = false;
    config
}

fn corpus(dir: &Path) {
    let mut sources = String::new();
    for i in 0..12 {
        let ns = ["ns-tiny", "ns-0", "ns-1"][i % 3];
        let source = json!({
            "id": format!("src-{i}"), "namespace": ns, "kind": "conversation",
            "time": "2023-07-02",
            "turns": [{"role": "user", "content": format!("note number {i} about gardens")}],
        });
        sources += &format!("{source}\n");
    }
    std::fs::write(dir.join("sources.jsonl"), sources).unwrap();
    let query = json!({"namespace": "ns-0", "text": "about gardens"});
    std::fs::write(dir.join("queries.jsonl"), format!("{query}\n{query}\n")).unwrap();
}

#[test]
fn scale_smoke_report_has_every_field() {
    let tmp = tempfile::tempdir().unwrap();
    let (data, store) = (tmp.path().join("corpus"), tmp.path().join("store"));
    std::fs::create_dir_all(&data).unwrap();
    corpus(&data);
    let cfg = config(&tmp.path().join("models"));
    let fake = Fake(Cell::new(0));
    let cache = tmp.path().join("embed.cache");

    let encoder = scale::CachingEncoder::open(&cache, &fake, false).unwrap();
    let built = scale::build(&store, &data, cfg.clone(), &encoder).unwrap();
    assert_eq!(built["sources"], 12);
    assert_eq!(built["synthetic_vectors"], 0);
    // A second call reuses the store.
    assert_eq!(
        scale::build(&store, &data, cfg.clone(), &encoder).unwrap(),
        built
    );

    for variant in scale::VARIANTS {
        let run = || {
            scale::search_run(
                &store,
                &data,
                cfg.clone(),
                variant,
                false,
                2,
                std::time::Duration::ZERO,
                Some(&fake),
            )
            .unwrap()
        };
        let report = scale::median(&[run(), run(), run()]);
        for pass in ["cold", "warm"] {
            for p in ["p50", "p95", "p99"] {
                assert!(
                    report[pass]["total_ms"][p].is_number(),
                    "{variant} {pass} {p}"
                );
            }
            for stage in ["encode", "filter", "vector", "bm25", "fuse", "rerank"] {
                assert!(
                    report[pass]["stages_ms"][stage]["p95"].is_number(),
                    "{stage}"
                );
            }
        }
        for field in ["open_ms", "first_search_ms", "peak_rss_mb"] {
            assert!(report[field].is_number(), "{variant} {field}");
        }
        assert!(report["mean_hits"].as_f64().unwrap() > 0.0, "{variant}");
        assert_eq!(report["vector_not_run"].as_f64(), Some(0.0), "{variant}");
    }

    let writes = scale::writes(&store, &tmp.path().join("scratch"), &data, cfg).unwrap();
    assert!(writes["store_bytes"].as_u64().unwrap() > 0);
    // Too few vectors for an HNSW index.
    assert_eq!(writes["hnsw_rebuild_s"], Value::Null);
    assert!(writes["ingest_one_ms"]["p95"].is_number());
    assert!(writes["delete_one_source_ms"]["p95"].is_number());
}

#[test]
fn cache_hit_returns_identical_vectors() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = tmp.path().join("embed.cache");
    let fake = Fake(Cell::new(0));
    let texts = ["alpha", "beta"];
    let first = {
        let enc = scale::CachingEncoder::open(&cache, &fake, false).unwrap();
        enc.encode(&texts).unwrap()
    };
    // A record cut short is dropped, not misread.
    let mut bytes = std::fs::read(&cache).unwrap();
    bytes.extend_from_slice(&[7; 40]);
    std::fs::write(&cache, bytes).unwrap();

    let enc = scale::CachingEncoder::open(&cache, &fake, true).unwrap();
    assert_eq!(enc.encode(&texts).unwrap(), first);
    assert_eq!(fake.0.get(), 2, "the second read did not embed");

    // A miss is synthetic: a unit vector near a cached one, the same every time.
    let made = enc.encode(&["gamma"]).unwrap().remove(0);
    assert_eq!(enc.encode(&["gamma"]).unwrap()[0], made);
    let cos = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    assert!((cos(&made, &made) - 1.0).abs() < 1e-4);
    assert!(first.iter().any(|v| cos(v, &made) > 0.95));
    assert_eq!(enc.counts(), (2, 2));
}

/// Runs two of a variant's runs, then fails as an interrupted measurement does.
fn interrupted(path: &Path) {
    let mut checkpoint = scale::Checkpoint::load(path.to_path_buf(), "build-a", 3, 10);
    let mut calls = 0;
    let stopped = checkpoint.runs("ns-0", 3, || {
        calls += 1;
        match calls {
            3 => Err(std::io::Error::other("stopped").into()),
            n => Ok(json!(n)),
        }
    });
    assert!(stopped.is_err());
}

/// The runs a measurement by `build` returns, and how many it had to run.
fn resumed(path: &Path, build: &str) -> (scale::Checkpoint, Vec<Value>, usize) {
    let mut checkpoint = scale::Checkpoint::load(path.to_path_buf(), build, 3, 10);
    let mut calls = 0;
    let all = checkpoint
        .runs("ns-0", 3, || {
            calls += 1;
            Ok(json!(10 + calls))
        })
        .unwrap();
    (checkpoint, all, calls)
}

#[test]
fn interrupted_measurement_resumes_with_the_same_build() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("measure.partial.json");
    interrupted(&path);
    let (_, all, calls) = resumed(&path, "build-a");
    assert_eq!(all, [json!(1), json!(2), json!(11)]);
    assert_eq!(calls, 1);
}

#[test]
fn checkpoint_of_another_build_is_ignored() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("measure.partial.json");
    interrupted(&path);
    let (_, all, calls) = resumed(&path, "build-b");
    assert_eq!(all, [json!(11), json!(12), json!(13)]);
    assert_eq!(calls, 3);
}

#[test]
fn finished_measurement_leaves_no_checkpoint() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("measure.partial.json");
    let report = tmp.path().join("measure.json");
    let (checkpoint, all, _) = resumed(&path, "build-a");
    checkpoint.finish(&report, &json!(all)).unwrap();
    assert!(report.exists() && !path.exists());
    let (_, _, calls) = resumed(&path, "build-a");
    assert_eq!(calls, 3, "the next measurement runs again");
}
