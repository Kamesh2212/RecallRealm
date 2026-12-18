//! Python binding for the RecallRealm core engine (`import recallrealm`).
//!
//! ```python
//! import recallrealm
//! with recallrealm.Engine("store-dir", {"retrieval": {"w_bm25": 0.5}}) as e:
//!     e.ingest("personal", [{"id": "s1", "text": "I moved to Lisbon."}])
//!     e.search("personal", "where do I live?", 5)
//! ```

use std::sync::Mutex;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rr_core::id::{ContentHash, Namespace, SpanId};
use rr_core::{Config, Document, Error};

pyo3::create_exception!(
    recallrealm,
    StoreLocked,
    PyRuntimeError,
    "Another engine holds the store."
);

fn to_py(e: Error) -> PyErr {
    match e {
        Error::StoreLocked { .. } => StoreLocked::new_err(e.to_string()),
        Error::Io(_) | Error::Sqlite(_) | Error::NewerSchema { .. } | Error::Model { .. } => {
            PyRuntimeError::new_err(e.to_string())
        }
        _ => PyValueError::new_err(e.to_string()),
    }
}

/// The engine version.
#[pyfunction]
fn version() -> &'static str {
    rr_core::version()
}

/// The id of `text[start:end]` (byte offsets) in `namespace`, as hex.
#[pyfunction]
fn span_id(namespace: &str, text: &str, start: usize, end: usize) -> PyResult<String> {
    let ns = Namespace::new(namespace).map_err(to_py)?;
    let h = ContentHash::of(text.as_bytes());
    Ok(SpanId::derive(&ns, &h, text.len(), start, end)
        .map_err(to_py)?
        .to_string())
}

fn text(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<String>> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v.extract::<String>()?)),
        _ => Ok(None),
    }
}

fn texts(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<String>> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => Ok(v.extract::<Vec<String>>()?),
        _ => Ok(Vec::new()),
    }
}

fn document(obj: &Bound<'_, PyAny>) -> PyResult<Document> {
    let d = obj.cast::<PyDict>()?;
    Ok(Document {
        id: text(d, "id")?.ok_or_else(|| PyValueError::new_err("document needs an 'id'"))?,
        text: text(d, "text")?.unwrap_or_default(),
        time: text(d, "time")?.unwrap_or_default(),
        parts: texts(d, "parts")?,
        speakers: texts(d, "speakers")?,
    })
}

fn parse_profile(profile: Option<&str>) -> PyResult<Option<rr_core::Profile>> {
    Ok(match profile {
        None => None,
        Some("quality") => Some(rr_core::Profile::Quality),
        Some("fast") => Some(rr_core::Profile::Fast),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "profile must be \"quality\" or \"fast\", not {other:?}"
            )));
        }
    })
}

fn search_options(
    recorded_from: Option<i64>,
    recorded_to: Option<i64>,
    event_from: Option<i64>,
    event_to: Option<i64>,
    profile: Option<&str>,
) -> PyResult<rr_core::SearchOptions> {
    Ok(rr_core::SearchOptions {
        profile: parse_profile(profile)?,
        filter: rr_core::SearchFilter {
            recorded: rr_core::TimeRange {
                from: recorded_from,
                to: recorded_to,
            },
            event: rr_core::TimeRange {
                from: event_from,
                to: event_to,
            },
        },
    })
}

fn pack_options(
    budget_tokens: Option<usize>,
    profile: Option<&str>,
) -> PyResult<rr_core::PackOptions> {
    Ok(rr_core::PackOptions {
        search: rr_core::SearchOptions {
            profile: parse_profile(profile)?,
            ..Default::default()
        },
        budget_tokens,
    })
}

fn list_rank<'py>(
    py: Python<'py>,
    rank: Option<rr_core::ListRank>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    rank.map(|r| {
        let d = PyDict::new(py);
        d.set_item("rank", r.rank)?;
        d.set_item("score", r.score)?;
        Ok(d)
    })
    .transpose()
}

fn hit_trace<'py>(py: Python<'py>, t: rr_core::HitTrace) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("vector", list_rank(py, t.vector)?)?;
    d.set_item("bm25", list_rank(py, t.bm25)?)?;
    d.set_item("fused_rank", t.fused_rank)?;
    Ok(d)
}

/// `"ran"`, or why the stage did not run.
fn stage(s: rr_core::Stage) -> &'static str {
    use rr_core::{Off, Stage};
    match s {
        Stage::Ran => "ran",
        Stage::Off(Off::ZeroWeight) => "zero weight",
        Stage::Off(Off::NoModel) => "no model",
        Stage::Off(Off::FastProfile) => "fast profile",
        Stage::Off(Off::ZeroDepth) => "zero depth",
        Stage::Off(Off::NothingToRank) => "nothing to rank",
        Stage::Off(Off::Unavailable) => "unavailable",
    }
}

fn query_trace<'py>(py: Python<'py>, q: &rr_core::QueryTrace) -> PyResult<Bound<'py, PyDict>> {
    let filter = PyDict::new(py);
    filter.set_item("recorded_from", q.filter.recorded.from)?;
    filter.set_item("recorded_to", q.filter.recorded.to)?;
    filter.set_item("event_from", q.filter.event.from)?;
    filter.set_item("event_to", q.filter.event.to)?;
    let ms = PyDict::new(py);
    ms.set_item("encode", q.ms.encode)?;
    ms.set_item("filter", q.ms.filter)?;
    ms.set_item("vector", q.ms.vector)?;
    ms.set_item("bm25", q.ms.bm25)?;
    ms.set_item("fuse", q.ms.fuse)?;
    ms.set_item("rerank", q.ms.rerank)?;
    ms.set_item("pack", q.ms.pack)?;
    ms.set_item("total", q.ms.total)?;
    let d = PyDict::new(py);
    d.set_item("w_vector", q.w_vector)?;
    d.set_item("w_bm25", q.w_bm25)?;
    d.set_item("rrf_k", q.rrf_k)?;
    d.set_item(
        "aggregation",
        match q.aggregation {
            rr_core::config::Aggregation::Max => "max",
            rr_core::config::Aggregation::Top2 => "top2",
        },
    )?;
    d.set_item(
        "profile",
        match q.profile {
            rr_core::Profile::Quality => "quality",
            rr_core::Profile::Fast => "fast",
        },
    )?;
    d.set_item("filter", filter)?;
    d.set_item("eligible_chunks", q.eligible_chunks)?;
    d.set_item("vector_candidates", q.vector_candidates)?;
    d.set_item("bm25_candidates", q.bm25_candidates)?;
    d.set_item("vector", stage(q.vector))?;
    d.set_item("bm25", stage(q.bm25))?;
    d.set_item("rerank", stage(q.rerank))?;
    d.set_item("ms", ms)?;
    d.set_item("notes", q.notes.clone())?;
    d.set_item(
        "vector_route",
        q.vector_route.map(|r| match r {
            rr_core::trace::Route::Exact => "exact",
            rr_core::trace::Route::Hnsw => "hnsw",
        }),
    )?;
    d.set_item("vector_stale", q.vector_stale)?;
    Ok(d)
}

/// An engine over one store directory. Holds the store lock until `close()` or the end of a
/// `with` block.
#[pyclass(name = "Engine", module = "recallrealm")]
struct PyEngine {
    inner: Mutex<Option<rr_core::Engine>>,
}

impl PyEngine {
    fn with<T>(&self, f: impl FnOnce(&mut rr_core::Engine) -> rr_core::Result<T>) -> PyResult<T> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("engine poisoned"))?;
        let engine = guard
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("engine is closed"))?;
        f(engine).map_err(to_py)
    }
}

#[pymethods]
impl PyEngine {
    /// Opens (or creates) the store in `path`. `config` overrides defaults (nested dict).
    #[new]
    #[pyo3(signature = (path, config=None))]
    fn new(
        py: Python<'_>,
        path: std::path::PathBuf,
        config: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let config = match config {
            Some(c) => {
                let json: String = py.import("json")?.call_method1("dumps", (c,))?.extract()?;
                Config::from_json(&json).map_err(to_py)?
            }
            None => Config::default(),
        };
        let engine = rr_core::Engine::open(path, config).map_err(to_py)?;
        Ok(Self {
            inner: Mutex::new(Some(engine)),
        })
    }

    /// The configuration in use, as JSON.
    fn config_json(&self) -> PyResult<String> {
        self.with(|e| Ok(e.config().to_json()))
    }

    /// Ingests a list of documents (dicts with id, text, time, parts, speakers).
    fn ingest(&self, namespace: &str, docs: &Bound<'_, PyList>) -> PyResult<usize> {
        let docs = docs
            .iter()
            .map(|d| document(&d))
            .collect::<PyResult<Vec<_>>>()?;
        self.with(|e| e.ingest(namespace, &docs))
    }

    /// Source ids of the best `k` results, best first. Optional time windows, unix ms, half-open
    /// `[from, to)`: `recorded_*` (when the store learned a chunk) and `event_*` (when it
    /// happened; a chunk with no event time is left out once an event bound is given).
    /// `profile`: `"quality"` or `"fast"` (skips the reranker); `None` uses `retrieval.profile`.
    #[pyo3(signature = (namespace, query, k, query_time="", recorded_from=None, recorded_to=None, event_from=None, event_to=None, profile=None))]
    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        namespace: &str,
        query: &str,
        k: usize,
        query_time: &str,
        recorded_from: Option<i64>,
        recorded_to: Option<i64>,
        event_from: Option<i64>,
        event_to: Option<i64>,
        profile: Option<&str>,
    ) -> PyResult<Vec<String>> {
        let opts = search_options(recorded_from, recorded_to, event_from, event_to, profile)?;
        self.with(|e| e.search_opts(namespace, query, k, query_time, &opts))
            .map(|hits| hits.into_iter().map(|h| h.source).collect())
    }

    /// [`search`](Self::search) with how it was answered:
    /// `{"hits": [{"source", "score", "rerank", "trace"}], "query": {...}}`. A hit's `trace` has
    /// `vector` and `bm25` (`{"rank", "score"}`, or `None` if not in that list) and
    /// `fused_rank`. In `query`, `vector`, `bm25` and `rerank` are `"ran"` or why not, and `ms`
    /// holds the time of each stage.
    #[pyo3(signature = (namespace, query, k, query_time="", recorded_from=None, recorded_to=None, event_from=None, event_to=None, profile=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_traced<'py>(
        &self,
        py: Python<'py>,
        namespace: &str,
        query: &str,
        k: usize,
        query_time: &str,
        recorded_from: Option<i64>,
        recorded_to: Option<i64>,
        event_from: Option<i64>,
        event_to: Option<i64>,
        profile: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opts = search_options(recorded_from, recorded_to, event_from, event_to, profile)?;
        let traced = self.with(|e| e.search_traced(namespace, query, k, query_time, &opts))?;
        let hits = traced
            .hits
            .into_iter()
            .map(|h| {
                let d = PyDict::new(py);
                d.set_item("source", h.source)?;
                d.set_item("score", h.score)?;
                d.set_item("rerank", h.rerank)?;
                d.set_item("trace", hit_trace(py, h.trace)?)?;
                Ok(d)
            })
            .collect::<PyResult<Vec<_>>>()?;
        let d = PyDict::new(py);
        d.set_item("hits", hits)?;
        d.set_item("query", query_trace(py, &traced.query)?)?;
        Ok(d)
    }

    /// [`pack`](Self::pack) as one string of quoted data to hand to an AI: a
    /// `<recalled_memory>` block in which every line of stored text starts with `> `. The token
    /// budget counts passage text only.
    #[pyo3(signature = (namespace, query, budget_tokens=None, query_time="", profile=None))]
    fn pack_quoted(
        &self,
        namespace: &str,
        query: &str,
        budget_tokens: Option<usize>,
        query_time: &str,
        profile: Option<&str>,
    ) -> PyResult<String> {
        let opts = pack_options(budget_tokens, profile)?;
        self.with(|e| e.pack(namespace, query, query_time, &opts))
            .map(|packed| packed.quoted())
    }

    /// The best verbatim evidence for `query` within `budget_tokens` (`None` uses
    /// `retrieval.budget_tokens`): a list of passages, each a dict with `source`, `start` and
    /// `end` (byte offsets in the source's normalised text), `text`, `tokens`
    /// (`ceil(chars / 4)`), `score`, `rerank` (`None` if not reranked) and `trace`: `hit` (as
    /// in [`search_traced`](Self::search_traced)), `source_rank`, `chunk_rank` and `chunks`.
    #[pyo3(signature = (namespace, query, budget_tokens=None, query_time="", profile=None))]
    fn pack<'py>(
        &self,
        py: Python<'py>,
        namespace: &str,
        query: &str,
        budget_tokens: Option<usize>,
        query_time: &str,
        profile: Option<&str>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let opts = pack_options(budget_tokens, profile)?;
        let packed = self.with(|e| e.pack(namespace, query, query_time, &opts))?;
        packed
            .passages
            .into_iter()
            .map(|p| {
                let d = PyDict::new(py);
                d.set_item("source", p.source)?;
                d.set_item("start", p.start)?;
                d.set_item("end", p.end)?;
                d.set_item("text", p.text)?;
                d.set_item("tokens", p.tokens)?;
                d.set_item("score", p.score)?;
                d.set_item("rerank", p.rerank)?;
                let trace = PyDict::new(py);
                trace.set_item("hit", hit_trace(py, p.trace.hit)?)?;
                trace.set_item("source_rank", p.trace.source_rank)?;
                trace.set_item("chunk_rank", p.trace.chunk_rank)?;
                trace.set_item("chunks", p.trace.chunks)?;
                d.set_item("trace", trace)?;
                Ok(d)
            })
            .collect()
    }

    /// Runs one round of pending background jobs (indexing, embedding, unindexing) and returns
    /// how many were done. Call until it returns 0 to finish indexing what was ingested.
    fn run_jobs(&self) -> PyResult<usize> {
        self.with(|e| e.run_jobs()).map(|stats| stats.done)
    }

    /// Deletes a source and everything derived from it. Returns whether it existed.
    fn delete(&self, namespace: &str, source: &str) -> PyResult<bool> {
        self.with(|e| e.delete(namespace, source))
    }

    /// Releases the store. Further calls raise.
    fn close(&self) -> PyResult<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("engine poisoned"))?;
        if let Some(engine) = guard.take() {
            engine.close();
        }
        Ok(())
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __exit__(
        &self,
        _t: Option<&Bound<'_, PyAny>>,
        _v: Option<&Bound<'_, PyAny>>,
        _tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.close()?;
        Ok(false)
    }
}

/// The `recallrealm` Python module.
#[pymodule]
fn recallrealm(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(span_id, m)?)?;
    m.add_class::<PyEngine>()?;
    m.add("StoreLocked", m.py().get_type::<StoreLocked>())?;
    Ok(())
}
