//! Python binding for the RecallRealm core engine (`import recallrealm`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rr_core::id::{ContentHash, Namespace, SpanId};

fn to_py(e: rr_core::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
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

/// The `recallrealm` Python module.
#[pymodule]
fn recallrealm(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(span_id, m)?)?;
    Ok(())
}
