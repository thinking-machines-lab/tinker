//! `tinker._native`: the native extension module of the Tinker Python SDK.
//!
//! Built by maturin from the SDK's `pyproject.toml` and shipped inside the
//! `tinker` wheel; `src/tinker/_native.pyi` declares its Python interface.
//!
//! Native work runs on the process-wide [`runtime`] and reaches Python through the
//! [`bridge`], as `asyncio.Future` objects. What needs the interpreter runs on the
//! calling loop's own thread, through [`event_loop`]. The [`http`] client serves the
//! crate's own requests, authenticated through [`auth`].
//!
//! Native code logs through [`logging`], which forwards each record to Python's
//! `logging` on the event loop registered with `set_log_loop`.

use pyo3::prelude::*;

pub mod auth;
pub mod bridge;
pub mod event_loop;
pub mod http;
pub mod logging;
pub mod runtime;
pub mod time;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(logging::set_log_loop, m)?)?;
    Ok(())
}
