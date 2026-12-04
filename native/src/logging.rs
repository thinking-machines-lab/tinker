//! Logging from native code through Python's `logging`.
//!
//! Native code calls `PYLOGGER.log(level, message)` from any thread. Each record is
//! queued for the event loop registered with `tinker._native.set_log_loop` and
//! emitted on that loop's thread, so the native thread that logs never attaches to
//! the interpreter.

use std::sync::{Arc, PoisonError, RwLock};

use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict, PyTuple};

use crate::event_loop::LoopQueue;

/// Name of the Python logger that receives native log records.
const PYTHON_LOGGER: &str = "tinker._native";

/// The process-wide logger for native code.
pub static PYLOGGER: PyLogger = PyLogger {
    queue: RwLock::new(None),
};

/// Log severity, using the level names of Python's `logging`.
// Native code logs at only some of the levels.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Debug,
    Info,
    Warning,
    Error,
}

impl LogLevel {
    /// Name of the Python `Logger` method that logs at this level.
    fn method(self) -> &'static str {
        match self {
            Self::Debug => "debug",
            Self::Info => "info",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

/// Forwards log records to the Python logger `tinker._native` on the registered
/// event loop.
pub struct PyLogger {
    /// Queue of the event loop registered with `set_log_loop`. `None` until that
    /// loop has run the registration callback.
    queue: RwLock<Option<Arc<LoopQueue>>>,
}

impl PyLogger {
    /// Queues the record for the registered loop without blocking or attaching to
    /// the interpreter. If no loop is registered yet, writes the record to stderr.
    pub fn log(&self, level: LogLevel, message: String) {
        let queue = {
            let queue = self.queue.read().unwrap_or_else(PoisonError::into_inner);
            queue.clone()
        };
        let Some(queue) = queue else {
            eprintln!("{PYTHON_LOGGER} {level:?}: {message}");
            return;
        };
        queue.schedule(move |py| {
            let logged = py
                .import("logging")
                .and_then(|logging| logging.call_method1("getLogger", (PYTHON_LOGGER,)))
                .and_then(|logger| logger.call_method1(level.method(), ("%s", message)));
            if let Err(error) = logged {
                error.write_unraisable(py, None);
            }
        });
    }

    fn set_queue(&self, queue: Arc<LoopQueue>) {
        *self.queue.write().unwrap_or_else(PoisonError::into_inner) = Some(queue);
    }
}

/// `tinker._native.set_log_loop(loop)`: registers `loop` as the event loop that
/// emits native log records. Can be called from any thread; calling it again
/// replaces the registered loop.
#[pyfunction]
#[pyo3(signature = (event_loop, /))]
pub fn set_log_loop(event_loop: &Bound<'_, PyAny>) -> PyResult<()> {
    let py = event_loop.py();
    let target = event_loop.clone().unbind();
    // A loop's queue must be attached on the loop's own thread, so the loop runs this
    // callback to get its queue and register it.
    let take_queue = PyCFunction::new_closure(
        py,
        None,
        None,
        move |args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>| {
            let py = args.py();
            PYLOGGER.set_queue(LoopQueue::of(py, target.bind(py))?);
            PyResult::Ok(())
        },
    )?;
    event_loop.call_method1("call_soon_threadsafe", (take_queue,))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use pyo3::wrap_pyfunction;

    use super::*;
    use crate::event_loop::tests::run_on_loop;

    #[test]
    fn records_logged_on_a_native_thread_reach_the_python_logger_at_their_level() {
        Python::initialize();
        Python::attach(|py| {
            let log = PyCFunction::new_closure(
                py,
                None,
                None,
                |_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>| {
                    // A thread that never attaches to the interpreter.
                    let native = std::thread::spawn(|| {
                        PYLOGGER.log(LogLevel::Warning, "logging test: careful".to_owned());
                        PYLOGGER.log(LogLevel::Debug, "logging test: detail".to_owned());
                    });
                    native.join().unwrap();
                },
            )
            .unwrap();
            let logged: Vec<String> = run_on_loop(
                py,
                c"import asyncio
import logging

async def main(set_log_loop, log):
    logged = []
    both_logged = asyncio.Event()

    def emit(record):
        # Other tests of the crate log through the same logger while this one runs.
        if not record.getMessage().startswith('logging test: '):
            return
        logged.append(f'{record.name} {record.levelname} {record.getMessage()}')
        if len(logged) == 2:
            both_logged.set()

    handler = logging.Handler()
    handler.emit = emit
    logger = logging.getLogger('tinker._native')
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)

    set_log_loop(asyncio.get_running_loop())
    # Yield once so the loop runs the registration callback.
    await asyncio.sleep(0)
    log()
    # Bounded, so that a record that never arrives fails the test.
    await asyncio.wait_for(both_logged.wait(), timeout=60)
    return logged
",
                (wrap_pyfunction!(set_log_loop, py).unwrap(), log),
            )
            .unwrap()
            .extract()
            .unwrap();
            assert_eq!(
                logged,
                [
                    "tinker._native WARNING logging test: careful",
                    "tinker._native DEBUG logging test: detail"
                ]
            );
        });
    }
}
