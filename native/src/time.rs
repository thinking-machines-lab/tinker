//! Clock interface for mocking `SystemTime` in tests.

use std::time::SystemTime;

/// Source of the current time.
pub trait Clock: Send + Sync + 'static {
    fn now(&self) -> SystemTime;
}

/// The real clock: reads `SystemTime::now`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> SystemTime {
        SystemTime::now()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::time::{Duration, UNIX_EPOCH};

    use tokio::time::Instant;

    use super::*;

    /// A clock for tests that run on tokio's paused clock. It starts at a fixed
    /// timestamp and advances together with tokio's clock.
    #[derive(Clone, Copy)]
    pub(crate) struct PausedClock {
        created: Instant,
    }

    impl Default for PausedClock {
        fn default() -> Self {
            Self {
                created: Instant::now(),
            }
        }
    }

    impl Clock for PausedClock {
        fn now(&self) -> SystemTime {
            UNIX_EPOCH + Duration::from_secs(1_700_000_000) + self.created.elapsed()
        }
    }
}
