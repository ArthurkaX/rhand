//! Monotonic time source: the system clock in production, a manual clock in tests.

use std::time::{Duration, Instant};

pub trait Clock: Send + Sync {
    fn now(&self) -> Instant;
}

/// The real monotonic clock.
#[derive(Debug)]
pub struct SystemClock {
    origin: Instant,
}

impl SystemClock {
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }

    /// The instant this clock was created; a stable anchor for manual clocks.
    pub fn origin(&self) -> Instant {
        self.origin
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }
}

/// A clock the test moves by hand; it never reads or waits on real time.
#[cfg(test)]
#[derive(Debug)]
pub struct ManualClock {
    base: Instant,
    elapsed: std::sync::atomic::AtomicU64,
}

#[cfg(test)]
impl ManualClock {
    /// Anchored to an arbitrary fixed instant; only offsets between readings matter.
    pub fn new() -> Self {
        Self {
            base: SystemClock::new().origin(),
            elapsed: std::sync::atomic::AtomicU64::new(0),
        }
    }

    pub fn advance(&self, by: Duration) {
        self.elapsed.fetch_add(by.as_nanos() as u64, std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(test)]
impl Clock for ManualClock {
    fn now(&self) -> Instant {
        self.base + Duration::from_nanos(self.elapsed.load(std::sync::atomic::Ordering::SeqCst))
    }
}

#[cfg(test)]
impl Default for ManualClock {
    fn default() -> Self {
        Self::new()
    }
}
