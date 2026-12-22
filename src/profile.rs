//! Where the time goes, by section of the decoder. Compiled in with the
//! `profile` feature only; without it the `timed!` macro costs nothing.

use core::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Section names, in the order [`take`] reports them.
pub const SECTIONS: [&str; 9] = [
    "embedding conv + norm",
    "depthwise conv + norm",
    "pointwise 1 (dim -> intermediate)",
    "GELU",
    "pointwise 2 (intermediate -> dim)",
    "final norm + head projection",
    "exp / sin / cos",
    "inverse FFT",
    "window + overlap-add",
];

pub(crate) const EMBED: usize = 0;
pub(crate) const DEPTHWISE: usize = 1;
pub(crate) const PW1: usize = 2;
pub(crate) const GELU: usize = 3;
pub(crate) const PW2: usize = 4;
pub(crate) const HEAD: usize = 5;
pub(crate) const POLAR: usize = 6;
pub(crate) const IFFT: usize = 7;
pub(crate) const OLA: usize = 8;

static NANOS: [AtomicU64; SECTIONS.len()] = [const { AtomicU64::new(0) }; SECTIONS.len()];

pub(crate) struct Timer(usize, Instant);

pub(crate) fn start(section: usize) -> Timer {
    Timer(section, Instant::now())
}

impl Drop for Timer {
    fn drop(&mut self) {
        NANOS[self.0].fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// Nanoseconds spent per section since the last call, and resets the counts.
pub fn take() -> [(&'static str, u64); SECTIONS.len()] {
    core::array::from_fn(|i| (SECTIONS[i], NANOS[i].swap(0, Ordering::Relaxed)))
}
