//! Where the time goes, by section of the decoder.
//!
//! With the `profile` feature a [`Stream`](crate::Stream) can be given a
//! clock and then keeps a running total per section. The clock is a plain
//! function, so this works on a microcontroller as well as under an
//! operating system. Without the feature none of it exists in the binary.

/// Section names, in the order `Stream::profile_take` reports them.
#[cfg(feature = "profile")]
pub const SECTIONS: [&str; COUNT] = [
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

#[cfg(feature = "profile")]
pub(crate) const COUNT: usize = 9;

pub(crate) const EMBED: usize = 0;
pub(crate) const DEPTHWISE: usize = 1;
pub(crate) const PW1: usize = 2;
pub(crate) const GELU: usize = 3;
pub(crate) const PW2: usize = 4;
pub(crate) const HEAD: usize = 5;
pub(crate) const POLAR: usize = 6;
pub(crate) const IFFT: usize = 7;
pub(crate) const OLA: usize = 8;

/// The timer a stream carries. Empty without the `profile` feature.
pub(crate) struct Prof {
    #[cfg(feature = "profile")]
    pub(crate) clock: Option<fn() -> u64>,
    #[cfg(feature = "profile")]
    pub(crate) spent: [u64; COUNT],
}

impl Prof {
    pub(crate) const fn new() -> Self {
        Self {
            #[cfg(feature = "profile")]
            clock: None,
            #[cfg(feature = "profile")]
            spent: [0; COUNT],
        }
    }

    /// Runs `f`, charging its time to `section` if a clock is set.
    #[inline(always)]
    pub(crate) fn time<R>(&mut self, section: usize, f: impl FnOnce() -> R) -> R {
        #[cfg(feature = "profile")]
        if let Some(clock) = self.clock {
            let start = clock();
            let result = f();
            self.spent[section] += clock().wrapping_sub(start);
            return result;
        }
        let _ = section;
        f()
    }
}
