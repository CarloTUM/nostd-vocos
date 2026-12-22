//! Streaming inference for the [Vocos](https://github.com/gemelo-ai/vocos)
//! neural vocoder in `#![no_std]` Rust.
//!
//! Mel frames go in, PCM comes out, a chunk at a time. On the pretrained
//! weights the stream produces the same samples as decoding the whole
//! utterance at once, with a fixed delay. There is no heap: the weights are
//! borrowed from flash or a file mapping and all working memory is one
//! slice whose length is known at compile time.
//!
//! ```no_run
//! use nostd_vocos::{state_len, Stream, Weights};
//!
//! # fn mel_frames() -> impl Iterator<Item = [f32; 100]> { core::iter::empty() }
//! # fn play(_: &[f32]) {}
//! # let file: &[f32] = &[];
//! let weights = Weights::from_words(file)?;
//! let cfg = *weights.config();
//!
//! const CHUNK: usize = 8;
//! let mut state = vec![0.0; state_len(&cfg, CHUNK)];
//! let mut stream = Stream::new(weights, &mut state, CHUNK)?;
//!
//! let mut pcm = vec![0.0; stream.max_finish_samples().max(cfg.hop)];
//! for frame in mel_frames() {
//!     let n = stream.push(&frame, &mut pcm)?;
//!     play(&pcm[..n]);
//! }
//! let n = stream.finish(&mut pcm)?;
//! play(&pcm[..n]);
//! # Ok::<(), nostd_vocos::Error>(())
//! ```

#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

#[cfg(feature = "std")]
extern crate std;

/// Runs `$body`, charging its time to a profile section when the `profile`
/// feature is on.
macro_rules! timed {
    ($section:ident, $body:expr) => {{
        #[cfg(feature = "profile")]
        let _timer = $crate::profile::start($crate::profile::$section);
        $body
    }};
}

#[cfg(target_arch = "x86_64")]
mod cpu;
mod fft;
mod kernels;
mod math;
#[cfg(feature = "profile")]
pub mod profile;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod simd;
mod stream;
mod weights;

pub use stream::{state_len, Stream};
pub use weights::{Config, Weights, HEADER_BYTES, MAX_LAYERS};

/// What can go wrong. Nothing in this crate panics on bad input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The weight file is shorter than its header.
    TooShort,
    /// The weight file does not start with `NVOC`.
    BadMagic,
    /// The weight file has a format version this crate does not read.
    UnsupportedVersion,
    /// The header describes a model this crate cannot run.
    UnsupportedConfig,
    /// The weight file's length does not match its header.
    SizeMismatch,
    /// The weight bytes are not aligned to four bytes.
    Misaligned,
    /// Weight files are little-endian and so must the target be.
    BigEndian,
    /// The state slice is shorter than [`state_len`] asks for.
    StateTooSmall,
    /// The mel input is not a whole number of frames, or the chunk is zero.
    BadInput,
    /// The output slice cannot hold what the call may write.
    OutputTooSmall,
    /// The stream was finished; call `reset` before the next utterance.
    Finished,
    /// The lookahead is not one value of at most 3 per stage.
    BadLookahead,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Error::TooShort => "weight file is shorter than its header",
            Error::BadMagic => "not a Vocos weight file",
            Error::UnsupportedVersion => "unsupported weight file version",
            Error::UnsupportedConfig => "unsupported model configuration",
            Error::SizeMismatch => "weight file length does not match its header",
            Error::Misaligned => "weight bytes are not aligned to four bytes",
            Error::BigEndian => "big-endian targets are not supported",
            Error::StateTooSmall => "state slice is too small",
            Error::BadInput => "input is not a whole number of frames",
            Error::OutputTooSmall => "output slice is too small",
            Error::Finished => "stream is already finished",
            Error::BadLookahead => "lookahead must be one value of at most 3 per stage",
        })
    }
}

impl core::error::Error for Error {}
