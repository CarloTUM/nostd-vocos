//! Zero-copy view of a `.nvw` weight file.
//!
//! The file is a 64-byte header followed by little-endian `f32` tensors in a
//! fixed order; `tools/export.py` documents and writes it. Nothing is copied
//! or converted at load time, so the weights can stay in flash or in a
//! read-only mapping.

use crate::Error;

/// `"NVOC"` read as a little-endian `u32`.
pub const MAGIC: u32 = 0x434F_564E;
/// Format version this crate reads.
pub const VERSION: u32 = 1;
/// Size of the file header in bytes.
pub const HEADER_BYTES: usize = 64;
/// Kernel size of the embedding and depthwise convolutions.
pub const KERNEL: usize = 7;
/// Frames of context on each side of a convolution, `KERNEL / 2`.
pub const HALF: usize = KERNEL / 2;
/// Largest number of ConvNeXt layers a [`crate::Stream`] can track.
pub const MAX_LAYERS: usize = 16;
/// Convolution stages in the largest supported model: embedding plus layers.
pub const MAX_STAGES: usize = MAX_LAYERS + 1;

const HEADER_WORDS: usize = HEADER_BYTES / 4;

/// Model dimensions, read from the weight file header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Mel bins per input frame.
    pub n_mels: usize,
    /// Width of the residual stream.
    pub dim: usize,
    /// Width inside a ConvNeXt block.
    pub inter: usize,
    /// Number of ConvNeXt blocks.
    pub layers: usize,
    /// FFT size of the ISTFT head.
    pub n_fft: usize,
    /// Samples per frame.
    pub hop: usize,
    /// Output sample rate in Hz.
    pub sample_rate: u32,
}

impl Config {
    const fn embed_len(&self) -> usize {
        self.dim * KERNEL * self.n_mels + 3 * self.dim
    }

    const fn layer_len(&self) -> usize {
        (KERNEL + 4) * self.dim + 2 * self.inter * self.dim + self.inter
    }

    const fn head_len(&self) -> usize {
        2 * self.dim + (self.n_fft + 2) * (self.dim + 1)
    }

    /// Number of `f32` parameters in the weight file.
    pub const fn param_count(&self) -> usize {
        self.embed_len() + self.layers * self.layer_len() + self.head_len()
    }

    /// Convolution stages: the embedding plus one per ConvNeXt block.
    pub const fn stages(&self) -> usize {
        self.layers + 1
    }

    fn validate(&self) -> Result<(), Error> {
        let ok = self.n_mels > 0
            && self.dim > 0
            && self.inter > 0
            && self.layers > 0
            && self.layers <= MAX_LAYERS
            && self.hop > 0
            && self.n_fft >= 2 * self.hop
            && self.n_fft.is_power_of_two()
            && (self.n_fft / 2).is_multiple_of(self.hop)
            && self.sample_rate > 0;
        if ok {
            Ok(())
        } else {
            Err(Error::UnsupportedConfig)
        }
    }
}

/// Weights of one ConvNeXt block.
#[derive(Clone, Copy)]
pub(crate) struct Layer<'a> {
    /// Depthwise kernel, `[KERNEL][dim]`.
    pub dw: &'a [f32],
    pub dw_bias: &'a [f32],
    pub norm_w: &'a [f32],
    pub norm_b: &'a [f32],
    /// `[inter][dim]`.
    pub pw1: &'a [f32],
    pub pw1_bias: &'a [f32],
    /// `[dim][inter]`, layer scale folded in.
    pub pw2: &'a [f32],
    pub pw2_bias: &'a [f32],
}

/// Weights of the embedding convolution and the norm after it.
#[derive(Clone, Copy)]
pub(crate) struct Embed<'a> {
    /// `[dim][KERNEL][n_mels]`.
    pub w: &'a [f32],
    pub bias: &'a [f32],
    pub norm_w: &'a [f32],
    pub norm_b: &'a [f32],
}

/// Weights of the final norm and the ISTFT head projection.
#[derive(Clone, Copy)]
pub(crate) struct Head<'a> {
    pub norm_w: &'a [f32],
    pub norm_b: &'a [f32],
    /// `[n_fft + 2][dim]`.
    pub w: &'a [f32],
    pub bias: &'a [f32],
}

/// A parsed weight file. Borrows the tensors; cheap to copy.
#[derive(Clone, Copy)]
pub struct Weights<'a> {
    cfg: Config,
    data: &'a [f32],
}

impl<'a> Weights<'a> {
    /// Parses a weight file held as bytes, without copying it.
    ///
    /// The slice must be aligned to four bytes, which [`include_weights!`]
    /// and page-aligned mappings guarantee. Returns [`Error::Misaligned`]
    /// otherwise; copy into a `[f32]` and use [`Weights::from_words`] then.
    ///
    /// [`include_weights!`]: crate::include_weights
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, Error> {
        if cfg!(target_endian = "big") {
            return Err(Error::BigEndian);
        }
        if !bytes.len().is_multiple_of(4) {
            return Err(Error::SizeMismatch);
        }
        if bytes.as_ptr().align_offset(core::mem::align_of::<f32>()) != 0 {
            return Err(Error::Misaligned);
        }
        // SAFETY: the pointer is non-null and aligned for f32 (checked above),
        // the length covers exactly the same bytes, every bit pattern is a
        // valid f32, and the returned slice borrows `bytes` for 'a.
        let words = unsafe { core::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / 4) };
        Self::from_words(words)
    }

    /// Parses a weight file held as `f32` words (the header words are read by
    /// their bit pattern). Use this when the file was read into a `Vec<f32>`.
    pub fn from_words(words: &'a [f32]) -> Result<Self, Error> {
        if cfg!(target_endian = "big") {
            return Err(Error::BigEndian);
        }
        if words.len() < HEADER_WORDS {
            return Err(Error::TooShort);
        }
        let h = |i: usize| words[i].to_bits();
        if h(0) != MAGIC {
            return Err(Error::BadMagic);
        }
        if h(1) != VERSION {
            return Err(Error::UnsupportedVersion);
        }
        const LIMIT: u32 = 1 << 16;
        for i in 2..8 {
            if h(i) >= LIMIT {
                return Err(Error::UnsupportedConfig);
            }
        }
        let cfg = Config {
            n_mels: h(2) as usize,
            dim: h(3) as usize,
            inter: h(4) as usize,
            layers: h(5) as usize,
            n_fft: h(6) as usize,
            hop: h(7) as usize,
            sample_rate: h(8),
        };
        cfg.validate()?;
        let data = &words[HEADER_WORDS..];
        if data.len() != cfg.param_count() {
            return Err(Error::SizeMismatch);
        }
        Ok(Self { cfg, data })
    }

    /// Model dimensions.
    pub const fn config(&self) -> &Config {
        &self.cfg
    }

    pub(crate) fn embed(&self) -> Embed<'a> {
        let c = &self.cfg;
        let mut r = Reader { data: self.data };
        Embed {
            w: r.take(c.dim * KERNEL * c.n_mels),
            bias: r.take(c.dim),
            norm_w: r.take(c.dim),
            norm_b: r.take(c.dim),
        }
    }

    pub(crate) fn layer(&self, index: usize) -> Layer<'a> {
        let c = &self.cfg;
        let start = c.embed_len() + index * c.layer_len();
        let mut r = Reader { data: &self.data[start..start + c.layer_len()] };
        Layer {
            dw: r.take(KERNEL * c.dim),
            dw_bias: r.take(c.dim),
            norm_w: r.take(c.dim),
            norm_b: r.take(c.dim),
            pw1: r.take(c.inter * c.dim),
            pw1_bias: r.take(c.inter),
            pw2: r.take(c.dim * c.inter),
            pw2_bias: r.take(c.dim),
        }
    }

    pub(crate) fn head(&self) -> Head<'a> {
        let c = &self.cfg;
        let start = c.embed_len() + c.layers * c.layer_len();
        let mut r = Reader { data: &self.data[start..] };
        Head {
            norm_w: r.take(c.dim),
            norm_b: r.take(c.dim),
            w: r.take((c.n_fft + 2) * c.dim),
            bias: r.take(c.n_fft + 2),
        }
    }
}

struct Reader<'a> {
    data: &'a [f32],
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [f32] {
        let (head, tail) = self.data.split_at(n);
        self.data = tail;
        head
    }
}

/// Embeds a weight file in the binary, aligned so that
/// [`Weights::from_bytes`] accepts it. Evaluates to a `&'static [u8]`.
///
/// ```ignore
/// static WEIGHTS: &[u8] = nostd_vocos::include_weights!("../data/vocos-mel-24khz.nvw");
/// ```
#[macro_export]
macro_rules! include_weights {
    ($path:expr) => {{
        #[repr(C, align(64))]
        struct Aligned<T: ?Sized>(T);
        static ALIGNED: &Aligned<[u8]> = &Aligned(*include_bytes!($path));
        &ALIGNED.0
    }};
}
