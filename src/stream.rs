//! The streaming decoder.
//!
//! Vocos is not causal: the embedding and each ConvNeXt block convolve over
//! seven frames, three of them in the future. It can still be run as a
//! stream without changing a single output sample. Each convolution stage
//! keeps the last few frames of its own input and emits frame `t` as soon as
//! frame `t + 3` has arrived, so every frame of every layer is computed
//! exactly once and the whole stack answers with a fixed delay of three
//! frames per stage. At the end of the utterance each stage is drained with
//! the zero frames PyTorch's padding would have supplied.
//!
//! A stage may also be told to look fewer than three frames ahead. Its
//! kernel taps beyond that are then dropped. That shortens the delay and
//! changes the output; see [`Stream::with_lookahead`].

use crate::fft;
use crate::kernels::{depthwise, layer_norm, linear};
use crate::math::{gelu, polar};
use crate::profile::{Prof, DEPTHWISE, EMBED, GELU, HEAD, IFFT, OLA, POLAR, PW1, PW2};
use crate::weights::{Config, Layer, Weights, HALF, KERNEL, MAX_STAGES};
use crate::Error;

/// Where each buffer lives inside the caller's state slice, in `f32` words.
#[derive(Clone, Copy)]
struct Layout {
    /// Frames each stage buffer can hold: history, lookahead, one chunk.
    cap: usize,
    y: usize,
    scratch: usize,
    istft: usize,
    total: usize,
}

const fn max(a: usize, b: usize) -> usize {
    if a > b {
        a
    } else {
        b
    }
}

const fn layout(cfg: &Config, chunk: usize) -> Layout {
    let cap = KERNEL - 1 + chunk;
    let y = cap * cfg.n_mels + cfg.layers * cap * cfg.dim;
    let scratch = y + chunk * cfg.dim;
    let istft = scratch + chunk * max(cfg.inter, cfg.n_fft + 2);
    // Window, twiddles, two half spectra, overlap-add, envelope, reciprocals.
    Layout { cap, y, scratch, istft, total: istft + 5 * cfg.n_fft + 2 + cfg.hop }
}

/// Number of `f32` words of state a [`Stream`] needs for this model when it
/// processes at most `chunk` frames at a time.
///
/// It is a `const fn`, so a firmware can size a static array with it.
pub const fn state_len(cfg: &Config, chunk: usize) -> usize {
    layout(cfg, chunk).total
}

/// A streaming Vocos decoder: mel frames in, PCM out.
///
/// It owns no memory. The weights are borrowed from wherever they are
/// stored and all working memory is one caller-provided `[f32]` whose
/// length [`state_len`] gives.
pub struct Stream<'w, 's> {
    weights: Weights<'w>,
    cfg: Config,
    lay: Layout,
    chunk: usize,
    /// Frames of lookahead per stage, `0..=3`.
    look: [u8; MAX_STAGES],
    /// Frames currently held in each stage's input buffer.
    filled: [usize; MAX_STAGES],
    /// Frames the ISTFT has consumed.
    frames_out: usize,
    finished: bool,
    prof: Prof,
    state: &'s mut [f32],
}

impl<'w, 's> Stream<'w, 's> {
    /// Creates a decoder whose output equals the offline model's.
    ///
    /// `chunk` is the largest number of frames processed in one go. Larger
    /// calls to [`push`](Self::push) are split. A larger chunk costs state
    /// memory and saves time, because the weights are walked once per chunk
    /// instead of once per frame.
    pub fn new(weights: Weights<'w>, state: &'s mut [f32], chunk: usize) -> Result<Self, Error> {
        Self::with_lookahead(weights, state, chunk, &[HALF as u8; MAX_STAGES][..weights.config().stages()])
    }

    /// Creates a decoder that looks ahead `lookahead[s]` frames in stage `s`
    /// (stage 0 is the embedding, stage `i + 1` is ConvNeXt block `i`).
    ///
    /// Three frames everywhere is the exact model. With fewer, the kernel
    /// taps that reach further into the future are left out, as if those
    /// frames were zero. The delay shrinks by one frame per frame given up
    /// and the output is no longer the offline model's.
    pub fn with_lookahead(
        weights: Weights<'w>,
        state: &'s mut [f32],
        chunk: usize,
        lookahead: &[u8],
    ) -> Result<Self, Error> {
        let cfg = *weights.config();
        if chunk == 0 {
            return Err(Error::BadInput);
        }
        if lookahead.len() != cfg.stages() || lookahead.iter().any(|&r| r as usize > HALF) {
            return Err(Error::BadLookahead);
        }
        let lay = layout(&cfg, chunk);
        if state.len() < lay.total {
            return Err(Error::StateTooSmall);
        }
        let mut look = [0u8; MAX_STAGES];
        look[..lookahead.len()].copy_from_slice(lookahead);
        let mut stream = Self {
            weights,
            cfg,
            lay,
            chunk,
            look,
            filled: [0; MAX_STAGES],
            frames_out: 0,
            finished: false,
            prof: Prof::new(),
            state: &mut state[..lay.total],
        };
        stream.reset();
        Ok(stream)
    }

    /// Returns to the state before the first frame, ready for a new utterance.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        // Three zero frames ahead of the first real one: the left padding.
        self.filled = [HALF; MAX_STAGES];
        self.frames_out = 0;
        self.finished = false;

        let f = self.cfg.n_fft;
        let ist = &mut self.state[self.lay.istft..];
        let (window, rest) = ist.split_at_mut(f);
        let (cos, rest) = rest.split_at_mut(f / 2);
        let (sin, _) = rest.split_at_mut(f / 2);
        for (i, w) in window.iter_mut().enumerate() {
            // Periodic Hann, as torch.hann_window gives it.
            let a = 2.0 * core::f64::consts::PI * i as f64 / f as f64;
            *w = (0.5 - 0.5 * libm::cos(a)) as f32;
        }
        fft::twiddles(cos, sin);
    }

    /// Model dimensions.
    pub const fn config(&self) -> &Config {
        &self.cfg
    }

    /// Starts timing the sections of the decoder. `clock` is a monotonic
    /// counter in a unit of your choice; the totals come back in it.
    #[cfg(feature = "profile")]
    pub fn profile_with(&mut self, clock: fn() -> u64) {
        self.prof.clock = Some(clock);
    }

    /// Time spent per section since the last call, in clock units, in the
    /// order of [`PROFILE_SECTIONS`](crate::PROFILE_SECTIONS). Resets the totals.
    #[cfg(feature = "profile")]
    pub fn profile_take(&mut self) -> [u64; crate::profile::COUNT] {
        core::mem::replace(&mut self.prof.spent, [0; crate::profile::COUNT])
    }

    /// Frames between pushing a mel frame and receiving the audio block that
    /// starts at its centre: the lookahead of all stages plus the overlap of
    /// the ISTFT.
    pub fn delay_frames(&self) -> usize {
        let conv: usize = self.look[..self.cfg.stages()].iter().map(|&r| r as usize).sum();
        conv + self.cfg.n_fft / 2 / self.cfg.hop
    }

    /// Largest number of samples [`finish`](Self::finish) can write.
    pub fn max_finish_samples(&self) -> usize {
        self.delay_frames() * self.cfg.hop
    }

    /// Feeds mel frames, `n_mels` values each, and writes the audio that
    /// became final into `out`. Returns the number of samples written.
    ///
    /// `out` needs room for `hop` samples per frame pushed. Fewer are
    /// written until the delay has been filled.
    pub fn push(&mut self, mel: &[f32], out: &mut [f32]) -> Result<usize, Error> {
        let m = self.cfg.n_mels;
        if self.finished {
            return Err(Error::Finished);
        }
        if !mel.len().is_multiple_of(m) {
            return Err(Error::BadInput);
        }
        if out.len() < mel.len() / m * self.cfg.hop {
            return Err(Error::OutputTooSmall);
        }
        let mut written = 0;
        for part in mel.chunks(self.chunk * m) {
            let at = self.filled[0] * m;
            self.state[at..at + part.len()].copy_from_slice(part);
            written += self.pump(0, part.len() / m, &mut out[written..]);
        }
        Ok(written)
    }

    /// Ends the utterance and writes the audio still in flight. After `T`
    /// frames in total the stream has produced `(T - 1) * hop` samples, the
    /// same as the offline model.
    ///
    /// `out` needs room for [`max_finish_samples`](Self::max_finish_samples).
    pub fn finish(&mut self, out: &mut [f32]) -> Result<usize, Error> {
        if self.finished {
            return Err(Error::Finished);
        }
        if out.len() < self.max_finish_samples() {
            return Err(Error::OutputTooSmall);
        }
        self.finished = true;
        let mut written = 0;
        for stage in 0..self.cfg.stages() {
            for _ in 0..self.look[stage] {
                let (start, width) = self.stage_buffer(stage);
                let at = start + self.filled[stage] * width;
                self.state[at..at + width].fill(0.0);
                written += self.pump(stage, 1, &mut out[written..]);
            }
        }
        written += self.flush_istft(&mut out[written..]);
        Ok(written)
    }

    /// Offset and frame width of a stage's input buffer.
    fn stage_buffer(&self, stage: usize) -> (usize, usize) {
        let (m, d) = (self.cfg.n_mels, self.cfg.dim);
        if stage == 0 {
            (0, m)
        } else {
            (self.lay.cap * m + (stage - 1) * self.lay.cap * d, d)
        }
    }

    /// Runs the pipeline from `first` onwards after `n` frames were appended
    /// to that stage's input buffer.
    fn pump(&mut self, first: usize, mut n: usize, out: &mut [f32]) -> usize {
        let cfg = self.cfg;
        let lay = self.lay;
        let (m, d) = (cfg.n_mels, cfg.dim);
        let (conv, rest) = self.state.split_at_mut(lay.y);
        let (y, rest) = rest.split_at_mut(lay.scratch - lay.y);
        let (scratch, ist) = rest.split_at_mut(lay.istft - lay.scratch);
        let (embed_buf, layer_bufs) = conv.split_at_mut(lay.cap * m);
        let buf_len = lay.cap * d;

        for stage in first..cfg.stages() {
            self.filled[stage] += n;
            let filled = self.filled[stage];
            let look = self.look[stage] as usize;
            let count = filled.saturating_sub(HALF + look);
            if count == 0 {
                return 0;
            }
            if stage == 0 {
                let at = self.filled[1] * d;
                let dst = &mut layer_bufs[at..at + count * d];
                embed(&self.weights, &mut self.prof, look, &embed_buf[..filled * m], dst, count);
                embed_buf.copy_within(count * m..filled * m, 0);
            } else {
                let (before, after) = layer_bufs.split_at_mut(stage * buf_len);
                let src = &mut before[(stage - 1) * buf_len..];
                let dst = if stage < cfg.layers {
                    let at = self.filled[stage + 1] * d;
                    &mut after[at..at + count * d]
                } else {
                    &mut y[..count * d]
                };
                let layer = self.weights.layer(stage - 1);
                block(&layer, &cfg, &mut self.prof, look, &src[..filled * d], dst, scratch, count);
                src.copy_within(count * d..filled * d, 0);
            }
            self.filled[stage] -= count;
            n = count;
        }

        let head = self.weights.head();
        let width = cfg.n_fft + 2;
        self.prof.time(HEAD, || {
            for frame in y[..n * d].chunks_exact_mut(d) {
                layer_norm(frame, head.norm_w, head.norm_b);
            }
            linear(head.w, d, head.bias, &y[..n * d], d, d, &mut scratch[..n * width], n);
        });
        let mut written = 0;
        for spec in scratch[..n * width].chunks_exact(width) {
            written += istft_frame(ist, &cfg, &mut self.prof, self.frames_out, spec, &mut out[written..]);
            self.frames_out += 1;
        }
        written
    }

    fn flush_istft(&mut self, out: &mut [f32]) -> usize {
        let (f, hop) = (self.cfg.n_fft, self.cfg.hop);
        let ist = &self.state[self.lay.istft..];
        let (ola, env) = ist[3 * f + 2..5 * f + 2].split_at(f);
        // After the last shift, index i holds sample `frames * hop - f/2 + i`.
        // Samples below zero and from `(frames - 1) * hop` on are trimmed.
        let end = f / 2 - hop;
        let start = (f / 2).saturating_sub(self.frames_out * hop);
        if self.frames_out == 0 || start >= end {
            return 0;
        }
        let scale = 1.0 / f as f32;
        for (o, i) in out.iter_mut().zip(start..end) {
            *o = ola[i] * scale / env[i];
        }
        end - start
    }
}

/// Embedding convolution and the norm after it, for `count` output frames.
/// `src` holds the stage's input frames, the first output is centred on
/// frame `HALF`.
fn embed(weights: &Weights<'_>, prof: &mut Prof, look: usize, src: &[f32], dst: &mut [f32], count: usize) {
    let cfg = weights.config();
    let e = weights.embed();
    let taps = HALF + 1 + look;
    prof.time(EMBED, || {
        linear(e.w, KERNEL * cfg.n_mels, e.bias, src, cfg.n_mels, taps * cfg.n_mels, dst, count);
        for frame in dst.chunks_exact_mut(cfg.dim) {
            layer_norm(frame, e.norm_w, e.norm_b);
        }
    })
}

/// One ConvNeXt block for `count` output frames.
#[allow(clippy::too_many_arguments)]
fn block(
    layer: &Layer<'_>,
    cfg: &Config,
    prof: &mut Prof,
    look: usize,
    src: &[f32],
    dst: &mut [f32],
    scratch: &mut [f32],
    count: usize,
) {
    let (d, h) = (cfg.dim, cfg.inter);
    let taps = HALF + 1 + look;
    prof.time(DEPTHWISE, || {
        for (j, frame) in dst.chunks_exact_mut(d).enumerate() {
            depthwise(layer.dw, layer.dw_bias, &src[j * d..(j + taps) * d], taps, frame);
            layer_norm(frame, layer.norm_w, layer.norm_b);
        }
    });
    let mid = &mut scratch[..count * h];
    prof.time(PW1, || linear(layer.pw1, d, layer.pw1_bias, dst, d, d, mid, count));
    prof.time(GELU, || gelu(mid));
    prof.time(PW2, || linear(layer.pw2, h, layer.pw2_bias, mid, h, h, dst, count));
    let residual = &src[HALF * d..(HALF + count) * d];
    for (o, r) in dst.iter_mut().zip(residual) {
        *o += r;
    }
}

/// Turns one frame of head output into audio by inverse FFT, windowing and
/// overlap-add, and writes the block that became final. `ist` holds the
/// window and the twiddles (`n_fft` each), the real and imaginary halves of
/// the spectrum (`n_fft / 2 + 1` each), the overlap-add and window-envelope
/// buffers (`n_fft` each) and `hop` reciprocals of the envelope.
fn istft_frame(ist: &mut [f32], cfg: &Config, prof: &mut Prof, index: usize, spec: &[f32], out: &mut [f32]) -> usize {
    let (f, hop) = (cfg.n_fft, cfg.hop);
    let bins = f / 2 + 1;
    let (window, rest) = ist.split_at_mut(f);
    let (tw, rest) = rest.split_at_mut(f);
    let (cos, sin) = tw.split_at(f / 2);
    let (re, rest) = rest.split_at_mut(bins);
    let (im, rest) = rest.split_at_mut(bins);
    let (ola, rest) = rest.split_at_mut(f);
    let (env, inv) = rest.split_at_mut(f);

    let (log_mag, phase) = spec.split_at(bins);
    prof.time(POLAR, || polar(log_mag, phase, re, im));
    // Leaves sample 2j in re[j] and sample 2j+1 in im[j], not yet divided by n.
    prof.time(IFFT, || fft::inverse_real(re, im, cos, sin));

    prof.time(OLA, || {
        for (((o, w), r), i) in ola.as_chunks_mut::<2>().0.iter_mut().zip(window.as_chunks::<2>().0).zip(&*re).zip(&*im) {
            o[0] += r * w[0];
            o[1] += i * w[1];
        }

        // Index i holds sample `index * hop - f/2 + i`. The first `hop` of
        // them receive nothing more, and they are real output once past the
        // centre padding.
        //
        // From frame `f / hop - 1` on, every block has been covered by the
        // full set of overlapping windows. Its envelope is then the same
        // each time, and so is what the envelope buffer holds after the
        // shift. So from there on the envelope is left alone and the block
        // is scaled by a reciprocal computed once, which also carries the
        // 1/n of the inverse FFT. That spares the envelope update and a
        // division per sample, which matters where division is a software
        // routine.
        let scale = 1.0 / f as f32;
        let steady = f / hop - 1;
        if index <= steady {
            for (e, w) in env.iter_mut().zip(&*window) {
                *e += w * w;
            }
        }
        if index == steady {
            for (v, e) in inv.iter_mut().zip(&*env) {
                *v = scale / e;
            }
        }
        let mut written = 0;
        if index * hop >= f / 2 {
            let out = &mut out[..hop];
            if index >= steady {
                for ((o, a), v) in out.iter_mut().zip(&*ola).zip(&*inv) {
                    *o = a * v;
                }
            } else {
                for ((o, a), e) in out.iter_mut().zip(&*ola).zip(&*env) {
                    *o = a * scale / e;
                }
            }
            written = hop;
        }
        ola.copy_within(hop.., 0);
        ola[f - hop..].fill(0.0);
        if index <= steady {
            env.copy_within(hop.., 0);
            env[f - hop..].fill(0.0);
        }
        written
    })
}
