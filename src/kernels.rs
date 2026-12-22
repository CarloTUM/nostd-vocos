//! Inner loops: dot products, the dense layer, the depthwise convolution and
//! layer normalisation.
//!
//! Every dot product accumulates in a fixed lane order, whatever the chunk
//! size and wherever it sits in a chunk. That is what makes the decoder's
//! output independent of how the input is split into `push` calls.

#[cfg(target_arch = "x86_64")]
use crate::cpu;
use crate::math::sqrt;

/// Independent partial sums per dot product. Element `i` of the inputs goes
/// into lane `i % LANES`; the lanes are added pairwise at the end.
///
/// With SIMD registers 32 lanes are a few vectors side by side. A scalar
/// FPU has one sum per register and few registers, so four it is there.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const LANES: usize = 32;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const LANES: usize = 4;

#[inline(always)]
fn reduce(mut acc: [f32; LANES]) -> f32 {
    let mut n = LANES;
    while n > 1 {
        n /= 2;
        for i in 0..n {
            acc[i] += acc[i + n];
        }
    }
    acc[0]
}

/// Inner product of two equally long slices.
#[inline(always)]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; LANES];
    let (ca, ra) = a.as_chunks::<LANES>();
    let (cb, rb) = b.as_chunks::<LANES>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..LANES {
            acc[i] += x[i] * y[i];
        }
    }
    let mut sum = reduce(acc);
    for (x, y) in ra.iter().zip(rb) {
        sum += x * y;
    }
    sum
}

/// Dense layer over `frames` inputs:
/// `y[n][o] = bias[o] + sum_i w[o][i] * x[n][i]`.
///
/// Row `o` of the weights starts at `w[o * w_stride]`, input `n` starts at
/// `x[n * x_stride]`, and both are read for `in_dim` elements. Strides
/// larger or smaller than `in_dim` let the embedding convolution use this
/// as is: its inputs are overlapping windows, and with a shortened
/// lookahead it reads only the leading part of each weight row.
///
/// The weights are walked once per call, and each group of rows is applied
/// to all frames before the next is touched.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear(
    w: &[f32],
    w_stride: usize,
    bias: &[f32],
    x: &[f32],
    x_stride: usize,
    in_dim: usize,
    y: &mut [f32],
    frames: usize,
) {
    let out_dim = bias.len();
    if out_dim == 0 || frames == 0 {
        return;
    }
    // The SIMD paths below read and write through raw pointers and rely on
    // exactly these bounds.
    assert!(w.len() >= (out_dim - 1) * w_stride + in_dim);
    assert!(x.len() >= (frames - 1) * x_stride + in_dim);
    assert!(y.len() >= frames * out_dim);

    #[cfg(target_arch = "x86_64")]
    {
        if cpu::avx512() {
            // SAFETY: bounds asserted above, AVX-512F detected.
            return unsafe { crate::simd::x86::linear_avx512(w, w_stride, bias, x, x_stride, in_dim, y, frames) };
        }
        if cpu::avx2_fma() {
            // SAFETY: bounds asserted above, AVX2 and FMA detected.
            return unsafe { crate::simd::x86::linear_avx2(w, w_stride, bias, x, x_stride, in_dim, y, frames) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: bounds asserted above; NEON is part of the aarch64 baseline.
        return unsafe { crate::simd::arm::linear_neon(w, w_stride, bias, x, x_stride, in_dim, y, frames) };
    }
    #[allow(unreachable_code)]
    linear_portable(w, w_stride, bias, x, x_stride, in_dim, y, frames)
}

/// [`linear`] without SIMD intrinsics, for every other target.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn linear_portable(
    w: &[f32],
    w_stride: usize,
    bias: &[f32],
    x: &[f32],
    x_stride: usize,
    in_dim: usize,
    y: &mut [f32],
    frames: usize,
) {
    let out_dim = bias.len();
    for (o, &b) in bias.iter().enumerate() {
        let row = &w[o * w_stride..o * w_stride + in_dim];
        for n in 0..frames {
            let input = &x[n * x_stride..n * x_stride + in_dim];
            y[n * out_dim + o] = b + dot(row, input);
        }
    }
}

/// Depthwise convolution for one output frame:
/// `out[c] = bias[c] + sum_k kernel[k][c] * window[k][c]` over `taps` frames.
pub(crate) fn depthwise(kernel: &[f32], bias: &[f32], window: &[f32], taps: usize, out: &mut [f32]) {
    let dim = bias.len();
    out.copy_from_slice(bias);
    for k in 0..taps {
        let w = &kernel[k * dim..(k + 1) * dim];
        let x = &window[k * dim..(k + 1) * dim];
        for ((o, w), x) in out.iter_mut().zip(w).zip(x) {
            *o += w * x;
        }
    }
}

/// Layer normalisation of one frame in place, with `eps = 1e-6` inside the
/// square root and the biased variance, as `torch.nn.LayerNorm` does.
pub(crate) fn layer_norm(x: &mut [f32], weight: &[f32], bias: &[f32]) {
    const EPS: f32 = 1e-6;
    let n = x.len() as f32;

    let (chunks, rest) = x.as_chunks::<LANES>();
    let mut acc = [0.0f32; LANES];
    for c in chunks {
        for i in 0..LANES {
            acc[i] += c[i];
        }
    }
    let mut sum = reduce(acc);
    for v in rest {
        sum += v;
    }
    let mean = sum / n;

    let mut acc = [0.0f32; LANES];
    for c in chunks {
        for i in 0..LANES {
            let d = c[i] - mean;
            acc[i] += d * d;
        }
    }
    let mut sq = reduce(acc);
    for v in rest {
        let d = v - mean;
        sq += d * d;
    }
    let inv = 1.0 / sqrt(sq / n + EPS);

    for ((v, w), b) in x.iter_mut().zip(weight).zip(bias) {
        *v = (*v - mean) * inv * w + b;
    }
}
