//! The dense layer, in register blocks.
//!
//! Nearly all of the decoder's time goes into two matrix products per
//! ConvNeXt block. This module computes them in blocks of `R` weight rows
//! against `F` input frames: `R * F` running sums in registers, each fed by
//! one multiply-add per step. A block loads `R + F` values for `R * F`
//! multiply-adds, where a plain dot product loads two for one.
//!
//! The same code runs on AVX-512, AVX2, SSE2 and NEON registers and, with
//! one float per "register", on a scalar FPU such as the ESP32's, where
//! halving the loads per multiply-add matters just as much.
//!
//! Each of those sums is a single accumulator that walks its row front to
//! back, whichever block shape it happens to be part of. So a dot product
//! has one fixed order of operations and the result does not depend on the
//! chunk size.

// The blocks index small fixed-size arrays by row and frame; iterators
// would hide which is which.
#![allow(clippy::needless_range_loop)]

/// One register of `f32`: a SIMD vector, or a single float.
pub(crate) trait Vector: Copy {
    /// Elements per register.
    const LANES: usize;
    /// Set when only sixteen registers exist, too few for a 4x4 block.
    const NARROW: bool;
    /// Set for a single float per register. A lone frame then takes four
    /// rows at a time; eight sums and eight weights would not fit.
    const SCALAR: bool = false;

    /// # Safety
    /// The CPU must support the instruction set of the implementation.
    unsafe fn zero() -> Self;

    /// # Safety
    /// As [`Vector::zero`], and `p` must be readable for `LANES` elements.
    unsafe fn load(p: *const f32) -> Self;

    /// `self + a * b`, fused.
    ///
    /// # Safety
    /// As [`Vector::zero`].
    unsafe fn mul_add(self, a: Self, b: Self) -> Self;

    /// Sum of the lanes.
    ///
    /// # Safety
    /// As [`Vector::zero`].
    unsafe fn sum(self) -> f32;
}

/// Inner products of `R` weight rows with `F` input frames.
///
/// # Safety
/// `w + r * w_stride` and `x + f * x_stride` must be readable for `in_dim`
/// elements for all `r < R`, `f < F`, and the CPU must support `V`.
#[inline(always)]
unsafe fn block<V: Vector, const R: usize, const F: usize>(
    w: *const f32,
    w_stride: usize,
    x: *const f32,
    x_stride: usize,
    in_dim: usize,
) -> [[f32; F]; R] {
    // SAFETY: the caller guarantees the reads and the instruction set.
    unsafe {
        let mut acc = [[V::zero(); F]; R];
        let whole = in_dim - in_dim % V::LANES;
        let mut i = 0;
        while i < whole {
            let mut xv = [V::zero(); F];
            for f in 0..F {
                xv[f] = V::load(x.add(f * x_stride + i));
            }
            for r in 0..R {
                let wv = V::load(w.add(r * w_stride + i));
                for f in 0..F {
                    acc[r][f] = acc[r][f].mul_add(wv, xv[f]);
                }
            }
            i += V::LANES;
        }
        let mut out = [[0.0f32; F]; R];
        for r in 0..R {
            for f in 0..F {
                let mut sum = acc[r][f].sum();
                let mut j = whole;
                while j < in_dim {
                    sum += *w.add(r * w_stride + j) * *x.add(f * x_stride + j);
                    j += 1;
                }
                out[r][f] = sum;
            }
        }
        out
    }
}

/// Runs one block for rows `o..o + R` and frames `n..n + F` and stores
/// `bias + product`.
///
/// # Safety
/// As [`block`] for those rows and frames; `y` must be writable at
/// `(n + f) * out_dim + o + r`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn store<V: Vector, const R: usize, const F: usize>(
    w: *const f32,
    w_stride: usize,
    bias: &[f32],
    x: *const f32,
    x_stride: usize,
    in_dim: usize,
    y: *mut f32,
    o: usize,
    n: usize,
) {
    let out_dim = bias.len();
    // SAFETY: the caller guarantees the reads, the writes and the instruction set.
    unsafe {
        let sums = block::<V, R, F>(w.add(o * w_stride), w_stride, x.add(n * x_stride), x_stride, in_dim);
        for r in 0..R {
            for f in 0..F {
                *y.add((n + f) * out_dim + o + r) = *bias.get_unchecked(o + r) + sums[r][f];
            }
        }
    }
}

/// The dense layer; see [`crate::kernels::linear`] for the contract.
///
/// The weights are walked once: a group of rows is applied to every frame
/// before the next group is touched. With a single frame eight rows go
/// together, enough independent sums to keep the multiply-add units busy.
///
/// # Safety
/// The slices must satisfy the bounds `kernels::linear` checks, and the CPU
/// must support `V`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn linear<V: Vector>(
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
    let (w, x, y) = (w.as_ptr(), x.as_ptr(), y.as_mut_ptr());
    let mut o = 0;
    // SAFETY: every row index stays below `out_dim` and every frame index
    // below `frames`, which is what the caller's bounds cover.
    unsafe {
        if frames == 1 && V::SCALAR {
            while o + 4 <= out_dim {
                store::<V, 4, 1>(w, w_stride, bias, x, x_stride, in_dim, y, o, 0);
                o += 4;
            }
        } else if frames == 1 {
            while o + 8 <= out_dim {
                store::<V, 8, 1>(w, w_stride, bias, x, x_stride, in_dim, y, o, 0);
                o += 8;
            }
        } else {
            while o + 4 <= out_dim {
                let mut n = 0;
                while n + 4 <= frames {
                    if V::NARROW {
                        store::<V, 2, 4>(w, w_stride, bias, x, x_stride, in_dim, y, o, n);
                        store::<V, 2, 4>(w, w_stride, bias, x, x_stride, in_dim, y, o + 2, n);
                    } else {
                        store::<V, 4, 4>(w, w_stride, bias, x, x_stride, in_dim, y, o, n);
                    }
                    n += 4;
                }
                if n + 2 <= frames {
                    store::<V, 4, 2>(w, w_stride, bias, x, x_stride, in_dim, y, o, n);
                    n += 2;
                }
                if n < frames {
                    store::<V, 4, 1>(w, w_stride, bias, x, x_stride, in_dim, y, o, n);
                }
                o += 4;
            }
        }
        while o < out_dim {
            let mut n = 0;
            while n + 4 <= frames {
                store::<V, 1, 4>(w, w_stride, bias, x, x_stride, in_dim, y, o, n);
                n += 4;
            }
            while n < frames {
                store::<V, 1, 1>(w, w_stride, bias, x, x_stride, in_dim, y, o, n);
                n += 1;
            }
            o += 1;
        }
    }
}

/// One float per register, for targets without SIMD.
#[derive(Clone, Copy)]
pub(crate) struct Scalar(f32);

impl Vector for Scalar {
    const LANES: usize = 1;
    const NARROW: bool = true;
    const SCALAR: bool = true;

    #[inline(always)]
    unsafe fn zero() -> Self {
        Self(0.0)
    }

    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        // SAFETY: the caller guarantees one readable element.
        Self(unsafe { *p })
    }

    #[inline(always)]
    unsafe fn mul_add(self, a: Self, b: Self) -> Self {
        // One instruction on an Xtensa FPU, but only reachable through the
        // unstable float math in `core`. Elsewhere a fused multiply-add
        // could end up as a call into a software routine, so it stays out.
        #[cfg(all(feature = "nightly", target_arch = "xtensa"))]
        return Self(core::f32::math::mul_add(a.0, b.0, self.0));
        #[cfg(not(all(feature = "nightly", target_arch = "xtensa")))]
        Self(self.0 + a.0 * b.0)
    }

    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        self.0
    }
}

/// # Safety
/// As [`linear`].
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) unsafe fn linear_scalar(
    w: &[f32],
    w_stride: usize,
    bias: &[f32],
    x: &[f32],
    x_stride: usize,
    in_dim: usize,
    y: &mut [f32],
    frames: usize,
) {
    // SAFETY: forwarded from the caller.
    unsafe { linear::<Scalar>(w, w_stride, bias, x, x_stride, in_dim, y, frames) }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use super::Vector;
    use core::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub(crate) struct Avx512(__m512);

    impl Vector for Avx512 {
        const LANES: usize = 16;
        const NARROW: bool = false;

        #[inline(always)]
        unsafe fn zero() -> Self {
            // SAFETY: the caller guarantees AVX-512F.
            Self(unsafe { _mm512_setzero_ps() })
        }

        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            // SAFETY: the caller guarantees AVX-512F and 16 readable elements.
            Self(unsafe { _mm512_loadu_ps(p) })
        }

        #[inline(always)]
        unsafe fn mul_add(self, a: Self, b: Self) -> Self {
            // SAFETY: the caller guarantees AVX-512F.
            Self(unsafe { _mm512_fmadd_ps(a.0, b.0, self.0) })
        }

        #[inline(always)]
        unsafe fn sum(self) -> f32 {
            // SAFETY: the caller guarantees AVX-512F.
            unsafe { _mm512_reduce_add_ps(self.0) }
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) struct Avx2(__m256);

    impl Vector for Avx2 {
        const LANES: usize = 8;
        const NARROW: bool = true;

        #[inline(always)]
        unsafe fn zero() -> Self {
            // SAFETY: the caller guarantees AVX.
            Self(unsafe { _mm256_setzero_ps() })
        }

        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            // SAFETY: the caller guarantees AVX and 8 readable elements.
            Self(unsafe { _mm256_loadu_ps(p) })
        }

        #[inline(always)]
        unsafe fn mul_add(self, a: Self, b: Self) -> Self {
            // SAFETY: the caller guarantees FMA.
            Self(unsafe { _mm256_fmadd_ps(a.0, b.0, self.0) })
        }

        #[inline(always)]
        unsafe fn sum(self) -> f32 {
            // SAFETY: the caller guarantees AVX.
            unsafe {
                let half = _mm_add_ps(_mm256_castps256_ps128(self.0), _mm256_extractf128_ps::<1>(self.0));
                let pair = _mm_add_ps(half, _mm_movehl_ps(half, half));
                _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps::<1>(pair, pair)))
            }
        }
    }

    /// Four floats without fused multiply-add: the x86-64 baseline.
    #[derive(Clone, Copy)]
    pub(crate) struct Sse2(__m128);

    impl Vector for Sse2 {
        const LANES: usize = 4;
        const NARROW: bool = true;

        #[inline(always)]
        unsafe fn zero() -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            Self(unsafe { _mm_setzero_ps() })
        }

        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            // SAFETY: the caller guarantees 4 readable elements.
            Self(unsafe { _mm_loadu_ps(p) })
        }

        #[inline(always)]
        unsafe fn mul_add(self, a: Self, b: Self) -> Self {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            Self(unsafe { _mm_add_ps(self.0, _mm_mul_ps(a.0, b.0)) })
        }

        #[inline(always)]
        unsafe fn sum(self) -> f32 {
            // SAFETY: SSE2 is part of the x86-64 baseline.
            unsafe {
                let pair = _mm_add_ps(self.0, _mm_movehl_ps(self.0, self.0));
                _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps::<1>(pair, pair)))
            }
        }
    }

    /// # Safety
    /// As [`super::linear`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn linear_sse2(
        w: &[f32],
        w_stride: usize,
        bias: &[f32],
        x: &[f32],
        x_stride: usize,
        in_dim: usize,
        y: &mut [f32],
        frames: usize,
    ) {
        // SAFETY: forwarded from the caller.
        unsafe { super::linear::<Sse2>(w, w_stride, bias, x, x_stride, in_dim, y, frames) }
    }

    /// # Safety
    /// As [`super::linear`]; the CPU must support AVX-512F.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn linear_avx512(
        w: &[f32],
        w_stride: usize,
        bias: &[f32],
        x: &[f32],
        x_stride: usize,
        in_dim: usize,
        y: &mut [f32],
        frames: usize,
    ) {
        // SAFETY: forwarded from the caller.
        unsafe { super::linear::<Avx512>(w, w_stride, bias, x, x_stride, in_dim, y, frames) }
    }

    /// # Safety
    /// As [`super::linear`]; the CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn linear_avx2(
        w: &[f32],
        w_stride: usize,
        bias: &[f32],
        x: &[f32],
        x_stride: usize,
        in_dim: usize,
        y: &mut [f32],
        frames: usize,
    ) {
        // SAFETY: forwarded from the caller.
        unsafe { super::linear::<Avx2>(w, w_stride, bias, x, x_stride, in_dim, y, frames) }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod arm {
    use super::Vector;
    use core::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub(crate) struct Neon(float32x4_t);

    impl Vector for Neon {
        const LANES: usize = 4;
        const NARROW: bool = false;

        #[inline(always)]
        unsafe fn zero() -> Self {
            // SAFETY: NEON is part of the aarch64 baseline.
            Self(unsafe { vdupq_n_f32(0.0) })
        }

        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            // SAFETY: the caller guarantees 4 readable elements.
            Self(unsafe { vld1q_f32(p) })
        }

        #[inline(always)]
        unsafe fn mul_add(self, a: Self, b: Self) -> Self {
            // SAFETY: NEON is part of the aarch64 baseline.
            Self(unsafe { vfmaq_f32(self.0, a.0, b.0) })
        }

        #[inline(always)]
        unsafe fn sum(self) -> f32 {
            // SAFETY: NEON is part of the aarch64 baseline.
            unsafe { vaddvq_f32(self.0) }
        }
    }

    /// # Safety
    /// As [`super::linear`].
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn linear_neon(
        w: &[f32],
        w_stride: usize,
        bias: &[f32],
        x: &[f32],
        x_stride: usize,
        in_dim: usize,
        y: &mut [f32],
        frames: usize,
    ) {
        // SAFETY: forwarded from the caller.
        unsafe { super::linear::<Neon>(w, w_stride, bias, x, x_stride, in_dim, y, frames) }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use std::vec;
    use std::vec::Vec;

    type Kernel = unsafe fn(&[f32], usize, &[f32], &[f32], usize, usize, &mut [f32], usize);

    fn kernels() -> Vec<(&'static str, Kernel)> {
        #[allow(unused_mut)]
        let mut list: Vec<(&'static str, Kernel)> = vec![("scalar", super::linear_scalar)];
        #[cfg(target_arch = "x86_64")]
        {
            list.push(("sse2", super::x86::linear_sse2));
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                list.push(("avx2", super::x86::linear_avx2));
            }
            if std::is_x86_feature_detected!("avx512f") {
                list.push(("avx512", super::x86::linear_avx512));
            }
        }
        #[cfg(target_arch = "aarch64")]
        list.push(("neon", super::arm::linear_neon));
        list
    }

    fn noise(seed: &mut u32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 17;
                *seed ^= *seed << 5;
                *seed as f32 / u32::MAX as f32 * 2.0 - 1.0
            })
            .collect()
    }

    /// Every kernel, every block shape, odd sizes and strides: the result is
    /// the dense layer, and a frame gets the same bits whether it is computed
    /// alone or as part of a chunk.
    #[test]
    fn every_kernel_computes_the_dense_layer() {
        let mut seed = 0x9E37_79B9u32;
        for (name, kernel) in kernels() {
            for (out_dim, in_dim, frames) in
                [(1, 1, 1), (3, 5, 1), (13, 37, 1), (13, 37, 2), (13, 37, 3), (14, 37, 7), (64, 96, 8), (9, 130, 5), (8, 64, 4)]
            {
                let (w_stride, x_stride) = (in_dim + 3, in_dim + 2);
                let w = noise(&mut seed, (out_dim - 1) * w_stride + in_dim);
                let x = noise(&mut seed, (frames - 1) * x_stride + in_dim);
                let bias = noise(&mut seed, out_dim);
                let mut y = vec![0.0f32; frames * out_dim];
                // SAFETY: the slices have exactly the sizes the kernel reads
                // and writes, and the instruction set was detected.
                unsafe { kernel(&w, w_stride, &bias, &x, x_stride, in_dim, &mut y, frames) };

                for n in 0..frames {
                    let mut alone = vec![0.0f32; out_dim];
                    // SAFETY: as above, for the single frame `n`.
                    unsafe { kernel(&w, w_stride, &bias, &x[n * x_stride..], x_stride, in_dim, &mut alone, 1) };
                    assert_eq!(alone, &y[n * out_dim..(n + 1) * out_dim], "{name}: frame {n} of {frames} depends on the chunk");
                    for o in 0..out_dim {
                        let want: f64 =
                            bias[o] as f64 + (0..in_dim).map(|i| w[o * w_stride + i] as f64 * x[n * x_stride + i] as f64).sum::<f64>();
                        let got = y[n * out_dim + o] as f64;
                        assert!((got - want).abs() < 1e-4, "{name}: {out_dim}x{in_dim}, frame {n}, row {o}: {got} vs {want}");
                    }
                }
            }
        }
    }
}
