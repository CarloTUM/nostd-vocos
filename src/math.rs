//! Elementwise math: GELU for the ConvNeXt blocks and the conversion from
//! log-magnitude and phase to a complex spectrum for the ISTFT head.
//!
//! A frame of the 24 kHz model needs 12 288 GELUs and 513 each of `exp`,
//! `sin` and `cos`. `core` has none of these and calling `libm` once per
//! element costs more than the matrix products they sit between. The
//! functions here are branch-free polynomial approximations written so that
//! the compiler turns each loop into SIMD code; the tests at the bottom
//! bound their error against `libm` in double precision.

#[cfg(target_arch = "x86_64")]
use crate::cpu;

/// `1.5 * 2^23`. Adding and subtracting it rounds a float of magnitude
/// below `2^22` to the nearest integer without a branch or a libm call.
const ROUND: f32 = 12_582_912.0;

#[inline(always)]
fn abs(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

/// `e^x` for `x` in `[-87, 88]`, relative error below `2e-7`.
///
/// Cephes' single-precision scheme: `x = n ln 2 + r` with `|r| <= ln 2 / 2`,
/// a degree-5 polynomial for `e^r`, and `2^n` built from its bit pattern.
#[inline(always)]
fn exp_core(x: f32) -> f32 {
    const LOG2_E: f32 = core::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    let n = (x * LOG2_E + ROUND) - ROUND;
    let r = (x - n * LN2_HI) - n * LN2_LO;
    let mut p = 1.987_569_1e-4;
    p = p * r + 1.398_2e-3;
    p = p * r + 8.333_452e-3;
    p = p * r + 4.166_579_6e-2;
    p = p * r + 1.666_666_5e-1;
    p = p * r + 0.5;
    let e = p * (r * r) + r + 1.0;
    e * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// Largest argument [`recip_newton`] takes: `1 + P z` at `z = 9.25`, where
/// the exponential next to it has long since rounded to zero.
const RECIP_MAX: f32 = 4.030_218;

/// `1 / d` for `d` in `[1, RECIP_MAX]` without dividing: a quadratic guess,
/// good to 7.5 %, squared three times by Newton's `r (2 - d r)`.
///
/// The FPU of the ESP32 has no divide instruction, and the software routine
/// that stands in for it takes some 300 cycles. This takes thirteen
/// multiplications and additions.
#[inline(always)]
fn recip_newton(d: f32) -> f32 {
    let mut r = 1.490_147_4 + d * (-0.651_592_25 + d * 0.086_357_065);
    r = r * (2.0 - d * r);
    r = r * (2.0 - d * r);
    r * (2.0 - d * r)
}

/// Exact-form GELU, `x / 2 * (1 + erf(x / sqrt(2)))`, as `torch.nn.GELU()`
/// defines it, to within `2e-7 * max(|x|, 1)`, about two units in the last
/// place.
///
/// `erf` is Abramowitz and Stegun 7.1.26, `1 - P(t) e^(-z^2)` with
/// `t = 1 / (1 + p z)`, whose absolute error is at most `1.5e-7`. GELU
/// multiplies that by `x / 2`; the rest is rounding. `newton` selects the
/// reciprocal without a division.
#[inline(always)]
fn gelu_with(x: f32, newton: bool) -> f32 {
    const P: f32 = 0.327_591_1;
    const A: [f32; 5] = [0.254_829_6, -0.284_496_74, 1.421_413_8, -1.453_152_1, 1.061_405_4];
    let z = abs(x) * core::f32::consts::FRAC_1_SQRT_2;
    let d = 1.0 + P * z;
    let t = if newton { recip_newton(d.min(RECIP_MAX)) } else { 1.0 / d };
    let poly = t * (A[0] + t * (A[1] + t * (A[2] + t * (A[3] + t * A[4]))));
    // Half of `1 - erf(z)`. Below -87 the exponential is zero in f32 anyway.
    let q = 0.5 * poly * exp_core((-0.5 * x * x).max(-87.0));
    if x > 0.0 {
        x - x * q
    } else {
        x * q
    }
}

#[inline(always)]
fn gelu_one(x: f32) -> f32 {
    gelu_with(x, cfg!(target_arch = "xtensa"))
}

/// Largest phase the fast path reduces. Beyond it the three-part
/// subtraction of multiples of pi/2 stops being exact.
const PHASE_LIMIT: f32 = 8192.0;

/// `(sin x, cos x)` for `|x| <= PHASE_LIMIT`, absolute error below `2e-7`.
///
/// Cephes' scheme: subtract the nearest multiple of pi/2, given in three
/// parts so that the subtraction is exact, evaluate both polynomials on
/// `[-pi/4, pi/4]` and pick by quadrant.
#[inline(always)]
fn sin_cos_core(x: f32) -> (f32, f32) {
    const FRAC_2_PI: f32 = core::f32::consts::FRAC_2_PI;
    const PIO2_1: f32 = 1.570_312_5;
    const PIO2_2: f32 = 4.837_513e-4;
    const PIO2_3: f32 = 7.549_79e-8;
    let ax = abs(x);
    let j = (ax * FRAC_2_PI + ROUND) - ROUND;
    let r = ((ax - j * PIO2_1) - j * PIO2_2) - j * PIO2_3;
    let z = r * r;
    let s = r + r * z * (-1.666_665_5e-1 + z * (8.332_161e-3 + z * -1.951_529_6e-4));
    let c = 1.0 - 0.5 * z + z * z * (4.166_664_6e-2 + z * (-1.388_731_6e-3 + z * 2.443_315_7e-5));
    let q = j as i32;
    let (mut sin, mut cos) = if q & 1 != 0 { (c, s) } else { (s, c) };
    if (q & 2 != 0) != (x < 0.0) {
        sin = -sin;
    }
    if (q + 1) & 2 != 0 {
        cos = -cos;
    }
    (sin, cos)
}

#[inline(always)]
fn gelu_body(x: &mut [f32]) {
    for v in x {
        *v = gelu_one(*v);
    }
}

/// `re + i im = min(e^log_mag, 100) * e^(i phase)` per element. The clip
/// at 100 is upstream's safeguard against runaway magnitudes.
#[inline(always)]
fn polar_body(log_mag: &[f32], phase: &[f32], re: &mut [f32], im: &mut [f32]) {
    let n = log_mag.len();
    let (phase, re, im) = (&phase[..n], &mut re[..n], &mut im[..n]);
    if phase.iter().fold(0.0f32, |m, p| m.max(abs(*p))) > PHASE_LIMIT {
        for k in 0..n {
            let mag = libm::expf(log_mag[k]).min(100.0);
            re[k] = mag * libm::cosf(phase[k]);
            im[k] = mag * libm::sinf(phase[k]);
        }
        return;
    }
    for k in 0..n {
        // e^4.7 is already past the clip, e^-87 is the smallest the fast
        // exponential represents.
        let mag = exp_core(log_mag[k].clamp(-87.0, 4.7)).min(100.0);
        let (s, c) = sin_cos_core(phase[k]);
        re[k] = mag * c;
        im[k] = mag * s;
    }
}

/// GELU in place.
pub(crate) fn gelu(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if cpu::avx512() {
            // SAFETY: AVX-512F detected.
            return unsafe { x86::gelu_avx512(x) };
        }
        if cpu::avx2_fma() {
            // SAFETY: AVX2 and FMA detected.
            return unsafe { x86::gelu_avx2(x) };
        }
    }
    gelu_body(x)
}

/// Complex spectrum from the head's log-magnitudes and phases.
pub(crate) fn polar(log_mag: &[f32], phase: &[f32], re: &mut [f32], im: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if cpu::avx512() {
            // SAFETY: AVX-512F detected.
            return unsafe { x86::polar_avx512(log_mag, phase, re, im) };
        }
        if cpu::avx2_fma() {
            // SAFETY: AVX2 and FMA detected.
            return unsafe { x86::polar_avx2(log_mag, phase, re, im) };
        }
    }
    polar_body(log_mag, phase, re, im)
}

/// The same loops compiled for wider registers. On other architectures the
/// baseline already has what the compiler needs.
#[cfg(target_arch = "x86_64")]
mod x86 {
    /// # Safety
    /// The CPU must support AVX-512F.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn gelu_avx512(x: &mut [f32]) {
        super::gelu_body(x)
    }

    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn gelu_avx2(x: &mut [f32]) {
        super::gelu_body(x)
    }

    /// # Safety
    /// The CPU must support AVX-512F.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn polar_avx512(log_mag: &[f32], phase: &[f32], re: &mut [f32], im: &mut [f32]) {
        super::polar_body(log_mag, phase, re, im)
    }

    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn polar_avx2(log_mag: &[f32], phase: &[f32], re: &mut [f32], im: &mut [f32]) {
        super::polar_body(log_mag, phase, re, im)
    }
}

#[inline]
pub(crate) fn sqrt(x: f32) -> f32 {
    libm::sqrtf(x)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    /// `count` evenly spaced values over `[lo, hi]`.
    fn grid(lo: f64, hi: f64, count: usize) -> impl Iterator<Item = f64> {
        (0..count).map(move |i| lo + (hi - lo) * i as f64 / (count - 1) as f64)
    }

    #[test]
    fn exp_is_within_2e_7_relative() {
        let mut worst = 0.0f64;
        for x in grid(-87.0, 88.0, 2_000_001) {
            let x = x as f32;
            let want = libm::exp(x as f64);
            worst = worst.max(((exp_core(x) as f64 - want) / want).abs());
        }
        std::eprintln!("exp: worst relative error {worst:.3e}");
        assert!(worst < 2e-7, "{worst:e}");
    }

    #[test]
    fn gelu_is_within_2e_7_of_the_exact_form() {
        let mut worst = 0.0f64;
        for x in grid(-40.0, 40.0, 4_000_001) {
            let x = x as f32;
            let want = 0.5 * x as f64 * (1.0 + libm::erf(x as f64 * core::f64::consts::FRAC_1_SQRT_2));
            let err = (gelu_one(x) as f64 - want).abs() / (x.abs() as f64).max(1.0);
            worst = worst.max(err);
        }
        std::eprintln!("gelu: worst error relative to max(|x|, 1) {worst:.3e}");
        assert!(worst < 2e-7, "{worst:e}");
        assert_eq!(gelu_one(0.0), 0.0);
    }

    #[test]
    fn gelu_without_division_is_within_3e_7() {
        let mut worst = 0.0f64;
        for x in grid(-40.0, 40.0, 4_000_001) {
            let x = x as f32;
            let want = 0.5 * x as f64 * (1.0 + libm::erf(x as f64 * core::f64::consts::FRAC_1_SQRT_2));
            let err = (gelu_with(x, true) as f64 - want).abs() / (x.abs() as f64).max(1.0);
            worst = worst.max(err);
        }
        std::eprintln!("gelu, Newton reciprocal: worst error relative to max(|x|, 1) {worst:.3e}");
        assert!(worst < 3e-7, "{worst:e}");

        let mut worst = 0.0f64;
        for d in grid(1.0, RECIP_MAX as f64, 1_000_001) {
            let d = d as f32;
            worst = worst.max((recip_newton(d) as f64 * d as f64 - 1.0).abs());
        }
        std::eprintln!("reciprocal: worst relative error {worst:.3e}");
        assert!(worst < 2.5e-7, "{worst:e}");
    }

    #[test]
    fn sin_cos_are_within_2e_7() {
        let mut worst = 0.0f64;
        let wide = grid(-(PHASE_LIMIT as f64), PHASE_LIMIT as f64, 2_000_001);
        for x in grid(-200.0, 200.0, 2_000_001).chain(wide) {
            let x = x as f32;
            let (s, c) = sin_cos_core(x);
            worst = worst.max((s as f64 - libm::sin(x as f64)).abs());
            worst = worst.max((c as f64 - libm::cos(x as f64)).abs());
        }
        std::eprintln!("sin/cos: worst absolute error {worst:.3e}");
        assert!(worst < 2e-7, "{worst:e}");
    }

    #[test]
    fn slices_match_the_scalar_functions() {
        let x: Vec<f32> = grid(-25.0, 25.0, 1537).map(|v| v as f32).collect();
        let mut y = x.clone();
        gelu(&mut y);
        for (a, b) in x.iter().zip(&y) {
            assert_eq!(gelu_one(*a).to_bits(), b.to_bits());
        }

        let lm: Vec<f32> = grid(-20.0, 6.0, 513).map(|v| v as f32).collect();
        let ph: Vec<f32> = grid(-170.0, 170.0, 513).map(|v| v as f32).collect();
        let (mut re, mut im) = (std::vec![0.0f32; 513], std::vec![0.0f32; 513]);
        polar(&lm, &ph, &mut re, &mut im);
        for k in 0..513 {
            let mag = libm::exp(lm[k] as f64).min(100.0);
            let (s, c) = (libm::sin(ph[k] as f64), libm::cos(ph[k] as f64));
            assert!((re[k] as f64 - mag * c).abs() <= 3e-7 * mag.max(1.0), "re {k}");
            assert!((im[k] as f64 - mag * s).abs() <= 3e-7 * mag.max(1.0), "im {k}");
        }
    }

    #[test]
    fn huge_phases_fall_back_to_libm() {
        let lm = [0.0f32; 4];
        let ph = [1.0e6f32, -3.0e7, 0.5, 9000.0];
        let (mut re, mut im) = ([0.0f32; 4], [0.0f32; 4]);
        polar(&lm, &ph, &mut re, &mut im);
        for k in 0..4 {
            assert_eq!(re[k], libm::cosf(ph[k]));
            assert_eq!(im[k], libm::sinf(ph[k]));
        }
    }
}
