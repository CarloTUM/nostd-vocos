//! Inverse real FFT for the ISTFT head.
//!
//! The head predicts half a spectrum, `n / 2 + 1` bins of a real signal of
//! length `n`. Instead of mirroring it and running a complex FFT of size
//! `n`, the two halves are folded into one complex sequence of length
//! `n / 2` whose inverse transform holds the even samples in its real part
//! and the odd samples in its imaginary part. That is less than half the
//! butterflies.

/// Fills `cos[k] = cos(2 pi k / n)` and `sin[k] = sin(2 pi k / n)` for
/// `k < n / 2`, where `n = 2 * cos.len()`.
pub(crate) fn twiddles(cos: &mut [f32], sin: &mut [f32]) {
    let n = 2 * cos.len();
    for k in 0..cos.len() {
        let a = 2.0 * core::f64::consts::PI * k as f64 / n as f64;
        cos[k] = libm::cos(a) as f32;
        sin[k] = libm::sin(a) as f32;
    }
}

/// Unnormalised inverse DFT of a real signal of length `n = 2 m`.
///
/// On entry `re[k] + i im[k]` for `k = 0..=m` is the spectrum; the
/// imaginary parts of bins 0 and `m` are ignored, as `irfft` does. On
/// return sample `2 j` is `re[j]` and sample `2 j + 1` is `im[j]` for
/// `j < m`. `cos` and `sin` are the table [`twiddles`] fills for `n`.
pub(crate) fn inverse_real(re: &mut [f32], im: &mut [f32], cos: &[f32], sin: &[f32]) {
    let m = cos.len();
    debug_assert!(m.is_power_of_two() && m >= 2 && re.len() == m + 1 && im.len() == m + 1 && sin.len() == m);

    // With x the signal and z[j] = x[2j] + i x[2j+1], the spectrum of z is
    //   Z[k] = (X[k] + conj X[m-k]) + i w^k (X[k] - conj X[m-k]),  w = e^(2 pi i / n).
    // Bins k and m - k share everything but signs, so they go in pairs.
    let (a, c) = (re[0], re[m]);
    re[0] = a + c;
    im[0] = a - c;
    for k in 1..=m / 2 {
        let j = m - k;
        let (a, b, c, d) = (re[k], im[k], re[j], im[j]);
        let (sr, si) = (a + c, b - d);
        let (dr, di) = (a - c, b + d);
        let p = dr * cos[k] - di * sin[k];
        let q = dr * sin[k] + di * cos[k];
        re[k] = sr - q;
        im[k] = si + p;
        re[j] = sr + q;
        im[j] = p - si;
    }
    inverse(&mut re[..m], &mut im[..m], cos, sin, 2);
}

/// Unnormalised inverse complex DFT in place, radix 2. The twiddle for
/// angle `2 pi k / len(re)` is entry `k * stride` of the table.
fn inverse(re: &mut [f32], im: &mut [f32], cos: &[f32], sin: &[f32], stride: usize) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // First stage: the twiddle is 1, so no multiplications.
    for (r, i) in re.as_chunks_mut::<2>().0.iter_mut().zip(im.as_chunks_mut::<2>().0) {
        (r[0], r[1]) = (r[0] + r[1], r[0] - r[1]);
        (i[0], i[1]) = (i[0] + i[1], i[0] - i[1]);
    }

    let mut len = 4;
    while len <= n {
        let half = len / 2;
        let step = n / len * stride;
        for (r, i) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
            let (r0, r1) = r.split_at_mut(half);
            let (i0, i1) = i.split_at_mut(half);
            let tw = cos.iter().step_by(step).zip(sin.iter().step_by(step));
            for ((((ar, br), ai), bi), (c, s)) in r0.iter_mut().zip(r1).zip(i0).zip(i1).zip(tw) {
                let vr = *br * c - *bi * s;
                let vi = *br * s + *bi * c;
                (*ar, *br) = (*ar + vr, *ar - vr);
                (*ai, *bi) = (*ai + vi, *ai - vi);
            }
        }
        len <<= 1;
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;
    use std::vec::Vec;

    /// Straight from the definition, in double precision.
    fn reference(re: &[f32], im: &[f32], n: usize) -> Vec<f64> {
        let m = n / 2;
        (0..n)
            .map(|t| {
                let mut sum = re[0] as f64 + re[m] as f64 * if t % 2 == 0 { 1.0 } else { -1.0 };
                for k in 1..m {
                    let a = 2.0 * core::f64::consts::PI * (k * t % n) as f64 / n as f64;
                    sum += 2.0 * (re[k] as f64 * libm::cos(a) - im[k] as f64 * libm::sin(a));
                }
                sum
            })
            .collect()
    }

    #[test]
    fn inverse_real_matches_the_definition() {
        let mut seed = 0x2545_F491u32;
        let mut noise = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 * 2.0 - 1.0
        };
        for n in [4usize, 8, 16, 256, 1024] {
            let m = n / 2;
            let (mut cos, mut sin) = (vec![0.0; m], vec![0.0; m]);
            twiddles(&mut cos, &mut sin);
            let mut re: Vec<f32> = (0..=m).map(|_| noise()).collect();
            let mut im: Vec<f32> = (0..=m).map(|_| noise()).collect();
            let want = reference(&re, &im, n);
            inverse_real(&mut re, &mut im, &cos, &sin);
            let scale = want.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            for j in 0..m {
                assert!((re[j] as f64 - want[2 * j]).abs() < 2e-6 * scale, "n {n}, sample {}", 2 * j);
                assert!((im[j] as f64 - want[2 * j + 1]).abs() < 2e-6 * scale, "n {n}, sample {}", 2 * j + 1);
            }
        }
    }
}
