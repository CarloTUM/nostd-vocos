//! Inverse FFT for the ISTFT head: radix-2, in place, on split real and
//! imaginary arrays, with a twiddle table the caller keeps.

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

/// Unnormalised inverse DFT, `x[m] = sum_k X[k] * exp(+2 pi i k m / n)`.
pub(crate) fn inverse(re: &mut [f32], im: &mut [f32], cos: &[f32], sin: &[f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n && cos.len() == n / 2);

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

    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let step = n / len;
        let mut start = 0;
        while start < n {
            for k in 0..half {
                let (c, s) = (cos[k * step], sin[k * step]);
                let (a, b) = (start + k, start + k + half);
                let vr = re[b] * c - im[b] * s;
                let vi = re[b] * s + im[b] * c;
                let (ur, ui) = (re[a], im[a]);
                re[a] = ur + vr;
                im[a] = ui + vi;
                re[b] = ur - vr;
                im[b] = ui - vi;
            }
            start += len;
        }
        len <<= 1;
    }
}
