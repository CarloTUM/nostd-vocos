//! Which x86 SIMD extensions to use: asked of the CPU at run time with the
//! `std` feature, fixed by the compile-time target features without it.

/// AVX-512F is available.
#[inline]
pub(crate) fn avx512() -> bool {
    #[cfg(feature = "std")]
    return std::is_x86_feature_detected!("avx512f");
    #[cfg(not(feature = "std"))]
    return cfg!(target_feature = "avx512f");
}

/// AVX2 and FMA are available.
#[inline]
pub(crate) fn avx2_fma() -> bool {
    #[cfg(feature = "std")]
    return std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(feature = "std"))]
    return cfg!(all(target_feature = "avx2", target_feature = "fma"));
}
