//! Which x86 SIMD extensions to use: asked of the CPU at run time with the
//! `std` feature, fixed by the compile-time target features without it.
//! Other architectures need no choice and the functions answer `false`.

#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

/// AVX-512F is available.
#[inline]
pub(crate) fn avx512() -> bool {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    return std::is_x86_feature_detected!("avx512f");
    #[cfg(not(all(target_arch = "x86_64", feature = "std")))]
    return cfg!(all(target_arch = "x86_64", target_feature = "avx512f"));
}

/// AVX2 and FMA are available.
#[inline]
pub(crate) fn avx2_fma() -> bool {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    return std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(all(target_arch = "x86_64", feature = "std")))]
    return cfg!(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"));
}
