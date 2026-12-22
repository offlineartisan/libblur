/*
 * Planar (Structure-of-Arrays) in-place complex spectrum multiplication for f32.
 *
 * Eliminates the AoS moveldup/movehdup/permute shuffle bottleneck on x86_64 AVX2+FMA
 * while preserving exact 0 ULP IEEE-754 FMA parity with interleaved Complex<f32>
 * spectrum multiplication:
 *   re_out = fma(ar, br, -(ai * bi)) * scale
 *   im_out = fma(ar, bi,   ai * br ) * scale
 */

/// Multiplies two planar `f32` complex spectra in place (`(re1, im1) *= (re2, im2) * scale`).
///
/// Dispatches to a shuffle-free 32-wide AVX2+FMA implementation on x86_64 when supported,
/// with a portable IEEE-754 FMA fallback on all other targets.
pub fn mul_spectrum_in_place_f32_planar(
    re1: &mut [f32],
    im1: &mut [f32],
    re2: &[f32],
    im2: &[f32],
    scale: f32,
) {
    assert_eq!(re1.len(), im1.len(), "re1 and im1 must have equal length");
    assert_eq!(re1.len(), re2.len(), "re1 and re2 must have equal length");
    assert_eq!(re1.len(), im2.len(), "re1 and im2 must have equal length");

    #[cfg(all(target_arch = "x86_64", feature = "avx"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            use crate::filter2d::avx::avx_fma_mul_spectrum_in_place_f32_planar;
            return avx_fma_mul_spectrum_in_place_f32_planar(re1, im1, re2, im2, scale);
        }
    }

    for (((ar, ai), &br), &bi) in re1
        .iter_mut()
        .zip(im1.iter_mut())
        .zip(re2.iter())
        .zip(im2.iter())
    {
        let r = *ar;
        let i = *ai;
        *ar = r.mul_add(br, -(i * bi)) * scale;
        *ai = r.mul_add(bi, i * br) * scale;
    }
}
