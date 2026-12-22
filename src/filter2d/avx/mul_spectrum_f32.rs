/*
 * // Copyright (c) Radzivon Bartoshyk 5/2025. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#[cfg(feature = "fft")]
use num_complex::Complex;
use std::arch::x86_64::*;

#[cfg(feature = "fft")]
pub(crate) fn avx_fma_mul_spectrum_in_place_f32(
    value1: &mut [Complex<f32>],
    other: &[Complex<f32>],
    width: usize,
    height: usize,
    scale: f32,
) {
    unsafe {
        mul_spectrum_in_place_f32_impl(value1, other, width, height, scale);
    }
}

#[cfg(feature = "fft")]
#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn _mm_fcmul_ps(a: __m128, b: __m128) -> __m128 {
    let temp1 = _mm_shuffle_ps::<0xA0>(b, b);
    let temp2 = _mm_shuffle_ps::<0xF5>(b, b);
    let mul2 = _mm_mul_ps(a, temp2);
    let mul2 = _mm_shuffle_ps::<0xB1>(mul2, mul2);
    _mm_fmaddsub_ps(a, temp1, mul2)
}

#[cfg(feature = "fft")]
#[inline]
#[target_feature(enable = "avx", enable = "fma")]
unsafe fn _mm256_fcmul_ps(a: __m256, b: __m256) -> __m256 {
    // Extract real and imag parts from a
    let ar = _mm256_moveldup_ps(a); // duplicate even lanes (re parts)
    let ai = _mm256_movehdup_ps(a); // duplicate odd lanes (im parts)

    // Swap real/imag of b for cross terms
    let bswap = _mm256_permute_ps::<0b10110001>(b); // [im, re, im, re, ...]

    // re = ar*br - ai*bi
    // im = ar*bi + ai*br
    _mm256_fmaddsub_ps(ar, b, _mm256_mul_ps(ai, bswap))
}

#[cfg(feature = "fft")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn mul_spectrum_in_place_f32_impl(
    value1: &mut [Complex<f32>],
    other: &[Complex<f32>],
    width: usize,
    height: usize,
    scale: f32,
) {
    unsafe {
        let v_norm_factor = _mm256_set1_ps(scale);
        let complex_size = height * width;
        let value1 = &mut value1[..complex_size];
        let other = &other[..complex_size];

        for (dst, kernel) in value1
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(other.as_chunks::<16>().0.iter())
        {
            let vd0 = _mm256_loadu_ps(dst.as_ptr().cast());
            let vd1 = _mm256_loadu_ps(dst.get_unchecked(4..).as_ptr().cast());
            let vd2 = _mm256_loadu_ps(dst.get_unchecked(8..).as_ptr().cast());
            let vd3 = _mm256_loadu_ps(dst.get_unchecked(12..).as_ptr().cast());

            let vk0 = _mm256_loadu_ps(kernel.as_ptr().cast());
            let vk1 = _mm256_loadu_ps(kernel.get_unchecked(4..).as_ptr().cast());
            let vk2 = _mm256_loadu_ps(kernel.get_unchecked(8..).as_ptr().cast());
            let vk3 = _mm256_loadu_ps(kernel.get_unchecked(12..).as_ptr().cast());

            let mut d0 = _mm256_fcmul_ps(vd0, vk0);
            let mut d1 = _mm256_fcmul_ps(vd1, vk1);
            let mut d2 = _mm256_fcmul_ps(vd2, vk2);
            let mut d3 = _mm256_fcmul_ps(vd3, vk3);

            d0 = _mm256_mul_ps(d0, v_norm_factor);
            d1 = _mm256_mul_ps(d1, v_norm_factor);
            d2 = _mm256_mul_ps(d2, v_norm_factor);
            d3 = _mm256_mul_ps(d3, v_norm_factor);

            _mm256_storeu_ps(dst.as_mut_ptr().cast(), d0);
            _mm256_storeu_ps(dst.get_unchecked_mut(4..).as_mut_ptr().cast(), d1);
            _mm256_storeu_ps(dst.get_unchecked_mut(8..).as_mut_ptr().cast(), d2);
            _mm256_storeu_ps(dst.get_unchecked_mut(12..).as_mut_ptr().cast(), d3);
        }

        let dst_rem = value1.as_chunks_mut::<16>().1;
        let src_rem = other.as_chunks::<16>().1;

        for (dst, kernel) in dst_rem
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src_rem.as_chunks::<4>().0.iter())
        {
            let a0 = _mm256_loadu_ps(dst.as_ptr().cast());
            let b0 = _mm256_loadu_ps(kernel.as_ptr().cast());

            let d0 = _mm256_mul_ps(_mm256_fcmul_ps(a0, b0), v_norm_factor);

            _mm256_storeu_ps(dst.as_mut_ptr().cast(), d0);
        }

        let dst_rem = dst_rem.as_chunks_mut::<4>().1;
        let src_rem = src_rem.as_chunks::<4>().1;

        for (dst, kernel) in dst_rem.iter_mut().zip(src_rem.iter()) {
            let v0 = _mm_loadu_si64(dst as *const Complex<f32> as *const _);
            let v1 = _mm_loadu_si64(kernel as *const Complex<f32> as *const _);

            let lo = _mm_mul_ps(
                _mm_fcmul_ps(_mm_castsi128_ps(v0), _mm_castsi128_ps(v1)),
                _mm256_castps256_ps128(v_norm_factor),
            );

            _mm_storeu_si64(dst as *mut Complex<f32> as *mut _, _mm_castps_si128(lo));
        }
    }
}

pub(crate) fn avx_fma_mul_spectrum_in_place_f32_planar(
    re1: &mut [f32],
    im1: &mut [f32],
    re2: &[f32],
    im2: &[f32],
    scale: f32,
) {
    unsafe {
        mul_spectrum_in_place_f32_planar_impl(re1, im1, re2, im2, scale);
    }
}

#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn fcmul_planar_x8(
    ar: __m256,
    ai: __m256,
    br: __m256,
    bi: __m256,
    vscale: __m256,
) -> (__m256, __m256) {
    // Bit-exact match with _mm256_fmaddsub_ps(ar, b, ai*bswap) * vscale:
    //   re = fmsub(ar, br, ai * bi) * scale
    //   im = fmadd(ar, bi, ai * br) * scale
    // Zero shuffle/permute instructions across all 8 complex lanes.
    let re = _mm256_mul_ps(_mm256_fmsub_ps(ar, br, _mm256_mul_ps(ai, bi)), vscale);
    let im = _mm256_mul_ps(_mm256_fmadd_ps(ar, bi, _mm256_mul_ps(ai, br)), vscale);
    (re, im)
}

#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn mul_spectrum_in_place_f32_planar_impl(
    re1: &mut [f32],
    im1: &mut [f32],
    re2: &[f32],
    im2: &[f32],
    scale: f32,
) {
    unsafe {
        let n = re1.len().min(im1.len()).min(re2.len()).min(im2.len());
        let re1 = &mut re1[..n];
        let im1 = &mut im1[..n];
        let re2 = &re2[..n];
        let im2 = &im2[..n];

        let vscale = _mm256_set1_ps(scale);
        let mut i = 0usize;

        // 32-wide (4 x f32x8) unrolled shuffle-free AVX2+FMA loop
        while i + 32 <= n {
            let ar0 = _mm256_loadu_ps(re1.as_ptr().add(i));
            let ai0 = _mm256_loadu_ps(im1.as_ptr().add(i));
            let br0 = _mm256_loadu_ps(re2.as_ptr().add(i));
            let bi0 = _mm256_loadu_ps(im2.as_ptr().add(i));

            let ar1 = _mm256_loadu_ps(re1.as_ptr().add(i + 8));
            let ai1 = _mm256_loadu_ps(im1.as_ptr().add(i + 8));
            let br1 = _mm256_loadu_ps(re2.as_ptr().add(i + 8));
            let bi1 = _mm256_loadu_ps(im2.as_ptr().add(i + 8));

            let ar2 = _mm256_loadu_ps(re1.as_ptr().add(i + 16));
            let ai2 = _mm256_loadu_ps(im1.as_ptr().add(i + 16));
            let br2 = _mm256_loadu_ps(re2.as_ptr().add(i + 16));
            let bi2 = _mm256_loadu_ps(im2.as_ptr().add(i + 16));

            let ar3 = _mm256_loadu_ps(re1.as_ptr().add(i + 24));
            let ai3 = _mm256_loadu_ps(im1.as_ptr().add(i + 24));
            let br3 = _mm256_loadu_ps(re2.as_ptr().add(i + 24));
            let bi3 = _mm256_loadu_ps(im2.as_ptr().add(i + 24));

            let (rr0, ri0) = fcmul_planar_x8(ar0, ai0, br0, bi0, vscale);
            let (rr1, ri1) = fcmul_planar_x8(ar1, ai1, br1, bi1, vscale);
            let (rr2, ri2) = fcmul_planar_x8(ar2, ai2, br2, bi2, vscale);
            let (rr3, ri3) = fcmul_planar_x8(ar3, ai3, br3, bi3, vscale);

            _mm256_storeu_ps(re1.as_mut_ptr().add(i), rr0);
            _mm256_storeu_ps(im1.as_mut_ptr().add(i), ri0);
            _mm256_storeu_ps(re1.as_mut_ptr().add(i + 8), rr1);
            _mm256_storeu_ps(im1.as_mut_ptr().add(i + 8), ri1);
            _mm256_storeu_ps(re1.as_mut_ptr().add(i + 16), rr2);
            _mm256_storeu_ps(im1.as_mut_ptr().add(i + 16), ri2);
            _mm256_storeu_ps(re1.as_mut_ptr().add(i + 24), rr3);
            _mm256_storeu_ps(im1.as_mut_ptr().add(i + 24), ri3);

            i += 32;
        }

        while i + 8 <= n {
            let ar = _mm256_loadu_ps(re1.as_ptr().add(i));
            let ai = _mm256_loadu_ps(im1.as_ptr().add(i));
            let br = _mm256_loadu_ps(re2.as_ptr().add(i));
            let bi = _mm256_loadu_ps(im2.as_ptr().add(i));
            let (rr, ri) = fcmul_planar_x8(ar, ai, br, bi, vscale);
            _mm256_storeu_ps(re1.as_mut_ptr().add(i), rr);
            _mm256_storeu_ps(im1.as_mut_ptr().add(i), ri);
            i += 8;
        }

        let vscale4 = _mm256_castps256_ps128(vscale);
        while i + 4 <= n {
            let ar = _mm_loadu_ps(re1.as_ptr().add(i));
            let ai = _mm_loadu_ps(im1.as_ptr().add(i));
            let br = _mm_loadu_ps(re2.as_ptr().add(i));
            let bi = _mm_loadu_ps(im2.as_ptr().add(i));
            let rr = _mm_mul_ps(_mm_fmsub_ps(ar, br, _mm_mul_ps(ai, bi)), vscale4);
            let ri = _mm_mul_ps(_mm_fmadd_ps(ar, bi, _mm_mul_ps(ai, br)), vscale4);
            _mm_storeu_ps(re1.as_mut_ptr().add(i), rr);
            _mm_storeu_ps(im1.as_mut_ptr().add(i), ri);
            i += 4;
        }

        while i < n {
            let ar = *re1.get_unchecked(i);
            let ai = *im1.get_unchecked(i);
            let br = *re2.get_unchecked(i);
            let bi = *im2.get_unchecked(i);
            *re1.get_unchecked_mut(i) = ar.mul_add(br, -(ai * bi)) * scale;
            *im1.get_unchecked_mut(i) = ar.mul_add(bi, ai * br) * scale;
            i += 1;
        }
    }
}
