//! Benchmark comparing interleaved AoS AVX2+FMA complex spectrum multiply vs
//! shuffle-free planar SoA AVX2+FMA `mul_spectrum_in_place_f32_planar`.
//!
//! Run pinned on CPU 0:
//!   taskset -c 0 cargo run --release --example bench_mul_spectrum_planar
use libblur::mul_spectrum_in_place_f32_planar;
use num_complex::Complex;
use std::hint::black_box;
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn aos_avx2_fma_mul_spectrum(
    value1: &mut [Complex<f32>],
    other: &[Complex<f32>],
    scale: f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let v_norm = _mm256_set1_ps(scale);
        for (dst, src) in value1
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(other.as_chunks::<16>().0.iter())
        {
            for off in [0usize, 4, 8, 12] {
                let a = _mm256_loadu_ps(dst.as_ptr().add(off).cast());
                let b = _mm256_loadu_ps(src.as_ptr().add(off).cast());
                let ar = _mm256_moveldup_ps(a);
                let ai = _mm256_movehdup_ps(a);
                let bswap = _mm256_permute_ps::<0b10110001>(b);
                let d = _mm256_mul_ps(_mm256_fmaddsub_ps(ar, b, _mm256_mul_ps(ai, bswap)), v_norm);
                _mm256_storeu_ps(dst.as_mut_ptr().add(off).cast(), d);
            }
        }
    }
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

fn main() {
    let n = 32768usize;
    let iters = 2000usize;
    let rounds = 15usize;
    let scale = 1.0f32 / (n as f32);

    let mut re1 = vec![0.0f32; n];
    let mut im1 = vec![0.0f32; n];
    let mut re2 = vec![0.0f32; n];
    let mut im2 = vec![0.0f32; n];
    let mut aos1 = vec![Complex::new(0.0f32, 0.0f32); n];
    let mut aos2 = vec![Complex::new(0.0f32, 0.0f32); n];
    for i in 0..n {
        let t = i as f32 * 0.001;
        re1[i] = t.sin();
        im1[i] = t.cos();
        re2[i] = (t * 0.5).cos();
        im2[i] = (t * 0.5).sin();
        aos1[i] = Complex::new(re1[i], im1[i]);
        aos2[i] = Complex::new(re2[i], im2[i]);
    }

    let mut aos_us = Vec::with_capacity(rounds);
    let mut soa_us = Vec::with_capacity(rounds);

    for r in 0..rounds {
        let aos_first = r % 2 == 0;
        let run_aos = |aos1: &mut [Complex<f32>]| -> f64 {
            let t0 = Instant::now();
            for _ in 0..iters {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    aos_avx2_fma_mul_spectrum(black_box(aos1), black_box(&aos2), black_box(scale));
                }
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters as f64
        };
        let run_soa = |re1: &mut [f32], im1: &mut [f32]| -> f64 {
            let t0 = Instant::now();
            for _ in 0..iters {
                mul_spectrum_in_place_f32_planar(
                    black_box(re1),
                    black_box(im1),
                    black_box(&re2),
                    black_box(&im2),
                    black_box(scale),
                );
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters as f64
        };

        if aos_first {
            aos_us.push(run_aos(&mut aos1));
            soa_us.push(run_soa(&mut re1, &mut im1));
        } else {
            soa_us.push(run_soa(&mut re1, &mut im1));
            aos_us.push(run_aos(&mut aos1));
        }
    }

    let med_aos = median(&mut aos_us);
    let med_soa = median(&mut soa_us);
    println!("mul_spectrum_in_place_f32 (N={n}, {rounds} interleaved rounds x {iters} iters):");
    println!(
        "  AoS AVX2+FMA (interleaved Complex<f32>) : {:6.2} us ({:.1} M cmul/s)",
        med_aos,
        n as f64 / med_aos
    );
    println!(
        "  SoA AVX2+FMA (planar f32, 0 shuffles)   : {:6.2} us ({:.1} M cmul/s)",
        med_soa,
        n as f64 / med_soa
    );
    println!(
        "  Speedup (SoA vs AoS)                    : {:6.2}x",
        med_aos / med_soa
    );
}
