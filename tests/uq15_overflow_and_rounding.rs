use libblur::{
    BlurImage, BlurImageMut, EdgeMode, FastBlurChannels, KernelShape, Scalar, ThreadingPolicy,
    filter_1d_approx,
};

#[test]
fn test_u16_uq15_unnormalized_kernel_saturates_without_wrap() {
    // Unnormalized 3-tap box kernel [1.0, 1.0, 1.0] -> UQ15 [32768, 32768, 32768], sum = 98304 > 65536.
    // Previously wrapped u32 accumulator modulo 2^32 so px=43691 became 1 instead of 65535.
    let width = 32usize;
    let height = 8usize;
    for &px in &[43691u16, 44000u16, 65535u16] {
        let src_data = vec![px; width * height];
        let src = BlurImage::borrow(
            &src_data,
            width as u32,
            height as u32,
            FastBlurChannels::Plane,
        );
        let mut dst = BlurImageMut::alloc(width as u32, height as u32, FastBlurChannels::Plane);

        // Horizontal-only unnormalized gain = 3.0
        filter_1d_approx::<u16, f32, u32, 1>(
            &src,
            &mut dst,
            &[1.0f32, 1.0f32, 1.0f32],
            &[1.0f32],
            EdgeMode::Clamp.as_2d(),
            Scalar::default(),
            ThreadingPolicy::Single,
        )
        .unwrap();
        for (idx, &v) in dst.data.borrow().iter().enumerate() {
            assert_eq!(
                v, 65535,
                "horizontal UQ15 wrap for px={px} at idx={idx}: got {v}"
            );
        }

        // Vertical-only unnormalized gain = 3.0
        let mut dst_v = BlurImageMut::alloc(width as u32, height as u32, FastBlurChannels::Plane);
        filter_1d_approx::<u16, f32, u32, 1>(
            &src,
            &mut dst_v,
            &[1.0f32],
            &[1.0f32, 1.0f32, 1.0f32],
            EdgeMode::Clamp.as_2d(),
            Scalar::default(),
            ThreadingPolicy::Single,
        )
        .unwrap();
        for (idx, &v) in dst_v.data.borrow().iter().enumerate() {
            assert_eq!(
                v, 65535,
                "vertical UQ15 wrap for px={px} at idx={idx}: got {v}"
            );
        }
    }
}

#[test]
fn test_u16_uq15_same_row_simd_vs_tail_rounding_uniform() {
    // Kernel [0.0, 0.5, 0.0] -> UQ15 [0, 16384, 0], px = 1 -> exact half-ULP sum = 16384.
    // Width = 23 covers AVX2 (0..16), SSE4.1 (16..20), and scalar tail (20..23) on the same row.
    // Previously dst[0..16] was 0 (rnd=16383) while dst[20..23] was 1 (rnd=16384).
    let width = 23usize;
    let height = 4usize;
    let src_data = vec![1u16; width * height];
    let src = BlurImage::borrow(
        &src_data,
        width as u32,
        height as u32,
        FastBlurChannels::Plane,
    );
    let mut dst = BlurImageMut::alloc(width as u32, height as u32, FastBlurChannels::Plane);

    filter_1d_approx::<u16, f32, u32, 1>(
        &src,
        &mut dst,
        &[0.0f32, 0.5f32, 0.0f32],
        &[1.0f32],
        EdgeMode::Clamp.as_2d(),
        Scalar::default(),
        ThreadingPolicy::Single,
    )
    .unwrap();

    for (idx, &v) in dst.data.borrow().iter().enumerate() {
        assert_eq!(
            v, 1,
            "same-row SIMD vs scalar rounding mismatch at idx={idx}: got {v}"
        );
    }
}

#[test]
fn test_u16_normalized_kernel_still_uses_fast_path_and_matches_identity() {
    let width = 37usize;
    let height = 9usize;
    let src_data: Vec<u16> = (0..width * height)
        .map(|i| ((i * 997) % 65535) as u16)
        .collect();
    let src = BlurImage::borrow(
        &src_data,
        width as u32,
        height as u32,
        FastBlurChannels::Plane,
    );
    let mut dst = BlurImageMut::alloc(width as u32, height as u32, FastBlurChannels::Plane);

    let shape = KernelShape::new(3, 3);
    assert_eq!(shape.width, 3);
    filter_1d_approx::<u16, f32, u32, 1>(
        &src,
        &mut dst,
        &[0.0f32, 1.0f32, 0.0f32],
        &[0.0f32, 1.0f32, 0.0f32],
        EdgeMode::Clamp.as_2d(),
        Scalar::default(),
        ThreadingPolicy::Single,
    )
    .unwrap();

    assert_eq!(dst.data.borrow(), src_data.as_slice());
}
