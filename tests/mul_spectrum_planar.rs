use libblur::mul_spectrum_in_place_f32_planar;

#[test]
fn test_mul_spectrum_in_place_f32_planar_bit_exact() {
    let scale = 1.0f32 / 1024.0f32;
    for &n in &[0usize, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 127, 4096] {
        let mut re1 = vec![0.0f32; n];
        let mut im1 = vec![0.0f32; n];
        let mut re2 = vec![0.0f32; n];
        let mut im2 = vec![0.0f32; n];
        for i in 0..n {
            let t = i as f32 * 0.137;
            re1[i] = t.sin() * 12.5;
            im1[i] = (t * 1.7).cos() * -7.25;
            re2[i] = (t * 0.5 + 0.3).cos() * 3.125;
            im2[i] = (t * 2.3 - 0.8).sin() * 5.5;
        }
        let mut ref_re = re1.clone();
        let mut ref_im = im1.clone();
        for i in 0..n {
            let ar = ref_re[i];
            let ai = ref_im[i];
            let br = re2[i];
            let bi = im2[i];
            ref_re[i] = ar.mul_add(br, -(ai * bi)) * scale;
            ref_im[i] = ar.mul_add(bi, ai * br) * scale;
        }

        mul_spectrum_in_place_f32_planar(&mut re1, &mut im1, &re2, &im2, scale);

        for i in 0..n {
            assert_eq!(
                re1[i].to_bits(),
                ref_re[i].to_bits(),
                "re mismatch at n={n}, i={i}: got {} vs {}",
                re1[i],
                ref_re[i]
            );
            assert_eq!(
                im1[i].to_bits(),
                ref_im[i].to_bits(),
                "im mismatch at n={n}, i={i}: got {} vs {}",
                im1[i],
                ref_im[i]
            );
        }
    }
}
