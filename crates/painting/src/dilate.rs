//! Gutter dilation ("padding") for export: grows island content outward so texture filtering
//! and mip-mapping in downstream applications do not pull in background colour.

use glam::Vec4;

/// Fills invalid texels by averaging valid 8-neighbours, `passes` times. Texels still invalid
/// afterwards are left unchanged. `valid` is updated to reflect the newly filled texels.
pub fn dilate(pixels: &mut [Vec4], valid: &mut [bool], width: u32, height: u32, passes: u32) {
    let (w, h) = (width as i64, height as i64);
    let mut frontier: Vec<(usize, Vec4)> = Vec::new();
    for _ in 0..passes {
        frontier.clear();
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                if valid[i] {
                    continue;
                }
                let (mut sum, mut n) = (Vec4::ZERO, 0u32);
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let (nx, ny) = (x + dx, y + dy);
                        if (dx, dy) != (0, 0) && (0..w).contains(&nx) && (0..h).contains(&ny) {
                            let j = (ny * w + nx) as usize;
                            if valid[j] {
                                sum += pixels[j];
                                n += 1;
                            }
                        }
                    }
                }
                if n > 0 {
                    frontier.push((i, sum / n as f32));
                }
            }
        }
        if frontier.is_empty() {
            break;
        }
        for &(i, v) in &frontier {
            pixels[i] = v;
            valid[i] = true;
        }
    }
}

/// [`dilate`] for interleaved 16-bit unorm components (`comps` per texel, as an export writes
/// them): an invalid texel takes the mean of its valid 8-neighbours, rounded to 16 bits.
pub fn dilate_u16(
    data: &mut [u16],
    comps: usize,
    valid: &mut [bool],
    width: u32,
    height: u32,
    passes: u32,
) {
    let (w, h) = (width as i64, height as i64);
    let mut frontier: Vec<(usize, [u16; 4])> = Vec::new();
    for _ in 0..passes {
        frontier.clear();
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                if valid[i] {
                    continue;
                }
                let (mut sum, mut n) = ([0u32; 4], 0u32);
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let (nx, ny) = (x + dx, y + dy);
                        if (dx, dy) != (0, 0) && (0..w).contains(&nx) && (0..h).contains(&ny) {
                            let j = (ny * w + nx) as usize;
                            if valid[j] {
                                for (k, s) in sum.iter_mut().enumerate().take(comps) {
                                    *s += u32::from(data[j * comps + k]);
                                }
                                n += 1;
                            }
                        }
                    }
                }
                if n > 0 {
                    // Rounded to nearest, as quantizing the mean of the values would.
                    frontier.push((i, sum.map(|s| ((s + n / 2) / n) as u16)));
                }
            }
        }
        if frontier.is_empty() {
            break;
        }
        for &(i, v) in &frontier {
            data[i * comps..(i + 1) * comps].copy_from_slice(&v[..comps]);
            valid[i] = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u16_dilation_matches_the_float_one() {
        let (w, h) = (7u32, 6u32);
        let n = (w * h) as usize;
        let mut valid: Vec<bool> = (0..n).map(|i| i % 5 == 0 || i % 7 == 3).collect();
        let values: Vec<[u16; 3]> = (0..n)
            .map(|i| {
                [
                    (i * 977 % 65536) as u16,
                    (i * 131) as u16,
                    65535 - (i * 31) as u16,
                ]
            })
            .collect();
        let mut ints: Vec<u16> = values.iter().flatten().copied().collect();
        let mut floats: Vec<Vec4> = values
            .iter()
            .map(|v| Vec4::new(v[0] as f32, v[1] as f32, v[2] as f32, 0.0) / 65535.0)
            .collect();
        let mut valid_f = valid.clone();
        // One pass: each filled texel is the exact mean of original values, rounded.
        dilate_u16(&mut ints, 3, &mut valid, w, h, 1);
        dilate(&mut floats, &mut valid_f, w, h, 1);
        assert_eq!(valid, valid_f);
        for (i, f) in floats.iter().enumerate() {
            for k in 0..3 {
                let want = (f[k] * 65535.0 + 0.5) as u16;
                assert!(ints[i * 3 + k].abs_diff(want) <= 1, "{i} {k}");
            }
        }
        // More passes fill everything.
        dilate_u16(&mut ints, 3, &mut valid, w, h, 10);
        assert!(valid.iter().all(|&v| v));
    }

    #[test]
    fn grows_one_texel_per_pass() {
        let (w, h) = (5u32, 5u32);
        let mut px = vec![Vec4::ZERO; 25];
        let mut valid = vec![false; 25];
        px[12] = Vec4::ONE;
        valid[12] = true;
        dilate(&mut px, &mut valid, w, h, 1);
        assert_eq!(valid.iter().filter(|&&v| v).count(), 9);
        assert_eq!(px[6], Vec4::ONE);
        assert!(!valid[0]);
        dilate(&mut px, &mut valid, w, h, 5);
        assert!(valid.iter().all(|&v| v));
    }
}
