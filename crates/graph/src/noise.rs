//! Noise for graphs. Unlike that of the generators (`cadmium_procedural::noise`) it can repeat:
//! with a period, the lattice starts over after so many cells, so that a pattern laid by the UVs
//! has no seam. Its randomness comes from whole numbers only (a hash instead of a table), so that
//! the CPU and the GPU agree on it without sharing anything.

use glam::{IVec3, UVec3, Vec3};

/// Three random numbers for a lattice point (pcg3d, Jarzynski and Olano 2020).
pub(crate) fn hash(at: IVec3, seed: u32) -> UVec3 {
    let mut v = UVec3::new(
        (at.x as u32).wrapping_add(seed.wrapping_mul(0x9e37_79b9)),
        (at.y as u32).wrapping_add(seed.wrapping_mul(0x85eb_ca6b)),
        (at.z as u32).wrapping_add(seed.wrapping_mul(0xc2b2_ae35)),
    );
    v = UVec3::new(
        v.x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223),
        v.y.wrapping_mul(1_664_525).wrapping_add(1_013_904_223),
        v.z.wrapping_mul(1_664_525).wrapping_add(1_013_904_223),
    );
    let mix = |mut v: UVec3| {
        v.x = v.x.wrapping_add(v.y.wrapping_mul(v.z));
        v.y = v.y.wrapping_add(v.z.wrapping_mul(v.x));
        v.z = v.z.wrapping_add(v.x.wrapping_mul(v.y));
        v
    };
    v = mix(v);
    v = UVec3::new(v.x ^ (v.x >> 16), v.y ^ (v.y >> 16), v.z ^ (v.z >> 16));
    mix(v)
}

/// The same as numbers in `[0, 1)`, which a float holds exactly.
pub(crate) fn random(at: IVec3, seed: u32) -> Vec3 {
    let h = hash(at, seed);
    Vec3::new((h.x >> 8) as f32, (h.y >> 8) as f32, (h.z >> 8) as f32) / 16_777_216.0
}

/// Cell `i` of a lattice that starts over after `period` cells (0: never).
pub(crate) fn wrap(i: i32, period: i32) -> i32 {
    if period <= 0 { i } else { i.rem_euclid(period) }
}

/// Gradient noise, about -1 to 1.
pub(crate) fn gradient_noise(p: Vec3, period: i32, seed: u32) -> f32 {
    let fl = p.floor();
    let f = p - fl;
    let cell = fl.as_ivec3();
    let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (u, v, w) = (fade(f.x), fade(f.y), fade(f.z));
    let mut sum = 0.0;
    for k in 0..8 {
        let o = IVec3::new(k & 1, (k >> 1) & 1, k >> 2);
        let c = cell + o;
        let at = IVec3::new(wrap(c.x, period), wrap(c.y, period), wrap(c.z, period));
        let h = hash(at, seed).x >> 28;
        let d = f - o.as_vec3();
        let a = if h < 8 { d.x } else { d.y };
        let b = if h < 4 {
            d.y
        } else if h == 12 || h == 14 {
            d.x
        } else {
            d.z
        };
        let g = (if h & 1 == 0 { a } else { -a }) + (if h & 2 == 0 { b } else { -b });
        let share = (if o.x == 0 { 1.0 - u } else { u })
            * (if o.y == 0 { 1.0 - v } else { v })
            * (if o.z == 0 { 1.0 - w } else { w });
        sum += g * share;
    }
    sum
}

/// `octaves` layers of noise, each twice as fine as the one before and `gain` times as strong:
/// 0 clouds, 1 grunge, 2 veins. In `[0, 1]`.
pub(crate) fn fractal(p: Vec3, period: i32, octaves: i32, gain: f32, style: u8, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm) = (0.0, 1.0, 0.0);
    let (mut q, mut period) = (p, period);
    for o in 0..octaves.clamp(1, 8) {
        // (Shifted, so that the octaves' lattices do not lie on each other; the shift does not
        // change after how many cells they start over.)
        let shift = Vec3::new(0.37, 0.61, 0.5) * (o + 1) as f32;
        let mut v = gradient_noise(q + shift, period, seed.wrapping_add(o as u32 * 101));
        if style == 1 {
            v = v.abs();
        } else if style == 2 {
            let r = 1.0 - v.abs();
            v = r * r;
        }
        sum += amp * v;
        norm += amp;
        amp *= gain;
        q *= 2.0;
        period *= 2;
    }
    let v = sum / norm;
    let v = match style {
        0 => v * 0.75 + 0.5,
        1 => v * 1.6,
        _ => v,
    };
    v.clamp(0.0, 1.0)
}
