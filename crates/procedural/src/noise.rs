//! Seeded 3D gradient noise (Perlin's improved noise) and fractal sums.
//!
//! Noise is evaluated at *world-space* surface positions, so procedural detail is continuous
//! across UV seams and independent of the UV layout and texture resolution.

use glam::Vec3;

/// A permutation table derived from a seed. Identical seeds give identical noise on every
/// platform (no floating-point randomness involved).
#[derive(Debug, Clone)]
pub struct Perlin {
    perm: [u8; 512],
}

impl Perlin {
    pub fn new(seed: u32) -> Self {
        let mut p: [u8; 256] = std::array::from_fn(|i| i as u8);
        // Fisher-Yates with a small deterministic generator (SplitMix64).
        let mut state = seed as u64 ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for i in (1..256).rev() {
            let j = (next() % (i as u64 + 1)) as usize;
            p.swap(i, j);
        }
        let mut perm = [0u8; 512];
        for i in 0..512 {
            perm[i] = p[i & 255];
        }
        Perlin { perm }
    }

    /// The doubled permutation table (for GPU evaluation of identical noise).
    pub fn table(&self) -> &[u8; 512] {
        &self.perm
    }

    /// Gradient noise in roughly `[-1, 1]`.
    pub fn noise(&self, p: Vec3) -> f32 {
        let fl = p.floor();
        let (xi, yi, zi) = (fl.x as i32 & 255, fl.y as i32 & 255, fl.z as i32 & 255);
        let f = p - fl;
        let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        let (u, v, w) = (fade(f.x), fade(f.y), fade(f.z));
        let perm = &self.perm;
        let h = |x: i32, y: i32, z: i32| {
            perm[(perm[(perm[x as usize] as i32 + y) as usize] as i32 + z) as usize]
        };
        let grad = |hash: u8, x: f32, y: f32, z: f32| {
            let h = hash & 15;
            let a = if h < 8 { x } else { y };
            let b = if h < 4 {
                y
            } else if h == 12 || h == 14 {
                x
            } else {
                z
            };
            (if h & 1 == 0 { a } else { -a }) + (if h & 2 == 0 { b } else { -b })
        };
        let lerp = |t: f32, a: f32, b: f32| a + t * (b - a);
        let (x, y, z) = (f.x, f.y, f.z);
        lerp(
            w,
            lerp(
                v,
                lerp(
                    u,
                    grad(h(xi, yi, zi), x, y, z),
                    grad(h(xi + 1, yi, zi), x - 1.0, y, z),
                ),
                lerp(
                    u,
                    grad(h(xi, yi + 1, zi), x, y - 1.0, z),
                    grad(h(xi + 1, yi + 1, zi), x - 1.0, y - 1.0, z),
                ),
            ),
            lerp(
                v,
                lerp(
                    u,
                    grad(h(xi, yi, zi + 1), x, y, z - 1.0),
                    grad(h(xi + 1, yi, zi + 1), x - 1.0, y, z - 1.0),
                ),
                lerp(
                    u,
                    grad(h(xi, yi + 1, zi + 1), x, y - 1.0, z - 1.0),
                    grad(h(xi + 1, yi + 1, zi + 1), x - 1.0, y - 1.0, z - 1.0),
                ),
            ),
        )
    }

    /// Fractal Brownian motion in `[0, 1]`: `octaves` layers, each at double frequency and
    /// `gain` times the amplitude of the previous one.
    pub fn fbm(&self, p: Vec3, octaves: u32, gain: f32) -> f32 {
        let (mut sum, mut amp, mut norm, mut freq) = (0.0, 1.0, 0.0, 1.0);
        for o in 0..octaves.clamp(1, 8) {
            // Offset octaves so their lattices do not align.
            sum += amp * self.noise(p * freq + Vec3::splat(o as f32 * 17.13));
            norm += amp;
            amp *= gain;
            freq *= 2.0;
        }
        (sum / norm * 0.75 + 0.5).clamp(0.0, 1.0)
    }

    /// Fractal sum of `|noise|` in `[0, 1]`: billowy, turbulent clouds.
    pub fn turbulence(&self, p: Vec3, octaves: u32, gain: f32) -> f32 {
        let (mut sum, mut amp, mut norm, mut freq) = (0.0, 1.0, 0.0, 1.0);
        for o in 0..octaves.clamp(1, 8) {
            sum += amp * self.noise(p * freq + Vec3::splat(o as f32 * 17.13)).abs();
            norm += amp;
            amp *= gain;
            freq *= 2.0;
        }
        (sum / norm * 1.6).clamp(0.0, 1.0)
    }

    /// Fractal sum of `(1 - |noise|)^2` in `[0, 1]`: sharp ridges and veins.
    pub fn ridged(&self, p: Vec3, octaves: u32, gain: f32) -> f32 {
        let (mut sum, mut amp, mut norm, mut freq) = (0.0, 1.0, 0.0, 1.0);
        for o in 0..octaves.clamp(1, 8) {
            let r = 1.0 - self.noise(p * freq + Vec3::splat(o as f32 * 17.13)).abs();
            sum += amp * r * r;
            norm += amp;
            amp *= gain;
            freq *= 2.0;
        }
        (sum / norm).clamp(0.0, 1.0)
    }

    /// The hash of lattice cell `(x, y, z)` (`0..=255`), and three more bytes derived from it.
    pub fn cell_hash(&self, x: i32, y: i32, z: i32) -> [u8; 4] {
        let perm = &self.perm;
        let (x, y, z) = (x & 255, y & 255, z & 255);
        let a = perm[(perm[(perm[x as usize] as i32 + y) as usize] as i32 + z) as usize] as usize;
        [a as u8, perm[a + 1], perm[a + 2], perm[a + 3]]
    }

    /// Cellular (Worley) noise: distances to the nearest and second-nearest feature points (one
    /// per unit cell, displaced from the cell centre by up to `jitter`), and a random value in
    /// `[0, 1]` of the nearest point's cell.
    pub fn cellular(&self, p: Vec3, jitter: f32) -> (f32, f32, f32) {
        let fl = p.floor();
        let (cx, cy, cz) = (fl.x as i32, fl.y as i32, fl.z as i32);
        let j = jitter.clamp(0.0, 1.0);
        let (mut d1, mut d2, mut value) = (f32::INFINITY, f32::INFINITY, 0.0);
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (x, y, z) = (cx + dx, cy + dy, cz + dz);
                    let h = self.cell_hash(x, y, z);
                    let offset = Vec3::new(
                        h[0] as f32 / 255.0 - 0.5,
                        h[1] as f32 / 255.0 - 0.5,
                        h[2] as f32 / 255.0 - 0.5,
                    ) * j;
                    let point = Vec3::new(x as f32, y as f32, z as f32) + Vec3::splat(0.5) + offset;
                    let d = (point - p).length();
                    if d < d1 {
                        d2 = d1;
                        d1 = d;
                        value = h[3] as f32 / 255.0;
                    } else if d < d2 {
                        d2 = d;
                    }
                }
            }
        }
        (d1, d2, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn deterministic_per_seed_and_seeds_differ() {
        let p = Vec3::new(1.3, -2.7, 0.4);
        assert_eq!(Perlin::new(7).fbm(p, 4, 0.5), Perlin::new(7).fbm(p, 4, 0.5));
        assert_ne!(Perlin::new(7).fbm(p, 4, 0.5), Perlin::new(8).fbm(p, 4, 0.5));
    }

    #[test]
    fn cellular_distances_are_ordered_and_seeded() {
        let n = Perlin::new(9);
        let mut seen = std::collections::HashSet::new();
        for i in 0..200 {
            let p = Vec3::new(
                i as f32 * 0.137,
                (i as f32 * 0.31).sin() * 3.0,
                i as f32 * -0.07,
            );
            let (d1, d2, v) = n.cellular(p, 1.0);
            assert!(d1 <= d2 && d1 < 1.5, "{d1} {d2}");
            assert!((0.0..=1.0).contains(&v));
            seen.insert((v * 255.0) as u32);
        }
        assert!(seen.len() > 20, "cells get different values");
        // Without jitter every feature point is a cell centre.
        let (d1, _, _) = n.cellular(Vec3::new(3.5, 7.5, -1.5), 0.0);
        assert!(d1 < 1e-6);
        let t = n.turbulence(Vec3::new(0.3, 0.2, 0.1), 4, 0.5);
        let r = n.ridged(Vec3::new(0.3, 0.2, 0.1), 4, 0.5);
        assert!((0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&r));
    }

    #[test]
    fn zero_at_lattice_points() {
        let n = Perlin::new(3);
        assert_eq!(n.noise(Vec3::new(2.0, 5.0, -1.0)), 0.0);
    }

    proptest! {
        #[test]
        fn fbm_in_unit_range(x in -100.0f32..100.0, y in -100.0f32..100.0, z in -100.0f32..100.0, oct in 1u32..8) {
            let v = Perlin::new(11).fbm(Vec3::new(x, y, z), oct, 0.5);
            prop_assert!((0.0..=1.0).contains(&v));
        }

        #[test]
        fn noise_is_continuous(x in -10.0f32..10.0, y in -10.0f32..10.0, z in -10.0f32..10.0) {
            let n = Perlin::new(5);
            let p = Vec3::new(x, y, z);
            prop_assert!((n.noise(p) - n.noise(p + Vec3::splat(1e-3))).abs() < 0.02);
        }
    }
}
