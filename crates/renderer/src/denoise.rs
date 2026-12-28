//! Taking the noise out of traced pictures: light is averaged over neighbouring pixels that show the
//! same surface, the more the less is known of it yet.
//!
//! The filter is the one of Dammertz and others ("Edge-Avoiding A-Trous Wavelet Transform for fast
//! Global Illumination Filtering", 2010) with the weights Schied and others gave it ("Spatiotemporal
//! Variance-Guided Filtering", 2017): what a surface is painted with is divided out before and
//! multiplied back after, and how far two pixels may differ follows from how far their samples did.
//! A picture with many samples is hardly touched.

use crate::TracedPixel;
use glam::{Vec3, Vec4};

/// Rows a thread takes at once.
const ROWS: usize = 8;
/// How many times the filter is run, looking 1, 2, 4, 8 and 16 pixels far.
const PASSES: u32 = 5;
/// Pixels differ by no more than this many of the errors to be expected.
const DIFFER: f32 = 5.0;
/// How much brighter than all around it a pixel may be before it is held back, where little is known
/// of it.
const STICKS_OUT: f32 = 1.5;
/// How much it counts that two pixels are painted differently.
const PAINTED: f32 = 2.0;

/// What a pixel shows, as far as it tells where one surface ends.
#[derive(Clone, Copy, Default)]
struct Guide {
    /// The middle of the normals its samples met (shorter than 1 where they met several things).
    normal: Vec3,
    /// How far off it is; below 0: there is nothing.
    distance: f32,
    albedo: Vec3,
}

/// Light without what the surface is painted with, and the variance of its brightness.
#[derive(Clone, Copy, Default)]
struct Light {
    is: Vec4,
    variance: f32,
}

/// How bright: what a pixel is compared by. (How far it is covered counts, for shadows on nothing.)
fn bright(v: Vec4) -> f32 {
    v.dot(Vec4::new(0.2126, 0.7152, 0.0722, 1.0))
}

/// The brightness of a sample as [`TracedPixel::squares`] sums it.
pub(crate) fn measured(light: Vec4) -> f32 {
    bright(light)
}

/// A normal in 30 bits, and back: for the running middle of a pixel's.
pub(crate) fn pack_normal(n: Vec3) -> u32 {
    let q = |v: f32| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 1023.0).round() as u32;
    q(n.x) | q(n.y) << 10 | q(n.z) << 20
}

pub(crate) fn unpack_normal(p: u32) -> Vec3 {
    // (Halfway is 511.5: nothing is a little off it.)
    let v = |k: u32| (p >> (10 * k) & 1023) as f32 / 1023.0 * 2.0 - 1.0;
    Vec3::new(v(0), v(1), v(2))
}

/// Runs `f` for every pixel of `out`, on all threads.
fn each<T: Send>(out: &mut [T], width: usize, f: impl Fn(usize, usize) -> T + Sync) {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().saturating_sub(1));
    let bands = std::sync::Mutex::new(out.chunks_mut(width * ROWS).enumerate());
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                loop {
                    let next = bands.lock().unwrap_or_else(|e| e.into_inner()).next();
                    let Some((band, rows)) = next else { return };
                    for (i, o) in rows.iter_mut().enumerate() {
                        *o = f(i % width, band * ROWS + i / width);
                    }
                }
            });
        }
    });
}

/// `pixels` (`width` of them to a row) with less noise. What else they say stays.
pub fn denoised(pixels: &[TracedPixel], width: usize) -> Vec<TracedPixel> {
    let height = pixels.len() / width.max(1);
    if width == 0 || height == 0 {
        return pixels.to_vec();
    }
    let mut guides = vec![Guide::default(); width * height];
    each(&mut guides, width, |x, y| {
        let p = &pixels[y * width + x];
        let [r, g, b, n] = p.albedo;
        let albedo = if n > 0.0 {
            Vec3::new(r, g, b) / n
        } else {
            Vec3::ONE
        };
        Guide {
            normal: unpack_normal(p.normal),
            distance: p.distance,
            // (Every surface shines a little, whatever its colour.)
            albedo: albedo + 0.04,
        }
    });
    let by = |g: &Guide| g.albedo.extend(1.0);
    let mut light = vec![Light::default(); width * height];
    each(&mut light, width, |x, y| {
        let i = y * width + x;
        let p = &pixels[i];
        let n = p.count.max(1.0);
        let is = Vec4::from(p.light) / n;
        let mean = bright(is);
        // The variance of the middle of n samples. (Of a single one nothing is known: it may be as
        // far off as it is bright.)
        let variance = if n >= 2.0 {
            (p.squares / n - mean * mean).max(0.0) / (n - 1.0)
        } else {
            mean * mean
        };
        let is = is / by(&guides[i]);
        let scale = bright(is) / mean.max(1e-6);
        Light {
            is,
            variance: variance * scale * scale,
        }
    });
    let near = |x: usize, y: usize, dx: i32, dy: i32| {
        let (x, y) = (x as i32 + dx, y as i32 + dy);
        let inside = x >= 0 && y >= 0 && (x as usize) < width && (y as usize) < height;
        inside.then(|| y as usize * width + x as usize)
    };
    // Single pixels far brighter than all around them, of which little is known, are held back.
    let mut held = light.clone();
    each(&mut held, width, |x, y| {
        let i = y * width + x;
        let l = light[i];
        let own = bright(l.is);
        if l.variance.sqrt() < 0.25 * own {
            return l;
        }
        let mut most = 0.0f32;
        for (dx, dy) in (-1..=1).flat_map(|y| (-1..=1).map(move |x| (x, y))) {
            if (dx, dy) != (0, 0)
                && let Some(j) = near(x, y, dx, dy)
            {
                most = most.max(STICKS_OUT * bright(light[j].is));
            }
        }
        if own <= most {
            return l;
        }
        let down = most / own.max(1e-9);
        Light {
            is: l.is.truncate().extend(l.is.w / down.max(1e-9)) * down,
            variance: l.variance * down * down,
        }
    });
    let light = held;
    // How fast distances change across a pixel: a surface seen from its side is one still.
    let slope = |x: usize, y: usize| {
        let d = guides[y * width + x].distance;
        let one = |a: Option<usize>, b: Option<usize>| {
            let step = |i: Option<usize>| {
                let other = guides[i?].distance;
                (other > 0.0).then(|| (other - d).abs())
            };
            let (a, b) = (step(a), step(b));
            a.into_iter().chain(b).fold(f32::INFINITY, f32::min)
        };
        let across = one(near(x, y, -1, 0), near(x, y, 1, 0));
        let down = one(near(x, y, 0, -1), near(x, y, 0, 1));
        let sound = |v: f32| if v.is_finite() { v } else { 0.0 };
        [sound(across), sound(down)]
    };
    let mut slopes = vec![[0.0f32; 2]; width * height];
    each(&mut slopes, width, slope);
    // How far apart two pixels are in what they show, whatever light falls on it.
    let apart = |i: usize, j: usize, dx: i32, dy: i32| -> f32 {
        let (g, other) = (&guides[i], &guides[j]);
        // (An outline that just touches a pixel beside it is there alone.)
        let touched = |g: &Guide| g.distance < 0.0 && g.normal.length() > 0.01;
        if (g.distance < 0.0) != (other.distance < 0.0) || touched(g) || touched(other) {
            return f32::INFINITY;
        }
        let mut far = 0.0;
        if g.distance > 0.0 {
            let [sx, sy] = slopes[i];
            let moved = dx.unsigned_abs() as f32 * sx + dy.unsigned_abs() as f32 * sy;
            far += (g.distance - other.distance).abs() / (moved + 2e-3 * g.distance);
        }
        far += g.normal.distance_squared(other.normal) * 40.0;
        // (Where an outline crosses a pixel, how much of it is on either side.)
        far += (g.normal.length() - other.normal.length()).powi(2) * 400.0;
        let painted = (g.albedo - other.albedo) / (g.albedo + other.albedo);
        far + painted.length_squared() * PAINTED
    };
    // Samples are spread more evenly than by chance, so they tell of more noise than there is: it is
    // no more than what pixels beside each other differ by.
    let mut seen = light.clone();
    each(&mut seen, width, |x, y| {
        let i = y * width + x;
        let (mut sum, mut squares, mut all) = (0.0, 0.0, 0.0);
        for (dx, dy) in (-2..=2).flat_map(|y| (-2..=2).map(move |x| (x, y))) {
            if let Some(j) = near(x, y, dx, dy) {
                let w = (-apart(i, j, dx, dy)).exp();
                let v = bright(light[j].is);
                sum += w * v;
                squares += w * v * v;
                all += w;
            }
        }
        let mean = sum / all;
        let differ = (squares / all - mean * mean).max(0.0);
        // (Of a few alone nothing can be said.)
        let differ = if all > 3.0 { differ } else { f32::INFINITY };
        Light {
            variance: light[i].variance.min(differ),
            ..light[i]
        }
    });
    let mut light = seen;
    const KERNEL: [f32; 3] = [3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];
    let mut next = light.clone();
    for pass in 0..PASSES {
        let step = 1i32 << pass;
        each(&mut next, width, |x, y| {
            let i = y * width + x;
            let own = light[i];
            // (The variance itself is noisy: its middle around the pixel.)
            let (mut around, mut weight) = (0.0, 0.0);
            for (dx, dy) in (-1..=1).flat_map(|y| (-1..=1).map(move |x| (x, y))) {
                if let Some(j) = near(x, y, dx, dy) {
                    let w = [0.5, 0.25][dx.unsigned_abs() as usize]
                        * [0.5, 0.25][dy.unsigned_abs() as usize];
                    around += w * light[j].variance;
                    weight += w;
                }
            }
            let error = (around / weight).sqrt();
            let brightness = bright(own.is);
            // (Nothing to take out, or nothing it is like.)
            if error <= 1e-4 * brightness || apart(i, i, 0, 0) > 0.0 {
                return own;
            }
            let allowed = 1.0 / (DIFFER * error + 1e-6);
            let (mut sum, mut variance, mut all) = (own.is * 1.0, own.variance, 1.0);
            for (dx, dy) in (-2..=2).flat_map(|y| (-2..=2).map(move |x| (x, y))) {
                if (dx, dy) == (0, 0) {
                    continue;
                }
                let Some(j) = near(x, y, dx * step, dy * step) else {
                    continue;
                };
                let mut far = apart(i, j, dx * step, dy * step);
                if far > 12.0 {
                    continue;
                }
                let l = light[j];
                far += (bright(l.is) - brightness).abs() * allowed;
                let kernel =
                    KERNEL[dx.unsigned_abs() as usize] * KERNEL[dy.unsigned_abs() as usize];
                let w = kernel / (KERNEL[0] * KERNEL[0]) * (-far).exp();
                sum += l.is * w;
                variance += l.variance * w * w;
                all += w;
            }
            Light {
                is: sum / all,
                variance: variance / (all * all),
            }
        });
        std::mem::swap(&mut light, &mut next);
    }
    let mut out = pixels.to_vec();
    each(&mut out, width, |x, y| {
        let i = y * width + x;
        let p = pixels[i];
        let light = light[i].is * by(&guides[i]) * p.count.max(1.0);
        TracedPixel {
            light: light.to_array(),
            ..p
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tile floor under a soft shadow, with noise: samples of a mean that is known.
    fn floor(width: usize, height: usize, samples: u32) -> (Vec<TracedPixel>, Vec<Vec3>) {
        let mut state = 9u32;
        let mut random = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        let (mut pixels, mut truth) = (Vec::new(), Vec::new());
        for y in 0..height {
            for x in 0..width {
                let nothing = y < height / 4;
                let albedo = match (x / 6 + y / 6) % 2 {
                    _ if nothing => Vec3::ONE,
                    0 => Vec3::new(0.8, 0.2, 0.1),
                    _ => Vec3::splat(0.5),
                };
                let shade = 0.3 + 0.7 * (x as f32 / width as f32);
                let light = if nothing {
                    Vec3::splat(0.2)
                } else {
                    // (Every surface shines a little.)
                    (albedo + 0.04) * shade
                };
                truth.push(light);
                let mut p = TracedPixel {
                    distance: if nothing { -1.0 } else { 5.0 - y as f32 * 0.01 },
                    normal: pack_normal(if nothing { Vec3::ZERO } else { Vec3::Y }),
                    ..Default::default()
                };
                for _ in 0..samples {
                    // (Light is found or not, three times as much or none.)
                    let found = match nothing {
                        true => 1.0,
                        false if random() < 1.0 / 3.0 => 3.0,
                        false => 0.0,
                    };
                    let one = (light * found).extend(1.0);
                    for (s, v) in p.light.iter_mut().zip(one.to_array()) {
                        *s += v;
                    }
                    p.squares += measured(one).powi(2);
                    p.count += 1.0;
                    for (s, v) in p.albedo.iter_mut().zip(albedo.extend(1.0).to_array()) {
                        *s += v;
                    }
                }
                pixels.push(p);
            }
        }
        (pixels, truth)
    }

    fn off(pixels: &[TracedPixel], truth: &[Vec3]) -> f32 {
        let one = |(p, t): (&TracedPixel, &Vec3)| {
            (Vec4::from(p.light).truncate() / p.count).distance_squared(*t)
        };
        (pixels.iter().zip(truth).map(one).sum::<f32>() / truth.len() as f32).sqrt()
    }

    #[test]
    fn noise_goes_and_what_is_painted_stays() {
        let (noisy, truth) = floor(96, 64, 16);
        let clean = denoised(&noisy, 96);
        let (before, after) = (off(&noisy, &truth), off(&clean, &truth));
        assert!(after < 0.25 * before, "{before} to {after}");
        // Tiles beside each other do not run into one another, and nothing is as it was.
        let at = |x: usize, y: usize| Vec4::from(clean[y * 96 + x].light) / clean[y * 96 + x].count;
        for y in 20..60 {
            for x in 0..96 {
                let (c, t) = (at(x, y), truth[y * 96 + x]);
                let ratio = (c.x / c.y) / (t.x / t.y);
                assert!((0.8..1.25).contains(&ratio), "{x}, {y}: {c} for {t}");
            }
        }
        assert!(at(10, 4).truncate().distance(Vec3::splat(0.2)) < 1e-5);
        assert!(
            clean
                .iter()
                .zip(&noisy)
                .all(|(a, b)| a.count == b.count && a.distance == b.distance)
        );
    }

    #[test]
    fn a_finished_picture_is_hardly_touched() {
        let (noisy, truth) = floor(48, 32, 4096);
        let clean = denoised(&noisy, 48);
        assert!(off(&clean, &truth) <= off(&noisy, &truth));
        let exact: Vec<TracedPixel> = noisy
            .iter()
            .zip(&truth)
            .map(|(p, t)| {
                let is = t.extend(1.0);
                TracedPixel {
                    light: (is * p.count).to_array(),
                    squares: measured(is).powi(2) * p.count,
                    ..*p
                }
            })
            .collect();
        for (a, b) in denoised(&exact, 48).iter().zip(&exact) {
            let (a, b) = (Vec4::from(a.light) / a.count, Vec4::from(b.light) / b.count);
            assert!((a - b).abs().max_element() < 2e-3, "{a} for {b}");
        }
    }

    #[test]
    fn normals_are_packed_well_enough() {
        for n in [Vec3::X, Vec3::NEG_Y, Vec3::new(0.6, 0.0, 0.8), Vec3::ZERO] {
            assert!(unpack_normal(pack_normal(n)).distance(n) < 2e-3);
        }
        assert!(denoised(&[], 0).is_empty());
    }
}
