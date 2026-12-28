//! The output transform of ACES 1 for screens of standard range (the Academy's RRT and ODTs), and
//! its gamut compression.

use crate::space::{ACES_WHITE, D65, Primaries, adaptation};
use glam::{DMat3, DVec3};

/// The luminance of AP1's primaries.
const LUMA: DVec3 = DVec3::new(0.272_228_716_8, 0.674_081_765_8, 0.053_689_517_4);

/// A curve in the logarithms of both sides: B-splines from `low` to `mid` and on to `high`.
struct Spline<'a> {
    low: [f64; 2],
    mid: [f64; 2],
    high: [f64; 2],
    slope_high: f64,
    below: &'a [f64],
    above: &'a [f64],
}

impl Spline<'_> {
    fn apply(&self, x: f64) -> f64 {
        let x = x.max(5.96e-8).log10();
        let [x0, x1, x2] = [self.low[0], self.mid[0], self.high[0]].map(f64::log10);
        let part = |c: &[f64], t: f64| {
            let last = c.len() - 4;
            let j = (t as usize).min(last);
            let t = t - j as f64;
            let (a, b, c) = (c[j], c[j + 1], c[j + 2]);
            t * t * (0.5 * a - b + 0.5 * c) + t * (b - a) + 0.5 * (a + b)
        };
        // (Each piece takes three coefficients; the last one is there twice.)
        let pieces = |c: &[f64]| (c.len() - 3) as f64;
        let y = if x <= x0 {
            self.low[1].log10()
        } else if x < x1 {
            part(self.below, pieces(self.below) * (x - x0) / (x1 - x0))
        } else if x < x2 {
            part(self.above, pieces(self.above) * (x - x1) / (x2 - x1))
        } else {
            self.high[1].log10() + self.slope_high * (x - x2)
        };
        10f64.powf(y)
    }
}

/// The tone curve of the reference rendering.
fn rrt(x: f64) -> f64 {
    Spline {
        low: [0.18 * 2f64.powi(-15), 0.0001],
        mid: [0.18, 4.8],
        high: [0.18 * 2f64.powi(18), 10_000.0],
        slope_high: 0.0,
        below: &[
            -4.0,
            -4.0,
            -3.157_376_577_3,
            -0.485_249_995_8,
            1.847_732_470_6,
            1.847_732_470_6,
        ],
        above: &[
            -0.718_548_242_5,
            2.081_030_717_2,
            3.668_124_123_7,
            4.0,
            4.0,
            4.0,
        ],
    }
    .apply(x)
}

/// The tone curve of a cinema screen of 48 nits, which that of a video screen is made of too.
fn odt(x: f64) -> f64 {
    Spline {
        low: [rrt(0.18 * 2f64.powf(-6.5)), 0.02],
        mid: [rrt(0.18), 4.8],
        high: [rrt(0.18 * 2f64.powf(6.5)), 48.0],
        slope_high: 0.04,
        below: &[
            -1.698_970_004_3,
            -1.698_970_004_3,
            -1.477_9,
            -1.229_1,
            -0.864_8,
            -0.448,
            0.005_18,
            0.451_108_033_4,
            0.911_374_441_4,
            0.911_374_441_4,
        ],
        above: &[
            0.515_438_696_5,
            0.847_043_778_3,
            1.135_8,
            1.380_2,
            1.519_7,
            1.598_5,
            1.646_7,
            1.674_609_135_7,
            1.687_873_339,
            1.687_873_339,
        ],
    }
    .apply(x)
}

/// Darker parts are given a little of their own light, and reds are held back.
fn sweeteners(mut c: DVec3) -> DVec3 {
    let (low, high) = (c.min_element(), c.max_element());
    let saturation = (high.max(1e-10) - low.max(1e-10)) / high.max(1e-2);
    let (r, g, b) = (c.x, c.y, c.z);
    let chroma = (b * (b - g) + g * (g - r) + r * (r - b)).max(0.0).sqrt();
    let yc = (r + g + b + 1.75 * chroma) / 3.0;
    let s = {
        let x = (saturation - 0.4) / 0.2;
        let t = (1.0 - (x / 2.0).abs()).max(0.0);
        (1.0 + x.signum() * (1.0 - t * t)) / 2.0
    };
    let (gain, mid) = (0.05 * s, 0.08);
    let glow = if yc <= 2.0 / 3.0 * mid {
        gain
    } else if yc >= 2.0 * mid {
        0.0
    } else {
        gain * (mid / yc - 0.5)
    };
    c *= 1.0 + glow;
    let hue = if c.x == c.y && c.y == c.z {
        0.0
    } else {
        (3f64.sqrt() * (c.y - c.z))
            .atan2(2.0 * c.x - c.y - c.z)
            .to_degrees()
    };
    // A bell 135 degrees wide around red.
    let weight = {
        let t = (hue / 135.0 + 0.5) * 4.0;
        if t > 0.0 && t < 4.0 {
            let j = t as usize;
            let t = t - j as f64;
            let y = match j {
                0 => t * t * t / 6.0,
                1 => (((-3.0 * t + 3.0) * t + 3.0) * t + 1.0) / 6.0,
                2 => ((3.0 * t - 6.0) * t * t + 4.0) / 6.0,
                _ => (1.0 - t).powi(3) / 6.0,
            };
            1.5 * y
        } else {
            0.0
        }
    };
    c.x += weight * saturation * (0.03 - c.x) * (1.0 - 0.82);
    c
}

fn saturate(c: DVec3, by: f64) -> DVec3 {
    DVec3::splat(c.dot(LUMA)).lerp(c, by)
}

/// How the picture is to be looked at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Output {
    /// In a dim room, on a video screen (or in a cinema).
    pub video: bool,
    /// The colours the screen can show, if they are to be kept to.
    pub limit: Option<Primaries>,
}

/// ACES2065-1 as XYZ (D65) of the screen, whose white has a Y of 1.
pub fn output(aces: DVec3, how: Output) -> DVec3 {
    let c = sweeteners(aces).max(DVec3::ZERO);
    let c = (Primaries::AP0.to(&Primaries::AP1) * c).clamp(DVec3::ZERO, DVec3::splat(65_504.0));
    let c = saturate(c, 0.96).to_array().map(|v| odt(rrt(v)));
    let mut c = (DVec3::from(c) - 0.02) / (48.0 - 0.02);
    if how.video {
        // Seen in a dim room: with a little less contrast and colour.
        let y = c.dot(LUMA).max(1e-10);
        c *= y.powf(0.9811) / y;
        c = saturate(c, 0.93);
    }
    let xyz = adaptation(ACES_WHITE, D65) * Primaries::AP1.to_xyz() * c;
    match how.limit {
        Some(p) => {
            let m = p.to_xyz();
            m * (m.inverse() * xyz).clamp(DVec3::ZERO, DVec3::ONE)
        }
        None => xyz,
    }
}

/// The gamut compression of ACES 1.3, on ACES2065-1.
pub fn compress(aces: DVec3) -> DVec3 {
    let to: DMat3 = Primaries::AP0.to(&Primaries::AP1);
    let c = to * aces;
    let ac = c.max_element();
    if ac == 0.0 {
        return aces;
    }
    let one = |v: f64, limit: f64, threshold: f64| {
        let power: f64 = 1.2;
        let d = (ac - v) / ac.abs();
        if d < threshold {
            return v;
        }
        let scale = (limit - threshold)
            / (((1.0 - threshold) / (limit - threshold)).powf(-power) - 1.0).powf(1.0 / power);
        let n = (d - threshold) / scale;
        let d = threshold + scale * n / (1.0 + n.powf(power)).powf(1.0 / power);
        ac - d * ac.abs()
    };
    let c = DVec3::new(
        one(c.x, 1.147, 0.815),
        one(c.y, 1.264, 0.803),
        one(c.z, 1.312, 0.880),
    );
    to.inverse() * c
}
