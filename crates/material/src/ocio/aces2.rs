//! The output transform of ACES 2: tone scale, chroma compression and gamut compression in a
//! colour appearance model (J: lightness, M: colourfulness, h: hue). After the Academy's
//! description of it and the constants OpenColorIO uses.

use crate::space::Primaries;
use glam::{DMat3, DVec3};
use std::f64::consts::PI;

/// Hues there are entries for in the tables.
const HUES: usize = 360;
const SMOOTH_CUSPS: f64 = 0.12;
const SMOOTH_M: f64 = 0.27;

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// The model's exponents and light: F_L for a white of 100 nits, and `c * z`.
fn viewing() -> (f64, f64) {
    let la = 100.0f64;
    let k = 1.0 / (5.0 * la + 1.0);
    let k4 = k.powi(4);
    let fl = 0.2 * k4 * (5.0 * la) + 0.1 * (1.0 - k4).powi(2) * (5.0 * la).cbrt();
    (fl / 100.0, 0.59 * (1.48 + (20.0f64 / 100.0).sqrt()))
}

fn respond(v: f64) -> f64 {
    let p = v.abs().powf(0.42);
    v.signum() * p / (27.13 + p)
}

fn unrespond(v: f64) -> f64 {
    let y = v.abs().min(0.99);
    v.signum() * (27.13 * y / (1.0 - y)).powf(1.0 / 0.42)
}

/// Colours of some primaries (1: 100 nits) to J, M, h and back.
#[derive(Debug, Clone, Copy)]
struct Model {
    to_cones: DMat3,
    from_cones: DMat3,
    to_opponent: DMat3,
    from_opponent: DMat3,
    /// What white's cones respond with.
    white: f64,
    fl: f64,
    cz: f64,
}

impl Model {
    fn new(p: &Primaries) -> Model {
        let sharp = Primaries {
            red: [0.8336, 0.1735],
            green: [2.3854, -1.4659],
            blue: [0.087, -0.125],
            white: [0.333, 0.333],
        };
        let (fl, cz) = viewing();
        let to = sharp.to_xyz().inverse() * p.to_xyz() * 100.0;
        let white = to * DVec3::ONE;
        let to_cones = DMat3::from_diagonal(DVec3::splat(fl * 100.0) / white) * to;
        let white = respond(fl * 100.0);
        // Rows: lightness (1 for white), red to green, yellow to blue.
        let all = (2.0 + 1.0 + 0.05) * white;
        let scale = 43.0 * 0.9 * 400.0;
        let to_opponent = DMat3::from_cols(
            DVec3::new(2.0 / all, scale, scale / 9.0),
            DVec3::new(1.0 / all, -scale * 12.0 / 11.0, scale / 9.0),
            DVec3::new(0.05 / all, scale / 11.0, -scale * 2.0 / 9.0),
        );
        Model {
            to_cones,
            from_cones: to_cones.inverse(),
            to_opponent,
            from_opponent: to_opponent.inverse(),
            white,
            fl,
            cz,
        }
    }

    /// (J, M, h in degrees)
    fn jmh(&self, rgb: DVec3) -> DVec3 {
        let cones = (self.to_cones * rgb).to_array().map(respond);
        let v = self.to_opponent * DVec3::from(cones);
        if v.x <= 0.0 {
            return DVec3::ZERO;
        }
        let h = v.z.atan2(v.y).to_degrees().rem_euclid(360.0);
        DVec3::new(100.0 * v.x.powf(self.cz), v.y.hypot(v.z), h)
    }

    fn rgb(&self, jmh: DVec3) -> DVec3 {
        let (s, c) = jmh.z.to_radians().sin_cos();
        let a = jmh.x.signum() * (jmh.x.abs() / 100.0).powf(1.0 / self.cz);
        let cones = self.from_opponent * DVec3::new(a, jmh.y * c, jmh.y * s);
        self.from_cones * DVec3::from(cones.to_array().map(unrespond))
    }

    /// The luminance (nits) of a grey of lightness `j`, and back.
    fn nits(&self, j: f64) -> f64 {
        unrespond(self.white * (j / 100.0).powf(1.0 / self.cz)) / self.fl
    }

    fn lightness(&self, nits: f64) -> f64 {
        100.0 * (respond(self.fl * nits) / self.white).powf(self.cz)
    }
}

/// The tone scale for a screen's brightest white.
#[derive(Debug, Clone, Copy)]
struct Tone {
    m2: f64,
    s2: f64,
    /// The light (100 nits: 1) of an 18 % grey.
    grey: f64,
    /// The most light of the scene that makes a difference.
    most: f64,
}

const TOE: f64 = 0.04;
const CONTRAST: f64 = 1.15;

impl Tone {
    fn new(peak: f64) -> Tone {
        let hit = 128.0 + 384.0 * (peak / 100.0).log10();
        let m0 = peak / 100.0;
        let m1 = 0.5 * (m0 + (m0 * (m0 + 4.0 * TOE)).sqrt());
        let u = ((hit / m1) / (hit / m1 + 1.0)).powf(CONTRAST);
        let m = m1 / u;
        let grey = 10.013 / 100.0 * (1.0 + (peak / 100.0).log2() * 0.14);
        let g = 0.5 * (grey + (grey * (grey + 4.0 * TOE)).sqrt());
        let g = (g / m).powf(1.0 / CONTRAST);
        let w2 = 0.18 / (-m1 * g / (g - 1.0));
        let u2 = ((hit / m1) / (hit / m1 + w2)).powf(CONTRAST);
        Tone {
            m2: m1 / u2,
            s2: w2 * m1 * 100.0,
            grey,
            most: 8.0 * hit,
        }
    }

    fn apply(&self, nits: f64) -> f64 {
        let y = nits.max(0.0);
        let f = self.m2 * (y / (y + self.s2)).powf(CONTRAST);
        100.0 * (f * f / (f + TOE)).max(0.0)
    }
}

/// The most colourful the screen can be at a hue, and how its gamut bulges above that.
#[derive(Debug, Clone, Copy)]
struct Cusp {
    hue: f64,
    j: f64,
    m: f64,
    /// 1 over the exponent of the gamut's upper side.
    bulge: f64,
}

/// The transform for one kind of screen.
#[derive(Debug, Clone)]
pub struct Output {
    from: Model,
    to: Model,
    limit: Primaries,
    tone: Tone,
    peak: f64,
    /// The lightness of the screen's white and of 18 % grey.
    j_max: f64,
    j_mid: f64,
    focus: f64,
    /// 1 over the exponent of the gamut's lower side.
    below: f64,
    compress: f64,
    expand: f64,
    chroma: f64,
    /// By whole degrees of hue: how colourful AP1 is at the lightness of white.
    reach: Vec<f64>,
    cusps: Vec<Cusp>,
}

/// The curve that chroma is compressed by: `x` until `limit`, less for small values.
fn toe(x: f64, limit: f64, k1: f64, k2: f64) -> f64 {
    if x > limit {
        return x;
    }
    let k2 = k2.max(0.001);
    let k1 = k1.hypot(k2);
    let k3 = (limit + k1) / (limit + k2);
    let a = k3 * x - k1;
    0.5 * (a + (a * a + 4.0 * k2 * k3 * x).sqrt())
}

/// A line of lightness and colourfulness a colour is moved along: where it meets grey, and its
/// slope.
struct Line {
    grey: f64,
    slope: f64,
    /// Where the line through the cusp of the same bundle meets grey.
    cusp: f64,
}

/// What the gamut compression needs to know of a hue.
struct Hue {
    cusp: Cusp,
    /// The grey the lines come from, and the lightness from which they get flatter.
    focus: f64,
    flat_from: f64,
}

/// How colourful the gamut's side is where the line meets it.
fn side(grey: f64, slope: f64, exponent: f64, j: f64, m: f64, reference: f64) -> f64 {
    let bent = reference * (grey / reference).powf(exponent);
    bent * m / (j - slope * m)
}

impl Output {
    /// For a screen that shows the colours of `limit`, up to `peak` nits.
    pub fn new(limit: Primaries, peak: f64) -> Output {
        let from = Model::new(&Primaries::AP0);
        let to = Model::new(&limit);
        let tone = Tone::new(peak);
        let log_peak = (peak / 100.0).log10();
        let j_max = from.lightness(peak);
        let mut out = Output {
            from,
            to,
            limit,
            tone,
            peak,
            j_max,
            j_mid: from.lightness(tone.grey * 100.0),
            focus: 1.35 + 1.35 * 1.75 * log_peak,
            below: 1.0 / (1.14 + 0.07 * log_peak),
            compress: 2.4 + 2.4 * 3.3 * log_peak,
            expand: (1.3 - 1.3 * 0.69 * log_peak).max(0.2),
            chroma: (0.033_79 * peak).powf(0.305_96) - 0.451_35,
            reach: Vec::new(),
            cusps: Vec::new(),
        };
        let reach = Model::new(&Primaries::AP1);
        out.reach = (0..HUES)
            .map(|h| {
                let outside = |m: f64| {
                    let c = reach.rgb(DVec3::new(j_max, m, h as f64));
                    c.min_element() < 0.0
                };
                let (mut low, mut high) = (0.0, 50.0);
                while !outside(high) && high < 1300.0 {
                    (low, high) = (high, high + 50.0);
                }
                while high - low > 0.01 {
                    let middle = 0.5 * (low + high);
                    if outside(middle) {
                        high = middle;
                    } else {
                        low = middle;
                    }
                }
                high
            })
            .collect();
        out.cusps = out.find_cusps();
        out
    }

    /// The corners and edges of the screen's colours between white and black, by hue.
    fn find_cusps(&self) -> Vec<Cusp> {
        let full = self.peak / 100.0;
        // Red, yellow, green, cyan, blue, magenta: their hues rise from one to the next.
        let mut corners: Vec<(f64, DVec3)> = [
            DVec3::X,
            DVec3::new(1.0, 1.0, 0.0),
            DVec3::Y,
            DVec3::new(0.0, 1.0, 1.0),
            DVec3::Z,
            DVec3::new(1.0, 0.0, 1.0),
        ]
        .iter()
        .map(|c| (self.to.jmh(*c * full).z, *c * full))
        .collect();
        let start = (0..6)
            .min_by(|&a, &b| corners[a].0.total_cmp(&corners[b].0))
            .unwrap_or(0);
        corners.rotate_left(start);
        let (first, last) = (corners[0], corners[5]);
        corners.push((first.0 + 360.0, first.1));
        corners.insert(0, (last.0 - 360.0, last.1));

        let mut hues: Vec<f64> = (0..HUES).map(|h| h as f64).collect();
        hues.extend(corners[1..7].iter().map(|c| c.0));
        hues.sort_by(f64::total_cmp);
        hues.dedup();
        let mut cusps: Vec<Cusp> = hues
            .into_iter()
            .map(|hue| {
                let k = (1..7).find(|&k| corners[k].0 > hue).unwrap_or(7);
                let (a, b) = (corners[k - 1], corners[k]);
                let (mut low, mut high) = (0.0, 1.0);
                for _ in 0..40 {
                    let t = 0.5 * (low + high);
                    let h = self.to.jmh(a.1.lerp(b.1, t)).z;
                    // (Seen from the first corner, so that it does not matter where 0 is.)
                    let from_a = (h - a.0 + 180.0).rem_euclid(360.0) - 180.0;
                    if from_a > hue - a.0 {
                        high = t;
                    } else {
                        low = t;
                    }
                }
                let c = self.to.jmh(a.1.lerp(b.1, 0.5 * (low + high)));
                Cusp {
                    hue,
                    j: c.x,
                    // (A little further out: the smoothing takes it back.)
                    m: c.y * (1.0 + SMOOTH_M * SMOOTH_CUSPS),
                    bulge: 1.0,
                }
            })
            .collect();
        for c in &mut cusps {
            c.bulge = self.find_bulge(*c);
        }
        let (first, last) = (cusps[0], cusps[cusps.len() - 1]);
        cusps.push(Cusp {
            hue: first.hue + 360.0,
            ..first
        });
        cusps.insert(
            0,
            Cusp {
                hue: last.hue - 360.0,
                ..last
            },
        );
        cusps
    }

    /// The least bulge that holds all the screen's colours above the cusp.
    fn find_bulge(&self, cusp: Cusp) -> f64 {
        let hue = self.about(cusp);
        let full = self.peak / 100.0;
        let holds = |bulge: f64| {
            [0.01, 0.1, 0.5, 0.8, 0.99].iter().all(|&t| {
                let line = self.line(&hue, lerp(cusp.j, self.j_max, t), cusp.m);
                let cusp = Cusp {
                    bulge: 1.0 / bulge,
                    ..cusp
                };
                let m = self.gamut(&cusp, &line);
                let c = DVec3::new(line.grey + line.slope * m, m, cusp.hue);
                self.to.rgb(c).max_element() > full
            })
        };
        let (mut low, mut high) = (0.0, 0.4);
        while !holds(high) && high < 5.0 {
            (low, high) = (high, high + 0.4);
        }
        while high - low > 1e-5 {
            let middle = 0.5 * (low + high);
            if holds(middle) {
                high = middle;
            } else {
                low = middle;
            }
        }
        1.0 / high
    }

    fn about(&self, cusp: Cusp) -> Hue {
        Hue {
            cusp,
            focus: lerp(cusp.j, self.j_mid, (1.3 - cusp.j / self.j_max).min(1.0)),
            flat_from: lerp(cusp.j, self.j_max, 0.3),
        }
    }

    /// The line through (`j`, `m`), steered by `j`.
    fn line(&self, hue: &Hue, j: f64, m: f64) -> Line {
        let top = self.j_max;
        let mut gain = top * self.focus;
        if j > hue.flat_from {
            let far = ((top - hue.flat_from) / (top - j).max(1e-4)).log10();
            gain *= far * far + 1.0;
        }
        let focus = hue.focus;
        let grey = |j: f64, m: f64| {
            let s = m / gain;
            let a = s / focus;
            if j < focus {
                let b = 1.0 - s;
                2.0 * j / (b + (b * b + 4.0 * a * j).sqrt())
            } else {
                let b = -(1.0 + s + top * a);
                let c = top * s + j;
                -2.0 * c / (b - (b * b - 4.0 * a * c).sqrt())
            }
        };
        let at = grey(j, m);
        let way = if at < focus { at } else { top - at };
        Line {
            grey: at,
            slope: way * (at - focus) / (focus * gain),
            cusp: grey(hue.cusp.j, hue.cusp.m),
        }
    }

    /// How colourful the screen can be along `line`.
    fn gamut(&self, cusp: &Cusp, line: &Line) -> f64 {
        let top = self.j_max;
        let low = side(line.grey, line.slope, self.below, cusp.j, cusp.m, line.cusp);
        let high = side(
            (top - line.grey).max(0.0),
            -line.slope,
            cusp.bulge,
            top - cusp.j,
            cusp.m,
            top - line.cusp,
        );
        // (Smoothly from one to the other.)
        let s = SMOOTH_CUSPS * cusp.m;
        let h = (s - (low - high).abs()).max(0.0) / s;
        low.min(high) - h * h * h * s / 6.0
    }

    fn reach_at(&self, hue: f64) -> f64 {
        let h = hue as usize % HUES;
        lerp(self.reach[h], self.reach[(h + 1) % HUES], hue.fract())
    }

    /// Lightness after the tone scale, and colourfulness to go with it.
    fn tone(&self, c: DVec3, reach: f64) -> DVec3 {
        let (j, m, hue) = (c.x, c.y, c.z);
        let toned = self.from.lightness(self.tone.apply(self.from.nits(j)));
        if m <= 0.0 || j <= 0.0 {
            return DVec3::new(toned, 0.0, hue);
        }
        let part = toned / self.j_max;
        let rest = (1.0 - part).max(0.0);
        let norm = {
            let h = hue * PI / 180.0;
            let wave = |k: f64, a: f64, b: f64| a * (k * h).cos() + b * (k * h).sin();
            self.chroma
                * (wave(1.0, 11.340_72, 14.664_41)
                    + wave(2.0, 16.468_99, -6.372_24)
                    + wave(3.0, 7.883_80, 9.193_64)
                    + 77.128_96)
        };
        let inverse = 1.0 / self.from.cz;
        let limit = part.powf(inverse) * reach / norm;
        let m = m * (toned / j).powf(inverse) / norm;
        let spread = part.hypot((0.5 / self.peak).sqrt());
        let m = limit - toe(limit - m, limit - 0.001, rest * self.expand, spread);
        let m = toe(m, limit, part * self.compress, rest);
        DVec3::new(toned, m * norm, hue)
    }

    /// What the screen cannot show is brought in, towards grey of about the same lightness.
    fn bring_in(&self, c: DVec3, reach: f64) -> DVec3 {
        let (j, m, hue) = (c.x, c.y, c.z);
        if j <= 0.0 {
            return DVec3::new(0.0, 0.0, hue);
        }
        if m <= 0.0 || j > self.j_max {
            return DVec3::new(j, 0.0, hue);
        }
        let k = self.cusps.partition_point(|c| c.hue <= hue);
        let k = k.clamp(1, self.cusps.len() - 1);
        let (a, b) = (self.cusps[k - 1], self.cusps[k]);
        let t = (hue - a.hue) / (b.hue - a.hue);
        let about = self.about(Cusp {
            hue,
            j: lerp(a.j, b.j, t),
            m: lerp(a.m, b.m, t),
            bulge: lerp(a.bulge, b.bulge, t),
        });
        let line = self.line(&about, j, m);
        let gamut = self.gamut(&about.cusp, &line);
        if gamut <= 0.0 {
            return DVec3::new(j, 0.0, hue);
        }
        let top = self.j_max;
        let far = side(line.grey, line.slope, 1.0 / self.from.cz, top, reach, top);
        let ratio = (gamut / far).max(0.75);
        let threshold = ratio * gamut;
        let m = if m <= threshold || ratio >= 1.0 {
            m
        } else {
            let (over, room, most) = (m - threshold, gamut - threshold, far - threshold);
            let scale = most / (most / room - 1.0);
            threshold + scale * (over / scale) / (1.0 + over / scale)
        };
        DVec3::new(line.grey + m * line.slope, m, hue)
    }

    /// ACES2065-1 as XYZ (D65) of the screen, 100 nits having a Y of 1.
    pub fn apply(&self, aces: DVec3) -> DVec3 {
        let ap1 = Primaries::AP0.to(&Primaries::AP1);
        let held = (ap1 * aces).clamp(DVec3::ZERO, DVec3::splat(self.tone.most));
        let c = self.from.jmh(ap1.inverse() * held);
        let reach = self.reach_at(c.z);
        let c = self.bring_in(self.tone(c, reach), reach);
        let full = DVec3::splat(self.peak / 100.0);
        let rgb = self.to.rgb(c).clamp(DVec3::ZERO, full);
        self.limit.to_xyz() * rgb
    }
}
