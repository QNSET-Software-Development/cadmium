//! The light around the model: a picture of everything that shines on it (an HDRI, or one of the
//! environments made here), prepared for the viewport shader on the processor.
//!
//! What is made of a picture ([`EnvironmentMap`]):
//!
//! - a chain of ever blurrier pictures, the reflections of ever rougher surfaces (GGX, with the
//!   viewer looking straight on, as is usual);
//! - the light a matt surface gets from each side;
//! - its sun, when it has one: taken out of the picture and given as a light, so that it casts
//!   sharp shadows and its highlight is not a handful of texels;
//! - [`AMBIENT_LIGHTS`] directions that together stand for the rest, for soft shadows.
//!
//! Directions: the middle of a picture looks along -Z, its right half is towards +X, its top row
//! is straight up. Values are linear.

use glam::{Quat, Vec2, Vec3, Vec4};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Pictures in the chain of reflections: a mirror's first, the roughest surface's last.
pub const LEVELS: usize = 6;
/// Directions that stand for an environment in the soft shadows.
pub const AMBIENT_LIGHTS: usize = 32;
/// The widest an environment is kept; larger pictures are made smaller.
pub const MAX_WIDTH: u32 = 4096;
const MIN_WIDTH: u32 = 1024;
/// The size of the matt surfaces' picture.
const MATT: (u32, u32) = (64, 32);
/// The size of a thumbnail.
pub const THUMBNAIL: (u32, u32) = (128, 64);
/// How bright an environment is made, on average (the studio's own brightness), so that one
/// exposure suits them all.
const LEVEL: f32 = 0.5;

/// A picture of all directions (equirectangular), linear RGB, row by row from the top.
#[derive(Debug, Clone, PartialEq)]
pub struct Panorama {
    pub width: u32,
    pub height: u32,
    pub data: Vec<[f32; 3]>,
}

/// The direction texture coordinates `uv` of a panorama look in.
pub fn direction(uv: Vec2) -> Vec3 {
    let (s, c) = ((uv.x - 0.5) * TAU).sin_cos();
    let (y, r) = ((0.5 - uv.y) * PI).sin_cos();
    Vec3::new(s * r, y, -c * r)
}

/// The texture coordinates of direction `d` (a unit vector).
pub fn coords(d: Vec3) -> Vec2 {
    Vec2::new(
        d.x.atan2(-d.z) / TAU + 0.5,
        0.5 - d.y.clamp(-1.0, 1.0).asin() / PI,
    )
}

fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

impl Panorama {
    /// The panorama of `width` * `width / 2` whose light from each direction `f` gives.
    pub fn of(width: u32, f: impl Fn(Vec3) -> Vec3 + Sync) -> Panorama {
        let height = width / 2;
        let data = rows(width, height, |x, y| {
            let uv = Vec2::new(
                (x as f32 + 0.5) / width as f32,
                (y as f32 + 0.5) / height as f32,
            );
            f(direction(uv)).to_array()
        });
        Panorama {
            width,
            height,
            data,
        }
    }

    fn at(&self, x: u32, y: u32) -> Vec3 {
        Vec3::from(self.data[(y * self.width + x) as usize])
    }

    /// Bilinear, round the picture's sides and up to its poles.
    fn sample(&self, uv: Vec2) -> Vec3 {
        let (w, h) = (self.width as i64, self.height as i64);
        let x = uv.x * w as f32 - 0.5;
        let y = (uv.y * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let (fx, fy) = (x.floor(), y.floor());
        let (tx, ty) = (x - fx, y - fy);
        let (x0, y0) = ((fx as i64).rem_euclid(w) as u32, fy as u32);
        let (x1, y1) = ((x0 + 1) % self.width, (y0 + 1).min(self.height - 1));
        let top = self.at(x0, y0).lerp(self.at(x1, y0), tx);
        let bottom = self.at(x0, y1).lerp(self.at(x1, y1), tx);
        top.lerp(bottom, ty)
    }

    /// The solid angle of a texel of row `y`.
    fn solid_angle(&self, y: u32) -> f32 {
        let edge = |v: u32| (0.5 - v as f32 / self.height as f32) * PI;
        (edge(y).sin() - edge(y + 1).sin()) * TAU / self.width as f32
    }

    /// Resized to `width` * `width / 2`: averaged where it gets smaller, interpolated where it
    /// gets larger.
    fn resized(&self, width: u32) -> Panorama {
        let height = width / 2;
        if (self.width, self.height) == (width, height) {
            return self.clone();
        }
        let (sx, sy) = (
            self.width as f32 / width as f32,
            self.height as f32 / height as f32,
        );
        let range = |k: u32, s: f32, n: u32| {
            let from = (k as f32 * s) as u32;
            let to = ((k + 1) as f32 * s).ceil() as u32;
            (from.min(n - 1), to.clamp(from.min(n - 1) + 1, n))
        };
        let data = rows(width, height, |x, y| {
            if sx <= 1.0 && sy <= 1.0 {
                let uv = Vec2::new(
                    (x as f32 + 0.5) / width as f32,
                    (y as f32 + 0.5) / height as f32,
                );
                return self.sample(uv).to_array();
            }
            let ((x0, x1), (y0, y1)) = (range(x, sx, self.width), range(y, sy, self.height));
            let mut sum = Vec3::ZERO;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += self.at(x, y);
                }
            }
            (sum / ((x1 - x0) * (y1 - y0)) as f32).to_array()
        });
        Panorama {
            width,
            height,
            data,
        }
    }

    /// Half the size, each texel the mean of four.
    fn half(&self) -> Panorama {
        let (width, height) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let data = rows(width, height, |x, y| {
            let (x1, y1) = (
                (2 * x + 1).min(self.width - 1),
                (2 * y + 1).min(self.height - 1),
            );
            let sum =
                self.at(2 * x, 2 * y) + self.at(x1, 2 * y) + self.at(2 * x, y1) + self.at(x1, y1);
            (sum / 4.0).to_array()
        });
        Panorama {
            width,
            height,
            data,
        }
    }

    /// The light from all directions, on average.
    fn mean(&self) -> Vec3 {
        let mut sum = Vec3::ZERO;
        for y in 0..self.height {
            let row: Vec3 = (0..self.width).map(|x| self.at(x, y)).sum();
            sum += row * self.solid_angle(y);
        }
        sum / (4.0 * PI)
    }

    fn scaled(mut self, by: f32) -> Panorama {
        for c in &mut self.data {
            // (What a 16-bit float holds, with room for the sums of the filters.)
            *c = c.map(|v| (v * by).min(6.0e4));
        }
        self
    }
}

/// The values of `f` for every texel of a `width` * `height` picture, worked out on all
/// processors.
fn rows<T: Send>(width: u32, height: u32, f: impl Fn(u32, u32) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = if width * height < 4096 { 1 } else { threads };
    let share = (height as usize).div_ceil(threads).max(1) as u32;
    let part = |from: u32| -> Vec<T> {
        (from..(from + share).min(height))
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .map(|(x, y)| f(x, y))
            .collect()
    };
    if threads == 1 {
        return part(0);
    }
    std::thread::scope(|s| {
        let part = &part;
        let jobs: Vec<_> = (0..height)
            .step_by(share as usize)
            .map(|from| s.spawn(move || part(from)))
            .collect();
        let mut out = Vec::with_capacity((width * height) as usize);
        for job in jobs {
            match job.join() {
                Ok(rows) => out.extend(rows),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        out
    })
}

/// A light far away.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sun {
    /// Towards it.
    pub direction: Vec3,
    /// The light it throws on a surface facing it.
    pub color: Vec3,
}

/// A picture of an [`EnvironmentMap`], as the graphics card takes it: RGBA, 16-bit floats.
#[derive(Debug, Clone, PartialEq)]
pub struct Level {
    pub width: u32,
    pub height: u32,
    pub texels: Vec<[u16; 4]>,
}

impl Level {
    pub(crate) fn of(p: &Panorama) -> Level {
        let bits = |v: f32| half::f16::from_f32(v).to_bits();
        Level {
            width: p.width,
            height: p.height,
            texels: p
                .data
                .iter()
                .map(|c| [bits(c[0]), bits(c[1]), bits(c[2]), bits(1.0)])
                .collect(),
        }
    }
}

/// An environment ready for the viewport.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentMap {
    /// Reflections for roughness 0 to 1 in even steps, each half the size of the one before.
    pub levels: Vec<Level>,
    /// The light a matt white surface facing each way sends back.
    pub matt: Level,
    pub sun: Option<Sun>,
    /// The light of the sky beside the sun.
    around_sun: Vec3,
    /// Towards the light (xyz) and its share (w).
    pub ambient: [Vec4; AMBIENT_LIGHTS],
    /// The studio's lamps stand by the camera: a main light and one from behind.
    pub camera_lights: bool,
    /// [`THUMBNAIL`] pixels, sRGB with alpha.
    pub thumbnail: Vec<u8>,
}

impl EnvironmentMap {
    /// Prepares a panorama. (It takes a moment: not for the interface's thread.)
    pub fn new(picture: &Panorama) -> Result<EnvironmentMap, String> {
        if picture.width == 0
            || picture.height == 0
            || picture.data.len() != (picture.width * picture.height) as usize
        {
            return Err("the picture is empty".into());
        }
        let mut clean = picture.clone();
        for c in &mut clean.data {
            *c = c.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 });
        }
        let width = picture
            .width
            .next_power_of_two()
            .clamp(MIN_WIDTH, MAX_WIDTH);
        let whole = clean.resized(width);
        // The sun is looked for in a small copy, and taken out of the large one.
        let mut small = whole.clone();
        while small.width > 512 {
            small = small.half();
        }
        let found = find_sun(&small);
        let mut rest = whole.clone();
        if let Some((sun, around)) = &found {
            take_out(&mut rest, sun.direction, *around);
        }
        let scale = exposure(&rest, found.map(|(sun, _)| sun));
        let (whole, rest) = (whole.scaled(scale), rest.scaled(scale));
        let sun = found.map(|(sun, _)| Sun {
            color: sun.color * scale,
            ..sun
        });

        let mut mips = vec![rest];
        while mips.last().is_some_and(|m| m.height > 1) {
            let next = mips.last().expect("not empty").half();
            mips.push(next);
        }
        // (A mirror shows the picture as it is, sun and all.)
        let mut levels = vec![Level::of(&whole)];
        levels.extend((1..LEVELS).map(|k| Level::of(&reflection(&mips, k))));
        Ok(EnvironmentMap {
            thumbnail: thumbnail(&whole),
            matt: Level::of(&matt(&mips)),
            ambient: ambient_lights(&mips),
            levels,
            sun,
            around_sun: found.map_or(Vec3::ZERO, |(_, around)| around * scale),
            camera_lights: false,
        })
    }

    /// The whole picture without its sun, for who has the sun as a light of its own.
    pub fn without_sun(&self) -> Panorama {
        let whole = &self.levels[0];
        let mut p = Panorama {
            width: whole.width,
            height: whole.height,
            data: whole
                .texels
                .iter()
                .map(|t| [t[0], t[1], t[2]].map(|b| half::f16::from_bits(b).to_f32()))
                .collect(),
        };
        if let Some(sun) = &self.sun {
            take_out(&mut p, sun.direction, self.around_sun);
        }
        p
    }

    /// One of [`BUILT_IN`] by name.
    pub fn built_in(name: &str) -> Option<EnvironmentMap> {
        if name == STUDIO {
            return Some(studio());
        }
        let b = BUILT_IN.iter().find(|b| b.name == name)?;
        // (Four points of every texel: their lamps and windows have sharp edges.)
        EnvironmentMap::new(&Panorama::of(4 * MIN_WIDTH, b.light).half()).ok()
    }

    /// The thumbnail of one of [`BUILT_IN`], without the rest.
    pub fn built_in_thumbnail(name: &str) -> Option<Vec<u8>> {
        if name == STUDIO {
            return Some(studio().thumbnail);
        }
        let b = BUILT_IN.iter().find(|b| b.name == name)?;
        let small = Panorama::of(512, b.light);
        let sun = find_sun(&small);
        let mut rest = small.clone();
        if let Some((sun, around)) = &sun {
            take_out(&mut rest, sun.direction, *around);
        }
        let level = exposure(&rest, sun.map(|(sun, _)| sun));
        Some(thumbnail(&small.scaled(level)))
    }
}

/// What an environment is multiplied by for one exposure to suit them all: `rest` is the picture
/// without its sun.
fn exposure(rest: &Panorama, sun: Option<Sun>) -> f32 {
    let sunlight = sun.map_or(0.0, |sun| luminance(sun.color) / PI);
    let level = luminance(rest.mean()) + 0.35 * sunlight;
    if level > 1e-9 { LEVEL / level } else { 1.0 }
}

/// How far from its middle the sun's light is looked for, and what is around it (radians).
const SUN_REACH: f32 = 0.105;
const AROUND_SUN: f32 = 0.21;

/// The brightest spot of `p`, if it is small and a good part of all the light: a sun or a lamp.
/// With it, the light around it.
fn find_sun(p: &Panorama) -> Option<(Sun, Vec3)> {
    let (mut peak, mut at) = (0.0, (0, 0));
    for y in 0..p.height {
        for x in 0..p.width {
            let l = luminance(p.at(x, y));
            if l > peak {
                (peak, at) = (l, (x, y));
            }
        }
    }
    let towards = |x: u32, y: u32| {
        direction(Vec2::new(
            (x as f32 + 0.5) / p.width as f32,
            (y as f32 + 0.5) / p.height as f32,
        ))
    };
    let middle = towards(at.0, at.1);
    let (near, far) = (SUN_REACH.cos(), AROUND_SUN.cos());
    let (mut ring, mut ring_angle) = (Vec3::ZERO, 0.0);
    let each = |f: &mut dyn FnMut(Vec3, f32, Vec3)| {
        for y in 0..p.height {
            let angle = p.solid_angle(y);
            for x in 0..p.width {
                f(towards(x, y), angle, p.at(x, y));
            }
        }
    };
    each(&mut |d, angle, c| {
        let k = d.dot(middle);
        if k < near && k >= far {
            ring += c * angle;
            ring_angle += angle;
        }
    });
    let around = ring / f32::max(ring_angle, 1e-9);
    if peak < 8.0 * luminance(around) {
        return None;
    }
    let (mut color, mut centre, mut all) = (Vec3::ZERO, Vec3::ZERO, 0.0);
    each(&mut |d, angle, c| {
        all += luminance(c) * angle;
        if d.dot(middle) >= near {
            let more = (c - around).max(Vec3::ZERO) * angle;
            color += more;
            centre += d * luminance(more);
        }
    });
    let share = luminance(color) / f32::max(all, 1e-9);
    (share > 0.04).then(|| {
        let sun = Sun {
            direction: centre.normalize_or(middle),
            color,
        };
        (sun, around)
    })
}

/// Paints over the sun with what is around it.
fn take_out(p: &mut Panorama, sun: Vec3, around: Vec3) {
    let near = (SUN_REACH * 1.1).cos();
    let (w, h) = (p.width, p.height);
    for (i, c) in p.data.iter_mut().enumerate() {
        let (x, y) = (i as u32 % w, i as u32 / w);
        let d = direction(Vec2::new(
            (x as f32 + 0.5) / w as f32,
            (y as f32 + 0.5) / h as f32,
        ));
        if d.dot(sun) >= near {
            *c = Vec3::from(*c).min(around * 1.5).to_array();
        }
    }
}

fn mip(mips: &[Panorama], uv: Vec2, level: f32) -> Vec3 {
    let level = level.clamp(0.0, (mips.len() - 1) as f32);
    let k = level as usize;
    let a = mips[k].sample(uv);
    match mips.get(k + 1) {
        Some(next) if level > k as f32 => a.lerp(next.sample(uv), level - k as f32),
        _ => a,
    }
}

/// Point `i` of `n` spread evenly over the unit square.
fn hammersley(i: u32, n: u32) -> Vec2 {
    Vec2::new(
        (i as f32 + 0.5) / n as f32,
        i.reverse_bits() as f32 * 2.0f32.powi(-32),
    )
}

/// What a surface of the roughness of picture `k` in the chain reflects.
fn reflection(mips: &[Panorama], k: usize) -> Panorama {
    let count = [1, 24, 40, 64, 96, 128][k.min(5)];
    let roughness = k as f32 / (LEVELS - 1) as f32;
    let a2 = (roughness * roughness).powi(2);
    let base = &mips[0];
    let texel = 2.0 * PI * PI / (base.width * base.height) as f32;
    // The same directions about every normal: along it (z), with their share and the blur of
    // the picture they are read from.
    let taps: Vec<(Vec3, f32, f32)> = (0..count)
        .filter_map(|i| {
            let xi = hammersley(i, count);
            let (s, c) = (xi.x * TAU).sin_cos();
            let cos2 = (1.0 - xi.y) / (1.0 + (a2 - 1.0) * xi.y);
            let (cos, sin) = (cos2.sqrt(), (1.0 - cos2).max(0.0).sqrt());
            let l = Vec3::new(2.0 * cos * sin * c, 2.0 * cos * sin * s, 2.0 * cos2 - 1.0);
            let d = cos2 * (a2 - 1.0) + 1.0;
            let density = a2 / (PI * d * d) / 4.0;
            let blur = 0.5 * (1.0 / (count as f32 * density) / texel).log2() + 0.75;
            (l.z > 0.0).then_some((l, l.z, blur))
        })
        .collect();
    let total: f32 = taps.iter().map(|t| t.1).sum();
    Panorama::of((base.width >> k).max(2), |n| {
        let turn = Quat::from_rotation_arc(Vec3::Z, n);
        let sum: Vec3 = taps
            .iter()
            .map(|&(l, share, blur)| mip(mips, coords(turn * l), blur) * share)
            .sum();
        sum / total
    })
}

/// The light a matt surface facing each way sends back.
fn matt(mips: &[Panorama]) -> Panorama {
    let from = mips
        .iter()
        .find(|m| m.width <= MATT.0)
        .unwrap_or(&mips[mips.len() - 1]);
    let lights: Vec<(Vec3, Vec3)> = (0..from.height)
        .flat_map(|y| (0..from.width).map(move |x| (x, y)))
        .map(|(x, y)| {
            let uv = Vec2::new(
                (x as f32 + 0.5) / from.width as f32,
                (y as f32 + 0.5) / from.height as f32,
            );
            (direction(uv), from.at(x, y) * from.solid_angle(y) / PI)
        })
        .collect();
    Panorama::of(MATT.0, |n| {
        lights
            .iter()
            .map(|&(d, light)| light * n.dot(d).max(0.0))
            .sum()
    })
}

/// Splits the picture into parts of the same light each (median cut) and gives the middle of
/// each.
fn ambient_lights(mips: &[Panorama]) -> [Vec4; AMBIENT_LIGHTS] {
    let p = mips
        .iter()
        .find(|m| m.width <= 128)
        .unwrap_or(&mips[mips.len() - 1]);
    let energy = |x: u32, y: u32| luminance(p.at(x, y)) * p.solid_angle(y);
    #[derive(Clone, Copy)]
    struct Part {
        x: (u32, u32),
        y: (u32, u32),
    }
    let sum = |part: &Part| -> f32 {
        (part.y.0..part.y.1)
            .flat_map(|y| (part.x.0..part.x.1).map(move |x| (x, y)))
            .map(|(x, y)| energy(x, y))
            .sum()
    };
    let mut parts = vec![Part {
        x: (0, p.width),
        y: (0, p.height),
    }];
    while parts.len() < AMBIENT_LIGHTS {
        // The brightest part that can be split is split across its longer side.
        let Some(k) = (0..parts.len())
            .filter(|&k| {
                let q = &parts[k];
                q.x.1 - q.x.0 > 1 || q.y.1 - q.y.0 > 1
            })
            .max_by(|&a, &b| sum(&parts[a]).total_cmp(&sum(&parts[b])))
        else {
            break;
        };
        let q = parts[k];
        let middle = (0.5 - (q.y.0 + q.y.1) as f32 / 2.0 / p.height as f32) * PI;
        let wide = (q.x.1 - q.x.0) as f32 * middle.cos();
        let across = q.x.1 - q.x.0 > 1 && (wide >= (q.y.1 - q.y.0) as f32 || q.y.1 - q.y.0 == 1);
        let half = sum(&q) / 2.0;
        let (from, to) = if across { q.x } else { q.y };
        let mut so_far = 0.0;
        let mut cut = from + 1;
        for c in from + 1..to {
            cut = c;
            so_far += sum(&if across {
                Part { x: (c - 1, c), ..q }
            } else {
                Part { y: (c - 1, c), ..q }
            });
            if so_far >= half {
                break;
            }
        }
        let (a, b) = if across {
            let x = q.x;
            (Part { x: (x.0, cut), ..q }, Part { x: (cut, x.1), ..q })
        } else {
            let y = q.y;
            (Part { y: (y.0, cut), ..q }, Part { y: (cut, y.1), ..q })
        };
        parts[k] = a;
        parts.push(b);
    }
    let all: f32 = parts.iter().map(sum).sum();
    let mut out = [Vec4::ZERO; AMBIENT_LIGHTS];
    if all <= 1e-9 {
        // No light at all: from everywhere alike.
        for (k, o) in out.iter_mut().enumerate() {
            let xi = hammersley(k as u32, AMBIENT_LIGHTS as u32);
            let d = direction(Vec2::new(xi.x, (1.0 - 2.0 * xi.y).acos() / PI));
            *o = d.extend(1.0 / AMBIENT_LIGHTS as f32);
        }
        return out;
    }
    for (o, part) in out.iter_mut().zip(&parts) {
        let mut d = Vec3::ZERO;
        for y in part.y.0..part.y.1 {
            for x in part.x.0..part.x.1 {
                let uv = Vec2::new(
                    (x as f32 + 0.5) / p.width as f32,
                    (y as f32 + 0.5) / p.height as f32,
                );
                d += direction(uv) * (energy(x, y) + 1e-9);
            }
        }
        *o = d.normalize_or(Vec3::Y).extend(sum(part) / all);
    }
    out
}

/// How the viewport shows light on a screen (Narkowicz's ACES fit), sRGB.
fn thumbnail(p: &Panorama) -> Vec<u8> {
    let small = p.resized(THUMBNAIL.0);
    let tone = |x: f32| ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
    let srgb = |v: f32| {
        let v = tone(v);
        let v = if v <= 0.003_130_8 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (v * 255.0).round() as u8
    };
    small
        .data
        .iter()
        .flat_map(|c| [srgb(c[0]), srgb(c[1]), srgb(c[2]), 255])
        .collect()
}

// ----- The environments that come with the application ---------------------------------------

/// The name of the environment a new installation shows.
pub const STUDIO: &str = "Studio";

/// An environment made here.
#[derive(Debug, Clone, Copy)]
pub struct BuiltIn {
    pub name: &'static str,
    pub description: &'static str,
    light: fn(Vec3) -> Vec3,
}

/// The environments that come with the application.
pub const BUILT_IN: [BuiltIn; 7] = [
    BuiltIn {
        name: STUDIO,
        description: "Even light from all sides, with two lamps by the camera",
        light: |d| studio_light(d, 0.0),
    },
    BuiltIn {
        name: "Soft Boxes",
        description: "A dark room with three large lamps: shows the shape of shiny things",
        light: soft_boxes,
    },
    BuiltIn {
        name: "Overcast",
        description: "A gray sky: flat light, soft shadows",
        light: overcast,
    },
    BuiltIn {
        name: "Clear Day",
        description: "Blue sky and a high sun: hard shadows",
        light: clear_day,
    },
    BuiltIn {
        name: "Sunset",
        description: "A low orange sun under a dark blue sky",
        light: sunset,
    },
    BuiltIn {
        name: "Workshop",
        description: "A hall with rows of tubes and a tall window",
        light: workshop,
    },
    BuiltIn {
        name: "Neon",
        description: "Night, with pink and blue light from the sides",
        light: neon,
    },
];

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The studio: a soft overhead light, a neutral horizon, a light floor, as a surface of
/// roughness `blur` reflects it.
fn studio_light(d: Vec3, blur: f32) -> Vec3 {
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let sky = Vec3::new(0.70, 0.74, 0.80);
    let horizon = Vec3::new(0.62, 0.61, 0.60);
    // A light floor: real studios bounce a lot of light back up, and a dark floor makes metals
    // on vertical faces read as black.
    let ground = Vec3::new(0.26, 0.25, 0.24);
    let w = mix(0.08, 0.9, blur);
    let c = horizon.lerp(sky, smoothstep(0.0, w + 0.35, d.y));
    let c = c.lerp(ground, smoothstep(0.0, w, -d.y));
    // A broad softbox overhead gives metals a readable highlight.
    let softbox = Vec3::new(0.3, 0.85, 0.45).normalize();
    let s = d.dot(softbox).max(0.0).powf(mix(64.0, 2.0, blur));
    c + Vec3::splat(1.6) * s * (1.0 - blur * 0.7)
}

/// The studio is not filtered: how rough surfaces reflect it is known.
fn studio() -> EnvironmentMap {
    let levels: Vec<Panorama> = (0..LEVELS)
        .map(|k| {
            let rough = k as f32 / (LEVELS - 1) as f32;
            Panorama::of(MIN_WIDTH >> k, move |d| studio_light(d, rough))
        })
        .collect();
    let mut mips = vec![levels[0].clone()];
    while mips.last().is_some_and(|m| m.height > 1) {
        let next = mips.last().expect("not empty").half();
        mips.push(next);
    }
    EnvironmentMap {
        thumbnail: thumbnail(&levels[0]),
        matt: Level::of(&Panorama::of(MATT.0, |d| studio_light(d, 1.0) * 0.7)),
        ambient: ambient_lights(&mips),
        levels: levels.iter().map(Level::of).collect(),
        sun: None,
        around_sun: Vec3::ZERO,
        camera_lights: true,
    }
}

/// How much of a flat lamp is seen towards `d`: it hangs in the direction `azimuth`, `elevation`
/// (degrees; 0, 0 is -Z), `size` across and high as seen from the middle, its edges `soft`.
fn lamp(d: Vec3, azimuth: f32, elevation: f32, size: Vec2, soft: f32) -> f32 {
    let (s, c) = azimuth.to_radians().sin_cos();
    let (y, r) = elevation.to_radians().sin_cos();
    let f = Vec3::new(s * r, y, -c * r);
    let across = Vec3::new(c, 0.0, s);
    let up = across.cross(f);
    let depth = d.dot(f);
    if depth <= 1e-3 {
        return 0.0;
    }
    let p = Vec2::new(d.dot(across), d.dot(up)) / depth;
    let edge = |v: f32, half: f32| 1.0 - smoothstep(half - soft, half + soft, v.abs());
    edge(p.x, size.x / 2.0) * edge(p.y, size.y / 2.0)
}

/// Clouds: a value in 0 to 1 that changes smoothly with `p`.
fn clouds(p: Vec3) -> f32 {
    let hash = |x: i32, y: i32, z: i32| {
        let mut h = (x as u32).wrapping_mul(0x9e37_79b1)
            ^ (y as u32).wrapping_mul(0x85eb_ca77)
            ^ (z as u32).wrapping_mul(0xc2b2_ae3d);
        h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
        h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
        (h ^ (h >> 15)) as f32 / u32::MAX as f32
    };
    let noise = |p: Vec3| {
        let f = p.floor();
        let t = p - f;
        let t = t * t * (Vec3::splat(3.0) - 2.0 * t);
        let (x, y, z) = (f.x as i32, f.y as i32, f.z as i32);
        let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let face = |z: i32| {
            mix(
                mix(hash(x, y, z), hash(x + 1, y, z), t.x),
                mix(hash(x, y + 1, z), hash(x + 1, y + 1, z), t.x),
                t.y,
            )
        };
        mix(face(z), face(z + 1), t.z)
    };
    let (mut sum, mut share, mut q) = (0.0, 0.5, p);
    for _ in 0..5 {
        sum += noise(q) * share;
        share *= 0.5;
        q = q * 2.03 + Vec3::splat(7.1);
    }
    sum / 0.969
}

fn soft_boxes(d: Vec3) -> Vec3 {
    let room = Vec3::splat(0.05 + 0.03 * d.y);
    let left = lamp(d, -62.0, 24.0, Vec2::new(1.1, 1.5), 0.05);
    let right = lamp(d, 78.0, 12.0, Vec2::new(0.36, 2.2), 0.04);
    let top = lamp(d, 180.0, 82.0, Vec2::new(1.6, 1.2), 0.06);
    let floor = smoothstep(0.1, 0.9, -d.y) * 0.12;
    room + Vec3::new(1.0, 0.98, 0.95) * (5.0 * left + 2.6 * top)
        + Vec3::new(0.92, 0.97, 1.0) * 4.0 * right
        + Vec3::splat(floor)
}

fn overcast(d: Vec3) -> Vec3 {
    let up = d.y.max(0.0);
    let cloud = clouds(d / (up + 0.25) * 1.6);
    let sky = Vec3::new(0.94, 0.97, 1.0) * (1.0 + 2.0 * up) / 3.0 * (0.75 + 0.5 * cloud);
    let ground = Vec3::new(0.19, 0.185, 0.17);
    sky.lerp(ground, smoothstep(0.0, 0.03, -d.y))
}

/// The sky between the horizon's colour and the zenith's, over ground.
fn sky(d: Vec3, zenith: Vec3, horizon: Vec3, ground: Vec3, haze: f32) -> Vec3 {
    let up = d.y.max(0.0).powf(haze);
    horizon
        .lerp(zenith, up)
        .lerp(ground, smoothstep(0.0, 0.02, -d.y))
}

fn towards(azimuth: f32, elevation: f32) -> Vec3 {
    let (s, c) = azimuth.to_radians().sin_cos();
    let (y, r) = elevation.to_radians().sin_cos();
    Vec3::new(s * r, y, -c * r)
}

fn clear_day(d: Vec3) -> Vec3 {
    let sun = d.dot(towards(-130.0, 48.0));
    let base = sky(
        d,
        Vec3::new(0.09, 0.20, 0.52),
        Vec3::new(0.66, 0.80, 0.98),
        Vec3::new(0.22, 0.20, 0.165),
        0.55,
    );
    let above = smoothstep(-0.01, 0.01, d.y);
    let glow = sun.max(0.0).powf(28.0) * 0.5 + sun.max(0.0).powf(5.0) * 0.16;
    // (A disc of 1.2 degrees, for the light of the real one.)
    let disc = smoothstep(1.35f32.to_radians().cos(), 1.05f32.to_radians().cos(), sun);
    let wisps = smoothstep(0.55, 0.95, clouds(d / (d.y.max(0.0) + 0.2) * 1.3));
    base.lerp(Vec3::splat(0.95), wisps * 0.45 * above)
        + Vec3::new(1.0, 0.96, 0.88) * (glow * above + 4200.0 * disc)
}

fn sunset(d: Vec3) -> Vec3 {
    let sun = d.dot(towards(-115.0, 9.0));
    let above = smoothstep(-0.01, 0.01, d.y);
    let side = 0.5 + 0.5 * sun;
    let horizon = Vec3::new(0.42, 0.24, 0.26).lerp(Vec3::new(1.5, 0.62, 0.22), side * side);
    let base = sky(
        d,
        Vec3::new(0.05, 0.085, 0.21),
        horizon,
        Vec3::new(0.075, 0.06, 0.06),
        0.42,
    );
    let glow = sun.max(0.0).powf(40.0) * 1.6 + sun.max(0.0).powf(7.0) * 0.4;
    let disc = smoothstep(1.7f32.to_radians().cos(), 1.35f32.to_radians().cos(), sun);
    base + Vec3::new(1.0, 0.50, 0.18) * (glow * above + 1500.0 * disc)
}

fn workshop(d: Vec3) -> Vec3 {
    // A room 6 wide, 10 long and 4 high, seen from a third of its height.
    let half = Vec3::new(3.0, 2.0, 5.0);
    let eye = Vec3::new(0.0, -0.6, 0.0);
    let reach = |k: usize| {
        let (o, v) = (eye[k], d[k]);
        if v.abs() < 1e-6 {
            return f32::INFINITY;
        }
        ((half[k] * v.signum() - o) / v).max(0.0)
    };
    let (x, y, z) = (reach(0), reach(1), reach(2));
    let t = x.min(y).min(z);
    let p = eye + d * t;
    let band = |v: f32, at: f32, half: f32, soft: f32| {
        1.0 - smoothstep(half - soft, half + soft, (v - at).abs())
    };
    if y <= x && y <= z {
        if d.y < 0.0 {
            let far = 1.0 - (Vec2::new(p.x, p.z).length() / 6.0).min(1.0);
            return Vec3::new(0.20, 0.18, 0.16) * (0.5 + 0.8 * far);
        }
        // The ceiling with three rows of tubes.
        let rows =
            band(p.x, -1.8, 0.09, 0.03) + band(p.x, 0.0, 0.09, 0.03) + band(p.x, 1.8, 0.09, 0.03);
        // (With a gap where one tube ends and the next begins.)
        let along = ((p.z / 1.6).fract().abs() - 0.5).abs() * 2.0;
        let tubes = rows * smoothstep(0.08, 0.14, along);
        return Vec3::new(0.26, 0.25, 0.24) + Vec3::new(1.0, 0.95, 0.84) * 11.0 * tubes;
    }
    let wall = Vec3::new(0.34, 0.31, 0.27) * (0.55 + 0.25 * (p.y + 2.0) / 2.0);
    if x <= z && d.x > 0.0 {
        // The window: four panes, daylight behind them.
        let open = band(p.z, 0.0, 1.9, 0.02) * band(p.y, 0.25, 1.35, 0.02);
        let bars = band(p.z, 0.0, 0.05, 0.02).max(band(p.y, 0.25, 0.05, 0.02));
        let day = Vec3::new(0.78, 0.90, 1.0) * (3.2 + 1.2 * p.y);
        return wall.lerp(day, open * (1.0 - bars));
    }
    wall
}

fn neon(d: Vec3) -> Vec3 {
    let pink = lamp(d, -72.0, 8.0, Vec2::new(0.42, 2.6), 0.08);
    let blue = lamp(d, 70.0, 14.0, Vec2::new(0.55, 2.4), 0.08);
    let back = lamp(d, 176.0, 30.0, Vec2::new(2.0, 0.22), 0.05);
    let top = lamp(d, 0.0, 86.0, Vec2::new(0.45, 0.45), 0.1);
    let night = Vec3::new(0.030, 0.030, 0.055) * (1.0 + 0.6 * d.y);
    // What the lamps throw on the wet ground.
    let shine = smoothstep(0.0, 0.7, -d.y)
        * (Vec3::new(0.10, 0.012, 0.055) * (0.5 - 0.5 * d.x)
            + Vec3::new(0.008, 0.05, 0.11) * (0.5 + 0.5 * d.x));
    night
        + shine
        + Vec3::new(1.0, 0.10, 0.50) * 5.5 * pink
        + Vec3::new(0.10, 0.52, 1.0) * 6.0 * blue
        + Vec3::new(0.75, 0.62, 1.0) * 3.0 * back
        + Vec3::new(1.0, 0.85, 0.7) * 1.0 * top
}

/// `d` turned about the vertical by `degrees`, as the picture is when the environment is turned.
pub fn turned(d: Vec3, degrees: f32) -> Vec3 {
    Quat::from_rotation_y(-degrees.to_radians()) * d
}

/// Towards a light at `azimuth` (degrees round the model, 0 in front of it) and `height` (degrees
/// above the ground).
pub fn from_angles(azimuth: f32, height: f32) -> Vec3 {
    let height = height.to_radians().clamp(-FRAC_PI_2, FRAC_PI_2);
    let (s, c) = azimuth.to_radians().sin_cos();
    Vec3::new(s * height.cos(), height.sin(), c * height.cos())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(l: &Level, x: u32, y: u32) -> Vec3 {
        let t = l.texels[(y * l.width + x) as usize];
        Vec3::from([t[0], t[1], t[2]].map(|b| half::f16::from_bits(b).to_f32()))
    }

    fn sampled(l: &Level, d: Vec3) -> Vec3 {
        let uv = coords(d);
        value(
            l,
            ((uv.x * l.width as f32) as u32).min(l.width - 1),
            ((uv.y * l.height as f32) as u32).min(l.height - 1),
        )
    }

    #[test]
    fn directions_and_texture_coordinates_agree() {
        assert!((direction(Vec2::splat(0.5)) + Vec3::Z).length() < 1e-5);
        assert!((direction(Vec2::new(0.75, 0.5)) - Vec3::X).length() < 1e-5);
        assert!((direction(Vec2::new(0.3, 0.0)) - Vec3::Y).length() < 1e-5);
        for (u, v) in [(0.1, 0.2), (0.6, 0.7), (0.99, 0.4)] {
            let back = coords(direction(Vec2::new(u, v)));
            assert!((back - Vec2::new(u, v)).length() < 1e-4, "{u} {v}: {back}");
        }
        // Turning the picture and turning a direction are the same thing.
        assert!((turned(-Vec3::Z, 90.0) - Vec3::X).length() < 1e-5);
        assert!((from_angles(0.0, 0.0) - Vec3::Z).length() < 1e-5);
        assert!((from_angles(90.0, 0.0) - Vec3::X).length() < 1e-5);
        // Texels cover the whole sphere.
        let p = Panorama::of(64, |_| Vec3::ONE);
        let all: f32 = (0..32).map(|y| p.solid_angle(y) * 64.0).sum();
        assert!((all - 4.0 * PI).abs() < 1e-3);
    }

    #[test]
    fn even_light_stays_even() {
        let e = EnvironmentMap::new(&Panorama::of(256, |_| Vec3::splat(3.0))).expect("map");
        assert_eq!(e.levels.len(), LEVELS);
        assert_eq!((e.levels[0].width, e.levels[0].height), (1024, 512));
        assert!(e.sun.is_none());
        // (Made as bright as the studio.)
        for l in e.levels.iter().chain([&e.matt]) {
            for d in [Vec3::X, Vec3::Y, -Vec3::Y, Vec3::new(0.3, 0.5, -0.8)] {
                let v = sampled(l, d.normalize());
                assert!((v - Vec3::splat(LEVEL)).length() < 0.02, "{d}: {v}");
            }
        }
        let shares: f32 = e.ambient.iter().map(|a| a.w).sum();
        assert!((shares - 1.0).abs() < 1e-3);
        let middle: Vec3 = e.ambient.iter().map(|a| a.truncate() * a.w).sum();
        assert!(middle.length() < 0.1, "from all sides alike: {middle}");
        assert!(
            EnvironmentMap::new(&Panorama {
                width: 0,
                height: 0,
                data: vec![]
            })
            .is_err()
        );
    }

    #[test]
    fn a_sun_becomes_a_light() {
        let at = towards(40.0, 35.0);
        let disc = 1.0f32.to_radians().cos();
        let p = Panorama::of(1024, |d| {
            Vec3::splat(if d.dot(at) > disc { 4000.0 } else { 0.4 })
        });
        let e = EnvironmentMap::new(&p).expect("map");
        let sun = e.sun.expect("a sun");
        assert!(sun.direction.dot(at) > 0.9995, "{}", sun.direction);
        // Its light is what the disc gave, at the picture's new brightness.
        let sky = sampled(&e.levels[0], -at).x;
        let expected = 4000.0 * TAU * (1.0 - disc) * sky / 0.4;
        assert!(
            (sun.color.x / expected - 1.0).abs() < 0.1,
            "{} {expected}",
            sun.color.x
        );
        // The rest has none of it, but a mirror still shows it.
        assert!(sampled(&e.levels[0], at).x > 100.0 * sky);
        for l in &e.levels[1..] {
            assert!((sampled(l, at).x / sky - 1.0).abs() < 0.15);
        }
        // A large lamp is not a sun: it keeps its place in the picture.
        let lamp = Panorama::of(512, |d| {
            Vec3::splat(if d.dot(at) > 0.9 { 9.0 } else { 0.1 })
        });
        let e = EnvironmentMap::new(&lamp).expect("map");
        assert!(e.sun.is_none());
        // The soft shadows come from it.
        let share: f32 = e
            .ambient
            .iter()
            .filter(|a| a.truncate().dot(at) > 0.85)
            .map(|a| a.w)
            .sum();
        assert!(share > 0.7, "{share}");
    }

    #[test]
    fn rougher_surfaces_reflect_it_blurrier() {
        let e = EnvironmentMap::new(&Panorama::of(512, |d| {
            Vec3::splat(if d.x > 0.0 { 1.0 } else { 0.0 })
        }))
        .expect("map");
        // Just past the edge between light and dark, a rough surface sees both sides.
        let dark = Vec3::new(-0.25, 0.0, -0.97).normalize();
        let seen: Vec<f32> = e.levels.iter().map(|l| sampled(l, dark).x).collect();
        assert!(seen[0] < 1e-3 && seen[1] < 0.05, "{seen:?}");
        assert!(seen[3] > seen[1] && seen[5] > seen[3], "{seen:?}");
        assert!(seen[5] > 0.2 && seen[5] < 0.6, "{seen:?}");
        assert!(sampled(&e.matt, Vec3::X).x > 0.95);
        assert!((sampled(&e.matt, Vec3::Y).x - LEVEL).abs() < 0.06);
    }

    /// Writes the built-in environments, one above the other, to the PPM file that
    /// `CADMIUM_ENVIRONMENT_SHEET` names, to look at them.
    #[test]
    fn sheet_of_environments() {
        let Some(file) = std::env::var_os("CADMIUM_ENVIRONMENT_SHEET") else {
            return;
        };
        let mut rows = Vec::new();
        for b in &BUILT_IN {
            let p = Panorama::of(1024, b.light);
            let e = EnvironmentMap::built_in(b.name).expect("made");
            println!("{}: sun {:?}", b.name, e.sun);
            let level = if e.camera_lights {
                1.0
            } else {
                LEVEL / luminance(p.mean()).max(1e-9)
            };
            let level = e.sun.map_or(level, |_| {
                sampled(&e.levels[0], Vec3::Y).x / (b.light)(Vec3::Y).x.max(1e-9)
            });
            let wide = p.scaled(level).resized(512);
            let rgb = |c: &[f32; 3]| {
                c.map(|v| {
                    let v = v / (1.0 + v * 0.35);
                    (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8
                })
            };
            rows.extend(wide.data.iter().flat_map(rgb));
        }
        let head = format!("P6\n512 {}\n255\n", 256 * BUILT_IN.len());
        std::fs::write(file, [head.into_bytes(), rows].concat()).expect("write");
    }

    #[test]
    fn every_built_in_environment_can_be_used() {
        let mut names = std::collections::HashSet::new();
        for b in &BUILT_IN {
            assert!(names.insert(b.name));
            assert!(!b.description.is_empty());
            let e = EnvironmentMap::built_in(b.name).expect("made");
            assert_eq!(e.thumbnail.len(), (THUMBNAIL.0 * THUMBNAIL.1 * 4) as usize);
            // Its picture made by itself is about the same.
            let quick = EnvironmentMap::built_in_thumbnail(b.name).expect("drawn");
            let off: u32 = quick
                .iter()
                .zip(&e.thumbnail)
                .map(|(a, b)| u32::from(a.abs_diff(*b)))
                .sum();
            let off = off as f32 / quick.len() as f32;
            assert!(off < 4.0, "{}: {off}", b.name);
            assert_eq!(e.camera_lights, b.name == STUDIO);
            // The outdoor ones have a sun, the others none.
            assert_eq!(
                e.sun.is_some(),
                matches!(b.name, "Clear Day" | "Sunset"),
                "{}",
                b.name
            );
            for l in e.levels.iter().chain([&e.matt]) {
                assert!(l.texels.iter().flatten().all(|&t| {
                    let v = half::f16::from_bits(t).to_f32();
                    v.is_finite() && v >= 0.0
                }));
            }
            let up = sampled(&e.matt, Vec3::Y).x;
            assert!((0.02..3.0).contains(&up), "{}: {up}", b.name);
        }
        assert!(EnvironmentMap::built_in("no such").is_none());
    }
}
