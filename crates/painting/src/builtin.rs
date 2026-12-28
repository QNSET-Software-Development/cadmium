//! The built-in alphas, drawn by code: no image files, and the same on every machine.
//!
//! Stamps are drawn over `x, y in [-1, 1]` (+x along the stroke when a brush follows it, +y up)
//! and fade out before the unit circle, where a round falloff ends. Textures (see
//! [`BuiltinAlpha::tiles`]) are drawn over `[0, 1)^2` and repeat without a seam: they are meant
//! as grain, but stamp as well.
//!
//! **The first eight never change**: projects from before the others hold strokes painted with
//! them. The rest are frozen too once a release has shipped them.

use crate::alpha::{ALPHA_SIZE, AlphaImage};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

/// What a built-in alpha is a picture of; pickers show them in these groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AlphaKind {
    Shapes,
    Paint,
    Spatter,
    Dirt,
    Damage,
    Cloth,
    Hardware,
    Nature,
    Textures,
}

impl AlphaKind {
    pub const ALL: [AlphaKind; 9] = [
        AlphaKind::Shapes,
        AlphaKind::Paint,
        AlphaKind::Spatter,
        AlphaKind::Dirt,
        AlphaKind::Damage,
        AlphaKind::Cloth,
        AlphaKind::Hardware,
        AlphaKind::Nature,
        AlphaKind::Textures,
    ];

    pub fn label(self) -> &'static str {
        match self {
            AlphaKind::Shapes => "Shapes",
            AlphaKind::Paint => "Paint",
            AlphaKind::Spatter => "Spatter",
            AlphaKind::Dirt => "Dirt",
            AlphaKind::Damage => "Damage",
            AlphaKind::Cloth => "Cloth",
            AlphaKind::Hardware => "Hardware",
            AlphaKind::Nature => "Nature",
            AlphaKind::Textures => "Textures",
        }
    }
}

macro_rules! builtin_alphas {
    ($($name:ident $kind:ident $label:literal,)*) => {
        /// Built-in stamp shapes and textures. The order is part of how the first ones are
        /// drawn (it seeds them): new ones go at the end.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum BuiltinAlpha {
            $($name,)*
        }

        impl BuiltinAlpha {
            pub const ALL: &'static [BuiltinAlpha] = &[$(BuiltinAlpha::$name,)*];

            pub fn label(self) -> &'static str {
                match self {
                    $(BuiltinAlpha::$name => $label,)*
                }
            }

            pub fn kind(self) -> AlphaKind {
                match self {
                    $(BuiltinAlpha::$name => AlphaKind::$kind,)*
                }
            }
        }
    };
}

builtin_alphas! {
    Square Shapes "Square",
    Diamond Shapes "Diamond",
    Star Shapes "Star",
    Splatter Spatter "Splatter",
    Spray Spatter "Spray",
    Grunge Dirt "Grunge",
    Chalk Paint "Chalk",
    Hatch Paint "Hatch",
    // Since December 2026.
    Ring Shapes "Ring",
    Triangle Shapes "Triangle",
    Hexagon Shapes "Hexagon",
    RoundedSquare Shapes "Rounded square",
    Bar Shapes "Bar",
    Cross Shapes "Cross",
    Chevron Shapes "Chevron",
    Bristles Paint "Bristles",
    FlatBristles Paint "Flat bristles",
    DryBrush Paint "Dry brush",
    Fan Paint "Fan",
    Sponge Paint "Sponge",
    Roller Paint "Roller",
    Charcoal Paint "Charcoal",
    Ink Paint "Ink",
    FineSpray Spatter "Fine spray",
    Droplets Spatter "Droplets",
    Speckle Spatter "Speckle",
    Splash Spatter "Splash",
    Cloud Dirt "Cloud",
    Smear Dirt "Smear",
    Stain Dirt "Stain",
    Drip Dirt "Drip",
    Dust Dirt "Dust",
    Fingerprint Dirt "Fingerprint",
    Flakes Dirt "Flakes",
    Scratch Damage "Scratch",
    Scratches Damage "Scratches",
    Crack Damage "Crack",
    Chips Damage "Chips",
    Scuff Damage "Scuff",
    Impact Damage "Impact",
    Stitch Cloth "Stitch",
    CrossStitch Cloth "Cross stitch",
    ZigzagStitch Cloth "Zigzag stitch",
    Zipper Cloth "Zipper",
    Button Cloth "Button",
    Rivet Hardware "Rivet",
    HexBolt Hardware "Hex bolt",
    CrossScrew Hardware "Cross screw",
    SlotScrew Hardware "Slot screw",
    Vent Hardware "Vent",
    Leaf Nature "Leaf",
    Grass Nature "Grass",
    Fur Nature "Fur",
    Feather Nature "Feather",
    Pebbles Nature "Pebbles",
    Paper Textures "Paper",
    Canvas Textures "Canvas",
    Denim Textures "Denim",
    Knit Textures "Knit",
    Leather Textures "Leather",
    Concrete Textures "Concrete",
    WoodGrain Textures "Wood grain",
    BrushedMetal Textures "Brushed metal",
    Stone Textures "Stone",
    Noise Textures "Noise",
    Halftone Textures "Halftone",
    CarbonFibre Textures "Carbon fiber",
    TreadPlate Textures "Tread plate",
    Bricks Textures "Bricks",
    Planks Textures "Planks",
    Tiles Textures "Tiles",
    Cobbles Textures "Cobbles",
    Marble Textures "Marble",
    Hammered Textures "Hammered",
    Corrugated Textures "Corrugated",
    Bark Textures "Bark",
}

impl BuiltinAlpha {
    /// Whether the image repeats without a seam.
    pub fn tiles(self) -> bool {
        self.kind() == AlphaKind::Textures
    }

    fn index(self) -> usize {
        self as usize
    }

    /// The image, drawn on first use.
    pub(crate) fn image(self) -> &'static AlphaImage {
        static IMAGES: [OnceLock<AlphaImage>; BuiltinAlpha::ALL.len()] =
            [const { OnceLock::new() }; BuiltinAlpha::ALL.len()];
        IMAGES[self.index()].get_or_init(|| generate(self))
    }
}

/// Texels a side of a repeating texture drawn for fills and masks.
pub(crate) const TILE_SIDE: u32 = 1024;

impl BuiltinAlpha {
    /// The repeating texture drawn finer than a stamp is, 16 bits a texel ([`TILE_SIDE`] a
    /// side), on first use; `None` for stamps.
    pub(crate) fn tile(self) -> Option<&'static [u16]> {
        static TILES: [OnceLock<Vec<u16>>; BuiltinAlpha::ALL.len()] =
            [const { OnceLock::new() }; BuiltinAlpha::ALL.len()];
        self.tiles().then(|| {
            TILES[self.index()]
                .get_or_init(|| {
                    let side = TILE_SIDE as usize;
                    let mut out = vec![0u16; side * side];
                    let threads =
                        std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
                    let rows = side.div_ceil(threads);
                    std::thread::scope(|scope| {
                        for (k, part) in out.chunks_mut(rows * side).enumerate() {
                            scope.spawn(move || {
                                for (i, texel) in part.iter_mut().enumerate() {
                                    let (x, y) = (i % side, k * rows + i / side);
                                    let at = |t: usize| (t as f32 + 0.5) / side as f32;
                                    let v = tile_value(self, at(x), at(y)).clamp(0.0, 1.0);
                                    *texel = (v * 65535.0).round() as u16;
                                }
                            });
                        }
                    });
                    out
                })
                .as_slice()
        })
    }
}

/// Draws every built-in alpha that has not been drawn yet, on all processors: for a background
/// thread at start-up, so that a picker finds them ready.
pub fn draw_builtin_alphas() {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some(a) =
                    BuiltinAlpha::ALL.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                {
                    a.image();
                }
            });
        }
    });
}

fn splitmix(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A hash of a lattice point, in `[0, 1]`.
fn hash(i: i32, j: i32) -> f32 {
    let mut h = (i as u32).wrapping_mul(0x8da6_b343) ^ (j as u32).wrapping_mul(0xd816_3841);
    h ^= h >> 13;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 16;
    (h & 0xffff) as f32 / 65535.0
}

/// Value noise on an integer lattice with a fixed hash.
fn value_noise(x: f32, y: f32) -> f32 {
    periodic_noise(x, y, i32::MAX, i32::MAX)
}

/// Value noise that repeats every `px` by `py` lattice points.
fn periodic_noise(x: f32, y: f32, px: i32, py: i32) -> f32 {
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - xi as f32, y - yi as f32);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let at = |i: i32, j: i32| {
        if px == i32::MAX {
            hash(i, j)
        } else {
            hash(i.rem_euclid(px), j.rem_euclid(py))
        }
    };
    let top = at(xi, yi) + (at(xi + 1, yi) - at(xi, yi)) * sx;
    let bottom = at(xi, yi + 1) + (at(xi + 1, yi + 1) - at(xi, yi + 1)) * sx;
    top + (bottom - top) * sy
}

fn fbm(x: f32, y: f32) -> f32 {
    let (mut sum, mut amp, mut freq, mut norm) = (0.0, 1.0, 1.0, 0.0);
    for _ in 0..4 {
        sum += amp * value_noise(x * freq, y * freq);
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum / norm
}

/// Fractal noise over the unit square that repeats: `nx` by `ny` features across it, `octaves`
/// deep. `salt` picks another pattern.
fn tiled_fbm(u: f32, v: f32, nx: i32, ny: i32, octaves: u32, salt: i32) -> f32 {
    let (mut sum, mut amp, mut norm) = (0.0, 1.0, 0.0);
    let (mut px, mut py) = (nx, ny);
    for o in 0..octaves {
        // Each octave from its own part of the lattice.
        let shift = salt * 131 + o as i32 * 977;
        let (x, y) = (u * px as f32, v * py as f32);
        let (xi, yi) = (x.floor() as i32, y.floor() as i32);
        let (fx, fy) = (x - xi as f32, y - yi as f32);
        let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
        let at = |i: i32, j: i32| hash(i.rem_euclid(px) + shift, j.rem_euclid(py) - shift);
        let top = at(xi, yi) + (at(xi + 1, yi) - at(xi, yi)) * sx;
        let bottom = at(xi, yi + 1) + (at(xi + 1, yi + 1) - at(xi, yi + 1)) * sx;
        sum += amp * (top + (bottom - top) * sy);
        norm += amp;
        amp *= 0.5;
        px *= 2;
        py *= 2;
    }
    sum / norm
}

/// Distances to the nearest and second nearest of points strewn one to a cell over an `n` by
/// `n` grid that repeats over the unit square (in cells), and a random number of the nearest.
fn cells(u: f32, v: f32, n: i32, salt: i32) -> (f32, f32, f32) {
    let (x, y) = (u * n as f32, v * n as f32);
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let (mut near, mut second, mut id) = (9.0f32, 9.0f32, 0.0);
    for dj in -1..=1 {
        for di in -1..=1 {
            let (i, j) = (xi + di, yi + dj);
            let (wi, wj) = (i.rem_euclid(n) + salt * 71, j.rem_euclid(n) - salt * 37);
            let px = i as f32 + 0.1 + 0.8 * hash(wi, wj);
            let py = j as f32 + 0.1 + 0.8 * hash(wj + 517, wi - 311);
            let d = ((x - px).powi(2) + (y - py).powi(2)).sqrt();
            if d < near {
                second = near;
                near = d;
                id = hash(wi - 97, wj + 193);
            } else if d < second {
                second = d;
            }
        }
    }
    (near, second, id)
}

/// Distance from `(x, y)` to the segment from `a` to `b`, and how far along it (0-1).
fn segment(x: f32, y: f32, a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let t = (((x - a.0) * dx + (y - a.1) * dy) / (dx * dx + dy * dy).max(1e-9)).clamp(0.0, 1.0);
    let (qx, qy) = (a.0 + dx * t - x, a.1 + dy * t - y);
    ((qx * qx + qy * qy).sqrt(), t)
}

/// 1 inside a signed distance (negative inside), 0 outside, with a soft edge `soft` wide.
fn inside(d: f32, soft: f32) -> f32 {
    1.0 - smoothstep(-soft, soft, d)
}

/// Signed distance to a rectangle of half size `(w, h)` with corners rounded by `r`.
fn rounded_box(x: f32, y: f32, w: f32, h: f32, r: f32) -> f32 {
    let (qx, qy) = (x.abs() - w + r, y.abs() - h + r);
    (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - r
}

/// Signed distance to a regular polygon of `n` sides whose sides are `r` from the centre; the
/// first corner is up.
fn polygon(x: f32, y: f32, n: f32, r: f32) -> f32 {
    let step = TAU / n;
    let a = (x.atan2(y) + step * 0.5).rem_euclid(step) - step * 0.5;
    // The corner directions lie at multiples of `step`: the side between two is half way.
    let half = step * 0.5;
    (x * x + y * y).sqrt() * (half - a.abs()).cos() - r
}

/// A point strewn over a disk of radius `reach`.
fn strewn(rng: &mut u64, reach: f32) -> (f32, f32) {
    let (a, d) = (splitmix(rng) * TAU, splitmix(rng).sqrt() * reach);
    (a.cos() * d, a.sin() * d)
}

/// A line from `from` in direction `angle`, `length` long, bending a little at each of its
/// `steps`.
fn wander(
    rng: &mut u64,
    from: (f32, f32),
    mut angle: f32,
    length: f32,
    steps: usize,
    bend: f32,
) -> Vec<(f32, f32)> {
    let mut points = vec![from];
    let (mut x, mut y) = from;
    for _ in 0..steps {
        angle += bend * (2.0 * splitmix(rng) - 1.0);
        let l = length / steps as f32 * (0.6 + 0.8 * splitmix(rng));
        x += angle.cos() * l;
        y += angle.sin() * l;
        points.push((x, y));
    }
    points
}

/// A line: its points, its width at the start and at the end, and its strength.
type Line = (Vec<(f32, f32)>, f32, f32, f32);

/// The strongest of `lines` at `(x, y)`.
fn lines(x: f32, y: f32, lines: &[Line]) -> f32 {
    let mut best = 0.0f32;
    for (points, w0, w1, strength) in lines {
        let n = (points.len() - 1) as f32;
        for (k, pair) in points.windows(2).enumerate() {
            let (d, t) = segment(x, y, pair[0], pair[1]);
            let w = w0 + (w1 - w0) * (k as f32 + t) / n;
            best = best.max(strength * inside(d - w, 0.35 * w + 0.004));
        }
    }
    best
}

/// Draws an alpha, each texel the mean of 2x2 samples of `value`.
fn draw(value: impl Fn(f32, f32) -> f32) -> AlphaImage {
    let s = ALPHA_SIZE as usize;
    let mut data = Vec::with_capacity(s * s);
    for py in 0..s {
        for px in 0..s {
            let mut sum = 0.0;
            for (dx, dy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                let x = (px as f32 + dx) / s as f32 * 2.0 - 1.0;
                let y = 1.0 - (py as f32 + dy) / s as f32 * 2.0;
                sum += value(x, y).clamp(0.0, 1.0);
            }
            data.push((sum * 0.25 * 255.0).round() as u8);
        }
    }
    AlphaImage { data }
}

/// Draws a texture over the unit square (`v` down).
fn texture(value: impl Fn(f32, f32) -> f32) -> AlphaImage {
    draw(|x, y| value(x * 0.5 + 0.5, 0.5 - y * 0.5))
}

/// Fades a stamp out towards the unit circle.
fn disk(x: f32, y: f32) -> f32 {
    1.0 - smoothstep(0.8, 1.0, (x * x + y * y).sqrt())
}

pub(crate) fn generate(kind: BuiltinAlpha) -> AlphaImage {
    use BuiltinAlpha as A;
    let mut rng = 0xb0b0_0000 + kind.index() as u64;
    let r = &mut rng;
    match kind {
        A::Square
        | A::Diamond
        | A::Star
        | A::Splatter
        | A::Spray
        | A::Grunge
        | A::Chalk
        | A::Hatch => first_eight(kind),

        // Shapes.
        A::Ring => draw(|x, y| inside(((x * x + y * y).sqrt() - 0.76).abs() - 0.13, 0.03)),
        A::Triangle => draw(|x, y| inside(polygon(x, y + 0.12, 3.0, 0.46), 0.03)),
        A::Hexagon => draw(|x, y| inside(polygon(x, y, 6.0, 0.78), 0.03)),
        A::RoundedSquare => draw(|x, y| inside(rounded_box(x, y, 0.68, 0.68, 0.25), 0.03)),
        A::Bar => draw(|x, y| inside(rounded_box(x, y, 0.9, 0.24, 0.05), 0.03)),
        A::Cross => draw(|x, y| {
            let d = rounded_box(x, y, 0.86, 0.26, 0.04).min(rounded_box(x, y, 0.26, 0.86, 0.04));
            inside(d, 0.03)
        }),
        A::Chevron => draw(|x, y| {
            let (d, _) = segment(x, y.abs(), (0.52, 0.0), (-0.28, 0.72));
            inside(d - 0.17, 0.03)
        }),

        // Paint. Bristles are dots that leave lines as they are dragged along x.
        A::Bristles => {
            let hairs: Vec<_> = (0..150)
                .map(|_| {
                    let (x, y) = strewn(r, 0.86);
                    (x, y, 0.018 + 0.035 * splitmix(r), 0.35 + 0.65 * splitmix(r))
                })
                .collect();
            draw(|x, y| dots(x, y, &hairs))
        }
        A::FlatBristles => {
            // A row of hairs across the stroke, thin along it.
            let hairs: Vec<_> = (0..64)
                .map(|k| {
                    let y = -0.9 + 1.8 * (k as f32 + 0.8 * splitmix(r)) / 64.0;
                    let x = 0.16 * (2.0 * splitmix(r) - 1.0);
                    let wide = 0.10 + 0.14 * splitmix(r);
                    (
                        x,
                        y,
                        wide,
                        0.012 + 0.014 * splitmix(r),
                        0.3 + 0.7 * splitmix(r),
                    )
                })
                .collect();
            draw(|x, y| {
                hairs
                    .iter()
                    .map(|&(cx, cy, w, h, s)| {
                        let d = (((x - cx) / w).powi(2) + ((y - cy) / h).powi(2)).sqrt();
                        s * (1.0 - smoothstep(0.5, 1.0, d))
                    })
                    .fold(0.0, f32::max)
            })
        }
        A::DryBrush => draw(|x, y| {
            // Streaks along x, broken up, over a soft slab.
            let streak = fbm(x * 1.6 + 3.1, y * 26.0 + 9.0);
            let broken = fbm(x * 7.0 - 2.0, y * 30.0 + 4.0);
            let body = inside(rounded_box(x, y, 0.72, 0.78, 0.3), 0.22);
            smoothstep(0.42, 0.64, 0.65 * streak + 0.35 * broken) * body
        }),
        A::Fan => {
            // Hairs spread from a point behind the stamp.
            let hairs: Vec<_> = (0..58)
                .map(|k| {
                    let a = -0.72 + 1.44 * (k as f32 + 0.7 * splitmix(r)) / 58.0;
                    let (from, to) = (0.62 + 0.3 * splitmix(r), 1.42 + 0.16 * splitmix(r));
                    let p = |d: f32| (d * a.cos() - 0.98, d * a.sin() * 0.92);
                    let w = 0.007 + 0.013 * splitmix(r);
                    (vec![p(from), p(to)], w * 0.6, w, 0.4 + 0.6 * splitmix(r))
                })
                .collect();
            draw(|x, y| lines(x, y, &hairs))
        }
        A::Sponge => draw(|x, y| {
            let (near, second, id) = cells(x * 0.5 + 0.5, y * 0.5 + 0.5, 9, 3);
            let pores = smoothstep(0.22, 0.42, near) * smoothstep(0.02, 0.16, second - near + 0.08);
            let edge = (x * x + y * y).sqrt() + 0.35 * (fbm(x * 2.4 + 5.0, y * 2.4) - 0.5);
            let body = 1.0 - smoothstep(0.66, 0.84, edge);
            pores * body * (0.65 + 0.35 * id) * smoothstep(0.25, 0.5, fbm(x * 9.0, y * 9.0 + 3.0))
        }),
        A::Roller => draw(|x, y| {
            let body = inside(rounded_box(x, y, 0.5, 0.84, 0.06), 0.05);
            let stipple = fbm(x * 13.0 + 1.0, y * 13.0 + 8.0);
            let worn = fbm(x * 2.2 + 4.0, y * 2.2 - 6.0);
            body * smoothstep(0.30, 0.52, 0.72 * stipple + 0.4 * worn)
        }),
        A::Charcoal => draw(|x, y| {
            let tooth = fbm(x * 15.0 + 2.0, y * 15.0 - 7.0);
            let press = fbm(x * 3.0 - 1.0, y * 3.0 + 2.0);
            let round = 1.0 - smoothstep(0.35, 0.95, (x * x + y * y).sqrt());
            round * smoothstep(0.40, 0.60, tooth * 0.75 + press * 0.3)
        }),
        A::Ink => draw(|x, y| {
            let a = y.atan2(x);
            let wobble = fbm(a.cos() * 2.0 + 3.0, a.sin() * 2.0 + 7.0) - 0.5;
            let edge = 0.74 + 0.22 * wobble + 0.03 * (fbm(a.cos() * 9.0, a.sin() * 9.0) - 0.5);
            let d = (x * x + y * y).sqrt() - edge;
            // Darker where the ink gathered at the rim.
            inside(d, 0.02) * (0.82 + 0.18 * smoothstep(-0.16, -0.02, d))
        }),

        // Spatter.
        A::FineSpray => {
            let dots_: Vec<_> = (0..900)
                .map(|_| {
                    // Denser towards the middle.
                    let (a, d) = (splitmix(r) * TAU, splitmix(r).powf(0.8) * 0.95);
                    let size = 0.006 + 0.012 * splitmix(r).powi(2);
                    (a.cos() * d, a.sin() * d, size, 0.4 + 0.6 * splitmix(r))
                })
                .collect();
            draw_dots(&dots_)
        }
        A::Droplets => {
            let mut drops: Vec<(f32, f32, f32, f32)> = Vec::new();
            for _ in 0..400 {
                let (x, y) = strewn(r, 0.82);
                let size = 0.02 + 0.13 * splitmix(r).powi(3);
                // Drops keep clear of each other.
                if drops
                    .iter()
                    .all(|d| ((d.0 - x).powi(2) + (d.1 - y).powi(2)).sqrt() > d.2 + size + 0.02)
                {
                    drops.push((x, y, size, 1.0));
                }
            }
            draw(|x, y| {
                drops
                    .iter()
                    .map(|&(cx, cy, rad, _)| {
                        let (dx, dy) = (x - cx, (y - cy) * 0.94);
                        inside((dx * dx + dy * dy).sqrt() - rad, 0.012)
                    })
                    .fold(0.0, f32::max)
            })
        }
        A::Speckle => {
            let dots_: Vec<_> = (0..70)
                .map(|_| {
                    let (x, y) = strewn(r, 0.9);
                    (
                        x,
                        y,
                        0.012 + 0.03 * splitmix(r).powi(2),
                        0.6 + 0.4 * splitmix(r),
                    )
                })
                .collect();
            draw_dots(&dots_)
        }
        A::Splash => {
            // A blot with thrown arms, some long and thin, and drops that flew off.
            let arms: Vec<_> = (0..13)
                .map(|k| {
                    let a = TAU * (k as f32 + 0.9 * splitmix(r)) / 13.0;
                    let far = 0.40 + 0.40 * splitmix(r).powi(2);
                    (
                        a,
                        far,
                        0.05 + 0.10 * splitmix(r),
                        0.018 + 0.05 * splitmix(r).powi(2),
                    )
                })
                .collect();
            let drops: Vec<_> = (0..34)
                .map(|_| {
                    let (a, d) = (splitmix(r) * TAU, 0.46 + 0.46 * splitmix(r));
                    let size = 0.008 + 0.045 * splitmix(r).powi(3);
                    (a.cos() * d, a.sin() * d, size, 1.0)
                })
                .collect();
            draw(|x, y| {
                let a = y.atan2(x);
                let wobble = fbm(a.cos() * 2.5 + 1.0, a.sin() * 2.5 + 2.0) - 0.5;
                let mut v = inside((x * x + y * y).sqrt() - 0.34 - 0.34 * wobble, 0.015);
                for &(a, far, base, drop) in &arms {
                    let tip = (a.cos() * far, a.sin() * far);
                    let (d, t) = segment(x, y, (0.0, 0.0), tip);
                    v = v.max(inside(d - (base * (1.0 - t).powf(1.5) + drop * 0.35), 0.01));
                    let d = ((x - tip.0).powi(2) + (y - tip.1).powi(2)).sqrt();
                    v = v.max(inside(d - drop, 0.01));
                }
                v.max(dots(x, y, &drops))
            })
        }

        // Dirt.
        A::Cloud => draw(|x, y| {
            let round = 1.0 - smoothstep(0.15, 0.95, (x * x + y * y).sqrt());
            let puff = smoothstep(0.25, 0.75, fbm(x * 2.6 + 11.0, y * 2.6 + 5.0));
            round * (0.25 + 0.75 * puff)
        }),
        A::Smear => draw(|x, y| {
            // Dragged along x, thin at its end.
            let t = x * 0.5 + 0.5;
            let half = 0.62 * (1.0 - 0.55 * t) + 0.18 * (fbm(x * 3.0, y * 2.0 + 4.0) - 0.5);
            let body = inside(y.abs() - half, 0.16) * smoothstep(-0.95, -0.6, x);
            let streak = smoothstep(0.28, 0.68, fbm(x * 1.2 + 5.0, y * 15.0 - 3.0));
            body * (1.0 - smoothstep(0.1, 0.95, t * (1.25 - 0.4 * streak))) * (0.35 + 0.65 * streak)
        }),
        A::Stain => draw(|x, y| {
            // What a drop leaves when it dries: a dark rim around a pale middle.
            let edge = 0.72 + 0.26 * (fbm(x * 1.7 + 8.0, y * 1.7 + 1.0) - 0.5);
            let d = (x * x + y * y).sqrt() - edge;
            let rim = smoothstep(-0.10, -0.015, d) * inside(d, 0.018);
            let middle = inside(d, 0.02) * (0.16 + 0.22 * fbm(x * 5.0 + 3.0, y * 5.0));
            let inner = 0.4 * inside(((d + 0.26).abs()) - 0.012, 0.02);
            rim.max(middle).max(inner * inside(d, 0.02))
        }),
        A::Drip => {
            let runs: Vec<_> = (0..5)
                .map(|k| {
                    let x = -0.56 + 0.28 * k as f32 + 0.08 * (2.0 * splitmix(r) - 1.0);
                    let end = 0.30 - 0.98 * splitmix(r);
                    (x, end, 0.03 + 0.035 * splitmix(r))
                })
                .collect();
            draw(|x, y| {
                let top = 0.62 + 0.1 * (fbm(x * 3.0 + 2.0, 1.0) - 0.5);
                let mut v = inside(rounded_box(x, y - top, 0.66, 0.12, 0.11), 0.03);
                for &(cx, end, w) in &runs {
                    let sway = cx + 0.03 * (fbm(y * 2.5 + cx * 9.0, 3.0) - 0.5);
                    let (d, t) = segment(x, y, (sway, 0.6), (sway, end));
                    v = v.max(inside(d - w * (0.7 + 0.3 * (1.0 - t)), 0.018));
                    // The drop hanging at the end.
                    let d = ((x - sway).powi(2) + ((y - end) * 0.72).powi(2)).sqrt();
                    v = v.max(inside(d - w * 1.35, 0.018));
                }
                v
            })
        }
        A::Dust => draw(|x, y| {
            let round = 1.0 - smoothstep(0.2, 0.95, (x * x + y * y).sqrt());
            let motes = smoothstep(0.58, 0.80, fbm(x * 22.0 + 6.0, y * 22.0 + 2.0));
            let haze = fbm(x * 4.0 - 3.0, y * 4.0 + 8.0);
            round * (0.55 * motes + 0.45 * smoothstep(0.3, 0.8, haze))
        }),
        A::Fingerprint => draw(|x, y| {
            // Ridges around a loop, bent by noise.
            let (px, py) = (x / 0.66, y / 0.88);
            let bend = 0.5 * (fbm(x * 1.6 + 2.0, y * 1.6 + 9.0) - 0.5);
            let loop_ = ((px * 1.1).powi(2) + (py * 0.75 + 0.18).powi(2)).sqrt()
                + 0.18 * (1.0 - py) * px.abs()
                + bend;
            let ridges = 0.5 + 0.5 * (loop_ * 11.0 * PI).sin();
            let body = 1.0 - smoothstep(0.78, 1.0, (px * px + py * py).sqrt());
            let pressed = smoothstep(0.22, 0.5, fbm(x * 3.0 + 7.0, y * 3.0 - 4.0));
            let pores = smoothstep(0.2, 0.45, fbm(x * 18.0, y * 18.0));
            smoothstep(0.42, 0.72, ridges) * body * (0.3 + 0.7 * pressed) * (0.5 + 0.5 * pores)
        }),
        A::Flakes => draw(|x, y| {
            // Loose plates, some of them gone.
            let warp = 0.05 * (fbm(x * 5.0, y * 5.0 + 1.0) - 0.5);
            let (near, second, id) = cells(x * 0.5 + 0.5 + warp, y * 0.5 + 0.5 - warp, 7, 5);
            let plate = smoothstep(0.03, 0.11, second - near);
            let there = if id > 0.42 {
                0.55 + 0.45 * hash((id * 1e4) as i32, 3)
            } else {
                0.0
            };
            plate * there * (1.0 - smoothstep(0.72, 0.92, (x * x + y * y).sqrt() + 2.0 * warp))
        }),

        // Damage.
        A::Scratch => {
            let line = wander(r, (-0.88, -0.05), 0.04, 1.76, 9, 0.05);
            let all = vec![(line, 0.012, 0.03, 1.0)];
            draw(|x, y| {
                let ends = smoothstep(-0.92, -0.45, x) * (1.0 - smoothstep(0.7, 0.92, x));
                lines(x, y, &all)
                    * (0.25 + 0.75 * ends)
                    * disk(x, y)
                    * (0.7 + 0.3 * fbm(x * 12.0, y * 12.0))
            })
        }
        A::Scratches => {
            let all: Vec<_> = (0..26)
                .map(|_| {
                    let from = strewn(r, 0.72);
                    let angle = 0.5 * (2.0 * splitmix(r) - 1.0)
                        + if splitmix(r) > 0.82 { 1.3 } else { 0.0 };
                    let length = 0.2 + 0.7 * splitmix(r);
                    let from = (from.0 - angle.cos() * length * 0.5, from.1);
                    let w = 0.003 + 0.007 * splitmix(r).powi(2);
                    let line = wander(r, from, angle, length, 4, 0.05);
                    (line, w * 0.5, w, 0.35 + 0.65 * splitmix(r))
                })
                .collect();
            draw(|x, y| lines(x, y, &all) * disk(x, y))
        }
        A::Crack => {
            // One crack across, jagged but keeping its way, with branches leaving it.
            let mut main = vec![(-0.92, 0.10)];
            for k in 1..=18 {
                let x = -0.92 + 1.84 * k as f32 / 18.0 + 0.04 * (2.0 * splitmix(r) - 1.0);
                let y = main[k - 1].1 * 0.72 + 0.20 * (2.0 * splitmix(r) - 1.0);
                main.push((x, y));
            }
            let mut all = vec![(main.clone(), 0.024, 0.010, 1.0)];
            for (n, k) in [3, 5, 8, 10, 13, 15].into_iter().enumerate() {
                let side = if n % 2 == 0 { 1.0 } else { -1.0 };
                let angle = side * (0.7 + 0.5 * splitmix(r));
                let length = 0.35 + 0.4 * splitmix(r);
                let branch = wander(r, main[k], angle, length, 7, 0.55);
                let turn = angle - side * (0.8 + 0.4 * splitmix(r));
                let twig = wander(r, branch[3], turn, length * 0.55, 5, 0.5);
                all.push((twig, 0.008, 0.002, 0.95));
                all.push((branch, 0.015, 0.003, 1.0));
            }
            draw(|x, y| {
                let j = 0.02 * (fbm(x * 14.0, y * 14.0 + 2.0) - 0.5);
                lines(x + j, y - j, &all) * disk(x, y)
            })
        }
        A::Chips => {
            // Flat-edged bites of paint gone.
            let chips: Vec<_> = (0..11)
                .map(|_| {
                    let (x, y) = strewn(r, 0.66);
                    let size = 0.07 + 0.2 * splitmix(r).powi(2);
                    (
                        x,
                        y,
                        size,
                        splitmix(r) * TAU,
                        4.0 + (3.0 * splitmix(r)).floor(),
                    )
                })
                .collect();
            draw(|x, y| {
                let j = 0.10 * (fbm(x * 6.0 + 1.0, y * 6.0) - 0.5);
                chips
                    .iter()
                    .map(|&(cx, cy, size, turn, sides)| {
                        let (s, c) = turn.sin_cos();
                        let (dx, dy) = (x - cx + j, y - cy - j);
                        let (px, py) = (dx * c + dy * s, (dy * c - dx * s) * 1.45);
                        inside(polygon(px, py, sides, size), 0.012)
                    })
                    .fold(0.0, f32::max)
            })
        }
        A::Scuff => draw(|x, y| {
            let body = 1.0 - smoothstep(0.3, 0.95, (x * x * 0.9 + y * y * 2.2).sqrt());
            let rub = fbm(x * 2.0 + 9.0, y * 34.0 + 1.0);
            let skip = fbm(x * 8.0 + 2.0, y * 8.0 - 5.0);
            body * smoothstep(0.50, 0.72, rub * 0.8 + skip * 0.35)
        }),
        A::Impact => {
            // A dent with cracks running out of it.
            let all: Vec<_> = (0..11)
                .map(|k| {
                    let a = TAU * (k as f32 + 0.6 * splitmix(r)) / 11.0;
                    let from = (a.cos() * 0.2, a.sin() * 0.2);
                    let length = 0.3 + 0.42 * splitmix(r);
                    let line = wander(r, from, a, length, 6, 0.45);
                    (line, 0.016, 0.003, 0.95)
                })
                .collect();
            draw(|x, y| {
                let d = (x * x + y * y).sqrt() + 0.09 * (fbm(x * 7.0, y * 7.0) - 0.5);
                let dent = inside(d - 0.2, 0.03);
                let rim = 0.5 * inside((d - 0.29).abs() - 0.03, 0.05);
                dent.max(rim).max(lines(x, y, &all)) * disk(x, y)
            })
        }

        // Cloth: along x.
        A::Stitch => draw(|x, y| thread(x, y, 0.66, 0.17)),
        A::CrossStitch => draw(|x, y| {
            let turn = |a: f32| (x * a.cos() + y * a.sin(), y * a.cos() - x * a.sin());
            let (a, b) = (turn(PI / 4.0), turn(-PI / 4.0));
            let (over, under) = (thread(a.0, a.1, 0.72, 0.13), thread(b.0, b.1, 0.72, 0.13));
            // The upper thread's edge shades the lower one.
            let shade = 1.0 - 0.7 * inside(a.1.abs() - 0.19, 0.04) * inside(a.0.abs() - 0.8, 0.05);
            over.max(under * shade)
        }),
        A::ZigzagStitch => draw(|x, y| {
            let points: [(f32, f32); 5] = [
                (-0.8, -0.42),
                (-0.4, 0.42),
                (0.0, -0.42),
                (0.4, 0.42),
                (0.8, -0.42),
            ];
            points
                .windows(2)
                .map(|p| {
                    let (cx, cy) = ((p[0].0 + p[1].0) * 0.5, (p[0].1 + p[1].1) * 0.5);
                    let (dx, dy) = (p[1].0 - p[0].0, p[1].1 - p[0].1);
                    let l = (dx * dx + dy * dy).sqrt();
                    let (c, s) = (dx / l, dy / l);
                    let (qx, qy) = (x - cx, y - cy);
                    thread(qx * c + qy * s, qy * c - qx * s, l * 0.5 - 0.02, 0.075)
                })
                .fold(0.0, f32::max)
        }),
        A::Zipper => draw(|x, y| {
            // Teeth from both sides, meeting in the middle; follow the stroke to close it.
            let tooth = |cx: f32, side: f32| {
                let (px, py) = (x - cx, y * side + 0.10);
                let shank = rounded_box(px, py - 0.40, 0.085, 0.26, 0.03);
                let head = rounded_box(px, py - 0.10, 0.12, 0.12, 0.07);
                let d = shank.min(head);
                inside(d, 0.015) * (0.72 + 0.28 * smoothstep(0.0, -0.06, d))
            };
            let tape = 0.30 * inside(rounded_box(x, y.abs() - 0.60, 0.62, 0.09, 0.02), 0.02);
            let mut v = tape;
            for k in 0..3 {
                v = v.max(tooth(-0.50 + 0.40 * k as f32, 1.0));
                v = v.max(tooth(-0.30 + 0.40 * k as f32, -1.0));
            }
            v
        }),
        A::Button => draw(|x, y| {
            let d = (x * x + y * y).sqrt();
            let body = inside(d - 0.84, 0.02);
            let rim = smoothstep(0.58, 0.66, d);
            let holes = [(0.17, 0.17), (-0.17, 0.17), (0.17, -0.17), (-0.17, -0.17)]
                .iter()
                .map(|h| {
                    inside(
                        ((x - h.0).powi(2) + (y - h.1).powi(2)).sqrt() - 0.085,
                        0.015,
                    )
                })
                .fold(0.0, f32::max);
            body * (0.62 + 0.38 * rim) * (1.0 - holes)
        }),

        // Hardware: lighter is higher, for painting height.
        A::Rivet => draw(|x, y| {
            let d = (x * x + y * y).sqrt();
            dome(d / 0.82) * inside(d - 0.84, 0.02)
        }),
        A::HexBolt => draw(|x, y| {
            let d = (x * x + y * y).sqrt();
            let washer = 0.42 * inside(d - 0.88, 0.02);
            let head = polygon(x, y, 6.0, 0.60);
            // Chamfered corners, and a ring stamped into the top.
            let top = 1.0 - 0.35 * smoothstep(0.54, 0.70, d);
            let mark = 0.12 * inside((d - 0.42).abs() - 0.015, 0.02);
            washer.max(inside(head, 0.02) * (top - mark))
        }),
        A::CrossScrew => draw(|x, y| {
            let d = (x * x + y * y).sqrt();
            let slot =
                rounded_box(x, y, 0.42, 0.095, 0.03).min(rounded_box(x, y, 0.095, 0.42, 0.03));
            let head = (0.45 + 0.55 * dome(d / 0.9)) * inside(d - 0.84, 0.02);
            head * (1.0 - 0.92 * inside(slot, 0.025))
        }),
        A::SlotScrew => draw(|x, y| {
            let d = (x * x + y * y).sqrt();
            let head = (0.45 + 0.55 * dome(d / 0.9)) * inside(d - 0.84, 0.02);
            head * (1.0 - 0.92 * inside(y.abs() - 0.085, 0.02))
        }),
        A::Vent => draw(|x, y| {
            let mut v = 0.0f32;
            for k in -2i16..=2 {
                let cy = f32::from(k) * 0.30;
                let half = (0.92f32.powi(2) - (cy.abs() + 0.08f32).powi(2))
                    .max(0.0)
                    .sqrt()
                    * 0.92;
                v = v.max(inside(rounded_box(x, y - cy, half, 0.082, 0.08), 0.018));
            }
            v
        }),

        // Nature.
        A::Leaf => draw(|x, y| {
            // Stem at the left, tip at the right.
            let t = ((x + 0.72) / 1.56).clamp(0.0, 1.0);
            let half = 0.47 * (PI * t.powf(0.8)).sin().max(0.0).powf(0.85);
            let blade = inside(y.abs() - half, 0.02) * inside((x - 0.06).abs() - 0.80, 0.02);
            let vein = y.abs() - 0.012 * (1.4 - t);
            let side = ((x + 0.72 - y.abs() * 0.9) * 6.5).rem_euclid(1.0);
            let ribs =
                inside((side - 0.5).abs() * 0.15 - 0.012, 0.012) * smoothstep(0.02, 0.06, y.abs());
            let stem = inside(rounded_box(x + 0.80, y, 0.12, 0.016, 0.01), 0.012);
            let shade = 0.78 + 0.22 * fbm(x * 6.0, y * 6.0);
            (blade * shade * (1.0 - 0.75 * inside(vein, 0.01)) * (1.0 - 0.4 * ribs)).max(stem)
        }),
        A::Grass => {
            let blades: Vec<_> = (0..17)
                .map(|k| {
                    let x = -0.5 + 1.0 * (k as f32 + 0.8 * splitmix(r)) / 17.0;
                    let lean = 0.9 * (splitmix(r) - 0.5) + x * 0.7;
                    let tall = 0.75 + 0.75 * splitmix(r);
                    let p = |t: f32| (x + lean * t * t * 0.62, -0.74 + tall * t * (1.0 - 0.12 * t));
                    let line: Vec<_> = (0..=8).map(|i| p(i as f32 / 8.0)).collect();
                    let w = 0.018 + 0.016 * splitmix(r);
                    (line, w, 0.002, 0.45 + 0.55 * splitmix(r))
                })
                .collect();
            draw(|x, y| lines(x, y, &blades) * disk(x * 0.9, y * 0.9))
        }
        A::Fur => {
            let hairs: Vec<_> = (0..70)
                .map(|_| {
                    let from = strewn(r, 0.6);
                    let angle = 0.35 * (2.0 * splitmix(r) - 1.0);
                    let length = 0.35 + 0.35 * splitmix(r);
                    let from = (from.0 - length * 0.5, from.1);
                    let curl = 0.9 * (splitmix(r) - 0.5);
                    let line: Vec<_> = (0..=5)
                        .map(|i| {
                            let t = i as f32 / 5.0;
                            let a = angle + curl * t;
                            (from.0 + a.cos() * length * t, from.1 + a.sin() * length * t)
                        })
                        .collect();
                    (
                        line,
                        0.010 + 0.006 * splitmix(r),
                        0.001,
                        0.3 + 0.7 * splitmix(r),
                    )
                })
                .collect();
            draw(|x, y| lines(x, y, &hairs) * disk(x, y))
        }
        A::Feather => draw(|x, y| {
            let t = ((x + 0.8) / 1.65).clamp(0.0, 1.0);
            let mid = 0.06 * (t * 2.4).sin();
            let dy = y - mid;
            let half =
                0.34 * smoothstep(0.04, 0.35, t) * (1.0 - smoothstep(0.72, 1.0, t)).powf(0.7);
            // Barbs leave the shaft forwards; here and there they part.
            let along = x - dy.abs() * 0.95;
            let barbs = 0.62 + 0.38 * (0.5 + 0.5 * (along * 92.0).sin());
            let parted = smoothstep(0.16, 0.24, fbm(along * 4.2 + 9.0, dy.signum() * 3.0));
            let vane = inside(
                dy.abs() - half * (0.86 + 0.14 * hash((along * 46.0) as i32, 7)),
                0.02,
            );
            let shaft =
                inside(dy.abs() - 0.014 * (1.25 - t), 0.008) * inside((x).abs() - 0.86, 0.02);
            (vane * barbs * parted * inside(x.abs() - 0.9, 0.04)).max(shaft)
        }),
        A::Pebbles => draw(|x, y| {
            let (near, second, id) = cells(x * 0.5 + 0.5, y * 0.5 + 0.5, 6, 9);
            let gap = second - near;
            let stone = smoothstep(0.05, 0.13, gap) * (0.55 + 0.45 * smoothstep(0.05, 0.5, gap));
            let edge = (x * x + y * y).sqrt() + 0.12 * (id - 0.5);
            stone * (0.7 + 0.3 * id) * (1.0 - smoothstep(0.74, 0.86, edge))
        }),

        // Textures: over the unit square, repeating.
        A::Paper
        | A::Canvas
        | A::Denim
        | A::Knit
        | A::Leather
        | A::Concrete
        | A::WoodGrain
        | A::BrushedMetal
        | A::Stone
        | A::Noise
        | A::Halftone
        | A::CarbonFibre
        | A::TreadPlate
        | A::Bricks
        | A::Planks
        | A::Tiles
        | A::Cobbles
        | A::Marble
        | A::Hammered
        | A::Corrugated
        | A::Bark => texture(|u, v| tile_value(kind, u, v)),
    }
}

/// The repeating texture `kind` at a place in the unit square (`v` down), at any size.
fn tile_value(kind: BuiltinAlpha, u: f32, v: f32) -> f32 {
    use BuiltinAlpha as A;
    match kind {
        A::Paper => {
            let tooth = tiled_fbm(u, v, 40, 40, 3, 1);
            let pulp = tiled_fbm(u, v, 7, 7, 3, 2);
            smoothstep(0.26, 0.66, 0.72 * tooth + 0.28 * pulp)
        }
        A::Canvas => {
            // Plain weave: over one, under one, the threads a little uneven.
            const N: f32 = 24.0;
            let wob = 0.10 * (tiled_fbm(u, v, 8, 8, 2, 3) - 0.5);
            weave(u * N + wob, v * N - wob, |i, j| (i + j).rem_euclid(2) == 0)
                * (0.8 + 0.2 * tiled_fbm(u, v, 48, 48, 2, 4))
        }
        A::Denim => {
            // Twill: over two, under one, one thread further on every row.
            const N: f32 = 30.0;
            weave(u * N, v * N, |i, j| (i + j).rem_euclid(3) != 0)
                * (0.7 + 0.3 * tiled_fbm(u, v, 30, 60, 2, 5))
        }
        A::Knit => {
            // Columns of V-shaped loops.
            const N: f32 = 8.0;
            let x = (u * N).rem_euclid(1.0) - 0.5;
            let row = v * N * 1.0 - x.abs() * 0.95;
            let y = row.rem_euclid(1.0) - 0.5;
            let across = 1.0 - smoothstep(0.30, 0.50, y.abs());
            let side = smoothstep(0.02, 0.10, x.abs()) * (1.0 - smoothstep(0.40, 0.50, x.abs()));
            let round = (1.0 - (y / 0.5).powi(2)).max(0.0).sqrt();
            let fibre = 0.75 + 0.25 * tiled_fbm(u, v, 64, 32, 2, 6);
            across * side * (0.45 + 0.55 * round) * fibre
        }
        A::Leather => {
            let warp = 0.02 * (tiled_fbm(u, v, 6, 6, 3, 7) - 0.5);
            let (n0, s0, id) = cells(u + warp, v - warp, 15, 11);
            let (n1, s1, _) = cells(u - warp, v + warp, 34, 12);
            let folds = smoothstep(0.03, 0.26, s0 - n0);
            let fine = smoothstep(0.0, 0.3, s1 - n1);
            folds * (0.55 + 0.25 * fine + 0.2 * id)
        }
        A::Concrete => {
            let rough = tiled_fbm(u, v, 9, 9, 5, 8);
            let grit = tiled_fbm(u, v, 60, 60, 2, 9);
            let (near, _, id) = cells(u, v, 13, 13);
            let pit = if id > 0.72 {
                smoothstep(0.07, 0.17, near)
            } else {
                1.0
            };
            smoothstep(0.22, 0.72, 0.65 * rough + 0.35 * grit) * pit
        }
        A::WoodGrain => {
            // Rings cut lengthwise: lines along u that part around a knot's worth of noise.
            let bend = tiled_fbm(u, v, 2, 5, 3, 14);
            let rings = 0.5 + 0.5 * (TAU * (v * 11.0 + 2.6 * bend)).sin();
            let pores = tiled_fbm(u, v, 5, 110, 2, 15);
            smoothstep(0.1, 0.95, rings) * 0.62 + 0.38 * smoothstep(0.3, 0.6, pores)
        }
        A::BrushedMetal => {
            let fine = tiled_fbm(u, v, 2, 128, 2, 16);
            let coarse = tiled_fbm(u, v, 3, 36, 2, 17);
            smoothstep(0.24, 0.76, 0.65 * fine + 0.35 * coarse)
        }
        A::Stone => {
            let warp = 0.045 * (tiled_fbm(u, v, 7, 7, 3, 18) - 0.5);
            let (near, second, id) = cells(u + warp, v - warp, 6, 19);
            let face = smoothstep(0.02, 0.12, second - near);
            face * (0.45 + 0.25 * id + 0.3 * tiled_fbm(u, v, 18, 18, 4, 20))
        }
        A::Noise => {
            let i = |t: f32| (t * 128.0) as i32;
            0.15 + 0.85 * hash(i(u) + 4001, i(v) - 2003)
        }
        A::Halftone => {
            // Dots on the diagonal.
            const N: f32 = 12.0;
            let (a, b) = ((u + v) * N, (u - v) * N);
            let (x, y) = (a.rem_euclid(1.0) - 0.5, b.rem_euclid(1.0) - 0.5);
            inside((x * x + y * y).sqrt() - 0.33, 0.06)
        }
        A::CarbonFibre => {
            const N: f32 = 16.0;
            let (x, y) = (u * N, v * N);
            let (i, j) = (x.floor() as i32, y.floor() as i32);
            // 2x2 twill of flat tows, with fibres along each.
            let over = (i + j).rem_euclid(4) < 2;
            let (across, along) = if over {
                (y.rem_euclid(1.0), u)
            } else {
                (x.rem_euclid(1.0), v)
            };
            let fibre = 0.8 + 0.2 * (across * TAU * 5.0).sin();
            let sheen = 0.5 + 0.5 * (PI * across).sin();
            let _ = along;
            (if over { 0.95 } else { 0.42 }) * fibre * sheen
        }
        A::TreadPlate => {
            // Raised bars, turned a quarter from one to the next.
            const N: f32 = 6.0;
            let (x, y) = (u * N, v * N);
            let (i, j) = (x.floor() as i32, y.floor() as i32);
            let (px, py) = (x.rem_euclid(1.0) - 0.5, y.rem_euclid(1.0) - 0.5);
            let side = if (i + j).rem_euclid(2) == 0 {
                1.0
            } else {
                -1.0
            };
            let c = std::f32::consts::FRAC_1_SQRT_2;
            let (a, b) = ((px + side * py) * c, (py - side * px) * c);
            let d = ((a / 0.40).powi(2) + (b / 0.13).powi(2)).sqrt() - 1.0;
            0.12 + 0.88 * inside(d, 0.16)
        }
        A::Bricks => {
            // Eight courses of four, each shifted half a brick, a little uneven at the edges.
            let y = v * 8.0;
            let row = y.floor() as i32;
            let x = u * 4.0 + 0.5 * (row.rem_euclid(2)) as f32;
            let wob = 0.05 * (tiled_fbm(u, v, 32, 32, 2, 21) - 0.5);
            let (fx, fy) = (x.rem_euclid(1.0), y.rem_euclid(1.0));
            let edge = (fx.min(1.0 - fx) * 2.0).min(fy.min(1.0 - fy)) + wob;
            let tone = hash(
                (x.floor() as i32).rem_euclid(4) + 71,
                row.rem_euclid(8) + 13,
            );
            let rough = tiled_fbm(u, v, 40, 40, 3, 22);
            let brick = 0.5 + 0.3 * tone + 0.2 * rough;
            let joint = 0.08 + 0.12 * rough;
            joint + (brick - joint) * smoothstep(0.05, 0.12, edge)
        }
        A::Planks => {
            // Six boards along u, each ending somewhere else, with their own grain.
            let y = v * 6.0;
            let row = (y.floor() as i32).rem_euclid(6);
            let id = hash(row + 31, 7);
            let x = (u + id).rem_euclid(1.0);
            let fy = y.rem_euclid(1.0);
            let gap = (fy.min(1.0 - fy)).min(x.min(1.0 - x) * 6.0);
            let bend = tiled_fbm(u, v, 3, 12, 3, 23 + row);
            let rings = 0.5 + 0.5 * (TAU * (v * 36.0 + 2.2 * bend + 5.0 * id)).sin();
            let pores = tiled_fbm(u, v, 6, 150, 2, 24);
            let wood = 0.45 + 0.2 * id + 0.17 * rings + 0.18 * smoothstep(0.3, 0.65, pores);
            wood * smoothstep(0.012, 0.045, gap)
        }
        A::Tiles => {
            // Four by four, rounded at the edges, some a little darker.
            let (x, y) = (u * 4.0, v * 4.0);
            let (fx, fy) = (x.rem_euclid(1.0), y.rem_euclid(1.0));
            let edge = fx.min(1.0 - fx).min(fy.min(1.0 - fy));
            let id = hash(
                (x.floor() as i32).rem_euclid(4) + 5,
                (y.floor() as i32).rem_euclid(4) + 90,
            );
            let grout = 0.10 + 0.08 * tiled_fbm(u, v, 64, 64, 2, 25);
            let tile = (0.82 + 0.18 * id) * (0.9 + 0.1 * smoothstep(0.03, 0.10, edge));
            grout + (tile - grout) * smoothstep(0.018, 0.04, edge)
        }
        A::Cobbles => {
            let warp = 0.02 * (tiled_fbm(u, v, 9, 9, 2, 26) - 0.5);
            let (near, second, id) = cells(u + warp, v - warp, 7, 27);
            let gap = second - near;
            let top = smoothstep(0.02, 0.45, gap).sqrt();
            let rough = tiled_fbm(u, v, 36, 36, 3, 28);
            (0.12 * rough) + smoothstep(0.03, 0.12, gap) * top * (0.55 + 0.25 * id + 0.2 * rough)
        }
        A::Marble => {
            // Clouds, and veins where a second pattern crosses its middle.
            let warp = 0.16 * (tiled_fbm(u, v, 3, 3, 4, 29) - 0.5);
            let vein = |n: i32, salt: i32, width: f32| {
                let f = tiled_fbm(u + warp, v - warp, n, n, 5, salt);
                1.0 - smoothstep(0.0, width, (f - 0.5).abs())
            };
            let clouds = tiled_fbm(u, v, 4, 4, 4, 30);
            let veins = (0.75 * vein(3, 31, 0.035)).max(0.4 * vein(6, 32, 0.03));
            (0.72 + 0.28 * smoothstep(0.3, 0.7, clouds)) * (1.0 - veins)
        }
        A::Hammered => {
            // Shallow round dents that run into each other.
            let (near, second, id) = cells(u, v, 12, 33);
            let dent = smoothstep(0.0, 0.62, near);
            let ridge = 1.0 - smoothstep(0.0, 0.16, second - near);
            0.35 + 0.1 * id + 0.4 * dent + 0.15 * ridge
        }
        A::Corrugated => 0.5 + 0.5 * (TAU * u * 10.0).sin(),
        A::Bark => {
            // Plates drawn out along v, with deep cracks between them.
            let warp = 0.05 * (tiled_fbm(u, v, 5, 5, 3, 34) - 0.5);
            let crack =
                |nx: i32, ny: i32, salt: i32| (tiled_fbm(u + warp, v, nx, ny, 3, salt) - 0.5).abs();
            let deep = smoothstep(0.0, 0.13, crack(12, 3, 35));
            let fine = smoothstep(0.0, 0.10, crack(26, 8, 36));
            deep * (0.45 + 0.3 * fine + 0.25 * tiled_fbm(u, v, 40, 14, 3, 37))
        }
        _ => 0.0,
    }
}

/// Strongest of soft dots `(x, y, radius, strength)` at `(x, y)`.
fn dots(x: f32, y: f32, all: &[(f32, f32, f32, f32)]) -> f32 {
    all.iter()
        .map(|&(cx, cy, rad, s)| {
            let d = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
            s * (1.0 - smoothstep(rad * 0.55, rad, d))
        })
        .fold(0.0, f32::max)
}

/// An alpha of many small dots, each drawn only where it is.
fn draw_dots(all: &[(f32, f32, f32, f32)]) -> AlphaImage {
    let s = ALPHA_SIZE as i32;
    let mut data = vec![0u8; (s * s) as usize];
    for dot in all {
        let texel = |v: f32| (v * 0.5 + 0.5) * s as f32;
        let (x0, x1) = (texel(dot.0 - dot.2) as i32, texel(dot.0 + dot.2) as i32 + 1);
        let (y0, y1) = (
            texel(-dot.1 - dot.2) as i32,
            texel(-dot.1 + dot.2) as i32 + 1,
        );
        for py in y0.max(0)..y1.min(s) {
            for px in x0.max(0)..x1.min(s) {
                let mut sum = 0.0;
                for (dx, dy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                    let x = (px as f32 + dx) / s as f32 * 2.0 - 1.0;
                    let y = 1.0 - (py as f32 + dy) / s as f32 * 2.0;
                    sum += dots(x, y, std::slice::from_ref(dot));
                }
                let at = &mut data[(py * s + px) as usize];
                *at = (*at).max((sum * 0.25 * 255.0).round() as u8);
            }
        }
    }
    AlphaImage { data }
}

/// Height of a dome at `t` of its radius.
fn dome(t: f32) -> f32 {
    (1.0 - t * t).max(0.0).sqrt()
}

/// A twisted thread lying along x, `half` long to each side and `w` thick, round and going under
/// at its ends.
fn thread(x: f32, y: f32, half: f32, w: f32) -> f32 {
    let t = (x / half).abs();
    let w = w * (1.0 - 0.35 * t.powi(4));
    let round = (1.0 - (y / w).powi(2)).max(0.0).sqrt();
    let twist = 0.80 + 0.20 * ((x * 0.55 + y) / w * 3.4).sin();
    let ends = 1.0 - smoothstep(0.86, 1.0, t);
    inside(y.abs() - w, 0.012) * (0.35 + 0.65 * round) * twist * ends
}

/// Two sets of threads crossing, a thread to a unit: `over(i, j)` tells whether column thread
/// `i` lies over row thread `j`.
fn weave(x: f32, y: f32, over: impl Fn(i32, i32) -> bool) -> f32 {
    let (i, j) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - i as f32 - 0.5, y - j as f32 - 0.5);
    // The upper thread bulges where it crosses and dips towards its ends.
    let (across, along) = if over(i, j) { (fx, fy) } else { (fy, fx) };
    let round = (1.0 - (across / 0.47).powi(2)).max(0.0).sqrt();
    let bulge = 0.55 + 0.45 * (PI * along).cos();
    let lit = if over(i, j) { 1.0 } else { 0.82 };
    round * bulge * lit
}

/// The alphas Cadmium had before December 2026, exactly as they were drawn then.
fn first_eight(kind: BuiltinAlpha) -> AlphaImage {
    let s = ALPHA_SIZE as usize;
    let mut rng = 0x5eed_0000 + kind.index() as u64;
    // Random features (blobs, dots) for the scattered shapes.
    let features: Vec<(f32, f32, f32)> = match kind {
        BuiltinAlpha::Splatter => (0..14)
            .map(|_| {
                let (a, d) = (
                    splitmix(&mut rng) * std::f32::consts::TAU,
                    splitmix(&mut rng).sqrt() * 0.62,
                );
                (a.cos() * d, a.sin() * d, 0.08 + 0.22 * splitmix(&mut rng))
            })
            .collect(),
        BuiltinAlpha::Spray => (0..180)
            .map(|_| {
                let (a, d) = (
                    splitmix(&mut rng) * std::f32::consts::TAU,
                    splitmix(&mut rng).sqrt() * 0.92,
                );
                (a.cos() * d, a.sin() * d, 0.015 + 0.03 * splitmix(&mut rng))
            })
            .collect(),
        _ => Vec::new(),
    };
    let mut data = Vec::with_capacity(s * s);
    for py in 0..s {
        for px in 0..s {
            let x = (px as f32 + 0.5) / s as f32 * 2.0 - 1.0;
            let y = 1.0 - (py as f32 + 0.5) / s as f32 * 2.0;
            let r = (x * x + y * y).sqrt();
            let disk = 1.0 - smoothstep(0.8, 1.0, r);
            let v = match kind {
                BuiltinAlpha::Square => 1.0 - smoothstep(0.86, 0.98, x.abs().max(y.abs())),
                BuiltinAlpha::Diamond => 1.0 - smoothstep(0.86, 0.98, x.abs() + y.abs()),
                BuiltinAlpha::Star => {
                    let theta = y.atan2(x);
                    let edge = 0.42 + 0.5 * (0.5 + 0.5 * (5.0 * theta).cos()).powf(2.2);
                    1.0 - smoothstep(edge - 0.05, edge + 0.02, r)
                }
                BuiltinAlpha::Splatter | BuiltinAlpha::Spray => features
                    .iter()
                    .map(|&(cx, cy, rad)| {
                        let d = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
                        1.0 - smoothstep(rad * 0.6, rad, d)
                    })
                    .fold(0.0, f32::max),
                BuiltinAlpha::Grunge => {
                    smoothstep(0.42, 0.62, fbm(x * 4.0 + 7.3, y * 4.0 - 2.1)) * disk
                }
                BuiltinAlpha::Chalk => smoothstep(0.38, 0.72, fbm(x * 2.5 + 1.7, y * 14.0)) * disk,
                _ => {
                    let f = ((x + y) * 5.0).rem_euclid(1.0);
                    (1.0 - smoothstep(0.18, 0.3, (f - 0.5).abs())) * disk
                }
            };
            data.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    AlphaImage { data }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_alphas_are_the_ones_projects_were_painted_with() {
        // FNV-1a of each image, taken before the others were added.
        let sums = include!("../tests/fixtures/first_alphas.in");
        for (a, sum) in BuiltinAlpha::ALL.iter().zip(sums) {
            assert_eq!(crate::ResourceId::of(&a.image().data).0, sum, "{a:?}");
        }
    }

    #[test]
    fn textures_repeat_without_a_seam() {
        let s = ALPHA_SIZE as usize;
        for a in BuiltinAlpha::ALL.iter().filter(|a| a.tiles()) {
            let d = &a.image().data;
            let at = |x: usize, y: usize| d[(y % s) * s + x % s] as f32;
            // Steps across the border are like steps next to it.
            let step = |x: usize, across: bool| {
                (0..s)
                    .map(|k| {
                        if across {
                            (at(x, k) - at(x + 1, k)).abs()
                        } else {
                            (at(k, x) - at(k, x + 1)).abs()
                        }
                    })
                    .sum::<f32>()
                    / s as f32
            };
            for across in [true, false] {
                let inner = (0..s - 1).map(|x| step(x, across)).fold(0.0, f32::max);
                let border = step(s - 1, across);
                assert!(
                    border <= inner * 1.25 + 2.0,
                    "{a:?}: {border} against {inner}"
                );
            }
        }
    }

    #[test]
    fn stamps_stay_within_their_circle() {
        let s = ALPHA_SIZE as usize;
        let cut: Vec<_> = BuiltinAlpha::ALL
            .iter()
            .skip(8)
            .filter(|a| !a.tiles())
            .filter_map(|a| {
                let d = &a.image().data;
                let edge = (0..s)
                    .flat_map(|k| [d[k], d[(s - 1) * s + k], d[k * s], d[k * s + s - 1]])
                    .max()?;
                (edge >= 40).then_some((a, edge))
            })
            .collect();
        assert!(cut.is_empty(), "cut off at their edge: {cut:?}");
    }

    #[test]
    #[ignore = "writes a picture of every built-in alpha, to look at"]
    fn picture_of_all_alphas() {
        let Ok(path) = std::env::var("CADMIUM_ALPHA_SHEET") else {
            return;
        };
        draw_builtin_alphas();
        let (cell, across) = (ALPHA_SIZE as usize, 10);
        let rows = BuiltinAlpha::ALL.len().div_ceil(across);
        let (w, h) = (cell * across, cell * rows);
        let mut out = vec![0u8; w * h];
        for (k, a) in BuiltinAlpha::ALL.iter().enumerate() {
            let (cx, cy) = (k % across * cell, k / across * cell);
            for y in 0..cell {
                out[(cy + y) * w + cx..][..cell]
                    .copy_from_slice(&a.image().data[y * cell..][..cell]);
            }
        }
        let mut file = format!("P5\n{w} {h}\n255\n").into_bytes();
        file.extend(out);
        std::fs::write(path, file).expect("write");
    }
}
