//! Ribbons: a picture laid along a path, as seams, stitches, zips, rope and lettering are.
//!
//! The picture lies with its left at the path's start and its top to the left of the way the path
//! runs. How it is laid is here ([`Ribbon::place`]); where a point of the surface is on the path is
//! found in [`crate::laid`].

use crate::texture::{MipKey, TextureSource};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

/// How a ribbon's picture fills its path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RibbonFit {
    /// Again and again, a whole number of times.
    #[default]
    Repeat,
    /// Once, as long as the path.
    Stretch,
    /// Once, in its own proportions.
    Once,
}

impl RibbonFit {
    pub const ALL: [RibbonFit; 3] = [RibbonFit::Repeat, RibbonFit::Stretch, RibbonFit::Once];

    pub fn label(self) -> &'static str {
        match self {
            RibbonFit::Repeat => "Repeat",
            RibbonFit::Stretch => "Stretch",
            RibbonFit::Once => "Once",
        }
    }
}

/// The picture laid along a path, and how.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Ribbon {
    pub picture: TextureSource,
    pub fit: RibbonFit,
    /// Length of a repeat, relative to what the picture's proportions make it.
    pub stretch: f32,
    /// Shares of the picture, at its left and right, that only the path's start and end show
    /// ([`RibbonFit::Repeat`], and not on closed paths): what lies between them repeats.
    pub start: f32,
    pub end: f32,
    /// Where along the path a picture laid once lies: 0 at its start, 1 at its end.
    pub align: f32,
    /// Slid along the path, in repeats.
    pub offset: f32,
    /// Turned the other way along the path, and across it.
    pub flip: [bool; 2],
    /// The picture's own colours are painted (else the material's).
    pub colors: bool,
    /// The picture's brightness shapes the height painted.
    pub relief: bool,
}

impl Default for Ribbon {
    fn default() -> Self {
        Ribbon::of(TextureSource::Ribbon(BuiltinRibbon::Stitches))
    }
}

/// The ranges a ribbon's settings are kept to.
pub const RIBBON_STRETCH: (f32, f32) = (0.05, 20.0);
pub const RIBBON_CAP: f32 = 0.45;

impl Ribbon {
    /// `picture` along a path as it is first laid: built-in ones and alphas are shapes in relief
    /// painted with the material, images have colours of their own.
    pub fn of(picture: TextureSource) -> Self {
        let image = matches!(picture, TextureSource::Image(_));
        let [start, end] = match picture {
            TextureSource::Ribbon(r) => r.caps(),
            _ => [0.0; 2],
        };
        Ribbon {
            picture,
            fit: if image {
                RibbonFit::Once
            } else {
                RibbonFit::Repeat
            },
            stretch: 1.0,
            start,
            end,
            align: 0.5,
            offset: 0.0,
            flip: [false; 2],
            colors: image,
            relief: matches!(picture, TextureSource::Ribbon(_)),
        }
    }

    pub fn sanitized(mut self) -> Self {
        let within = |v: f32, lo: f32, hi: f32, d: f32| {
            if v.is_finite() { v.clamp(lo, hi) } else { d }
        };
        self.stretch = within(self.stretch, RIBBON_STRETCH.0, RIBBON_STRETCH.1, 1.0);
        self.start = within(self.start, 0.0, RIBBON_CAP, 0.0);
        self.end = within(self.end, 0.0, RIBBON_CAP, 0.0);
        self.align = within(self.align, 0.0, 1.0, 0.5);
        self.offset = within(self.offset, -1000.0, 1000.0, 0.0);
        self
    }

    /// Where along the picture (0 at its left, 1 at its right) the place `q` of a path of length
    /// `total` shows, both in widths of the ribbon, or `None` beyond the picture. `proportion` is
    /// the picture's width to its height.
    pub fn place(&self, q: f32, total: f32, proportion: f32, closed: bool) -> Option<f32> {
        let length = (proportion * self.stretch).max(1e-4);
        let total = total.max(1e-6);
        let u = match self.fit {
            RibbonFit::Stretch => q / total + self.offset,
            RibbonFit::Once => {
                // (A closed path has no end to keep within: the picture lies about the place.)
                let from = if closed {
                    total * self.align - length * 0.5
                } else {
                    (total - length) * self.align
                };
                let mut d = q - from - self.offset * length;
                if closed {
                    d -= (d / total).floor() * total;
                }
                let u = d / length;
                if !(0.0..=1.0).contains(&u) {
                    return None;
                }
                u
            }
            RibbonFit::Repeat => {
                let (start, end) = if closed {
                    (0.0, 0.0)
                } else {
                    (self.start, self.end)
                };
                // A path shorter than its two ends shows them smaller.
                let ends = (start + end) * length;
                let small = if ends > total { total / ends } else { 1.0 };
                let (a, b) = (start * length * small, end * length * small);
                if q < a {
                    return Some(self.across(q / (length * small)));
                }
                if q > total - b {
                    return Some(self.across(1.0 - (total - q) / (length * small)));
                }
                let middle = total - a - b;
                let share = 1.0 - start - end;
                let count = (middle / (length * share)).round().max(1.0);
                // (The very end shows the picture's end, not its start.)
                let r = ((q - a) / middle.max(1e-6) * count).min(count - 1e-4) + self.offset;
                start + (r - r.floor()) * share
            }
        };
        let u = if self.fit == RibbonFit::Stretch && self.offset != 0.0 {
            u - u.floor()
        } else {
            u.clamp(0.0, 1.0)
        };
        Some(self.across(u))
    }

    fn across(&self, u: f32) -> f32 {
        if self.flip[0] { 1.0 - u } else { u }
    }

    /// Whether the picture is read over its left and right edge into itself.
    pub fn wraps(&self) -> bool {
        self.fit == RibbonFit::Repeat && self.start == 0.0 && self.end == 0.0
    }

    /// The picture's name in both compositors at `level` halvings.
    pub(crate) fn key(&self, level: i32) -> MipKey {
        use crate::texture::{Component, TexelFormat};
        MipKey {
            source: self.picture,
            component: Component::Color,
            format: match self.picture {
                TextureSource::Image(_) => TexelFormat::Color,
                _ => TexelFormat::Scalar,
            },
            level,
        }
    }
}

macro_rules! builtin_ribbons {
    ($($name:ident $label:literal,)*) => {
        /// Ribbons drawn by code. (Frozen once a release has shipped them, like the alphas.)
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum BuiltinRibbon {
            $($name,)*
        }

        impl BuiltinRibbon {
            pub const ALL: &'static [BuiltinRibbon] = &[$(BuiltinRibbon::$name,)*];

            pub fn label(self) -> &'static str {
                match self {
                    $(BuiltinRibbon::$name => $label,)*
                }
            }
        }
    };
}

builtin_ribbons! {
    Stitches "Stitches",
    DoubleStitches "Double Stitches",
    CrossStitches "Cross Stitches",
    ZigZag "Zigzag Stitches",
    Seam "Seam",
    Piping "Piping",
    Zip "Zip",
    Rope "Rope",
    Braid "Braid",
    Chain "Chain",
    Strap "Strap",
    Weld "Weld",
    Rivets "Rivets",
    Groove "Groove",
    Trim "Trim",
    Barbed "Barbed Wire",
    Dashes "Dashes",
    Arrows "Arrows",
    Hazard "Hazard Stripes",
    Tape "Tape",
}

/// Texels across a built-in ribbon.
pub(crate) const RIBBON_SIDE: u32 = 256;

/// The part of a height a texel takes: 0 at `d` = -1 and beyond, 1 inside.
fn edge(d: f32, soft: f32) -> f32 {
    let t = (d / soft).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A rounded bar from `(x0, y0)` to `(x1, y1)`, `r` thick: how far inside it a point is (0 at its
/// edge, 1 at its middle, negative outside).
fn bar(x: f32, y: f32, [x0, y0, x1, y1]: [f32; 4], r: f32) -> f32 {
    let (dx, dy) = (x1 - x0, y1 - y0);
    let t = (((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy).max(1e-9)).clamp(0.0, 1.0);
    1.0 - (x - x0 - dx * t).hypot(y - y0 - dy * t) / r
}

/// The height of a round bar `d` inside its edge.
fn round(d: f32) -> f32 {
    if d <= 0.0 {
        0.0
    } else {
        (1.0 - (1.0 - d.min(1.0)).powi(2)).sqrt()
    }
}

/// A box about `(cx, cy)`, `w` and `h` to each side: how far inside a point is.
fn rect(x: f32, y: f32, [cx, cy, w, h]: [f32; 4], corner: f32) -> f32 {
    let (qx, qy) = ((x - cx).abs() - w + corner, (y - cy).abs() - h + corner);
    corner - qx.max(0.0).hypot(qy.max(0.0)) - qx.max(qy).min(0.0)
}

impl BuiltinRibbon {
    /// Width of a repeat to its height.
    pub fn proportion(self) -> f32 {
        use BuiltinRibbon::*;
        match self {
            Stitches | DoubleStitches | Seam => 1.0,
            CrossStitches | ZigZag | Rope | Weld | Rivets | Trim => 1.0,
            Piping | Groove | Tape => 1.0,
            Zip => 0.5,
            Braid => 1.5,
            Chain => 2.0,
            Strap => 2.0,
            Barbed => 3.0,
            Dashes => 2.0,
            Arrows => 1.0,
            Hazard => 1.0,
        }
    }

    /// Shares of the picture that only the path's ends show. (The built-in ones go on as they are
    /// up to the ends.)
    fn caps(self) -> [f32; 2] {
        [0.0; 2]
    }

    pub(crate) fn size(self) -> (u32, u32) {
        let w = (RIBBON_SIDE as f32 * self.proportion()).round() as u32;
        (w, RIBBON_SIDE)
    }

    /// How high (0-1) and how solid (0-1) it is at `x` (along a repeat, in heights from its left)
    /// and `y` (-1 at the bottom, 1 at the top).
    fn at(self, x: f32, y: f32) -> (f32, f32) {
        use BuiltinRibbon::*;
        let w = self.proportion();
        // (Things that reach over the end of a repeat come back in at its start.)
        let near = |f: &dyn Fn(f32) -> f32| f(x).max(f(x - w)).max(f(x + w));
        let solid = |d: f32| (round(d), edge(d, 0.12));
        // Twisted thread: fine slanted ridges.
        let thread = |d: f32, t: f32| {
            let (h, c) = solid(d);
            (h * (0.82 + 0.18 * (t * TAU).sin()), c)
        };
        match self {
            Stitches => {
                let d = near(&|x| bar(x * 2.0, y, [0.45, 0.0, 1.55, 0.0], 0.3));
                thread(d, x * 5.0 + y * 1.2)
            }
            DoubleStitches => {
                let row = |c: f32| near(&move |x: f32| bar(x * 2.0, y, [0.4, c, 1.6, c], 0.2));
                thread(row(0.55).max(row(-0.55)), x * 6.0 + y * 1.8)
            }
            CrossStitches => {
                let a = near(&|x| bar(x * 2.0, y, [0.35, -0.65, 1.65, 0.65], 0.2));
                let b = near(&|x| bar(x * 2.0, y, [0.35, 0.65, 1.65, -0.65], 0.2));
                let (ha, ca) = thread(a, x * 6.0);
                let (hb, cb) = thread(b, x * 6.0);
                // One thread lies over the other.
                (
                    if cb > 0.5 { 0.3 + 0.7 * hb } else { ha * 0.75 },
                    ca.max(cb),
                )
            }
            ZigZag => {
                let a = near(&|x| bar(x * 2.0, y, [0.0, -0.7, 1.0, 0.7], 0.2));
                let b = near(&|x| bar(x * 2.0, y, [1.0, 0.7, 2.0, -0.7], 0.2));
                thread(a.max(b), x * 6.0)
            }
            Seam => {
                // Two edges of cloth that meet in a line, pressed down on both sides.
                let gap = 1.0 - edge(y.abs() - 0.03, 0.12);
                let swell = (1.0 - (y.abs() * 1.05).min(1.0)).powf(0.6);
                let pucker = 1.0 + 0.12 * (x * TAU * 2.0).sin() * swell;
                (
                    swell * pucker * (1.0 - gap) / 1.12,
                    edge(1.0 - y.abs(), 0.35),
                )
            }
            Piping => solid(1.0 - y.abs()),
            Zip => {
                // Teeth from both sides in turn, over two bands of cloth.
                let tooth = |c: f32, side: f32| {
                    near(&move |x: f32| rect(x * 2.0, y * side, [c, 0.17, 0.19, 0.33], 0.1) / 0.12)
                };
                let d = tooth(0.25, 1.0).max(tooth(0.75, -1.0));
                let band = edge(1.0 - y.abs(), 0.06);
                let weave = 0.18 + 0.03 * (x * TAU * 6.0).sin() * (y * 18.0).sin();
                let teeth = edge(d, 1.0);
                (weave + (1.0 - weave) * teeth, band.max(edge(d, 0.3)))
            }
            Rope => {
                let d = 1.0 - y.abs();
                let t = x * 2.0 + y.asin_or() * 0.32;
                let strand = (t * PI).sin().abs().powf(0.55);
                let (h, c) = solid(d);
                (h * (0.55 + 0.45 * strand), c)
            }
            Braid => {
                // Three strands that change places.
                let mut best = (0.0f32, 0.0f32);
                for k in 0..3 {
                    let t = x / w + k as f32 / 3.0;
                    let c = 0.5 * (t * TAU).sin();
                    let up = 0.5 + 0.5 * (t * TAU * 2.0).cos();
                    let slope = 0.5 * TAU / w * (t * TAU).cos() * 0.5;
                    let d = 1.0 - (y - c).abs() / (0.42 * (1.0 + slope * slope).sqrt());
                    let h = round(d) * (0.45 + 0.55 * up);
                    if h > best.0 {
                        best = (h, best.1.max(edge(d, 0.12)));
                    } else {
                        best.1 = best.1.max(edge(d, 0.12));
                    }
                }
                best
            }
            Chain => {
                // A link seen flat, and the next one on its edge.
                let flat = near(&|x| {
                    let d = bar(x, y * 0.5, [0.36, 0.0, 0.84, 0.0], 0.36) * 0.36;
                    1.0 - (d - 0.11).abs() / 0.11
                });
                let edgeways = near(&|x| bar(x, y * 0.5, [1.28, 0.0, 1.92, 0.0], 0.11));
                let (a, b) = (solid(flat), solid(edgeways));
                (if b.1 > 0.5 { b.0 } else { a.0 * 0.8 }, a.1.max(b.1))
            }
            Strap => {
                let band = 1.0 - y.abs();
                let body = 0.55 * edge(band, 0.15);
                let row = |c: f32| {
                    let f = |x: f32| {
                        let k = (x * 3.0).floor();
                        bar(x * 3.0 - k, (y - c) * 1.5, [0.25, 0.0, 0.75, 0.0], 0.13)
                    };
                    f(x)
                };
                let stitch = round(row(0.72).max(row(-0.72)));
                (body + 0.45 * stitch, edge(band, 0.05))
            }
            Weld => {
                // Ripples like laid coins.
                let d = 1.0 - y.abs() / 0.9;
                let t = x * 4.0 + (1.0 - (y * y).min(1.0)).sqrt() * 1.4;
                let coin = 1.0 - (t - t.floor());
                let (h, c) = solid(d);
                (h * (0.62 + 0.38 * coin.powf(0.7)), c)
            }
            Rivets => solid(near(&|x| 1.0 - (x * 2.0 - 1.0).hypot(y) / 0.55)),
            Groove => {
                let d = 1.0 - y.abs();
                (1.0 - round(d), edge(d, 0.1))
            }
            Trim => {
                // Two beads with a row of half circles between them.
                let bead = |c: f32| solid(1.0 - (y - c).abs() / 0.16);
                let arc = near(&|x| {
                    let r = (x * 2.0 - 1.0).hypot((y + 0.62) * 0.95);
                    1.0 - (r - 0.78).abs() / 0.14
                });
                let ball = near(&|x| 1.0 - (x * 2.0 - 1.0).hypot(y + 0.2) / 0.24);
                let plate = 0.2 * edge(0.98 - y.abs(), 0.04);
                let parts = [bead(0.82), bead(-0.82), solid(arc), solid(ball)];
                let h = parts.iter().fold(0.0f32, |h, p| h.max(p.0));
                (plate + 0.8 * h, edge(0.98 - y.abs(), 0.04))
            }
            Barbed => {
                let wire = |phase: f32| {
                    let c = 0.09 * ((x / w * 3.0 + phase) * TAU).sin();
                    1.0 - (y - c).abs() / 0.09
                };
                let barb = near(&|x| {
                    bar(x * 2.0, y, [2.75, -0.72, 3.15, 0.72], 0.09).max(bar(
                        x * 2.0,
                        y,
                        [3.25, 0.72, 2.85, -0.72],
                        0.09,
                    ))
                });
                let knot = near(&|x| 1.0 - rect_dist(x * 2.0, y, [3.0, 0.0, 0.2, 0.16]));
                let d = wire(0.0).max(wire(0.5)).max(barb).max(knot);
                solid(d)
            }
            Dashes => {
                let c = edge(rect(x, y * 0.5, [1.0, 0.0, 0.55, 0.32], 0.04), 0.03);
                (c, c)
            }
            Arrows => {
                let d = near(&|x| {
                    let tip = x * 2.0 - 0.4 - (0.8 - y.abs()) * 0.8;
                    (0.28 - tip.abs()).min(0.8 - y.abs())
                });
                let c = edge(d, 0.04);
                (c, c)
            }
            Hazard => {
                let t = x + y * 0.5;
                let c = edge(0.25 - (t - t.floor() - 0.5).abs(), 0.03) * edge(1.0 - y.abs(), 0.02);
                (c, c)
            }
            Tape => {
                let c = edge(0.96 - y.abs(), 0.03);
                (c, c)
            }
        }
    }

    /// Its texels: height (16 bits) and how solid it is (8 bits), as
    /// [`crate::TexelFormat::Scalar`] packs them, top row first.
    pub(crate) fn words(self) -> &'static [u32] {
        static DRAWN: OnceLock<Vec<OnceLock<Vec<u32>>>> = OnceLock::new();
        let all =
            DRAWN.get_or_init(|| BuiltinRibbon::ALL.iter().map(|_| OnceLock::new()).collect());
        all[self as usize].get_or_init(|| {
            let (w, h) = self.size();
            let side = RIBBON_SIDE as f32;
            (0..h)
                .flat_map(|row| {
                    let y = 1.0 - 2.0 * (row as f32 + 0.5) / side;
                    (0..w).map(move |col| {
                        let (v, c) = self.at((col as f32 + 0.5) / side, y);
                        let v = (v.clamp(0.0, 1.0) * 65535.0).round() as u32;
                        let c = (c.clamp(0.0, 1.0) * 255.0).round() as u32;
                        v | c << 16
                    })
                })
                .collect()
        })
    }
}

/// Distance from a box in shares of its half height, 0 at its middle line.
fn rect_dist(x: f32, y: f32, [cx, cy, w, h]: [f32; 4]) -> f32 {
    let dx = ((x - cx).abs() - w).max(0.0) / h;
    dx.hypot((y - cy) / h)
}

trait Asin {
    fn asin_or(self) -> f32;
}

impl Asin for f32 {
    /// The angle across a round rope, 0 beyond its sides.
    fn asin_or(self) -> f32 {
        self.clamp(-1.0, 1.0).asin()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeating_ribbon_fits_a_whole_number_of_times() {
        let r = Ribbon::default();
        // 3.4 widths of a picture as wide as high: three repeats.
        let at = |q: f32| r.place(q, 3.4, 1.0, false).expect("on it");
        assert!(at(0.0) < 1e-3 && at(3.3999) > 0.99);
        assert!((at(3.4 / 6.0) - 0.5).abs() < 1e-3);
        let starts = (0..3400)
            .filter(|k| at(*k as f32 / 1000.0) > at((*k + 1) as f32 / 1000.0))
            .count();
        assert_eq!(starts, 2, "it starts again twice");
        assert!(r.wraps());
        // However short the path, it has one.
        assert!((r.place(0.05, 0.1, 1.0, false).expect("on it") - 0.5).abs() < 1e-3);
    }

    #[test]
    fn a_ribbons_ends_are_shown_once() {
        let r = Ribbon {
            start: 0.25,
            end: 0.25,
            ..Default::default()
        };
        assert!(!r.wraps());
        // A picture 4 widths long over a path of 10: one width of each end, and 8 widths of its
        // middle half (2 widths): four times.
        let at = |q: f32| r.place(q, 10.0, 4.0, false).expect("on it");
        assert!((at(0.5) - 0.125).abs() < 1e-3 && (at(9.5) - 0.875).abs() < 1e-3);
        let ends = (0..1000)
            .map(|k| at(k as f32 / 100.0))
            .filter(|u| *u < 0.24 || *u > 0.76)
            .count();
        assert!((180..=200).contains(&ends), "only at the ends: {ends}");
        // A path too short for both shows both, smaller; a closed one shows neither.
        let short = |q: f32| r.place(q, 1.0, 4.0, false).expect("on it");
        assert!((short(0.25) - 0.125).abs() < 1e-3 && (short(0.75) - 0.875).abs() < 1e-3);
        assert!(r.place(0.0, 10.0, 4.0, true).expect("on it") < 1e-3);
    }

    #[test]
    fn a_ribbon_laid_once_lies_where_it_is_put() {
        let once = |align: f32| Ribbon {
            fit: RibbonFit::Once,
            align,
            ..Default::default()
        };
        // A picture 2 widths long on a path of 10.
        assert_eq!(once(0.0).place(2.5, 10.0, 2.0, false), None);
        assert_eq!(once(0.0).place(1.0, 10.0, 2.0, false), Some(0.5));
        assert_eq!(once(1.0).place(9.0, 10.0, 2.0, false), Some(0.5));
        assert_eq!(once(0.5).place(5.0, 10.0, 2.0, false), Some(0.5));
        // On a closed path it lies over the start as well as anywhere.
        let over = once(0.0);
        assert_eq!(over.place(0.0, 10.0, 2.0, true), Some(0.5));
        assert!((over.place(9.5, 10.0, 2.0, true).expect("on it") - 0.25).abs() < 1e-3);
        let flipped = Ribbon {
            flip: [true, false],
            fit: RibbonFit::Stretch,
            ..Default::default()
        };
        assert_eq!(flipped.place(1.0, 4.0, 2.0, false), Some(0.75));
    }

    #[test]
    fn built_in_ribbons_repeat_without_a_seam() {
        for &r in BuiltinRibbon::ALL {
            let (w, h) = r.size();
            let words = r.words();
            assert_eq!(words.len(), (w * h) as usize);
            let texel = |x: u32, y: u32| {
                let v = words[(y * w + x) as usize];
                (
                    (v & 0xffff) as f32 / 65535.0,
                    (v >> 16 & 0xff) as f32 / 255.0,
                )
            };
            // The step from the last column to the first is no larger than those between others.
            let step = |a: u32, b: u32| {
                (0..h)
                    .map(|y| (texel(a, y).1 - texel(b, y).1).abs())
                    .sum::<f32>()
                    / h as f32
            };
            let most = (1..w).map(|x| step(x - 1, x)).fold(0.0, f32::max);
            assert!(step(w - 1, 0) <= most + 0.02, "{}", r.label());
            let cover = (0..w * h).map(|i| texel(i % w, i / w).1).sum::<f32>() / (w * h) as f32;
            assert!((0.08..=0.99).contains(&cover), "{}: {cover}", r.label());
        }
    }
}
