//! OpenPBR Surface 1.1 (Academy Software Foundation): the surface the channels and a Texture Set's
//! [`SurfaceSettings`] describe, and how it sends light back.
//!
//! This is the reference `shaders/render/openpbr.wgsl` is a port of, function by function. The
//! layers are put together by albedo scaling, as the specification allows: what a layer sends back
//! is kept from what is under it.
//!
//! From top to bottom: fuzz, coat, and the base, which is part metal and part dielectric; the
//! dielectric's inside is diffuse, subsurface or clear. A thin film lies on the base's reflections.
//!
//! Sources: the specification and its reference graph (`open_pbr_surface.mtlx`) for parameters,
//! defaults and layering; Zeltner, Burley and Chiang 2022 for fuzz, by the fit in MaterialX
//! (Apache-2.0); Portsmouth, Kutz and Hill 2025 for rough diffuse; Belcour and Barla 2017 for the
//! thin film; Hoffman 2019 for the colour of a metal's edges.

use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;
use std::sync::LazyLock;

/// The version of the specification [`SurfaceSettings`] and the channels follow.
pub const VERSION: &str = "1.1";

/// How a Texture Set's Opacity channel is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpacityMode {
    /// Lets as much light by as it says.
    #[default]
    Blend,
    /// There or not there, from [`SurfaceSettings::cutoff`] up.
    Cutout,
    /// Exported, but not shown.
    Ignore,
}

impl OpacityMode {
    pub const ALL: [OpacityMode; 3] =
        [OpacityMode::Blend, OpacityMode::Cutout, OpacityMode::Ignore];

    pub fn label(self) -> &'static str {
        match self {
            OpacityMode::Blend => "Blend",
            OpacityMode::Cutout => "Cutout",
            OpacityMode::Ignore => "Ignored",
        }
    }
}

/// What the surface of a Texture Set is like where no channel says so: OpenPBR's parameters that
/// are the same all over it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SurfaceSettings {
    pub opacity: OpacityMode,
    pub cutoff: f32,
    /// How bright the emissive channel's white is (1: as bright as white in the light of a
    /// studio).
    pub emission: f32,
    /// `specular_ior`: how much the surface bends light.
    pub ior: f32,
    /// `base_diffuse_roughness`: from paper to clay.
    pub diffuse_roughness: f32,
    pub coat_ior: f32,
    pub coat_darkening: f32,
    /// How far the coat follows the relief under it (0: it is smooth over it).
    pub coat_relief: f32,
    /// `geometry_thin_walled`: a sheet, with nothing inside for light to be bent by.
    pub thin_walled: bool,
    /// `transmission_depth`, in centimetres: how deep light gets the transmission colour. 0: at
    /// the surface.
    pub transmission_depth: f32,
    /// `transmission_scatter`: what clouds the inside.
    pub transmission_scatter: [f32; 3],
    pub transmission_scatter_anisotropy: f32,
    /// `transmission_dispersion_scale`, and `..._abbe_number`: how far colours part.
    pub dispersion: f32,
    pub abbe_number: f32,
    /// `subsurface_radius`, in centimetres: how far light gets under the surface...
    pub subsurface_radius: f32,
    /// ...and how much of that each colour does.
    pub subsurface_radius_scale: [f32; 3],
    pub subsurface_anisotropy: f32,
    pub thin_film_ior: f32,
    /// How far a height of 1 lifts the surface where relief is shown as shape, as a part of the
    /// model's size.
    pub displacement: f32,
}

impl Default for SurfaceSettings {
    fn default() -> Self {
        SurfaceSettings {
            opacity: OpacityMode::Blend,
            cutoff: 0.5,
            emission: 1.0,
            ior: 1.5,
            diffuse_roughness: 0.0,
            coat_ior: 1.6,
            coat_darkening: 1.0,
            coat_relief: 1.0,
            thin_walled: false,
            transmission_depth: 0.0,
            transmission_scatter: [0.0; 3],
            transmission_scatter_anisotropy: 0.0,
            dispersion: 0.0,
            abbe_number: 20.0,
            subsurface_radius: 1.0,
            subsurface_radius_scale: [1.0, 0.5, 0.25],
            subsurface_anisotropy: 0.0,
            thin_film_ior: 1.4,
            displacement: 0.02,
        }
    }
}

/// The largest emission, transmission depth and subsurface radius there are.
pub const MAX_EMISSION: f32 = 1000.0;
pub const MAX_DEPTH_CM: f32 = 10_000.0;

impl SurfaceSettings {
    pub fn is_default(&self) -> bool {
        *self == SurfaceSettings::default()
    }

    pub fn validate(&self) -> Result<(), String> {
        let unit = 0.0..=1.0;
        let checks: [(&str, f32, std::ops::RangeInclusive<f32>); 16] = [
            ("cutoff", self.cutoff, unit.clone()),
            ("emission", self.emission, 0.0..=MAX_EMISSION),
            ("ior", self.ior, 1.0..=3.0),
            ("diffuse_roughness", self.diffuse_roughness, unit.clone()),
            ("coat_ior", self.coat_ior, 1.0..=3.0),
            ("coat_darkening", self.coat_darkening, unit.clone()),
            ("coat_relief", self.coat_relief, unit.clone()),
            (
                "transmission_depth",
                self.transmission_depth,
                0.0..=MAX_DEPTH_CM,
            ),
            (
                "transmission_scatter_anisotropy",
                self.transmission_scatter_anisotropy,
                -1.0..=1.0,
            ),
            ("dispersion", self.dispersion, unit),
            ("abbe_number", self.abbe_number, 9.0..=91.0),
            (
                "subsurface_radius",
                self.subsurface_radius,
                0.0..=MAX_DEPTH_CM,
            ),
            (
                "subsurface_anisotropy",
                self.subsurface_anisotropy,
                -1.0..=1.0,
            ),
            ("thin_film_ior", self.thin_film_ior, 1.0..=3.0),
            ("displacement", self.displacement, 0.0..=1.0),
            // (The colours, below.)
            ("", 0.0, 0.0..=0.0),
        ];
        for (name, value, range) in checks {
            if !range.contains(&value) {
                return Err(format!(
                    "{name} is {} to {}, not {value}",
                    range.start(),
                    range.end()
                ));
            }
        }
        for (name, color) in [
            ("transmission_scatter", self.transmission_scatter),
            ("subsurface_radius_scale", self.subsurface_radius_scale),
        ] {
            if color.iter().any(|c| !(0.0..=1.0).contains(c)) {
                return Err(format!("{name} is three numbers from 0 to 1"));
            }
        }
        Ok(())
    }
}

/// The surface at one place: what the channels hold there, with what the settings say.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub base_color: Vec3,
    pub metalness: f32,
    pub roughness: f32,
    pub diffuse_roughness: f32,
    pub specular_level: f32,
    pub specular_color: Vec3,
    pub anisotropy: f32,
    pub ior: f32,
    pub coat: f32,
    pub coat_color: Vec3,
    pub coat_roughness: f32,
    pub coat_ior: f32,
    pub coat_darkening: f32,
    pub fuzz: f32,
    pub fuzz_color: Vec3,
    pub fuzz_roughness: f32,
    pub subsurface: f32,
    pub subsurface_color: Vec3,
    pub transmission: f32,
    pub transmission_color: Vec3,
    pub film: f32,
    /// In thousandths of a millimetre.
    pub film_thickness: f32,
    pub film_ior: f32,
}

impl Default for Point {
    fn default() -> Self {
        let s = SurfaceSettings::default();
        Point {
            base_color: Vec3::splat(0.8),
            metalness: 0.0,
            roughness: 0.3,
            diffuse_roughness: s.diffuse_roughness,
            specular_level: 1.0,
            specular_color: Vec3::ONE,
            anisotropy: 0.0,
            ior: s.ior,
            coat: 0.0,
            coat_color: Vec3::ONE,
            coat_roughness: 0.0,
            coat_ior: s.coat_ior,
            coat_darkening: s.coat_darkening,
            fuzz: 0.0,
            fuzz_color: Vec3::ONE,
            fuzz_roughness: 0.5,
            subsurface: 0.0,
            subsurface_color: Vec3::splat(0.8),
            transmission: 0.0,
            transmission_color: Vec3::ONE,
            film: 0.0,
            film_thickness: 0.5,
            film_ior: s.thin_film_ior,
        }
    }
}

// ---- Reflections ------------------------------------------------------------------------------

/// The smoothest a highlight gets: smoother ones are smaller than numbers can tell apart.
pub const MIN_ALPHA: f32 = 1e-3;

/// The spread of the facets along the tangent and across it (OpenPBR's mapping).
pub fn alphas(roughness: f32, anisotropy: f32) -> Vec2 {
    let r2 = roughness * roughness;
    let k = 1.0 - anisotropy.clamp(0.0, 1.0);
    let along = r2 * (2.0 / (1.0 + k * k)).sqrt();
    Vec2::new(along.max(MIN_ALPHA), (k * along).max(MIN_ALPHA))
}

/// GGX: how many facets face `h` (in the frame of the surface).
pub fn d_ggx(h: Vec3, a: Vec2) -> f32 {
    let e = (h.x / a.x) * (h.x / a.x) + (h.y / a.y) * (h.y / a.y) + h.z * h.z;
    1.0 / (PI * a.x * a.y * e * e)
}

/// Smith's lambda.
pub fn smith(v: Vec3, a: Vec2) -> f32 {
    let t = (v.x * a.x) * (v.x * a.x) + (v.y * a.y) * (v.y * a.y);
    0.5 * ((1.0 + t / (v.z * v.z).max(1e-12)).sqrt() - 1.0)
}

/// A facet `v` sees, evenly over those it sees (Heitz 2018), of two numbers from 0 to 1.
pub fn sample_facet(v: Vec3, a: Vec2, u: Vec2) -> Vec3 {
    let vh = Vec3::new(a.x * v.x, a.y * v.y, v.z).normalize();
    let across = vh.x * vh.x + vh.y * vh.y;
    let t1 = if across > 1e-12 {
        Vec3::new(-vh.y, vh.x, 0.0) / across.sqrt()
    } else {
        Vec3::X
    };
    let t2 = vh.cross(t1);
    let r = u.x.sqrt();
    let phi = 2.0 * PI * u.y;
    let p1 = r * phi.cos();
    let s = 0.5 * (1.0 + vh.z);
    let p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * r * phi.sin();
    let n = t1 * p1 + t2 * p2 + vh * (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
    Vec3::new(a.x * n.x, a.y * n.y, n.z.max(1e-6)).normalize()
}

pub fn f0_of(eta: f32) -> f32 {
    let r = (eta - 1.0) / (eta + 1.0);
    r * r
}

/// How much light a clear surface sends back that bends it by `eta` (the index of the side it goes
/// to over that of the side it comes from), at `cos` off its normal.
pub fn fresnel_exact(cos: f32, eta: f32) -> f32 {
    let c = cos.clamp(0.0, 1.0);
    let t = eta * eta - 1.0 + c * c;
    if t <= 0.0 {
        return 1.0;
    }
    let g = t.sqrt();
    let s = (c - g) / (c + g);
    let p = (eta * eta * c - g) / (eta * eta * c + g);
    0.5 * (s * s + p * p)
}

/// A Fresnel curve: Schlick's from `f0` to `f90`, less what darkens (or tints) a metal's edges.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fresnel {
    pub f0: Vec3,
    pub f90: Vec3,
    pub edge: Vec3,
}

/// Where a metal's edge colour is seen: at a cosine of 1/7, about 82 degrees.
const EDGE: f32 = 1.0 / 7.0;

impl Fresnel {
    /// A dielectric that sends back `f0` straight on. (What hardly reflects does not at its edges
    /// either.)
    pub fn dielectric(f0: f32) -> Fresnel {
        Fresnel {
            f0: Vec3::splat(f0),
            f90: Vec3::splat((50.0 * f0).min(1.0)),
            edge: Vec3::ZERO,
        }
    }

    /// A metal of colour `f0`, tinted by `f82` near its edges.
    pub fn metal(f0: Vec3, f82: Vec3) -> Fresnel {
        let there = f0 + (Vec3::ONE - f0) * (1.0 - EDGE).powi(5);
        Fresnel {
            f0,
            f90: Vec3::ONE,
            edge: there * (Vec3::ONE - f82) / (EDGE * (1.0 - EDGE).powi(6)),
        }
    }

    pub fn at(&self, cos: f32) -> Vec3 {
        let m = (1.0 - cos).clamp(0.0, 1.0);
        let m5 = m * m * m * m * m;
        (self.f0 + (self.f90 - self.f0) * m5 - self.edge * cos * m5 * m).max(Vec3::ZERO)
    }

    /// The curve that is `f` at `cos`: what a colour seen at one angle is taken for.
    pub fn through(f: Vec3, cos: f32) -> Fresnel {
        let m5 = (1.0 - cos).clamp(0.0, 1.0).powi(5).min(0.9999);
        Fresnel {
            f0: ((f - m5) / (1.0 - m5)).clamp(Vec3::ZERO, Vec3::ONE),
            f90: Vec3::ONE,
            edge: Vec3::ZERO,
        }
    }
}

/// Columns (cosines) and rows (roughnesses) of the table of what highlights send back.
pub const TABLE: (usize, usize) = (64, 32);

/// For light from everywhere alike, what a rough mirror sends back towards a cosine: the shares
/// of `f0`, `f90` and `edge` ([`Fresnel`]), row by row from smooth to rough. (The cosine of a
/// column is the square of its place, so that glancing ones have more columns.)
pub static ALBEDO: LazyLock<Vec<[f32; 4]>> = LazyLock::new(|| {
    const N: u32 = 512;
    let (columns, rows) = TABLE;
    let mut out = Vec::with_capacity(columns * rows);
    for row in 0..rows {
        let a = alphas((row as f32 + 0.5) / rows as f32, 0.0);
        for column in 0..columns {
            let place = (column as f32 + 0.5) / columns as f32;
            let cos = place * place;
            let v = Vec3::new((1.0 - cos * cos).sqrt(), 0.0, cos);
            let mut sum = [0.0f32; 3];
            for k in 0..N {
                let u = Vec2::new((k as f32 + 0.5) / N as f32, radical_inverse(k));
                let h = sample_facet(v, a, u);
                let l = h * (2.0 * v.dot(h)) - v;
                if l.z <= 0.0 {
                    continue;
                }
                // What the light is shadowed by, given what the view is.
                let (lv, ll) = (smith(v, a), smith(l, a));
                let g = (1.0 + lv) / (1.0 + lv + ll);
                let vh = v.dot(h).clamp(0.0, 1.0);
                let m5 = (1.0 - vh).powi(5);
                sum[0] += g * (1.0 - m5);
                sum[1] += g * m5;
                sum[2] += g * vh * m5 * (1.0 - vh);
            }
            let [x, y, z] = sum.map(|s| s / N as f32);
            out.push([x, y, z, 1.0]);
        }
    }
    out
});

/// Van der Corput's sequence.
pub fn radical_inverse(k: u32) -> f32 {
    k.reverse_bits() as f32 * 2.0f32.powi(-32)
}

/// The table at a cosine and a roughness, between its places.
fn table(cos: f32, roughness: f32) -> Vec3 {
    let (columns, rows) = TABLE;
    let place = |v: f32, n: usize| {
        let at = (v.clamp(0.0, 1.0) * n as f32 - 0.5).clamp(0.0, (n - 1) as f32);
        let k = (at as usize).min(n - 2);
        (k, at - k as f32)
    };
    let (x, fx) = place(cos.max(0.0).sqrt(), columns);
    let (y, fy) = place(roughness, rows);
    let at = |x: usize, y: usize| {
        let [a, b, c, _] = ALBEDO[y * columns + x];
        Vec3::new(a, b, c)
    };
    let row = |y| at(x, y).lerp(at(x + 1, y), fx);
    row(y).lerp(row(y + 1), fy)
}

/// What a mirror as rough as `roughness` sends back of light from everywhere, and what one
/// highlight is multiplied by for the light that went between facets more than once.
#[derive(Debug, Clone, Copy)]
pub struct Albedo {
    pub all: Vec3,
    pub again: Vec3,
}

/// What light that goes through a rough surface is multiplied by for what went between facets more
/// than once (as [`Albedo::again`] is for light it sends back). Light that goes on is bent towards
/// the normal, where facets hide less: about a third as much is lost of it (found by white glass in
/// even light, which has to vanish). A `sheet` does not bend it.
pub fn through_again(cos: f32, roughness: f32, sheet: bool) -> f32 {
    let t = table(cos, roughness);
    let all = (1.0 / (t.x + t.y).max(1e-3)).max(1.0);
    if sheet { all } else { all.powf(0.36) }
}

pub fn albedo(f: &Fresnel, cos: f32, roughness: f32) -> Albedo {
    let t = table(cos, roughness);
    let single = (f.f0 * t.x + f.f90 * t.y - f.edge * t.z).max(Vec3::ZERO);
    let white = (t.x + t.y).max(1e-3);
    let again = Vec3::ONE + f.f0 * (1.0 / white - 1.0).max(0.0);
    Albedo {
        all: (single * again).min(Vec3::ONE),
        again,
    }
}

// ---- Thin film --------------------------------------------------------------------------------

/// How a film changes what a surface reflects at `cos` (Belcour and Barla 2017): `f0` is what the
/// surface under it sends back straight on, `thickness` in nanometres.
pub fn film_reflection(film_ior: f32, cos: f32, thickness: f32, f0: Vec3) -> Vec3 {
    // (A film of no thickness is not there.)
    let t = (thickness / 0.03).clamp(0.0, 1.0);
    let ior = 1.0 + (film_ior - 1.0) * t * t * (3.0 - 2.0 * t);
    let cos2_sq = 1.0 - (1.0 - cos * cos) / (ior * ior);
    if cos2_sq < 0.0 {
        return Vec3::ONE;
    }
    let cos2 = cos2_sq.sqrt();
    // The film's top...
    let r12 = fresnel_exact(cos, ior);
    let t121 = 1.0 - r12;
    // ...and what is under it.
    let root = f0.clamp(Vec3::ZERO, Vec3::splat(0.9999)).map(f32::sqrt);
    let under = (Vec3::ONE + root) / (Vec3::ONE - root);
    let low = under.map(|n| f0_of(n / ior));
    let high = (low * 50.0).min(Vec3::ONE);
    let r23 = low + (high - low) * (1.0 - cos2).clamp(0.0, 1.0).powi(5);
    let phase = under.map(|n| if n < ior { 2.0 * PI } else { PI });
    let path = 2.0 * ior * thickness * cos2;
    let r123 = (r23 * r12).clamp(Vec3::splat(1e-5), Vec3::splat(0.9999));
    let once = r123.map(f32::sqrt);
    let rs = r23 * (t121 * t121) / (Vec3::ONE - r123);
    let mut sum = Vec3::splat(r12) + rs;
    let mut c = rs - Vec3::splat(t121);
    for m in 1..=2 {
        c *= once;
        sum += c * 2.0 * film_colors(m as f32 * path, phase * m as f32);
    }
    sum.clamp(Vec3::ZERO, Vec3::ONE)
}

/// What the eye makes of a wave that went `path` nanometres further, turned by `phase`: a fit of
/// its sensitivities, in linear sRGB (with light that is even over the spectrum as white).
fn film_colors(path: f32, phase: Vec3) -> Vec3 {
    let p = 2.0 * PI * path * 1e-9;
    let bump = |val: f32, pos: f32, var: f32, turn: f32| {
        val * (2.0 * PI * var).sqrt() * (pos * p + turn).cos() * (-p * p * var).exp()
    };
    let xyz = Vec3::new(
        bump(5.4856e-13, 1.6810e6, 4.3278e9, phase.x)
            + bump(9.7470e-14, 2.2399e6, 4.5282e9, phase.x),
        bump(4.4201e-13, 1.7953e6, 9.3046e9, phase.y),
        bump(5.2481e-13, 2.2084e6, 6.6121e9, phase.z),
    ) / 1.0685e-7;
    Vec3::new(
        3.240_454 * xyz.x - 1.537_138_5 * xyz.y - 0.498_531_4 * xyz.z,
        -0.969_266 * xyz.x + 1.876_010_8 * xyz.y + 0.041_556 * xyz.z,
        0.055_643_4 * xyz.x - 0.204_025_9 * xyz.y + 1.057_225_2 * xyz.z,
    ) / Vec3::new(1.204_784, 0.948_301, 0.908_843)
}

// ---- Fuzz -------------------------------------------------------------------------------------

/// What fuzz sends back of light from everywhere (Zeltner and others 2022; MaterialX's fit).
pub fn fuzz_albedo(cos: f32, roughness: f32) -> f32 {
    let (x, y) = (cos.clamp(0.0, 1.0), roughness.clamp(0.01, 1.0));
    let s = y * (0.020_660_7 + 1.584_91 * y) / (0.037_942_4 + y * (1.322_27 + y));
    let m = y * (-0.193_854 + y * (-1.148_85 + y * (1.793_2 - 0.959_43 * y * y))) / (0.046_391 + y);
    let o =
        y * (0.000_654_023 + (-0.020_781_8 + 0.119_681 * y) * y) / (1.262_64 + y * (-1.920_21 + y));
    let e = (x - m) / s;
    ((-0.5 * e * e).exp() / (s * (2.0 * PI).sqrt()) + o).clamp(0.0, 1.0)
}

/// The numbers of the transform that makes a cosine lobe fuzz's.
fn fuzz_transform(cos: f32, roughness: f32) -> Vec2 {
    let (x, y) = (cos.clamp(0.0, 1.0), roughness.clamp(0.01, 1.0));
    Vec2::new(
        (2.581_26 * x + 0.813_703 * y) * y / (1.0 + 0.310_327 * x * x + 2.609_94 * x * y),
        (1.0 - x).sqrt() * (y - 1.0) * y * y * y
            / (0.000_025_405_3 + 1.712_28 * x - 1.715_06 * x * y + 1.341_74 * y * y),
    )
}

/// The frame fuzz is seen in: the first axis towards the view, along the surface.
fn fuzz_frame(v: Vec3) -> Vec2 {
    let along = Vec2::new(v.x, v.y);
    let l = along.length();
    if l > 1e-6 { along / l } else { Vec2::X }
}

/// How light from `l` (in the surface's frame) is spread by fuzz seen from `v`: with the cosine in
/// it, it sums to 1 over the hemisphere.
pub fn fuzz_lobe(v: Vec3, l: Vec3, roughness: f32) -> f32 {
    if l.z <= 0.0 {
        return 0.0;
    }
    let m = fuzz_transform(v.z, roughness);
    let f = fuzz_frame(v);
    let w = Vec3::new(l.x * f.x + l.y * f.y, l.y * f.x - l.x * f.y, l.z);
    let o = Vec3::new(m.x * w.x + m.y * w.z, m.x * w.y, w.z);
    let k = m.x / o.length_squared();
    o.z / PI * k * k
}

/// A direction by [`fuzz_lobe`].
pub fn sample_fuzz(v: Vec3, roughness: f32, u: Vec2) -> Vec3 {
    let m = fuzz_transform(v.z, roughness);
    let f = fuzz_frame(v);
    let o = sample_cosine(u);
    let w = Vec3::new((o.x - m.y * o.z) / m.x, o.y / m.x, o.z).normalize();
    Vec3::new(w.x * f.x - w.y * f.y, w.x * f.y + w.y * f.x, w.z)
}

// ---- Diffuse ----------------------------------------------------------------------------------

/// A direction by its cosine.
pub fn sample_cosine(u: Vec2) -> Vec3 {
    let r = u.x.sqrt();
    let (sin, cos) = (2.0 * PI * u.y).sin_cos();
    Vec3::new(r * cos, r * sin, (1.0 - u.x).max(0.0).sqrt())
}

/// The shares of rough diffuse that the first bounce and the ones after it have (the energy
/// preserving Oren-Nayar of Portsmouth, Kutz and Hill).
const FON_A: f32 = 0.5 - 2.0 / (3.0 * PI);
const FON_B: f32 = 2.0 / 3.0 - 28.0 / (15.0 * PI);

fn fon_albedo(cos: f32, roughness: f32) -> f32 {
    let m = 1.0 - cos;
    let g = m * (0.057_108_53 + m * (0.491_881_88 + m * (-0.332_181_45 + m * 0.071_443)));
    (1.0 + roughness * g) / (1.0 + FON_A * roughness)
}

/// Rough diffuse of colour `rho`, without the cosine.
pub fn diffuse(rho: Vec3, roughness: f32, v: Vec3, l: Vec3) -> Vec3 {
    if roughness <= 0.0 {
        return rho / PI;
    }
    let (cv, cl) = (v.z.max(1e-4), l.z.max(1e-4));
    let s = v.dot(l) - cv * cl;
    let s = if s > 0.0 { s / cv.max(cl) } else { s };
    let af = 1.0 / (1.0 + FON_A * roughness);
    let once = rho / PI * af * (1.0 + roughness * s);
    let average = af * (1.0 + FON_B * roughness);
    let (ev, el) = (fon_albedo(cv, roughness), fon_albedo(cl, roughness));
    let more = rho * rho * average / (Vec3::ONE - rho * (1.0 - average)).max(Vec3::splat(1e-4));
    once + more / PI * (1.0 - ev).max(1e-7) * (1.0 - el).max(1e-7) / (1.0 - average).max(1e-7)
}

// ---- The surface ------------------------------------------------------------------------------

/// The parts of the surface, as strong as they are seen from one direction.
#[derive(Debug, Clone, Copy)]
pub struct Lobes {
    /// Of the fuzz: its colour times what it sends back, how rough it is.
    pub fuzz: Vec3,
    pub fuzz_roughness: f32,
    /// Of the coat: how much of it there is (under the fuzz), its Fresnel and facets.
    pub coat: Vec3,
    pub coat_fresnel: Fresnel,
    pub coat_alpha: Vec2,
    pub coat_roughness: f32,
    /// The base's facets, and its roughness (a rough coat makes it rougher).
    pub alpha: Vec2,
    pub roughness: f32,
    pub metal: Vec3,
    pub metal_fresnel: Fresnel,
    pub gloss: Vec3,
    pub gloss_fresnel: Fresnel,
    /// What gets under the dielectric's surface, by what becomes of it: these are colours.
    pub diffuse: Vec3,
    pub diffuse_roughness: f32,
    pub subsurface: Vec3,
    /// How much light goes under the surface (its colour is what comes out again).
    pub under: Vec3,
    /// What goes through (without the dielectric's Fresnel, which counts facet by facet).
    pub through: Vec3,
    /// What light from inside the coat is multiplied by on its way out (emission).
    pub over: Vec3,
    /// How much of the transmission's colour is the surface's (0 where it is the inside's).
    pub eta: f32,
}

impl Point {
    /// The Fresnel curve with the film on it, as seen at `cos`.
    fn filmed(&self, f: Fresnel, cos: f32) -> Fresnel {
        if self.film <= 0.0 {
            return f;
        }
        let film = film_reflection(self.film_ior, cos, self.film_thickness * 1000.0, f.f0);
        let mixed = f.at(cos).lerp(film, self.film.min(1.0));
        Fresnel::through(mixed, cos)
    }

    /// What is seen from `cos` off the base's normal, and `coat_cos` off the coat's.
    pub fn lobes(&self, cos: f32, coat_cos: f32) -> Lobes {
        let (cos, coat_cos) = (cos.clamp(1e-3, 1.0), coat_cos.clamp(1e-3, 1.0));
        let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
        // Fuzz.
        let fuzz = self.fuzz * fuzz_albedo(cos, self.fuzz_roughness);
        let under_fuzz = 1.0 - fuzz;
        // Coat.
        let coat_f0 = f0_of(self.coat_ior);
        let coat_fresnel = Fresnel::dielectric(coat_f0);
        let coat = albedo(&coat_fresnel, coat_cos, self.coat_roughness);
        // The light that is sent back and forth under the coat, and lost to the base each time.
        let inside = 1.0 - (1.0 - coat_f0) / (self.coat_ior * self.coat_ior);
        let base = (self.base_color.lerp(
            self.subsurface_color,
            self.subsurface * (1.0 - self.metalness),
        ))
        .clamp(Vec3::ZERO, Vec3::ONE);
        let darker = Vec3::splat(1.0 - inside) / (Vec3::ONE - base * inside);
        let darkening = Vec3::ONE.lerp(darker, self.coat * self.coat_darkening);
        let tint = Vec3::ONE.lerp(self.coat_color, self.coat) * darkening;
        let under_coat = tint * mix(1.0, 1.0 - coat.all.x, self.coat) * under_fuzz;
        // The base.
        let rougher = (self.roughness.powi(4) + 2.0 * self.coat_roughness.powi(4))
            .min(1.0)
            .powf(0.25);
        let roughness = mix(self.roughness, rougher, self.coat);
        let ratio = self.ior / self.coat_ior;
        let eta = mix(self.ior, ratio.max(1.0 / ratio), self.coat);
        let f0 = (self.specular_level * f0_of(eta)).clamp(0.0, 0.9999);
        let gloss_fresnel = self.filmed(Fresnel::dielectric(f0), cos);
        let metal_fresnel = self.filmed(
            Fresnel::metal(
                self.base_color.clamp(Vec3::ZERO, Vec3::ONE),
                self.specular_color,
            ),
            cos,
        );
        let gloss = albedo(&gloss_fresnel, cos, roughness);
        let metal = albedo(&metal_fresnel, cos, roughness);
        let dielectric = under_coat * (1.0 - self.metalness);
        let inner = dielectric * (Vec3::ONE - gloss.all) * (1.0 - self.transmission);
        Lobes {
            fuzz: self.fuzz_color * fuzz,
            fuzz_roughness: self.fuzz_roughness,
            coat: coat.again * self.coat * under_fuzz,
            coat_fresnel,
            coat_alpha: alphas(self.coat_roughness, 0.0),
            coat_roughness: self.coat_roughness,
            alpha: alphas(roughness, self.anisotropy),
            roughness,
            metal: under_coat * metal.again * self.metalness * self.specular_level.min(1.0),
            metal_fresnel,
            gloss: dielectric * gloss.again * self.specular_color,
            gloss_fresnel,
            diffuse: inner * self.base_color * (1.0 - self.subsurface),
            diffuse_roughness: self.diffuse_roughness,
            subsurface: inner * self.subsurface_color * self.subsurface,
            under: inner * self.subsurface,
            through: dielectric * self.transmission,
            over: Vec3::ONE.lerp(self.coat_color, self.coat) * under_fuzz,
            eta: self.ior,
        }
    }
}

/// A highlight's light from `l` to `v` (both in the surface's frame), with the cosine, and
/// without its Fresnel; and the cosine that is to be taken at.
pub fn highlight(v: Vec3, l: Vec3, a: Vec2) -> (f32, f32) {
    if l.z <= 0.0 || v.z <= 0.0 {
        return (0.0, 1.0);
    }
    let h = (v + l).normalize();
    let g = 1.0 / (1.0 + smith(v, a) + smith(l, a));
    (d_ggx(h, a) * g / (4.0 * v.z), v.dot(h).clamp(0.0, 1.0))
}

impl Lobes {
    /// Light from `l` sent to `v` by what lies on and in the surface, with the cosine: both in the
    /// base's frame, and in the coat's. (Not what goes through.) Light that gets under it is
    /// taken to come out where it went in.
    pub fn reflected(&self, v: Vec3, l: Vec3, coat_v: Vec3, coat_l: Vec3) -> Vec3 {
        self.reflected_here(v, l, coat_v, coat_l) + self.subsurface / PI * l.z.max(0.0)
    }

    /// [`Lobes::reflected`] without what gets under the surface.
    pub fn reflected_here(&self, v: Vec3, l: Vec3, coat_v: Vec3, coat_l: Vec3) -> Vec3 {
        let mut sum = self.fuzz * fuzz_lobe(v, l, self.fuzz_roughness);
        if self.coat.x > 0.0 {
            let (s, vh) = highlight(coat_v, coat_l, self.coat_alpha);
            sum += self.coat * self.coat_fresnel.at(vh) * s;
        }
        if l.z > 0.0 {
            let (s, vh) = highlight(v, l, self.alpha);
            sum += (self.metal * self.metal_fresnel.at(vh)
                + self.gloss * self.gloss_fresnel.at(vh))
                * s;
            sum += diffuse(self.diffuse, self.diffuse_roughness, v, l) * l.z;
        }
        sum
    }

    /// What is seen in light of 1 from everywhere, without what goes through.
    pub fn in_even_light(&self, cos: f32, coat_cos: f32) -> Vec3 {
        let part = |w: Vec3, f: &Fresnel, cos: f32, r: f32| {
            let a = albedo(f, cos, r);
            w * a.all / a.again
        };
        self.fuzz
            + part(self.coat, &self.coat_fresnel, coat_cos, self.coat_roughness)
            + part(self.metal, &self.metal_fresnel, cos, self.roughness)
            + part(self.gloss, &self.gloss_fresnel, cos, self.roughness)
            + self.diffuse
            + self.subsurface
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn towards(cos: f32) -> Vec3 {
        Vec3::new((1.0 - cos * cos).sqrt(), 0.0, cos)
    }

    /// Light of 1 from everywhere, seen from `v`: summed over the hemisphere.
    fn furnace(p: &Point, v: Vec3) -> Vec3 {
        const N: u32 = 200;
        let lobes = p.lobes(v.z, v.z);
        let mut sum = Vec3::ZERO;
        for i in 0..N {
            for j in 0..N {
                // Even in the cosine's square root and round.
                let z = ((i as f32 + 0.5) / N as f32).powi(2);
                let phi = 2.0 * PI * (j as f32 + 0.5) / N as f32;
                let r = (1.0 - z * z).sqrt();
                let l = Vec3::new(r * phi.cos(), r * phi.sin(), z);
                sum += lobes.reflected(v, l, v, l) * 2.0 * z.sqrt();
            }
        }
        sum * 2.0 * PI / (N * N) as f32
    }

    #[test]
    fn settings_are_checked_and_keep_their_defaults_out_of_files() {
        let mut s = SurfaceSettings::default();
        assert!(s.is_default() && s.validate().is_ok());
        let kept: SurfaceSettings = serde_json::from_str("{\"ior\": 1.33}").expect("partial");
        assert_eq!((kept.ior, kept.coat_ior), (1.33, 1.6));
        assert!(serde_json::from_str::<SurfaceSettings>("{\"iro\": 1.33}").is_err());
        s.ior = 0.2;
        assert!(s.validate().is_err_and(|e| e.contains("ior")));
        s = SurfaceSettings {
            subsurface_radius_scale: [0.0, 2.0, 0.0],
            ..Default::default()
        };
        assert!(s.validate().is_err());
        s.subsurface_radius_scale = [0.0, f32::NAN, 0.0];
        assert!(s.validate().is_err());
    }

    /// Fuzz, rough diffuse and the facets a view sees are shares: over all directions they make
    /// one.
    #[test]
    fn what_is_spread_is_all_there() {
        for cos in [0.15, 0.5, 0.95] {
            let v = towards(cos);
            for r in [0.2, 0.5, 1.0] {
                let n = 600;
                let (mut fuzz, mut clay, mut facets) = (0.0f64, 0.0f64, 0.0f64);
                for i in 0..n {
                    for j in 0..n {
                        let z = (i as f32 + 0.5) / n as f32;
                        let phi = 2.0 * PI * (j as f32 + 0.5) / n as f32;
                        let s = (1.0 - z * z).sqrt();
                        let l = Vec3::new(s * phi.cos(), s * phi.sin(), z);
                        fuzz += f64::from(fuzz_lobe(v, l, r));
                        clay += f64::from(diffuse(Vec3::ONE, r, v, l).x * z);
                        // (Facets crowd about the normal: so do the places they are asked at.)
                        let t = 1.0 - z;
                        let z = 1.0 - t * t * t;
                        let s = (1.0 - z * z).sqrt();
                        let h = Vec3::new(s * phi.cos(), s * phi.sin(), z);
                        let a = alphas(r, 0.4);
                        let seen = d_ggx(h, a) * v.dot(h).max(0.0) / (1.0 + smith(v, a)) / v.z;
                        facets += f64::from(seen * 3.0 * t * t);
                    }
                }
                let k = 2.0 * std::f64::consts::PI / f64::from(n * n);
                assert!(
                    (fuzz * k - 1.0).abs() < 0.02,
                    "fuzz {cos} {r}: {}",
                    fuzz * k
                );
                assert!(
                    (clay * k - 1.0).abs() < 0.01,
                    "clay {cos} {r}: {}",
                    clay * k
                );
                assert!(
                    (facets * k - 1.0).abs() < 0.03,
                    "facets {cos} {r}: {}",
                    facets * k
                );
            }
        }
    }

    /// Directions drawn by a lobe are spread as the lobe says: averages over them agree.
    #[test]
    fn samples_are_spread_as_their_lobes_are() {
        let v = towards(0.4);
        for r in [0.3f32, 0.8] {
            const N: u32 = 1 << 15;
            let (mut drawn, mut summed) = (Vec3::ZERO, Vec3::ZERO);
            for k in 0..N {
                let u = Vec2::new((k as f32 + 0.5) / N as f32, radical_inverse(k));
                drawn += sample_fuzz(v, r, u) / N as f32;
            }
            let n = 700;
            for i in 0..n {
                for j in 0..n {
                    let z = (i as f32 + 0.5) / n as f32;
                    let phi = 2.0 * PI * (j as f32 + 0.5) / n as f32;
                    let s = (1.0 - z * z).sqrt();
                    let l = Vec3::new(s * phi.cos(), s * phi.sin(), z);
                    summed += l * fuzz_lobe(v, l, r) * 2.0 * PI / (n * n) as f32;
                }
            }
            assert!((drawn - summed).length() < 0.02, "{r}: {drawn} {summed}");
        }
    }

    /// White surfaces in even light are as bright as the light: nothing is made or lost by the
    /// layers, whatever they are and wherever they are seen from.
    #[test]
    fn white_surfaces_vanish_in_even_white_light() {
        let white = Point {
            base_color: Vec3::ONE,
            subsurface_color: Vec3::ONE,
            coat_darkening: 0.0,
            ..Default::default()
        };
        for (name, p) in [
            ("glossy", white),
            (
                "rough",
                Point {
                    roughness: 1.0,
                    ..white
                },
            ),
            (
                "clay",
                Point {
                    diffuse_roughness: 1.0,
                    roughness: 0.8,
                    ..white
                },
            ),
            (
                "metal",
                Point {
                    metalness: 1.0,
                    ..white
                },
            ),
            (
                "rough metal",
                Point {
                    metalness: 1.0,
                    roughness: 0.9,
                    ..white
                },
            ),
            (
                "half metal",
                Point {
                    metalness: 0.5,
                    roughness: 0.6,
                    ..white
                },
            ),
            (
                "coated",
                Point {
                    coat: 1.0,
                    coat_roughness: 0.4,
                    ..white
                },
            ),
            (
                "half coated",
                Point {
                    coat: 0.5,
                    coat_roughness: 0.3,
                    metalness: 1.0,
                    ..white
                },
            ),
            ("velvet", Point { fuzz: 1.0, ..white }),
            (
                "skin",
                Point {
                    subsurface: 0.7,
                    roughness: 0.5,
                    ..white
                },
            ),
            (
                "all",
                Point {
                    coat: 0.8,
                    coat_roughness: 0.5,
                    fuzz: 0.6,
                    metalness: 0.3,
                    subsurface: 0.4,
                    roughness: 0.7,
                    ..white
                },
            ),
        ] {
            for cos in [0.2, 0.6, 1.0] {
                let v = towards(cos);
                let summed = furnace(&p, v);
                let known = p.lobes(cos, cos).in_even_light(cos, cos);
                assert!(
                    (summed.x - 1.0).abs() < 0.035,
                    "{name} at {cos}: {summed}, by the table {known}"
                );
                assert!(
                    (summed - known).abs().max_element() < 0.035,
                    "{name} at {cos}"
                );
            }
        }
    }

    #[test]
    fn parameters_do_what_they_are_called() {
        let even = |p: Point, cos| p.lobes(cos, cos).in_even_light(cos, cos);
        let plain = Point::default();
        // The usual dielectric sends back 4% straight on.
        assert!((plain.lobes(1.0, 1.0).gloss_fresnel.at(1.0).x - 0.04).abs() < 1e-6);
        let dull = Point {
            specular_level: 0.0,
            ..plain
        };
        assert_eq!(dull.lobes(0.3, 0.3).gloss_fresnel.at(0.1), Vec3::ZERO);
        // A metal has its colour straight on and white edges, or edges of the colour it is given.
        let gold = Vec3::new(1.0, 0.7, 0.3);
        let metal = Fresnel::metal(gold, Vec3::ONE);
        assert!((metal.at(1.0) - gold).length() < 1e-5 && metal.at(0.0).min_element() > 0.99);
        let edge = Vec3::new(0.2, 0.5, 1.0);
        let tinted = Fresnel::metal(gold, edge);
        assert!((tinted.at(EDGE) - metal.at(EDGE) * edge).length() < 1e-4);
        // Highlights are stretched along the tangent.
        let a = alphas(0.5, 0.8);
        assert!(a.x > 3.0 * a.y);
        assert_eq!(alphas(0.5, 0.0), Vec2::splat(0.25));
        // A coat tints, darkens, and makes what is under it rougher.
        let coated = Point {
            coat: 1.0,
            coat_color: Vec3::new(1.0, 0.2, 0.2),
            ..plain
        };
        let (under, over) = (even(plain, 0.9), even(coated, 0.9));
        assert!(over.y < 0.4 * under.y && over.x < under.x && over.x > 2.0 * over.y);
        let misty = Point {
            coat: 1.0,
            coat_roughness: 0.6,
            ..plain
        };
        assert!(misty.lobes(1.0, 1.0).roughness > plain.roughness + 0.2);
        // Fuzz is brightest at the edges.
        let black = Point {
            base_color: Vec3::ZERO,
            specular_level: 0.0,
            ..plain
        };
        let velvet = Point { fuzz: 1.0, ..black };
        assert!(even(velvet, 0.05).x > 3.0 * even(velvet, 1.0).x);
        // What goes through is not diffuse.
        let glass = Point {
            transmission: 1.0,
            ..plain
        };
        let l = glass.lobes(0.8, 0.8);
        assert!(l.diffuse == Vec3::ZERO && l.through.x > 0.99);
    }

    /// A film shows colours that change with its thickness and the angle, and none at all when it
    /// is not there.
    #[test]
    fn a_thin_film_shimmers() {
        let f0 = Vec3::splat(0.04);
        let bare = Fresnel::dielectric(0.04);
        for cos in [0.3, 0.7, 1.0] {
            let none = film_reflection(1.4, cos, 0.0, f0);
            assert!((none - bare.at(cos)).abs().max_element() < 0.01, "{none}");
        }
        let hue = |t: f32, cos: f32| {
            let c = film_reflection(1.4, cos, t, Vec3::splat(0.5));
            assert!(c.min_element() >= 0.0 && c.max_element() <= 1.0);
            c / c.element_sum()
        };
        let mut apart = 0.0f32;
        for t in [200.0, 300.0, 400.0, 500.0, 600.0] {
            apart = apart.max((hue(t, 1.0) - hue(t + 50.0, 1.0)).length());
            assert!((hue(t, 1.0) - hue(t, 0.4)).length() > 0.005);
        }
        assert!(apart > 0.05, "{apart}");
        // Very thick films are colourless again.
        let thick = film_reflection(1.4, 1.0, 20_000.0, f0);
        assert!((thick - Vec3::splat(thick.x)).length() < 0.01, "{thick}");
    }
}
