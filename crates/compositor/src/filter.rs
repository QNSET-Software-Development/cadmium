//! Filter-layer arithmetic shared by the CPU reference and the GPU port (`composite.wgsl`).
//!
//! Filters that read the texels around each one are computed from a *field*: the stack below
//! the filter, sampled on a lattice of cells `g` texels wide (one texel for narrow blurs; wide
//! blurs use about [`CELLS_PER_RADIUS`] cells per radius, so their cost and memory do not grow
//! with the radius). Wide cells are averaged level by level ([`field_levels`]), so every texel
//! of a cell counts. A cell averages the texels of an island in it (of two islands at most),
//! and with them the texels of that island's apron: what lies beyond the island's border across
//! a seam (see [`crate::seams`]). Blurs run over the cells of an island and its apron (rows,
//! then columns) and are read back at a texel by interpolating the cells of its island, so a
//! blur goes on across UV seams as the surface does.

use cadmium_document::levels;
use cadmium_material::color::{linear_to_srgb, srgb_to_linear};
use cadmium_material::normal::reoriented_blend;
use cadmium_material::{Channel, Semantics};
use glam::{Vec3, Vec4};

/// Lattice cells per blur radius for wide blurs (narrow ones use one cell per texel).
pub const CELLS_PER_RADIUS: f32 = 8.0;

/// Texels sampled along each axis of a lattice cell, at most. A GPU thread computes one cell, so
/// this bounds its work. Wider cells are averaged from finer ones ([`field_levels`]); only the
/// finest cells of a lattice coarsened for lack of memory are sampled sparsely.
pub const MAX_CELL_SAMPLES: u32 = 4;

/// Cells of one lattice averaged into a cell of the next along each axis, at most (also a
/// bound on a GPU thread's work).
pub const MAX_REDUCE: u32 = 4;

/// Taps on each side of a blur pass, at most (also a bound on a GPU thread's work; lattices are
/// spaced so a blur needs no more).
pub const MAX_FIELD_TAPS: i32 = 16;

/// Texel offsets, within a cell `g` texels wide, of the samples along each axis that make up
/// the cell's average: every texel up to [`MAX_CELL_SAMPLES`], else that many spread evenly.
pub fn cell_samples(g: u32) -> impl Iterator<Item = u32> {
    let k = g.min(MAX_CELL_SAMPLES);
    (0..k).map(move |i| (2 * i + 1) * g / (2 * k))
}

/// Texels per lattice cell for a blur of `r` texels (in a full-size tile): about
/// `r / CELLS_PER_RADIUS`, rounded down to a product of twos and threes, so that the cells can
/// be averaged level by level ([`field_levels`]).
pub fn field_spacing(r: f32) -> u32 {
    let most = ((r / CELLS_PER_RADIUS).floor() as u32).max(1);
    let mut best = 1;
    let mut twos = 1u32;
    while twos <= most {
        let mut g = twos;
        while g <= most {
            best = best.max(g);
            g = g.saturating_mul(3);
        }
        twos = twos.saturating_mul(2);
    }
    best
}

/// The lattices a field with cells `g` texels wide is averaged through, finest first, ending
/// with `g`. The cells of the first are at most [`MAX_CELL_SAMPLES`] texels wide and average
/// every texel in them; a cell of each further one averages the (at most [`MAX_REDUCE`]^2) cells
/// of the one before that it covers. So a wide cell's average is over all of its texels, with
/// bounded work per cell at every level. (A `g` that is not a product of twos and threes, which
/// [`field_spacing`] never gives, starts with a wider lattice, sampled sparsely.)
pub fn field_levels(g: u32) -> Vec<u32> {
    let mut factors = Vec::new();
    let mut rest = g.max(1);
    while let Some(f) = [4, 3, 2].into_iter().find(|f| rest.is_multiple_of(*f)) {
        factors.push(f);
        rest /= f;
    }
    let mut level = rest;
    let mut levels = Vec::with_capacity(factors.len() + 1);
    for (k, f) in factors.into_iter().enumerate() {
        if k == 0 && level == 1 {
            level = f;
            continue;
        }
        levels.push(level);
        level *= f;
    }
    levels.push(level);
    levels
}

/// Taps on each side of a blur pass of `r` texels over cells `g` texels apart, or `None` below
/// half a texel (no blur).
pub fn field_taps(r: f32, g: u32) -> Option<i32> {
    (r >= 0.5).then(|| ((r / g as f32).ceil() as i32).min(MAX_FIELD_TAPS))
}

/// Weight of the tap `j` cells (`g` texels each) from the centre of a blur of `r` texels: a
/// Gaussian with sigma = half the radius.
pub fn field_weight(j: i32, g: u32, r: f32) -> f32 {
    let t = (j * g as i32) as f32 / r;
    (-2.0 * t * t).exp()
}

/// Texels a blur-based filter of `radius` (a fraction of a `width`-texel tile) reads around a
/// texel along each axis: the blur's taps plus the cells interpolated.
pub fn blur_reach(radius: f32, width: u32) -> u32 {
    let r = radius.max(0.0) * width as f32;
    let g = field_spacing(r);
    (field_taps(r, g).unwrap_or(0) as u32 + 2) * g
}

/// How far beyond an island's border (measured from the border; the island owns `gutter` texels
/// past it) a blur of `r` texels over cells `g` texels apart reads the island's apron: its taps
/// along rows and then columns, and the cells interpolated.
pub fn blur_apron(r: f32, g: u32, gutter: f32) -> f32 {
    let taps = field_taps(r, g).unwrap_or(0) as f32;
    1.5 * (taps + 2.0) * g as f32 + gutter + 2.0
}

/// As [`blur_apron`], for a filter reading up to `reach` texels from a texel.
pub fn tap_apron(reach: u32, gutter: f32) -> f32 {
    reach as f32 + gutter + 2.0
}

/// Texels an emboss of `radius` (a fraction of a `width`-texel tile) reads around a texel.
pub fn tap_reach(radius: f32, width: u32) -> u32 {
    (radius.max(0.0) * width as f32).ceil() as u32 + 1
}

/// The texel offset an emboss `r` texels long lit from `angle` (turns; 0 = from +u, 1/4 = from
/// +v) samples towards the light.
pub fn emboss_offset(r: f32, angle: f32) -> (i64, i64) {
    let (s, c) = (angle * std::f32::consts::TAU).sin_cos();
    ((c * r).round() as i64, (-s * r).round() as i64)
}

/// `v` in the space value filters work in: colours sRGB-encoded, height's -1...1 mapped to 0...1
/// (mid-grey at 0), other channels as they are.
fn to_unit(v: Vec3, channel: Channel) -> Vec3 {
    match channel {
        c if c.semantics() == Semantics::Color => {
            let e = v.max(Vec3::ZERO);
            Vec3::new(
                linear_to_srgb(e.x),
                linear_to_srgb(e.y),
                linear_to_srgb(e.z),
            )
        }
        Channel::Height => (v + Vec3::ONE) * 0.5,
        _ => v,
    }
}

fn from_unit(v: Vec3, channel: Channel) -> Vec3 {
    match channel {
        c if c.semantics() == Semantics::Color => Vec3::new(
            srgb_to_linear(v.x),
            srgb_to_linear(v.y),
            srgb_to_linear(v.z),
        ),
        Channel::Height => v * 2.0 - Vec3::ONE,
        _ => v,
    }
}

/// Levels on each component (see [`cadmium_document::levels`]).
pub fn levels_filter(v: Vec4, channel: Channel, low: f32, high: f32, gamma: f32) -> Vec4 {
    let u = to_unit(v.truncate(), channel);
    let l = |x: f32| levels(x, low, high, gamma);
    from_unit(Vec3::new(l(u.x), l(u.y), l(u.z)), channel).extend(v.w)
}

/// Colour correction: hue rotation about the grey axis (`hue` in turns) and saturation for
/// colours, then contrast about mid-grey and brightness for every channel.
pub fn color_correct(
    v: Vec4,
    channel: Channel,
    hue: f32,
    saturation: f32,
    brightness: f32,
    contrast: f32,
) -> Vec4 {
    let mut u = to_unit(v.truncate(), channel);
    if channel.semantics() == Semantics::Color {
        let (s, c) = (hue * std::f32::consts::TAU).sin_cos();
        let k = Vec3::splat(1.0 / 3f32.sqrt());
        u = u * c + k.cross(u) * s + k * k.dot(u) * (1.0 - c);
        let luma = u.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        u = Vec3::splat(luma) + (u - Vec3::splat(luma)) * saturation;
    }
    u = (u - Vec3::splat(0.5)) * contrast + Vec3::splat(0.5 + brightness);
    from_unit(u, channel).extend(v.w)
}

/// High pass: `v` minus its blur `blurred`, around mid-grey.
pub fn high_pass(v: Vec4, blurred: Vec4, channel: Channel) -> Vec4 {
    let u = to_unit(v.truncate(), channel) - to_unit(blurred.truncate(), channel);
    from_unit(u + Vec3::splat(0.5), channel).extend(v.w)
}

/// Emboss: the difference between the values towards (`ahead`) and away from (`behind`) the
/// light, `strength` times, around mid-grey.
pub fn emboss(v: Vec4, ahead: Vec4, behind: Vec4, strength: f32, channel: Channel) -> Vec4 {
    let d = to_unit(ahead.truncate(), channel) - to_unit(behind.truncate(), channel);
    from_unit(Vec3::splat(0.5) + d * strength, channel).extend(v.w)
}

/// Height over which a bevel's area fades in around its threshold (an anti-aliased edge).
pub const BEVEL_SOFTNESS: f32 = 0.02;

/// What a bevel blurs: 1 where height is above `threshold`, else 0 (fading over
/// [`BEVEL_SOFTNESS`] around it).
pub fn bevel_input(v: Vec4, threshold: f32) -> Vec4 {
    Vec4::splat(((v.x - threshold) / BEVEL_SOFTNESS + 0.5).clamp(0.0, 1.0))
}

/// Bevel: inside the raised area, height falls towards `threshold` where the blurred area
/// (`blurred`, from [`bevel_input`]) is below 3/4 full, reaching it at the area's edge.
pub fn bevel(v: Vec4, blurred: Vec4, threshold: f32) -> Vec4 {
    if v.x <= threshold {
        return v;
    }
    let ramp = (2.0 * blurred.x - 1.0).clamp(0.0, 1.0);
    let h = threshold + (v.x - threshold) * ramp;
    Vec4::new(h, h, h, v.w)
}

/// Gradient map: the brightness of colour `v` (as it looks) picks a colour between the
/// `count` stops `[position, r, g, b]` (linear colours, blended as they look).
pub fn gradient_map(v: Vec4, channel: Channel, stops: &[[f32; 4]], count: u32) -> Vec4 {
    let u = to_unit(v.truncate(), channel);
    let t = u.dot(Vec3::new(0.2126, 0.7152, 0.0722)).clamp(0.0, 1.0);
    let stops = &stops[..(count as usize).clamp(1, stops.len())];
    let look = |s: &[f32; 4]| {
        Vec3::new(
            linear_to_srgb(s[1]),
            linear_to_srgb(s[2]),
            linear_to_srgb(s[3]),
        )
    };
    let mut c = look(&stops[0]);
    for w in stops.windows(2) {
        if t > w[0][0] {
            let span = (w[1][0] - w[0][0]).max(1e-6);
            let f = ((t - w[0][0]) / span).clamp(0.0, 1.0);
            c = look(&w[0]).lerp(look(&w[1]), f);
        }
    }
    from_unit(c, channel).extend(v.w)
}

/// Height to normal: normal `v` with the slopes of the height around it (left, right, above,
/// below; central differences on a tile of `side` texels, like [`crate::height_normal`]) added,
/// `strength` times.
pub fn height_to_normal(
    v: Vec4,
    [left, right, up, down]: [f32; 4],
    side: f32,
    strength: f32,
) -> Vec4 {
    let du = (right - left) * 0.5 * side;
    let dv = (down - up) * 0.5 * side;
    if du == 0.0 && dv == 0.0 {
        // Flat: the normal is unchanged (blending with +Z would only add rounding noise).
        return v;
    }
    let k = crate::HEIGHT_NORMAL_SCALE * strength;
    let detail = Vec3::new(-k * du, k * dv, 1.0).normalize();
    reoriented_blend(v.truncate().normalize_or(Vec3::Z), detail).extend(v.w)
}

/// Scales normal to height integrates over (each half the one before, from the filter's
/// radius down).
pub const HEIGHT_OCTAVES: usize = 8;

/// The blur radii (fractions of the texture width) normal to height sums over: `radius` and
/// its halves.
pub fn height_octaves(radius: f32) -> [f32; HEIGHT_OCTAVES] {
    std::array::from_fn(|k| radius.max(0.0) / (1u32 << k) as f32)
}

/// The slope, per texel of a tile of `side` texels, of the height that tangent-space normal `n`
/// describes: what [`height_to_normal`] at strength 1 would have made `n` from.
pub fn normal_slope(n: Vec3, side: f32) -> glam::Vec2 {
    let z = n.z.max(0.05) * crate::HEIGHT_NORMAL_SCALE;
    glam::Vec2::new(-n.x, n.y) / (z * side)
}

/// The divergence of the slopes left, right, above and below a texel (central differences).
pub fn slope_divergence([left, right, up, down]: [glam::Vec2; 4]) -> f32 {
    0.5 * ((right.x - left.x) + (down.y - up.y))
}

/// The weight of an octave of normal to height: its blur of the divergence, over `r` texels,
/// stands for the scales around it. Height solves "its curvature is the divergence of the
/// slopes"; the solution is minus the sum over all scales of the divergence blurred to that
/// scale, each scale weighted by its variance (the heat kernel of the Laplacian, summed in
/// steps of a factor two).
pub fn height_octave_weight(r: f32) -> f32 {
    let sigma = 0.5 * r;
    -std::f32::consts::LN_2 * sigma * sigma
}

/// Bilinear weights of the four cells around texel `p` on a lattice `g` texels apart: the
/// lower cell and the fractions towards the next, along one axis.
pub fn lattice_coordinate(p: u32, g: u32) -> (i64, f32) {
    let u = (p as f32 + 0.5) / g as f32 - 0.5;
    let c = u.floor();
    (c as i64, u - c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_settings_change_nothing() {
        let v = Vec4::new(0.2, 0.5, 0.8, 1.0);
        for c in [Channel::BaseColor, Channel::Roughness, Channel::Height] {
            let a = color_correct(v, c, 0.0, 1.0, 0.0, 1.0);
            let b = levels_filter(v, c, 0.0, 1.0, 1.0);
            let h = high_pass(v, v, c);
            assert!((a - v).abs().max_element() < 1e-5, "{c:?} {a}");
            assert!((b - v).abs().max_element() < 1e-5, "{c:?} {b}");
            assert!(
                (to_unit(h.truncate(), c) - Vec3::splat(0.5))
                    .abs()
                    .max_element()
                    < 1e-5
            );
        }
        let n = Vec4::new(0.0, 0.0, 1.0, 1.0);
        assert_eq!(height_to_normal(n, [0.2; 4], 64.0, 1.0), n);
    }

    #[test]
    fn a_full_hue_turn_and_zero_saturation_behave() {
        let v = Vec4::new(0.6, 0.1, 0.05, 1.0);
        let turned = color_correct(v, Channel::BaseColor, 0.5, 1.0, 0.0, 1.0);
        assert!(turned.z > turned.x, "red turns towards cyan: {turned}");
        let grey = color_correct(v, Channel::BaseColor, 0.0, 0.0, 0.0, 1.0);
        assert!((grey.x - grey.y).abs() < 1e-5 && (grey.y - grey.z).abs() < 1e-5);
    }

    #[test]
    fn cells_sample_a_bounded_number_of_texels() {
        // Narrow cells average every texel, once.
        for g in 1..=MAX_CELL_SAMPLES {
            assert_eq!(
                cell_samples(g).collect::<Vec<_>>(),
                (0..g).collect::<Vec<_>>()
            );
        }
        // Wide ones (any spacing, coarsened up to 64x) a few, inside the cell and spread out.
        for g in (MAX_CELL_SAMPLES + 1)..=64 * 1024 {
            let o: Vec<u32> = cell_samples(g).collect();
            assert_eq!(o.len() as u32, MAX_CELL_SAMPLES);
            assert!(o.windows(2).all(|w| w[0] < w[1]) && o[o.len() - 1] < g);
        }
    }

    #[test]
    fn lattices_keep_wide_blurs_cheap() {
        assert_eq!(field_taps(0.3, 1), None);
        // Lattices are spaced so blurs stay within the tap bound (no cap reached in range).
        for r in (1..2000).map(|r| r as f32 * 0.5) {
            let t = field_taps(r, field_spacing(r)).expect("a blur");
            assert!(t <= MAX_FIELD_TAPS && (r / field_spacing(r) as f32).ceil() as i32 == t);
        }
        assert_eq!(field_spacing(3.0), 1);
        assert_eq!(field_taps(3.0, 1), Some(3));
        // A 400-texel blur: cells 48 texels wide (the product of twos and threes below 50), 9
        // taps a side.
        let g = field_spacing(400.0);
        assert_eq!(g, 48);
        assert_eq!(field_taps(400.0, g), Some(9));
        assert!(blur_reach(400.0 / 4096.0, 4096) >= 400);
        assert!(field_weight(0, g, 400.0) > field_weight(8, g, 400.0));
        assert_eq!(lattice_coordinate(7, 1), (7, 0.0));
        let (c, f) = lattice_coordinate(0, 4);
        assert_eq!(c, -1);
        assert!((f - 0.625).abs() < 1e-6);
    }

    #[test]
    fn slopes_of_a_normal_are_the_slopes_height_to_normal_made_it_from() {
        // A height rising 0.3 per tile in u and falling 0.1 in v, at strength 1.
        let size = 256.0;
        let (du, dv) = (0.3, -0.1);
        let flat = Vec4::new(0.0, 0.0, 1.0, 1.0);
        let slopes = [0.0, du / 256.0 * 2.0, 0.0, dv / 256.0 * 2.0];
        let n = height_to_normal(flat, slopes, size, 1.0);
        let g = normal_slope(n.truncate(), size);
        assert!(
            (g.x - du / 256.0).abs() < 1e-6 && (g.y - dv / 256.0).abs() < 1e-6,
            "{g}"
        );
        assert_eq!(normal_slope(Vec3::Z, size), glam::Vec2::ZERO);
        // A normal lying flat does not blow up.
        assert!(normal_slope(Vec3::X, size).is_finite());
        let v = glam::Vec2::new;
        assert_eq!(
            slope_divergence([v(1.0, 9.0), v(3.0, 9.0), v(9.0, 2.0), v(9.0, 5.0)]),
            2.5
        );
        let radii = height_octaves(0.08);
        assert_eq!((radii[0], radii[1], radii[7]), (0.08, 0.04, 0.08 / 128.0));
        assert!(height_octave_weight(8.0) < 0.0);
        assert_eq!(height_octave_weight(8.0), 4.0 * height_octave_weight(4.0));
    }

    #[test]
    fn wide_cells_are_averaged_level_by_level() {
        assert_eq!(field_levels(1), [1]);
        assert_eq!(field_levels(4), [4]);
        assert_eq!(field_levels(6), [3, 6]);
        assert_eq!(field_levels(48), [4, 16, 48]);
        assert_eq!(field_levels(96), [4, 16, 48, 96]);
        // Every spacing a blur can have (up to 10 % of an 8K tile, 819 texels): the finest
        // cells take in every texel, each level a bounded number of cells of the one before,
        // and there are few levels.
        for r in (1..1700).map(|r| r as f32 * 0.5) {
            let g = field_spacing(r);
            let levels = field_levels(g);
            assert!(levels[0] <= MAX_CELL_SAMPLES && *levels.last().expect("a level") == g);
            assert!(
                levels
                    .windows(2)
                    .all(|w| w[1] % w[0] == 0 && w[1] / w[0] <= MAX_REDUCE),
                "{r}: {levels:?}"
            );
            assert!(levels.len() <= 4, "{r}: {levels:?}");
            // And the lattice is no more than a third coarser than a cell every eighth of
            // the radius.
            assert!(g as f32 * 4.0 / 3.0 + 1.0 > (r / CELLS_PER_RADIUS).floor());
        }
        // A lattice of another spacing still ends with it.
        assert_eq!(field_levels(10), [5, 10]);
        assert_eq!(field_levels(7), [7]);
    }

    #[test]
    fn emboss_bevel_and_gradient_map_shape_values() {
        let flat = Vec4::splat(0.3);
        let lit = emboss(
            flat,
            Vec4::splat(0.5),
            Vec4::splat(0.3),
            1.0,
            Channel::Roughness,
        );
        assert!((lit.x - 0.7).abs() < 1e-6);
        assert_eq!(emboss_offset(2.0, 0.0), (2, 0));
        assert_eq!(emboss_offset(2.0, 0.25), (0, -2));
        // A raised plate: full height inside, sloping at the edge, untouched outside.
        let plate = Vec4::new(0.5, 0.5, 0.5, 1.0);
        assert_eq!(bevel(plate, Vec4::ONE, 0.0).x, 0.5);
        assert!((bevel(plate, Vec4::splat(0.75), 0.0).x - 0.25).abs() < 1e-6);
        assert_eq!(bevel(plate, Vec4::splat(0.4), 0.0).x, 0.0);
        assert_eq!(bevel(Vec4::ZERO, Vec4::ZERO, 0.0), Vec4::ZERO);
        let stops = [
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0; 4],
            [1.0; 4],
        ];
        let dark = gradient_map(Vec4::new(0.0, 0.0, 0.0, 1.0), Channel::BaseColor, &stops, 2);
        let light = gradient_map(Vec4::ONE, Channel::BaseColor, &stops, 2);
        assert!(dark.z > 0.99 && dark.x < 0.01, "{dark}");
        assert!(light.x > 0.99 && light.z < 0.01, "{light}");
    }
}
