//! A picture of the stroke a brush paints, for pickers: the brush drawn along a gentle curve on
//! a flat surface, with its shapes, dynamics, grain, tapers and variation, by the rules of the
//! CPU reference rasterizer.

use crate::alpha::AlphaLibrary;
use crate::brush::{BrushParams, Symmetry};
use crate::raster::{StrokeSetup, stamp};
use crate::stroke::{ChannelValues, Stroke, StrokeSample};
use cadmium_material::Channel;
use cadmium_material::color::{linear_to_srgb, quantize_u8};
use glam::{Vec3, Vec4};

/// Draws `brush` with paint of the linear colour `color` into a `width` * `height` picture:
/// straight sRGB with the paint's coverage as alpha.
pub fn stroke_preview(
    brush: &BrushParams,
    alphas: &AlphaLibrary,
    color: [f32; 3],
    width: u32,
    height: u32,
) -> Vec<u8> {
    // The strip is 2 high; the stroke keeps clear of its edges.
    let half_width = width as f32 / height.max(1) as f32;
    let mut b = brush.sanitized();
    b.radius = 0.52 / (1.0 + 0.45 * b.scatter + 0.25 * b.size_jitter);
    // Stamps set apart (rivets, buttons) are drawn small enough to show a few.
    if b.spacing > 0.6 {
        b.radius *= 0.8;
    }
    b.symmetry = Symmetry::default();
    b.occlusion = false;
    b.pressure_size = false;
    b.measured_fades = true;
    let reach = (half_width - b.radius * 0.9).max(0.1);
    let sway = (0.86 - b.radius * (1.0 + 0.5 * b.scatter)).max(0.0) * 0.9;
    let samples: Vec<StrokeSample> = (0..=48)
        .map(|i| {
            let t = i as f32 / 48.0 * 2.0 - 1.0;
            StrokeSample {
                position: Vec3::new(t * reach, -sway * (t * 2.6).sin(), 0.0),
                normal: Vec3::Z,
                view_dir: -Vec3::Z,
                pressure: 1.0,
                time: 0.0,
                surface: None,
                segment_start: false,
                uv: None,
                tangent: Some([1.0, 0.0, 0.0]),
                radius: None,
                opacity: None,
            }
        })
        .collect();
    let mut values = ChannelValues::new();
    values.insert(Channel::BaseColor, [color[0], color[1], color[2], 1.0]);
    let stroke = Stroke {
        tool: crate::Tool::Paint,
        brush: b,
        values,
        seed: 11,
        samples,
        view: None,
        options: Default::default(),
    };
    let setup = StrokeSetup::new(&stroke);
    let shapes = setup.shapes.map(|a| alphas.get(a));
    let grain = setup
        .grain
        .and_then(|(a, side, depth)| Some((alphas.get(a)?, side, depth)));
    let varies = setup.varies(0);
    let (w, h) = (width as i32, height as i32);
    let unit = 2.0 / height.max(1) as f32;
    let mut paint = vec![Vec4::ZERO; (width * height) as usize];
    for dab in stroke.dabs() {
        let deposit = setup.dab_value(0, &dab).truncate().extend(1.0);
        let shape = shapes[dab.shape as usize % shapes.len()];
        let column = |x: f32| ((x + half_width) / unit) as i32;
        let row = |y: f32| ((1.0 - y) / unit) as i32;
        let (cx, cy, r) = (dab.center.x, dab.center.y, dab.radius);
        for py in row(cy + r).max(0)..(row(cy - r) + 1).min(h) {
            for px in column(cx - r).max(0)..(column(cx + r) + 1).min(w) {
                let p = Vec3::new(
                    (px as f32 + 0.5) * unit - half_width,
                    1.0 - (py as f32 + 0.5) * unit,
                    0.0,
                );
                let f = stamp(&dab, p, setup.hardness, shape);
                if f <= 0.0 {
                    continue;
                }
                let limit = grain.map_or(1.0, |(image, side, depth)| {
                    1.0 - depth * (1.0 - image.tiled(p.x / side, p.y / side))
                });
                // As StrokeSession::apply_dab, over nothing.
                let at = &mut paint[(py * w + px) as usize];
                let a = dab.flow * f;
                let cap = setup.opacity * dab.opacity * limit;
                let m = at.w + (cap - at.w).max(0.0) * a;
                *at = if varies {
                    *at * (1.0 - a) + deposit * (m - (1.0 - a) * at.w)
                } else {
                    deposit * m
                };
            }
        }
    }
    paint
        .iter()
        .flat_map(|v| {
            let c = if v.w > 0.0 {
                v.truncate() / v.w
            } else {
                Vec3::ZERO
            };
            let q = |x: f32| quantize_u8(linear_to_srgb(x.clamp(0.0, 1.0)));
            [q(c.x), q(c.y), q(c.z), quantize_u8(v.w)]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn previews_show_the_stroke_inside_the_picture() {
        let draw =
            |b: &BrushParams| stroke_preview(b, AlphaLibrary::builtins(), [0.8, 0.8, 0.8], 120, 40);
        let coverage = |p: &[u8], x: usize, y: usize| p[(y * 120 + x) * 4 + 3];
        let round = BrushParams {
            hardness: 0.8,
            ..Default::default()
        };
        let p = draw(&round);
        assert_eq!(p.len(), 120 * 40 * 4);
        assert_eq!(coverage(&p, 60, 20), 255, "the middle is painted");
        for x in 0..120 {
            assert!(coverage(&p, x, 0) == 0 && coverage(&p, x, 39) == 0);
        }
        assert_eq!(p, draw(&round), "the same every time");
        // A stroke that tapers is thinner at its end.
        let tapered = draw(&BrushParams {
            size_fade_out: 4.0,
            ..round
        });
        let ink = |p: &[u8], from: usize| -> u32 {
            (0..40)
                .flat_map(|y| (from..from + 20).map(move |x| (x, y)))
                .map(|(x, y)| coverage(p, x, y) as u32)
                .sum()
        };
        assert!(ink(&tapered, 96) < ink(&p, 96) / 2);
        assert_eq!(ink(&tapered, 20), ink(&p, 20));
    }
}
