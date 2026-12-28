//! Seam-continuity acceptance tests.
//!
//! The pass criterion: a stroke crossing a UV seam in 3D must produce the same coverage on both
//! sides of the seam when the texture is sampled with bilinear filtering at the seam's UV
//! coordinates on each island. Tolerances are absolute coverage differences in `[0, 1]`.

use cadmium_material::Channel;
use cadmium_mesh::{Bvh, Scene, SurfaceMesh, Vec2, Vec3, fixtures};
use cadmium_painting::{
    AlphaLibrary, BrushParams, ChannelValues, LayerRaster, PaintTarget, Stroke, StrokeSample,
    StrokeSession, TexelMap, Tool, rasterize_strokes,
};
use std::f32::consts::PI;

/// Maximum allowed coverage mismatch across a seam.
const SEAM_TOLERANCE: f32 = 0.03;

struct Fixture {
    surface: SurfaceMesh,
    bvh: Bvh,
    map: TexelMap,
}

impl Fixture {
    fn new(scene: &Scene, material: u32, width: u32, height: u32) -> Self {
        let surface = SurfaceMesh::from_scene(scene, 0).expect("uv set");
        let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
            .map(|t| surface.triangle_positions(t))
            .collect();
        let bvh = Bvh::build(&tris);
        let map = TexelMap::build(&surface, material, width, height, 3.0);
        Fixture { surface, bvh, map }
    }

    fn target(&self) -> PaintTarget<'_> {
        PaintTarget {
            below: None,
            images: cadmium_painting::ImageLibrary::empty(),
            material: 0,
            surface: &self.surface,
            bvh: &self.bvh,
            map: &self.map,
            alphas: AlphaLibrary::builtins(),
        }
    }

    fn paint(&self, strokes: &[Stroke]) -> LayerRaster {
        let mut layer = LayerRaster::new(self.map.width(), self.map.height());
        rasterize_strokes(self.target(), strokes, &mut layer);
        layer
    }
}

fn red() -> ChannelValues {
    let mut v = ChannelValues::new();
    v.insert(Channel::BaseColor, [1.0, 0.0, 0.0, 1.0]);
    v
}

fn stroke(points: impl IntoIterator<Item = (Vec3, Vec3, Vec3)>, radius: f32) -> Stroke {
    Stroke {
        view: None,
        options: Default::default(),
        tool: Tool::Paint,
        brush: BrushParams {
            radius,
            hardness: 0.5,
            spacing: 0.05,
            pressure_size: false,
            ..Default::default()
        },
        values: red(),
        seed: 1,
        samples: points
            .into_iter()
            .map(|(position, normal, view_dir)| StrokeSample {
                tangent: None,
                radius: None,
                uv: None,
                position,
                normal,
                view_dir,
                pressure: 1.0,
                time: 0.0,
                surface: None,
                opacity: None,
                segment_start: false,
            })
            .collect(),
    }
}

/// Bilinearly samples the base-colour coverage (alpha) at `uv`.
fn coverage_at(layer: &LayerRaster, uv: Vec2) -> f32 {
    let px = layer.channel(Channel::BaseColor).expect("painted");
    let (w, h) = (layer.width() as i64, layer.height() as i64);
    let x = uv.x * w as f32 - 0.5;
    let y = uv.y * h as f32 - 0.5;
    let (x0, y0) = (x.floor() as i64, y.floor() as i64);
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let at = |x: i64, y: i64| px[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize].w;
    let top = at(x0, y0) * (1.0 - fx) + at(x0 + 1, y0) * fx;
    let bottom = at(x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx;
    top * (1.0 - fy) + bottom * fy
}

fn remap(t: f32, lo: f32, hi: f32) -> f32 {
    lo + t * (hi - lo)
}

/// Asserts seam continuity at each pair of UVs and that the stroke actually reached the seam.
fn assert_seam_continuous(layer: &LayerRaster, pairs: &[(Vec2, Vec2)]) {
    let mut max_coverage = 0.0f32;
    for &(a, b) in pairs {
        let (ca, cb) = (coverage_at(layer, a), coverage_at(layer, b));
        max_coverage = max_coverage.max(ca);
        assert!(
            (ca - cb).abs() <= SEAM_TOLERANCE,
            "seam mismatch: {ca} at {a} vs {cb} at {b}"
        );
    }
    assert!(
        max_coverage > 0.9,
        "stroke never reached the seam (max coverage {max_coverage})"
    );
}

#[test]
fn split_plane_islands_with_different_orientation() {
    let fx = Fixture::new(&fixtures::split_seam_plane(8), 0, 256, 256);
    let s = stroke(
        (0..=40).map(|i| {
            (
                Vec3::new(-0.4 + 0.02 * i as f32, 0.5, 0.0),
                Vec3::Z,
                -Vec3::Z,
            )
        }),
        0.1,
    );
    let layer = fx.paint(&[s]);
    // Seam is x = 0: left island edge u = 0.45, right island edge v = 0.3 (rotated).
    let pairs: Vec<_> = (0..=40)
        .map(|i| {
            let y = 0.3 + 0.01 * i as f32;
            (
                Vec2::new(0.45, remap(1.0 - y, 0.3, 0.7)),
                Vec2::new(remap(y, 0.55, 0.95), 0.3),
            )
        })
        .collect();
    assert_seam_continuous(&layer, &pairs);
}

#[test]
fn sphere_longitude_seam() {
    let fx = Fixture::new(&fixtures::uv_sphere(64, 32, 1.0), 0, 512, 512);
    let s = stroke(
        (0..=40).map(|i| {
            let phi = -0.4 + 0.02 * i as f32;
            let p = Vec3::new(phi.cos(), 0.0, -phi.sin());
            (p, p, -p)
        }),
        0.15,
    );
    let layer = fx.paint(&[s]);
    let pairs: Vec<_> = (0..=20)
        .map(|i| {
            let theta = PI / 2.0 - 0.1 + 0.01 * i as f32;
            let v = remap(theta / PI, 0.05, 0.95);
            (Vec2::new(0.05, v), Vec2::new(0.95, v))
        })
        .collect();
    assert_seam_continuous(&layer, &pairs);
}

#[test]
fn cylinder_wraparound_seam() {
    let fx = Fixture::new(&fixtures::cylinder(48, 4), 0, 512, 256);
    let s = stroke(
        (0..=50).map(|i| {
            let a = -0.5 + 0.02 * i as f32;
            let n = Vec3::new(a.cos(), 0.0, -a.sin());
            (n, n, -n)
        }),
        0.2,
    );
    let layer = fx.paint(&[s]);
    let pairs: Vec<_> = (0..=20)
        .map(|i| {
            let y = -0.15 + 0.015 * i as f32;
            let v = remap((1.0 - y) / 2.0, 0.25, 0.75);
            (Vec2::new(0.05, v), Vec2::new(0.95, v))
        })
        .collect();
    assert_seam_continuous(&layer, &pairs);
}

#[test]
fn stroke_wraps_around_hard_cube_edge() {
    let fx = Fixture::new(&fixtures::cube(4), 0, 384, 256);
    let view = Vec3::new(-1.0, 0.0, -1.0).normalize();
    // Along +Z face toward the edge, then along +X face away from it.
    let on_z = (0..=15).map(|i| (Vec3::new(0.2 + 0.02 * i as f32, 0.0, 0.5), Vec3::Z, view));
    let on_x = (1..=15).map(|i| (Vec3::new(0.5, 0.0, 0.5 - 0.02 * i as f32), Vec3::X, view));
    let layer = fx.paint(&[stroke(on_z.chain(on_x), 0.12)]);
    // The edge x = z = 0.5: right edge of island 0, left edge of island 1.
    let pairs: Vec<_> = (0..=20)
        .map(|i| {
            let t = 0.4 + 0.01 * i as f32; // t = y + 0.5
            let v = remap(1.0 - t, 0.05, 0.95) / 2.0;
            (Vec2::new(0.95 / 3.0, v), Vec2::new(1.05 / 3.0, v))
        })
        .collect();
    assert_seam_continuous(&layer, &pairs);
}

#[test]
fn backfaces_are_not_painted() {
    // Viewed head-on from +Z: the -Z face of the cube faces away and must stay clean even though
    // a large brush volume reaches it.
    let fx = Fixture::new(&fixtures::cube(2), 0, 384, 256);
    let layer = fx.paint(&[stroke([(Vec3::new(0.0, 0.0, 0.5), Vec3::Z, -Vec3::Z)], 2.0)]);
    // Island 2 (-Z face) center.
    assert_eq!(coverage_at(&layer, Vec2::new(2.5 / 3.0, 0.25)), 0.0);
    assert!(coverage_at(&layer, Vec2::new(0.5 / 3.0, 0.25)) > 0.99);
}

#[test]
fn mirrored_uvs_receive_paint_from_either_side() {
    let fx = Fixture::new(&fixtures::mirrored_plane(4), 0, 128, 128);
    // UV of 3D point (+-0.5, 0.5): s = 0.5, t = 0.5.
    let uv = Vec2::new(remap(0.5, 0.1, 0.9), remap(0.5, 0.1, 0.9));
    for x in [0.5, -0.5] {
        let layer = fx.paint(&[stroke([(Vec3::new(x, 0.5, 0.0), Vec3::Z, -Vec3::Z)], 0.1)]);
        assert!(
            coverage_at(&layer, uv) > 0.99,
            "painting at x = {x} did not reach the shared texel"
        );
    }
}

#[test]
fn rerasterizing_at_higher_resolution_matches() {
    let scene = fixtures::split_seam_plane(8);
    let lo = Fixture::new(&scene, 0, 128, 128);
    let hi = Fixture::new(&scene, 0, 256, 256);
    let s = stroke(
        (0..=30).map(|i| {
            (
                Vec3::new(-0.6 + 0.04 * i as f32, 0.4 + 0.01 * i as f32, 0.0),
                Vec3::Z,
                -Vec3::Z,
            )
        }),
        0.25,
    );
    let a = lo.paint(std::slice::from_ref(&s));
    let b = hi.paint(&[s]);
    let (pa, pb) = (
        a.channel(Channel::BaseColor).expect("lo"),
        b.channel(Channel::BaseColor).expect("hi"),
    );
    let mut compared = 0;
    for y in 0..128u32 {
        for x in 0..128u32 {
            let children = [
                (2 * x, 2 * y),
                (2 * x + 1, 2 * y),
                (2 * x, 2 * y + 1),
                (2 * x + 1, 2 * y + 1),
            ];
            if lo.map.state(y * 128 + x) != cadmium_painting::TexelState::Interior
                || children.iter().any(|&(cx, cy)| {
                    hi.map.state(cy * 256 + cx) != cadmium_painting::TexelState::Interior
                })
            {
                continue;
            }
            let mean = children
                .iter()
                .map(|&(cx, cy)| pb[(cy * 256 + cx) as usize].w)
                .sum::<f32>()
                / 4.0;
            let low = pa[(y * 128 + x) as usize].w;
            // Residual is bilinear reconstruction error of the falloff curve, O(texel^2 * f'').
            assert!(
                (mean - low).abs() < 0.03,
                "texel ({x},{y}): {low} vs downsampled {mean}"
            );
            compared += 1;
        }
    }
    assert!(compared > 4000);
}

#[test]
fn erase_removes_only_this_layers_paint() {
    let fx = Fixture::new(&fixtures::split_seam_plane(4), 0, 128, 128);
    let path = || {
        (0..=10).map(|i| {
            (
                Vec3::new(-0.8 + 0.06 * i as f32, 0.5, 0.0),
                Vec3::Z,
                -Vec3::Z,
            )
        })
    };
    let paint = stroke(path(), 0.1);
    let erase = Stroke {
        tool: Tool::Erase,
        ..stroke(path(), 0.15)
    };
    let layer = fx.paint(&[paint, erase]);
    let uv = Vec2::new(remap(0.5, 0.05, 0.45), remap(0.5, 0.3, 0.7));
    assert!(coverage_at(&layer, uv) < 1e-4);
}

#[test]
fn live_session_equals_replay_and_replay_is_deterministic() {
    let fx = Fixture::new(&fixtures::uv_sphere(32, 16, 1.0), 0, 256, 256);
    let s = stroke(
        (0..=25).map(|i| {
            let a = 0.1 * i as f32;
            let p = Vec3::new(a.cos() * 0.8, 0.6, -a.sin() * 0.8).normalize();
            (p, p, -p)
        }),
        0.2,
    );
    let mut live = LayerRaster::new(256, 256);
    let mut session = StrokeSession::new(&s, &fx.map);
    for &sample in &s.samples {
        session.add_sample(fx.target(), sample, &mut live);
    }
    let replay = fx.paint(std::slice::from_ref(&s));
    assert_eq!(live, replay);
    assert_eq!(replay, fx.paint(&[s]));
}
