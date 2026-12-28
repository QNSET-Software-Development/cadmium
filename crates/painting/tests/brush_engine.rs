//! Brush engine behaviour on the CPU reference: stamp shapes, rotation, aspect, follow-path,
//! seeded dynamics and symmetry. (The GPU brush is checked against this reference in
//! `crates/gpu_compositor/tests/brush.rs`.)

use cadmium_material::Channel;
use cadmium_mesh::{Bvh, Scene, SurfaceMesh, Vec3, fixtures};
use cadmium_painting::{
    AlphaLibrary, BrushAlpha, BrushParams, BuiltinAlpha, ChannelValues, Dab, DabWalker,
    LayerRaster, PaintTarget, Stroke, StrokeSample, Symmetry, TexelMap, Tool, rasterize_strokes,
};

struct Fixture {
    surface: SurfaceMesh,
    bvh: Bvh,
    map: TexelMap,
}

fn fixture(scene: Scene, res: u32) -> Fixture {
    let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv");
    let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
        .map(|t| surface.triangle_positions(t))
        .collect();
    let bvh = Bvh::build(&tris);
    let map = TexelMap::build(&surface, 0, res, res, 3.0);
    Fixture { surface, bvh, map }
}

impl Fixture {
    fn paint(&self, strokes: &[Stroke]) -> Vec<(Vec3, f32)> {
        let mut raster = LayerRaster::new(self.map.width(), self.map.height());
        rasterize_strokes(
            PaintTarget {
                below: None,
                images: cadmium_painting::ImageLibrary::empty(),
                material: 0,
                surface: &self.surface,
                bvh: &self.bvh,
                map: &self.map,
                alphas: AlphaLibrary::builtins(),
            },
            strokes,
            &mut raster,
        );
        let px = raster.channel(Channel::Roughness).expect("painted");
        // Coverage at every interior sample position.
        (0..self.map.triangle_count() as u32)
            .flat_map(|t| self.map.samples_of(t).to_vec())
            .filter(|s| self.map.state(s.texel) == cadmium_painting::TexelState::Interior)
            .map(|s| (s.position, px[s.texel as usize].w))
            .collect()
    }
}

fn values() -> ChannelValues {
    let mut v = ChannelValues::new();
    v.insert(Channel::Roughness, [1.0; 4]);
    v
}

fn sample(p: Vec3, n: Vec3, i: usize) -> StrokeSample {
    StrokeSample {
        tangent: None,
        radius: None,
        uv: None,
        position: p,
        normal: n,
        view_dir: -n,
        pressure: 1.0,
        time: i as f32 * 0.01,
        surface: None,
        opacity: None,
        segment_start: false,
    }
}

fn stroke(brush: BrushParams, seed: u64, points: Vec<(Vec3, Vec3)>) -> Stroke {
    Stroke {
        view: None,
        options: Default::default(),
        tool: Tool::Paint,
        brush,
        values: values(),
        seed,
        samples: points
            .into_iter()
            .enumerate()
            .map(|(i, (p, n))| sample(p, n, i))
            .collect(),
    }
}

/// Coverage-weighted sum and centroid of the paint where `select` holds.
fn mass(paint: &[(Vec3, f32)], select: impl Fn(Vec3) -> bool) -> (f32, Vec3) {
    let (mut m, mut c) = (0.0, Vec3::ZERO);
    for &(p, w) in paint {
        if select(p) {
            m += w;
            c += p * w;
        }
    }
    (m, if m > 0.0 { c / m } else { Vec3::ZERO })
}

fn coverage_near(paint: &[(Vec3, f32)], at: Vec3) -> f32 {
    paint
        .iter()
        .min_by(|a, b| (a.0 - at).length().total_cmp(&(b.0 - at).length()))
        .map_or(0.0, |p| p.1)
}

#[test]
fn mirror_symmetry_paints_the_reflection() {
    let f = fixture(fixtures::uv_sphere(48, 24, 1.0), 256);
    let on_sphere = |x: f32, y: f32| {
        let p = Vec3::new(x, y, (1.0 - x * x - y * y).max(0.0).sqrt());
        (p, p)
    };
    let points: Vec<_> = (0..=20)
        .map(|i| on_sphere(0.3 + 0.02 * i as f32, 0.2))
        .collect();
    let mut brush = BrushParams {
        radius: 0.12,
        ..Default::default()
    };
    let single = f.paint(&[stroke(brush, 1, points.clone())]);
    brush.symmetry = Symmetry {
        mirror: [true, false, false],
        ..Default::default()
    };
    let mirrored = f.paint(&[stroke(brush, 1, points)]);
    let (m0, c0) = mass(&single, |p| p.x > 0.0);
    let (m_pos, c_pos) = mass(&mirrored, |p| p.x > 0.0);
    let (m_neg, c_neg) = mass(&mirrored, |p| p.x < 0.0);
    assert!(
        mass(&single, |p| p.x < 0.0).0 < 1e-3,
        "no paint on -x without symmetry"
    );
    assert!(
        (m_pos - m0).abs() / m0 < 0.02,
        "the original side is unchanged"
    );
    assert!(
        (m_neg - m_pos).abs() / m_pos < 0.05,
        "mirror receives as much paint: {m_neg} vs {m_pos}"
    );
    assert!(
        (c_neg - Vec3::new(-c_pos.x, c_pos.y, c_pos.z)).length() < 0.01,
        "{c_neg} mirrors {c_pos}"
    );
    assert!((c_pos - c0).length() < 0.01);
}

#[test]
fn radial_symmetry_makes_evenly_spaced_copies() {
    let f = fixture(fixtures::uv_sphere(48, 24, 1.0), 256);
    let p = Vec3::new(0.0, 0.5, 0.75f32.sqrt());
    let brush = BrushParams {
        radius: 0.15,
        symmetry: Symmetry {
            radial: 4,
            axis: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let paint = f.paint(&[stroke(brush, 1, vec![(p, p)])]);
    let quadrant = |q: u32| {
        mass(&paint, move |p| {
            let a = p.x.atan2(p.z).rem_euclid(std::f32::consts::TAU);
            let k = ((a + std::f32::consts::FRAC_PI_4) / std::f32::consts::FRAC_PI_2) as u32 % 4;
            k == q && p.y > 0.2
        })
        .0
    };
    let masses: Vec<f32> = (0..4).map(quadrant).collect();
    let mean = masses.iter().sum::<f32>() / 4.0;
    assert!(mean > 1.0);
    for m in &masses {
        assert!((m - mean).abs() / mean < 0.08, "copies differ: {masses:?}");
    }
}

#[test]
fn dynamics_are_seeded_and_replay_identically() {
    let f = fixture(fixtures::split_seam_plane(4), 128);
    let points: Vec<_> = (0..=30)
        .map(|i| (Vec3::new(-0.7 + 0.05 * i as f32, 0.1, 0.0), Vec3::Z))
        .collect();
    let brush = BrushParams {
        radius: 0.06,
        size_jitter: 0.8,
        angle_jitter: 1.0,
        flow_jitter: 0.6,
        scatter: 1.5,
        alpha: BrushAlpha::Builtin(BuiltinAlpha::Splatter),
        ..Default::default()
    };
    let a = f.paint(&[stroke(brush, 7, points.clone())]);
    let b = f.paint(&[stroke(brush, 7, points.clone())]);
    let c = f.paint(&[stroke(brush, 8, points.clone())]);
    assert_eq!(a, b, "same seed, same result");
    assert_ne!(a, c, "another seed varies the dabs");
    // Scatter spreads paint off the stroke line.
    let calm = f.paint(&[stroke(
        BrushParams {
            radius: 0.06,
            ..Default::default()
        },
        7,
        points,
    )]);
    let spread = |paint: &[(Vec3, f32)]| mass(paint, |p| (p.y - 0.1).abs() > 0.08).0;
    assert!(spread(&a) > 5.0 * spread(&calm).max(1e-3));
}

#[test]
fn stamp_shape_rotation_and_aspect() {
    let f = fixture(fixtures::split_seam_plane(4), 256);
    let c = Vec3::new(-0.45, 0.0, 0.0);
    let r = 0.2;
    let dab = |brush: BrushParams| f.paint(&[stroke(brush, 1, vec![(c, Vec3::Z)])]);
    let base = BrushParams {
        radius: r,
        hardness: 1.0,
        ..Default::default()
    };
    // A square stamp fills the point 0.68*(1, 1) (inside the unit sphere, so the falloff is 1
    // with hardness 1); turned 45 degrees, the same point lies outside the square's edge.
    let corner = c + Vec3::new(0.68 * r, 0.68 * r, 0.0);
    let square = dab(BrushParams {
        alpha: BrushAlpha::Builtin(BuiltinAlpha::Square),
        ..base
    });
    let diamond_like = dab(BrushParams {
        alpha: BrushAlpha::Builtin(BuiltinAlpha::Square),
        angle_deg: 45.0,
        ..base
    });
    assert!(coverage_near(&square, corner) > 0.9);
    assert!(
        coverage_near(&diamond_like, corner) < 0.2,
        "rotated 45\u{b0}, the corner is outside"
    );
    // Aspect 0.4 squashes the stamp vertically (screen up = world +Y here).
    let squashed = dab(BrushParams {
        aspect: 0.4,
        ..base
    });
    assert!(coverage_near(&squashed, c + Vec3::new(0.0, 0.6 * r, 0.0)) < 0.01);
    assert!(coverage_near(&squashed, c + Vec3::new(0.6 * r, 0.0, 0.0)) > 0.99);
}

#[test]
fn follow_path_turns_the_stamp_with_the_stroke() {
    let brush = BrushParams {
        radius: 0.1,
        follow_path: true,
        spacing: 0.5,
        ..Default::default()
    };
    let mut walker = DabWalker::new(brush, 1);
    let mut dabs: Vec<Dab> = Vec::new();
    // Travel along +Y on the z = 0 plane, viewed from +Z.
    for i in 0..10 {
        walker.push(
            sample(Vec3::new(0.0, 0.1 * i as f32, 0.0), Vec3::Z, i),
            &mut dabs,
        );
    }
    let later = &dabs[3];
    assert!(
        later.right.dot(Vec3::Y) > 0.999,
        "stamp x axis follows the stroke: {}",
        later.right
    );
}

#[test]
fn symmetry_transforms_combine_mirrors_and_radial_copies() {
    let s = Symmetry {
        mirror: [true, false, true],
        radial: 3,
        ..Default::default()
    };
    let t = s.transforms();
    assert_eq!(t.len(), 12);
    assert_eq!(t[0], glam::Mat3::IDENTITY);
    assert!(Symmetry::default().transforms().len() == 1 && !Symmetry::default().is_active());
}

/// Extent of the strongly painted region around `center` along each axis.
fn extents(paint: &[(Vec3, f32)], center: Vec3) -> Vec3 {
    paint
        .iter()
        .filter(|(_, w)| *w > 0.5)
        .fold(Vec3::ZERO, |e, (p, _)| e.max((*p - center).abs()))
}

fn camera_view(eye: Vec3, at: Vec3) -> cadmium_painting::StrokeView {
    let view = glam::camera::rh::view::look_at_mat4(eye, at, Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective(0.8, 1.0, 0.05, 100.0);
    cadmium_painting::StrokeView::new(proj * view, 1.0)
}

#[test]
fn occlusion_stops_painting_through_the_model() {
    let f = fixture(fixtures::uv_sphere(48, 24, 1.0), 256);
    let front = Vec3::new(0.0, 0.0, 1.0);
    let brush = BrushParams {
        radius: 1.5,
        hardness: 0.9,
        // Every facing direction may receive paint: only occlusion can stop it.
        backface_angle_deg: 180.0,
        ..Default::default()
    };
    let mut through = stroke(brush, 1, vec![(front, Vec3::Z)]);
    through.view = Some(camera_view(Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO));
    let mut blocked = through.clone();
    blocked.brush.occlusion = true;
    let a = f.paint(&[through]);
    let b = f.paint(&[blocked]);
    let behind = |p: Vec3| p.z < -0.05;
    assert!(
        mass(&a, behind).0 > 1.0,
        "without occlusion the far side is painted"
    );
    assert!(mass(&b, behind).0 < 1e-3, "with occlusion it is not");
    let (seen_a, seen_b) = (mass(&a, |p| p.z > 0.3).0, mass(&b, |p| p.z > 0.3).0);
    assert!(
        (seen_a - seen_b).abs() / seen_a < 0.01,
        "the visible side is unchanged"
    );
}

#[test]
fn alignment_orients_the_stamp_on_the_surface() {
    use cadmium_painting::Alignment;
    let f = fixture(fixtures::split_seam_plane(8), 256);
    // A grazing view, 60 degrees from the plane's normal.
    let view_dir = Vec3::new(0.0, -0.866, -0.5);
    let narrow = |alignment: Alignment, at: Vec3, to: Option<Vec3>| {
        let brush = BrushParams {
            radius: 0.2,
            hardness: 0.95,
            aspect: 0.3,
            alignment,
            ..Default::default()
        };
        let mut pts = vec![at];
        pts.extend(to);
        let mut s = stroke(brush, 1, pts.into_iter().map(|p| (p, Vec3::Z)).collect());
        for (k, sample) in s.samples.iter_mut().enumerate() {
            sample.view_dir = view_dir;
            // The left island's U runs along +x, the right island's along +y.
            sample.tangent = Some(if sample.position.x < 0.0 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            });
            let _ = k;
        }
        extents(&f.paint(&[s]), at)
    };
    let left = Vec3::new(-0.5, 0.5, 0.0);
    // Camera alignment: the stamp lies in the view plane, so on this slope its narrow axis is
    // stretched (~0.53 r); surface alignment keeps the true aspect (~0.3 r).
    let camera = narrow(Alignment::Camera, left, None);
    let surface = narrow(Alignment::Normal, left, None);
    assert!(camera.y > 0.09 && camera.y < 0.12, "{camera}");
    assert!(surface.y > 0.05 && surface.y < 0.07, "{surface}");
    assert!(
        (camera.x - surface.x).abs() < 0.015,
        "the wide axis is the same"
    );
    // UV alignment follows each island's U direction.
    let uv_left = narrow(Alignment::Uv, left, None);
    let uv_right = narrow(Alignment::Uv, Vec3::new(0.5, 0.5, 0.0), None);
    assert!(
        uv_left.y < uv_left.x * 0.5,
        "narrow across U = +x: {uv_left}"
    );
    assert!(
        uv_right.x < uv_right.y * 0.5,
        "narrow across U = +y: {uv_right}"
    );
    // Stroke alignment turns each dab with the stroke (the first, before the stroke has a
    // direction, faces the view).
    let path = stroke(
        BrushParams {
            radius: 0.1,
            alignment: Alignment::Path,
            ..Default::default()
        },
        1,
        (0..=10)
            .map(|i| {
                (
                    Vec3::new(-0.5 + 0.03 * i as f32, 0.2 + 0.04 * i as f32, 0.0),
                    Vec3::Z,
                )
            })
            .collect(),
    );
    let dabs = path.dabs();
    let along = Vec3::new(0.03, 0.04, 0.0).normalize();
    assert!(dabs.len() > 3);
    for d in &dabs[1..] {
        assert!(
            d.right.dot(along) > 0.999,
            "the stamp's x axis follows the stroke"
        );
        assert!(
            d.right.cross(d.up).dot(-Vec3::Z) > 0.999,
            "it lies on the surface"
        );
    }
}

#[test]
fn screen_sized_samples_and_fade_in_shape_the_dabs() {
    let line: Vec<(Vec3, Vec3)> = (0..=40)
        .map(|i| (Vec3::new(0.05 * i as f32, 0.0, 0.0), Vec3::Z))
        .collect();
    let brush = BrushParams {
        radius: 0.05,
        spacing: 0.25,
        ..Default::default()
    };
    // A per-sample radius (screen-sized brushes) overrides the brush's, spacing included.
    let mut sized = stroke(brush, 1, line.clone());
    for s in &mut sized.samples {
        s.radius = Some(0.2);
    }
    let dabs = sized.dabs();
    assert!(dabs.iter().all(|d| (d.radius - 0.2).abs() < 1e-6));
    assert!(
        (20..=21).contains(&dabs.len()),
        "2 units at 0.1 spacing: {}",
        dabs.len()
    );
    // Size fades in over 4 radii (0.2 units), then holds.
    let faded = stroke(
        BrushParams {
            size_fade_in: 4.0,
            flow_fade_in: 4.0,
            ..brush
        },
        1,
        line,
    );
    let dabs = faded.dabs();
    assert!(
        dabs[0].radius < 0.002 && dabs[0].flow == 0.0,
        "starts from nothing"
    );
    let r: Vec<f32> = dabs.iter().map(|d| d.radius).collect();
    assert!(r.windows(2).take(8).all(|w| w[1] >= w[0]), "grows: {r:?}");
    let full = dabs
        .iter()
        .position(|d| (d.radius - 0.05).abs() < 1e-6)
        .expect("reaches full size");
    let travelled = dabs[full].center.x;
    assert!((travelled - 0.2).abs() < 0.03, "after 4 radii: {travelled}");
}

#[test]
fn facing_normals_interpolate_and_clamp() {
    use cadmium_painting::facing_normal;
    let positions = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let normals = [Vec3::Z, Vec3::X, Vec3::Y];
    // At a corner: that corner's normal; at the centroid: their (normalized) mean.
    assert!((facing_normal(positions, normals, Vec3::X) - Vec3::X).length() < 1e-6);
    let mid = facing_normal(positions, normals, Vec3::new(1.0, 1.0, 0.0) / 3.0);
    assert!((mid - Vec3::ONE.normalize()).length() < 1e-5, "{mid}");
    // Off the triangle (a gutter sample, or above its plane): clamped to the nearest edge.
    assert!(
        (facing_normal(positions, normals, Vec3::new(2.0, -1.0, 0.5)) - Vec3::X).length() < 1e-6
    );
    // Opposite corner normals cancel: the face normal.
    let cancel = [Vec3::X, -Vec3::X, Vec3::X];
    let n = facing_normal(positions, cancel, Vec3::new(0.5, 0.0, 0.0));
    assert!((n - Vec3::Z).length() < 1e-6, "{n}");
}

#[test]
fn stroke_edges_at_the_silhouette_follow_the_smooth_surface() {
    // A coarse sphere seen from an angle (so the silhouette is not along a row of vertices),
    // under a brush wide enough to cover it: paint stops where the shading normal turns away,
    // inside triangles, not at their edges.
    let toward = Vec3::new(0.3, 0.2, 1.0).normalize();
    let f = fixture(fixtures::uv_sphere(10, 6, 1.0), 256);
    let brush = BrushParams {
        radius: 2.0,
        hardness: 1.0,
        ..Default::default()
    };
    let mut raster = LayerRaster::new(f.map.width(), f.map.height());
    rasterize_strokes(
        PaintTarget {
            below: None,
            images: cadmium_painting::ImageLibrary::empty(),
            material: 0,
            surface: &f.surface,
            bvh: &f.bvh,
            map: &f.map,
            alphas: AlphaLibrary::builtins(),
        },
        &[stroke(brush, 1, vec![(toward, toward)])],
        &mut raster,
    );
    let px = raster.channel(Channel::Roughness).expect("painted");
    let mut split = 0;
    for t in 0..f.map.triangle_count() as u32 {
        let (mut on, mut off) = (0, 0);
        for s in f.map.samples_of(t) {
            if f.map.state(s.texel) != cadmium_painting::TexelState::Interior {
                continue;
            }
            let n = cadmium_painting::facing_normal(
                f.surface.triangle_positions(t),
                f.surface.triangle_normals(t),
                s.position,
            );
            let painted = px[s.texel as usize].w > 0.0;
            // Clear of the threshold, each point is painted exactly when it faces the viewer.
            let facing = n.dot(toward);
            if facing.abs() > 1e-3 {
                assert_eq!(
                    painted,
                    facing > 0.0,
                    "triangle {t} at {}: normal {n}",
                    s.position
                );
            }
            if painted {
                on += 1;
            } else {
                off += 1;
            }
        }
        split += (on > 0 && off > 0) as usize;
    }
    assert!(split >= 5, "the edge crosses triangles ({split} split)");
}

/// A straight stroke over the split-seam plane at height `y`.
fn across(brush: BrushParams, y: f32, seed: u64) -> Stroke {
    let points = (0..=40)
        .map(|i| (Vec3::new(-0.8 + 0.04 * i as f32, y, 0.0), Vec3::Z))
        .collect();
    stroke(brush, seed, points)
}

#[test]
fn a_finished_stroke_tapers_at_its_end() {
    let brush = BrushParams {
        radius: 0.1,
        size_fade_out: 4.0,
        opacity_fade_out: 4.0,
        ..Default::default()
    };
    let s = across(brush, 0.5, 1);
    let dabs = s.dabs();
    let at = |x: f32| {
        *dabs
            .iter()
            .min_by(|a, b| (a.center.x - x).abs().total_cmp(&(b.center.x - x).abs()))
            .expect("dabs")
    };
    // The last four radii (0.4) taper: full before, half way at half size, nothing at the end.
    assert_eq!((at(0.0).radius, at(0.0).opacity), (0.1, 1.0));
    assert!((at(0.6).radius - 0.05).abs() < 0.004, "{}", at(0.6).radius);
    assert!((at(0.6).opacity - 0.5).abs() < 0.04);
    assert!(at(0.8).radius < 0.01 && at(0.8).opacity < 0.05);
    // A stroke still being painted has no end: its dabs are those of the untapered brush.
    let mut walker = DabWalker::new(s.brush, s.seed);
    let mut live = Vec::new();
    for &sample in &s.samples {
        walker.push(sample, &mut live);
    }
    let plain = across(
        BrushParams {
            size_fade_out: 0.0,
            opacity_fade_out: 0.0,
            ..brush
        },
        0.5,
        1,
    );
    assert_eq!(live, plain.dabs());
    // A click is a dot, not nothing; a stroke shorter than its taper keeps half of itself.
    let click = stroke(brush, 1, vec![(Vec3::ZERO, Vec3::Z)]);
    assert_eq!(click.dabs()[0].radius, 0.1);
    let short = stroke(
        brush,
        1,
        vec![(Vec3::ZERO, Vec3::Z), (Vec3::X * 0.1, Vec3::Z)],
    );
    assert!(short.dabs().iter().any(|d| d.radius == 0.1));
}

#[test]
fn fade_ins_are_as_long_as_set_however_close_the_samples() {
    let brush = BrushParams {
        radius: 0.1,
        size_fade_in: 4.0,
        measured_fades: true,
        ..Default::default()
    };
    let sampled = |step: f32| {
        let n = (1.6 / step) as usize;
        let points = (0..=n)
            .map(|i| (Vec3::new(-0.8 + step * i as f32, 0.5, 0.0), Vec3::Z))
            .collect();
        stroke(brush, 1, points).dabs()
    };
    for step in [0.4, 0.04, 0.007] {
        for d in sampled(step) {
            // Half size half way through the four radii, whatever the step.
            let expected = ((d.center.x + 0.8) / 0.4).clamp(0.02, 1.0) * 0.1;
            assert!(
                (d.radius - expected).abs() < 2e-3,
                "step {step}: {} at {}, not {expected}",
                d.radius,
                d.center.x
            );
        }
    }
}

#[test]
fn a_samples_opacity_limits_the_paint_there() {
    let brush = BrushParams {
        radius: 0.1,
        hardness: 1.0,
        ..Default::default()
    };
    let mut s = across(brush, 0.5, 1);
    for sample in &mut s.samples {
        sample.opacity = Some(if sample.position.x < 0.0 { 1.0 } else { 0.25 });
    }
    let f = fixture(fixtures::split_seam_plane(4), 128);
    let paint = f.paint(&[s]);
    assert!((coverage_near(&paint, Vec3::new(-0.5, 0.5, 0.0)) - 1.0).abs() < 1e-3);
    assert!((coverage_near(&paint, Vec3::new(0.5, 0.5, 0.0)) - 0.25).abs() < 1e-3);
}

#[test]
fn dabs_take_all_of_a_brushes_shapes() {
    let builtin = |b| Some(BrushAlpha::Builtin(b));
    let brush = BrushParams {
        radius: 0.05,
        alpha: BrushAlpha::Builtin(BuiltinAlpha::Star),
        more_alphas: [
            builtin(BuiltinAlpha::Square),
            None,
            builtin(BuiltinAlpha::Grunge),
        ],
        ..Default::default()
    };
    let dabs = across(brush, 0.5, 9).dabs();
    let count = |k| dabs.iter().filter(|d| d.shape == k).count();
    // Three shapes, in fair shares, and never a fourth.
    for k in 0..3 {
        assert!(count(k) > dabs.len() / 6, "shape {k}: {}", count(k));
    }
    assert_eq!(count(3), 0);
    assert_eq!(dabs, across(brush, 0.5, 9).dabs(), "seeded");
    let plain = BrushParams {
        more_alphas: [None; 3],
        ..brush
    };
    assert!(across(plain, 0.5, 9).dabs().iter().all(|d| d.shape == 0));
}

#[test]
fn grain_lies_still_on_the_surface() {
    use cadmium_painting::Grain;
    let f = fixture(fixtures::split_seam_plane(4), 128);
    let brush = BrushParams {
        radius: 0.15,
        hardness: 1.0,
        spacing: 0.1,
        grain: Grain {
            texture: BrushAlpha::Builtin(BuiltinAlpha::Hatch),
            scale: 1.0,
            depth: 1.0,
        },
        ..Default::default()
    };
    let once = f.paint(&[across(brush, 0.5, 1)]);
    // Paint and bare surface side by side inside the stroke.
    let inside: Vec<f32> = once
        .iter()
        .filter(|(p, _)| (p.y - 0.5).abs() < 0.08 && p.x.abs() < 0.6)
        .map(|p| p.1)
        .collect();
    let part = |keep: fn(f32) -> bool| {
        inside.iter().filter(|&&v| keep(v)).count() as f32 / inside.len() as f32
    };
    assert!(part(|v| v > 0.9) > 0.1 && part(|v| v < 0.1) > 0.1);
    // Many overlapping dabs did not blur it: where the texture keeps paint off, there is none,
    // and another stroke over it (starting elsewhere) leaves the same pattern.
    let mut other = across(brush, 0.5, 2);
    for s in &mut other.samples {
        s.position.x += 0.013;
    }
    let twice = f.paint(&[across(brush, 0.5, 1), other]);
    for (a, b) in once.iter().zip(&twice) {
        if (a.0.y - 0.5).abs() < 0.08 && a.0.x.abs() < 0.6 && a.1 < 0.02 {
            assert!(b.1 < 0.05, "{} then {} at {}", a.1, b.1, a.0);
        }
    }
    // Seams do not show: the points where the two islands meet have the same paint.
    for i in 0..10 {
        let y = 0.42 + 0.016 * i as f32;
        let side = |x: f32| coverage_near(&once, Vec3::new(x, y, 0.0));
        assert!((side(-0.002) - side(0.002)).abs() < 0.35, "at {y}");
    }
    // Half the depth lets half through.
    let half = BrushParams {
        grain: Grain {
            depth: 0.5,
            ..brush.grain
        },
        ..brush
    };
    let least = f
        .paint(&[across(half, 0.5, 1)])
        .iter()
        .filter(|(p, _)| (p.y - 0.5).abs() < 0.08 && p.x.abs() < 0.6)
        .map(|p| p.1)
        .fold(1.0, f32::min);
    assert!((least - 0.5).abs() < 0.02, "{least}");
}

#[test]
fn varied_dabs_lie_over_one_another() {
    use cadmium_painting::Variation;
    let f = fixture(fixtures::split_seam_plane(4), 128);
    let brush = BrushParams {
        radius: 0.12,
        hardness: 0.2,
        flow: 0.5,
        opacity: 0.8,
        spacing: 0.4,
        variation: Variation {
            roughness: 0.4,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut s = across(brush, 0.5, 3);
    s.values.insert(Channel::Roughness, [0.5; 4]);
    let paint = |s: &Stroke| {
        let mut raster = LayerRaster::new(f.map.width(), f.map.height());
        rasterize_strokes(
            PaintTarget {
                below: None,
                images: cadmium_painting::ImageLibrary::empty(),
                material: 0,
                surface: &f.surface,
                bvh: &f.bvh,
                map: &f.map,
                alphas: AlphaLibrary::builtins(),
            },
            [s],
            &mut raster,
        );
        raster
            .channel(Channel::Roughness)
            .expect("painted")
            .to_vec()
    };
    let varied = paint(&s);
    // Every value is one the dabs could have deposited, weighted by coverage.
    let mut seen = (1.0f32, 0.0f32);
    for v in varied.iter().filter(|v| v.w > 0.3) {
        let value = v.x / v.w;
        assert!((0.1 - 1e-3..=0.9 + 1e-3).contains(&value), "{value}");
        seen = (seen.0.min(value), seen.1.max(value));
    }
    assert!(seen.1 - seen.0 > 0.15, "dabs differ: {seen:?}");
    // The coverage is that of the same brush without variation.
    let mut plain = s.clone();
    plain.brush.variation = Variation::default();
    let even = paint(&plain);
    for (a, b) in varied.iter().zip(&even) {
        assert!((a.w - b.w).abs() < 1e-4, "{} {}", a.w, b.w);
    }
    // A dab's faint edge does not recolour what is under it: neighbours are close.
    let w = f.map.width() as usize;
    for y in 0..w {
        for x in 1..w {
            let (a, b) = (varied[y * w + x - 1], varied[y * w + x]);
            if a.w > 0.7 && b.w > 0.7 {
                assert!((a.x / a.w - b.x / b.w).abs() < 0.12, "a step at {x}, {y}");
            }
        }
    }
    // Without any difference between dabs, laying them over one another is the plain rule.
    let mut none = s.clone();
    none.brush.variation.roughness = 1e-7;
    for (a, b) in paint(&none).iter().zip(&even) {
        assert!((*a - *b).abs().max_element() < 1e-4, "{a} {b}");
    }
}

#[test]
fn applying_dabs_bit_by_bit_gives_the_replay() {
    use cadmium_painting::{Grain, StrokeSession, Variation};
    let f = fixture(fixtures::split_seam_plane(4), 96);
    let brush = BrushParams {
        radius: 0.1,
        alpha: BrushAlpha::Builtin(BuiltinAlpha::Splatter),
        more_alphas: [Some(BrushAlpha::Round), None, None],
        angle_jitter: 1.0,
        grain: Grain {
            texture: BrushAlpha::Builtin(BuiltinAlpha::Grunge),
            ..Default::default()
        },
        variation: Variation {
            roughness: 0.3,
            ..Default::default()
        },
        ..Default::default()
    };
    let s = across(brush, 0.5, 5);
    let target = PaintTarget {
        below: None,
        images: cadmium_painting::ImageLibrary::empty(),
        material: 0,
        surface: &f.surface,
        bvh: &f.bvh,
        map: &f.map,
        alphas: AlphaLibrary::builtins(),
    };
    let mut replay = LayerRaster::new(96, 96);
    rasterize_strokes(target, [&s], &mut replay);
    let mut live = LayerRaster::new(96, 96);
    let empty = Stroke {
        samples: Vec::new(),
        ..s.clone()
    };
    let mut session = StrokeSession::new(&empty, &f.map);
    for &sample in &s.samples {
        session.add_sample(target, sample, &mut live);
    }
    assert_eq!(replay, live);
}
