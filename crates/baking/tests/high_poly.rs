//! High-to-low baking: projection, tangent-space normals, heights, matching by name, cages,
//! anti-aliasing, occlusion from the high poly, map selection and storage.

use cadmium_baking::{
    BakeInput, BakedMaps, HighPoly, Progress, Skew, SurfaceAttributes, Targets, bake,
    projection::tangent_space_normal, skew_weights,
};
use cadmium_document::{BakeSettings, IdSource, MatchMode};
use cadmium_mesh::{Bvh, Mat4, MeshObject, Scene, SurfaceMesh, Vec3, fixtures};
use cadmium_painting::{TexelMap, TexelState};
use glam::{Vec2, Vec4};

struct Low {
    surface: SurfaceMesh,
    bvh: Bvh,
    map: std::sync::Arc<TexelMap>,
    attrs: SurfaceAttributes,
}

fn low(scene: &Scene, material: u32, res: u32) -> Low {
    let surface = SurfaceMesh::from_scene(scene, 0).expect("uv set");
    let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
        .map(|t| surface.triangle_positions(t))
        .collect();
    let bvh = Bvh::build(&tris);
    let map = std::sync::Arc::new(TexelMap::build(&surface, material, res, res, 2.0));
    let attrs = SurfaceAttributes::compute(&surface, &map);
    Low {
        surface,
        bvh,
        map,
        attrs,
    }
}

fn run(
    low: &Low,
    high: Option<&[Scene]>,
    settings: &BakeSettings,
    cage: Option<&[Vec3]>,
    previous: Option<&BakedMaps>,
) -> BakedMaps {
    run_skewed(low, high, settings, cage, previous, None)
}

fn run_skewed(
    low: &Low,
    high: Option<&[Scene]>,
    settings: &BakeSettings,
    cage: Option<&[Vec3]>,
    previous: Option<&BakedMaps>,
    skew: Option<Skew>,
) -> BakedMaps {
    let high = high.map(HighPoly::from_scenes);
    let targets = high.as_ref().map(|h| {
        Targets::new(
            h,
            &low.surface,
            settings.match_mode,
            &settings.low_suffix,
            &settings.high_suffix,
        )
    });
    let input = BakeInput {
        surface: &low.surface,
        bvh: &low.bvh,
        map: &low.map,
        attrs: &low.attrs,
        settings,
        high: high.as_ref().zip(targets.as_ref()),
        cage,
        previous,
        objects: None,
        skew,
        texels: None,
        high_unread: false,
    };
    bake(&input, &Progress::default()).expect("bake")
}

/// Settings for high-poly tests: cheap occlusion; rays along the (hard-edged) shading normals
/// so their reach is the same everywhere on a face.
fn settings() -> BakeSettings {
    BakeSettings {
        high_poly: vec!["test".into()],
        average_normals: false,
        ao_rays: 16,
        thickness_rays: 8,
        ..Default::default()
    }
}

/// `scene` with every object transformed by `m` and renamed `name` (when given).
fn transformed(scene: &Scene, m: Mat4, name: Option<&str>) -> Scene {
    let mut s = scene.clone();
    for o in &mut s.objects {
        o.world_from_object = m * o.world_from_object;
        if let Some(n) = name {
            o.name = n.into();
            o.path = n.into();
        }
    }
    s
}

/// A quad object (two triangles, counter-clockwise from +normal side) for high polys.
fn quad(name: &str, corners: [Vec3; 4], color: Vec4) -> MeshObject {
    let n = (corners[1] - corners[0])
        .cross(corners[3] - corners[0])
        .normalize();
    MeshObject {
        name: name.into(),
        path: name.into(),
        world_from_object: Mat4::IDENTITY,
        positions: corners.to_vec(),
        normals: vec![n; 4],
        uv_sets: vec![vec![Vec2::ZERO; 4]],
        triangles: vec![[0, 1, 2], [0, 2, 3]],
        triangle_material: vec![0, 0],
        triangle_face: Vec::new(),
        colors: vec![color; 4],
    }
}

fn scene_of(objects: Vec<MeshObject>) -> Scene {
    let mut s = Scene::default();
    s.materials.push(cadmium_mesh::MaterialSlot {
        name: "high".into(),
    });
    s.objects = objects;
    s
}

/// Interior texels whose position satisfies `select`.
fn texels(low: &Low, select: impl Fn(Vec3) -> bool) -> Vec<usize> {
    (0..low.attrs.texel_count())
        .filter(|&t| {
            low.map.state(t as u32) == TexelState::Interior && select(low.attrs.position(t))
        })
        .collect()
}

/// The paint-mesh frame at texel `t` (first sample): interpolated normal and tangent.
fn frame(low: &Low, t: usize) -> (Vec3, Vec4) {
    for tri in 0..low.map.triangle_count() as u32 {
        if let Some(s) = low.map.samples_of(tri).iter().find(|s| s.texel == t as u32) {
            let [a, b, c] = low.surface.triangle_normals(tri);
            let w = low.map.barycentric(&low.surface, tri, s.texel);
            return (
                a * w.x + b * w.y + c * w.z,
                low.surface.interpolate_tangent(tri, w),
            );
        }
    }
    panic!("texel {t} has no sample")
}

/// A dense sphere with smooth bumps: radius `1 + a * sin(k * theta) * sin(k * phi)`.
fn bumpy_sphere(a: f32, k: f32) -> Scene {
    let mut s = fixtures::uv_sphere(160, 80, 1.0);
    let o = &mut s.objects[0];
    for p in &mut o.positions {
        let d = p.normalize();
        let theta = d.y.acos();
        let phi = d.z.atan2(d.x);
        *p = d * (1.0 + a * (k * theta).sin() * (k * phi).sin());
    }
    o.generate_smooth_normals();
    s
}

#[test]
fn projected_normals_decode_back_to_the_high_poly() {
    let low = low(&fixtures::uv_sphere(24, 12, 1.0), 0, 96);
    let s = BakeSettings {
        frontal_distance: 0.03,
        rear_distance: 0.03,
        ..settings()
    };
    let maps = run(&low, Some(&[bumpy_sphere(0.02, 6.0)]), &s, None, None);
    let all = texels(&low, |p| p.y.abs() < 0.8);
    assert!(all.len() > 500);
    let (mut worst, mut detail) = (0.0f32, 0.0f32);
    for &t in &all {
        // The viewport's MikkTSpace decode of the tangent-space map gives the world normal.
        let (geo_n, tangent) = frame(&low, t);
        let tn = maps.normal_at(t);
        let b = tangent.w * geo_n.cross(tangent.truncate());
        let decoded = (tn.x * tangent.truncate() + tn.y * b + tn.z * geo_n).normalize();
        worst = worst.max(decoded.cross(maps.world_normal_at(t)).length());
        detail = detail.max(tn.truncate_z_len());
    }
    assert!(worst < 2e-3, "decode error {worst}");
    // The bumps tilt normals well away from the coarse sphere's.
    assert!(detail > 0.05, "max tangent tilt {detail}");
}

trait TiltExt {
    fn truncate_z_len(self) -> f32;
}

impl TiltExt for Vec3 {
    fn truncate_z_len(self) -> f32 {
        Vec2::new(self.x, self.y).length()
    }
}

#[test]
fn a_smooth_high_poly_sphere_bakes_radial_normals_onto_a_coarse_one() {
    let low = low(&fixtures::uv_sphere(16, 8, 1.0), 0, 64);
    let s = BakeSettings {
        frontal_distance: 0.04,
        rear_distance: 0.04,
        ..settings()
    };
    let maps = run(
        &low,
        Some(&[fixtures::uv_sphere(128, 64, 1.0)]),
        &s,
        None,
        None,
    );
    let all = texels(&low, |p| p.y.abs() < 0.85);
    let mut sum = 0.0f32;
    for &t in &all {
        let p = maps.position_at(t);
        // On the high sphere (to its tessellation) and its normal is radial there.
        assert!((p.length() - 1.0).abs() < 2e-3, "position {p}");
        let err = maps.world_normal_at(t).angle_between(p.normalize());
        assert!(err < 0.03, "normal error {err} at {p}");
        sum += err;
        // The coarse facets sit inside the sphere: positive height.
        assert!(maps.height_at(t) >= 0.5 - 1e-3);
    }
    assert!(sum / (all.len() as f32) < 0.01);
}

#[test]
fn height_measures_the_offset_and_flat_detail_bakes_flat() {
    let cube = fixtures::cube(4);
    let low = low(&cube, 0, 64);
    let high = transformed(&cube, Mat4::from_scale(Vec3::splat(1.02)), None);
    let maps = run(&low, Some(&[high]), &settings(), None, None);
    // Model size sqrt(3); frontal = rear = 0.01 sqrt(3); the faces moved out by 0.01.
    let expected = 0.5 + 0.5 * 0.01 / (0.01 * 3f32.sqrt());
    let face = texels(&low, |p| p.z > 0.49 && p.x.abs() < 0.4 && p.y.abs() < 0.4);
    assert!(!face.is_empty());
    for &t in &face {
        assert!(
            (maps.height_at(t) - expected).abs() < 2e-3,
            "{}",
            maps.height_at(t)
        );
        assert!(maps.normal_at(t).angle_between(Vec3::Z) < 1e-3);
        assert!(maps.world_normal_at(t).angle_between(Vec3::Z) < 1e-3);
        assert!((maps.position_at(t).z - 0.51).abs() < 1e-3);
    }
}

#[test]
fn a_cage_reaches_detail_beyond_the_frontal_distance() {
    let cube = fixtures::cube(4);
    let low = low(&cube, 0, 48);
    let high = transformed(&cube, Mat4::from_scale(Vec3::splat(1.1)), None);
    let s = BakeSettings {
        frontal_distance: 0.01,
        rear_distance: 0.04,
        ..settings()
    };
    let face = texels(&low, |p| p.z > 0.49 && p.x.abs() < 0.4 && p.y.abs() < 0.4);
    let without = run(&low, Some(std::slice::from_ref(&high)), &s, None, None);
    for &t in &face {
        assert!(
            (without.height_at(t) - 0.5).abs() < 1e-4,
            "missed: mid height"
        );
    }
    let cage: Vec<Vec3> = low.surface.positions.iter().map(|p| *p * 1.2).collect();
    let with = run(&low, Some(&[high]), &s, Some(&cage), None);
    let expected = 0.5 + 0.5 * 0.05 / (0.04 * 3f32.sqrt());
    for &t in &face {
        assert!(
            (with.height_at(t) - expected).abs() < 2e-3,
            "{}",
            with.height_at(t)
        );
    }
}

#[test]
fn matching_by_name_keeps_rays_on_their_own_part() {
    let cube = fixtures::cube(2);
    let mut low_scene = transformed(&cube, Mat4::from_translation(Vec3::X * -1.0), Some("a_low"));
    let mut b = transformed(&cube, Mat4::from_translation(Vec3::X), Some("b_low"));
    // Side by side in UV space so every texel belongs to one cube.
    for (scene, offset) in [(&mut low_scene, 0.0), (&mut b, 0.5)] {
        for uv in &mut scene.objects[0].uv_sets[0] {
            uv.x = uv.x * 0.5 + offset;
        }
    }
    low_scene.objects.extend(b.objects);
    let low = low(&low_scene, 0, 96);
    let at_a = |s: f32, name: &str| {
        transformed(
            &cube,
            Mat4::from_translation(Vec3::X * -1.0) * Mat4::from_scale(Vec3::splat(s)),
            Some(name),
        )
    };
    // b_high is an outer shell around A: the first surface rays from A meet.
    let mut high = at_a(1.02, "a_high");
    high.objects.extend(at_a(1.04, "b_high").objects);
    let face_a = texels(&low, |p| {
        p.z > 0.49 && (p.x + 1.0).abs() < 0.35 && p.y.abs() < 0.35
    });
    let face_b = texels(&low, |p| {
        p.z > 0.49 && (p.x - 1.0).abs() < 0.35 && p.y.abs() < 0.35
    });
    assert!(!face_a.is_empty() && !face_b.is_empty());
    let color = |name: &str| cadmium_baking::highpoly::name_color(name);
    let close =
        |maps: &BakedMaps, t: usize, c: Vec3| (maps.id_at(t) - c).abs().max_element() < 0.01;

    let s = BakeSettings {
        frontal_distance: 0.02,
        rear_distance: 0.02,
        id_source: IdSource::Object,
        ..settings()
    };
    let always = run(&low, Some(std::slice::from_ref(&high)), &s, None, None);
    assert!(face_a.iter().all(|&t| close(&always, t, color("b_high"))));

    let by_name = BakeSettings {
        match_mode: MatchMode::ByName,
        ..s
    };
    let matched = run(&low, Some(&[high]), &by_name, None, None);
    assert!(face_a.iter().all(|&t| close(&matched, t, color("a_high"))));
    // B's only candidate is the shell around A: nothing to hit.
    assert!(face_b.iter().all(|&t| matched.id[t] == [0, 0, 0, 255]));
}

#[test]
fn antialiasing_blends_texels_across_part_boundaries() {
    let low = low(&fixtures::cube(4), 0, 48);
    let (z, x) = (0.51, 0.013);
    let high = scene_of(vec![
        quad(
            "left",
            [
                Vec3::new(-0.7, -0.7, z),
                Vec3::new(x, -0.7, z),
                Vec3::new(x, 0.7, z),
                Vec3::new(-0.7, 0.7, z),
            ],
            Vec4::ONE,
        ),
        quad(
            "right",
            [
                Vec3::new(x, -0.7, z),
                Vec3::new(0.7, -0.7, z),
                Vec3::new(0.7, 0.7, z),
                Vec3::new(x, 0.7, z),
            ],
            Vec4::ONE,
        ),
    ]);
    let face = texels(&low, |p| p.z > 0.49 && p.x.abs() < 0.4 && p.y.abs() < 0.4);
    let (left, right) = (
        cadmium_baking::highpoly::name_color("left"),
        cadmium_baking::highpoly::name_color("right"),
    );
    let mixed = |maps: &BakedMaps| {
        face.iter()
            .filter(|&&t| {
                let c = maps.id_at(t);
                (c - left).abs().max_element() > 0.02 && (c - right).abs().max_element() > 0.02
            })
            .count()
    };
    let plain = run(
        &low,
        Some(std::slice::from_ref(&high)),
        &settings(),
        None,
        None,
    );
    assert_eq!(mixed(&plain), 0, "one sample: every texel is one part");
    let s = BakeSettings {
        antialiasing: 4,
        ..settings()
    };
    let smooth = run(&low, Some(&[high]), &s, None, None);
    let n = mixed(&smooth);
    assert!(n > 0, "anti-aliased texels on the boundary blend");
    assert!(n < face.len() / 4, "only boundary texels blend ({n})");
}

#[test]
fn occlusion_and_ids_come_from_the_high_poly() {
    let cube = fixtures::cube(4);
    let low = low(&cube, 0, 64);
    // A wall standing on the +Z face exists only in the high poly.
    let mut high = transformed(&cube, Mat4::from_scale(Vec3::splat(1.01)), None);
    high.objects.push(quad(
        "wall",
        [
            Vec3::new(0.1, -0.5, 0.5),
            Vec3::new(0.1, 0.5, 0.5),
            Vec3::new(0.1, 0.5, 1.5),
            Vec3::new(0.1, -0.5, 1.5),
        ],
        Vec4::new(1.0, 0.0, 0.0, 1.0),
    ));
    let s = BakeSettings {
        ao_rays: 64,
        id_source: IdSource::VertexColor,
        ..settings()
    };
    let near_wall = texels(&low, |p| {
        p.z > 0.49 && (p.x - 0.0).abs() < 0.06 && p.y.abs() < 0.3
    });
    let own = run(
        &low,
        None,
        &BakeSettings {
            ao_rays: 64,
            ..Default::default()
        },
        None,
        None,
    );
    let projected = run(&low, Some(&[high]), &s, None, None);
    let mean =
        |m: &BakedMaps| near_wall.iter().map(|&t| m.ao_at(t)).sum::<f32>() / near_wall.len() as f32;
    assert!(
        mean(&own) > 0.99,
        "the paint mesh alone is open: {}",
        mean(&own)
    );
    assert!(
        mean(&projected) < 0.85,
        "the wall occludes: {}",
        mean(&projected)
    );
    // Vertex colours: the cube has none (white).
    for &t in &near_wall {
        assert_eq!(projected.id[t], [255, 255, 255, 255]);
    }
}

#[test]
fn vertex_colours_become_the_id_map() {
    let low = low(&fixtures::cube(2), 0, 32);
    let z = 0.51;
    let high = scene_of(vec![quad(
        "red",
        [
            Vec3::new(-0.7, -0.7, z),
            Vec3::new(0.7, -0.7, z),
            Vec3::new(0.7, 0.7, z),
            Vec3::new(-0.7, 0.7, z),
        ],
        Vec4::new(1.0, 0.0, 0.2, 1.0),
    )]);
    let s = BakeSettings {
        id_source: IdSource::VertexColor,
        ..settings()
    };
    let maps = run(&low, Some(&[high]), &s, None, None);
    let srgb = (cadmium_material::color::linear_to_srgb(0.2) * 255.0).round() as u8;
    for t in texels(&low, |p| p.z > 0.49 && p.x.abs() < 0.4 && p.y.abs() < 0.4) {
        assert_eq!(maps.id[t], [255, 0, srgb, 255]);
    }
}

#[test]
fn unselected_maps_keep_the_previous_bake_and_bakes_round_trip_through_storage() {
    let cube = fixtures::cube(4);
    let low = low(&cube, 0, 32);
    let high = transformed(&cube, Mat4::from_scale(Vec3::splat(1.01)), None);
    let first = run(
        &low,
        Some(std::slice::from_ref(&high)),
        &settings(),
        None,
        None,
    );

    // Re-bake only AO with different settings: everything else is kept.
    let mut s = BakeSettings {
        ao_distance: 0.05,
        ..settings()
    };
    s.maps = cadmium_document::BakeMaps {
        normal: false,
        world_normal: false,
        position: false,
        height: false,
        id: false,
        ao: true,
        curvature: false,
        thickness: false,
        opacity: false,
        bent_normal: false,
    };
    let second = run(&low, Some(&[high]), &s, None, Some(&first));
    assert_eq!(second.normal, first.normal);
    assert_eq!(second.heights, first.heights);
    assert_eq!(second.curvature, first.curvature);
    assert_eq!(second.thickness, first.thickness);
    assert_eq!(second.opacity, first.opacity);
    assert_eq!(second.bent_normal, first.bent_normal);
    assert_eq!(second.settings, s);

    let stored = second.store().expect("store");
    let back = BakedMaps::load(&stored, &low.attrs).expect("load");
    assert_eq!(back.normal, second.normal);
    assert_eq!(back.world_normal, second.world_normal);
    assert_eq!(back.position, second.position);
    assert_eq!(back.id, second.id);
    assert_eq!(back.settings, second.settings);
    // Scalar maps are 16-bit in memory as in the file: exact.
    assert_eq!(back.ao, second.ao);
    assert_eq!(back.heights, second.heights);
    assert_eq!(back.curvature, second.curvature);
    assert_eq!(back.thickness, second.thickness);
    // A different resolution is refused.
    let small = low_attrs(&cube, 16);
    assert!(BakedMaps::load(&stored, &small).is_err());
}

fn low_attrs(scene: &Scene, res: u32) -> SurfaceAttributes {
    low(scene, 0, res).attrs
}

#[test]
fn tangent_inverse_handles_degenerate_frames() {
    let n = tangent_space_normal(Vec3::Z, Vec4::new(0.0, 0.0, 0.0, 1.0), Vec3::Z);
    assert!((n - Vec3::Z).length() < 1e-5);
    let tilted = Vec3::new(0.3, 0.0, 1.0).normalize();
    let n = tangent_space_normal(Vec3::Z, Vec4::new(1.0, 0.0, 0.0, 1.0), tilted);
    assert!((n - tilted).length() < 1e-5);
    // Mirrored UVs: the bitangent sign flips y.
    let up = Vec3::new(0.0, 0.3, 1.0).normalize();
    let n = tangent_space_normal(Vec3::Z, Vec4::new(1.0, 0.0, 0.0, -1.0), up);
    assert!((n - Vec3::new(0.0, -0.3, 1.0).normalize()).length() < 1e-5);
}

#[test]
fn opacity_marks_where_the_high_poly_was_found() {
    // The high poly covers only the right half of the plane (x > 0), just above it.
    let low = low(&fixtures::split_seam_plane(4), 0, 64);
    let high = scene_of(vec![quad(
        "half",
        [
            Vec3::new(0.0, 0.0, 0.002),
            Vec3::new(1.0, 0.0, 0.002),
            Vec3::new(1.0, 1.0, 0.002),
            Vec3::new(0.0, 1.0, 0.002),
        ],
        Vec4::ONE,
    )]);
    let maps = run(&low, Some(&[high]), &settings(), None, None);
    let (covered, bare) = (texels(&low, |p| p.x > 0.05), texels(&low, |p| p.x < -0.05));
    assert!(!covered.is_empty() && !bare.is_empty());
    assert!(covered.iter().all(|&t| maps.opacity_at(t) > 0.99));
    assert!(bare.iter().all(|&t| maps.opacity_at(t) < 0.01));
    // Without a high poly the paint mesh is its own source: opaque everywhere.
    let own = run(&low, None, &BakeSettings::default(), None, None);
    assert!(
        texels(&low, |_| true)
            .iter()
            .all(|&t| own.opacity_at(t) > 0.99)
    );
}

#[test]
fn bent_normals_lean_away_from_occluders() {
    // The step block's concave corner (centred on the block, so at x = y = 0): on the wall
    // facing +Y (y = 0, x from 0 to 1), the wall facing +X at x = 0 hides the rays leaving towards -X, so near it the open directions lean
    // towards +X; far from it they are about the surface normal.
    let low = low(&fixtures::step_block(4), 0, 128);
    let settings = BakeSettings {
        ao_rays: 128,
        average_normals: false,
        ..Default::default()
    };
    let maps = run(&low, None, &settings, None, None);
    let world = |t: usize| {
        let (n, tangent) = frame(&low, t);
        let tv = tangent.truncate();
        let b = tangent.w * n.cross(tv);
        let v = maps.bent_normal_at(t);
        (tv * v.x + b * v.y + n * v.z).normalize()
    };
    let on_wall = |p: Vec3, lo: f32, hi: f32| p.y.abs() < 1e-3 && p.x > lo && p.x < hi;
    let near = texels(&low, |p| on_wall(p, 0.02, 0.15) && p.z.abs() < 0.3);
    let far = texels(&low, |p| on_wall(p, 0.75, 0.95) && p.z.abs() < 0.3);
    assert!(!near.is_empty() && !far.is_empty());
    let mean = |ts: &[usize]| ts.iter().map(|&t| world(t)).sum::<Vec3>() / ts.len() as f32;
    let (n, f) = (mean(&near), mean(&far));
    assert!(
        n.x > 0.15,
        "near the corner the bent normal leans away from the wall: {n}"
    );
    assert!(n.x > f.x + 0.1, "more than far from it: {n} vs {f}");
    assert!(f.y > 0.85, "far from it, about the surface normal: {f}");
}

#[test]
fn an_automatic_cage_starts_rays_below_overhangs() {
    // The high poly: a surface just above the plane, and a plate further out over the same
    // area (an overhang). The frontal distance reaches past the plate.
    let low = low(&fixtures::split_seam_plane(4), 0, 64);
    let plate = |name: &str, z: f32| {
        quad(
            name,
            [
                Vec3::new(-1.0, 0.0, z),
                Vec3::new(1.0, 0.0, z),
                Vec3::new(1.0, 1.0, z),
                Vec3::new(-1.0, 1.0, z),
            ],
            Vec4::ONE,
        )
    };
    let high = scene_of(vec![plate("surface", 0.02), plate("overhang", 0.3)]);
    let s = BakeSettings {
        frontal_distance: 0.2,
        ..settings()
    };
    let inner = texels(&low, |p| p.x.abs() < 0.9 && p.y > 0.1 && p.y < 0.9);
    let found_z = |maps: &BakedMaps| {
        inner.iter().map(|&t| maps.position_at(t).z).sum::<f32>() / inner.len() as f32
    };
    // From the frontal distance, rays meet the overhang first.
    let fixed = run(&low, Some(std::slice::from_ref(&high)), &s, None, None);
    assert!((found_z(&fixed) - 0.3).abs() < 0.01, "{}", found_z(&fixed));
    // The automatic cage sits just above the near surface, so rays find it.
    let high_poly = HighPoly::from_scenes(std::slice::from_ref(&high));
    let targets = Targets::new(&high_poly, &low.surface, s.match_mode, "_low", "_high");
    let size = low.attrs.model_size();
    let cage = cadmium_baking::auto_cage(&low.surface, &targets, s.frontal_distance * size, size);
    assert!(cage.iter().all(|p| p.z > 0.02 && p.z < 0.05), "{cage:?}");
    let caged = run(&low, Some(&[high]), &s, Some(&cage), None);
    assert!(
        (found_z(&caged) - 0.02).abs() < 0.002,
        "{}",
        found_z(&caged)
    );
    assert!(inner.iter().all(|&t| caged.opacity_at(t) > 0.99));
}

#[test]
fn bakes_of_some_objects_keep_the_other_texels() {
    let low = low(&fixtures::step_block(2), 0, 48);
    let bake_with = |s: &BakeSettings, previous: Option<&BakedMaps>, objects: Option<&[bool]>| {
        let input = BakeInput {
            previous,
            objects,
            ..BakeInput::low(&low.surface, &low.bvh, &low.map, &low.attrs, s)
        };
        bake(&input, &Progress::default()).expect("bake")
    };
    let first = bake_with(&BakeSettings::default(), None, None);
    // Different settings, so a re-bake changes the maps where it runs.
    let s = BakeSettings {
        ao_distance: 0.02,
        ..Default::default()
    };
    let everything = bake_with(&s, Some(&first), None);
    assert_ne!(everything.ao, first.ao);
    // The block's only object left out: nothing changes. Included: the same as a full bake.
    let none = bake_with(&s, Some(&first), Some(&[false]));
    assert_eq!(none.ao, first.ao);
    assert_eq!(none.bent_normal, first.bent_normal);
    assert_eq!(none.opacity, first.opacity);
    let all = bake_with(&s, Some(&first), Some(&[true]));
    assert_eq!(all.ao, everything.ao);
    assert_eq!(all.bent_normal, everything.bent_normal);
}

/// The skew map straightens the rays: a plane above a cube's face is met straight above each
/// texel where the map is painted, not where the smoothed normals lean to.
#[test]
fn the_skew_map_straightens_the_rays() {
    let cube = fixtures::cube(4);
    let low = low(&cube, 0, 64);
    let plane = scene_of(vec![quad(
        "plane",
        [
            Vec3::new(-2.0, -2.0, 0.55),
            Vec3::new(2.0, -2.0, 0.55),
            Vec3::new(2.0, 2.0, 0.55),
            Vec3::new(-2.0, 2.0, 0.55),
        ],
        Vec4::ONE,
    )]);
    let high = [plane];
    // Rays along normals smoothed across the cube's edges (the default): they lean near them.
    let settings = BakeSettings {
        high_poly: vec!["test".into()],
        average_normals: true,
        frontal_distance: 0.1,
        ao_rays: 4,
        thickness_rays: 4,
        ..Default::default()
    };
    let face = texels(&low, |p| {
        p.z > 0.4999 && p.x.abs() < 0.47 && p.y.abs() < 0.47
    });
    assert!(face.len() > 100);
    // How far from straight above its texel the plane was met, at worst.
    let lean = |maps: &BakedMaps| {
        face.iter()
            .map(|&t| {
                let p = low.attrs.position(t);
                (maps.position_at(t) - Vec3::new(p.x, p.y, 0.55)).length()
            })
            .fold(0.0, f32::max)
    };
    let plain = run(&low, Some(&high), &settings, None, None);
    let leaning = lean(&plain);
    assert!(leaning > 0.02, "{leaning}");
    assert_eq!(plain.skew, 0);

    let n = low.attrs.texel_count();
    let (ones, halves) = (vec![1.0; n], vec![0.5; n]);
    let painted = |weights: &[f32], cage: Option<&[Vec3]>| {
        let skew = Skew {
            weights,
            fingerprint: 7,
        };
        run_skewed(&low, Some(&high), &settings, cage, None, Some(skew))
    };
    // Painted all over: straight everywhere. Half painted: half way.
    let straight = painted(&ones, None);
    assert!(lean(&straight) < 3e-4, "{}", lean(&straight));
    let half = lean(&painted(&halves, None));
    assert!(
        half > leaning * 0.3 && half < leaning * 0.7,
        "{half} of {leaning}"
    );
    // The plane is the plane however its rays came: flat, and all there.
    for &t in &face {
        assert!(straight.world_normal_at(t).z > 0.9999);
        assert!(straight.opacity_at(t) > 0.999);
    }
    // What the bake was made with stays with it, through storage too.
    assert_eq!(straight.skew, 7);
    let stored = straight.store().expect("store");
    assert_eq!(stored.skew, 7);
    assert_eq!(BakedMaps::load(&stored, &low.attrs).expect("load").skew, 7);

    // With a cage (pushed out along the smoothed normals) rays lean as the cage does; the
    // skew map turns them all the same.
    let averaged = cadmium_baking::projection::averaged_normals(&low.surface);
    let cage: Vec<Vec3> = low
        .surface
        .positions
        .iter()
        .zip(&averaged)
        .map(|(p, n)| *p + *n * 0.12)
        .collect();
    let caged = run(&low, Some(&high), &settings, Some(&cage), None);
    assert!(lean(&caged) > 0.02);
    assert!(lean(&painted(&ones, Some(&cage))) < 3e-4);

    // Hard edges protected: near the face's edges the turn is held back, growing evenly to
    // the reach (a tenth of the cube's diagonal here); beyond it, all of it.
    let protecting = BakeSettings {
        skew_protect_edges: true,
        skew_edge_distance: 0.1,
        skew_edge_contrast: 0.0,
        ..settings.clone()
    };
    let progress = Progress::default();
    let weights =
        skew_weights(&low.surface, &low.attrs, &ones, &protecting, &progress).expect("weights");
    let reach = 0.1 * low.attrs.model_size();
    for &t in &face {
        let p = low.attrs.position(t);
        let from_edge = 0.5 - p.x.abs().max(p.y.abs());
        let want = (from_edge / reach).min(1.0);
        assert!(
            (weights[t] - want).abs() < 0.02,
            "{p}: {} for {want}",
            weights[t]
        );
    }
    let held = lean(&painted(&weights, None));
    assert!(held > 0.005 && held < leaning, "{held}");
    let middle = texels(&low, |p| p.z > 0.4999 && p.x.abs() < 0.3 && p.y.abs() < 0.3);
    assert!(middle.iter().all(|&t| weights[t] == 1.0));
    // Not protected: the map as it was painted. Nothing painted: nothing turned.
    let open = BakeSettings {
        skew_protect_edges: false,
        ..settings.clone()
    };
    let as_painted =
        skew_weights(&low.surface, &low.attrs, &halves, &open, &progress).expect("weights");
    assert!(face.iter().all(|&t| as_painted[t] == 0.5));
    let none = skew_weights(
        &low.surface,
        &low.attrs,
        &vec![0.0; n],
        &protecting,
        &progress,
    )
    .expect("weights");
    assert!(none.iter().all(|&w| w == 0.0));
    let untouched = painted(&none, None);
    assert_eq!(untouched.position, plain.position);
    assert_eq!(untouched.normal, plain.normal);
}
