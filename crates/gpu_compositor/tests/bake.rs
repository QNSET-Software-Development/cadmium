//! The GPU baker matches the CPU baker (`cadmium_baking::bake`).
//!
//! Projected maps agree to float precision. Rays that graze an edge can go either way on the two
//! implementations, so occlusion and thickness are compared by their mean difference and by the
//! fraction of texels that differ by more than one ray's worth.

use cadmium_baking::{
    BakeInput, BakedMaps, HighPoly, Progress, Skew, SurfaceAttributes, Targets, bake,
};
use cadmium_document::{BakeSettings, IdSource, MatchMode};
use cadmium_gpu_compositor::GpuBaker;
use cadmium_mesh::{Bvh, Mat4, Scene, SurfaceMesh, Vec3, fixtures};
use cadmium_painting::TexelMap;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let (_, device, queue) = cadmium_gpu::test_device()?;
    Some((device, queue))
}

struct Low {
    surface: SurfaceMesh,
    bvh: Bvh,
    map: std::sync::Arc<TexelMap>,
    attrs: SurfaceAttributes,
}

fn low(scene: &Scene, res: u32) -> Low {
    let surface = SurfaceMesh::from_scene(scene, 0).expect("uv set");
    let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
        .map(|t| surface.triangle_positions(t))
        .collect();
    let bvh = Bvh::build(&tris);
    let map = std::sync::Arc::new(TexelMap::build(&surface, 0, res, res, 2.0));
    let attrs = SurfaceAttributes::compute(&surface, &map);
    Low {
        surface,
        bvh,
        map,
        attrs,
    }
}

/// Bakes on both and returns (cpu, gpu).
fn both(
    gpu: &GpuBaker,
    low: &Low,
    high: Option<&[Scene]>,
    settings: &BakeSettings,
    cage: Option<&[Vec3]>,
) -> (BakedMaps, BakedMaps) {
    both_skewed(gpu, low, high, settings, cage, None)
}

/// [`both`], with a skew map.
fn both_skewed(
    gpu: &GpuBaker,
    low: &Low,
    high: Option<&[Scene]>,
    settings: &BakeSettings,
    cage: Option<&[Vec3]>,
    skew: Option<Skew>,
) -> (BakedMaps, BakedMaps) {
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
        previous: None,
        objects: None,
        skew,
        texels: None,
        high_unread: false,
    };
    let cpu = bake(&input, &Progress::default()).expect("cpu bake");
    let t = std::time::Instant::now();
    let gpu = gpu.bake(&input, &Progress::default()).expect("gpu bake");
    println!("GPU bake: {:?}", t.elapsed());
    (cpu, gpu)
}

fn valid(low: &Low) -> Vec<usize> {
    (0..low.attrs.texel_count())
        .filter(|&t| low.attrs.valid[t])
        .collect()
}

/// Fraction of texels where `differs`.
fn fraction(texels: &[usize], differs: impl Fn(usize) -> bool) -> f32 {
    texels.iter().filter(|&&t| differs(t)).count() as f32 / texels.len().max(1) as f32
}

fn compare(name: &str, low: &Low, cpu: &BakedMaps, gpu: &BakedMaps, rays: (u32, u32)) {
    let texels = valid(low);
    let angle = |a: Vec3, b: Vec3| a.cross(b).length();
    let normal = fraction(&texels, |t| {
        angle(cpu.normal_at(t), gpu.normal_at(t)) > 2e-3
    });
    let world = fraction(&texels, |t| {
        angle(cpu.world_normal_at(t), gpu.world_normal_at(t)) > 2e-3
    });
    let position = fraction(&texels, |t| {
        (0..3).any(|c| cpu.position[t][c].abs_diff(gpu.position[t][c]) > 4)
    });
    let height = fraction(&texels, |t| {
        (cpu.height_at(t) - gpu.height_at(t)).abs() > 2e-3
    });
    let id = fraction(&texels, |t| {
        (0..3).any(|c| cpu.id[t][c].abs_diff(gpu.id[t][c]) > 1)
    });
    // Scalar maps are 16-bit unorm.
    let unit = cadmium_baking::unit16;
    let mean = |a: &[u16], b: &[u16]| {
        texels
            .iter()
            .map(|&t| (unit(a[t]) - unit(b[t])).abs())
            .sum::<f32>()
            / texels.len() as f32
    };
    let ao_mean = mean(&cpu.ao, &gpu.ao);
    let th_mean = mean(&cpu.thickness, &gpu.thickness);
    let ao_off = fraction(&texels, |t| {
        (cpu.ao_at(t) - gpu.ao_at(t)).abs() > 1.5 / rays.0 as f32
    });
    let th_off = fraction(&texels, |t| {
        (cpu.thickness_at(t) - gpu.thickness_at(t)).abs() > 0.05
    });
    let curvature = mean(&cpu.curvature, &gpu.curvature);
    let worst = |a: &[u16], b: &[u16]| {
        texels
            .iter()
            .map(|&t| (unit(a[t]) - unit(b[t])).abs())
            .fold(0.0f32, f32::max)
    };
    let identical = texels
        .iter()
        .filter(|&&t| cpu.normal[t] == gpu.normal[t] && cpu.world_normal[t] == gpu.world_normal[t])
        .count();
    println!(
        "{name}: {identical} of {} texels bit-identical normals; worst height {:.2e}, ao {:.3}, thickness {:.2e}",
        texels.len(),
        worst(&cpu.heights, &gpu.heights),
        worst(&cpu.ao, &gpu.ao),
        worst(&cpu.thickness, &gpu.thickness)
    );
    println!(
        "{name}: normal {normal:.4}, world {world:.4}, position {position:.4}, height {height:.4}, id {id:.4}, ao mean {ao_mean:.5} off {ao_off:.4}, thickness mean {th_mean:.5} off {th_off:.4}, curvature {curvature:.5}"
    );
    for (what, f) in [
        ("normal", normal),
        ("world normal", world),
        ("position", position),
        ("height", height),
        ("id", id),
    ] {
        assert!(
            f < 0.005,
            "{name}: {what} differs on {:.2}% of texels",
            f * 100.0
        );
    }
    assert!(
        ao_mean < 0.01 && ao_off < 0.02,
        "{name}: ao {ao_mean} / {ao_off}"
    );
    assert!(
        th_mean < 0.01 && th_off < 0.02,
        "{name}: thickness {th_mean} / {th_off}"
    );
    // Curvature is computed on the CPU from the (equal) normals.
    assert!(curvature < 0.005, "{name}: curvature {curvature}");
    let _ = rays.1;
}

#[test]
fn gpu_bakes_the_paint_mesh_like_the_cpu() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let gpu = GpuBaker::new(&device, &queue);
    let low = low(&fixtures::step_block(4), 96);
    let s = BakeSettings {
        ao_rays: 32,
        thickness_rays: 16,
        id_source: IdSource::Object,
        ..Default::default()
    };
    let (cpu, gpu_maps) = both(&gpu, &low, None, &s, None);
    // Without a high poly the projected maps are exact.
    assert_eq!(cpu.normal, gpu_maps.normal);
    assert_eq!(cpu.world_normal, gpu_maps.world_normal);
    assert_eq!(cpu.position, gpu_maps.position);
    assert_eq!(cpu.id, gpu_maps.id);
    compare("low as high", &low, &cpu, &gpu_maps, (32, 16));
    // The occlusion is real: the inner corner is darker than the open faces.
    let mean_ao = (0..gpu_maps.ao.len())
        .map(|t| gpu_maps.ao_at(t))
        .sum::<f32>()
        / gpu_maps.ao.len() as f32;
    assert!(mean_ao < 0.99);
}

/// A rippled copy of a mesh: vertices pushed along their normals.
fn rippled(mut scene: Scene, amount: f32) -> Scene {
    for o in &mut scene.objects {
        for (p, n) in o.positions.iter_mut().zip(&o.normals) {
            *p += *n * amount * (0.3 + (p.x * 19.0).sin() * (p.y * 17.0 + p.z * 13.0).sin());
        }
        o.generate_smooth_normals();
        o.colors = o
            .positions
            .iter()
            .map(|p| glam::Vec4::new(0.5 + 0.5 * p.x.sin(), 0.5 + 0.5 * p.y.cos(), 0.3, 1.0))
            .collect();
    }
    scene
}

#[test]
fn gpu_projects_high_polys_like_the_cpu() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let gpu = GpuBaker::new(&device, &queue);

    // Anti-aliased projection of a rippled step block, occlusion from the high poly.
    let low_block = low(&fixtures::step_block(2), 96);
    let s = BakeSettings {
        high_poly: vec!["rippled".into()],
        ao_rays: 32,
        thickness_rays: 16,
        antialiasing: 2,
        frontal_distance: 0.02,
        rear_distance: 0.02,
        ..Default::default()
    };
    let high = rippled(fixtures::step_block(12), 0.012);
    let (cpu, gpu_maps) = both(&gpu, &low_block, Some(&[high]), &s, None);
    assert!(gpu_maps.has_normal_detail());
    compare("rippled block, 2x2", &low_block, &cpu, &gpu_maps, (32, 16));

    // Matching by name with a cage and vertex-colour IDs: two spheres side by side.
    let ball = |name: &str, x: f32, scene: Scene| {
        let mut s = scene;
        for o in &mut s.objects {
            o.name = name.into();
            o.path = name.into();
            o.world_from_object = Mat4::from_translation(Vec3::X * x);
        }
        s
    };
    let mut low_scene = ball("a_low", -1.2, fixtures::uv_sphere(24, 12, 1.0));
    let mut b = ball("b_low", 1.2, fixtures::uv_sphere(24, 12, 1.0));
    for (scene, offset) in [(&mut low_scene, 0.0), (&mut b, 0.5)] {
        for uv in &mut scene.objects[0].uv_sets[0] {
            uv.x = uv.x * 0.5 + offset;
        }
    }
    low_scene.objects.extend(b.objects);
    let low_balls = low(&low_scene, 96);
    let mut high = ball(
        "a_high",
        -1.2,
        rippled(fixtures::uv_sphere(96, 48, 1.0), 0.02),
    );
    high.objects.extend(
        ball(
            "b_high",
            1.2,
            rippled(fixtures::uv_sphere(64, 32, 1.0), 0.03),
        )
        .objects,
    );
    let cage: Vec<Vec3> = low_balls
        .surface
        .positions
        .iter()
        .zip(&low_balls.surface.normals)
        .map(|(p, n)| *p + *n * 0.08)
        .collect();
    let s = BakeSettings {
        high_poly: vec!["balls".into()],
        match_mode: MatchMode::ByName,
        id_source: IdSource::VertexColor,
        ao_rays: 16,
        thickness_rays: 8,
        rear_distance: 0.03,
        ..Default::default()
    };
    let (cpu, gpu_maps) = both(&gpu, &low_balls, Some(&[high]), &s, Some(&cage));
    assert!(gpu_maps.has_normal_detail());
    compare(
        "named spheres with a cage",
        &low_balls,
        &cpu,
        &gpu_maps,
        (16, 8),
    );

    // The same with a skew map: the turn growing across the texture, with the cage and
    // without it, one sample a texel and four.
    let n = low_balls.attrs.texel_count();
    let width = low_balls.attrs.width as usize;
    let weights: Vec<f32> = (0..n)
        .map(|t| (t % width) as f32 / (width - 1) as f32)
        .collect();
    let skew = Skew {
        weights: &weights,
        fingerprint: 1,
    };
    let high = || {
        let mut high = ball(
            "a_high",
            -1.2,
            rippled(fixtures::uv_sphere(96, 48, 1.0), 0.02),
        );
        high.objects.extend(
            ball(
                "b_high",
                1.2,
                rippled(fixtures::uv_sphere(64, 32, 1.0), 0.03),
            )
            .objects,
        );
        high
    };
    for (name, cage, antialiasing) in [
        ("skewed, with a cage", Some(cage.as_slice()), 1),
        ("skewed, 2x2", None, 2),
    ] {
        let s = BakeSettings {
            antialiasing,
            frontal_distance: 0.05,
            ..s.clone()
        };
        let (cpu, gpu_maps) = both_skewed(&gpu, &low_balls, Some(&[high()]), &s, cage, Some(skew));
        assert_eq!((cpu.skew, gpu_maps.skew), (1, 1));
        compare(name, &low_balls, &cpu, &gpu_maps, (16, 8));
    }
}

/// Not a correctness test: CPU and GPU bake times at 2048^2 for a 65k-triangle high poly. Run
/// with `cargo test --release -p cadmium-gpu-compositor --test bake bake_timing -- --ignored
/// --nocapture`.
#[test]
#[ignore]
fn bake_timing() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let gpu = GpuBaker::new(&device, &queue);
    let low = low(&fixtures::uv_sphere(64, 32, 1.0), 2048);
    let s = BakeSettings {
        high_poly: vec!["rippled".into()],
        frontal_distance: 0.03,
        rear_distance: 0.03,
        ..Default::default()
    };
    let high = [rippled(fixtures::uv_sphere(256, 128, 1.0), 0.02)];
    let h = HighPoly::from_scenes(&high);
    let targets = Targets::new(
        &h,
        &low.surface,
        s.match_mode,
        &s.low_suffix,
        &s.high_suffix,
    );
    let input = BakeInput {
        surface: &low.surface,
        bvh: &low.bvh,
        map: &low.map,
        attrs: &low.attrs,
        settings: &s,
        high: Some((&h, &targets)),
        cage: None,
        previous: None,
        objects: None,
        skew: None,
        texels: None,
        high_unread: false,
    };
    for aa in [1, 2] {
        let s = BakeSettings {
            antialiasing: aa,
            ..s.clone()
        };
        let input = BakeInput {
            settings: &s,
            ..input
        };
        let t = std::time::Instant::now();
        bake(&input, &Progress::default()).expect("cpu");
        let cpu = t.elapsed();
        let t = std::time::Instant::now();
        gpu.bake(&input, &Progress::default()).expect("gpu");
        println!(
            "2048\u{b2}, {aa}\u{d7}{aa} samples, 48 AO + 16 thickness rays: CPU {cpu:?}, GPU {:?}",
            t.elapsed()
        );
    }
}
