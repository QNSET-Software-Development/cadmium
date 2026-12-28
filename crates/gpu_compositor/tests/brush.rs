//! GPU brush vs. the CPU reference rasterizer on the seam fixtures: identical dabs, so the
//! rasters must agree to half-float precision (the GPU stores rasters as RGBA16F).

use cadmium_compositor::SetEvaluator;
use cadmium_document::{LayerId, MeshSource, Project};
use cadmium_gpu_compositor::GpuCompositor;
use cadmium_material::Channel;
use cadmium_mesh::{Bvh, Scene, SurfaceMesh, fixtures};
use cadmium_painting::{
    AlphaLibrary, BrushParams, ChannelValues, ImageLibrary, LayerRaster, PaintTarget, Stroke,
    StrokeSample, Tool, rasterize_strokes,
};
use glam::Vec3;

const RES: u32 = 96;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let (_, device, queue) = cadmium_gpu::test_device()?;
    Some((device, queue))
}

/// A stroke following `points` on the surface, viewed along `-normal`.
fn stroke(
    tool: Tool,
    values: &[(Channel, [f32; 4])],
    radius: f32,
    points: &[(Vec3, Vec3)],
) -> Stroke {
    let mut v = ChannelValues::new();
    for (c, x) in values {
        v.insert(*c, *x);
    }
    Stroke {
        view: None,
        options: Default::default(),
        tool,
        brush: BrushParams {
            radius,
            hardness: 0.4,
            flow: 0.7,
            opacity: 0.9,
            ..Default::default()
        },
        values: v,
        seed: 0,
        samples: points
            .iter()
            .enumerate()
            .map(|(i, &(p, n))| StrokeSample {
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
            })
            .collect(),
    }
}

fn check(name: &str, scene: Scene, strokes: Vec<Stroke>) {
    check_with(name, scene, strokes, &ImageLibrary::default(), STRICT);
}

/// Largest difference allowed, and the fraction of painted texels allowed beyond 0.002.
#[derive(Clone, Copy)]
struct Tolerance {
    max: f32,
    loose: f32,
}

/// Direct deposits: within half-float precision everywhere.
const STRICT: Tolerance = Tolerance {
    max: 2e-3,
    loose: 0.0,
};

/// Smudge re-reads the layer on every dab, and the GPU stores it as half floats, so rounding
/// compounds along the stroke (~0.001 after one dab, ~0.004 after 30): never more than one
/// 8-bit level, but spread over the texels a long smudge touches.
const READS_BACK: Tolerance = Tolerance {
    max: 5e-3,
    loose: 0.2,
};

fn check_with(
    name: &str,
    scene: Scene,
    strokes: Vec<Stroke>,
    images: &ImageLibrary,
    tolerance: Tolerance,
) {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv");
    let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
        .map(|t| surface.triangle_positions(t))
        .collect();
    let bvh = Bvh::build(&tris);
    let project = Project::new(
        MeshSource {
            path: "fixture".into(),
            sha256: String::new(),
            uv_set: 0,
            embed: true,
            fold_uvs: false,
            cut_uvs: false,
        },
        scene.objects.iter().map(|o| o.path.clone()),
        scene.materials.iter().map(|m| m.name.clone()),
        [RES, RES],
    );
    let set = &project.texture_sets[0];
    let mut ev = SetEvaluator::new(&surface, set, 0);
    let target = PaintTarget {
        below: None,
        surface: &surface,
        bvh: &bvh,
        map: ev.map(),
        alphas: AlphaLibrary::builtins(),
        images,
        material: 0,
    };
    let mut cpu = LayerRaster::new(RES, RES);
    rasterize_strokes(target, &strokes, &mut cpu);

    let mut gpu = GpuCompositor::new(&device, &queue);
    gpu.sync(0, set, &mut ev, &surface, &bvh).expect("sync");
    let target = PaintTarget {
        below: None,
        surface: &surface,
        bvh: &bvh,
        map: ev.map(),
        alphas: AlphaLibrary::builtins(),
        images,
        material: 0,
    };
    let raster = LayerId(1);
    gpu.replay(0, target, raster, &strokes, None);

    let mut checked = 0;
    for (channel, want) in cpu.channels() {
        let got = gpu
            .read_raster(0, raster, channel)
            .unwrap_or_else(|| panic!("{name}: GPU raster lacks {channel:?}"));
        let worst = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (*a - *b).abs().max_element())
            .fold(0.0f32, f32::max);
        let painted = want.iter().filter(|p| p.w > 0.01).count();
        let loose = want
            .iter()
            .zip(&got)
            .filter(|(a, b)| (**a - **b).abs().max_element() >= 2e-3)
            .count();
        println!(
            "{name} {channel:?}: {painted} texels painted, max difference {worst:.5}, {loose} beyond 0.002"
        );
        assert!(painted > 0, "{name}: nothing painted");
        assert!(
            worst < tolerance.max,
            "{name} {channel:?}: max difference {worst}"
        );
        assert!(
            loose as f32 <= tolerance.loose * painted as f32,
            "{name} {channel:?}: {loose} texels differ by more than 0.002"
        );
        checked += 1;
    }
    assert!(checked > 0);
}

fn line(from: Vec3, to: Vec3, normal: impl Fn(Vec3) -> Vec3, n: usize) -> Vec<(Vec3, Vec3)> {
    (0..=n)
        .map(|i| {
            let p = from.lerp(to, i as f32 / n as f32);
            (p, normal(p))
        })
        .collect()
}

#[test]
fn split_seam_plane_with_paint_and_erase() {
    let points = line(
        Vec3::new(-0.8, 0.0, 0.0),
        Vec3::new(0.8, 0.0, 0.0),
        |_| Vec3::Z,
        40,
    );
    let strokes = vec![
        stroke(
            Tool::Paint,
            &[
                (Channel::BaseColor, [0.9, 0.2, 0.1, 1.0]),
                (Channel::Roughness, [0.8; 4]),
            ],
            0.15,
            &points,
        ),
        stroke(
            Tool::Paint,
            &[(Channel::BaseColor, [0.1, 0.3, 0.9, 1.0])],
            0.1,
            &line(
                Vec3::new(0.0, -0.8, 0.0),
                Vec3::new(0.0, 0.8, 0.0),
                |_| Vec3::Z,
                30,
            ),
        ),
        stroke(
            Tool::Erase,
            &[(Channel::Roughness, [0.0; 4])],
            0.08,
            &line(
                Vec3::new(-0.4, -0.4, 0.0),
                Vec3::new(0.4, 0.4, 0.0),
                |_| Vec3::Z,
                20,
            ),
        ),
    ];
    check("split plane", fixtures::split_seam_plane(4), strokes);
}

#[test]
fn sphere_cylinder_cube_and_mirrored_uvs() {
    let around = |p: Vec3| p.normalize();
    check(
        "sphere",
        fixtures::uv_sphere(32, 16, 1.0),
        vec![stroke(
            Tool::Paint,
            &[
                (Channel::Metallic, [1.0; 4]),
                (Channel::Roughness, [0.2; 4]),
            ],
            0.3,
            &line(
                Vec3::new(-0.9, 0.3, 0.3),
                Vec3::new(0.9, 0.3, 0.3),
                around,
                50,
            )
            .into_iter()
            .map(|(p, _)| (p.normalize(), p.normalize()))
            .collect::<Vec<_>>(),
        )],
    );
    // Across the cylinder's wrap-around seam.
    let cyl: Vec<(Vec3, Vec3)> = (0..=40)
        .map(|i| {
            // The seam is at angle 0, where n = (1, 0, 0).
            let a = -1.0 + 2.0 * i as f32 / 40.0;
            let n = Vec3::new(a.cos(), 0.0, -a.sin());
            (n + Vec3::new(0.0, 0.2, 0.0), n)
        })
        .collect();
    check(
        "cylinder",
        fixtures::cylinder(24, 4),
        vec![stroke(
            Tool::Paint,
            &[(Channel::Height, [0.5; 4])],
            0.35,
            &cyl,
        )],
    );
    // Over the cube's top edge (two faces, two Texture Sets: the side set is painted).
    check(
        "cube edge",
        fixtures::cube(2),
        vec![stroke(
            Tool::Paint,
            &[(Channel::BaseColor, [0.2, 0.8, 0.3, 1.0])],
            0.3,
            &line(
                Vec3::new(-0.4, 0.45, 0.5),
                Vec3::new(0.4, 0.45, 0.5),
                |_| Vec3::new(0.0, 0.7, 0.7).normalize(),
                20,
            ),
        )],
    );
    check(
        "mirrored plane",
        fixtures::mirrored_plane(4),
        vec![stroke(
            Tool::Paint,
            &[(Channel::Emissive, [1.0, 0.5, 0.0, 1.0])],
            0.25,
            &line(
                Vec3::new(-0.7, 0.1, 0.0),
                Vec3::new(0.7, 0.1, 0.0),
                |_| Vec3::Z,
                30,
            ),
        )],
    );
}

/// Several rasters (forcing the tile pool to grow and reuse freed slices) each match the CPU
/// rasterizer.
#[test]
fn many_rasters_grow_the_array() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let scene = fixtures::split_seam_plane(4);
    let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv");
    let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
        .map(|t| surface.triangle_positions(t))
        .collect();
    let bvh = Bvh::build(&tris);
    let project = Project::new(
        MeshSource {
            path: "fixture".into(),
            sha256: String::new(),
            uv_set: 0,
            embed: true,
            fold_uvs: false,
            cut_uvs: false,
        },
        scene.objects.iter().map(|o| o.path.clone()),
        scene.materials.iter().map(|m| m.name.clone()),
        [RES, RES],
    );
    let set = &project.texture_sets[0];
    let mut ev = SetEvaluator::new(&surface, set, 0);
    let mut gpu = GpuCompositor::new(&device, &queue);
    gpu.sync(0, set, &mut ev, &surface, &bvh).expect("sync");
    let target = PaintTarget {
        below: None,
        images: cadmium_painting::ImageLibrary::empty(),
        material: 0,
        surface: &surface,
        bvh: &bvh,
        map: ev.map(),
        alphas: AlphaLibrary::builtins(),
    };
    let strokes_for = |k: usize| {
        let y = -0.6 + 0.2 * k as f32;
        vec![stroke(
            Tool::Paint,
            &[
                (Channel::Opacity, [1.0; 4]),
                (Channel::Roughness, [0.1 * k as f32; 4]),
            ],
            0.12,
            &line(
                Vec3::new(-0.8, y, 0.0),
                Vec3::new(0.8, y, 0.0),
                |_| Vec3::Z,
                30,
            ),
        )]
    };
    for k in 0..6 {
        gpu.replay(0, target, LayerId(10 + k as u64), &strokes_for(k), None);
    }
    // Clearing one raster frees its slices for reuse by the next.
    gpu.replay(0, target, LayerId(10), &[], None);
    gpu.replay(0, target, LayerId(99), &strokes_for(6), None);
    for (id, k) in (1..6)
        .map(|k| (LayerId(10 + k as u64), k))
        .chain([(LayerId(99), 6)])
    {
        let mut cpu = LayerRaster::new(RES, RES);
        rasterize_strokes(target, &strokes_for(k), &mut cpu);
        for (channel, want) in cpu.channels() {
            let got = gpu.read_raster(0, id, channel).expect("raster");
            let worst = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (*a - *b).abs().max_element())
                .fold(0.0f32, f32::max);
            assert!(
                worst < 2e-3,
                "raster {id:?} {channel:?}: max difference {worst}"
            );
        }
    }
    assert!(gpu.read_raster(0, LayerId(10), Channel::Opacity).is_none());
}

/// A UDIM Texture Set is one atlas texture: a stroke across a tile border paints both tiles'
/// cells, and the GPU brush matches the CPU rasterizer there.
#[test]
fn udim_atlas_strokes_cross_tile_borders() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let scene = fixtures::udim_plane(4);
    let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv");
    let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
        .map(|t| surface.triangle_positions(t))
        .collect();
    let bvh = Bvh::build(&tris);
    let project = Project::new(
        MeshSource {
            path: "fixture".into(),
            sha256: String::new(),
            uv_set: 0,
            embed: true,
            fold_uvs: false,
            cut_uvs: false,
        },
        scene.objects.iter().map(|o| o.path.clone()),
        scene.materials.iter().map(|m| m.name.clone()),
        [RES, RES],
    );
    let set = &project.texture_sets[0];
    let mut ev = SetEvaluator::new(&surface, set, 0);
    let (w, h) = (ev.map().width(), ev.map().height());
    assert_eq!(
        (w, h),
        (2 * RES, 2 * RES),
        "three tiles in a 2 \u{d7} 2 atlas"
    );
    // Across x = 1 (tile 1001 into 1002) and y = 1 (1001 into 1011).
    let strokes = vec![
        stroke(
            Tool::Paint,
            &[(Channel::BaseColor, [0.9, 0.2, 0.1, 1.0])],
            0.12,
            &line(
                Vec3::new(0.6, 0.5, 0.0),
                Vec3::new(1.4, 0.5, 0.0),
                |_| Vec3::Z,
                30,
            ),
        ),
        stroke(
            Tool::Paint,
            &[(Channel::Roughness, [0.7; 4])],
            0.1,
            &line(
                Vec3::new(0.5, 0.6, 0.0),
                Vec3::new(0.5, 1.4, 0.0),
                |_| Vec3::Z,
                30,
            ),
        ),
    ];
    let target = PaintTarget {
        below: None,
        surface: &surface,
        bvh: &bvh,
        map: ev.map(),
        alphas: AlphaLibrary::builtins(),
        images: ImageLibrary::empty(),
        material: 0,
    };
    let mut cpu = LayerRaster::new(w, h);
    rasterize_strokes(target, &strokes, &mut cpu);
    let mut gpu = GpuCompositor::new(&device, &queue);
    gpu.sync(0, set, &mut ev, &surface, &bvh).expect("sync");
    let target = PaintTarget {
        below: None,
        surface: &surface,
        bvh: &bvh,
        map: ev.map(),
        alphas: AlphaLibrary::builtins(),
        images: ImageLibrary::empty(),
        material: 0,
    };
    gpu.replay(0, target, LayerId(1), &strokes, None);
    let layout = surface.udim_layout(0).expect("udim");
    // Coverage per tile cell.
    let cells = |data: &[glam::Vec4]| {
        let mut painted = [0usize; 3];
        for (i, p) in data.iter().enumerate() {
            if p.w > 0.05 {
                let (x, y) = (i as u32 % w, i as u32 / w);
                let cell = (y / RES) * layout.columns + x / RES;
                painted[cell as usize] += 1;
            }
        }
        painted
    };
    for (channel, want) in cpu.channels() {
        let got = gpu.read_raster(0, LayerId(1), channel).expect("raster");
        let worst = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (*a - *b).abs().max_element())
            .fold(0.0f32, f32::max);
        assert!(worst < 2e-3, "{channel:?}: max difference {worst}");
        let painted = cells(&got);
        println!("{channel:?}: painted texels per tile (1001, 1002, 1011) {painted:?}");
        match channel {
            Channel::BaseColor => assert!(painted[0] > 0 && painted[1] > 0 && painted[2] == 0),
            Channel::Roughness => assert!(painted[0] > 0 && painted[2] > 0 && painted[1] == 0),
            _ => {}
        }
    }
}

fn with_brush(mut s: Stroke, brush: BrushParams, seed: u64) -> Stroke {
    s.brush = brush;
    s.seed = seed;
    s
}

/// Stamps, rotation, aspect, follow-path, seeded dynamics and symmetry: identical dabs from the
/// shared dab generator, the same stamp evaluation on both sides.
#[test]
fn brush_engine_features_match_cpu() {
    use cadmium_painting::{BrushAlpha, BuiltinAlpha, Symmetry};
    let base = BrushParams {
        radius: 0.12,
        hardness: 0.6,
        flow: 0.8,
        opacity: 0.95,
        ..Default::default()
    };
    let plane = |y: f32| {
        line(
            Vec3::new(-0.7, y, 0.0),
            Vec3::new(0.7, y, 0.0),
            |_| Vec3::Z,
            30,
        )
    };
    let paint = |values: &[(Channel, [f32; 4])], points: &[(Vec3, Vec3)]| {
        stroke(Tool::Paint, values, 0.1, points)
    };
    let rough = [(Channel::Roughness, [0.7; 4])];
    let mut strokes = Vec::new();
    for (k, &alpha) in BuiltinAlpha::ALL.iter().take(8).enumerate() {
        strokes.push(with_brush(
            paint(&rough, &plane(-0.8 + 0.2 * k as f32)),
            BrushParams {
                alpha: BrushAlpha::Builtin(alpha),
                angle_deg: 30.0 * k as f32,
                aspect: 1.0 - 0.08 * k as f32,
                follow_path: k % 2 == 0,
                ..base
            },
            k as u64,
        ));
    }
    strokes.push(with_brush(
        paint(&[(Channel::BaseColor, [0.2, 0.6, 0.9, 1.0])], &plane(0.15)),
        BrushParams {
            size_jitter: 0.7,
            angle_jitter: 1.0,
            flow_jitter: 0.5,
            scatter: 1.2,
            alpha: BrushAlpha::Builtin(BuiltinAlpha::Splatter),
            ..base
        },
        42,
    ));
    check(
        "stamps and dynamics",
        fixtures::split_seam_plane(4),
        strokes,
    );

    let on_sphere: Vec<(Vec3, Vec3)> = (0..=20)
        .map(|i| {
            let x = 0.2 + 0.02 * i as f32;
            let p = Vec3::new(x, 0.3, (1.0 - x * x - 0.09).sqrt());
            (p, p)
        })
        .collect();
    check(
        "symmetry",
        fixtures::uv_sphere(32, 16, 1.0),
        vec![with_brush(
            paint(&rough, &on_sphere),
            BrushParams {
                symmetry: Symmetry {
                    mirror: [true, false, false],
                    radial: 3,
                    ..Default::default()
                },
                alpha: BrushAlpha::Builtin(BuiltinAlpha::Star),
                ..base
            },
            5,
        )],
    );
}

/// Several shapes in one brush, grain, dabs that differ in what they deposit, tapered ends and
/// samples with an opacity of their own.
#[test]
fn richer_stamps_match_cpu() {
    use cadmium_painting::{BrushAlpha, BuiltinAlpha, Grain, Variation};
    let rich = BrushParams {
        radius: 0.12,
        hardness: 0.7,
        flow: 0.8,
        opacity: 0.9,
        spacing: 0.25,
        alpha: BrushAlpha::Builtin(BuiltinAlpha::Splatter),
        more_alphas: [
            Some(BrushAlpha::Round),
            Some(BrushAlpha::Builtin(BuiltinAlpha::Chalk)),
            None,
        ],
        angle_jitter: 1.0,
        grain: Grain {
            texture: BrushAlpha::Builtin(BuiltinAlpha::Grunge),
            scale: 2.5,
            depth: 0.9,
        },
        variation: Variation {
            hue: 0.2,
            saturation: 0.3,
            lightness: 0.4,
            roughness: 0.5,
            height: 0.5,
        },
        size_fade_out: 3.0,
        opacity_fade_out: 2.0,
        ..Default::default()
    };
    let values = [
        (Channel::BaseColor, [0.7, 0.2, 0.1, 1.0]),
        (Channel::Roughness, [0.5; 4]),
        (Channel::Metallic, [1.0; 4]),
        (Channel::Height, [0.2; 4]),
    ];
    let plane = |y: f32| {
        line(
            Vec3::new(-0.7, y, 0.0),
            Vec3::new(0.7, y, 0.0),
            |_| Vec3::Z,
            30,
        )
    };
    let mut path = with_brush(stroke(Tool::Paint, &values, 0.1, &plane(0.75)), rich, 8);
    for (i, s) in path.samples.iter_mut().enumerate() {
        s.opacity = Some(1.0 - i as f32 / 40.0);
        s.radius = Some(0.06 + 0.002 * i as f32);
    }
    check_with(
        "richer stamps",
        fixtures::split_seam_plane(4),
        vec![
            with_brush(stroke(Tool::Paint, &values, 0.1, &plane(0.3)), rich, 7),
            path,
        ],
        &ImageLibrary::default(),
        READS_BACK,
    );
    let on_sphere: Vec<(Vec3, Vec3)> = (0..=20)
        .map(|i| {
            let x = -0.5 + 0.05 * i as f32;
            let p = Vec3::new(x, 0.3, (1.0 - x * x - 0.09).sqrt());
            (p, p)
        })
        .collect();
    check_with(
        "richer stamps on a sphere",
        fixtures::uv_sphere(32, 16, 1.0),
        vec![with_brush(
            stroke(Tool::Paint, &values, 0.1, &on_sphere),
            rich,
            9,
        )],
        &ImageLibrary::default(),
        READS_BACK,
    );
}

/// Clone, smudge, blur, projection, stencils and polygon fill: the GPU's BVH ray casts, image
/// sampling and deterministic texel ownership agree with the CPU reference.
#[test]
fn painting_tools_match_cpu() {
    use cadmium_painting::{Placement, Projection, ResourceId, RgbaImage, Stencil, StrokeView};
    let eye = Vec3::new(0.0, 0.5, 4.0);
    let view = StrokeView::new(
        glam::camera::rh::proj::directx::perspective(0.6, 1.5, 0.1, 100.0)
            * glam::camera::rh::view::look_at_mat4(eye, Vec3::new(0.0, 0.5, 0.0), Vec3::Y),
        1.5,
    );
    let frame = view.frame();
    let screen = |p: Vec3| frame.to_view(p).expect("visible");
    let mut images = ImageLibrary::default();
    // A colourful image with a soft alpha edge, and a striped stencil.
    images.insert(
        ResourceId(1),
        RgbaImage {
            width: 16,
            height: 12,
            data: (0..16 * 12)
                .flat_map(|i| {
                    let (x, y) = (i % 16, i / 16);
                    [(x * 16) as u8, (y * 20) as u8, 200, (255 - x * 10) as u8]
                })
                .collect(),
        },
    );
    images.insert(
        ResourceId(2),
        RgbaImage {
            width: 8,
            height: 8,
            data: (0..64)
                .flat_map(|i| {
                    if (i % 8) / 2 % 2 == 0 {
                        [255; 4]
                    } else {
                        [40, 40, 40, 255]
                    }
                })
                .collect(),
        },
    );
    let at = |x: f32, y: f32| Vec3::new(x, y, 0.0);
    let pts = |from: Vec3, to: Vec3, n: usize| {
        (0..=n)
            .map(|i| {
                let p = from.lerp(to, i as f32 / n as f32);
                (p, -(p - eye).normalize())
            })
            .collect::<Vec<_>>()
    };
    let channels = [
        (Channel::BaseColor, [0.9, 0.2, 0.1, 1.0]),
        (Channel::Roughness, [0.3; 4]),
    ];
    let with_view = |mut s: Stroke| {
        s.view = Some(view);
        s.brush.hardness = 0.7;
        s
    };
    let mut strokes = vec![
        with_view(stroke(
            Tool::Paint,
            &channels,
            0.12,
            &pts(at(-0.8, 0.3), at(0.8, 0.3), 30),
        )),
        with_view(stroke(
            Tool::Paint,
            &channels,
            0.08,
            &pts(at(-0.5, 0.15), at(-0.5, 0.85), 20),
        )),
    ];
    let mut clone = with_view(stroke(
        Tool::Clone,
        &channels,
        0.15,
        &pts(at(-0.6, 0.7), at(0.6, 0.7), 24),
    ));
    clone.options.clone_offset = (screen(at(0.0, 0.3)) - screen(at(0.0, 0.7))).to_array();
    strokes.push(clone);
    let mut blur = with_view(stroke(
        Tool::Blur,
        &channels,
        0.12,
        &pts(at(-0.7, 0.32), at(0.7, 0.32), 20),
    ));
    blur.options.blur_radius = 0.8;
    strokes.push(blur);
    strokes.push(with_view(stroke(
        Tool::Smudge,
        &channels,
        0.1,
        &pts(at(0.3, 0.1), at(0.35, 0.9), 30),
    )));
    let mut projection = with_view(stroke(
        Tool::Paint,
        &channels,
        0.3,
        &pts(at(-0.3, 0.5), at(0.3, 0.55), 10),
    ));
    projection.options.projection = Some(Projection {
        space: Default::default(),
        images: [
            (Channel::BaseColor, ResourceId(1)),
            (Channel::Roughness, ResourceId(1)),
        ]
        .into(),
        placement: Placement {
            center: screen(at(0.0, 0.5)).to_array(),
            scale: 0.25,
            rotation_deg: 20.0,
            tile: false,
        },
    });
    strokes.push(projection);
    let mut stencilled = with_view(stroke(
        Tool::Paint,
        &channels,
        0.15,
        &pts(at(-0.7, 0.85), at(0.7, 0.8), 24),
    ));
    stencilled.options.stencil = Some(Stencil {
        image: ResourceId(2),
        placement: Placement {
            scale: 0.3,
            tile: true,
            ..Default::default()
        },
        invert: false,
    });
    strokes.push(stencilled);
    let mut fill = with_view(stroke(
        Tool::Paint,
        &[(Channel::Roughness, [0.9; 4])],
        0.1,
        &pts(at(0.7, 0.5), at(0.7, 0.5), 0),
    ));
    fill.options.fill = Some((0..40).step_by(3).collect());
    strokes.push(fill);
    let mut erase = with_view(stroke(
        Tool::Erase,
        &channels,
        0.1,
        &pts(at(-0.8, 0.6), at(0.8, 0.6), 20),
    ));
    erase.options.stencil = Some(Stencil {
        image: ResourceId(2),
        placement: Placement::default(),
        invert: true,
    });
    strokes.push(erase);
    // Everything but the smudge stroke matches to half-float precision.
    let no_smudge: Vec<Stroke> = strokes
        .iter()
        .filter(|s| s.tool != Tool::Smudge)
        .cloned()
        .collect();
    check_with(
        "painting tools",
        fixtures::split_seam_plane(4),
        no_smudge,
        &images,
        STRICT,
    );
    check_with(
        "painting tools with smudge",
        fixtures::split_seam_plane(4),
        strokes,
        &images,
        READS_BACK,
    );

    // Mirrored UVs: two surface points share each texel, so positional tools must pick the same
    // winner on both sides.
    let mut mirrored = with_view(stroke(
        Tool::Paint,
        &channels,
        0.4,
        &pts(at(-0.6, 0.5), at(0.6, 0.5), 12),
    ));
    mirrored.options.projection = Some(Projection {
        space: Default::default(),
        images: [(Channel::BaseColor, ResourceId(1))].into(),
        placement: Placement {
            scale: 0.6,
            tile: true,
            ..Default::default()
        },
    });
    let mut clone = with_view(stroke(
        Tool::Clone,
        &channels,
        0.3,
        &pts(at(-0.5, 0.4), at(0.5, 0.6), 12),
    ));
    clone.options.clone_offset = [0.05, 0.1];
    check_with(
        "mirrored projection and clone",
        fixtures::mirrored_plane(4),
        vec![mirrored, clone],
        &images,
        STRICT,
    );
}

/// Strokes painted in the 2D view: projection, stencil, clone, smudge and blur in UV space (the
/// GPU looks texels up in its coverage bits instead of casting rays).
#[test]
fn uv_space_tools_match_cpu() {
    use cadmium_painting::{
        Placement, Projection, ResourceId, RgbaImage, Stencil, StrokeView, uv_to_view,
    };
    // The split-seam plane's left island: x = -1 + (u - 0.05) / 0.4, y = 1 - (v - 0.3) / 0.4.
    let left =
        |uv: glam::Vec2| Vec3::new(-1.0 + (uv.x - 0.05) / 0.4, 1.0 - (uv.y - 0.3) / 0.4, 0.0);
    let channels = [
        (Channel::BaseColor, [0.9, 0.2, 0.1, 1.0]),
        (Channel::Roughness, [0.3; 4]),
    ];
    let uv_stroke = |tool: Tool, radius: f32, uvs: &[glam::Vec2]| {
        let mut s = stroke(
            tool,
            &channels,
            radius,
            &uvs.iter()
                .map(|&uv| (left(uv), Vec3::Z))
                .collect::<Vec<_>>(),
        );
        for (sample, uv) in s.samples.iter_mut().zip(uvs) {
            sample.uv = Some(uv.to_array());
        }
        s.view = Some(StrokeView::uv(0.8, 1.0));
        s.brush.hardness = 0.7;
        s
    };
    let line = |a: glam::Vec2, b: glam::Vec2, n: usize| {
        (0..=n)
            .map(|i| a.lerp(b, i as f32 / n as f32))
            .collect::<Vec<_>>()
    };
    let uv = glam::Vec2::new;
    let mut images = ImageLibrary::default();
    images.insert(
        ResourceId(1),
        RgbaImage {
            width: 16,
            height: 12,
            data: (0..16 * 12)
                .flat_map(|i| {
                    let (x, y) = (i % 16, i / 16);
                    [(x * 16) as u8, (y * 20) as u8, 200, (255 - x * 10) as u8]
                })
                .collect(),
        },
    );
    let mut strokes = vec![uv_stroke(
        Tool::Paint,
        0.08,
        &line(uv(0.08, 0.35), uv(0.42, 0.35), 20),
    )];
    let mut projection = uv_stroke(Tool::Paint, 0.2, &line(uv(0.15, 0.5), uv(0.35, 0.5), 8));
    projection.options.projection = Some(Projection {
        space: Default::default(),
        images: [(Channel::BaseColor, ResourceId(1))].into(),
        placement: Placement {
            center: uv_to_view(uv(0.25, 0.5), 1.0).to_array(),
            scale: 0.15,
            rotation_deg: 30.0,
            tile: false,
        },
    });
    strokes.push(projection);
    let mut stencilled = uv_stroke(Tool::Paint, 0.08, &line(uv(0.08, 0.65), uv(0.42, 0.65), 20));
    stencilled.options.stencil = Some(Stencil {
        image: ResourceId(1),
        placement: Placement {
            scale: 0.1,
            tile: true,
            ..Default::default()
        },
        invert: true,
    });
    strokes.push(stencilled);
    let mut clone = uv_stroke(Tool::Clone, 0.1, &line(uv(0.1, 0.6), uv(0.4, 0.6), 12));
    clone.options.clone_offset =
        (uv_to_view(uv(0.25, 0.35), 1.0) - uv_to_view(uv(0.25, 0.6), 1.0)).to_array();
    strokes.push(clone);
    let mut blur = uv_stroke(Tool::Blur, 0.1, &line(uv(0.1, 0.36), uv(0.4, 0.36), 12));
    blur.options.blur_radius = 0.8;
    strokes.push(blur);
    check_with(
        "uv-space tools",
        fixtures::split_seam_plane(4),
        strokes.clone(),
        &images,
        STRICT,
    );
    strokes.push(uv_stroke(
        Tool::Smudge,
        0.08,
        &line(uv(0.3, 0.32), uv(0.32, 0.65), 30),
    ));
    check_with(
        "uv-space tools with smudge",
        fixtures::split_seam_plane(4),
        strokes,
        &images,
        READS_BACK,
    );
}

/// Occlusion, stamp alignment, brush-space projection, per-sample radii and fade-ins.
#[test]
fn brush_options_match_cpu() {
    use cadmium_painting::{
        Alignment, Placement, Projection, ProjectionSpace, ResourceId, RgbaImage, StrokeView,
    };
    let camera = |eye: Vec3| {
        StrokeView::new(
            glam::camera::rh::proj::directx::perspective(0.8, 1.0, 0.05, 100.0)
                * glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y),
            1.0,
        )
    };
    let rough = [(Channel::Roughness, [0.7; 4])];
    // Occlusion on the sphere: a huge brush that may paint every facing direction.
    let mut occluded = stroke(
        Tool::Paint,
        &rough,
        1.4,
        &[(Vec3::new(0.0, 0.2, 0.98), Vec3::Z)],
    );
    occluded.brush.backface_angle_deg = 180.0;
    occluded.brush.occlusion = true;
    occluded.view = Some(camera(Vec3::new(0.0, 0.8, 4.0)));
    check(
        "occlusion",
        fixtures::uv_sphere(32, 16, 1.0),
        vec![occluded],
    );

    // Alignments and fade-ins on the split plane, seen at a slant.
    let mut strokes = Vec::new();
    for (k, alignment) in Alignment::ALL.into_iter().enumerate() {
        let y = 0.15 + 0.2 * k as f32;
        let mut s = stroke(
            Tool::Paint,
            &rough,
            0.08,
            &line(
                Vec3::new(-0.8, y, 0.0),
                Vec3::new(0.8, y + 0.1, 0.0),
                |_| Vec3::Z,
                30,
            ),
        );
        s.brush.alignment = alignment;
        s.brush.aspect = 0.4;
        s.brush.alpha = cadmium_painting::BrushAlpha::Builtin(cadmium_painting::BuiltinAlpha::Star);
        s.brush.size_fade_in = 3.0;
        s.brush.flow_fade_in = 2.0;
        for sample in &mut s.samples {
            sample.view_dir = Vec3::new(0.2, -0.7, -0.68).normalize();
            sample.tangent = Some(if sample.position.x < 0.0 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            });
        }
        strokes.push(s);
    }
    // Per-sample radii (screen-sized brushes) growing along a stroke.
    let mut sized = stroke(
        Tool::Paint,
        &[(Channel::BaseColor, [0.2, 0.5, 0.9, 1.0])],
        0.05,
        &line(
            Vec3::new(-0.8, 0.9, 0.0),
            Vec3::new(0.8, 0.9, 0.0),
            |_| Vec3::Z,
            20,
        ),
    );
    for (i, sample) in sized.samples.iter_mut().enumerate() {
        sample.radius = Some(0.03 + 0.004 * i as f32);
    }
    strokes.push(sized);
    // A textured brush: an image across every stamp.
    let mut images = ImageLibrary::default();
    images.insert(
        ResourceId(4),
        RgbaImage {
            width: 8,
            height: 8,
            data: (0..64)
                .flat_map(|i| [(i * 4) as u8, 255 - (i * 3) as u8, (i % 8 * 30) as u8, 255])
                .collect(),
        },
    );
    let mut textured = stroke(
        Tool::Paint,
        &[(Channel::BaseColor, [1.0; 4])],
        0.12,
        &line(
            Vec3::new(-0.6, 0.5, 0.0),
            Vec3::new(0.6, 0.55, 0.0),
            |_| Vec3::Z,
            20,
        ),
    );
    textured.brush.follow_path = true;
    textured.view = Some(camera(Vec3::new(0.0, 0.5, 4.0)));
    textured.options.projection = Some(Projection {
        images: [(Channel::BaseColor, ResourceId(4))].into(),
        placement: Placement {
            tile: true,
            ..Default::default()
        },
        space: ProjectionSpace::Brush,
    });
    strokes.push(textured);
    check_with(
        "alignment, sizes, textured brush",
        fixtures::split_seam_plane(4),
        strokes,
        &images,
        STRICT,
    );
}
