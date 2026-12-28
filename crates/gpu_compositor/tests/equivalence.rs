//! GPU compositor vs. the CPU reference: one stack using
//! every layer blend mode, every mask effect and mask blend, every generator, groups with masks,
//! painted layers, painted masks, baked mesh maps and height shading the normal map. The
//! viewport maps must agree to within 8-bit rounding.

use cadmium_baking::{BakeInput, HighPoly, Progress, Targets as RayTargets, bake};
use cadmium_compositor::SetEvaluator;
use cadmium_document::{
    BakeSettings, BlendMode, FillTextures, Layer, LayerContent, LayerId, Mask, MaskBase, MaskBlend,
    MaskEffect, MaskEffectKind, MeshSource, Project,
};
use cadmium_gpu_compositor::{GpuCompositor, MeshMap, Preview, Targets, map_texture, read_rgba8};
use cadmium_material::{Channel, color, normal};
use cadmium_mesh::{Bvh, SurfaceMesh, fixtures};
use cadmium_painting::{
    BrushParams, BuiltinAlpha, ChannelValues, DirtyRect, ImageLibrary, Repeat, ResourceId,
    RgbaImage, Stroke, StrokeSample, SurfaceTexture, TexturePlacement, TextureProjection,
    TextureSource, Tool,
};
use cadmium_procedural::{
    Breakup, CellMode, Cellular, Directional, Dirt, EdgeWear, Generator, Gradient, MeshMapInput,
    MeshMapMask, NoiseMask, NoiseStyle, Scratches,
};
use glam::Vec3;
use std::sync::Arc;

const RES: u32 = 128;

struct Fixture {
    surface: SurfaceMesh,
    bvh: Bvh,
    project: Project,
}

fn fixture() -> Fixture {
    let scene = fixtures::step_block(2);
    let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv");
    let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
        .map(|t| surface.triangle_positions(t))
        .collect();
    let bvh = Bvh::build(&tris);
    let project = Project::new(
        MeshSource {
            path: "fixture:step_block".into(),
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
    Fixture {
        surface,
        bvh,
        project,
    }
}

fn id(p: &mut Project) -> LayerId {
    LayerId(p.allocate_id())
}

fn values(pairs: &[(Channel, [f32; 4])]) -> ChannelValues {
    let mut v = ChannelValues::new();
    for (c, x) in pairs {
        v.insert(*c, *x);
    }
    v
}

/// A stroke across the top of the step block.
fn stroke(values: ChannelValues, radius: f32, offset: f32) -> Stroke {
    Stroke {
        view: None,
        options: Default::default(),
        tool: Tool::Paint,
        brush: BrushParams {
            radius,
            hardness: 0.3,
            ..Default::default()
        },
        values,
        seed: 0,
        samples: (0..=20)
            .map(|i| {
                let t = i as f32 / 20.0;
                StrokeSample {
                    tangent: None,
                    radius: None,
                    uv: None,
                    position: Vec3::new(-0.9 + 1.8 * t, 1.0, offset),
                    normal: Vec3::Y,
                    view_dir: -Vec3::Y,
                    pressure: 1.0,
                    time: t,
                    surface: None,
                    opacity: None,
                    segment_start: false,
                }
            })
            .collect(),
    }
}

fn masked(mut layer: Layer, mask: Mask) -> Layer {
    layer.mask = Some(mask);
    layer
}

fn effect(p: &mut Project, kind: MaskEffectKind, blend: MaskBlend, opacity: f32) -> MaskEffect {
    let mut e = MaskEffect::fill(id(p), 0.0);
    e.kind = kind;
    e.blend = blend;
    e.opacity = opacity;
    e
}

fn build_stack(p: &mut Project) -> Vec<Layer> {
    let mut layers = Vec::new();
    // Base material with every channel the viewport shows.
    let base = values(&[
        (Channel::BaseColor, [0.6, 0.3, 0.1, 1.0]),
        (Channel::Roughness, [0.4; 4]),
        (Channel::Metallic, [0.2; 4]),
        (Channel::AmbientOcclusion, [0.9; 4]),
        (Channel::Normal, [0.2, 0.1, 0.97, 0.0]),
    ]);
    layers.push(Layer::fill(id(p), "Base", base));

    // A painted layer (base colour and roughness).
    let mut paint = Layer::paint(id(p), "Paint");
    paint.content = LayerContent::Paint {
        strokes: vec![
            stroke(
                values(&[
                    (Channel::BaseColor, [0.1, 0.5, 0.9, 1.0]),
                    (Channel::Roughness, [0.9; 4]),
                    (Channel::Height, [0.8; 4]),
                ]),
                0.35,
                0.3,
            ),
            stroke(values(&[(Channel::Metallic, [1.0; 4])]), 0.25, -0.4),
        ],
    };
    layers.push(paint);

    // Every blend mode, each limited by a different generator mask.
    let generators = [
        Generator::EdgeWear(EdgeWear::default()),
        Generator::Dirt(Dirt::default()),
        Generator::Directional(Directional::default()),
        Generator::Gradient(Gradient::default()),
        Generator::Noise(NoiseMask::default()),
        Generator::Directional(Directional {
            direction: [1.0, 0.2, 0.0],
            breakup: Breakup {
                amount: 0.0,
                ..Default::default()
            },
            ..Default::default()
        }),
        Generator::Noise(NoiseMask {
            octaves: 2,
            scale: 0.3,
            seed: 99,
            ..Default::default()
        }),
        Generator::Gradient(Gradient {
            direction: [0.0, 0.0, 1.0],
            start: 0.2,
            end: 0.8,
            ..Default::default()
        }),
        Generator::EdgeWear(EdgeWear {
            level: 0.8,
            contrast: 0.1,
            ..Default::default()
        }),
    ];
    for (k, mode) in BlendMode::ALL.into_iter().enumerate() {
        let v = 0.15 + 0.08 * k as f32;
        let mut layer = Layer::fill(
            id(p),
            mode.label(),
            values(&[
                (Channel::BaseColor, [v, 1.0 - v, 0.5, 1.0]),
                (Channel::Roughness, [1.0 - v; 4]),
                (Channel::Metallic, [v; 4]),
                (Channel::Normal, [-0.3, 0.2, 0.9, 0.0]),
                (Channel::Height, [v - 0.4; 4]),
            ]),
        );
        layer.props.blend = mode;
        layer.props.opacity = 0.85;
        let e = MaskEffect::generator(id(p), generators[k]);
        layers.push(masked(
            layer,
            Mask {
                effects: vec![e],
                ..Mask::new(MaskBase::Black)
            },
        ));
    }

    // A group with a painted mask, levels, fills with every mask blend, invert and opacity.
    let mut paint_effect = MaskEffect::paint(id(p));
    paint_effect.kind = MaskEffectKind::Paint {
        strokes: vec![stroke(values(&[(Channel::Opacity, [0.8; 4])]), 0.5, 0.0)],
    };
    let mut effects = vec![paint_effect];
    for (k, blend) in MaskBlend::ALL.into_iter().enumerate() {
        effects.push(effect(
            p,
            MaskEffectKind::Fill {
                value: 0.2 + 0.1 * k as f32,
            },
            blend,
            0.7,
        ));
    }
    effects.push(effect(
        p,
        MaskEffectKind::Levels {
            low: 0.1,
            high: 0.8,
            gamma: 1.7,
        },
        MaskBlend::Normal,
        0.9,
    ));
    effects.push(effect(
        p,
        MaskEffectKind::Generator {
            generator: Generator::Noise(NoiseMask::default()),
        },
        MaskBlend::Multiply,
        0.6,
    ));
    let inner = Layer::fill(
        id(p),
        "Inner",
        values(&[
            (Channel::BaseColor, [0.9, 0.9, 0.2, 1.0]),
            (Channel::Roughness, [0.1; 4]),
        ]),
    );
    let mut inner_group = Layer::group(id(p), "Inner group", vec![inner]);
    inner_group.props.opacity = 0.7;
    let mut group = Layer::group(id(p), "Group", vec![inner_group]);
    group.props.opacity = 0.6;
    group.mask = Some(Mask {
        invert: true,
        effects,
        ..Mask::new(MaskBase::White)
    });
    layers.push(group);

    // A hidden layer and a disabled mask must have no effect.
    let mut hidden = Layer::fill(id(p), "Hidden", values(&[(Channel::Roughness, [0.0; 4])]));
    hidden.props.visible = false;
    layers.push(hidden);
    let disabled = Mask {
        enabled: false,
        ..Mask::new(MaskBase::Black)
    };
    layers.push(masked(
        Layer::fill(
            id(p),
            "Disabled mask",
            values(&[(Channel::Metallic, [0.5; 4])]),
        ),
        disabled,
    ));
    layers
}

/// Encodes CPU composites exactly as the viewport stores them.
fn cpu_maps(ev: &SetEvaluator, set: &cadmium_document::TextureSet) -> [Vec<u8>; 3] {
    let full = DirtyRect {
        x0: 0,
        y0: 0,
        x1: RES,
        y1: RES,
    };
    let c = ev.composite_rect_channels(
        set,
        &[
            Channel::BaseColor,
            Channel::AmbientOcclusion,
            Channel::Roughness,
            Channel::Metallic,
            Channel::Normal,
        ],
        full,
    );
    let q = color::quantize_u8;
    let base = c[0]
        .iter()
        .flat_map(|b| {
            [
                q(color::linear_to_srgb(b.x)),
                q(color::linear_to_srgb(b.y)),
                q(color::linear_to_srgb(b.z)),
                255,
            ]
        })
        .collect();
    let orm = (0..c[1].len())
        .flat_map(|i| [q(c[1][i].x), q(c[2][i].x), q(c[3][i].x), 255])
        .collect();
    let nrm = c[4]
        .iter()
        .flat_map(|n| {
            let e = normal::encode(n.truncate(), normal::NormalConvention::OpenGl);
            [q(e.x), q(e.y), q(e.z), 255]
        })
        .collect();
    [base, orm, nrm]
}

fn compare(name: &str, gpu: &[u8], cpu: &[u8]) {
    assert_eq!(gpu.len(), cpu.len());
    let diffs: Vec<u8> = gpu.iter().zip(cpu).map(|(a, b)| a.abs_diff(*b)).collect();
    let max = diffs.iter().copied().max().unwrap_or(0);
    let mean = diffs.iter().map(|&d| d as f64).sum::<f64>() / diffs.len() as f64;
    println!("{name}: max diff {max}, mean {mean:.4}");
    // f16 paint storage and f32 arithmetic differences may move a value across an 8-bit
    // rounding boundary, never further.
    assert!(max <= 1, "{name}: max difference {max}");
    assert!(mean < 0.02, "{name}: mean difference {mean}");
}

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let (_, device, queue) = cadmium_gpu::test_device()?;
    Some((device, queue))
}

#[test]
fn gpu_composite_matches_cpu_reference() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let mut f = fixture();
    let layers = build_stack(&mut f.project);
    f.project.texture_sets[0].layers = layers;
    f.project.texture_sets[0].bake = BakeSettings {
        ao_rays: 16,
        thickness_rays: 8,
        curvature_width: 0.06,
        ..Default::default()
    };
    let set = f.project.texture_sets[0].clone();
    let mut ev = SetEvaluator::new(&f.surface, &set, 0);
    ev.sync(&f.surface, &f.bvh, &set);
    let attrs = ev.attributes().clone();
    let baked = bake(
        &BakeInput::low(&f.surface, &f.bvh, ev.map(), &attrs, &set.bake),
        &Progress::default(),
    )
    .expect("bake");
    ev.set_baked(Some(Arc::new(baked)));

    let cpu = cpu_maps(&ev, &set);

    let mut gpu = GpuCompositor::new(&device, &queue);
    gpu.sync(0, &set, &mut ev, &f.surface, &f.bvh)
        .expect("sync");
    let targets = [
        map_texture(&device, "base", RES, RES),
        map_texture(&device, "orm", RES, RES),
        map_texture(&device, "normal", RES, RES),
    ];
    let full = DirtyRect {
        x0: 0,
        y0: 0,
        x1: RES,
        y1: RES,
    };
    gpu.composite(
        0,
        full,
        Targets {
            base: &targets[0],
            orm: &targets[1],
            normal: &targets[2],
            extras: None,
            weights: None,
        },
    );
    for (k, name) in ["base colour", "orm", "normal"].into_iter().enumerate() {
        let out = read_rgba8(&device, &queue, &targets[k]).expect("readback");
        compare(name, &out, &cpu[k]);
    }
}

#[test]
fn dirty_rect_updates_and_previews_match_cpu() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let mut f = fixture();
    let layers = build_stack(&mut f.project);
    f.project.texture_sets[0].layers = layers;
    let set = f.project.texture_sets[0].clone();
    let mut ev = SetEvaluator::new(&f.surface, &set, 0);
    ev.sync(&f.surface, &f.bvh, &set);
    let mut gpu = GpuCompositor::new(&device, &queue);
    gpu.sync(0, &set, &mut ev, &f.surface, &f.bvh)
        .expect("sync");
    let targets = [
        map_texture(&device, "base", RES, RES),
        map_texture(&device, "orm", RES, RES),
        map_texture(&device, "normal", RES, RES),
    ];
    let t = || Targets {
        base: &targets[0],
        orm: &targets[1],
        normal: &targets[2],
        extras: None,
        weights: None,
    };
    let full = DirtyRect {
        x0: 0,
        y0: 0,
        x1: RES,
        y1: RES,
    };
    gpu.composite(0, full, t());

    // Edit a raster in place (as live painting does), mark it dirty, and recomposite only that
    // region: the result must equal a full CPU composite of the new state.
    let paint_id = set.layers[1].id;
    let rect = DirtyRect {
        x0: 10,
        y0: 20,
        x1: 60,
        y1: 50,
    };
    {
        let raster = ev.raster_mut(paint_id);
        let px = raster.channel_mut(Channel::Roughness);
        for y in rect.y0..rect.y1 {
            for x in rect.x0..rect.x1 {
                px[(y * RES + x) as usize] = glam::Vec4::new(0.05, 0.05, 0.05, 0.5);
            }
        }
        // A height step at the rectangle's edge changes normals one texel outside it too.
        let h = raster.channel_mut(Channel::Height);
        for y in rect.y0..rect.y1 {
            for x in rect.x0..rect.x1 {
                h[(y * RES + x) as usize] = glam::Vec4::new(0.9, 0.9, 0.9, 1.0);
            }
        }
    }
    ev.mark_raster_dirty(paint_id, rect);
    gpu.sync(0, &set, &mut ev, &f.surface, &f.bvh)
        .expect("sync");
    gpu.composite(0, rect, t());
    let cpu = cpu_maps(&ev, &set);
    let out = read_rgba8(&device, &queue, &targets[1]).expect("readback");
    compare("orm after dirty update", &out, &cpu[1]);
    let out = read_rgba8(&device, &queue, &targets[2]).expect("readback");
    compare("normal after dirty update", &out, &cpu[2]);

    // Previews: a layer mask and a single generator effect, against the CPU values.
    let group = set.layers.iter().find(|l| l.is_group()).expect("group");
    let (preview, _) = gpu
        .preview(0, &set, Preview::LayerMask(group.id))
        .expect("mask preview");
    let got = read_rgba8(&device, &queue, preview).expect("readback");
    let want = ev.mask_values(&set, group).expect("mask");
    let valid = ev.attributes().valid.clone();
    let mut worst = 0u8;
    for i in 0..want.len() {
        if valid[i] {
            worst = worst.max(got[i * 4].abs_diff(color::quantize_u8(want[i])));
        }
    }
    assert!(worst <= 1, "mask preview differs by {worst}");

    let noise_layer = &set.layers[6];
    let effect_id = noise_layer.mask.as_ref().expect("mask").effects[0].id;
    let (preview, _) = gpu
        .preview(0, &set, Preview::Effect(effect_id))
        .expect("effect preview");
    let got = read_rgba8(&device, &queue, preview).expect("readback");
    let want = ev.effect_values(&set, effect_id).expect("effect");
    let worst = (0..want.len())
        .filter(|&i| valid[i])
        .map(|i| got[i * 4].abs_diff(color::quantize_u8(want[i])))
        .max()
        .unwrap_or(0);
    assert!(worst <= 1, "effect preview differs by {worst}");

    assert!(
        gpu.preview(0, &set, Preview::MeshMap(MeshMap::AmbientOcclusion))
            .is_some()
    );
}

#[test]
fn float_export_and_samples_match_cpu() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let mut f = fixture();
    let layers = build_stack(&mut f.project);
    f.project.texture_sets[0].layers = layers;
    let set = f.project.texture_sets[0].clone();
    let mut ev = SetEvaluator::new(&f.surface, &set, 0);
    ev.sync(&f.surface, &f.bvh, &set);
    let mut gpu = GpuCompositor::new(&device, &queue);
    gpu.sync(0, &set, &mut ev, &f.surface, &f.bvh)
        .expect("sync");
    for channel in Channel::ALL {
        let want = ev.composite(&set, channel);
        let got = gpu.export_channel(0, channel).expect("export");
        assert_eq!(got.len(), want.len());
        let diffs: Vec<f32> = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (*a - *b).abs().max_element())
            .collect();
        let max = diffs.iter().copied().fold(0.0, f32::max);
        let mean = diffs.iter().sum::<f32>() / diffs.len() as f32;
        println!("{channel:?}: max {max:.5}, mean {mean:.6}");
        assert!(max < 5e-3, "{channel:?}: max difference {max}");
        assert!(mean < 1e-4, "{channel:?}: mean difference {mean}");
        // The eyedropper sample is the same value.
        for (x, y) in [(5, 7), (64, 64), (100, 33)] {
            let s = gpu.sample(0, x, y).expect("sample");
            let i = (y * RES + x) as usize;
            let c = Channel::ALL
                .iter()
                .position(|&c| c == channel)
                .expect("channel");
            assert!(
                (s[c] - got[i]).abs().max_element() < 1e-6,
                "{channel:?} at ({x}, {y})"
            );
        }
    }
}

/// A bumpy copy of the fixture mesh: every vertex pushed along its normal by a ripple.
fn bumpy_high_poly() -> cadmium_mesh::Scene {
    let mut scene = fixtures::step_block(16);
    for o in &mut scene.objects {
        for (p, n) in o.positions.iter_mut().zip(&o.normals) {
            *p += *n * (0.004 + 0.01 * (p.x * 19.0).sin() * (p.y * 17.0 + p.z * 13.0).sin());
        }
        o.generate_smooth_normals();
    }
    scene
}

#[test]
fn baked_high_poly_normals_shade_the_stack_like_the_cpu() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let mut f = fixture();
    let layers = build_stack(&mut f.project);
    f.project.texture_sets[0].layers = layers;
    let settings = BakeSettings {
        high_poly: vec!["bumpy".into()],
        ao_rays: 8,
        thickness_rays: 4,
        frontal_distance: 0.02,
        rear_distance: 0.02,
        ..Default::default()
    };
    f.project.texture_sets[0].bake = settings.clone();
    let set = f.project.texture_sets[0].clone();
    let mut ev = SetEvaluator::new(&f.surface, &set, 0);
    ev.sync(&f.surface, &f.bvh, &set);
    let high = HighPoly::from_scenes(&[bumpy_high_poly()]);
    let targets = RayTargets::new(
        &high,
        &f.surface,
        settings.match_mode,
        &settings.low_suffix,
        &settings.high_suffix,
    );
    let attrs = ev.attributes().clone();
    let baked = bake(
        &BakeInput {
            high: Some((&high, &targets)),
            ..BakeInput::low(&f.surface, &f.bvh, ev.map(), &attrs, &settings)
        },
        &Progress::default(),
    )
    .expect("bake");
    assert!(baked.has_normal_detail());
    ev.set_baked(Some(Arc::new(baked)));
    assert!(ev.baked_normal().is_some());

    // The finished normal channel now carries the high poly's ripples.
    let normals = ev.composite(&set, Channel::Normal);
    let tilted = normals
        .iter()
        .filter(|n| n.truncate().angle_between(Vec3::Z) > 0.1)
        .count();
    assert!(tilted > normals.len() / 10, "{tilted} tilted texels");

    let mut gpu = GpuCompositor::new(&device, &queue);
    gpu.sync(0, &set, &mut ev, &f.surface, &f.bvh)
        .expect("sync");
    // Export and samples.
    let got = gpu.export_channel(0, Channel::Normal).expect("export");
    let max = normals
        .iter()
        .zip(&got)
        .map(|(a, b)| (*a - *b).abs().max_element())
        .fold(0.0, f32::max);
    assert!(max < 5e-3, "export: max difference {max}");
    let s = gpu.sample(0, 64, 64).expect("sample");
    let n = Channel::ALL
        .iter()
        .position(|&c| c == Channel::Normal)
        .expect("normal");
    assert!((s[n] - got[(64 * RES + 64) as usize]).abs().max_element() < 1e-6);
    // Viewport maps (generators read the baked world normals and positions too).
    let cpu = cpu_maps(&ev, &set);
    let maps = [
        map_texture(&device, "base", RES, RES),
        map_texture(&device, "orm", RES, RES),
        map_texture(&device, "normal", RES, RES),
    ];
    gpu.composite(
        0,
        DirtyRect {
            x0: 0,
            y0: 0,
            x1: RES,
            y1: RES,
        },
        Targets {
            base: &maps[0],
            orm: &maps[1],
            normal: &maps[2],
            extras: None,
            weights: None,
        },
    );
    for (k, name) in ["base colour", "orm", "normal"].into_iter().enumerate() {
        let out = read_rgba8(&device, &queue, &maps[k]).expect("readback");
        compare(name, &out, &cpu[k]);
    }
}

/// Color selection masks read the baked ID map the same way on the GPU and the CPU.
#[test]
fn color_selection_masks_match_cpu() {
    use cadmium_procedural::ColorSelection;
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let mut f = fixture();
    let mut layers = build_stack(&mut f.project);
    // Vertex colours in bands give the ID map several parts.
    let mut high = bumpy_high_poly();
    for o in &mut high.objects {
        o.colors = o
            .positions
            .iter()
            .map(|p| {
                let band = ((p.x + p.y) * 3.0).floor().rem_euclid(3.0);
                match band as u32 {
                    0 => glam::Vec4::new(1.0, 0.0, 0.0, 1.0),
                    1 => glam::Vec4::new(0.0, 1.0, 0.0, 1.0),
                    _ => glam::Vec4::new(0.0, 0.0, 1.0, 1.0),
                }
            })
            .collect();
    }
    let mut selection = ColorSelection {
        count: 2,
        tolerance: 0.1,
        softness: 0.3,
        ..Default::default()
    };
    selection.colors[0] = [1.0, 0.0, 0.0];
    selection.colors[1] = [0.0, 0.0, 1.0];
    let red = values(&[(Channel::BaseColor, [0.9, 0.05, 0.05, 1.0])]);
    let fill = Layer::fill(id(&mut f.project), "Selected", red);
    let generator = effect(
        &mut f.project,
        MaskEffectKind::Generator {
            generator: Generator::ColorSelection(selection),
        },
        MaskBlend::Normal,
        1.0,
    );
    let selected_effect = generator.id;
    let mask = Mask {
        effects: vec![generator],
        ..Mask::new(MaskBase::Black)
    };
    layers.push(masked(fill, mask));
    f.project.texture_sets[0].layers = layers;
    let settings = BakeSettings {
        high_poly: vec!["banded".into()],
        id_source: cadmium_document::IdSource::VertexColor,
        ao_rays: 8,
        thickness_rays: 4,
        frontal_distance: 0.02,
        rear_distance: 0.02,
        ..Default::default()
    };
    let set = f.project.texture_sets[0].clone();
    let mut ev = SetEvaluator::new(&f.surface, &set, 0);
    ev.sync(&f.surface, &f.bvh, &set);
    let high = HighPoly::from_scenes(&[high]);
    let targets = RayTargets::new(
        &high,
        &f.surface,
        settings.match_mode,
        &settings.low_suffix,
        &settings.high_suffix,
    );
    let attrs = ev.attributes().clone();
    let baked = bake(
        &BakeInput {
            high: Some((&high, &targets)),
            ..BakeInput::low(&f.surface, &f.bvh, ev.map(), &attrs, &settings)
        },
        &Progress::default(),
    )
    .expect("bake");
    ev.set_baked(Some(Arc::new(baked)));

    // The selection covers part of the surface, not all or none.
    let values = ev
        .effect_values(&set, selected_effect)
        .expect("effect values");
    let on = values.iter().filter(|&&v| v > 0.5).count();
    let valid = attrs.valid.iter().filter(|&&v| v).count();
    assert!(on > valid / 5 && on < valid * 9 / 10, "{on} of {valid}");

    let mut gpu = GpuCompositor::new(&device, &queue);
    gpu.sync(0, &set, &mut ev, &f.surface, &f.bvh)
        .expect("sync");
    let cpu = cpu_maps(&ev, &set);
    let maps = [
        map_texture(&device, "base", RES, RES),
        map_texture(&device, "orm", RES, RES),
        map_texture(&device, "normal", RES, RES),
    ];
    gpu.composite(
        0,
        DirtyRect {
            x0: 0,
            y0: 0,
            x1: RES,
            y1: RES,
        },
        Targets {
            base: &maps[0],
            orm: &maps[1],
            normal: &maps[2],
            extras: None,
            weights: None,
        },
    );
    for (k, name) in ["base colour", "orm", "normal"].into_iter().enumerate() {
        let out = read_rgba8(&device, &queue, &maps[k]).expect("readback");
        compare(name, &out, &cpu[k]);
    }
}

/// The cellular, scratches and mesh-map generators, the noise styles, and the curve, blur, warp
/// and anchor mask effects (each kind on its own layer, then chained in one mask).
#[test]
fn new_generators_and_filters_match_cpu() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let mut f = fixture();
    let p = &mut f.project;
    let mut layers = vec![Layer::fill(
        id(p),
        "Base",
        values(&[
            (Channel::BaseColor, [0.5, 0.4, 0.3, 1.0]),
            (Channel::Roughness, [0.5; 4]),
            (Channel::Metallic, [0.1; 4]),
        ]),
    )];
    // The painted layer the anchors read.
    let painted = id(p);
    let mut paint = Layer::paint(painted, "Painted");
    paint.content = LayerContent::Paint {
        strokes: vec![stroke(
            values(&[
                (Channel::Roughness, [0.9; 4]),
                (Channel::Height, [0.3; 4]),
                (Channel::BaseColor, [0.2, 0.7, 0.4, 1.0]),
            ]),
            0.4,
            0.1,
        )],
    };
    layers.push(paint);
    let generators = [
        Generator::Cellular(Cellular::default()),
        Generator::Cellular(Cellular {
            mode: CellMode::Edges,
            scale: 0.15,
            ..Default::default()
        }),
        Generator::Cellular(Cellular {
            mode: CellMode::Spots,
            jitter: 0.3,
            ..Default::default()
        }),
        Generator::Scratches(Scratches {
            density: 0.8,
            scale: 0.1,
            ..Default::default()
        }),
        Generator::MeshMap(MeshMapMask::default()),
        Generator::MeshMap(MeshMapMask {
            map: MeshMapInput::AmbientOcclusion,
            invert: true,
            ..Default::default()
        }),
        Generator::Noise(NoiseMask {
            style: NoiseStyle::Turbulent,
            ..Default::default()
        }),
        Generator::Noise(NoiseMask {
            style: NoiseStyle::Ridged,
            octaves: 3,
            ..Default::default()
        }),
    ];
    for (k, g) in generators.into_iter().enumerate() {
        let v = 0.1 + 0.1 * k as f32;
        let layer = Layer::fill(
            id(p),
            g.label(),
            values(&[
                (Channel::BaseColor, [v, 0.9 - v, 0.6, 1.0]),
                (Channel::Roughness, [1.0 - v; 4]),
                (Channel::Metallic, [v; 4]),
            ]),
        );
        let e = MaskEffect::generator(id(p), g);
        layers.push(masked(
            layer,
            Mask {
                effects: vec![e],
                ..Mask::new(MaskBase::Black)
            },
        ));
    }
    // Filters and anchors chained in one mask.
    let effects = vec![
        MaskEffect::generator(
            id(p),
            Generator::Noise(NoiseMask {
                scale: 0.2,
                contrast: 0.9,
                ..Default::default()
            }),
        ),
        effect(
            p,
            MaskEffectKind::Blur { radius: 0.03 },
            MaskBlend::Normal,
            0.9,
        ),
        effect(
            p,
            MaskEffectKind::Curve {
                points: [0.1, 0.6, 0.3, 0.9, 0.7],
            },
            MaskBlend::Normal,
            0.8,
        ),
        effect(
            p,
            MaskEffectKind::Warp {
                intensity: 0.02,
                scale: 0.3,
                seed: 3,
            },
            MaskBlend::Normal,
            1.0,
        ),
        effect(
            p,
            MaskEffectKind::Anchor {
                layer: painted,
                channel: Channel::Height,
                stack: false,
            },
            MaskBlend::Max,
            0.7,
        ),
        effect(
            p,
            MaskEffectKind::Anchor {
                layer: painted,
                channel: Channel::BaseColor,
                stack: false,
            },
            MaskBlend::Multiply,
            0.5,
        ),
    ];
    layers.push(masked(
        Layer::fill(
            id(p),
            "Filtered",
            values(&[
                (Channel::BaseColor, [0.95, 0.1, 0.1, 1.0]),
                (Channel::Roughness, [0.05; 4]),
            ]),
        ),
        Mask {
            effects,
            ..Mask::new(MaskBase::Black)
        },
    ));
    f.project.texture_sets[0].layers = layers;
    f.project.texture_sets[0].bake = BakeSettings {
        ao_rays: 16,
        thickness_rays: 8,
        curvature_width: 0.06,
        ..Default::default()
    };
    let set = f.project.texture_sets[0].clone();
    let mut ev = SetEvaluator::new(&f.surface, &set, 0);
    ev.sync(&f.surface, &f.bvh, &set);
    let attrs = ev.attributes().clone();
    let baked = bake(
        &BakeInput::low(&f.surface, &f.bvh, ev.map(), &attrs, &set.bake),
        &Progress::default(),
    )
    .expect("bake");
    ev.set_baked(Some(Arc::new(baked)));
    let cpu = cpu_maps(&ev, &set);

    let mut gpu = GpuCompositor::new(&device, &queue);
    gpu.sync(0, &set, &mut ev, &f.surface, &f.bvh)
        .expect("sync");
    let targets = [
        map_texture(&device, "base", RES, RES),
        map_texture(&device, "orm", RES, RES),
        map_texture(&device, "normal", RES, RES),
    ];
    gpu.composite(
        0,
        DirtyRect {
            x0: 0,
            y0: 0,
            x1: RES,
            y1: RES,
        },
        Targets {
            base: &targets[0],
            orm: &targets[1],
            normal: &targets[2],
            extras: None,
            weights: None,
        },
    );
    for (k, name) in ["base colour", "orm"].into_iter().enumerate() {
        let out = read_rgba8(&device, &queue, &targets[k]).expect("readback");
        compare(name, &out, &cpu[k]);
    }
    // The filtered layer shows somewhere (the chain is not a no-op).
    let orm = &cpu[1];
    assert!(
        orm.chunks(4).any(|t| t[1] < 40),
        "the filtered layer's roughness appears"
    );
}

/// Pictures laid on the model in every way, of images and built-in textures, in fills and masks.
#[test]
fn pictures_match_cpu() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let mut f = fixture();
    let p = &mut f.project;
    let image = TextureSource::Image(ResourceId(5));
    let bricks = TextureSource::Builtin(BuiltinAlpha::Bricks);
    let mut layers = vec![Layer::fill(
        id(p),
        "Base",
        values(&[(Channel::BaseColor, [0.5, 0.4, 0.3, 1.0])]),
    )];
    for (k, &projection) in TextureProjection::ALL.iter().enumerate() {
        let mut placement = TexturePlacement {
            projection,
            size: if projection.counts_repeats() {
                0.5
            } else {
                0.3
            },
            rotation_deg: 20.0 * k as f32,
            repeat: Repeat::ALL[k % Repeat::ALL.len()],
            center: [0.05, 0.1, 0.0],
            ..TexturePlacement::triplanar(0.3)
        };
        placement.turn_deg = [10.0 * k as f32, 25.0, 0.0];
        let mut layer = Layer::fill(id(p), "Picture", ChannelValues::new());
        layer.props.opacity = 0.7;
        layer.content = LayerContent::Fill {
            values: ChannelValues::new(),
            textures: Some(Box::new(FillTextures {
                channels: [
                    (Channel::BaseColor, SurfaceTexture::new(image)),
                    (Channel::Roughness, SurfaceTexture::new(bricks)),
                    (Channel::Normal, SurfaceTexture::new(image)),
                ]
                .into(),
                placement,
                ..Default::default()
            })),
        };
        let place = TexturePlacement::triplanar(0.4);
        let effect = MaskEffect::texture(id(p), SurfaceTexture::new(bricks), place);
        let mut mask = Mask::new(MaskBase::Black);
        mask.effects.push(effect);
        layers.push(if k % 2 == 0 {
            masked(layer, mask)
        } else {
            layer
        });
    }
    f.project.texture_sets[0].layers = layers;
    let set = f.project.texture_sets[0].clone();
    // A small picture without a pattern of its own: every texel another colour.
    let texel = |i: u32| {
        [
            (i * 37 % 256) as u8,
            (i * 91 % 256) as u8,
            128 + (i % 128) as u8,
            255,
        ]
    };
    let mut images = ImageLibrary::default();
    let picture = RgbaImage {
        width: 16,
        height: 16,
        data: (0..256).flat_map(texel).collect(),
    };
    images.insert(ResourceId(5), picture);
    let mut ev = SetEvaluator::new(&f.surface, &set, 0);
    ev.set_images(Arc::new(images));
    ev.sync(&f.surface, &f.bvh, &set);
    let cpu = cpu_maps(&ev, &set);
    let mut gpu = GpuCompositor::new(&device, &queue);
    gpu.sync(0, &set, &mut ev, &f.surface, &f.bvh)
        .expect("sync");
    let maps = ["base colour", "orm", "normal"];
    let targets = maps.map(|m| map_texture(&device, m, RES, RES));
    let full = DirtyRect {
        x0: 0,
        y0: 0,
        x1: RES,
        y1: RES,
    };
    let [base, orm, normal] = &targets;
    gpu.composite(
        0,
        full,
        Targets {
            base,
            orm,
            normal,
            extras: None,
            weights: None,
        },
    );
    for (k, name) in maps.into_iter().enumerate() {
        let out = read_rgba8(&device, &queue, &targets[k]).expect("readback");
        let far = out.iter().zip(&cpu[k]).map(|(a, b)| a.abs_diff(*b)).max();
        // (Texels where a picture ends or two planes meet round differently.)
        assert!(far <= Some(2), "{name}: {far:?}");
    }
}
