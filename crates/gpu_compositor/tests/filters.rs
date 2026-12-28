//! Filter layers and anchors to the stack's result: the GPU's staged programs against the CPU
//! reference, over the whole texture, a dirty region, in small chunks, for exports, samples and
//! mask previews.

use cadmium_compositor::SetEvaluator;
use cadmium_document::{
    BlendMode, FilterKind, Layer, LayerFilter, LayerId, Mask, MaskBase, MaskBlend, MaskEffect,
    MaskEffectKind, MeshSource, Project, TextureSet,
};
use cadmium_gpu_compositor::{GpuCompositor, Preview, Targets, Thumbnail, map_texture, read_rgba8};
use cadmium_material::{Channel, color, normal};
use cadmium_mesh::{Bvh, SurfaceMesh, fixtures};
use cadmium_painting::{BrushParams, ChannelValues, DirtyRect, Stroke, StrokeSample, Tool};
use cadmium_procedural::{Generator, NoiseMask};
use glam::Vec3;

const RES: u32 = 128;

struct Fixture {
    surface: SurfaceMesh,
    bvh: Bvh,
    project: Project,
}

fn fixture() -> Fixture {
    fixture_at(RES)
}

fn fixture_at(res: u32) -> Fixture {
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
        [res, res],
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
    pairs.iter().copied().collect()
}

/// A stroke across the top of the step block.
fn stroke(values: ChannelValues, radius: f32, offset: f32) -> Stroke {
    Stroke {
        view: None,
        options: Default::default(),
        tool: Tool::Paint,
        brush: BrushParams {
            radius,
            hardness: 0.6,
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

fn filter(p: &mut Project, name: &str, kind: FilterKind, channels: &[Channel]) -> Layer {
    Layer::filter(id(p), name, LayerFilter::new(kind, channels.to_vec()))
}

fn noise_mask(p: &mut Project) -> Mask {
    Mask {
        effects: vec![MaskEffect::generator(
            id(p),
            Generator::Noise(NoiseMask {
                scale: 0.3,
                contrast: 0.7,
                ..Default::default()
            }),
        )],
        ..Mask::new(MaskBase::Black)
    }
}

/// A stack using every filter kind (inside and outside a faded group, masked, blended) and
/// anchors to the stack (after a blur, inside a group, at a hidden layer, blurred in their mask).
/// Returns the stack and the layer whose mask reads the stack.
fn build_stack(p: &mut Project) -> (Vec<Layer>, LayerId) {
    let mut layers = vec![Layer::fill(
        id(p),
        "Base",
        values(&[
            (Channel::BaseColor, [0.5, 0.25, 0.1, 1.0]),
            (Channel::Roughness, [0.6; 4]),
            (Channel::Metallic, [0.1; 4]),
        ]),
    )];
    let mut paint = Layer::paint(id(p), "Paint");
    paint.content = cadmium_document::LayerContent::Paint {
        strokes: vec![
            stroke(
                values(&[
                    (Channel::BaseColor, [0.05, 0.4, 0.9, 1.0]),
                    (Channel::Height, [0.6; 4]),
                    (Channel::Roughness, [0.1; 4]),
                ]),
                0.18,
                0.2,
            ),
            stroke(
                values(&[(Channel::Height, [-0.4; 4]), (Channel::Metallic, [0.9; 4])]),
                0.1,
                -0.35,
            ),
        ],
    };
    let paint_id = paint.id;
    layers.push(paint);

    // A group, faded, holding a masked blur of every channel (normals too).
    let mut hidden = Layer::fill(id(p), "Hidden", values(&[(Channel::Roughness, [0.0; 4])]));
    hidden.props.visible = false;
    let hidden_id = hidden.id;
    let mut blur = filter(p, "Blur", FilterKind::Blur { radius: 0.03 }, &Channel::ALL);
    blur.mask = Some(noise_mask(p));
    let inner = Layer::fill(
        id(p),
        "Inner",
        values(&[(Channel::BaseColor, [0.9, 0.9, 0.2, 1.0])]),
    );
    let inner_id = inner.id;
    let mut group = Layer::group(id(p), "Group", vec![inner, hidden, blur]);
    group.props.opacity = 0.8;
    let group_id = group.id;
    layers.push(group);

    let mut sharpen = filter(
        p,
        "Sharpen",
        FilterKind::Sharpen {
            radius: 0.02,
            amount: 1.5,
        },
        &[Channel::Roughness, Channel::Height, Channel::BaseColor],
    );
    sharpen.props.opacity = 0.9;
    let sharpen_id = sharpen.id;
    layers.push(sharpen);
    layers.push(filter(
        p,
        "Levels",
        FilterKind::Levels {
            low: 0.1,
            high: 0.8,
            gamma: 1.3,
        },
        &[Channel::Height, Channel::Metallic],
    ));
    let mut correct = filter(
        p,
        "Correct",
        FilterKind::ColorCorrection {
            hue: 0.15,
            saturation: 1.4,
            brightness: 0.05,
            contrast: 1.2,
        },
        &[Channel::BaseColor, Channel::Roughness],
    );
    correct.props.blend = BlendMode::Overlay;
    correct.props.opacity = 0.7;
    layers.push(correct);
    // The other kinds: detail, relief, rounded edges, recolouring and slopes from height.
    let mut high = filter(
        p,
        "High pass",
        FilterKind::HighPass { radius: 0.02 },
        &[Channel::Roughness],
    );
    high.props.opacity = 0.5;
    layers.push(high);
    layers.push(filter(
        p,
        "Bevel",
        FilterKind::Bevel {
            width: 0.03,
            threshold: 0.1,
        },
        &[Channel::Height],
    ));
    let mut emboss = filter(
        p,
        "Emboss",
        FilterKind::Emboss {
            radius: 0.01,
            angle: 0.1,
            strength: 1.5,
        },
        &[Channel::Metallic, Channel::BaseColor],
    );
    emboss.mask = Some(noise_mask(p));
    emboss.props.blend = BlendMode::Multiply;
    layers.push(emboss);
    let mut gradient = filter(
        p,
        "Gradient",
        FilterKind::defaults()[7],
        &[Channel::BaseColor],
    );
    gradient.props.opacity = 0.6;
    layers.push(gradient);
    layers.push(filter(
        p,
        "Slopes",
        FilterKind::HeightToNormal { strength: 2.0 },
        &[Channel::Normal],
    ));

    // A fill placed by the stack's result: height above the group (blurred in the mask), the
    // sharpened roughness, the stack at a hidden layer and the paint itself.
    let mut anchor = |layer, channel, blend, opacity| {
        let mut e = MaskEffect::stack_anchor(id(p), layer, channel);
        e.blend = blend;
        e.opacity = opacity;
        e
    };
    let effects = vec![
        anchor(group_id, Channel::Height, MaskBlend::Normal, 1.0),
        anchor(sharpen_id, Channel::Roughness, MaskBlend::Multiply, 0.6),
        anchor(hidden_id, Channel::BaseColor, MaskBlend::Max, 0.4),
        anchor(inner_id, Channel::Metallic, MaskBlend::Add, 0.3),
        MaskEffect::anchor(id(p), paint_id, Channel::Height),
        {
            let mut e = MaskEffect::blur(id(p));
            e.kind = MaskEffectKind::Blur { radius: 0.02 };
            e
        },
    ];
    let mut edge = Layer::fill(
        id(p),
        "Edge",
        values(&[
            (Channel::BaseColor, [1.0, 0.95, 0.9, 1.0]),
            (Channel::Roughness, [0.05; 4]),
            (Channel::Metallic, [1.0; 4]),
        ]),
    );
    edge.mask = Some(Mask {
        effects,
        ..Mask::new(MaskBase::Black)
    });
    let edge_id = edge.id;
    layers.push(edge);
    // A last blur of the roughness only, after the anchored layer.
    layers.push(filter(
        p,
        "Soften",
        FilterKind::Blur { radius: 0.01 },
        &[Channel::Roughness],
    ));
    (layers, edge_id)
}

const SHOWN: [Channel; 5] = [
    Channel::BaseColor,
    Channel::AmbientOcclusion,
    Channel::Roughness,
    Channel::Metallic,
    Channel::Normal,
];

/// CPU composites encoded as the viewport stores them, and which normal-map bytes sit on an
/// 8-bit rounding tie (a flat normal encodes to 127.5: rounding noise picks either side).
struct Cpu {
    maps: [Vec<u8>; 3],
    ties: Vec<bool>,
}

impl std::ops::Index<usize> for Cpu {
    type Output = Vec<u8>;
    fn index(&self, i: usize) -> &Vec<u8> {
        &self.maps[i]
    }
}

fn cpu_maps(ev: &SetEvaluator, set: &TextureSet) -> Cpu {
    let n = ev.composite_rect_channels(set, &[Channel::Normal], full_at(set.resolution[0]));
    let ties = n[0]
        .iter()
        .flat_map(|v| {
            let e = normal::encode(v.truncate(), normal::NormalConvention::OpenGl);
            [e.x, e.y, e.z, 1.0].map(|c| ((c * 255.0).fract() - 0.5).abs() < 0.01)
        })
        .collect();
    Cpu {
        maps: cpu_bytes(ev, set),
        ties,
    }
}

/// Encodes CPU composites exactly as the viewport stores them.
fn cpu_bytes(ev: &SetEvaluator, set: &TextureSet) -> [Vec<u8>; 3] {
    let c = ev.composite_rect_channels(set, &SHOWN, full_at(set.resolution[0]));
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

fn full() -> DirtyRect {
    full_at(RES)
}

fn full_at(res: u32) -> DirtyRect {
    DirtyRect {
        x0: 0,
        y0: 0,
        x1: res,
        y1: res,
    }
}

fn compare(name: &str, gpu: &[u8], cpu: &[u8], ties: Option<&[bool]>) {
    assert_eq!(gpu.len(), cpu.len());
    let tie = |i: usize| ties.is_some_and(|t| t[i]);
    let diffs: Vec<u8> = gpu
        .iter()
        .zip(cpu)
        .enumerate()
        .map(|(i, (a, b))| {
            let d = a.abs_diff(*b);
            if d <= 1 && tie(i) { 0 } else { d }
        })
        .collect();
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

/// Runs `composite` with the largest field budget (halving from 64 MB) at which it is split
/// into several chunks without coarsening any field. Chunks are at least 64 pixels, so this
/// takes a handful of small composites.
fn in_chunks(gpu: &mut GpuCompositor, composite: impl Fn(&GpuCompositor)) {
    let mut budget = 64u64 << 20;
    loop {
        gpu.set_field_budget(budget);
        gpu.take_field_stats();
        composite(gpu);
        let stats = gpu.take_field_stats();
        assert!(
            stats.coarsest <= 1 && stats.skipped == 0,
            "no budget splits without coarsening: {stats:?} at {budget}"
        );
        if stats.chunks > stats.runs {
            println!("chunked: {stats:?} at {} KB", budget >> 10);
            break;
        }
        budget /= 2;
    }
    gpu.set_field_budget(64 << 20);
}

struct Maps([wgpu::Texture; 3]);

impl Maps {
    fn new(device: &wgpu::Device) -> Maps {
        Maps::at(device, RES)
    }

    fn at(device: &wgpu::Device, res: u32) -> Maps {
        Maps([
            map_texture(device, "base", res, res),
            map_texture(device, "orm", res, res),
            map_texture(device, "normal", res, res),
        ])
    }

    fn targets(&self) -> Targets<'_> {
        Targets {
            base: &self.0[0],
            orm: &self.0[1],
            normal: &self.0[2],
            extras: None,
            weights: None,
        }
    }

    fn compare(&self, device: &wgpu::Device, queue: &wgpu::Queue, cpu: &Cpu, what: &str) {
        for (k, name) in ["base", "orm", "normal"].iter().enumerate() {
            let got = read_rgba8(device, queue, &self.0[k]).expect("readback");
            let ties = (k == 2).then_some(cpu.ties.as_slice());
            compare(&format!("{name} {what}"), &got, &cpu[k], ties);
        }
    }
}

#[test]
fn filter_layers_and_stack_anchors_match_cpu() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let mut f = fixture();
    let (layers, edge) = build_stack(&mut f.project);
    f.project.texture_sets[0].layers = layers;
    f.project.validate().expect("valid");
    let mut set = f.project.texture_sets[0].clone();
    let mut ev = SetEvaluator::new(&f.surface, &set, 0);
    ev.sync(&f.surface, &f.bvh, &set);
    let cpu = cpu_maps(&ev, &set);
    // The stack really is filtered: the blur and the anchors change the result.
    let mut plain = set.clone();
    plain.layers.retain(|l| {
        !matches!(l.content, cadmium_document::LayerContent::Filter { .. }) && l.id != edge
    });
    assert_ne!(
        cpu_bytes(&ev, &plain)[1],
        cpu[1],
        "filters change roughness"
    );

    let mut gpu = GpuCompositor::new(&device, &queue);
    gpu.sync(0, &set, &mut ev, &f.surface, &f.bvh)
        .expect("sync");
    let maps = Maps::new(&device);
    gpu.composite(0, full(), maps.targets());
    maps.compare(&device, &queue, &cpu, "whole");

    // In chunks far smaller than the texture (each computed over its own margin).
    let chunked = Maps::new(&device);
    in_chunks(&mut gpu, |gpu| gpu.composite(0, full(), chunked.targets()));
    chunked.compare(&device, &queue, &cpu, "in chunks");

    // Exports and samples (the eyedropper) agree with the CPU's values.
    for channel in Channel::ALL {
        let want = ev.composite(&set, channel);
        let got = gpu.export_channel(0, channel).expect("export");
        let max = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (*a - *b).abs().max_element())
            .fold(0.0, f32::max);
        println!("{channel:?}: max {max:.5}");
        assert!(max < 5e-3, "{channel:?}: max difference {max}");
        let c = Channel::ALL.iter().position(|&x| x == channel).expect("c");
        for (x, y) in [(20, 30), (64, 64), (100, 90)] {
            let s = gpu.sample(0, x, y).expect("sample");
            let i = (y * RES + x) as usize;
            assert!(
                (s[c] - got[i]).abs().max_element() < 1e-5,
                "{channel:?} sample at ({x}, {y})"
            );
        }
    }

    // The anchored mask's preview and its thumbnail (every fourth texel) match the CPU mask.
    let edge_layer = set.layer(edge).expect("edge").clone();
    let want = ev.mask_values(&set, &edge_layer).expect("mask");
    let valid = ev.attributes().valid.clone();
    let (preview, _) = gpu
        .preview(0, &set, Preview::LayerMask(edge))
        .expect("preview");
    let got = read_rgba8(&device, &queue, preview).expect("readback");
    let mut worst = 0u8;
    for i in (0..want.len()).filter(|&i| valid[i]) {
        worst = worst.max(got[i * 4].abs_diff(color::quantize_u8(want[i])));
    }
    println!("mask preview: max diff {worst}");
    assert!(worst <= 1, "mask preview differs by {worst}");
    let (thumb, _) = gpu
        .thumbnail(0, &set, Thumbnail::Mask(edge), 32)
        .expect("thumbnail");
    let got = read_rgba8(&device, &queue, thumb).expect("readback");
    let mut worst = 0u8;
    for oy in 0..32u32 {
        for ox in 0..32u32 {
            let i = ((oy * 4 + 2) * RES + ox * 4 + 2) as usize;
            if valid[i] {
                let o = ((oy * 32 + ox) * 4) as usize;
                worst = worst.max(got[o].abs_diff(color::quantize_u8(want[i])));
            }
        }
    }
    println!("mask thumbnail: max diff {worst}");
    assert!(worst <= 1, "mask thumbnail differs by {worst}");

    // A new stroke under the filters: recompositing the changed region (grown by what the
    // filters read) gives the full CPU result.
    gpu.set_field_budget(64 << 20);
    let paint = set.layers[1].id;
    let before = ev
        .raster(paint)
        .and_then(|r| r.channel(Channel::Roughness))
        .expect("roughness paint")
        .to_vec();
    if let Some(cadmium_document::LayerContent::Paint { strokes }) =
        set.layer_mut(paint).map(|l| &mut l.content)
    {
        strokes.push(stroke(
            values(&[(Channel::Roughness, [0.95; 4])]),
            0.08,
            0.0,
        ));
    }
    ev.rebuild_layer(&f.surface, &f.bvh, &set, &set.layers[1].clone());
    // The texels the stroke changed (not the whole raster the CPU replay marks).
    let after = ev
        .raster(paint)
        .and_then(|r| r.channel(Channel::Roughness))
        .expect("roughness paint");
    let mut changed = DirtyRect::EMPTY;
    for (i, (a, b)) in before.iter().zip(after).enumerate() {
        if a != b {
            let (x, y) = (i as u32 % RES, i as u32 / RES);
            changed = changed.union(DirtyRect {
                x0: x,
                y0: y,
                x1: x + 1,
                y1: y + 1,
            });
        }
    }
    assert!(
        !changed.is_empty() && changed.x1 - changed.x0 < RES,
        "{changed:?}"
    );
    gpu.sync(0, &set, &mut ev, &f.surface, &f.bvh)
        .expect("sync");
    gpu.composite(0, changed, maps.targets());
    maps.compare(&device, &queue, &cpu_maps(&ev, &set), "after a stroke");
}

#[test]
fn programs_without_filters_stay_single_stage_and_invalid_anchors_do_nothing() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let mut f = fixture();
    let base = Layer::fill(
        id(&mut f.project),
        "Base",
        values(&[(Channel::Roughness, [0.3; 4])]),
    );
    let top = Layer::fill(
        id(&mut f.project),
        "Top",
        values(&[(Channel::Roughness, [0.9; 4])]),
    );
    let (base_id, top_id) = (base.id, top.id);
    // An anchor in the base's mask to the layer above it reads nothing (it would be a cycle);
    // one in the top's mask to the base reads the stack there (roughness 0.3).
    let mut base = base;
    base.mask = Some(Mask {
        effects: vec![MaskEffect::stack_anchor(
            id(&mut f.project),
            top_id,
            Channel::Roughness,
        )],
        ..Mask::new(MaskBase::White)
    });
    let mut top = top;
    top.mask = Some(Mask {
        effects: vec![MaskEffect::stack_anchor(
            id(&mut f.project),
            base_id,
            Channel::Roughness,
        )],
        ..Mask::new(MaskBase::Black)
    });
    f.project.texture_sets[0].layers = vec![base, top];
    let set = f.project.texture_sets[0].clone();
    assert!(!set.stack_anchor_valid(base_id, top_id));
    assert!(set.stack_anchor_valid(top_id, base_id));
    let mut ev = SetEvaluator::new(&f.surface, &set, 0);
    ev.sync(&f.surface, &f.bvh, &set);
    let want = ev.composite(&set, Channel::Roughness);
    let valid = ev.attributes().valid.clone();
    let i = valid
        .iter()
        .position(|&v| v)
        .expect("a texel on the surface");
    // 0.3 under 0.9 at 30 %: 0.3 + (0.9 - 0.3) * 0.3.
    assert!((want[i].x - 0.48).abs() < 1e-4, "{}", want[i].x);
    let mut gpu = GpuCompositor::new(&device, &queue);
    gpu.sync(0, &set, &mut ev, &f.surface, &f.bvh)
        .expect("sync");
    let got = gpu.export_channel(0, Channel::Roughness).expect("export");
    assert!((got[i] - want[i]).abs().max_element() < 1e-5);
}

#[test]
fn wide_blurs_on_coarse_lattices_match_cpu_in_any_chunking() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    const WIDE: u32 = 256;
    let mut f = fixture_at(WIDE);
    let (mut layers, _) = build_stack(&mut f.project);
    // 10 % of 256 texels: a 25.6-texel blur on a lattice of 3-texel cells, and a narrow one
    // before it whose field must then cover the wide blur's whole reach.
    let narrow = filter(
        &mut f.project,
        "Narrow",
        FilterKind::Blur { radius: 0.004 },
        &[Channel::Roughness, Channel::BaseColor],
    );
    let wide = filter(
        &mut f.project,
        "Wide",
        FilterKind::Sharpen {
            radius: cadmium_document::MAX_FILTER_RADIUS,
            amount: 1.2,
        },
        &[Channel::Roughness, Channel::BaseColor, Channel::Height],
    );
    layers.insert(2, narrow);
    layers.push(wide);
    f.project.texture_sets[0].layers = layers;
    f.project.validate().expect("valid");
    let set = f.project.texture_sets[0].clone();
    let mut ev = SetEvaluator::new(&f.surface, &set, 0);
    ev.sync(&f.surface, &f.bvh, &set);
    let cpu = cpu_maps(&ev, &set);
    let mut gpu = GpuCompositor::new(&device, &queue);
    gpu.sync(0, &set, &mut ev, &f.surface, &f.bvh)
        .expect("sync");
    let maps = Maps::at(&device, WIDE);
    gpu.composite(0, full_at(WIDE), maps.targets());
    maps.compare(&device, &queue, &cpu, "wide");
    // Split into many chunks to fit a small budget: the same result.
    let split = Maps::at(&device, WIDE);
    in_chunks(&mut gpu, |gpu| {
        gpu.composite(0, full_at(WIDE), split.targets())
    });
    split.compare(&device, &queue, &cpu, "wide, split");
    // (Coarsening for budgets too small for any chunk is checked by the planner's own unit test,
    // without the GPU: forcing it here is a heavy GPU load.)
}
