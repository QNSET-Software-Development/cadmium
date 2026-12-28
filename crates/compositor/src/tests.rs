use super::*;
use cadmium_document::{Layer, MaskBase, MaskEffect, MeshSource, Project};
use cadmium_mesh::fixtures;
use cadmium_painting::ChannelValues;
use cadmium_procedural::{Breakup, Directional, Generator, NoiseMask};

struct Fixture {
    surface: SurfaceMesh,
    bvh: Bvh,
    project: Project,
}

fn fixture(scene: cadmium_mesh::Scene, res: u32) -> Fixture {
    let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv");
    let tris: Vec<[glam::Vec3; 3]> = (0..surface.triangles.len() as u32)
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
        [res, res],
    );
    Fixture {
        surface,
        bvh,
        project,
    }
}

fn fill(p: &mut Project, name: &str, rough: f32) -> Layer {
    let mut v = ChannelValues::new();
    v.insert(Channel::Roughness, [rough; 4]);
    Layer::fill(LayerId(p.allocate_id()), name, v)
}

fn evaluate(f: &Fixture) -> (SetEvaluator, Vec<Vec4>) {
    let set = &f.project.texture_sets[0];
    let mut ev = SetEvaluator::new(&f.surface, set, 0);
    ev.sync(&f.surface, &f.bvh, set);
    let out = ev.composite(set, Channel::Roughness);
    (ev, out)
}

/// Mean over interior texels whose surface normal satisfies `select`.
fn mean_where(ev: &SetEvaluator, values: &[Vec4], select: impl Fn(glam::Vec3) -> bool) -> f32 {
    let a = ev.attributes();
    let picked: Vec<f32> = (0..values.len())
        .filter(|&i| {
            ev.map().state(i as u32) == cadmium_painting::TexelState::Interior
                && select(a.normal(i))
        })
        .map(|i| values[i].x)
        .collect();
    assert!(!picked.is_empty());
    picked.iter().sum::<f32>() / picked.len() as f32
}

#[test]
fn directional_mask_limits_a_fill_to_upward_faces() {
    let mut f = fixture(fixtures::cube(2), 64);
    let base = fill(&mut f.project, "Base", 0.2);
    let mut dust = fill(&mut f.project, "Dust", 0.9);
    let generator = Generator::Directional(Directional {
        breakup: Breakup {
            amount: 0.0,
            ..Default::default()
        },
        ..Default::default()
    });
    dust.mask = Some(Mask {
        effects: vec![MaskEffect::generator(
            LayerId(f.project.allocate_id()),
            generator,
        )],
        ..Mask::new(MaskBase::Black)
    });
    // The cube's top face belongs to the second Texture Set; use a sphere-like check on the
    // side set instead: side faces are horizontal-facing, so dust must not reach them.
    f.project.texture_sets[0].layers = vec![base, dust];
    let (ev, out) = evaluate(&f);
    let side = mean_where(&ev, &out, |n| n.y.abs() < 0.1);
    assert!((side - 0.2).abs() < 0.02, "side faces stay clean: {side}");

    // On the sphere, upward-facing texels get dust, downward ones do not.
    let mut f = fixture(fixtures::uv_sphere(32, 16, 1.0), 64);
    let base = fill(&mut f.project, "Base", 0.2);
    let mut dust = fill(&mut f.project, "Dust", 0.9);
    dust.mask = Some(Mask {
        effects: vec![MaskEffect::generator(
            LayerId(f.project.allocate_id()),
            generator,
        )],
        ..Mask::new(MaskBase::Black)
    });
    f.project.texture_sets[0].layers = vec![base, dust];
    let (ev, out) = evaluate(&f);
    assert!(mean_where(&ev, &out, |n| n.y > 0.9) > 0.85);
    assert!(mean_where(&ev, &out, |n| n.y < -0.9) < 0.25);
}

#[test]
fn group_opacity_fades_its_children_together() {
    let mut f = fixture(fixtures::cube(1), 32);
    let base = fill(&mut f.project, "Base", 0.0);
    let a = fill(&mut f.project, "A", 1.0);
    let mut group = Layer::group(LayerId(f.project.allocate_id()), "G", vec![a]);
    group.props.opacity = 0.25;
    f.project.texture_sets[0].layers = vec![base, group];
    let (ev, out) = evaluate(&f);
    assert!((mean_where(&ev, &out, |_| true) - 0.25).abs() < 1e-4);
}

/// A group with a mode is put together by itself, then blended: the modes in it do not reach what is
/// below it. One that passes through is as if its layers lay there.
#[test]
fn groups_are_blended_as_one() {
    use cadmium_document::BlendMode;
    let mut f = fixture(fixtures::cube(1), 32);
    let base = fill(&mut f.project, "Base", 0.5);
    let one = fill(&mut f.project, "One", 0.8);
    let mut two = fill(&mut f.project, "Two", 0.5);
    two.props.blend = BlendMode::Multiply;
    let id = LayerId(f.project.allocate_id());
    let group = |blend: BlendMode, opacity: f32, children: Vec<Layer>| {
        let mut g = Layer::group(id, "Group", children);
        (g.props.blend, g.props.opacity) = (blend, opacity);
        g
    };
    let mut rough = |layers: Vec<Layer>| {
        f.project.texture_sets[0].layers = layers;
        let (ev, values) = evaluate(&f);
        mean_where(&ev, &values, |_| true)
    };
    let near = |a: f32, b: f32| assert!((a - b).abs() < 1e-4, "{a} is not {b}");
    let both = || vec![one.clone(), two.clone()];
    // Passing through: 0.8 covers the base, then 0.8 * 0.5.
    near(
        rough(vec![base.clone(), group(BlendMode::Normal, 1.0, both())]),
        0.4,
    );
    // By itself: the same 0.4, multiplied with the base; at half opacity half way there.
    near(
        rough(vec![base.clone(), group(BlendMode::Multiply, 1.0, both())]),
        0.2,
    );
    near(
        rough(vec![base.clone(), group(BlendMode::Multiply, 0.5, both())]),
        0.35,
    );
    // Alone in its group the multiplying layer has nothing to multiply with.
    near(
        rough(vec![
            base.clone(),
            group(BlendMode::Normal, 1.0, vec![two.clone()]),
        ]),
        0.25,
    );
    near(
        rough(vec![
            base.clone(),
            group(BlendMode::Isolated, 1.0, vec![two.clone()]),
        ]),
        0.5,
    );
    // A group in one, and one with nothing in it for the channel.
    let inner = group(BlendMode::Normal, 0.5, vec![two.clone()]);
    near(
        rough(vec![
            base.clone(),
            group(BlendMode::Add, 1.0, vec![one.clone(), inner]),
        ]),
        1.0,
    );
    near(
        rough(vec![base, group(BlendMode::Multiply, 1.0, vec![])]),
        0.5,
    );
}

#[test]
fn blend_mode_and_invisible_layers() {
    let mut f = fixture(fixtures::cube(1), 32);
    let base = fill(&mut f.project, "Base", 0.5);
    let mut mul = fill(&mut f.project, "Mul", 0.5);
    mul.props.blend = BlendMode::Multiply;
    let mut hidden = fill(&mut f.project, "Hidden", 1.0);
    hidden.props.visible = false;
    f.project.texture_sets[0].layers = vec![base, mul, hidden];
    let (ev, out) = evaluate(&f);
    assert!((mean_where(&ev, &out, |_| true) - 0.25).abs() < 1e-4);
}

#[test]
fn mask_effects_stack_and_invert() {
    let mut f = fixture(fixtures::cube(1), 32);
    let base = fill(&mut f.project, "Base", 0.0);
    let mut top = fill(&mut f.project, "Top", 1.0);
    let mut half = MaskEffect::fill(LayerId(f.project.allocate_id()), 1.0);
    half.opacity = 0.5;
    top.mask = Some(Mask {
        effects: vec![half],
        ..Mask::new(MaskBase::Black)
    });
    f.project.texture_sets[0].layers = vec![base, top.clone()];
    let (ev, out) = evaluate(&f);
    assert!((mean_where(&ev, &out, |_| true) - 0.5).abs() < 1e-4);

    if let Some(m) = &mut top.mask {
        m.invert = true;
        m.effects[0].opacity = 0.2; // mask 0.2 -> inverted 0.8
    }
    f.project.texture_sets[0].layers = vec![f.project.texture_sets[0].layers[0].clone(), top];
    let (ev, out) = evaluate(&f);
    assert!((mean_where(&ev, &out, |_| true) - 0.8).abs() < 1e-4);
}

#[test]
fn generator_cache_follows_parameters() {
    let mut f = fixture(fixtures::uv_sphere(24, 12, 1.0), 48);
    let mut layer = fill(&mut f.project, "N", 1.0);
    let effect = LayerId(f.project.allocate_id());
    let g1 = Generator::Noise(NoiseMask {
        level: 0.3,
        ..Default::default()
    });
    layer.mask = Some(Mask {
        effects: vec![MaskEffect::generator(effect, g1)],
        ..Mask::new(MaskBase::Black)
    });
    f.project.texture_sets[0].layers = vec![layer.clone()];
    let (mut ev, out1) = evaluate(&f);
    let g2 = Generator::Noise(NoiseMask {
        level: 0.7,
        ..Default::default()
    });
    if let Some(m) = &mut layer.mask {
        m.effects[0].kind = MaskEffectKind::Generator { generator: g2 };
    }
    f.project.texture_sets[0].layers = vec![layer.clone()];
    ev.rebuild_layer(&f.surface, &f.bvh, &f.project.texture_sets[0], &layer);
    let out2 = ev.composite(&f.project.texture_sets[0], Channel::Roughness);
    let sum = |v: &[Vec4]| v.iter().map(|p| p.x).sum::<f32>();
    assert!(sum(&out2) > sum(&out1), "a higher level covers more");
}

#[test]
fn parallel_composite_matches_serial() {
    let mut f = fixture(fixtures::uv_sphere(24, 12, 1.0), 300);
    let mut layer = fill(&mut f.project, "N", 1.0);
    layer.mask = Some(Mask {
        effects: vec![MaskEffect::generator(
            LayerId(f.project.allocate_id()),
            Generator::Noise(NoiseMask::default()),
        )],
        ..Mask::new(MaskBase::Black)
    });
    f.project.texture_sets[0].layers = vec![layer];
    let (ev, parallel) = evaluate(&f);
    let set = &f.project.texture_sets[0];
    let serial = ev.composite_rect(
        set,
        Channel::Roughness,
        DirtyRect {
            x0: 0,
            y0: 0,
            x1: 300,
            y1: 300,
        },
    );
    assert_eq!(parallel, serial);
}

#[test]
fn rebuild_replays_only_changed_strokes() {
    use cadmium_painting::{BrushParams, Stroke, StrokeSample, Tool};
    let mut f = fixture(fixtures::cube(1), 64);
    let id = LayerId(f.project.allocate_id());
    let mut values = ChannelValues::new();
    values.insert(Channel::Roughness, [1.0; 4]);
    let stroke = Stroke {
        view: None,
        options: Default::default(),
        tool: Tool::Paint,
        brush: BrushParams {
            radius: 0.4,
            ..Default::default()
        },
        values,
        seed: 0,
        samples: vec![StrokeSample {
            tangent: None,
            radius: None,
            uv: None,
            position: glam::Vec3::new(0.0, 0.0, 0.5),
            normal: glam::Vec3::Z,
            view_dir: -glam::Vec3::Z,
            pressure: 1.0,
            time: 0.0,
            surface: None,
            opacity: None,
            segment_start: false,
        }],
    };
    let mut layer = Layer::paint(id, "P");
    layer.content = LayerContent::Paint {
        strokes: vec![stroke],
    };
    f.project.texture_sets[0].layers = vec![layer.clone()];
    let (mut ev, painted) = evaluate(&f);
    assert!(
        painted.iter().any(|v| v.x > 0.5),
        "the stroke paints something"
    );

    // A live edit that was never committed is discarded by the next rebuild.
    ev.raster_mut(id).clear();
    ev.rebuild_layer(&f.surface, &f.bvh, &f.project.texture_sets[0], &layer);
    assert_eq!(
        ev.composite(&f.project.texture_sets[0], Channel::Roughness),
        painted
    );

    // Unchanged strokes are not replayed: a raster marked current survives a mask edit.
    ev.raster_mut(id).clear();
    ev.mark_current(&layer);
    layer.mask = Some(Mask::new(MaskBase::White));
    ev.rebuild_layer(&f.surface, &f.bvh, &f.project.texture_sets[0], &layer);
    assert_ne!(
        ev.composite(&f.project.texture_sets[0], Channel::Roughness),
        painted,
        "the cleared raster was kept, not replayed"
    );
}

/// The composited value of `channel` at the interior texel nearest `at`.
fn value_at(ev: &SetEvaluator, values: &[Vec4], at: glam::Vec3) -> Vec4 {
    let map = ev.map();
    let s = (0..map.triangle_count() as u32)
        .flat_map(|t| map.samples_of(t).iter().copied())
        .filter(|s| map.state(s.texel) == cadmium_painting::TexelState::Interior)
        .min_by(|a, b| {
            (a.position - at)
                .length()
                .total_cmp(&(b.position - at).length())
        })
        .expect("samples");
    values[s.texel as usize]
}

/// Painted height shades the normal channel: the flanks of a bump tilt away from its centre
/// (OpenGL convention, +Y up), and a height scale of 0 turns the effect off.
#[test]
fn relief_is_as_strong_both_ways_and_on_any_tiles() {
    // Height that rises as fast across as down, in texels: the normal leans as far both ways, on
    // a square texture, on others and on a tile of an atlas.
    let slope = |side: u32, x: u32, y: u32| {
        let per_tile = 0.2 / side as f32;
        // (A tile further on in the texture: what is beside it is none of its business.)
        let tile = [side, 0, side, side];
        let height = |x: u32, y: u32| {
            assert!(x >= side && x < 2 * side && y < side, "{x} {y}");
            per_tile * (x + y) as f32
        };
        height_normal(height, side + x, y, tile, 1.0)
    };
    let n = slope(256, 9, 9);
    assert!((n.x + n.y).abs() < 1e-6 && n.x < 0.0, "{n}");
    assert!((n - slope(1024, 9, 9)).length() < 1e-6);
    // At its edges as inside.
    for (x, y) in [(0, 0), (255, 255), (0, 100), (100, 255)] {
        assert!((n - slope(256, x, y)).length() < 1e-5);
    }
    // The same bump on one tile and on one of three.
    let bump = |model: &str, tile: usize| {
        let scene = cadmium_mesh::fixtures::by_name(model).expect("fixture");
        let mut f = fixture(scene, 64);
        let mut layer = fill(&mut f.project, "bump", 0.5);
        if let LayerContent::Fill { textures, .. } = &mut layer.content {
            let mut t = cadmium_document::FillTextures::default();
            t.channels.insert(
                Channel::Height,
                cadmium_painting::SurfaceTexture::new(cadmium_painting::TextureSource::Builtin(
                    *cadmium_painting::BuiltinAlpha::ALL
                        .iter()
                        .find(|a| a.tiles())
                        .expect("a pattern"),
                )),
            );
            *textures = Some(Box::new(t));
        }
        let set = &mut f.project.texture_sets[0];
        set.layers = vec![layer];
        set.height_scale = 1.0;
        let (ev, _) = evaluate(&f);
        let normals = ev.composite(&f.project.texture_sets[0], Channel::Normal);
        let [x0, y0] = ev.tile_cells().get(tile).map_or([0, 0], |c| [c[0], c[1]]);
        let w = ev.map().width();
        (8..56)
            .flat_map(|y| (8..56).map(move |x| (x, y)))
            .map(|(x, y)| normals[((y0 + y) * w + x0 + x) as usize].truncate())
            .collect::<Vec<_>>()
    };
    let one = bump("split_seam_plane", 0);
    assert!(one.iter().any(|n| n.z < 0.99), "there is relief");
    for tile in 0..3 {
        let other = bump("udim_plane", tile);
        let off = one.iter().zip(&other).map(|(a, b)| a.distance(*b));
        assert!(off.fold(0.0, f32::max) < 0.02, "tile {tile}");
    }
}

#[test]
fn height_bumps_shade_the_normal_channel() {
    use cadmium_painting::{BrushParams, Stroke, StrokeSample, Tool};
    let mut f = fixture(fixtures::split_seam_plane(8), 128);
    let id = LayerId(f.project.allocate_id());
    let mut values = ChannelValues::new();
    values.insert(Channel::Height, [1.0; 4]);
    let center = glam::Vec3::new(-0.5, 0.5, 0.0);
    let stroke = Stroke {
        view: None,
        options: Default::default(),
        tool: Tool::Paint,
        brush: BrushParams {
            radius: 0.3,
            hardness: 0.0,
            ..Default::default()
        },
        values,
        seed: 0,
        samples: vec![StrokeSample {
            tangent: None,
            radius: None,
            uv: None,
            position: center,
            normal: glam::Vec3::Z,
            view_dir: -glam::Vec3::Z,
            pressure: 1.0,
            time: 0.0,
            surface: None,
            opacity: None,
            segment_start: false,
        }],
    };
    let mut layer = Layer::paint(id, "Bump");
    layer.content = LayerContent::Paint {
        strokes: vec![stroke],
    };
    f.project.texture_sets[0].layers = vec![layer];
    let set = f.project.texture_sets[0].clone();
    let mut ev = SetEvaluator::new(&f.surface, &set, 0);
    ev.sync(&f.surface, &f.bvh, &set);
    assert!(ev.height_shades_normal(&set));
    let normals = ev.composite(&set, Channel::Normal);
    let n = |dx: f32, dy: f32| value_at(&ev, &normals, center + glam::Vec3::new(dx, dy, 0.0));
    // The left island maps +x to +u and +y to -v, the OpenGL tangent frame.
    assert!(
        n(-0.15, 0.0).x < -0.1,
        "left flank faces left: {}",
        n(-0.15, 0.0)
    );
    assert!(
        n(0.15, 0.0).x > 0.1,
        "right flank faces right: {}",
        n(0.15, 0.0)
    );
    assert!(
        n(0.0, 0.15).y > 0.1,
        "upper flank faces up: {}",
        n(0.0, 0.15)
    );
    assert!(
        n(0.0, -0.15).y < -0.1,
        "lower flank faces down: {}",
        n(0.0, -0.15)
    );
    assert!(
        (n(0.0, 0.0).truncate() - glam::Vec3::Z).length() < 0.05,
        "the top is flat"
    );
    assert!(
        (n(0.45, 0.4).truncate() - glam::Vec3::Z).length() < 1e-5,
        "away from the bump"
    );
    for v in &normals {
        assert!((v.truncate().length() - 1.0).abs() < 1e-4, "unit normals");
    }
    // Rectangles agree with the full composite (the height border is evaluated around them).
    let rect = DirtyRect {
        x0: 10,
        y0: 30,
        x1: 50,
        y1: 70,
    };
    let part = ev.composite_rect(&set, Channel::Normal, rect);
    let w = 128usize;
    for y in rect.y0..rect.y1 {
        for x in rect.x0..rect.x1 {
            let k = ((y - rect.y0) * (rect.x1 - rect.x0) + (x - rect.x0)) as usize;
            assert_eq!(part[k], normals[y as usize * w + x as usize]);
        }
    }
    // No height scale, no shading.
    let mut flat = set.clone();
    flat.height_scale = 0.0;
    assert!(!ev.height_shades_normal(&flat));
    assert!(
        ev.composite(&flat, Channel::Normal)
            .iter()
            .all(|v| v.truncate() == glam::Vec3::Z)
    );
}

fn filter_layer(p: &mut Project, kind: FilterKind, channels: &[Channel]) -> Layer {
    Layer::filter(
        LayerId(p.allocate_id()),
        kind.label(),
        cadmium_document::LayerFilter::new(kind, channels.to_vec()),
    )
}

#[test]
fn blur_filters_soften_edges_and_keep_flat_areas() {
    let mut f = fixture(fixtures::cube(1), 64);
    let base = fill(&mut f.project, "Dark", 0.0);
    let mut bright = fill(&mut f.project, "Bright", 1.0);
    // Bright where the position's x is positive: a hard edge across the texture.
    bright.mask = Some(Mask {
        effects: vec![MaskEffect::generator(
            LayerId(f.project.allocate_id()),
            Generator::Gradient(cadmium_procedural::Gradient {
                start: 0.499,
                end: 0.501,
                direction: [1.0, 0.0, 0.0],
                breakup: Breakup {
                    amount: 0.0,
                    ..Default::default()
                },
            }),
        )],
        ..Mask::new(MaskBase::Black)
    });
    f.project.texture_sets[0].layers = vec![base, bright];
    let (ev, sharp) = evaluate(&f);
    let blur = filter_layer(
        &mut f.project,
        FilterKind::Blur { radius: 0.05 },
        &[Channel::Roughness],
    );
    f.project.texture_sets[0].layers.push(blur);
    let set = &f.project.texture_sets[0];
    let soft = ev.composite(set, Channel::Roughness);
    let a = ev.attributes();
    let between = (0..soft.len())
        .filter(|&i| a.valid[i])
        .filter(|&i| {
            let (s, b) = (sharp[i].x, soft[i].x);
            (0.05..0.95).contains(&b) && !(0.01..=0.99).contains(&s)
        })
        .count();
    assert!(
        between > 50,
        "the edge is softened ({between} texels in between)"
    );
    // A uniform stack stays uniform: the blur only redistributes values.
    let mut g = fixture(fixtures::cube(1), 32);
    let base = fill(&mut g.project, "Flat", 0.37);
    let blur = filter_layer(
        &mut g.project,
        FilterKind::Blur { radius: 0.05 },
        &[Channel::Roughness],
    );
    g.project.texture_sets[0].layers = vec![base, blur];
    let (ev, out) = evaluate(&g);
    for i in (0..out.len()).filter(|&i| ev.attributes().valid[i]) {
        assert!((out[i].x - 0.37).abs() < 1e-5);
    }
}

/// Two fills of `channel` (`lo` everywhere, `hi` where the position's x is positive): on the
/// cube's sides, +X is all `hi`, -X all `lo`, and +-Z have a hard edge between them.
fn edge_stack(p: &mut Project, channel: Channel, lo: [f32; 4], hi: [f32; 4]) -> Vec<Layer> {
    step_stack(p, channel, lo, hi, [1.0, 0.0, 0.0], 0.5)
}

/// Two fills of `channel`: `lo` everywhere, `hi` where the position is past the fraction `at`
/// of the bounding box along `direction`.
fn step_stack(
    p: &mut Project,
    channel: Channel,
    lo: [f32; 4],
    hi: [f32; 4],
    direction: [f32; 3],
    at: f32,
) -> Vec<Layer> {
    let fill_of = |p: &mut Project, name: &str, v: [f32; 4]| {
        let mut values = ChannelValues::new();
        values.insert(channel, v);
        Layer::fill(LayerId(p.allocate_id()), name, values)
    };
    let base = fill_of(p, "Low", lo);
    let mut high = fill_of(p, "High", hi);
    high.mask = Some(Mask {
        effects: vec![MaskEffect::generator(
            LayerId(p.allocate_id()),
            Generator::Gradient(cadmium_procedural::Gradient {
                start: at - 0.001,
                end: at + 0.001,
                direction,
                breakup: Breakup {
                    amount: 0.0,
                    ..Default::default()
                },
            }),
        )],
        ..Mask::new(MaskBase::Black)
    });
    vec![base, high]
}

// The split-seam plane at 128 texels: the left island (3D x from -1 to 0) spans columns 6.4 to
// 57.6 with x along the columns; the right island (x from 0 to 1) is turned a quarter, with x
// along the rows from 38.4 and y along the columns from 70.4. Both have 51.2 texels a unit, and
// the seam x = 0 is the left island's right border and the right island's top border.
const SEAM_COLUMN: f32 = 57.6;
const SEAM_ROW: f32 = 38.4;

/// The split-seam plane with `layers`, its evaluator, and the islands of its left and right
/// halves.
fn seam_plane(
    layers: impl FnOnce(&mut Project) -> Vec<Layer>,
) -> (Fixture, SetEvaluator, u16, u16) {
    let mut f = fixture(fixtures::split_seam_plane(8), 128);
    f.project.texture_sets[0].layers = layers(&mut f.project);
    let set = &f.project.texture_sets[0];
    let mut ev = SetEvaluator::new(&f.surface, set, 0);
    ev.sync(&f.surface, &f.bvh, set);
    let islands = ev.islands().clone();
    let (left, right) = (islands[64 * 128 + 32], islands[64 * 128 + 96]);
    assert!(left != 0 && right != 0 && left != right);
    (f, ev, left, right)
}

/// A step of roughness (1, and 0 past column `column` of the left island, or that far into the
/// right one) along x (`along_y`: along y, at the fraction `column`), under `filter`.
fn step_under(
    column: f32,
    along_y: bool,
    filter: Option<FilterKind>,
) -> (Fixture, SetEvaluator, u16, u16) {
    seam_plane(|p| {
        let (direction, at) = if along_y {
            ([0.0, 1.0, 0.0], column)
        } else {
            ([1.0, 0.0, 0.0], (column - 6.4) / 102.4)
        };
        let mut layers = step_stack(p, Channel::Roughness, [0.0; 4], [1.0; 4], direction, at);
        if let Some(kind) = filter {
            layers.push(filter_layer(p, kind, &[Channel::Roughness]));
        }
        layers
    })
}

/// Means of `values` over the interior texels of `island`, per column (`rows`: per row) and
/// over `across` of the other axis: (the column's centre, the mean).
fn profile(
    ev: &SetEvaluator,
    values: &[Vec4],
    island: u16,
    rows: bool,
    across: std::ops::Range<u32>,
) -> Vec<(f32, f32)> {
    let islands = ev.islands();
    (0..128u32)
        .filter_map(|k| {
            let picked: Vec<f32> = across
                .clone()
                .map(|o| if rows { k * 128 + o } else { o * 128 + k })
                .filter(|&i| {
                    islands[i as usize] == island
                        && ev.map().state(i) == cadmium_painting::TexelState::Interior
                })
                .map(|i| values[i as usize].x)
                .collect();
            (!picked.is_empty()).then(|| {
                (
                    k as f32 + 0.5,
                    picked.iter().sum::<f32>() / picked.len() as f32,
                )
            })
        })
        .collect()
}

/// `profile` read at `d` (between its samples).
fn read(profile: &[(f32, f32)], d: f32) -> f32 {
    let k = profile
        .partition_point(|&(c, _)| c < d)
        .clamp(1, profile.len() - 1);
    let ((c0, v0), (c1, v1)) = (profile[k - 1], profile[k]);
    v0 + (v1 - v0) * ((d - c0) / (c1 - c0)).clamp(0.0, 1.0)
}

#[test]
fn aprons_stand_for_the_surface_across_the_seam() {
    let (_, ev, left, right) = seam_plane(|_| Vec::new());
    let seams = ev.seams().clone();
    // Eight mesh edges along x = 0, each seen from both islands.
    assert_eq!(seams.edges.len(), 16);
    let (islands, a) = (ev.islands().clone(), ev.attributes().clone());
    let (mut of_left, mut of_right) = (0, 0);
    for y in 0..128u32 {
        for x in 0..128u32 {
            let Some((source, owner)) = seams.source(x, y, f32::INFINITY, &a.valid, &islands)
            else {
                continue;
            };
            let (u, v) = ((x as f32 + 0.5) / 128.0, (y as f32 + 0.5) / 128.0);
            // Where the texel would be on the surface if its island went on past the border...
            let expect = if owner == left {
                of_left += 1;
                glam::Vec3::new(-1.0 + (u - 0.05) / 0.4, (0.7 - v) / 0.4, 0.0)
            } else {
                assert_eq!(owner, right);
                of_right += 1;
                glam::Vec3::new((v - 0.3) / 0.4, (u - 0.55) / 0.4, 0.0)
            };
            // ...is where the texel it stands for is (to a texel), on the other island.
            let d = (a.position(source) - expect).length();
            assert!(
                d < 1.5 / 51.2,
                "({x}, {y}) of island {owner}: {d} from {expect}"
            );
            assert_eq!(islands[source], if owner == left { right } else { left });
            assert_eq!(expect.x > 0.0, owner == left, "beyond the border: {expect}");
            // And no texel is in the apron of its own island.
            assert!(!(a.valid[(y * 128 + x) as usize] && islands[(y * 128 + x) as usize] == owner));
        }
    }
    assert!(of_left > 300 && of_right > 300, "{of_left} {of_right}");
    // A change on the right island near the seam shows in the left island's apron: every
    // apron texel standing for a changed texel is in a rectangle to composite too.
    let changed = DirtyRect {
        x0: 80,
        y0: 40,
        x1: 92,
        y1: 46,
    };
    let inside = |r: &DirtyRect, x: u32, y: u32| x >= r.x0 && x < r.x1 && y >= r.y0 && y < r.y1;
    let images = ev.seam_images(changed, 13);
    assert!(!images.is_empty() && images.len() <= seams::MAX_IMAGES);
    let mut shown = 0;
    for y in 0..128u32 {
        for x in 0..128u32 {
            if let Some((source, _)) = seams.source(x, y, 13.0, &a.valid, &islands)
                && inside(&changed, source as u32 % 128, source as u32 / 128)
            {
                shown += 1;
                assert!(
                    images.iter().any(|r| inside(r, x, y)),
                    "({x}, {y}) in {images:?}"
                );
            }
        }
    }
    assert!(shown > 20, "{shown}");
    // They are near the seam, not the texture: on the left island's side of it.
    assert!(images.iter().all(|r| r.x0 > 40 && r.x1 < 80), "{images:?}");
    assert!(ev.seam_images(changed, 0).is_empty());
}

#[test]
fn blurs_go_on_across_uv_seams() {
    let blur = Some(FilterKind::Blur { radius: 0.1 });
    let rough = |ev: &SetEvaluator, f: &Fixture| {
        ev.composite(&f.project.texture_sets[0], Channel::Roughness)
    };
    // A step well inside the left island: the 12.8-texel blur of it with no border near.
    let (f, ev, left, _) = step_under(32.6, false, blur);
    let inner: Vec<(f32, f32)> = profile(&ev, &rough(&ev, &f), left, false, 45..83)
        .into_iter()
        .map(|(c, v)| (c - 32.6, v))
        .collect();
    assert!(read(&inner, -12.0) > 0.95 && read(&inner, 12.0) < 0.05);
    // The same step 6.1 texels past the seam, on the right island: the left island's own
    // texels (and gutter) do not have it, and yet its blur is the same, on both islands.
    let step = 6.1;
    let (f, ev, left, right) = step_under(SEAM_COLUMN + step, false, blur);
    let out = rough(&ev, &f);
    let mut compared = 0;
    for (c, v) in profile(&ev, &out, left, false, 45..83) {
        let d = c - SEAM_COLUMN - step;
        if d > -12.0 {
            compared += 1;
            assert!(
                (v - read(&inner, d)).abs() < 0.04,
                "left {c}: {v} vs {}",
                read(&inner, d)
            );
        }
    }
    for (c, v) in profile(&ev, &out, right, true, 77..115) {
        let d = c - SEAM_ROW - step;
        if d < 12.0 {
            compared += 1;
            assert!(
                (v - read(&inner, d)).abs() < 0.04,
                "right {c}: {v} vs {}",
                read(&inner, d)
            );
        }
    }
    assert!(compared > 20, "{compared}");
    // The left island's last column does see the step (it is 6 texels past its border).
    let last = profile(&ev, &out, left, false, 45..83)
        .last()
        .copied()
        .expect("columns");
    assert!(last.0 > 57.0 && last.1 < 0.9, "{last:?}");

    // A step along the seam (at y = 1/2) blurs near the seam as it does far from it: the aprons
    // run along the seam the way the surface does (the right island is turned a quarter).
    let (f, ev, left, right) = step_under(0.5, true, blur);
    let out = rough(&ev, &f);
    let (far, near) = (
        profile(&ev, &out, left, true, 20..30),
        profile(&ev, &out, left, true, 52..58),
    );
    assert_eq!(far.len(), near.len());
    for (a, b) in far.iter().zip(&near) {
        assert!(
            (a.1 - b.1).abs() < 0.03,
            "left row {}: {} vs {}",
            a.0,
            a.1,
            b.1
        );
    }
    let (far, near) = (
        profile(&ev, &out, right, false, 62..76),
        profile(&ev, &out, right, false, 39..45),
    );
    assert_eq!(far.len(), near.len());
    for (a, b) in far.iter().zip(&near) {
        assert!(
            (a.1 - b.1).abs() < 0.03,
            "right column {}: {} vs {}",
            a.0,
            a.1,
            b.1
        );
    }
    assert!(far.iter().any(|p| (0.2..0.8).contains(&p.1)), "{far:?}");

    // A part of the Texture Set near the seam composites to what the whole does.
    let (f, ev, _, _) = step_under(SEAM_COLUMN + step, false, blur);
    let set = &f.project.texture_sets[0];
    let whole = ev.composite(set, Channel::Roughness);
    for rect in [
        DirtyRect {
            x0: 50,
            y0: 50,
            x1: 62,
            y1: 70,
        },
        DirtyRect {
            x0: 84,
            y0: 36,
            x1: 100,
            y1: 44,
        },
    ] {
        let part = ev.composite_rect(set, Channel::Roughness, rect);
        for y in rect.y0..rect.y1 {
            for x in rect.x0..rect.x1 {
                let k = ((y - rect.y0) * (rect.x1 - rect.x0) + x - rect.x0) as usize;
                let i = (y * 128 + x) as usize;
                assert!(
                    (part[k].x - whole[i].x).abs() < 1e-5,
                    "({x}, {y}) of {rect:?}"
                );
            }
        }
    }
}

#[test]
fn emboss_and_mask_blurs_read_across_uv_seams() {
    // An emboss lit from +u, 8 texels long, over a step down 6.1 texels past the seam: the left
    // island's last column reads the low side across the seam.
    let emboss = FilterKind::Emboss {
        radius: 8.0 / 128.0,
        angle: 0.0,
        strength: 1.0,
    };
    let (f, ev, left, _) = step_under(SEAM_COLUMN + 6.1, false, Some(emboss));
    let out = ev.composite(&f.project.texture_sets[0], Channel::Roughness);
    let columns = profile(&ev, &out, left, false, 45..83);
    let (last, inside) = (columns[columns.len() - 1], columns[columns.len() - 12]);
    assert!(
        last.1 < 0.1,
        "dark towards the step across the seam: {last:?}"
    );
    assert!((inside.1 - 0.5).abs() < 1e-4, "flat further in: {inside:?}");

    // A mask's blur takes its samples across the seam too.
    let (f, ev, left, _) = seam_plane(|p| {
        let mut layers = step_stack(
            p,
            Channel::Roughness,
            [0.0; 4],
            [1.0; 4],
            [1.0, 0.0, 0.0],
            (SEAM_COLUMN + 6.1 - 6.4) / 102.4,
        );
        let mut blur = MaskEffect::blur(LayerId(p.allocate_id()));
        blur.kind = MaskEffectKind::Blur { radius: 0.1 };
        layers[1].mask.as_mut().expect("mask").effects.push(blur);
        layers
    });
    let out = ev.composite(&f.project.texture_sets[0], Channel::Roughness);
    let columns = profile(&ev, &out, left, false, 45..83);
    let (last, inside) = (columns[columns.len() - 1], columns[columns.len() - 20]);
    assert!(last.1 < 0.95, "samples across the seam: {last:?}");
    assert!(inside.1 > 0.9999, "{inside:?}");
}

#[test]
fn hard_edges_do_not_divide_uv_islands() {
    // A plane of two squares with one UV layout, their shared vertices split (as an importer
    // splits them at a hard edge): one island, and no seam.
    let mut scene = fixtures::split_seam_plane(1);
    let object = &mut scene.objects[0];
    // Both squares side by side in UV space, as they are in 3D.
    object.uv_sets[0] = object
        .positions
        .iter()
        .map(|p| glam::Vec2::new(0.5 + 0.4 * p.x, 0.7 - 0.4 * p.y))
        .collect();
    let f = fixture(scene, 64);
    let set = &f.project.texture_sets[0];
    let ev = SetEvaluator::new(&f.surface, set, 0);
    let islands = ev.islands();
    let (a, b) = (islands[32 * 64 + 16], islands[32 * 64 + 40]);
    assert!(a != 0 && a == b, "{a} {b}");
    assert!(ev.seams().is_empty());
}

/// Filters read what is around a texel on the surface, not in the texture: on the cube, a face
/// that is all one value keeps it under a wide blur although the faces beside it in the
/// texture differ, as long as the faces around it on the cube agree near the shared edges.
#[test]
fn neighbourhood_filters_read_the_surface_not_the_texture() {
    let mut f = fixture(fixtures::cube(1), 64);
    f.project.texture_sets[0].layers =
        edge_stack(&mut f.project, Channel::Roughness, [0.0; 4], [1.0; 4]);
    let (ev, sharp) = evaluate(&f);
    let islands = ev.islands().clone();
    let valid = |i: usize| ev.attributes().valid[i] && islands[i] != 0;
    // Islands whose texels are all one value (the +-X faces) ...
    let mut uniform = std::collections::HashMap::<u16, Option<f32>>::new();
    for i in (0..sharp.len()).filter(|&i| valid(i)) {
        let e = uniform.entry(islands[i]).or_insert(Some(sharp[i].x));
        if e.is_some_and(|v| (v - sharp[i].x).abs() > 1e-6) {
            *e = None;
        }
    }
    let flat: Vec<u16> = uniform
        .iter()
        .filter(|(_, v)| v.is_some())
        .map(|(k, _)| *k)
        .collect();
    assert!(uniform.len() >= 3 && flat.len() >= 2, "{uniform:?}");
    // ... keep it under a blur and a high pass, although their texture-space neighbours (other
    // faces) differ. (Nearly: the far corners of a blur's square of taps reach round a corner
    // of the cube to where the faces beside it change.)
    for (kind, expect) in [
        (FilterKind::Blur { radius: 0.05 }, None),
        (FilterKind::HighPass { radius: 0.05 }, Some(0.5)),
    ] {
        let mut set = f.project.texture_sets[0].clone();
        set.layers
            .push(filter_layer(&mut f.project, kind, &[Channel::Roughness]));
        let out = ev.composite(&set, Channel::Roughness);
        for i in (0..out.len()).filter(|&i| valid(i) && flat.contains(&islands[i])) {
            let want = expect.unwrap_or(sharp[i].x);
            assert!(
                (out[i].x - want).abs() < 0.02,
                "{kind:?}: {} at {i}, want {want}",
                out[i].x
            );
        }
    }
}

#[test]
fn new_filter_kinds_shape_flat_and_edged_stacks() {
    let mut f = fixture(fixtures::cube(1), 32);
    let set_with = |f: &mut Fixture, layers: Vec<Layer>, kind: FilterKind, ch: Channel| {
        let filter = filter_layer(&mut f.project, kind, &[ch]);
        let mut set = f.project.texture_sets[0].clone();
        set.layers = layers;
        set.layers.push(filter);
        set
    };
    let set = f.project.texture_sets[0].clone();
    let ev_of = |f: &Fixture| {
        let mut ev = SetEvaluator::new(&f.surface, &set, 0);
        ev.sync(&f.surface, &f.bvh, &set);
        ev
    };
    let ev = ev_of(&f);
    let texels: Vec<usize> = (0..ev.attributes().valid.len())
        .filter(|&i| ev.attributes().valid[i])
        .collect();
    // Emboss and high pass of a flat stack are mid-grey.
    for kind in [
        FilterKind::Emboss {
            radius: 0.01,
            angle: 0.125,
            strength: 2.0,
        },
        FilterKind::HighPass { radius: 0.02 },
    ] {
        let flat = vec![fill(&mut f.project, "Flat", 0.3)];
        let s = set_with(&mut f, flat, kind, Channel::Roughness);
        let out = ev.composite(&s, Channel::Roughness);
        assert!(
            texels.iter().all(|&i| (out[i].x - 0.5).abs() < 1e-4),
            "{kind:?}"
        );
    }
    // A gradient map picks its first stop for black and its last for white.
    let stops = [
        [0.0, 0.1, 0.2, 0.3],
        [1.0, 0.9, 0.8, 0.7],
        [0.0; 4],
        [0.0; 4],
    ];
    for (grey, want) in [(0.0, stops[0]), (1.0, stops[1])] {
        let mut v = ChannelValues::new();
        v.insert(Channel::BaseColor, [grey, grey, grey, 1.0]);
        let base = Layer::fill(LayerId(f.project.allocate_id()), "Grey", v);
        let s = set_with(
            &mut f,
            vec![base],
            FilterKind::GradientMap { stops, count: 2 },
            Channel::BaseColor,
        );
        let out = ev.composite(&s, Channel::BaseColor);
        let want = Vec3::new(want[1], want[2], want[3]);
        assert!(
            texels
                .iter()
                .all(|&i| (out[i].truncate() - want).abs().max_element() < 1e-3),
            "grey {grey}: {} want {want}",
            out[texels[0]]
        );
    }
    // Height to normal leaves the normals of flat height alone and tilts them at a height edge.
    let normals_with = |f: &mut Fixture, layers: Vec<Layer>, filter: bool| {
        let mut set = f.project.texture_sets[0].clone();
        set.layers = layers;
        if filter {
            set.layers.push(filter_layer(
                &mut f.project,
                FilterKind::HeightToNormal { strength: 4.0 },
                &[Channel::Normal],
            ));
        }
        ev.composite(&set, Channel::Normal)
    };
    let flat = edge_stack(&mut f.project, Channel::Height, [0.2; 4], [0.2; 4]);
    let (a, b) = (
        normals_with(&mut f, flat.clone(), false),
        normals_with(&mut f, flat, true),
    );
    assert!(
        texels
            .iter()
            .all(|&i| (a[i] - b[i]).abs().max_element() < 1e-5)
    );
    let edged = edge_stack(&mut f.project, Channel::Height, [-0.5; 4], [0.5; 4]);
    let (a, b) = (
        normals_with(&mut f, edged.clone(), false),
        normals_with(&mut f, edged, true),
    );
    let tilted = texels
        .iter()
        .filter(|&&i| (a[i] - b[i]).abs().max_element() > 0.05)
        .count();
    assert!(tilted > 10, "{tilted} normals tilted at the edge");
    // A bevel lowers raised height near its edge (towards the threshold, never below it) and
    // leaves the rest: the low side, and raised faces with no edge in their island.
    let edged = edge_stack(&mut f.project, Channel::Height, [-0.5; 4], [0.5; 4]);
    let plain = {
        let mut s = f.project.texture_sets[0].clone();
        s.layers = edged.clone();
        ev.composite(&s, Channel::Height)
    };
    let s = set_with(
        &mut f,
        edged,
        FilterKind::Bevel {
            width: 0.05,
            threshold: 0.0,
        },
        Channel::Height,
    );
    let out = ev.composite(&s, Channel::Height);
    let mut lowered = 0;
    for &i in &texels {
        let (p, o) = (plain[i].x, out[i].x);
        if p <= 0.0 {
            assert!((o - p).abs() < 1e-5, "low side unchanged: {p} -> {o}");
        } else {
            assert!(
                (-1e-5..=p + 1e-5).contains(&o),
                "raised side stays between: {p} -> {o}"
            );
            lowered += (o < p - 0.05) as usize;
        }
    }
    assert!(lowered > 10, "{lowered} texels bevelled");
}

#[test]
fn filters_change_only_their_channels_and_follow_opacity_and_mask() {
    let mut f = fixture(fixtures::cube(1), 32);
    let mut v = ChannelValues::new();
    v.insert(Channel::Roughness, [0.4; 4]);
    v.insert(Channel::Metallic, [0.4; 4]);
    let base = Layer::fill(LayerId(f.project.allocate_id()), "Base", v);
    let mut levels = filter_layer(
        &mut f.project,
        FilterKind::Levels {
            low: 0.2,
            high: 0.6,
            gamma: 1.0,
        },
        &[Channel::Roughness],
    );
    levels.props.opacity = 0.5;
    f.project.texture_sets[0].layers = vec![base, levels.clone()];
    let (ev, rough) = evaluate(&f);
    let metal = ev.composite(&f.project.texture_sets[0], Channel::Metallic);
    // Levels maps 0.4 to 0.5; at 50 % opacity the result is 0.45. Metallic is untouched.
    assert!((mean_where(&ev, &rough, |_| true) - 0.45).abs() < 1e-4);
    assert!((mean_where(&ev, &metal, |_| true) - 0.4).abs() < 1e-4);
    // A black mask hides the filter.
    levels.mask = Some(Mask::new(MaskBase::Black));
    f.project.texture_sets[0].layers[1] = levels;
    let (ev, rough) = evaluate(&f);
    assert!((mean_where(&ev, &rough, |_| true) - 0.4).abs() < 1e-4);
}

#[test]
fn color_correction_shifts_hue_and_brightness() {
    let mut f = fixture(fixtures::cube(1), 16);
    let mut v = ChannelValues::new();
    v.insert(Channel::BaseColor, [0.8, 0.05, 0.05, 1.0]);
    v.insert(Channel::Roughness, [0.5; 4]);
    let base = Layer::fill(LayerId(f.project.allocate_id()), "Red", v);
    let correct = filter_layer(
        &mut f.project,
        FilterKind::ColorCorrection {
            hue: 1.0 / 3.0,
            saturation: 1.0,
            brightness: 0.1,
            contrast: 1.0,
        },
        &[Channel::BaseColor, Channel::Roughness],
    );
    f.project.texture_sets[0].layers = vec![base, correct];
    let (ev, rough) = evaluate(&f);
    let color = ev.composite(&f.project.texture_sets[0], Channel::BaseColor);
    let i = (0..color.len())
        .find(|&i| ev.attributes().valid[i])
        .expect("texel");
    let c = color[i];
    assert!(c.y > c.x && c.y > c.z, "red turns green: {c}");
    assert!(
        (rough[i].x - 0.6).abs() < 1e-4,
        "brightness lifts roughness: {}",
        rough[i].x
    );
}

#[test]
fn stack_anchors_read_the_running_result_inside_groups() {
    let mut f = fixture(fixtures::cube(1), 16);
    let base = fill(&mut f.project, "Base", 0.2);
    let inner = fill(&mut f.project, "Inner", 0.8);
    let inner_id = inner.id;
    let mut group = Layer::group(LayerId(f.project.allocate_id()), "G", vec![inner]);
    group.props.opacity = 0.5;
    let group_id = group.id;
    let mut top = fill(&mut f.project, "Top", 1.0);
    let anchor = |p: &mut Project, layer| {
        MaskEffect::stack_anchor(LayerId(p.allocate_id()), layer, Channel::Roughness)
    };
    // Inside the group the result is 0.8 (the group's opacity applies where it ends); above
    // it, 0.5.
    top.mask = Some(Mask {
        effects: vec![anchor(&mut f.project, inner_id)],
        ..Mask::new(MaskBase::Black)
    });
    f.project.texture_sets[0].layers = vec![base, group, top.clone()];
    let (ev, out) = evaluate(&f);
    // Below the top: 0.5; the top (1.0) shows at 80 %: 0.5 + 0.5 * 0.8 = 0.9.
    assert!((mean_where(&ev, &out, |_| true) - 0.9).abs() < 1e-4);
    if let Some(m) = &mut top.mask {
        m.effects = vec![anchor(&mut f.project, group_id)];
    }
    f.project.texture_sets[0].layers[2] = top;
    let (ev, out) = evaluate(&f);
    // At 50 %: 0.5 + 0.5 * 0.5 = 0.75.
    assert!((mean_where(&ev, &out, |_| true) - 0.75).abs() < 1e-4);
    let set = &f.project.texture_sets[0];
    let mask = ev.mask_values(set, &set.layers[2]).expect("mask values");
    let i = (0..mask.len())
        .find(|&i| ev.attributes().valid[i])
        .expect("texel");
    assert!((mask[i] - 0.5).abs() < 1e-4);
}

/// Wide blurs average every texel of their lattice cells (level by level), not a sample of
/// them: a pattern finer than a cell blurs to its mean, whatever its phase.
#[test]
fn wide_blurs_average_every_texel_of_their_cells() {
    // (resolution, blur radius in texels, the pattern's period, the phase that is 1): cells 6
    // texels wide, from cells of 3; and cells 16 wide, from cells of 4. A sample of four
    // columns of a cell would see only zeros of the first pattern and only ones of the second.
    for (res, r, period, phase) in [(512u32, 48.0f32, 3u32, 1u32), (1024, 128.0, 4, 2)] {
        let g = filter::field_spacing(r);
        assert_eq!(g % period, 0, "whole periods in a cell");
        assert!(filter::field_levels(g).len() > 1);
        assert!(
            filter::cell_samples(g).all(|o| (o % period == phase) == (period == 4)),
            "the pattern defeats a sample of the cell"
        );
        let f = fixture(fixtures::split_seam_plane(8), res);
        let set = &f.project.texture_sets[0];
        let mut ev = SetEvaluator::new(&f.surface, set, 0);
        ev.sync(&f.surface, &f.bvh, set);
        let full = ev.full_rect();
        let values: Vec<Vec4> = (0..res * res)
            .map(|i| Vec4::splat(f32::from((i % res) % period == phase)))
            .collect();
        let none = Remote {
            rect: DirtyRect::EMPTY,
            values: Vec::new(),
        };
        let out = ev.blurred(&values, full, r / res as f32, &|v| v, &none);
        // Well inside the left island (columns 0.05 to 0.45 of the texture, rows 0.3 to 0.7),
        // where the blur reads whole cells of the island only.
        let margin = (r * 1.2) as u32 + 2 * g;
        let (x0, x1) = (res / 20 + margin, res * 9 / 20 - margin);
        assert!(x1 > x0 + 8, "{x0} {x1}");
        for y in (res * 2 / 5..res * 3 / 5).step_by(7) {
            for x in x0..x1 {
                let v = out[(y * res + x) as usize].x;
                assert!(
                    (v - 1.0 / period as f32).abs() < 1e-4,
                    "{res}: {v} at ({x}, {y}), want 1/{period}"
                );
            }
        }
    }
}

/// Normal to height gives back the height that height to normal made the normals from.
#[test]
fn normal_to_height_undoes_height_to_normal() {
    // A bar of height 1 across the left island of the split-seam plane: up over columns 28 to
    // 32, down over 40 to 44 (masks fall from 1 to 0 along x).
    let ramp = |p: &mut Project, value: f32, from: f32, to: f32| {
        let mut values = ChannelValues::new();
        values.insert(Channel::Height, [value; 4]);
        let mut layer = Layer::fill(LayerId(p.allocate_id()), "Height", values);
        layer.mask = Some(Mask {
            effects: vec![MaskEffect::generator(
                LayerId(p.allocate_id()),
                Generator::Gradient(cadmium_procedural::Gradient {
                    start: (from - 6.4) / 102.4,
                    end: (to - 6.4) / 102.4,
                    direction: [1.0, 0.0, 0.0],
                    breakup: Breakup {
                        amount: 0.0,
                        ..Default::default()
                    },
                }),
            )],
            ..Mask::new(MaskBase::Black)
        });
        layer
    };
    let (f, ev, left, _) = seam_plane(|p| {
        vec![
            ramp(p, 1.0, 40.0, 44.0),
            ramp(p, 0.0, 28.0, 32.0),
            filter_layer(
                p,
                FilterKind::HeightToNormal { strength: 1.0 },
                &[Channel::Normal],
            ),
        ]
    });
    let set = &f.project.texture_sets[0];
    let bar = profile(
        &ev,
        &ev.composite(set, Channel::Height),
        left,
        false,
        50..80,
    );
    let at = |p: &[(f32, f32)], column: f32| read(p, column);
    assert!(at(&bar, 20.5) < 0.01 && at(&bar, 36.5) > 0.99 && at(&bar, 50.5) < 0.01);
    // The normals lean on the two slopes (and nowhere else)...
    let normals = ev.composite(set, Channel::Normal);
    let lean = |column: u32| normals[(64 * 128 + column) as usize].x;
    assert!(
        lean(30) < -0.05 && lean(42) > 0.05 && lean(36).abs() < 1e-4,
        "{} {}",
        lean(30),
        lean(42)
    );
    // ...and from them alone the bar comes back: the same shape, standing about as high over
    // what is beside it. (The level of the whole, like every shape larger than the radius, is
    // not in the normals within reach: the result is centred on zero.)
    let mut again = set.clone();
    again.layers.push(filter_layer(
        &mut f.project.clone(),
        FilterKind::NormalToHeight {
            strength: 1.0,
            radius: 0.1,
        },
        &[Channel::Height],
    ));
    let back = profile(
        &ev,
        &ev.composite(&again, Channel::Height),
        left,
        false,
        50..80,
    );
    let (peak, low, far) = (at(&back, 36.5), at(&back, 22.5), at(&back, 52.5));
    assert!(peak > 0.3 && peak < 1.0, "the bar: {peak} ({back:?})");
    assert!(peak - low > 0.6 && peak - far > 0.6, "{low} {peak} {far}");
    assert!(peak - low < 1.2, "{low} {peak}");
    let columns: Vec<f32> = (18..54).map(|c| c as f32 + 0.5).collect();
    let mean =
        |p: &[(f32, f32)]| columns.iter().map(|&c| at(p, c)).sum::<f32>() / columns.len() as f32;
    let (ma, mb) = (mean(&bar), mean(&back));
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for &c in &columns {
        let (a, b) = (at(&bar, c) - ma, at(&back, c) - mb);
        ab += a * b;
        aa += a * a;
        bb += b * b;
    }
    let correlation = ab / (aa * bb).sqrt();
    assert!(
        correlation > 0.9,
        "the same shape: {correlation} ({back:?})"
    );
    // A flat stack has no height in its normals.
    let (f, ev, left, _) = seam_plane(|p| {
        vec![filter_layer(
            p,
            FilterKind::NormalToHeight {
                strength: 2.0,
                radius: 0.05,
            },
            &[Channel::Height],
        )]
    });
    let flat = profile(
        &ev,
        &ev.composite(&f.project.texture_sets[0], Channel::Height),
        left,
        false,
        50..80,
    );
    assert!(flat.iter().all(|p| p.1.abs() < 1e-5), "{flat:?}");
}
