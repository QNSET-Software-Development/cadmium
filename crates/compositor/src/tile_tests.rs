//! Tiled materials: that their weights are how much of the result is theirs, and that one repeat by
//! itself is what the Texture Set shows of them.

use super::graph_tests::{RES, Scene};
use super::*;
use crate::tiles::{Texels, Tile, Tiled, draw};
use cadmium_document::{FillTextures, Layer, LayerProps, MaskBase, MaskEffect, TiledMaterial};
use cadmium_graph::GraphUse;
use cadmium_mesh::fixtures;
use cadmium_painting::{
    BuiltinAlpha, ChannelValues, SurfaceTexture, TexturePlacement, TextureProjection, TextureSource,
};

/// The Texture Set as evaluators see it, and one of them.
fn evaluator(s: &Scene, images: ImageLibrary) -> (TextureSet, SetEvaluator) {
    let resolved = s.project.resolved(0);
    let set = resolved.unwrap_or_else(|| s.project.texture_sets[0].clone());
    let mut ev = SetEvaluator::new(&s.surface, &set, 0);
    ev.set_images(Arc::new(images));
    ev.sync(&s.surface, &s.bvh, &set);
    (set, ev)
}

fn whole() -> DirtyRect {
    DirtyRect {
        x0: 0,
        y0: 0,
        x1: RES,
        y1: RES,
    }
}

fn shares(ev: &SetEvaluator, set: &TextureSet) -> (Vec<Tiled>, Vec<[f32; tiles::MAX_TILED]>) {
    let tiled = ev.tiled(set);
    let weights = ev.tile_weights(set, &tiled, whole());
    (tiled, weights)
}

fn masked(kind: Generator) -> Mask {
    let mut mask = Mask::new(MaskBase::Black);
    mask.effects.push(MaskEffect::generator(LayerId(900), kind));
    mask
}

#[test]
fn a_weight_is_how_much_of_the_result_is_the_materials() {
    // Something of its own below, two tiled materials, one in a group that shows part of it, and
    // things above them: over one channel only, half over both, and a filter.
    let mut s = Scene::new(fixtures::split_seam_plane(4));
    const ROUGH: Channel = Channel::Roughness;
    s.fill(&[(ROUGH, 0.5), (Channel::Metallic, 0.1)], None);
    let a = s.fill(&[(ROUGH, 0.2)], None);
    let b = s.fill(&[(ROUGH, 0.9)], None);
    let over = s.fill(&[(ROUGH, 0.4)], None);
    let other = s.fill(&[(Channel::Metallic, 1.0)], None);
    for id in [a, b] {
        s.layer(id).tiled = Some(TiledMaterial::default());
    }
    s.layer(a).props.opacity = 0.8;
    s.layer(a).mask = Some(masked(Generator::Noise(Default::default())));
    s.layer(b).mask = Some(masked(Generator::Cellular(Default::default())));
    s.layer(over).props.opacity = 0.5;
    s.layer(over).mask = Some(masked(Generator::Noise(cadmium_procedural::NoiseMask {
        seed: 7,
        ..Default::default()
    })));
    // b goes into a group of its own opacity.
    let layers = &mut s.project.texture_sets[0].layers;
    let inner = layers.remove(2);
    let group = Layer {
        props: LayerProps {
            opacity: 0.6,
            ..LayerProps::new("Group")
        },
        content: LayerContent::Group {
            children: vec![inner],
        },
        ..Layer::fill(LayerId(901), "Group", ChannelValues::new())
    };
    layers.insert(2, group);

    let (set, ev) = evaluator(&s, Default::default());
    let (tiled, weights) = shares(&ev, &set);
    assert_eq!(
        tiled.iter().map(|t| t.layer).collect::<Vec<_>>(),
        [a, b],
        "from the bottom"
    );
    assert_eq!(tiled[0].channels, [ROUGH]);
    // Every step of a material's value moves the result by its weight.
    let before = ev.composite(&set, ROUGH);
    for (t, id) in [a, b].into_iter().enumerate() {
        let mut changed = Scene {
            surface: s.surface.clone(),
            bvh: Bvh::build(&[]),
            project: s.project.clone(),
        };
        let LayerContent::Fill { values, .. } = &mut changed.layer(id).content else {
            panic!("a fill");
        };
        let old = values[&ROUGH][0];
        values.insert(ROUGH, [0.5; 4]);
        let (set, ev) = evaluator(&changed, Default::default());
        let after = ev.composite(&set, ROUGH);
        let mut seen = (1f32, 0f32);
        for (i, w) in weights.iter().enumerate() {
            let moved = (after[i].x - before[i].x) / (0.5 - old);
            assert!(
                (moved - w[t]).abs() < 1e-3,
                "{t} at {i}: {moved} and {}",
                w[t]
            );
            seen = (seen.0.min(w[t]), seen.1.max(w[t]));
        }
        assert!(seen.0 < 0.1 && seen.1 > 0.3, "they differ: {seen:?}");
    }
    assert!(weights.iter().all(|w| w.iter().sum::<f32>() <= 1.0 + 1e-5));

    // What covers another channel only takes nothing away; what covers one of theirs, all.
    let hide = |s: &mut Scene, id, on: bool| s.layer(id).props.visible = on;
    hide(&mut s, other, false);
    let (set, ev) = evaluator(&s, Default::default());
    assert_eq!(shares(&ev, &set).1, weights);
    s.fill(&[(ROUGH, 0.0)], None);
    let (set, ev) = evaluator(&s, Default::default());
    let covered = shares(&ev, &set).1;
    assert!(covered.iter().all(|w| w.iter().all(|w| w.abs() < 1e-6)));
    // A group that is blended another way shows something else than the materials in it.
    let ids = |s: &Scene| -> Vec<LayerId> {
        let (set, ev) = evaluator(s, Default::default());
        shares(&ev, &set).0.iter().map(|t| t.layer).collect()
    };
    for (blend, wanted) in [
        (BlendMode::Isolated, vec![a, b]),
        (BlendMode::Multiply, vec![a]),
        (BlendMode::Normal, vec![a, b]),
    ] {
        s.layer(LayerId(901)).props.blend = blend;
        assert_eq!(ids(&s), wanted, "{blend:?}");
    }
    // Hidden, or laid so that it does not repeat, it is no tiled material.
    hide(&mut s, b, false);
    s.layer(a).props.blend = BlendMode::Multiply;
    assert!(s.layer(a).tiling_problem().is_some());
    let (set, ev) = evaluator(&s, Default::default());
    assert!(shares(&ev, &set).0.is_empty());
}

/// The largest and the mean difference between what the Texture Set shows of its one layer and what
/// `tile` has there.
fn off(set: &TextureSet, ev: &SetEvaluator, t: &Tiled, tile: &Tile, c: Channel) -> (f32, f32) {
    let shown = ev.composite(set, c);
    let texels = &tile.values[&c];
    let side = tile.size as f32;
    let (mut most, mut sum) = (0f32, 0f32);
    for (i, v) in shown.iter().enumerate() {
        // Between the tile's texels, as a shader reads it.
        let at = t.lie.at(ev.texture_point(i).uv);
        let (x, y) = (at.x * side - 0.5, (1.0 - at.y) * side - 0.5);
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let texel = |dx: i64, dy: i64| {
            let n = tile.size as i64;
            let x = (x.floor() as i64 + dx).rem_euclid(n);
            let y = (y.floor() as i64 + dy).rem_euclid(n);
            texels.at((y * n + x) as usize)
        };
        let mut read = texel(0, 0)
            .lerp(texel(1, 0), fx)
            .lerp(texel(0, 1).lerp(texel(1, 1), fx), fy);
        if c == Channel::Normal {
            let [r, u] = [t.lie.right, t.lie.up];
            read = finish(
                Vec4::new(
                    r.x * read.x + u.x * read.y,
                    r.y * read.x + u.y * read.y,
                    read.z,
                    0.0,
                ),
                c,
            );
        }
        let d = (*v - read).truncate().abs().max_element();
        most = most.max(d);
        sum += d;
    }
    (most, sum / shown.len() as f32)
}

/// A picture that goes up and down once each way: smooth, so that reading between its texels makes
/// no difference to speak of.
fn waves() -> (ImageLibrary, cadmium_painting::ResourceId) {
    let texel = |i: u32| {
        let (x, y) = ((i % 32) as f32 / 32.0, (i / 32) as f32 / 32.0);
        let wave = |v: f32| ((v * std::f32::consts::TAU).sin() * 60.0 + 128.0) as u8;
        [wave(x), wave(y), wave(x + y), 255]
    };
    let mut images = ImageLibrary::default();
    let id = cadmium_painting::ResourceId(5);
    let picture = cadmium_painting::RgbaImage {
        width: 32,
        height: 32,
        data: (0..1024).flat_map(texel).collect(),
    };
    images.insert(id, picture);
    (images, id)
}

#[test]
fn a_tile_is_what_the_texture_set_shows_of_the_material() {
    let (images, id) = waves();
    let placements = [
        TexturePlacement {
            size: 0.5,
            ..Default::default()
        },
        TexturePlacement {
            size: 0.4,
            rotation_deg: 30.0,
            offset: [0.1, 0.35],
            stretch: 1.6,
            ..Default::default()
        },
    ];
    for placement in placements {
        let mut s = Scene::new(fixtures::split_seam_plane(4));
        let fill = s.fill(&[(Channel::Metallic, 0.7)], None);
        let LayerContent::Fill { textures, .. } = &mut s.layer(fill).content else {
            panic!("a fill");
        };
        let picture = SurfaceTexture::new(TextureSource::Image(id));
        *textures = Some(Box::new(FillTextures {
            channels: [(Channel::BaseColor, picture), (Channel::Normal, picture)].into(),
            placement,
            ..Default::default()
        }));
        s.layer(fill).tiled = Some(TiledMaterial { size: 128 });
        assert_eq!(s.layer(fill).tiling_problem(), None);
        let (set, ev) = evaluator(&s, images.clone());
        let (tiled, weights) = shares(&ev, &set);
        assert!(weights.iter().all(|w| (w[0] - 1.0).abs() < 1e-6));
        let layer = set.layer(fill).expect("there");
        let tile = draw(layer, &ev.images, &ev.texture_context(), 128);
        assert_eq!(tile.values.len(), 3);
        // By itself on the Texture Set it is what the Texture Set shows, as it covers all of it.
        for c in [Channel::BaseColor, Channel::Normal] {
            assert_eq!(
                ev.tile_alone(&set, layer, c, whole()),
                ev.composite(&set, c)
            );
        }
        for c in [Channel::BaseColor, Channel::Normal, Channel::Metallic] {
            let (most, mean) = off(&set, &ev, &tiled[0], &tile, c);
            assert!(
                most < 0.06 && mean < 0.012,
                "{c:?} {placement:?}: {most} {mean}"
            );
        }
    }

    // A graph, and one that cannot be tiled: it looks at the model.
    let presets = cadmium_graph::presets();
    for (name, tiles) in [("Marble", true), ("Rusted Iron", true), ("Hologram", false)] {
        let Some(p) = presets.iter().find(|p| p.graph.name == name) else {
            assert!(!tiles, "{name} is there");
            continue;
        };
        let mut s = Scene::new(fixtures::split_seam_plane(4));
        let mut g = p.graph.clone();
        g.id = cadmium_graph::GraphId(s.project.allocate_id());
        let id = g.id;
        s.project.graphs.push(g);
        let fill = s.fill(&[], Some(id));
        let LayerContent::Fill {
            textures: Some(t), ..
        } = &mut s.layer(fill).content
        else {
            panic!("a fill");
        };
        t.graph = Some(Box::new(GraphUse::new(id)));
        t.placement.size = 1.0;
        s.layer(fill).tiled = Some(TiledMaterial { size: 128 });
        let (set, ev) = evaluator(&s, Default::default());
        let (tiled, _) = shares(&ev, &set);
        let looks = s
            .project
            .tiling_problem(s.project.texture_sets[0].layer(fill).expect("there"));
        assert_eq!(tiled.is_empty(), looks.is_some(), "{name}");
        let Some(t) = tiled.first() else { continue };
        // (Drawn as large as it lies there, texel for texel.)
        let tile = draw(
            set.layer(fill).expect("there"),
            &ev.images,
            &ev.texture_context(),
            RES,
        );
        let (most, mean) = off(&set, &ev, t, &tile, Channel::BaseColor);
        assert!(most < 0.02 && mean < 0.002, "{name}: {most} {mean}");
    }
}

#[test]
fn relief_is_as_steep_on_a_tile_as_on_the_texture_set() {
    let (images, wave) = waves();
    let sources = [
        TextureSource::Builtin(BuiltinAlpha::Leather),
        TextureSource::Image(wave),
    ];
    for source in sources {
        let mut s = Scene::new(fixtures::split_seam_plane(4));
        let fill = s.fill(&[], None);
        let LayerContent::Fill { textures, .. } = &mut s.layer(fill).content else {
            panic!("a fill");
        };
        let mut picture = SurfaceTexture::new(source);
        picture.component = cadmium_painting::Component::Red;
        *textures = Some(Box::new(FillTextures {
            channels: [(Channel::Height, picture)].into(),
            placement: TexturePlacement {
                projection: TextureProjection::Uv,
                size: 1.0,
                rotation_deg: 90.0,
                ..Default::default()
            },
            ..Default::default()
        }));
        s.layer(fill).tiled = Some(TiledMaterial { size: 128 });
        let (set, ev) = evaluator(&s, images.clone());
        let (tiled, _) = shares(&ev, &set);
        let layer = set.layer(fill).expect("there");
        let steepest = |n: &[Vec3]| {
            let slopes = n.iter().map(|n| n.truncate().length() / n.z);
            slopes.fold(0.0, f32::max)
        };
        let normals = |size| {
            let tile = draw(layer, &ev.images, &ev.texture_context(), size);
            let n = tile.normals(&tiled[0].lie, set.height_scale).expect("some");
            (tile, n)
        };
        // As large as it lies there: the same slopes, but for the edges, where a tile goes on.
        let (mut tile, there) = normals(RES);
        tile.values
            .insert(Channel::Normal, Texels::Colors(there.clone()));
        let (_, mean) = off(&set, &ev, &tiled[0], &tile, Channel::Normal);
        assert!(steepest(&there) > 0.01, "there are slopes");
        assert!(
            mean < 0.12 * steepest(&there),
            "{mean} {}",
            steepest(&there)
        );
        // With more texels it has more detail, and is no steeper for that.
        if source == TextureSource::Image(wave) {
            let more = steepest(&normals(4 * RES).1) / steepest(&there);
            assert!((more - 1.0).abs() < 0.15, "{more}");
        }
    }
}
