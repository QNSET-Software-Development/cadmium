//! Tests of what layers do beside their content: opacity and blending per channel, limits to parts
//! of the model, and what a flattened copy of them holds.

use super::*;
use cadmium_document::{
    ChannelMix, LayerFilter, LayerParts, MaskBase, MaskEffect, MeshSource, Project,
};
use cadmium_mesh::fixtures;
use cadmium_painting::ChannelValues;

struct Fixture {
    surface: SurfaceMesh,
    bvh: Bvh,
    project: Project,
}

fn fixture(scene: cadmium_mesh::Scene, res: u32) -> Fixture {
    let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv");
    let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
        .map(|t| surface.triangle_positions(t))
        .collect();
    let mesh = MeshSource {
        path: "fixture".into(),
        sha256: String::new(),
        uv_set: 0,
        embed: true,
        fold_uvs: false,
        cut_uvs: false,
    };
    let project = Project::new(
        mesh,
        scene.objects.iter().map(|o| o.path.clone()),
        scene.materials.iter().map(|m| m.name.clone()),
        [res, res],
    );
    Fixture {
        bvh: Bvh::build(&tris),
        surface,
        project,
    }
}

impl Fixture {
    fn fill(&mut self, values: &[(Channel, [f32; 4])]) -> Layer {
        let values: ChannelValues = values.iter().copied().collect();
        Layer::fill(LayerId(self.project.allocate_id()), "Fill", values)
    }

    fn set(&mut self, layers: Vec<Layer>) -> TextureSet {
        let mut set = self.project.texture_sets[0].clone();
        set.layers = layers;
        set.height_scale = 0.0;
        set
    }

    fn evaluator(&self, set: &TextureSet) -> SetEvaluator {
        let mut ev = SetEvaluator::new(&self.surface, set, 0);
        ev.set_objects(Arc::new(vec!["left".into(), "right".into()]));
        ev.sync(&self.surface, &self.bvh, set);
        ev
    }
}

const ROUGH: Channel = Channel::Roughness;
const METAL: Channel = Channel::Metallic;

#[test]
fn a_channel_can_have_its_own_opacity_and_blending() {
    let mut f = fixture(fixtures::split_seam_plane(2), 16);
    let base = f.fill(&[(ROUGH, [0.8; 4]), (METAL, [0.8; 4])]);
    let mut top = f.fill(&[(ROUGH, [0.5; 4]), (METAL, [0.5; 4])]);
    top.props.opacity = 0.5;
    let own = ChannelMix {
        opacity: 0.5,
        blend: Some(BlendMode::Multiply),
        visible: true,
    };
    top.props.channels.insert(METAL, own);
    let set = f.set(vec![base.clone(), top.clone()]);
    let ev = f.evaluator(&set);
    let at = |set: &TextureSet, c| ev.composite(set, c)[0].x;
    assert!((at(&set, ROUGH) - 0.65).abs() < 1e-6);
    // 0.8 * 0.5 = 0.4, a quarter of the way from 0.8.
    assert!((at(&set, METAL) - 0.7).abs() < 1e-6);
    top.props.channels.insert(
        METAL,
        ChannelMix {
            visible: false,
            ..own
        },
    );
    let set = f.set(vec![base.clone(), top.clone()]);
    assert_eq!(at(&set, METAL), 0.8, "the channel is left alone");
    // A group fades what is in it channel by channel.
    let mut inner = f.fill(&[(ROUGH, [0.0; 4]), (METAL, [0.0; 4])]);
    inner.props.name = "Inner".into();
    let mut group = Layer::group(LayerId(90), "Group", vec![inner]);
    group.props.channels.insert(
        ROUGH,
        ChannelMix {
            opacity: 0.25,
            ..Default::default()
        },
    );
    group.props.channels.insert(
        METAL,
        ChannelMix {
            visible: false,
            ..Default::default()
        },
    );
    let set = f.set(vec![base, group]);
    assert!((at(&set, ROUGH) - 0.6).abs() < 1e-6);
    assert_eq!(at(&set, METAL), 0.8);
}

#[test]
fn a_layer_is_on_the_parts_it_is_limited_to() {
    let mut f = fixture(fixtures::cube(2), 64);
    // The faces towards +x are an object of their own.
    for t in 0..f.surface.triangles.len() {
        f.surface.triangle_object[t] = u32::from(f.surface.face_normal(t as u32).x > 0.5);
    }
    let base = f.fill(&[(ROUGH, [0.2; 4])]);
    let mut top = f.fill(&[(ROUGH, [0.9; 4])]);
    let mut parts = LayerParts {
        only: true,
        objects: ["right".to_owned()].into(),
        ..Default::default()
    };
    top.parts = Some(parts.clone());
    let set = f.set(vec![base.clone(), top.clone()]);
    let ev = f.evaluator(&set);
    let on_the_right = |set: &TextureSet, right: f32, left: f32| {
        let values = ev.composite(set, ROUGH);
        let mut seen = [0, 0];
        for (i, v) in values.iter().enumerate() {
            if ev.map().state(i as u32) != cadmium_painting::TexelState::Interior {
                continue;
            }
            let is = ev.attributes().normal(i).x > 0.5;
            seen[usize::from(is)] += 1;
            let want = if is { right } else { left };
            assert!((v.x - want).abs() < 1e-6, "texel {i}: {} for {want}", v.x);
        }
        assert!(seen[0] > 0 && seen[1] > 0);
    };
    on_the_right(&set, 0.9, 0.2);
    parts.only = false;
    top.parts = Some(parts.clone());
    on_the_right(&f.set(vec![base.clone(), top.clone()]), 0.2, 0.9);
    // Together with a mask, and for a group.
    let mut mask = Mask::new(MaskBase::Black);
    mask.effects.push(MaskEffect::fill(LayerId(91), 0.5));
    top.mask = Some(mask);
    on_the_right(&f.set(vec![base.clone(), top.clone()]), 0.2, 0.55);
    top.parts = None;
    let mut group = Layer::group(LayerId(92), "Group", vec![top]);
    parts.only = true;
    group.parts = Some(parts);
    on_the_right(&f.set(vec![base.clone(), group]), 0.55, 0.2);
    // The map is only kept while it is needed.
    let plain = f.set(vec![base]);
    let mut ev = f.evaluator(&set);
    assert!(ev.parts().is_some());
    ev.sync(&f.surface, &f.bvh, &plain);
    assert!(ev.parts().is_none());
}

#[test]
fn a_layer_is_on_the_tiles_it_is_limited_to() {
    let mut f = fixture(fixtures::udim_plane(2), 32);
    let base = f.fill(&[(ROUGH, [0.2; 4])]);
    let mut top = f.fill(&[(ROUGH, [0.9; 4])]);
    top.parts = Some(LayerParts {
        only: true,
        tiles: [1002].into(),
        ..Default::default()
    });
    let set = f.set(vec![base, top]);
    let ev = f.evaluator(&set);
    let layout = f.surface.udim_layout(0).expect("tiles").clone();
    let values = ev.composite(&set, ROUGH);
    let w = ev.map().width();
    for (k, tile) in layout.tiles.iter().enumerate() {
        let [x, y, tw, th] = ev.tile_cells()[k];
        let v = values[((y + th / 2) * w + x + tw / 2) as usize].x;
        let want = if *tile == 1002 { 0.9 } else { 0.2 };
        assert!((v - want).abs() < 1e-6, "tile {tile}: {v}");
    }
}

/// Whatever is flattened (blend modes, filters, masks, groups), what it is worth laid over the
/// layers below as Normal is what it was.
#[test]
fn what_layers_lay_over_others_is_worth_the_same_flattened() {
    let mut f = fixture(fixtures::split_seam_plane(4), 32);
    let all = |v: f32| {
        [
            (Channel::BaseColor, [v, v * 0.5, 1.0 - v, 1.0]),
            (ROUGH, [v; 4]),
            (Channel::Height, [v - 0.5; 4]),
        ]
    };
    let mut slanted = all(0.3).to_vec();
    slanted.push((Channel::Normal, [0.6, 0.0, 0.8, 1.0]));
    let base = f.fill(&slanted);
    let gradient = |id: u64| {
        let mut m = Mask::new(MaskBase::Black);
        let generator = Generator::Gradient(cadmium_procedural::Gradient {
            direction: [1.0, 0.0, 0.0],
            ..Default::default()
        });
        m.effects
            .push(MaskEffect::generator(LayerId(id), generator));
        m
    };
    let mut tinted = f.fill(&all(0.9));
    tinted.props.blend = BlendMode::Multiply;
    tinted.props.opacity = 0.7;
    tinted.mask = Some(gradient(80));
    let mut leaning = f.fill(&[(Channel::Normal, [-0.6, 0.0, 0.8, 1.0])]);
    leaning.props.opacity = 0.5;
    let mut soft = Layer::filter(
        LayerId(81),
        "Blur",
        LayerFilter::new(
            FilterKind::Blur { radius: 0.05 },
            vec![ROUGH, Channel::BaseColor, Channel::Normal],
        ),
    );
    soft.mask = Some(gradient(82));
    let mut group = Layer::group(LayerId(83), "Group", vec![tinted, leaning, soft]);
    group.props.opacity = 0.8;
    let set = f.set(vec![base, group]);
    let ev = f.evaluator(&set);
    let under = f.set(vec![set.layers[0].clone()]);
    for channel in Channel::ALL {
        let flat = ev.lift(&set, 1, channel);
        let (below, with) = (ev.composite(&under, channel), ev.composite(&set, channel));
        let covered = flat.iter().filter(|v| v.w > 0.0).count();
        let touched = matches!(
            channel,
            Channel::BaseColor | ROUGH | Channel::Height | Channel::Normal
        );
        assert_eq!(covered > 0, touched, "{channel:?}");
        for (i, v) in flat.iter().enumerate() {
            assert!((0.0..=1.0).contains(&v.w));
            let mut again = below[i].truncate().lerp(v.truncate(), v.w);
            if channel == Channel::Normal {
                again = again.normalize();
            }
            let off = (again - with[i].truncate()).abs().max_element();
            assert!(off < 1e-4, "{channel:?} at {i}: {again} for {}", with[i]);
        }
    }
    // Normals: laid over whole, they are what they were.
    let mut whole = f.fill(&[(Channel::Normal, [-0.6, 0.0, 0.8, 1.0])]);
    whole.props.name = "Whole".into();
    let set = f.set(vec![set.layers[0].clone(), whole]);
    let flat = ev.lift(&set, 1, Channel::Normal);
    assert!(
        (flat[0] - Vec4::new(-0.6, 0.0, 0.8, 1.0))
            .abs()
            .max_element()
            < 1e-5
    );
    // Nothing above the layers: nothing covered.
    assert!(ev.lift(&set, 2, ROUGH).iter().all(|v| v.w == 0.0));
}
