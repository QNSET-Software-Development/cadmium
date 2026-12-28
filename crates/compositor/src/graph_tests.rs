//! Procedural graphs in fills and masks: what they give, what they read below them, and that a
//! graph without one, or a missing one, changes nothing.

use super::*;
use cadmium_document::{FillTextures, Layer, MaskBase, MaskEffect, MeshSource, Project};
use cadmium_graph::{Graph, GraphId, GraphUse, Input, MathOp, NodeKind, SocketKind};
use cadmium_mesh::fixtures;
use cadmium_painting::{ChannelValues, TexturePlacement};

pub(crate) const RES: u32 = 64;

pub(crate) struct Scene {
    pub surface: SurfaceMesh,
    pub bvh: Bvh,
    pub project: Project,
}

impl Scene {
    pub fn new(scene: cadmium_mesh::Scene) -> Scene {
        let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv");
        let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
            .map(|t| surface.triangle_positions(t))
            .collect();
        let mut project = Project::new(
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
        project.texture_sets[0].layers.clear();
        Scene {
            bvh: Bvh::build(&tris),
            project,
            surface,
        }
    }

    fn graph(&mut self, build: impl FnOnce(&mut Graph)) -> GraphId {
        let id = GraphId(self.project.allocate_id());
        let mut g = Graph::new(id, "Test");
        build(&mut g);
        g.validate(&self.project.graphs).expect("sound");
        self.project.graphs.push(g);
        id
    }

    pub fn fill(&mut self, values: &[(Channel, f32)], graph: Option<GraphId>) -> LayerId {
        let id = LayerId(self.project.allocate_id());
        let mut layer = Layer::fill(id, "Fill", ChannelValues::new());
        layer.content = LayerContent::Fill {
            values: values.iter().map(|(c, v)| (*c, [*v; 4])).collect(),
            textures: graph.map(|g| {
                Box::new(FillTextures {
                    graph: Some(Box::new(GraphUse::new(g))),
                    ..Default::default()
                })
            }),
        };
        self.project.texture_sets[0].layers.push(layer);
        id
    }

    pub fn layer(&mut self, id: LayerId) -> &mut Layer {
        self.project.texture_sets[0].layer_mut(id).expect("there")
    }

    fn look(&self, channel: Channel) -> Vec<Vec4> {
        let resolved = self.project.resolved(0);
        let set = resolved.as_ref().unwrap_or(&self.project.texture_sets[0]);
        let mut ev = SetEvaluator::new(&self.surface, set, 0);
        ev.sync(&self.surface, &self.bvh, set);
        ev.composite(set, channel)
    }
}

fn give(g: &mut Graph, channel: Option<Channel>, input: Input) {
    let id = g.add(NodeKind::Output { channel }, [0.0; 2]);
    let node = g.node_mut(id).expect("added");
    node.inputs.insert("value".into(), input);
}

fn wired(g: &mut Graph, kind: NodeKind, inputs: &[(&str, Input)]) -> cadmium_graph::NodeId {
    let id = g.add(kind, [0.0; 2]);
    let node = g.node_mut(id).expect("added");
    for (name, input) in inputs {
        node.inputs.insert((*name).into(), input.clone());
    }
    id
}

fn mean(px: &[Vec4]) -> f32 {
    px.iter().map(|v| v.x).sum::<f32>() / px.len() as f32
}

#[test]
fn a_graph_gives_its_channels_and_values_the_others() {
    let mut s = Scene::new(fixtures::split_seam_plane(4));
    let checker = s.graph(|g| {
        let c = g.add(NodeKind::Checker, [0.0; 2]);
        give(g, Some(Channel::Metallic), Input::link(c, ""));
        give(g, None, Input::Value(0.5));
    });
    let id = s.fill(
        &[(Channel::Roughness, 0.9), (Channel::Metallic, 0.33)],
        Some(checker),
    );
    // Its own channel by the graph, as far as its mask says; the other as the fill says.
    let metal = s.look(Channel::Metallic);
    assert!((mean(&metal) - 0.25).abs() < 0.02, "{}", mean(&metal));
    let most = metal.iter().map(|v| v.x).fold(0.0, f32::max);
    assert!((most - 0.5).abs() < 1e-3, "half covered: {most}");
    assert!(
        s.look(Channel::Roughness)
            .iter()
            .all(|v| (v.x - 0.9).abs() < 1e-5)
    );
    // The seed and what the use sets are the use's; gone is the graph's channel with the graph.
    let missing = GraphId(999);
    let LayerContent::Fill {
        textures: Some(t), ..
    } = &mut s.layer(id).content
    else {
        panic!("a fill");
    };
    t.graph.as_mut().expect("there").graph = missing;
    let metal = s.look(Channel::Metallic);
    assert!(metal.iter().all(|v| (v.x - 0.33).abs() < 1e-5));
}

#[test]
fn a_graph_reads_the_layers_below_it() {
    let mut s = Scene::new(fixtures::split_seam_plane(4));
    s.fill(&[(Channel::Roughness, 0.25), (Channel::Height, 0.5)], None);
    let double = s.graph(|g| {
        let below = |channel| NodeKind::Below { channel, blur: 0.0 };
        let r = g.add(below(Channel::Roughness), [0.0; 2]);
        let h = g.add(below(Channel::Height), [0.0; 2]);
        let sum = wired(
            g,
            NodeKind::Math { op: MathOp::Add },
            &[("a", Input::link(r, "")), ("b", Input::link(h, ""))],
        );
        give(g, Some(Channel::Roughness), Input::link(sum, ""));
        // A channel by another: metallic by roughness.
        give(g, Some(Channel::Metallic), Input::link(r, ""));
    });
    let id = s.fill(&[], Some(double));
    let all = |px: Vec<Vec4>, v: f32| px.iter().all(|p| (p.x - v).abs() < 1e-5);
    assert!(all(s.look(Channel::Roughness), 0.75));
    assert!(all(s.look(Channel::Metallic), 0.25));
    // At half opacity it is halfway, and what is above it is not read.
    s.layer(id).props.opacity = 0.5;
    s.fill(&[(Channel::Height, -1.0)], None);
    assert!(all(s.look(Channel::Roughness), 0.5));
    // Inside a group it reads what is below in the group.
    let inner = s.layer(id).clone();
    s.project.texture_sets[0].layers.remove(1);
    let group = LayerId(s.project.allocate_id());
    let under = LayerId(s.project.allocate_id());
    let values = ChannelValues::from([(Channel::Roughness, [0.1; 4])]);
    let children = vec![Layer::fill(under, "Under", values), inner];
    s.project.texture_sets[0]
        .layers
        .insert(1, Layer::group(group, "Group", children));
    // 0.1, and halfway from there to 0.1 + 0.5.
    assert!(all(s.look(Channel::Roughness), 0.35));
}

/// Read blurred, what is below is as a blur layer makes it: also across a UV seam.
#[test]
fn what_is_below_can_be_read_blurred() {
    let blurred = |by_graph: bool| {
        let mut s = Scene::new(fixtures::split_seam_plane(4));
        let checker = s.graph(|g| {
            let c = wired(
                g,
                NodeKind::Checker,
                &[("columns", Input::Value(4.0)), ("rows", Input::Value(4.0))],
            );
            give(g, Some(Channel::Roughness), Input::link(c, ""));
        });
        s.fill(&[], Some(checker));
        if by_graph {
            let soft = s.graph(|g| {
                let kind = NodeKind::Below {
                    channel: Channel::Roughness,
                    blur: 0.05,
                };
                let b = g.add(kind, [0.0; 2]);
                give(g, Some(Channel::Roughness), Input::link(b, ""));
            });
            s.fill(&[], Some(soft));
        } else {
            let id = LayerId(s.project.allocate_id());
            let filter = cadmium_document::LayerFilter::new(
                FilterKind::Blur { radius: 0.05 },
                vec![Channel::Roughness],
            );
            let layer = Layer::filter(id, "Blur", filter);
            s.project.texture_sets[0].layers.push(layer);
        }
        s.look(Channel::Roughness)
    };
    let (a, b) = (blurred(true), blurred(false));
    let most = a
        .iter()
        .zip(&b)
        .map(|(a, b)| (a.x - b.x).abs())
        .fold(0.0, f32::max);
    assert!(most < 1e-4, "{most}");
    assert!(a.iter().any(|v| (0.2..0.8).contains(&v.x)), "it is soft");
}

#[test]
fn a_graph_in_a_mask_reads_the_mask_so_far() {
    let mut s = Scene::new(fixtures::split_seam_plane(4));
    let square = s.graph(|g| {
        let b = g.add(
            NodeKind::Below {
                channel: Channel::BaseColor,
                blur: 0.0,
            },
            [0.0; 2],
        );
        let m = wired(
            g,
            NodeKind::Math {
                op: MathOp::Multiply,
            },
            &[("a", Input::link(b, "")), ("b", Input::link(b, ""))],
        );
        give(g, None, Input::link(m, ""));
    });
    let id = s.fill(&[(Channel::Roughness, 1.0), (Channel::Metallic, 1.0)], None);
    let mut mask = Mask::new(MaskBase::Black);
    let (fill, effect) = (
        LayerId(s.project.allocate_id()),
        LayerId(s.project.allocate_id()),
    );
    mask.effects.push(MaskEffect::fill(fill, 0.6));
    mask.effects
        .push(MaskEffect::graph(effect, GraphUse::new(square), "Square"));
    s.layer(id).mask = Some(mask);
    let all = |px: Vec<Vec4>, v: f32| px.iter().all(|p| (p.x - v).abs() < 1e-5);
    assert!(all(s.look(Channel::Metallic), 0.36));
    // A blur over it reads the same at its neighbours.
    let blur = LayerId(s.project.allocate_id());
    let mask = s.layer(id).mask.as_mut().expect("there");
    mask.effects.push(MaskEffect::blur(blur));
    assert!(all(s.look(Channel::Metallic), 0.36));
}

/// A pattern that runs through the model is the same on both sides of a UV seam.
#[test]
fn solid_patterns_have_no_seams() {
    let mut s = Scene::new(fixtures::split_seam_plane(4));
    let noise = s.graph(|g| {
        let key = g.offer("Scale", SocketKind::Value, [6.0; 3]);
        let scale = g.add(NodeKind::Parameter { key }, [0.0; 2]);
        let n = wired(
            g,
            NodeKind::Noise {
                style: Default::default(),
                seed: 5,
            },
            &[("scale", Input::link(scale, ""))],
        );
        give(g, Some(Channel::Roughness), Input::link(n, ""));
    });
    let id = s.fill(&[], Some(noise));
    let LayerContent::Fill {
        textures: Some(t), ..
    } = &mut s.layer(id).content
    else {
        panic!("a fill");
    };
    t.placement = TexturePlacement::triplanar(1.0);
    let set = s.project.resolved(0).expect("a graph");
    let mut ev = SetEvaluator::new(&s.surface, &set, 0);
    ev.sync(&s.surface, &s.bvh, &set);
    let px = ev.composite(&set, Channel::Roughness);
    let attrs = ev.attributes();
    // Texels a small way apart on the model have about the same value, wherever they are.
    let valid: Vec<usize> = (0..px.len()).filter(|&i| attrs.valid[i]).collect();
    let mut near = 0;
    for (k, &i) in valid.iter().enumerate().step_by(7) {
        for &j in valid.iter().skip(k + 1).step_by(5) {
            let apart = (attrs.quantized_position(i) - attrs.quantized_position(j)).length();
            if apart < 0.02 {
                near += 1;
                assert!((px[i].x - px[j].x).abs() < 0.12, "{} {}", px[i].x, px[j].x);
            }
        }
    }
    assert!(near > 20, "{near}");
    let (lo, hi) = px
        .iter()
        .fold((1.0f32, 0.0f32), |(a, b), v| (a.min(v.x), b.max(v.x)));
    assert!(hi - lo > 0.3, "it is a pattern: {lo} to {hi}");
}

/// A smudge over all layers is painted anew when a graph below it is changed: the layer only names
/// the graph, and is the same as before.
#[test]
fn a_changed_graph_changes_what_is_below() {
    let mut s = Scene::new(fixtures::uv_sphere(12, 8, 1.0));
    let graph = s.graph(|g| give(g, Some(Channel::Roughness), Input::Value(0.25)));
    s.fill(&[], Some(graph));
    let top = LayerId(s.project.allocate_id());
    let layers = &mut s.project.texture_sets[0].layers;
    layers.push(Layer::paint(top, "Smudged"));
    let signature = |s: &Scene| {
        let set = s.project.resolved(0).expect("a graph");
        let mut ev = SetEvaluator::new(&s.surface, &set, 0);
        ev.sync(&s.surface, &s.bvh, &set);
        ev.below_signature(&set, top)
    };
    let before = signature(&s);
    assert_eq!(signature(&s), before);
    for node in &mut s.project.graphs[0].nodes {
        node.inputs.insert("value".into(), Input::Value(0.75));
    }
    assert_ne!(signature(&s), before);
}
