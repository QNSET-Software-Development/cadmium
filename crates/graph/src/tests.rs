use super::*;
use cadmium_painting::{ImageLibrary, TextureContext, TexturePlacement, TexturePoint};
use cadmium_procedural::SurfacePoint;
use glam::{Vec2, Vec3, Vec4};

fn ctx() -> TextureContext {
    TextureContext {
        bounds_min: Vec3::splat(-0.5),
        bounds_max: Vec3::splat(0.5),
        tile: [256, 256],
        texel_world: 1.0 / 256.0,
    }
}

fn flat_surface() -> SurfacePoint {
    SurfacePoint {
        position: Vec3::ZERO,
        normal: Vec3::Z,
        ao: 1.0,
        curvature: 0.5,
        thickness: 1.0,
        id: Vec3::ZERO,
    }
}

fn prepared(g: &Graph, graphs: &[Graph], placement: &TexturePlacement) -> Prepared {
    let flat = Flat::whole(g, graphs).expect("flat");
    let targets: Vec<_> = g.outputs().collect();
    let program = Program::of(&flat, &targets).expect("program");
    let images = ImageLibrary::default();
    Prepared::new(
        program,
        placement,
        Setting {
            ctx: &ctx(),
            images: &images,
        },
    )
}

/// The first output of `g` at a UV.
fn at(p: &Prepared, uv: Vec2) -> Vec4 {
    let point = TexturePoint {
        valid: true,
        uv,
        position: Vec3::ZERO,
        normal: Vec3::Z,
        tangent: Vec4::new(1.0, 0.0, 0.0, 1.0),
    };
    let below = vec![Vec4::new(0.2, 0.4, 0.6, 1.0); 8];
    let mut out = Vec::new();
    p.run(&point, &flat_surface(), &below, &mut out);
    out[0]
}

fn output(g: &mut Graph, channel: Option<Channel>, input: Input) {
    let id = g.add(NodeKind::Output { channel }, [0.0; 2]);
    g.node_mut(id)
        .expect("added")
        .inputs
        .insert("value".into(), input);
}

/// Every kind of node there is, with usual settings, as a graph of its own.
fn one_of_each() -> Vec<Graph> {
    catalogue()
        .into_iter()
        .flat_map(|(_, kinds)| kinds)
        .flat_map(|kind| {
            let probe = Graph::new(GraphId(1), "");
            let outputs = kind.outputs(&probe, &[]);
            outputs.into_iter().map(move |o| {
                let mut g = Graph::new(GraphId(1), kind.label());
                let n = g.add(kind.clone(), [0.0; 2]);
                output(&mut g, Some(Channel::BaseColor), Input::link(n, &o.name));
                g
            })
        })
        .collect()
}

#[test]
fn every_node_can_be_evaluated_and_saved() {
    for g in one_of_each() {
        g.validate(&[])
            .unwrap_or_else(|e| panic!("{}: {e}", g.name));
        let p = prepared(&g, &[], &TexturePlacement::default());
        for k in 0..64 {
            let uv = Vec2::new(0.13 + k as f32 * 0.37, 0.71 + k as f32 * 0.19);
            let v = at(&p, uv.fract());
            assert!(v.is_finite(), "{}: {v}", g.name);
        }
        let json = serde_json::to_string(&g).expect("json");
        let back: Graph = serde_json::from_str(&json).expect("read");
        assert_eq!(back, g, "{json}");
    }
}

/// Laid by the UVs, no pattern has a seam where a repeat ends: it is the same a repeat further on,
/// and nothing jumps where the numbers do.
#[test]
fn patterns_laid_by_uvs_repeat_without_a_seam() {
    let mut all = one_of_each();
    all.extend(presets().into_iter().map(|p| p.graph));
    for mut g in all {
        // Uneven counts too.
        for n in &mut g.nodes {
            for s in n.kind.inputs(&[]) {
                if s.whole && !n.inputs.contains_key(s.name.as_ref()) && s.name != "up" {
                    n.inputs
                        .insert(s.name.into_owned(), Input::Value(s.default[0] + 0.7));
                }
            }
        }
        // Places count the repeats: what is laid at them is looked at.
        if matches!(g.name.as_str(), "Position" | "Warp" | "Push" | "Transform") {
            let bricks = g.add(NodeKind::Bricks { seed: 3 }, [0.0; 2]);
            let end = g.nodes[1].inputs.clone();
            if !matches!(&end["value"], Input::Link { output, .. } if output == "position") {
                continue;
            }
            let node = g.node_mut(bricks).expect("there");
            node.inputs.insert("position".into(), end["value"].clone());
            g.nodes[1]
                .inputs
                .insert("value".into(), Input::link(bricks, ""));
        }
        let p = prepared(&g, &[], &TexturePlacement::default());
        for k in 0..200 {
            let uv = Vec2::new(k as f32 * 0.618_034, k as f32 * 0.414_214).fract();
            for by in [Vec2::X, Vec2::Y, Vec2::new(2.0, 3.0)] {
                let (a, b) = (at(&p, uv), at(&p, uv + by));
                // (Exactly on an edge the last digits decide.)
                if (a - b).abs().max_element() > 2e-2 {
                    let beside =
                        [Vec2::X, -Vec2::X, Vec2::Y, -Vec2::Y].map(|d| at(&p, uv + d * 1e-4));
                    let edge = beside.iter().any(|v| (*v - a).abs().max_element() > 1e-3);
                    assert!(edge, "{} at {uv}: {a} and {b}", g.name);
                }
            }
        }
    }
}

#[test]
fn wires_in_a_circle_are_refused() {
    let mut g = Graph::new(GraphId(1), "Circle");
    let a = g.add(NodeKind::Levels, [0.0; 2]);
    let b = g.add(NodeKind::Levels, [0.0; 2]);
    output(&mut g, None, Input::link(a, ""));
    for (n, from) in [(a, b), (b, a)] {
        g.node_mut(n)
            .expect("there")
            .inputs
            .insert("value".into(), Input::link(from, ""));
    }
    assert!(matches!(g.validate(&[]), Err(GraphError::Circle(_))));
    // One that no output needs as well.
    let mut g2 = g.clone();
    g2.nodes
        .retain(|n| !matches!(n.kind, NodeKind::Output { .. }));
    assert!(matches!(g2.validate(&[]), Err(GraphError::Circle(_))));
    g.remove(b);
    g.validate(&[]).expect("the circle is open");
    // Through values and splits, which are no nodes of the program.
    let mut g = Graph::new(GraphId(1), "Circle");
    let a = g.add(NodeKind::Value, [0.0; 2]);
    g.node_mut(a)
        .expect("there")
        .inputs
        .insert("value".into(), Input::link(a, ""));
    assert_eq!(g.validate(&[]), Err(GraphError::Circle(a)));
}

#[test]
fn unsound_graphs_are_refused_with_a_reason() {
    let base = || {
        let mut g = Graph::new(GraphId(1), "Test");
        let n = g.add(
            NodeKind::Noise {
                style: NoiseStyle::Smooth,
                seed: 0,
            },
            [0.0; 2],
        );
        output(&mut g, None, Input::link(n, ""));
        (g, n)
    };
    let (g, _) = base();
    g.validate(&[]).expect("sound");
    let refuse = |g: &Graph, word: &str| {
        let e = g.validate(&[]).expect_err(word).to_string();
        assert!(e.contains(word), "{e}");
    };
    let set = |name: &str, to: Input| {
        let (mut g, n) = base();
        g.node_mut(n).expect("there").inputs.insert(name.into(), to);
        g
    };
    refuse(&set("scal", Input::Value(3.0)), "no input \"scal\"");
    refuse(&set("scale", Input::Value(f32::NAN)), "no number");
    refuse(&set("scale", Input::link(NodeId(77), "")), "no node 77");
    refuse(&set("scale", Input::link(NodeId(2), "")), "no output");
    let (mut g, _) = base();
    output(&mut g, None, Input::Value(1.0));
    refuse(&g, "two outputs for the mask");
    let (mut g, _) = base();
    g.add(NodeKind::Parameter { key: "gone".into() }, [0.0; 2]);
    refuse(&g, "\"gone\"");
    let (mut g, _) = base();
    g.add(NodeKind::Graph { graph: GraphId(9) }, [0.0; 2]);
    refuse(&g, "no graph 9");
    let (mut g, _) = base();
    g.add(NodeKind::Graph { graph: GraphId(1) }, [0.0; 2]);
    let own = [g.clone()];
    let e = g.validate(&own).expect_err("inside itself");
    assert_eq!(e, GraphError::InsideItself(GraphId(1)));
    let (mut g, _) = base();
    for _ in 0..MAX_NODES {
        g.add(NodeKind::Checker, [0.0; 2]);
    }
    refuse(&g, "too large");
    // A chain that doubles at every step is no more than its nodes.
    let mut g = Graph::new(GraphId(1), "Chain");
    let mut last = g.add(NodeKind::Checker, [0.0; 2]);
    for _ in 0..200 {
        let n = g.add(NodeKind::Math { op: MathOp::Add }, [0.0; 2]);
        let node = g.node_mut(n).expect("there");
        node.inputs.insert("a".into(), Input::link(last, ""));
        node.inputs.insert("b".into(), Input::link(last, ""));
        last = n;
    }
    output(&mut g, None, Input::link(last, ""));
    g.validate(&[]).expect("201 nodes in a row");
    assert_eq!(g.kinds(&[]).len(), 202);
}

/// Parameters, and graphs in graphs: what a use sets reaches the nodes inside.
#[test]
fn parameters_reach_graphs_inside_graphs() {
    let mut inner = Graph::new(GraphId(1), "Inner");
    let key = inner.offer("Amount", SocketKind::Value, [0.25; 3]);
    let tint = inner.offer("Tint", SocketKind::Color, [1.0, 0.5, 0.0]);
    let p = inner.add(NodeKind::Parameter { key: key.clone() }, [0.0; 2]);
    let t = inner.add(NodeKind::Parameter { key: tint.clone() }, [0.0; 2]);
    let times = inner.add(
        NodeKind::Math {
            op: MathOp::Multiply,
        },
        [0.0; 2],
    );
    let node = inner.node_mut(times).expect("there");
    node.inputs.insert("a".into(), Input::link(p, ""));
    node.inputs.insert("b".into(), Input::link(t, ""));
    output(
        &mut inner,
        Some(Channel::BaseColor),
        Input::link(times, "value"),
    );
    output(&mut inner, Some(Channel::Roughness), Input::link(p, ""));

    let mut outer = Graph::new(GraphId(2), "Outer");
    let strength = outer.offer("Strength", SocketKind::Value, [0.5; 3]);
    let s = outer.add(
        NodeKind::Parameter {
            key: strength.clone(),
        },
        [0.0; 2],
    );
    let nested = outer.add(NodeKind::Graph { graph: GraphId(1) }, [0.0; 2]);
    outer
        .node_mut(nested)
        .expect("there")
        .inputs
        .insert(key, Input::link(s, ""));
    output(
        &mut outer,
        Some(Channel::BaseColor),
        Input::link(nested, "base_color"),
    );
    let graphs = [inner.clone(), outer.clone()];
    outer.validate(&graphs).expect("sound");
    let value = |with: &GraphUse| {
        let flat = Flat::of(with, &graphs).expect("flat");
        let program = Program::of(&flat, &[Some(Channel::BaseColor)]).expect("program");
        let images = ImageLibrary::default();
        let p = Prepared::new(
            program,
            &TexturePlacement::default(),
            Setting {
                ctx: &ctx(),
                images: &images,
            },
        );
        at(&p, Vec2::splat(0.3)).truncate()
    };
    let mut with = GraphUse::new(GraphId(2));
    assert_eq!(value(&with), Vec3::new(0.5, 0.25, 0.0));
    with.values.insert(strength, [1.0; 3]);
    assert_eq!(value(&with), Vec3::new(1.0, 0.5, 0.0));

    // The graph inside loses an output and an input the outer one is wired to: those wires are
    // passed over.
    let mut changed = graphs.clone();
    changed[0].params.clear();
    changed[0].nodes.clear();
    outer.validate(&changed).expect("still sound");
}

/// Turned upside down, 17 noises at once: more than there are registers for would be refused, but
/// they are added up as they come.
#[test]
fn registers_are_used_again() {
    let mut g = Graph::new(GraphId(1), "Sum");
    let mut sum = None;
    for seed in 0..60 {
        let n = g.add(NodeKind::Cells { seed }, [0.0; 2]);
        sum = Some(match sum {
            None => n,
            Some(before) => {
                let add = g.add(NodeKind::Math { op: MathOp::Add }, [0.0; 2]);
                let node = g.node_mut(add).expect("there");
                node.inputs.insert("a".into(), Input::link(before, ""));
                node.inputs.insert("b".into(), Input::link(n, ""));
                add
            }
        });
    }
    output(&mut g, None, Input::link(sum.expect("60"), ""));
    let flat = Flat::whole(&g, &[]).expect("flat");
    let p = Program::of(&flat, &[None]).expect("fits");
    assert!(
        p.ops.iter().all(|op| usize::from(op.to) < 4),
        "{:?}",
        p.ops.len()
    );
    assert!(p.cost() > 60 * 60);
}

/// Where a pattern lies flat and where it runs through the model.
#[test]
fn solid_patterns_have_no_planes() {
    let mut g = Graph::new(GraphId(1), "Noise");
    let warp = g.add(NodeKind::Warp { seed: 1 }, [0.0; 2]);
    let n = g.add(
        NodeKind::Noise {
            style: NoiseStyle::Smooth,
            seed: 0,
        },
        [0.0; 2],
    );
    g.node_mut(n)
        .expect("there")
        .inputs
        .insert("position".into(), Input::link(warp, ""));
    output(&mut g, None, Input::link(n, ""));
    let laid = TexturePlacement::triplanar(0.5);
    assert_eq!(prepared(&g, &[], &laid).planes(), 1);
    let bricks = g.add(NodeKind::Bricks { seed: 0 }, [0.0; 2]);
    g.node_mut(bricks)
        .expect("there")
        .inputs
        .insert("position".into(), Input::link(warp, ""));
    output(&mut g, Some(Channel::Height), Input::link(bricks, "shape"));
    let p = prepared(&g, &[], &laid);
    assert_eq!(p.planes(), 3);
    // The warp is there twice, once for each kind of place.
    let warps = p
        .program
        .ops
        .iter()
        .filter(|o| o.code == Code::Warp)
        .count();
    assert_eq!(warps, 2);
    assert_eq!(prepared(&g, &[], &TexturePlacement::default()).planes(), 1);
}

#[test]
fn nodes_are_laid_out_from_left_to_right() {
    for p in presets() {
        let g = p.graph;
        for n in &g.nodes {
            for i in n.inputs.values() {
                if let Input::Link { node, .. } = i {
                    let from = g.node(*node).expect("there");
                    assert!(from.at[0] < n.at[0], "{}: {:?}", g.name, n.kind);
                }
            }
        }
        // And none on another.
        for (k, a) in g.nodes.iter().enumerate() {
            for b in &g.nodes[..k] {
                let apart = (a.at[0] - b.at[0]).abs() > 100.0 || (a.at[1] - b.at[1]).abs() > 60.0;
                assert!(apart, "{}: {:?} on {:?}", g.name, a.kind, b.kind);
            }
        }
    }
}

/// Draws every ready-made graph to a sheet, for a person to look at: base colour lit by its height.
#[test]
#[ignore = "writes a picture; run by hand"]
fn draw_the_library() {
    let Ok(path) = std::env::var("CADMIUM_GRAPH_SHEET") else {
        return;
    };
    let side = 192usize;
    let all = presets();
    let columns = 8;
    let rows = all.len().div_ceil(columns);
    let (w, h) = (columns * side, rows * side);
    let mut px = vec![0u8; w * h * 3];
    for (k, preset) in all.iter().enumerate() {
        let p = prepared(&preset.graph, &[], &TexturePlacement::default());
        let find = |c: Option<Channel>| p.program.outputs.iter().position(|(o, _)| *o == c);
        let (color, height, mask) = (
            find(Some(Channel::BaseColor)),
            find(Some(Channel::Height)),
            find(None),
        );
        let value = |x: usize, y: usize| {
            let uv = Vec2::new(x as f32 + 0.5, (side - y) as f32 - 0.5) / side as f32;
            let point = TexturePoint {
                valid: true,
                uv,
                position: Vec3::new(uv.x - 0.5, uv.y - 0.5, 0.0),
                normal: Vec3::Z,
                tangent: Vec4::new(1.0, 0.0, 0.0, 1.0),
            };
            let s = SurfacePoint {
                curvature: 0.5 + 0.5 * (1.0 - (uv.x.min(1.0 - uv.x) * 6.0)).max(0.0),
                ao: 0.5 + 0.5 * uv.y,
                position: point.position,
                normal: Vec3::new(0.0, uv.y, 1.0 - uv.y).normalize(),
                ..flat_surface()
            };
            let below = vec![Vec4::new(uv.x, 0.3 * uv.y, 1.0 - uv.x, 1.0); 4];
            let mut out = Vec::new();
            p.run(&point, &s, &below, &mut out);
            out
        };
        let (ox, oy) = ((k % columns) * side, (k / columns) * side);
        for y in 0..side {
            for x in 0..side {
                let out = value(x, y);
                let mut c = match (color, mask) {
                    (Some(c), None) => out[c].truncate(),
                    (Some(c), Some(m)) => Vec3::splat(0.4).lerp(out[c].truncate(), out[m].x),
                    (None, Some(m)) => Vec3::splat(out[m].x),
                    _ => Vec3::splat(out[0].x),
                };
                if let Some(hk) = height {
                    let (l, u) = (value(x.saturating_sub(1), y), value(x, y.saturating_sub(1)));
                    let slope = (out[hk].x - l[hk].x) + (out[hk].x - u[hk].x);
                    c *= (1.0 + slope * 1.5).clamp(0.3, 1.8);
                }
                let at = ((oy + y) * w + ox + x) * 3;
                for j in 0..3 {
                    px[at + j] = cadmium_material::color::quantize_u8(
                        cadmium_material::color::linear_to_srgb(c[j].clamp(0.0, 1.0)),
                    );
                }
            }
        }
    }
    let mut file = format!("P6\n{w} {h}\n255\n").into_bytes();
    file.extend(px);
    std::fs::write(path, file).expect("written");
}
