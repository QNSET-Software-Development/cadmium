//! The graphs Cadmium brings: patterns, masks and filters to use as they are, and to take apart.

use crate::{
    Between, Graph, GraphId, Input, MathOp, Mix, NodeId, NodeKind, Shape, SocketKind, Wave,
};
use cadmium_material::{Channel, color::srgb_to_linear};
use cadmium_procedural::NoiseStyle;

/// A graph that comes with Cadmium.
#[derive(Debug, Clone)]
pub struct Preset {
    pub graph: Graph,
    /// Words it is found by, besides its name.
    pub tags: &'static str,
}

/// All of them, in the order they are listed.
pub fn presets() -> Vec<Preset> {
    let mut out = Vec::new();
    patterns(&mut out);
    masks(&mut out);
    filters(&mut out);
    out
}

/// Writes a graph down.
struct Maker {
    graph: Graph,
}

/// An output of a node.
#[derive(Clone, Copy)]
struct Out(NodeId, &'static str);

/// What an input is given.
enum To {
    Value(f32),
    Color([f32; 3]),
    From(Out),
}

impl From<f32> for To {
    fn from(v: f32) -> To {
        To::Value(v)
    }
}

impl From<[f32; 3]> for To {
    fn from(c: [f32; 3]) -> To {
        To::Color(c)
    }
}

impl From<Out> for To {
    fn from(o: Out) -> To {
        To::From(o)
    }
}

impl Out {
    /// Another output of the same node.
    fn at(self, output: &'static str) -> Out {
        Out(self.0, output)
    }
}

/// A colour as it is picked: sRGB, `0xRRGGBB`.
fn rgb(hex: u32) -> [f32; 3] {
    [16, 8, 0].map(|s| srgb_to_linear(((hex >> s) & 0xff) as f32 / 255.0))
}

impl Maker {
    fn new(name: &str, group: &str, info: &str) -> Maker {
        let mut graph = Graph::new(GraphId(0), name);
        graph.group = group.to_owned();
        graph.info = info.to_owned();
        Maker { graph }
    }

    fn node<const N: usize>(&mut self, kind: NodeKind, inputs: [(&str, To); N]) -> Out {
        let id = self.graph.add(kind, [0.0; 2]);
        let node = self.graph.node_mut(id).expect("just added");
        for (name, to) in inputs {
            let input = match to {
                To::Value(v) => Input::Value(v),
                To::Color(c) => Input::Color(c),
                To::From(Out(n, output)) => Input::link(n, output),
            };
            node.inputs.insert(name.to_owned(), input);
        }
        Out(id, "")
    }

    fn param(&mut self, name: &str, kind: SocketKind, default: [f32; 3]) -> Out {
        let key = self.graph.offer(name, kind, default);
        self.node(NodeKind::Parameter { key }, [])
    }

    /// A parameter from 0 to 1.
    fn amount(&mut self, name: &str, default: f32) -> Out {
        self.param(name, SocketKind::Value, [default; 3])
    }

    /// A parameter that counts something.
    fn count(&mut self, name: &str, default: f32, min: f32, max: f32) -> Out {
        let out = self.param(name, SocketKind::Value, [default; 3]);
        let p = self.graph.params.last_mut().expect("just offered");
        (p.min, p.max, p.whole) = (min, max, true);
        out
    }

    fn range(&mut self, name: &str, default: f32, min: f32, max: f32) -> Out {
        let out = self.param(name, SocketKind::Value, [default; 3]);
        let p = self.graph.params.last_mut().expect("just offered");
        (p.min, p.max) = (min, max);
        out
    }

    fn color(&mut self, name: &str, hex: u32) -> Out {
        self.param(name, SocketKind::Color, rgb(hex))
    }

    fn math(&mut self, op: MathOp, a: impl Into<To>, b: impl Into<To>) -> Out {
        self.node(NodeKind::Math { op }, [("a", a.into()), ("b", b.into())])
    }

    fn times(&mut self, a: impl Into<To>, b: impl Into<To>) -> Out {
        self.math(MathOp::Multiply, a, b)
    }

    fn plus(&mut self, a: impl Into<To>, b: impl Into<To>) -> Out {
        self.math(MathOp::Add, a, b)
    }

    fn minus(&mut self, a: impl Into<To>, b: impl Into<To>) -> Out {
        self.math(MathOp::Subtract, a, b)
    }

    fn mix(&mut self, below: impl Into<To>, above: impl Into<To>, amount: impl Into<To>) -> Out {
        self.blend(Mix::Normal, below, above, amount)
    }

    fn blend(
        &mut self,
        mode: Mix,
        below: impl Into<To>,
        above: impl Into<To>,
        amount: impl Into<To>,
    ) -> Out {
        self.node(
            NodeKind::Blend { mode },
            [
                ("below", below.into()),
                ("above", above.into()),
                ("amount", amount.into()),
            ],
        )
    }

    /// A value from 0 to 1 spread from `from` to `to`.
    fn spread(&mut self, v: impl Into<To>, from: f32, to: f32) -> Out {
        self.node(
            NodeKind::Levels,
            [
                ("value", v.into()),
                ("from", from.into()),
                ("to", to.into()),
            ],
        )
    }

    fn noise(
        &mut self,
        style: NoiseStyle,
        seed: u32,
        scale: impl Into<To>,
        detail: impl Into<To>,
    ) -> Out {
        self.node(
            NodeKind::Noise { style, seed },
            [("scale", scale.into()), ("detail", detail.into())],
        )
    }

    fn noise_at(&mut self, at: Out, seed: u32, scale: f32, detail: f32) -> Out {
        self.node(
            NodeKind::Noise {
                style: NoiseStyle::Smooth,
                seed,
            },
            [
                ("position", at.into()),
                ("scale", scale.into()),
                ("detail", detail.into()),
            ],
        )
    }

    fn cut(&mut self, v: impl Into<To>, level: impl Into<To>, contrast: impl Into<To>) -> Out {
        self.node(
            NodeKind::Threshold,
            [
                ("value", v.into()),
                ("level", level.into()),
                ("contrast", contrast.into()),
            ],
        )
    }

    fn gradient(&mut self, v: impl Into<To>, stops: &[(f32, u32)]) -> Out {
        let stops = stops
            .iter()
            .map(|(at, hex)| {
                let [r, g, b] = rgb(*hex);
                [*at, r, g, b]
            })
            .collect();
        self.node(
            NodeKind::Gradient {
                stops,
                between: Between::Linear,
            },
            [("value", v.into())],
        )
    }

    fn give(&mut self, channel: Channel, v: impl Into<To>) {
        self.node(
            NodeKind::Output {
                channel: Some(channel),
            },
            [("value", v.into())],
        );
    }

    fn give_mask(&mut self, v: impl Into<To>) {
        self.node(NodeKind::Output { channel: None }, [("value", v.into())]);
    }

    fn below(&mut self, channel: Channel, blur: f32) -> Out {
        self.node(NodeKind::Below { channel, blur }, [])
    }

    fn done(mut self, tags: &'static str, out: &mut Vec<Preset>) {
        let size = self.graph.usual_size(&[]);
        self.graph.arrange(&size);
        out.push(Preset {
            graph: self.graph,
            tags,
        });
    }
}

const PATTERNS: &str = "Patterns";
const MASKS: &str = "Masks";
const FILTERS: &str = "Filters";

fn patterns(out: &mut Vec<Preset>) {
    use Channel::{BaseColor, Height, Metallic, Opacity, Roughness};
    use NoiseStyle::{Ridged, Smooth, Turbulent};

    let mut m = Maker::new("Brick Wall", PATTERNS, "Bricks and mortar.");
    let columns = m.count("Columns", 4.0, 1.0, 32.0);
    let rows = m.count("Rows", 12.0, 2.0, 64.0);
    let light = m.color("Brick", 0xb0603f);
    let dark = m.color("Darker brick", 0x6e3326);
    let mortar = m.color("Mortar", 0xa9a196);
    let gap = m.amount("Gap", 0.14);
    let wear = m.amount("Wear", 0.4);
    let relief = m.amount("Relief", 0.5);
    let strength = m.times(wear, 0.035);
    let warp = m.node(
        NodeKind::Warp { seed: 3 },
        [
            ("strength", strength.into()),
            ("scale", 12.0.into()),
            ("detail", 4.0.into()),
        ],
    );
    let bricks = m.node(
        NodeKind::Bricks { seed: 1 },
        [
            ("position", warp.into()),
            ("columns", columns.into()),
            ("rows", rows.into()),
            ("gap", gap.into()),
            ("bevel", 0.12.into()),
        ],
    );
    let grain = m.noise(Smooth, 2, 24.0, 5.0);
    let tint = m.mix(light, dark, bricks.at("random"));
    let grain_soft = m.spread(grain, 0.6, 1.2);
    let brick = m.times(tint, grain_soft);
    let look = m.mix(mortar, brick, bricks);
    m.give(BaseColor, look);
    let rough = m.spread(grain, 0.75, 1.0);
    m.give(Roughness, rough);
    let uneven = m.spread(bricks.at("random"), 0.8, 1.0);
    let raised = m.times(bricks, uneven);
    let bumps = m.spread(grain, -0.1, 0.1);
    let height = m.plus(raised, bumps);
    let height = m.times(height, relief);
    m.give(Height, height);
    m.give(Metallic, 0.0);
    m.done("masonry house building mortar", out);

    let mut m = Maker::new(
        "Floor Tiles",
        PATTERNS,
        "Square tiles, each a little different.",
    );
    let n = m.count("Tiles", 6.0, 1.0, 64.0);
    let one = m.color("Tile", 0xe7e2d8);
    let other = m.color("Other tile", 0xb9c4c6);
    let grout = m.color("Grout", 0x55524d);
    let gap = m.amount("Gap", 0.05);
    let gloss = m.amount("Gloss", 0.8);
    let relief = m.amount("Relief", 0.3);
    let tiles = m.node(
        NodeKind::Bricks { seed: 4 },
        [
            ("columns", n.into()),
            ("rows", n.into()),
            ("shift", 0.0.into()),
            ("gap", gap.into()),
            ("bevel", 0.04.into()),
        ],
    );
    let clouds = m.noise(Smooth, 5, 6.0, 5.0);
    let tint = m.mix(one, other, tiles.at("random"));
    let shade = m.spread(clouds, 0.8, 1.1);
    let tint = m.times(tint, shade);
    let look = m.mix(grout, tint, tiles);
    m.give(BaseColor, look);
    let dull = m.node(NodeKind::Math { op: MathOp::Invert }, [("a", gloss.into())]);
    let smudge = m.spread(clouds, 0.0, 0.15);
    let dull = m.plus(dull, smudge);
    let rough = m.mix(0.9, dull, tiles);
    m.give(Roughness, rough);
    let height = m.times(tiles, relief);
    m.give(Height, height);
    m.give(Metallic, 0.0);
    m.done("ceramic bathroom kitchen square", out);

    let mut m = Maker::new("Wood Planks", PATTERNS, "Boards with grain, laid in rows.");
    let boards = m.count("Boards", 6.0, 1.0, 32.0);
    let light = m.color("Wood", 0xb07a45);
    let dark = m.color("Grain", 0x5b3417);
    let variety = m.amount("Variety", 0.5);
    let gap = m.amount("Gap", 0.03);
    let gloss = m.amount("Gloss", 0.35);
    let relief = m.amount("Relief", 0.25);
    let planks = m.node(
        NodeKind::Bricks { seed: 6 },
        [
            ("columns", 1.0.into()),
            ("rows", boards.into()),
            ("gap", gap.into()),
            ("bevel", 0.05.into()),
        ],
    );
    // Every board shows another piece of the wood.
    let elsewhere = m.node(
        NodeKind::Push,
        [
            ("value", planks.at("random").into()),
            ("x", 3.0.into()),
            ("y", 5.0.into()),
        ],
    );
    let long = m.node(
        NodeKind::Transform,
        [
            ("position", elsewhere.into()),
            ("across", 1.0.into()),
            ("up", 8.0.into()),
        ],
    );
    let bend = m.noise_at(long, 7, 2.0, 3.0);
    let phase = m.times(bend, 9.0);
    let rings = m.node(
        NodeKind::Waves {
            wave: Wave::Sine,
            seed: 0,
        },
        [
            ("position", elsewhere.into()),
            ("across", 0.0.into()),
            ("up", 24.0.into()),
            ("phase", phase.into()),
        ],
    );
    let fine_at = m.node(
        NodeKind::Transform,
        [
            ("position", elsewhere.into()),
            ("across", 4.0.into()),
            ("up", 64.0.into()),
        ],
    );
    let fine = m.noise_at(fine_at, 8, 2.0, 3.0);
    let grain = m.mix(rings, fine, 0.55);
    let wood = m.mix(light, dark, grain);
    let differ = m.spread(planks.at("random"), 0.45, 1.25);
    let even = m.mix(1.0, differ, variety);
    let wood = m.times(wood, even);
    let look = m.mix(rgb(0x1a0f08), wood, planks);
    m.give(BaseColor, look);
    let dull = m.node(NodeKind::Math { op: MathOp::Invert }, [("a", gloss.into())]);
    let rough = m.spread(grain, 0.0, 0.2);
    let rough = m.plus(dull, rough);
    m.give(Roughness, rough);
    let groove = m.spread(grain, 0.0, -0.15);
    let height = m.plus(planks, groove);
    let height = m.times(height, relief);
    m.give(Height, height);
    m.give(Metallic, 0.0);
    m.done("timber floor board parquet deck", out);

    let mut m = Maker::new(
        "Woven Fabric",
        PATTERNS,
        "Threads of two colors, over and under.",
    );
    let threads = m.count("Threads", 48.0, 4.0, 128.0);
    let across = m.color("Threads across", 0x35507a);
    let up = m.color("Threads up", 0xd8d2c4);
    let relief = m.amount("Relief", 0.4);
    let weave = m.node(
        NodeKind::Weave { seed: 9 },
        [("threads", threads.into()), ("width", 0.9.into())],
    );
    let tint = m.mix(across, up, weave.at("lengthwise"));
    let differ = m.spread(weave.at("random"), 0.75, 1.1);
    let tint = m.times(tint, differ);
    let shade = m.spread(weave, 0.35, 1.0);
    let look = m.times(tint, shade);
    m.give(BaseColor, look);
    m.give(Roughness, 0.92);
    let height = m.times(weave, relief);
    m.give(Height, height);
    m.give(Metallic, 0.0);
    m.done("cloth canvas textile denim linen", out);

    let mut m = Maker::new("Carbon Fiber", PATTERNS, "Glossy woven fibers.");
    let threads = m.count("Threads", 32.0, 4.0, 128.0);
    let light = m.color("Fiber", 0x3a3d42);
    let dark = m.color("Shade", 0x0c0d0f);
    let gloss = m.amount("Gloss", 0.75);
    let weave = m.node(
        NodeKind::Weave { seed: 0 },
        [("threads", threads.into()), ("width", 1.0.into())],
    );
    let turned = m.spread(weave.at("lengthwise"), 0.35, 1.0);
    let shine = m.times(weave, turned);
    let look = m.mix(dark, light, shine);
    m.give(BaseColor, look);
    let dull = m.node(NodeKind::Math { op: MathOp::Invert }, [("a", gloss.into())]);
    m.give(Roughness, dull);
    m.give(Metallic, 0.2);
    let height = m.times(weave, 0.06);
    m.give(Height, height);
    m.done("composite racing car weave fiber", out);

    let mut m = Maker::new("Hex Tiles", PATTERNS, "Six-sided tiles in three tones.");
    let n = m.count("Columns", 10.0, 1.0, 64.0);
    let a = m.color("First", 0xf0ece2);
    let b = m.color("Second", 0x2f6f73);
    let c = m.color("Third", 0xd9a441);
    let grout = m.color("Grout", 0x3c3a37);
    let gap = m.amount("Gap", 0.1);
    let gloss = m.amount("Gloss", 0.8);
    let relief = m.amount("Relief", 0.3);
    let hex = m.node(
        NodeKind::Hexagons { seed: 11 },
        [
            ("columns", n.into()),
            ("gap", gap.into()),
            ("bevel", 0.08.into()),
        ],
    );
    let second = m.math(MathOp::Greater, hex.at("random"), 0.6);
    let third = m.math(MathOp::Greater, hex.at("random"), 0.85);
    let tint = m.mix(a, b, second);
    let tint = m.mix(tint, c, third);
    let look = m.mix(grout, tint, hex);
    m.give(BaseColor, look);
    let dull = m.node(NodeKind::Math { op: MathOp::Invert }, [("a", gloss.into())]);
    let rough = m.mix(0.9, dull, hex);
    m.give(Roughness, rough);
    let height = m.times(hex, relief);
    m.give(Height, height);
    m.give(Metallic, 0.0);
    m.done("honeycomb hexagon mosaic", out);

    let mut m = Maker::new("Cobblestone", PATTERNS, "Rounded stones set in earth.");
    let n = m.count("Stones", 8.0, 2.0, 48.0);
    let light = m.color("Stone", 0x9a958c);
    let dark = m.color("Darker stone", 0x5c5a58);
    let earth = m.color("Earth", 0x3b2f25);
    let relief = m.amount("Relief", 0.8);
    let warp = m.node(
        NodeKind::Warp { seed: 12 },
        [("strength", 0.02.into()), ("scale", 10.0.into())],
    );
    let stones = m.node(
        NodeKind::Cells { seed: 13 },
        [
            ("position", warp.into()),
            ("scale", n.into()),
            ("irregular", 0.75.into()),
        ],
    );
    let grain = m.noise(Smooth, 14, 24.0, 5.0);
    let stone = m.node(
        NodeKind::Levels,
        [
            ("value", stones.at("borders").into()),
            ("low", 0.45.into()),
            ("high", 0.95.into()),
            ("gamma", 0.6.into()),
            ("from", 1.0.into()),
            ("to", 0.0.into()),
        ],
    );
    let tint = m.mix(light, dark, stones);
    let shade = m.spread(grain, 0.65, 1.2);
    let tint = m.times(tint, shade);
    let there = m.cut(stone, 0.75, 0.75);
    let look = m.mix(earth, tint, there);
    m.give(BaseColor, look);
    let rough = m.spread(grain, 0.65, 0.95);
    m.give(Roughness, rough);
    let bumps = m.spread(grain, -0.08, 0.08);
    let height = m.plus(stone, bumps);
    let height = m.times(height, relief);
    m.give(Height, height);
    m.give(Metallic, 0.0);
    m.done("pavement street stone road", out);

    let mut m = Maker::new("Marble", PATTERNS, "Veined, polished stone.");
    let stone = m.color("Stone", 0xf1eee8);
    let vein = m.color("Veins", 0x59606b);
    let n = m.count("Scale", 3.0, 1.0, 24.0);
    let amount = m.amount("Vein strength", 0.6);
    let gloss = m.amount("Gloss", 0.9);
    let warp = m.node(
        NodeKind::Warp { seed: 15 },
        [
            ("strength", 0.12.into()),
            ("scale", 3.0.into()),
            ("detail", 5.0.into()),
        ],
    );
    let veins = m.node(
        NodeKind::Noise {
            style: Ridged,
            seed: 16,
        },
        [
            ("position", warp.into()),
            ("scale", n.into()),
            ("detail", 5.0.into()),
        ],
    );
    let sharp = m.node(
        NodeKind::Levels,
        [
            ("value", veins.into()),
            ("low", 0.72.into()),
            ("high", 1.0.into()),
            ("gamma", 0.8.into()),
        ],
    );
    let clouds = m.noise(Smooth, 17, 4.0, 6.0);
    let cloudy = m.spread(clouds, 0.0, 0.35);
    let all = m.plus(sharp, cloudy);
    let all = m.times(all, amount);
    let look = m.mix(stone, vein, all);
    m.give(BaseColor, look);
    let dull = m.node(NodeKind::Math { op: MathOp::Invert }, [("a", gloss.into())]);
    m.give(Roughness, dull);
    m.give(Metallic, 0.0);
    m.done("stone vein polished countertop statue", out);

    let mut m = Maker::new("Terrazzo", PATTERNS, "Chips of stone in cement.");
    let n = m.count("Chips", 16.0, 2.0, 64.0);
    let cement = m.color("Cement", 0xd9d3c7);
    let a = m.color("First chip", 0xb5533c);
    let b = m.color("Second chip", 0x36595e);
    let c = m.color("Third chip", 0xe0b04b);
    let density = m.amount("Density", 0.55);
    let gloss = m.amount("Gloss", 0.7);
    let chips = m.node(
        NodeKind::Cells { seed: 18 },
        [("scale", n.into()), ("irregular", 1.0.into())],
    );
    let kind = m.node(NodeKind::Random { seed: 19 }, [("value", chips.into())]);
    let is_b = m.math(MathOp::Greater, kind, 0.4);
    let is_c = m.math(MathOp::Greater, kind, 0.75);
    let chip = m.mix(a, b, is_b);
    let chip = m.mix(chip, c, is_c);
    let chosen = m.math(MathOp::Greater, density, chips);
    let inside = m.cut(chips.at("borders"), 0.45, 0.93);
    let inside = m.node(
        NodeKind::Math { op: MathOp::Invert },
        [("a", inside.into())],
    );
    let there = m.times(chosen, inside);
    let look = m.mix(cement, chip, there);
    m.give(BaseColor, look);
    let dull = m.node(NodeKind::Math { op: MathOp::Invert }, [("a", gloss.into())]);
    m.give(Roughness, dull);
    m.give(Metallic, 0.0);
    m.done("floor stone chips speckle", out);

    let mut m = Maker::new("Concrete", PATTERNS, "Poured concrete with pores.");
    let light = m.color("Concrete", 0xa8a59e);
    let dark = m.color("Stains", 0x74716a);
    let stains = m.amount("Stains amount", 0.5);
    let pores = m.amount("Pores", 0.35);
    let relief = m.amount("Relief", 0.3);
    let clouds = m.noise(Smooth, 20, 3.0, 6.0);
    let grain = m.noise(Turbulent, 21, 32.0, 4.0);
    let patches = m.cut(clouds, stains, 0.3);
    let tint = m.mix(light, dark, patches);
    let shade = m.spread(grain, 0.85, 1.1);
    let tint = m.times(tint, shade);
    let holes = m.node(
        NodeKind::Shapes {
            shape: Shape::Circle,
            seed: 22,
        },
        [
            ("count", 24.0.into()),
            ("size", 0.35.into()),
            ("softness", 0.5.into()),
            ("scatter", 1.0.into()),
            ("density", pores.into()),
        ],
    );
    let look = m.mix(tint, rgb(0x3d3b38), holes);
    m.give(BaseColor, look);
    let rough = m.spread(clouds, 0.7, 0.95);
    m.give(Roughness, rough);
    let bumps = m.spread(grain, 0.0, 0.15);
    let height = m.minus(bumps, holes);
    let height = m.times(height, relief);
    m.give(Height, height);
    m.give(Metallic, 0.0);
    m.done("cement wall bunker industrial", out);

    let mut m = Maker::new("Leather Grain", PATTERNS, "Creased skin with fine pores.");
    let n = m.count("Scale", 32.0, 4.0, 64.0);
    let light = m.color("Leather", 0x7a4526);
    let dark = m.color("Creases", 0x351a0e);
    let gloss = m.amount("Gloss", 0.45);
    let relief = m.amount("Relief", 0.35);
    let warp = m.node(
        NodeKind::Warp { seed: 23 },
        [("strength", 0.012.into()), ("scale", 16.0.into())],
    );
    let cells = m.node(
        NodeKind::Cells { seed: 24 },
        [
            ("position", warp.into()),
            ("scale", n.into()),
            ("irregular", 1.0.into()),
        ],
    );
    let crease = m.node(
        NodeKind::Levels,
        [
            ("value", cells.at("borders").into()),
            ("low", 0.35.into()),
            ("high", 1.0.into()),
            ("gamma", 0.7.into()),
        ],
    );
    let clouds = m.noise(Smooth, 25, 4.0, 5.0);
    let shade = m.spread(clouds, 0.75, 1.15);
    let tint = m.times(light, shade);
    let faint = m.times(crease, 0.8);
    let look = m.mix(tint, dark, faint);
    m.give(BaseColor, look);
    let dull = m.node(NodeKind::Math { op: MathOp::Invert }, [("a", gloss.into())]);
    let dry = m.times(crease, 0.25);
    let rough = m.plus(dull, dry);
    m.give(Roughness, rough);
    let height = m.node(
        NodeKind::Math { op: MathOp::Invert },
        [("a", crease.into())],
    );
    let height = m.times(height, relief);
    m.give(Height, height);
    m.give(Metallic, 0.0);
    m.done("hide skin sofa shoe bag", out);

    let mut m = Maker::new("Camouflage", PATTERNS, "Four colors in patches.");
    let n = m.count("Scale", 4.0, 1.0, 32.0);
    let colors = [
        m.color("First", 0x4b5a34),
        m.color("Second", 0x7d7447),
        m.color("Third", 0x3d2f22),
        m.color("Fourth", 0x1e211b),
    ];
    let spot = |m: &mut Maker, seed: u32, level: f32| {
        let noise = m.noise(Smooth, seed, n, 2.0);
        m.cut(noise, level, 0.97)
    };
    let second = spot(&mut m, 26, 0.5);
    let third = spot(&mut m, 27, 0.42);
    let fourth = spot(&mut m, 28, 0.36);
    let look = m.mix(colors[0], colors[1], second);
    let look = m.mix(look, colors[2], third);
    let look = m.mix(look, colors[3], fourth);
    m.give(BaseColor, look);
    m.give(Roughness, 0.85);
    m.give(Metallic, 0.0);
    m.done("army military patches hunting", out);

    let mut m = Maker::new(
        "Perforated Metal",
        PATTERNS,
        "A sheet with round holes in it.",
    );
    let n = m.count("Holes", 12.0, 1.0, 64.0);
    let size = m.amount("Hole size", 0.6);
    let metal = m.color("Metal", 0xb8bcc0);
    let rough = m.amount("Roughness", 0.35);
    let holes = m.node(
        NodeKind::Shapes {
            shape: Shape::Circle,
            seed: 0,
        },
        [
            ("count", n.into()),
            ("size", size.into()),
            ("softness", 0.02.into()),
        ],
    );
    let sheet = m.node(NodeKind::Math { op: MathOp::Invert }, [("a", holes.into())]);
    m.give(BaseColor, metal);
    m.give(Metallic, 1.0);
    let brushed = m.noise(Smooth, 29, 24.0, 3.0);
    let uneven = m.spread(brushed, 0.8, 1.2);
    let rough = m.times(rough, uneven);
    m.give(Roughness, rough);
    m.give(Opacity, sheet);
    let height = m.times(holes, -0.5);
    m.give(Height, height);
    m.done("mesh grille speaker sheet holes steel", out);

    let mut m = Maker::new("Rusted Iron", PATTERNS, "Metal with rust eating into it.");
    let metal = m.color("Metal", 0x8d9094);
    let amount = m.amount("Rust", 0.5);
    let n = m.count("Scale", 5.0, 1.0, 32.0);
    let relief = m.amount("Relief", 0.4);
    let warp = m.node(
        NodeKind::Warp { seed: 30 },
        [
            ("strength", 0.06.into()),
            ("scale", 6.0.into()),
            ("detail", 5.0.into()),
        ],
    );
    let patches = m.node(
        NodeKind::Noise {
            style: Smooth,
            seed: 31,
        },
        [
            ("position", warp.into()),
            ("scale", n.into()),
            ("detail", 6.0.into()),
        ],
    );
    let rust = m.cut(patches, amount, 0.88);
    let grain = m.noise(Turbulent, 32, 24.0, 5.0);
    let tone = m.gradient(
        grain,
        &[
            (0.0, 0x3b1a0d),
            (0.35, 0x7a3514),
            (0.7, 0xb0581e),
            (1.0, 0xd98a3a),
        ],
    );
    let look = m.mix(metal, tone, rust);
    m.give(BaseColor, look);
    let bare = m.node(NodeKind::Math { op: MathOp::Invert }, [("a", rust.into())]);
    m.give(Metallic, bare);
    let dull = m.spread(grain, 0.75, 1.0);
    let rough = m.mix(0.4, dull, rust);
    m.give(Roughness, rough);
    let crust = m.times(rust, grain);
    let height = m.times(crust, relief);
    m.give(Height, height);
    m.done("corroded steel old weathered", out);

    let mut m = Maker::new("Stripes", PATTERNS, "Two colors side by side.");
    let across = m.count("Stripes across", 8.0, 0.0, 64.0);
    let up = m.count("Stripes up", 0.0, 0.0, 64.0);
    let one = m.color("First", 0xe9e4d8);
    let other = m.color("Second", 0x23406b);
    let stripes = m.node(
        NodeKind::Waves {
            wave: Wave::Square,
            seed: 0,
        },
        [("across", across.into()), ("up", up.into())],
    );
    let look = m.mix(one, other, stripes);
    m.give(BaseColor, look);
    m.done("lines candy hazard awning", out);

    let mut m = Maker::new("Polka Dots", PATTERNS, "Dots in rows, or scattered.");
    let n = m.count("Dots", 10.0, 1.0, 64.0);
    let size = m.amount("Size", 0.5);
    let scatter = m.amount("Scatter", 0.0);
    let ground = m.color("Ground", 0xf3efe6);
    let dot = m.color("Dots", 0xc0392f);
    let dots = m.node(
        NodeKind::Shapes {
            shape: Shape::Circle,
            seed: 33,
        },
        [
            ("count", n.into()),
            ("size", size.into()),
            ("softness", 0.0.into()),
            ("scatter", scatter.into()),
        ],
    );
    let look = m.mix(ground, dot, dots);
    m.give(BaseColor, look);
    m.done("spots circles dress", out);
}

fn masks(out: &mut Vec<Preset>) {
    use NoiseStyle::{Smooth, Turbulent};

    let mut m = Maker::new(
        "Worn Edges",
        MASKS,
        "Edges chipped by use. Needs baked mesh maps.",
    );
    let level = m.amount("Wear", 0.5);
    let rough = m.amount("Chips", 0.6);
    let n = m.count("Scale", 12.0, 1.0, 64.0);
    let sharp = m.amount("Sharpness", 0.8);
    let maps = m.node(NodeKind::MeshMaps, []);
    let noise = m.noise(Smooth, 40, n, 5.0);
    let bite = m.minus(noise, 0.5);
    let bite = m.times(bite, rough);
    let bite = m.times(bite, 2.0);
    let all = m.plus(maps, bite);
    // (Flat places stay clean, however strong the noise is.)
    let near = m.node(
        NodeKind::Levels,
        [("value", maps.into()), ("high", 0.12.into())],
    );
    let worn = m.cut(all, level, sharp);
    let mask = m.times(worn, near);
    m.give_mask(mask);
    m.done("edge wear scratches paint chipped damage", out);

    let mut m = Maker::new(
        "Settled Dust",
        MASKS,
        "Dust on what faces up and in corners. Needs baked mesh maps.",
    );
    let amount = m.amount("Dust", 0.45);
    let corners = m.amount("In corners", 0.6);
    let n = m.count("Scale", 6.0, 1.0, 64.0);
    let up = m.node(
        NodeKind::Facing {
            direction: [0.0, 1.0, 0.0],
        },
        [],
    );
    let top = m.node(
        NodeKind::Levels,
        [("value", up.into()), ("low", 0.6.into())],
    );
    let maps = m.node(NodeKind::MeshMaps, []);
    let hidden = m.times(maps.at("shade"), corners);
    let both = m.math(MathOp::Maximum, top, hidden);
    let noise = m.noise(Smooth, 41, n, 6.0);
    let uneven = m.spread(noise, 0.3, 1.3);
    let all = m.times(both, uneven);
    let mask = m.cut(all, amount, 0.35);
    m.give_mask(mask);
    m.done("dirt snow top dusty old", out);

    let mut m = Maker::new("Rain Streaks", MASKS, "Dirt washed down the sides.");
    let amount = m.amount("Amount", 0.5);
    let n = m.count("Streaks", 24.0, 2.0, 64.0);
    let long = m.count("Shortness", 2.0, 1.0, 16.0);
    let stretched = m.node(
        NodeKind::Transform,
        [("across", n.into()), ("up", long.into())],
    );
    let streaks = m.noise_at(stretched, 42, 1.0, 4.0);
    let up = m.node(
        NodeKind::Facing {
            direction: [0.0, 1.0, 0.0],
        },
        [],
    );
    let off = m.minus(up, 0.5);
    let off = m.node(
        NodeKind::Math {
            op: MathOp::Absolute,
        },
        [("a", off.into())],
    );
    let side = m.node(
        NodeKind::Levels,
        [
            ("value", off.into()),
            ("low", 0.15.into()),
            ("high", 0.4.into()),
            ("from", 1.0.into()),
            ("to", 0.0.into()),
        ],
    );
    let cut = m.cut(streaks, amount, 0.6);
    let patches = m.noise(Smooth, 43, 3.0, 3.0);
    let patches = m.spread(patches, 0.2, 1.2);
    let mask = m.times(cut, side);
    let mask = m.times(mask, patches);
    m.give_mask(mask);
    m.done("leak drip water stain dirty wall", out);

    let mut m = Maker::new("Grunge", MASKS, "Smeared, uneven dirt.");
    let amount = m.amount("Amount", 0.5);
    let sharp = m.amount("Contrast", 0.5);
    let n = m.count("Scale", 4.0, 1.0, 32.0);
    let smear = m.range("Smear", 0.15, 0.0, 0.5);
    let warp = m.node(
        NodeKind::Warp { seed: 44 },
        [
            ("strength", smear.into()),
            ("scale", 3.0.into()),
            ("detail", 5.0.into()),
        ],
    );
    let wide = m.node(
        NodeKind::Noise {
            style: Turbulent,
            seed: 45,
        },
        [
            ("position", warp.into()),
            ("scale", n.into()),
            ("detail", 7.0.into()),
        ],
    );
    let fine = m.noise(Smooth, 46, 32.0, 4.0);
    let both = m.blend(Mix::Overlay, wide, fine, 0.6);
    let mask = m.cut(both, amount, sharp);
    m.give_mask(mask);
    m.done("dirt smudge stains old uneven", out);

    let mut m = Maker::new("Cracks", MASKS, "A net of cracks.");
    let n = m.count("Scale", 6.0, 1.0, 48.0);
    let width = m.amount("Width", 0.25);
    let bent = m.range("Crookedness", 0.05, 0.0, 0.3);
    let gone = m.amount("Broken off", 0.35);
    let warp = m.node(
        NodeKind::Warp { seed: 47 },
        [
            ("strength", bent.into()),
            ("scale", 8.0.into()),
            ("detail", 5.0.into()),
        ],
    );
    let cells = m.node(
        NodeKind::Cells { seed: 48 },
        [
            ("position", warp.into()),
            ("scale", n.into()),
            ("irregular", 1.0.into()),
        ],
    );
    let lines = m.cut(cells.at("borders"), width, 0.95);
    let patches = m.noise(Smooth, 49, 3.0, 4.0);
    let kept = m.node(NodeKind::Math { op: MathOp::Invert }, [("a", gone.into())]);
    let kept = m.cut(patches, kept, 0.8);
    let mask = m.times(lines, kept);
    m.give_mask(mask);
    m.done("crack broken dry mud glass", out);

    let mut m = Maker::new(
        "Fine Scratches",
        MASKS,
        "Short scratches in one or many directions.",
    );
    let n = m.count("Count", 14.0, 1.0, 64.0);
    let length = m.amount("Length", 0.8);
    let width = m.amount("Width", 0.15);
    let disorder = m.amount("Disorder", 0.6);
    let density = m.amount("Density", 0.6);
    let turn = m.range("Direction", 0.0, -180.0, 180.0);
    let at = m.node(NodeKind::Transform, [("turn", turn.into())]);
    let scratches = m.node(
        NodeKind::Scratches { seed: 50 },
        [
            ("position", at.into()),
            ("count", n.into()),
            ("length", length.into()),
            ("width", width.into()),
            ("disorder", disorder.into()),
            ("density", density.into()),
        ],
    );
    m.give_mask(scratches);
    m.done("scratch scuff worn brushed", out);

    let mut m = Maker::new("Splatter", MASKS, "Drops of every size.");
    let amount = m.amount("Amount", 0.5);
    let n = m.count("Scale", 8.0, 1.0, 48.0);
    let ragged = m.range("Raggedness", 0.03, 0.0, 0.2);
    let warp = m.node(
        NodeKind::Warp { seed: 51 },
        [
            ("strength", ragged.into()),
            ("scale", 12.0.into()),
            ("detail", 4.0.into()),
        ],
    );
    let drops = |m: &mut Maker, seed: u32, times: f32, size: f32| {
        let count = m.times(n, times);
        m.node(
            NodeKind::Shapes {
                shape: Shape::Circle,
                seed,
            },
            [
                ("position", warp.into()),
                ("count", count.into()),
                ("size", size.into()),
                ("softness", 0.1.into()),
                ("scatter", 1.0.into()),
                ("density", amount.into()),
            ],
        )
    };
    let large = drops(&mut m, 52, 1.0, 0.8);
    let small = drops(&mut m, 53, 4.0, 0.6);
    let mask = m.math(MathOp::Maximum, large, small);
    m.give_mask(mask);
    m.done("paint drops spray mud blood spots", out);

    let mut m = Maker::new(
        "Random Parts",
        MASKS,
        "Another gray for every ID color. Needs a baked ID map.",
    );
    let low = m.amount("Darkest", 0.0);
    let high = m.amount("Lightest", 1.0);
    let id = m.node(NodeKind::IdColor, []);
    let mask = m.node(
        NodeKind::Levels,
        [
            ("value", id.at("random").into()),
            ("from", low.into()),
            ("to", high.into()),
        ],
    );
    m.give_mask(mask);
    m.done("variation id object part", out);
}

fn filters(out: &mut Vec<Preset>) {
    use Channel::{BaseColor, Height, Roughness};

    let mut m = Maker::new(
        "Two Colors",
        FILTERS,
        "The colors below, as shades between two.",
    );
    let dark = m.color("Dark", 0x1c2440);
    let light = m.color("Light", 0xf2c078);
    let contrast = m.range("Contrast", 1.0, 0.0, 2.0);
    let below = m.below(BaseColor, 0.0);
    let look = m.node(
        NodeKind::Adjust,
        [
            ("color", below.into()),
            ("saturation", 0.0.into()),
            ("contrast", contrast.into()),
        ],
    );
    let grey = m.node(NodeKind::Math { op: MathOp::Root }, [("a", look.into())]);
    let toned = m.mix(dark, light, grey);
    m.give(BaseColor, toned);
    m.done("duotone tint grade", out);

    let mut m = Maker::new(
        "Uneven Color",
        FILTERS,
        "The colors below, faded and darkened in patches.",
    );
    let amount = m.amount("Amount", 0.5);
    let n = m.count("Scale", 5.0, 1.0, 48.0);
    let below = m.below(BaseColor, 0.0);
    let noise = m.noise(NoiseStyle::Smooth, 60, n, 6.0);
    let lighter = m.spread(noise, -0.25, 0.25);
    let lighter = m.times(lighter, amount);
    let other = m.noise(NoiseStyle::Smooth, 61, n, 4.0);
    let hue = m.spread(other, -0.06, 0.06);
    let hue = m.times(hue, amount);
    let faded = m.spread(other, 1.3, 0.6);
    let look = m.node(
        NodeKind::Adjust,
        [
            ("color", below.into()),
            ("hue", hue.into()),
            ("saturation", faded.into()),
            ("brightness", lighter.into()),
        ],
    );
    m.give(BaseColor, look);
    m.done("weathered faded sun bleached variation", out);

    let mut m = Maker::new("Halftone", FILTERS, "The colors below, as printed dots.");
    let n = m.count("Dots", 48.0, 4.0, 200.0);
    let paper = m.color("Paper", 0xf4efe3);
    let ink = m.color("Ink", 0x1b1b1e);
    let below = m.below(BaseColor, 0.004);
    let bright = m.node(NodeKind::Math { op: MathOp::Root }, [("a", below.into())]);
    let dark = m.node(
        NodeKind::Math { op: MathOp::Invert },
        [("a", bright.into())],
    );
    let size = m.times(dark, 1.5);
    let dots = m.node(
        NodeKind::Shapes {
            shape: Shape::Circle,
            seed: 0,
        },
        [
            ("count", n.into()),
            ("size", size.into()),
            ("softness", 0.0.into()),
        ],
    );
    let look = m.mix(paper, ink, dots);
    m.give(BaseColor, look);
    m.done("comic print newspaper dots pop art", out);

    let mut m = Maker::new(
        "Cel Shades",
        FILTERS,
        "The colors below in a few flat steps, with darker outlines.",
    );
    let steps = m.count("Steps", 5.0, 2.0, 16.0);
    let line = m.amount("Outlines", 0.6);
    let below = m.below(BaseColor, 0.0);
    let soft = m.below(BaseColor, 0.004);
    let look = m.node(NodeKind::Math { op: MathOp::Root }, [("a", below.into())]);
    let stepped = m.node(
        NodeKind::Posterize,
        [("value", look.into()), ("steps", steps.into())],
    );
    let back = m.times(stepped, stepped);
    let apart = m.math(MathOp::Difference, below, soft);
    let edge = m.node(
        NodeKind::Levels,
        [
            ("value", apart.into()),
            ("low", 0.02.into()),
            ("high", 0.12.into()),
        ],
    );
    let edge = m.times(edge, line);
    let inked = m.mix(back, rgb(0x101014), edge);
    m.give(BaseColor, inked);
    m.done("cartoon toon comic posterize ink", out);

    let mut m = Maker::new(
        "Clarity",
        FILTERS,
        "Brings out the shapes in the colors below.",
    );
    let amount = m.range("Amount", 0.8, 0.0, 3.0);
    let below = m.below(BaseColor, 0.0);
    let soft = m.below(BaseColor, 0.02);
    let apart = m.minus(below, soft);
    let more = m.times(apart, amount);
    let look = m.plus(below, more);
    m.give(BaseColor, look);
    m.done("sharpen local contrast detail", out);

    let mut m = Maker::new(
        "Gloss from Color",
        FILTERS,
        "Roughness made of how bright the colors below are.",
    );
    let dark = m.amount("Dark places", 0.85);
    let light = m.amount("Bright places", 0.35);
    let below = m.below(BaseColor, 0.0);
    let look = m.node(NodeKind::Math { op: MathOp::Root }, [("a", below.into())]);
    let rough = m.mix(dark, light, look);
    m.give(Roughness, rough);
    m.done("roughness convert photo", out);

    let mut m = Maker::new(
        "Dirt in Relief",
        FILTERS,
        "A color in the hollows of the height below.",
    );
    let dirt = m.color("Dirt", 0x2a1f16);
    let amount = m.range("Amount", 0.6, 0.0, 1.0);
    let depth = m.range("Depth", 0.3, 0.02, 1.0);
    let below = m.below(Height, 0.0);
    let around = m.below(Height, 0.01);
    let hollow = m.minus(around, below);
    let deep = m.node(
        NodeKind::Levels,
        [("value", hollow.into()), ("high", depth.into())],
    );
    let there = m.times(deep, amount);
    m.give(BaseColor, dirt);
    m.give(Roughness, 0.95);
    m.give_mask(there);
    m.done("cavity grime height crevice", out);

    let mut m = Maker::new(
        "Moss on Color",
        FILTERS,
        "Moss where the surface faces up, thicker in the dark places below.",
    );
    let moss = m.color("Moss", 0x4c6b22);
    let young = m.color("Young moss", 0x8ba53c);
    let amount = m.amount("Amount", 0.5);
    let n = m.count("Scale", 8.0, 1.0, 48.0);
    let relief = m.amount("Relief", 0.3);
    let up = m.node(
        NodeKind::Facing {
            direction: [0.0, 1.0, 0.0],
        },
        [],
    );
    let noise = m.noise(NoiseStyle::Smooth, 62, n, 6.0);
    let fine = m.noise(NoiseStyle::Turbulent, 63, 32.0, 4.0);
    let below = m.below(BaseColor, 0.0);
    let dark = m.node(NodeKind::Math { op: MathOp::Invert }, [("a", below.into())]);
    let likes = m.times(up, dark);
    let likes = m.blend(Mix::Overlay, likes, noise, 1.0);
    let there = m.cut(likes, amount, 0.75);
    let tone = m.mix(moss, young, fine);
    let height = m.times(fine, relief);
    m.give(BaseColor, tone);
    m.give(Roughness, 0.95);
    m.give(Channel::Metallic, 0.0);
    m.give(Height, height);
    m.give_mask(there);
    m.done("plant green overgrown lichen", out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_graph_is_sound_and_has_a_name_of_its_own() {
        let all = presets();
        for (k, p) in all.iter().enumerate() {
            let g = &p.graph;
            g.validate(&[])
                .unwrap_or_else(|e| panic!("{}: {e}", g.name));
            assert!(g.outputs().next().is_some(), "{} gives nothing", g.name);
            assert!(!g.info.is_empty() && !p.tags.is_empty(), "{}", g.name);
            assert!(all[..k].iter().all(|q| q.graph.name != g.name));
            // What it offers is used, and what it uses is offered.
            for param in &g.params {
                assert!(
                    g.nodes.iter().any(
                        |n| matches!(&n.kind, NodeKind::Parameter { key } if *key == param.key)
                    ),
                    "{}: {}",
                    g.name,
                    param.name
                );
            }
            // Every node leads to an output.
            for n in &g.nodes {
                let read = matches!(n.kind, NodeKind::Output { .. })
                    || g.nodes.iter().any(|m| {
                        m.inputs
                            .values()
                            .any(|i| matches!(i, Input::Link { node, .. } if *node == n.id))
                    });
                assert!(
                    read,
                    "{}: nothing reads the {} node",
                    g.name,
                    n.kind.label()
                );
            }
            assert_eq!(p.graph.group == FILTERS, g.reads_below(&[]), "{}", g.name);
        }
        assert!(all.len() >= 30);
    }
}
