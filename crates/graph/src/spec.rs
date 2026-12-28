//! What each kind of node is called, takes and gives: for the editor, for scripts, and for putting
//! a graph together.

use crate::{Between, Graph, GraphId, Mix, NodeKind, Param, RampShape, Shape, Wave};
use cadmium_material::Channel;
use cadmium_painting::{BuiltinAlpha, SurfaceTexture, TextureSource};
use cadmium_procedural::NoiseStyle;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// What goes through a wire. Any output can be wired to any input: a value stands for a grey, and
/// a colour for its brightness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SocketKind {
    /// One number.
    #[default]
    Value,
    /// A linear colour, or a direction.
    Color,
    /// A place in the pattern. Without a wire: where the point is.
    Position,
}

impl SocketKind {
    pub fn label(self) -> &'static str {
        match self {
            SocketKind::Value => "Value",
            SocketKind::Color => "Color",
            SocketKind::Position => "Position",
        }
    }
}

/// An input of a node.
#[derive(Debug, Clone, PartialEq)]
pub struct InputSpec {
    /// What files and scripts call it.
    pub name: Cow<'static, str>,
    pub label: Cow<'static, str>,
    pub kind: SocketKind,
    /// What it is without a wire or a value.
    pub default: [f32; 3],
    /// The range the editor offers for a value.
    pub min: f32,
    pub max: f32,
    pub whole: bool,
}

/// An output of a node.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputSpec {
    pub name: Cow<'static, str>,
    pub label: Cow<'static, str>,
    /// `None`: as wide as what the node is given (a colour if one of its inputs is one).
    pub kind: Option<SocketKind>,
}

fn value(name: &'static str, label: &'static str, default: f32, min: f32, max: f32) -> InputSpec {
    InputSpec {
        name: name.into(),
        label: label.into(),
        kind: SocketKind::Value,
        default: [default; 3],
        min,
        max,
        whole: false,
    }
}

fn whole(name: &'static str, label: &'static str, default: f32, min: f32, max: f32) -> InputSpec {
    InputSpec {
        whole: true,
        ..value(name, label, default, min, max)
    }
}

fn color(name: &'static str, label: &'static str, default: [f32; 3]) -> InputSpec {
    InputSpec {
        kind: SocketKind::Color,
        default,
        ..value(name, label, 0.0, 0.0, 1.0)
    }
}

fn position() -> InputSpec {
    InputSpec {
        kind: SocketKind::Position,
        ..value("position", "Position", 0.0, 0.0, 1.0)
    }
}

fn out(name: &'static str, label: &'static str, kind: SocketKind) -> OutputSpec {
    OutputSpec {
        name: name.into(),
        label: label.into(),
        kind: Some(kind),
    }
}

fn same(name: &'static str, label: &'static str) -> OutputSpec {
    OutputSpec {
        name: name.into(),
        label: label.into(),
        kind: None,
    }
}

/// What a channel's output takes.
pub(crate) fn channel_kind(channel: Option<Channel>) -> SocketKind {
    match channel {
        Some(c) if c.components() == 3 => SocketKind::Color,
        _ => SocketKind::Value,
    }
}

/// What an output of a graph is called, and what it is without a wire.
fn output_input(channel: Option<Channel>) -> InputSpec {
    let default = match channel {
        Some(c) => c.default_value().truncate().to_array(),
        None => [1.0; 3],
    };
    InputSpec {
        kind: channel_kind(channel),
        default,
        min: if channel == Some(Channel::Height) {
            -1.0
        } else {
            0.0
        },
        ..value("value", "Value", 0.0, 0.0, 1.0)
    }
}

/// The name an output of a graph has when the graph is a node of another.
pub(crate) fn output_name(channel: Option<Channel>) -> &'static str {
    channel.map_or("mask", Channel::key)
}

fn param_input(p: &Param) -> InputSpec {
    InputSpec {
        name: p.key.clone().into(),
        label: p.name.clone().into(),
        kind: p.kind,
        default: p.default,
        min: p.min,
        max: p.max,
        whole: p.whole,
    }
}

impl NodeKind {
    /// Its inputs, in order (`graphs`: those a graph used as a node is found in).
    pub fn inputs(&self, graphs: &[Graph]) -> Vec<InputSpec> {
        match self {
            NodeKind::Parameter { .. }
            | NodeKind::Position
            | NodeKind::MeshMaps
            | NodeKind::Facing { .. }
            | NodeKind::Extent { .. }
            | NodeKind::IdColor
            | NodeKind::Below { .. } => Vec::new(),
            NodeKind::Value => vec![value("value", "Value", 0.5, 0.0, 1.0)],
            NodeKind::Color => vec![color("color", "Color", [0.5; 3])],
            NodeKind::Image { .. } => vec![position()],
            NodeKind::Noise { .. } => vec![
                position(),
                whole("scale", "Scale", 8.0, 1.0, 64.0),
                whole("detail", "Detail", 4.0, 1.0, 8.0),
                value("roughness", "Roughness", 0.55, 0.0, 1.0),
            ],
            NodeKind::Cells { .. } => vec![
                position(),
                whole("scale", "Scale", 8.0, 1.0, 64.0),
                value("irregular", "Irregularity", 0.9, 0.0, 1.0),
            ],
            NodeKind::Bricks { .. } => vec![
                position(),
                whole("columns", "Columns", 4.0, 1.0, 64.0),
                whole("rows", "Rows", 8.0, 1.0, 64.0),
                value("shift", "Shift of every other row", 0.5, 0.0, 1.0),
                value("gap", "Gap", 0.08, 0.0, 1.0),
                value("bevel", "Bevel", 0.1, 0.0, 1.0),
            ],
            NodeKind::Shapes { .. } => vec![
                position(),
                whole("count", "Count", 8.0, 1.0, 64.0),
                value("size", "Size", 0.7, 0.0, 1.5),
                value("softness", "Softness", 0.05, 0.0, 1.0),
                value("scatter", "Scatter", 0.0, 0.0, 1.0),
                value("density", "Density", 1.0, 0.0, 1.0),
            ],
            NodeKind::Hexagons { .. } => vec![
                position(),
                whole("columns", "Columns", 8.0, 1.0, 64.0),
                value("gap", "Gap", 0.08, 0.0, 1.0),
                value("bevel", "Bevel", 0.1, 0.0, 1.0),
            ],
            NodeKind::Weave { .. } => vec![
                position(),
                whole("threads", "Threads", 16.0, 2.0, 128.0),
                value("width", "Thread width", 0.85, 0.05, 1.0),
            ],
            NodeKind::Waves { .. } => vec![
                position(),
                whole("across", "Waves across", 8.0, 0.0, 64.0),
                whole("up", "Waves up", 0.0, 0.0, 64.0),
                value("phase", "Phase", 0.0, 0.0, 1.0),
            ],
            NodeKind::Checker => vec![
                position(),
                whole("columns", "Columns", 8.0, 1.0, 64.0),
                whole("rows", "Rows", 8.0, 1.0, 64.0),
            ],
            NodeKind::Ramp { .. } => vec![position()],
            NodeKind::Scratches { .. } => vec![
                position(),
                whole("count", "Count", 12.0, 1.0, 64.0),
                value("length", "Length", 0.7, 0.0, 1.0),
                value("width", "Width", 0.2, 0.0, 1.0),
                value("disorder", "Disorder", 0.3, 0.0, 1.0),
                value("density", "Density", 0.7, 0.0, 1.0),
            ],
            NodeKind::Warp { .. } => vec![
                position(),
                value("strength", "Strength", 0.05, 0.0, 0.5),
                whole("scale", "Scale", 4.0, 1.0, 64.0),
                whole("detail", "Detail", 3.0, 1.0, 8.0),
            ],
            NodeKind::Push => vec![
                position(),
                value("value", "Value", 0.0, 0.0, 1.0),
                value("x", "Along X", 0.1, -1.0, 1.0),
                value("y", "Along Y", 0.0, -1.0, 1.0),
                value("z", "Along Z", 0.0, -1.0, 1.0),
            ],
            NodeKind::Transform => vec![
                position(),
                whole("across", "Repeats across", 1.0, 1.0, 32.0),
                whole("up", "Repeats up", 1.0, 1.0, 32.0),
                value("turn", "Turn (degrees)", 0.0, -180.0, 180.0),
                value("x", "Shift X", 0.0, -1.0, 1.0),
                value("y", "Shift Y", 0.0, -1.0, 1.0),
            ],
            NodeKind::Levels => vec![
                color("value", "Value", [0.0; 3]),
                value("low", "Black at", 0.0, 0.0, 1.0),
                value("high", "White at", 1.0, 0.0, 1.0),
                value("gamma", "Midtones", 1.0, 0.1, 4.0),
                value("from", "Lowest", 0.0, 0.0, 1.0),
                value("to", "Highest", 1.0, 0.0, 1.0),
            ],
            NodeKind::Threshold => vec![
                value("value", "Value", 0.0, 0.0, 1.0),
                value("level", "Coverage", 0.5, 0.0, 1.0),
                value("contrast", "Contrast", 0.7, 0.0, 1.0),
            ],
            NodeKind::Curve { .. } => vec![value("value", "Value", 0.0, 0.0, 1.0)],
            NodeKind::Posterize => vec![
                color("value", "Value", [0.0; 3]),
                whole("steps", "Steps", 4.0, 2.0, 32.0),
            ],
            NodeKind::Gradient { .. } => vec![value("value", "Value", 0.0, 0.0, 1.0)],
            NodeKind::Adjust => vec![
                color("color", "Color", [0.5; 3]),
                value("hue", "Hue", 0.0, -0.5, 0.5),
                value("saturation", "Saturation", 1.0, 0.0, 2.0),
                value("brightness", "Brightness", 0.0, -1.0, 1.0),
                value("contrast", "Contrast", 1.0, 0.0, 2.0),
            ],
            NodeKind::Blend { .. } => vec![
                color("below", "Below", [0.0; 3]),
                color("above", "Above", [1.0; 3]),
                value("amount", "Amount", 1.0, 0.0, 1.0),
            ],
            NodeKind::Split => vec![color("color", "Color", [0.0; 3])],
            NodeKind::Combine => vec![
                value("x", "Red", 0.0, 0.0, 1.0),
                value("y", "Green", 0.0, 0.0, 1.0),
                value("z", "Blue", 0.0, 0.0, 1.0),
            ],
            NodeKind::Math { op } => {
                let mut inputs = vec![color("a", "A", [0.0; 3])];
                if op.takes_two() {
                    let neutral = match op {
                        crate::MathOp::Multiply
                        | crate::MathOp::Divide
                        | crate::MathOp::Minimum
                        | crate::MathOp::Power
                        | crate::MathOp::Remainder => 1.0,
                        crate::MathOp::Greater => 0.5,
                        _ => 0.0,
                    };
                    inputs.push(color("b", "B", [neutral; 3]));
                }
                inputs
            }
            NodeKind::Random { .. } => vec![value("value", "Value", 0.0, 0.0, 1.0)],
            NodeKind::Graph { graph } => find(graphs, *graph)
                .map(|g| g.params.iter().map(param_input).collect())
                .unwrap_or_default(),
            NodeKind::Output { channel } => vec![output_input(*channel)],
        }
    }

    /// Its outputs, in order. `of` is the graph the node is in (for its parameters).
    pub fn outputs(&self, of: &Graph, graphs: &[Graph]) -> Vec<OutputSpec> {
        use SocketKind::{Color, Position, Value};
        match self {
            NodeKind::Parameter { key } => {
                let kind = of.param(key).map_or(Value, |p| p.kind);
                vec![out("value", "Value", kind)]
            }
            NodeKind::Value => vec![out("value", "Value", Value)],
            NodeKind::Color => vec![out("color", "Color", Color)],
            NodeKind::Position => vec![
                out("position", "Position", Position),
                out("x", "X", Value),
                out("y", "Y", Value),
                out("z", "Z", Value),
            ],
            NodeKind::MeshMaps => vec![
                out("edges", "Edges", Value),
                out("cavities", "Cavities", Value),
                out("shade", "Shade", Value),
                out("occlusion", "Occlusion map", Value),
                out("curvature", "Curvature map", Value),
                out("thickness", "Thickness map", Value),
            ],
            NodeKind::Facing { .. } | NodeKind::Extent { .. } => vec![out("value", "Value", Value)],
            NodeKind::IdColor => {
                vec![out("color", "Color", Color), out("random", "Random", Value)]
            }
            NodeKind::Below { channel, .. } => {
                vec![out("value", "Value", channel_kind(Some(*channel)))]
            }
            NodeKind::Image { texture, .. } => {
                let kind = match texture.component {
                    cadmium_painting::Component::Color => Color,
                    _ => Value,
                };
                vec![out("color", "Color", kind), out("alpha", "Alpha", Value)]
            }
            NodeKind::Noise { .. } => vec![out("value", "Value", Value)],
            NodeKind::Cells { .. } => vec![
                out("random", "Random", Value),
                out("borders", "Borders", Value),
                out("middles", "Middles", Value),
            ],
            NodeKind::Bricks { .. } => vec![
                out("shape", "Shape", Value),
                out("random", "Random", Value),
                out("x", "Across a brick", Value),
                out("y", "Up a brick", Value),
            ],
            NodeKind::Shapes { .. } | NodeKind::Hexagons { .. } => vec![
                out("shape", "Shape", Value),
                out("random", "Random", Value),
                out("dome", "Dome", Value),
            ],
            NodeKind::Weave { .. } => vec![
                out("height", "Height", Value),
                out("shape", "Threads", Value),
                out("lengthwise", "Lengthwise", Value),
                out("random", "Random", Value),
            ],
            NodeKind::Waves { .. } => vec![
                out("value", "Value", Value),
                out("random", "Random", Value),
                out("across", "Across a wave", Value),
            ],
            NodeKind::Checker | NodeKind::Ramp { .. } => vec![out("value", "Value", Value)],
            NodeKind::Scratches { .. } => {
                vec![out("value", "Value", Value), out("random", "Random", Value)]
            }
            NodeKind::Warp { .. } | NodeKind::Push | NodeKind::Transform => {
                vec![out("position", "Position", Position)]
            }
            NodeKind::Levels
            | NodeKind::Posterize
            | NodeKind::Blend { .. }
            | NodeKind::Math { .. } => vec![same("value", "Value")],
            NodeKind::Threshold | NodeKind::Curve { .. } => vec![out("value", "Value", Value)],
            NodeKind::Gradient { .. } | NodeKind::Adjust | NodeKind::Combine => {
                vec![out("color", "Color", Color)]
            }
            NodeKind::Split => vec![
                out("x", "Red", Value),
                out("y", "Green", Value),
                out("z", "Blue", Value),
            ],
            NodeKind::Random { .. } => {
                vec![out("value", "Value", Value), out("color", "Color", Color)]
            }
            NodeKind::Graph { graph } => find(graphs, *graph)
                .map(|g| {
                    g.outputs()
                        .map(|c| OutputSpec {
                            name: output_name(c).into(),
                            label: c.map_or("Mask", Channel::display_name).into(),
                            kind: Some(channel_kind(c)),
                        })
                        .collect()
                })
                .unwrap_or_default(),
            NodeKind::Output { .. } => Vec::new(),
        }
    }

    /// What it is called.
    pub fn label(&self) -> &'static str {
        match self {
            NodeKind::Parameter { .. } => "Parameter",
            NodeKind::Value => "Value",
            NodeKind::Color => "Color",
            NodeKind::Position => "Position",
            NodeKind::MeshMaps => "Mesh Maps",
            NodeKind::Facing { .. } => "Facing",
            NodeKind::Extent { .. } => "Height in Model",
            NodeKind::IdColor => "ID Color",
            NodeKind::Below { .. } => "Layers Below",
            NodeKind::Image { .. } => "Image",
            NodeKind::Noise { .. } => "Noise",
            NodeKind::Cells { .. } => "Cells",
            NodeKind::Bricks { .. } => "Bricks",
            NodeKind::Shapes { .. } => "Shapes",
            NodeKind::Hexagons { .. } => "Hexagons",
            NodeKind::Weave { .. } => "Weave",
            NodeKind::Waves { .. } => "Waves",
            NodeKind::Checker => "Checker",
            NodeKind::Ramp { .. } => "Ramp",
            NodeKind::Scratches { .. } => "Scratches",
            NodeKind::Warp { .. } => "Warp",
            NodeKind::Push => "Push",
            NodeKind::Transform => "Transform",
            NodeKind::Levels => "Levels",
            NodeKind::Threshold => "Threshold",
            NodeKind::Curve { .. } => "Curve",
            NodeKind::Posterize => "Posterize",
            NodeKind::Gradient { .. } => "Gradient",
            NodeKind::Adjust => "Adjust Color",
            NodeKind::Blend { .. } => "Blend",
            NodeKind::Split => "Split Color",
            NodeKind::Combine => "Combine Color",
            NodeKind::Math { .. } => "Math",
            NodeKind::Random { .. } => "Random",
            NodeKind::Graph { .. } => "Graph",
            NodeKind::Output { .. } => "Output",
        }
    }

    /// What it is for, in a sentence.
    pub fn info(&self) -> &'static str {
        match self {
            NodeKind::Parameter { .. } => "What the layer or mask using the graph has set.",
            NodeKind::Value => "One number, for several inputs.",
            NodeKind::Color => "One color, for several inputs.",
            NodeKind::Position => "Where a point is in the pattern. Whole numbers count repeats.",
            NodeKind::MeshMaps => "The baked occlusion, curvature and thickness. Needs a bake.",
            NodeKind::Facing { .. } => "White where the surface faces a direction.",
            NodeKind::Extent { .. } => "From black to white across the model, along a direction.",
            NodeKind::IdColor => "The baked ID color, and a random value for each. Needs a bake.",
            NodeKind::Below { .. } => {
                "In a fill: a channel of the layers below. In a mask: the mask so far."
            }
            NodeKind::Image { .. } => "An image of the project.",
            NodeKind::Noise { .. } => "Clouds, grunge or veins.",
            NodeKind::Cells { .. } => "Irregular cells, their borders and their middles.",
            NodeKind::Bricks { .. } => "Bricks, planks or tiles, with a random value for each.",
            NodeKind::Shapes { .. } => "A shape in rows, or scattered.",
            NodeKind::Hexagons { .. } => "Six-sided tiles, with a random value for each.",
            NodeKind::Weave { .. } => "Threads going over and under each other.",
            NodeKind::Waves { .. } => "Stripes. With a ramp as their phase: rings.",
            NodeKind::Checker => "Black and white squares.",
            NodeKind::Ramp { .. } => "From black to white across one repeat.",
            NodeKind::Scratches { .. } => "Short, thin lines.",
            NodeKind::Warp { .. } => "Moves the pattern wired after it about by noise.",
            NodeKind::Push => "Moves the pattern wired after it by a value.",
            NodeKind::Transform => "Scales, turns and shifts the pattern wired after it.",
            NodeKind::Levels => "Sets what is black and what is white, and the range in between.",
            NodeKind::Threshold => "Cuts a value into a mask.",
            NodeKind::Curve { .. } => "Shapes a value by a curve.",
            NodeKind::Posterize => "Leaves a few steps of a value or color.",
            NodeKind::Gradient { .. } => "Gives every value a color.",
            NodeKind::Adjust => "Hue, saturation, brightness and contrast.",
            NodeKind::Blend { .. } => "Lays one value or color over another.",
            NodeKind::Split => "The red, green and blue of a color.",
            NodeKind::Combine => "A color of red, green and blue, or a normal of X, Y and Z.",
            NodeKind::Math { .. } => "Arithmetic with values or colors.",
            NodeKind::Random { .. } => "Turns each value into a random one.",
            NodeKind::Graph { .. } => "Another graph of the project.",
            NodeKind::Output { .. } => "What the graph gives a channel, or a mask.",
        }
    }

    /// The setting that says most about it, for its title.
    pub fn detail(&self) -> Option<&'static str> {
        match self {
            NodeKind::Noise { style, .. } => Some(style.label()),
            NodeKind::Shapes { shape, .. } => Some(shape.label()),
            NodeKind::Waves { wave, .. } => Some(wave.label()),
            NodeKind::Ramp { shape } => Some(shape.label()),
            NodeKind::Blend { mode } => Some(mode.label()),
            NodeKind::Math { op } => Some(op.label()),
            NodeKind::Below { channel, .. } => Some(channel.display_name()),
            NodeKind::Output { channel } => Some(channel.map_or("Mask", Channel::display_name)),
            _ => None,
        }
    }
}

pub(crate) fn find(graphs: &[Graph], id: GraphId) -> Option<&Graph> {
    graphs.iter().find(|g| g.id == id)
}

/// One of each kind of node that can be added on its own, with usual settings, under the headings
/// of the editor's menu. (Parameters, graphs and outputs depend on the graph.)
pub fn catalogue() -> Vec<(&'static str, Vec<NodeKind>)> {
    let (black, white) = ([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]);
    vec![
        (
            "Surface",
            vec![
                NodeKind::MeshMaps,
                NodeKind::Facing {
                    direction: [0.0, 1.0, 0.0],
                },
                NodeKind::Extent {
                    direction: [0.0, 1.0, 0.0],
                },
                NodeKind::IdColor,
                NodeKind::Below {
                    channel: Channel::BaseColor,
                    blur: 0.0,
                },
            ],
        ),
        (
            "Pattern",
            vec![
                NodeKind::Noise {
                    style: NoiseStyle::Smooth,
                    seed: 0,
                },
                NodeKind::Cells { seed: 0 },
                NodeKind::Bricks { seed: 0 },
                NodeKind::Shapes {
                    shape: Shape::Circle,
                    seed: 0,
                },
                NodeKind::Hexagons { seed: 0 },
                NodeKind::Weave { seed: 0 },
                NodeKind::Waves {
                    wave: Wave::Sine,
                    seed: 0,
                },
                NodeKind::Checker,
                NodeKind::Ramp {
                    shape: RampShape::Linear,
                },
                NodeKind::Scratches { seed: 0 },
                NodeKind::Image {
                    texture: SurfaceTexture::new(TextureSource::Builtin(BuiltinAlpha::ALL[0])),
                    repeats: 1.0,
                    normal: false,
                },
            ],
        ),
        (
            "Position",
            vec![
                NodeKind::Position,
                NodeKind::Warp { seed: 0 },
                NodeKind::Push,
                NodeKind::Transform,
            ],
        ),
        (
            "Value",
            vec![
                NodeKind::Value,
                NodeKind::Levels,
                NodeKind::Threshold,
                NodeKind::Curve {
                    points: [0.0, 0.25, 0.5, 0.75, 1.0],
                },
                NodeKind::Posterize,
                NodeKind::Math {
                    op: crate::MathOp::Multiply,
                },
                NodeKind::Random { seed: 0 },
            ],
        ),
        (
            "Color",
            vec![
                NodeKind::Color,
                NodeKind::Gradient {
                    stops: vec![black, white],
                    between: Between::Linear,
                },
                NodeKind::Blend { mode: Mix::Normal },
                NodeKind::Adjust,
                NodeKind::Split,
                NodeKind::Combine,
            ],
        ),
    ]
}
