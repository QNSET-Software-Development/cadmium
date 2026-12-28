//! Procedural graphs: patterns, masks and filters built of nodes.
//!
//! A [`Graph`] is data: nodes with settings, wires between them, and the parameters it offers to
//! whoever uses it. A [`GraphUse`] is one use of it, with values of its own for the parameters:
//! as the content of a fill layer (its outputs are channels), or as an effect of a mask (its
//! output is the mask's value). A graph that reads what is below it is a filter.
//!
//! Evaluation has three steps, so that nothing about nodes is known to the compositors:
//!
//! 1. [`Flat::of`] puts the graph together: graphs used as nodes are written out, parameters are
//!    their values, and the nodes no output needs are gone.
//! 2. [`Program::of`] turns that into a list of ops over a few registers, for the outputs asked
//!    for.
//! 3. [`Prepared`] runs the ops for a point of the surface. The GPU runs the same list
//!    (`shaders/compute/graph.wgsl`).
//!
//! Like generators, graphs are pure functions of their settings and the surface: they follow
//! every change of the mesh, its baked maps and the resolution.

mod arrange;
mod eval;
mod flat;
mod library;
mod noise;
mod program;
mod spec;

pub use eval::{Prepared, Setting};
pub use flat::{Flat, FlatInput, FlatNode, GraphError, Part};
pub use library::{Preset, presets};
pub use program::{
    Code, MAX_OPS, MAX_REGISTERS, MAX_TARGETS, Op, Operand, Program, ProgramPicture, Swizzle,
};
pub use spec::{InputSpec, OutputSpec, SocketKind, catalogue};

use cadmium_material::Channel;
use cadmium_painting::SurfaceTexture;
use cadmium_procedural::NoiseStyle;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Identifies a graph in a project.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct GraphId(pub u64);

/// Identifies a node in its graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(pub u32);

/// Most nodes one graph may have.
pub const MAX_NODES: usize = 256;

/// Most parameters one graph may offer.
pub const MAX_PARAMS: usize = 64;

/// How deep graphs may be used inside graphs.
pub const MAX_NESTING: usize = 8;

/// Most stops of a [`NodeKind::Gradient`].
pub const MAX_STOPS: usize = 8;

/// Widest blur of a [`NodeKind::Below`], as a fraction of the texture width.
pub const MAX_BLUR: f32 = 0.1;

/// A pattern, mask or filter built of nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Graph {
    #[serde(default)]
    pub id: GraphId,
    #[serde(default)]
    pub name: String,
    /// The group it is listed in.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub group: String,
    /// What it is, in a sentence.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub info: String,
    /// What whoever uses it can set.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<Param>,
    pub nodes: Vec<Node>,
}

/// Something of a graph its users can set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Param {
    /// What uses and scripts know it by. It stays when the parameter is given another name.
    pub key: String,
    pub name: String,
    #[serde(default)]
    pub kind: SocketKind,
    /// Its value where a use does not say (a value: the first number; colours are linear).
    #[serde(default)]
    pub default: [f32; 3],
    #[serde(default)]
    pub min: f32,
    #[serde(default = "one")]
    pub max: f32,
    /// Whole numbers only.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub whole: bool,
    /// The heading it is listed under.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub group: String,
}

fn one() -> f32 {
    1.0
}

/// One node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub id: NodeId,
    #[serde(flatten)]
    pub kind: NodeKind,
    /// What its inputs are given, by name; those not in it have their usual value.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, Input>,
    /// Where it lies in the editor.
    #[serde(default)]
    pub at: [f32; 2],
    /// What the user calls it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// What an input is given.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Input {
    Value(f32),
    /// (Linear.)
    Color([f32; 3]),
    /// What an output of another node gives.
    Link {
        node: NodeId,
        /// Which one (empty: its first).
        #[serde(default, skip_serializing_if = "String::is_empty")]
        output: String,
    },
}

impl Input {
    pub fn link(node: NodeId, output: &str) -> Input {
        Input::Link {
            node,
            output: output.to_owned(),
        }
    }
}

/// What a node does, with the settings that are not inputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NodeKind {
    /// What a use of the graph set a parameter to.
    Parameter {
        key: String,
    },
    /// A value to use in several places.
    Value,
    /// A colour to use in several places.
    Color,
    /// Where a point is in the pattern: whole numbers count its repeats.
    Position,
    /// The baked mesh maps.
    MeshMaps,
    /// How far the surface faces a direction (of the model): 1 towards it, 0 away from it.
    Facing {
        direction: [f32; 3],
    },
    /// How far along a direction the point is within the model: 0 to 1.
    Extent {
        direction: [f32; 3],
    },
    /// The baked ID colour, and a random value for each.
    IdColor,
    /// What is below: for a fill, a channel of the layers under it, blurred over `blur` (a
    /// fraction of the texture width); for a mask, its value so far.
    Below {
        channel: Channel,
        #[serde(default, skip_serializing_if = "is_zero")]
        blur: f32,
    },
    /// A picture of the project, `repeats` times across a repeat of the pattern.
    Image {
        texture: SurfaceTexture,
        #[serde(default = "one")]
        repeats: f32,
        /// It is a normal map.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        normal: bool,
    },
    /// Fractal noise.
    Noise {
        #[serde(default)]
        style: NoiseStyle,
        #[serde(default)]
        seed: u32,
    },
    /// Irregular cells.
    Cells {
        #[serde(default)]
        seed: u32,
    },
    /// Bricks, planks or tiles.
    Bricks {
        #[serde(default)]
        seed: u32,
    },
    /// The same shape over and over, in rows or scattered.
    Shapes {
        #[serde(default)]
        shape: Shape,
        #[serde(default)]
        seed: u32,
    },
    Hexagons {
        #[serde(default)]
        seed: u32,
    },
    /// Threads over and under each other.
    Weave {
        #[serde(default)]
        seed: u32,
    },
    /// Stripes and rings.
    Waves {
        #[serde(default)]
        wave: Wave,
        #[serde(default)]
        seed: u32,
    },
    Checker,
    /// A gradient across one repeat.
    Ramp {
        #[serde(default)]
        shape: RampShape,
    },
    /// Fine scratches or fibres.
    Scratches {
        #[serde(default)]
        seed: u32,
    },
    /// Moves places about by noise.
    Warp {
        #[serde(default)]
        seed: u32,
    },
    /// Moves places by a value.
    Push,
    /// Scales, turns and shifts places.
    Transform,
    Levels,
    /// Cuts a value into a mask.
    Threshold,
    /// Shapes a value by a curve through outputs at 0, 1/4, 1/2, 3/4 and 1.
    Curve {
        points: [f32; 5],
    },
    /// Leaves a few steps of a value.
    Posterize,
    /// Colours a value: stops of `[position, red, green, blue]` (linear), in order.
    Gradient {
        stops: Vec<[f32; 4]>,
        #[serde(default)]
        between: Between,
    },
    /// Hue, saturation, brightness and contrast.
    Adjust,
    /// Lays one over another.
    Blend {
        #[serde(default)]
        mode: Mix,
    },
    /// A colour's red, green and blue.
    Split,
    /// A colour of red, green and blue.
    Combine,
    Math {
        #[serde(default)]
        op: MathOp,
    },
    /// A random value for each value.
    Random {
        #[serde(default)]
        seed: u32,
    },
    /// Another graph: its parameters are inputs, its outputs outputs.
    Graph {
        graph: GraphId,
    },
    /// What the graph gives: a channel, or (`None`) the mask: a mask's value, and how far a fill
    /// covers.
    Output {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        channel: Option<Channel>,
    },
}

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

macro_rules! choices {
    ($(#[$doc:meta])* $name:ident { $first:ident: $first_label:literal, $($item:ident: $label:literal),* $(,)? }) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum $name {
            #[default]
            $first,
            $($item),*
        }

        impl $name {
            pub const ALL: &[$name] = &[$name::$first, $($name::$item),*];

            pub fn label(self) -> &'static str {
                match self {
                    $name::$first => $first_label,
                    $($name::$item => $label),*
                }
            }

            /// Its number in the program.
            pub fn index(self) -> u32 {
                self as u32
            }
        }
    };
}

choices!(
    /// What [`NodeKind::Shapes`] draws.
    Shape {
        Circle: "Circle",
        Square: "Square",
        Diamond: "Diamond",
        Triangle: "Triangle",
        Hexagon: "Hexagon",
        Ring: "Ring",
        Cross: "Cross",
    }
);

choices!(
    /// The profile of [`NodeKind::Waves`].
    Wave {
        Sine: "Sine",
        Triangle: "Triangle",
        Square: "Square",
        Saw: "Saw",
    }
);

choices!(
    /// The direction of a [`NodeKind::Ramp`].
    RampShape {
        Linear: "Linear",
        Mirrored: "Mirrored",
        Radial: "Radial",
        Square: "Square",
        Angular: "Around",
    }
);

choices!(
    /// What lies between the stops of a [`NodeKind::Gradient`].
    Between {
        Linear: "Linear",
        Smooth: "Smooth",
        Steps: "Steps",
    }
);

choices!(
    /// How a [`NodeKind::Blend`] combines (the layers' blend modes).
    Mix {
        Normal: "Normal",
        Multiply: "Multiply",
        Screen: "Screen",
        Overlay: "Overlay",
        Add: "Add",
        Subtract: "Subtract",
        Lighten: "Lighten",
        Darken: "Darken",
        Difference: "Difference",
    }
);

choices!(
    /// What a [`NodeKind::Math`] computes.
    MathOp {
        Add: "Add",
        Subtract: "Subtract",
        Multiply: "Multiply",
        Divide: "Divide",
        Minimum: "Minimum",
        Maximum: "Maximum",
        Difference: "Difference",
        Power: "Power",
        Remainder: "Remainder",
        Greater: "Greater than",
        Invert: "Invert (1 \u{2212} A)",
        Absolute: "Absolute",
        Fraction: "Fraction",
        Round: "Round down",
        Sine: "Sine",
        Root: "Square root",
    }
);

impl MathOp {
    /// Whether it has a second input.
    pub fn takes_two(self) -> bool {
        self.index() < MathOp::Invert.index()
    }
}

/// One use of a graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphUse {
    pub graph: GraphId,
    /// What the use sets the graph's parameters to, by their keys; those not in it have their
    /// defaults.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, [f32; 3]>,
    /// Added to the seeds of its nodes: another number is another pattern of the same kind.
    #[serde(default, skip_serializing_if = "is_zero_seed")]
    pub seed: u32,
    /// The graph put together, for the evaluators (see `cadmium_document::Project::resolved`).
    #[serde(skip)]
    pub flat: Option<Arc<Flat>>,
}

fn is_zero_seed(v: &u32) -> bool {
    *v == 0
}

impl GraphUse {
    pub fn new(graph: GraphId) -> GraphUse {
        GraphUse {
            graph,
            values: BTreeMap::new(),
            seed: 0,
            flat: None,
        }
    }

    /// What parameter `p` is in this use.
    pub fn value(&self, p: &Param) -> [f32; 3] {
        self.values.get(&p.key).copied().unwrap_or(p.default)
    }

    /// Puts the graph together (or, when it is missing or unsound, leaves the use without
    /// effect).
    pub fn resolve(&mut self, graphs: &[Graph]) {
        self.flat = Flat::of(self, graphs).ok().map(Arc::new);
    }
}

impl Graph {
    /// An empty graph.
    pub fn new(id: GraphId, name: &str) -> Graph {
        Graph {
            id,
            name: name.to_owned(),
            group: String::new(),
            info: String::new(),
            params: Vec::new(),
            nodes: Vec::new(),
        }
    }

    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.iter().find(|n| n.id == id)
    }

    pub fn node_mut(&mut self, id: NodeId) -> Option<&mut Node> {
        self.nodes.iter_mut().find(|n| n.id == id)
    }

    pub fn param(&self, key: &str) -> Option<&Param> {
        self.params.iter().find(|p| p.key == key)
    }

    /// An identifier no node of the graph has.
    pub fn free_id(&self) -> NodeId {
        NodeId(self.nodes.iter().map(|n| n.id.0 + 1).max().unwrap_or(1))
    }

    /// Adds a node; returns its identifier.
    pub fn add(&mut self, kind: NodeKind, at: [f32; 2]) -> NodeId {
        let id = self.free_id();
        self.nodes.push(Node {
            id,
            kind,
            inputs: BTreeMap::new(),
            at,
            name: None,
        });
        id
    }

    /// Removes a node and the wires from it.
    pub fn remove(&mut self, id: NodeId) {
        self.nodes.retain(|n| n.id != id);
        for n in &mut self.nodes {
            n.inputs
                .retain(|_, i| !matches!(i, Input::Link { node, .. } if *node == id));
        }
    }

    /// Offers a parameter called `name`, with a key made of it; returns the key.
    pub fn offer(&mut self, name: &str, kind: SocketKind, default: [f32; 3]) -> String {
        let base: String = name
            .trim()
            .to_lowercase()
            .chars()
            .map(|c| if c.is_alphanumeric() { c } else { '_' })
            .collect();
        let base = if base.is_empty() {
            "value".to_owned()
        } else {
            base
        };
        let key = (1..)
            .map(|k| {
                if k == 1 {
                    base.clone()
                } else {
                    format!("{base}_{k}")
                }
            })
            .find(|k| self.param(k).is_none())
            .expect("some number is free");
        self.params.push(Param {
            key: key.clone(),
            name: name.trim().to_owned(),
            kind,
            default,
            min: 0.0,
            max: 1.0,
            whole: false,
            group: String::new(),
        });
        key
    }

    /// What it gives: the channels of its outputs (`None`: the mask), in the order of the nodes.
    pub fn outputs(&self) -> impl Iterator<Item = Option<Channel>> {
        self.nodes.iter().filter_map(|n| match n.kind {
            NodeKind::Output { channel } => Some(channel),
            _ => None,
        })
    }

    /// Whether it reads what is below it: it is then a filter.
    pub fn reads_below(&self, graphs: &[Graph]) -> bool {
        self.any_node(graphs, &|k| matches!(k, NodeKind::Below { .. }))
    }

    /// Whether it reads baked mesh maps.
    pub fn needs_bake(&self, graphs: &[Graph]) -> bool {
        self.any_node(graphs, &|k| {
            matches!(k, NodeKind::MeshMaps | NodeKind::IdColor)
        })
    }

    /// Whether any of its nodes, or of those of the graphs in it, is one `f` looks for.
    pub fn any_node(&self, graphs: &[Graph], f: &dyn Fn(&NodeKind) -> bool) -> bool {
        fn go(g: &Graph, graphs: &[Graph], f: &dyn Fn(&NodeKind) -> bool, depth: usize) -> bool {
            g.nodes.iter().any(|n| {
                f(&n.kind)
                    || match n.kind {
                        NodeKind::Graph { graph } if depth < MAX_NESTING => graphs
                            .iter()
                            .find(|g| g.id == graph)
                            .is_some_and(|g| go(g, graphs, f, depth + 1)),
                        _ => false,
                    }
            })
        }
        go(self, graphs, f, 0)
    }

    /// The graphs it uses directly.
    pub fn uses(&self) -> impl Iterator<Item = GraphId> {
        self.nodes.iter().filter_map(|n| match n.kind {
            NodeKind::Graph { graph } => Some(graph),
            _ => None,
        })
    }

    /// Reads and gives the channel `f` names instead of each it reads or gives now; and takes the
    /// outputs of graphs inside it, which are called after channels, by their new names.
    pub fn map_channels(&mut self, f: &dyn Fn(Channel) -> Channel) {
        let inside: Vec<NodeId> = self
            .nodes
            .iter()
            .filter(|n| matches!(n.kind, NodeKind::Graph { .. }))
            .map(|n| n.id)
            .collect();
        for n in &mut self.nodes {
            match &mut n.kind {
                NodeKind::Below { channel, .. } => *channel = f(*channel),
                NodeKind::Output {
                    channel: Some(channel),
                } => *channel = f(*channel),
                _ => {}
            }
            for i in n.inputs.values_mut() {
                if let Input::Link { node, output } = i
                    && inside.contains(node)
                    && let Some(c) = Channel::ALL.into_iter().find(|c| c.key() == output)
                {
                    f(c).key().clone_into(output);
                }
            }
        }
    }

    /// The pictures its nodes show.
    pub fn textures(&self) -> impl Iterator<Item = &SurfaceTexture> {
        self.nodes.iter().filter_map(|n| match &n.kind {
            NodeKind::Image { texture, .. } => Some(texture),
            _ => None,
        })
    }

    pub fn textures_mut(&mut self) -> impl Iterator<Item = &mut SurfaceTexture> {
        self.nodes.iter_mut().filter_map(|n| match &mut n.kind {
            NodeKind::Image { texture, .. } => Some(texture),
            _ => None,
        })
    }

    /// Drops what `before` (this graph as it was, among `were`) could hold and this one, among
    /// `graphs`, no longer can: values and wires of inputs its nodes had, and wires from outputs
    /// that were there. What never fitted stays, for [`Graph::validate`] to name.
    pub fn settle(&mut self, before: &Graph, were: &[Graph], graphs: &[Graph]) {
        let gives = |g: &Graph, all: &[Graph], node: NodeId, output: &str| {
            g.node(node).is_some_and(|n| {
                let outputs = n.kind.outputs(g, all);
                match output {
                    "" => !outputs.is_empty(),
                    name => outputs.iter().any(|o| o.name == name),
                }
            })
        };
        let mut gone = Vec::new();
        for n in &self.nodes {
            let Some(old) = before.node(n.id) else {
                continue;
            };
            let has = n.kind.inputs(graphs);
            for (name, input) in &n.inputs {
                let mut lost =
                    !has.iter().any(|i| i.name == name.as_str()) && old.inputs.contains_key(name);
                if let Input::Link { node, output } = input {
                    lost |=
                        !gives(self, graphs, *node, output) && gives(before, were, *node, output);
                }
                if lost {
                    gone.push((n.id, name.clone()));
                }
            }
        }
        for (id, name) in gone {
            if let Some(n) = self.node_mut(id) {
                n.inputs.remove(&name);
            }
        }
    }

    /// Checks the graph as one of `graphs` (which it may be one of already): its settings are in
    /// range, its wires lead somewhere and not in a circle, and it is not too large to be
    /// evaluated.
    pub fn validate(&self, graphs: &[Graph]) -> Result<(), GraphError> {
        if self.nodes.len() > MAX_NODES {
            return Err(GraphError::TooManyNodes);
        }
        if self.params.len() > MAX_PARAMS {
            return Err(GraphError::Setting(format!(
                "a graph offers at most {MAX_PARAMS} parameters"
            )));
        }
        for (k, p) in self.params.iter().enumerate() {
            let fine = p.default.iter().all(|v| v.is_finite())
                && p.min.is_finite()
                && p.max.is_finite()
                && p.min <= p.max;
            if p.key.is_empty() || !fine || self.params[..k].iter().any(|q| q.key == p.key) {
                return Err(GraphError::Setting(format!(
                    "parameter {:?} has no key of its own or no sound range",
                    p.name
                )));
            }
        }
        for (k, n) in self.nodes.iter().enumerate() {
            if self.nodes[..k].iter().any(|m| m.id == n.id) {
                return Err(GraphError::Setting(format!("two nodes are {}", n.id.0)));
            }
            n.kind.validate().map_err(GraphError::Setting)?;
            let numbers = n.inputs.values().all(|i| match i {
                Input::Value(v) => v.is_finite(),
                Input::Color(c) => c.iter().all(|v| v.is_finite()),
                Input::Link { .. } => true,
            });
            if !numbers || !n.at.iter().all(|v| v.is_finite()) {
                return Err(GraphError::Setting(format!(
                    "node {} has an input that is no number",
                    n.id.0
                )));
            }
        }
        let outputs: Vec<_> = self.outputs().collect();
        if outputs.len() > MAX_TARGETS {
            return Err(GraphError::Setting(format!(
                "a graph has at most {MAX_TARGETS} outputs"
            )));
        }
        for (k, o) in outputs.iter().enumerate() {
            if outputs[..k].contains(o) {
                return Err(GraphError::TwoOutputs(*o));
            }
        }
        // Every node, whether an output needs it or not, so that the editor can show it; then the
        // program of the outputs, which has to fit.
        flat::check(self, graphs)?;
        let whole = Flat::whole(self, graphs)?;
        Program::of(&whole, &outputs).map(|_| ())
    }
}

impl NodeKind {
    /// Whether the settings are in range. Says which is not.
    pub fn validate(&self) -> Result<(), String> {
        let direction = |d: &[f32; 3]| {
            let len2: f32 = d.iter().map(|c| c * c).sum();
            if d.iter().all(|c| c.is_finite()) && len2 > 1e-12 && len2 < 1e12 {
                Ok(())
            } else {
                Err(format!("direction {d:?} does not point anywhere"))
            }
        };
        match self {
            NodeKind::Facing { direction: d } | NodeKind::Extent { direction: d } => direction(d),
            NodeKind::Below { blur, .. } if !(0.0..=MAX_BLUR).contains(blur) => {
                Err(format!("blur {blur} is outside [0, {MAX_BLUR}]"))
            }
            NodeKind::Image {
                texture, repeats, ..
            } => {
                if !(0.01..=1000.0).contains(repeats) {
                    return Err(format!("repeats {repeats} is outside [0.01, 1000]"));
                }
                texture.validate()
            }
            NodeKind::Curve { points } => match points.iter().find(|p| !(0.0..=1.0).contains(*p)) {
                Some(p) => Err(format!("curve point {p} is outside [0, 1]")),
                None => Ok(()),
            },
            NodeKind::Gradient { stops, .. } => {
                if !(2..=MAX_STOPS).contains(&stops.len()) {
                    return Err(format!("a gradient has 2 to {MAX_STOPS} stops"));
                }
                if stops.windows(2).any(|w| w[1][0] < w[0][0]) {
                    return Err("gradient stops must be in order".into());
                }
                let fine = stops.iter().all(|s| {
                    (0.0..=1.0).contains(&s[0]) && s[1..].iter().all(|c| (0.0..=100.0).contains(c))
                });
                if fine {
                    Ok(())
                } else {
                    Err("a gradient stop is out of range".into())
                }
            }
            _ => Ok(()),
        }
    }

    /// Its seed, if it has one.
    pub fn seed(&self) -> Option<u32> {
        match self {
            NodeKind::Noise { seed, .. }
            | NodeKind::Cells { seed }
            | NodeKind::Bricks { seed }
            | NodeKind::Shapes { seed, .. }
            | NodeKind::Hexagons { seed }
            | NodeKind::Weave { seed }
            | NodeKind::Waves { seed, .. }
            | NodeKind::Scratches { seed }
            | NodeKind::Warp { seed }
            | NodeKind::Random { seed } => Some(*seed),
            _ => None,
        }
    }

    pub fn seed_mut(&mut self) -> Option<&mut u32> {
        match self {
            NodeKind::Noise { seed, .. }
            | NodeKind::Cells { seed }
            | NodeKind::Bricks { seed }
            | NodeKind::Shapes { seed, .. }
            | NodeKind::Hexagons { seed }
            | NodeKind::Weave { seed }
            | NodeKind::Waves { seed, .. }
            | NodeKind::Scratches { seed }
            | NodeKind::Warp { seed }
            | NodeKind::Random { seed } => Some(seed),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests;
