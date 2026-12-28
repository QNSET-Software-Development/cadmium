//! Putting a graph together: graphs used as nodes written out, parameters replaced by their values,
//! and only the nodes some output needs, each after those it reads.

use crate::spec::{find, output_name};
use crate::{
    Graph, GraphId, GraphUse, Input, InputSpec, MAX_NESTING, MAX_NODES, Node, NodeId, NodeKind,
    SocketKind,
};
use cadmium_material::Channel;
use std::collections::{HashMap, HashSet};

/// Most nodes a graph may come to with the graphs in it written out.
const MAX_FLAT_NODES: usize = 1024;
/// Longest way through wires from an output to a node.
const MAX_WAY: usize = 600;

/// Why a graph cannot be evaluated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    /// The project has no such graph.
    NoGraph(GraphId),
    /// Wires lead to a node that is not there.
    NoNode(NodeId),
    NoOutput(NodeId, String),
    NoInput(NodeId, String),
    NoParam(NodeId, String),
    /// Following the wires from this node leads back to it.
    Circle(NodeId),
    /// The graph uses itself, directly or through others.
    InsideItself(GraphId),
    TooDeep,
    TooManyNodes,
    /// More values are needed at the same time than there are registers.
    TooWide,
    TwoOutputs(Option<Channel>),
    /// A setting is out of range.
    Setting(String),
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GraphError::NoGraph(g) => write!(f, "there is no graph {}", g.0),
            GraphError::NoNode(n) => write!(f, "there is no node {}", n.0),
            GraphError::NoOutput(n, name) => write!(f, "node {} has no output {name:?}", n.0),
            GraphError::NoInput(n, name) => write!(f, "node {} has no input {name:?}", n.0),
            GraphError::NoParam(n, key) => {
                write!(f, "node {} reads parameter {key:?}, which is gone", n.0)
            }
            GraphError::Circle(n) => {
                write!(f, "the wires from node {} lead back to it", n.0)
            }
            GraphError::InsideItself(_) => write!(f, "a graph cannot be used inside itself"),
            GraphError::TooDeep => {
                write!(f, "graphs are nested more than {MAX_NESTING} deep")
            }
            GraphError::TooManyNodes => write!(
                f,
                "the graph is too large: at most {MAX_NODES} nodes, and {} steps in all",
                crate::MAX_OPS
            ),
            GraphError::TooWide => write!(
                f,
                "too many results are needed at the same time; use fewer nodes in parallel"
            ),
            GraphError::TwoOutputs(c) => write!(
                f,
                "there are two outputs for {}",
                c.map_or("the mask", Channel::display_name)
            ),
            GraphError::Setting(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for GraphError {}

/// Which part of an output is meant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Part {
    All,
    X,
    Y,
    Z,
}

/// What an input of a [`FlatNode`] is given.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FlatInput {
    Const([f32; 3]),
    /// Where the point is.
    Position,
    /// Output `output` (in the order of the node's outputs) of node `node`.
    Node {
        node: u32,
        output: u8,
        part: Part,
    },
}

impl FlatInput {
    fn part(self, part: Part) -> FlatInput {
        match self {
            FlatInput::Const(c) => FlatInput::Const(match part {
                Part::All => c,
                Part::X => [c[0]; 3],
                Part::Y => [c[1]; 3],
                Part::Z => [c[2]; 3],
            }),
            // (A part of a part is that part: it is one value.)
            FlatInput::Node {
                node,
                output,
                part: Part::All,
            } => FlatInput::Node { node, output, part },
            other => other,
        }
    }
}

/// A node with everything settled.
#[derive(Debug, Clone, PartialEq)]
pub struct FlatNode {
    /// (Never a parameter, value, colour, split, graph or output: those only lead elsewhere.)
    pub kind: NodeKind,
    pub seed: u32,
    /// In the order of the kind's inputs.
    pub inputs: Vec<FlatInput>,
    /// Outputs that are as wide as what goes in are colours.
    pub wide: bool,
}

/// A graph put together, for one use of it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Flat {
    /// Each after those it reads.
    pub nodes: Vec<FlatNode>,
    /// What each output is given.
    pub outputs: Vec<(Option<Channel>, FlatInput)>,
}

impl Flat {
    /// The graph of `with`, with the use's values and seed.
    pub fn of(with: &GraphUse, graphs: &[Graph]) -> Result<Flat, GraphError> {
        let graph = find(graphs, with.graph).ok_or(GraphError::NoGraph(with.graph))?;
        Flat::with(graph, graphs, &|p| with.value(p), with.seed)
    }

    /// A graph with its parameters at their defaults.
    pub fn whole(graph: &Graph, graphs: &[Graph]) -> Result<Flat, GraphError> {
        Flat::with(graph, graphs, &|p| p.default, 0)
    }

    fn with(
        graph: &Graph,
        graphs: &[Graph],
        value: &dyn Fn(&crate::Param) -> [f32; 3],
        seed: u32,
    ) -> Result<Flat, GraphError> {
        let mut b = Builder::new(graphs);
        let mut inside = Inside::top(graph, value, seed);
        let mut outputs = Vec::new();
        for n in &graph.nodes {
            if let NodeKind::Output { channel } = n.kind {
                let spec = n.kind.inputs(graphs).remove(0);
                outputs.push((channel, b.input(&mut inside, n, &spec)?));
            }
        }
        Ok(Flat {
            nodes: b.nodes,
            outputs,
        })
    }

    /// For the editor: the graph put together so that every output of every node can be had, and
    /// where each is. Nodes that cannot be evaluated are left out.
    #[allow(clippy::type_complexity)]
    pub fn every(
        graph: &Graph,
        graphs: &[Graph],
        value: &dyn Fn(&crate::Param) -> [f32; 3],
        seed: u32,
    ) -> (Flat, Vec<((NodeId, String), FlatInput)>) {
        let mut b = Builder::new(graphs);
        let mut inside = Inside::top(graph, value, seed);
        let mut found = Vec::new();
        for n in &graph.nodes {
            if let NodeKind::Output { .. } = n.kind {
                let spec = n.kind.inputs(graphs).remove(0);
                if let Ok(i) = b.input(&mut inside, n, &spec) {
                    found.push(((n.id, String::new()), i));
                }
                continue;
            }
            for o in n.kind.outputs(graph, graphs) {
                if let Ok(i) = b.output(&mut inside, n.id, &o.name) {
                    found.push(((n.id, o.name.into_owned()), i));
                }
            }
        }
        let flat = Flat {
            nodes: b.nodes,
            outputs: Vec::new(),
        };
        (flat, found)
    }

    /// Whether an input of one of its nodes, or an output, is a value, a colour or a place.
    pub fn kind(&self, input: &FlatInput) -> SocketKind {
        input_kind(&self.nodes, input)
    }

    /// Whether it gives `channel`.
    pub fn gives(&self, channel: Channel) -> bool {
        self.outputs.iter().any(|(c, _)| *c == Some(channel))
    }

    /// The channels it gives.
    pub fn channels(&self) -> impl Iterator<Item = Channel> {
        self.outputs.iter().filter_map(|(c, _)| *c)
    }
}

/// Every wire of `graph` leads somewhere and none in a circle, those no output needs included.
pub(crate) fn check(graph: &Graph, graphs: &[Graph]) -> Result<(), GraphError> {
    let mut b = Builder::new(graphs);
    let mut inside = Inside::top(graph, &|p| p.default, 0);
    for n in &graph.nodes {
        let specs = n.kind.inputs(graphs);
        // (What a graph used as a node takes and gives may change after it was wired: wires to
        // what is gone are passed over.)
        if !matches!(n.kind, NodeKind::Graph { .. })
            && let Some(name) = n
                .inputs
                .keys()
                .find(|k| !specs.iter().any(|s| s.name == k.as_str()))
        {
            return Err(GraphError::NoInput(n.id, name.clone()));
        }
        if let NodeKind::Parameter { key } = &n.kind
            && graph.param(key).is_none()
        {
            return Err(GraphError::NoParam(n.id, key.clone()));
        }
        for s in &specs {
            b.input(&mut inside, n, s)?;
        }
        if let NodeKind::Graph { graph } = n.kind {
            b.output(&mut inside, n.id, "").or_else(|e| match e {
                // (A graph without outputs yet.)
                GraphError::NoOutput(..) if find(graphs, graph).is_some() => {
                    Ok(FlatInput::Position)
                }
                e => Err(e),
            })?;
        }
    }
    Ok(())
}

/// A graph being written out: the top one, or one used as a node.
struct Inside<'a> {
    graph: &'a Graph,
    /// What its parameters are.
    args: HashMap<String, FlatInput>,
    seed: u32,
    /// The nodes that are written out already.
    done: HashMap<NodeId, u32>,
    /// Those being written out: coming to one again is a circle.
    busy: HashSet<NodeId>,
    nested: HashMap<NodeId, Inside<'a>>,
    /// The graphs around it, and itself.
    path: Vec<GraphId>,
}

impl<'a> Inside<'a> {
    fn top(graph: &'a Graph, value: &dyn Fn(&crate::Param) -> [f32; 3], seed: u32) -> Inside<'a> {
        let args = graph
            .params
            .iter()
            .map(|p| {
                let v = match p.kind {
                    SocketKind::Position => FlatInput::Position,
                    SocketKind::Value => FlatInput::Const([value(p)[0]; 3]),
                    SocketKind::Color => FlatInput::Const(value(p)),
                };
                (p.key.clone(), v)
            })
            .collect();
        Inside::new(graph, args, seed, vec![graph.id])
    }

    fn new(
        graph: &'a Graph,
        args: HashMap<String, FlatInput>,
        seed: u32,
        path: Vec<GraphId>,
    ) -> Inside<'a> {
        Inside {
            graph,
            args,
            seed,
            done: HashMap::new(),
            busy: HashSet::new(),
            nested: HashMap::new(),
            path,
        }
    }
}

struct Builder<'a> {
    graphs: &'a [Graph],
    nodes: Vec<FlatNode>,
    way: usize,
}

impl<'a> Builder<'a> {
    fn new(graphs: &'a [Graph]) -> Builder<'a> {
        Builder {
            graphs,
            nodes: Vec::new(),
            way: 0,
        }
    }

    /// What input `spec` of node `n` is given.
    fn input(
        &mut self,
        inside: &mut Inside<'a>,
        n: &Node,
        spec: &InputSpec,
    ) -> Result<FlatInput, GraphError> {
        let usual = match spec.kind {
            SocketKind::Position => FlatInput::Position,
            _ => FlatInput::Const(spec.default),
        };
        Ok(match n.inputs.get(spec.name.as_ref()) {
            None => usual,
            Some(Input::Value(v)) => FlatInput::Const([*v; 3]),
            Some(Input::Color(c)) => FlatInput::Const(*c),
            Some(Input::Link { node, output }) => {
                let target = inside.graph.node(*node).ok_or(GraphError::NoNode(*node))?;
                let changing = matches!(target.kind, NodeKind::Graph { .. });
                match self.output(inside, *node, output) {
                    Err(GraphError::NoOutput(..)) if changing => usual,
                    other => other?,
                }
            }
        })
    }

    /// What output `output` (empty: the first) of node `id` gives.
    fn output(
        &mut self,
        inside: &mut Inside<'a>,
        id: NodeId,
        output: &str,
    ) -> Result<FlatInput, GraphError> {
        if !inside.busy.insert(id) {
            return Err(GraphError::Circle(id));
        }
        self.way += 1;
        let found = if self.way > MAX_WAY {
            Err(GraphError::TooManyNodes)
        } else {
            self.output_of(inside, id, output)
        };
        self.way -= 1;
        inside.busy.remove(&id);
        found
    }

    fn output_of(
        &mut self,
        inside: &mut Inside<'a>,
        id: NodeId,
        output: &str,
    ) -> Result<FlatInput, GraphError> {
        let graph = inside.graph;
        let n = graph.node(id).ok_or(GraphError::NoNode(id))?;
        let no_output = || GraphError::NoOutput(id, output.to_owned());
        if let NodeKind::Graph { graph: used } = n.kind {
            return self.nested(inside, n, used, output);
        }
        let outputs = n.kind.outputs(graph, self.graphs);
        let k = match output {
            "" => 0,
            name => outputs
                .iter()
                .position(|o| o.name == name)
                .ok_or_else(no_output)?,
        };
        if k >= outputs.len() {
            return Err(no_output());
        }
        let specs = n.kind.inputs(self.graphs);
        match &n.kind {
            NodeKind::Parameter { key } => {
                return inside
                    .args
                    .get(key)
                    .copied()
                    .ok_or_else(|| GraphError::NoParam(id, key.clone()));
            }
            NodeKind::Value | NodeKind::Color => return self.input(inside, n, &specs[0]),
            NodeKind::Split => {
                let part = [Part::X, Part::Y, Part::Z][k];
                return Ok(self.input(inside, n, &specs[0])?.part(part));
            }
            _ => {}
        }
        let node = match inside.done.get(&id) {
            Some(node) => *node,
            None => {
                let inputs = specs
                    .iter()
                    .map(|s| self.input(inside, n, s))
                    .collect::<Result<Vec<_>, _>>()?;
                // (Only the inputs that can hold a colour count.)
                let wide = specs
                    .iter()
                    .zip(&inputs)
                    .any(|(s, i)| s.kind == SocketKind::Color && self.kind(i) != SocketKind::Value);
                if self.nodes.len() >= MAX_FLAT_NODES {
                    return Err(GraphError::TooManyNodes);
                }
                // (Seeds are kept to what a float holds exactly: the shader reads them as one.)
                let seed = n.kind.seed().unwrap_or(0);
                let seed = seed.wrapping_add(inside.seed.wrapping_mul(7919)) & 0xff_ffff;
                self.nodes.push(FlatNode {
                    kind: n.kind.clone(),
                    seed,
                    inputs,
                    wide,
                });
                let node = self.nodes.len() as u32 - 1;
                inside.done.insert(id, node);
                node
            }
        };
        Ok(FlatInput::Node {
            node,
            output: k as u8,
            part: Part::All,
        })
    }

    /// Output `output` of the graph `used` as node `n`.
    fn nested(
        &mut self,
        inside: &mut Inside<'a>,
        n: &Node,
        used: GraphId,
        output: &str,
    ) -> Result<FlatInput, GraphError> {
        let graph = find(self.graphs, used).ok_or(GraphError::NoGraph(used))?;
        if inside.path.contains(&used) {
            return Err(GraphError::InsideItself(used));
        }
        if inside.path.len() >= MAX_NESTING {
            return Err(GraphError::TooDeep);
        }
        let mut nested = match inside.nested.remove(&n.id) {
            Some(nested) => nested,
            None => {
                let mut args = HashMap::new();
                for s in n.kind.inputs(self.graphs) {
                    let v = self.input(inside, n, &s)?;
                    args.insert(s.name.into_owned(), v);
                }
                let mut path = inside.path.clone();
                path.push(used);
                Inside::new(graph, args, inside.seed, path)
            }
        };
        let end = graph.nodes.iter().find(|m| match m.kind {
            NodeKind::Output { channel } => output.is_empty() || output_name(channel) == output,
            _ => false,
        });
        let found = match end {
            Some(end) => {
                let spec = end.kind.inputs(self.graphs).remove(0);
                self.input(&mut nested, end, &spec)
            }
            None => Err(GraphError::NoOutput(n.id, output.to_owned())),
        };
        inside.nested.insert(n.id, nested);
        found
    }

    /// Whether what an input is given is a value, a colour or a place.
    fn kind(&self, input: &FlatInput) -> SocketKind {
        input_kind(&self.nodes, input)
    }
}

/// Whether what an input is given is a value, a colour or a place.
pub(crate) fn input_kind(nodes: &[FlatNode], input: &FlatInput) -> SocketKind {
    match input {
        FlatInput::Const(c) if c[0] == c[1] && c[1] == c[2] => SocketKind::Value,
        FlatInput::Const(_) => SocketKind::Color,
        FlatInput::Position => SocketKind::Position,
        FlatInput::Node {
            part: Part::X | Part::Y | Part::Z,
            ..
        } => SocketKind::Value,
        FlatInput::Node { node, output, .. } => {
            let n = &nodes[*node as usize];
            match crate::program::place(&n.kind, *output).2 {
                Some(kind) => kind,
                None if n.wide => SocketKind::Color,
                None => SocketKind::Value,
            }
        }
    }
}

impl Graph {
    /// For every output of every node, whether it is a value, a colour or a place: what it says,
    /// or as wide as what goes in.
    pub fn kinds(&self, graphs: &[Graph]) -> HashMap<(NodeId, String), SocketKind> {
        let (flat, found) = Flat::every(self, graphs, &|p| p.default, 0);
        found
            .into_iter()
            .map(|(at, input)| {
                let said = self.node(at.0).and_then(|n| {
                    let outputs = n.kind.outputs(self, graphs);
                    outputs.into_iter().find(|o| o.name == at.1)?.kind
                });
                let kind = said.unwrap_or_else(|| input_kind(&flat.nodes, &input));
                (at, kind)
            })
            .collect()
    }
}
