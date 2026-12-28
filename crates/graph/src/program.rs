//! The list of ops a graph is evaluated by, on the CPU (`eval.rs`) and on the GPU
//! (`shaders/compute/graph.wgsl`).
//!
//! An op reads registers and constants and writes one register. Places in the pattern come in two
//! kinds, and which one a pattern is given is settled here: things that are flat (bricks, weave,
//! images) lie on the planes of the layer's projection, and things that are solid (noise, cells)
//! run through the model, without seams. The nodes that move places (warp, push, transform) are
//! written out for whichever is asked of them.

use crate::flat::{Flat, FlatInput, GraphError, Part, input_kind};
use crate::{NodeKind, SocketKind};
use cadmium_material::Channel;
use cadmium_painting::SurfaceTexture;
use cadmium_procedural::NoiseStyle;
use std::collections::HashMap;

/// Most ops of one program.
pub const MAX_OPS: usize = 256;
/// Registers there are.
pub const MAX_REGISTERS: usize = 32;
/// Most outputs of one program on the GPU (the mask among them).
pub const MAX_TARGETS: usize = 24;

/// What an op does. The numbers are those of the shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Code {
    /// Constant `v.xyz`.
    Constant = 0,
    /// Where the point is.
    Place = 1,
    MeshMaps = 2,
    Facing = 3,
    Extent = 4,
    IdColor = 5,
    Below = 6,
    Image = 7,
    Noise = 8,
    Cells = 9,
    Bricks = 10,
    Shapes = 11,
    Hexagons = 12,
    Weave = 13,
    Waves = 14,
    Checker = 15,
    Ramp = 16,
    Scratches = 17,
    Warp = 18,
    Push = 19,
    Transform = 20,
    Levels = 21,
    Threshold = 22,
    Curve = 23,
    Posterize = 24,
    /// Three stops of the gradient after it (`mode`: the first of them, by threes).
    Stops = 25,
    Gradient = 26,
    Adjust = 27,
    Blend = 28,
    Combine = 29,
    Math = 30,
    Random = 31,
}

impl Code {
    pub const ALL: [Code; 32] = [
        Code::Constant,
        Code::Place,
        Code::MeshMaps,
        Code::Facing,
        Code::Extent,
        Code::IdColor,
        Code::Below,
        Code::Image,
        Code::Noise,
        Code::Cells,
        Code::Bricks,
        Code::Shapes,
        Code::Hexagons,
        Code::Weave,
        Code::Waves,
        Code::Checker,
        Code::Ramp,
        Code::Scratches,
        Code::Warp,
        Code::Push,
        Code::Transform,
        Code::Levels,
        Code::Threshold,
        Code::Curve,
        Code::Posterize,
        Code::Stops,
        Code::Gradient,
        Code::Adjust,
        Code::Blend,
        Code::Combine,
        Code::Math,
        Code::Random,
    ];

    /// About how much work it is, in simple ops.
    fn cost(self, consts: &[f32; 12], inputs: &[Operand; 6]) -> u32 {
        let octaves = |k: usize| match inputs[k].constant() {
            Some(at) => consts[at].clamp(1.0, 8.0) as u32,
            None => 8,
        };
        match self {
            Code::Noise => 12 * octaves(2),
            Code::Warp => 36 * octaves(3),
            Code::Cells => 60,
            Code::Shapes | Code::Scratches => 40,
            Code::Hexagons | Code::Bricks | Code::Weave => 8,
            Code::Image => 10,
            _ => 1,
        }
    }
}

/// Which components of a register or constant an input reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Swizzle {
    Xyz = 0,
    X = 1,
    Y = 2,
    Z = 3,
    W = 4,
    /// The brightness of a colour.
    Luma = 5,
}

/// What an input of an op reads: a register, or constants of the op. Ten bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Operand(pub u16);

impl Operand {
    pub fn register(r: usize, s: Swizzle) -> Operand {
        Operand(r as u16 | (s as u16) << 6)
    }

    /// Constant `at` (with [`Swizzle::Xyz`]: and the two after it; `at` is then 0, 4 or 8).
    pub fn constant_at(at: usize, s: Swizzle) -> Operand {
        Operand(at as u16 | (s as u16) << 6 | 1 << 9)
    }

    pub fn index(self) -> usize {
        usize::from(self.0 & 63)
    }

    pub fn is_constant(self) -> bool {
        self.0 >> 9 != 0
    }

    fn constant(self) -> Option<usize> {
        self.is_constant().then(|| self.index())
    }

    pub fn swizzle(self) -> u16 {
        (self.0 >> 6) & 7
    }
}

/// One op.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Op {
    pub code: Code,
    /// The variant of the op, or which of the program's pictures or things below it reads.
    pub mode: u8,
    /// Its place is a solid one (of a pattern: which period it has).
    pub solid: bool,
    /// The register written.
    pub to: u8,
    /// Of these, how many it has.
    pub given: u8,
    pub inputs: [Operand; 6],
    pub consts: [f32; 12],
}

impl Op {
    /// Its inputs in two words, three to each.
    pub fn packed_inputs(&self) -> [u32; 2] {
        let pack =
            |i: &[Operand]| u32::from(i[0].0) | u32::from(i[1].0) << 10 | u32::from(i[2].0) << 20;
        [pack(&self.inputs[..3]), pack(&self.inputs[3..])]
    }

    /// Code, variant, register, kind of place and number of inputs in one word.
    pub fn packed_code(&self, tiled: bool) -> u32 {
        self.code as u32
            | u32::from(self.mode) << 8
            | u32::from(self.to) << 16
            | u32::from(self.solid) << 24
            | u32::from(tiled) << 25
            | u32::from(self.given) << 26
    }
}

/// A picture a program reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProgramPicture {
    pub texture: SurfaceTexture,
    pub repeats: f32,
    pub normal: bool,
}

/// A graph ready to run, for some of its outputs.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Program {
    pub ops: Vec<Op>,
    /// Where each output is when the ops have run (`None`: the mask).
    pub outputs: Vec<(Option<Channel>, Operand)>,
    pub pictures: Vec<ProgramPicture>,
    /// The channels below it that it reads, and how wide they are blurred.
    pub below: Vec<(Channel, f32)>,
    /// It has patterns that lie on the planes of the projection.
    pub flat: bool,
}

/// Where output `output` of a node is: the variant of its op, the components, and what it is
/// (`None`: as wide as what goes in).
pub(crate) fn place(kind: &NodeKind, output: u8) -> (u8, Swizzle, Option<SocketKind>) {
    use SocketKind::{Color, Position, Value};
    let component = [Swizzle::X, Swizzle::Y, Swizzle::Z, Swizzle::W][usize::from(output) % 4];
    match kind {
        NodeKind::Position => match output {
            0 => (0, Swizzle::Xyz, Some(Position)),
            1 => (0, Swizzle::X, Some(Value)),
            2 => (0, Swizzle::Y, Some(Value)),
            _ => (0, Swizzle::Z, Some(Value)),
        },
        NodeKind::Warp { .. } | NodeKind::Push | NodeKind::Transform => {
            (0, Swizzle::Xyz, Some(Position))
        }
        NodeKind::MeshMaps => (
            output / 3,
            [Swizzle::X, Swizzle::Y, Swizzle::Z][usize::from(output % 3)],
            Some(Value),
        ),
        NodeKind::IdColor | NodeKind::Image { .. } if output == 1 => (0, Swizzle::W, Some(Value)),
        NodeKind::Image { texture, .. }
            if texture.component != cadmium_painting::Component::Color =>
        {
            (0, Swizzle::X, Some(Value))
        }
        NodeKind::Below { channel, .. } if channel.components() == 1 => {
            (0, Swizzle::X, Some(Value))
        }
        NodeKind::Random { .. } if output == 0 => (0, Swizzle::X, Some(Value)),
        NodeKind::IdColor
        | NodeKind::Image { .. }
        | NodeKind::Below { .. }
        | NodeKind::Random { .. }
        | NodeKind::Gradient { .. }
        | NodeKind::Adjust
        | NodeKind::Combine => (0, Swizzle::Xyz, Some(Color)),
        NodeKind::Levels | NodeKind::Posterize | NodeKind::Blend { .. } | NodeKind::Math { .. } => {
            (0, Swizzle::Xyz, None)
        }
        _ => (0, component, Some(Value)),
    }
}

/// Which places a node is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Frame {
    Flat,
    Solid,
}

/// An op before registers are given out: its inputs are the ops they come from.
struct Step {
    op: Op,
    from: [Option<(usize, Swizzle)>; 6],
}

struct Writer<'a> {
    flat: &'a Flat,
    steps: Vec<Step>,
    known: HashMap<(u32, u8, Frame), usize>,
    places: HashMap<Frame, usize>,
    pictures: Vec<ProgramPicture>,
    below: Vec<(Channel, f32)>,
}

/// The constants of an op, being given out.
struct Consts {
    values: [f32; 12],
    used: [bool; 12],
}

impl Consts {
    /// The op's own settings come first.
    fn with(settings: &[f32]) -> Consts {
        let mut c = Consts {
            values: [0.0; 12],
            used: [false; 12],
        };
        for (k, v) in settings.iter().enumerate() {
            c.values[k] = *v;
            c.used[k] = true;
        }
        c
    }

    fn one(&mut self, v: f32) -> Option<Operand> {
        let at = self.used.iter().position(|u| !u)?;
        self.used[at] = true;
        self.values[at] = v;
        Some(Operand::constant_at(at, Swizzle::X))
    }

    fn three(&mut self, v: [f32; 3]) -> Option<Operand> {
        let at = [0, 4, 8]
            .into_iter()
            .find(|&at| !self.used[at] && !self.used[at + 1] && !self.used[at + 2])?;
        self.used[at..at + 3].fill(true);
        self.values[at..at + 3].copy_from_slice(&v);
        Some(Operand::constant_at(at, Swizzle::Xyz))
    }
}

fn luma(c: [f32; 3]) -> f32 {
    if c[0] == c[1] && c[1] == c[2] {
        return c[0];
    }
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// An op's input: a constant of its own, or what an earlier step gives.
enum Given {
    Const(Operand),
    Step(usize, Swizzle),
}

impl<'a> Writer<'a> {
    /// A step that takes nothing, or takes what is filled in after.
    fn push(&mut self, step: Step) -> Result<usize, GraphError> {
        if self.steps.len() >= MAX_OPS {
            return Err(GraphError::TooManyNodes);
        }
        self.steps.push(step);
        Ok(self.steps.len() - 1)
    }

    fn bare(&mut self, code: Code, solid: bool, consts: [f32; 12]) -> Result<usize, GraphError> {
        self.push(Step {
            op: Op {
                code,
                mode: 0,
                solid,
                to: 0,
                given: 0,
                inputs: [Operand::default(); 6],
                consts,
            },
            from: [None; 6],
        })
    }

    /// Where the point is.
    fn place(&mut self, frame: Frame) -> Result<usize, GraphError> {
        if let Some(at) = self.places.get(&frame) {
            return Ok(*at);
        }
        let at = self.bare(Code::Place, frame == Frame::Solid, [0.0; 12])?;
        self.places.insert(frame, at);
        Ok(at)
    }

    /// What `input` gives something that wants a `want`, places being of `frame`.
    fn given(
        &mut self,
        input: &FlatInput,
        want: SocketKind,
        frame: Frame,
        consts: &mut Consts,
    ) -> Result<Given, GraphError> {
        Ok(match input {
            FlatInput::Const(c) => {
                let grey = c[0] == c[1] && c[1] == c[2];
                let own = match want {
                    SocketKind::Value => consts.one(luma(*c)),
                    SocketKind::Color if grey => consts.one(c[0]),
                    SocketKind::Color => consts.three(*c),
                    SocketKind::Position => None,
                };
                match own {
                    Some(o) => Given::Const(o),
                    // (No room for it, or a place: a register then.)
                    None => {
                        let mut all = [0.0; 12];
                        all[..3].copy_from_slice(c);
                        let sw = match want {
                            SocketKind::Value => Swizzle::Luma,
                            _ => Swizzle::Xyz,
                        };
                        Given::Step(self.bare(Code::Constant, false, all)?, sw)
                    }
                }
            }
            FlatInput::Position => {
                let sw = match want {
                    SocketKind::Value => Swizzle::X,
                    _ => Swizzle::Xyz,
                };
                Given::Step(self.place(frame)?, sw)
            }
            FlatInput::Node { node, output, part } => {
                let kind = &self.flat.nodes[*node as usize].kind;
                let (variant, whole, _) = place(kind, *output);
                let at = self.node(*node, variant, frame)?;
                let sw = match (part, whole) {
                    (Part::X, Swizzle::Xyz) => Swizzle::X,
                    (Part::Y, Swizzle::Xyz) => Swizzle::Y,
                    (Part::Z, Swizzle::Xyz) => Swizzle::Z,
                    (Part::All, Swizzle::Xyz) if want == SocketKind::Value => {
                        match input_kind(&self.flat.nodes, input) {
                            SocketKind::Color => Swizzle::Luma,
                            _ => Swizzle::X,
                        }
                    }
                    (_, sw) => sw,
                };
                Given::Step(at, sw)
            }
        })
    }

    /// The step that evaluates node `node`.
    fn node(&mut self, node: u32, variant: u8, asked: Frame) -> Result<usize, GraphError> {
        let n = &self.flat.nodes[node as usize];
        // What moves places does so for whoever asks; everything else has a frame of its own.
        let (key, frame) = match n.kind {
            NodeKind::Position | NodeKind::Warp { .. } | NodeKind::Push | NodeKind::Transform => {
                (asked, asked)
            }
            NodeKind::Noise { .. } | NodeKind::Cells { .. } => (Frame::Flat, Frame::Solid),
            _ => (Frame::Flat, Frame::Flat),
        };
        if let Some(at) = self.known.get(&(node, variant, key)) {
            return Ok(*at);
        }
        if n.kind == NodeKind::Position {
            let at = self.place(frame)?;
            self.known.insert((node, variant, key), at);
            return Ok(at);
        }
        let seed = [n.seed as f32];
        let (code, mode, settings): (Code, u32, Vec<f32>) = match &n.kind {
            NodeKind::MeshMaps => (Code::MeshMaps, variant.into(), vec![]),
            NodeKind::Facing { direction } => (Code::Facing, 0, unit(direction).to_vec()),
            NodeKind::Extent { direction } => (Code::Extent, 0, unit(direction).to_vec()),
            NodeKind::IdColor => (Code::IdColor, 0, vec![]),
            NodeKind::Below { channel, blur } => {
                let read = (*channel, *blur);
                let k = self.below.iter().position(|b| *b == read);
                let k = k.unwrap_or_else(|| {
                    self.below.push(read);
                    self.below.len() - 1
                });
                (Code::Below, k as u32, vec![])
            }
            NodeKind::Image {
                texture,
                repeats,
                normal,
            } => {
                let picture = ProgramPicture {
                    texture: *texture,
                    repeats: *repeats,
                    normal: *normal,
                };
                let k = self.pictures.iter().position(|p| *p == picture);
                let k = k.unwrap_or_else(|| {
                    self.pictures.push(picture);
                    self.pictures.len() - 1
                });
                (Code::Image, k as u32, vec![*repeats])
            }
            NodeKind::Noise { style, .. } => {
                let style = match style {
                    NoiseStyle::Smooth => 0,
                    NoiseStyle::Turbulent => 1,
                    NoiseStyle::Ridged => 2,
                };
                (Code::Noise, style, seed.to_vec())
            }
            NodeKind::Cells { .. } => (Code::Cells, 0, seed.to_vec()),
            NodeKind::Bricks { .. } => (Code::Bricks, 0, seed.to_vec()),
            NodeKind::Shapes { shape, .. } => (Code::Shapes, shape.index(), seed.to_vec()),
            NodeKind::Hexagons { .. } => (Code::Hexagons, 0, seed.to_vec()),
            NodeKind::Weave { .. } => (Code::Weave, 0, seed.to_vec()),
            NodeKind::Waves { wave, .. } => (Code::Waves, wave.index(), seed.to_vec()),
            NodeKind::Checker => (Code::Checker, 0, vec![]),
            NodeKind::Ramp { shape } => (Code::Ramp, shape.index(), vec![]),
            NodeKind::Scratches { .. } => (Code::Scratches, 0, seed.to_vec()),
            NodeKind::Warp { .. } => (Code::Warp, 0, seed.to_vec()),
            NodeKind::Push => (Code::Push, 0, vec![]),
            NodeKind::Transform => (Code::Transform, 0, vec![]),
            NodeKind::Levels => (Code::Levels, 0, vec![]),
            NodeKind::Threshold => (Code::Threshold, 0, vec![]),
            NodeKind::Curve { points } => (Code::Curve, 0, points.to_vec()),
            NodeKind::Posterize => (Code::Posterize, 0, vec![]),
            NodeKind::Gradient { stops, between } => (
                Code::Gradient,
                between.index() | (stops.len() as u32) << 4,
                vec![],
            ),
            NodeKind::Adjust => (Code::Adjust, 0, vec![]),
            NodeKind::Blend { mode } => (Code::Blend, mode.index(), vec![]),
            NodeKind::Combine => (Code::Combine, 0, vec![]),
            NodeKind::Math { op } => (Code::Math, op.index(), vec![]),
            NodeKind::Random { .. } => (Code::Random, 0, seed.to_vec()),
            // (Written out: see `flat.rs`.)
            NodeKind::Parameter { .. }
            | NodeKind::Value
            | NodeKind::Color
            | NodeKind::Position
            | NodeKind::Split
            | NodeKind::Graph { .. }
            | NodeKind::Output { .. } => (Code::Constant, 0, vec![]),
        };
        let mode = u8::try_from(mode).map_err(|_| GraphError::TooManyNodes)?;
        let mut consts = Consts::with(&settings);
        let mut inputs = [Operand::default(); 6];
        let mut from = [None; 6];
        // (Colours that take three constants in a row come first.)
        let wants: Vec<SocketKind> = n.kind.inputs(&[]).iter().map(|s| s.kind).collect();
        let mut order: Vec<usize> = (0..wants.len()).collect();
        order.sort_by_key(|&k| wants[k] == SocketKind::Value);
        for k in order {
            match self.given(&n.inputs[k], wants[k], frame, &mut consts)? {
                Given::Const(o) => inputs[k] = o,
                Given::Step(at, sw) => from[k] = Some((at, sw)),
            }
        }
        if let NodeKind::Gradient { stops, .. } = &n.kind {
            for (k, three) in stops.chunks(3).enumerate() {
                let mut all = [0.0; 12];
                for (j, s) in three.iter().enumerate() {
                    all[j * 4..j * 4 + 4].copy_from_slice(s);
                }
                let at = self.bare(Code::Stops, false, all)?;
                self.steps[at].op.mode = k as u8;
            }
        }
        let at = self.push(Step {
            op: Op {
                code,
                mode,
                solid: frame == Frame::Solid,
                to: 0,
                given: wants.len() as u8,
                inputs,
                consts: consts.values,
            },
            from,
        })?;
        self.known.insert((node, variant, key), at);
        Ok(at)
    }
}

fn unit(d: &[f32; 3]) -> [f32; 3] {
    glam::Vec3::from(*d).normalize_or(glam::Vec3::Y).to_array()
}

impl Program {
    /// The program of the graph as a mask: its mask output, or else its first, as a value.
    pub fn of_mask(flat: &Flat) -> Result<Program, GraphError> {
        let mask = flat.outputs.iter().find(|(c, _)| c.is_none());
        match mask.or(flat.outputs.first()) {
            Some((_, input)) => Program::giving(flat, &[(None, *input, SocketKind::Value)]),
            None => Ok(Program::default()),
        }
    }

    /// The program of the graph as a fill: what it gives of `channels`, and its mask, if it has
    /// one.
    pub fn of_fill(flat: &Flat, channels: &[Channel]) -> Result<Program, GraphError> {
        let mut targets: Vec<Option<Channel>> = channels.iter().map(|c| Some(*c)).collect();
        targets.push(None);
        Program::of(flat, &targets)
    }

    /// The program of those of the graph's outputs that are in `targets`.
    pub fn of(flat: &Flat, targets: &[Option<Channel>]) -> Result<Program, GraphError> {
        let wanted: Vec<_> = flat
            .outputs
            .iter()
            .filter(|(c, _)| targets.contains(c))
            .map(|(c, i)| (*c, *i, crate::spec::channel_kind(*c)))
            .collect();
        Program::giving(flat, &wanted)
    }

    /// The program that gives `wanted`: anything in the graph, as what it is wanted as.
    pub fn giving(
        flat: &Flat,
        wanted: &[(Option<Channel>, FlatInput, SocketKind)],
    ) -> Result<Program, GraphError> {
        let mut w = Writer {
            flat,
            steps: Vec::new(),
            known: HashMap::new(),
            places: HashMap::new(),
            pictures: Vec::new(),
            below: Vec::new(),
        };
        let mut ends = Vec::new();
        for (c, input, want) in wanted {
            // (Constants are steps here: there may be many outputs.)
            let mut none = Consts {
                values: [0.0; 12],
                used: [true; 12],
            };
            match w.given(input, *want, Frame::Flat, &mut none)? {
                Given::Step(at, sw) => ends.push((*c, at, sw)),
                Given::Const(_) => return Err(GraphError::TooWide),
            }
        }
        let (steps, pictures, below) = (w.steps, w.pictures, w.below);
        // Registers: one is free again after the last op that reads it.
        let mut last = vec![0usize; steps.len()];
        for (k, s) in steps.iter().enumerate() {
            for (at, _) in s.from.iter().flatten() {
                last[*at] = k;
            }
        }
        for (_, at, _) in &ends {
            last[*at] = usize::MAX;
        }
        let mut free: Vec<usize> = (0..MAX_REGISTERS).rev().collect();
        let mut register = vec![0usize; steps.len()];
        let mut ops = Vec::with_capacity(steps.len());
        for (k, s) in steps.iter().enumerate() {
            let mut op = s.op;
            for (input, from) in op.inputs.iter_mut().zip(&s.from) {
                if let Some((at, sw)) = from {
                    *input = Operand::register(register[*at], *sw);
                }
            }
            // (An op reads all its inputs before it writes: it may write where one was.)
            let mut ended: Vec<usize> = s
                .from
                .iter()
                .flatten()
                .map(|(at, _)| *at)
                .filter(|at| last[*at] == k)
                .collect();
            ended.sort_unstable();
            ended.dedup();
            free.extend(ended.iter().map(|at| register[*at]));
            if op.code != Code::Stops {
                let r = free.pop().ok_or(GraphError::TooWide)?;
                register[k] = r;
                op.to = r as u8;
                if last[k] == 0 {
                    // (Nobody reads it.)
                    free.push(r);
                }
            }
            ops.push(op);
        }
        let flat = ops.iter().any(|op| op.code == Code::Place && !op.solid);
        Ok(Program {
            ops,
            outputs: ends
                .into_iter()
                .map(|(c, at, sw)| (c, Operand::register(register[at], sw)))
                .collect(),
            pictures,
            below,
            flat,
        })
    }

    /// About how much work a texel is, in simple ops.
    pub fn cost(&self) -> u32 {
        self.ops
            .iter()
            .map(|op| op.code.cost(&op.consts, &op.inputs))
            .sum()
    }

    /// Whether it gives `target`.
    pub fn gives(&self, target: Option<Channel>) -> bool {
        self.outputs.iter().any(|(c, _)| *c == target)
    }
}
