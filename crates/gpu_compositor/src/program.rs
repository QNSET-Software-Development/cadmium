//! Compiles a Texture Set's layer tree into the flat op program run by
//! `shaders/compute/composite.wgsl`. The semantics mirror the CPU reference compositor exactly:
//! hidden or fully transparent layers are skipped, masks are evaluated just before the layer (or
//! group end) they apply to, and the normal channel always blends as Normal.
//!
//! Filters that read the texels around each one (blur, sharpen, high pass, bevel, emboss,
//! height to normal) and masks that blur stack results read *fields* ([`Program::fields`]):
//! values of the stack at one point of the program, computed over a region by running the
//! program up to there for every texel, stored (on a lattice for wide blurs, see
//! `cadmium_compositor::filter`) and blurred. The final pass reads them instead of the texels
//! around.

use crate::pictures::Pictures;
use bytemuck::{Pod, Zeroable};
use cadmium_compositor::PartMap;
use cadmium_compositor::tiles::Tiled;
use cadmium_document::{
    BlendMode, FilterKind, Layer, LayerContent, LayerFilter, LayerId, Mask, MaskBlend, MaskEffect,
    MaskEffectKind, TextureSet,
};
use cadmium_graph::{Code, Prepared as PreparedGraph, Program as GraphProgram, Setting};
use cadmium_material::Channel;
use cadmium_painting::{PreparedPlacement, PreparedTexture, TexturePlacement, TextureProjection};
use cadmium_procedural::noise::Perlin;
use cadmium_procedural::{Generator, GeneratorContext};
use glam::Vec3;
use std::collections::{HashMap, HashSet};

/// Deepest group nesting the shader supports.
pub const MAX_GROUP_DEPTH: usize = 16;

/// Most distinct (layer, channel) stack results one program's anchors can read.
pub const MAX_CAPTURES: usize = 32;

pub const OP_LAYER: u32 = 1;
pub const OP_FILL: u32 = 2;
pub const OP_RASTER: u32 = 3;
pub const OP_PUSH: u32 = 4;
pub const OP_POP: u32 = 5;
pub const OP_MASK_BEGIN: u32 = 6;
pub const OP_MASK_FILL: u32 = 7;
pub const OP_MASK_PAINT: u32 = 8;
pub const OP_MASK_LEVELS: u32 = 9;
pub const OP_MASK_GENERATOR: u32 = 10;
pub const OP_MASK_END: u32 = 11;
pub const OP_ATTRIBUTE: u32 = 12;
pub const OP_MASK_CURVE: u32 = 13;
pub const OP_MASK_BLUR: u32 = 14;
pub const OP_MASK_WARP: u32 = 15;
pub const OP_MASK_ANCHOR: u32 = 16;
pub const OP_FILTER_DATA: u32 = 17;
pub const OP_FILTER: u32 = 20;
pub const OP_CAPTURE: u32 = 21;
pub const OP_MASK_STACK: u32 = 22;
pub const OP_PLACE: u32 = 23;
pub const OP_TEXTURE: u32 = 24;
pub const OP_MASK_TEXTURE: u32 = 25;
pub const OP_MASK_PARTS: u32 = 26;
pub const OP_COVER: u32 = 27;
pub const OP_FADE: u32 = 28;
pub const OP_GRAPH_BEGIN: u32 = 29;
pub const OP_GRAPH_PLANE: u32 = 30;
pub const OP_GRAPH: u32 = 31;
pub const OP_GRAPH_GIVE: u32 = 32;
pub const OP_GRAPH_LAY: u32 = 33;
pub const OP_MASK_GRAPH: u32 = 34;
/// Ends a layer for the weights of tiled materials: which it is + 1 (`a`), or a group (`b`).
pub const OP_WEIGH: u32 = 35;

/// Most fields one program may read.
pub const MAX_FIELDS: usize = 16;

/// Shader code of a filter kind (the low byte of `OP_FILTER`'s `c`).
pub fn filter_code(kind: &FilterKind) -> u32 {
    match kind {
        FilterKind::Blur { .. } => 0,
        FilterKind::Sharpen { .. } => 1,
        FilterKind::HighPass { .. } => 2,
        FilterKind::Levels { .. } => 3,
        FilterKind::ColorCorrection { .. } => 4,
        FilterKind::Emboss { .. } => 5,
        FilterKind::Bevel { .. } => 6,
        FilterKind::GradientMap { .. } => 7,
        FilterKind::HeightToNormal { .. } => 8,
        FilterKind::NormalToHeight { .. } => 9,
    }
}

/// A field: values of the stack at one point of the program, over a region.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Field {
    /// Ops `0..op` compute it.
    pub op: u32,
    /// Accumulator channels it holds (bits; a capture holds one value).
    pub channels: u32,
    pub input: FieldInput,
    /// Blur radius (a fraction of the tile width); 0 for fields read as they are.
    pub radius: f32,
    /// Readers interpolate it at their texel (blurs), or read it up to `around` (a fraction of
    /// the tile width) plus one texel away.
    pub read: FieldRead,
}

/// What a field stores per channel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FieldInput {
    /// The running result.
    Value,
    /// 1 where the value is above the threshold, else 0 (bevels).
    Above(f32),
    /// The finished value (height to normal reads finished height).
    Finished,
    /// A captured stack result (an anchor value), by capture slot.
    Capture(u32),
    /// The divergence of the slopes that the normals in another field (by its index) describe:
    /// what normal to height spreads over its scales. Such a field is a sum, not an average:
    /// what lies beyond an island counts as nothing.
    Divergence(u32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FieldRead {
    Interpolated,
    Around(f32),
}

impl Program {
    /// How many texels around one it reads in a texture whose tiles are `side` texels wide: by
    /// itself, and through its fields one after the other.
    pub fn reach_in(&self, side: u32) -> u32 {
        use cadmium_compositor::filter::{blur_reach, tap_reach};
        let own = (self.reach * side as f32).ceil() as u32 + u32::from(self.reach > 0.0);
        let through = |f: &Field| {
            let blur = match f.radius > 0.0 {
                true => blur_reach(f.radius, side),
                false => 0,
            };
            match f.read {
                FieldRead::Interpolated => blur,
                FieldRead::Around(r) => blur + tap_reach(r, side),
            }
        };
        own + self.fields.iter().map(through).sum::<u32>()
    }
}

impl Field {
    /// Shader code of the input (`FieldDesc` word 2.y).
    pub fn input_code(&self) -> u32 {
        match self.input {
            FieldInput::Value => 0,
            FieldInput::Above(_) => 1,
            FieldInput::Finished => 2,
            FieldInput::Capture(_) => 3,
            FieldInput::Divergence(_) => 4,
        }
    }
}

/// One program instruction; layout matches `struct Op` in the shader (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct Op {
    pub code: u32,
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub v: [f32; 4],
    pub w: [f32; 4],
    pub x: [f32; 4],
}

impl Op {
    fn new(code: u32) -> Op {
        Op {
            code,
            ..Default::default()
        }
    }

    /// Finds where the pictures after it are read.
    pub(crate) fn place(p: &PreparedPlacement) -> Op {
        Op {
            code: OP_PLACE,
            a: p.projection as u32 | (p.repeat as u32) << 8,
            b: p.extra[0].to_bits(),
            c: p.extra[1].to_bits(),
            v: p.turn.to_array(),
            w: p.center.extend(p.scale).to_array(),
            x: [p.cos, p.sin, p.offset.x, p.offset.y],
        }
    }

    /// A picture (starting at word `at`) for `channel`.
    pub(crate) fn texture(t: &PreparedTexture, at: u32, channel: Channel, blend: u32) -> Op {
        Op {
            code: OP_TEXTURE,
            a: channel_index(channel),
            b: blend,
            c: at,
            v: t.low.extend(t.mip.width as f32).to_array(),
            w: t.high.extend(t.mip.height as f32).to_array(),
            x: [
                t.aspect,
                (t.key.format as u32 + if t.normal { NORMALS } else { 0 }) as f32,
                t.texels,
                0.0,
            ],
        }
    }
}

/// Added to a picture's format when its colours are normals.
const NORMALS: u32 = 4;

/// Mesh maps the 2D view can preview.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MeshMap {
    AmbientOcclusion,
    Curvature,
    Thickness,
}

/// A compiled program plus the noise permutation tables its generators use.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Program {
    pub ops: Vec<Op>,
    /// Concatenated 512-entry permutation tables, which generator ops index by offset, and the
    /// parts layers are limited to (`OP_MASK_PARTS`), a bit each.
    pub perms: Vec<u32>,
    /// Deepest group nesting that emits ops (the shader's stack must hold this many levels).
    pub depth: u32,
    /// How many channels it works out ([`Channel::span`]); 0 in a program that is not of a stack.
    pub channels: usize,
    /// It has procedural graphs.
    pub graphs: bool,
    /// About how much work the graphs of one texel are, in simple ops: a pass is over fewer texels
    /// the more it is.
    pub graph_cost: u32,
    /// How far any texel's result reads other texels (blur and warp), as a fraction of the
    /// texture width: changes must be recomposited this far around.
    pub reach: f32,
    /// Fields the program reads, in program order.
    pub fields: Vec<Field>,
    /// Stack results captured for anchors.
    pub captures: u32,
    pub(crate) seeds: HashMap<u32, u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompileError {
    TooDeep,
    TooManyAnchors,
    TooManyFilters,
    /// The GPU had no room for the Texture Set's working textures at this size.
    OutOfMemory {
        width: u32,
        height: u32,
    },
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompileError::TooDeep => write!(
                f,
                "groups are nested more than {MAX_GROUP_DEPTH} levels deep"
            ),
            CompileError::TooManyAnchors => write!(
                f,
                "anchors read more than {MAX_CAPTURES} different stack results"
            ),
            CompileError::TooManyFilters => write!(
                f,
                "more than {MAX_FIELDS} filters and blurred anchors read the texels around them"
            ),
            CompileError::OutOfMemory { width, height } => write!(
                f,
                "the graphics card does not have enough free memory for a {width} \u{d7} {height} texture; lower its resolution"
            ),
        }
    }
}

impl std::error::Error for CompileError {}

/// Index of a channel in the shader's accumulator array (`Channel::ALL` order).
pub fn channel_index(c: Channel) -> u32 {
    c.index() as u32
}

/// Shader code of a layer blend mode.
pub fn blend_code(mode: BlendMode) -> u32 {
    match mode {
        BlendMode::Normal => 0,
        BlendMode::Multiply => 1,
        BlendMode::Screen => 2,
        BlendMode::Overlay => 3,
        BlendMode::Add => 4,
        BlendMode::Subtract => 5,
        BlendMode::Lighten => 6,
        BlendMode::Darken => 7,
        BlendMode::Difference => 8,
        BlendMode::Hue => 9,
        BlendMode::Saturation => 10,
        BlendMode::Color => 11,
        BlendMode::Luminosity => 12,
        BlendMode::Isolated => 15,
    }
}

/// How a group is blended with each channel (0: it was not put together by itself), four bits each,
/// as `OP_POP` holds them: eight channels in `b` and in `c`, then six in each part of `v`, which is
/// as many as a float holds exactly.
fn group_modes(modes: &[u32], pop: &mut Op) {
    let packed = |some: &[u32]| {
        let bits = some.iter().enumerate();
        bits.fold(0, |all, (k, mode)| all | mode << (4 * k))
    };
    let of = |from: usize, count: usize| {
        packed(&modes[from.min(modes.len())..(from + count).min(modes.len())])
    };
    (pop.b, pop.c) = (of(0, 8), of(8, 8));
    pop.v = std::array::from_fn(|k| of(16 + 6 * k, 6) as f32);
}

/// Shader code of a mask effect blend mode.
pub fn mask_blend_code(mode: MaskBlend) -> u32 {
    match mode {
        MaskBlend::Normal => 0,
        MaskBlend::Multiply => 1,
        MaskBlend::Add => 2,
        MaskBlend::Subtract => 3,
        MaskBlend::Max => 4,
        MaskBlend::Min => 5,
    }
}

/// Builds programs; `slice` maps (raster id, channel) to its texture-array slice.
pub struct Compiler<'a> {
    ctx: GeneratorContext,
    slice: &'a dyn Fn(LayerId, Channel) -> Option<u32>,
    /// Where the pictures of fills and masks are (without: they are left out).
    pictures: Option<Pictures<'a>>,
    /// The parts of the model (without: every layer is on all of them).
    parts: Option<&'a PartMap>,
    program: Program,
    /// Capture slot of each (layer, channel) stack result an anchor reads.
    captures: HashMap<(LayerId, Channel), u32>,
    /// Stack anchors that read a capture (the others have no effect).
    stack_anchors: HashSet<LayerId>,
    /// Compile only up to this layer's mask (a mask preview that reads the stack).
    preview: Option<LayerId>,
    done: bool,
    /// Fields of the mask being compiled, by capture slot.
    mask_fields: HashMap<u32, u32>,
    /// Too many fields were needed.
    overflow: bool,
    /// The channels after the standard ones that count: those of the Texture Set, and those its
    /// anchors read. (The others are not worked out, whatever layers hold of them.)
    more: HashSet<Channel>,
    /// The tiled materials whose weights are worked out ([`Compiler::weights`]).
    weigh: Vec<LayerId>,
}

impl std::fmt::Debug for Compiler<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Compiler")
            .field("ops", &self.program.ops.len())
            .finish()
    }
}

impl<'a> Compiler<'a> {
    pub fn new(ctx: GeneratorContext, slice: &'a dyn Fn(LayerId, Channel) -> Option<u32>) -> Self {
        Compiler {
            ctx,
            slice,
            pictures: None,
            parts: None,
            program: Program::default(),
            captures: HashMap::new(),
            stack_anchors: HashSet::new(),
            preview: None,
            done: false,
            mask_fields: HashMap::new(),
            overflow: false,
            more: HashSet::new(),
            weigh: Vec::new(),
        }
    }

    /// Whether what layers lay over `channel` counts.
    fn counts(&self, channel: Channel) -> bool {
        channel.is_standard() || self.more.contains(&channel)
    }

    /// With the pictures of fills and masks.
    pub fn with_pictures(mut self, pictures: Pictures<'a>) -> Self {
        self.pictures = Some(pictures);
        self
    }

    /// With the parts of the model layers can be limited to.
    pub fn with_parts(mut self, parts: Option<&'a PartMap>) -> Self {
        self.parts = parts;
        self
    }

    /// A layer's own content, for a thumbnail: what it lays over one channel (its colour, if it
    /// has one).
    pub fn content(mut self, layer: &Layer) -> Option<Program> {
        match &layer.content {
            LayerContent::Fill {
                textures: Some(t), ..
            } if self.graph_content(t) => {}
            LayerContent::Fill { values, textures } => {
                let picture = textures.as_deref().and_then(|t| {
                    let (c, texture) = t
                        .channels
                        .get_key_value(&Channel::BaseColor)
                        // (A colour of its own shows more than another channel's picture.)
                        .or_else(|| {
                            (!values.contains_key(&Channel::BaseColor))
                                .then(|| t.channels.iter().next())?
                        })?;
                    let pictures = self.pictures.as_ref()?;
                    let (found, at) = pictures.find(texture, Some(*c), &t.placement)?;
                    let place = Op::place(&t.placement.prepare(&pictures.ctx));
                    Some([place, Op::texture(&found, at, *c, 0)])
                });
                match picture {
                    Some(ops) => self.program.ops.extend(ops),
                    None => {
                        let (c, v) = values
                            .get_key_value(&Channel::BaseColor)
                            .or_else(|| values.iter().next())
                            .map_or((Channel::BaseColor, [0.5; 4]), |(c, v)| (*c, *v));
                        let mut op = Op::new(OP_FILL);
                        op.a = channel_index(c);
                        op.v = v;
                        self.program.ops.push(op);
                    }
                }
            }
            LayerContent::Paint { .. } => {
                let found = std::iter::once(Channel::BaseColor)
                    .chain(Channel::ALL)
                    .find_map(|c| (self.slice)(layer.id, c).map(|s| (c, s)));
                if let Some((c, slice)) = found {
                    let mut op = Op::new(OP_RASTER);
                    op.a = channel_index(c);
                    op.c = slice;
                    self.program.ops.push(op);
                }
            }
            LayerContent::Group { .. }
            | LayerContent::Filter { .. }
            | LayerContent::Linked { .. } => return None,
        }
        Some(self.program)
    }

    /// The graph of a fill, for a thumbnail: the last op lays the channel to show. Returns whether
    /// there is one.
    fn graph_content(&mut self, textures: &cadmium_document::FillTextures) -> bool {
        let Some(flat) = textures.graph.as_ref().and_then(|g| g.flat.as_deref()) else {
            return false;
        };
        let given: Vec<Channel> = flat.channels().collect();
        let shown = given.iter().find(|c| **c == Channel::BaseColor);
        let Some(&channel) = shown.or(given.first()) else {
            return false;
        };
        let Ok(program) = GraphProgram::of_fill(flat, &[channel]) else {
            return false;
        };
        let slot = |c| program.outputs.iter().position(|(o, _)| *o == c);
        let mask = slot(None).map_or(0, |k| k + 1);
        let Some(k) = slot(Some(channel)) else {
            return false;
        };
        let Some(ops) = self.graph(program, &textures.placement, false) else {
            return false;
        };
        let mut begin = Op::new(OP_LAYER);
        begin.v[0] = 1.0;
        let mut lay = Op::new(OP_GRAPH_LAY);
        lay.a = channel_index(channel);
        lay.c = k as u32;
        lay.v[0] = mask as f32;
        self.program.channels = Channel::span(&[channel]);
        self.program.ops.push(begin);
        self.program.ops.extend(ops);
        self.program.ops.push(lay);
        true
    }

    /// Ends a layer (or a group) for the weights of tiled materials.
    fn weigh(&mut self, layer: &Layer, group: bool) {
        if !self.weigh.is_empty() {
            let mut op = Op::new(OP_WEIGH);
            let own = self.weigh.iter().position(|id| *id == layer.id);
            op.a = own.map_or(0, |k| k as u32 + 1);
            op.b = u32::from(group);
            self.program.ops.push(op);
        }
    }

    /// The full layer stack of `set`, for how much of it is each of the `tiled` materials.
    pub fn weights(mut self, set: &TextureSet, tiled: &[Tiled]) -> Result<Program, CompileError> {
        self.weigh = tiled.iter().map(|t| t.layer).collect();
        self.stack(set)
    }

    /// The full layer stack of `set`.
    pub fn stack(mut self, set: &TextureSet) -> Result<Program, CompileError> {
        self.find_captures(set)?;
        self.layers(&set.layers, 0)?;
        if self.overflow {
            return Err(CompileError::TooManyFilters);
        }
        Ok(self.finish())
    }

    /// The layer stack of `set`, counting from its layer `first` on (in its list) how far each
    /// texel is covered (see `cadmium_compositor::lifted`).
    pub fn covering(mut self, set: &TextureSet, first: usize) -> Result<Program, CompileError> {
        self.find_captures(set)?;
        let first = first.min(set.layers.len());
        self.layers(&set.layers[..first], 0)?;
        self.program.ops.push(Op::new(OP_COVER));
        self.layers(&set.layers[first..], 0)?;
        if self.overflow {
            return Err(CompileError::TooManyFilters);
        }
        Ok(self.finish())
    }

    /// The mask of one layer (2D preview). `None` if it has no enabled mask. Its anchors to the
    /// stack have no effect (see [`Compiler::layer_mask_in`]).
    pub fn layer_mask(mut self, layer: &Layer) -> Option<Program> {
        let mask = layer.mask.as_ref().filter(|m| m.enabled)?;
        self.mask(mask);
        Some(self.finish())
    }

    /// The mask of `layer` in `set` (2D preview). A mask that reads the stack's result runs the
    /// stack up to the layer first. `None` if it has no enabled mask.
    pub fn layer_mask_in(mut self, set: &TextureSet, layer: &Layer) -> Option<Program> {
        let mask = layer.mask.as_ref().filter(|m| m.enabled)?;
        let reads_stack = mask.effects.iter().any(|e| {
            matches!(e.kind, MaskEffectKind::Anchor { layer: target, stack: true, .. }
                if set.stack_anchor_valid(layer.id, target))
        });
        if !reads_stack {
            return self.layer_mask(layer);
        }
        self.find_captures(set).ok()?;
        self.preview = Some(layer.id);
        self.layers(&set.layers, 0).ok()?;
        (self.done && !self.overflow).then(|| self.finish())
    }

    /// The program.
    fn finish(mut self) -> Program {
        self.program.captures = self.captures.len() as u32;
        self.program.channels = Channel::span(&self.more);
        self.program
    }

    /// Adds a field taken at the current op; returns its index.
    fn field(&mut self, field: Field) -> u32 {
        if self.program.fields.len() >= MAX_FIELDS {
            self.overflow = true;
            return 0;
        }
        self.program.fields.push(Field {
            op: self.program.ops.len() as u32,
            ..field
        });
        self.program.fields.len() as u32 - 1
    }

    /// Assigns capture slots to the stack results the valid stack anchors of `set` read.
    fn find_captures(&mut self, set: &TextureSet) -> Result<(), CompileError> {
        self.more
            .extend(set.channels.iter().filter(|c| !c.is_standard()));
        let mut found = Vec::new();
        set.walk(&mut |l, _| {
            // (What graphs read below them counts as well.)
            for flat in l.graph_uses().filter_map(|u| u.flat.as_deref()) {
                for n in &flat.nodes {
                    if let cadmium_graph::NodeKind::Below { channel, .. } = n.kind
                        && !channel.is_standard()
                    {
                        self.more.insert(channel);
                    }
                }
            }
            for e in l.mask.iter().flat_map(|m| &m.effects) {
                if let MaskEffectKind::Anchor {
                    layer,
                    channel,
                    stack: true,
                } = e.kind
                    && set.stack_anchor_valid(l.id, layer)
                {
                    found.push((e.id, layer, channel));
                }
            }
        });
        for (effect, layer, channel) in found {
            let next = self.captures.len() as u32;
            self.captures.entry((layer, channel)).or_insert(next);
            if !channel.is_standard() {
                self.more.insert(channel);
            }
            self.stack_anchors.insert(effect);
        }
        if self.captures.len() > MAX_CAPTURES {
            return Err(CompileError::TooManyAnchors);
        }
        Ok(())
    }

    /// Emits the captures of stack results just above `layer` (with `whole`, of every layer in
    /// it: they are skipped, so the result there is the same).
    fn capture(&mut self, layer: &Layer, whole: bool) {
        let mut ids = vec![layer.id];
        if whole && let LayerContent::Group { children } = &layer.content {
            fn collect(layers: &[Layer], out: &mut Vec<LayerId>) {
                for l in layers {
                    out.push(l.id);
                    if let LayerContent::Group { children } = &l.content {
                        collect(children, out);
                    }
                }
            }
            collect(children, &mut ids);
        }
        let mut slots: Vec<(Channel, u32)> = self
            .captures
            .iter()
            .filter(|((id, _), _)| ids.contains(id))
            .map(|((_, c), &slot)| (*c, slot))
            .collect();
        slots.sort_by_key(|&(_, s)| s);
        for (channel, slot) in slots {
            let mut op = Op::new(OP_CAPTURE);
            op.a = channel_index(channel);
            op.c = slot;
            self.program.ops.push(op);
        }
    }

    /// One mask effect on its own, over black (2D preview). `None` for effects without an
    /// output of their own (levels) or paint effects without strokes yet.
    pub fn effect(mut self, effect: &MaskEffect) -> Option<Program> {
        if effect.kind.is_filter() {
            return None;
        }
        let alone = MaskEffect {
            enabled: true,
            opacity: 1.0,
            blend: MaskBlend::Normal,
            ..effect.clone()
        };
        let mut begin = Op::new(OP_MASK_BEGIN);
        begin.v[0] = 0.0;
        self.program.ops.push(begin);
        if !self.mask_effect(&alone) {
            return None;
        }
        self.program.ops.push(Op::new(OP_MASK_END));
        Some(self.finish())
    }

    /// A baked mesh map (2D preview).
    pub fn mesh_map(mut self, map: MeshMap) -> Program {
        let mut op = Op::new(OP_ATTRIBUTE);
        op.a = match map {
            MeshMap::AmbientOcclusion => 0,
            MeshMap::Curvature => 1,
            MeshMap::Thickness => 2,
        };
        self.program.ops.push(op);
        self.finish()
    }

    fn layers(&mut self, layers: &[Layer], depth: usize) -> Result<(), CompileError> {
        for layer in layers {
            if self.done {
                return Ok(());
            }
            let contains_preview = self.preview.is_some_and(|p| {
                layer.id == p || {
                    let mut hit = false;
                    if let LayerContent::Group { children } = &layer.content {
                        fn find(layers: &[Layer], id: LayerId) -> bool {
                            layers.iter().any(|l| {
                                l.id == id
                                    || matches!(&l.content, LayerContent::Group { children }
                                        if find(children, id))
                            })
                        }
                        hit = find(children, p);
                    }
                    hit
                }
            });
            let hidden = !layer.props.visible || layer.props.opacity <= 0.0;
            if hidden || self.preview == Some(layer.id) {
                if hidden {
                    self.capture(layer, true);
                }
                if contains_preview {
                    // A mask preview: the layer's mask is what is shown, wherever it is.
                    let owner = self.preview.expect("checked");
                    let mut found = None;
                    let mut stack = vec![layer];
                    while let Some(l) = stack.pop() {
                        if l.id == owner {
                            found = Some(l);
                        }
                        if let LayerContent::Group { children } = &l.content {
                            stack.extend(children);
                        }
                    }
                    if let Some(m) = found.and_then(|l| l.mask.as_ref()).filter(|m| m.enabled) {
                        self.mask(m);
                    }
                    self.done = true;
                    return Ok(());
                }
                continue;
            }
            match &layer.content {
                LayerContent::Group { children } => {
                    if depth + 1 > MAX_GROUP_DEPTH {
                        return Err(CompileError::TooDeep);
                    }
                    let start = self.program.ops.len();
                    let modes = Channel::ALL.map(|c| match layer.props.mix(c) {
                        Some((_, BlendMode::Normal)) | None => 0,
                        Some((_, mode)) => blend_code(mode),
                    });
                    let mut push = Op::new(OP_PUSH);
                    let alone = modes.iter().enumerate().filter(|(_, m)| **m != 0);
                    push.a = alone.fold(0, |all, (k, _)| all | 1 << k);
                    self.program.ops.push(push);
                    self.layers(children, depth + 1)?;
                    if self.done {
                        return Ok(());
                    }
                    if self.program.ops[start + 1..]
                        .iter()
                        .all(|op| op.code == OP_CAPTURE)
                    {
                        // Nothing inside: the group is a no-op (its captures see the stack as
                        // it is here).
                        self.program.ops.remove(start);
                        self.capture(layer, false);
                        continue;
                    }
                    self.program.depth = self.program.depth.max(depth as u32 + 1);
                    let masked = self.masks(layer);
                    let opacities: Vec<[f32; 4]> = Channel::ALL
                        .map(|c| layer.props.mix(c).map_or(0.0, |(o, _)| o))
                        .chunks_exact(4)
                        .map(|c| [c[0], c[1], c[2], c[3]])
                        .collect();
                    if !self.more.is_empty() {
                        for (k, some) in opacities[2..].chunks(3).enumerate() {
                            let mut fade = Op::new(OP_FADE);
                            fade.a = 3 * k as u32;
                            let at = |k: usize| some.get(k).copied().unwrap_or_default();
                            (fade.v, fade.w, fade.x) = (at(0), at(1), at(2));
                            self.program.ops.push(fade);
                        }
                    }
                    let mut pop = Op::new(OP_POP);
                    pop.a = masked as u32;
                    (pop.w, pop.x) = (opacities[0], opacities[1]);
                    group_modes(&modes, &mut pop);
                    self.program.ops.push(pop);
                    self.weigh(layer, true);
                }
                LayerContent::Filter { filter } => {
                    self.filter_layer(layer, filter);
                    self.weigh(layer, false);
                }
                content => {
                    // What it lays over each channel, and at which opacity.
                    let mut sources: Vec<(f32, Op)> = Vec::new();
                    let mut given: Vec<Channel> = Vec::new();
                    if let LayerContent::Fill {
                        textures: Some(t), ..
                    } = content
                    {
                        (given, sources) = self.graph_fill(layer, t);
                    }
                    for channel in Channel::ALL {
                        let Some((opacity, mode)) = layer
                            .props
                            .mix(channel)
                            .filter(|_| self.counts(channel) && !given.contains(&channel))
                        else {
                            continue;
                        };
                        let mut op = match content {
                            LayerContent::Fill { values, textures } => {
                                let picture = textures
                                    .as_deref()
                                    .and_then(|t| Some((t.channels.get(&channel)?, &t.placement)));
                                match (picture, values.get(&channel)) {
                                    (Some((t, placement)), _) => {
                                        // (Nothing while its image is missing.)
                                        let Some((ctx, (found, at))) =
                                            self.pictures.as_ref().and_then(|p| {
                                                Some((p.ctx, p.find(t, Some(channel), placement)?))
                                            })
                                        else {
                                            continue;
                                        };
                                        if sources.iter().all(|(_, o)| o.code != OP_PLACE) {
                                            let place = Op::place(&placement.prepare(&ctx));
                                            sources.push((opacity, place));
                                        }
                                        Op::texture(&found, at, channel, 0)
                                    }
                                    (None, Some(v)) => {
                                        let mut op = Op::new(OP_FILL);
                                        op.v = *v;
                                        op
                                    }
                                    (None, None) => continue,
                                }
                            }
                            LayerContent::Paint { .. } => match (self.slice)(layer.id, channel) {
                                Some(slice) => {
                                    let mut op = Op::new(OP_RASTER);
                                    op.c = slice;
                                    op
                                }
                                None => continue,
                            },
                            // (Linked copies are put together before anything is computed: see
                            // `Project::resolved`.)
                            LayerContent::Group { .. }
                            | LayerContent::Filter { .. }
                            | LayerContent::Linked { .. } => continue,
                        };
                        op.a = channel_index(channel);
                        op.b = blend_code(mode);
                        sources.push((opacity, op));
                    }
                    if !sources.is_empty() {
                        let masked = self.masks(layer);
                        let mut begin = Op::new(OP_LAYER);
                        begin.a = masked as u32;
                        // A guide layer is drawn only where its kind of guide is asked for.
                        begin.b = match (layer.guide, layer.guide_kind) {
                            (false, _) => 0,
                            (true, cadmium_document::GuideKind::QuickMask) => {
                                crate::GUIDE_QUICK_MASK
                            }
                            (true, cadmium_document::GuideKind::BakeSkew) => crate::GUIDE_BAKE_SKEW,
                        };
                        self.layer_ops(begin, sources);
                        self.weigh(layer, false);
                    }
                }
            }
            self.capture(layer, false);
        }
        Ok(())
    }

    /// What the graph of a fill lays over the channels it gives (and which those are): the graph's
    /// ops, then one for each channel.
    fn graph_fill(
        &mut self,
        layer: &Layer,
        textures: &cadmium_document::FillTextures,
    ) -> (Vec<Channel>, Vec<(f32, Op)>) {
        let Some(flat) = textures.graph.as_ref().and_then(|g| g.flat.as_deref()) else {
            return Default::default();
        };
        // (It gives a channel even where the layer leaves it alone: nothing else is laid there.)
        let given: Vec<Channel> = flat.channels().collect();
        let mixes: Vec<(Channel, f32, BlendMode)> = given
            .iter()
            .filter(|c| self.counts(**c))
            .filter_map(|&c| layer.props.mix(c).map(|(o, m)| (c, o, m)))
            .collect();
        let channels: Vec<Channel> = mixes.iter().map(|m| m.0).collect();
        let Some(program) = GraphProgram::of_fill(flat, &channels)
            .ok()
            .filter(|_| !channels.is_empty())
        else {
            return (given, Vec::new());
        };
        let slot = |c| program.outputs.iter().position(|(o, _)| *o == c);
        let mask = slot(None).map_or(0, |k| k + 1);
        let mut lays = Vec::new();
        for (channel, opacity, mode) in mixes {
            if let Some(k) = slot(Some(channel)) {
                let mut op = Op::new(OP_GRAPH_LAY);
                op.a = channel_index(channel);
                op.b = blend_code(mode);
                op.c = k as u32;
                op.v[0] = mask as f32;
                lays.push((opacity, op));
            }
        }
        let Some(ops) = self.graph(program, &textures.placement, false) else {
            return (given, Vec::new());
        };
        // (The graph's own ops come before the first channel, at its opacity: they lay nothing.)
        let first = lays.first().map_or(1.0, |l| l.0);
        let ops = ops.into_iter().map(|op| (first, op));
        (given, ops.chain(lays).collect())
    }

    /// The ops that evaluate `program`, leaving what it gives where [`OP_GRAPH_LAY`] and
    /// [`OP_MASK_GRAPH`] find it. `None` without pictures (they come with what graphs are laid on).
    fn graph(
        &mut self,
        program: GraphProgram,
        placement: &TexturePlacement,
        in_mask: bool,
    ) -> Option<Vec<Op>> {
        let pictures = self.pictures?;
        let setting = Setting {
            ctx: &pictures.ctx,
            images: pictures.images,
        };
        let graph = PreparedGraph::new(program, placement, setting);
        // What it reads blurred below it, as fields taken here.
        let fields: Vec<u32> = graph
            .program
            .below
            .iter()
            .map(|&(channel, blur)| {
                if in_mask || blur <= 0.0 {
                    return 0;
                }
                1 + self.field(Field {
                    op: 0,
                    channels: 1 << channel_index(channel),
                    input: FieldInput::Finished,
                    radius: blur,
                    read: FieldRead::Interpolated,
                })
            })
            .collect();
        self.program.graphs = true;
        let planes = graph.planes() as u32;
        self.program.graph_cost += graph.program.cost() * planes;
        let mut nodes = Vec::with_capacity(graph.program.ops.len());
        for op in &graph.program.ops {
            let mut out = Op::new(OP_GRAPH);
            out.a = op.packed_code(graph.tiled(op.solid));
            [out.b, out.c] = op.packed_inputs();
            let c = &op.consts;
            out.v = [c[0], c[1], c[2], c[3]];
            out.w = [c[4], c[5], c[6], c[7]];
            out.x = [c[8], c[9], c[10], c[11]];
            match op.code {
                Code::Below => {
                    let k = usize::from(op.mode);
                    let channel = channel_index(graph.program.below[k].0);
                    out.a = out.a & !0xff00 | channel << 8;
                    out.v = [fields[k] as f32, f32::from(u8::from(in_mask)), 0.0, 0.0];
                }
                Code::Image => {
                    let found = graph.pictures[usize::from(op.mode)]
                        .as_ref()
                        .and_then(|t| Some((t, (pictures.offset)(&t.key)?)));
                    match found {
                        Some((t, at)) => {
                            out.c = at;
                            let format = t.key.format as u32 + if t.normal { NORMALS } else { 0 };
                            out.v = [c[0], t.mip.width as f32, t.mip.height as f32, format as f32];
                            out.w = t.low.extend(0.0).to_array();
                            out.x = t.high.extend(0.0).to_array();
                        }
                        // (Nothing while its image is missing: a constant of nothing.)
                        None => {
                            out.a = out.a & 0x00ff_0000 | Code::Constant as u32;
                            (out.b, out.c) = (0, 0);
                            (out.v, out.w, out.x) = ([0.0; 4], [0.0; 4], [0.0; 4]);
                        }
                    }
                }
                _ => {}
            }
            nodes.push(out);
        }
        for (k, (channel, input)) in graph.program.outputs.iter().enumerate() {
            let mut out = Op::new(OP_GRAPH_GIVE);
            out.a = k as u32;
            out.b = u32::from(input.0);
            out.c = u32::from(*channel == Some(Channel::Normal));
            nodes.push(out);
        }
        let p = &graph.placement;
        let mut begin = Op::new(OP_GRAPH_BEGIN);
        begin.a = planes * (nodes.len() as u32 + 1);
        begin.v = p.turn.to_array();
        begin.w = p.center.extend(graph.solid_scale).to_array();
        begin.x = [graph.aspect, graph.texel, 0.0, 0.0];
        let mut ops = vec![Op::place(p), begin];
        for k in 0..planes {
            let mut plane = Op::new(OP_GRAPH_PLANE);
            plane.a = k;
            plane.b = nodes.len() as u32;
            plane.c = u32::from(planes == 1);
            plane.v[0] = f32::from(u8::from(p.projection == TextureProjection::Uv));
            ops.push(plane);
            ops.extend(&nodes);
        }
        Some(ops)
    }

    /// Emits `sources` (each with its opacity) after `begin`, which is repeated where the opacity
    /// is another.
    fn layer_ops(&mut self, mut begin: Op, sources: Vec<(f32, Op)>) {
        let mut at = None;
        for (opacity, op) in sources {
            if at != Some(opacity) {
                begin.v[0] = opacity;
                self.program.ops.push(begin);
                at = Some(opacity);
            }
            self.program.ops.push(op);
        }
    }

    /// Emits what limits where `layer` is: its mask, and the parts of the model it is on. Returns
    /// whether anything does.
    fn masks(&mut self, layer: &Layer) -> bool {
        let mask = layer.mask.as_ref().filter(|m| m.enabled);
        let parts = layer.parts.as_ref().zip(self.parts);
        match (mask, parts) {
            (None, None) => return false,
            (Some(m), _) => self.mask(m),
            (None, Some(_)) => {
                let mut begin = Op::new(OP_MASK_BEGIN);
                begin.v[0] = 1.0;
                self.program.ops.push(begin);
            }
        }
        if let Some((parts, map)) = parts {
            let mut op = Op::new(OP_MASK_PARTS);
            op.c = self.program.perms.len() as u32;
            self.program.perms.extend(map.bits(parts));
            self.program.ops.push(op);
        }
        true
    }

    /// A filter layer: the field it reads (taken before its mask), its mask, then one
    /// `OP_FILTER` per channel.
    fn filter_layer(&mut self, layer: &Layer, filter: &LayerFilter) {
        let channels: Vec<Channel> = Channel::ALL
            .into_iter()
            .filter(|&c| filter.applies_to(c) && layer.props.mix(c).is_some() && self.counts(c))
            .collect();
        if channels.is_empty() {
            return;
        }
        let bits = |cs: &[Channel]| cs.iter().fold(0u32, |b, &c| b | (1 << channel_index(c)));
        let field = match filter.kind {
            FilterKind::Blur { radius }
            | FilterKind::Sharpen { radius, .. }
            | FilterKind::HighPass { radius } => Some(Field {
                op: 0,
                channels: bits(&channels),
                input: FieldInput::Value,
                radius: radius.max(0.0),
                read: FieldRead::Interpolated,
            }),
            FilterKind::Bevel { width, threshold } => Some(Field {
                op: 0,
                channels: bits(&channels),
                input: FieldInput::Above(threshold),
                radius: width.max(0.0),
                read: FieldRead::Interpolated,
            }),
            FilterKind::Emboss { radius, .. } => Some(Field {
                op: 0,
                channels: bits(&channels),
                input: FieldInput::Value,
                radius: 0.0,
                read: FieldRead::Around(radius.max(0.0)),
            }),
            FilterKind::HeightToNormal { .. } => Some(Field {
                op: 0,
                channels: bits(&[Channel::Height]),
                input: FieldInput::Finished,
                radius: 0.0,
                read: FieldRead::Around(0.0),
            }),
            FilterKind::Levels { .. }
            | FilterKind::ColorCorrection { .. }
            | FilterKind::GradientMap { .. }
            | FilterKind::NormalToHeight { .. } => None,
        };
        let mut field = field.map(|f| self.field(f));
        if let FilterKind::NormalToHeight { radius, .. } = filter.kind {
            // The finished normals below, a texel around; then the divergence of their slopes
            // spread over every scale (fields one after another, the widest first).
            let normals = self.field(Field {
                op: 0,
                channels: bits(&[Channel::Normal]),
                input: FieldInput::Finished,
                radius: 0.0,
                read: FieldRead::Around(0.0),
            });
            for (k, octave) in cadmium_compositor::filter::height_octaves(radius)
                .into_iter()
                .enumerate()
            {
                let spread = self.field(Field {
                    op: 0,
                    channels: bits(&[Channel::Height]),
                    input: FieldInput::Divergence(normals),
                    radius: octave,
                    read: FieldRead::Interpolated,
                });
                if k == 0 {
                    field = Some(spread);
                }
            }
        }
        let mut begin = Op::new(OP_LAYER);
        begin.a = self.masks(layer) as u32;
        let mut sources = Vec::new();
        if let FilterKind::GradientMap { stops, .. } = filter.kind {
            let mut data = Op::new(OP_FILTER_DATA);
            (data.v, data.w, data.x) = (stops[0], stops[1], stops[2]);
            self.program.ops.push(data);
        }
        for channel in channels {
            let Some((opacity, mode)) = layer.props.mix(channel) else {
                continue;
            };
            let mut op = Op::new(OP_FILTER);
            op.a = channel_index(channel);
            op.b = blend_code(mode);
            op.c = filter_code(&filter.kind) | field.map_or(0, |f| (f + 1) << 8);
            (op.v, op.w) = match filter.kind {
                FilterKind::Blur { .. } | FilterKind::HighPass { .. } => ([0.0; 4], [0.0; 4]),
                FilterKind::Sharpen { amount, .. } => ([amount, 0.0, 0.0, 0.0], [0.0; 4]),
                FilterKind::Levels { low, high, gamma } => ([low, high, gamma, 0.0], [0.0; 4]),
                FilterKind::ColorCorrection {
                    hue,
                    saturation,
                    brightness,
                    contrast,
                } => ([hue, saturation, brightness, contrast], [0.0; 4]),
                FilterKind::Emboss {
                    radius,
                    angle,
                    strength,
                } => ([radius, angle, strength, 0.0], [0.0; 4]),
                FilterKind::Bevel { threshold, .. } => ([0.0, threshold, 0.0, 0.0], [0.0; 4]),
                FilterKind::GradientMap { stops, count } => {
                    (stops[3], [count as f32, 0.0, 0.0, 0.0])
                }
                FilterKind::HeightToNormal { strength } => ([strength, 0.0, 0.0, 0.0], [0.0; 4]),
                FilterKind::NormalToHeight { strength, .. } => (
                    [
                        strength,
                        cadmium_compositor::filter::HEIGHT_OCTAVES as f32,
                        0.0,
                        0.0,
                    ],
                    [0.0; 4],
                ),
            };
            sources.push((opacity, op));
        }
        self.layer_ops(begin, sources);
    }

    /// Emits `mask`'s ops. A mask whose blurs or warps sample stack results reads them from
    /// capture fields (taken here), around each texel.
    fn mask(&mut self, mask: &Mask) {
        let enabled = || mask.effects.iter().filter(|e| e.enabled && e.opacity > 0.0);
        let reach = enabled()
            .map(|e| match e.kind {
                MaskEffectKind::Blur { radius } => radius.max(0.0),
                MaskEffectKind::Warp { intensity, .. } => intensity.max(0.0),
                _ => 0.0,
            })
            .fold(0.0, f32::max);
        self.mask_fields.clear();
        if reach > 0.0 {
            let slots: Vec<u32> = enabled()
                .filter(|e| self.stack_anchors.contains(&e.id))
                .filter_map(|e| match e.kind {
                    MaskEffectKind::Anchor {
                        layer,
                        channel,
                        stack: true,
                    } => self.captures.get(&(layer, channel)).copied(),
                    _ => None,
                })
                .collect();
            for slot in slots {
                if !self.mask_fields.contains_key(&slot) {
                    let f = self.field(Field {
                        op: 0,
                        channels: 1,
                        input: FieldInput::Capture(slot),
                        radius: 0.0,
                        read: FieldRead::Around(reach),
                    });
                    self.mask_fields.insert(slot, f);
                }
            }
        }
        let mut begin = Op::new(OP_MASK_BEGIN);
        begin.v[0] = mask.base.value();
        self.program.ops.push(begin);
        let cost = self.program.graph_cost;
        for e in &mask.effects {
            if e.enabled && e.opacity > 0.0 {
                self.mask_effect(e);
            }
        }
        if reach > 0.0 {
            // (A blur evaluates what is below it at 13 texels.)
            self.program.graph_cost = cost + (self.program.graph_cost - cost) * 14;
        }
        let mut end = Op::new(OP_MASK_END);
        end.a = mask.invert as u32;
        self.program.ops.push(end);
    }

    /// Emits one effect; returns false when it has nothing to apply.
    fn mask_effect(&mut self, e: &MaskEffect) -> bool {
        let blend = mask_blend_code(e.blend);
        let op = match &e.kind {
            MaskEffectKind::Fill { value } => {
                let mut op = Op::new(OP_MASK_FILL);
                op.b = blend;
                op.v = [*value, e.opacity, 0.0, 0.0];
                op
            }
            MaskEffectKind::Texture {
                texture, placement, ..
            } => {
                let Some((ctx, (t, at))) = self
                    .pictures
                    .as_ref()
                    .and_then(|p| Some((p.ctx, p.find(texture, None, placement)?)))
                else {
                    return false;
                };
                self.program.ops.push(Op::place(&placement.prepare(&ctx)));
                let mut op = Op::new(OP_MASK_TEXTURE);
                op.a = t.key.format as u32;
                op.b = blend;
                op.c = at;
                op.v = [t.low.x, t.high.x, e.opacity, t.aspect];
                op.w = [t.mip.width as f32, t.mip.height as f32, t.texels, 0.0];
                op
            }
            MaskEffectKind::Graph { graph, placement } => {
                let program = graph
                    .flat
                    .as_deref()
                    .and_then(|flat| GraphProgram::of_mask(flat).ok())
                    .filter(|p| !p.outputs.is_empty());
                let Some(ops) = program.and_then(|p| self.graph(p, placement, true)) else {
                    return false;
                };
                self.program.ops.extend(ops);
                let mut op = Op::new(OP_MASK_GRAPH);
                op.b = blend;
                op.v = [0.0, e.opacity, 0.0, 0.0];
                op
            }
            MaskEffectKind::Paint { .. } => match (self.slice)(e.id, Channel::Opacity) {
                Some(slice) => {
                    let mut op = Op::new(OP_MASK_PAINT);
                    op.b = blend;
                    op.c = slice;
                    op.v = [0.0, e.opacity, 0.0, 0.0];
                    op
                }
                None => return false,
            },
            MaskEffectKind::Levels { low, high, gamma } => {
                let mut op = Op::new(OP_MASK_LEVELS);
                op.v = [*low, *high, *gamma, e.opacity];
                op
            }
            MaskEffectKind::Generator { generator } => {
                let mut op = self.generator(generator);
                op.b = blend;
                op.x[3] = e.opacity;
                op
            }
            MaskEffectKind::Curve { points } => {
                let mut op = Op::new(OP_MASK_CURVE);
                op.v = [points[0], points[1], points[2], points[3]];
                op.w[0] = points[4];
                op.w[1] = e.opacity;
                op
            }
            MaskEffectKind::Blur { radius } => {
                let mut op = Op::new(OP_MASK_BLUR);
                op.v = [radius.max(0.0), e.opacity, 0.0, 0.0];
                self.program.reach = self.program.reach.max(radius.max(0.0));
                op
            }
            MaskEffectKind::Warp {
                intensity,
                scale,
                seed,
            } => {
                let mut op = Op::new(OP_MASK_WARP);
                op.c = self.perm_offset(*seed);
                op.v = [intensity.max(0.0), *scale, e.opacity, 0.0];
                self.program.reach = self.program.reach.max(intensity.max(0.0));
                op
            }
            MaskEffectKind::Anchor {
                layer,
                channel,
                stack: false,
            } => match (self.slice)(*layer, *channel) {
                Some(slice) => {
                    let mut op = Op::new(OP_MASK_ANCHOR);
                    op.a = channel_index(*channel);
                    op.b = blend;
                    op.c = slice;
                    op.v = [0.0, e.opacity, 0.0, 0.0];
                    op
                }
                None => return false,
            },
            MaskEffectKind::Anchor {
                layer,
                channel,
                stack: true,
            } => match self.captures.get(&(*layer, *channel)) {
                Some(&slot) if self.stack_anchors.contains(&e.id) => {
                    let mut op = Op::new(OP_MASK_STACK);
                    op.a = self.mask_fields.get(&slot).map_or(0, |f| f + 1);
                    op.b = blend;
                    op.c = slot;
                    op.v = [0.0, e.opacity, 0.0, 0.0];
                    op
                }
                _ => return false,
            },
        };
        self.program.ops.push(op);
        true
    }

    fn perm_offset(&mut self, seed: u32) -> u32 {
        if let Some(&o) = self.program.seeds.get(&seed) {
            return o;
        }
        let offset = self.program.perms.len() as u32;
        self.program
            .perms
            .extend(Perlin::new(seed).table().iter().map(|&b| b as u32));
        self.program.seeds.insert(seed, offset);
        offset
    }

    fn generator(&mut self, g: &Generator) -> Op {
        let mut op = Op::new(OP_MASK_GENERATOR);
        let dir = |d: [f32; 3]| Vec3::from(d).normalize_or(Vec3::Y);
        match g {
            Generator::EdgeWear(p) => {
                op.a = 0;
                op.c = self.perm_offset(p.breakup.seed);
                op.v = [p.level, p.contrast, p.breakup.amount, p.breakup.scale];
            }
            Generator::Dirt(p) => {
                op.a = 1;
                op.c = self.perm_offset(p.breakup.seed);
                op.v = [p.level, p.contrast, p.breakup.amount, p.breakup.scale];
                op.w[0] = p.cavity_weight;
            }
            Generator::Directional(p) => {
                op.a = 2;
                op.c = self.perm_offset(p.breakup.seed);
                op.v = [p.level, p.contrast, p.breakup.amount, p.breakup.scale];
                op.w = dir(p.direction).extend(0.0).to_array();
            }
            Generator::Gradient(p) => {
                op.a = 3;
                op.c = self.perm_offset(p.breakup.seed);
                op.v = [p.start, p.end, p.breakup.amount, p.breakup.scale];
                let d = dir(p.direction);
                op.w = d.extend(0.0).to_array();
                // Project the bounding box onto the direction to normalize the ramp.
                let (lo, hi) = (self.ctx.bounds_min, self.ctx.bounds_max);
                let (mut a, mut b) = (f32::INFINITY, f32::NEG_INFINITY);
                for i in 0..8 {
                    let corner = Vec3::new(
                        if i & 1 == 0 { lo.x } else { hi.x },
                        if i & 2 == 0 { lo.y } else { hi.y },
                        if i & 4 == 0 { lo.z } else { hi.z },
                    )
                    .dot(d);
                    a = a.min(corner);
                    b = b.max(corner);
                }
                op.x[0] = a;
                op.x[1] = b;
            }
            Generator::Noise(p) => {
                op.a = 4;
                op.c = self.perm_offset(p.seed);
                op.v = [p.level, p.contrast, p.scale, p.octaves as f32];
                op.w[0] = p.style.index() as f32;
            }
            Generator::Cellular(p) => {
                op.a = 6;
                op.c = self.perm_offset(p.seed);
                op.v = [p.level, p.contrast, p.scale, p.jitter];
                op.w[0] = p.mode.index() as f32;
            }
            Generator::Scratches(p) => {
                op.a = 7;
                op.c = self.perm_offset(p.seed);
                op.v = [p.density, p.width, p.scale, p.length];
                op.w = Vec3::from(p.direction)
                    .normalize_or(Vec3::X)
                    .extend(0.0)
                    .to_array();
            }
            Generator::MeshMap(p) => {
                op.a = 8;
                op.v = [
                    p.level,
                    p.contrast,
                    p.invert as u32 as f32,
                    p.map.index() as f32,
                ];
            }
            Generator::ColorSelection(p) => {
                // v, w, x: the colours (xyz); v.w: tolerance; w.w: softness; c: count.
                op.a = 5;
                let n = (p.count as usize).min(cadmium_procedural::MAX_SELECTED_COLORS);
                op.c = n as u32;
                let [c0, c1, c2] = p.colors;
                op.v = [c0[0], c0[1], c0[2], p.tolerance];
                op.w = [c1[0], c1[1], c1[2], p.softness];
                op.x[0] = c2[0];
                op.x[1] = c2[1];
                op.x[2] = c2[2];
            }
        }
        op
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadmium_document::{BakeSettings, LayerProps, MaskBase, TextureSetId};
    use cadmium_painting::ChannelValues;

    fn set_with(layers: Vec<Layer>) -> TextureSet {
        TextureSet {
            id: TextureSetId(0),
            material: "M".into(),
            resolution: [8, 8],
            channels: Channel::ALL.to_vec(),
            layers,
            bake: BakeSettings::default(),
            height_scale: 1.0,
            baked: None,
            tile_scales: Default::default(),
            surface: Default::default(),
        }
    }

    fn ctx() -> GeneratorContext {
        GeneratorContext {
            bounds_min: Vec3::splat(-1.0),
            bounds_max: Vec3::splat(1.0),
        }
    }

    fn fill(id: u64, rough: f32) -> Layer {
        let mut v = ChannelValues::new();
        v.insert(Channel::Roughness, [rough; 4]);
        Layer::fill(LayerId(id), "F", v)
    }

    /// What is composited anew around a change is all that filters read it from.
    #[test]
    fn filters_reach_as_far_as_they_read() {
        use cadmium_compositor::filter::{blur_reach, tap_reach};
        let field = |radius, read| Field {
            op: 0,
            channels: 1,
            input: FieldInput::Value,
            radius,
            read,
        };
        let of = |fields: Vec<Field>| Program {
            fields,
            ..Default::default()
        };
        assert_eq!(of(vec![]).reach_in(4096), 0);
        // (A wide blur reads further than its radius: over cells some texels apart.)
        let wide = of(vec![field(0.1, FieldRead::Interpolated)]).reach_in(8192);
        assert!(wide == blur_reach(0.1, 8192) && wide > 820 + 100, "{wide}");
        // Height to normal reads the texels beside it.
        assert_eq!(
            of(vec![field(0.0, FieldRead::Around(0.0))]).reach_in(512),
            1
        );
        let both = [
            field(0.02, FieldRead::Interpolated),
            field(0.0, FieldRead::Around(0.01)),
        ];
        let sum = blur_reach(0.02, 1024) + tap_reach(0.01, 1024);
        assert_eq!(of(both.to_vec()).reach_in(1024), sum);
    }

    #[test]
    fn op_layout_matches_the_shader() {
        assert_eq!(std::mem::size_of::<Op>(), 64);
    }

    #[test]
    fn hidden_layers_and_empty_groups_are_skipped() {
        let none = |_: LayerId, _: Channel| None;
        let mut hidden = fill(1, 0.5);
        hidden.props = LayerProps {
            visible: false,
            ..hidden.props
        };
        let empty = Layer::group(LayerId(2), "G", vec![]);
        let set = set_with(vec![hidden, empty, fill(3, 0.2)]);
        let p = Compiler::new(ctx(), &none).stack(&set).expect("compile");
        assert_eq!(
            p.ops.iter().map(|o| o.code).collect::<Vec<_>>(),
            [OP_LAYER, OP_FILL]
        );
    }

    #[test]
    fn channels_take_their_own_opacity_and_blending() {
        let none = |_: LayerId, _: Channel| None;
        let mut values = cadmium_painting::ChannelValues::new();
        for c in [Channel::BaseColor, Channel::Metallic, Channel::Roughness] {
            values.insert(c, [0.5; 4]);
        }
        let mut layer = Layer::fill(LayerId(1), "Fill", values);
        layer.props.opacity = 0.5;
        let own = cadmium_document::ChannelMix {
            opacity: 0.5,
            blend: Some(BlendMode::Multiply),
            visible: true,
        };
        layer.props.channels.insert(Channel::Metallic, own);
        let p = Compiler::new(ctx(), &none)
            .stack(&set_with(vec![layer.clone()]))
            .expect("compile");
        let ops: Vec<_> = p.ops.iter().map(|o| (o.code, o.a, o.b)).collect();
        // The opacity is set again for each run of channels that share one.
        assert_eq!(
            ops,
            [
                (OP_LAYER, 0, 0),
                (OP_FILL, 0, 0),
                (OP_LAYER, 0, 0),
                (OP_FILL, 1, blend_code(BlendMode::Multiply)),
                (OP_LAYER, 0, 0),
                (OP_FILL, 2, 0),
            ]
        );
        let opacities = [0, 2, 4].map(|k| p.ops[k].v[0]);
        assert_eq!(opacities, [0.5, 0.25, 0.5]);
        // A group has an opacity for each channel.
        let off = cadmium_document::ChannelMix {
            visible: false,
            ..own
        };
        let mut group = Layer::group(LayerId(2), "Group", vec![fill(3, 0.5)]);
        group.props.channels.insert(Channel::Metallic, off);
        group.props.channels.insert(Channel::Emissive, own);
        let p = Compiler::new(ctx(), &none)
            .stack(&set_with(vec![group]))
            .expect("compile");
        let pop = p.ops.last().expect("ops");
        assert_eq!((pop.code, pop.a), (OP_POP, 0));
        assert_eq!(pop.w, [1.0, 0.0, 1.0, 1.0]);
        assert_eq!(pop.x, [1.0, 1.0, 1.0, 0.5]);
    }

    #[test]
    fn layers_limited_to_parts_say_which() {
        let none = |_: LayerId, _: Channel| None;
        let map = PartMap {
            texels: Vec::new(),
            parts: vec![("a".into(), 1001), ("b".into(), 1001)],
        };
        let mut layer = fill(1, 0.5);
        layer.parts = Some(cadmium_document::LayerParts {
            only: true,
            objects: ["b".to_owned()].into(),
            ..Default::default()
        });
        let set = set_with(vec![layer.clone()]);
        let p = Compiler::new(ctx(), &none)
            .with_parts(Some(&map))
            .stack(&set)
            .expect("compile");
        let codes = |p: &Program| p.ops.iter().map(|o| o.code).collect::<Vec<_>>();
        assert_eq!(codes(&p), [OP_MASK_BEGIN, OP_MASK_PARTS, OP_LAYER, OP_FILL]);
        assert_eq!((p.ops[0].v[0], p.ops[2].a), (1.0, 1));
        // Part 2 (bit 2), and not the first nor what is off the surface.
        assert_eq!(p.perms[p.ops[1].c as usize], 0b100);
        // After a mask, whose blurs do not read it.
        layer.mask = Some(Mask::new(cadmium_document::MaskBase::White));
        let p = Compiler::new(ctx(), &none)
            .with_parts(Some(&map))
            .stack(&set_with(vec![layer]))
            .expect("compile");
        assert_eq!(
            codes(&p),
            [OP_MASK_BEGIN, OP_MASK_END, OP_MASK_PARTS, OP_LAYER, OP_FILL]
        );
        // Coverage counts from the layer asked for.
        let set = set_with(vec![fill(1, 0.2), fill(2, 0.4)]);
        let p = Compiler::new(ctx(), &none)
            .covering(&set, 1)
            .expect("compile");
        assert_eq!(codes(&p), [OP_LAYER, OP_FILL, OP_COVER, OP_LAYER, OP_FILL]);
    }

    #[test]
    fn group_mask_is_evaluated_before_its_pop_and_seeds_are_shared() {
        let none = |_: LayerId, _: Channel| None;
        let mut group = Layer::group(LayerId(1), "G", vec![fill(2, 0.5)]);
        let g = Generator::Noise(Default::default());
        group.mask = Some(Mask {
            effects: vec![
                MaskEffect::generator(LayerId(3), g),
                MaskEffect::generator(LayerId(4), g),
            ],
            ..Mask::new(MaskBase::Black)
        });
        let set = set_with(vec![group]);
        let p = Compiler::new(ctx(), &none).stack(&set).expect("compile");
        let codes: Vec<u32> = p.ops.iter().map(|o| o.code).collect();
        assert_eq!(
            codes,
            [
                OP_PUSH,
                OP_LAYER,
                OP_FILL,
                OP_MASK_BEGIN,
                OP_MASK_GENERATOR,
                OP_MASK_GENERATOR,
                OP_MASK_END,
                // (All channels: their opacities take more than the pop holds.)
                OP_FADE,
                OP_FADE,
                OP_POP
            ]
        );
        assert_eq!(p.perms.len(), 512, "one table per distinct seed");
        // Without OpenPBR's others there is nothing to say of them.
        let mut plain = set.clone();
        plain.channels.retain(|c| c.is_standard());
        let p = Compiler::new(ctx(), &none).stack(&plain).expect("compiles");
        assert!(p.channels == Channel::STANDARD && p.ops.iter().all(|op| op.code != OP_FADE));
    }

    #[test]
    fn too_deep_nesting_is_rejected() {
        let none = |_: LayerId, _: Channel| None;
        let mut layer = fill(0, 0.5);
        for i in 1..=(MAX_GROUP_DEPTH as u64 + 1) {
            layer = Layer::group(LayerId(i), "G", vec![layer]);
        }
        let set = set_with(vec![layer]);
        assert_eq!(
            Compiler::new(ctx(), &none).stack(&set),
            Err(CompileError::TooDeep)
        );
    }
}
