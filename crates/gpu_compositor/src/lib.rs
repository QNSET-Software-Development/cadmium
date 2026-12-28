//! GPU evaluation of Texture Set layer stacks and GPU painting (wgpu compute).
//!
//! The whole stack (groups, blend modes, masks, procedural generators) is evaluated per texel
//! by one dispatch of `shaders/compute/composite.wgsl`, which writes the viewport material maps
//! directly. Generators are computed inline from per-texel surface attributes, so editing them
//! costs one re-dispatch and no CPU work. The CPU compositor (`cadmium-compositor`) is the
//! reference these results are tested against.
//!
//! GPU state per Texture Set is a cache derived from the CPU evaluator and the document:
//! * surface attributes and baked mesh maps (re-uploaded when the evaluator's bake generation
//!   changes),
//! * paint rasters, one sparse tiled slice per (raster, channel) ([`tiles`]): painted on the GPU
//!   by the brush ([`brush`]) in GPU-raster mode, or uploaded from CPU rasters by dirty
//!   rectangle,
//! * the compiled program (rebuilt on every sync; it is small).
//!
//! Besides the viewport maps, the same programs produce float channel images for export, single
//! texel samples (eyedropper), 2D-view previews and layer/mask thumbnails, so everything the
//! user sees or saves comes from one evaluation.

pub mod bake;
pub mod brush;
pub(crate) mod laid;
pub mod pictures;
pub mod program;
pub(crate) mod tiles;
pub mod undo;

pub use bake::{GpuBakeError, GpuBaker};
pub use brush::Below;
pub use program::{CompileError, MeshMap, Program};

use bytemuck::{Pod, Zeroable};
use cadmium_baking::{BakedMaps, SurfaceAttributes};
pub use cadmium_compositor::tiles::{MAX_TILED, Tiled};
use cadmium_compositor::{SetEvaluator, filter};
use cadmium_document::{LayerContent, LayerId, MaskEffectKind, TextureSet};
use cadmium_material::Channel;
use cadmium_mesh::{Bvh, SurfaceMesh};
use cadmium_painting::DirtyRect;
use cadmium_procedural::GeneratorContext;
use glam::{Vec2, Vec3, Vec4};
use program::Compiler;
use program::{Field, FieldRead};
use std::collections::HashMap;
use std::sync::atomic::Ordering::SeqCst;

pub const SHADER_SOURCE: &str = include_str!("../../../shaders/compute/composite.wgsl");
/// What the variants for programs with procedural graphs have after it.
pub const GRAPH_SOURCE: &str = include_str!("../../../shaders/compute/graph.wgsl");

/// The viewport maps written by the compositor (base colour holds sRGB-encoded bytes).
pub const MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Format of the height cache.
const HEIGHT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

fn height_texture(device: &wgpu::Device, label: &str, size: (u32, u32)) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HEIGHT_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}
const WORKGROUP: u32 = 8;
/// Largest float-result buffer used for one export band.
const EXPORT_BAND_BYTES: u64 = 64 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Params {
    origin: [u32; 2],
    size: [u32; 2],
    op_count: u32,
    stride: u32,
    channel: u32,
    /// Height scale when height shades the normal channel, else 0.
    height_scale: f32,
    /// xyz: bounds min; w: model size.
    bounds: [f32; 4],
    /// 1: blend shaded normals onto the baked normal map (binding 12).
    baked_normal: u32,
    /// Paint tiles across the texture, and per raster slice (the page table's row length).
    tiles_x: u32,
    tiles_per_slice: u32,
    /// Texels across one UDIM tile (the texture width without UDIMs): mask blur and warp sizes
    /// are fractions of it.
    tile_side: u32,
    /// The box surface positions are 16-bit fractions of (xyz; w unused).
    pos_lo: [f32; 4],
    pos_hi: [f32; 4],
    /// Field passes: the field computed, and the scratch area its blur passes use.
    field: u32,
    scratch: u32,
    /// 1: UV island ids are bound (binding 18).
    islands_on: u32,
    /// 1: the islands' aprons and the seam edges are bound (bindings 19 and 20).
    aprons_on: u32,
    /// Field input and reduce passes: the lattice computed (first vec4, texels per cell; first
    /// cell and cells along each axis), and the one a reduce pass averages it from.
    lvl: [u32; 4],
    lvl_cells: [i32; 4],
    src: [u32; 4],
    src_cells: [i32; 4],
    /// The kind of guide layer drawn ([`GUIDE_QUICK_MASK`], [`GUIDE_BAKE_SKEW`]); 0: none.
    guides: u32,
    /// 1: the surface's tangents are bound (binding 21), for projected normal maps.
    tangents_on: u32,
    /// Export: 1: the running values with their coverage, not finished.
    raw: u32,
    _pad: u32,
    /// The layer each of the [`ExtraMap`]s is written to, or `u32::MAX`.
    extras: [u32; ExtraMap::COUNT],
}

/// Which of a pipeline's variants a program needs: how many levels its groups are nested, and
/// whether it has channels besides the standard ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
struct Shape {
    depth: u32,
    /// How many of [`Channel::ALL`] it works out ([`Channel::span`]).
    channels: usize,
    /// It has procedural graphs.
    graphs: bool,
    /// It works out the weights of tiled materials ([`Entry::Weights`]).
    weights: bool,
}

impl Shape {
    const PLAIN: Shape = Shape {
        depth: 1,
        channels: Channel::STANDARD,
        graphs: false,
        weights: false,
    };

    /// The one that is compiled for it: for as many levels of groups, or some more.
    fn rounded(self) -> Shape {
        let most = program::MAX_GROUP_DEPTH as u32;
        Shape {
            depth: self.depth.max(1).next_power_of_two().min(most),
            ..self
        }
    }
}

impl From<&Program> for Shape {
    fn from(p: &Program) -> Shape {
        Shape {
            depth: p.depth,
            channels: p.channels.max(Channel::STANDARD),
            graphs: p.graphs,
            weights: false,
        }
    }
}

pub use cadmium_material::ExtraMap;

/// The guide layers the viewport's maps can show (see [`GpuCompositor::set_guides`]): the
/// quick mask, or the bake's skew map, while it is painted.
pub const GUIDE_QUICK_MASK: u32 = 1;
pub const GUIDE_BAKE_SKEW: u32 = 2;

/// A compiled program on the GPU.
#[derive(Clone, Copy)]
struct Prog<'a> {
    ops: &'a wgpu::Buffer,
    perms: &'a wgpu::Buffer,
    op_count: u32,
    shape: Shape,
    /// The fields it reads.
    fields: &'a [Field],
    /// About how much work the graphs of a texel are ([`Program::graph_cost`]).
    work: u32,
}

/// Most work of graphs in one submission, in simple ops: a graphics card that is given more at a
/// time cannot draw the desktop meanwhile, and the system stops one that takes seconds.
const WORK_PER_PASS: u64 = 1 << 31;

/// `r` in two, along its longer side.
fn halves(r: DirtyRect) -> [DirtyRect; 2] {
    let (w, h) = (r.x1 - r.x0, r.y1 - r.y0);
    if w >= h {
        let mid = r.x0 + w / 2;
        [DirtyRect { x1: mid, ..r }, DirtyRect { x0: mid, ..r }]
    } else {
        let mid = r.y0 + h / 2;
        [DirtyRect { y1: mid, ..r }, DirtyRect { y0: mid, ..r }]
    }
}

/// How the fields of filters and blurred anchors were computed (see
/// [`GpuCompositor::take_field_stats`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FieldStats {
    /// Regions computed (each split into one or more chunks).
    pub runs: u32,
    /// Chunks computed.
    pub chunks: u32,
    /// Most a blurred field's lattice was coarsened to fit memory (0 or 1: not at all).
    pub coarsest: u32,
    /// Chunks skipped: their fields did not fit even coarsened.
    pub skipped: u32,
}

/// Bytes of surface data Texture Sets keep ready (see [`GpuCompositor::set_ready_budget`]): that
/// of six at 4096^2.
pub const READY_BUDGET_BYTES: u64 = 1536 << 20;

/// Bytes the fields of one chunk may take (see [`GpuCompositor::set_field_budget`]).
const FIELD_BUDGET_BYTES: u64 = 512 << 20;

/// Output chunks are split down to this side (pixels) before fields are coarsened.
const MIN_FIELD_CHUNK: u32 = 64;

/// Bytes between the parameter blocks of the passes submitted together (a multiple of every
/// device's uniform offset alignment).
const PARAMS_STRIDE: u64 = 256;

/// Most a blurred field's lattice is coarsened when even the smallest chunks do not fit.
const MAX_FIELD_COARSENING: u32 = 64;

/// Where one field lives while one chunk is computed: its lattice, its cells and its place in
/// the field buffer (vec4s).
#[derive(Debug, Clone, Copy, Default)]
struct FieldPlan {
    g: u32,
    origin: [i32; 2],
    size: [u32; 2],
    base: u32,
    /// Vec4s per cell: two records (see [`RECORDS`]) of the field's channels and one more.
    slots: u32,
    /// How far beyond an island's border (texels) the field takes in the island's apron.
    apron: f32,
    /// The finer lattices a blurred field's cells are averaged through, finest first (see
    /// `filter::field_levels`); they live in the scratch area while the field is computed.
    lower: [Level; MAX_LOWER],
    lower_count: usize,
}

/// One lattice of a field: texels per cell, first cell, cells along each axis and its first
/// vec4 in the field buffer.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Level {
    g: u32,
    origin: [i32; 2],
    size: [u32; 2],
    base: u32,
}

impl Level {
    /// As the shader's `lvl` / `lvl_cells` (or `src` / `src_cells`).
    fn params(&self) -> ([u32; 4], [i32; 4]) {
        (
            [self.base, self.g, 0, 0],
            [
                self.origin[0],
                self.origin[1],
                self.size[0] as i32,
                self.size[1] as i32,
            ],
        )
    }
}

impl FieldPlan {
    /// The field's own lattice.
    fn level(&self) -> Level {
        Level {
            g: self.g,
            origin: self.origin,
            size: self.size,
            base: self.base,
        }
    }
}

/// Finer lattices under a field's own, at most (`field_levels` gives no more than three; the
/// shader takes any number).
const MAX_LOWER: usize = 7;

/// Records per cell of a field: a cell holds its average for up to two UV islands (their own
/// texels in it, and those of their aprons; see `cadmium_compositor::seams`).
const RECORDS: u32 = 2;

/// Places `fields` for a final pass over `texels` of a `size` texture with `tile_side`-wide
/// tiles (blurred fields `coarsen` times coarser): each over the cells its readers need (the
/// final pass and the inputs of later fields). Returns the plans, the scratch area's base and
/// the vec4s needed in all.
fn plan_fields(
    fields: &[Field],
    texels: DirtyRect,
    size: (u32, u32),
    tile_side: u32,
    coarsen: u32,
) -> (Vec<FieldPlan>, u32, u64) {
    let n = fields.len();
    let mut need = vec![texels; n];
    let mut plans = vec![FieldPlan::default(); n];
    for i in (0..n).rev() {
        let f = &fields[i];
        let t = need[i];
        let r = f.radius * tile_side as f32;
        // Readers interpolate at their texel, or up to `m` texels from it.
        let (g, m) = match f.read {
            FieldRead::Interpolated => (filter::field_spacing(r) * coarsen, 0),
            FieldRead::Around(reach) => (coarsen, filter::tap_reach(reach, tile_side) as i64),
        };
        // The cell below a texel (as interpolation takes it), and the one after the last.
        let lo = |x: i64| ((x as f32 + 0.5) / g as f32 - 0.5).floor() as i64;
        let mut c = [
            lo(t.x0 as i64 - m),
            lo(t.y0 as i64 - m),
            lo(t.x1 as i64 - 1 + m) + 2,
            lo(t.y1 as i64 - 1 + m) + 2,
        ];
        if f.radius > 0.0 {
            let k = filter::field_taps(r, g).unwrap_or(0) as i64;
            c = [c[0] - k, c[1] - k, c[2] + k, c[3] + k];
        }
        let grid = (size.0.div_ceil(g) as i64, size.1.div_ceil(g) as i64);
        let c = [c[0].max(0), c[1].max(0), c[2].min(grid.0), c[3].min(grid.1)];
        let (w, h) = ((c[2] - c[0]).max(0) as u32, (c[3] - c[1]).max(0) as u32);
        let gutter = cadmium_compositor::DEFAULT_GUTTER_TEXELS;
        // Captures are read on a texel's own island only; a divergence is spread within it.
        let apron = match (f.input, f.read) {
            (program::FieldInput::Capture(_) | program::FieldInput::Divergence(_), _) => 0.0,
            (_, FieldRead::Interpolated) => filter::blur_apron(r, g, gutter),
            (_, FieldRead::Around(reach)) => {
                filter::tap_apron(filter::tap_reach(reach, tile_side), gutter)
            }
        };
        plans[i] = FieldPlan {
            g,
            origin: [c[0] as i32, c[1] as i32],
            size: [w, h],
            base: 0,
            slots: (f.channels.count_ones() + 1) * RECORDS,
            apron,
            lower: [Level::default(); MAX_LOWER],
            lower_count: 0,
        };
        // A blurred field's cells average every texel in them: level by level, from a lattice
        // of narrow cells. (Coarsened for lack of memory, every level is that much coarser, and
        // the narrowest cells are sampled.)
        if matches!(f.read, FieldRead::Interpolated) && f.radius > 0.0 && w > 0 && h > 0 {
            let levels = filter::field_levels(g / coarsen);
            for &level in levels[..levels.len() - 1].iter().take(MAX_LOWER) {
                let fine = level * coarsen;
                let k = g / fine;
                let origin = [c[0] as u32 * k, c[1] as u32 * k];
                let grid = [size.0.div_ceil(fine), size.1.div_ceil(fine)];
                let p = &mut plans[i];
                p.lower[p.lower_count] = Level {
                    g: fine,
                    origin: [origin[0] as i32, origin[1] as i32],
                    size: [
                        (w * k).min(grid[0].saturating_sub(origin[0])),
                        (h * k).min(grid[1].saturating_sub(origin[1])),
                    ],
                    base: 0,
                };
                p.lower_count += 1;
            }
        }
        if w > 0 && h > 0 {
            // The field's input runs the program up to it over these texels: the fields it
            // reads must cover them.
            let input = DirtyRect {
                x0: c[0] as u32 * g,
                y0: c[1] as u32 * g,
                x1: (c[2] as u32 * g).min(size.0),
                y1: (c[3] as u32 * g).min(size.1),
            };
            for j in 0..i {
                // (A divergence is taken from the normals in another field of its own op.)
                let source =
                    matches!(f.input, program::FieldInput::Divergence(s) if s as usize == j);
                if fields[j].op < f.op || source {
                    need[j] = need[j].union(input);
                }
            }
        }
    }
    // The scratch area holds a field's finer lattices while its input is computed, then the
    // rows of its blur.
    let (mut total, mut scratch) = (0u64, 0u64);
    for (p, f) in plans.iter_mut().zip(fields) {
        p.base = total as u32;
        let vec4s = p.size[0] as u64 * p.size[1] as u64 * p.slots as u64;
        total += vec4s;
        if f.radius > 0.0 {
            scratch = scratch.max(vec4s);
        }
        let mut lower = 0u64;
        for level in &mut p.lower[..p.lower_count] {
            level.base = lower as u32;
            lower += level.size[0] as u64 * level.size[1] as u64 * p.slots as u64;
        }
        scratch = scratch.max(lower);
    }
    for level in plans.iter_mut().flat_map(|p| &mut p.lower[..p.lower_count]) {
        level.base += total as u32;
    }
    (plans, total as u32, total + scratch)
}

/// Copies `values` (row-major over `r`) into `band` (row-major over `rect`, `w` wide).
fn place(band: &mut [Vec4], w: u32, rect: DirtyRect, r: DirtyRect, values: &[Vec4]) {
    let rw = (r.x1 - r.x0) as usize;
    for y in r.y0..r.y1 {
        let to = ((y - rect.y0) * w + r.x0 - rect.x0) as usize;
        let from = (y - r.y0) as usize * rw;
        band[to..to + rw].copy_from_slice(&values[from..from + rw]);
    }
}

/// The three viewport maps a composite writes (`Rgba8Unorm` textures with `STORAGE_BINDING`).
#[derive(Debug, Clone, Copy)]
pub struct Targets<'a> {
    pub base: &'a wgpu::Texture,
    pub orm: &'a wgpu::Texture,
    pub normal: &'a wgpu::Texture,
    /// The [`ExtraMap`]s the Texture Set needs, as [`ExtraMap::layers`] lays them out.
    pub extras: Option<&'a wgpu::Texture>,
    /// The weights of its tiled materials ([`GpuCompositor::tiled`]), four in a layer.
    pub weights: Option<&'a wgpu::Texture>,
}

/// What works out the weights of a Texture Set's tiled materials.
#[derive(Debug)]
struct Weighing {
    tiled: Vec<Tiled>,
    ops: GrowBuffer,
    perms: GrowBuffer,
    op_count: u32,
    shape: Shape,
    fields: Vec<Field>,
    work: u32,
}

impl Weighing {
    fn prog(&self) -> Prog<'_> {
        Prog {
            ops: &self.ops.buffer,
            perms: &self.perms.buffer,
            op_count: self.op_count,
            shape: self.shape,
            fields: &self.fields,
            work: self.work,
        }
    }

    fn pipeline(&self) -> PipelineKey {
        let shape = Shape {
            weights: true,
            ..self.shape
        };
        (Entry::Weights, shape.rounded())
    }

    /// The channels each material gives, a bit each.
    fn channels(&self) -> [u32; ExtraMap::COUNT] {
        let mut out = [0; ExtraMap::COUNT];
        for (out, t) in out.iter_mut().zip(&self.tiled) {
            *out = t.channels.iter().fold(0, |b, c| b | 1 << c.index());
        }
        out
    }
}

/// GPU memory one Texture Set holds (see [`GpuCompositor::memory`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryReport {
    /// Painted tiles in use, and tiles kept by stroke checkpoints (for undo).
    pub paint_tiles: u32,
    pub checkpoint_tiles: u32,
    /// Bytes per tile.
    pub tile_bytes: u64,
    /// The tile pool (allocated, including free tiles) and its page table.
    pub pool_bytes: u64,
    /// Brush buffers (samples, stroke tables and working data).
    pub brush_bytes: u64,
    /// Per-texel surface data, height cache and the 2D-view preview.
    pub surface_bytes: u64,
}

/// What the 2D view previews.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Preview {
    MeshMap(MeshMap),
    LayerMask(LayerId),
    Effect(LayerId),
}

/// A layer-panel thumbnail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Thumbnail {
    /// The layer's own content (base colour, or its first channel) over a checkerboard.
    Content(LayerId),
    /// The layer's mask.
    Mask(LayerId),
}

impl Thumbnail {
    pub fn layer(self) -> LayerId {
        match self {
            Thumbnail::Content(id) | Thumbnail::Mask(id) => id,
        }
    }
}

/// Compute entry points that run the layer program (and so need a sized group stack).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Entry {
    Composite,
    /// The normal map shaded by height (after a composite).
    Normal,
    Export,
    Sample,
    /// A field's input (runs the program up to the field for every texel of its cells).
    FieldInput,
    /// A wider lattice of a field, averaged from the one before it.
    FieldReduce,
    /// A field's blur, along rows and along columns.
    FieldRows,
    FieldColumns,
    /// Mask, effect and mesh-map previews (the mask register as grey).
    Preview,
    /// Small pictures of what layers hold.
    Thumbnail,
    /// How much of each texel is each tiled material's (only in shapes with `weights`).
    Weights,
}

impl Entry {
    fn name(self) -> &'static str {
        match self {
            Entry::Composite => "cs_composite",
            Entry::Normal => "cs_normal",
            Entry::Export => "cs_export",
            Entry::Sample => "cs_sample",
            Entry::FieldInput => "cs_field_input",
            Entry::FieldReduce => "cs_field_reduce",
            Entry::FieldRows => "cs_field_rows",
            Entry::FieldColumns => "cs_field_columns",
            Entry::Preview => "cs_preview",
            Entry::Thumbnail => "cs_thumbnail",
            Entry::Weights => "cs_weights",
        }
    }
}

#[derive(Debug)]
pub(crate) struct GpuSet {
    size: (u32, u32),
    /// The evaluator's texel-map generation this state was built for.
    map_generation: u64,
    /// Each UDIM tile's texel rectangle (one empty entry without UDIMs), for per-tile blur and
    /// warp sizes.
    cells: GrowBuffer,
    /// Bake generation of the uploaded attributes.
    attributes: Option<u64>,
    attr_a: wgpu::Texture,
    attr_b: wgpu::Texture,
    /// The baked ID colour (`Rgba8Unorm`, sRGB-encoded values).
    attr_c: wgpu::Texture,
    bounds: [f32; 4],
    ctx: GeneratorContext,
    pub(crate) rasters: tiles::TileStore,
    /// Finished height of every texel (written by every composite), for shading normals; only
    /// while height shades normals.
    heights: Option<wgpu::Texture>,
    /// Something in the stack has a height.
    has_height: bool,
    /// The baked tangent-space normal map, octahedral 16:16 (`cadmium_baking::oct_encode16`).
    baked_normal: wgpu::Texture,
    /// Whether `baked_normal` holds a map with detail (normals are blended onto it).
    has_baked_normal: bool,
    /// Height scale when height shades the normal channel (the program writes height), else 0.
    shade: f32,
    ops: GrowBuffer,
    perms: GrowBuffer,
    op_count: u32,
    /// The variant of the pipelines the compiled program needs.
    shape: Shape,
    /// The layers of its extra maps.
    extras: [u32; ExtraMap::COUNT],
    /// How far (texels) results read around a texel (blur and warp masks, blur filters).
    reach: u32,
    /// The fields the program reads.
    fields: Vec<Field>,
    /// About how much work its graphs are for one texel.
    work: u32,
    /// The kind of guide layer the viewport's maps show (see
    /// [`GpuCompositor::set_guides`]); 0: none.
    guides: u32,
    /// UV island of every texel (`R16Uint`), while a filter or a mask blur needs it.
    islands: Option<wgpu::Texture>,
    /// With the islands, when the Texture Set has seams: the islands' aprons (`R32Uint`, see
    /// `cadmium_compositor::seams`), the seam edges, and the seams themselves (for where a
    /// change shows across them).
    aprons: Option<wgpu::Texture>,
    seam_edges: GrowBuffer,
    seams: Option<std::sync::Arc<cadmium_compositor::seams::Seams>>,
    /// The surface's tangent at every texel (`R16Uint`, `cadmium_baking::encode_tangent`), while
    /// a projected normal map needs it.
    tangents: Option<wgpu::Texture>,
    /// The part of the model every texel is on, while a layer is limited to some.
    parts: Option<(std::sync::Arc<cadmium_compositor::PartMap>, wgpu::Texture)>,
    /// What the set's pictures are placed by and made from, and which it reads.
    texture_ctx: cadmium_painting::TextureContext,
    images: std::sync::Arc<cadmium_painting::ImageLibrary>,
    pictures: std::collections::HashSet<cadmium_painting::MipKey>,
    /// Texels across one UDIM tile (the texture width without UDIMs).
    tile_side: u32,
    /// The box `attr_a`'s positions are fractions of (baked bounds, else the surface's).
    pos_bounds: ([f32; 4], [f32; 4]),
    preview_ops: GrowBuffer,
    /// With tiled materials: what works out how much is theirs.
    weighing: Option<Weighing>,
    /// The program of the stack below a layer whose strokes read it.
    below_ops: GrowBuffer,
    below_perms: GrowBuffer,
    preview_perms: GrowBuffer,
    preview: Option<(wgpu::Texture, u64)>,
    thumbnails: HashMap<Thumbnail, (wgpu::Texture, u64)>,
    pub(crate) brush: Option<brush::BrushState>,
    /// Stroke checkpoints of the rasters.
    pub(crate) history: undo::History,
    /// Texels changed by replays during [`GpuCompositor::sync`], not yet recomposited.
    replayed: DirtyRect,
    /// Built afresh (new resolution or UDIM layout) by a sync, not yet reported.
    rebuilt: bool,
    /// When it was last synced (see [`GpuCompositor::set_ready_budget`]).
    used: u64,
    /// Its surface data was given back; the next sync brings it again.
    resting: bool,
}

impl GpuSet {
    /// Bytes of what can be brought again without painting anything: the surface data and the
    /// brush's buffers.
    fn ready_bytes(&self) -> u64 {
        let of = |t: &wgpu::Texture, bytes: u64| t.width() as u64 * t.height() as u64 * bytes;
        let some = |t: &Option<wgpu::Texture>, bytes| t.as_ref().map_or(0, |t| of(t, bytes));
        of(&self.attr_a, 8)
            + of(&self.attr_b, 8)
            + of(&self.attr_c, 4)
            + of(&self.baked_normal, 4)
            + some(&self.heights, 4)
            + some(&self.tangents, 2)
            + some(&self.islands, 2)
            + some(&self.aprons, 4)
            + self.parts.as_ref().map_or(0, |(_, t)| of(t, 2))
            + self.preview.as_ref().map_or(0, |(t, _)| of(t, 4))
            + self.brush.as_ref().map_or(0, |b| b.bytes())
    }

    /// Gives that back. The paint, its checkpoints and the thumbnails stay.
    fn rest(&mut self, device: &wgpu::Device) {
        if self.resting || self.brush.as_ref().is_some_and(|b| b.painting()) {
            return;
        }
        for t in [
            &mut self.attr_a,
            &mut self.attr_b,
            &mut self.attr_c,
            &mut self.baked_normal,
        ] {
            resize(device, t, (1, 1));
        }
        self.attributes = None;
        self.heights = None;
        self.tangents = None;
        self.islands = None;
        self.aprons = None;
        self.seams = None;
        self.parts = None;
        self.preview = None;
        if let Some(brush) = &mut self.brush {
            brush.rest(device);
        }
        self.resting = true;
    }
}

#[derive(Debug)]
pub(crate) struct GrowBuffer {
    pub(crate) buffer: wgpu::Buffer,
    label: &'static str,
    usage: wgpu::BufferUsages,
}

impl GrowBuffer {
    fn new(device: &wgpu::Device, label: &'static str) -> Self {
        Self::with_usage(device, label, wgpu::BufferUsages::empty())
    }

    fn with_usage(device: &wgpu::Device, label: &'static str, extra: wgpu::BufferUsages) -> Self {
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra;
        GrowBuffer {
            buffer: Self::alloc(device, label, 256, usage),
            label,
            usage,
        }
    }

    fn alloc(
        device: &wgpu::Device,
        label: &'static str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    /// Ensures the buffer holds at least `size` bytes.
    fn reserve(&mut self, device: &wgpu::Device, size: u64) {
        let needed = size.max(16);
        if needed > self.buffer.size() {
            self.buffer = Self::alloc(device, self.label, needed.next_power_of_two(), self.usage);
        }
    }

    fn write(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) {
        self.reserve(device, bytes.len() as u64);
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
    }
}

/// One compute dispatch over a rectangle.
struct Dispatch<'a> {
    pipeline: &'a wgpu::ComputePipeline,
    /// Output (or texel) origin and size.
    origin: [u32; 2],
    size: [u32; 2],
    stride: u32,
    channel: u32,
    op_count: u32,
    ops: &'a wgpu::Buffer,
    perms: &'a wgpu::Buffer,
    /// Map outputs (1x1 stand-ins where `None`).
    outputs: [Option<&'a wgpu::TextureView>; 3],
    extras: Option<&'a wgpu::TextureView>,
    /// cs_weights: the channels each tiled material gives.
    tiled: Option<[u32; ExtraMap::COUNT]>,
    /// Height cache: written by cs_composite, read by the normal-shading passes.
    heights: Heights<'a>,
    /// Height scale when height shades normals (cs_normal, cs_export, cs_sample), else 0.
    height_scale: f32,
    /// Blend shaded normals onto the baked normal map.
    baked_normal: bool,
    /// Field passes: the field and the scratch area of its blur.
    field: u32,
    scratch: u32,
    /// Field input and reduce passes: the lattice computed, and the one it is averaged from.
    level: Level,
    source: Level,
    /// The kind of guide layer drawn (the viewport's maps while one is painted); 0: none.
    guides: u32,
    /// cs_export: the running values with their coverage.
    raw: bool,
}

impl<'a> Dispatch<'a> {
    /// `prog` over `r`: no outputs, no height cache, one texel per output pixel.
    fn over(pipeline: &'a wgpu::ComputePipeline, prog: Prog<'a>, r: DirtyRect) -> Dispatch<'a> {
        Dispatch {
            pipeline,
            origin: [r.x0, r.y0],
            size: [r.x1 - r.x0, r.y1 - r.y0],
            stride: 1,
            channel: 0,
            op_count: prog.op_count,
            ops: prog.ops,
            perms: prog.perms,
            outputs: [None; 3],
            extras: None,
            tiled: None,
            heights: Heights::None,
            height_scale: 0.0,
            baked_normal: false,
            field: 0,
            scratch: 0,
            level: Level::default(),
            source: Level::default(),
            guides: 0,
            raw: false,
        }
    }
}

impl GpuSet {
    /// The Texture Set's stack program.
    fn prog(&self) -> Prog<'_> {
        Prog {
            ops: &self.ops.buffer,
            perms: &self.perms.buffer,
            op_count: self.op_count,
            shape: self.shape,
            fields: &self.fields,
            work: self.work,
        }
    }

    /// `program`, uploaded to the preview buffers.
    /// What programs find the set's pictures with, `offset` saying where the pool has them.
    fn pictures<'a>(
        &'a self,
        offset: &'a dyn Fn(&cadmium_painting::MipKey) -> Option<u32>,
    ) -> pictures::Pictures<'a> {
        pictures::Pictures {
            ctx: self.texture_ctx,
            images: &self.images,
            offset,
        }
    }

    fn part_map(&self) -> Option<&cadmium_compositor::PartMap> {
        self.parts.as_ref().map(|(map, _)| map.as_ref())
    }

    fn preview_prog<'a>(&'a self, program: &'a Program) -> Prog<'a> {
        Prog {
            ops: &self.preview_ops.buffer,
            perms: &self.preview_perms.buffer,
            op_count: program.ops.len() as u32,
            shape: program.into(),
            fields: &program.fields,
            work: program.graph_cost,
        }
    }
}

/// How a dispatch uses a Texture Set's height cache.
#[derive(Clone, Copy)]
enum Heights<'a> {
    None,
    Write(&'a wgpu::Texture),
    Read(&'a wgpu::Texture),
}

/// Evaluates layer stacks and paints on the GPU.
#[derive(Debug)]
pub struct GpuCompositor {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    /// Program-running entry points specialized by group-stack depth (1, 2, 4, 8, 16).
    /// WGSL zero-initializes function variables, so a stack sized for the worst case would cost
    /// every texel a 2 KiB clear; programs use the smallest variant that fits.
    pipelines: PipelineCache,
    /// The numbers of channels (see [`Channel::span`]) whose pipelines have been asked for ahead.
    warmed: std::collections::HashSet<usize>,
    pipeline_layout: wgpu::PipelineLayout,
    preparing: std::sync::Arc<Preparing>,
    /// Parameter blocks of the passes of one submission, [`PARAMS_STRIDE`] apart.
    params: std::cell::RefCell<wgpu::Buffer>,
    /// Float results of exports and samples.
    floats: std::cell::RefCell<GrowBuffer>,
    /// Fields of filters and blurred anchors (see [`GpuCompositor::run_fields`]), and the table
    /// describing them.
    fields: std::cell::RefCell<GrowBuffer>,
    ftable: wgpu::Buffer,
    /// Bytes the fields may take (see [`GpuCompositor::set_field_budget`]).
    field_budget: u64,
    /// Bytes the Texture Sets' surface data may take (see [`GpuCompositor::set_ready_budget`]).
    ready_budget: u64,
    /// Counts the syncs.
    syncs: u64,
    /// How fields were computed since the last [`GpuCompositor::take_field_stats`].
    field_stats: std::cell::Cell<FieldStats>,
    /// 1x1 stand-in for the island ids.
    dummy_islands: wgpu::Texture,
    /// 1x1 stand-ins for the outputs a pass does not write.
    dummy: wgpu::Texture,
    /// 1x1 stand-ins for the height cache: [as output, as input].
    dummy_heights: [wgpu::Texture; 2],
    /// Heights are kept where they do not shade normals, too.
    keep_heights: bool,
    pub(crate) sets: HashMap<usize, GpuSet>,
    /// Texture Set slots the GPU had no memory for, at the size that failed: not retried until
    /// their size changes.
    out_of_memory: HashMap<usize, (u32, u32)>,
    /// Layers shown alone, by Texture Set slot (see [`GpuCompositor::set_solo`]).
    solo: HashMap<usize, Vec<LayerId>>,
    next_generation: u64,
    /// Pool bytes stroke checkpoints may hold per Texture Set.
    checkpoint_budget: u64,
    pub(crate) brush: std::sync::Arc<std::sync::OnceLock<brush::BrushPipelines>>,
    pub(crate) lay: std::sync::Arc<std::sync::OnceLock<laid::LayPipeline>>,
    pub(crate) alphas: brush::AlphaArray,
    /// The mesh BVH (screen-space tool lookups).
    pub(crate) bvh: brush::GpuBvh,
    /// Projection and stencil images.
    pub(crate) pool: brush::ImagePool,
    /// The pictures of fills and masks.
    pictures: pictures::PicturePool,
    /// The mesh-map baker, created on first use.
    baker: std::sync::OnceLock<std::sync::Arc<GpuBaker>>,
}

/// Whether a Texture Set of `size` texels exceeds `CADMIUM_GPU_TEXEL_LIMIT`, a diagnostic
/// that makes larger sets behave as if the GPU had no memory left for them (for checking the
/// out-of-memory handling without filling a real card).
fn exceeds_simulated_memory(size: (u32, u32)) -> bool {
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    LIMIT
        .get_or_init(|| {
            std::env::var("CADMIUM_GPU_TEXEL_LIMIT")
                .ok()
                .and_then(|v| v.trim().parse().ok())
        })
        .is_some_and(|limit| u64::from(size.0) * u64::from(size.1) > limit)
}

impl GpuCompositor {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture = |binding, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension,
                multisampled: false,
            },
            count: None,
        };
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: MAP_FORMAT,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let read_only = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<Params>() as u64
                        ),
                    },
                    count: None,
                },
                buffer(1, read_only),
                buffer(2, read_only),
                buffer(3, read_only),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                texture(5, wgpu::TextureViewDimension::D2),
                storage(6),
                storage(7),
                storage(8),
                buffer(9, wgpu::BufferBindingType::Storage { read_only: false }),
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: HEIGHT_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                texture(11, wgpu::TextureViewDimension::D2),
                wgpu::BindGroupLayoutEntry {
                    binding: 12,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                texture(13, wgpu::TextureViewDimension::D2),
                buffer(14, read_only),
                buffer(15, read_only),
                buffer(16, wgpu::BufferBindingType::Storage { read_only: false }),
                buffer(17, wgpu::BufferBindingType::Uniform),
                wgpu::BindGroupLayoutEntry {
                    binding: 18,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 19,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                buffer(20, read_only),
                wgpu::BindGroupLayoutEntry {
                    binding: 21,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                buffer(22, read_only),
                wgpu::BindGroupLayoutEntry {
                    binding: 24,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: MAP_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 23,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("composite"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let params = params_buffer(device, PARAMS_STRIDE * 16);
        let dummy = map_texture(device, "composite dummy output", 1, 1);
        let dummy_heights = [
            height_texture(device, "dummy height output", (1, 1)),
            height_texture(device, "dummy heights", (1, 1)),
        ];
        // The pipelines are compiled outside any interaction: in the background, those every project
        // needs first. (Drivers keep them; the first start after an update takes some seconds.)
        let pipelines = PipelineCache::default();
        let brush = std::sync::Arc::<std::sync::OnceLock<brush::BrushPipelines>>::default();
        let lay = std::sync::Arc::<std::sync::OnceLock<laid::LayPipeline>>::default();
        let deep = [2, 4, 8, program::MAX_GROUP_DEPTH as u32];
        let tasks: Vec<Task> = [
            Task::Program((Entry::Composite, Shape::PLAIN)),
            Task::Brush,
            Task::Lay,
            Task::Program((Entry::Thumbnail, Shape::PLAIN)),
        ]
        .into_iter()
        .chain(deep.iter().map(|&depth| {
            Task::Program((
                Entry::Composite,
                Shape {
                    depth,
                    ..Shape::PLAIN
                },
            ))
        }))
        .chain(
            [
                Entry::Normal,
                Entry::Sample,
                Entry::Export,
                Entry::Preview,
                Entry::FieldInput,
                Entry::FieldReduce,
                Entry::FieldRows,
                Entry::FieldColumns,
            ]
            .map(|e| Task::Program((e, Shape::PLAIN))),
        )
        .chain(
            [
                Entry::Composite,
                Entry::Normal,
                Entry::Preview,
                Entry::Thumbnail,
            ]
            .map(|e| {
                Task::Program((
                    e,
                    Shape {
                        graphs: true,
                        ..Shape::PLAIN
                    },
                ))
            }),
        )
        .collect();
        let preparing = std::sync::Arc::new(Preparing {
            total: tasks.len(),
            ..Default::default()
        });
        let tasks = std::sync::Arc::new(tasks);
        let threads = std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, 4));
        for _ in 0..threads {
            let (device, layout, cache) =
                (device.clone(), pipeline_layout.clone(), pipelines.clone());
            let (tasks, preparing) = (tasks.clone(), preparing.clone());
            let (brush, lay) = (brush.clone(), lay.clone());
            std::thread::spawn(move || {
                while let Some(task) = tasks.get(preparing.begun.fetch_add(1, SeqCst)) {
                    // (Counted when it is dropped, also if compiling panics: nobody waits forever.)
                    let _done = Done(&preparing);
                    match *task {
                        Task::Program(key) => {
                            cache.get_or_make(&device, &layout, key);
                        }
                        Task::Brush => {
                            brush.get_or_init(|| brush::BrushPipelines::new(&device));
                        }
                        Task::Lay => {
                            lay.get_or_init(|| laid::LayPipeline::new(&device));
                        }
                    }
                }
            });
        }
        GpuCompositor {
            device: device.clone(),
            queue: queue.clone(),
            layout,
            pipelines,
            warmed: Default::default(),
            pipeline_layout,
            preparing,
            params: std::cell::RefCell::new(params),
            floats: std::cell::RefCell::new(GrowBuffer::with_usage(
                device,
                "float results",
                wgpu::BufferUsages::COPY_SRC,
            )),
            fields: std::cell::RefCell::new(GrowBuffer::new(device, "filter fields")),
            ftable: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("field table"),
                size: (4 * program::MAX_FIELDS * 16) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            field_budget: FIELD_BUDGET_BYTES,
            ready_budget: READY_BUDGET_BYTES,
            syncs: 0,
            field_stats: Default::default(),
            dummy_islands: sized_texture(
                device,
                "no islands",
                wgpu::TextureFormat::R16Uint,
                (1, 1),
            ),
            dummy,
            dummy_heights,
            keep_heights: false,
            sets: HashMap::new(),
            out_of_memory: HashMap::new(),
            solo: HashMap::new(),
            next_generation: 1,
            checkpoint_budget: undo::CHECKPOINT_BUDGET_BYTES,
            brush,
            lay,
            alphas: brush::AlphaArray::new(device),
            bvh: brush::GpuBvh::new(device),
            pool: brush::ImagePool::new(device, queue),
            pictures: pictures::PicturePool::new(device, queue),
            baker: std::sync::OnceLock::new(),
        }
    }

    /// The pipeline for `entry` that programs of `shape` run in.
    fn pipeline(&self, entry: Entry, shape: Shape) -> wgpu::ComputePipeline {
        let shape = shape.rounded();
        // (Not compiled in the background yet: compiled now, or waited for.)
        self.pipelines
            .get_or_make(&self.device, &self.pipeline_layout, (entry, shape))
    }

    /// How many of the pipelines that are compiled in the background are done, and how many there
    /// are: until all are, the first use of one may take seconds.
    pub fn prepared(&self) -> (usize, usize) {
        let p = &self.preparing;
        (p.done.load(SeqCst), p.total)
    }

    /// The device it works on.
    pub fn device(&self) -> (&wgpu::Device, &wgpu::Queue) {
        (&self.device, &self.queue)
    }

    /// Drops all GPU state (a new mesh or project).
    pub fn clear(&mut self) {
        self.sets.clear();
        self.out_of_memory.clear();
        self.solo.clear();
        self.bvh = brush::GpuBvh::new(&self.device);
    }

    /// The mesh-map baker on this device (shareable with a worker thread).
    pub fn baker(&self) -> std::sync::Arc<GpuBaker> {
        self.baker
            .get_or_init(|| std::sync::Arc::new(GpuBaker::new(&self.device, &self.queue)))
            .clone()
    }

    /// Drops state of Texture Set slots at or above `count`.
    pub fn truncate(&mut self, count: usize) {
        self.sets.retain(|&i, _| i < count);
        self.out_of_memory.retain(|&i, _| i < count);
    }

    /// Whether Texture Set slot `index` could not get its GPU memory (at its current size; see
    /// [`CompileError::OutOfMemory`]).
    pub fn out_of_memory(&self, index: usize) -> bool {
        self.out_of_memory.contains_key(&index)
    }

    /// Brings the GPU caches of Texture Set slot `index` in line with `ev` (attributes, bakes,
    /// changed or replayed rasters) and compiles `set`'s program.
    ///
    /// When the GPU has no memory left for the set's textures and buffers, the set's GPU state
    /// is dropped and [`CompileError::OutOfMemory`] returned; the set is not tried again at the
    /// same size (the app stays usable, and lowering the resolution retries).
    pub fn sync(
        &mut self,
        index: usize,
        set: &TextureSet,
        ev: &mut SetEvaluator,
        surface: &SurfaceMesh,
        bvh: &Bvh,
    ) -> Result<(), CompileError> {
        let size = (ev.map().width(), ev.map().height());
        let oom = CompileError::OutOfMemory {
            width: size.0,
            height: size.1,
        };
        if self.out_of_memory.get(&index) == Some(&size) {
            return Err(oom);
        }
        let device = self.device.clone();
        let (result, out_of_memory) = if exceeds_simulated_memory(size) {
            (Ok(()), true)
        } else {
            cadmium_gpu::out_of_memory_during(&device, || {
                self.sync_set(index, set, ev, surface, bvh)
            })
        };
        if out_of_memory {
            self.sets.remove(&index);
            self.out_of_memory.insert(index, size);
            return Err(oom);
        }
        self.out_of_memory.remove(&index);
        self.syncs += 1;
        if let Some(gpu) = self.sets.get_mut(&index) {
            gpu.used = self.syncs;
        }
        self.rest_others(index);
        result
    }

    /// Lets Texture Sets that were not worked on lately give back their surface data (see
    /// [`GpuCompositor::set_ready_budget`]); not slot `index`.
    fn rest_others(&mut self, index: usize) {
        let mut ready: u64 = self.sets.values().map(GpuSet::ready_bytes).sum();
        let mut others: Vec<(u64, usize)> = self
            .sets
            .iter()
            .filter(|(i, gpu)| **i != index && !gpu.resting)
            .map(|(i, gpu)| (gpu.used, *i))
            .collect();
        others.sort_unstable();
        for (_, i) in others {
            if ready <= self.ready_budget {
                return;
            }
            if let Some(gpu) = self.sets.get_mut(&i) {
                ready -= gpu.ready_bytes();
                gpu.rest(&self.device);
                ready += gpu.ready_bytes();
            }
        }
    }

    /// Sets how much GPU memory the surface data (positions, normals, mesh maps, brush samples) of
    /// all Texture Sets may take together. Beyond it, the sets synced longest ago give theirs
    /// back; the next [`GpuCompositor::sync`] of such a set brings it again.
    ///
    /// The environment variable `CADMIUM_SIMULATE_READY_MB` takes the place of any other value (for
    /// checking this without filling a real card).
    pub fn set_ready_budget(&mut self, bytes: u64) {
        let simulated = std::env::var("CADMIUM_SIMULATE_READY_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok());
        self.ready_budget = simulated.map_or(bytes, |mb| mb << 20);
    }

    /// Lets every Texture Set give back its surface data now: something large is to be made.
    pub fn rest_all(&mut self) {
        for gpu in self.sets.values_mut() {
            gpu.rest(&self.device);
        }
    }

    /// Whether Texture Set slot `index` gave its surface data back: it has to be synced before it
    /// is composited or read.
    pub fn is_resting(&self, index: usize) -> bool {
        self.sets.get(&index).is_some_and(|gpu| gpu.resting)
    }

    /// Drops the state of Texture Set slot `index`.
    pub fn forget(&mut self, index: usize) {
        self.sets.remove(&index);
        self.out_of_memory.remove(&index);
        self.solo.remove(&index);
    }

    fn sync_set(
        &mut self,
        index: usize,
        set: &TextureSet,
        ev: &mut SetEvaluator,
        surface: &SurfaceMesh,
        bvh: &Bvh,
    ) -> Result<(), CompileError> {
        let size = (ev.map().width(), ev.map().height());
        if self
            .sets
            .get(&index)
            .is_none_or(|s| s.size != size || s.map_generation != ev.map_generation())
        {
            let mut gpu = self.new_set(size, ev.attributes());
            gpu.map_generation = ev.map_generation();
            self.sets.insert(index, gpu);
            // Fresh arrays: every raster must be uploaded (CPU rasters) or replayed (GPU).
            if ev.gpu_rasters() {
                ev.request_replay_all();
            } else {
                let full = full(size);
                for id in ev.raster_ids() {
                    ev.mark_raster_dirty(id, full);
                }
            }
        }
        let (device, queue) = (&self.device, &self.queue);
        let gpu = self.sets.get_mut(&index).expect("inserted above");
        // Painting on the GPU: build the brush's sample buffers now (opening a project) rather
        // than on the first stroke.
        if ev.gpu_rasters() && gpu.brush.is_none() {
            gpu.brush = Some(brush::BrushState::new(device, queue, ev.map()));
        }
        if gpu.attributes != Some(ev.bake_generation()) {
            upload_attributes(
                device,
                queue,
                gpu,
                ev.attributes(),
                ev.baked().map(|b| b.as_ref()),
            );
            gpu.has_baked_normal = match ev.baked_normal() {
                Some(b) => {
                    let (w, h) = gpu.size;
                    resize(device, &mut gpu.baked_normal, gpu.size);
                    write_texture(
                        queue,
                        &gpu.baked_normal,
                        0,
                        (0, 0, w, h),
                        bytemuck::cast_slice(&b.normal),
                        4,
                    );
                    true
                }
                None => {
                    resize(device, &mut gpu.baked_normal, (1, 1));
                    false
                }
            };
            gpu.attributes = Some(ev.bake_generation());
            gpu.resting = false;
        }

        // Paint rasters: free slices of removed rasters, upload changed CPU regions.
        let live: std::collections::HashSet<LayerId> = ev.raster_ids().into_iter().collect();
        let stale: Vec<(LayerId, Channel)> = gpu
            .rasters
            .slices
            .keys()
            .filter(|(id, _)| !live.contains(id))
            .copied()
            .collect();
        for key in stale {
            gpu.rasters.release(key);
            gpu.history.forget(key.0, &mut gpu.rasters);
        }
        gpu.thumbnails
            .retain(|t, _| live.contains(&t.layer()) || set.layer(t.layer()).is_some());
        for (id, rect) in ev.take_dirty_rasters() {
            let Some(raster) = ev.raster(id) else {
                continue;
            };
            let present: Vec<Channel> = raster.channels().map(|(c, _)| c).collect();
            let gone: Vec<(LayerId, Channel)> = gpu
                .rasters
                .slices
                .keys()
                .filter(|(i, c)| *i == id && !present.contains(c))
                .copied()
                .collect();
            for key in gone {
                gpu.rasters.release(key);
            }
            for (channel, data) in raster.channels() {
                let (slice, fresh) = gpu.rasters.acquire(device, (id, channel));
                let r = if fresh { full(size) } else { rect };
                if gpu.rasters.upload(device, queue, slice, data, r).is_err() {
                    log::error!("Out of GPU paint memory: part of a layer is not shown.");
                }
            }
        }

        // GPU-raster mode: rebuild rasters whose strokes changed (undo, redo, reopen).
        let mut replays = ev.take_replays();
        if !replays.is_empty() {
            // Bottom to top: a layer reading the stack below sees its lower layers rebuilt.
            let mut order = HashMap::new();
            set.walk(&mut |l, _| {
                let n = order.len();
                order.insert(l.id, n);
                if let Some(m) = &l.mask {
                    for e in &m.effects {
                        let n = order.len();
                        order.insert(e.id, n);
                    }
                }
            });
            replays.sort_by_key(|(id, _)| order.get(id).copied().unwrap_or(usize::MAX));
            let target = ev.target(surface, bvh);
            let mut changed = DirtyRect::EMPTY;
            for (id, strokes) in replays {
                let below = set.below(id);
                let below = below.as_ref().map(|b| Below {
                    set: b,
                    signature: ev.below_signature(set, id),
                });
                changed = changed.union(self.replay(index, target, id, &strokes, below));
            }
            let gpu = self.sets.get_mut(&index).expect("inserted above");
            gpu.replayed = gpu.replayed.union(changed);
        }

        let (device, queue) = (&self.device, &self.queue);
        let gpu = self.sets.get_mut(&index).expect("inserted above");
        gpu.rasters.flush(queue);
        // (Each tile's rectangle, then its place in UV space.)
        let mut cells: Vec<[u32; 4]> = ev
            .tile_cells()
            .iter()
            .zip(ev.tile_places())
            .flat_map(|(c, p)| [*c, [p[0], p[1], 0, 0]])
            .collect();
        if cells.is_empty() {
            cells = vec![[0; 4]; 2];
        }
        gpu.cells.write(device, queue, bytemuck::cast_slice(&cells));

        // The part of the model every texel is on, while a layer is limited to some.
        match ev.parts() {
            None => gpu.parts = None,
            Some(map)
                if gpu
                    .parts
                    .as_ref()
                    .is_some_and(|(held, _)| std::sync::Arc::ptr_eq(held, map)) => {}
            Some(map) => {
                let (w, h) = gpu.size;
                let t = sized_texture(
                    device,
                    "model parts",
                    wgpu::TextureFormat::R16Uint,
                    gpu.size,
                );
                let texels = bytemuck::cast_slice(map.texels.as_slice());
                write_texture(queue, &t, 0, (0, 0, w, h), texels, 2);
                gpu.parts = Some((map.clone(), t));
            }
        }

        // Pictures: on the GPU at the size they are shown at.
        gpu.texture_ctx = ev.texture_context();
        gpu.images = ev.images().clone();
        let (wanted, tangents) = pictures::pictures_of(set, &gpu.texture_ctx, &gpu.images);
        gpu.pictures = wanted.keys().copied().collect();
        if tangents && gpu.tangents.is_none() {
            let (w, h) = gpu.size;
            let t = sized_texture(
                device,
                "surface tangents",
                wgpu::TextureFormat::R16Uint,
                gpu.size,
            );
            let texels = bytemuck::cast_slice(ev.attributes().tangents());
            write_texture(queue, &t, 0, (0, 0, w, h), texels, 2);
            gpu.tangents = Some(t);
        } else if !tangents {
            gpu.tangents = None;
        }
        if !wanted.is_empty() {
            let used = self
                .sets
                .values()
                .flat_map(|s| &s.pictures)
                .copied()
                .collect();
            self.pictures.ensure(device, queue, &wanted, &used);
        }
        let gpu = self.sets.get_mut(&index).expect("inserted above");
        let pool = &self.pictures;
        let offset = |key: &cadmium_painting::MipKey| pool.offset(key);
        let slices = &gpu.rasters.slices;
        let lookup = |id: LayerId, c: Channel| slices.get(&(id, c)).copied();
        let alone = self.solo.get(&index).map(|ids| set.soloed(ids));
        let shown = alone.as_ref().unwrap_or(set);
        let compiler = || {
            Compiler::new(gpu.ctx, &lookup)
                .with_pictures(gpu.pictures(&offset))
                .with_parts(gpu.part_map())
        };
        let program = compiler().stack(shown)?;
        let tiled = ev.tiled(shown);
        let weighing = match tiled.is_empty() {
            true => None,
            false => Some(compiler().weights(shown, &tiled)?),
        };
        gpu.weighing = weighing.map(|p| {
            let filled = |label, words: &[u8]| {
                let mut b = GrowBuffer::new(device, label);
                b.write(device, queue, words);
                b
            };
            Weighing {
                ops: filled("weight ops", bytemuck::cast_slice(&p.ops)),
                perms: filled("weight perms", bytemuck::cast_slice(&p.perms)),
                op_count: p.ops.len() as u32,
                shape: (&p).into(),
                work: p.graph_cost,
                fields: p.fields,
                tiled,
            }
        });
        gpu.ops
            .write(device, queue, bytemuck::cast_slice(&program.ops));
        gpu.perms
            .write(device, queue, bytemuck::cast_slice(&program.perms));
        gpu.op_count = program.ops.len() as u32;
        gpu.shape = (&program).into();
        // The first Texture Set with more channels than the usual ones: what else it will be drawn
        // with is compiled beside it.
        let channels = gpu.shape.channels;
        if channels > Channel::STANDARD && self.warmed.insert(channels) {
            let cache = self.pipelines.clone();
            let (device, layout) = (self.device.clone(), self.pipeline_layout.clone());
            std::thread::spawn(move || {
                let plain = Shape {
                    channels,
                    ..Shape::PLAIN
                };
                for (entry, depth) in [
                    (Entry::Composite, 1),
                    (Entry::Normal, 1),
                    (Entry::Composite, 2),
                    (Entry::Sample, 1),
                    (Entry::Export, 1),
                    (Entry::FieldInput, 1),
                ] {
                    cache.get_or_make(&device, &layout, (entry, Shape { depth, ..plain }));
                }
            });
        }
        gpu.extras = ExtraMap::layers(&set.channels)
            .0
            .map(|l| l.unwrap_or(u32::MAX));
        gpu.tile_side = ev.tile_side();
        gpu.reach = program.reach_in(gpu.tile_side);
        gpu.fields = program.fields.clone();
        gpu.work = program.graph_cost;
        // Filters and mask blurs stay within a UV island: they need every texel's island.
        // (Graphs that read what is below them blurred do as well.)
        let mut neighbours = program.graphs && !program.fields.is_empty();
        set.walk(&mut |l, _| {
            neighbours |= matches!(&l.content, LayerContent::Filter { filter }
                if filter.kind.reads_neighbours());
            neighbours |= l.mask.iter().flat_map(|m| &m.effects).any(|e| {
                matches!(
                    e.kind,
                    MaskEffectKind::Blur { .. } | MaskEffectKind::Warp { .. }
                )
            });
        });
        match (neighbours, &gpu.islands) {
            (true, None) => {
                let (w, h) = gpu.size;
                let t = sized_texture(device, "uv islands", wgpu::TextureFormat::R16Uint, gpu.size);
                write_texture(
                    queue,
                    &t,
                    0,
                    (0, 0, w, h),
                    bytemuck::cast_slice(ev.islands().as_slice()),
                    2,
                );
                gpu.islands = Some(t);
                // Beyond an island's border they read on across its seams.
                let seams = ev.seams();
                if !seams.is_empty() {
                    let t = sized_texture(
                        device,
                        "island aprons",
                        wgpu::TextureFormat::R32Uint,
                        gpu.size,
                    );
                    write_texture(
                        queue,
                        &t,
                        0,
                        (0, 0, w, h),
                        bytemuck::cast_slice(seams.apron.as_slice()),
                        4,
                    );
                    let edges: Vec<[[f32; 4]; 3]> =
                        seams.edges.iter().map(|e| e.packed()).collect();
                    gpu.seam_edges
                        .write(device, queue, bytemuck::cast_slice(&edges));
                    gpu.aprons = Some(t);
                    gpu.seams = Some(seams.clone());
                }
            }
            (false, Some(_)) => {
                gpu.islands = None;
                gpu.aprons = None;
                gpu.seams = None;
            }
            _ => {}
        }
        let height = program::channel_index(Channel::Height);
        let writes_height = program.ops.iter().any(|op| {
            matches!(
                op.code,
                program::OP_FILL
                    | program::OP_RASTER
                    | program::OP_FILTER
                    | program::OP_TEXTURE
                    | program::OP_GRAPH_LAY
            ) && op.a == height
        });
        gpu.shade = if writes_height { set.height_scale } else { 0.0 };
        gpu.has_height = writes_height;
        // The height cache exists only while height shades normals or is wanted; a new one is
        // filled whole.
        let wanted = gpu.shade > 0.0 || (self.keep_heights && writes_height);
        let fill = match (wanted, &gpu.heights) {
            (true, None) => {
                gpu.heights = Some(height_texture(device, "height cache", gpu.size));
                true
            }
            (false, Some(_)) => {
                gpu.heights = None;
                false
            }
            _ => false,
        };
        if fill {
            let gpu = self.sets.get(&index).expect("inserted above");
            self.refresh_heights(gpu, full(gpu.size));
        }
        Ok(())
    }

    /// Whether the heights of all Texture Sets are kept, for who shows them as shape
    /// ([`GpuCompositor::heights`]), or only where they shade normals. Takes effect with the next
    /// [`GpuCompositor::sync`] of each. Returns whether that is a change.
    pub fn set_keep_heights(&mut self, keep: bool) -> bool {
        std::mem::replace(&mut self.keep_heights, keep) != keep
    }

    /// The finished height of every texel of Texture Set slot `index`, as last composited; none
    /// where nothing has a height (or it is not kept).
    pub fn heights(&self, index: usize) -> Option<&wgpu::Texture> {
        let gpu = self.sets.get(&index)?;
        gpu.heights.as_ref().filter(|_| gpu.has_height)
    }

    /// Sets how much GPU memory stroke checkpoints may keep per Texture Set (more: more
    /// strokes undo without rebuilding their layer).
    pub fn set_checkpoint_budget(&mut self, bytes: u64) {
        self.checkpoint_budget = bytes;
        for gpu in self.sets.values_mut() {
            gpu.history
                .set_budget(budget_tiles(bytes), &mut gpu.rasters);
        }
    }

    /// Whether Texture Set slot `index`'s GPU state was built afresh (a new resolution or UDIM
    /// layout) since the last call: it was then rebuilt from the document's strokes, so stroke
    /// work queued before that sync is already in it.
    pub fn take_rebuilt(&mut self, index: usize) -> bool {
        self.sets
            .get_mut(&index)
            .is_some_and(|g| std::mem::take(&mut g.rebuilt))
    }

    /// GPU memory held for Texture Set slot `index`.
    pub fn memory(&self, index: usize) -> Option<MemoryReport> {
        let gpu = self.sets.get(&index)?;
        let brush = gpu.brush.as_ref().map_or(0, |b| b.bytes());
        Some(MemoryReport {
            paint_tiles: gpu.rasters.used_tiles() - gpu.history.held(),
            checkpoint_tiles: gpu.history.held(),
            tile_bytes: tiles::TILE_BYTES,
            pool_bytes: gpu.rasters.bytes(),
            brush_bytes: brush,
            surface_bytes: gpu.ready_bytes() - brush,
        })
    }

    /// Texels of Texture Set slot `index` that replays in [`GpuCompositor::sync`] changed since
    /// the last call (undo and redo of strokes): the region to recomposite.
    pub fn take_replayed(&mut self, index: usize) -> DirtyRect {
        self.sets.get_mut(&index).map_or(DirtyRect::EMPTY, |g| {
            std::mem::replace(&mut g.replayed, DirtyRect::EMPTY)
        })
    }

    /// Which kind of guide layer the maps composited for Texture Set slot `index` show
    /// ([`GUIDE_QUICK_MASK`] or [`GUIDE_BAKE_SKEW`] while that is painted; 0: none). Exports,
    /// samples and previews never show any. Returns true when this changed: the Texture Set's
    /// maps are then to be composited again.
    pub fn set_guides(&mut self, index: usize, kind: u32) -> bool {
        match self.sets.get_mut(&index) {
            Some(gpu) if gpu.guides != kind => {
                gpu.guides = kind;
                true
            }
            _ => false,
        }
    }

    /// Composites `rect` of Texture Set slot `index` into `targets`. Call after [`sync`].
    ///
    /// [`sync`]: GpuCompositor::sync
    pub fn composite(&self, index: usize, rect: DirtyRect, targets: Targets<'_>) {
        let Some(gpu) = self.sets.get(&index) else {
            return;
        };
        if rect.is_empty() {
            return;
        }
        // Blurred and warped masks and blur filters read texels around a change, and across
        // seams: there the change shows around the aprons that stand for its texels.
        let grown = |r: DirtyRect, by: u32| {
            clip(
                DirtyRect {
                    x0: r.x0.saturating_sub(by),
                    y0: r.y0.saturating_sub(by),
                    x1: r.x1 + by,
                    y1: r.y1 + by,
                },
                gpu.size,
            )
        };
        if gpu.reach > 0
            && let Some(seams) = &gpu.seams
        {
            for image in seams.images_within(rect, gpu.reach) {
                self.composite_grown(gpu, grown(image, 2 * gpu.reach), targets);
            }
        }
        self.composite_grown(gpu, grown(rect, gpu.reach), targets);
    }

    /// [`GpuCompositor::composite`] for a rectangle already grown by what is read around it.
    fn composite_grown(&self, gpu: &GpuSet, rect: DirtyRect, targets: Targets<'_>) {
        if rect.is_empty() {
            return;
        }
        // (Compiled elsewhere the first time: nobody waits for that. See `prepare_weights`.)
        if let (Some(weights), Some(weighing)) = (targets.weights, &gpu.weighing)
            && self.pipelines.has(weighing.pipeline())
        {
            self.weigh(gpu, weighing, rect, weights);
        }
        let views = [targets.base, targets.orm, targets.normal].map(storage_view);
        let extras = targets.extras.map(layers_view);
        self.composite_views(
            gpu,
            rect,
            [&views[0], &views[1], &views[2]],
            extras.as_ref(),
        );
        if gpu.shade > 0.0 || gpu.has_baked_normal {
            // Normals next to changed heights change too.
            let grown = clip(
                DirtyRect {
                    x0: rect.x0.saturating_sub(1),
                    y0: rect.y0.saturating_sub(1),
                    x1: rect.x1 + 1,
                    y1: rect.y1 + 1,
                },
                gpu.size,
            );
            let pipeline = self.pipeline(Entry::Normal, gpu.shape);
            self.run_fields(gpu, gpu.prog(), grown, 1, &mut |r| {
                self.dispatch(
                    gpu,
                    Dispatch {
                        outputs: [None, None, Some(&views[2])],
                        heights: match &gpu.heights {
                            Some(t) if gpu.shade > 0.0 => Heights::Read(t),
                            _ => Heights::None,
                        },
                        height_scale: gpu.shade,
                        baked_normal: gpu.has_baked_normal,
                        ..Dispatch::over(&pipeline, gpu.prog(), r)
                    },
                );
            });
        }
    }

    /// Works out the weights of tiled materials over `rect` of `target`.
    fn weigh(&self, gpu: &GpuSet, with: &Weighing, rect: DirtyRect, target: &wgpu::Texture) {
        let (entry, shape) = with.pipeline();
        let pipeline = self.pipeline(entry, shape);
        let view = layers_view(target);
        self.run_fields(gpu, with.prog(), rect, 1, &mut |r| {
            self.dispatch(
                gpu,
                Dispatch {
                    extras: Some(&view),
                    tiled: Some(with.channels()),
                    ..Dispatch::over(&pipeline, with.prog(), r)
                },
            );
        });
    }

    /// What has still to be compiled for the weights of Texture Set slot `index` to be worked out
    /// (which can take the driver seconds, on any thread). Until then [`GpuCompositor::composite`]
    /// leaves them as they are. `None`: nothing.
    pub fn prepare_weights(&self, index: usize) -> Option<impl FnOnce() + Send + 'static> {
        let key = self.sets.get(&index)?.weighing.as_ref()?.pipeline();
        if self.pipelines.has(key) {
            return None;
        }
        let cache = self.pipelines.clone();
        let (device, layout) = (self.device.clone(), self.pipeline_layout.clone());
        Some(move || {
            cache.get_or_make(&device, &layout, key);
        })
    }

    /// The tiled materials of Texture Set slot `index` that are seen, from the bottom: whose weights
    /// [`Targets::weights`] gets.
    pub fn tiled(&self, index: usize) -> &[Tiled] {
        let weighing = self.sets.get(&index).and_then(|s| s.weighing.as_ref());
        weighing.map_or(&[], |w| &w.tiled)
    }

    /// The weights of the tiled materials of Texture Set slot `index`, all of them, row by row: eight
    /// to a texel, in the order of [`GpuCompositor::tiled`]. Blocks.
    pub fn read_weights(&self, index: usize) -> Option<Vec<[u8; MAX_TILED]>> {
        let gpu = self.sets.get(&index)?;
        let with = gpu.weighing.as_ref()?;
        let target = weights_texture(&self.device, gpu.size);
        let (w, h) = gpu.size;
        let whole = DirtyRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        };
        self.weigh(gpu, with, whole, &target);
        let layer = |k| read_texture(&self.device, &self.queue, &target, k, 4);
        let (first, second) = (layer(0)?, layer(1)?);
        let both = first.chunks_exact(4).zip(second.chunks_exact(4));
        Some(
            both.map(|(a, b)| std::array::from_fn(|k| if k < 4 { a[k] } else { b[k - 4] }))
                .collect(),
        )
    }

    /// Runs the composite over `rect`, writing the three maps (`outputs`), the ones besides them
    /// and the height cache.
    fn composite_views(
        &self,
        gpu: &GpuSet,
        rect: DirtyRect,
        outputs: [&wgpu::TextureView; 3],
        extras: Option<&wgpu::TextureView>,
    ) {
        let pipeline = self.pipeline(Entry::Composite, gpu.shape);
        self.run_fields(gpu, gpu.prog(), rect, 1, &mut |r| {
            self.dispatch(
                gpu,
                Dispatch {
                    outputs: outputs.map(Some),
                    extras,
                    heights: gpu.heights.as_ref().map_or(Heights::None, Heights::Write),
                    guides: gpu.guides,
                    ..Dispatch::over(&pipeline, gpu.prog(), r)
                },
            );
        });
    }

    /// Runs `prog` for the output rectangle `out` (output pixel `o` shows texel
    /// `o * stride + stride / 2`). A program reading fields computes them first, chunk by chunk
    /// (each over the region its later passes read), then `last` dispatches the final pass of
    /// each chunk. A chunk whose fields do not fit the field budget is split; at the smallest
    /// size, blurred fields are computed on coarser lattices (with a warning). Returns false if
    /// even that does not fit (that chunk is skipped).
    fn run_fields(
        &self,
        gpu: &GpuSet,
        prog: Prog<'_>,
        out: DirtyRect,
        stride: u32,
        last: &mut dyn FnMut(DirtyRect),
    ) -> bool {
        if out.is_empty() {
            return true;
        }
        let (w, h) = (out.x1 - out.x0, out.y1 - out.y0);
        if u64::from(w) * u64::from(h) * u64::from(prog.work) > WORK_PER_PASS && w.max(h) > 64 {
            let [a, b] = halves(out);
            return self.run_fields(gpu, prog, a, stride, last)
                & self.run_fields(gpu, prog, b, stride, last);
        }
        if prog.fields.is_empty() {
            last(out);
            return true;
        }
        let mut stats = self.field_stats.get();
        stats.runs += 1;
        self.field_stats.set(stats);
        self.run_field_chunk(gpu, prog, out, stride, 1, last)
    }

    /// Vec4s the fields of one chunk may take.
    fn field_budget(&self) -> u64 {
        self.device
            .limits()
            .max_storage_buffer_binding_size
            .min(self.field_budget)
            / 16
    }

    /// Sets how much GPU memory the fields of filters and blurred anchors may use at once (less:
    /// smaller chunks, more work repeated around them). Results do not change unless even the
    /// smallest chunks do not fit.
    pub fn set_field_budget(&mut self, bytes: u64) {
        self.field_budget = bytes.max(1 << 16);
    }

    /// How fields were computed since the last call.
    pub fn take_field_stats(&self) -> FieldStats {
        self.field_stats.take()
    }

    /// One chunk of [`GpuCompositor::run_fields`] with blurred fields `coarsen` times coarser.
    fn run_field_chunk(
        &self,
        gpu: &GpuSet,
        prog: Prog<'_>,
        chunk: DirtyRect,
        stride: u32,
        coarsen: u32,
        last: &mut dyn FnMut(DirtyRect),
    ) -> bool {
        let shown = |o: u32| o * stride + stride / 2;
        let texels = clip(
            DirtyRect {
                x0: shown(chunk.x0),
                y0: shown(chunk.y0),
                x1: shown(chunk.x1 - 1) + 1,
                y1: shown(chunk.y1 - 1) + 1,
            },
            gpu.size,
        );
        let (plans, scratch, total) =
            plan_fields(prog.fields, texels, gpu.size, gpu.tile_side, coarsen);
        if total > self.field_budget() {
            let (w, h) = (chunk.x1 - chunk.x0, chunk.y1 - chunk.y0);
            if w.max(h) > MIN_FIELD_CHUNK {
                let [a, b] = halves(chunk);
                return self.run_field_chunk(gpu, prog, a, stride, coarsen, last)
                    & self.run_field_chunk(gpu, prog, b, stride, coarsen, last);
            }
            if coarsen < MAX_FIELD_COARSENING {
                if coarsen == 1 {
                    log::warn!(
                        "Filters read too far around each texel for GPU memory: wide blurs are \
                         computed more coarsely in part of the Texture Set."
                    );
                }
                return self.run_field_chunk(gpu, prog, chunk, stride, coarsen * 2, last);
            }
            log::error!(
                "Filters read too far around each texel for GPU memory ({} MB): part of the \
                 Texture Set is not updated.",
                (total * 16) >> 20
            );
            let mut stats = self.field_stats.get();
            stats.skipped += 1;
            self.field_stats.set(stats);
            return false;
        }
        let mut stats = self.field_stats.get();
        stats.chunks += 1;
        stats.coarsest = stats.coarsest.max(coarsen);
        self.field_stats.set(stats);
        // The field table: four words per field.
        let mut table = [[0u32; 4]; 4 * program::MAX_FIELDS];
        for (i, (f, p)) in prog.fields.iter().zip(&plans).enumerate() {
            let (threshold, slot) = match f.input {
                program::FieldInput::Above(t) => (t, 0),
                program::FieldInput::Capture(s) | program::FieldInput::Divergence(s) => (0.0, s),
                _ => (0.0, 0),
            };
            table[4 * i] = [p.base, p.g, p.slots, f.channels];
            table[4 * i + 1] = [p.origin[0] as u32, p.origin[1] as u32, p.size[0], p.size[1]];
            table[4 * i + 2] = [
                f.radius.to_bits(),
                f.input_code(),
                threshold.to_bits(),
                slot,
            ];
            table[4 * i + 3] = [p.apron.to_bits(), 0, 0, 0];
        }
        self.queue
            .write_buffer(&self.ftable, 0, bytemuck::cast_slice(&table));
        self.fields.borrow_mut().reserve(&self.device, total * 16);
        // (These run no program: groups do not matter to them.)
        let flat = Shape {
            depth: 1,
            graphs: false,
            ..prog.shape
        };
        let input = self.pipeline(Entry::FieldInput, prog.shape);
        let reduce = self.pipeline(Entry::FieldReduce, flat);
        let rows = self.pipeline(Entry::FieldRows, flat);
        let columns = self.pipeline(Entry::FieldColumns, flat);
        let mut passes = Vec::with_capacity(4 * plans.len());
        for (i, (f, p)) in prog.fields.iter().zip(&plans).enumerate() {
            if p.size[0] == 0 || p.size[1] == 0 {
                continue;
            }
            // A pass over the cells of one lattice of the field.
            let pass = |pipeline, level: Level, source: Level| Dispatch {
                op_count: f.op,
                field: i as u32,
                scratch,
                level,
                source,
                ..Dispatch::over(
                    pipeline,
                    prog,
                    DirtyRect {
                        x0: 0,
                        y0: 0,
                        x1: level.size[0],
                        y1: level.size[1],
                    },
                )
            };
            // The input on the finest lattice, then each wider one from the one before.
            let mut levels = p.lower[..p.lower_count].to_vec();
            levels.push(p.level());
            passes.push(pass(&input, levels[0], Level::default()));
            for pair in levels.windows(2) {
                passes.push(pass(&reduce, pair[1], pair[0]));
            }
            if f.radius > 0.0 {
                passes.push(pass(&rows, p.level(), Level::default()));
                passes.push(pass(&columns, p.level(), Level::default()));
            }
        }
        self.dispatch_all(gpu, passes);
        last(chunk);
        true
    }

    /// Brings the height cache over `rect` up to date without touching the viewport maps
    /// (before exporting or sampling shaded normals).
    fn refresh_heights(&self, gpu: &GpuSet, rect: DirtyRect) {
        let rect = clip(rect, gpu.size);
        if rect.is_empty() {
            return;
        }
        // Map writes land in the 1x1 stand-ins, out of range, and are dropped.
        let dummy = storage_view(&self.dummy);
        self.composite_views(gpu, rect, [&dummy, &dummy, &dummy], None);
    }

    /// How a pass reading `channel` shades normals: with the height cache (refreshed over
    /// `rect` first) and height scale, and whether onto the baked normal map.
    fn heights_for<'a>(
        &self,
        gpu: &'a GpuSet,
        normal: bool,
        rect: DirtyRect,
    ) -> (Heights<'a>, f32, bool) {
        let baked = normal && gpu.has_baked_normal;
        match &gpu.heights {
            Some(t) if normal && gpu.shade > 0.0 => {
                self.refresh_heights(gpu, rect);
                (Heights::Read(t), gpu.shade, baked)
            }
            _ => (Heights::None, 0.0, baked),
        }
    }

    /// The finished values of `channel` over the whole Texture Set (straight, linear, `w = 1`),
    /// exactly as [`SetEvaluator::composite`] computes them on the CPU. For export. Blocks.
    pub fn export_channel(&self, index: usize, channel: Channel) -> Option<Vec<Vec4>> {
        let mut out = Vec::new();
        self.export_channel_bands(index, channel, &mut |band| out.extend_from_slice(band))?;
        Some(out)
    }

    /// [`GpuCompositor::export_channel`] delivered in bands of whole rows, top to bottom, so a
    /// large Texture Set never needs its whole channel in memory at once. Blocks.
    pub fn export_channel_bands(
        &self,
        index: usize,
        channel: Channel,
        f: &mut dyn FnMut(&[Vec4]),
    ) -> Option<()> {
        let gpu = self.sets.get(&index)?;
        let (w, h) = gpu.size;
        let rows = self.band_rows(w, h);
        let pipeline = self.pipeline(Entry::Export, gpu.shape);
        let (heights, height_scale, baked_normal) =
            self.heights_for(gpu, channel == Channel::Normal, full(gpu.size));
        let mut band_values: Vec<Vec4> = Vec::new();
        let mut y = 0;
        while y < h {
            let band = DirtyRect {
                x0: 0,
                y0: y,
                x1: w,
                y1: (y + rows).min(h),
            };
            band_values.clear();
            band_values.resize((w * (band.y1 - band.y0)) as usize, Vec4::ZERO);
            let mut failed = false;
            self.run_fields(gpu, gpu.prog(), band, 1, &mut |r| {
                let Some(values) = self.export_pass(
                    gpu,
                    Dispatch {
                        channel: program::channel_index(channel),
                        heights,
                        height_scale,
                        baked_normal,
                        ..Dispatch::over(&pipeline, gpu.prog(), r)
                    },
                ) else {
                    failed = true;
                    return;
                };
                place(&mut band_values, w, band, r, &values);
            });
            if failed {
                return None;
            }
            f(&band_values);
            y = band.y1;
        }
        Some(())
    }

    /// Shows only the layers `alone` of Texture Set slot `index` (and what is in them) from the
    /// next [`GpuCompositor::sync`] on; all of them when there are none. Returns whether that is a
    /// change.
    pub fn set_solo(&mut self, index: usize, alone: &[LayerId]) -> bool {
        if alone.is_empty() {
            return self.solo.remove(&index).is_some();
        }
        let old = self.solo.insert(index, alone.to_vec());
        old.is_none_or(|old| old != alone)
    }

    /// What the layers of `set` from `first` on (in its list) lay over those below them, exactly as
    /// `SetEvaluator::lift` computes it on the CPU: for each of `channels`, handed to `f` in bands
    /// of whole rows. `set` holds layers of the Texture Set last synced in slot `index`. Blocks.
    pub fn lift(
        &mut self,
        index: usize,
        set: &TextureSet,
        first: usize,
        channels: &[Channel],
        f: &mut dyn FnMut(Channel, &[Vec4]),
    ) -> Result<(), String> {
        let gone = "The graphics card has no maps of this Texture Set.";
        let (device, queue) = (&self.device, &self.queue);
        let gpu = self.sets.get_mut(&index).ok_or(gone)?;
        let slices = &gpu.rasters.slices;
        let lookup = |id: LayerId, c: Channel| slices.get(&(id, c)).copied();
        let pool = &self.pictures;
        let offset = |key: &cadmium_painting::MipKey| pool.offset(key);
        let under = TextureSet {
            layers: set.layers[..first.min(set.layers.len())].to_vec(),
            ..set.clone()
        };
        let compile = |set: &TextureSet| {
            Compiler::new(gpu.ctx, &lookup)
                .with_pictures(gpu.pictures(&offset))
                .with_parts(gpu.part_map())
                .covering(set, first)
                .map_err(|e| e.to_string())
        };
        let (below, with) = (compile(&under)?, compile(set)?);
        gpu.below_ops
            .write(device, queue, bytemuck::cast_slice(&below.ops));
        gpu.below_perms
            .write(device, queue, bytemuck::cast_slice(&below.perms));
        gpu.preview_ops
            .write(device, queue, bytemuck::cast_slice(&with.ops));
        gpu.preview_perms
            .write(device, queue, bytemuck::cast_slice(&with.perms));
        let gpu = self.sets.get(&index).ok_or(gone)?;
        let with = gpu.preview_prog(&with);
        let below = Prog {
            ops: &gpu.below_ops.buffer,
            perms: &gpu.below_perms.buffer,
            op_count: below.ops.len() as u32,
            shape: (&below).into(),
            fields: &below.fields,
            work: below.graph_cost,
        };
        let (w, h) = gpu.size;
        let rows = self.band_rows(w, h);
        for &channel in channels {
            let mut y = 0;
            while y < h {
                let band = DirtyRect {
                    x0: 0,
                    y0: y,
                    x1: w,
                    y1: (y + rows).min(h),
                };
                let read = |prog: Prog<'_>| {
                    let pipeline = self.pipeline(Entry::Export, prog.shape);
                    let mut out = vec![Vec4::ZERO; (w * (band.y1 - band.y0)) as usize];
                    let mut failed = false;
                    self.run_fields(gpu, prog, band, 1, &mut |r| {
                        let d = Dispatch {
                            channel: program::channel_index(channel),
                            raw: true,
                            ..Dispatch::over(&pipeline, prog, r)
                        };
                        match self.export_pass(gpu, d) {
                            Some(values) => place(&mut out, w, band, r, &values),
                            None => failed = true,
                        }
                    });
                    let lost = || format!("Could not read back {}.", channel.display_name());
                    (!failed).then_some(out).ok_or_else(lost)
                };
                let mut values = read(with)?;
                for (v, b) in values.iter_mut().zip(read(below)?) {
                    *v = cadmium_compositor::lifted(b, *v, channel);
                }
                f(channel, &values);
                y = band.y1;
            }
        }
        Ok(())
    }

    /// Rows of a `w * h` Texture Set exported per band.
    fn band_rows(&self, w: u32, h: u32) -> u32 {
        let limit = self
            .device
            .limits()
            .max_storage_buffer_binding_size
            .min(EXPORT_BAND_BYTES);
        ((limit / (w as u64 * 16)).max(1) as u32).min(h)
    }

    /// Runs an export-style dispatch (finished values into the float buffer) and reads its
    /// values back, row-major over the dispatch rectangle. Blocks.
    fn export_pass(&self, gpu: &GpuSet, d: Dispatch<'_>) -> Option<Vec<Vec4>> {
        let bytes = d.size[0] as u64 * d.size[1] as u64 * 16;
        self.floats.borrow_mut().reserve(&self.device, bytes);
        self.dispatch(gpu, d);
        let data = read_buffer(
            &self.device,
            &self.queue,
            &self.floats.borrow().buffer,
            bytes,
        )?;
        Some(
            bytemuck::cast_slice::<u8, [f32; 4]>(&data)
                .iter()
                .map(|v| Vec4::from_array(*v))
                .collect(),
        )
    }

    /// Composites the stack `below` (the layers under a raster) for `channels` into the brush's
    /// below texture, one layer per channel (finished values, normals not shaded by height, like
    /// [`SetEvaluator::below_maps`]). The brush state must exist. Returns false when the stack
    /// cannot be compiled.
    pub(crate) fn fill_below(
        &mut self,
        index: usize,
        below: &TextureSet,
        channels: &[Channel],
    ) -> bool {
        let (device, queue) = (&self.device, &self.queue);
        let Some(gpu) = self.sets.get_mut(&index) else {
            return false;
        };
        let slices = &gpu.rasters.slices;
        let lookup = |id: LayerId, c: Channel| slices.get(&(id, c)).copied();
        let pool = &self.pictures;
        let offset = |key: &cadmium_painting::MipKey| pool.offset(key);
        let compiler = Compiler::new(gpu.ctx, &lookup)
            .with_pictures(gpu.pictures(&offset))
            .with_parts(gpu.part_map());
        let Ok(program) = compiler.stack(below) else {
            return false;
        };
        gpu.below_ops
            .write(device, queue, bytemuck::cast_slice(&program.ops));
        gpu.below_perms
            .write(device, queue, bytemuck::cast_slice(&program.perms));
        let size = gpu.size;
        let Some(brush) = gpu.brush.as_mut() else {
            return false;
        };
        brush.ensure_below(device, size, channels.len() as u32);
        let gpu = self.sets.get(&index).expect("checked above");
        let brush = gpu.brush.as_ref().expect("checked above");
        let prog = Prog {
            ops: &gpu.below_ops.buffer,
            perms: &gpu.below_perms.buffer,
            op_count: program.ops.len() as u32,
            shape: (&program).into(),
            fields: &program.fields,
            work: program.graph_cost,
        };
        let (w, h) = size;
        let pipeline = self.pipeline(Entry::Export, (&program).into());
        let rows = self.band_rows(w, h);
        for (k, &channel) in channels.iter().enumerate() {
            let mut y = 0;
            while y < h {
                let band = DirtyRect {
                    x0: 0,
                    y0: y,
                    x1: w,
                    y1: (y + rows).min(h),
                };
                self.run_fields(gpu, prog, band, 1, &mut |r| {
                    let d = Dispatch {
                        channel: program::channel_index(channel),
                        ..Dispatch::over(&pipeline, prog, r)
                    };
                    self.below_pass(gpu, brush, d, r, k as u32);
                });
                y = band.y1;
            }
        }
        true
    }

    /// One dispatch of [`GpuCompositor::fill_below`], copied into layer `layer` of the brush's
    /// below texture at `r`.
    fn below_pass(
        &self,
        gpu: &GpuSet,
        brush: &brush::BrushState,
        d: Dispatch<'_>,
        r: DirtyRect,
        layer: u32,
    ) {
        let (w, h) = (r.x1 - r.x0, r.y1 - r.y0);
        let bytes = w as u64 * h as u64 * 16;
        self.floats.borrow_mut().reserve(&self.device, bytes);
        self.dispatch(gpu, d);
        let destination = wgpu::TexelCopyTextureInfo {
            texture: brush.below_texture(),
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: r.x0,
                y: r.y0,
                z: layer,
            },
            aspect: wgpu::TextureAspect::All,
        };
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let row_bytes = w * 16;
        if row_bytes % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT == 0 {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.floats.borrow().buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row_bytes),
                        rows_per_image: Some(h),
                    },
                },
                destination,
                extent,
            );
            self.queue.submit([encoder.finish()]);
        } else if let Some(data) = read_buffer(
            &self.device,
            &self.queue,
            &self.floats.borrow().buffer,
            bytes,
        ) {
            self.queue.write_texture(
                destination,
                &data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes),
                    rows_per_image: Some(h),
                },
                extent,
            );
        }
    }

    /// Every channel's finished value at texel `(x, y)` of Texture Set slot `index`, in
    /// `Channel::ALL` order (the eyedropper). Blocks.
    pub fn sample(&self, index: usize, x: u32, y: u32) -> Option<[Vec4; Channel::ALL.len()]> {
        let gpu = self.sets.get(&index)?;
        if x >= gpu.size.0 || y >= gpu.size.1 {
            return None;
        }
        let pipeline = self.pipeline(Entry::Sample, gpu.shape);
        let around = DirtyRect {
            x0: x.saturating_sub(1),
            y0: y.saturating_sub(1),
            x1: x + 2,
            y1: y + 2,
        };
        let (heights, height_scale, baked_normal) = self.heights_for(gpu, true, around);
        // (Those the program does not work out are as they start.)
        let bytes = gpu.shape.channels as u64 * 16;
        self.floats.borrow_mut().reserve(&self.device, bytes);
        let texel = DirtyRect {
            x0: x,
            y0: y,
            x1: x + 1,
            y1: y + 1,
        };
        self.run_fields(gpu, gpu.prog(), texel, 1, &mut |r| {
            self.dispatch(
                gpu,
                Dispatch {
                    heights,
                    height_scale,
                    baked_normal,
                    ..Dispatch::over(&pipeline, gpu.prog(), r)
                },
            );
        });
        let data = read_buffer(
            &self.device,
            &self.queue,
            &self.floats.borrow().buffer,
            bytes,
        )?;
        let v: &[[f32; 4]] = bytemuck::cast_slice(&data);
        Some(Channel::ALL.map(|c| match v.get(c.index()) {
            Some(v) => Vec4::from_array(*v),
            None => c.default_value(),
        }))
    }

    /// Renders a 2D-view preview of `source` for Texture Set slot `index` and returns the
    /// preview texture (`Rgba8Unorm`, grey values) with its allocation generation, or `None` if
    /// the source has nothing to show (no such mask or effect). Call after [`sync`].
    ///
    /// [`sync`]: GpuCompositor::sync
    pub fn preview(
        &mut self,
        index: usize,
        set: &TextureSet,
        source: Preview,
    ) -> Option<(&wgpu::Texture, u64)> {
        let gpu = self.sets.get_mut(&index)?;
        let slices = &gpu.rasters.slices;
        let lookup = |id: LayerId, c: Channel| slices.get(&(id, c)).copied();
        let pool = &self.pictures;
        let offset = |key: &cadmium_painting::MipKey| pool.offset(key);
        let compiler = Compiler::new(gpu.ctx, &lookup)
            .with_pictures(gpu.pictures(&offset))
            .with_parts(gpu.part_map());
        let program = match source {
            Preview::MeshMap(map) => compiler.mesh_map(map),
            Preview::LayerMask(id) => compiler.layer_mask_in(set, set.layer(id)?)?,
            Preview::Effect(id) => compiler.effect(set.mask_effect(id)?.1)?,
        };
        let (device, queue) = (&self.device, &self.queue);
        gpu.preview_ops
            .write(device, queue, bytemuck::cast_slice(&program.ops));
        gpu.preview_perms
            .write(device, queue, bytemuck::cast_slice(&program.perms));
        if gpu
            .preview
            .as_ref()
            .is_none_or(|(t, _)| (t.width(), t.height()) != gpu.size)
        {
            let t = map_texture(device, "preview", gpu.size.0, gpu.size.1);
            gpu.preview = Some((t, self.next_generation));
            self.next_generation += 1;
        }
        let gpu = self.sets.get(&index)?;
        let (texture, _) = gpu.preview.as_ref()?;
        let out = storage_view(texture);
        let prog = gpu.preview_prog(&program);
        let pipeline = self.pipeline(Entry::Preview, (&program).into());
        self.run_fields(gpu, prog, full(gpu.size), 1, &mut |r| {
            self.dispatch(
                gpu,
                Dispatch {
                    outputs: [Some(&out), None, None],
                    ..Dispatch::over(&pipeline, prog, r)
                },
            );
        });
        gpu.preview.as_ref().map(|(t, g)| (t, *g))
    }

    /// The mask of layer `layer` of `set` (grey, 8 bits), without the parts it is limited to, or
    /// `None` when it has none. Call after [`GpuCompositor::sync`]. Blocks.
    pub fn mask_values(
        &mut self,
        index: usize,
        set: &TextureSet,
        layer: LayerId,
    ) -> Option<Vec<u8>> {
        let (device, queue) = (self.device.clone(), self.queue.clone());
        let (texture, _) = self.preview(index, set, Preview::LayerMask(layer))?;
        let rgba = read_rgba8(&device, &queue, texture)?;
        Some(rgba.chunks_exact(4).map(|p| p[0]).collect())
    }

    /// Renders a `size * size` thumbnail and returns its texture (`Rgba8Unorm`, sRGB-encoded for
    /// content, grey values for masks) with its allocation generation; `None` when there is
    /// nothing to show (a group's or filter's content, a layer without an enabled mask). The
    /// texture is kept and reused for the same thumbnail. Call after [`sync`].
    ///
    /// [`sync`]: GpuCompositor::sync
    pub fn thumbnail(
        &mut self,
        index: usize,
        set: &TextureSet,
        which: Thumbnail,
        size: u32,
    ) -> Option<(&wgpu::Texture, u64)> {
        let gpu = self.sets.get_mut(&index)?;
        let layer = set.layer(which.layer())?;
        let slices = &gpu.rasters.slices;
        let lookup = |id: LayerId, c: Channel| slices.get(&(id, c)).copied();
        let pool = &self.pictures;
        let offset = |key: &cadmium_painting::MipKey| pool.offset(key);
        let compiler = Compiler::new(gpu.ctx, &lookup)
            .with_pictures(gpu.pictures(&offset))
            .with_parts(gpu.part_map());
        let program = match which {
            Thumbnail::Mask(_) => compiler.layer_mask_in(set, layer)?,
            Thumbnail::Content(_) => compiler.content(layer)?,
        };
        let (device, queue) = (&self.device, &self.queue);
        gpu.preview_ops
            .write(device, queue, bytemuck::cast_slice(&program.ops));
        gpu.preview_perms
            .write(device, queue, bytemuck::cast_slice(&program.perms));
        let (w, h) = gpu.size;
        let stride = w.max(h).div_ceil(size.max(1)).max(1);
        let (ow, oh) = (w.div_ceil(stride).min(size), h.div_ceil(stride).min(size));
        // (No larger than what is drawn into it: whole steps may not fill `size`.)
        let side = ow.max(oh).max(1);
        if gpu
            .thumbnails
            .get(&which)
            .is_none_or(|(t, _)| t.width() != side)
        {
            let t = map_texture(device, "thumbnail", side, side);
            gpu.thumbnails.insert(which, (t, self.next_generation));
            self.next_generation += 1;
        }
        let gpu = self.sets.get(&index)?;
        let (texture, _) = gpu.thumbnails.get(&which)?;
        let out = storage_view(texture);
        let pipeline = match which {
            Thumbnail::Mask(_) => self.pipeline(Entry::Preview, (&program).into()),
            Thumbnail::Content(_) => self.pipeline(Entry::Thumbnail, (&program).into()),
        };
        let prog = gpu.preview_prog(&program);
        let rect = DirtyRect {
            x0: 0,
            y0: 0,
            x1: ow,
            y1: oh,
        };
        self.run_fields(gpu, prog, rect, stride, &mut |r| {
            self.dispatch(
                gpu,
                Dispatch {
                    stride,
                    outputs: [Some(&out), None, None],
                    ..Dispatch::over(&pipeline, prog, r)
                },
            );
        });
        gpu.thumbnails.get(&which).map(|(t, g)| (t, *g))
    }

    fn dispatch(&self, gpu: &GpuSet, d: Dispatch<'_>) {
        self.dispatch_all(gpu, vec![d]);
    }

    /// Records `passes` in order into one command buffer and submits it once.
    fn dispatch_all(&self, gpu: &GpuSet, passes: Vec<Dispatch<'_>>) {
        if passes.is_empty() {
            return;
        }
        let bytes = PARAMS_STRIDE * passes.len() as u64;
        if self.params.borrow().size() < bytes {
            *self.params.borrow_mut() = params_buffer(&self.device, bytes.next_power_of_two());
        }
        let mut blocks = vec![0u8; bytes as usize];
        for (k, d) in passes.iter().enumerate() {
            let params = Params {
                origin: d.origin,
                size: d.size,
                op_count: d.op_count,
                stride: d.stride,
                channel: d.channel,
                height_scale: d.height_scale,
                bounds: gpu.bounds,
                baked_normal: d.baked_normal as u32,
                tiles_x: gpu.rasters.tiles_x,
                tiles_per_slice: gpu.rasters.per_slice(),
                tile_side: gpu.tile_side,
                pos_lo: gpu.pos_bounds.0,
                pos_hi: gpu.pos_bounds.1,
                field: d.field,
                scratch: d.scratch,
                islands_on: gpu.islands.is_some() as u32,
                aprons_on: gpu.aprons.is_some() as u32,
                lvl: d.level.params().0,
                lvl_cells: d.level.params().1,
                src: d.source.params().0,
                src_cells: d.source.params().1,
                guides: d.guides,
                tangents_on: gpu.tangents.is_some() as u32,
                raw: d.raw as u32,
                _pad: 0,
                extras: match (d.tiled, d.extras) {
                    (Some(channels), _) => channels,
                    (None, Some(_)) => gpu.extras,
                    (None, None) => [u32::MAX; ExtraMap::COUNT],
                },
            };
            let at = k * PARAMS_STRIDE as usize;
            blocks[at..at + std::mem::size_of::<Params>()]
                .copy_from_slice(bytemuck::bytes_of(&params));
        }
        let params = self.params.borrow();
        self.queue.write_buffer(&params, 0, &blocks);
        let attr_a = gpu.attr_a.create_view(&Default::default());
        let attr_b = gpu.attr_b.create_view(&Default::default());
        let baked_normal = gpu.baked_normal.create_view(&Default::default());
        let attr_c = gpu.attr_c.create_view(&Default::default());
        let floats = self.floats.borrow();
        let fields = self.fields.borrow();
        let islands = gpu
            .islands
            .as_ref()
            .unwrap_or(&self.dummy_islands)
            .create_view(&Default::default());
        let aprons = gpu
            .aprons
            .as_ref()
            .unwrap_or(&self.dummy_islands)
            .create_view(&Default::default());
        let tangents = gpu
            .tangents
            .as_ref()
            .unwrap_or(&self.dummy_islands)
            .create_view(&Default::default());
        let parts = gpu
            .parts
            .as_ref()
            .map_or(&self.dummy_islands, |(_, t)| t)
            .create_view(&Default::default());
        let dummy = storage_view(&self.dummy);
        let dummy_layers = layers_view(&self.dummy);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("composite"),
            });
        for (k, d) in passes.iter().enumerate() {
            let (height_out, height_in) = match d.heights {
                Heights::None => (&self.dummy_heights[0], &self.dummy_heights[1]),
                Heights::Write(t) => (t, &self.dummy_heights[1]),
                Heights::Read(t) => (&self.dummy_heights[0], t),
            };
            let height_out = height_out.create_view(&wgpu::TextureViewDescriptor {
                usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
                ..Default::default()
            });
            let height_in = height_in.create_view(&wgpu::TextureViewDescriptor {
                usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
                ..Default::default()
            });
            let outputs = d.outputs.map(|o| o.unwrap_or(&dummy));
            let extras = d.extras.unwrap_or(&dummy_layers);
            let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("composite"),
                layout: &self.layout,
                entries: &[
                    entry(
                        0,
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &params,
                            offset: 0,
                            size: wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64),
                        }),
                    ),
                    entry(1, d.ops.as_entire_binding()),
                    entry(2, d.perms.as_entire_binding()),
                    entry(3, gpu.rasters.pool.as_entire_binding()),
                    entry(4, wgpu::BindingResource::TextureView(&attr_a)),
                    entry(5, wgpu::BindingResource::TextureView(&attr_b)),
                    entry(6, wgpu::BindingResource::TextureView(outputs[0])),
                    entry(7, wgpu::BindingResource::TextureView(outputs[1])),
                    entry(8, wgpu::BindingResource::TextureView(outputs[2])),
                    entry(9, floats.buffer.as_entire_binding()),
                    entry(10, wgpu::BindingResource::TextureView(&height_out)),
                    entry(11, wgpu::BindingResource::TextureView(&height_in)),
                    entry(12, wgpu::BindingResource::TextureView(&baked_normal)),
                    entry(13, wgpu::BindingResource::TextureView(&attr_c)),
                    entry(14, gpu.rasters.pages.as_entire_binding()),
                    entry(15, gpu.cells.buffer.as_entire_binding()),
                    entry(16, fields.buffer.as_entire_binding()),
                    entry(17, self.ftable.as_entire_binding()),
                    entry(18, wgpu::BindingResource::TextureView(&islands)),
                    entry(19, wgpu::BindingResource::TextureView(&aprons)),
                    entry(20, gpu.seam_edges.buffer.as_entire_binding()),
                    entry(21, wgpu::BindingResource::TextureView(&tangents)),
                    entry(22, self.pictures.buffer.as_entire_binding()),
                    entry(23, wgpu::BindingResource::TextureView(&parts)),
                    entry(24, wgpu::BindingResource::TextureView(extras)),
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("composite"),
                timestamp_writes: None,
            });
            pass.set_pipeline(d.pipeline);
            pass.set_bind_group(0, &bind_group, &[(k as u64 * PARAMS_STRIDE) as u32]);
            pass.dispatch_workgroups(
                d.size[0].div_ceil(WORKGROUP).max(1),
                d.size[1].div_ceil(WORKGROUP).max(1),
                1,
            );
        }
        self.queue.submit([encoder.finish()]);
    }

    fn new_set(&self, size: (u32, u32), attrs: &SurfaceAttributes) -> GpuSet {
        let device = &self.device;
        let texture = |label, format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        GpuSet {
            size,
            map_generation: 0,
            cells: GrowBuffer::new(device, "udim cells"),
            attributes: None,
            attr_a: texture("surface position", wgpu::TextureFormat::Rg32Uint),
            attr_b: texture(
                "surface normal and mesh maps",
                wgpu::TextureFormat::Rgba16Float,
            ),
            // Unbaked sets hold one texel (every read of it gives the default ID).
            attr_c: sized_texture(device, "baked ids", wgpu::TextureFormat::Rgba8Unorm, (1, 1)),
            bounds: attrs.bounds_min.extend(attrs.model_size()).to_array(),
            ctx: GeneratorContext {
                bounds_min: attrs.bounds_min,
                bounds_max: attrs.bounds_max,
            },
            rasters: tiles::TileStore::new(device, size),
            heights: None,
            has_height: false,
            baked_normal: sized_texture(
                device,
                "baked normal",
                wgpu::TextureFormat::R32Uint,
                (1, 1),
            ),
            has_baked_normal: false,
            shade: 0.0,
            ops: GrowBuffer::new(device, "composite ops"),
            perms: GrowBuffer::new(device, "composite permutations"),
            op_count: 0,
            shape: Shape::PLAIN,
            extras: [u32::MAX; ExtraMap::COUNT],
            reach: 0,
            fields: Vec::new(),
            work: 0,
            guides: 0,
            islands: None,
            aprons: None,
            seam_edges: GrowBuffer::new(device, "seam edges"),
            seams: None,
            tangents: None,
            parts: None,
            texture_ctx: cadmium_painting::TextureContext {
                bounds_min: attrs.bounds_min,
                bounds_max: attrs.bounds_max,
                tile: [size.0, size.1],
                texel_world: 1.0,
            },
            images: Default::default(),
            pictures: Default::default(),
            tile_side: size.0,
            pos_bounds: (
                attrs.bounds_min.extend(0.0).to_array(),
                attrs.bounds_max.extend(0.0).to_array(),
            ),
            preview_ops: GrowBuffer::new(device, "preview ops"),
            weighing: None,
            below_ops: GrowBuffer::new(device, "below ops"),
            below_perms: GrowBuffer::new(device, "below permutations"),
            preview_perms: GrowBuffer::new(device, "preview permutations"),
            preview: None,
            thumbnails: HashMap::new(),
            brush: None,
            history: undo::History::new(budget_tiles(self.checkpoint_budget)),
            replayed: DirtyRect::EMPTY,
            rebuilt: true,
            used: 0,
            resting: false,
        }
    }
}

/// A uniform buffer for the parameter blocks of `bytes / PARAMS_STRIDE` passes.
fn params_buffer(device: &wgpu::Device, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("composite params"),
        size: bytes,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// A sampled 2D texture (also a copy destination) of `size`.
fn sized_texture(
    device: &wgpu::Device,
    label: &str,
    format: wgpu::TextureFormat,
    size: (u32, u32),
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

/// Replaces `t` with a texture of the same format and `size` unless it already is that size.
fn resize(device: &wgpu::Device, t: &mut wgpu::Texture, size: (u32, u32)) {
    if (t.width(), t.height()) != size {
        *t = sized_texture(device, "surface data", t.format(), size);
    }
}

fn budget_tiles(bytes: u64) -> u32 {
    (bytes / tiles::TILE_BYTES).min(u32::MAX as u64) as u32
}

fn full((w, h): (u32, u32)) -> DirtyRect {
    DirtyRect {
        x0: 0,
        y0: 0,
        x1: w,
        y1: h,
    }
}

/// Copies the first `size` bytes of `src` back to the CPU. Blocks.
pub(crate) fn read_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    size: u64,
) -> Option<Vec<u8>> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("readback"),
    });
    encoder.copy_buffer_to_buffer(src, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
    rx.recv().ok()?.ok()?;
    let data = slice.get_mapped_range().ok()?.to_vec();
    staging.unmap();
    Some(data)
}

type PipelineKey = (Entry, Shape);

/// Program pipelines by (entry, group-stack size), each compiled once: in the background, or by who
/// needs it first.
#[derive(Debug, Clone, Default)]
struct PipelineCache(std::sync::Arc<std::sync::Mutex<HashMap<PipelineKey, PipelineSlot>>>);

type PipelineSlot = std::sync::Arc<std::sync::OnceLock<wgpu::ComputePipeline>>;

impl PipelineCache {
    fn get_or_make(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        key: PipelineKey,
    ) -> wgpu::ComputePipeline {
        let slot = {
            let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
            all.entry(key).or_default().clone()
        };
        slot.get_or_init(|| create_entry(device, layout, key.0, key.1))
            .clone()
    }

    fn has(&self, key: PipelineKey) -> bool {
        let all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        all.get(&key).is_some_and(|slot| slot.get().is_some())
    }
}

/// Something to compile in the background.
#[derive(Debug, Clone, Copy)]
enum Task {
    Program(PipelineKey),
    Brush,
    Lay,
}

/// How far compiling in the background is.
#[derive(Debug, Default)]
struct Preparing {
    begun: std::sync::atomic::AtomicUsize,
    done: std::sync::atomic::AtomicUsize,
    total: usize,
}

struct Done<'a>(&'a Preparing);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        self.0.done.fetch_add(1, SeqCst);
    }
}

fn create_entry(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    entry: Entry,
    shape: Shape,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry.name()),
        layout: Some(layout),
        module: &shader_module(device, shape),
        entry_point: Some(entry.name()),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// The compositor shader for programs of `shape`: with its group stack sized for their depth, and
/// all channels if they need them.
fn shader_source(shape: Shape) -> String {
    let mut source = SHADER_SOURCE.replace(
        "const MAX_DEPTH: u32 = 16u;",
        &format!("const MAX_DEPTH: u32 = {}u;", shape.depth),
    );
    debug_assert!(source != SHADER_SOURCE || shape.depth == 16);
    if shape.graphs {
        source = source.replace("// GRAPHS: ", "");
        source.push_str(GRAPH_SOURCE);
    }
    if shape.weights {
        source = source.replace("// WEIGHTS: ", "");
    }
    if shape.channels == Channel::STANDARD {
        return source;
    }
    let more = format!("const CHANNELS: u32 = {}u;", shape.channels);
    source.replace("const CHANNELS: u32 = 8u;", &more)
}

fn shader_module(device: &wgpu::Device, shape: Shape) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("composite.wgsl"),
        source: wgpu::ShaderSource::Wgsl(shader_source(shape).into()),
    })
}

/// The texture of the weights of a Texture Set's tiled materials, for [`Targets::weights`].
pub fn weights_texture(device: &wgpu::Device, size: (u32, u32)) -> wgpu::Texture {
    extras_texture(device, "weights", size, MAX_TILED as u32 / 4)
}

/// The texture of `layers` [`ExtraMap`]s of a Texture Set, for [`Targets::extras`]: its colours can
/// be read through an sRGB view.
pub fn extras_texture(
    device: &wgpu::Device,
    label: &str,
    (width, height): (u32, u32),
    layers: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: MAP_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
    })
}

/// All layers of a texture, to be written.
fn layers_view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
        ..Default::default()
    })
}

/// An `Rgba8Unorm` texture usable as a compositor output and for display.
pub fn map_texture(device: &wgpu::Device, label: &str, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: MAP_FORMAT,
        // Render-attachment use lets UI toolkits that import wgpu textures show it.
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

fn storage_view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&wgpu::TextureViewDescriptor {
        format: Some(MAP_FORMAT),
        ..Default::default()
    })
}

fn clip(r: DirtyRect, (w, h): (u32, u32)) -> DirtyRect {
    DirtyRect {
        x0: r.x0.min(w),
        y0: r.y0.min(h),
        x1: r.x1.min(w),
        y1: r.y1.min(h),
    }
}

/// Octahedral encoding of a unit vector into `[-1, 1]^2` (decoded by `oct_decode` in the shader).
pub fn oct_encode(n: Vec3) -> Vec2 {
    let n = n / (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-20);
    let sign = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
    if n.z >= 0.0 {
        Vec2::new(n.x, n.y)
    } else {
        Vec2::new((1.0 - n.y.abs()) * sign(n.x), (1.0 - n.x.abs()) * sign(n.y))
    }
}

/// Texels uploaded per band: large textures go up in bands so staging memory stays small.
const UPLOAD_BAND_TEXELS: usize = 1 << 21;

/// Submits pending queue writes and waits for them, releasing their staging memory.
pub(crate) fn flush_writes(device: &wgpu::Device, queue: &wgpu::Queue) {
    queue.submit([]);
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
}

fn upload_attributes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    gpu: &mut GpuSet,
    attrs: &SurfaceAttributes,
    baked: Option<&BakedMaps>,
) {
    // Positions go up as 16-bit fractions of a box: the baked maps' own, else the surface's.
    let (lo, hi) = baked.map_or((attrs.bounds_min, attrs.bounds_max), |m| m.bounds);
    gpu.pos_bounds = (lo.extend(0.0).to_array(), hi.extend(0.0).to_array());
    // Baked ID colours need a full map; without, one texel holds the default.
    if baked.is_some() {
        resize(device, &mut gpu.attr_c, gpu.size);
    } else {
        resize(device, &mut gpu.attr_c, (1, 1));
        write_texture(queue, &gpu.attr_c, 0, (0, 0, 1, 1), &[0, 0, 0, 255], 4);
    }
    resize(device, &mut gpu.attr_a, gpu.size);
    resize(device, &mut gpu.attr_b, gpu.size);
    let (w, h) = gpu.size;
    let rows = (UPLOAD_BAND_TEXELS / w.max(1) as usize).clamp(1, h.max(1) as usize) as u32;
    let f16 = |x: f32| half::f16::from_f32(x).to_bits();
    let mut a: Vec<u32> = Vec::new();
    let mut b: Vec<u16> = Vec::new();
    let mut ids: Vec<[u8; 4]> = Vec::new();
    let mut y = 0;
    while y < h {
        let band = rows.min(h - y);
        let texels = (y * w) as usize..((y + band) * w) as usize;
        a.clear();
        b.clear();
        ids.clear();
        for i in texels.clone() {
            // Baked maps carry the high poly's detail (and equal the attributes without one).
            // Packed: x | y << 16; z | thickness (15 bits) << 16 | on-surface << 31.
            if attrs.valid[i] {
                let q = baked.map_or_else(|| attrs.encoded_position(i), |m| m.position[i]);
                let thickness = baked.map_or(32767, |m| (m.thickness[i] >> 1) as u32);
                a.extend([
                    q[0] as u32 | (q[1] as u32) << 16,
                    q[2] as u32 | thickness << 16 | 1 << 31,
                ]);
            } else {
                a.extend([0, 0]);
            }
            let o = oct_encode(baked.map_or(attrs.normal(i), |m| m.world_normal_at(i)));
            b.extend([
                f16(o.x),
                f16(o.y),
                f16(baked.map_or(1.0, |m| m.ao_at(i))),
                f16(baked.map_or(0.5, |m| m.curvature_at(i))),
            ]);
        }
        if let Some(m) = baked {
            ids.extend_from_slice(&m.id[texels]);
        }
        let region = (0, y, w, band);
        write_texture(queue, &gpu.attr_a, 0, region, bytemuck::cast_slice(&a), 8);
        write_texture(queue, &gpu.attr_b, 0, region, bytemuck::cast_slice(&b), 8);
        if baked.is_some() {
            write_texture(queue, &gpu.attr_c, 0, region, bytemuck::cast_slice(&ids), 4);
        }
        if h > rows {
            flush_writes(device, queue);
        }
        y += band;
    }
}

fn write_texture(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    layer: u32,
    (x, y, w, h): (u32, u32, u32, u32),
    bytes: &[u8],
    bytes_per_texel: u32,
) {
    if w == 0 || h == 0 {
        return;
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d { x, y, z: layer },
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * bytes_per_texel),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
}

/// Reads layer `layer` of a texture back as tightly packed texels of `bytes_per_texel` bytes.
/// Blocks until the GPU finishes.
pub(crate) fn read_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    layer: u32,
    bytes_per_texel: u32,
) -> Option<Vec<u8>> {
    let (w, h) = (texture.width(), texture.height());
    let unpadded = w * bytes_per_texel;
    let padded =
        unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (padded * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("readback"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
    rx.recv().ok()?.ok()?;
    let data = slice.get_mapped_range().ok()?;
    let mut out = Vec::with_capacity((unpadded * h) as usize);
    for row in data.chunks(padded as usize) {
        out.extend_from_slice(&row[..unpadded as usize]);
    }
    drop(data);
    buffer.unmap();
    Some(out)
}

/// Reads an `Rgba8Unorm` texture back as tightly packed RGBA8. Blocks until the GPU finishes;
/// for tests, export and snapshots, not per-frame use.
pub fn read_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
) -> Option<Vec<u8>> {
    read_texture(device, queue, texture, 0, 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaders_are_valid_and_bound_each_threads_work() {
        // Checked on the CPU (naga), with no GPU work: every compute shader of the crate.
        let variant = |channels, graphs| {
            shader_source(Shape {
                depth: 16,
                channels,
                graphs,
                weights: false,
            })
        };
        let weights = shader_source(Shape {
            depth: 4,
            channels: Channel::ALL.len(),
            graphs: true,
            weights: true,
        });
        assert!(!weights.contains("// WEIGHTS: "));
        assert!(weights.contains(&format!("const TILED: u32 = {MAX_TILED}u;")));
        assert_eq!(variant(Channel::STANDARD, false), SHADER_SOURCE);
        let (wide, all) = (
            variant(Channel::SURFACE, false),
            variant(Channel::ALL.len(), false),
        );
        assert!(wide != SHADER_SOURCE && all != wide);
        let graphs = variant(Channel::STANDARD, true);
        let all_graphs = variant(Channel::ALL.len(), true);
        for (name, source) in [
            ("composite.wgsl", SHADER_SOURCE),
            ("composite.wgsl, the surface's channels", &wide),
            ("composite.wgsl, all channels", &all),
            ("composite.wgsl with weights", &weights),
            ("composite.wgsl with graph.wgsl", &graphs),
            ("composite.wgsl with graph.wgsl, all channels", &all_graphs),
            ("brush.wgsl", brush::BRUSH_SHADER),
            ("bake.wgsl", bake::BAKE_SHADER),
            ("lay.wgsl", laid::LAY_SHADER),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
        // What they know of channels is what the CPU knows.
        let colors: u32 = Channel::ALL
            .iter()
            .filter(|c| c.is_color())
            .map(|c| 1 << c.index())
            .sum();
        for source in [SHADER_SOURCE, brush::BRUSH_SHADER] {
            assert!(source.contains(&format!("const COLORS: u32 = {colors:#x}u;")));
        }
        assert!(brush::BRUSH_SHADER.contains(&format!(
            "const STROKE_CHANNELS: u32 = {}u;",
            Channel::ALL.len()
        )));
        for (name, c) in [
            ("BASE", Channel::BaseColor),
            ("METALLIC", Channel::Metallic),
            ("ROUGHNESS", Channel::Roughness),
            ("NORMAL", Channel::Normal),
            ("HEIGHT", Channel::Height),
            ("AO", Channel::AmbientOcclusion),
            ("OPACITY", Channel::Opacity),
            ("EMISSIVE", Channel::Emissive),
            ("SPECULAR", Channel::SpecularLevel),
            ("SPECULAR_COLOR", Channel::SpecularColor),
            ("ANISOTROPY", Channel::Anisotropy),
            ("ANISOTROPY_ANGLE", Channel::AnisotropyAngle),
            ("COAT", Channel::Coat),
            ("COAT_COLOR", Channel::CoatColor),
            ("COAT_ROUGHNESS", Channel::CoatRoughness),
            ("FUZZ", Channel::Fuzz),
            ("FUZZ_COLOR", Channel::FuzzColor),
            ("FUZZ_ROUGHNESS", Channel::FuzzRoughness),
            ("SUBSURFACE", Channel::Subsurface),
            ("SUBSURFACE_COLOR", Channel::SubsurfaceColor),
            ("TRANSMISSION", Channel::Transmission),
            ("TRANSMISSION_COLOR", Channel::TransmissionColor),
            ("FILM", Channel::ThinFilm),
            ("FILM_THICKNESS", Channel::ThinFilmThickness),
        ] {
            let line = format!("const CH_{name}: u32 = {}u;", c.index());
            assert!(SHADER_SOURCE.contains(&line), "shader lacks `{line}`");
        }
        // The ops of graphs are those of `cadmium_graph`, and their lines are all there.
        for code in cadmium_graph::Code::ALL {
            let mut name = String::new();
            for c in format!("{code:?}").chars() {
                if c.is_uppercase() && !name.is_empty() {
                    name.push('_');
                }
                name.push(c.to_ascii_uppercase());
            }
            let line = format!("const G_{name}: u32 = {}u;", code as u32);
            assert!(GRAPH_SOURCE.contains(&line), "shader lacks `{line}`");
        }
        for line in [
            format!(
                "const MAX_REGISTERS: u32 = {}u;",
                cadmium_graph::MAX_REGISTERS
            ),
            format!("const MAX_TARGETS: u32 = {}u;", cadmium_graph::MAX_TARGETS),
            format!("const OP_GRAPH_BEGIN: u32 = {}u;", program::OP_GRAPH_BEGIN),
            format!("const OP_GRAPH_PLANE: u32 = {}u;", program::OP_GRAPH_PLANE),
            format!("const OP_GRAPH: u32 = {}u;", program::OP_GRAPH),
            format!("const OP_GRAPH_GIVE: u32 = {}u;", program::OP_GRAPH_GIVE),
        ] {
            assert!(GRAPH_SOURCE.contains(&line), "shader lacks `{line}`");
        }
        assert_eq!(SHADER_SOURCE.matches("// GRAPHS: ").count(), 7);
        assert!(!graphs.contains("// GRAPHS: "));
        // Noise and scattered shapes, which every variant would hold a copy of for each call, are
        // called from one place each; octaves, neighbours and stops are bounded.
        for call in [
            "= g_fractal(",
            "= g_scattered(",
            "= g_cells(",
            "+ w * pic_texel(",
        ] {
            assert_eq!(GRAPH_SOURCE.matches(call).count(), 1, "{call}");
        }
        assert!(GRAPH_SOURCE.contains("let n = clamp(octaves, 1, 8);"));
        assert!(GRAPH_SOURCE.contains("let n = clamp(count, 2u, 8u);"));
        brush::check_record_layouts(
            &wgpu::naga::front::wgsl::parse_str(brush::BRUSH_SHADER).expect("parsed above"),
        );
        // The per-thread loop bounds match the CPU reference's.
        for (name, value) in [
            ("MAX_CELL_SAMPLES", filter::MAX_CELL_SAMPLES as i32),
            ("MAX_REDUCE", filter::MAX_REDUCE as i32),
            ("HEIGHT_OCTAVES", filter::HEIGHT_OCTAVES as i32),
            ("MAX_FIELD_TAPS", filter::MAX_FIELD_TAPS),
        ] {
            let line = format!("const {name}: i32 = {value};");
            assert!(SHADER_SOURCE.contains(&line), "shader lacks `{line}`");
        }
        // A cell's records, and with them the program runs of one field-input thread
        // (MAX_CELL_SAMPLES^2 samples, one run for each record a sample counts for), are bounded
        // too: the shader's loops over records stop at RECORDS.
        assert_eq!(RECORDS, 2);
        assert_eq!(SHADER_SOURCE.matches("r < 2u; r = r + 1u").count(), 2);
        assert_eq!(SHADER_SOURCE.matches("rec < 2u; rec = rec + 1u").count(), 1);
        assert_eq!(
            SHADER_SOURCE.matches("part < 2u; part = part + 1u").count(),
            1
        );
        // (Its definition, one call in each of five passes, one for a graph's thumbnail and one for
        // the weights of tiled materials, and the field input's, in a loop over the texel's own
        // island and the one whose apron it is in.)
        assert_eq!(SHADER_SOURCE.matches("run_program(").count(), 9);
        let loops = |text: &str| SHADER_SOURCE.matches(text).count();
        assert_eq!(loops("side < 2; side = side + 1"), 1);
        // A mask's blur or warp evaluates the mask below it at 13 texels at most, from one place;
        // a picture is read on three planes at most.
        assert_eq!(loops("for (var k = 0u; k < 13u; k = k + 1u)"), 1);
        assert_eq!(loops("mask_prefix("), 2);
        assert_eq!(loops("for (var k = 0u; k < 3u; k = k + 1u)"), 1);
        // A reduce pass reads at most MAX_REDUCE^2 cells: its loops stop at `f`, which is
        // clamped to MAX_REDUCE.
        assert!(
            SHADER_SOURCE.contains("let f = min(i32(d.g / max(params.src.y, 1u)), MAX_REDUCE);")
        );
    }

    #[test]
    fn coarser_lattices_shrink_fields() {
        use crate::program::FieldInput;
        let field = |op, radius, read| Field {
            op,
            channels: 0b11,
            input: FieldInput::Value,
            radius,
            read,
        };
        // An emboss-like field read around, then a 10 % blur at 4K.
        let fields = [
            field(3, 0.0, FieldRead::Around(0.01)),
            field(9, 0.1, FieldRead::Interpolated),
        ];
        let texels = DirtyRect {
            x0: 1000,
            y0: 1000,
            x1: 1064,
            y1: 1064,
        };
        let (plans, scratch, total) = plan_fields(&fields, texels, (4096, 4096), 4096, 1);
        // The blur's input runs the program ~410 texels around the chunk: the earlier field
        // covers that, at full resolution; the blur itself sits on 48-texel cells.
        assert!(plans[0].size[0] > 64 + 2 * 400, "{:?}", plans[0]);
        assert_eq!(plans[1].g, 48);
        assert!(plans[1].size[0] < 40, "{:?}", plans[1]);
        // Its cells are averaged from 4-texel cells through 16-texel ones, which cover the same
        // texels and live in the scratch area, one after the other.
        let blur = &plans[1];
        assert_eq!(blur.lower_count, 2);
        assert_eq!(plans[0].lower_count, 0);
        let (fine, mid) = (blur.lower[0], blur.lower[1]);
        assert_eq!((fine.g, mid.g), (4, 16));
        assert_eq!(fine.origin, [blur.origin[0] * 12, blur.origin[1] * 12]);
        assert_eq!(fine.size, [blur.size[0] * 12, blur.size[1] * 12]);
        assert_eq!(mid.size, [blur.size[0] * 3, blur.size[1] * 3]);
        assert_eq!(fine.base, scratch);
        assert_eq!(mid.base, scratch + fine.size[0] * fine.size[1] * blur.slots);
        assert!(
            total
                >= u64::from(scratch)
                    + u64::from(
                        (fine.size[0] * fine.size[1] + mid.size[0] * mid.size[1]) * blur.slots
                    )
        );
        assert_eq!(
            plans[1].base,
            plans[0].base + plans[0].size[0] * plans[0].size[1] * 3 * RECORDS
        );
        // Both take in the aprons of islands as far as they read past a border.
        assert!(
            plans[0].apron > 41.0 && plans[0].apron < 60.0,
            "{:?}",
            plans[0]
        );
        assert!(plans[1].apron > 410.0, "{:?}", plans[1]);
        assert!(u64::from(scratch) < total);
        let (_, _, coarse) = plan_fields(&fields, texels, (4096, 4096), 4096, 8);
        assert!(coarse * 10 < total, "{coarse} vs {total}");
    }

    #[test]
    fn octahedral_round_trip() {
        for n in [
            Vec3::X,
            -Vec3::Y,
            Vec3::Z,
            -Vec3::Z,
            Vec3::new(0.3, -0.5, -0.8).normalize(),
            Vec3::new(-0.7, 0.1, 0.2).normalize(),
        ] {
            let e = oct_encode(n);
            // Decode as the shader does.
            let mut d = Vec3::new(e.x, e.y, 1.0 - e.x.abs() - e.y.abs());
            let t = (-d.z).max(0.0);
            d.x += if d.x >= 0.0 { -t } else { t };
            d.y += if d.y >= 0.0 { -t } else { t };
            assert!((d.normalize() - n).length() < 1e-5, "{n} -> {e} -> {d}");
        }
    }
}
