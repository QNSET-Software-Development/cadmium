//! GPU brush: applies stroke dabs to paint rasters held in the compositor's tile pool.
//!
//! Dab spacing and the per-dab triangle query run on the CPU, through the same code as the CPU
//! reference ([`DabQueue`], [`StrokeSetup::triangles`]); the per-texel work runs in
//! `shaders/compute/brush.wgsl`, including the screen-space tools' surface lookups (a BVH ray
//! cast on the GPU). Results match `rasterize_strokes` to half-float precision.
//!
//! A stroke gives every tile it reaches a slot: the tile's pre-stroke value is copied aside
//! (every dab blends against it), and its working data (strength, winner, coverage) lives in
//! the slot. When the stroke ends, the copies become its checkpoint ([`crate::undo`]).

use crate::tiles::{NONE, SliceKey, TILE, TILE_TEXELS, TileStore};
use crate::undo::Checkpoint;
use crate::{GpuCompositor, GpuSet, GrowBuffer};
use bytemuck::{Pod, Zeroable};
use cadmium_document::LayerId;
use cadmium_document::TextureSet;
use cadmium_material::Channel;
use cadmium_mesh::{Bvh, SurfaceMesh};
use cadmium_painting::{
    ALPHA_SIZE, AlphaImage, BLUR_TAPS, BrushAlpha, Dab, DabQueue, DirtyRect, HiddenParts,
    MAX_SHAPES, PaintTarget, Placement, ResourceId, RgbaImage, Stroke, StrokeSetup, TexelMap, Tool,
    blur_tap, srgb_lut,
};
use glam::Vec3;
use std::collections::HashMap;

pub const BRUSH_SHADER: &str = include_str!("../../../shaders/compute/brush.wgsl");
const WORKGROUP: u32 = 64;
const MAX_STROKE_CHANNELS: usize = Channel::ALL.len();

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DabRecord {
    center: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    travel: [f32; 4],
    travel_view: [f32; 4],
    tri_begin: u32,
    tri_count: u32,
    total: u32,
    /// Layer of the dab's stamp shape (`u32::MAX`: round).
    alpha: u32,
    /// What it deposits into each stroke channel; `w` = 1 where dabs differ in it.
    values: [[f32; 4]; MAX_STROKE_CHANNELS],
}

/// The stack below a raster, for strokes that read it: the stack and its signature
/// (`SetEvaluator::below_signature`), which tells whether the raster's stroke checkpoints were
/// painted over the same stack (and so still undo correctly).
#[derive(Debug, Clone, Copy)]
pub struct Below<'a> {
    pub set: &'a TextureSet,
    pub signature: u64,
}

/// What the facing test of a dab's triangle needs (`DabTri` in brush.wgsl): the corners and
/// their normals; `a.w, b.w, c.w` hold the direction to the viewer, `na.w` the cosine limit.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DabTri {
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
    na: [f32; 4],
    nb: [f32; 4],
    nc: [f32; 4],
}

/// An image in the pool: first word, width, height, channel code + 1 (0 = none).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
struct ImageRef {
    offset: u32,
    width: u32,
    height: u32,
    channel: u32,
}

// Flags (see `Stroke.flags` in brush.wgsl).
const POSITIONAL: u32 = 1;
const HAS_VIEW: u32 = 2;
const STENCIL: u32 = 4;
const STENCIL_INVERT: u32 = 8;
const STENCIL_TILE: u32 = 16;
const PROJECTION_TILE: u32 = 32;
const SAMPLE_BELOW: u32 = 64;
const UV_SPACE: u32 = 128;
const OCCLUSION: u32 = 256;
const PROJECTION_BRUSH: u32 = 512;
const TEXTURE_MASK: u32 = 1024;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct StrokeRecord {
    width: u32,
    height: u32,
    tool: u32,
    channel_count: u32,
    grain: u32,
    flags: u32,
    material: u32,
    projection_alpha: u32,
    hardness: f32,
    opacity: f32,
    blur_radius: f32,
    aspect: f32,
    clone_offset: [f32; 4],
    view_proj: [f32; 16],
    inverse: [f32; 16],
    slices: [u32; MAX_STROKE_CHANNELS],
    projected: [ImageRef; MAX_STROKE_CHANNELS],
    projection: [f32; 4],
    stencil: ImageRef,
    stencil_placement: [f32; 4],
    /// The stroke's mask over the texture (with the flag `TEXTURE_MASK`).
    mask: ImageRef,
    taps: [[f32; 4]; BLUR_TAPS],
    /// Layer of the below texture holding each stroke channel (`u32::MAX`: none).
    below_layers: [u32; MAX_STROKE_CHANNELS],
    /// UV-space view units per world unit, side of the grain's repeat (world units), depth of
    /// the grain.
    misc: [f32; 4],
    /// Tiles across the texture, tiles per slice, first word of the stroke slot table in
    /// `tables`, words of working data per slot.
    tiling: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuSample {
    position: [f32; 3],
    texel: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuNode {
    min: [f32; 3],
    start: u32,
    max: [f32; 3],
    count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuPrim {
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
    uv01: [f32; 4],
    uv2: [f32; 4],
}

/// The records above lie in memory as the shader reads them: the same size, and the members
/// after the last change at the same places.
#[cfg(test)]
pub(crate) fn check_record_layouts(module: &wgpu::naga::Module) {
    let layout = |name: &str| {
        let (_, ty) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("brush.wgsl has no struct {name}"));
        let wgpu::naga::TypeInner::Struct { members, span } = &ty.inner else {
            panic!("{name} is not a struct");
        };
        let offsets: HashMap<String, usize> = members
            .iter()
            .filter_map(|m| Some((m.name.clone()?, m.offset as usize)))
            .collect();
        (*span as usize, offsets)
    };
    let (span, at) = layout("Dab");
    assert_eq!(span, std::mem::size_of::<DabRecord>());
    assert_eq!(
        at["travel_view"],
        std::mem::offset_of!(DabRecord, travel_view)
    );
    assert_eq!(at["alpha"], std::mem::offset_of!(DabRecord, alpha));
    assert_eq!(at["values"], std::mem::offset_of!(DabRecord, values));
    // Records are bound one by one, at the next stride the device takes: three of the usual ones.
    assert!(
        span <= 768,
        "a dab's record outgrows three of the usual uniform alignments: {span}"
    );
    let (span, at) = layout("Stroke");
    assert_eq!(span, std::mem::size_of::<StrokeRecord>());
    for (name, offset) in [
        ("grain", std::mem::offset_of!(StrokeRecord, grain)),
        ("hardness", std::mem::offset_of!(StrokeRecord, hardness)),
        ("view_proj", std::mem::offset_of!(StrokeRecord, view_proj)),
        ("slices", std::mem::offset_of!(StrokeRecord, slices)),
        ("projected", std::mem::offset_of!(StrokeRecord, projected)),
        ("stencil", std::mem::offset_of!(StrokeRecord, stencil)),
        ("mask", std::mem::offset_of!(StrokeRecord, mask)),
        ("taps", std::mem::offset_of!(StrokeRecord, taps)),
        (
            "below_layers",
            std::mem::offset_of!(StrokeRecord, below_layers),
        ),
        ("misc", std::mem::offset_of!(StrokeRecord, misc)),
        ("tiling", std::mem::offset_of!(StrokeRecord, tiling)),
    ] {
        assert_eq!(at[name], offset, "Stroke.{name}");
    }
    let (span, _) = layout("DabTri");
    assert_eq!(span, std::mem::size_of::<DabTri>());
}

fn tool_code(tool: Tool) -> u32 {
    match tool {
        Tool::Paint => 0,
        Tool::Erase => 1,
        Tool::Smudge => 2,
        Tool::Clone => 3,
        Tool::Blur => 4,
    }
}

fn placement_record(p: &Placement) -> [f32; 4] {
    [
        p.center[0],
        p.center[1],
        p.scale,
        p.rotation_deg.to_radians(),
    ]
}

/// Pipelines shared by every Texture Set.
#[derive(Debug)]
pub(crate) struct BrushPipelines {
    layout: wgpu::BindGroupLayout,
    splat: wgpu::ComputePipeline,
    pick: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    apply: wgpu::ComputePipeline,
    copy: wgpu::ComputePipeline,
}

impl BrushPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("brush.wgsl"),
            source: wgpu::ShaderSource::Wgsl(BRUSH_SHADER.into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let buffer = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let array = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("brush"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<DabRecord>() as u64
                        ),
                    },
                ),
                entry(1, buffer(storage(true))),
                entry(2, buffer(storage(true))),
                entry(3, buffer(storage(false))),
                entry(4, buffer(storage(false))),
                entry(5, buffer(storage(true))),
                entry(6, buffer(storage(true))),
                entry(7, buffer(wgpu::BufferBindingType::Uniform)),
                entry(8, array),
                entry(9, buffer(storage(true))),
                entry(10, buffer(storage(true))),
                entry(11, buffer(storage(true))),
                entry(12, array),
                entry(13, buffer(storage(true))),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("brush"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        BrushPipelines {
            splat: pipeline("cs_splat"),
            pick: pipeline("cs_pick"),
            gather: pipeline("cs_gather"),
            apply: pipeline("cs_apply"),
            copy: pipeline("cs_copy"),
            layout,
        }
    }
}

/// Per-Texture-Set brush state, created on the first stroke.
#[derive(Debug)]
pub(crate) struct BrushState {
    samples: SamplePages,
    /// The tiles each triangle's samples fall in, with those samples and their bounds: triangle
    /// `t`'s are `tile_boxes[tri_tiles[t]..tri_tiles[t + 1]]`. A dab needs the tiles whose box
    /// meets its sphere.
    tri_tiles: Vec<u32>,
    tile_boxes: Vec<TileBox>,
    /// Words: one bit per texel on this Texture Set's surface (interior or gutter); then the
    /// active stroke's slot of every tile ([`NONE`]: untouched); then, per slot and stroke
    /// channel, the pool tile holding the tile's pre-stroke value ([`NONE`]: it had none).
    tables: wgpu::Buffer,
    valid_words: u32,
    /// Working data of the active stroke, `stride` words per slot (see `work` in brush.wgsl).
    work: wgpu::Buffer,
    dab_tris: GrowBuffer,
    /// The facing data of each `dab_tris` entry ([`DabTri`]).
    dab_facing: GrowBuffer,
    dabs: wgpu::Buffer,
    stroke: wgpu::Buffer,
    active: Option<ActiveStroke>,
    /// The stack below the painted raster, one `Rgba32Float` layer per channel.
    below: wgpu::Texture,
    /// Channels `below` holds, while a replay may reuse it for several strokes.
    below_held: Option<Vec<Channel>>,
}

/// Where some of a triangle's samples lie: in tile `tile`, within `min..max`. They are
/// `start..end` of the map's samples.
#[derive(Debug, Clone, Copy)]
struct TileBox {
    tile: u32,
    start: u32,
    end: u32,
    min: glam::Vec3,
    max: glam::Vec3,
}

impl TileBox {
    /// Whether a sample inside could be within `radius` of `center`.
    fn meets(&self, center: glam::Vec3, radius: f32) -> bool {
        let d = center.clamp(self.min, self.max) - center;
        // Slightly generous: the GPU's own test decides per sample.
        d.length_squared() <= radius * radius * 1.0001 + 1e-12
    }
}

/// The stroke being painted: which tiles it touched and what they held before.
#[derive(Debug)]
struct ActiveStroke {
    setup: StrokeSetup,
    /// Alpha layer of each of the brush's shapes (`u32::MAX`: round).
    shapes: [u32; MAX_SHAPES],
    raster: LayerId,
    /// Slice of each stroke channel.
    slices: Vec<u32>,
    /// Slices this stroke created.
    created: Vec<SliceKey>,
    /// Slot of every tile ([`NONE`]: untouched), and the tile of every slot.
    slot_of: Vec<u32>,
    slots: Vec<u32>,
    /// Per slot, [`MAX_STROKE_CHANNELS`] entries: the pool tile holding the channel's
    /// pre-stroke value ([`NONE`]: none).
    before: Vec<u32>,
    /// Words of working data per slot.
    stride: u32,
    /// The tile pool is full: further dabs are dropped.
    full: bool,
}

/// Working data of strokes that stays on the graphics card between them (3 words for every texel
/// a stroke touches: a few 2048^2 areas).
const KEPT_WORK_BYTES: u64 = 128 << 20;

/// Working data for a stroke to begin with (64 tiles).
const FIRST_WORK_BYTES: u64 = 64 * 3 * TILE_TEXELS as u64 * 4;

/// Samples per page of [`SamplePages`] (256 KB).
const SAMPLE_PAGE: u32 = 1 << 14;

/// Pages of samples that stay on the graphics card between strokes (256 MB): what one 4096^2
/// texture has altogether.
const RESIDENT_PAGES: usize = 1 << 10;

/// The samples of the texel map the brush has been near: the map's list in pages, of which the
/// graphics card holds those that were used last. (An 8192^2 texture has a gigabyte of them.)
#[derive(Debug)]
struct SamplePages {
    buffer: wgpu::Buffer,
    /// Where each page of the map's samples is, by its number.
    held: HashMap<u32, usize>,
    /// The page in each place, and when it was last used.
    places: Vec<(u32, u64)>,
    /// Counts the batches of dabs.
    now: u64,
}

impl SamplePages {
    fn new(device: &wgpu::Device) -> Self {
        SamplePages {
            buffer: Self::buffer(device, 4),
            held: HashMap::new(),
            places: Vec::new(),
            now: 0,
        }
    }

    fn page_bytes() -> u64 {
        u64::from(SAMPLE_PAGE) * std::mem::size_of::<GpuSample>() as u64
    }

    fn buffer(device: &wgpu::Device, pages: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("brush samples"),
            size: pages as u64 * Self::page_bytes(),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn capacity(&self) -> usize {
        (self.buffer.size() / Self::page_bytes()) as usize
    }

    /// Brings the pages `wanted` (each once) to the card, in place of those used longest ago.
    fn ensure(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        map: &TexelMap,
        wanted: &[u32],
    ) {
        self.now += 1;
        let missing = wanted.iter().filter(|p| !self.held.contains_key(p)).count();
        let all = map.samples();
        let most = all.len().div_ceil(SAMPLE_PAGE as usize).max(1);
        let needed = (self.places.len() + missing).min(RESIDENT_PAGES.max(wanted.len()));
        if needed > self.capacity() {
            let pages = needed.next_power_of_two().min(most.max(needed));
            let grown = Self::buffer(device, pages);
            if !self.places.is_empty() {
                let used = self.places.len() as u64 * Self::page_bytes();
                let mut encoder = device.create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(&self.buffer, 0, &grown, 0, used);
                queue.submit([encoder.finish()]);
            }
            self.buffer = grown;
        }
        for &page in wanted {
            if let Some(&place) = self.held.get(&page) {
                self.places[place].1 = self.now;
            }
        }
        let mut free: Vec<usize> = Vec::new();
        if missing > self.capacity() - self.places.len() {
            // (Of this batch none is put away: they are the ones used now.)
            free = (0..self.places.len())
                .filter(|&k| self.places[k].1 < self.now)
                .collect();
            free.sort_unstable_by_key(|&k| std::cmp::Reverse(self.places[k].1));
        }
        let mut data: Vec<GpuSample> = Vec::with_capacity(SAMPLE_PAGE as usize);
        let mut written = 0;
        for &page in wanted {
            if self.held.contains_key(&page) {
                continue;
            }
            let place = if self.places.len() < self.capacity() {
                self.places.push((page, self.now));
                self.places.len() - 1
            } else {
                let Some(place) = free.pop() else {
                    debug_assert!(false, "room was made for every page");
                    return;
                };
                self.held.remove(&self.places[place].0);
                self.places[place] = (page, self.now);
                place
            };
            self.held.insert(page, place);
            let start = page as usize * SAMPLE_PAGE as usize;
            data.clear();
            data.extend(
                all[start..(start + SAMPLE_PAGE as usize).min(all.len())]
                    .iter()
                    .map(|s| GpuSample {
                        position: s.position.to_array(),
                        texel: s.texel,
                    }),
            );
            queue.write_buffer(
                &self.buffer,
                place as u64 * Self::page_bytes(),
                bytemuck::cast_slice(&data),
            );
            // (So that filling a large texture needs little staging memory.)
            written += 1;
            if written % 64 == 0 {
                crate::flush_writes(device, queue);
            }
        }
    }

    /// Where sample `index` of the map is; its page is there.
    fn place_of(&self, index: u32) -> u32 {
        let place = self.held.get(&(index / SAMPLE_PAGE)).copied();
        debug_assert!(place.is_some(), "the page was brought");
        place.unwrap_or(0) as u32 * SAMPLE_PAGE + index % SAMPLE_PAGE
    }

    /// Gives back what one large fill needed beyond what is kept.
    fn shrink(&mut self, device: &wgpu::Device) {
        if self.capacity() > RESIDENT_PAGES {
            *self = SamplePages {
                now: self.now,
                ..Self::new(device)
            };
        }
    }
}

impl BrushState {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue, map: &TexelMap) -> Self {
        let width = map.width();
        let tiles_x = width.div_ceil(TILE);
        let mut tri_tiles = Vec::with_capacity(map.triangle_count() + 1);
        let mut tile_boxes: Vec<TileBox> = Vec::new();
        let mut at = 0;
        for t in 0..map.triangle_count() as u32 {
            tri_tiles.push(tile_boxes.len() as u32);
            let first = tile_boxes.len();
            for s in map.samples_of(t) {
                let tile = (s.texel / width / TILE) * tiles_x + (s.texel % width) / TILE;
                match tile_boxes[first..].last_mut() {
                    Some(b) if b.tile == tile => {
                        b.min = b.min.min(s.position);
                        b.max = b.max.max(s.position);
                        b.end = at + 1;
                    }
                    _ => tile_boxes.push(TileBox {
                        tile,
                        start: at,
                        end: at + 1,
                        min: s.position,
                        max: s.position,
                    }),
                }
                at += 1;
            }
        }
        tri_tiles.push(tile_boxes.len() as u32);
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let valid_words = map.texel_count().div_ceil(32);
        let per_slice = (map.width().div_ceil(TILE) * map.height().div_ceil(TILE)) as usize;
        let mut words = vec![NONE; valid_words + per_slice * (1 + MAX_STROKE_CHANNELS)];
        words[..valid_words].fill(0);
        for (t, state) in map.states().iter().enumerate() {
            if *state != cadmium_painting::TexelState::Empty {
                words[t / 32] |= 1 << (t % 32);
            }
        }
        let tables = buffer("brush tables", words.len() as u64 * 4, storage);
        queue.write_buffer(&tables, 0, bytemuck::cast_slice(&words));
        BrushState {
            samples: SamplePages::new(device),
            tri_tiles,
            tile_boxes,
            tables,
            valid_words: valid_words as u32,
            work: work_buffer(device, FIRST_WORK_BYTES),
            dab_tris: GrowBuffer::new(device, "dab triangles"),
            dab_facing: GrowBuffer::new(device, "dab triangle facing"),
            dabs: buffer(
                "dabs",
                256,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            stroke: buffer(
                "stroke",
                std::mem::size_of::<StrokeRecord>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            active: None,
            below: below_texture(device, (1, 1), 1),
            below_held: None,
        }
    }

    /// Makes the below texture `size` with at least `layers` layers.
    pub(crate) fn ensure_below(&mut self, device: &wgpu::Device, size: (u32, u32), layers: u32) {
        let t = &self.below;
        if (t.width(), t.height()) != size || t.depth_or_array_layers() < layers {
            self.below = below_texture(device, size, layers);
        }
    }

    pub(crate) fn below_texture(&self) -> &wgpu::Texture {
        &self.below
    }

    /// GPU bytes held (besides the below texture, which only strokes sampling all layers use).
    pub(crate) fn bytes(&self) -> u64 {
        self.samples.buffer.size() + self.tables.size() + self.work.size() + self.below_bytes()
    }

    /// Gives back what a stroke needed beyond what is kept ready for the next one: samples and
    /// working data of a large fill, the stack below that a stroke read.
    fn trim(&mut self, device: &wgpu::Device) {
        self.samples.shrink(device);
        if self.work.size() > KEPT_WORK_BYTES {
            self.work = work_buffer(device, KEPT_WORK_BYTES);
        }
        if self.below_held.is_none() && self.below.width() > 1 {
            self.below = below_texture(device, (1, 1), 1);
        }
    }

    /// Whether a stroke is being painted.
    pub(crate) fn painting(&self) -> bool {
        self.active.is_some()
    }

    /// Gives back all that the next stroke brings again.
    pub(crate) fn rest(&mut self, device: &wgpu::Device) {
        self.samples = SamplePages::new(device);
        self.work = work_buffer(device, FIRST_WORK_BYTES);
        self.below = below_texture(device, (1, 1), 1);
        self.below_held = None;
    }

    fn below_bytes(&self) -> u64 {
        let t = &self.below;
        t.width() as u64 * t.height() as u64 * t.depth_or_array_layers() as u64 * 16
    }
}

fn work_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stroke work"),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn below_texture(device: &wgpu::Device, size: (u32, u32), layers: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("stack below"),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: layers.max(1),
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

/// The mesh BVH on the GPU (for the screen-space tools' surface lookups), shared by every
/// Texture Set.
#[derive(Debug)]
pub(crate) struct GpuBvh {
    nodes: wgpu::Buffer,
    prims: wgpu::Buffer,
    /// Identity of the uploaded BVH: its address and primitive count, and the surface's UV
    /// revision (primitives carry texture coordinates).
    key: Option<(usize, usize, u64)>,
    /// What was left out of it.
    hidden: Option<HiddenParts>,
}

impl GpuBvh {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let empty = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 80,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        GpuBvh {
            nodes: empty("bvh nodes"),
            prims: empty("bvh prims"),
            key: None,
            hidden: None,
        }
    }

    /// Uploads `bvh` (with the triangles' materials and texture coordinates from `surface`,
    /// and without what is `hidden`) unless it is already resident.
    fn ensure(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bvh: &Bvh,
        surface: &SurfaceMesh,
        hidden: Option<&HiddenParts>,
    ) {
        let key = (
            bvh as *const Bvh as usize,
            bvh.prim_ids().len(),
            surface.uv_revision,
        );
        if self.key == Some(key) && self.hidden.as_ref() == hidden {
            return;
        }
        let nodes: Vec<GpuNode> = bvh
            .nodes()
            .map(|n| GpuNode {
                min: n.min.to_array(),
                start: n.start,
                max: n.max.to_array(),
                count: n.count,
            })
            .collect();
        let prims = primitives(bvh, surface, hidden);
        let upload = |label, bytes: &[u8]| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (bytes.len() as u64).max(80),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buffer, 0, bytes);
            buffer
        };
        self.nodes = upload("bvh nodes", bytemuck::cast_slice(&nodes));
        self.prims = upload("bvh prims", bytemuck::cast_slice(&prims));
        self.key = Some(key);
        self.hidden = hidden.cloned();
    }
}

/// The triangles of `bvh` as the shader reads them. Those of `hidden` parts are single points:
/// every ray misses them. (So the shader's ray loop, which compilers copy to each place that
/// casts a ray, need not tell them apart.)
fn primitives(bvh: &Bvh, surface: &SurfaceMesh, hidden: Option<&HiddenParts>) -> Vec<GpuPrim> {
    bvh.prim_ids()
        .iter()
        .zip(bvh.prim_triangles())
        .map(|(&id, tri)| {
            let known = (id as usize) < surface.triangles.len();
            let material = if known {
                surface.triangle_material[id as usize]
            } else {
                u32::MAX
            };
            let uv = if known {
                surface.triangle_uvs(id)
            } else {
                [glam::Vec2::ZERO; 3]
            };
            let gone = known && hidden.is_some_and(|h| h.hides_triangle(surface, id));
            let [a, b, c] = if gone { [Vec3::ZERO; 3] } else { *tri };
            GpuPrim {
                a: a.extend(f32::from_bits(material)).to_array(),
                b: b.extend(0.0).to_array(),
                c: c.extend(0.0).to_array(),
                uv01: [uv[0].x, uv[0].y, uv[1].x, uv[1].y],
                uv2: [uv[2].x, uv[2].y, 0.0, 0.0],
            }
        })
        .collect()
}

/// Projection and stencil images resident on the GPU: one storage buffer holding the sRGB
/// table followed by each image's RGBA8 texels, shared by all Texture Sets.
#[derive(Debug)]
pub(crate) struct ImagePool {
    buffer: wgpu::Buffer,
    /// Words in use.
    len: u32,
    entries: HashMap<ResourceId, ImageRef>,
}

impl ImagePool {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let lut: Vec<u32> = srgb_lut().iter().map(|v| v.to_bits()).collect();
        let buffer = pool_buffer(device, 1 << 16);
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&lut));
        ImagePool {
            buffer,
            len: lut.len() as u32,
            entries: HashMap::new(),
        }
    }

    /// The image's place in the pool, uploading it on first use. Images never change for a
    /// given id (it is the hash of their file).
    fn image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: ResourceId,
        image: &RgbaImage,
    ) -> ImageRef {
        if let Some(&r) = self.entries.get(&id) {
            return r;
        }
        let words = image.width * image.height;
        let needed = (self.len + words) as u64 * 4;
        if needed > self.buffer.size() {
            let grown = pool_buffer(device, needed.next_power_of_two());
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&self.buffer, 0, &grown, 0, self.len as u64 * 4);
            queue.submit([encoder.finish()]);
            self.buffer = grown;
        }
        queue.write_buffer(&self.buffer, self.len as u64 * 4, &image.data);
        let r = ImageRef {
            offset: self.len,
            width: image.width,
            height: image.height,
            channel: 1,
        };
        self.len += words;
        self.entries.insert(id, r);
        r
    }
}

fn pool_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("image pool"),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// Whether a stroke looks for the surface: through its camera or, along a path, straight down.
fn casts_rays(setup: &StrokeSetup) -> bool {
    setup.tool.reads_layer() || (setup.view.is_some() && (setup.positional() || setup.occludes()))
}

impl GpuCompositor {
    /// Starts a stroke on raster `raster` of Texture Set slot `index`, with the settings and
    /// channel values of `dabs` (its queued dabs are not consumed). `below` is the stack under
    /// the raster ([`TextureSet::below`]), read by strokes that sample all layers.
    pub fn begin_stroke(
        &mut self,
        index: usize,
        target: PaintTarget<'_>,
        raster: LayerId,
        dabs: &DabQueue,
        below: Option<Below<'_>>,
    ) {
        let setup = &dabs.setup;
        let stroke_channels: Vec<Channel> = setup
            .values
            .iter()
            .map(|(c, _)| *c)
            .take(MAX_STROKE_CHANNELS)
            .collect();
        let mut below_layers = [u32::MAX; MAX_STROKE_CHANNELS];
        if setup.samples_below()
            && let Some(Below { set: below, .. }) = below
        {
            if let Some(gpu) = self.sets.get_mut(&index)
                && gpu.brush.is_none()
            {
                gpu.brush = Some(BrushState::new(&self.device, &self.queue, target.map));
            }
            let held = self
                .sets
                .get(&index)
                .and_then(|g| g.brush.as_ref())
                .and_then(|b| b.below_held.clone())
                .filter(|held| stroke_channels.iter().all(|c| held.contains(c)));
            let held = match held {
                Some(h) => Some(h),
                None => self
                    .fill_below(index, below, &stroke_channels)
                    .then(|| stroke_channels.clone()),
            };
            if let Some(held) = held {
                for (k, c) in stroke_channels.iter().enumerate() {
                    if let Some(i) = held.iter().position(|h| h == c) {
                        below_layers[k] = i as u32;
                    }
                }
            }
        }
        let mut layer = |alpha: BrushAlpha| {
            target
                .alphas
                .get(alpha)
                .map(|image| self.alpha_layer(alpha, image))
        };
        let shapes = setup.shapes.map(|a| layer(a).unwrap_or(u32::MAX));
        // (Layer, side of the repeat, depth.)
        let grain = setup
            .grain
            .and_then(|(a, side, depth)| Some((layer(a)?, side, depth)));
        let map = target.map;
        let (device, queue) = (&self.device, &self.queue);
        if casts_rays(setup) {
            let hidden = setup.options.hidden.as_ref();
            self.bvh
                .ensure(device, queue, target.bvh, target.surface, hidden);
        }
        let Some(gpu) = self.sets.get_mut(&index) else {
            return;
        };
        if gpu.brush.is_none() {
            gpu.brush = Some(BrushState::new(device, queue, map));
        }
        let channels: Vec<(Channel, glam::Vec4)> = setup
            .values
            .iter()
            .copied()
            .take(MAX_STROKE_CHANNELS)
            .collect();
        let empty = !gpu.rasters.slices.keys().any(|(id, _)| *id == raster);
        gpu.history.touch(
            raster,
            empty,
            library_context(&target),
            below.map_or(0, |b| b.signature),
        );
        let mut slices = [0u32; MAX_STROKE_CHANNELS];
        let mut created = Vec::new();
        for (k, (channel, _)) in channels.iter().enumerate() {
            let (slice, new) = gpu.rasters.acquire(device, (raster, *channel));
            slices[k] = slice;
            if new {
                created.push((raster, *channel));
            }
        }
        gpu.rasters.flush(queue);
        let size = gpu.size;

        // Images: the projection (paint only) and the stencil.
        let mut flags = 0;
        let mut projected = [ImageRef::default(); MAX_STROKE_CHANNELS];
        let mut projection_alpha = u32::MAX;
        let mut projection = [0.0, 0.0, 1.0, 0.0];
        if setup.occludes() {
            flags |= OCCLUSION;
        }
        if let Some(p) = setup.projection() {
            projection = placement_record(&p.placement);
            if p.space == cadmium_painting::ProjectionSpace::Brush {
                flags |= PROJECTION_BRUSH;
            }
            if p.placement.tile {
                flags |= PROJECTION_TILE;
            }
            for (k, (channel, _)) in channels.iter().enumerate() {
                let Some(image) = p
                    .images
                    .get(channel)
                    .and_then(|id| Some((*id, target.images.get(*id)?)))
                else {
                    continue;
                };
                let mut r = self.pool.image(device, queue, image.0, image.1);
                r.channel = crate::program::channel_index(*channel) + 1;
                projected[k] = r;
                if projection_alpha == u32::MAX {
                    projection_alpha = k as u32;
                }
            }
        }
        let mut stencil = ImageRef::default();
        let mut stencil_placement = [0.0, 0.0, 1.0, 0.0];
        if let Some(s) = &setup.options.stencil
            && let Some(image) = target.images.get(s.image)
        {
            stencil = self.pool.image(device, queue, s.image, image);
            stencil_placement = placement_record(&s.placement);
            flags |= STENCIL;
            if s.invert {
                flags |= STENCIL_INVERT;
            }
            if s.placement.tile {
                flags |= STENCIL_TILE;
            }
        }
        let mut mask = ImageRef::default();
        if let Some(id) = setup.options.mask
            && let Some(image) = target.images.get(id)
        {
            mask = self.pool.image(device, queue, id, image);
            flags |= TEXTURE_MASK;
        }
        if setup.positional() {
            flags |= POSITIONAL;
        }
        if below_layers.iter().any(|&l| l != u32::MAX) {
            flags |= SAMPLE_BELOW;
        }
        let frame = setup.view.map(|v| v.frame());
        if frame.is_some() {
            flags |= HAS_VIEW;
        }
        if frame.is_some_and(|f| f.space == cadmium_painting::ViewSpace::Uv) {
            flags |= UV_SPACE;
        }
        let taps = std::array::from_fn(|k| {
            let (o, w) = blur_tap(k);
            [o.x, o.y, w, 0.0]
        });
        // Strength, winner and coverage per texel, plus the gathered values when smudging.
        let smudge = setup.tool == Tool::Smudge;
        let stride = TILE_TEXELS * (3 + if smudge { 2 * channels.len() as u32 } else { 0 });
        let per_slice = gpu.rasters.per_slice();
        let brush = gpu.brush.as_mut().expect("created above");
        let record = StrokeRecord {
            width: size.0,
            height: size.1,
            tool: tool_code(setup.tool),
            channel_count: channels.len() as u32,
            grain: grain.map_or(u32::MAX, |(layer, ..)| layer),
            flags,
            material: target.material,
            projection_alpha,
            hardness: setup.hardness,
            opacity: setup.opacity,
            blur_radius: setup.options.blur_radius,
            aspect: frame.map_or(1.0, |f| f.aspect),
            clone_offset: [
                setup.options.clone_offset[0],
                setup.options.clone_offset[1],
                0.0,
                0.0,
            ],
            view_proj: frame.map_or([0.0; 16], |f| f.view_proj.to_cols_array()),
            inverse: frame.map_or([0.0; 16], |f| f.inverse.to_cols_array()),
            slices,
            projected,
            projection,
            stencil,
            stencil_placement,
            mask,
            taps,
            below_layers,
            misc: [
                frame.map_or(0.0, |f| f.uv_scale),
                grain.map_or(1.0, |(_, side, _)| side),
                grain.map_or(0.0, |(.., depth)| depth),
                0.0,
            ],
            tiling: [gpu.rasters.tiles_x, per_slice, brush.valid_words, stride],
        };
        // No tile belongs to the new stroke yet.
        let untouched = vec![NONE; per_slice as usize];
        queue.write_buffer(
            &brush.tables,
            brush.valid_words as u64 * 4,
            bytemuck::cast_slice(&untouched),
        );
        queue.write_buffer(&brush.stroke, 0, bytemuck::bytes_of(&record));
        brush.active = Some(ActiveStroke {
            setup: setup.clone(),
            shapes,
            raster,
            slices: slices[..channels.len()].to_vec(),
            created,
            slot_of: untouched,
            slots: Vec::new(),
            before: Vec::new(),
            stride,
            full: false,
        });
    }

    /// Applies `dabs` (in order) to the active stroke and returns the texel region they may
    /// have changed.
    pub fn apply_dabs(&mut self, index: usize, target: PaintTarget<'_>, dabs: &[Dab]) -> DirtyRect {
        let (device, queue) = (&self.device, &self.queue);
        // (Another Texture Set's stroke, with other parts hidden, may have begun since.)
        if let Some(active) = self
            .sets
            .get(&index)
            .and_then(|g| g.brush.as_ref()?.active.as_ref())
            && casts_rays(&active.setup)
        {
            let hidden = active.setup.options.hidden.as_ref();
            self.bvh
                .ensure(device, queue, target.bvh, target.surface, hidden);
        }
        let shared = Shared::of(&self.alphas, &self.bvh, &self.pool);
        let Some(gpu) = self.sets.get_mut(&index) else {
            return DirtyRect::EMPTY;
        };
        let Some(mut active) = gpu.brush.as_mut().and_then(|b| b.active.take()) else {
            return DirtyRect::EMPTY;
        };
        let dirty = run_dabs(
            device,
            queue,
            self.brush.get_or_init(|| BrushPipelines::new(device)),
            &shared,
            gpu,
            &mut active,
            target,
            dabs,
        );
        if let Some(brush) = gpu.brush.as_mut() {
            brush.active = Some(active);
        }
        dirty
    }

    /// Ends the active stroke of Texture Set slot `index`. `committed` is the stroke as the
    /// document holds it (`None` if it was not kept): with it, the stroke's checkpoint lets an
    /// undo take it back without rebuilding the layer.
    pub fn end_stroke(&mut self, index: usize, committed: Option<&Stroke>) {
        let Some(gpu) = self.sets.get_mut(&index) else {
            return;
        };
        let Some(active) = gpu.brush.as_mut().and_then(|b| b.active.take()) else {
            return;
        };
        let mut cp = Checkpoint {
            created: active.created,
            ..Default::default()
        };
        for (slot, &tile) in active.slots.iter().enumerate() {
            cp.rect = cp.rect.union(gpu.rasters.tile_rect(tile));
            for (k, &slice) in active.slices.iter().enumerate() {
                cp.tiles
                    .push((slice, tile, active.before[slot * MAX_STROKE_CHANNELS + k]));
            }
        }
        gpu.history
            .record(active.raster, committed, cp, &mut gpu.rasters);
        gpu.rasters.flush(&self.queue);
        if let Some(brush) = gpu.brush.as_mut() {
            brush.trim(&self.device);
        }
    }

    /// Brings raster `raster` to hold exactly `strokes` (undo, redo, reopen, resolution change)
    /// and returns the texels that changed. When the raster holds a stroke list this one
    /// extends or shortens, the extra strokes are taken back from their checkpoints and the
    /// missing ones painted; otherwise the raster is rebuilt from all its strokes.
    pub fn replay(
        &mut self,
        index: usize,
        target: PaintTarget<'_>,
        raster: LayerId,
        strokes: &[Stroke],
        below: Option<Below<'_>>,
    ) -> DirtyRect {
        let Some(gpu) = self.sets.get_mut(&index) else {
            return DirtyRect::EMPTY;
        };
        let context = library_context(&target);
        let reads_below = |s: &Stroke| s.options.sample_all && s.tool.reads_layer();
        let signature = below.map_or(0, |b| b.signature);
        if let Some(h) = gpu.history.get(raster)
            && let Some(applied) = &h.applied
            && let Some((common, back)) = checkpoint_steps(
                h,
                applied,
                strokes,
                context,
                signature,
                gpu.history.depth(raster),
            )
        {
            let mut dirty = DirtyRect::EMPTY;
            for _ in 0..back {
                if let Some(r) = gpu.history.undo(raster, &mut gpu.rasters) {
                    dirty = dirty.union(r);
                }
            }
            gpu.rasters.flush(&self.queue);
            for stroke in &strokes[common..] {
                dirty = dirty.union(self.paint_stroke(index, target, raster, stroke, below));
            }
            return dirty;
        }

        // Rebuild from nothing.
        let keys: Vec<SliceKey> = gpu
            .rasters
            .slices
            .keys()
            .filter(|(id, _)| *id == raster)
            .copied()
            .collect();
        for key in keys {
            gpu.rasters.release(key);
        }
        gpu.history
            .reset(raster, &mut gpu.rasters, context, signature);
        gpu.rasters.flush(&self.queue);
        let size = gpu.size;
        // The stack below does not change while this raster is rebuilt: composite it once, for
        // every channel the strokes read it in.
        let mut channels: Vec<Channel> = strokes
            .iter()
            .filter(|s| reads_below(s))
            .flat_map(|s| s.values.keys().copied())
            .collect();
        channels.sort();
        channels.dedup();
        if !channels.is_empty()
            && let Some(Below { set: below, .. }) = below
        {
            if gpu.brush.is_none() {
                gpu.brush = Some(BrushState::new(&self.device, &self.queue, target.map));
            }
            if self.fill_below(index, below, &channels)
                && let Some(b) = self.sets.get_mut(&index).and_then(|g| g.brush.as_mut())
            {
                b.below_held = Some(channels);
            }
        }
        for stroke in strokes {
            self.paint_stroke(index, target, raster, stroke, below);
        }
        if let Some(b) = self.sets.get_mut(&index).and_then(|g| g.brush.as_mut()) {
            b.below_held = None;
        }
        DirtyRect {
            x0: 0,
            y0: 0,
            x1: size.0,
            y1: size.1,
        }
    }

    /// Paints one whole stroke and records its checkpoint; returns the texels it may have
    /// changed.
    fn paint_stroke(
        &mut self,
        index: usize,
        target: PaintTarget<'_>,
        raster: LayerId,
        stroke: &Stroke,
        below: Option<Below<'_>>,
    ) -> DirtyRect {
        if stroke.is_laid() {
            return self.lay_stroke(index, target, raster, stroke, below);
        }
        let mut q = DabQueue::new(stroke);
        for &s in &stroke.samples {
            q.push(s);
        }
        self.begin_stroke(index, target, raster, &q, below);
        let dabs = q.drain();
        let dirty = self.apply_dabs(index, target, &dabs);
        self.end_stroke(index, Some(stroke));
        dirty
    }

    /// Reads one channel of a raster back (premultiplied value, coverage), or `None` if the
    /// raster never received that channel. Blocks; for tests and diagnostics.
    pub fn read_raster(
        &self,
        index: usize,
        raster: LayerId,
        channel: Channel,
    ) -> Option<Vec<glam::Vec4>> {
        let gpu = self.sets.get(&index)?;
        let slice = *gpu.rasters.slices.get(&(raster, channel))?;
        gpu.rasters.read(&self.device, &self.queue, slice)
    }
}

/// Identity of the brush alpha and image libraries a target paints with.
/// How a raster holding `applied` (its history `h`, with `depth` checkpoints) gets to hold
/// `strokes` from its checkpoints: the strokes they share, and how many to take back first;
/// `None` when it must be rebuilt instead. Checkpoints need the same brush and image
/// libraries and, for strokes that read the stack below, the same stack below (`signature`):
/// otherwise the strokes would now paint something else.
pub(crate) fn checkpoint_steps(
    h: &crate::undo::RasterHistory,
    applied: &[Stroke],
    strokes: &[Stroke],
    context: (usize, usize),
    signature: u64,
    depth: usize,
) -> Option<(usize, usize)> {
    let reads_below = |s: &Stroke| s.options.sample_all && s.tool.reads_layer();
    if h.context != context
        || (h.below != signature && applied.iter().chain(strokes).any(reads_below))
    {
        return None;
    }
    let common = applied
        .iter()
        .zip(strokes)
        .take_while(|(a, b)| a == b)
        .count();
    let back = applied.len() - common;
    (back <= depth).then_some((common, back))
}

pub(crate) fn library_context(target: &PaintTarget<'_>) -> (usize, usize) {
    (
        target.alphas as *const _ as usize,
        target.images as *const _ as usize,
    )
}

/// What the facing test of `dab` needs of triangle `t`.
fn dab_tri(surface: &SurfaceMesh, t: u32, dab: &Dab, cos_limit: f32) -> DabTri {
    let toward = -dab.view_dir;
    let [a, b, c] = surface.triangle_positions(t);
    let [na, nb, nc] = surface.triangle_normals(t);
    DabTri {
        a: a.extend(toward.x).to_array(),
        b: b.extend(toward.y).to_array(),
        c: c.extend(toward.z).to_array(),
        na: na.extend(cos_limit).to_array(),
        nb: nb.extend(0.0).to_array(),
        nc: nc.extend(0.0).to_array(),
    }
}

/// Triangles under dabs that are dealt with at once (some 100 MB of notes about them).
const MOST_FACING: usize = 1 << 20;

/// `count` dabs in runs of neighbours, each with no more than `most_pages` pages of samples and
/// `most_facing` triangles noted together (or a single dab): `pages` has the pages each reaches, `facing`
/// how many triangles.
fn runs_that_fit(
    pages: &[Vec<u32>],
    facing: &[usize],
    most_pages: usize,
    most_facing: usize,
) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let mut there = std::collections::HashSet::new();
    let (mut start, mut noted) = (0, 0);
    for (k, own) in pages.iter().enumerate() {
        let new = own.iter().filter(|p| !there.contains(*p)).count();
        if k > start && (there.len() + new > most_pages || noted + facing[k] > most_facing) {
            out.push(start..k);
            (start, noted) = (k, 0);
            there.clear();
        }
        there.extend(own.iter().copied());
        noted += facing[k];
    }
    if start < pages.len() {
        out.push(start..pages.len());
    }
    out
}

/// Runs `dabs` of the active stroke: gives every tile they reach a stroke slot (snapshotting
/// its pre-stroke value), then splats, picks, gathers and applies on the GPU.
#[allow(clippy::too_many_arguments)]
fn run_dabs(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipelines: &BrushPipelines,
    shared: &Shared<'_>,
    gpu: &mut GpuSet,
    active: &mut ActiveStroke,
    target: PaintTarget<'_>,
    dabs: &[Dab],
) -> DirtyRect {
    if active.slices.is_empty() || dabs.is_empty() || active.full {
        return DirtyRect::EMPTY;
    }
    let Some(brush) = gpu.brush.as_ref() else {
        return DirtyRect::EMPTY;
    };
    // The samples each dab reaches, by triangle, and the tiles they are in (all of a triangle's for
    // fills).
    let mut reached: Vec<Vec<(u32, std::ops::Range<u32>)>> = Vec::with_capacity(dabs.len());
    let mut reached_tiles: Vec<Vec<u32>> = Vec::with_capacity(dabs.len());
    let mut pages: Vec<Vec<u32>> = Vec::with_capacity(dabs.len());
    let mut tris = Vec::new();
    for dab in dabs {
        tris.clear();
        active.setup.triangles(target, dab, &mut tris);
        // (Where dabs reach a texel through two triangles alike, the first one counts.)
        tris.sort_unstable();
        let mut ranges: Vec<(u32, std::ops::Range<u32>)> = Vec::new();
        let mut tiles = Vec::new();
        for &t in &tris {
            let boxes =
                brush.tri_tiles[t as usize] as usize..brush.tri_tiles[t as usize + 1] as usize;
            for b in &brush.tile_boxes[boxes] {
                if !dab.fill && !b.meets(dab.center, dab.radius) {
                    continue;
                }
                match ranges.last_mut() {
                    Some((of, r)) if *of == t && r.end == b.start => r.end = b.end,
                    _ => ranges.push((t, b.start..b.end)),
                }
                tiles.push(b.tile);
            }
        }
        let mut own: Vec<u32> = ranges
            .iter()
            .flat_map(|(_, r)| r.start / SAMPLE_PAGE..=(r.end - 1) / SAMPLE_PAGE)
            .collect();
        own.sort_unstable();
        own.dedup();
        pages.push(own);
        reached.push(ranges);
        reached_tiles.push(tiles);
    }
    // (A whole stroke replayed over a dense mesh: what is noted of every triangle under every dab
    // has to fit a buffer, and the card has to be done with it in time.)
    let facing: Vec<usize> = reached.iter().map(Vec::len).collect();
    let mut dirty = DirtyRect::EMPTY;
    for run in runs_that_fit(&pages, &facing, RESIDENT_PAGES, MOST_FACING) {
        let mut wanted = pages[run.clone()].concat();
        wanted.sort_unstable();
        wanted.dedup();
        let reached = Reached {
            ranges: &reached[run.clone()],
            tiles: &reached_tiles[run.clone()],
            pages: &wanted,
        };
        let now = &dabs[run];
        dirty = dirty.union(run_together(
            device, queue, pipelines, shared, gpu, active, target, now, &reached,
        ));
    }
    dirty
}

/// What dabs reach: of each the samples by triangle and the tiles they are in, and the pages all of
/// those samples are on.
struct Reached<'a> {
    ranges: &'a [Vec<(u32, std::ops::Range<u32>)>],
    tiles: &'a [Vec<u32>],
    pages: &'a [u32],
}

/// Runs `dabs`, which fit what is kept at once.
#[allow(clippy::too_many_arguments)]
fn run_together(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipelines: &BrushPipelines,
    shared: &Shared<'_>,
    gpu: &mut GpuSet,
    active: &mut ActiveStroke,
    target: PaintTarget<'_>,
    dabs: &[Dab],
    reached: &Reached<'_>,
) -> DirtyRect {
    if active.full {
        return DirtyRect::EMPTY;
    }
    let GpuSet {
        rasters,
        brush,
        history,
        size,
        ..
    } = gpu;
    let Some(brush) = brush.as_mut() else {
        return DirtyRect::EMPTY;
    };
    brush
        .samples
        .ensure(device, queue, target.map, reached.pages);
    let align = (std::mem::size_of::<DabRecord>())
        .next_multiple_of(device.limits().min_uniform_buffer_offset_alignment.max(16) as usize);
    let mut entries: Vec<[u32; 2]> = Vec::new();
    let mut facing: Vec<DabTri> = Vec::new();
    let mut records = vec![0u8; dabs.len() * align];
    let mut dirty = DirtyRect::EMPTY;
    let mut work = Vec::new();
    // Tiles the dabs reach that the stroke has not touched yet, in order.
    let mut fresh = Vec::new();
    for (k, dab) in dabs.iter().enumerate() {
        let begin = entries.len() as u32;
        let mut total = 0u32;
        for (t, samples) in &reached.ranges[k] {
            // The pieces of the range the pages have together.
            let mut s = samples.start;
            while s < samples.end {
                let place = brush.samples.place_of(s);
                let mut e = samples.end.min((s / SAMPLE_PAGE + 1) * SAMPLE_PAGE);
                while e < samples.end && brush.samples.place_of(e) == place + (e - s) {
                    e = samples.end.min(e + SAMPLE_PAGE);
                }
                entries.push([place, total]);
                facing.push(dab_tri(target.surface, *t, dab, active.setup.cos_limit));
                total += e - s;
                s = e;
            }
        }
        for &tile in &reached.tiles[k] {
            dirty = dirty.union(rasters.tile_rect(tile));
            if active.slot_of[tile as usize] == NONE {
                active.slot_of[tile as usize] = (active.slots.len() + fresh.len()) as u32;
                fresh.push(tile);
            }
        }
        let record = DabRecord {
            center: dab.center.extend(dab.radius).to_array(),
            right: dab.right.extend(dab.aspect).to_array(),
            up: dab.up.extend(if dab.fill { 1.0 } else { 0.0 }).to_array(),
            travel: dab.travel.extend(dab.flow).to_array(),
            travel_view: [dab.travel_view.x, dab.travel_view.y, dab.opacity, 0.0],
            tri_begin: begin,
            tri_count: entries.len() as u32 - begin,
            total,
            alpha: active.shapes[dab.shape as usize % MAX_SHAPES],
            values: std::array::from_fn(|c| {
                if c >= active.slices.len() {
                    return [0.0; 4];
                }
                let varies = if active.setup.varies(c) { 1.0 } else { 0.0 };
                active
                    .setup
                    .dab_value(c, dab)
                    .truncate()
                    .extend(varies)
                    .to_array()
            }),
        };
        records[k * align..k * align + std::mem::size_of::<DabRecord>()]
            .copy_from_slice(bytemuck::bytes_of(&record));
        if total > 0 {
            work.push(((k * align) as u32, total));
        }
    }
    if work.is_empty() {
        return DirtyRect::EMPTY;
    }

    // Each new tile needs one pool tile per channel: the snapshot of a painted tile, or a
    // fresh transparent one. Make room, dropping checkpoints if the pool cannot grow.
    let channels = active.slices.len();
    let needed = (fresh.len() * channels) as u32;
    while rasters.reserve(device, queue, needed).is_err() {
        if !history.evict_oldest(rasters) {
            for &tile in &fresh {
                active.slot_of[tile as usize] = NONE;
            }
            active.full = true;
            log::error!(
                "Out of GPU memory for paint ({} MB of tiles): the rest of this stroke is \
                 dropped. Lower the Texture Set resolution or merge layers.",
                rasters.bytes() >> 20
            );
            return DirtyRect::EMPTY;
        }
    }
    // Working data for the new slots (kept across the stroke's batches).
    let slots = (active.slots.len() + fresh.len()) as u64;
    let work_bytes = slots * active.stride as u64 * 4;
    if work_bytes > brush.work.size() {
        let grown = work_buffer(device, work_bytes.next_power_of_two());
        let used = active.slots.len() as u64 * active.stride as u64 * 4;
        if used > 0 {
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&brush.work, 0, &grown, 0, used);
            queue.submit([encoder.finish()]);
        }
        brush.work = grown;
    }

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("dabs"),
    });
    let mut copies: Vec<[u32; 2]> = Vec::new();
    let first_new = active.slots.len();
    for &tile in &fresh {
        let slot = active.slots.len() as u64;
        active.slots.push(tile);
        for k in 0..MAX_STROKE_CHANNELS {
            let Some(&slice) = active.slices.get(k) else {
                active.before.push(NONE);
                continue;
            };
            let live = rasters.page(slice, tile);
            if live == NONE {
                let t = rasters.alloc_zeroed(&mut encoder);
                rasters.set_page(slice, tile, t);
                active.before.push(NONE);
            } else {
                let snapshot = rasters.alloc();
                copies.push([live, snapshot]);
                active.before.push(snapshot);
            }
        }
        let stride = active.stride as u64 * 4;
        encoder.clear_buffer(&brush.work, slot * stride, Some(stride));
    }
    if !fresh.is_empty() {
        let base = brush.valid_words as u64;
        let per_slice = rasters.per_slice() as u64;
        queue.write_buffer(
            &brush.tables,
            base * 4,
            bytemuck::cast_slice(&active.slot_of),
        );
        let start = first_new * MAX_STROKE_CHANNELS;
        queue.write_buffer(
            &brush.tables,
            (base + per_slice + start as u64) * 4,
            bytemuck::cast_slice(&active.before[start..]),
        );
        rasters.flush(queue);
    }

    if (records.len() as u64) > brush.dabs.size() {
        brush.dabs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dabs"),
            size: (records.len() as u64).next_power_of_two(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
    }
    queue.write_buffer(&brush.dabs, 0, &records);
    brush
        .dab_tris
        .write(device, queue, bytemuck::cast_slice(&entries));
    brush
        .dab_facing
        .write(device, queue, bytemuck::cast_slice(&facing));
    let max_groups = device.limits().max_compute_workgroups_per_dimension.max(1);

    // Snapshots first: copy the painted tiles the stroke now reaches.
    if !copies.is_empty() {
        let list = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile copies"),
            size: std::mem::size_of_val(copies.as_slice()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&list, 0, bytemuck::cast_slice(&copies));
        let bind_group = brush_bind_group(device, pipelines, rasters, brush, &list, shared);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipelines.copy);
        pass.set_bind_group(0, &bind_group, &[0]);
        let n = copies.len() as u32;
        let y = n.min(max_groups);
        pass.dispatch_workgroups(TILE_TEXELS / WORKGROUP, y, n.div_ceil(y));
    }

    let main = brush_bind_group(
        device,
        pipelines,
        rasters,
        brush,
        &brush.dab_tris.buffer,
        shared,
    );
    let positional = active.setup.positional();
    let smudge = active.setup.tool == Tool::Smudge;
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for (offset, total) in work {
            let groups = total.div_ceil(WORKGROUP);
            let x = groups.min(max_groups);
            let y = groups.div_ceil(x);
            pass.set_bind_group(0, &main, &[offset]);
            pass.set_pipeline(&pipelines.splat);
            pass.dispatch_workgroups(x, y, 1);
            if positional {
                pass.set_pipeline(&pipelines.pick);
                pass.dispatch_workgroups(x, y, 1);
            }
            if smudge {
                pass.set_pipeline(&pipelines.gather);
                pass.dispatch_workgroups(x, y, 1);
            }
            pass.set_pipeline(&pipelines.apply);
            pass.dispatch_workgroups(x, y, 1);
        }
    }
    queue.submit([encoder.finish()]);
    let (w, h) = *size;
    DirtyRect {
        x0: dirty.x0.min(w),
        y0: dirty.y0.min(h),
        x1: dirty.x1.min(w),
        y1: dirty.y1.min(h),
    }
}

/// Resources shared by every Texture Set.
struct Shared<'a> {
    alphas: &'a AlphaArray,
    bvh: &'a GpuBvh,
    pool: &'a ImagePool,
}

impl<'a> Shared<'a> {
    fn of(alphas: &'a AlphaArray, bvh: &'a GpuBvh, pool: &'a ImagePool) -> Self {
        Shared { alphas, bvh, pool }
    }
}

/// Binds the brush resources; `list` is bound as the triangle list (or, for `cs_copy`, the
/// tile copies).
fn brush_bind_group(
    device: &wgpu::Device,
    pipelines: &BrushPipelines,
    rasters: &TileStore,
    brush: &BrushState,
    list: &wgpu::Buffer,
    shared: &Shared<'_>,
) -> wgpu::BindGroup {
    let alphas = shared
        .alphas
        .texture
        .create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
    let below = brush.below.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("brush"),
        layout: &pipelines.layout,
        entries: &[
            entry(
                0,
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &brush.dabs,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<DabRecord>() as u64),
                }),
            ),
            entry(1, brush.samples.buffer.as_entire_binding()),
            entry(2, list.as_entire_binding()),
            entry(3, brush.work.as_entire_binding()),
            entry(4, rasters.pool.as_entire_binding()),
            entry(5, rasters.pages.as_entire_binding()),
            entry(6, brush.tables.as_entire_binding()),
            entry(7, brush.stroke.as_entire_binding()),
            entry(8, wgpu::BindingResource::TextureView(&alphas)),
            entry(9, shared.bvh.nodes.as_entire_binding()),
            entry(10, shared.bvh.prims.as_entire_binding()),
            entry(11, shared.pool.buffer.as_entire_binding()),
            entry(12, wgpu::BindingResource::TextureView(&below)),
            entry(13, brush.dab_facing.buffer.as_entire_binding()),
        ],
    })
}

/// Brush alphas resident on the GPU (one `R8Unorm` layer each), shared by all Texture Sets.
#[derive(Debug)]
pub(crate) struct AlphaArray {
    texture: wgpu::Texture,
    layers: std::collections::HashMap<BrushAlpha, u32>,
}

impl AlphaArray {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        AlphaArray {
            texture: alpha_texture(device, 1),
            layers: Default::default(),
        }
    }
}

fn alpha_texture(device: &wgpu::Device, layers: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("brush alphas"),
        size: wgpu::Extent3d {
            width: ALPHA_SIZE,
            height: ALPHA_SIZE,
            depth_or_array_layers: layers.max(1),
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

impl GpuCompositor {
    /// The alpha array layer holding `alpha`, uploading it on first use. Alphas never change
    /// for a given key (built-ins are fixed, images are identified by their content).
    fn alpha_layer(&mut self, alpha: BrushAlpha, image: &AlphaImage) -> u32 {
        if let Some(&l) = self.alphas.layers.get(&alpha) {
            return l;
        }
        let layer = self.alphas.layers.len() as u32;
        let capacity = self.alphas.texture.depth_or_array_layers();
        if layer >= capacity {
            let grown = alpha_texture(&self.device, (capacity * 2).max(4));
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_texture(
                self.alphas.texture.as_image_copy(),
                grown.as_image_copy(),
                wgpu::Extent3d {
                    width: ALPHA_SIZE,
                    height: ALPHA_SIZE,
                    depth_or_array_layers: layer.min(capacity),
                },
            );
            self.queue.submit([encoder.finish()]);
            self.alphas.texture = grown;
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.alphas.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &image.data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ALPHA_SIZE),
                rows_per_image: Some(ALPHA_SIZE),
            },
            wgpu::Extent3d {
                width: ALPHA_SIZE,
                height: ALPHA_SIZE,
                depth_or_array_layers: 1,
            },
        );
        self.alphas.layers.insert(alpha, layer);
        layer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stroke over more than is kept at once is run in pieces: all of it, in its order.
    #[test]
    fn long_strokes_are_run_in_pieces_that_fit() {
        // Dabs wandering over pages, some of them the ones before them were on.
        let mut at = 7u32;
        let mut random = |n: u32| {
            at = at.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (at >> 9) % n
        };
        let pages: Vec<Vec<u32>> = (0..5000)
            .map(|k| {
                let mut own: Vec<u32> = (0..random(6)).map(|_| k / 9 + random(12)).collect();
                own.sort_unstable();
                own.dedup();
                own
            })
            .collect();
        let facing: Vec<usize> = (0..5000).map(|_| random(40) as usize).collect();
        for (most_pages, most_facing) in [(64, 100_000), (100_000, 500), (20, 90), (1, 1)] {
            let runs = runs_that_fit(&pages, &facing, most_pages, most_facing);
            let all: Vec<usize> = runs.iter().cloned().flatten().collect();
            assert_eq!(all, (0..5000).collect::<Vec<_>>(), "each once, in order");
            for run in &runs {
                let mut own = pages[run.clone()].concat();
                own.sort_unstable();
                own.dedup();
                let noted: usize = facing[run.clone()].iter().sum();
                let fits = own.len() <= most_pages && noted <= most_facing;
                assert!(fits || run.len() == 1, "{run:?}");
            }
            // (No more of them than there have to be: two beside each other do not fit together.)
            for two in runs.windows(2) {
                let k = two[1].start;
                let mut own = pages[two[0].start..=k].concat();
                own.sort_unstable();
                own.dedup();
                let noted: usize = facing[two[0].start..=k].iter().sum();
                assert!(own.len() > most_pages || noted > most_facing);
            }
        }
        // What fits stays in one piece.
        let one = runs_that_fit(&pages[..9], &facing[..9], 1000, 10_000);
        assert!(one.len() == 1 && one[0] == (0..9));
        assert!(runs_that_fit(&[], &[], 1, 1).is_empty());
    }

    #[test]
    fn rays_find_nothing_where_a_part_was_hidden() {
        let scene = cadmium_mesh::fixtures::cube(2);
        let surface = SurfaceMesh::from_scene(&scene, 0).expect("surface");
        let triangles: Vec<_> = (0..surface.triangles.len() as u32)
            .map(|t| surface.triangle_positions(t))
            .collect();
        let bvh = Bvh::build(&triangles);
        let all = primitives(&bvh, &surface, None);
        let parts = cadmium_painting::HiddenParts {
            materials: vec![1],
            ..Default::default()
        };
        let some = primitives(&bvh, &surface, Some(&parts));
        assert_eq!((all.len(), some.len()), (triangles.len(), triangles.len()));
        let mut hidden = 0;
        for ((a, b), &id) in all.iter().zip(&some).zip(bvh.prim_ids()) {
            let corners = |p: &GpuPrim| [p.a, p.b, p.c].map(|v| Vec3::new(v[0], v[1], v[2]));
            assert_eq!(corners(a), triangles[id as usize]);
            if surface.triangle_material[id as usize] == 1 {
                // A triangle that is a point is missed by every ray (as in the shader).
                hidden += 1;
                let point = corners(b);
                let ray = (triangles[id as usize][0] + Vec3::splat(3.0), -Vec3::ONE);
                assert!(cadmium_mesh::bvh::ray_triangle(ray.0, ray.1, &point).is_none());
                assert_eq!(point, [Vec3::ZERO; 3]);
            } else {
                assert_eq!(bytemuck::bytes_of(a), bytemuck::bytes_of(b));
            }
        }
        assert!(hidden > 0 && hidden < triangles.len());
    }
}
