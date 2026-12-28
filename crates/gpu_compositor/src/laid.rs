//! Strokes laid in one piece (ribbons, filled paths, warped pictures) on the graphics card. What
//! they lay on each texel is worked out on the processor ([`cadmium_painting::LaidPaint`], as for
//! the CPU compositor); here it is brought over tile by tile and blended in.

use crate::GpuCompositor;
use crate::brush::{Below, library_context};
use crate::tiles::{NONE, TILE, TILE_BYTES, TILE_TEXELS};
use crate::undo::Checkpoint;
use cadmium_document::LayerId;
use cadmium_painting::{DirtyRect, LaidPaint, PaintTarget, Stroke};

pub(crate) const LAY_SHADER: &str = include_str!("../../../shaders/compute/lay.wgsl");

/// Tiles brought over at a time (32 KB each).
const BATCH: usize = 256;

/// One tile of one channel to blend (`Job` in lay.wgsl).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Job {
    live: u32,
    before: u32,
    paint: u32,
    erase: u32,
}

#[derive(Debug)]
pub(crate) struct LayPipeline {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl LayPipeline {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lay.wgsl"),
            source: wgpu::ShaderSource::Wgsl(LAY_SHADER.into()),
        });
        let entry = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lay"),
            entries: &[entry(0, false), entry(1, true), entry(2, true)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lay"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_lay"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_lay"),
            compilation_options: Default::default(),
            cache: None,
        });
        LayPipeline { layout, pipeline }
    }
}

impl GpuCompositor {
    /// Lays `stroke` ([`Stroke::is_laid`]) on raster `raster` of Texture Set slot `index` and
    /// records its checkpoint; returns the texels it may have changed.
    pub(crate) fn lay_stroke(
        &mut self,
        index: usize,
        target: PaintTarget<'_>,
        raster: LayerId,
        stroke: &Stroke,
        below: Option<Below<'_>>,
    ) -> DirtyRect {
        let laid = LaidPaint::new(target, stroke);
        let (device, queue) = (&self.device, &self.queue);
        let Some(gpu) = self.sets.get_mut(&index) else {
            return DirtyRect::EMPTY;
        };
        let empty = !gpu.rasters.slices.keys().any(|(id, _)| *id == raster);
        gpu.history.touch(
            raster,
            empty,
            library_context(&target),
            below.map_or(0, |b| b.signature),
        );
        let width = gpu.size.0;
        // Each texel with the tile it is in and its place there, tile by tile.
        let mut texels: Vec<(u32, u32, std::ops::Range<usize>)> = laid
            .texels()
            .map(|(t, cells)| {
                let (x, y) = (t % width, t / width);
                let tile = (y / TILE) * gpu.rasters.tiles_x + x / TILE;
                (tile, (y % TILE) * TILE + x % TILE, cells)
            })
            .collect();
        texels.sort_by_key(|(tile, at, _)| (*tile, *at));
        let tiles: Vec<&[(u32, u32, std::ops::Range<usize>)]> =
            texels.chunk_by(|a, b| a.0 == b.0).collect();
        let mut cp = Checkpoint::default();
        let mut slices = Vec::new();
        for channel in laid.channels() {
            let (slice, new) = gpu.rasters.acquire(device, (raster, channel));
            slices.push(slice);
            if new {
                cp.created.push((raster, channel));
            }
        }
        // Every tile of every channel. Where there is no paint yet nothing is to be erased.
        let work: Vec<(usize, usize)> = (0..tiles.len())
            .flat_map(|t| (0..slices.len()).map(move |k| (t, k)))
            .filter(|&(t, k)| !laid.erases() || gpu.rasters.page(slices[k], tiles[t][0].0) != NONE)
            .collect();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("laid paint"),
            size: work.len().clamp(1, BATCH) as u64 * TILE_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut bits = vec![0u16; TILE_TEXELS as usize * 4];
        for part in work.chunks(BATCH) {
            while gpu
                .rasters
                .reserve(device, queue, part.len() as u32)
                .is_err()
            {
                if !gpu.history.evict_oldest(&mut gpu.rasters) {
                    log::error!(
                        "Out of GPU memory for paint ({} MB of tiles): the rest of this stroke is \
                         dropped. Lower the Texture Set resolution or merge layers.",
                        gpu.rasters.bytes() >> 20
                    );
                    gpu.history
                        .record(raster, Some(stroke), cp, &mut gpu.rasters);
                    gpu.rasters.flush(queue);
                    return texel_bounds(gpu, &tiles);
                }
            }
            let mut jobs: Vec<Job> = Vec::new();
            for &(t, k) in part {
                bits.fill(0);
                for (_, at, cells) in tiles[t] {
                    let v = laid.value(k, cells.clone()).to_array();
                    for (c, v) in v.into_iter().enumerate() {
                        bits[*at as usize * 4 + c] = half::f16::from_f32(v).to_bits();
                    }
                }
                let (tile, slice) = (tiles[t][0].0, slices[k]);
                let live = gpu.rasters.page(slice, tile);
                let fresh = gpu.rasters.alloc();
                if live == NONE {
                    // The first paint there: it is the tile.
                    gpu.rasters.set_page(slice, tile, fresh);
                    queue.write_buffer(
                        &gpu.rasters.pool,
                        fresh as u64 * TILE_BYTES,
                        bytemuck::cast_slice(&bits),
                    );
                    cp.tiles.push((slice, tile, NONE));
                } else {
                    queue.write_buffer(
                        &staging,
                        jobs.len() as u64 * TILE_BYTES,
                        bytemuck::cast_slice(&bits),
                    );
                    jobs.push(Job {
                        live,
                        before: fresh,
                        paint: jobs.len() as u32,
                        erase: u32::from(laid.erases()),
                    });
                    cp.tiles.push((slice, tile, fresh));
                }
            }
            if !jobs.is_empty() {
                let lay = self.lay.get_or_init(|| LayPipeline::new(device));
                let list = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("laid tiles"),
                    size: std::mem::size_of_val(jobs.as_slice()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&list, 0, bytemuck::cast_slice(&jobs));
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("lay"),
                    layout: &lay.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gpu.rasters.pool.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: staging.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: list.as_entire_binding(),
                        },
                    ],
                });
                let mut encoder = device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("lay") });
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&lay.pipeline);
                    pass.set_bind_group(0, &group, &[]);
                    pass.dispatch_workgroups(TILE_TEXELS / 64, jobs.len() as u32, 1);
                }
                queue.submit([encoder.finish()]);
            } else {
                // (What was written goes over before the next part is.)
                queue.submit([]);
            }
        }
        let dirty = texel_bounds(gpu, &tiles);
        cp.rect = dirty;
        gpu.history
            .record(raster, Some(stroke), cp, &mut gpu.rasters);
        gpu.rasters.flush(queue);
        dirty
    }
}

/// The texels of `tiles`.
fn texel_bounds(gpu: &crate::GpuSet, tiles: &[&[(u32, u32, std::ops::Range<usize>)]]) -> DirtyRect {
    tiles.iter().fold(DirtyRect::EMPTY, |r, t| {
        r.union(gpu.rasters.tile_rect(t[0].0))
    })
}
