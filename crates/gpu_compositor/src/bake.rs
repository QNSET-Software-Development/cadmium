//! Mesh-map baking on the GPU: the per-texel pass of `cadmium_baking` (high-poly projection,
//! ambient occlusion, thickness) as a compute shader (`shaders/compute/bake.wgsl`), so dense
//! meshes and many rays bake in seconds. Curvature (a neighbourhood filter) and the bake's
//! bookkeeping run on the CPU exactly as in [`cadmium_baking::bake`]. The results match the
//! CPU baker to float precision; occlusion and thickness may differ where a ray grazes an edge.
//!
//! Work is dispatched in chunks of texels so no single submission runs long enough to trip the
//! operating system's GPU watchdog, and so progress and cancellation stay responsive.

use bytemuck::{Pod, Zeroable};
use cadmium_baking::highpoly::name_color;
use cadmium_baking::projection::{averaged_normals, texel_samples};
use cadmium_baking::{BakeInput, BakedMaps, Cancelled, Progress, TexelResult, encode_position};
use cadmium_document::IdSource;
use cadmium_mesh::Bvh;
use glam::Vec3;

pub const BAKE_SHADER: &str = include_str!("../../../shaders/compute/bake.wgsl");

/// Rays per dispatch (texels * rays per texel): small enough that no dispatch approaches the
/// operating system's GPU watchdog, large enough that round trips do not dominate.
const RAYS_PER_DISPATCH: u32 = 1 << 22;
/// Most texels per dispatch.
const CHUNK: u32 = 65536;

const HIGH: u32 = 1;
const CAGE: u32 = 2;
const AVERAGED: u32 = 4;
const FRONT_ONLY: u32 = 8;
const AO: u32 = 16;
const THICKNESS: u32 = 32;
const LINEAR_IDS: u32 = 64;
const NONE: u32 = u32::MAX;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Params {
    count: u32,
    first: u32,
    k: u32,
    flags: u32,
    width: u32,
    height: u32,
    ao_rays: u32,
    th_rays: u32,
    size: f32,
    frontal: f32,
    rear: f32,
    ao_dist: f32,
    th_dist: f32,
    _pad: [f32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct TexelIn {
    texel: u32,
    tri: u32,
    _pad: [u32; 2],
    bary: [f32; 4],
    position: [f32; 4],
    normal: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct LowTri {
    idx: [u32; 4],
    uv01: [f32; 4],
    uv2: [f32; 4],
    t: [[f32; 4]; 3],
    id: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct LowVert {
    position: [f32; 4],
    normal: [f32; 4],
    averaged: [f32; 4],
    cage: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Node {
    min: [f32; 3],
    start: u32,
    max: [f32; 3],
    count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Prim {
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct HighTri {
    n: [[f32; 4]; 3],
    c: [[f32; 4]; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Out {
    normal: u32,
    world_normal: u32,
    id: u32,
    bent_normal: u32,
    position: [f32; 4],
    traced: [f32; 4],
}

/// Why a GPU bake did not produce maps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuBakeError {
    Cancelled,
    /// The meshes do not fit the device's buffer limits (bake on the CPU instead).
    TooLarge(String),
    /// The device was lost or a readback failed.
    Device,
}

impl From<Cancelled> for GpuBakeError {
    fn from(_: Cancelled) -> Self {
        GpuBakeError::Cancelled
    }
}

/// Bakes mesh maps on the GPU. Owns clones of the device handles so it can run on a worker
/// thread while the UI keeps using the device.
#[derive(Debug)]
pub struct GpuBaker {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

/// The BVHs a bake traces, concatenated: (nodes, primitives, per-BVH (root, primitive count)).
fn pack_bvhs(bvhs: &[(&Bvh, Option<&[u32]>)]) -> (Vec<Node>, Vec<Prim>, Vec<[u32; 4]>) {
    let (mut nodes, mut prims, mut info) = (Vec::new(), Vec::new(), Vec::new());
    for (bvh, ids) in bvhs {
        let (node_base, prim_base) = (nodes.len() as u32, prims.len() as u32);
        info.push([node_base, bvh.prim_ids().len() as u32, 0, 0]);
        nodes.extend(bvh.nodes().map(|n| Node {
            min: n.min.to_array(),
            start: n.start + if n.count > 0 { prim_base } else { node_base },
            max: n.max.to_array(),
            count: n.count,
        }));
        prims.extend(
            bvh.prim_ids()
                .iter()
                .zip(bvh.prim_triangles())
                .map(|(&id, t)| {
                    let tri = ids.map_or(id, |ids| ids[id as usize]);
                    Prim {
                        a: t[0].extend(f32::from_bits(tri)).to_array(),
                        b: t[1].extend(0.0).to_array(),
                        c: t[2].extend(0.0).to_array(),
                    }
                }),
        );
    }
    (nodes, prims, info)
}

impl GpuBaker {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> GpuBaker {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bake"),
            source: wgpu::ShaderSource::Wgsl(BAKE_SHADER.into()),
        });
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mut entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        entries.extend((1..=8).map(|b| storage(b, true)));
        entries.push(storage(9, false));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bake"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bake"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bake"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("cs_bake"),
            compilation_options: Default::default(),
            cache: None,
        });
        GpuBaker {
            device: device.clone(),
            queue: queue.clone(),
            layout,
            pipeline,
        }
    }

    /// Bakes the selected maps for one Texture Set: like [`cadmium_baking::bake`], with the
    /// per-texel pass on the GPU.
    pub fn bake(&self, input: &BakeInput, progress: &Progress) -> Result<BakedMaps, GpuBakeError> {
        let mut out = cadmium_baking::begin(input);
        if cadmium_baking::needs_projection(input.settings) {
            self.project(input, &mut out, progress)?;
        }
        cadmium_baking::finish(input, &mut out, progress)?;
        Ok(out)
    }

    fn buffer(&self, label: &str, data: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        // Bindings must not be empty.
        let padded;
        let contents = if data.is_empty() {
            padded = [0u8; 256];
            &padded[..]
        } else {
            data
        };
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
    }

    fn project(
        &self,
        input: &BakeInput,
        out: &mut BakedMaps,
        progress: &Progress,
    ) -> Result<(), GpuBakeError> {
        let s = input.settings;
        let attrs = input.attrs;
        let surface = input.surface;
        let selected = s.maps;
        let size = attrs.model_size();
        let k = s
            .antialiasing
            .clamp(1, cadmium_document::MAX_BAKE_ANTIALIASING);

        // Texels on the surface, with their first sample.
        let samples = texel_samples(input.surface, input.map);
        let skew_at = |t: usize| {
            input
                .skew
                .and_then(|s| s.weights.get(t).copied())
                .filter(|v| v.is_finite())
                .map_or(0.0, |v| v.clamp(0.0, 1.0))
        };
        let texels: Vec<TexelIn> = (0..attrs.texel_count())
            .filter(|&t| {
                attrs.valid[t]
                    && samples[t].0 != u32::MAX
                    && input.bakes_texel(t)
                    && input.bakes_triangle(samples[t].0)
            })
            .map(|t| TexelIn {
                texel: t as u32,
                tri: samples[t].0,
                _pad: [0; 2],
                // (With the skew map's turn for the texel: see the shader.)
                bary: samples[t].1.extend(skew_at(t)).to_array(),
                position: attrs.position(t).extend(0.0).to_array(),
                normal: attrs.normal(t).extend(0.0).to_array(),
            })
            .collect();
        if texels.is_empty() {
            return Ok(());
        }

        // The paint mesh.
        let averaged = if s.average_normals {
            averaged_normals(surface)
        } else {
            surface.normals.clone()
        };
        let verts: Vec<LowVert> = (0..surface.positions.len())
            .map(|v| LowVert {
                position: surface.positions[v].extend(0.0).to_array(),
                normal: surface.normals[v].extend(0.0).to_array(),
                averaged: averaged[v].extend(0.0).to_array(),
                cage: input
                    .cage
                    .map_or(surface.positions[v], |c| c[v])
                    .extend(0.0)
                    .to_array(),
            })
            .collect();
        let tris: Vec<LowTri> = (0..surface.triangles.len())
            .map(|t| {
                let [a, b, c] = surface.triangles[t];
                let uv = surface.triangle_uvs(t as u32);
                let object = surface.triangle_object[t];
                let id = match s.id_source {
                    IdSource::Object => name_color(
                        surface
                            .object_names
                            .get(object as usize)
                            .map_or("", String::as_str),
                    ),
                    IdSource::Material => {
                        name_color(&format!("material{}", surface.triangle_material[t]))
                    }
                    IdSource::VertexColor => Vec3::ONE,
                };
                LowTri {
                    idx: [a, b, c, object],
                    uv01: [uv[0].x, uv[0].y, uv[1].x, uv[1].y],
                    uv2: [uv[2].x, uv[2].y, 0.0, 0.0],
                    t: surface.tangents[t].map(|v| v.to_array()),
                    id: id.extend(0.0).to_array(),
                }
            })
            .collect();

        // What rays are traced against.
        let objects = surface.object_names.len().max(1);
        let (packed, groups, high_tris) = match input.high {
            Some((high, targets)) => {
                let mut list: Vec<(&Bvh, Option<&[u32]>)> = vec![(targets.all(), None)];
                list.extend(
                    targets
                        .groups()
                        .iter()
                        .map(|(b, ids)| (b, Some(ids.as_slice()))),
                );
                let groups: Vec<u32> = (0..objects as u32)
                    .map(|o| match targets.group_of(o) {
                        None => 0,
                        Some(Some(g)) => 1 + g as u32,
                        Some(None) => NONE,
                    })
                    .collect();
                let linear = s.id_source == IdSource::VertexColor;
                let high_tris: Vec<HighTri> = (0..high.triangles.len())
                    .map(|t| {
                        let f = high.face_normal(t as u32);
                        let n = high.normals[t];
                        let c = if linear {
                            high.colors[t].map(|c| c.to_array())
                        } else {
                            let id = high.id_at(s.id_source, t as u32, Vec3::X);
                            [id.extend(0.0).to_array(); 3]
                        };
                        HighTri {
                            n: [
                                n[0].extend(f.x).to_array(),
                                n[1].extend(f.y).to_array(),
                                n[2].extend(f.z).to_array(),
                            ],
                            c,
                        }
                    })
                    .collect();
                (pack_bvhs(&list), groups, high_tris)
            }
            None => (
                pack_bvhs(&[(input.bvh, None)]),
                vec![0; objects],
                Vec::new(),
            ),
        };
        let (nodes, prims, bvh_info) = packed;

        let limit = self.device.limits().max_storage_buffer_binding_size as usize;
        let biggest = [
            std::mem::size_of_val(prims.as_slice()),
            std::mem::size_of_val(nodes.as_slice()),
            std::mem::size_of_val(high_tris.as_slice()),
            std::mem::size_of_val(tris.as_slice()),
            std::mem::size_of_val(verts.as_slice()),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        if biggest > limit {
            return Err(GpuBakeError::TooLarge(format!(
                "the meshes need {} MB in one GPU buffer; this device allows {} MB",
                biggest >> 20,
                limit >> 20
            )));
        }

        let storage = wgpu::BufferUsages::STORAGE;
        let low_tris = self.buffer("bake low triangles", bytemuck::cast_slice(&tris), storage);
        let low_verts = self.buffer("bake low vertices", bytemuck::cast_slice(&verts), storage);
        let nodes = self.buffer("bake nodes", bytemuck::cast_slice(&nodes), storage);
        let prims = self.buffer("bake primitives", bytemuck::cast_slice(&prims), storage);
        let bvhs = self.buffer("bake bvhs", bytemuck::cast_slice(&bvh_info), storage);
        let groups = self.buffer("bake groups", bytemuck::cast_slice(&groups), storage);
        let high = self.buffer("bake high", bytemuck::cast_slice(&high_tris), storage);
        let chunk_texels = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake texels"),
            size: (CHUNK as usize * std::mem::size_of::<TexelIn>()) as u64,
            usage: storage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_bytes = (CHUNK as usize * std::mem::size_of::<Out>()) as u64;
        let outs = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake results"),
            size: out_bytes,
            usage: storage | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bake"),
            layout: &self.layout,
            entries: &[
                entry(0, &params_buffer),
                entry(1, &chunk_texels),
                entry(2, &low_tris),
                entry(3, &low_verts),
                entry(4, &nodes),
                entry(5, &prims),
                entry(6, &bvhs),
                entry(7, &groups),
                entry(8, &high),
                entry(9, &outs),
            ],
        });

        let mut flags = 0;
        for (on, bit) in [
            (input.high.is_some(), HIGH),
            (input.cage.is_some(), CAGE),
            (s.average_normals, AVERAGED),
            (s.ignore_backfaces, FRONT_ONLY),
            (selected.ao || selected.bent_normal, AO),
            (selected.thickness, THICKNESS),
            (s.id_source == IdSource::VertexColor, LINEAR_IDS),
        ] {
            if on {
                flags |= bit;
            }
        }
        let frontal = s.frontal_distance.max(1e-6) * size;
        let rear = s.rear_distance.max(1e-6) * size;
        let scale = frontal.max(rear);
        let base = Params {
            count: 0,
            first: 0,
            k,
            flags,
            width: attrs.width,
            height: attrs.height,
            ao_rays: s.ao_rays.clamp(1, 1024),
            th_rays: s.thickness_rays.clamp(1, 512),
            size,
            frontal,
            rear,
            ao_dist: s.ao_distance.max(1e-4) * size,
            th_dist: s.thickness_distance.max(1e-4) * size,
            _pad: [0.0; 3],
        };

        let rays_per_texel = k * k
            + if selected.ao || selected.bent_normal {
                base.ao_rays
            } else {
                0
            }
            + if selected.thickness { base.th_rays } else { 0 };
        let chunk_size = (RAYS_PER_DISPATCH / rays_per_texel.max(1)).clamp(1024, CHUNK) as usize;
        progress.begin(cadmium_baking::projection_stage(input), texels.len());
        for chunk in texels.chunks(chunk_size) {
            if progress.is_cancelled() {
                return Err(GpuBakeError::Cancelled);
            }
            let count = chunk.len() as u32;
            self.queue
                .write_buffer(&chunk_texels, 0, bytemuck::cast_slice(chunk));
            self.queue.write_buffer(
                &params_buffer,
                0,
                bytemuck::bytes_of(&Params { count, ..base }),
            );
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bake"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bake"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
            }
            self.queue.submit([encoder.finish()]);
            let bytes = count as u64 * std::mem::size_of::<Out>() as u64;
            let data = crate::read_buffer(&self.device, &self.queue, &outs, bytes)
                .ok_or(GpuBakeError::Device)?;
            let results: &[Out] = bytemuck::cast_slice(&data);
            for (t, r) in chunk.iter().zip(results) {
                let p = Vec3::new(r.position[0], r.position[1], r.position[2]);
                let result = TexelResult {
                    normal: r.normal,
                    world_normal: r.world_normal,
                    position: encode_position(p, out.bounds),
                    height: (0.5 + 0.5 * r.position[3] / scale).clamp(0.0, 1.0),
                    id: r.id.to_le_bytes(),
                    ao: r.traced[0],
                    thickness: r.traced[1],
                    opacity: r.traced[2],
                    bent_normal: r.bent_normal,
                };
                cadmium_baking::store_texel(out, selected, t.texel as usize, &result);
            }
            progress.advance(chunk.len());
        }
        Ok(())
    }
}
