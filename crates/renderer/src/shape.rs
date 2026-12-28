//! Painted height as shape: a finer mesh ([`FineMesh`]) on the graphics card, whose vertices
//! `shaders/compute/displace.wgsl` moves whenever something is painted.

use crate::tiles::Cell;
use crate::{GpuMesh, Part, Vertex, draws, polygon_sides, uvs_repeat};
use bytemuck::{Pod, Zeroable};
use cadmium_mesh::SurfaceMesh;
use cadmium_mesh::tessellate::FineMesh;
use glam::Vec3;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

pub fn shader_source() -> &'static str {
    include_str!("../../../shaders/compute/displace.wgsl")
}

/// A mesh to be drawn.
pub(crate) struct MeshSource<'a> {
    pub surface: &'a SurfaceMesh,
    /// Which sides of each triangle are its polygon's.
    pub sides: &'a [u32],
    /// The triangle of the model each one is of (none: itself).
    pub from: Option<&'a [u32]>,
}

pub(crate) struct BuiltMesh {
    pub mesh: GpuMesh,
    /// The Texture Sets (by slot) whose texture repeats beyond the square.
    pub repeat: Vec<bool>,
    /// The UDIM tiles of each, or the one square.
    pub cells: Vec<Vec<Cell>>,
    /// The surface's vertex each one drawn is.
    pub corners: Vec<u32>,
}

impl MeshSource<'_> {
    /// Its buffers; the vertices' may be used for `more` than drawing.
    pub fn build(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        material_to_set: &[Option<usize>],
        more: wgpu::BufferUsages,
    ) -> BuiltMesh {
        let surface = self.surface;
        // One vertex per triangle corner: MikkTSpace tangents are per corner.
        let mut vertices: Vec<Vertex> = Vec::with_capacity(surface.triangles.len() * 3);
        let mut corners: Vec<u32> = Vec::with_capacity(surface.triangles.len() * 3);
        let mut order: Vec<u32> = Vec::with_capacity(surface.triangles.len());
        let mut parts: Vec<Part> = Vec::new();
        let mut repeat: Vec<bool> = Vec::new();
        let mut cells: Vec<Vec<Cell>> = Vec::new();
        for (material, set) in material_to_set.iter().enumerate() {
            let Some(set) = *set else { continue };
            if set >= repeat.len() {
                repeat.resize(set + 1, false);
                cells.resize(set + 1, vec![Cell::WHOLE]);
            }
            repeat[set] = surface.udim_layout(material as u32).is_none()
                && (surface.wraps.contains(&(material as u32))
                    || uvs_repeat(
                        surface
                            .triangles
                            .iter()
                            .enumerate()
                            .filter(|&(t, _)| surface.triangle_material[t] as usize == material)
                            .flat_map(|(_, tri)| tri.iter().map(|&i| surface.uvs[i as usize])),
                    ));
            let layout = surface.udim_layout(material as u32);
            let of_tiles = layout.map(|l| (0..l.tiles.len()).map(|k| Cell::of(l, k)).collect());
            cells[set] = of_tiles.unwrap_or_else(|| vec![Cell::WHOLE]);
            for (t, tri) in surface.triangles.iter().enumerate() {
                if surface.triangle_material[t] as usize != material {
                    continue;
                }
                let start = vertices.len() as u32;
                order.push(self.from.map_or(t as u32, |f| f[t]));
                let object = surface.triangle_object[t];
                let tile = surface.triangle_tile.get(t).copied().unwrap_or_default();
                match parts.last_mut() {
                    Some(p)
                        if (p.set, p.object, p.tile) == (set, object, tile)
                            && p.vertices.end == start =>
                    {
                        p.vertices.end += 3;
                    }
                    _ => parts.push(Part {
                        vertices: start..start + 3,
                        set,
                        object,
                        tile,
                    }),
                }
                // Where its UVs are, from their place in the texture.
                let cell = cells[set][layout.and_then(|l| l.index(tile)).unwrap_or(0)];
                for (k, &i) in tri.iter().enumerate() {
                    corners.push(i);
                    let i = i as usize;
                    vertices.push(Vertex {
                        position: surface.positions[i].to_array(),
                        normal: surface.normals[i].to_array(),
                        uv: surface.uvs[i].to_array(),
                        tangent: surface
                            .tangents
                            .get(t)
                            .map_or([1.0, 0.0, 0.0, 1.0], |c| c[k].to_array()),
                        sides: self.sides[t],
                        laid: cell.laid(surface.uvs[i]),
                    });
                }
            }
        }
        let vertex = wgpu::BufferUsages::VERTEX;
        let vertices = buffer(
            device,
            queue,
            "vertices",
            bytemuck::cast_slice(&vertices),
            vertex | more,
        );
        // (And no lines along any side.)
        let grey = [128u8, 128, 128, 0].repeat(order.len() * 3);
        let colors = buffer(device, queue, "layout colors", &grey, vertex);

        // Floor grid under the model, cells at a "nice" power of ten around a tenth of its size.
        let (lo, hi) = surface.bounds();
        let size = (hi - lo).max_element().max(1e-3);
        let cell = 10f32.powf((size / 8.0).log10().round());
        let center = Vec3::new((lo.x + hi.x) * 0.5, lo.y, (lo.z + hi.z) * 0.5);
        BuiltMesh {
            mesh: GpuMesh {
                vertices,
                colors,
                order,
                draws: draws(&parts, |_, _, _| true),
                parts,
                grid: (center, cell, size * 4.0),
                ball: ((lo + hi) * 0.5, ((hi - lo).length() * 0.5).max(1e-4)),
                triangles: surface.triangles.len(),
                generation: 0,
            },
            repeat,
            cells,
            corners,
        }
    }
}

fn buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    contents: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (contents.len().max(16) as u64).next_multiple_of(4),
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !contents.is_empty() {
        queue.write_buffer(&b, 0, contents);
    }
    b
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Work {
    count: u32,
    set: u32,
    repeats: u32,
    there: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PlaceRecord {
    at: [f32; 4],
    toward: [f32; 4],
}

/// The finer mesh on the graphics card.
#[derive(Debug)]
pub struct Shape {
    pub(crate) mesh: GpuMesh,
    /// The ball around the model when nothing is moved.
    still: (Vec3, f32),
    read: wgpu::ComputePipeline,
    place: wgpu::ComputePipeline,
    reads: wgpu::Buffer,
    found: wgpu::Buffer,
    places: wgpu::Buffer,
    corners: wgpu::Buffer,
    counts: (u32, u32),
    amounts: Vec<f32>,
    amounts_buffer: Option<wgpu::Buffer>,
    /// A 1x1 stand-in for heights that are not there.
    none: wgpu::Texture,
    /// Heights were read since the vertices were last moved.
    changed: AtomicBool,
    placed: bool,
}

/// Work groups for `count` threads, no more than there may be in a row.
fn groups(count: u32) -> (u32, u32) {
    let all = count.div_ceil(256).max(1);
    let across = all.min(65_535);
    (across, all.div_ceil(across))
}

impl Shape {
    /// The buffers for `fine`, the finer mesh of `model`. (It takes a while: not for the window's
    /// thread.)
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        model: &SurfaceMesh,
        fine: &FineMesh,
        material_to_set: &[Option<usize>],
    ) -> Shape {
        let of_model = polygon_sides(model);
        // (A side inside a triangle of the model is none of its polygon's.)
        let sides: Vec<u32> = fine
            .from
            .iter()
            .zip(&fine.sides)
            .map(|(&t, s)| {
                (0..3)
                    .filter(|&k| s[k] < 3 && of_model[t as usize] >> s[k] & 1 == 1)
                    .fold(0, |all, k| all | 1 << k)
            })
            .collect();
        let storage = wgpu::BufferUsages::STORAGE;
        let built = MeshSource {
            surface: &fine.surface,
            sides: &sides,
            from: Some(&fine.from),
        }
        .build(device, queue, material_to_set, storage);
        let corners: Vec<u32> = built
            .corners
            .iter()
            .map(|&v| fine.place[v as usize])
            .collect();
        let places: Vec<PlaceRecord> = fine
            .at
            .iter()
            .zip(&fine.toward)
            .zip(fine.first.windows(2))
            .map(|((at, toward), w)| PlaceRecord {
                at: at.extend(f32::from_bits(w[0])).to_array(),
                toward: toward.extend(f32::from_bits(w[1] - w[0])).to_array(),
            })
            .collect();
        let slot = |m: u32| material_to_set.get(m as usize).copied().flatten();
        let reads: Vec<[f32; 4]> = fine
            .reads
            .iter()
            .map(|r| {
                // (A material without a Texture Set is read by none, and does not move.)
                let set = slot(r.material).map_or(0, |s| s as u32 + 1);
                [r.uv.x, r.uv.y, f32::from_bits(set), 0.0]
            })
            .collect();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("displace.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let make = |label, bytes: &[u8]| buffer(device, queue, label, bytes, storage);
        Shape {
            still: built.mesh.ball,
            mesh: built.mesh,
            read: pipeline("cs_read"),
            place: pipeline("cs_place"),
            // (New buffers hold zeros: nothing is moved.)
            found: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("heights found"),
                size: (reads.len().max(4) * 4) as u64,
                usage: storage,
                mapped_at_creation: false,
            }),
            counts: (reads.len() as u32, corners.len() as u32),
            reads: make("where heights are read", bytemuck::cast_slice(&reads)),
            places: make("places", bytemuck::cast_slice(&places)),
            corners: make("corners", bytemuck::cast_slice(&corners)),
            amounts: Vec::new(),
            amounts_buffer: None,
            none: device.create_texture(&wgpu::TextureDescriptor {
                label: Some("no heights"),
                size: Default::default(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            }),
            changed: AtomicBool::new(true),
            placed: false,
        }
    }

    pub(crate) fn is_placed(&self) -> bool {
        self.placed
    }

    fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &wgpu::ComputePipeline,
        work: Work,
        entries: &[wgpu::BindGroupEntry<'_>],
    ) {
        let uniform = buffer(
            device,
            queue,
            "displace",
            bytemuck::bytes_of(&work),
            wgpu::BufferUsages::UNIFORM,
        );
        let mut entries = entries.to_vec();
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("displace"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("displace"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("displace"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            let (x, y) = groups(work.count);
            pass.dispatch_workgroups(x, y, 1);
        }
        queue.submit([encoder.finish()]);
    }

    pub(crate) fn take(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        set: usize,
        repeats: bool,
        heights: Option<&wgpu::Texture>,
    ) {
        let work = Work {
            count: self.counts.0,
            set: set as u32 + 1,
            repeats: u32::from(repeats),
            there: u32::from(heights.is_some()),
        };
        let view = heights
            .unwrap_or(&self.none)
            .create_view(&Default::default());
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        self.run(
            device,
            queue,
            &self.read,
            work,
            &[
                entry(1, self.reads.as_entire_binding()),
                entry(2, self.found.as_entire_binding()),
                entry(3, wgpu::BindingResource::TextureView(&view)),
            ],
        );
        self.changed.store(true, Relaxed);
    }

    pub(crate) fn place(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        amounts: &[f32],
    ) -> bool {
        let same = self.amounts == amounts && self.amounts_buffer.is_some();
        if !self.changed.swap(false, Relaxed) && same {
            return false;
        }
        if !same {
            self.amounts = amounts.to_vec();
            // (The first is for what has no Texture Set.)
            let all: Vec<f32> = std::iter::once(0.0)
                .chain(amounts.iter().copied())
                .collect();
            let bytes = bytemuck::cast_slice(&all);
            let usage = wgpu::BufferUsages::STORAGE;
            self.amounts_buffer = Some(buffer(device, queue, "amounts", bytes, usage));
        }
        let Some(amounts_buffer) = &self.amounts_buffer else {
            return false;
        };
        let work = Work {
            count: self.counts.1,
            set: 0,
            repeats: 0,
            there: 1,
        };
        let entry = |binding, b: &'_ wgpu::Buffer| (binding, b.clone());
        let buffers = [
            entry(1, &self.reads),
            entry(2, &self.found),
            entry(4, amounts_buffer),
            entry(5, &self.places),
            entry(6, &self.corners),
            entry(7, &self.mesh.vertices),
        ];
        let entries = buffers.each_ref().map(|(binding, b)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: b.as_entire_binding(),
        });
        self.run(device, queue, &self.place, work, &entries);
        // (Heights are from -1 to 1, and corners move up to twice as far.)
        let far = amounts.iter().map(|a| a.abs()).fold(0.0, f32::max);
        self.mesh.ball = (self.still.0, self.still.1 + 2.0 * far);
        self.placed = true;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_is_valid_bounded_and_laid_out_as_written() {
        let source = shader_source();
        let module = wgpu::naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
        for (name, size) in [
            ("Work", std::mem::size_of::<Work>()),
            ("Place", std::mem::size_of::<PlaceRecord>()),
        ] {
            let (_, ty) = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("no {name}"));
            let wgpu::naga::TypeInner::Struct { span, .. } = &ty.inner else {
                panic!("{name} is a struct");
            };
            assert_eq!(*span as usize, size, "{name}");
        }
        let words = format!(
            "const VERTEX_WORDS: u32 = {}u;",
            std::mem::size_of::<Vertex>() / 4
        );
        let reads = format!(
            "const MAX_READS: u32 = {}u;",
            cadmium_mesh::tessellate::MAX_READS
        );
        assert!(source.contains(&words) && source.contains(&reads));
        assert_eq!(std::mem::offset_of!(Vertex, position), 0);
        assert_eq!(source.matches("for (").count(), 1);
        assert_eq!(
            source.matches("while ").count() + source.matches("loop {").count(),
            0
        );
    }

    #[test]
    fn threads_are_spread_over_rows_of_groups() {
        assert_eq!(groups(0), (1, 1));
        assert_eq!(groups(257), (2, 1));
        for count in [256 * 65_535, 256 * 65_535 + 1, 48_000_000] {
            let (x, y) = groups(count);
            assert!(x <= 65_535 && u64::from(x) * u64::from(y) * 256 >= u64::from(count));
        }
    }
}
