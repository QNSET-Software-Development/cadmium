//! Path tracing on the graphics card (`shaders/render/trace.wgsl`): what it works on, and one turn
//! of every path at a time, in pieces small enough that the screen never waits.

use crate::trace::{SKY, Sky, TraceMesh, View};
use bytemuck::{Pod, Zeroable};
use cadmium_material::color::srgb_to_linear;
use cadmium_material::openpbr::OpacityMode;
use cadmium_material::{ExtraMap, SurfaceSettings};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long one piece of work should take the card.
const PIECE: Duration = Duration::from_millis(8);
/// Pixels a side of the smallest and the first piece.
const LEAST: u32 = 32;
const FIRST: u32 = 128;
const MOST: u32 = 1024;

pub fn shader_source() -> String {
    format!(
        "{}\n{}",
        include_str!("../../../shaders/render/openpbr.wgsl"),
        include_str!("../../../shaders/render/trace.wgsl")
    )
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SceneUniform {
    behind: [f32; 16],
    lights: [[f32; 4]; 2],
    colors: [[f32; 4]; 2],
    size: [u32; 4],
    count: [u32; 4],
    sky: [f32; 4],
    ground: [f32; 4],
    more: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct NodeRecord {
    low: [f32; 3],
    start: u32,
    high: [f32; 3],
    count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct TriRecord {
    n: [[f32; 4]; 3],
    t: [[f32; 4]; 3],
    uv: [f32; 4],
    u2: [f32; 4],
}

/// `Maps` of the shader.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct MapsRecord {
    pub size: [u32; 4],
    pub first: [u32; 4],
    pub extras: [u32; ExtraMap::SURFACE],
    base: [f32; 4],
    more: [f32; 4],
    inside: [f32; 4],
    cloud: [f32; 4],
    radius: [f32; 4],
}

impl MapsRecord {
    /// Maps of `size` whose texels are `first`, rows `stride` apart; whether they repeat, and how
    /// often those after the first three are halved.
    pub fn new(
        size: (u32, u32),
        (repeat, halved): (bool, u32),
        first: [u32; 3],
        stride: u32,
        extras: [u32; ExtraMap::SURFACE],
        s: &SurfaceSettings,
        unit: f32,
    ) -> MapsRecord {
        let [r, g, b] = crate::scatter_radius(s, unit);
        let [cr, cg, cb] = s.transmission_scatter;
        MapsRecord {
            size: [
                size.0,
                size.1,
                u32::from(repeat) | halved << 1,
                match s.opacity {
                    OpacityMode::Blend => 0,
                    OpacityMode::Cutout => 1,
                    OpacityMode::Ignore => 2,
                },
            ],
            first: [first[0], first[1], first[2], stride],
            extras,
            base: [s.ior, s.diffuse_roughness, s.coat_ior, s.coat_darkening],
            more: [s.coat_relief, s.emission, s.cutoff, s.thin_film_ior],
            inside: [
                s.transmission_depth * 0.01 / unit.max(1e-9),
                s.transmission_scatter_anisotropy,
                s.dispersion,
                s.abbe_number,
            ],
            cloud: [cr, cg, cb, f32::from(u8::from(s.thin_walled))],
            radius: [r, g, b, s.subsurface_anisotropy],
        }
    }
}

/// Bytes all paths may take at once: larger pictures are traced a band after another.
const MOST_PATHS: u64 = 384 << 20;
/// Paths each band of such a picture gets before the others have had theirs; then four times as
/// many, and again.
const FIRST_ROUND: u32 = 16;

/// Some rows of the picture, and the samples they get at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Round {
    rows: (u32, u32),
    samples: (u32, u32),
}

/// What is traced one after another for `height` rows (`most` of them at once) to get `samples`.
fn rounds(height: u32, most: u32, samples: u32) -> Vec<Round> {
    let mut out = Vec::new();
    let mut from = 0;
    let mut to = if most >= height { samples } else { FIRST_ROUND };
    while from < samples {
        to = to.min(samples);
        let mut y = 0;
        while y < height {
            let rows = (y, (y + most.max(1)).min(height));
            out.push(Round {
                rows,
                samples: (from, to),
            });
            y = rows.1;
        }
        (from, to) = (to, to.saturating_mul(4));
    }
    // (Taken from the end.)
    out.reverse();
    out
}

/// Bytes of a pixel's path and of its sum.
const PATH: u64 = 96;
pub(crate) const SUM: u64 = 48;

/// The model on the card, ready for rays.
#[derive(Debug, Clone)]
pub struct CardMesh {
    nodes: wgpu::Buffer,
    prims: wgpu::Buffer,
    tris: wgpu::Buffer,
    ball: f32,
    ground: (glam::Vec3, f32),
}

/// What the environment is sampled by, on the card.
#[derive(Debug, Clone)]
pub struct CardSky {
    tables: wgpu::Buffer,
    rest: wgpu::TextureView,
    /// The light a level surface gets.
    level: glam::Vec3,
}

/// The Texture Sets' maps on the card, as they were when they were copied.
#[derive(Debug, Clone)]
pub struct CardMaps {
    texels: wgpu::Buffer,
    maps: wgpu::Buffer,
}

/// Everything on the card that a picture is traced from.
#[derive(Debug, Clone)]
pub struct CardScene {
    pub mesh: CardMesh,
    pub sky: CardSky,
    pub maps: CardMaps,
    /// The environment as a mirror shows it, and as matt surfaces see it.
    pub(crate) whole: wgpu::TextureView,
    pub(crate) matt: wgpu::TextureView,
}

fn storage(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (bytes.len().max(16) as u64).next_multiple_of(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&b, 0, bytes);
    }
    b
}

impl TraceMesh {
    /// Its tree and triangles as the shader takes them.
    fn records(&self) -> (Vec<NodeRecord>, Vec<[[f32; 4]; 3]>, Vec<TriRecord>) {
        let nodes = self
            .bvh()
            .nodes()
            .map(|n| NodeRecord {
                low: n.min.to_array(),
                start: n.start,
                high: n.max.to_array(),
                count: n.count,
            })
            .collect();
        let prims = self
            .bvh()
            .prim_ids()
            .iter()
            .zip(self.bvh().prim_triangles())
            .map(|(&id, t)| {
                [
                    t[0].extend(f32::from_bits(id)).to_array(),
                    t[1].extend(0.0).to_array(),
                    t[2].extend(0.0).to_array(),
                ]
            })
            .collect();
        let tris = (0..self.triangles())
            .map(|k| {
                let (normals, tangents, uvs, set) = self.corner_data(k);
                let flat = self.flat_normal(k).to_array();
                let n = |c: usize| normals[c].extend(flat[c]).to_array();
                let t = |c: usize, w: f32| tangents[c].truncate().extend(w).to_array();
                TriRecord {
                    n: [n(0), n(1), n(2)],
                    t: [t(0, tangents[0].w), t(1, 0.0), t(2, f32::from_bits(set))],
                    uv: [uvs[0].x, uvs[0].y, uvs[1].x, uvs[1].y],
                    u2: [uvs[2].x, uvs[2].y, 0.0, 0.0],
                }
            })
            .collect();
        (nodes, prims, tris)
    }
}

impl CardMesh {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, mesh: &TraceMesh) -> CardMesh {
        let (nodes, prims, tris) = mesh.records();
        CardMesh {
            nodes: storage(device, queue, "tree", bytemuck::cast_slice(&nodes)),
            prims: storage(device, queue, "triangles", bytemuck::cast_slice(&prims)),
            tris: storage(device, queue, "corners", bytemuck::cast_slice(&tris)),
            ball: mesh.ball.1,
            ground: mesh.ground,
        }
    }
}

impl CardSky {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, sky: &Sky) -> CardSky {
        let mut tables: Vec<f32> = (0..256).map(|k| srgb_to_linear(k as f32 / 255.0)).collect();
        tables.extend(&sky.rows);
        tables.extend(&sky.columns);
        debug_assert_eq!(tables.len(), 256 + SKY.1 + SKY.0 * SKY.1);
        let rest = [sky.rest_level()];
        CardSky {
            tables: storage(device, queue, "tables", bytemuck::cast_slice(&tables)),
            rest: crate::environment_texture(device, queue, "sky without its sun", &rest),
            level: sky.on_level_ground(),
        }
    }
}

impl CardMaps {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texels: wgpu::Buffer,
        maps: &[MapsRecord],
    ) -> CardMaps {
        CardMaps {
            texels,
            maps: storage(device, queue, "surfaces", bytemuck::cast_slice(maps)),
        }
    }
}

/// The program, compiled once.
#[derive(Debug, Clone)]
pub struct CardProgram {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl CardProgram {
    pub fn new(device: &wgpu::Device) -> CardProgram {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("trace.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let buffer = |binding, ty| {
            entry(
                binding,
                wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            )
        };
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let texture = |binding| {
            entry(
                binding,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            )
        };
        let sampler = |binding| {
            entry(
                binding,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            )
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("trace"),
            entries: &[
                buffer(0, wgpu::BufferBindingType::Uniform),
                buffer(1, read),
                buffer(2, read),
                buffer(3, read),
                buffer(4, read),
                buffer(5, read),
                buffer(6, read),
                buffer(7, write),
                buffer(8, write),
                texture(9),
                texture(10),
                texture(11),
                sampler(12),
                texture(13),
                sampler(14),
                buffer(15, write),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("trace"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        CardProgram {
            pipeline: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("trace"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("cs_turn"),
                compilation_options: Default::default(),
                cache: None,
            }),
            layout,
        }
    }
}

/// A picture being traced on the card.
#[derive(Debug)]
pub struct CardTracer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    program: Arc<CardProgram>,
    uniforms: wgpu::Buffer,
    group: wgpu::BindGroup,
    tally: wgpu::Buffer,
    answer: wgpu::Buffer,
    /// What it has found: [`crate::Renderer::develop`] shows it.
    pub sums: wgpu::Buffer,
    paths: wgpu::Buffer,
    base: SceneUniform,
    /// What is still to be traced; the last is being traced.
    rounds: Vec<Round>,
    pixels: u64,
    samples: u32,
    /// The side of a piece, as the last ones took their time.
    side: Side,
    ended: u64,
}

/// Uniform buffer offsets are multiples of this.
const STRIDE: u64 = 256;

/// How large pieces are, as they take their time.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Side {
    now: u32,
    /// The fastest of the last pieces of this size, and how many there were.
    best: Duration,
    seen: u32,
}

impl Default for Side {
    fn default() -> Self {
        Side::of(FIRST)
    }
}

impl Side {
    fn of(now: u32) -> Side {
        Side {
            now,
            best: Duration::MAX,
            seen: 0,
        }
    }

    /// A piece took that long. Some wait for others that use the card (the window's frames), so
    /// it is the fastest of a few that counts; but what takes far too long is made smaller at once.
    fn took(&mut self, time: Duration) {
        if time > PIECE * 8 && self.now > LEAST {
            *self = Side::of(self.now / 2);
            return;
        }
        self.best = self.best.min(time);
        self.seen += 1;
        if self.best < PIECE / 4 && self.now < MOST {
            *self = Side::of(self.now * 2);
        } else if self.seen >= 4 {
            let smaller = self.best > PIECE * 2 && self.now > LEAST;
            *self = Side::of(if smaller { self.now / 2 } else { self.now });
        }
    }
}

impl CardTracer {
    /// Bytes the light found for a picture of `size` takes, in one buffer.
    pub fn bytes(size: (u32, u32)) -> u64 {
        u64::from(size.0) * u64::from(size.1) * SUM
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        program: Arc<CardProgram>,
        scene: &CardScene,
        view: &View,
        samples: u32,
        (albedo, tables, sky): (&wgpu::TextureView, &wgpu::Sampler, &wgpu::Sampler),
    ) -> CardTracer {
        let pixels = u64::from(view.size.0) * u64::from(view.size.1);
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        // (New buffers hold nothing but zeros: every path is to begin.)
        let kept = wgpu::BufferUsages::STORAGE;
        let row = u64::from(view.size.0) * PATH;
        let most = MOST_PATHS
            .min(device.limits().max_storage_buffer_binding_size)
            .min(device.limits().max_buffer_size);
        let rows = ((most / row).max(1) as u32).min(view.size.1);
        let rounds = rounds(view.size.1, rows, samples);
        let paths = buffer("paths", u64::from(rows) * row, kept);
        let sums = buffer(
            "traced light",
            pixels * SUM,
            kept | wgpu::BufferUsages::COPY_SRC,
        );
        let tally = buffer("tally", 16, kept | wgpu::BufferUsages::COPY_SRC);
        let answer = buffer("tally, read", 16, wgpu::BufferUsages::MAP_READ);
        let uniforms = buffer("trace", STRIDE, wgpu::BufferUsages::UNIFORM);
        let (sin, cos) = view.rotation.to_radians().sin_cos();
        let light = |k: usize| {
            let (l, c, wide) = view.lights[k];
            (l.extend(wide).to_array(), c.extend(0.0).to_array())
        };
        let weigh = glam::Vec3::new(0.2126, 0.7152, 0.0722);
        let lamps: f32 = view
            .lights
            .iter()
            .map(|(l, c, _)| c.dot(weigh) * l.y.max(0.0) / std::f32::consts::PI)
            .sum();
        let base = SceneUniform {
            behind: view.behind().to_cols_array(),
            lights: [light(0).0, light(1).0],
            colors: [light(0).1, light(1).1],
            size: [view.size.0, view.size.1, 0, 0],
            count: [samples, view.settings.bounces, 0, 0],
            sky: [view.intensity, cos, sin, view.backdrop.unwrap_or(-1.0)],
            ground: scene.mesh.ground.0.extend(scene.mesh.ground.1).to_array(),
            more: [
                view.ground.unwrap_or(0.0),
                (scene.sky.level.dot(weigh) * view.intensity + lamps).max(1e-6),
                3e-5 * scene.mesh.ball,
                view.settings.clamp,
            ],
        };
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let texture = wgpu::BindingResource::TextureView;
        let sampler = wgpu::BindingResource::Sampler;
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("trace"),
            layout: &program.layout,
            entries: &[
                entry(0, uniforms.as_entire_binding()),
                entry(1, scene.mesh.nodes.as_entire_binding()),
                entry(2, scene.mesh.prims.as_entire_binding()),
                entry(3, scene.mesh.tris.as_entire_binding()),
                entry(4, scene.maps.texels.as_entire_binding()),
                entry(5, scene.maps.maps.as_entire_binding()),
                entry(6, scene.sky.tables.as_entire_binding()),
                entry(7, paths.as_entire_binding()),
                entry(8, sums.as_entire_binding()),
                entry(9, texture(&scene.whole)),
                entry(10, texture(&scene.sky.rest)),
                entry(11, texture(&scene.matt)),
                entry(12, sampler(sky)),
                entry(13, texture(albedo)),
                entry(14, sampler(tables)),
                entry(15, tally.as_entire_binding()),
            ],
        });
        CardTracer {
            device: device.clone(),
            queue: queue.clone(),
            program,
            uniforms,
            group,
            tally,
            answer,
            sums,
            paths,
            base,
            rounds,
            pixels,
            samples,
            side: Side::default(),
            ended: 0,
        }
    }

    /// Takes every path one turn further, piece by piece, waiting for each: the card is never
    /// given more than one piece ahead. Returns whether any path is left. Stops early when `stop`
    /// says so.
    ///
    /// (Of the program's device: whoever else uses it is served between two pieces.)
    pub fn turn(&mut self, stop: &dyn Fn() -> bool) -> bool {
        let Some(&round) = self.rounds.last() else {
            return false;
        };
        self.queue.write_buffer(&self.tally, 0, &[0u8; 16]);
        self.base.count = [
            round.samples.1,
            self.base.count[1],
            round.samples.0,
            round.rows.0,
        ];
        let w = self.base.size[0];
        let all = self.base.size[1];
        let (mut y, h) = round.rows;
        while y < h {
            // (All pieces of a row are as high.)
            let side = self.side.now;
            let mut x = 0;
            while x < w {
                if stop() {
                    return false;
                }
                self.base.size = [w, all, x, y];
                self.queue
                    .write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&self.base));
                let wide = side.min(w - x);
                let high = side.min(h - y);
                let last = x + side >= w && y + side >= h;
                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("trace"),
                        });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("trace"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.program.pipeline);
                    pass.set_bind_group(0, &self.group, &[]);
                    pass.dispatch_workgroups(wide.div_ceil(8), high.div_ceil(8), 1);
                }
                if last {
                    encoder.copy_buffer_to_buffer(&self.tally, 0, &self.answer, 0, 16);
                }
                let started = Instant::now();
                let piece = self.queue.submit([encoder.finish()]);
                if !self.wait(piece) {
                    return false;
                }
                let took = started.elapsed();
                // (Pieces at the edges say little.)
                if wide == side && high == side {
                    self.side.took(took);
                }
                x += side;
            }
            y += side;
        }
        let Some([busy, ended]) = self.read_tally() else {
            return false;
        };
        self.ended += u64::from(ended);
        if busy == 0 {
            self.rounds.pop();
            if !self.rounds.is_empty() {
                // The next band begins anew.
                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("next band"),
                        });
                encoder.clear_buffer(&self.paths, 0, None);
                self.queue.submit([encoder.finish()]);
            }
        }
        !self.rounds.is_empty()
    }

    /// Waits for what was submitted, and not for what others submit after it (the window's frames).
    fn wait(&self, submission: wgpu::SubmissionIndex) -> bool {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .is_ok()
    }

    fn read_tally(&self) -> Option<[u32; 2]> {
        let slice = self.answer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        // (The last piece is done: the answer is there, unless another thread is just looking.)
        self.device.poll(wgpu::PollType::Poll).ok()?;
        let mapped = match rx.try_recv() {
            Ok(r) => r,
            Err(_) => {
                self.device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
                rx.recv().ok()?
            }
        };
        mapped.ok()?;
        let read = slice
            .get_mapped_range()
            .ok()
            .map(|data| bytemuck::cast_slice::<u8, u32>(&data)[..2].to_vec());
        self.answer.unmap();
        read.map(|v| [v[0], v[1]])
    }

    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub(crate) fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Of the picture, in pixels.
    pub(crate) fn width(&self) -> u32 {
        self.base.size[0]
    }

    /// How many samples the pixels have had, on average, and how many they get.
    pub fn progress(&self) -> (f32, u32) {
        (self.ended as f32 / self.pixels as f32, self.samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_are_as_large_as_the_card_is_fast() {
        let ms = Duration::from_millis;
        let mut side = Side::default();
        // Quick ones grow, up to the largest.
        for _ in 0..10 {
            side.took(ms(1));
        }
        assert_eq!(side.now, MOST);
        // One that waited for others changes nothing, unless it was very long.
        side = Side::of(MOST);
        for t in [5, 30, 30, 30, 30, 5, 30, 6] {
            side.took(ms(t));
        }
        assert_eq!(side.now, MOST);
        side.took(ms(100));
        assert_eq!(side.now, MOST / 2);
        // All slow: smaller, down to the least.
        for _ in 0..4 {
            side.took(ms(20));
        }
        assert_eq!(side.now, MOST / 4);
        for _ in 0..20 {
            side.took(ms(500));
        }
        assert_eq!(side.now, LEAST);
    }

    #[test]
    fn large_pictures_are_traced_in_bands() {
        // One band gets all at once.
        let one = Round {
            rows: (0, 100),
            samples: (0, 500),
        };
        assert_eq!(rounds(100, 100, 500), [one]);
        // More of them take turns; each row gets each sample once.
        for (height, most, samples) in [(100, 30, 500), (7, 1, 3), (64, 63, 16), (10, 4, 17)] {
            let mut had = vec![0; height as usize];
            let all = rounds(height, most, samples);
            assert_eq!(all.last().map(|r| r.rows.0), Some(0));
            for r in all.iter().rev() {
                assert!(r.rows.1 - r.rows.0 <= most && r.samples.0 < r.samples.1);
                for n in &mut had[r.rows.0 as usize..r.rows.1 as usize] {
                    assert_eq!(*n, r.samples.0);
                    *n = r.samples.1;
                }
            }
            assert!(had.iter().all(|&n| n == samples), "{had:?}");
        }
        assert!(rounds(10, 4, 0).is_empty());
    }

    #[test]
    fn the_shader_is_valid_bounded_and_laid_out_as_written() {
        let source = shader_source();
        let module = wgpu::naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
        for (name, size) in [
            ("Scene", std::mem::size_of::<SceneUniform>()),
            ("Node", std::mem::size_of::<NodeRecord>()),
            ("Tri", std::mem::size_of::<TriRecord>()),
            ("Maps", std::mem::size_of::<MapsRecord>()),
            ("Path", PATH as usize),
            ("Sum", SUM as usize),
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
        // What one thread does in a dispatch is bounded, by constants the processor's version has.
        let trace = include_str!("../../../shaders/render/trace.wgsl");
        assert_eq!(
            trace.matches("while ").count() + trace.matches("loop {").count(),
            0
        );
        let mut loops = 0;
        for l in trace
            .lines()
            .filter(|l| l.trim_start().starts_with("for ("))
        {
            let bound = l.split(';').nth(1).expect("a condition").trim();
            let known = ["32u", "8u", "3u", "MAX_CUT", "MAX_STEPS && height > 0u"];
            let known = known.iter().any(|b| bound.ends_with(&format!("< {b}")));
            assert!(known || bound == "j < min(node.count, 8u)", "{l}");
            loops += 1;
        }
        assert_eq!(loops, 8, "a loop these checks do not know");
        for line in [
            "const MAX_STEPS: u32 = 2048u;",
            "const MAX_CUT: u32 = 16u;",
            &format!("const MAX_SCATTERS: u32 = {}u;", crate::trace::MAX_SCATTERS),
            &format!("const SKY_COLUMNS: u32 = {}u;", SKY.0),
            &format!("const SKY_ROWS: u32 = {}u;", SKY.1),
        ] {
            assert!(trace.contains(line), "the shader lacks `{line}`");
        }
        assert_eq!(crate::trace::MAX_CUT, 16);
    }
}
