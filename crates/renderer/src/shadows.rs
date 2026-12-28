//! Shadow maps: the model's depth as its lights see it. One larger map for the main light and
//! a small one for each direction that stands for the environment. They are drawn again only when
//! the model, what is shown of it or a light changes, not when the camera moves.

use crate::environment::AMBIENT_LIGHTS;
use glam::{Mat4, Vec3};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub const SHADER_SOURCE: &str = include_str!("../../../shaders/render/shadow.wgsl");
/// Texels a side of the main light's map, and of each of the environment's.
pub const KEY_SIZE: u32 = 2048;
pub const AMBIENT_SIZE: u32 = 512;
/// Uniform buffer offsets are multiples of this.
const STRIDE: u64 = 256;
/// Triangles the environment's maps draw together at most (a bound on the work of one change).
const TRIANGLES: usize = 48_000_000;

/// The view of a light shining from direction `towards` on the ball (`center`, `radius`): its
/// depth is 0 on the light's side and 1 on the far one.
pub fn light_view(towards: Vec3, center: Vec3, radius: f32) -> Mat4 {
    let r = radius * 1.01;
    let up = if towards.y.abs() > 0.99 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let view = glam::camera::rh::view::look_at_mat4(center + towards * r, center, up);
    glam::camera::rh::proj::directx::orthographic(-r, r, -r, r, 0.0, 2.0 * r) * view
}

/// How many of the environment's lights a model of `triangles` triangles gets.
pub fn ambient_count(triangles: usize) -> usize {
    (TRIANGLES / triangles.max(1)).clamp(4, AMBIENT_LIGHTS)
}

/// Vertices to draw, and the maps of their Texture Set if it is cut out.
#[derive(Debug, Clone)]
pub struct Draw {
    pub range: std::ops::Range<u32>,
    pub cut: Option<wgpu::BindGroup>,
}

#[derive(Debug)]
struct Map {
    view: wgpu::TextureView,
    layers: Vec<wgpu::TextureView>,
    /// What the layers were drawn from.
    drawn: String,
}

#[derive(Debug)]
pub(crate) struct Shadows {
    pipeline: wgpu::RenderPipeline,
    /// For what is cut out.
    cut: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pub sampler: wgpu::Sampler,
    key: Map,
    ambient: Map,
}

fn map(device: &wgpu::Device, label: &str, size: u32, layers: u32, array: bool) -> Map {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    Map {
        view: texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(if array {
                wgpu::TextureViewDimension::D2Array
            } else {
                wgpu::TextureViewDimension::D2
            }),
            ..Default::default()
        }),
        layers: (0..layers)
            .map(|k| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: k,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect(),
        drawn: String::new(),
    }
}

impl Shadows {
    pub fn new(device: &wgpu::Device, vertex_stride: u64, maps: &wgpu::BindGroupLayout) -> Shadows {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow light"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(64),
                },
                count: None,
            }],
        });
        let pipeline = |cut: bool| {
            let layouts = [Some(&layout), Some(maps)];
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow"),
                bind_group_layouts: &layouts[..1 + usize::from(cut)],
                immediate_size: 0,
            });
            // (After the position and the normal: `Vertex`.)
            let uv = wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 24,
                shader_location: 1,
            };
            let place = wgpu::vertex_attr_array![0 => Float32x3][0];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("shadow"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(if cut { "vs_cut" } else { "vs_shadow" }),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: vertex_stride,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[place, uv][..1 + usize::from(cut)],
                    })],
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 0,
                        slope_scale: 1.5,
                        clamp: 0.0,
                    },
                }),
                multisample: Default::default(),
                fragment: cut.then(|| wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_cut"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow lights"),
            size: STRIDE * (AMBIENT_LIGHTS as u64 + 1),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow light"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniforms,
                    offset: 0,
                    size: wgpu::BufferSize::new(64),
                }),
            }],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        Shadows {
            pipeline: pipeline(false),
            cut: pipeline(true),
            uniforms,
            bind_group,
            sampler,
            // (Placeholders: a view without shadows never has the real ones made.)
            key: map(device, "main light's shadow", 1, 1, false),
            ambient: map(device, "environment's shadows", 1, 1, true),
        }
    }

    pub fn key_view(&self) -> &wgpu::TextureView {
        &self.key.view
    }

    pub fn ambient_view(&self) -> &wgpu::TextureView {
        &self.ambient.view
    }

    /// Makes the maps at their full size. Returns whether they are new (and must be bound).
    pub fn allocate(&mut self, device: &wgpu::Device) -> bool {
        if self.ambient.layers.len() == AMBIENT_LIGHTS {
            return false;
        }
        self.key = map(device, "main light's shadow", KEY_SIZE, 1, false);
        self.ambient = map(
            device,
            "environment's shadows",
            AMBIENT_SIZE,
            AMBIENT_LIGHTS as u32,
            true,
        );
        true
    }

    /// Draws the maps that are out of date: `views` are the main light's and the environment's,
    /// `model` says which model (and what of it) `draws` of `vertices` are.
    pub fn draw(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        (key, ambient): (Option<Mat4>, &[Mat4]),
        model: &str,
        vertices: &wgpu::Buffer,
        draws: &[Draw],
    ) {
        let mut todo: Vec<(u32, &wgpu::TextureView)> = Vec::new();
        let write = |slot: usize, m: &Mat4| {
            queue.write_buffer(
                &self.uniforms,
                slot as u64 * STRIDE,
                bytemuck::bytes_of(&m.to_cols_array()),
            );
        };
        if let Some(m) = key {
            let drawn = format!("{model} {m:?}");
            if self.key.drawn != drawn {
                self.key.drawn = drawn;
                write(0, &m);
                todo.push((0, &self.key.layers[0]));
            }
        }
        let drawn = format!("{model} {ambient:?}");
        if self.ambient.drawn != drawn {
            self.ambient.drawn = drawn;
            for (k, (m, layer)) in ambient.iter().zip(&self.ambient.layers).enumerate() {
                write(k + 1, m);
                todo.push((k as u32 + 1, layer));
            }
        }
        for (slot, view) in todo {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_vertex_buffer(0, vertices.slice(..));
            pass.set_bind_group(0, &self.bind_group, &[slot * STRIDE as u32]);
            for cut in [false, true] {
                let mut some = draws.iter().filter(|d| d.cut.is_some() == cut).peekable();
                if some.peek().is_none() {
                    continue;
                }
                pass.set_pipeline(if cut { &self.cut } else { &self.pipeline });
                for d in some {
                    if let Some(maps) = &d.cut {
                        pass.set_bind_group(1, maps, &[]);
                    }
                    pass.draw(d.range.clone(), 0..1);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_light_sees_the_whole_ball() {
        let (center, radius) = (Vec3::new(1.0, -2.0, 0.5), 3.0);
        for towards in [Vec3::Y, -Vec3::Y, Vec3::X, Vec3::new(0.3, 0.6, -0.4)] {
            let towards = towards.normalize();
            let m = light_view(towards, center, radius);
            assert!(m.is_finite());
            // The near side is at the near end, the far one at the far end, the sides inside.
            let near = m.project_point3(center + towards * radius);
            let far = m.project_point3(center - towards * radius);
            assert!((0.0..0.02).contains(&near.z) && (0.98..1.0).contains(&far.z));
            for d in [Vec3::X, Vec3::Y, Vec3::Z] {
                for side in [d, -d] {
                    let p = m.project_point3(center + side * radius);
                    assert!(p.x.abs() < 1.0 && p.y.abs() < 1.0, "{p}");
                }
            }
        }
    }

    #[test]
    fn large_models_get_fewer_lights() {
        assert_eq!(ambient_count(0), AMBIENT_LIGHTS);
        assert_eq!(ambient_count(1_000_000), AMBIENT_LIGHTS);
        assert_eq!(ambient_count(4_000_000), 12);
        assert_eq!(ambient_count(100_000_000), 4);
    }
}
