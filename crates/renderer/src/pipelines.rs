//! The render pipelines of the view, each made when it is first needed.

use crate::post::LIGHT_FORMAT;
use crate::{COLOR_FORMAT, DEPTH_FORMAT, SAMPLES, Vertex};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// The view's shader, put together of its parts.
pub fn shader_source() -> String {
    [
        include_str!("../../../shaders/render/frame.wgsl"),
        include_str!("../../../shaders/render/display.wgsl"),
        include_str!("../../../shaders/render/openpbr.wgsl"),
        include_str!("../../../shaders/render/viewport.wgsl"),
    ]
    .join("\n")
}

/// What is drawn, and into what.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    /// As it is shown, into the view's picture.
    Model,
    Background,
    Ground,
    Grid,
    /// As light, for the effects. (`true`: light under surfaces goes to a picture of its own.)
    Light(bool),
    Sky(bool),
    GroundLight(bool),
    /// In front of what is behind it.
    Glass,
    /// What lies over the finished picture.
    Marks,
    /// The cage, seen through.
    Cage,
    /// Only how far off the model is.
    Depth,
    /// The backdrop alone, one sample a pixel.
    Backdrop,
    /// The first three maps at a finer size, with the detail of tiled materials.
    Finer,
    /// One channel of a Texture Set's maps, lying flat.
    Flat,
    /// Another picture, on the model.
    Picture,
}

#[derive(Debug, Clone)]
pub struct Pipelines {
    device: wgpu::Device,
    module: wgpu::ShaderModule,
    pub frame: wgpu::BindGroupLayout,
    pub maps: wgpu::BindGroupLayout,
    pub behind: wgpu::BindGroupLayout,
    pub heights: wgpu::BindGroupLayout,
    made: Made,
}

type Made = Arc<Mutex<HashMap<Kind, Arc<OnceLock<wgpu::RenderPipeline>>>>>;

/// What a shader is given of a picture.
fn picture(
    view_dimension: wgpu::TextureViewDimension,
    sample_type: wgpu::TextureSampleType,
) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type,
        view_dimension,
        multisampled: false,
    }
}

const SMOOTH: wgpu::TextureSampleType = wgpu::TextureSampleType::Float { filterable: true };

fn entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty,
        count: None,
    }
}

fn uniform(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl Pipelines {
    pub fn new(device: &wgpu::Device) -> Pipelines {
        use wgpu::SamplerBindingType::{Comparison, Filtering};
        use wgpu::TextureViewDimension::{D2, D2Array, D3};
        let sampler = |ty| wgpu::BindingType::Sampler(ty);
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let depth = wgpu::TextureSampleType::Depth;
        Pipelines {
            device: device.clone(),
            module: device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("viewport.wgsl"),
                source: wgpu::ShaderSource::Wgsl(shader_source().into()),
            }),
            frame: layout(
                "frame",
                &[
                    uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                    entry(1, picture(D2, SMOOTH)),
                    entry(2, picture(D2, SMOOTH)),
                    entry(3, sampler(Filtering)),
                    entry(4, picture(D2, depth)),
                    entry(5, picture(D2Array, depth)),
                    entry(6, sampler(Comparison)),
                    entry(7, picture(D2, SMOOTH)),
                    entry(8, sampler(Filtering)),
                    entry(9, picture(D3, SMOOTH)),
                ],
            ),
            maps: layout(
                "material maps",
                &[
                    entry(0, picture(D2, SMOOTH)),
                    entry(1, picture(D2, SMOOTH)),
                    entry(2, picture(D2, SMOOTH)),
                    entry(3, sampler(Filtering)),
                    entry(4, picture(D2Array, SMOOTH)),
                    entry(5, picture(D2Array, SMOOTH)),
                    uniform(6, wgpu::ShaderStages::FRAGMENT),
                    entry(7, picture(D2Array, SMOOTH)),
                    entry(8, picture(D2Array, SMOOTH)),
                    entry(9, picture(D2Array, SMOOTH)),
                    uniform(10, wgpu::ShaderStages::FRAGMENT),
                    entry(11, sampler(Filtering)),
                ],
            ),
            behind: layout(
                "behind glass",
                &[entry(0, picture(D2, SMOOTH)), entry(1, sampler(Filtering))],
            ),
            heights: layout(
                "heights",
                &[entry(
                    2,
                    picture(D2, wgpu::TextureSampleType::Float { filterable: false }),
                )],
            ),
            made: Default::default(),
        }
    }

    pub fn get(&self, kind: Kind) -> wgpu::RenderPipeline {
        let slot = {
            let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
            made.entry(kind).or_default().clone()
        };
        slot.get_or_init(|| self.make(kind)).clone()
    }

    /// Makes those the effects need, before they are asked for (in the background).
    pub fn prepare(&self) {
        for kind in [
            Kind::Light(false),
            Kind::Light(true),
            Kind::Glass,
            Kind::Marks,
        ] {
            self.get(kind);
        }
    }

    fn make_finer(&self) -> wgpu::RenderPipeline {
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("finer maps"),
                bind_group_layouts: &[Some(&self.frame), Some(&self.maps)],
                immediate_size: 0,
            });
        let target = |format| Some(wgpu::ColorTargetState::from(format));
        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("finer maps"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.module,
                    entry_point: Some("vs_finer"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<crate::tiles::Cell>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x3],
                    })],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.module,
                    entry_point: Some("fs_finer"),
                    compilation_options: Default::default(),
                    targets: &[
                        target(wgpu::TextureFormat::Rgba8UnormSrgb),
                        target(wgpu::TextureFormat::Rgba8Unorm),
                        target(wgpu::TextureFormat::Rgba8Unorm),
                    ],
                }),
                multiview_mask: None,
                cache: None,
            })
    }

    fn make_flat(&self) -> wgpu::RenderPipeline {
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("maps lying flat"),
                bind_group_layouts: &[Some(&self.frame), Some(&self.maps), Some(&self.heights)],
                immediate_size: 0,
            });
        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("maps lying flat"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.module,
                    entry_point: Some("vs_flat"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<crate::flat::FlatCell>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x4, 1 => Float32x3, 2 => Uint32, 3 => Float32x4],
                    })],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.module,
                    entry_point: Some("fs_flat"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState::from(COLOR_FORMAT))],
                }),
                multiview_mask: None,
                cache: None,
            })
    }

    fn make(&self, kind: Kind) -> wgpu::RenderPipeline {
        if kind == Kind::Finer {
            return self.make_finer();
        }
        if kind == Kind::Flat {
            return self.make_flat();
        }
        let blend = |src, dst| {
            let part = |src_factor| wgpu::BlendComponent {
                src_factor,
                dst_factor: dst,
                operation: wgpu::BlendOperation::Add,
            };
            Some(wgpu::BlendState {
                color: part(src),
                alpha: part(wgpu::BlendFactor::One),
            })
        };
        let see_through = blend(
            wgpu::BlendFactor::SrcAlpha,
            wgpu::BlendFactor::OneMinusSrcAlpha,
        );
        let over = blend(wgpu::BlendFactor::One, wgpu::BlendFactor::OneMinusSrcAlpha);
        // (model, fragment shader, format, second target: written or not, blending, writes depth)
        let (model, fragment, format, second, blend, writes) = match kind {
            Kind::Model => (true, "fs_main", COLOR_FORMAT, None, None, true),
            Kind::Background => (false, "fs_background", COLOR_FORMAT, None, None, false),
            Kind::Ground => (false, "fs_ground", COLOR_FORMAT, None, see_through, false),
            Kind::Grid => (false, "fs_grid", COLOR_FORMAT, None, see_through, false),
            Kind::Light(false) => (true, "fs_light", LIGHT_FORMAT, None, None, true),
            Kind::Light(true) => (true, "fs_light_under", LIGHT_FORMAT, Some(true), None, true),
            Kind::Sky(under) => {
                let second = under.then_some(false);
                (false, "fs_sky", LIGHT_FORMAT, second, None, false)
            }
            Kind::GroundLight(under) => {
                let second = under.then_some(false);
                (false, "fs_ground", LIGHT_FORMAT, second, see_through, false)
            }
            Kind::Glass => (true, "fs_glass", LIGHT_FORMAT, None, None, true),
            // (On the model that is there already: as deep.)
            Kind::Picture => (true, "fs_picture", COLOR_FORMAT, None, None, false),
            Kind::Marks => (true, "fs_marks", COLOR_FORMAT, None, over, false),
            Kind::Cage => (true, "fs_cage", COLOR_FORMAT, None, over, false),
            Kind::Depth => (true, "fs_marks", COLOR_FORMAT, None, None, true),
            Kind::Backdrop | Kind::Finer | Kind::Flat => {
                (false, "fs_background", LIGHT_FORMAT, None, None, false)
            }
        };
        let mut layouts = vec![Some(&self.frame)];
        if model && !matches!(kind, Kind::Marks | Kind::Cage | Kind::Depth) {
            layouts.push(Some(&self.maps));
        }
        if matches!(kind, Kind::Glass | Kind::Picture) {
            layouts.push(Some(&self.behind));
        }
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(fragment),
                bind_group_layouts: &layouts,
                immediate_size: 0,
            });
        let mut targets = vec![Some(wgpu::ColorTargetState {
            format,
            blend,
            write_mask: match kind {
                Kind::Depth => wgpu::ColorWrites::empty(),
                _ => wgpu::ColorWrites::ALL,
            },
        })];
        if let Some(written) = second {
            targets.push(Some(wgpu::ColorTargetState {
                format: LIGHT_FORMAT,
                blend: None,
                write_mask: if written {
                    wgpu::ColorWrites::ALL
                } else {
                    wgpu::ColorWrites::empty()
                },
            }));
        }
        let compare = match kind {
            Kind::Background | Kind::Sky(_) => wgpu::CompareFunction::Always,
            _ if writes => wgpu::CompareFunction::Less,
            _ => wgpu::CompareFunction::LessEqual,
        };
        let buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![
                    0 => Float32x3,
                    1 => Float32x3,
                    2 => Float32x2,
                    3 => Float32x4,
                    4 => Uint32,
                    6 => Float32x3
                ],
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: 4,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![5 => Unorm8x4],
            }),
        ];
        let alone = kind == Kind::Backdrop;
        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fragment),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &self.module,
                    entry_point: Some(match kind {
                        _ if model => "vs_main",
                        Kind::Ground | Kind::GroundLight(_) | Kind::Grid => "vs_grid",
                        _ => "vs_background",
                    }),
                    compilation_options: Default::default(),
                    buffers: if model { &buffers } else { &[] },
                },
                primitive: Default::default(),
                depth_stencil: (!alone).then(|| wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(writes),
                    depth_compare: Some(compare),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: if alone { 1 } else { SAMPLES },
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.module,
                    entry_point: Some(fragment),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
    }
}
