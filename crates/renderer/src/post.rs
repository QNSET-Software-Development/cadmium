//! The passes between the scene's light and the screen (`shaders/render/post.wgsl`): one picture's
//! light and depth in, the finished picture out. The view draws the light
//! ([`crate::Renderer::render`]) or follows it ([`crate::trace`]); both are developed here.

use crate::effects::Effects;
use bytemuck::{Pod, Zeroable};
use cadmium_material::display::DisplayTransform;
use glam::Mat4;
use std::cell::RefCell;
use std::collections::HashMap;

pub const LIGHT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const DISTANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// Texture Sets whose light spreads by numbers of their own (more use the last one's).
pub const MAX_SCATTERING: usize = 64;
/// Most halvings of the picture that bloom is made of.
const LEVELS: u32 = 7;
/// Halvings of the picture that rough glass sees through.
const BEHIND_LEVELS: u32 = 7;
/// The largest blur of what is out of focus, in pixels.
const MAX_BLUR: f32 = 64.0;

/// The shader, with the display transforms before it.
pub fn shader_source() -> String {
    // (It has a table and a sampler of its own names, and no frame: `shown` is left out.)
    let display = include_str!("../../../shaders/render/display.wgsl");
    let display = &display[..display
        .find("// Light as the view's transform")
        .expect("last")];
    format!(
        "{display}\n{}",
        include_str!("../../../shaders/render/post.wgsl")
    )
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Uniform {
    size: [f32; 4],
    depth: [f32; 4],
    bloom: [f32; 4],
    glare: [f32; 4],
    focus: [f32; 4],
    lens: [f32; 4],
    finish: [f32; 4],
    grade: [f32; 4],
    tone: [f32; 4],
    background: [f32; 4],
    show: [f32; 4],
    radius: [[f32; 4]; MAX_SCATTERING],
}

/// What a picture is developed with.
#[derive(Debug, Clone)]
pub struct Develop<'a> {
    pub size: (u32, u32),
    pub effects: Effects,
    pub transform: DisplayTransform,
    pub exposure: f32,
    pub projection: Mat4,
    /// How far the camera is from the point it turns about.
    pub distance: f32,
    /// How far light gets under the surface of each Texture Set (counted from 1).
    pub radius: &'a [[f32; 3]],
    /// The picture has no background, and keeps how far the scene covers it.
    pub bare: bool,
    /// Another number, another grain.
    pub seed: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Blend {
    None,
    Add,
    Over,
}

type PassKey = (&'static str, Vec<wgpu::TextureFormat>, Blend);

#[derive(Debug)]
pub(crate) struct Post {
    device: wgpu::Device,
    queue: wgpu::Queue,
    module: wgpu::ShaderModule,
    clamp: wgpu::Sampler,
    pipelines: RefCell<HashMap<PassKey, wgpu::RenderPipeline>>,
    /// Pictures between passes, by name; kept while their size stays.
    textures: RefCell<HashMap<String, wgpu::Texture>>,
    uniform: wgpu::Buffer,
}

/// A binding of `post.wgsl`.
type Input<'a> = (u32, wgpu::BindingResource<'a>);

fn texture(v: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(v)
}

fn view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&Default::default())
}

fn level(t: &wgpu::Texture, k: u32) -> wgpu::TextureView {
    t.create_view(&wgpu::TextureViewDescriptor {
        base_mip_level: k,
        mip_level_count: Some(1),
        ..Default::default()
    })
}

fn half((w, h): (u32, u32)) -> (u32, u32) {
    ((w / 2).max(1), (h / 2).max(1))
}

impl Post {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Post {
        Post {
            device: device.clone(),
            queue: queue.clone(),
            module: device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("post.wgsl"),
                source: wgpu::ShaderSource::Wgsl(shader_source().into()),
            }),
            clamp: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("post"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            pipelines: Default::default(),
            textures: Default::default(),
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("effects"),
                size: std::mem::size_of::<Uniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }

    /// How pictures are read between their pixels and levels.
    pub fn sampler_between(&self) -> &wgpu::Sampler {
        &self.clamp
    }

    /// Gives the memory of the pictures between passes back.
    pub fn rest(&self) {
        self.textures.borrow_mut().clear();
    }

    /// The picture `name`, made anew when it is of another size.
    pub fn texture(
        &self,
        name: &str,
        (width, height): (u32, u32),
        format: wgpu::TextureFormat,
        levels: u32,
        samples: u32,
    ) -> wgpu::Texture {
        let mut all = self.textures.borrow_mut();
        let there = all.get(name).filter(|t| {
            (t.width(), t.height(), t.format()) == (width, height, format)
                && (t.mip_level_count(), t.sample_count()) == (levels, samples)
        });
        if let Some(t) = there {
            return t.clone();
        }
        let t = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(name),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | if samples == 1 {
                    wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST
                } else {
                    wgpu::TextureUsages::empty()
                },
            view_formats: &[],
        });
        all.insert(name.to_owned(), t.clone());
        t
    }

    /// Runs the pass `entry` over all of `targets`.
    fn pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        entry: &'static str,
        targets: &[(&wgpu::TextureView, wgpu::TextureFormat)],
        blend: Blend,
        inputs: &[Input<'_>],
    ) {
        let formats: Vec<_> = targets.iter().map(|(_, f)| *f).collect();
        let pipeline = self
            .pipelines
            .borrow_mut()
            .entry((entry, formats.clone(), blend))
            .or_insert_with(|| self.pipeline(entry, &formats, blend))
            .clone();
        let entries: Vec<wgpu::BindGroupEntry<'_>> = inputs
            .iter()
            .map(|(binding, resource)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: resource.clone(),
            })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let attachments: Vec<_> = targets
            .iter()
            .map(|(view, _)| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: match blend {
                            Blend::None => wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            _ => wgpu::LoadOp::Load,
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })
            })
            .collect();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(entry),
            color_attachments: &attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }

    fn pipeline(
        &self,
        entry: &'static str,
        formats: &[wgpu::TextureFormat],
        blend: Blend,
    ) -> wgpu::RenderPipeline {
        let one = |dst| wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: dst,
            operation: wgpu::BlendOperation::Add,
        };
        let state = |dst| wgpu::BlendState {
            color: one(dst),
            alpha: one(dst),
        };
        let targets: Vec<_> = formats
            .iter()
            .map(|&format| {
                Some(wgpu::ColorTargetState {
                    format,
                    blend: match blend {
                        Blend::None => None,
                        Blend::Add => Some(state(wgpu::BlendFactor::One)),
                        Blend::Over => Some(state(wgpu::BlendFactor::OneMinusSrcAlpha)),
                    },
                    write_mask: wgpu::ColorWrites::ALL,
                })
            })
            .collect();
        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &self.module,
                    entry_point: Some("vs_full"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
    }

    /// Sets what the passes after it work with.
    pub fn begin(&self, d: &Develop<'_>) {
        let (w, h) = (d.size.0 as f32, d.size.1 as f32);
        let e = d.effects;
        let e = if e.on { e } else { Effects::default() };
        let on = |on: bool, v: f32| if on { v } else { 0.0 };
        let p = d.projection.to_cols_array_2d();
        let grade = if e.color.on {
            e.color
        } else {
            Default::default()
        };
        let mut radius = [[0.0; 4]; MAX_SCATTERING];
        for (slot, r) in radius.iter_mut().skip(1).zip(d.radius) {
            *slot = [r[0], r[1], r[2], 0.0];
        }
        let widest = MAX_BLUR.min(0.05 * h);
        let uniform = Uniform {
            size: [w, h, 1.0 / w, 1.0 / h],
            depth: [-p[3][2], -p[3][3], p[2][3], p[2][2]],
            bloom: [
                on(e.bloom.on, e.bloom.strength),
                e.bloom.threshold.max(0.0),
                e.bloom.radius.clamp(0.0, 1.0),
                0.0,
            ],
            glare: [on(e.glare.on, e.glare.strength), 0.0, 0.0, 0.0],
            focus: [
                (e.focus.distance * d.distance).max(1e-6),
                on(e.focus.on, 0.08 * h * e.focus.blur * e.focus.blur),
                widest,
                on(e.glare.on, e.glare.ghosts * 0.5),
            ],
            lens: [
                on(e.vignette.on, e.vignette.strength),
                e.vignette.softness.clamp(0.02, 1.0),
                on(e.fringe.on, 0.03 * e.fringe.strength),
                on(e.distortion.on, 0.6 * e.distortion.amount),
            ],
            finish: [
                on(e.sharpen.on, e.sharpen.strength),
                on(e.grain.on, e.grain.strength),
                e.grain.size.max(1.0),
                d.seed,
            ],
            grade: [
                grade.temperature,
                grade.tint,
                grade.contrast.max(0.0),
                grade.saturation.max(0.0),
            ],
            tone: [
                grade.brightness.max(0.0),
                grade.gamma,
                grade.shadows,
                grade.highlights,
            ],
            background: [f32::from(u8::from(d.bare)), 0.0, 0.0, 0.0],
            show: [
                d.transform as u32 as f32,
                d.exposure,
                p[1][1] * 0.5 * h,
                // (Without perspective, distances do not make things smaller.)
                f32::from(u8::from(p[2][3] == 0.0)),
            ],
            radius,
        };
        self.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
    }

    fn fx(&self) -> Input<'_> {
        (0, self.uniform.as_entire_binding())
    }

    fn sampler(&self) -> Input<'_> {
        (2, wgpu::BindingResource::Sampler(&self.clamp))
    }

    fn step(&self, v: [f32; 4]) -> wgpu::Buffer {
        let b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("step"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&b, 0, bytemuck::bytes_of(&v));
        b
    }

    /// Makes one sample of the pixel's four: the light and the depth, and with `under` the light
    /// under surfaces, which it spreads. Returns the light.
    pub fn resolve(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        name: &str,
        light4: &wgpu::TextureView,
        depth4: &wgpu::TextureView,
        under4: Option<&wgpu::TextureView>,
    ) -> (wgpu::Texture, wgpu::Texture) {
        let light = self.texture(&format!("{name} light"), size, LIGHT_FORMAT, 1, 1);
        let depth = self.texture("distance", size, DISTANCE_FORMAT, 1, 1);
        let (light_view, depth_view) = (view(&light), view(&depth));
        let mut inputs = vec![self.fx(), (7, texture(light4)), (9, texture(depth4))];
        let mut targets = vec![(&light_view, LIGHT_FORMAT), (&depth_view, DISTANCE_FORMAT)];
        let Some(under4) = under4 else {
            self.pass(encoder, "fs_resolve", &targets, Blend::None, &inputs);
            return (light, depth);
        };
        let under = self.texture("under", size, LIGHT_FORMAT, 1, 1);
        let under_view = view(&under);
        targets.push((&under_view, LIGHT_FORMAT));
        inputs.push((8, texture(under4)));
        self.pass(encoder, "fs_resolve_under", &targets, Blend::None, &inputs);
        let spread = self.texture("spread light", size, LIGHT_FORMAT, 1, 1);
        self.pass(
            encoder,
            "fs_scatter",
            &[(&view(&spread), LIGHT_FORMAT)],
            Blend::None,
            &[
                self.fx(),
                (3, texture(&light_view)),
                (4, texture(&depth_view)),
                (5, texture(&under_view)),
            ],
        );
        (spread, depth)
    }

    /// Light and depth of what was traced into `sums`.
    pub fn gather(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        sums: &wgpu::Buffer,
    ) -> (wgpu::Texture, wgpu::Texture) {
        let light = self.texture("scene light", size, LIGHT_FORMAT, 1, 1);
        let depth = self.texture("distance", size, DISTANCE_FORMAT, 1, 1);
        self.pass(
            encoder,
            "fs_gather",
            &[
                (&view(&light), LIGHT_FORMAT),
                (&view(&depth), DISTANCE_FORMAT),
            ],
            Blend::None,
            &[self.fx(), (12, sums.as_entire_binding())],
        );
        (light, depth)
    }

    /// `light`, and blurrier and blurrier pictures of it in the levels of one texture.
    pub fn behind(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        light: &wgpu::Texture,
    ) -> wgpu::Texture {
        let levels = (size.0.max(size.1).ilog2() + 1).min(BEHIND_LEVELS);
        let t = self.texture("behind", size, LIGHT_FORMAT, levels, 1);
        encoder.copy_texture_to_texture(
            light.as_image_copy(),
            t.as_image_copy(),
            wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
        );
        for k in 1..levels {
            self.pass(
                encoder,
                "fs_down",
                &[(&level(&t, k), LIGHT_FORMAT)],
                Blend::None,
                &[
                    self.sampler(),
                    (3, wgpu::BindingResource::TextureView(&level(&t, k - 1))),
                ],
            );
        }
        t
    }

    /// Layer `layer` of `texture` (8 bits a value), halved `times` along both sides. (`color`: its
    /// values are sRGB, and are averaged as light.)
    pub fn shrunk(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        layer: u32,
        color: bool,
        times: u32,
    ) -> wgpu::Texture {
        let format = match color {
            true => wgpu::TextureFormat::Rgba8UnormSrgb,
            false => wgpu::TextureFormat::Rgba8Unorm,
        };
        let mut from = texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(format),
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let (mut w, mut h) = (texture.width(), texture.height());
        for _ in 1..times.max(1) {
            // (Halved once and once again.)
            (w, h) = ((w / 2).max(1), (h / 2).max(1));
            let t = self.halved((w, h), format);
            self.halve(encoder, &from, &t, format);
            from = view(&t);
        }
        let t = self.halved(((w / 2).max(1), (h / 2).max(1)), format);
        self.halve(encoder, &from, &t, format);
        t
    }

    fn halved(&self, (width, height): (u32, u32), format: wgpu::TextureFormat) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("a smaller map"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    fn halve(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        from: &wgpu::TextureView,
        to: &wgpu::Texture,
        format: wgpu::TextureFormat,
    ) {
        self.pass(
            encoder,
            "fs_half",
            &[(&view(to), format)],
            Blend::None,
            &[self.sampler(), (3, texture(from))],
        );
    }

    /// `front` (light, and how far it covers) over `behind`.
    pub fn over(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        size: (u32, u32),
        behind: &wgpu::Texture,
        front: &wgpu::Texture,
    ) -> wgpu::Texture {
        let out = self.texture("light with glass", size, LIGHT_FORMAT, 1, 1);
        self.pass(
            encoder,
            "fs_over",
            &[(&view(&out), LIGHT_FORMAT)],
            Blend::None,
            &[(3, texture(&view(behind))), (4, texture(&view(front)))],
        );
        out
    }

    /// Develops the picture whose light and depth these are into `target`, over `backdrop` (as it
    /// is shown). After [`Post::begin`].
    #[allow(clippy::too_many_arguments)]
    pub fn develop(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        d: &Develop<'_>,
        light: &wgpu::Texture,
        depth: &wgpu::Texture,
        backdrop: &wgpu::TextureView,
        display: (&wgpu::TextureView, &wgpu::Sampler),
        target: (&wgpu::TextureView, wgpu::TextureFormat),
    ) {
        let e = if d.effects.on {
            d.effects
        } else {
            Effects::default()
        };
        let mut light = light.clone();
        if e.focus.on && e.focus.blur > 0.0 {
            let tiles = (d.size.0.div_ceil(16), d.size.1.div_ceil(16));
            let blurry = self.texture("blurry", tiles, DISTANCE_FORMAT, 1, 1);
            self.pass(
                encoder,
                "fs_blurry",
                &[(&view(&blurry), DISTANCE_FORMAT)],
                Blend::None,
                &[self.fx(), (4, texture(&view(depth)))],
            );
            let sharp = self.texture("in focus", d.size, LIGHT_FORMAT, 1, 1);
            self.pass(
                encoder,
                "fs_focus",
                &[(&view(&sharp), LIGHT_FORMAT)],
                Blend::None,
                &[
                    self.fx(),
                    (3, texture(&view(&light))),
                    (4, texture(&view(depth))),
                    (5, texture(&view(&blurry))),
                ],
            );
            light = sharp;
        }
        let black = self.texture("black", (1, 1), LIGHT_FORMAT, 1, 1);
        let (mut bloom, mut glare) = (black.clone(), black);
        if e.bloom.on || e.glare.on {
            let first = half(d.size);
            let levels = (first.0.min(first.1).max(2).ilog2()).clamp(1, LEVELS);
            let down = self.texture("bright", first, LIGHT_FORMAT, levels, 1);
            self.pass(
                encoder,
                "fs_bright",
                &[(&level(&down, 0), LIGHT_FORMAT)],
                Blend::None,
                &[self.fx(), self.sampler(), (3, texture(&view(&light)))],
            );
            if e.glare.on && e.glare.strength > 0.0 {
                glare = self.rays(encoder, &e, &level(&down, 0), first);
            }
            for k in 1..levels {
                self.pass(
                    encoder,
                    "fs_down",
                    &[(&level(&down, k), LIGHT_FORMAT)],
                    Blend::None,
                    &[self.sampler(), (3, texture(&level(&down, k - 1)))],
                );
            }
            let up = self.texture("bloom", first, LIGHT_FORMAT, levels, 1);
            let wide = self.step([0.0, 0.0, 0.0, 0.25 + 0.7 * e.bloom.radius.clamp(0.0, 1.0)]);
            for k in (0..levels.saturating_sub(1)).rev() {
                let below = if k + 2 == levels {
                    level(&down, k + 1)
                } else {
                    level(&up, k + 1)
                };
                self.pass(
                    encoder,
                    "fs_up",
                    &[(&level(&up, k), LIGHT_FORMAT)],
                    Blend::None,
                    &[
                        (1, wide.as_entire_binding()),
                        self.sampler(),
                        (3, texture(&below)),
                        (4, texture(&level(&down, k))),
                    ],
                );
            }
            bloom = up;
        }
        self.pass(
            encoder,
            "fs_develop",
            &[target],
            Blend::None,
            &[
                self.fx(),
                self.sampler(),
                (3, texture(&view(&light))),
                (4, texture(&level(&bloom, 0))),
                (5, texture(&view(&glare))),
                (6, texture(backdrop)),
                (10, texture(display.0)),
                (11, wgpu::BindingResource::Sampler(display.1)),
            ],
        );
    }

    /// Rays from what is bright in `bright`.
    fn rays(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        e: &Effects,
        bright: &wgpu::TextureView,
        size: (u32, u32),
    ) -> wgpu::Texture {
        let size = half(size);
        let sum = self.texture("glare", size, LIGHT_FORMAT, 1, 1);
        // (Cleared by drawing the bright parts once, faintly.)
        let faint = self.step([0.0, 0.0, 0.0, 0.0]);
        let sum_view = view(&sum);
        self.pass(
            encoder,
            "fs_add",
            &[(&sum_view, LIGHT_FORMAT)],
            Blend::None,
            &[
                (1, faint.as_entire_binding()),
                self.sampler(),
                (3, texture(bright)),
            ],
        );
        let rays = e.glare.rays.clamp(1, 12);
        let share = self.step([0.0, 0.0, 0.0, 1.0]);
        for k in 0..rays {
            let a = (e.glare.angle + 360.0 * k as f32 / rays as f32).to_radians();
            let fade = 0.8 + 0.19 * e.glare.length.clamp(0.0, 1.0);
            let mut from = bright.clone();
            for pass in 0..4u32 {
                let reach = 4f32.powi(pass as i32);
                let to = self.texture(&format!("ray {}", pass % 2), size, LIGHT_FORMAT, 1, 1);
                // (The first pass reads the bright parts, twice as large.)
                let texel = if pass == 0 { 2.0 } else { 1.0 };
                let step = self.step([
                    a.cos() * reach * texel,
                    -a.sin() * reach * texel,
                    fade.powf(reach),
                    0.0,
                ]);
                let to_view = view(&to);
                self.pass(
                    encoder,
                    "fs_streak",
                    &[(&to_view, LIGHT_FORMAT)],
                    Blend::None,
                    &[
                        (1, step.as_entire_binding()),
                        self.sampler(),
                        (3, texture(&from)),
                    ],
                );
                from = to_view;
            }
            self.pass(
                encoder,
                "fs_add",
                &[(&sum_view, LIGHT_FORMAT)],
                Blend::Add,
                &[
                    (1, share.as_entire_binding()),
                    self.sampler(),
                    (3, texture(&from)),
                ],
            );
        }
        sum
    }

    /// Lays `overlay` over `target`.
    pub fn lay(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        overlay: &wgpu::TextureView,
        target: (&wgpu::TextureView, wgpu::TextureFormat),
    ) {
        self.pass(
            encoder,
            "fs_lay",
            &[target],
            Blend::Over,
            &[(3, wgpu::BindingResource::TextureView(overlay))],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let (_, ty) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("Effects"))
            .expect("Effects");
        let wgpu::naga::TypeInner::Struct { members, span } = &ty.inner else {
            panic!("a struct");
        };
        assert_eq!(*span as usize, std::mem::size_of::<Uniform>());
        for (field, at) in [
            ("depth", std::mem::offset_of!(Uniform, depth)),
            ("focus", std::mem::offset_of!(Uniform, focus)),
            ("grade", std::mem::offset_of!(Uniform, grade)),
            ("show", std::mem::offset_of!(Uniform, show)),
            ("radius", std::mem::offset_of!(Uniform, radius)),
        ] {
            let m = members.iter().find(|m| m.name.as_deref() == Some(field));
            assert_eq!(m.expect(field).offset as usize, at, "{field}");
        }
        // No pixel's work depends on anything but small constants.
        let post = include_str!("../../../shaders/render/post.wgsl");
        assert_eq!(
            post.matches("while ").count() + post.matches("loop ").count(),
            0
        );
        for l in post.lines().filter(|l| l.contains("for (")) {
            let end = l.split(';').nth(1).expect("a condition").trim();
            let bound = end.rsplit(' ').next().expect("a bound");
            let small = bound.parse::<i32>().is_ok_and(|n| n <= 8);
            assert!(
                small || ["SCATTER_TAPS", "FOCUS_TAPS"].contains(&bound),
                "{l}"
            );
        }
        assert!(post.contains("const SCATTER_TAPS: u32 = 40u;"));
        assert!(post.contains("const FOCUS_TAPS: u32 = 64u;"));
    }

    /// The numbers the shader finds distances with are those of the projection.
    #[test]
    fn distances_are_found_again() {
        let mut camera = crate::OrbitCamera::default();
        for ortho in [false, true] {
            camera.ortho = ortho;
            let m = camera.projection(1.5);
            let p = m.to_cols_array_2d();
            for far in [0.5f32, 1.0, 3.0] {
                let z = far * camera.distance;
                let q = m * glam::Vec4::new(0.1, 0.2, -z, 1.0);
                let d = q.z / q.w;
                let x = [-p[3][2], -p[3][3], p[2][3], p[2][2]];
                let found = (x[0] - d * x[1]) / (d * x[2] - x[3]);
                assert!((found / z - 1.0).abs() < 1e-2, "{found} for {z}");
            }
        }
    }
}
