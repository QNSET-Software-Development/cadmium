//! A Texture Set's maps lying flat, for the 2D view: the piece of them it shows, one channel at a
//! time, at the view's own resolution and with the detail tiled materials have beyond the maps.

use crate::pipelines::Kind;
use crate::tiles::Cell;
use crate::{COLOR_FORMAT, FrameParams, Renderer};
use bytemuck::{Pod, Zeroable};
use cadmium_material::Channel;

/// What is shown of the maps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlatMap {
    Channel(Channel),
    /// Occlusion, roughness and metalness as red, green and blue.
    Packed,
}

impl FlatMap {
    /// The number the shader knows it by.
    fn number(self) -> u32 {
        match self {
            FlatMap::Channel(c) => c.index() as u32,
            FlatMap::Packed => 255,
        }
    }
}

/// A UDIM tile (or the one square), what is shown of it, and where the whole texture is in the
/// picture.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct FlatCell {
    cell: Cell,
    what: u32,
    shown: [f32; 4],
}

impl Renderer {
    /// The picture [`Renderer::draw_flat`] draws into, `size` pixels large. (To be shown before
    /// it is drawn: what is in it when the frame is done is seen.)
    pub fn flat_target(&mut self, size: (u32, u32)) -> &wgpu::Texture {
        let limit = self.device.limits().max_texture_dimension_2d;
        let size = (size.0.clamp(1, limit), size.1.clamp(1, limit));
        let fits = |t: &wgpu::Texture| (t.width(), t.height()) == size;
        let old = self.flat.take().filter(fits);
        let device = &self.device;
        self.flat.insert(old.unwrap_or_else(|| {
            // (Written through an sRGB view and shown as the bytes it holds, as the 3D view is.)
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("maps lying flat"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[COLOR_FORMAT],
            })
        }))
    }

    /// Draws `what` of Texture Set slot `set` into [`Renderer::flat_target`]: the whole texture
    /// covers `shown` of it (left, top, width and height, as shares of the picture; it may reach
    /// far beyond). `heights`: of the texels, for [`Channel::Height`]. False: there is nothing to draw.
    pub fn draw_flat(
        &mut self,
        set: usize,
        what: FlatMap,
        shown: [f32; 4],
        params: &FrameParams,
        heights: Option<&wgpu::Texture>,
    ) -> bool {
        if self.maps(set).is_none() || self.flat.is_none() {
            return false;
        }
        self.write_tiles(params.tiles);
        let across = self.model_across();
        self.write_surfaces(params, across);
        let whole = [Cell::WHOLE];
        let cells: Vec<FlatCell> = self
            .cells
            .get(set)
            .map_or(&whole[..], |c| c)
            .iter()
            .map(|&cell| FlatCell {
                cell,
                what: what.number(),
                shown,
            })
            .collect();
        let squares = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("UDIM tiles"),
            size: std::mem::size_of_val(&cells[..]) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&squares, 0, bytemuck::cast_slice(&cells));
        let (Some(maps), Some(target)) = (self.maps(set), &self.flat) else {
            return false;
        };
        let heights = heights.unwrap_or(&self.no_extras);
        let heights = heights.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            array_layer_count: Some(1),
            ..Default::default()
        });
        let heights = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("heights"),
            layout: &self.pipelines.heights,
            entries: &[wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&heights),
            }],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor {
            format: Some(COLOR_FORMAT),
            ..Default::default()
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("maps lying flat"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipelines.get(Kind::Flat));
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_bind_group(1, &maps.bind_group, &[]);
            pass.set_bind_group(2, &heights, &[]);
            pass.set_vertex_buffer(0, squares.slice(..));
            pass.draw(0..6, 0..cells.len() as u32);
        }
        self.queue.submit([encoder.finish()]);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_shows_channels_by_their_own_numbers() {
        assert_eq!(std::mem::size_of::<FlatCell>(), 48);
        let source = crate::pipelines::shader_source();
        let start = source.find("fn fs_flat").expect("there");
        let flat = &source[start..][..source[start..].find("\n}").expect("its end")];
        for (channel, value) in [
            (Channel::BaseColor, "s.p.base_color"),
            (Channel::Metallic, "s.p.metalness"),
            (Channel::Roughness, "s.p.roughness"),
            (Channel::Normal, "n.z"),
        ] {
            let case = format!("case {}u: {{", FlatMap::Channel(channel).number());
            let line = flat.lines().find(|l| l.contains(&case));
            assert!(line.is_some_and(|l| l.contains(value)), "{channel:?}");
        }
        let height = format!("case {}u: {{", FlatMap::Channel(Channel::Height).number());
        assert!(flat.contains(&height));
        assert!(flat.contains(&format!("case {}u: {{", FlatMap::Packed.number())));
    }
}
