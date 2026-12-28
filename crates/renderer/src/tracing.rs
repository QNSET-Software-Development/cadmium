//! What the renderer gives those who trace pictures ([`crate::trace`] on the processor,
//! [`crate::trace_card`] on the graphics card): its maps, and a way back into the view.

use crate::maps::GpuMaps;
use crate::trace::{TraceMaps, View};
use crate::trace_card::{
    CardMaps, CardMesh, CardProgram, CardScene, CardSky, CardTracer, MapsRecord, SUM,
};
use crate::{FrameParams, Renderer};
use bytemuck::{Pod, Zeroable};
use cadmium_material::ExtraMap;
use std::sync::Arc;

/// What a pixel was found to be: `Sum` of the shaders.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct TracedPixel {
    /// Light, and how far the pixel is covered, summed over the samples.
    pub light: [f32; 4],
    pub count: f32,
    /// How far off what is there is (below 0: nothing).
    pub distance: f32,
    /// The squares of how bright each sample was, summed (see [`crate::denoise`]).
    pub squares: f32,
    /// The middle of the normals the samples met first, packed.
    pub normal: u32,
    /// What the surfaces they met first are painted with, summed; w: over how many.
    pub albedo: [f32; 4],
}

impl TracedPixel {
    /// Adds a sample: its light, how far it is covered, and what it met first.
    pub fn add(&mut self, s: &crate::trace::Sample) {
        for (sum, v) in self.light.iter_mut().zip(s.light.to_array()) {
            *sum += v;
        }
        self.count += 1.0;
        self.squares += crate::denoise::measured(s.light).powi(2);
        let met = s.albedo.extend(1.0).to_array();
        for (sum, v) in self.albedo.iter_mut().zip(met) {
            *sum += v;
        }
        let before = match self.count > 1.0 {
            true => crate::denoise::unpack_normal(self.normal),
            false => glam::Vec3::ZERO,
        };
        let mean = before + (s.normal - before) / self.count;
        self.normal = crate::denoise::pack_normal(mean);
    }
}

/// Texels the maps of all Texture Sets may have together on the card (4 bytes each): those of the
/// largest sets are halved until they do.
const MAX_TEXELS: u64 = 384 << 20;

/// How many times each of `sets` (texels of one map, and how many maps) is halved along both sides
/// for all to have no more than `most` texels.
fn halvings(sets: &[(u64, u64)], most: u64) -> Vec<u32> {
    let mut out = vec![0; sets.len()];
    let size = |k: usize, n: u32| (sets[k].0 >> (2 * n)).max(1) * sets[k].1;
    loop {
        let all: u64 = (0..sets.len()).map(|k| size(k, out[k])).sum();
        let largest = (0..sets.len()).max_by_key(|&k| size(k, out[k]));
        match largest {
            Some(k) if all > most && out[k] < 8 => out[k] += 1,
            _ => return out,
        }
    }
}

impl GpuMaps {
    /// Its maps one after another: the texture, its layer, and whether it holds colours; and for
    /// those after the first three which they are.
    fn each(&self) -> Vec<(&wgpu::Texture, u32, bool, Option<ExtraMap>)> {
        let mut all = vec![
            (&self.base, 0, true, None),
            (&self.orm, 0, false, None),
            (&self.normal, 0, false, None),
        ];
        if let Some(extras) = &self.extras {
            for map in ExtraMap::ALL.into_iter().take(ExtraMap::SURFACE) {
                if let Some(layer) = self.layers[map as usize] {
                    all.push((extras, layer, map.pair().is_some(), Some(map)));
                }
            }
        }
        all
    }
}

/// How many times the first three maps of each of `sets` (texels of one map, and how many maps) are
/// doubled, `wanted` or fewer, for all to have no more than `most` texels.
fn affordable(sets: &[(u64, u64)], mut wanted: Vec<u32>, most: u64) -> Vec<u32> {
    let size = |k: usize, by: u32| sets[k].0 * ((3 << (2 * by)) + sets[k].1.saturating_sub(3));
    loop {
        let all: u64 = (0..sets.len()).map(|k| size(k, wanted[k])).sum();
        let finer = (0..sets.len()).filter(|&k| wanted[k] > 0);
        match finer.max_by_key(|&k| size(k, wanted[k])) {
            Some(k) if all > most => wanted[k] -= 1,
            _ => return wanted,
        }
    }
}

impl Renderer {
    /// The Texture Sets' maps as the card's tracer reads them.
    pub fn card_maps(&self, params: &FrameParams) -> CardMaps {
        let sets: Vec<(u64, u64)> = self
            .maps
            .iter()
            .map(|m| {
                m.as_ref().map_or((0, 0), |m| {
                    (
                        u64::from(m.size.0) * u64::from(m.size.1),
                        m.each().len() as u64,
                    )
                })
            })
            .collect();
        let limits = self.device().limits();
        let most = (limits.max_storage_buffer_binding_size / 4)
            .min(limits.max_buffer_size / 4)
            .min(MAX_TEXELS);
        let finer = (0..sets.len()).map(|k| self.finer_by(k, params));
        let finer = affordable(&sets, finer.collect(), most);
        let halved = halvings(&sets, most);
        let mut encoder = self
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("maps to trace"),
            });
        // Tiled materials have their detail in finer ones.
        let made: Vec<Option<[wgpu::Texture; 3]>> = finer
            .iter()
            .enumerate()
            .map(|(k, &by)| match by {
                0 => None,
                _ => self.finer_maps(&mut encoder, k, by),
            })
            .collect();
        // (Rows start at multiples of 256 bytes, as copying wants it.)
        let row = |w: u32| w.next_multiple_of(64);
        let small = |(w, h): (u32, u32), n: u32| ((w >> n).max(1), (h >> n).max(1));
        let mut records = Vec::new();
        let mut copies = Vec::new();
        let mut at = 0u32;
        for (k, maps) in self.maps.iter().enumerate() {
            let settings = params.surfaces.get(k).copied().unwrap_or_default();
            let repeat = self.repeat.get(k).copied().unwrap_or(false);
            let Some(maps) = maps else {
                let none = [u32::MAX; ExtraMap::SURFACE];
                records.push(MapsRecord::new(
                    (1, 1),
                    (false, 0),
                    [0; 3],
                    0,
                    none,
                    &settings,
                    1.0,
                ));
                continue;
            };
            let size = small(maps.size, halved[k]);
            let (mut first, mut extras) = ([0; 3], [u32::MAX; ExtraMap::SURFACE]);
            let by = if made[k].is_some() { finer[k] } else { 0 };
            let large = (size.0 << by, size.1 << by);
            for (j, (texture, layer, color, which)) in maps.each().into_iter().enumerate() {
                let (texture, size) = match (which, &made[k]) {
                    (None, Some(finer)) => (&finer[j], large),
                    _ => (texture, size),
                };
                match which {
                    None => first[j] = at,
                    Some(map) => extras[map as usize] = at,
                }
                copies.push((texture, layer, color, halved[k], size, at));
                at += row(size.0) * size.1;
            }
            let (size, stride) = (large, row(large.0));
            records.push(MapsRecord::new(
                size,
                (repeat, by),
                first,
                stride,
                extras,
                &settings,
                params.unit,
            ));
        }
        let buffer = self.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("maps to trace"),
            size: u64::from(at.max(64)) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for (texture, layer, color, halved, size, at) in copies {
            let half;
            let (from, layer) = if halved == 0 {
                (texture, layer)
            } else {
                half = self
                    .post
                    .shrunk(&mut encoder, texture, layer, color, halved);
                (&half, 0)
            };
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: from,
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
                        offset: u64::from(at) * 4,
                        bytes_per_row: Some(row(size.0) * 4),
                        rows_per_image: Some(size.1),
                    },
                },
                wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
            );
        }
        self.queue().submit([encoder.finish()]);
        CardMaps::new(self.device(), self.queue(), buffer, &records)
    }

    /// All the card's tracer needs.
    pub fn card_scene(&self, mesh: CardMesh, sky: CardSky, maps: CardMaps) -> CardScene {
        let [whole, matt] = self.environment_views.clone();
        CardScene {
            mesh,
            sky,
            maps,
            whole,
            matt,
        }
    }

    /// A picture to be traced on the card.
    pub fn card_tracer(
        &self,
        program: Arc<CardProgram>,
        scene: &CardScene,
        view: &View,
        samples: u32,
    ) -> CardTracer {
        CardTracer::new(
            self.device(),
            self.queue(),
            program,
            scene,
            view,
            samples,
            (&self.albedo, &self.table_sampler, &self.environment_sampler),
        )
    }

    /// The Texture Sets' maps read back, for the tracer on the processor. Blocks.
    pub fn read_maps(&self, params: &FrameParams) -> Vec<Option<TraceMaps>> {
        let read = |k: usize, m: &GpuMaps| -> Option<TraceMaps> {
            let mut out = TraceMaps {
                width: m.size.0,
                height: m.size.1,
                surface: params.surfaces.get(k).copied().unwrap_or_default(),
                repeat: self.repeat.get(k).copied().unwrap_or(false),
                ..Default::default()
            };
            for (j, (texture, layer, _, which)) in m.each().into_iter().enumerate() {
                let texels = self.read_layer(texture, layer)?;
                match (which, j) {
                    (Some(map), _) => out.extras[map as usize] = Some(texels),
                    (None, 0) => out.base = texels,
                    (None, 1) => out.orm = texels,
                    _ => out.normal = texels,
                }
            }
            let by = self.finer_by(k, params);
            if by > 0 {
                let mut encoder = self.device().create_command_encoder(&Default::default());
                if let Some([base, orm, normal]) = self.finer_maps(&mut encoder, k, by) {
                    self.queue().submit([encoder.finish()]);
                    (out.width, out.height) = (base.width(), base.height());
                    out.base = self.read_layer(&base, 0)?;
                    out.orm = self.read_layer(&orm, 0)?;
                    out.normal = self.read_layer(&normal, 0)?;
                }
            }
            Some(out)
        };
        self.maps
            .iter()
            .enumerate()
            .map(|(k, m)| read(k, m.as_ref()?))
            .collect()
    }

    fn read_layer(&self, texture: &wgpu::Texture, layer: u32) -> Option<Vec<[u8; 4]>> {
        let (w, h) = (texture.width(), texture.height());
        let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("a map read back"),
            size: u64::from(row) * u64::from(h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("a map read back"),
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
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue().submit([encoder.finish()]);
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .ok()?;
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range().ok()?;
        let mut out = Vec::with_capacity((w * h) as usize);
        for line in data.chunks(row as usize) {
            out.extend_from_slice(bytemuck::cast_slice(&line[..(w * 4) as usize]));
        }
        Some(out)
    }

    /// What the processor traced, for [`Renderer::develop`].
    pub fn upload_sums(&self, pixels: &[TracedPixel]) -> wgpu::Buffer {
        uploaded(self.device(), self.queue(), pixels)
    }
}

fn uploaded(device: &wgpu::Device, queue: &wgpu::Queue, pixels: &[TracedPixel]) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("traced light"),
        size: (pixels.len().max(1) as u64) * SUM,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(pixels));
    buffer
}

impl CardTracer {
    /// What was found so far without its noise ([`crate::denoised`], on the processor), in a buffer
    /// of its own.
    pub fn cleaned(&self) -> Option<wgpu::Buffer> {
        let (device, queue) = (self.device(), self.queue());
        let size = self.sums.size();
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("traced light, read"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("traced light, read"),
        });
        encoder.copy_buffer_to_buffer(&self.sums, 0, &read, 0, size);
        let submitted = queue.submit([encoder.finish()]);
        let slice = read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submitted),
                timeout: None,
            })
            .ok()?;
        rx.recv().ok()?.ok()?;
        let clean = {
            let data = slice.get_mapped_range().ok()?;
            crate::denoised(bytemuck::cast_slice(&data), self.width() as usize)
        };
        read.unmap();
        Some(uploaded(device, queue, &clean))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_are_only_as_fine_as_there_is_room_for() {
        let side = |n: u64| n * n;
        let sets = [(side(1024), 3), (side(1024), 9), (0, 0)];
        assert_eq!(affordable(&sets, vec![2, 1, 0], side(32_768)), [2, 1, 0]);
        // The one that takes most first, then all; never below what they are.
        assert_eq!(affordable(&sets, vec![2, 1, 0], 40 * side(1024)), [1, 1, 0]);
        assert_eq!(affordable(&sets, vec![2, 1, 0], side(1024)), [0, 0, 0]);
    }

    #[test]
    fn the_largest_maps_are_halved_until_all_fit() {
        let side = |n: u64| n * n;
        assert_eq!(halvings(&[(side(4096), 3)], side(8192)), [0]);
        assert_eq!(halvings(&[(side(8192), 3)], side(8192)), [1]);
        // The large one first, then both.
        let sets = [(side(8192), 4), (side(1024), 3), (0, 0)];
        assert_eq!(halvings(&sets, side(8192)), [2, 0, 0]);
        let tight = halvings(&sets, 3 * side(1024));
        let all: u64 = (0..3)
            .map(|k| (sets[k].0 >> (2 * tight[k])) * sets[k].1)
            .sum();
        assert!(all <= 3 * side(1024), "{tight:?}");
    }
}
