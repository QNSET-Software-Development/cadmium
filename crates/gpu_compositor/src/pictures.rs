//! The pictures of fill layers and masks on the GPU: one storage buffer with the sRGB table and,
//! after it, each picture at the size it is shown at, one word per texel (`TexelFormat`). All
//! Texture Sets share it, and a picture stays where it was put for as long as a program reads it,
//! so making room for one never moves another.

use cadmium_painting::{
    ImageLibrary, MipKey, PreparedTexture, SurfaceTexture, TextureContext, TextureMip,
    TexturePlacement, srgb_lut,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// What a program's pictures are found with.
#[derive(Clone, Copy)]
#[allow(missing_debug_implementations)] // (It holds a function.)
pub struct Pictures<'a> {
    pub ctx: TextureContext,
    pub images: &'a ImageLibrary,
    /// The word a picture starts at (`None`: it is not on the GPU).
    pub offset: &'a dyn Fn(&MipKey) -> Option<u32>,
}

impl Pictures<'_> {
    /// `texture` for `channel` (`None`: for a mask) and where it starts.
    pub fn find(
        &self,
        texture: &SurfaceTexture,
        channel: Option<cadmium_material::Channel>,
        placement: &TexturePlacement,
    ) -> Option<(PreparedTexture, u32)> {
        let t = texture.prepare(channel, placement, &self.ctx, self.images)?;
        let at = (self.offset)(&t.key)?;
        Some((t, at))
    }
}

/// A range of words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Range {
    start: u32,
    words: u32,
}

#[derive(Debug)]
pub(crate) struct PicturePool {
    pub(crate) buffer: wgpu::Buffer,
    entries: HashMap<MipKey, Range>,
    /// Words the buffer holds, and the most it may.
    capacity: u32,
    limit: u32,
}

impl PicturePool {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let lut: Vec<u32> = srgb_lut().iter().map(|v| v.to_bits()).collect();
        let capacity = 1u32 << 12;
        let buffer = pool_buffer(device, capacity);
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&lut));
        let limits = device.limits();
        let bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        PicturePool {
            buffer,
            entries: HashMap::new(),
            capacity,
            limit: (bytes / 4).min(u64::from(u32::MAX / 2)) as u32,
        }
    }

    pub(crate) fn offset(&self, key: &MipKey) -> Option<u32> {
        self.entries.get(key).map(|r| r.start)
    }

    /// Puts `wanted` on the GPU. Pictures not in `used` may give way to them. What does not fit
    /// at all stays away (and is not drawn).
    pub(crate) fn ensure(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        wanted: &HashMap<MipKey, Arc<TextureMip>>,
        used: &HashSet<MipKey>,
    ) {
        for (key, mip) in wanted {
            if self.entries.contains_key(key) {
                continue;
            }
            let words = mip.words.len() as u32;
            let start = match gap(&self.entries, words, self.capacity) {
                Some(at) => at,
                None => {
                    self.entries
                        .retain(|k, _| used.contains(k) || wanted.contains_key(k));
                    match gap(&self.entries, words, self.capacity) {
                        Some(at) => at,
                        None => match self.grow(device, queue, words) {
                            Some(at) => at,
                            None => {
                                log::error!(
                                    "Out of GPU memory for pictures: a fill or mask is not shown."
                                );
                                continue;
                            }
                        },
                    }
                }
            };
            queue.write_buffer(
                &self.buffer,
                u64::from(start) * 4,
                bytemuck::cast_slice(&mip.words),
            );
            self.entries.insert(*key, Range { start, words });
        }
    }

    /// Makes the buffer large enough for `words` more after everything in it; returns where they
    /// go.
    fn grow(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, words: u32) -> Option<u32> {
        let end = self
            .entries
            .values()
            .map(|r| r.start + r.words)
            .max()
            .unwrap_or(LUT);
        let needed = end.checked_add(words).filter(|n| *n <= self.limit)?;
        let capacity = needed
            .checked_next_power_of_two()
            .map_or(self.limit, |n| n.min(self.limit));
        let grown = pool_buffer(device, capacity);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &grown, 0, u64::from(end) * 4);
        queue.submit([encoder.finish()]);
        self.buffer = grown;
        self.capacity = capacity;
        Some(end)
    }
}

/// Words of the sRGB table at the buffer's start.
const LUT: u32 = 256;

/// The first gap of `words` between the entries of a buffer of `capacity` words.
fn gap(entries: &HashMap<MipKey, Range>, words: u32, capacity: u32) -> Option<u32> {
    let mut taken: Vec<Range> = entries.values().copied().collect();
    taken.sort_by_key(|r| r.start);
    let mut at = LUT;
    for r in taken {
        if r.start - at >= words {
            return Some(at);
        }
        at = r.start + r.words;
    }
    (capacity - at >= words).then_some(at)
}

fn pool_buffer(device: &wgpu::Device, words: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pictures"),
        size: u64::from(words) * 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// Every picture `set` uses, as it is shown, and whether a normal map among them is laid on
/// other than by UVs (it is then turned into the surface's own directions).
pub(crate) fn pictures_of(
    set: &cadmium_document::TextureSet,
    ctx: &TextureContext,
    images: &ImageLibrary,
) -> (HashMap<MipKey, Arc<TextureMip>>, bool) {
    use cadmium_document::{LayerContent, MaskEffectKind};
    let mut out = HashMap::new();
    let mut tangents = false;
    // Those that graphs show, at the size they show them.
    set.walk(&mut |l, _| {
        let mut add = |flat: &cadmium_graph::Flat, placement: &TexturePlacement| {
            let targets: Vec<_> = flat.outputs.iter().map(|(c, _)| *c).collect();
            let Ok(program) = cadmium_graph::Program::of(flat, &targets) else {
                return;
            };
            tangents |= program.gives(Some(cadmium_material::Channel::Normal))
                && placement.projection != cadmium_painting::TextureProjection::Uv;
            let setting = cadmium_graph::Setting { ctx, images };
            let graph = cadmium_graph::Prepared::new(program, placement, setting);
            let shown = graph.pictures.into_iter().flatten();
            out.extend(shown.map(|t| (t.key, t.mip)));
        };
        if let LayerContent::Fill {
            textures: Some(f), ..
        } = &l.content
            && let Some(flat) = f.graph.as_ref().and_then(|g| g.flat.as_deref())
        {
            add(flat, &f.placement);
        }
        for e in l.mask.iter().flat_map(|m| &m.effects) {
            if let MaskEffectKind::Graph { graph, placement } = &e.kind
                && let Some(flat) = graph.flat.as_deref()
            {
                add(flat, placement);
            }
        }
    });
    let mut add = |t: &SurfaceTexture, channel, placement: &TexturePlacement| {
        if let Some(t) = t.prepare(channel, placement, ctx, images) {
            tangents |= t.normal && placement.projection != cadmium_painting::TextureProjection::Uv;
            out.insert(t.key, t.mip);
        }
    };
    set.walk(&mut |l, _| {
        if let LayerContent::Fill {
            textures: Some(f), ..
        } = &l.content
        {
            for (channel, t) in &f.channels {
                add(t, Some(*channel), &f.placement);
            }
        }
        for e in l.mask.iter().flat_map(|m| &m.effects) {
            if let MaskEffectKind::Texture {
                texture, placement, ..
            } = &e.kind
            {
                add(texture, None, placement);
            }
        }
    });
    (out, tangents)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadmium_painting::{BuiltinAlpha, Component, TexelFormat, TextureSource};

    #[test]
    fn pictures_go_into_the_first_gap_that_holds_them() {
        let key = |level| MipKey {
            source: TextureSource::Builtin(BuiltinAlpha::ALL[0]),
            component: Component::Color,
            format: TexelFormat::Scalar,
            level,
        };
        let mut entries = HashMap::new();
        assert_eq!(gap(&entries, 100, 1000), Some(256));
        entries.insert(
            key(0),
            Range {
                start: 256,
                words: 100,
            },
        );
        entries.insert(
            key(1),
            Range {
                start: 400,
                words: 300,
            },
        );
        assert_eq!(gap(&entries, 44, 1000), Some(356));
        assert_eq!(gap(&entries, 45, 1000), Some(700));
        assert_eq!(gap(&entries, 301, 1000), None);
        entries.remove(&key(0));
        assert_eq!(gap(&entries, 144, 1000), Some(256));
    }
}
