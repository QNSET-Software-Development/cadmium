//! Tiled materials in the view: the detail they have beyond the Texture Set's own maps, laid over
//! them as a game's shader would. How much of a place is each material's comes from the compositor
//! ([`Renderer::weights_texture`]); one repeat of each is a picture ([`TilePictures`]).

use crate::pipelines::Kind;
use crate::trace::TraceMaps;
use crate::{FrameParams, Renderer};
use bytemuck::{Pod, Zeroable};
use cadmium_material::color::{linear_to_srgb, quantize_u8, srgb_to_linear};
use glam::{Vec2, Vec3};

/// The most tiled materials a Texture Set has (as `cadmium_compositor::tiles::MAX_TILED`).
pub const MAX_TILES: usize = 8;

/// Most the pictures of one Texture Set's tiles take, in bytes (without their smaller levels).
const MEMORY: u64 = 1 << 28;

/// One repeat of a tiled material, square, with its smaller levels down to one texel. (That of
/// [`level_there`] and those below are as the Texture Set shows it at those sizes.)
#[derive(Debug, Clone)]
pub struct TilePictures {
    pub size: u32,
    pub levels: Vec<TileLevel>,
}

/// Rows from the top, four bytes to a texel.
#[derive(Debug, Clone)]
pub struct TileLevel {
    /// sRGB colours.
    pub base: Vec<u8>,
    /// Occlusion, roughness, metalness.
    pub orm: Vec<u8>,
    /// Normals along the tile's own right and up.
    pub normal: Vec<u8>,
}

/// Where the repeats of a tiled material are, and which picture is of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TilePlace {
    /// The place in a repeat of the UVs `uv` (v up, whole numbers counting UDIM tiles) is
    /// `(u * uv, v * uv) + from`, to the right and up.
    pub u: [f32; 2],
    pub v: [f32; 2],
    pub from: [f32; 2],
    /// Its right and up along the tangent and the bitangent.
    pub right: [f32; 2],
    pub up: [f32; 2],
    /// Texels of the Texture Set across one repeat (on average of its two sides).
    pub texels: f32,
    /// Its picture ([`Renderer::put_tile`]), once there is one.
    pub slot: Option<u32>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct TileUniform {
    axes: [f32; 4],
    /// From where; the level with the detail of the Texture Set's maps; the finest there is.
    from: [f32; 4],
    turn: [f32; 4],
    slot: [i32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct TilesUniform {
    /// How many; 1: the UVs repeat.
    count: [u32; 4],
    tiles: [TileUniform; MAX_TILES],
}

/// What a slot holds: whose picture, of which state of it, and how large.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileStamp {
    pub layer: u64,
    pub state: u64,
    pub size: u32,
}

/// The tiled materials of one Texture Set.
#[derive(Debug)]
pub(crate) struct GpuTiles {
    pub weights: wgpu::Texture,
    pub pictures: Option<Pictures>,
    places: Vec<TilePlace>,
    pub uniform: wgpu::Buffer,
    written: Option<TilesUniform>,
}

#[derive(Debug)]
pub(crate) struct Pictures {
    size: u32,
    pub colors: wgpu::Texture,
    /// Occlusion, roughness and metalness of a tile, then its normals.
    pub values: wgpu::Texture,
    held: Vec<Option<TileStamp>>,
}

fn array(device: &wgpu::Device, label: &str, size: u32, layers: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: layers,
        },
        mip_level_count: size.ilog2() + 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
    })
}

pub(crate) fn uniform_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tiled materials"),
        size: std::mem::size_of::<TilesUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// A UDIM tile in its Texture Set's texture (or the whole of that): where it is there, and the UVs.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Cell {
    /// Left, top, width and height, as shares of the texture.
    pub rect: [f32; 4],
    /// The UVs of its lower left corner (v up), and how often its resolution is halved.
    pub place: [f32; 3],
}

impl Cell {
    pub const WHOLE: Cell = Cell {
        rect: [0.0, 0.0, 1.0, 1.0],
        place: [0.0; 3],
    };

    pub fn of(layout: &cadmium_mesh::UdimLayout, index: usize) -> Cell {
        let origin = cadmium_mesh::udim::tile_origin(layout.tiles[index]);
        Cell {
            rect: layout.tile_fraction(index),
            place: [origin.x, -origin.y, layout.scales[index] as f32],
        }
    }

    /// What the place `uv` of the texture (v down) is in the UVs (v up), and the halvings.
    pub fn laid(&self, uv: Vec2) -> [f32; 3] {
        let [x, y, w, h] = self.rect;
        let at = (uv - Vec2::new(x, y)) / Vec2::new(w, h);
        let [u, v, halved] = self.place;
        [u + at.x, v + 1.0 - at.y, halved]
    }

    fn has(&self, uv: Vec2) -> bool {
        let [x, y, w, h] = self.rect;
        (x..x + w).contains(&uv.x) && (y..y + h).contains(&uv.y)
    }
}

/// The largest side finer maps have.
const FINEST: u32 = 4096;

/// How many times maps of `size` are doubled to have the detail of tiles, each given by the texels
/// of the maps across its repeat and its own.
pub fn doublings(size: (u32, u32), tiles: impl Iterator<Item = (f32, u32)>) -> u32 {
    let more = tiles.map(|(texels, own)| (own as f32 / texels.max(1e-3)).log2());
    let mut by = more.fold(0.0, f32::max).ceil() as u32;
    while by > 0 && u64::from(size.0.max(size.1)) << by > u64::from(FINEST) {
        by -= 1;
    }
    by
}

/// The level of a tile of `size` texels that has the detail of a Texture Set's maps, on which a repeat
/// is `texels` wide: it is as the Texture Set has it.
pub fn level_there(size: u32, texels: f32) -> f32 {
    (size as f32 / texels.max(1e-3)).log2().max(0.0).round()
}

/// The place of level `level` (between two of them) of a tile at `at` (to the right and down, over
/// its edges into itself).
fn sample(
    p: &TilePictures,
    of: fn(&TileLevel) -> &[u8],
    at: Vec2,
    level: f32,
    light: bool,
) -> Vec3 {
    let read = |k: usize| {
        let k = k.min(p.levels.len() - 1);
        let side = (p.size >> k).max(1) as i32;
        let texels = of(&p.levels[k]);
        let q = at * side as f32 - Vec2::splat(0.5);
        let (i, f) = (q.floor(), q - q.floor());
        let one = |dx: i32, dy: i32| {
            let x = (i.x as i32 + dx).rem_euclid(side);
            let y = (i.y as i32 + dy).rem_euclid(side);
            let t = &texels[4 * (y * side + x) as usize..];
            let v = |b: u8| match light {
                true => srgb_to_linear(f32::from(b) / 255.0),
                false => f32::from(b) / 255.0,
            };
            Vec3::new(v(t[0]), v(t[1]), v(t[2]))
        };
        one(0, 0)
            .lerp(one(1, 0), f.x)
            .lerp(one(0, 1).lerp(one(1, 1), f.x), f.y)
    };
    let level = level.max(0.0);
    read(level as usize).lerp(read(level as usize + 1), level.fract())
}

/// Tiled materials as the processor lays them over maps ([`finer`]).
#[derive(Debug)]
pub struct Laid<'a> {
    pub places: Vec<TilePlace>,
    /// Of each.
    pub pictures: Vec<TilePictures>,
    /// How much of each texel of the maps is each one's.
    pub weights: &'a [[f32; MAX_TILES]],
    pub cells: Vec<Cell>,
}

/// The first three of `maps` doubled `by` times, with the detail of tiled materials: what the
/// shader's `tile_detail` is a port of.
pub fn finer(maps: &mut TraceMaps, by: u32, laid: &Laid<'_>) {
    let (w, h) = (maps.width << by, maps.height << by);
    let of = &*maps;
    let texel = |i: usize| -> [[u8; 4]; 3] {
        let at = Vec2::new((i as u32 % w) as f32 + 0.5, (i as u32 / w) as f32 + 0.5);
        let uv = at / Vec2::new(w as f32, h as f32);
        let mut base = of.read(&of.base, uv, true).truncate();
        let mut orm = of.read(&of.orm, uv, false).truncate();
        let mut n = of.read(&of.normal, uv, false).truncate() * 2.0 - Vec3::ONE;
        if let Some(cell) = laid.cells.iter().find(|c| c.has(uv)) {
            let [u, v, halved] = cell.laid(uv);
            // (How far it is in the UVs from a texel to the next.)
            let step = Vec2::new(
                1.0 / (w as f32 * cell.rect[2]),
                1.0 / (h as f32 * cell.rect[3]),
            );
            let weights = of.weights(laid.weights, uv);
            for (k, (t, p)) in laid.places.iter().zip(&laid.pictures).enumerate() {
                if weights[k] < 0.002 {
                    continue;
                }
                let side = p.size as f32;
                let across = Vec2::new(t.u[0], t.v[0]) * step.x * side;
                let down = Vec2::new(t.u[1], t.v[1]) * step.y * side;
                let most = across.length_squared().max(down.length_squared());
                let seen = 0.5 * most.max(1e-12).log2();
                let there = level_there(p.size, t.texels) + halved;
                if seen >= there {
                    continue;
                }
                let x = t.u[0] * u + t.u[1] * v + t.from[0];
                let y = t.v[0] * u + t.v[1] * v + t.from[1];
                let at = Vec2::new(x, 1.0 - y);
                let more = |which: fn(&TileLevel) -> &[u8], light: bool| {
                    let (fine, coarse) = (seen.max(0.0), there);
                    weights[k]
                        * (sample(p, which, at, fine, light) - sample(p, which, at, coarse, light))
                };
                base += more(|l| &l.base, true);
                orm += more(|l| &l.orm, false);
                let d = 2.0 * more(|l| &l.normal, false);
                let turned = Vec2::from(t.right) * d.x + Vec2::from(t.up) * d.y;
                n += turned.extend(d.z);
            }
        }
        let n = n.with_z(n.z.max(0.05)).normalize();
        let bytes = |v: Vec3| {
            let [a, b, c] = v.to_array().map(quantize_u8);
            [a, b, c, 255]
        };
        let base = Vec3::from(base.to_array().map(|v| linear_to_srgb(v.clamp(0.0, 1.0))));
        [bytes(base), bytes(orm), bytes(n * 0.5 + 0.5)]
    };
    let count = (w * h) as usize;
    let threads = std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, 8));
    let part = count.div_ceil(threads).max(1);
    let texel = &texel;
    let all: Vec<[[u8; 4]; 3]> = std::thread::scope(|s| {
        let jobs: Vec<_> = (0..count)
            .step_by(part)
            .map(|start| {
                let range = start..(start + part).min(count);
                s.spawn(move || range.map(texel).collect::<Vec<_>>())
            })
            .collect();
        jobs.into_iter()
            .flat_map(|j| j.join().unwrap_or_default())
            .collect()
    });
    if all.len() != count {
        return;
    }
    (maps.width, maps.height) = (w, h);
    maps.base = all.iter().map(|t| t[0]).collect();
    maps.orm = all.iter().map(|t| t[1]).collect();
    maps.normal = all.iter().map(|t| t[2]).collect();
}

/// The largest pictures of `count` tiles there is room for, no larger than `size`.
pub fn tile_room(size: u32, count: u32) -> u32 {
    let mut size = size.clamp(1, 4096).next_power_of_two();
    // (Four bytes in each of three pictures.)
    while size > 256 && u64::from(size).pow(2) * 12 * u64::from(count.max(1)) > MEMORY {
        size /= 2;
    }
    size
}

/// What the shader is told of `places` in pictures of `size` texels.
fn uniform(places: &[TilePlace], pictures: Option<&Pictures>, repeats: bool) -> TilesUniform {
    let mut out = TilesUniform::zeroed();
    let Some(p) = pictures else { return out };
    out.count = [places.len().min(MAX_TILES) as u32, repeats as u32, 0, 0];
    for (out, t) in out.tiles.iter_mut().zip(places) {
        let held = t.slot.and_then(|s| Some((s, (*p.held.get(s as usize)?)?)));
        let finest = held.map_or(0.0, |(_, h)| level_there(p.size, h.size as f32));
        *out = TileUniform {
            axes: [t.u[0], t.u[1], t.v[0], t.v[1]],
            from: [
                t.from[0],
                t.from[1],
                level_there(p.size, t.texels).max(finest),
                finest,
            ],
            turn: [t.right[0], t.right[1], t.up[0], t.up[1]],
            slot: [held.map_or(-1, |(s, _)| s as i32), 0, 0, 0],
        };
    }
    out
}

impl Renderer {
    /// Makes room for the weights of the `count` tiled materials of Texture Set slot `set` (or gives
    /// it back, where there are none). `true`: it is new, and nothing is in it yet.
    pub fn ensure_weights(&mut self, set: usize, count: usize) -> bool {
        let size = self.maps(set).map(|m| m.size);
        let has = self.tiles.get(set).and_then(Option::as_ref);
        let there = has.map(|t| (t.weights.width(), t.weights.height()));
        let wanted = size.filter(|_| count > 0);
        if there == wanted {
            return false;
        }
        if set >= self.tiles.len() {
            self.tiles.resize_with(set + 1, || None);
        }
        let old = self.tiles[set].take();
        let device = self.device.clone();
        let made = wanted.and_then(|size| {
            let layers = MAX_TILES as u32 / 4;
            let make = || crate::extras_texture(&device, "weights", size, layers);
            let (made, full) = cadmium_gpu::out_of_memory_during(&device, make);
            (!full).then_some(made)
        });
        let new = made.is_some();
        if let Some(weights) = made {
            self.tiles[set] = Some(match old {
                // (Its pictures are as good at another resolution.)
                Some(old) => GpuTiles { weights, ..old },
                None => GpuTiles {
                    weights,
                    pictures: None,
                    places: Vec::new(),
                    uniform: uniform_buffer(&self.device),
                    written: None,
                },
            });
        }
        self.tile_changes += 1;
        self.bind_maps(set);
        new
    }

    /// Where the compositor puts the weights of Texture Set slot `set`'s tiled materials.
    pub fn weights_texture(&self, set: usize) -> Option<&wgpu::Texture> {
        Some(&self.tiles.get(set)?.as_ref()?.weights)
    }

    /// What the pictures of Texture Set slot `set`'s tiles are of; empty while there are none.
    pub fn tile_stamps(&self, set: usize) -> &[Option<TileStamp>] {
        let pictures = self
            .tiles
            .get(set)
            .and_then(|t| t.as_ref()?.pictures.as_ref());
        pictures.map_or(&[], |p| &p.held)
    }

    /// Makes room for the pictures of `count` tiles of up to `size` texels in Texture Set slot
    /// `set`, for [`Renderer::put_tile`]; new room is empty. Returns how large they may be.
    pub fn ensure_tiles(&mut self, set: usize, size: u32, count: usize) -> u32 {
        let count = count.clamp(1, MAX_TILES) as u32;
        let size = tile_room(size, count);
        let Some(Some(tiles)) = self.tiles.get_mut(set) else {
            return size;
        };
        let fits = |p: &Pictures| p.size == size && p.held.len() == count as usize;
        if tiles.pictures.as_ref().is_some_and(fits) {
            return size;
        }
        tiles.pictures = None;
        let device = self.device.clone();
        let (made, full) = cadmium_gpu::out_of_memory_during(&device, || Pictures {
            size,
            colors: array(&device, "tile colors", size, count),
            values: array(&device, "tile values", size, 2 * count),
            held: vec![None; count as usize],
        });
        // (Without room, the view shows what the Texture Set's own maps hold.)
        tiles.pictures = (!full).then_some(made);
        self.bind_maps(set);
        size
    }

    /// Shows `picture` as the tile in `slot` of Texture Set slot `set`.
    pub fn put_tile(&mut self, set: usize, slot: u32, stamp: TileStamp, picture: &TilePictures) {
        let tiles = self.tiles.get_mut(set).and_then(Option::as_mut);
        let Some(p) = tiles.and_then(|t| t.pictures.as_mut()) else {
            return;
        };
        if slot as usize >= p.held.len() || picture.size > p.size {
            return;
        }
        // Smaller ones are in the levels of their size.
        let first = (p.size / picture.size.max(1)).ilog2();
        for (k, level) in picture.levels.iter().enumerate() {
            let k = k as u32 + first;
            if k >= p.colors.mip_level_count() {
                break;
            }
            let side = (p.size >> k).max(1);
            for (texture, layer, texels) in [
                (&p.colors, slot, &level.base),
                (&p.values, 2 * slot, &level.orm),
                (&p.values, 2 * slot + 1, &level.normal),
            ] {
                let whole = (0, 0, side, side);
                crate::write_level(&self.queue, texture, (layer, k), whole, texels);
            }
        }
        p.held[slot as usize] = Some(stamp);
        self.tile_changes += 1;
    }

    /// Lays the tiles of Texture Set slot `set`, in the order of their weights.
    pub fn place_tiles(&mut self, set: usize, places: Vec<TilePlace>) {
        if let Some(Some(t)) = self.tiles.get_mut(set)
            && t.places != places
        {
            t.places = places;
            self.tile_changes += 1;
        }
    }

    /// Counts the changes of tiles: a view of earlier ones is out of date.
    pub fn tile_changes(&self) -> u64 {
        self.tile_changes
    }

    /// How many times the maps of Texture Set slot `set` are doubled to have the detail its tiles
    /// have in the view `params`.
    pub(crate) fn finer_by(&self, set: usize, params: &FrameParams) -> u32 {
        let tiles = self.tiles.get(set).and_then(Option::as_ref);
        let (Some(t), Some(maps), true) = (tiles, self.maps(set), params.tiles) else {
            return 0;
        };
        let held = |slot: Option<u32>| *t.pictures.as_ref()?.held.get(slot? as usize)?;
        let each = t.places.iter();
        doublings(
            maps.size,
            each.filter_map(|p| Some((p.texels, held(p.slot)?.size))),
        )
    }

    /// The first three maps of Texture Set slot `set` doubled `by` times, with the detail of its
    /// tiled materials: base colour, occlusion/roughness/metalness and normals.
    pub(crate) fn finer_maps(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        set: usize,
        by: u32,
    ) -> Option<[wgpu::Texture; 3]> {
        let maps = self.maps(set)?;
        let tiles = self.tiles.get(set)?.as_ref()?;
        let repeats = self.repeat.get(set).copied().unwrap_or(false);
        let shown = uniform(&tiles.places, tiles.pictures.as_ref(), repeats);
        self.queue
            .write_buffer(&tiles.uniform, 0, bytemuck::bytes_of(&shown));
        let out = ["finer colors", "finer values", "finer normals"].map(|label| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: maps.size.0 << by,
                    height: maps.size.1 << by,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
            })
        });
        let views = [0, 1, 2].map(|k: usize| {
            out[k].create_view(&wgpu::TextureViewDescriptor {
                format: (k == 0).then_some(wgpu::TextureFormat::Rgba8UnormSrgb),
                ..Default::default()
            })
        });
        let whole = [Cell::WHOLE];
        let cells = self.cells.get(set).map_or(&whole[..], |c| c);
        let squares = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("UDIM tiles"),
            size: std::mem::size_of_val(cells) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&squares, 0, bytemuck::cast_slice(cells));
        let attach = |view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("finer maps"),
                color_attachments: &views.each_ref().map(attach),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipelines.get(Kind::Finer));
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_bind_group(1, &maps.bind_group, &[]);
            pass.set_vertex_buffer(0, squares.slice(..));
            pass.draw(0..6, 0..cells.len() as u32);
        }
        Some(out)
    }

    /// Tells the shader what tiles there are (none, unless they are `shown`), where that changed.
    pub(crate) fn write_tiles(&mut self, shown: bool) {
        for (set, tiles) in self.tiles.iter_mut().enumerate() {
            let Some(t) = tiles else { continue };
            let repeats = self.repeat.get(set).copied().unwrap_or(false);
            let pictures = t.pictures.as_ref().filter(|_| shown);
            let uniform = uniform(&t.places, pictures, repeats);
            if t.written != Some(uniform) {
                self.queue
                    .write_buffer(&t.uniform, 0, bytemuck::bytes_of(&uniform));
                t.written = Some(uniform);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_fit_in_their_share_of_memory() {
        assert_eq!(tile_room(4096, 1), 4096);
        assert_eq!(tile_room(4096, 4), 2048);
        assert_eq!(tile_room(2048, 8), 1024);
        assert_eq!(tile_room(300, 1), 512);
        for count in 1..=MAX_TILES as u32 {
            assert!(u64::from(tile_room(4096, count)).pow(2) * 12 * u64::from(count) <= MEMORY);
        }
    }

    #[test]
    fn the_shader_has_the_tiles_as_they_are_written() {
        let source = crate::pipelines::shader_source();
        let module = wgpu::naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        for (name, size) in [
            ("Tile", std::mem::size_of::<TileUniform>()),
            ("Tiles", std::mem::size_of::<TilesUniform>()),
        ] {
            let mut types = module.types.iter();
            let (_, ty) = types
                .find(|(_, t)| t.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("no {name}"));
            let wgpu::naga::TypeInner::Struct { span, .. } = &ty.inner else {
                panic!("{name} is a struct");
            };
            assert_eq!(*span as usize, size, "{name}");
        }
        assert!(source.contains(&format!("const MAX_TILES: u32 = {MAX_TILES}u;")));
        // No more pictures than any graphics card takes at once.
        assert!(
            source.matches(": texture_").count() - source.matches("tex: texture_").count() <= 16
        );
    }
}
