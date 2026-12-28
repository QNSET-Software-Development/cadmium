//! Sparse paint storage. Every paint raster channel ("slice") is cut into `TILE`^2 texel tiles
//! held in one pool buffer (four half floats per texel, premultiplied value and coverage), and a
//! page table maps (slice, tile) to a pool tile. Tiles nobody painted have no pool tile and read
//! as transparent, so memory follows the painted area rather than the texture size. The
//! compositor and the brush read through the page table (`raster_load` in the shaders).
//!
//! Stroke checkpoints (see `brush.rs`) keep the tiles a stroke replaced in the same pool.

use cadmium_document::LayerId;
use cadmium_material::Channel;
use cadmium_painting::DirtyRect;
use glam::Vec4;
use std::collections::HashMap;

/// Tile side in texels (matches `TILE` in the shaders).
pub(crate) const TILE: u32 = 64;
pub(crate) const TILE_TEXELS: u32 = TILE * TILE;
/// Bytes of one tile (four half floats per texel).
pub(crate) const TILE_BYTES: u64 = TILE_TEXELS as u64 * 8;
/// "No tile" in page tables.
pub(crate) const NONE: u32 = u32::MAX;
/// Pool tiles allocated up front.
const INITIAL_TILES: u32 = 64;

/// A raster channel: (raster id, channel).
pub(crate) type SliceKey = (LayerId, Channel);

/// The pool ran out of room: it cannot grow past the device's storage-binding limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PoolFull;

#[derive(Debug)]
pub(crate) struct TileStore {
    /// Texture size in texels.
    size: (u32, u32),
    pub(crate) tiles_x: u32,
    pub(crate) tiles_y: u32,
    pub(crate) pool: wgpu::Buffer,
    /// Tiles the pool holds.
    capacity: u32,
    /// Tiles the pool may grow to.
    max_tiles: u32,
    free: Vec<u32>,
    /// Pool tiles below this index have been handed out (in use or in `free`); those above are
    /// untouched and still zero.
    next: u32,
    pub(crate) pages: wgpu::Buffer,
    /// CPU copy of the page table: `slice * per_slice + tile`.
    table: Vec<u32>,
    /// Range of `table` (words) not yet uploaded.
    dirty: Option<(usize, usize)>,
    pub(crate) slices: HashMap<SliceKey, u32>,
    free_slices: Vec<u32>,
    next_slice: u32,
}

impl TileStore {
    pub(crate) fn new(device: &wgpu::Device, size: (u32, u32)) -> Self {
        let tiles_x = size.0.div_ceil(TILE).max(1);
        let tiles_y = size.1.div_ceil(TILE).max(1);
        let limits = device.limits();
        let max_bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let max_tiles = (max_bytes / TILE_BYTES).min(u32::MAX as u64 - 1) as u32;
        let capacity = INITIAL_TILES.min(max_tiles).max(1);
        let slices = 4;
        let per_slice = (tiles_x * tiles_y) as usize;
        let table = vec![NONE; per_slice * slices];
        TileStore {
            size,
            tiles_x,
            tiles_y,
            pool: pool_buffer(device, capacity),
            capacity,
            max_tiles,
            free: Vec::new(),
            next: 0,
            pages: page_buffer(device, table.len()),
            dirty: Some((0, table.len())),
            table,
            slices: HashMap::new(),
            free_slices: Vec::new(),
            next_slice: 0,
        }
    }

    /// Tiles per slice.
    pub(crate) fn per_slice(&self) -> u32 {
        self.tiles_x * self.tiles_y
    }

    /// Pool tiles in use (painted tiles plus stroke snapshots).
    pub(crate) fn used_tiles(&self) -> u32 {
        self.next - self.free.len() as u32
    }

    /// GPU bytes held: the pool and the page table.
    pub(crate) fn bytes(&self) -> u64 {
        self.pool.size() + self.pages.size()
    }

    /// The slice for `key`, assigning one if needed; `fresh` is true when it was just assigned
    /// (it holds no tiles yet).
    pub(crate) fn acquire(&mut self, device: &wgpu::Device, key: SliceKey) -> (u32, bool) {
        if let Some(&s) = self.slices.get(&key) {
            return (s, false);
        }
        let slice = match self.free_slices.pop() {
            Some(s) => s,
            None => {
                self.next_slice += 1;
                self.next_slice - 1
            }
        };
        let per = self.per_slice() as usize;
        let needed = (slice as usize + 1) * per;
        if needed > self.table.len() {
            let len = needed.next_power_of_two().max(self.table.len() * 2);
            self.table.resize(len, NONE);
            self.pages = page_buffer(device, len);
            self.dirty = Some((0, len));
        }
        self.slices.insert(key, slice);
        (slice, true)
    }

    /// Frees `key`'s slice and all its tiles.
    pub(crate) fn release(&mut self, key: SliceKey) {
        let Some(slice) = self.slices.remove(&key) else {
            return;
        };
        let per = self.per_slice() as usize;
        let row = slice as usize * per;
        for t in row..row + per {
            if self.table[t] != NONE {
                self.free.push(self.table[t]);
                self.table[t] = NONE;
            }
        }
        self.mark(row, row + per);
        self.free_slices.push(slice);
    }

    /// The pool tile at `tile` of `slice` (or [`NONE`]).
    pub(crate) fn page(&self, slice: u32, tile: u32) -> u32 {
        self.table[(slice * self.per_slice() + tile) as usize]
    }

    pub(crate) fn set_page(&mut self, slice: u32, tile: u32, pool_tile: u32) {
        let i = (slice * self.per_slice() + tile) as usize;
        self.table[i] = pool_tile;
        self.mark(i, i + 1);
    }

    fn mark(&mut self, start: usize, end: usize) {
        self.dirty = Some(match self.dirty {
            Some((a, b)) => (a.min(start), b.max(end)),
            None => (start, end),
        });
    }

    /// Uploads page-table changes (before dispatches that read them).
    pub(crate) fn flush(&mut self, queue: &wgpu::Queue) {
        if let Some((a, b)) = self.dirty.take() {
            queue.write_buffer(
                &self.pages,
                a as u64 * 4,
                bytemuck::cast_slice(&self.table[a..b]),
            );
        }
    }

    /// Makes room for `n` more tiles, growing the pool if needed. Call before recording
    /// commands that use the pool: growing replaces the buffer.
    pub(crate) fn reserve(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        n: u32,
    ) -> Result<(), PoolFull> {
        let available = self.free.len() as u64 + (self.capacity - self.next) as u64;
        if available >= n as u64 {
            return Ok(());
        }
        let needed = self.capacity as u64 + (n as u64 - available);
        if needed > self.max_tiles as u64 {
            return Err(PoolFull);
        }
        let capacity = (self.capacity as u64 * 2)
            .max(needed)
            .min(self.max_tiles as u64) as u32;
        let grown = pool_buffer(device, capacity);
        if self.next > 0 {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("grow tile pool"),
            });
            encoder.copy_buffer_to_buffer(&self.pool, 0, &grown, 0, self.next as u64 * TILE_BYTES);
            queue.submit([encoder.finish()]);
        }
        self.pool = grown;
        self.capacity = capacity;
        Ok(())
    }

    /// A pool tile with undefined contents ([`TileStore::reserve`] first).
    pub(crate) fn alloc(&mut self) -> u32 {
        if let Some(t) = self.free.pop() {
            return t;
        }
        assert!(
            self.next < self.capacity,
            "tile pool: reserve before allocating"
        );
        self.next += 1;
        self.next - 1
    }

    /// A transparent pool tile ([`TileStore::reserve`] first); the clear is recorded in
    /// `encoder`.
    pub(crate) fn alloc_zeroed(&mut self, encoder: &mut wgpu::CommandEncoder) -> u32 {
        if let Some(t) = self.free.pop() {
            encoder.clear_buffer(&self.pool, t as u64 * TILE_BYTES, Some(TILE_BYTES));
            return t;
        }
        // Never used: still zero.
        self.alloc()
    }

    pub(crate) fn free_tile(&mut self, t: u32) {
        if t != NONE {
            self.free.push(t);
        }
    }

    /// Tiles (indices within a slice) overlapping `rect`.
    pub(crate) fn tiles_in(&self, rect: DirtyRect) -> impl Iterator<Item = u32> + '_ {
        let (x0, y0) = (rect.x0 / TILE, rect.y0 / TILE);
        let x1 = rect.x1.div_ceil(TILE).min(self.tiles_x);
        let y1 = rect.y1.div_ceil(TILE).min(self.tiles_y);
        (y0..y1).flat_map(move |y| (x0..x1).map(move |x| y * self.tiles_x + x))
    }

    /// Texel bounds of tile `tile`.
    pub(crate) fn tile_rect(&self, tile: u32) -> DirtyRect {
        let (x, y) = ((tile % self.tiles_x) * TILE, (tile / self.tiles_x) * TILE);
        DirtyRect {
            x0: x,
            y0: y,
            x1: (x + TILE).min(self.size.0),
            y1: (y + TILE).min(self.size.1),
        }
    }

    /// Uploads `rect` of a CPU raster channel (premultiplied, `width` texels per row) into
    /// `slice`. Tiles with no paint and no pool tile stay unallocated.
    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slice: u32,
        data: &[Vec4],
        rect: DirtyRect,
    ) -> Result<(), PoolFull> {
        let width = self.size.0;
        let tiles: Vec<u32> = self.tiles_in(rect).collect();
        let texel = |x: u32, y: u32| data[(y * width + x) as usize];
        let painted =
            |r: DirtyRect| (r.y0..r.y1).any(|y| (r.x0..r.x1).any(|x| texel(x, y) != Vec4::ZERO));
        let wanted: Vec<u32> = tiles
            .iter()
            .copied()
            .filter(|&t| self.page(slice, t) != NONE || painted(self.tile_rect(t)))
            .collect();
        let new = wanted
            .iter()
            .filter(|&&t| self.page(slice, t) == NONE)
            .count() as u32;
        self.reserve(device, queue, new)?;
        let mut bits = vec![0u16; TILE_TEXELS as usize * 4];
        for t in wanted {
            let r = self.tile_rect(t);
            bits.fill(0);
            for y in r.y0..r.y1 {
                for x in r.x0..r.x1 {
                    let i = (((y - r.y0) * TILE + (x - r.x0)) * 4) as usize;
                    let v = texel(x, y).to_array();
                    for k in 0..4 {
                        bits[i + k] = half::f16::from_f32(v[k]).to_bits();
                    }
                }
            }
            let mut pool_tile = self.page(slice, t);
            if pool_tile == NONE {
                pool_tile = self.alloc();
                self.set_page(slice, t, pool_tile);
            }
            queue.write_buffer(
                &self.pool,
                pool_tile as u64 * TILE_BYTES,
                bytemuck::cast_slice(&bits),
            );
        }
        Ok(())
    }

    /// Reads `slice` back as a dense raster (premultiplied value, coverage). Blocks; for tests
    /// and diagnostics.
    pub(crate) fn read(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slice: u32,
    ) -> Option<Vec<Vec4>> {
        let (w, h) = self.size;
        let mut out = vec![Vec4::ZERO; (w * h) as usize];
        if self.next == 0 {
            return Some(out);
        }
        let bytes = crate::read_buffer(device, queue, &self.pool, self.next as u64 * TILE_BYTES)?;
        let halves: &[u16] = bytemuck::cast_slice(&bytes);
        for t in 0..self.per_slice() {
            let pool_tile = self.page(slice, t);
            if pool_tile == NONE {
                continue;
            }
            let base = pool_tile as usize * TILE_TEXELS as usize * 4;
            let r = self.tile_rect(t);
            for y in r.y0..r.y1 {
                for x in r.x0..r.x1 {
                    let i = base + (((y - r.y0) * TILE + (x - r.x0)) * 4) as usize;
                    out[(y * w + x) as usize] = Vec4::from_array(std::array::from_fn(|k| {
                        half::f16::from_bits(halves[i + k]).to_f32()
                    }));
                }
            }
        }
        Some(out)
    }
}

fn pool_buffer(device: &wgpu::Device, tiles: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("paint tiles"),
        size: tiles.max(1) as u64 * TILE_BYTES,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn page_buffer(device: &wgpu::Device, words: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("paint page table"),
        size: (words.max(4) * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}
