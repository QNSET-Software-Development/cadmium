//! UDIM tiles: UV layouts that spread a material over several 0-1 squares of UV space, each
//! square its own texture (tile `1001 + u + 10 v`, counted from the bottom-left).
//!
//! Cadmium paints a UDIM material as one Texture Set whose texture is an *atlas*: the tiles the
//! material uses sit side by side, each in a square cell of its own resolution - the Texture
//! Set's, or that halved for tiles painted smaller. [`SurfaceMesh`](crate::SurfaceMesh) remaps
//! the mesh's UVs into that atlas, so painting, baking and compositing work on one texture (and
//! strokes cross tile borders), while export cuts the atlas back into one file per tile.
//!
//! Cells are packed into a grid of full-size slots, largest tiles first; smaller tiles share a
//! slot's quarters (and their quarters), so no space is lost but the last slot's. With every
//! tile at full size the slots are simply the tiles, in tile order.

use glam::Vec2;
use std::collections::BTreeMap;

/// The first UDIM tile (the 0-1 square).
pub const FIRST_TILE: u32 = 1001;
/// Tiles per UDIM row.
pub const ROW_TILES: u32 = 10;

/// The UDIM tile of a canonical (top-left origin, `v` down) UV coordinate, and whether it lies
/// in the valid range (`u` in 0-10, `v` up from 0). Out-of-range coordinates are clamped to the
/// nearest valid tile.
pub fn tile_of(uv: Vec2) -> (u32, bool) {
    let col = uv.x.floor();
    // Canonical v points down; UDIM rows count up from the bottom of the 0-1 square.
    let row = (1.0 - uv.y).floor();
    let valid = (0.0..ROW_TILES as f32).contains(&col) && (0.0..100.0).contains(&row);
    let col = col.clamp(0.0, (ROW_TILES - 1) as f32) as u32;
    let row = row.clamp(0.0, 99.0) as u32;
    (FIRST_TILE + col + ROW_TILES * row, valid)
}

/// The tile of a triangle with UV `corners` (the tile its centre is in), whether that is in
/// the valid range, and whether the whole triangle lies inside the tile.
pub fn triangle_tile(corners: [Vec2; 3]) -> (u32, bool, bool) {
    let (tile, valid) = tile_of(corners.iter().sum::<Vec2>() / 3.0);
    let o = tile_origin(tile);
    let inside = corners.iter().all(|&uv| {
        let l = uv - o;
        (-1e-4..=1.0001).contains(&l.x) && (-1e-4..=1.0001).contains(&l.y)
    });
    (tile, valid, inside)
}

/// How a mesh's triangles lie in the unit squares of UV space (see
/// [`Scene::uv_tiles`](crate::Scene::uv_tiles)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TileStats {
    pub triangles: usize,
    /// Distinct tiles the triangles' centres are in.
    pub tiles: usize,
    /// Triangles that are not wholly inside the 0-1 square (those folding would move, or
    /// that reach over its edge).
    pub outside_square: usize,
    /// Triangles in a valid tile that reach outside it.
    pub crossing: usize,
    /// Triangles outside the range UDIM tiles are numbered in (left of u = 0, right of
    /// u = 10, or below v = 0).
    pub outside_range: usize,
}

impl TileStats {
    /// Whether the layout looks like something other than UDIM tiles: a texture that repeats
    /// over the surface, or shells parked outside the 0-1 square. Real UDIM layouts keep every
    /// island inside one tile of the valid range; here some triangles lie outside that range,
    /// or more than one in fifty reaches across a tile's edge (a few may, in a sloppy but
    /// real UDIM layout).
    pub fn looks_tiled(&self) -> bool {
        self.outside_range > 0 || self.crossing * 50 > self.triangles
    }

    /// Whether folding the UVs into the 0-1 square would change anything.
    pub fn outside_unit_square(&self) -> bool {
        self.outside_square > 0
    }
}

/// The UV-space square of tile `tile`, in canonical coordinates: (top-left corner, the square
/// spans one unit right and down).
pub fn tile_origin(tile: u32) -> Vec2 {
    let k = tile.saturating_sub(FIRST_TILE);
    let (col, row) = (k % ROW_TILES, k / ROW_TILES);
    Vec2::new(col as f32, -(row as f32))
}

/// Where a material's UDIM tiles sit in its Texture Set's texture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UdimLayout {
    /// UDIM numbers, ascending.
    pub tiles: Vec<u32>,
    /// Halvings of each tile's resolution (0: the Texture Set's).
    pub scales: Vec<u32>,
    /// Each tile's square: `[x, y, side]` in units ([`UdimLayout::units`] per full tile).
    cells: Vec<[u32; 3]>,
    /// Full-size slots across and down.
    pub columns: u32,
    pub rows: u32,
    /// Units per full tile: 2 to the largest halving.
    units: u32,
}

impl UdimLayout {
    /// Every tile at full size: a near-square grid in tile order.
    pub fn new(tiles: Vec<u32>) -> Self {
        Self::with_scales(tiles, &BTreeMap::new())
    }

    /// `tiles` (sorted and deduplicated here), each halved as `scales` says (missing: full
    /// size), packed into slots.
    pub fn with_scales(mut tiles: Vec<u32>, scales: &BTreeMap<u32, u8>) -> Self {
        tiles.sort_unstable();
        tiles.dedup();
        let halvings: Vec<u32> = tiles
            .iter()
            .map(|t| scales.get(t).copied().unwrap_or(0).min(15) as u32)
            .collect();
        let units = 1u32 << halvings.iter().copied().max().unwrap_or(0);
        let side = |k: usize| units >> halvings[k];
        // Whole slots the tiles fill (power-of-two squares, largest first, pack perfectly).
        let area: u64 = (0..tiles.len()).map(|k| (side(k) as u64).pow(2)).sum();
        let slots = area.div_ceil((units as u64).pow(2)).max(1) as u32;
        let columns = (slots as f32).sqrt().ceil() as u32;
        let mut rows = slots.div_ceil(columns);
        let mut order: Vec<usize> = (0..tiles.len()).collect();
        order.sort_by_key(|&k| (halvings[k], tiles[k]));
        // Free squares, `[x, y, side]`; full slots are opened in order as needed.
        let mut free: Vec<[u32; 3]> = Vec::new();
        let mut opened = 0;
        let mut cells = vec![[0; 3]; tiles.len()];
        for k in order {
            let s = side(k);
            let pick = free
                .iter()
                .enumerate()
                .filter(|(_, f)| f[2] >= s)
                .min_by_key(|(_, f)| (f[2], f[1], f[0]))
                .map(|(i, _)| i);
            let mut square = match pick {
                Some(i) => free.swap_remove(i),
                None => {
                    let j = opened;
                    opened += 1;
                    rows = rows.max(j / columns + 1);
                    [(j % columns) * units, (j / columns) * units, units]
                }
            };
            // Split down to the tile's size, keeping the top-left quarter each time.
            while square[2] > s {
                let h = square[2] / 2;
                let [x, y, _] = square;
                free.extend([[x + h, y, h], [x, y + h, h], [x + h, y + h, h]]);
                square = [x, y, h];
            }
            cells[k] = square;
        }
        UdimLayout {
            tiles,
            scales: halvings,
            cells,
            columns,
            rows,
            units,
        }
    }

    /// Index of `tile` in the layout.
    pub fn index(&self, tile: u32) -> Option<usize> {
        self.tiles.binary_search(&tile).ok()
    }

    /// The atlas size for full tiles of `tile_size` texels.
    pub fn texture_size(&self, tile_size: [u32; 2]) -> [u32; 2] {
        [tile_size[0] * self.columns, tile_size[1] * self.rows]
    }

    /// The resolution of the tile at `index` for full tiles of `tile_size` texels.
    pub fn tile_size(&self, index: usize, tile_size: [u32; 2]) -> [u32; 2] {
        tile_size.map(|r| r >> self.scales[index])
    }

    /// Texel rectangle `(x, y, width, height)` of the tile at `index` in an atlas whose full
    /// tiles are `tile_size`.
    pub fn tile_rect(&self, index: usize, tile_size: [u32; 2]) -> (u32, u32, u32, u32) {
        let [x, y, s] = self.cells[index];
        let u = self.units as u64;
        let scale = |v: u32, r: u32| (v as u64 * r as u64 / u) as u32;
        (
            scale(x, tile_size[0]),
            scale(y, tile_size[1]),
            scale(s, tile_size[0]),
            scale(s, tile_size[1]),
        )
    }

    /// The tile at `index` as fractions of the atlas: `[x, y, width, height]`.
    pub fn tile_fraction(&self, index: usize) -> [f32; 4] {
        let [x, y, s] = self.cells[index];
        let (w, h) = (
            (self.columns * self.units) as f32,
            (self.rows * self.units) as f32,
        );
        [x as f32 / w, y as f32 / h, s as f32 / w, s as f32 / h]
    }

    /// Maps a canonical UV coordinate in tile `tile` to atlas UV coordinates.
    pub fn to_atlas(&self, tile: u32, uv: Vec2) -> Vec2 {
        let [x, y, w, h] = self.tile_fraction(self.index(tile).unwrap_or(0));
        let local = uv - tile_origin(tile);
        Vec2::new(x + local.x * w, y + local.y * h)
    }

    /// The tile at atlas UV coordinate `uv` and the canonical UV there (inverse of
    /// [`UdimLayout::to_atlas`]); `None` in empty space or outside the atlas.
    pub fn from_atlas(&self, uv: Vec2) -> Option<(u32, Vec2)> {
        (0..self.tiles.len()).find_map(|k| {
            let [x, y, w, h] = self.tile_fraction(k);
            let local = (uv - Vec2::new(x, y)) / Vec2::new(w, h);
            ((0.0..1.0).contains(&local.x) && (0.0..1.0).contains(&local.y))
                .then(|| (self.tiles[k], tile_origin(self.tiles[k]) + local))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_count_from_the_bottom_left() {
        // Canonical v points down: the 0-1 square is v in (0, 1].
        assert_eq!(tile_of(Vec2::new(0.5, 0.5)), (1001, true));
        assert_eq!(tile_of(Vec2::new(1.5, 0.5)), (1002, true));
        assert_eq!(tile_of(Vec2::new(9.5, 0.5)), (1010, true));
        // One square up (v up in 1-2) is canonical v in (-1, 0].
        assert_eq!(tile_of(Vec2::new(0.5, -0.5)), (1011, true));
        assert_eq!(tile_of(Vec2::new(2.25, -1.5)), (1023, true));
        assert_eq!(tile_of(Vec2::new(-0.5, 0.5)), (1001, false));
        assert_eq!(tile_of(Vec2::new(0.5, 1.5)), (1001, false));
        assert_eq!(tile_origin(1023), Vec2::new(2.0, -2.0));
    }

    #[test]
    fn layouts_are_near_square_grids_that_round_trip() {
        let l = UdimLayout::new(vec![1011, 1001, 1002, 1002]);
        assert_eq!(l.tiles, [1001, 1002, 1011]);
        assert_eq!((l.columns, l.rows), (2, 2));
        assert_eq!(l.texture_size([512, 512]), [1024, 1024]);
        assert_eq!(l.tile_rect(2, [512, 512]), (0, 512, 512, 512));
        for (tile, uv) in [
            (1001, Vec2::new(0.25, 0.75)),
            (1002, Vec2::new(1.5, 0.1)),
            (1011, Vec2::new(0.9, -0.5)),
        ] {
            let a = l.to_atlas(tile, uv);
            let (back, uv2) = l.from_atlas(a).expect("in a cell");
            assert_eq!(back, tile);
            assert!((uv2 - uv).length() < 1e-6, "{uv} -> {a} -> {uv2}");
        }
        // The fourth cell is empty.
        assert!(l.from_atlas(Vec2::new(0.75, 0.75)).is_none());
        let wide = UdimLayout::new(vec![1001, 1002]);
        assert_eq!((wide.columns, wide.rows), (2, 1));
    }

    /// Smaller tiles share a slot's quarters: no cells overlap, every cell lies in the atlas
    /// at its own size, and UVs still round-trip.
    #[test]
    fn smaller_tiles_pack_into_quarters() {
        let tiles = vec![1001, 1002, 1003, 1004, 1005, 1011];
        let scales = BTreeMap::from([(1002, 1u8), (1003, 1), (1004, 2), (1005, 1), (1011, 2)]);
        let l = UdimLayout::with_scales(tiles, &scales);
        // One full slot plus 3 halves and 2 quarters (3 / 4 + 2 / 16 of a slot): two slots.
        assert_eq!((l.columns, l.rows), (2, 1));
        let res = [1024, 1024];
        assert_eq!(l.texture_size(res), [2048, 1024]);
        let rects: Vec<_> = (0..l.tiles.len()).map(|k| l.tile_rect(k, res)).collect();
        for (k, &(x, y, w, h)) in rects.iter().enumerate() {
            assert_eq!([w, h], l.tile_size(k, res));
            assert!(x + w <= 2048 && y + h <= 1024, "{k}: {:?}", rects[k]);
            for (j, &(x2, y2, w2, h2)) in rects.iter().enumerate().skip(k + 1) {
                let apart = x + w <= x2 || x2 + w2 <= x || y + h <= y2 || y2 + h2 <= y;
                assert!(apart, "tiles {} and {} overlap", l.tiles[k], l.tiles[j]);
            }
            let tile = l.tiles[k];
            let uv = tile_origin(tile) + Vec2::new(0.3, 0.6);
            let (back, uv2) = l.from_atlas(l.to_atlas(tile, uv)).expect("in its cell");
            assert_eq!(back, tile);
            assert!((uv2 - uv).length() < 1e-5);
        }
        assert_eq!(l.tile_size(l.index(1004).expect("1004"), res), [256, 256]);
        // All full size: the plain grid.
        assert_eq!(
            UdimLayout::with_scales(vec![1001, 1002, 1011], &BTreeMap::new()),
            UdimLayout::new(vec![1001, 1002, 1011])
        );
        // Any power of two down from the full size: in an 8K Texture Set, tiles of 4096, 128
        // and 64 beside a full one, each whole and at its own place.
        let scales = BTreeMap::from([(1002, 1u8), (1003, 6), (1004, 7)]);
        let l = UdimLayout::with_scales(vec![1001, 1002, 1003, 1004], &scales);
        let res = [8192, 8192];
        assert_eq!(l.texture_size(res), [16384, 8192]);
        let sizes: Vec<u32> = (0..4).map(|k| l.tile_size(k, res)[0]).collect();
        assert_eq!(sizes, [8192, 4096, 128, 64]);
        let rects: Vec<_> = (0..4).map(|k| l.tile_rect(k, res)).collect();
        for (k, &(x, y, w, h)) in rects.iter().enumerate() {
            assert_eq!((w, h), (sizes[k], sizes[k]));
            assert!(x % w == 0 && y % h == 0 && x + w <= 16384 && y + h <= 8192);
            for &(x2, y2, w2, h2) in rects.iter().skip(k + 1) {
                assert!(x + w <= x2 || x2 + w2 <= x || y + h <= y2 || y2 + h2 <= y);
            }
        }
    }
}
