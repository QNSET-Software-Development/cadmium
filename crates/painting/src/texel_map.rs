//! Texel -> surface correspondence for one Texture Set at one resolution.

use cadmium_mesh::{SurfaceMesh, Vec2, Vec3, bvh::closest_point_on_triangle, uv_raster};

/// What a texel represents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TexelState {
    /// Not covered by any triangle of this Texture Set, nor within the gutter margin.
    Empty = 0,
    /// The texel center lies inside at least one UV triangle.
    Interior = 1,
    /// Outside every UV triangle but within the gutter margin of one; its surface point is
    /// extrapolated from the nearest triangle so seams filter correctly.
    Gutter = 2,
}

/// Samples of a triangle lie together by squares of the texture this many texels wide: the tiles
/// paint is kept in on the graphics card, which reads those a dab reaches.
pub const SAMPLE_TILE: u32 = 64;

/// One surface point represented by a texel. A texel may have several (overlapping/mirrored UVs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TexelSample {
    pub texel: u32,
    pub position: Vec3,
}

/// Correspondence between texels of a Texture Set and points on the mesh surface.
///
/// Samples are grouped by surface triangle so a brush dab can visit only the texels of the
/// triangles near it.
#[derive(Debug, Clone)]
pub struct TexelMap {
    width: u32,
    height: u32,
    tri_offsets: Vec<u32>,
    samples: Vec<TexelSample>,
    face_normals: Vec<Vec3>,
    state: Vec<TexelState>,
    /// Upper bound on how far (world units) a gutter sample lies from its source triangle. Brush
    /// queries enlarge their search radius by this much so gutter texels are not missed.
    gutter_reach: f32,
}

/// Sorts `samples` (texels with weights) by the tile of their texel, keeping their order within
/// each.
fn by_tile(samples: &mut Vec<(u32, Vec3)>, tile_of: impl Fn(u32) -> u32) {
    if samples
        .windows(2)
        .all(|w| tile_of(w[0].0) <= tile_of(w[1].0))
    {
        return;
    }
    if samples.len() < 1 << 16 {
        samples.sort_by_key(|s| tile_of(s.0));
        return;
    }
    // (Counted, for the millions a large triangle has.)
    let tiles = samples.iter().map(|s| tile_of(s.0)).max().unwrap_or(0) as usize + 1;
    let mut starts = vec![0u32; tiles + 1];
    for s in samples.iter() {
        starts[tile_of(s.0) as usize + 1] += 1;
    }
    for t in 0..tiles {
        starts[t + 1] += starts[t];
    }
    let mut sorted = vec![(0, Vec3::ZERO); samples.len()];
    for s in samples.iter() {
        let at = &mut starts[tile_of(s.0) as usize];
        sorted[*at as usize] = *s;
        *at += 1;
    }
    *samples = sorted;
}

impl TexelMap {
    /// Builds the map for triangles whose material slot is `material` (one Texture Set), at
    /// `width * height`, with a gutter of `gutter_texels` around every UV island. In a UDIM
    /// atlas, triangles cover and pad only their own tile's cell.
    pub fn build(
        surface: &SurfaceMesh,
        material: u32,
        width: u32,
        height: u32,
        gutter_texels: f32,
    ) -> TexelMap {
        let texel_count = (width * height) as usize;
        let tri_count = surface.triangles.len();
        let scale = Vec2::new(width as f32, height as f32);
        let in_set = |t: usize| surface.triangle_material[t] == material;
        let texel_tri = |t: usize| surface.triangle_uvs(t as u32).map(|uv| uv * scale);

        // Pass 1: interior coverage, grouped per triangle.
        let mut per_tri: Vec<Vec<(u32, Vec3)>> = vec![Vec::new(); tri_count];
        let mut state = vec![TexelState::Empty; texel_count];
        let bounds = |t: usize| surface.triangle_texel_bounds(t as u32, width, height);
        for (t, bucket) in per_tri.iter_mut().enumerate() {
            if !in_set(t) {
                continue;
            }
            let [bx0, by0, bx1, by1] = bounds(t);
            uv_raster::rasterize(texel_tri(t), width, height, |x, y, w| {
                if x < bx0 || x >= bx1 || y < by0 || y >= by1 {
                    return;
                }
                let texel = y * width + x;
                state[texel as usize] = TexelState::Interior;
                bucket.push((texel, w));
            });
        }

        // Pass 2: assign each uncovered texel near an island to its nearest triangle.
        if gutter_texels > 0.0 {
            let mut gutter_best = vec![(f32::INFINITY, u32::MAX); texel_count];
            for t in (0..tri_count).filter(|&t| in_set(t)) {
                let tri = texel_tri(t);
                if uv_raster::signed_area2(tri).abs() < 1e-12 {
                    continue;
                }
                let lo = tri[0].min(tri[1]).min(tri[2]) - Vec2::splat(gutter_texels);
                let hi = tri[0].max(tri[1]).max(tri[2]) + Vec2::splat(gutter_texels);
                // The gutter stays inside the triangle's UDIM cell (the whole texture otherwise).
                let [bx0, by0, bx1, by1] = bounds(t);
                let x0 = ((lo.x - 0.5).ceil().max(0.0) as u32).max(bx0);
                let y0 = ((lo.y - 0.5).ceil().max(0.0) as u32).max(by0);
                let x1 = ((hi.x - 0.5).floor().min(bx1 as f32 - 1.0)).max(-1.0);
                let y1 = ((hi.y - 0.5).floor().min(by1 as f32 - 1.0)).max(-1.0);
                if x1 < 0.0 || y1 < 0.0 {
                    continue;
                }
                for y in y0..=y1 as u32 {
                    for x in x0..=x1 as u32 {
                        let texel = (y * width + x) as usize;
                        if state[texel] == TexelState::Interior {
                            continue;
                        }
                        let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                        let d = uv_raster::distance_to_triangle(p, tri);
                        let best = &mut gutter_best[texel];
                        // Ties resolve to the lower triangle index for determinism.
                        if d <= gutter_texels
                            && (d < best.0 || (d == best.0 && (t as u32) < best.1))
                        {
                            *best = (d, t as u32);
                        }
                    }
                }
            }
            for (texel, &(_, t)) in gutter_best.iter().enumerate() {
                if t == u32::MAX {
                    continue;
                }
                let p = Vec2::new(
                    (texel as u32 % width) as f32 + 0.5,
                    (texel as u32 / width) as f32 + 0.5,
                );
                if let Some(w) = uv_raster::barycentric(p, texel_tri(t as usize)) {
                    state[texel] = TexelState::Gutter;
                    per_tri[t as usize].push((texel as u32, w));
                }
            }
        }

        // Flatten to CSR and resolve world positions.
        let mut tri_offsets = Vec::with_capacity(tri_count + 1);
        let mut samples = Vec::with_capacity(per_tri.iter().map(Vec::len).sum());
        let mut gutter_reach = 0.0f32;
        tri_offsets.push(0);
        let tiles_x = width.div_ceil(SAMPLE_TILE);
        let tile_of =
            |texel: u32| texel / width / SAMPLE_TILE * tiles_x + texel % width / SAMPLE_TILE;
        for (t, mut bucket) in per_tri.into_iter().enumerate() {
            // (In the order they were found within a tile.)
            by_tile(&mut bucket, tile_of);
            let [a, b, c] = surface.triangle_positions(t as u32);
            for (texel, w) in bucket {
                let position = surface.interpolate_position(t as u32, w);
                if state[texel as usize] == TexelState::Gutter {
                    gutter_reach = gutter_reach
                        .max((closest_point_on_triangle(position, a, b, c) - position).length());
                }
                samples.push(TexelSample { texel, position });
            }
            tri_offsets.push(samples.len() as u32);
        }
        let face_normals = (0..tri_count as u32)
            .map(|t| surface.face_normal(t))
            .collect();

        TexelMap {
            width,
            height,
            tri_offsets,
            samples,
            face_normals,
            state,
            gutter_reach,
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    /// Barycentric weights of texel `texel`'s centre within triangle `triangle` (outside
    /// `[0, 1]` for gutter texels, which are extrapolated): the weights its sample was built
    /// from. Recomputed rather than stored, which keeps samples small.
    pub fn barycentric(&self, surface: &SurfaceMesh, triangle: u32, texel: u32) -> Vec3 {
        let scale = Vec2::new(self.width as f32, self.height as f32);
        let tri = surface.triangle_uvs(triangle).map(|uv| uv * scale);
        let p = Vec2::new(
            (texel % self.width) as f32 + 0.5,
            (texel / self.width) as f32 + 0.5,
        );
        uv_raster::barycentric(p, tri).unwrap_or(Vec3::splat(1.0 / 3.0))
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn texel_count(&self) -> usize {
        (self.width * self.height) as usize
    }

    pub fn state(&self, texel: u32) -> TexelState {
        self.state[texel as usize]
    }

    pub fn states(&self) -> &[TexelState] {
        &self.state
    }

    pub fn samples_of(&self, triangle: u32) -> &[TexelSample] {
        let (s, e) = (
            self.tri_offsets[triangle as usize],
            self.tri_offsets[triangle as usize + 1],
        );
        &self.samples[s as usize..e as usize]
    }

    /// Every sample, grouped by triangle (see [`TexelMap::triangle_offsets`]).
    pub fn samples(&self) -> &[TexelSample] {
        &self.samples
    }

    /// `samples()[offsets[t]..offsets[t + 1]]` are the samples of triangle `t`.
    pub fn triangle_offsets(&self) -> &[u32] {
        &self.tri_offsets
    }

    /// Number of triangles the map was built over (all surface triangles).
    pub fn triangle_count(&self) -> usize {
        self.tri_offsets.len() - 1
    }

    pub fn face_normal(&self, triangle: u32) -> Vec3 {
        self.face_normals[triangle as usize]
    }

    pub fn gutter_reach(&self) -> f32 {
        self.gutter_reach
    }

    /// Mask of texels that carry surface data (interior or gutter).
    pub fn valid_mask(&self) -> Vec<bool> {
        self.state.iter().map(|&s| s != TexelState::Empty).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadmium_mesh::fixtures;

    #[test]
    fn plane_texels_map_to_their_surface_points() {
        let scene = fixtures::split_seam_plane(4);
        let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv set");
        let map = TexelMap::build(&surface, 0, 128, 128, 2.0);
        // Every sample lies on (or, for gutter, in the plane of) z = 0.
        for t in 0..surface.triangles.len() as u32 {
            for s in map.samples_of(t) {
                assert!(s.position.z.abs() < 1e-5);
            }
        }
        let interior = map
            .states()
            .iter()
            .filter(|&&s| s == TexelState::Interior)
            .count();
        let gutter = map
            .states()
            .iter()
            .filter(|&&s| s == TexelState::Gutter)
            .count();
        // Two islands of 0.4 * 0.4 UV each at 128^2: about 2 * 51^2 texels.
        assert!((4900..5500).contains(&interior), "{interior}");
        assert!(gutter > 0);
        assert!(map.gutter_reach() > 0.0 && map.gutter_reach() < 0.05);
    }

    #[test]
    fn other_texture_sets_are_excluded() {
        let scene = fixtures::cube(1);
        let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv set");
        let side = TexelMap::build(&surface, 0, 96, 64, 0.0);
        let cap = TexelMap::build(&surface, 1, 96, 64, 0.0);
        for (a, b) in side.states().iter().zip(cap.states()) {
            assert!(!(*a == TexelState::Interior && *b == TexelState::Interior));
        }
        for t in 0..surface.triangles.len() as u32 {
            let in_side = surface.triangle_material[t as usize] == 0;
            assert_eq!(side.samples_of(t).is_empty(), !in_side);
        }
    }
}
