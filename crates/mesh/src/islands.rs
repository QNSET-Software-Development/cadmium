//! What a UV layout is like: its islands, how much of the tiles they fill, where they lie on each
//! other, how they are stretched, and how much texture each part of the model gets.

use crate::surface::SurfaceMesh;
use crate::unwrap::stretches;
use crate::{udim, uv_raster};
use glam::{DVec2, Vec2};

/// The islands of a surface's UVs, whatever material they are of.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UvIslands {
    /// The island of each triangle.
    pub of: Vec<u32>,
    pub islands: Vec<UvIsland>,
}

/// One island.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct UvIsland {
    pub material: u32,
    pub triangles: u32,
    /// Its area on the model, and in tiles.
    pub area: f32,
    pub uv_area: f32,
}

impl UvIsland {
    /// How many tiles' sides a length of one on the model takes, on average.
    pub fn density(&self) -> f32 {
        if self.area > 0.0 {
            (self.uv_area / self.area).sqrt()
        } else {
            0.0
        }
    }
}

/// What a material's layout is like.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LayoutStats {
    pub islands: u32,
    pub triangles: u32,
    pub tiles: u32,
    /// Shares of the tiles that are filled, and of what is filled that is filled more than once.
    pub filled: f32,
    pub overlapping: f32,
    /// How much lengths are off within the islands: but for the worst twentieth of the area, and
    /// on average.
    pub stretch: f32,
    pub mean_stretch: f32,
    /// Tiles' sides to a length of one on the model (the side of a square as large as the tile,
    /// if it is none): over everything, and the least and most any
    /// island has (those without area left out).
    pub density: f32,
    pub least: f32,
    pub most: f32,
}

impl SurfaceMesh {
    /// The UVs of a triangle as the mesh has them (not as its tiles are laid out in an atlas).
    pub fn authored_triangle_uvs(&self, triangle: u32) -> [Vec2; 3] {
        let uvs = if self.authored_uvs.is_empty() {
            &self.uvs
        } else {
            &self.authored_uvs
        };
        self.triangles[triangle as usize].map(|i| uvs[i as usize])
    }

    /// The most and the least a triangle's lengths are stretched on their way into its texture, in
    /// widths of a tile that is `shape` times as high as it is wide.
    pub fn triangle_stretches(&self, triangle: u32, shape: f32) -> Option<(f32, f32)> {
        let [a, b, c] = self.triangle_positions(triangle).map(|p| p.as_dvec3());
        let l = a.distance(b);
        if l <= 0.0 {
            return None;
        }
        let x = (b - a) / l;
        let along = (c - a).dot(x);
        let up = ((c - a) - x * along).length();
        if up <= 0.0 {
            return None;
        }
        let widths = DVec2::new(1.0, f64::from(shape));
        let uv = self
            .authored_triangle_uvs(triangle)
            .map(|p| p.as_dvec2() * widths);
        let sides = [DVec2::new(l, 0.0), DVec2::new(along, up)];
        let (long, short) = stretches(sides, [uv[1] - uv[0], uv[2] - uv[0]]);
        Some((long as f32, short as f32))
    }
}

impl UvIslands {
    pub fn find(surface: &SurfaceMesh) -> UvIslands {
        let n = surface.triangles.len();
        // Triangles with a corner in common (the same place with the same UV) hang together.
        let mut same: Vec<u32> = (0..n as u32).collect();
        fn root(same: &mut [u32], mut i: u32) -> u32 {
            while same[i as usize] != i {
                same[i as usize] = same[same[i as usize] as usize];
                i = same[i as usize];
            }
            i
        }
        // Sides rather than corners: islands that touch in a point are two.
        let mut sides: Vec<([u32; 10], u32)> = Vec::with_capacity(3 * n);
        for t in 0..n as u32 {
            let p = surface.triangle_positions(t);
            let uv = surface.triangle_uvs(t);
            for k in 0..3 {
                let end = |k: usize| {
                    let (p, uv) = (p[k], uv[k]);
                    [p.x, p.y, p.z, uv.x, uv.y].map(|v| (v + 0.0).to_bits())
                };
                let (a, b) = (end(k), end((k + 1) % 3));
                let (a, b) = if a <= b { (a, b) } else { (b, a) };
                let mut key = [0u32; 10];
                key[..5].copy_from_slice(&a);
                key[5..].copy_from_slice(&b);
                sides.push((key, t));
            }
        }
        sides.sort_unstable();
        for s in sides.windows(2) {
            let ((a, t), (b, u)) = (s[0], s[1]);
            let alike = |i: u32| {
                (
                    surface.triangle_material[i as usize],
                    surface.triangle_object[i as usize],
                )
            };
            if a == b && alike(t) == alike(u) {
                let (x, y) = (root(&mut same, t), root(&mut same, u));
                same[x.max(y) as usize] = x.min(y);
            }
        }
        let mut out = UvIslands {
            of: vec![0; n],
            islands: Vec::new(),
        };
        let mut number = vec![u32::MAX; n];
        for t in 0..n as u32 {
            let r = root(&mut same, t) as usize;
            if number[r] == u32::MAX {
                number[r] = out.islands.len() as u32;
                out.islands.push(UvIsland {
                    material: surface.triangle_material[t as usize],
                    ..Default::default()
                });
            }
            out.of[t as usize] = number[r];
            let island = &mut out.islands[number[r] as usize];
            let [a, b, c] = surface.triangle_positions(t);
            island.triangles += 1;
            island.area += 0.5 * (b - a).cross(c - a).length();
            island.uv_area += 0.5 * uv_raster::signed_area2(surface.authored_triangle_uvs(t)).abs();
        }
        out
    }

    /// What the layout of `material` is like on tiles `shape` times as high as they are wide.
    pub fn stats(&self, surface: &SurfaceMesh, material: u32, shape: f32) -> LayoutStats {
        const N: u32 = 512;
        let mut out = LayoutStats::default();
        let (mut area, mut uv_area) = (0.0f64, 0.0f64);
        let (mut least, mut most) = (f32::MAX, 0.0f32);
        for i in self.islands.iter().filter(|i| i.material == material) {
            out.islands += 1;
            out.triangles += i.triangles;
            area += f64::from(i.area);
            uv_area += f64::from(i.uv_area);
        }
        for i in self.islands.iter().filter(|i| i.material == material) {
            if f64::from(i.area) > 1e-6 * area {
                least = least.min(i.density());
                most = most.max(i.density());
            }
        }
        out.density = if area > 0.0 {
            (uv_area / area).sqrt() as f32
        } else {
            0.0
        };
        out.least = if most > 0.0 { least } else { 0.0 };
        out.most = most;
        let mut cover: std::collections::BTreeMap<u32, Vec<u8>> = Default::default();
        let mut stretch: Vec<(f32, f32)> = Vec::new();
        for t in 0..surface.triangles.len() as u32 {
            if surface.triangle_material[t as usize] != material {
                continue;
            }
            let uv = surface.authored_triangle_uvs(t);
            let (tile, _) = udim::tile_of((uv[0] + uv[1] + uv[2]) / 3.0);
            let o = udim::tile_origin(tile);
            let cover = cover
                .entry(tile)
                .or_insert_with(|| vec![0; (N * N) as usize]);
            uv_raster::rasterize(uv.map(|p| (p - o) * N as f32), N, N, |x, y, _| {
                let c = &mut cover[(y * N + x) as usize];
                *c = c.saturating_add(1);
            });
            let island = &self.islands[self.of[t as usize] as usize];
            let d = island.density() * shape.sqrt();
            let stretches = surface.triangle_stretches(t, shape);
            if let Some((long, short)) = stretches.filter(|_| d > 0.0) {
                let [a, b, c] = surface.triangle_positions(t);
                let s = (long / d).max(d / short.max(1e-3 * d)) - 1.0;
                stretch.push((s, 0.5 * (b - a).cross(c - a).length()));
            }
        }
        let texels = |f: &dyn Fn(u8) -> bool| -> usize {
            cover.values().flatten().filter(|c| f(**c)).count()
        };
        let (filled, twice) = (texels(&|c| c > 0), texels(&|c| c > 1));
        out.tiles = cover.len() as u32;
        out.filled = filled as f32 / (cover.len().max(1) as f32 * (N * N) as f32);
        out.overlapping = twice as f32 / filled.max(1) as f32;
        stretch.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let whole: f32 = stretch.iter().map(|s| s.1).sum();
        if whole > 0.0 {
            out.mean_stretch = stretch.iter().map(|(s, a)| s * a).sum::<f32>() / whole;
            let mut seen = 0.0;
            out.stretch = stretch
                .iter()
                .find(|(_, a)| {
                    seen += a;
                    seen > 0.05 * whole
                })
                .map_or(0.0, |s| s.0);
        }
        out
    }

    /// The triangles that share a part of the texture with another triangle (more of them than
    /// their borders).
    pub fn overlapping(&self, surface: &SurfaceMesh) -> Vec<bool> {
        const N: u32 = 1024;
        let n = surface.triangles.len();
        let mut out = vec![false; n];
        let mut materials: Vec<u32> = surface.triangle_material.clone();
        materials.sort_unstable();
        materials.dedup();
        for m in materials {
            // The first triangle on each cell of each tile.
            let mut first: std::collections::HashMap<u32, Vec<u32>> = Default::default();
            for t in (0..n as u32).filter(|t| surface.triangle_material[*t as usize] == m) {
                let uv = surface.authored_triangle_uvs(t);
                let (tile, _) = udim::tile_of((uv[0] + uv[1] + uv[2]) / 3.0);
                let o = udim::tile_origin(tile);
                let first = first
                    .entry(tile)
                    .or_insert_with(|| vec![u32::MAX; (N * N) as usize]);
                uv_raster::rasterize(uv.map(|p| (p - o) * N as f32), N, N, |x, y, _| {
                    let f = &mut first[(y * N + x) as usize];
                    if *f == u32::MAX {
                        *f = t;
                    } else {
                        out[*f as usize] = true;
                        out[t as usize] = true;
                    }
                });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    #[test]
    fn a_layouts_islands_are_counted_and_measured() {
        // The cube has six faces of one square each, four of them in the material "Side".
        let s = SurfaceMesh::from_scene(&fixtures::cube(4), 0).expect("uv");
        let islands = UvIslands::find(&s);
        assert_eq!(islands.islands.len(), 6);
        assert_eq!(islands.of.len(), s.triangles.len());
        for i in &islands.islands {
            assert!((i.area - 1.0).abs() < 1e-4 && i.triangles == 32, "{i:?}");
        }
        let stats = islands.stats(&s, 0, 1.0);
        assert_eq!((stats.islands, stats.tiles), (4, 1));
        // (Its faces lie in cells half as wide again as high.)
        assert!(stats.overlapping == 0.0, "{stats:?}");
        assert!(
            (stats.stretch - (1.5f32.sqrt() - 1.0)).abs() < 1e-3,
            "{stats:?}"
        );
        assert!((stats.density - islands.islands[0].density()).abs() < 1e-4);
        assert!(islands.overlapping(&s).iter().all(|o| !o));
    }

    #[test]
    fn what_shares_its_texture_and_what_is_stretched_is_found() {
        let s = SurfaceMesh::from_scene(&fixtures::mirrored_plane(8), 0).expect("uv");
        let islands = UvIslands::find(&s);
        let stats = islands.stats(&s, 0, 1.0);
        assert!(stats.overlapping > 0.9, "{stats:?}");
        assert!(islands.overlapping(&s).iter().all(|o| *o));
        // A ball's usual UVs are stretched towards the poles.
        let s = SurfaceMesh::from_scene(&fixtures::uv_sphere(48, 24, 1.0), 0).expect("uv");
        let stats = UvIslands::find(&s).stats(&s, 0, 1.0);
        assert!(stats.stretch > 0.8 && stats.mean_stretch > 0.2, "{stats:?}");
        let s = SurfaceMesh::from_scene(&fixtures::udim_plane(4), 0).expect("uv");
        assert_eq!(UvIslands::find(&s).stats(&s, 0, 1.0).tiles, 3);
    }
}
