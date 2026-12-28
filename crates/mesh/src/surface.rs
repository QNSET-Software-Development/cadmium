use crate::scene::Scene;
use crate::udim::{self, UdimLayout};
use glam::{Vec2, Vec3};
use std::collections::{BTreeMap, HashMap};
use thiserror::Error;

/// A world-space, flattened view of a scene for one UV set: the representation painting and
/// baking operate on. Triangles keep a reference to their source object and material slot.
#[derive(Debug, Clone, Default)]
pub struct SurfaceMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub triangles: Vec<[u32; 3]>,
    pub triangle_object: Vec<u32>,
    pub triangle_material: Vec<u32>,
    /// The source polygon of each triangle (unique across objects), or `u32::MAX` when the
    /// format did not keep polygons.
    pub triangle_face: Vec<u32>,
    /// MikkTSpace tangent per triangle corner (`w`: bitangent sign); see [`crate::tangents`].
    pub tangents: Vec<[glam::Vec4; 3]>,
    /// Name of each source object ([`SurfaceMesh::triangle_object`] indexes it).
    pub object_names: Vec<String>,
    /// The UDIM tile of each triangle (by its UV centroid; 1001 for the 0-1 square).
    pub triangle_tile: Vec<u32>,
    /// Materials whose UVs use tiles other than 1001, with the atlas their tiles share. Their
    /// triangles' entries in `uvs` are atlas coordinates (see [`crate::udim`]).
    pub udims: Vec<(u32, UdimLayout)>,
    /// Triangles outside the valid UDIM range or crossing a tile border (painted clipped to
    /// their tile).
    pub udim_strays: usize,
    /// The UVs as authored, per vertex, when some material uses UDIM tiles (`uvs` then holds
    /// atlas coordinates for those materials); empty otherwise.
    pub authored_uvs: Vec<Vec2>,
    /// Changes whenever `uvs` are remapped (unique across meshes), so GPU copies of the UVs
    /// know to refresh.
    pub uv_revision: u64,
    /// The materials whose texture goes on over its edges ([`Scene::wraps`]).
    pub wraps: std::collections::BTreeSet<u32>,
}

/// Source of [`SurfaceMesh::uv_revision`] values.
static UV_REVISIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_uv_revision() -> u64 {
    UV_REVISIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SurfaceError {
    #[error("object `{object}` has no UV set {uv_set}; it cannot be painted until it is unwrapped")]
    MissingUvSet { object: String, uv_set: usize },
}

impl SurfaceMesh {
    /// Flattens `scene` into world space using UV set `uv_set`.
    pub fn from_scene(scene: &Scene, uv_set: usize) -> Result<Self, SurfaceError> {
        let mut out = SurfaceMesh {
            wraps: scene.wraps.clone(),
            ..Default::default()
        };
        let mut face_base = 0u32;
        for (object_index, object) in scene.objects.iter().enumerate() {
            let uvs = object
                .uv_sets
                .get(uv_set)
                .ok_or_else(|| SurfaceError::MissingUvSet {
                    object: object.path.clone(),
                    uv_set,
                })?;
            out.object_names.push(object.name.clone());
            let base = out.positions.len() as u32;
            let m = object.world_from_object;
            // Normals transform by the inverse transpose to stay perpendicular under
            // non-uniform scale.
            let normal_matrix = m.inverse().transpose();
            // A negative determinant mirrors the object; flip winding to keep faces outward.
            let mirrored = m.determinant() < 0.0;
            out.positions
                .extend(object.positions.iter().map(|&p| m.transform_point3(p)));
            out.normals.extend(
                object
                    .normals
                    .iter()
                    .map(|&n| normal_matrix.transform_vector3(n).normalize_or_zero()),
            );
            out.uvs.extend_from_slice(uvs);
            let faces_known = object.triangle_face.len() == object.triangles.len();
            for (k, (tri, &material)) in object
                .triangles
                .iter()
                .zip(&object.triangle_material)
                .enumerate()
            {
                let [a, b, c] = tri.map(|i| i + base);
                out.triangles
                    .push(if mirrored { [a, c, b] } else { [a, b, c] });
                out.triangle_object.push(object_index as u32);
                out.triangle_material.push(material);
                out.triangle_face.push(if faces_known {
                    face_base + object.triangle_face[k]
                } else {
                    u32::MAX
                });
            }
            if faces_known {
                face_base += object.triangle_face.iter().max().map_or(0, |m| m + 1);
            }
        }
        // Tangents come from the authored UVs (the atlas only moves and scales whole tiles).
        out.tangents = crate::tangents::tangents(&out);
        out.apply_udims();
        out.uv_revision = next_uv_revision();
        Ok(out)
    }

    /// Lays material `material`'s UDIM tiles out again with tile -> halvings `scales` (see
    /// [`UdimLayout::with_scales`]) and remaps its UVs. Returns whether anything changed.
    pub fn set_tile_scales(&mut self, material: u32, scales: &BTreeMap<u32, u8>) -> bool {
        let Some(slot) = self.udims.iter().position(|(m, _)| *m == material) else {
            return false;
        };
        let layout = UdimLayout::with_scales(self.udims[slot].1.tiles.clone(), scales);
        if layout == self.udims[slot].1 {
            return false;
        }
        for t in 0..self.triangles.len() {
            if self.triangle_material[t] != material {
                continue;
            }
            let tile = self.triangle_tile[t];
            for &v in &self.triangles[t] {
                self.uvs[v as usize] = layout.to_atlas(tile, self.authored_uvs[v as usize]);
            }
        }
        self.udims[slot].1 = layout;
        self.uv_revision = next_uv_revision();
        true
    }

    /// Finds each triangle's UDIM tile and, for materials spanning tiles other than 1001,
    /// remaps their UVs into the atlas of those tiles (splitting vertices shared across tiles).
    fn apply_udims(&mut self) {
        const EPS: f32 = 1e-4;
        let n = self.triangles.len();
        self.triangle_tile = Vec::with_capacity(n);
        self.udim_strays = 0;
        let mut per_material: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for t in 0..n {
            let uvs = self.triangle_uvs(t as u32);
            let (tile, valid) = udim::tile_of((uvs[0] + uvs[1] + uvs[2]) / 3.0);
            let o = udim::tile_origin(tile);
            let inside = uvs.iter().all(|&uv| {
                let l = uv - o;
                (-EPS..=1.0 + EPS).contains(&l.x) && (-EPS..=1.0 + EPS).contains(&l.y)
            });
            if !valid || !inside {
                self.udim_strays += 1;
            }
            self.triangle_tile.push(tile);
            per_material
                .entry(self.triangle_material[t])
                .or_default()
                .push(tile);
        }
        self.udims = per_material
            .into_iter()
            .map(|(m, tiles)| (m, UdimLayout::new(tiles)))
            .filter(|(_, l)| l.tiles != [udim::FIRST_TILE])
            .collect();
        if self.udims.is_empty() {
            return;
        }
        let (positions, normals, uvs) = (
            std::mem::take(&mut self.positions),
            std::mem::take(&mut self.normals),
            std::mem::take(&mut self.uvs),
        );
        let layouts = self.udims.clone();
        let mut index: HashMap<(u32, u32, u32), u32> = HashMap::new();
        self.authored_uvs.clear();
        for t in 0..n {
            let material = self.triangle_material[t];
            let tile = self.triangle_tile[t];
            let layout = layouts.iter().find(|(m, _)| *m == material).map(|(_, l)| l);
            let key_tile = if layout.is_some() { tile } else { 0 };
            for k in 0..3 {
                let v = self.triangles[t][k];
                let next = self.positions.len() as u32;
                let i = *index.entry((v, material, key_tile)).or_insert_with(|| {
                    self.positions.push(positions[v as usize]);
                    self.normals.push(normals[v as usize]);
                    let uv = uvs[v as usize];
                    self.authored_uvs.push(uv);
                    self.uvs.push(match layout {
                        Some(l) => l.to_atlas(tile, uv),
                        None => uv,
                    });
                    next
                });
                self.triangles[t][k] = i;
            }
        }
    }

    /// The UDIM atlas layout of material slot `material`, if it spans tiles other than 1001.
    pub fn udim_layout(&self, material: u32) -> Option<&UdimLayout> {
        self.udims
            .iter()
            .find(|(m, _)| *m == material)
            .map(|(_, l)| l)
    }

    /// The texture size of material `material`'s Texture Set at `resolution` per tile.
    pub fn texture_size(&self, material: u32, resolution: [u32; 2]) -> [u32; 2] {
        self.udim_layout(material)
            .map_or(resolution, |l| l.texture_size(resolution))
    }

    /// Texel bounds `[x0, x1) * [y0, y1)` triangle `triangle` may paint in a texture of
    /// `width * height`: its UDIM tile's cell, or the whole texture.
    pub fn triangle_texel_bounds(&self, triangle: u32, width: u32, height: u32) -> [u32; 4] {
        let t = triangle as usize;
        let layout = self
            .triangle_material
            .get(t)
            .and_then(|&m| self.udim_layout(m));
        match (layout, self.triangle_tile.get(t)) {
            (Some(l), Some(&tile)) => {
                let full = [width / l.columns, height / l.rows];
                let (x, y, w, h) = l.tile_rect(l.index(tile).unwrap_or(0), full);
                [x, y, x + w, y + h]
            }
            _ => [0, 0, width, height],
        }
    }

    pub fn triangle_positions(&self, triangle: u32) -> [Vec3; 3] {
        self.triangles[triangle as usize].map(|i| self.positions[i as usize])
    }

    pub fn triangle_uvs(&self, triangle: u32) -> [Vec2; 3] {
        self.triangles[triangle as usize].map(|i| self.uvs[i as usize])
    }

    pub fn triangle_normals(&self, triangle: u32) -> [Vec3; 3] {
        self.triangles[triangle as usize].map(|i| self.normals[i as usize])
    }

    /// Unit geometric normal (counter-clockwise winding is front-facing). Zero for degenerate
    /// triangles.
    pub fn face_normal(&self, triangle: u32) -> Vec3 {
        let [a, b, c] = self.triangle_positions(triangle);
        (b - a).cross(c - a).normalize_or_zero()
    }

    /// Interpolates a per-vertex attribute with barycentric weights `w`.
    pub fn interpolate_position(&self, triangle: u32, w: Vec3) -> Vec3 {
        let [a, b, c] = self.triangle_positions(triangle);
        a * w.x + b * w.y + c * w.z
    }

    pub fn interpolate_uv(&self, triangle: u32, w: Vec3) -> Vec2 {
        let [a, b, c] = self.triangle_uvs(triangle);
        a * w.x + b * w.y + c * w.z
    }

    /// The interpolated MikkTSpace tangent (`w`: bitangent sign) at barycentric `w`.
    pub fn interpolate_tangent(&self, triangle: u32, w: Vec3) -> glam::Vec4 {
        let [a, b, c] = self.tangents[triangle as usize];
        let t = a.truncate() * w.x + b.truncate() * w.y + c.truncate() * w.z;
        t.extend(if a.w < 0.0 { -1.0 } else { 1.0 })
    }

    pub fn interpolate_normal(&self, triangle: u32, w: Vec3) -> Vec3 {
        let [a, b, c] = self.triangle_normals(triangle);
        (a * w.x + b * w.y + c * w.z).normalize_or_zero()
    }

    /// How many edges the shading breaks at (by 10 degrees or more) although both sides are beside
    /// each other in the UVs. A normal map has one texel for both there, and shows a thin line.
    pub fn unsplit_hard_edges(&self) -> usize {
        let corner = |i: u32| {
            let (p, uv) = (self.positions[i as usize], self.uvs[i as usize]);
            [p.x, p.y, p.z, uv.x, uv.y].map(|v| (v + 0.0).to_bits())
        };
        let breaks = 10f32.to_radians().cos();
        // The first side of each edge: its normals at the lower and the higher end.
        let mut sides = std::collections::HashMap::new();
        let mut hard = 0;
        for t in &self.triangles {
            for k in 0..3 {
                let (i, j) = (t[k], t[(k + 1) % 3]);
                let (a, b) = (corner(i), corner(j));
                let (i, j, edge) = if a <= b {
                    (i, j, (a, b))
                } else {
                    (j, i, (b, a))
                };
                let normals = [i, j].map(|i| self.normals[i as usize].normalize_or_zero());
                if let Some(other) = sides.insert(edge, normals) {
                    let apart = |k: usize| other[k].dot(normals[k]) < breaks;
                    hard += usize::from(apart(0) || apart(1));
                }
            }
        }
        hard
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        self.positions.iter().fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(lo, hi), &p| (lo.min(p), hi.max(p)),
        )
    }
}

#[cfg(test)]
mod hard_edge_tests {
    use super::*;

    #[test]
    fn hard_edges_inside_islands_are_counted() {
        // Two triangles beside each other in the UVs, bent along the edge they share.
        let bent = |split: bool, hard: bool| {
            let (up, side) = (Vec3::Y, if hard { Vec3::X } else { Vec3::Y });
            let aside = if split { 0.5 } else { 0.0 };
            SurfaceMesh {
                positions: vec![
                    Vec3::ZERO,
                    Vec3::Z,
                    Vec3::NEG_X,
                    Vec3::ZERO,
                    Vec3::Z,
                    Vec3::NEG_Y,
                ],
                normals: vec![up, up, up, side, side, side],
                uvs: [(0.2, 0.0), (0.2, 0.2), (0.0, 0.0)]
                    .into_iter()
                    .chain([(0.2 + aside, 0.0), (0.2 + aside, 0.2), (0.4 + aside, 0.0)])
                    .map(Vec2::from)
                    .collect(),
                triangles: vec![[0, 1, 2], [4, 3, 5]],
                ..Default::default()
            }
        };
        assert_eq!(bent(false, true).unsplit_hard_edges(), 1);
        assert_eq!(bent(true, true).unsplit_hard_edges(), 0, "split in the UVs");
        assert_eq!(bent(false, false).unsplit_hard_edges(), 0, "smooth");
    }
}
