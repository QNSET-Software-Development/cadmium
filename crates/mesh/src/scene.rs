use glam::{Mat4, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// An imported scene: objects in their source hierarchy plus the material slots that become
/// Texture Sets.
#[derive(Debug, Clone, Default)]
pub struct Scene {
    pub objects: Vec<MeshObject>,
    /// One slot per distinct source material. Each slot becomes one Texture Set.
    pub materials: Vec<MaterialSlot>,
    pub source: Option<SourceInfo>,
    /// The file's cameras.
    pub cameras: Vec<SceneCamera>,
    /// How many metres a length of one is, where the file says.
    pub unit: Option<f64>,
    /// Seams marked by hand, for unwrapping: by object, sides of its triangles (3 * triangle +
    /// side, which goes from that corner to the next).
    pub seams: std::collections::BTreeMap<usize, std::collections::BTreeSet<u32>>,
    /// The materials whose texture goes on over its edges: their UVs reached outside the 0-1 square
    /// and were cut there and folded into it ([`Scene::fold_uvs`]).
    pub wraps: std::collections::BTreeSet<u32>,
}

/// A camera of a scene's file. It looks along its -Z axis, with +Y up.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneCamera {
    pub name: String,
    pub world_from_camera: Mat4,
    /// The vertical field of view, in radians.
    pub fov_y: f32,
    /// Without perspective: how high what it shows is, in world units.
    pub ortho_height: Option<f32>,
}

/// Where a scene came from, recorded so the project manifest can reproduce the import.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceInfo {
    pub path: PathBuf,
    pub format: SourceFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SourceFormat {
    Gltf,
    Obj,
    Fbx,
    Usd,
    Alembic,
    /// Procedurally generated test geometry (see [`crate::fixtures`]).
    Fixture,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaterialSlot {
    /// Source material name; used to match Texture Sets across reimports.
    pub name: String,
}

/// A triangle mesh in object space with its world transform.
#[derive(Debug, Clone)]
pub struct MeshObject {
    pub name: String,
    /// Stable identity path, e.g. `"Root/Body#0"`.
    pub path: String,
    pub world_from_object: Mat4,
    pub positions: Vec<Vec3>,
    /// Per-vertex shading normals in object space. Always populated after import (generated
    /// when the source has none).
    pub normals: Vec<Vec3>,
    /// UV sets, each with one coordinate per vertex. May be empty when the source has no UVs.
    pub uv_sets: Vec<Vec<Vec2>>,
    pub triangles: Vec<[u32; 3]>,
    /// Material slot index for each triangle.
    pub triangle_material: Vec<u32>,
    /// The source polygon (object-local index) each triangle was cut from, when the format
    /// keeps polygons (OBJ). Empty when unknown (glTF stores triangles only).
    pub triangle_face: Vec<u32>,
    /// Linear RGBA vertex colours, one per vertex, or empty when the source has none (used as
    /// an ID source when baking from a high-poly mesh).
    pub colors: Vec<glam::Vec4>,
}

impl MeshObject {
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Generates smooth, area-weighted vertex normals, for a mesh whose file has none.
    /// Vertices that share a position (for example across a UV seam) are welded for the
    /// purpose, so seams do not introduce shading discontinuities; but only faces within
    /// [`CREASE_ANGLE_COS`] of one of a vertex's own faces are averaged into its normal, so a
    /// hard edge whose two sides have vertices of their own stays hard. (Averaged
    /// regardless, a cube shaded like a ball, and everything that reads the normals, bakes
    /// above all, went with it.) The vertices themselves are not touched: a hard edge whose
    /// sides share their vertices is still smoothed, as one normal per vertex must.
    pub fn generate_smooth_normals(&mut self) {
        use std::collections::HashMap;
        let key = |p: Vec3| {
            // Quantize to ~1e-5 relative units; adequate for welding exact seam duplicates.
            let q = |v: f32| (v * 1.0e5).round() as i64;
            (q(p.x), q(p.y), q(p.z))
        };
        // Per position: the corners of faces that meet there, each with the vertex it is a
        // corner of and the face's normal weighted by its area (the cross product's
        // magnitude is twice the area).
        let mut around: HashMap<(i64, i64, i64), Vec<(u32, Vec3)>> = HashMap::new();
        for tri in &self.triangles {
            if tri.iter().any(|&i| i as usize >= self.positions.len()) {
                continue;
            }
            let [a, b, c] = tri.map(|i| self.positions[i as usize]);
            let n = (b - a).cross(c - a);
            if !n.is_finite() || n.length_squared() == 0.0 {
                continue;
            }
            for (&i, p) in tri.iter().zip([a, b, c]) {
                around.entry(key(p)).or_default().push((i, n));
            }
        }
        self.normals = self
            .positions
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let Some(faces) = around.get(&key(p)) else {
                    return Vec3::Y;
                };
                let i = i as u32;
                let all = || faces.iter().map(|&(_, n)| n).sum::<Vec3>();
                // (Where very many faces meet in a point, comparing each with each would
                // take too long: there they are all averaged.)
                let sum = if faces.len() > MAX_CREASE_FACES {
                    all()
                } else {
                    faces
                        .iter()
                        .filter(|(_, n)| {
                            let n = n.normalize();
                            faces.iter().any(|&(vertex, own)| {
                                vertex == i && own.normalize().dot(n) >= CREASE_ANGLE_COS
                            })
                        })
                        .map(|&(_, n)| n)
                        .sum::<Vec3>()
                };
                sum.normalize_or(all().normalize_or(Vec3::Y))
            })
            .collect();
    }
}

/// The most faces meeting in one point that [`MeshObject::generate_smooth_normals`] compares
/// with each other.
const MAX_CREASE_FACES: usize = 256;

/// The cosine of the angle (60 degrees) beyond which generated normals do not smooth an edge
/// between faces that have vertices of their own (see [`MeshObject::generate_smooth_normals`]).
pub const CREASE_ANGLE_COS: f32 = 0.5;

impl MeshObject {
    /// Folds UV set `uv_set` into the 0-1 square: every triangle is moved by whole units so
    /// that its centre lies there, as a texture that repeats would show it. UV shells parked
    /// in neighbouring squares (mirrored or stacked parts moved aside for baking) land on
    /// the shells they copy; a tiling layout lands on its one tile. A vertex shared by
    /// triangles that move differently is split. Returns how many triangles moved.
    ///
    /// A triangle larger than the square, or lying across its edge, still reaches outside it
    /// afterwards: that part is not painted (the mesh report says how many do). Unless they are cut
    /// there first ([`MeshObject::cut_at_squares`]).
    pub fn fold_uvs(&mut self, uv_set: usize) -> usize {
        let count = self.positions.len();
        let Some(uvs) = self.uv_sets.get(uv_set).filter(|u| u.len() == count) else {
            return 0;
        };
        let in_range = |i: &u32| (*i as usize) < count;
        let offsets: Vec<[i32; 2]> = self
            .triangles
            .iter()
            .map(|t| {
                if !t.iter().all(in_range) {
                    return [0, 0];
                }
                let c = t.iter().map(|&i| uvs[i as usize]).sum::<Vec2>() / 3.0;
                if c.is_finite() {
                    [c.x.floor() as i32, c.y.floor() as i32]
                } else {
                    [0, 0]
                }
            })
            .collect();
        let moved = offsets.iter().filter(|o| **o != [0, 0]).count();
        if moved == 0 {
            return 0;
        }
        // Vertices again, in the order the triangles use them: one for each (vertex, move).
        let mut index: std::collections::HashMap<(u32, [i32; 2]), u32> = Default::default();
        let mut from: Vec<(u32, [i32; 2])> = Vec::new();
        for (t, offset) in self.triangles.iter_mut().zip(&offsets) {
            if !t.iter().all(in_range) {
                continue;
            }
            for i in t.iter_mut() {
                let key = (*i, *offset);
                *i = *index.entry(key).or_insert_with(|| {
                    from.push(key);
                    (from.len() - 1) as u32
                });
            }
        }
        fn gather<T: Copy>(values: &[T], from: &[(u32, [i32; 2])], count: usize) -> Vec<T> {
            if values.len() != count {
                return values.to_vec();
            }
            from.iter().map(|&(i, _)| values[i as usize]).collect()
        }
        self.positions = gather(&self.positions, &from, count);
        self.normals = gather(&self.normals, &from, count);
        self.colors = gather(&self.colors, &from, count);
        for (k, set) in self.uv_sets.iter_mut().enumerate() {
            *set = gather(set, &from, count);
            if k == uv_set {
                for (uv, &(_, o)) in set.iter_mut().zip(&from) {
                    *uv -= Vec2::new(o[0] as f32, o[1] as f32);
                }
            }
        }
        moved
    }
}

/// A corner of a piece of a triangle: how much of each of its corners it is, and its UVs.
#[derive(Clone, Copy)]
struct Corner {
    weights: Vec3,
    uv: Vec2,
}

/// The part of `polygon` on one side of where its UVs' `axis` is `at`.
fn part_of(polygon: &[Corner], axis: usize, at: f32, above: bool) -> Vec<Corner> {
    let away = |c: &Corner| {
        if above {
            c.uv[axis] - at
        } else {
            at - c.uv[axis]
        }
    };
    let mut out = Vec::with_capacity(polygon.len() + 1);
    for (k, a) in polygon.iter().enumerate() {
        let b = &polygon[(k + 1) % polygon.len()];
        let (da, db) = (away(a), away(b));
        if da >= 0.0 {
            out.push(*a);
        }
        if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
            let t = da / (da - db);
            let mut uv = a.uv.lerp(b.uv, t);
            uv[axis] = at;
            out.push(Corner {
                weights: a.weights.lerp(b.weights, t),
                uv,
            });
        }
    }
    out
}

/// The most squares one triangle is cut into.
const MOST_SQUARES: f32 = 4096.0;

impl MeshObject {
    /// Cuts the triangles that reach over an edge of a square of UV set `uv_set` there, so that each
    /// lies in one: folded, a texture that repeats can be painted on all of them. The cuts of
    /// triangles beside each other meet. (Ones over thousands of squares stay as they are.) Returns
    /// how many were cut, and puts their materials into `of`.
    pub fn cut_at_squares(
        &mut self,
        uv_set: usize,
        of: &mut std::collections::BTreeSet<u32>,
    ) -> usize {
        // (Closer to an edge than this is on it.)
        const ON: f32 = 1e-5;
        let count = self.positions.len();
        let Some(uvs) = self.uv_sets.get(uv_set).filter(|u| u.len() == count) else {
            return 0;
        };
        let uvs = uvs.clone();
        let faces_known = self.triangle_face.len() == self.triangles.len();
        let mut next_face = self.triangle_face.iter().max().map_or(0, |m| m + 1);
        let mut room = (4 * self.triangles.len()).max(200_000);
        // Points on the edges of triangles, by the edge and how far along it: both sides have them.
        let mut on_edges: std::collections::HashMap<(u32, u32, i32), u32> = Default::default();
        let (mut triangles, mut materials, mut faces) = (Vec::new(), Vec::new(), Vec::new());
        let mut cut = 0;
        for (t, tri) in self.triangles.clone().into_iter().enumerate() {
            let material = self.triangle_material[t];
            let face = self.triangle_face.get(t).copied().unwrap_or_default();
            let mut whole = |this: [u32; 3]| {
                triangles.push(this);
                materials.push(material);
                faces.push(face);
            };
            if tri.iter().any(|&i| i as usize >= count) {
                whole(tri);
                continue;
            }
            let corners = tri.map(|i| uvs[i as usize]);
            let lo = corners[0].min(corners[1]).min(corners[2]) + Vec2::splat(ON);
            let hi = corners[0].max(corners[1]).max(corners[2]) - Vec2::splat(ON);
            let (first, last) = (lo.floor(), hi.floor().max(lo.floor()));
            let squares = last - first + Vec2::ONE;
            let pieces = squares.x * squares.y;
            if !(pieces > 1.0 && pieces <= MOST_SQUARES && 4.0 * pieces <= room as f32) {
                whole(tri);
                continue;
            }
            let made_before = triangles.len();
            let start: Vec<Corner> = (0..3)
                .map(|k| Corner {
                    weights: Vec3::AXES[k],
                    uv: corners[k],
                })
                .collect();
            for x in 0..squares.x as i32 {
                let (left, right) = (first.x + x as f32, first.x + x as f32 + 1.0);
                let column = part_of(&part_of(&start, 0, left, true), 0, right, false);
                for y in 0..squares.y as i32 {
                    let (low, high) = (first.y + y as f32, first.y + y as f32 + 1.0);
                    let piece = part_of(&part_of(&column, 1, low, true), 1, high, false);
                    if piece.len() < 3 {
                        continue;
                    }
                    let made: Vec<u32> = piece
                        .iter()
                        .map(|c| self.point_in(tri, c, uv_set, &mut on_edges))
                        .collect();
                    for k in 1..made.len() - 1 {
                        let this = [made[0], made[k], made[k + 1]];
                        // (How much of the triangle it is: one that lies on a line in the texture
                        // is as much of the model as any.)
                        let [a, b, c] = [0, k, k + 1].map(|k| piece[k].weights);
                        let some = (b - a).cross(c - a).length() > 1e-8;
                        if some && this[0] != this[1] && this[1] != this[2] && this[2] != this[0] {
                            triangles.push(this);
                            materials.push(material);
                            faces.push(next_face);
                            room = room.saturating_sub(1);
                        }
                    }
                    // (Each piece is a polygon of its own: it has one place in the texture.)
                    next_face += 1;
                }
            }
            if triangles.len() == made_before {
                triangles.push(tri);
                materials.push(material);
                faces.push(face);
            } else {
                cut += 1;
                of.insert(material);
            }
        }
        if cut > 0 {
            self.triangles = triangles;
            self.triangle_material = materials;
            if faces_known {
                self.triangle_face = faces;
            }
        }
        cut
    }

    /// The vertex at corner `c` of a piece of triangle `tri`: one of its own, one that is on its edge
    /// already, or a new one.
    fn point_in(
        &mut self,
        tri: [u32; 3],
        c: &Corner,
        uv_set: usize,
        on_edges: &mut std::collections::HashMap<(u32, u32, i32), u32>,
    ) -> u32 {
        if let Some(k) = (0..3).find(|&k| c.weights[k] > 1.0 - 1e-6) {
            return tri[k];
        }
        let edge = (0..3).find(|&k| c.weights[k] < 1e-6).map(|k| {
            let (a, b) = ((k + 1) % 3, (k + 2) % 3);
            let (a, b) = if tri[a] < tri[b] { (a, b) } else { (b, a) };
            (tri[a], tri[b], (c.weights[b] * 1e5).round() as i32)
        });
        if let Some(&there) = edge.as_ref().and_then(|e| on_edges.get(e)) {
            return there;
        }
        fn mixed<T: Copy + std::ops::Mul<f32, Output = T> + std::ops::Add<Output = T>>(
            values: &mut Vec<T>,
            tri: [u32; 3],
            w: Vec3,
        ) {
            let [a, b, c] = tri.map(|i| values.get(i as usize).copied());
            if let (Some(a), Some(b), Some(c)) = (a, b, c) {
                values.push(a * w.x + b * w.y + c * w.z);
            }
        }
        let new = self.positions.len() as u32;
        mixed(&mut self.positions, tri, c.weights);
        mixed(&mut self.normals, tri, c.weights);
        if let Some(n) = self.normals.get_mut(new as usize) {
            *n = n.normalize_or_zero();
        }
        mixed(&mut self.colors, tri, c.weights);
        for (k, set) in self.uv_sets.iter_mut().enumerate() {
            mixed(set, tri, c.weights);
            if k == uv_set
                && let Some(uv) = set.get_mut(new as usize)
            {
                *uv = c.uv;
            }
        }
        if let Some(edge) = edge {
            on_edges.insert(edge, new);
        }
        new
    }
}

impl Scene {
    pub fn triangle_count(&self) -> usize {
        self.objects.iter().map(MeshObject::triangle_count).sum()
    }

    /// Folds UV set `uv_set` of every object into the 0-1 square (see
    /// [`MeshObject::fold_uvs`]). Returns how many triangles moved.
    ///
    /// `cut`: triangles that reach over an edge of a square are cut there first, so that all of the
    /// model can be painted. (Projects made before that was done have triangles by other numbers.)
    pub fn fold_uvs(&mut self, uv_set: usize, cut: bool) -> usize {
        let mut changed = 0;
        for o in &mut self.objects {
            if cut {
                changed += o.cut_at_squares(uv_set, &mut self.wraps);
            }
            changed += o.fold_uvs(uv_set);
        }
        changed
    }

    /// Gives the object `path` the UVs `corners` (three for every triangle) in set `uv_set`.
    /// Vertices whose triangles want different UVs are split; triangles keep their numbers.
    /// `false`: there is no such object, or it has another number of triangles.
    pub fn set_corner_uvs(&mut self, path: &str, uv_set: usize, corners: &[[Vec2; 3]]) -> bool {
        let Some(object) = self
            .objects
            .iter_mut()
            .find(|o| o.path == path && o.triangles.len() == corners.len())
        else {
            return false;
        };
        let count = object.positions.len();
        let mut index: std::collections::HashMap<(u32, [u32; 2]), u32> = Default::default();
        let mut from: Vec<(u32, Vec2)> = Vec::new();
        for (t, uvs) in object.triangles.iter_mut().zip(corners) {
            if t.iter().any(|&i| i as usize >= count) {
                return false;
            }
            for (i, uv) in t.iter_mut().zip(uvs) {
                let key = (*i, (*uv + Vec2::ZERO).to_array().map(f32::to_bits));
                *i = *index.entry(key).or_insert_with(|| {
                    from.push((*i, *uv));
                    (from.len() - 1) as u32
                });
            }
        }
        fn gather<T: Copy>(values: &[T], from: &[(u32, Vec2)], count: usize) -> Vec<T> {
            if values.len() != count {
                return values.to_vec();
            }
            from.iter().map(|&(i, _)| values[i as usize]).collect()
        }
        object.positions = gather(&object.positions, &from, count);
        object.normals = gather(&object.normals, &from, count);
        object.colors = gather(&object.colors, &from, count);
        for set in &mut object.uv_sets {
            *set = gather(set, &from, count);
        }
        while object.uv_sets.len() <= uv_set {
            object.uv_sets.push(vec![Vec2::ZERO; from.len()]);
        }
        object.uv_sets[uv_set] = from.iter().map(|f| f.1).collect();
        true
    }

    /// The materials with an object that has no (usable) UV set `uv_set`.
    pub fn materials_without_uvs(&self, uv_set: usize) -> Vec<u32> {
        let mut out: Vec<u32> = self
            .objects
            .iter()
            .filter(|o| {
                o.uv_sets.get(uv_set).is_none_or(|u| {
                    u.len() != o.positions.len() || u.iter().any(|uv| !uv.is_finite())
                })
            })
            .flat_map(|o| o.triangle_material.iter().copied())
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// How the triangles of UV set `uv_set` lie in the unit squares of UV space.
    pub fn uv_tiles(&self, uv_set: usize) -> crate::udim::TileStats {
        let mut stats = crate::udim::TileStats::default();
        let mut tiles = std::collections::BTreeSet::new();
        for object in &self.objects {
            let Some(uvs) = object
                .uv_sets
                .get(uv_set)
                .filter(|u| u.len() == object.positions.len())
            else {
                continue;
            };
            for t in &object.triangles {
                if t.iter().any(|&i| i as usize >= uvs.len()) {
                    continue;
                }
                let corners = t.map(|i| uvs[i as usize]);
                if corners.iter().any(|c| !c.is_finite()) {
                    continue;
                }
                let (tile, valid, inside) = crate::udim::triangle_tile(corners);
                stats.triangles += 1;
                stats.outside_range += usize::from(!valid);
                stats.crossing += usize::from(valid && !inside);
                stats.outside_square +=
                    usize::from(!(valid && inside && tile == crate::udim::FIRST_TILE));
                tiles.insert(tile);
            }
        }
        stats.tiles = tiles.len();
        stats
    }

    /// Index of the material slot named `name`, creating it if necessary.
    pub(crate) fn material_slot(&mut self, name: &str) -> u32 {
        if let Some(i) = self.materials.iter().position(|m| m.name == name) {
            return i as u32;
        }
        self.materials.push(MaterialSlot {
            name: name.to_owned(),
        });
        (self.materials.len() - 1) as u32
    }

    /// Drops the material slots no triangle uses and returns their names. A file may list
    /// materials a mesh never assigns to a face (FBX meshes often do), and each slot becomes a
    /// Texture Set: an unused one would be a Texture Set with nothing to paint on.
    pub fn drop_unused_materials(&mut self) -> Vec<String> {
        let mut used = vec![false; self.materials.len()];
        for object in &self.objects {
            for &m in &object.triangle_material {
                if let Some(u) = used.get_mut(m as usize) {
                    *u = true;
                }
            }
        }
        if used.iter().all(|&u| u) {
            return Vec::new();
        }
        let mut remap = vec![u32::MAX; used.len()];
        let (mut kept, mut dropped) = (Vec::new(), Vec::new());
        for (i, slot) in std::mem::take(&mut self.materials).into_iter().enumerate() {
            if used[i] {
                remap[i] = kept.len() as u32;
                kept.push(slot);
            } else {
                dropped.push(slot.name);
            }
        }
        self.materials = kept;
        for object in &mut self.objects {
            for m in &mut object.triangle_material {
                if let Some(&to) = remap.get(*m as usize) {
                    *m = to;
                }
            }
        }
        dropped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two squares that share an edge: one in the 0-1 square, its neighbour in the next one
    /// (a tiling layout, or a shell parked beside the one it copies).
    fn two_squares() -> Scene {
        let mut scene = Scene::default();
        let slot = scene.material_slot("Wall");
        let p = |x: f32, y: f32| Vec3::new(x, y, 0.0);
        scene.objects.push(MeshObject {
            name: "wall".into(),
            path: "wall".into(),
            world_from_object: Mat4::IDENTITY,
            positions: vec![
                p(0.0, 0.0),
                p(1.0, 0.0),
                p(2.0, 0.0),
                p(0.0, 1.0),
                p(1.0, 1.0),
                p(2.0, 1.0),
            ],
            normals: vec![Vec3::Z; 6],
            // (0.1 ... 0.9) and (1.1 ... 1.9): the second square is the first, one unit along.
            uv_sets: vec![vec![
                Vec2::new(0.1, 0.9),
                Vec2::new(0.9, 0.9),
                Vec2::new(1.9, 0.9),
                Vec2::new(0.1, 0.1),
                Vec2::new(0.9, 0.1),
                Vec2::new(1.9, 0.1),
            ]],
            triangles: vec![[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]],
            triangle_material: vec![slot; 4],
            triangle_face: vec![0, 0, 1, 1],
            colors: Vec::new(),
        });
        scene
    }

    /// A unit cube without normals. `split`: every face has vertices of its own (as files
    /// with UVs or hard edges are written); otherwise the eight corners are shared.
    fn bare_cube(split: bool) -> MeshObject {
        let corner = |i: usize| {
            Vec3::new(
                (i & 1) as f32 - 0.5,
                ((i >> 1) & 1) as f32 - 0.5,
                ((i >> 2) & 1) as f32 - 0.5,
            )
        };
        // Each face's corners, counter-clockwise seen from outside.
        let faces: [[usize; 4]; 6] = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let mut o = MeshObject {
            name: "cube".into(),
            path: "cube".into(),
            world_from_object: Mat4::IDENTITY,
            positions: Vec::new(),
            normals: Vec::new(),
            uv_sets: Vec::new(),
            triangles: Vec::new(),
            triangle_material: vec![0; 12],
            triangle_face: (0..12).map(|t| t / 2).collect(),
            colors: Vec::new(),
        };
        if !split {
            o.positions = (0..8).map(corner).collect();
        }
        for f in faces {
            let ids: Vec<u32> = if split {
                let base = o.positions.len() as u32;
                o.positions.extend(f.map(corner));
                (base..base + 4).collect()
            } else {
                f.iter().map(|&i| i as u32).collect()
            };
            o.triangles.push([ids[0], ids[1], ids[2]]);
            o.triangles.push([ids[0], ids[2], ids[3]]);
        }
        o
    }

    #[test]
    fn generated_normals_stop_at_hard_edges() {
        // Faces with vertices of their own keep their own normals: a cube stays a cube.
        let mut cube = bare_cube(true);
        cube.generate_smooth_normals();
        for tri in &cube.triangles {
            let [a, b, c] = tri.map(|i| cube.positions[i as usize]);
            let face = (b - a).cross(c - a).normalize();
            for &i in tri {
                let n = cube.normals[i as usize];
                assert!((n - face).length() < 1e-5, "{n} on a face towards {face}");
            }
        }
        // Faces that share their vertices cannot: one normal per vertex, out of the corner
        // between its three faces (weighted by their triangles' areas, as before; nothing is
        // split).
        let mut shared = bare_cube(false);
        shared.generate_smooth_normals();
        assert_eq!(shared.positions.len(), 8);
        for (p, n) in shared.positions.iter().zip(&shared.normals) {
            assert!(n.dot(p.normalize()) > 0.9, "{n} at {p}");
            assert!((*n * p.signum()).min_element() > 0.3, "{n} at {p}");
        }
        // A smooth surface cut by a UV seam is smooth across the seam: the sphere's seam
        // vertices (two at each position) get the same normal, pointing outwards.
        let mut sphere = crate::fixtures::uv_sphere(16, 8, 1.0).objects.remove(0);
        sphere.normals.clear();
        sphere.generate_smooth_normals();
        for (p, n) in sphere.positions.iter().zip(&sphere.normals) {
            assert!(n.dot(p.normalize()) > 0.95, "{n} at {p}");
        }
        let seam: Vec<usize> = (0..sphere.positions.len())
            .filter(|&i| {
                (0..i).any(|j| (sphere.positions[i] - sphere.positions[j]).length() < 1e-6)
            })
            .collect();
        assert!(!seam.is_empty(), "the sphere has a seam");
        for i in seam {
            let j = (0..i)
                .find(|&j| (sphere.positions[i] - sphere.positions[j]).length() < 1e-6)
                .expect("its twin");
            assert!((sphere.normals[i] - sphere.normals[j]).length() < 1e-4);
        }
        // A triangle without area and an unused vertex are no reason for a normal that is
        // not a number.
        let mut odd = bare_cube(true);
        odd.positions.push(Vec3::splat(9.0));
        odd.triangles.push([0, 0, 1]);
        odd.triangle_material.push(0);
        odd.triangle_face.push(6);
        odd.generate_smooth_normals();
        assert!(
            odd.normals
                .iter()
                .all(|n| n.is_finite() && n.length() > 0.99)
        );
    }

    #[test]
    fn corners_get_uvs_of_their_own() {
        let mut scene = two_squares();
        let before = scene.clone();
        let n = scene.objects[0].triangles.len();
        // Every triangle by itself.
        let corners: Vec<[Vec2; 3]> = (0..n)
            .map(|t| [0.0, 1.0, 2.0].map(|k| Vec2::new(t as f32, k)))
            .collect();
        assert!(!scene.set_corner_uvs("nobody", 0, &corners));
        assert!(!scene.set_corner_uvs("wall", 0, &corners[1..]));
        assert!(scene.set_corner_uvs("wall", 0, &corners));
        let o = &scene.objects[0];
        assert_eq!(o.positions.len(), 3 * n);
        assert_eq!(o.normals.len(), 3 * n);
        for (t, (a, b)) in o
            .triangles
            .iter()
            .zip(&before.objects[0].triangles)
            .enumerate()
        {
            for k in 0..3 {
                let was = before.objects[0].positions[b[k] as usize];
                assert_eq!(o.positions[a[k] as usize], was);
                assert_eq!(o.uv_sets[0][a[k] as usize], corners[t][k]);
            }
        }
        // The UVs it had put its vertices together again.
        let old: Vec<[Vec2; 3]> = before.objects[0]
            .triangles
            .iter()
            .map(|t| t.map(|i| before.objects[0].uv_sets[0][i as usize]))
            .collect();
        let mut again = before.clone();
        assert!(again.set_corner_uvs("wall", 0, &old));
        assert_eq!(again.objects[0].positions.len(), 6);
        // A mesh without any gets a set.
        assert!(scene.materials_without_uvs(0).is_empty());
        scene.objects[0].uv_sets.clear();
        assert_eq!(scene.materials_without_uvs(0), [0]);
        assert!(scene.set_corner_uvs("wall", 0, &corners));
        assert!(scene.materials_without_uvs(0).is_empty());
    }

    #[test]
    fn uvs_fold_into_the_unit_square_and_shared_vertices_split() {
        let mut scene = two_squares();
        let before = scene.uv_tiles(0);
        assert_eq!((before.triangles, before.tiles), (4, 2));
        assert_eq!(
            before.crossing, 2,
            "the second square starts at 0.9, in the first tile"
        );
        assert!(before.looks_tiled());
        assert!(
            (2..=4).contains(&before.outside_square),
            "never more than there are triangles: {before:?}"
        );
        let world: Vec<[Vec3; 3]> = scene.objects[0]
            .triangles
            .iter()
            .map(|t| t.map(|i| scene.objects[0].positions[i as usize]))
            .collect();

        assert_eq!(
            scene.fold_uvs(0, false),
            2,
            "the two triangles of the second square"
        );
        let o = &scene.objects[0];
        // Vertices 1 and 4 are used by both squares, which moved differently: they are two
        // vertices each now, at the same place.
        assert_eq!(o.positions.len(), 8);
        assert_eq!((o.normals.len(), o.uv_sets[0].len()), (8, 8));
        let after: Vec<[Vec3; 3]> = o
            .triangles
            .iter()
            .map(|t| t.map(|i| o.positions[i as usize]))
            .collect();
        assert_eq!(after, world, "the surface is where it was");
        // Every triangle's centre is in the 0-1 square, and the second square's corner that
        // was at u = 1.9 is at 0.9.
        for t in &o.triangles {
            let c = t.iter().map(|&i| o.uv_sets[0][i as usize]).sum::<Vec2>() / 3.0;
            assert!(
                (0.0..1.0).contains(&c.x) && (0.0..1.0).contains(&c.y),
                "{c}"
            );
        }
        let far = o.triangles[2][1];
        assert!((o.uv_sets[0][far as usize].x - 0.9).abs() < 1e-6);
        assert_eq!(scene.uv_tiles(0).tiles, 1);
        // Folding again changes nothing; neither does folding a mesh that is in the square.
        let folded = scene.objects[0].clone();
        assert_eq!(scene.fold_uvs(0, false), 0);
        assert_eq!(scene.objects[0].positions, folded.positions);
        let mut cube = crate::fixtures::cube(1);
        let stats = cube.uv_tiles(0);
        assert!(!stats.looks_tiled() && stats.tiles == 1);
        assert_eq!(stats.outside_square, 0);
        assert!(!stats.outside_unit_square());
        assert_eq!(cube.fold_uvs(0, true), 0);
        assert!(cube.wraps.is_empty());
        // A real UDIM layout is not mistaken for tiling.
        let udim = crate::fixtures::udim_plane(2);
        let stats = udim.uv_tiles(0);
        assert!(stats.tiles > 1 && !stats.looks_tiled(), "{stats:?}");
        assert!(
            stats.outside_square > 0 && stats.outside_square < stats.triangles,
            "{stats:?}"
        );
    }

    /// Folded, all of a wall whose texture repeats over it can be painted: its triangles are cut at
    /// the texture's edges.
    #[test]
    fn triangles_are_cut_where_the_texture_repeats() {
        let mut scene = two_squares();
        // Two and a half repeats across, from -0.3 to 1.2 up.
        for uv in &mut scene.objects[0].uv_sets[0] {
            *uv = Vec2::new((uv.x - 0.1) / 1.8 * 2.5, (uv.y - 0.1) / 0.8 * 1.5 - 0.3);
        }
        scene.objects[0].colors = scene.objects[0]
            .positions
            .iter()
            .map(|p| p.extend(1.0))
            .collect();
        let area = |s: &Scene| -> f32 {
            let o = &s.objects[0];
            let corners = o
                .triangles
                .iter()
                .map(|t| t.map(|i| o.positions[i as usize]));
            corners.map(|[a, b, c]| 0.5 * (b - a).cross(c - a).z).sum()
        };
        let uv_area = |s: &Scene| -> f32 {
            let o = &s.objects[0];
            let corners = o
                .triangles
                .iter()
                .map(|t| t.map(|i| o.uv_sets[0][i as usize]));
            corners
                .map(|t| crate::uv_raster::signed_area2(t).abs())
                .sum()
        };
        let before = (area(&scene), uv_area(&scene));
        assert!(scene.fold_uvs(0, true) > 0 && scene.wraps.len() == 1);
        // The surface is the same, and so is how much texture is on it.
        assert!((area(&scene) - before.0).abs() < 1e-5);
        assert!((uv_area(&scene) - before.1).abs() < 1e-4);
        let o = &scene.objects[0];
        assert_eq!(o.triangle_material.len(), o.triangles.len());
        assert_eq!(o.triangle_face.len(), o.triangles.len());
        for uv in &o.uv_sets[0] {
            assert!(uv.min_element() >= 0.0 && uv.max_element() <= 1.0, "{uv}");
        }
        // What lies between two corners is between them in everything.
        for (p, c) in o.positions.iter().zip(&o.colors) {
            assert!((*p - c.truncate()).length() < 1e-5);
        }
        // The cuts of the triangles meet: every edge inside the wall has one on either side.
        let mut sides = std::collections::HashMap::new();
        let key = |i: u32| {
            (o.positions[i as usize] * 1e4)
                .round()
                .as_ivec3()
                .to_array()
        };
        for t in &o.triangles {
            for k in 0..3 {
                let (a, b) = (key(t[k]), key(t[(k + 1) % 3]));
                *sides.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        let edge = |a: [i32; 3], b: [i32; 3]| {
            let on = |k: usize, at: i32| a[k] == at && b[k] == at;
            on(0, 0) || on(0, 20_000) || on(1, 0) || on(1, 10_000)
        };
        for ((a, b), n) in sides {
            assert_eq!(n, if edge(a, b) { 1 } else { 2 }, "{a:?} to {b:?}");
        }
    }

    /// A triangle that lies on a line in the texture, across its edge, is still part of the model.
    #[test]
    fn a_triangle_without_area_in_the_texture_stays() {
        let area = |s: &Scene| -> f32 {
            let o = &s.objects[0];
            let corners = o
                .triangles
                .iter()
                .map(|t| t.map(|i| o.positions[i as usize]));
            corners
                .map(|[a, b, c]| 0.5 * (b - a).cross(c - a).length())
                .sum()
        };
        // Along an edge of the texture, inside it, aslant, and as a point.
        for line in [
            [[0.5, 0.5], [1.5, 0.5], [0.7, 0.5]],
            [[0.5, 1.0], [2.5, 1.0], [0.7, 1.0]],
            [[0.2, 0.2], [1.4, 1.4], [2.1, 2.1]],
            [[1.0, 0.5], [1.0, 0.5], [1.0, 0.5]],
        ] {
            let mut scene = two_squares();
            let o = &mut scene.objects[0];
            let tri = o.triangles[0];
            // (Corners of its own.)
            for (k, uv) in line.into_iter().enumerate() {
                let i = tri[k] as usize;
                o.triangles[0][k] = o.positions.len() as u32;
                o.positions.push(o.positions[i]);
                if !o.normals.is_empty() {
                    o.normals.push(o.normals[i]);
                }
                for set in &mut o.uv_sets {
                    set.push(Vec2::from(uv));
                }
            }
            let before = area(&scene);
            scene.fold_uvs(0, true);
            assert!((area(&scene) - before).abs() < 1e-5, "{line:?}");
            for uv in &scene.objects[0].uv_sets[0] {
                assert!((*uv - 0.5).abs().max_element() < 0.50001, "{uv}");
            }
        }
    }

    #[test]
    fn unused_material_slots_are_dropped_and_the_rest_renumbered() {
        let mut scene = crate::fixtures::cube(1);
        let names =
            |s: &Scene| -> Vec<String> { s.materials.iter().map(|m| m.name.clone()).collect() };
        assert_eq!(names(&scene), ["Side", "Cap"]);
        assert!(scene.drop_unused_materials().is_empty(), "all are used");
        let before: Vec<Vec<u32>> = scene
            .objects
            .iter()
            .map(|o| o.triangle_material.clone())
            .collect();
        // A material listed first and one listed last that no face uses.
        scene.materials.insert(
            0,
            MaterialSlot {
                name: "Ghost".into(),
            },
        );
        for object in &mut scene.objects {
            for m in &mut object.triangle_material {
                *m += 1;
            }
        }
        scene.material_slot("Spare");
        assert_eq!(scene.drop_unused_materials(), ["Ghost", "Spare"]);
        assert_eq!(names(&scene), ["Side", "Cap"]);
        let after: Vec<Vec<u32>> = scene
            .objects
            .iter()
            .map(|o| o.triangle_material.clone())
            .collect();
        assert_eq!(after, before, "faces keep their materials");
    }
}
