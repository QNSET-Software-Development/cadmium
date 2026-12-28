//! The surface of one Texture Set as unwrapping sees it: triangles joined where they share an
//! edge in space, whatever their UVs and normals.

use crate::scene::Scene;
use glam::{DVec3, Vec2, Vec3};
use std::collections::HashMap;

/// No triangle.
pub const NONE: u32 = u32::MAX;

/// The triangles of one material, in world space.
#[derive(Debug, Default)]
pub struct Topology {
    /// Object and triangle in it, of each triangle here.
    pub source: Vec<(u32, u32)>,
    /// Corners: points shared by all triangles of an object that meet there.
    pub triangles: Vec<[u32; 3]>,
    pub points: Vec<DVec3>,
    /// What the points are relative to.
    pub middle_of_all: DVec3,
    /// Unit normals (zero for triangles without area) and areas.
    pub normals: Vec<DVec3>,
    pub areas: Vec<f64>,
    /// The triangle across each side (side `k` goes from corner `k` to the next one), [`NONE`] at
    /// a border and where more than two meet.
    pub beside: Vec<[u32; 3]>,
    /// How a side bends, as the angle between the normals (radians; 0 at a border).
    pub bends: Vec<[f32; 3]>,
    /// The side is the diagonal of a polygon that was cut into triangles.
    pub diagonal: Vec<[bool; 3]>,
    /// The shading breaks along the side (its ends have other normals on the other triangle).
    pub broken: Vec<[bool; 3]>,
    /// The side was marked as a seam by hand ([`Scene::seams`]).
    pub marked: Vec<[bool; 3]>,
    /// The UVs in the file, where the object has them.
    pub uvs: Vec<Option<[Vec2; 3]>>,
    /// The length everything is measured by: the diagonal of the bounds.
    pub size: f64,
}

/// Lengths of the sides and the like, of one triangle.
pub fn side(t: [u32; 3], k: usize) -> (u32, u32) {
    (t[k], t[(k + 1) % 3])
}

impl Topology {
    /// The triangles with `material`, or all of them.
    pub fn new(scene: &Scene, material: impl Into<Option<u32>>, uv_set: usize) -> Topology {
        let material = material.into();
        let wanted = |m: &u32| material.is_none_or(|w| w == *m);
        let mut out = Topology::default();
        let mut corner_normals: Vec<[Vec3; 3]> = Vec::new();
        let mut faces: Vec<u32> = Vec::new();
        let mut next_face = 0u32;
        // (Relative to the middle of what is unwrapped: far from the origin single precision
        // would be coarse.)
        for (o, object) in scene.objects.iter().enumerate() {
            if !object.triangle_material.iter().any(wanted) {
                continue;
            }
            let m = object.world_from_object.as_dmat4();
            let normal_matrix = object.world_from_object.inverse().transpose();
            let mirrored = object.world_from_object.determinant() < 0.0;
            let world: Vec<DVec3> = object
                .positions
                .iter()
                .map(|p| m.transform_point3(p.as_dvec3()))
                .collect();
            let (lo, hi) = world
                .iter()
                .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| {
                    (lo.min(*p), hi.max(*p))
                });
            // Points in the same place are one (files split them at seams and hard edges).
            let grain = ((hi - lo).length() * 1e-6).max(1e-12);
            let key = |p: DVec3| {
                let q = ((p - lo) / grain).round();
                [q.x as i64, q.y as i64, q.z as i64]
            };
            let mut welded: HashMap<[i64; 3], u32> = HashMap::new();
            let point: Vec<u32> = world
                .iter()
                .map(|&p| {
                    *welded.entry(key(p)).or_insert_with(|| {
                        out.points.push(p);
                        (out.points.len() - 1) as u32
                    })
                })
                .collect();
            let uvs = object
                .uv_sets
                .get(uv_set)
                .filter(|u| u.len() == object.positions.len());
            let faces_known = object.triangle_face.len() == object.triangles.len();
            for (t, tri) in object.triangles.iter().enumerate() {
                if !wanted(&object.triangle_material[t]) {
                    continue;
                }
                // (Mirrored objects are turned the right way out again, as they are painted.)
                let order = if mirrored { [0, 2, 1] } else { [0, 1, 2] };
                let corners = order.map(|k| tri[k] as usize);
                out.source.push((o as u32, t as u32));
                out.triangles.push(corners.map(|i| point[i]));
                corner_normals.push(corners.map(|i| {
                    let n = object.normals.get(i).copied().unwrap_or(Vec3::ZERO);
                    normal_matrix.transform_vector3(n).normalize_or_zero()
                }));
                out.uvs.push(uvs.and_then(|u| {
                    let c = corners.map(|i| u[i]);
                    c.iter().all(|c| c.is_finite()).then_some(c)
                }));
                faces.push(if faces_known {
                    next_face + object.triangle_face[t]
                } else {
                    NONE
                });
            }
            if faces_known {
                next_face += object.triangle_face.iter().max().map_or(0, |m| m + 1);
            }
        }
        let (lo, hi) = out
            .points
            .iter()
            .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(*p), hi.max(*p))
            });
        let middle = if out.points.is_empty() {
            DVec3::ZERO
        } else {
            (lo + hi) * 0.5
        };
        out.size = (hi - lo).length().max(1e-12);
        if !out.size.is_finite() {
            out.size = 1.0;
        }
        for p in &mut out.points {
            *p -= middle;
        }
        out.middle_of_all = middle;
        for t in &out.triangles {
            let [a, b, c] = t.map(|i| out.points[i as usize]);
            let n = (b - a).cross(c - a);
            let area = 0.5 * n.length();
            let flat = area <= 1e-14 * out.size * out.size;
            out.areas.push(if flat { 0.0 } else { area });
            out.normals.push(if flat {
                DVec3::ZERO
            } else {
                n.normalize_or_zero()
            });
        }
        out.join(&corner_normals, &faces);
        out.marked = super::edges::marked_sides(scene, &out);
        out
    }

    /// Finds the triangle across every side, and what the side is like.
    fn join(&mut self, corner_normals: &[[Vec3; 3]], faces: &[u32]) {
        let n = self.triangles.len();
        self.beside = vec![[NONE; 3]; n];
        self.bends = vec![[0.0; 3]; n];
        self.diagonal = vec![[false; 3]; n];
        self.broken = vec![[false; 3]; n];
        // Sides by their ends: sorted, those that meet lie together.
        let mut sides: Vec<(u64, u32, u8)> = Vec::with_capacity(3 * n);
        for (t, tri) in self.triangles.iter().enumerate() {
            // One with two corners in the same place is a line: what lies on either side of it
            // meets there.
            if (0..3).any(|k| tri[k] == tri[(k + 1) % 3]) {
                continue;
            }
            for k in 0..3 {
                let (a, b) = side(*tri, k);
                let key = (u64::from(a.min(b)) << 32) | u64::from(a.max(b));
                sides.push((key, t as u32, k as u8));
            }
        }
        sides.sort_unstable();
        for same in sides.chunk_by(|x, y| x.0 == y.0) {
            let &[(_, t, k), (_, s, j)] = same else {
                continue;
            };
            let (t, k, s, j) = (t as usize, k as usize, s as usize, j as usize);
            // Neighbours run along their side in opposite directions; two that do not are not
            // the two sides of one surface.
            if t == s || side(self.triangles[t], k).0 != side(self.triangles[s], j).1 {
                continue;
            }
            self.beside[t][k] = s as u32;
            self.beside[s][j] = t as u32;
            let (a, b) = (self.normals[t], self.normals[s]);
            let bend = if a == DVec3::ZERO || b == DVec3::ZERO {
                0.0
            } else {
                a.dot(b).clamp(-1.0, 1.0).acos() as f32
            };
            self.bends[t][k] = bend;
            self.bends[s][j] = bend;
            let diagonal = faces[t] != NONE && faces[t] == faces[s];
            self.diagonal[t][k] = diagonal;
            self.diagonal[s][j] = diagonal;
            let ends = [(k, (j + 1) % 3), ((k + 1) % 3, j)];
            let broken = ends
                .iter()
                .any(|&(p, q)| corner_normals[t][p].dot(corner_normals[s][q]) < 0.985);
            self.broken[t][k] = broken;
            self.broken[s][j] = broken;
        }
    }

    pub fn len(&self) -> usize {
        self.triangles.len()
    }

    pub fn corners(&self, t: u32) -> [DVec3; 3] {
        self.triangles[t as usize].map(|i| self.points[i as usize])
    }

    pub fn middle(&self, t: u32) -> DVec3 {
        let [a, b, c] = self.corners(t);
        (a + b + c) / 3.0
    }

    pub fn side_length(&self, t: u32, k: usize) -> f64 {
        let (a, b) = side(self.triangles[t as usize], k);
        self.points[a as usize].distance(self.points[b as usize])
    }

    /// The side of `s` that is side `k` of `t`.
    pub fn across(&self, t: u32, k: usize) -> Option<(u32, usize)> {
        let s = self.beside[t as usize][k];
        if s == NONE {
            return None;
        }
        let (a, _) = side(self.triangles[t as usize], k);
        let j = (0..3).find(|&j| {
            self.beside[s as usize][j] == t && side(self.triangles[s as usize], j).1 == a
        })?;
        Some((s, j))
    }

    /// Whether the shading's breaks say where the hard edges are. (On a model that is shaded flat
    /// all over they are everywhere, and say nothing.)
    pub fn breaks_tell(&self) -> bool {
        let (mut broken, mut all) = (0.0, 0.0);
        for t in 0..self.len() {
            for k in 0..3 {
                let bend = self.bends[t][k].to_degrees();
                if (5.0..40.0).contains(&bend) {
                    let l = self.side_length(t as u32, k);
                    all += l;
                    broken += if self.broken[t][k] { l } else { 0.0 };
                }
            }
        }
        broken <= 0.5 * all
    }
}
