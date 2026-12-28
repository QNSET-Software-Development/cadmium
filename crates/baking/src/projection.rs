//! Per-texel sampling of the paint mesh and projection of high-poly detail onto it.
//!
//! Each texel is sampled at its centre, or on a `k * k` grid inside it (anti-aliasing). For each
//! sample a ray starts outside the paint mesh (at the frontal distance along the ray normal, or
//! on the cage) and travels inward up to the rear distance; the first high-poly face it meets
//! gives the sample its normal, position, height and ID. Ambient occlusion and thickness are
//! then traced from that point, so they show the high poly's detail.

use crate::highpoly::{HighPoly, Targets, name_color};
use crate::maps::{encode_position, oct_encode16};
use crate::{BakeInput, Rays, occlusion, thickness};
use cadmium_document::IdSource;
use cadmium_mesh::{Bvh, SurfaceMesh};
use cadmium_painting::TexelMap;
use glam::{Mat3, Vec2, Vec3, Vec4};
use std::collections::HashMap;

/// The first surface sample of every texel: (triangle, barycentric), `u32::MAX` where the texel
/// is not on the surface. Matches [`crate::SurfaceAttributes::compute`].
pub fn texel_samples(surface: &SurfaceMesh, map: &TexelMap) -> Vec<(u32, Vec3)> {
    let mut out = vec![(u32::MAX, Vec3::ZERO); map.texel_count()];
    for tri in 0..map.triangle_count() as u32 {
        for s in map.samples_of(tri) {
            let slot = &mut out[s.texel as usize];
            if slot.0 == u32::MAX {
                *slot = (tri, map.barycentric(surface, tri, s.texel));
            }
        }
    }
    out
}

/// Area-weighted normals averaged over every vertex sharing a position, so rays leave hard
/// edges without gaps.
pub fn averaged_normals(surface: &SurfaceMesh) -> Vec<Vec3> {
    let (lo, hi) = surface.bounds();
    let size = (hi - lo).length().max(1e-6);
    let key = |p: Vec3| {
        let s = p / size * 1.0e5;
        (s.x.round() as i64, s.y.round() as i64, s.z.round() as i64)
    };
    let mut sums: HashMap<(i64, i64, i64), Vec3> = HashMap::new();
    for t in 0..surface.triangles.len() as u32 {
        let [a, b, c] = surface.triangle_positions(t);
        let n = (b - a).cross(c - a);
        for p in [a, b, c] {
            *sums.entry(key(p)).or_insert(Vec3::ZERO) += n;
        }
    }
    surface
        .positions
        .iter()
        .zip(&surface.normals)
        .map(|(&p, &n)| sums.get(&key(p)).copied().unwrap_or(n).normalize_or(n))
        .collect()
}

/// Barycentric coordinates of `q` in the 2D triangle `t` (extrapolated outside it).
fn barycentric_2d(q: Vec2, t: [Vec2; 3]) -> Option<Vec3> {
    let (e0, e1, e2) = (t[1] - t[0], t[2] - t[0], q - t[0]);
    let det = e0.perp_dot(e1);
    if det.abs() < 1e-20 {
        return None;
    }
    let v = e2.perp_dot(e1) / det;
    let w = e0.perp_dot(e2) / det;
    Some(Vec3::new(1.0 - v - w, v, w))
}

/// The tangent-space normal that the viewport (and every MikkTSpace renderer) decodes back to
/// world normal `world`: the inverse of `normalize(x*T + y*B + z*N)` with the interpolated,
/// unnormalized normal `geo_n` and tangent `tangent` and `B = w * cross(N, T)`.
pub fn tangent_space_normal(geo_n: Vec3, tangent: Vec4, world: Vec3) -> Vec3 {
    let t = tangent.truncate();
    let b = tangent.w * geo_n.cross(t);
    let m = Mat3::from_cols(t, b, geo_n);
    if m.determinant().abs() > 1e-12 {
        return (m.inverse() * world).normalize_or(Vec3::Z);
    }
    // Degenerate frame: project onto an orthonormal one.
    let n = geo_n.normalize_or(Vec3::Z);
    let t = (t - n * n.dot(t)).normalize_or(n.any_orthonormal_vector());
    let b = n.cross(t) * if tangent.w < 0.0 { -1.0 } else { 1.0 };
    Vec3::new(world.dot(t), world.dot(b), world.dot(n)).normalize_or(Vec3::Z)
}

/// Everything a texel's per-texel pass produces.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TexelResult {
    pub normal: u32,
    pub world_normal: u32,
    pub position: [u16; 3],
    pub height: f32,
    pub id: [u8; 4],
    pub ao: f32,
    pub thickness: f32,
    /// Fraction of the samples whose ray found the high poly (1 without one).
    pub opacity: f32,
    /// Tangent-space bent normal, [`oct_encode16`].
    pub bent_normal: u32,
}

/// Shared, read-only state for baking texels.
pub(crate) struct Projector<'a> {
    pub input: &'a BakeInput<'a>,
    pub samples: Vec<(u32, Vec3)>,
    averaged: Option<Vec<Vec3>>,
    size: f32,
    frontal: f32,
    rear: f32,
    k: u32,
    ao_rays: u32,
    ao_dist: f32,
    th_rays: u32,
    th_dist: f32,
    /// The box positions are normalized to.
    bounds: (Vec3, Vec3),
    /// Compute occlusion / thickness in this pass.
    pub ao: bool,
    pub thickness: bool,
}

/// A point on the paint mesh with the frames a bake needs there.
struct LowPoint {
    tri: u32,
    p: Vec3,
    /// Unit shading normal.
    n: Vec3,
    /// Interpolated, unnormalized normal and tangent (for the tangent-space inverse).
    geo_n: Vec3,
    tangent: Vec4,
    /// Direction rays are cast against (inward is `-ray_n`).
    ray_n: Vec3,
    cage: Option<Vec3>,
    /// How far the skew map turns the ray towards `face` here (0: not at all).
    skew: f32,
    /// The face's own normal, on the side of the shading normal.
    face: Vec3,
}

impl<'a> Projector<'a> {
    pub fn new(
        input: &'a BakeInput<'a>,
        bounds: (Vec3, Vec3),
        ao: bool,
        thickness: bool,
    ) -> Projector<'a> {
        let s = input.settings;
        let size = input.attrs.model_size();
        let k = s
            .antialiasing
            .clamp(1, cadmium_document::MAX_BAKE_ANTIALIASING);
        Projector {
            samples: texel_samples(input.surface, input.map),
            averaged: s.average_normals.then(|| averaged_normals(input.surface)),
            size,
            frontal: s.frontal_distance.max(1e-6) * size,
            rear: s.rear_distance.max(1e-6) * size,
            k,
            ao_rays: s.ao_rays.clamp(1, 1024),
            ao_dist: s.ao_distance.max(1e-4) * size,
            th_rays: s.thickness_rays.clamp(1, 512),
            th_dist: s.thickness_distance.max(1e-4) * size,
            ao,
            thickness,
            bounds,
            input,
        }
    }

    fn low_point(&self, tri: u32, w: Vec3, exact: Option<(Vec3, Vec3)>, skew: f32) -> LowPoint {
        let surface = self.input.surface;
        let [na, nb, nc] = surface.triangle_normals(tri);
        let geo_n = na * w.x + nb * w.y + nc * w.z;
        let (p, n) = exact.unwrap_or_else(|| {
            let n = geo_n
                .try_normalize()
                .unwrap_or_else(|| surface.face_normal(tri));
            (surface.interpolate_position(tri, w), n)
        });
        let mut ray_n = match &self.averaged {
            Some(avg) => {
                let [a, b, c] = surface.triangles[tri as usize].map(|i| avg[i as usize]);
                (a * w.x + b * w.y + c * w.z).normalize_or(n)
            }
            None => n,
        };
        // Where the skew map is painted the ray is turned towards the face's own normal:
        // straight out of the surface, whatever its neighbours' normals do to the shading.
        let mut face = Vec3::ZERO;
        if skew > 0.0 {
            face = surface.face_normal(tri);
            if face.dot(n) < 0.0 {
                face = -face;
            }
            ray_n = ray_n.lerp(face, skew).normalize_or(ray_n);
        }
        let cage = self.input.cage.map(|cage| {
            let [a, b, c] = surface.triangles[tri as usize].map(|i| cage[i as usize]);
            a * w.x + b * w.y + c * w.z
        });
        LowPoint {
            tri,
            p,
            n,
            geo_n,
            tangent: surface.interpolate_tangent(tri, w),
            ray_n,
            cage,
            skew,
            face,
        }
    }

    /// The sample points of texel `t` (one, or `k * k` for anti-aliasing).
    fn texel_points(&self, t: usize) -> Vec<LowPoint> {
        let (tri, w) = self.samples[t];
        let attrs = self.input.attrs;
        let skew = self
            .input
            .skew
            .and_then(|s| s.weights.get(t).copied())
            .filter(|v| v.is_finite())
            .map_or(0.0, |v| v.clamp(0.0, 1.0));
        if self.k == 1 {
            // Exactly the attributes the rest of the app sees.
            let exact = Some((attrs.position(t), attrs.normal(t)));
            return vec![self.low_point(tri, w, exact, skew)];
        }
        let surface = self.input.surface;
        let uvs = surface.triangle_uvs(tri);
        let center = surface.interpolate_uv(tri, w);
        let texel = Vec2::new(1.0 / attrs.width as f32, 1.0 / attrs.height as f32);
        let k = self.k;
        let mut out = Vec::with_capacity((k * k) as usize);
        for j in 0..k {
            for i in 0..k {
                let o = Vec2::new(
                    (i as f32 + 0.5) / k as f32 - 0.5,
                    (j as f32 + 0.5) / k as f32 - 0.5,
                );
                let bary = barycentric_2d(center + o * texel, uvs).unwrap_or(w);
                out.push(self.low_point(tri, bary, None, skew));
            }
        }
        out
    }

    /// Bakes texel `t`.
    pub fn texel(&self, t: usize) -> TexelResult {
        let points = self.texel_points(t);
        let count = points.len() as u32;
        let s = self.input.settings;
        let (mut tn, mut wn, mut pos, mut height, mut id) =
            (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, 0.0f32, Vec3::ZERO);
        let (mut ao, mut thick, mut opacity, mut bent) = (0.0f32, 0.0f32, 0.0f32, Vec3::ZERO);
        // The rays of each map are shared out between the samples.
        let ao_per = (self.ao_rays / count).max(1);
        let th_per = (self.th_rays / count).max(1);
        for (k, lp) in points.iter().enumerate() {
            let k = k as u32;
            let (h, nh, d, color, bvh, found) = match self.input.high {
                Some((high, targets)) => self.project(lp, high, targets),
                None => (
                    lp.p,
                    lp.n,
                    0.0,
                    self.low_id(lp.tri, s.id_source),
                    self.input.bvh,
                    true,
                ),
            };
            opacity += if found { 1.0 } else { 0.0 };
            let normal = if self.input.high.is_some() {
                tangent_space_normal(lp.geo_n, lp.tangent, nh)
            } else {
                Vec3::Z
            };
            tn += normal;
            wn += nh;
            pos += h;
            height += d;
            id += color;
            if self.ao {
                let rays = Rays {
                    first: k * ao_per,
                    count: ao_per,
                    total: ao_per * count,
                };
                let (open, dirs) = occlusion(bvh, h, nh, rays, self.ao_dist, self.size, t as u32);
                ao += open;
                let world = dirs.normalize_or(nh);
                bent += tangent_space_normal(lp.geo_n, lp.tangent, world);
            }
            if self.thickness {
                let rays = Rays {
                    first: k * th_per,
                    count: th_per,
                    total: th_per * count,
                };
                thick += thickness(bvh, h, nh, rays, self.th_dist, self.size, t as u32);
            }
        }
        let c = count as f32;
        let id = (id / c).clamp(Vec3::ZERO, Vec3::ONE);
        let q8 = |v: f32| (v * 255.0).round() as u8;
        let scale = self.frontal.max(self.rear);
        TexelResult {
            normal: oct_encode16(tn.normalize_or(Vec3::Z)),
            world_normal: oct_encode16(wn.normalize_or(points[0].n)),
            position: encode_position(pos / c, self.bounds),
            height: (0.5 + 0.5 * (height / c) / scale).clamp(0.0, 1.0),
            id: [q8(id.x), q8(id.y), q8(id.z), 255],
            ao: ao / c,
            thickness: thick / c,
            opacity: opacity / c,
            bent_normal: oct_encode16(bent.normalize_or(Vec3::Z)),
        }
    }

    /// The low-poly point's ID colour when the paint mesh is its own source.
    fn low_id(&self, tri: u32, source: IdSource) -> Vec3 {
        let surface = self.input.surface;
        match source {
            IdSource::Object => {
                let o = surface.triangle_object[tri as usize] as usize;
                name_color(surface.object_names.get(o).map_or("", String::as_str))
            }
            IdSource::Material => name_color(&format!(
                "material{}",
                surface.triangle_material[tri as usize]
            )),
            IdSource::VertexColor => Vec3::ONE,
        }
    }

    /// Casts the sample's ray at the high poly: (point, normal, signed height, ID, the BVH
    /// occlusion is traced against, whether it was found). Misses keep the low-poly point.
    fn project<'h>(
        &self,
        lp: &LowPoint,
        high: &HighPoly,
        targets: &'h Targets,
    ) -> (Vec3, Vec3, f32, Vec3, &'h Bvh, bool) {
        let s = self.input.settings;
        let object = self.input.surface.triangle_object[lp.tri as usize];
        let (origin, dir, t_max) = match lp.cage {
            Some(c) if (lp.p - c).length() > self.size * 1e-6 => {
                let along = lp.p - c;
                let len = along.length();
                if lp.skew > 0.0 {
                    // The cage says how far out the ray starts; the skew map turns it.
                    let out = -along / len;
                    let out = out.lerp(lp.face, lp.skew).normalize_or(out);
                    (lp.p + out * len, -out, len + self.rear)
                } else {
                    (c, along / len, len + self.rear)
                }
            }
            _ => (
                lp.p + lp.ray_n * self.frontal,
                -lp.ray_n,
                self.frontal + self.rear,
            ),
        };
        match targets.cast(object, origin, dir, t_max, s.ignore_backfaces) {
            Some(hit) => {
                let h = origin + dir * hit.t;
                let mut nh = high.normal_at(hit.triangle, hit.barycentric);
                if !hit.front_facing {
                    nh = -nh;
                }
                let d = (h - lp.p).dot(lp.ray_n);
                let id = high.id_at(s.id_source, hit.triangle, hit.barycentric);
                (h, nh, d, id, targets.all(), true)
            }
            None => (lp.p, lp.n, 0.0, Vec3::ZERO, targets.all(), false),
        }
    }
}
