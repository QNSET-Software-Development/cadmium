//! Curvature: convex edges brighten (> 0.5), concave cavities darken (< 0.5).
//!
//! Two contributions are combined:
//! * **Sharp edges** between faces (dihedral angle) spread over a world-space `width` around the
//!   edge. This is what lets a low-poly hard-surface mesh drive edge wear even though its faces
//!   are flat.
//! * **Smooth curvature** from how the shading normal turns between neighbouring texels, for
//!   rounded surfaces. With a high-poly source these are the projected normals, which carry
//!   the high poly's bevels and cavities (its sharp edges are then not taken from the paint
//!   mesh).

use crate::{Cancelled, Progress, SurfaceAttributes, per_texel};
use cadmium_mesh::SurfaceMesh;
use glam::Vec3;
use std::collections::HashMap;

/// A sharp mesh edge: endpoints and signed strength (+ convex, - concave).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Crease {
    pub a: Vec3,
    pub b: Vec3,
    pub strength: f32,
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(crate) fn creases(surface: &SurfaceMesh, size: f32) -> Vec<Crease> {
    // Weld coincident vertices so edges split by UV seams or hard normals are still shared.
    let q = |p: Vec3| {
        let s = p / size * 1.0e5;
        (s.x.round() as i64, s.y.round() as i64, s.z.round() as i64)
    };
    let mut weld: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let ids: Vec<u32> = surface
        .positions
        .iter()
        .map(|&p| {
            let next = weld.len() as u32;
            *weld.entry(q(p)).or_insert(next)
        })
        .collect();
    let mut edges: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (t, tri) in surface.triangles.iter().enumerate() {
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            let (a, b) = (ids[tri[i] as usize], ids[tri[j] as usize]);
            if a != b {
                edges
                    .entry((a.min(b), a.max(b)))
                    .or_default()
                    .push(t as u32);
            }
        }
    }
    let centroid = |t: u32| surface.triangle_positions(t).iter().sum::<Vec3>() / 3.0;
    let mut out = Vec::new();
    for tris in edges.values() {
        let &[t1, t2] = tris.as_slice() else { continue };
        let (n1, n2) = (surface.face_normal(t1), surface.face_normal(t2));
        if n1 == Vec3::ZERO || n2 == Vec3::ZERO {
            continue;
        }
        let angle = n1.dot(n2).clamp(-1.0, 1.0).acos().to_degrees();
        let strength = smoothstep(8.0, 45.0, angle);
        if strength < 0.01 {
            continue;
        }
        // Convex when the neighbouring face falls away below this face's plane.
        let sign = if (centroid(t2) - centroid(t1)).dot(n1) < 0.0 {
            1.0
        } else {
            -1.0
        };
        // Shared endpoints: the two vertices of t1 that also appear (welded) in t2.
        let shared: Vec<Vec3> = surface.triangles[t1 as usize]
            .iter()
            .filter(|&&v| {
                surface.triangles[t2 as usize]
                    .iter()
                    .any(|&w| ids[w as usize] == ids[v as usize])
            })
            .map(|&v| surface.positions[v as usize])
            .collect();
        if let [a, b] = shared[..] {
            out.push(Crease {
                a,
                b,
                strength: strength * sign,
            });
        }
    }
    out
}

/// Uniform grid over crease segments for radius queries.
pub(crate) struct Grid {
    cell: f32,
    cells: HashMap<(i32, i32, i32), Vec<u32>>,
}

impl Grid {
    /// The creases that may lie within a cell's width of `p`.
    pub fn near(&self, p: Vec3) -> &[u32] {
        self.cells.get(&self.key(p)).map_or(&[], Vec::as_slice)
    }

    fn key(&self, p: Vec3) -> (i32, i32, i32) {
        let k = (p / self.cell).floor();
        (k.x as i32, k.y as i32, k.z as i32)
    }

    pub fn new(creases: &[Crease], cell: f32) -> Grid {
        let mut g = Grid {
            cell,
            cells: HashMap::new(),
        };
        for (i, c) in creases.iter().enumerate() {
            let lo = g.key(c.a.min(c.b) - Vec3::splat(cell));
            let hi = g.key(c.a.max(c.b) + Vec3::splat(cell));
            // Very long edges in a fine grid would insert into a huge number of cells; cap the
            // footprint by sampling along the segment instead.
            let span =
                (hi.0 - lo.0 + 1) as i64 * (hi.1 - lo.1 + 1) as i64 * (hi.2 - lo.2 + 1) as i64;
            if span <= 4096 {
                for x in lo.0..=hi.0 {
                    for y in lo.1..=hi.1 {
                        for z in lo.2..=hi.2 {
                            g.cells.entry((x, y, z)).or_default().push(i as u32);
                        }
                    }
                }
            } else {
                let steps = ((c.b - c.a).length() / (cell * 0.5)).ceil() as usize;
                for s in 0..=steps {
                    let p = c.a.lerp(c.b, s as f32 / steps.max(1) as f32);
                    let k = g.key(p);
                    for dx in -1..=1 {
                        for dy in -1..=1 {
                            for dz in -1..=1 {
                                let list =
                                    g.cells.entry((k.0 + dx, k.1 + dy, k.2 + dz)).or_default();
                                if list.last() != Some(&(i as u32)) {
                                    list.push(i as u32);
                                }
                            }
                        }
                    }
                }
            }
        }
        g
    }
}

pub(crate) fn segment_distance(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-20)).clamp(0.0, 1.0);
    (a + ab * t - p).length()
}

/// Bakes curvature from `normals` (one per texel), adding the sharp edges of `surface` when
/// given.
pub fn bake(
    surface: Option<&SurfaceMesh>,
    attrs: &SurfaceAttributes,
    normal: &(dyn Fn(usize) -> Vec3 + Sync),
    width: f32,
    progress: &Progress,
) -> Result<Vec<f32>, Cancelled> {
    let size = attrs.model_size();
    let creases = surface.map_or_else(Vec::new, |s| creases(s, size));
    let grid = Grid::new(&creases, width);
    let (w, h) = (attrs.width as i64, attrs.height as i64);

    per_texel(attrs, progress, "Curvature", |t, _| {
        let p = attrs.position(t);
        // Sharp edges: strongest convex and strongest concave contribution within `width`.
        let (mut convex, mut concave) = (0.0f32, 0.0f32);
        if let Some(list) = grid.cells.get(&grid.key(p)) {
            for &i in list {
                let c = &creases[i as usize];
                let d = segment_distance(p, c.a, c.b);
                if d < width {
                    let falloff = (1.0 - d / width).powi(2);
                    let v = c.strength * falloff;
                    convex = convex.max(v);
                    concave = concave.min(v);
                }
            }
        }
        // Smooth curvature from neighbouring texels: dot(dn, dp) / |dp|^2, about 1 / radius.
        let (x, y) = ((t as i64) % w, (t as i64) / w);
        let n = normal(t);
        let (mut k, mut count) = (0.0f32, 0);
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || nx >= w || ny >= h {
                continue;
            }
            let j = (ny * w + nx) as usize;
            let dp = attrs.position(j) - p;
            let d2 = dp.length_squared();
            // Skip neighbours on another island (far away in 3D).
            if !attrs.valid[j] || d2 <= 1e-20 || d2 > (width * width) {
                continue;
            }
            k += (normal(j) - n).dot(dp) / d2;
            count += 1;
        }
        let smooth = if count > 0 {
            (k / count as f32) * width * 2.0
        } else {
            0.0
        };
        (0.5 + 0.5 * (convex + concave + smooth).clamp(-1.0, 1.0)).clamp(0.0, 1.0)
    })
}
