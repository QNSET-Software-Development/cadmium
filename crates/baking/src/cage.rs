//! Automatic cages: a cage hugging the high poly, made without a cage mesh.
//!
//! Each paint-mesh vertex moves out along its averaged normal to just beyond the nearest
//! high-poly surface above the paint mesh around it (sampled over the vertex's triangles), so a
//! bake's rays start right outside the high poly. With only a frontal distance every ray starts
//! equally far out, and where another high-poly part lies within that distance (an overhang, a
//! neighbouring part) rays hit it first; the automatic cage starts below such parts.

use crate::highpoly::Targets;
use crate::projection::averaged_normals;
use cadmium_mesh::SurfaceMesh;
use glam::Vec3;
use std::collections::HashMap;

/// Barycentric sample points per triangle side when searching for the high poly (the corners,
/// edge points and interior points of a grid this fine).
const SAMPLES_PER_SIDE: u32 = 3;

/// How much further out than the high poly the cage sits (a fraction of the distance found).
const MARGIN: f32 = 0.25;

/// Where rays start without a cage: `reach` out of the paint mesh, along normals averaged across hard
/// edges, or along its own.
pub fn plain_cage(surface: &SurfaceMesh, reach: f32, average: bool) -> Vec<Vec3> {
    let averaged = average.then(|| averaged_normals(surface));
    let normals = averaged.as_ref().unwrap_or(&surface.normals);
    let out = surface.positions.iter().zip(normals);
    out.map(|(p, n)| *p + *n * reach).collect()
}

/// The automatic cage: one position per paint-mesh vertex. `reach` is the farthest a vertex may
/// move (the bake's frontal distance, world units) and `size` the model size; vertices with no
/// high poly above them within `reach` move out by `reach` (as without a cage).
pub fn auto_cage(surface: &SurfaceMesh, targets: &Targets, reach: f32, size: f32) -> Vec<Vec3> {
    let normals = averaged_normals(surface);
    // Offsets are shared by vertices at one position (split for UVs or hard edges), so the
    // cage stays closed.
    let key = |p: Vec3| {
        let s = p / size.max(1e-6) * 1.0e5;
        (s.x.round() as i64, s.y.round() as i64, s.z.round() as i64)
    };
    let mut offset: HashMap<(i64, i64, i64), f32> = HashMap::new();
    let mut found: HashMap<(i64, i64, i64), bool> = HashMap::new();
    let k = SAMPLES_PER_SIDE;
    for (t, tri) in surface.triangles.iter().enumerate() {
        let object = surface.triangle_object[t];
        let corners = tri.map(|i| surface.positions[i as usize]);
        let ns = tri.map(|i| normals[i as usize]);
        for i in 0..=k {
            for j in 0..=k - i {
                let w = Vec3::new(i as f32, j as f32, (k - i - j) as f32) / k as f32;
                let p = corners[0] * w.x + corners[1] * w.y + corners[2] * w.z;
                let n = (ns[0] * w.x + ns[1] * w.y + ns[2] * w.z).normalize_or(Vec3::Z);
                // The nearest high-poly surface above (any facing: from below, the high poly's
                // outer surface shows its back).
                let above = targets
                    .cast(object, p, n, reach, false)
                    .map(|h| ((1.0 + MARGIN) * h.t + size * 1e-4).min(reach));
                // A sample shapes the corners it is near.
                for (c, &wc) in [w.x, w.y, w.z].iter().enumerate() {
                    if wc <= 0.0 {
                        continue;
                    }
                    let id = key(corners[c]);
                    if let Some(d) = above {
                        let e = offset.entry(id).or_insert(0.0);
                        *e = e.max(d);
                        found.insert(id, true);
                    } else {
                        found.entry(id).or_insert(false);
                    }
                }
            }
        }
    }
    surface
        .positions
        .iter()
        .zip(&normals)
        .map(|(&p, &n)| {
            let id = key(p);
            let d = if found.get(&id).copied().unwrap_or(false) {
                offset[&id]
            } else {
                reach
            };
            p + n * d
        })
        .collect()
}
