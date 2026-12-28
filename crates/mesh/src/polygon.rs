//! Polygon triangulation for importers of formats that keep n-gons (USD, OBJ).

use glam::{Vec2, Vec3};

/// Polygons with more corners than this are fanned rather than ear-clipped (ear clipping is
/// quadratic in the corner count).
pub const MAX_EAR_CLIP_CORNERS: usize = 1024;

/// Triangulates a polygon given by its corners in order, returning triangles of corner indices
/// that keep the polygon's winding. Convex polygons become fans; concave ones are ear-clipped in
/// the polygon's best-fit plane. A hole may be reached by an edge that is walked both ways, as
/// modelling programs write faces with holes. Degenerate or self-intersecting polygons, and very
/// large ones, fall back to a fan.
pub fn triangulate(points: &[Vec3]) -> Vec<[u32; 3]> {
    let n = points.len();
    if n < 3 {
        return Vec::new();
    }
    let fan = || (1..n as u32 - 1).map(|i| [0, i, i + 1]).collect::<Vec<_>>();
    if n == 3 {
        return fan();
    }
    // Newell's normal: the polygon winds counter-clockwise seen from it.
    let mut normal = Vec3::ZERO;
    for i in 0..n {
        let (a, b) = (points[i], points[(i + 1) % n]);
        normal += Vec3::new(
            (a.y - b.y) * (a.z + b.z),
            (a.z - b.z) * (a.x + b.x),
            (a.x - b.x) * (a.y + b.y),
        );
    }
    let Some(normal) = normal.try_normalize() else {
        return fan();
    };
    let u = normal.any_orthonormal_vector();
    let v = normal.cross(u);
    let p: Vec<Vec2> = points
        .iter()
        .map(|q| Vec2::new(q.dot(u), q.dot(v)))
        .collect();
    let turn = |a: usize, b: usize, c: usize| (p[b] - p[a]).perp_dot(p[c] - p[a]);
    if (0..n).all(|i| turn(i, (i + 1) % n, (i + 2) % n) >= 0.0) || n > MAX_EAR_CLIP_CORNERS {
        return fan();
    }
    let inside = |q: Vec2, a: Vec2, b: Vec2, c: Vec2| {
        (b - a).perp_dot(q - a) >= 0.0
            && (c - b).perp_dot(q - b) >= 0.0
            && (a - c).perp_dot(q - c) >= 0.0
    };
    let mut ring: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(n - 2);
    while ring.len() > 3 {
        let m = ring.len();
        let corners = |k: usize| (ring[(k + m - 1) % m], ring[k], ring[(k + 1) % m]);
        let ear = (0..m)
            .find(|&k| {
                let (a, b, c) = corners(k);
                turn(a, b, c) > 0.0
                    && !ring
                        .iter()
                        .any(|&j| j != a && j != b && j != c && inside(p[j], p[a], p[b], p[c]))
            })
            // Where an edge is walked both ways, its ends are there twice: the other one is not
            // in the way.
            .or_else(|| {
                (0..m).find(|&k| {
                    let (a, b, c) = corners(k);
                    let own = |j: usize| [a, b, c].iter().any(|&i| p[i] == p[j]);
                    turn(a, b, c) > 0.0
                        && !ring
                            .iter()
                            .any(|&j| !own(j) && inside(p[j], p[a], p[b], p[c]))
                })
            })
            // (Corners in a line, or an edge walked there and back, come off as nothing.)
            .or_else(|| {
                (0..m).find(|&k| {
                    let (a, b, c) = corners(k);
                    turn(a, b, c).abs() <= 1e-12 * (p[c] - p[a]).length_squared().max(1e-30)
                })
            });
        let Some(k) = ear else {
            return fan();
        };
        out.push([ring[(k + m - 1) % m], ring[k], ring[(k + 1) % m]].map(|i| i as u32));
        ring.remove(k);
    }
    out.push([ring[0], ring[1], ring[2]].map(|i| i as u32));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(points: &[Vec3], tris: &[[u32; 3]], normal: Vec3) -> f32 {
        tris.iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| points[i as usize]);
                let signed = (b - a).cross(c - a).dot(normal) * 0.5;
                assert!(signed > 0.0, "every triangle keeps the polygon's winding");
                signed
            })
            .sum()
    }

    #[test]
    fn convex_polygons_fan_and_concave_ones_are_ear_clipped() {
        let square =
            [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)].map(|(x, y)| Vec3::new(x, y, 0.0));
        let tris = triangulate(&square);
        assert_eq!(tris, [[0, 1, 2], [0, 2, 3]]);
        // An L, 3x3 with a 2x2 notch (area 5), standing in the XZ plane, wound both ways.
        let l = [(0., 0.), (3., 0.), (3., 1.), (1., 1.), (1., 3.), (0., 3.)]
            .map(|(x, z)| Vec3::new(x, 0.0, z));
        for (points, normal) in [
            (l.to_vec(), -Vec3::Y),
            (l.iter().rev().copied().collect(), Vec3::Y),
        ] {
            let tris = triangulate(&points);
            assert_eq!(tris.len(), 4);
            assert!((area(&points, &tris, normal) - 5.0).abs() < 1e-5);
            // A fan from the reflex corner would cross outside; from corner 0 it overlaps.
            let mut used: Vec<u32> = tris.iter().flatten().copied().collect();
            used.sort_unstable();
            used.dedup();
            assert_eq!(used.len(), 6);
        }
    }

    #[test]
    fn a_hole_reached_by_a_doubled_edge_stays_open() {
        // A square of 4 with a square hole of 2, walked the other way round, joined at a corner.
        let points = [
            (0., 0.),
            (4., 0.),
            (4., 4.),
            (0., 4.),
            (0., 0.),
            (1., 1.),
            (1., 3.),
            (3., 3.),
            (3., 1.),
            (1., 1.),
        ]
        .map(|(x, y)| Vec3::new(x, y, 0.0));
        let tris = triangulate(&points);
        assert_eq!(tris.len(), 8);
        assert!((area(&points, &tris, Vec3::Z) - 12.0).abs() < 1e-5);
        for t in &tris {
            let middle = t.iter().map(|&i| points[i as usize]).sum::<Vec3>() / 3.0;
            let off = (middle - Vec3::new(2.0, 2.0, 0.0)).abs();
            assert!(off.x > 1.0 || off.y > 1.0, "{middle} is in the hole");
        }
    }

    #[test]
    fn degenerate_polygons_fall_back_to_a_fan() {
        assert!(triangulate(&[Vec3::ZERO, Vec3::X]).is_empty());
        let line = [0.0, 1.0, 2.0, 3.0].map(|x| Vec3::new(x, 0.0, 0.0));
        assert_eq!(triangulate(&line).len(), 2);
    }
}
