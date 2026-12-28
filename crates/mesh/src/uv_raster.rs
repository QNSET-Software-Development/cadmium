//! Texel-center rasterization of UV triangles.
//!
//! Coordinates here are in *texel space*: `uv * (width, height)`, where texel `(x, y)` covers
//! `[x, x+1) * [y, y+1)` and is sampled at its center `(x + 0.5, y + 0.5)`. A texel center that
//! lies exactly on an edge shared by two triangles is assigned to exactly one of them (an
//! orientation-independent top-left rule), so adjacent triangles never double-cover a texel.

use glam::{Vec2, Vec3};

#[inline]
fn cross(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

/// Signed doubled area of a 2D triangle.
#[inline]
pub fn signed_area2(t: [Vec2; 3]) -> f32 {
    cross(t[1] - t[0], t[2] - t[0])
}

/// Barycentric weights of `p` in triangle `t`. Values may be negative (extrapolation) when `p`
/// is outside. Returns `None` for degenerate triangles.
pub fn barycentric(p: Vec2, t: [Vec2; 3]) -> Option<Vec3> {
    let area = signed_area2(t);
    if area.abs() < 1e-12 {
        return None;
    }
    let wa = cross(t[2] - t[1], p - t[1]) / area;
    let wb = cross(t[0] - t[2], p - t[2]) / area;
    Some(Vec3::new(wa, wb, 1.0 - wa - wb))
}

/// Euclidean distance from `p` to the closed triangle `t` (zero inside).
pub fn distance_to_triangle(p: Vec2, t: [Vec2; 3]) -> f32 {
    if let Some(w) = barycentric(p, t)
        && w.min_element() >= 0.0
    {
        return 0.0;
    }
    let seg = |a: Vec2, b: Vec2| {
        let ab = b - a;
        let s = ((p - a).dot(ab) / ab.length_squared().max(1e-20)).clamp(0.0, 1.0);
        (a + ab * s - p).length()
    };
    seg(t[0], t[1]).min(seg(t[1], t[2])).min(seg(t[2], t[0]))
}

/// Edge function `cross(b - a, p - a)`, evaluated so that `edge_fn(a, b, p) == -edge_fn(b, a, p)`
/// holds *bit-exactly*. Without this, rounding can place a texel center on the inside of both
/// triangles sharing an edge.
#[inline]
fn edge_fn(a: Vec2, b: Vec2, p: Vec2) -> f32 {
    if (a.x, a.y) < (b.x, b.y) {
        cross(b - a, p - a)
    } else {
        -cross(a - b, p - b)
    }
}

/// Antisymmetric tie-break: exactly one of the edges `e` and `-e` is "top-left".
#[inline]
fn is_top_left(e: Vec2) -> bool {
    e.y < 0.0 || (e.y == 0.0 && e.x > 0.0)
}

/// Visits every texel whose center lies inside the texel-space triangle `t`, clipped to
/// `[0, width) * [0, height)`. `f(x, y, barycentric)` receives weights for `t`'s original
/// vertex order regardless of winding. Returns `false` for degenerate triangles.
pub fn rasterize(t: [Vec2; 3], width: u32, height: u32, mut f: impl FnMut(u32, u32, Vec3)) -> bool {
    let area = signed_area2(t);
    if area.abs() < 1e-12 || !area.is_finite() {
        return false;
    }
    // Normalize to positive orientation; remember how to map weights back.
    let flipped = area < 0.0;
    let v = if flipped { [t[0], t[2], t[1]] } else { t };
    let area = area.abs();

    let lo = v[0].min(v[1]).min(v[2]);
    let hi = v[0].max(v[1]).max(v[2]);
    let x0 = (lo.x - 0.5).ceil().max(0.0) as i64;
    let y0 = (lo.y - 0.5).ceil().max(0.0) as i64;
    let x1 = ((hi.x - 0.5).floor() as i64).min(width as i64 - 1);
    let y1 = ((hi.y - 0.5).floor() as i64).min(height as i64 - 1);

    // Edge i is opposite vertex i.
    let edges = [(v[1], v[2]), (v[2], v[0]), (v[0], v[1])];
    let top_left = edges.map(|(a, b)| is_top_left(b - a));

    for y in y0..=y1 {
        for x in x0..=x1 {
            let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            let mut w = [0.0f32; 3];
            let mut inside = true;
            for i in 0..3 {
                let (a, b) = edges[i];
                let e = edge_fn(a, b, p);
                if e < 0.0 || (e == 0.0 && !top_left[i]) {
                    inside = false;
                    break;
                }
                w[i] = e / area;
            }
            if inside {
                let w = if flipped {
                    Vec3::new(w[0], w[2], w[1])
                } else {
                    Vec3::from(w)
                };
                f(x as u32, y as u32, w);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_edge_texels_are_covered_exactly_once() {
        // A 4x4 quad split along the diagonal through texel centers.
        let (w, h) = (8u32, 8u32);
        let a = Vec2::new(0.5, 0.5);
        let b = Vec2::new(6.5, 0.5);
        let c = Vec2::new(6.5, 6.5);
        let d = Vec2::new(0.5, 6.5);
        let mut cover = vec![0u32; (w * h) as usize];
        for tri in [[a, b, c], [a, c, d]] {
            rasterize(tri, w, h, |x, y, _| cover[(y * w + x) as usize] += 1);
        }
        assert!(cover.iter().all(|&c| c <= 1), "double coverage: {cover:?}");
        // Interior plus two of the four boundary edges by the fill rule.
        assert!(cover.iter().filter(|&&c| c == 1).count() >= 36);
    }

    #[test]
    fn winding_does_not_change_weights() {
        let t = [
            Vec2::new(0.0, 0.0),
            Vec2::new(8.0, 0.0),
            Vec2::new(0.0, 8.0),
        ];
        let r = [t[0], t[2], t[1]];
        let mut a = Vec::new();
        let mut b = Vec::new();
        rasterize(t, 8, 8, |x, y, w| a.push((x, y, w)));
        rasterize(r, 8, 8, |x, y, w| b.push((x, y, Vec3::new(w.x, w.z, w.y))));
        assert_eq!(a.len(), b.len());
        for (p, q) in a.iter().zip(&b) {
            assert_eq!((p.0, p.1), (q.0, q.1));
            assert!((p.2 - q.2).abs().max_element() < 1e-6);
        }
    }

    #[test]
    fn barycentric_reconstructs_point() {
        let t = [
            Vec2::new(1.0, 1.0),
            Vec2::new(5.0, 2.0),
            Vec2::new(2.0, 6.0),
        ];
        let p = Vec2::new(7.0, -1.0); // Outside: extrapolation.
        let w = barycentric(p, t).expect("non-degenerate");
        let q = t[0] * w.x + t[1] * w.y + t[2] * w.z;
        assert!((p - q).length() < 1e-5);
        assert!(distance_to_triangle(p, t) > 0.0);
        assert_eq!(distance_to_triangle(Vec2::new(2.5, 2.5), t), 0.0);
    }
}
