//! A binned-SAH bounding volume hierarchy over triangles.
//!
//! This is the portable CPU baseline for picking, brush footprint gathering and (later)
//! baking. GPU or hardware ray tracing must reproduce its results.

use glam::Vec3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    pub fn grow(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    pub fn union(self, o: Aabb) -> Aabb {
        Aabb {
            min: self.min.min(o.min),
            max: self.max.max(o.max),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x
    }

    pub fn surface_area(&self) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        let d = self.max - self.min;
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }

    /// Squared distance from `p` to the box (zero inside).
    pub fn distance_squared(&self, p: Vec3) -> f32 {
        let q = p.clamp(self.min, self.max);
        (p - q).length_squared()
    }

    /// Slab test. Returns the entry distance if the ray hits the box within `[0, t_max]`.
    fn ray_entry(&self, origin: Vec3, inv_dir: Vec3, t_max: f32) -> Option<f32> {
        let t0 = (self.min - origin) * inv_dir;
        let t1 = (self.max - origin) * inv_dir;
        let near = t0.min(t1).max_element().max(0.0);
        let far = t0.max(t1).min_element().min(t_max);
        (near <= far).then_some(near)
    }
}

#[derive(Debug, Clone, Copy)]
struct Node {
    bounds: Aabb,
    /// Leaf: index of the first primitive. Interior: index of the left child (right = left + 1).
    start: u32,
    /// Number of primitives for a leaf; zero for interior nodes.
    count: u32,
}

/// A node as exposed by [`Bvh::nodes`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhNode {
    pub min: Vec3,
    pub max: Vec3,
    pub start: u32,
    pub count: u32,
}

/// The result of a closest-hit ray query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// Index of the triangle in the slice the BVH was built from.
    pub triangle: u32,
    pub t: f32,
    /// Barycentric weights for the triangle's vertices (sum to 1).
    pub barycentric: Vec3,
    /// True when the ray hit the counter-clockwise (front) side.
    pub front_facing: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Bvh {
    nodes: Vec<Node>,
    /// Original triangle index for each leaf primitive slot.
    prim_ids: Vec<u32>,
    /// Triangle vertices in leaf order, for cache-friendly traversal.
    prim_tris: Vec<[Vec3; 3]>,
}

const BINS: usize = 16;
const MAX_LEAF: usize = 4;

impl Bvh {
    pub fn build(triangles: &[[Vec3; 3]]) -> Bvh {
        let mut ids: Vec<u32> = (0..triangles.len() as u32).collect();
        let centroids: Vec<Vec3> = triangles
            .iter()
            .map(|t| (t[0] + t[1] + t[2]) / 3.0)
            .collect();
        let bounds: Vec<Aabb> = triangles
            .iter()
            .map(|t| {
                let mut b = Aabb::EMPTY;
                t.iter().for_each(|&p| b.grow(p));
                b
            })
            .collect();

        let mut nodes = vec![Node {
            bounds: Aabb::EMPTY,
            start: 0,
            count: ids.len() as u32,
        }];
        let mut stack = vec![0usize];
        while let Some(ni) = stack.pop() {
            let (start, count) = (nodes[ni].start as usize, nodes[ni].count as usize);
            let range = &mut ids[start..start + count];
            let node_bounds = range
                .iter()
                .fold(Aabb::EMPTY, |b, &i| b.union(bounds[i as usize]));
            nodes[ni].bounds = node_bounds;
            if count <= MAX_LEAF {
                continue;
            }
            let Some((axis, split_pos)) = best_split(range, &centroids, &bounds, node_bounds)
            else {
                continue; // Leaf: splitting does not pay off.
            };
            // Partition primitives by centroid.
            let mut left = 0;
            for i in 0..range.len() {
                if centroids[range[i] as usize][axis] < split_pos {
                    range.swap(i, left);
                    left += 1;
                }
            }
            if left == 0 || left == count {
                continue;
            }
            let child = nodes.len();
            nodes.push(Node {
                bounds: Aabb::EMPTY,
                start: start as u32,
                count: left as u32,
            });
            nodes.push(Node {
                bounds: Aabb::EMPTY,
                start: (start + left) as u32,
                count: (count - left) as u32,
            });
            nodes[ni].start = child as u32;
            nodes[ni].count = 0;
            stack.push(child);
            stack.push(child + 1);
        }

        let prim_tris = ids.iter().map(|&i| triangles[i as usize]).collect();
        Bvh {
            nodes,
            prim_ids: ids,
            prim_tris,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.prim_ids.is_empty()
    }

    /// The nodes in traversal layout, for GPU ports of [`Bvh::intersect`]: node 0 is the root;
    /// an interior node's children are `start` and `start + 1`; a leaf holds primitive slots
    /// `start..start + count`.
    pub fn nodes(&self) -> impl ExactSizeIterator<Item = BvhNode> + '_ {
        self.nodes.iter().map(|n| BvhNode {
            min: n.bounds.min,
            max: n.bounds.max,
            start: n.start,
            count: n.count,
        })
    }

    /// Original triangle index of each primitive slot.
    pub fn prim_ids(&self) -> &[u32] {
        &self.prim_ids
    }

    /// Triangle vertices of each primitive slot.
    pub fn prim_triangles(&self) -> &[[Vec3; 3]] {
        &self.prim_tris
    }

    /// Closest intersection along `origin + t * dir` for `t` in `(0, t_max]`. Both triangle
    /// sides are hit; [`RayHit::front_facing`] reports which.
    pub fn intersect(&self, origin: Vec3, dir: Vec3, t_max: f32) -> Option<RayHit> {
        self.intersect_where(origin, dir, t_max, |_| true)
    }

    /// [`Bvh::intersect`] with the triangles `there` says are there; the ray passes through the
    /// others.
    pub fn intersect_where(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_max: f32,
        there: impl Fn(u32) -> bool,
    ) -> Option<RayHit> {
        if self.is_empty() {
            return None;
        }
        let inv_dir = dir.recip();
        let mut best: Option<RayHit> = None;
        let mut t_best = t_max;
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if node.bounds.ray_entry(origin, inv_dir, t_best).is_none() {
                continue;
            }
            if node.count > 0 {
                let s = node.start as usize;
                for slot in s..s + node.count as usize {
                    if let Some((t, b, front)) = ray_triangle(origin, dir, &self.prim_tris[slot])
                        && t < t_best
                        && there(self.prim_ids[slot])
                    {
                        t_best = t;
                        best = Some(RayHit {
                            triangle: self.prim_ids[slot],
                            t,
                            barycentric: b,
                            front_facing: front,
                        });
                    }
                }
            } else {
                // Visit the nearer child first by pushing it last.
                let (l, r) = (node.start as usize, node.start as usize + 1);
                let tl = self.nodes[l].bounds.ray_entry(origin, inv_dir, t_best);
                let tr = self.nodes[r].bounds.ray_entry(origin, inv_dir, t_best);
                match (tl, tr) {
                    (Some(a), Some(b)) if a <= b => stack.extend([r, l]),
                    (Some(_), Some(_)) => stack.extend([l, r]),
                    (Some(_), None) => stack.push(l),
                    (None, Some(_)) => stack.push(r),
                    (None, None) => {}
                }
            }
        }
        best
    }

    /// Whether anything is hit along `origin + t * dir` for `t` in `(0, t_max]`. Stops at the
    /// first hit, so it is much cheaper than [`Bvh::intersect`] for occlusion rays.
    pub fn occluded(&self, origin: Vec3, dir: Vec3, t_max: f32) -> bool {
        if self.is_empty() {
            return false;
        }
        let inv_dir = dir.recip();
        let mut stack = [0usize; 128];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let node = &self.nodes[stack[top]];
            if node.bounds.ray_entry(origin, inv_dir, t_max).is_none() {
                continue;
            }
            if node.count > 0 {
                let s = node.start as usize;
                for slot in s..s + node.count as usize {
                    if ray_triangle(origin, dir, &self.prim_tris[slot])
                        .is_some_and(|(t, _, _)| t <= t_max)
                    {
                        return true;
                    }
                }
            } else if top + 2 <= stack.len() {
                stack[top] = node.start as usize;
                stack[top + 1] = node.start as usize + 1;
                top += 2;
            } else {
                // Pathologically deep tree: fall back to the general traversal.
                return self.intersect(origin, dir, t_max).is_some();
            }
        }
        false
    }

    /// Calls `f` with the index of every triangle that intersects the sphere.
    pub fn for_each_in_sphere(&self, center: Vec3, radius: f32, mut f: impl FnMut(u32)) {
        if self.is_empty() {
            return;
        }
        let r2 = radius * radius;
        let mut stack = vec![0usize];
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni];
            if node.bounds.distance_squared(center) > r2 {
                continue;
            }
            if node.count > 0 {
                let s = node.start as usize;
                for slot in s..s + node.count as usize {
                    let [a, b, c] = self.prim_tris[slot];
                    if (closest_point_on_triangle(center, a, b, c) - center).length_squared() <= r2
                    {
                        f(self.prim_ids[slot]);
                    }
                }
            } else {
                stack.extend([node.start as usize, node.start as usize + 1]);
            }
        }
    }
}

fn best_split(
    range: &[u32],
    centroids: &[Vec3],
    bounds: &[Aabb],
    node_bounds: Aabb,
) -> Option<(usize, f32)> {
    let mut cb = Aabb::EMPTY;
    range.iter().for_each(|&i| cb.grow(centroids[i as usize]));
    let leaf_cost = range.len() as f32 * node_bounds.surface_area();
    let mut best: Option<(f32, usize, f32)> = None;
    // `axis` selects a vector component, not a slice element.
    #[allow(clippy::needless_range_loop)]
    for axis in 0..3 {
        let (lo, hi) = (cb.min[axis], cb.max[axis]);
        if hi - lo <= f32::EPSILON * lo.abs().max(1.0) {
            continue;
        }
        let scale = BINS as f32 / (hi - lo);
        let mut bin_bounds = [Aabb::EMPTY; BINS];
        let mut bin_count = [0usize; BINS];
        for &i in range {
            let b = (((centroids[i as usize][axis] - lo) * scale) as usize).min(BINS - 1);
            bin_bounds[b] = bin_bounds[b].union(bounds[i as usize]);
            bin_count[b] += 1;
        }
        // Sweep: cost of splitting after bin k.
        let mut right_area = [0.0f32; BINS];
        let mut right_count = [0usize; BINS];
        let (mut acc, mut n) = (Aabb::EMPTY, 0);
        for k in (1..BINS).rev() {
            acc = acc.union(bin_bounds[k]);
            n += bin_count[k];
            right_area[k] = acc.surface_area();
            right_count[k] = n;
        }
        let (mut acc, mut n) = (Aabb::EMPTY, 0);
        for k in 0..BINS - 1 {
            acc = acc.union(bin_bounds[k]);
            n += bin_count[k];
            let cost =
                n as f32 * acc.surface_area() + right_count[k + 1] as f32 * right_area[k + 1];
            if n > 0 && right_count[k + 1] > 0 && best.is_none_or(|(c, _, _)| cost < c) {
                best = Some((cost, axis, lo + (k + 1) as f32 / scale));
            }
        }
    }
    best.filter(|&(cost, _, _)| cost < leaf_cost)
        .map(|(_, axis, pos)| (axis, pos))
}

/// Moller-Trumbore, two-sided. Returns `(t, barycentric, front_facing)`.
pub fn ray_triangle(origin: Vec3, dir: Vec3, tri: &[Vec3; 3]) -> Option<(f32, Vec3, bool)> {
    let [a, b, c] = *tri;
    let e1 = b - a;
    let e2 = c - a;
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let s = origin - a;
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    // det = dot(e1, cross(dir, e2)) = -dot(dir, cross(e1, e2)): positive when the ray opposes the
    // CCW normal.
    (t > 1e-7).then(|| (t, Vec3::new(1.0 - u - v, u, v), det > 0.0))
}

/// Closest point on triangle `abc` to `p` (Ericson, Real-Time Collision Detection section 5.1.5).
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn grid(n: usize) -> Vec<[Vec3; 3]> {
        let mut tris = Vec::new();
        for y in 0..n {
            for x in 0..n {
                let p = |dx: usize, dy: usize| {
                    Vec3::new(
                        (x + dx) as f32,
                        (y + dy) as f32,
                        ((x * 7 + y * 3) % 5) as f32 * 0.1,
                    )
                };
                tris.push([p(0, 0), p(1, 0), p(1, 1)]);
                tris.push([p(0, 0), p(1, 1), p(0, 1)]);
            }
        }
        tris
    }

    fn brute_force(tris: &[[Vec3; 3]], o: Vec3, d: Vec3) -> Option<(u32, f32)> {
        tris.iter()
            .enumerate()
            .filter_map(|(i, t)| ray_triangle(o, d, t).map(|(t, _, _)| (i as u32, t)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    #[test]
    fn front_facing_matches_winding() {
        let tri = [Vec3::ZERO, Vec3::X, Vec3::Y]; // CCW seen from +Z, normal +Z.
        let (_, _, front) = ray_triangle(Vec3::new(0.2, 0.2, 1.0), -Vec3::Z, &tri).expect("hit");
        assert!(front);
        let (_, _, front) = ray_triangle(Vec3::new(0.2, 0.2, -1.0), Vec3::Z, &tri).expect("hit");
        assert!(!front);
    }

    #[test]
    fn occlusion_agrees_with_closest_hit() {
        let tris = grid(10);
        let bvh = Bvh::build(&tris);
        for (o, d) in [
            (Vec3::new(3.3, 4.4, 5.0), -Vec3::Z),
            (Vec3::new(3.3, 4.4, 5.0), Vec3::Z),
            (Vec3::new(-5.0, 4.4, 0.2), Vec3::X),
        ] {
            let hit = bvh.intersect(o, d, f32::INFINITY);
            assert_eq!(bvh.occluded(o, d, f32::INFINITY), hit.is_some());
            if let Some(h) = hit {
                assert!(!bvh.occluded(o, d, h.t * 0.5));
            }
        }
    }

    #[test]
    fn sphere_query_matches_brute_force() {
        let tris = grid(20);
        let bvh = Bvh::build(&tris);
        let (c, r) = (Vec3::new(7.3, 11.1, 0.0), 2.5);
        let mut got = Vec::new();
        bvh.for_each_in_sphere(c, r, |t| got.push(t));
        got.sort_unstable();
        let want: Vec<u32> = (0..tris.len() as u32)
            .filter(|&i| {
                let [a, b, cc] = tris[i as usize];
                (closest_point_on_triangle(c, a, b, cc) - c).length() <= r
            })
            .collect();
        assert_eq!(got, want);
    }

    proptest! {
        #[test]
        fn closest_hit_matches_brute_force(ox in 0.0f32..20.0, oy in 0.0f32..20.0, dx in -0.3f32..0.3, dy in -0.3f32..0.3) {
            let tris = grid(20);
            let bvh = Bvh::build(&tris);
            let o = Vec3::new(ox, oy, 5.0);
            let d = Vec3::new(dx, dy, -1.0).normalize();
            let got = bvh.intersect(o, d, f32::INFINITY).map(|h| h.t);
            let want = brute_force(&tris, o, d).map(|(_, t)| t);
            match (got, want) {
                (Some(a), Some(b)) => prop_assert!((a - b).abs() < 1e-4),
                (None, None) => {}
                other => prop_assert!(false, "mismatch {:?}", other),
            }
        }
    }
}
