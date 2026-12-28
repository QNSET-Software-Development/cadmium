//! The edges of a model as one points at them: to mark seams along, one by one, by loops, or the
//! shortest way between two.

use super::topology::{NONE, Topology, side};
use crate::scene::Scene;
use glam::Vec3;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// An edge of an [`EdgeGraph`]: a triangle and which of its sides (3 * triangle + side), of the two
/// it is a side of the one with the lower number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Edge(pub u32);

/// The edges of a scene. Its triangles are numbered as a [`crate::SurfaceMesh`] numbers them, and so
/// are their corners (those of mirrored objects are turned the right way out).
#[derive(Debug)]
pub struct EdgeGraph {
    surface: Topology,
    /// Which edges end at each point. (Not the diagonals of polygons.)
    at: Vec<Vec<Edge>>,
    /// The first triangle of each object.
    first: Vec<u32>,
    mirrored: Vec<bool>,
}

/// Which side of a triangle as the file has it is side `k` of it here.
fn in_file(mirrored: bool, k: usize) -> usize {
    if mirrored { 2 - k } else { k }
}

impl EdgeGraph {
    pub fn new(scene: &Scene, uv_set: usize) -> EdgeGraph {
        let surface = Topology::new(scene, None, uv_set);
        let mut first = Vec::with_capacity(scene.objects.len());
        let mut count = 0;
        for o in &scene.objects {
            first.push(count);
            count += o.triangles.len() as u32;
        }
        let mut graph = EdgeGraph {
            at: vec![Vec::new(); surface.points.len()],
            mirrored: scene
                .objects
                .iter()
                .map(|o| o.world_from_object.determinant() < 0.0)
                .collect(),
            first,
            surface,
        };
        for t in 0..graph.surface.len() as u32 {
            for k in 0..3 {
                if graph.edge(t, k) == Edge(3 * t + k as u32) && graph.counts(t, k) {
                    let (a, b) = side(graph.surface.triangles[t as usize], k);
                    graph.at[a as usize].push(Edge(3 * t + k as u32));
                    graph.at[b as usize].push(Edge(3 * t + k as u32));
                }
            }
        }
        graph
    }

    /// The edge that is side `k` of triangle `t`.
    pub fn edge(&self, t: u32, k: usize) -> Edge {
        let own = Edge(3 * t + k as u32);
        match self.surface.across(t, k) {
            Some((s, j)) => own.min(Edge(3 * s + j as u32)),
            None => own,
        }
    }

    /// Whether side `k` of `t` is one of its polygon's, and not in one point.
    fn counts(&self, t: u32, k: usize) -> bool {
        let (a, b) = side(self.surface.triangles[t as usize], k);
        !self.surface.diagonal[t as usize][k] && a != b
    }

    fn parts(edge: Edge) -> (u32, usize) {
        (edge.0 / 3, (edge.0 % 3) as usize)
    }

    fn points(&self, edge: Edge) -> (u32, u32) {
        let (t, k) = Self::parts(edge);
        side(self.surface.triangles[t as usize], k)
    }

    /// Where the edge ends, in the scene.
    pub fn ends(&self, edge: Edge) -> [Vec3; 2] {
        let (a, b) = self.points(edge);
        [a, b].map(|p| (self.surface.points[p as usize] + self.surface.middle_of_all).as_vec3())
    }

    /// The sides of triangles that are the edge: one, or two that lie on each other.
    pub fn sides(&self, edge: Edge) -> impl Iterator<Item = (u32, usize)> {
        let (t, k) = Self::parts(edge);
        let other = self.surface.across(t, k);
        std::iter::once((t, k)).chain(other)
    }

    /// The edge nearest to the point `weights` of triangle `t`. (`None` in the middle of a polygon
    /// of many triangles, none of whose sides is this one's.)
    pub fn nearest(&self, t: u32, weights: Vec3) -> Option<Edge> {
        if t as usize >= self.surface.len() {
            return None;
        }
        let [a, b, c] = self.surface.corners(t);
        let w = weights.as_dvec3();
        let p = a * w.x + b * w.y + c * w.z;
        let away = |k: usize| {
            let (a, b) = side(self.surface.triangles[t as usize], k);
            let (a, b) = (
                self.surface.points[a as usize],
                self.surface.points[b as usize],
            );
            let along = (b - a) / (b - a).length_squared().max(1e-300);
            let at = (p - a).dot(along).clamp(0.0, 1.0);
            p.distance(a + (b - a) * at)
        };
        (0..3)
            .filter(|&k| self.counts(t, k))
            .min_by(|&i, &j| away(i).total_cmp(&away(j)))
            .map(|k| self.edge(t, k))
    }

    /// The edges that go on from `edge` on both sides, as long as one does: from a sharp edge to
    /// the next one, elsewhere straight on along the surface, however that bends.
    pub fn loop_of(&self, edge: Edge) -> Vec<Edge> {
        let mut out = vec![edge];
        let (a, b) = self.points(edge);
        for start in [a, b] {
            let (mut now, mut point) = (edge, start);
            while let Some(next) = self.onwards(now, point) {
                if out.contains(&next) || out.len() > 20_000 {
                    break;
                }
                out.push(next);
                let (p, q) = self.points(next);
                point = if p == point { q } else { p };
                now = next;
            }
        }
        out
    }

    fn sharpness(&self, edge: Edge) -> f32 {
        let (t, k) = Self::parts(edge);
        self.surface.bends[t as usize][k]
    }

    fn onwards(&self, from: Edge, point: u32) -> Option<Edge> {
        const SHARP: f32 = 30.0 * std::f32::consts::PI / 180.0;
        let away = |e: Edge| {
            let (p, q) = self.points(e);
            let other = if p == point { q } else { p };
            (self.surface.points[other as usize] - self.surface.points[point as usize])
                .normalize_or_zero()
        };
        let back = away(from);
        let straightest = |some: Vec<Edge>, most: f64| {
            let all = some.into_iter().map(|e| (away(e).dot(back), e));
            let best = all.min_by(|a, b| a.0.total_cmp(&b.0))?;
            (best.0 < most).then_some(best.1)
        };
        let others = || {
            self.at[point as usize]
                .iter()
                .copied()
                .filter(|e| *e != from)
        };
        if self.sharpness(from) >= SHARP {
            let sharp: Vec<Edge> = others().filter(|e| self.sharpness(*e) >= SHARP).collect();
            // (Where there is one alone it may turn more: round the rim of a coarse cylinder.)
            let most = if sharp.len() == 1 { -0.25 } else { -0.766 };
            return straightest(sharp, most);
        }
        let Some((round, whole)) = self.round(from, point) else {
            // (At a border.)
            return straightest(others().collect(), -0.766);
        };
        if round.len() == 3 {
            return Some(round[1].0);
        }
        let off = |angle: f64| (angle - 0.5 * whole).abs();
        let best = round.iter().min_by(|a, b| off(a.1).total_cmp(&off(b.1)))?;
        (off(best.1) < 0.12 * whole).then_some(best.0)
    }

    /// The edges round `point` in their order, from `from` on: each with how far round it is, and how
    /// far it is all the way. (`None`: the surface ends there.)
    fn round(&self, from: Edge, point: u32) -> Option<(Vec<(Edge, f64)>, f64)> {
        let (mut t, mut k) = Self::parts(from);
        let (mut out, mut angle) = (Vec::new(), 0.0);
        for _ in 0..1000 {
            let tri = self.surface.triangles[t as usize];
            let ends = |j: usize| {
                let (p, q) = side(tri, j);
                p == point || q == point
            };
            let j = (0..3).find(|&j| j != k && ends(j))?;
            let corner = (0..3).find(|&c| tri[c] == point)?;
            let c = self.surface.corners(t);
            let (a, b) = (
                c[(corner + 1) % 3] - c[corner],
                c[(corner + 2) % 3] - c[corner],
            );
            angle += a.angle_between(b);
            let edge = self.edge(t, j);
            if edge == from {
                return Some((out, angle));
            }
            if self.counts(t, j) {
                out.push((edge, angle));
            }
            (t, k) = self.surface.across(t, j)?;
        }
        None
    }

    /// The shortest way from `from` to `to` along edges, with both of them.
    pub fn path(&self, from: Edge, to: Edge) -> Vec<Edge> {
        if from == to {
            return vec![from];
        }
        let (a, b) = self.points(from);
        let (goal_a, goal_b) = self.points(to);
        let mut far: HashMap<u32, (f64, Option<Edge>)> = HashMap::new();
        let mut open = BinaryHeap::new();
        for p in [a, b] {
            far.insert(p, (0.0, None));
            open.push((Reverse(0f64.to_bits()), p));
        }
        let mut end = None;
        while let Some((Reverse(d), p)) = open.pop() {
            let d = f64::from_bits(d);
            if d > far.get(&p).map_or(f64::MAX, |f| f.0) {
                continue;
            }
            if p == goal_a || p == goal_b {
                end = Some(p);
                break;
            }
            for &e in &self.at[p as usize] {
                let (x, y) = self.points(e);
                let q = if x == p { y } else { x };
                let step =
                    self.surface.points[x as usize].distance(self.surface.points[y as usize]);
                let to = d + step;
                if to < far.get(&q).map_or(f64::MAX, |f| f.0) {
                    far.insert(q, (to, Some(e)));
                    open.push((Reverse(to.to_bits()), q));
                }
            }
        }
        let Some(mut p) = end else {
            // (On another part of the model.)
            return vec![to];
        };
        let mut out = vec![to];
        while let Some(&(_, Some(e))) = far.get(&p) {
            out.push(e);
            let (x, y) = self.points(e);
            p = if x == p { y } else { x };
        }
        out.push(from);
        out.sort_unstable();
        out.dedup();
        out
    }

    fn all(&self) -> impl Iterator<Item = Edge> {
        let count = self.surface.len() as u32;
        (0..count)
            .flat_map(|t| (0..3).map(move |k| (t, k)))
            .filter_map(|(t, k)| {
                let own = Edge(3 * t + k as u32);
                (self.counts(t, k) && self.edge(t, k) == own).then_some(own)
            })
    }

    /// The edges that bend by at least `degrees`.
    pub fn sharp(&self, degrees: f32) -> Vec<Edge> {
        self.all()
            .filter(|&e| {
                let (t, k) = Self::parts(e);
                self.surface.bends[t as usize][k] >= degrees.to_radians()
            })
            .collect()
    }

    /// The edges UV islands end at, where the surface goes on.
    pub fn island_borders(&self) -> Vec<Edge> {
        let uv = |t: u32, k: usize| self.surface.uvs[t as usize].map(|c| c[k % 3]);
        let same = |a: Option<glam::Vec2>, b: Option<glam::Vec2>| match (a, b) {
            (Some(a), Some(b)) => (a - b).abs().max_element() < 1e-6,
            _ => a.is_none() && b.is_none(),
        };
        self.all()
            .filter(|&e| {
                let (t, k) = Self::parts(e);
                self.surface.across(t, k).is_some_and(|(s, j)| {
                    !(same(uv(t, k), uv(s, j + 1)) && same(uv(t, k + 1), uv(s, j)))
                })
            })
            .collect()
    }

    /// The edge as projects keep it: an object, and one of its triangles' sides as the file has them.
    pub fn mark(&self, edge: Edge) -> (usize, u32) {
        let (t, k) = Self::parts(edge);
        let object = self.surface.source[t as usize].0 as usize;
        let side = in_file(self.mirrored[object], k) as u32;
        (object, 3 * (t - self.first[object]) + side)
    }

    /// The edge that is `side` of `object` (see [`EdgeGraph::mark`]).
    pub fn marked(&self, object: usize, side: u32) -> Option<Edge> {
        let t = self.first.get(object)? + side / 3;
        let within = self.surface.source.get(t as usize)?.0 as usize == object;
        let k = in_file(self.mirrored[object], (side % 3) as usize);
        (within && self.surface.beside[t as usize][k] != NONE).then(|| self.edge(t, k))
    }

    /// Whether something is on the other side of the edge: a seam along a border cuts nothing.
    pub fn divides(&self, edge: Edge) -> bool {
        let (t, k) = Self::parts(edge);
        self.surface.beside[t as usize][k] != NONE
    }
}

/// The scene's marked seams, on the sides of a topology of (some of) its triangles.
pub(super) fn marked_sides(scene: &Scene, surface: &Topology) -> Vec<[bool; 3]> {
    let mut out = vec![[false; 3]; surface.len()];
    if scene.seams.is_empty() {
        return out;
    }
    for t in 0..surface.len() {
        let (object, triangle) = surface.source[t];
        let Some(sides) = scene.seams.get(&(object as usize)) else {
            continue;
        };
        let mirrored = scene.objects[object as usize]
            .world_from_object
            .determinant()
            < 0.0;
        for k in 0..3 {
            if sides.contains(&(3 * triangle + in_file(mirrored, k) as u32)) {
                out[t][k] = true;
                if let Some((s, j)) = surface.across(t as u32, k) {
                    out[s as usize][j] = true;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    #[test]
    fn edges_are_found_by_where_one_points_and_followed_round() {
        let scene = fixtures::cube(4);
        let graph = EdgeGraph::new(&scene, 0);
        // Beside a side of a triangle, that side: never the diagonal of its square.
        for t in 0..scene.triangle_count() as u32 {
            for w in [
                Vec3::new(0.48, 0.48, 0.04),
                Vec3::new(0.04, 0.48, 0.48),
                Vec3::new(0.48, 0.04, 0.48),
            ] {
                let e = graph.nearest(t, w).expect("a side");
                let (t, k) = EdgeGraph::parts(e);
                assert!(!graph.surface.diagonal[t as usize][k]);
            }
        }
        // Along a sharp edge of the cube, a loop is what goes on straight: four of them.
        let sharp = graph.sharp(60.0);
        assert_eq!(sharp.len(), 12 * 4);
        // In the middle of a side it goes all the way round the cube.
        let flat = graph.all().find(|e| {
            let [a, b] = graph.ends(*e);
            let middle = (a + b) * 0.5;
            !sharp.contains(e) && [a, b].iter().all(|p| p.x.abs() < 1e-5) && middle.y.abs() < 0.3
        });
        let round = graph.loop_of(flat.expect("an edge in the middle"));
        assert_eq!(round.len(), 16);
        assert!(
            round
                .iter()
                .all(|e| graph.ends(*e).iter().all(|p| p.x.abs() < 1e-5))
        );
        // The way between two is no longer than it has to be.
        let way = graph.path(round[0], round[3]);
        assert!(way.len() <= 6 && way.contains(&round[0]) && way.contains(&round[3]));
    }

    #[test]
    fn marks_are_of_the_files_triangles_in_mirrored_objects_too() {
        let mut scene = fixtures::cube(2);
        for mirrored in [false, true] {
            if mirrored {
                scene.objects[0].world_from_object =
                    glam::Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
            }
            let graph = EdgeGraph::new(&scene, 0);
            for e in graph.all() {
                let (object, side) = graph.mark(e);
                assert_eq!(graph.marked(object, side), Some(e));
                // It is between the same points in the file.
                let o = &scene.objects[object];
                let t = o.triangles[(side / 3) as usize];
                let (a, b) = (t[(side % 3) as usize], t[(side as usize + 1) % 3]);
                let at = |i: u32| {
                    o.world_from_object
                        .transform_point3(o.positions[i as usize])
                };
                let [p, q] = graph.ends(e);
                let (a, b) = (at(a), at(b));
                assert!(
                    (a.distance(p) + b.distance(q)).min(a.distance(q) + b.distance(p)) < 1e-5,
                    "{mirrored}"
                );
            }
        }
        assert_eq!(EdgeGraph::new(&scene, 0).marked(0, 1_000_000), None);
    }
}
