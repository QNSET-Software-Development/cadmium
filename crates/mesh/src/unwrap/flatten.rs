//! Laying one island flat: first keeping angles (or simply seen from the front, where it is nearly
//! flat), then as true to its lengths as it can be, without folding over.

use super::solve::{Cholesky, Symmetric, dissect, doubled};
use super::topology::{NONE, Topology, side};
use glam::{DVec2, DVec3};

/// A piece of the surface that becomes one island, with vertices of its own: where it is cut, both
/// sides have theirs.
#[derive(Debug, Clone, Default)]
pub struct Piece {
    pub triangles: Vec<u32>,
    pub corners: Vec<[u32; 3]>,
    pub places: Vec<DVec3>,
    /// Its borders, each a ring of vertices with the piece to the left.
    pub rings: Vec<Vec<u32>>,
    /// Vertices - sides + triangles: 1 for a sheet without holes.
    pub euler: i64,
    /// The sides (triangle here, side) at a border.
    pub border: Vec<(u32, u8)>,
}

/// Working memory that is as large as the whole surface, used again from piece to piece.
#[derive(Debug, Default)]
pub struct Scratch {
    local: Vec<u32>,
}

impl Scratch {
    pub fn new(surface: &Topology) -> Self {
        Scratch {
            local: vec![NONE; surface.len()],
        }
    }
}

impl Piece {
    /// The piece made of `triangles`; `cut` says of a side between two of them that it is a seam.
    pub fn new(
        surface: &Topology,
        triangles: Vec<u32>,
        cut: impl Fn(u32, usize) -> bool,
        scratch: &mut Scratch,
    ) -> Piece {
        for (i, &t) in triangles.iter().enumerate() {
            scratch.local[t as usize] = i as u32;
        }
        let n = triangles.len();
        // Corners that meet across a side without a seam are one vertex.
        let mut same: Vec<u32> = (0..3 * n as u32).collect();
        fn root(same: &mut [u32], mut i: u32) -> u32 {
            while same[i as usize] != i {
                same[i as usize] = same[same[i as usize] as usize];
                i = same[i as usize];
            }
            i
        }
        let mut border = Vec::new();
        let mut inner_sides = 0i64;
        for (i, &t) in triangles.iter().enumerate() {
            for k in 0..3 {
                let across = surface
                    .across(t, k)
                    .map(|(s, j)| (s, scratch.local[s as usize], j))
                    .filter(|&(_, l, _)| l != NONE && !cut(t, k));
                let Some((_, l, j)) = across else {
                    border.push((i as u32, k as u8));
                    continue;
                };
                if (l as usize) < i {
                    continue;
                }
                inner_sides += 1;
                for (p, q) in [(k, (j + 1) % 3), ((k + 1) % 3, j)] {
                    let a = root(&mut same, 3 * i as u32 + p as u32);
                    let b = root(&mut same, 3 * l + q as u32);
                    same[a.max(b) as usize] = a.min(b);
                }
            }
        }
        let mut number = vec![NONE; 3 * n];
        let mut places = Vec::new();
        let mut corners = Vec::with_capacity(n);
        for (i, &t) in triangles.iter().enumerate() {
            let at = surface.corners(t);
            corners.push([0, 1, 2].map(|k| {
                let r = root(&mut same, (3 * i + k) as u32) as usize;
                if number[r] == NONE {
                    number[r] = places.len() as u32;
                    places.push(at[k]);
                }
                number[r]
            }));
        }
        for &t in &triangles {
            scratch.local[t as usize] = NONE;
        }
        // The borders, walked with the piece on the left. (Every vertex at a border has one side
        // that comes and one that goes: corners only touching in a point are apart.)
        let mut next = vec![NONE; places.len()];
        for &(t, k) in &border {
            let (a, b) = side(corners[t as usize], k as usize);
            next[a as usize] = b;
        }
        let mut rings = Vec::new();
        for start in 0..places.len() as u32 {
            let mut ring = Vec::new();
            let mut i = start;
            while next[i as usize] != NONE {
                ring.push(i);
                i = std::mem::replace(&mut next[i as usize], NONE);
            }
            if !ring.is_empty() {
                rings.push(ring);
            }
        }
        let euler = places.len() as i64 - inner_sides - border.len() as i64 + n as i64;
        Piece {
            triangles,
            corners,
            places,
            rings,
            euler,
            border,
        }
    }

    fn sides(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.corners.iter().flat_map(|c| {
            (0..3)
                .map(|k| side(*c, k))
                .filter(|(a, b)| a != b)
                .map(|(a, b)| (a.min(b), a.max(b)))
        })
    }

    /// The order its systems are solved in.
    fn order(&self) -> Vec<u32> {
        let mut sides: Vec<(u32, u32)> = self.sides().collect();
        sides.sort_unstable();
        sides.dedup();
        dissect(&self.places, &sides)
    }

    /// How long ring `k` is.
    pub fn ring_length(&self, k: usize) -> f64 {
        let ring = &self.rings[k];
        (0..ring.len())
            .map(|i| {
                let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
                self.places[a as usize].distance(self.places[b as usize])
            })
            .sum()
    }
}

/// A piece laid flat.
#[derive(Debug, Clone, Default)]
pub struct Flat {
    /// Where each vertex is, in the lengths of the surface.
    pub at: Vec<DVec2>,
    /// How much longer or shorter than on the surface lengths are at most, but for the worst
    /// twentieth of the area, and on average (0.1: by a tenth).
    pub stretch: f64,
    pub mean: f64,
}

/// Why a piece cannot stay in one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fault {
    /// It folds over itself.
    Folds,
    /// Parts of it lie on each other.
    Overlaps,
    /// It is stretched by this much.
    Stretched(f64),
}

/// Triangles as they are by themselves, laid flat, and what holds their corners together.
struct Shapes {
    /// The second and the third corner (the first is at the origin).
    flat: Vec<[DVec2; 2]>,
    /// By side: how much its length counts.
    weight: Vec<[f64; 3]>,
    area: Vec<f64>,
}

impl Shapes {
    fn new(surface: &Topology, piece: &Piece) -> Shapes {
        let mut out = Shapes {
            flat: Vec::with_capacity(piece.corners.len()),
            weight: Vec::with_capacity(piece.corners.len()),
            area: Vec::with_capacity(piece.corners.len()),
        };
        for &t in &piece.triangles {
            let [a, b, c] = surface.corners(t);
            let area = surface.areas[t as usize];
            let l = a.distance(b);
            if area <= 0.0 || l <= 0.0 {
                // Without area: it only keeps its corners about as far apart as they are.
                out.flat
                    .push([DVec2::new(l, 0.0), DVec2::new((c - a).length(), 0.0)]);
                out.weight.push([1e-4; 3]);
                out.area.push(0.0);
                continue;
            }
            let x = (b - a) / l;
            let along = (c - a).dot(x);
            let up = ((c - a) - x * along).length();
            out.flat.push([DVec2::new(l, 0.0), DVec2::new(along, up)]);
            // Side k lies across from corner k + 2: the cotangent of the angle there, kept above
            // nothing (blunt triangles would push where the others pull).
            let cot = |p: DVec3, q: DVec3, r: DVec3| {
                let (u, v) = (q - p, r - p);
                (u.dot(v) / u.cross(v).length().max(1e-300)).clamp(0.02, 50.0)
            };
            out.weight.push([cot(c, a, b), cot(a, b, c), cot(b, c, a)]);
            out.area.push(area);
        }
        out
    }

    /// Where corner `k` of triangle `t` is by itself.
    fn corner(&self, t: usize, k: usize) -> DVec2 {
        match k {
            0 => DVec2::ZERO,
            k => self.flat[t][k - 1],
        }
    }
}

fn twice_area(at: &[DVec2], c: [u32; 3]) -> f64 {
    let [a, b, c] = c.map(|i| at[i as usize]);
    (b - a).perp_dot(c - a)
}

/// Triangles with area that lie the wrong way round.
fn folds(at: &[DVec2], piece: &Piece, shapes: &Shapes) -> usize {
    (0..piece.corners.len())
        .filter(|&t| shapes.area[t] > 0.0 && twice_area(at, piece.corners[t]) <= 0.0)
        .count()
}

/// Seen from the front.
fn projected(surface: &Topology, piece: &Piece) -> Option<Vec<DVec2>> {
    let normal: DVec3 = piece
        .triangles
        .iter()
        .map(|&t| surface.normals[t as usize] * surface.areas[t as usize])
        .sum();
    let normal = normal.try_normalize()?;
    let (mut turned, mut all) = (0.0, 0.0);
    for &t in &piece.triangles {
        let a = surface.areas[t as usize];
        all += a;
        if surface.normals[t as usize].dot(normal) < 0.3 {
            turned += a;
        }
    }
    if turned > 0.004 * all {
        return None;
    }
    let (u, v) = normal.any_orthonormal_pair();
    Some(
        piece
            .places
            .iter()
            .map(|p| DVec2::new(p.dot(u), p.dot(v)))
            .collect(),
    )
}

/// Laid flat with its angles kept (least squares conformal maps).
fn conformal(piece: &Piece, shapes: &Shapes, order: &[u32]) -> Option<Vec<DVec2>> {
    let n = piece.places.len();
    // Two points are held, far from each other, at a border.
    let ends: Vec<u32> = match piece.rings.iter().max_by_key(|r| r.len()) {
        Some(ring) => ring.clone(),
        None => (0..n as u32).collect(),
    };
    let far = |from: u32| {
        let p = piece.places[from as usize];
        ends.iter()
            .copied()
            .max_by(|a, b| {
                let d = |i: u32| piece.places[i as usize].distance_squared(p);
                d(*a).total_cmp(&d(*b)).then(b.cmp(a))
            })
            .unwrap_or(0)
    };
    let a = far(ends[0]);
    let b = far(a);
    let apart = piece.places[a as usize].distance(piece.places[b as usize]);
    if a == b || apart <= 0.0 {
        return None;
    }
    let mut m = Symmetric::new(2 * n);
    let mut heaviest: f64 = 0.0;
    for t in 0..piece.corners.len() {
        let area = shapes.area[t];
        if area <= 0.0 {
            // Its corners stay together.
            for k in 0..3 {
                let (i, j) = side(piece.corners[t], k);
                for d in 0..2 {
                    let (i, j) = (2 * i as usize + d, 2 * j as usize + d);
                    m.add(i, i, 1e-6);
                    m.add(j, j, 1e-6);
                    m.add(i, j, -1e-6);
                }
            }
            continue;
        }
        let x = [0, 1, 2].map(|k| shapes.corner(t, k));
        // The slope of what is 1 at a corner and 0 along the side across from it.
        let g = [0, 1, 2].map(|k| (x[(k + 2) % 3] - x[(k + 1) % 3]).perp() / (2.0 * area));
        let rows = [
            g.map(|g| [-g.y, -g.x]).concat(),
            g.map(|g| [g.x, -g.y]).concat(),
        ];
        let c = piece.corners[t];
        for row in rows {
            for p in 0..6 {
                for q in 0..=p {
                    let v = area * row[p] * row[q];
                    let (i, j) = (2 * c[p / 2] as usize + p % 2, 2 * c[q / 2] as usize + q % 2);
                    // (The same entry from both sides of the diagonal counts twice.)
                    m.add(i, j, if p != q && i == j { 2.0 * v } else { v });
                    heaviest = heaviest.max(v.abs());
                }
            }
        }
    }
    let hold = heaviest * 1e4;
    let mut rhs = vec![0.0; 2 * n];
    for (i, x) in [(a, 0.0), (b, apart)] {
        let i = 2 * i as usize;
        m.add(i, i, hold);
        m.add(i + 1, i + 1, hold);
        rhs[i] = hold * x;
    }
    for i in 0..2 * n {
        m.add(i, i, heaviest * 1e-12);
    }
    let solved = Cholesky::new(&m, doubled(order))?.solve(&rhs);
    let mut at: Vec<DVec2> = solved.chunks(2).map(|c| DVec2::new(c[0], c[1])).collect();
    // As large as it is on the surface.
    let area: f64 = piece.corners.iter().map(|c| twice_area(&at, *c)).sum();
    let wanted: f64 = 2.0 * shapes.area.iter().sum::<f64>();
    if area.abs() <= 0.0 || !area.is_finite() {
        return None;
    }
    let scale = (wanted / area.abs()).sqrt();
    let mirror = if area < 0.0 { -1.0 } else { 1.0 };
    for p in &mut at {
        *p = DVec2::new(p.x, p.y * mirror) * scale;
    }
    Some(at)
}

/// With the borders where they are, every other vertex in the middle of its neighbours: takes out
/// small folds.
fn smoothed(piece: &Piece, at: &[DVec2], order: &[u32]) -> Option<Vec<DVec2>> {
    let n = at.len();
    let mut held = vec![false; n];
    piece
        .rings
        .iter()
        .flatten()
        .for_each(|&i| held[i as usize] = true);
    let mut m = Symmetric::new(n);
    let (mut x, mut y) = (vec![0.0; n], vec![0.0; n]);
    let mut sides: Vec<(u32, u32)> = piece.sides().collect();
    sides.sort_unstable();
    sides.dedup();
    for (a, b) in sides {
        let (a, b) = (a as usize, b as usize);
        let w = 1.0;
        for (i, j) in [(a, b), (b, a)] {
            if held[i] {
                continue;
            }
            m.add(i, i, w);
            if held[j] {
                x[i] += w * at[j].x;
                y[i] += w * at[j].y;
            } else if i > j {
                m.add(i, j, -w);
            }
        }
    }
    for i in 0..n {
        if held[i] {
            m.add(i, i, 1.0);
            (x[i], y[i]) = (at[i].x, at[i].y);
        } else {
            m.add(i, i, 1e-9);
        }
    }
    let f = Cholesky::new(&m, order.to_vec())?;
    let (x, y) = (f.solve(&x), f.solve(&y));
    Some(
        x.into_iter()
            .zip(y)
            .map(|(x, y)| DVec2::new(x, y))
            .collect(),
    )
}

/// The border of a piece without holes laid out as a circle, its sides as long as they are to each
/// other: with every other vertex in the middle of its neighbours nothing can fold, however the
/// surface is crumpled. (What it is stretched by then is for the relaxation to take out.)
fn round(piece: &Piece, shapes: &Shapes) -> Option<Vec<DVec2>> {
    let [ring] = &piece.rings[..] else {
        return None;
    };
    if piece.euler != 1 || ring.len() < 3 {
        return None;
    }
    let radius = (shapes.area.iter().sum::<f64>() / std::f64::consts::PI).sqrt();
    let place = |i: usize| piece.places[ring[i % ring.len()] as usize];
    let long: f64 = (0..ring.len())
        .map(|i| place(i).distance(place(i + 1)))
        .sum();
    // (None so short that its ends would be one.)
    let least = 1e-3 * long / ring.len() as f64;
    let side = |i: usize| place(i).distance(place(i + 1)).max(least);
    let long: f64 = (0..ring.len()).map(side).sum();
    let mut at = vec![DVec2::ZERO; piece.places.len()];
    let mut gone = 0.0;
    for (i, &v) in ring.iter().enumerate() {
        at[v as usize] = DVec2::from_angle(std::f64::consts::TAU * gone / long) * radius;
        gone += side(i);
    }
    Some(at)
}

/// How far of the way from `at` to `to` no triangle folds over.
fn free_way(at: &[DVec2], to: &[DVec2], piece: &Piece, shapes: &Shapes) -> f64 {
    let mut most: f64 = 1.25;
    for (t, c) in piece.corners.iter().enumerate() {
        if shapes.area[t] <= 0.0 {
            continue;
        }
        let [a, b, d] = c.map(|i| at[i as usize]);
        let [p, q, r] = c.map(|i| to[i as usize] - at[i as usize]);
        // Twice the area, along the way: z + y s + x s^2.
        let (e1, e2, d1, d2) = (b - a, d - a, q - p, r - p);
        let z = e1.perp_dot(e2);
        let y = e1.perp_dot(d2) + d1.perp_dot(e2);
        let x = d1.perp_dot(d2);
        let root = if x.abs() < 1e-14 * (y.abs() + z.abs()) {
            if y < 0.0 { -z / y } else { f64::MAX }
        } else {
            let under = y * y - 4.0 * x * z;
            if under < 0.0 {
                f64::MAX
            } else {
                let s = under.sqrt();
                let q = -0.5 * (y + s.copysign(y));
                let (r1, r2) = (q / x, z / q);
                let ahead = |r: f64| if r > 0.0 { r } else { f64::MAX };
                ahead(r1).min(ahead(r2))
            }
        };
        most = most.min(root);
    }
    (0.8 * most).min(1.0)
}

/// What draws vertices to lines while a piece is made true to its lengths.
#[derive(Debug, Clone, Default)]
pub struct Pulls {
    /// Vertex, across (0) or up (1), where to, how strongly (against the weight of its sides).
    pub to: Vec<(u32, u8, f64)>,
}

/// As true to the lengths on the surface as it can be, from `at` on, which must not fold.
/// `areas`: 1 for lengths, 0 for angles only, whatever becomes of the areas.
fn relaxed(
    piece: &Piece,
    shapes: &Shapes,
    order: &[u32],
    mut at: Vec<DVec2>,
    areas: f64,
    pulls: Option<&Pulls>,
) -> Option<Vec<DVec2>> {
    let n = at.len();
    let mut m = Symmetric::new(n);
    let mut heavy = vec![0.0; n];
    for (t, c) in piece.corners.iter().enumerate() {
        for k in 0..3 {
            let (i, j) = side(*c, k);
            let (i, j, w) = (i as usize, j as usize, shapes.weight[t][k]);
            if i == j {
                continue;
            }
            m.add(i, i, w);
            m.add(j, j, w);
            m.add(i, j, -w);
            heavy[i] += w;
            heavy[j] += w;
        }
    }
    let average = heavy.iter().sum::<f64>() / n.max(1) as f64;
    for i in 0..n {
        m.add(i, i, average * 1e-9);
    }
    let factor = |axis: u8| {
        let mut m = m.clone();
        for &(i, a, _) in pulls.iter().flat_map(|p| &p.to) {
            if a == axis {
                m.add(i as usize, i as usize, 30.0 * heavy[i as usize]);
            }
        }
        Cholesky::new(&m, order.to_vec())
    };
    let along = factor(0)?;
    let up = match pulls {
        Some(_) => Some(factor(1)?),
        None => None,
    };
    let size = shapes.area.iter().sum::<f64>().sqrt().max(1e-300);
    for _ in 0..40 {
        let (mut x, mut y) = (vec![0.0; n], vec![0.0; n]);
        for (t, c) in piece.corners.iter().enumerate() {
            // The turn that brings the triangle's own shape nearest to what it is now.
            let (mut a, mut b, mut own) = (0.0, 0.0, 0.0);
            let mut parts = [(0usize, 0usize, 0.0, DVec2::ZERO); 3];
            for (k, part) in parts.iter_mut().enumerate() {
                let (i, j) = side(*c, k);
                let (i, j, w) = (i as usize, j as usize, shapes.weight[t][k]);
                let d = shapes.corner(t, k) - shapes.corner(t, (k + 1) % 3);
                let u = at[i] - at[j];
                a += w * u.dot(d);
                b += w * d.perp_dot(u);
                own += w * d.length_squared();
                *part = (i, j, w, d);
            }
            let long = a.hypot(b);
            let (mut cos, mut sin) = if long > 0.0 {
                (a / long, b / long)
            } else {
                (1.0, 0.0)
            };
            if areas < 1.0 && own > 0.0 && long > 0.0 {
                let scale = (long / own).powf(1.0 - areas);
                cos *= scale;
                sin *= scale;
            }
            for (i, j, w, d) in parts {
                let r = DVec2::new(cos * d.x - sin * d.y, sin * d.x + cos * d.y) * w;
                x[i] += r.x;
                y[i] += r.y;
                x[j] -= r.x;
                y[j] -= r.y;
            }
        }
        for &(i, axis, to) in pulls.iter().flat_map(|p| &p.to) {
            let into = if axis == 0 { &mut x } else { &mut y };
            into[i as usize] += 30.0 * heavy[i as usize] * to;
        }
        let x = along.solve(&x);
        let y = up.as_ref().unwrap_or(&along).solve(&y);
        let mut to: Vec<DVec2> = x
            .into_iter()
            .zip(y)
            .map(|(x, y)| DVec2::new(x, y))
            .collect();
        if pulls.is_none() {
            // (Where it lies does not matter: it stays where it is, so that the way is short.)
            let shift = (at.iter().sum::<DVec2>() - to.iter().sum::<DVec2>()) / n.max(1) as f64;
            to.iter_mut().for_each(|p| *p += shift);
        }
        let way = free_way(&at, &to, piece, shapes);
        let mut moved: f64 = 0.0;
        for (p, q) in at.iter_mut().zip(&to) {
            let d = (*q - *p) * way;
            moved = moved.max(d.length());
            *p += d;
        }
        if !moved.is_finite() {
            return None;
        }
        if moved < 5e-4 * size || way < 1e-3 {
            break;
        }
    }
    Some(at)
}

/// How much `at` is longer or shorter than the surface: but for the worst twentieth, and on average.
fn stretch_of(piece: &Piece, shapes: &Shapes, at: &[DVec2]) -> (f64, f64) {
    let mut all: Vec<(f64, f64)> = Vec::with_capacity(piece.corners.len());
    let (mut flat, mut own) = (0.0, 0.0);
    for (t, c) in piece.corners.iter().enumerate() {
        if shapes.area[t] > 0.0 {
            flat += 0.5 * twice_area(at, *c);
            own += shapes.area[t];
        }
    }
    let scale = (own / flat.max(1e-300)).sqrt();
    for (t, c) in piece.corners.iter().enumerate() {
        let area = shapes.area[t];
        if area <= 0.0 {
            continue;
        }
        let [a, b, d] = c.map(|i| at[i as usize]);
        let (long, short) = stretches(shapes.flat[t], [(b - a) * scale, (d - a) * scale]);
        all.push((long.max(1.0 / short.max(1e-9)) - 1.0, area));
    }
    if all.is_empty() || own <= 0.0 {
        return (0.0, 0.0);
    }
    all.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mean = all.iter().map(|(s, a)| s * a).sum::<f64>() / own;
    let mut seen = 0.0;
    let most = all
        .iter()
        .find(|(_, a)| {
            seen += a;
            seen > 0.05 * own
        })
        .map_or(0.0, |(s, _)| *s);
    (most, mean)
}

/// The most and the least a triangle with the sides `from` (from its first corner) is stretched
/// when they become `to`.
pub fn stretches(from: [DVec2; 2], to: [DVec2; 2]) -> (f64, f64) {
    let det = from[0].perp_dot(from[1]);
    if det.abs() < 1e-300 {
        return (1.0, 1.0);
    }
    // The map's columns.
    let u = (to[0] * from[1].y - to[1] * from[0].y) / det;
    let v = (to[1] * from[0].x - to[0] * from[1].x) / det;
    let (a, b, c) = (u.length_squared(), v.length_squared(), u.dot(v));
    let middle = 0.5 * (a + b);
    let off = (0.25 * (a - b) * (a - b) + c * c).sqrt();
    ((middle + off).sqrt(), (middle - off).max(0.0).sqrt())
}

/// Whether the borders of a flat piece cross themselves or each other.
fn overlaps(piece: &Piece, at: &[DVec2]) -> bool {
    let sides: Vec<(u32, u32)> = piece
        .rings
        .iter()
        .flat_map(|r| (0..r.len()).map(|i| (r[i], r[(i + 1) % r.len()])))
        .collect();
    if sides.len() < 4 {
        return false;
    }
    let (mut lo, mut hi) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
    for (a, _) in &sides {
        lo = lo.min(at[*a as usize]);
        hi = hi.max(at[*a as usize]);
    }
    let across = (hi - lo).max_element().max(1e-300);
    let cells = ((sides.len() as f64).sqrt().ceil() * 2.0).clamp(4.0, 1024.0);
    let cell = across / cells;
    let place = |p: DVec2| ((p - lo) / cell).floor();
    let mut grid: std::collections::HashMap<(i32, i32), Vec<u32>> = Default::default();
    for (k, (a, b)) in sides.iter().enumerate() {
        let (p, q) = (at[*a as usize], at[*b as usize]);
        let steps = (((q - p).abs().max_element() / cell).ceil() * 2.0).max(1.0) as usize;
        let mut last = None;
        for s in 0..=steps {
            let c = place(p.lerp(q, s as f64 / steps as f64));
            let c = (c.x as i32, c.y as i32);
            if last == Some(c) {
                continue;
            }
            last = Some(c);
            // (A side passes near the corners of cells: the ones around take it too.)
            for (x, y) in [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)] {
                let list = grid.entry((c.0 + x, c.1 + y)).or_default();
                if list.last() != Some(&(k as u32)) {
                    list.push(k as u32);
                }
            }
        }
    }
    let turn = |a: DVec2, b: DVec2, c: DVec2| (b - a).perp_dot(c - a);
    let least = 1e-10 * across * across;
    grid.values().any(|list| {
        list.iter().enumerate().any(|(n, &i)| {
            let (a, b) = sides[i as usize];
            let (p, q) = (at[a as usize], at[b as usize]);
            list[n + 1..].iter().any(|&j| {
                let (c, d) = sides[j as usize];
                if i == j || a == c || a == d || b == c || b == d {
                    return false;
                }
                let (r, s) = (at[c as usize], at[d as usize]);
                let (t1, t2) = (turn(p, q, r), turn(p, q, s));
                let (t3, t4) = (turn(r, s, p), turn(r, s, q));
                t1.abs().min(t2.abs()).min(t3.abs()).min(t4.abs()) > least
                    && (t1 > 0.0) != (t2 > 0.0)
                    && (t3 > 0.0) != (t4 > 0.0)
            })
        })
    })
}

/// The curvature of the surface within `piece` (a ball has 4 pi): what no way of laying it flat can
/// do without stretching.
fn curvature(piece: &Piece) -> f64 {
    let mut around = vec![0.0f64; piece.places.len()];
    for c in &piece.corners {
        let p = c.map(|i| piece.places[i as usize]);
        for k in 0..3 {
            let (u, v) = (p[(k + 1) % 3] - p[k], p[(k + 2) % 3] - p[k]);
            around[c[k] as usize] += u.cross(v).length().atan2(u.dot(v));
        }
    }
    piece
        .rings
        .iter()
        .flatten()
        .for_each(|&i| around[i as usize] = std::f64::consts::TAU);
    around
        .iter()
        .map(|a| std::f64::consts::TAU - a)
        .sum::<f64>()
        .abs()
}

/// How much a round cap with `curvature` is stretched when it is laid flat as well as can be.
fn cap_stretch(curvature: f64) -> f64 {
    let r = (1.0 - curvature / std::f64::consts::TAU)
        .clamp(-1.0, 1.0)
        .acos();
    if r > 3.1 {
        return 6.0;
    }
    (r / r.sin().max(1e-9)).max(1.0).sqrt() - 1.0
}

/// Lays `piece` flat. It must not fold, nor lie on itself, nor be stretched by more than `most`.
pub fn flatten(surface: &Topology, piece: &Piece, areas: f64, most: f64) -> Result<Flat, Fault> {
    let shapes = Shapes::new(surface, piece);
    if shapes.area.iter().sum::<f64>() <= 0.0 {
        // Nothing of it can be painted: it is in one point.
        return Ok(Flat {
            at: vec![DVec2::ZERO; piece.places.len()],
            ..Default::default()
        });
    }
    // Too round by far: that is known without solving anything.
    if piece.corners.len() >= 1000 {
        let least = cap_stretch(curvature(piece) / 1.7);
        if least > most {
            return Err(Fault::Stretched(least));
        }
    }
    let order = piece.order();
    let sound =
        |at: &Vec<DVec2>| at.iter().all(|p| p.is_finite()) && folds(at, piece, &shapes) == 0;
    let mut start = projected(surface, piece);
    if start.is_none() && !piece.rings.is_empty() {
        start = conformal(piece, &shapes, &order);
    }
    let start = start.ok_or(Fault::Folds)?;
    let start = if sound(&start) {
        start
    } else if piece.rings.is_empty() {
        return Err(Fault::Folds);
    } else {
        smoothed(piece, &start, &order)
            .filter(sound)
            .or_else(|| smoothed(piece, &round(piece, &shapes)?, &order).filter(sound))
            .ok_or(Fault::Folds)?
    };
    let at = relaxed(piece, &shapes, &order, start, areas, None).ok_or(Fault::Folds)?;
    if !sound(&at) {
        return Err(Fault::Folds);
    }
    let (stretch, mean) = stretch_of(piece, &shapes, &at);
    if stretch > most {
        return Err(Fault::Stretched(stretch));
    }
    if overlaps(piece, &at) {
        return Err(Fault::Overlaps);
    }
    Ok(Flat { at, stretch, mean })
}

/// `flat` with its straight borders made straight along the picture's sides: border sides within
/// `within` radians of going across or up are drawn onto one line with those they go on in. Left as
/// it is where that would stretch it beyond `most`.
pub fn straighten(
    surface: &Topology,
    piece: &Piece,
    flat: &Flat,
    areas: f64,
    within: f64,
    most: f64,
) -> Flat {
    let mut pulls = Pulls::default();
    for ring in &piece.rings {
        let n = ring.len();
        // Which way each side goes: 0 across, 1 up, 2 neither.
        let way = |i: usize| {
            let d = flat.at[ring[(i + 1) % n] as usize] - flat.at[ring[i] as usize];
            let (x, y) = (d.x.abs(), d.y.abs());
            if y <= x * within.tan() {
                0u8
            } else if x <= y * within.tan() {
                1
            } else {
                2
            }
        };
        let ways: Vec<u8> = (0..n).map(way).collect();
        // Begin where a run begins.
        let first = (0..n)
            .find(|&i| ways[i] != ways[(i + n - 1) % n])
            .unwrap_or(0);
        let mut i = 0;
        while i < n {
            let w = ways[(first + i) % n];
            let mut j = i;
            while j < n && ways[(first + j) % n] == w {
                j += 1;
            }
            if w != 2 {
                let run: Vec<u32> = (i..=j).map(|k| ring[(first + k) % n]).collect();
                let of = |p: DVec2| if w == 0 { p.y } else { p.x };
                // Where the line lies: the middle of its sides, by their lengths.
                let (mut sum, mut long) = (0.0, 0.0);
                for s in run.windows(2) {
                    let (p, q) = (flat.at[s[0] as usize], flat.at[s[1] as usize]);
                    let l = p.distance(q);
                    sum += l * 0.5 * (of(p) + of(q));
                    long += l;
                }
                if long > 0.0 {
                    let axis = 1 - w;
                    pulls.to.extend(run.iter().map(|&v| (v, axis, sum / long)));
                }
            }
            i = j;
        }
    }
    if pulls.to.is_empty() {
        return flat.clone();
    }
    let shapes = Shapes::new(surface, piece);
    let order = piece.order();
    let Some(at) = relaxed(piece, &shapes, &order, flat.at.clone(), areas, Some(&pulls)) else {
        return flat.clone();
    };
    let (stretch, mean) = stretch_of(piece, &shapes, &at);
    if !at.iter().all(|p| p.is_finite())
        || folds(&at, piece, &shapes) > 0
        || stretch > most.max(flat.stretch)
        || overlaps(piece, &at)
    {
        return flat.clone();
    }
    Flat { at, stretch, mean }
}
