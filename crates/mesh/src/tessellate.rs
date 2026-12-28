//! A finer copy of a mesh, for showing painted height as shape: its triangles are split until
//! their sides are short, and each place of it knows where to read the height that moves it.
//!
//! It stays closed however it is moved. Vertices at one place (along a UV seam, a hard edge, between
//! two materials) move together: by the mean of the heights read at each of them, along one common
//! direction. Whether a side is split depends on where it ends alone, so both triangles at it agree.

use crate::SurfaceMesh;
use glam::{Vec2, Vec3, Vec4};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

/// Heights read for one place at most (at the pole of a sphere many vertices meet).
pub const MAX_READS: usize = 32;
/// Times triangles are halved, at most.
const MAX_LEVELS: usize = 32;
/// How much further a sharp corner moves than the faces at it, at most.
const MAX_MITER: f32 = 2.0;

/// Where a place's height is read: in the texture of `material`, at `uv`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Read {
    pub uv: Vec2,
    pub material: u32,
}

/// A finer copy of a [`SurfaceMesh`] (see the module).
#[derive(Debug, Clone)]
pub struct FineMesh {
    /// The finer mesh, not moved.
    pub surface: SurfaceMesh,
    /// The triangle of the first mesh each one is of.
    pub from: Vec<u32>,
    /// For each side of a triangle (that across from corner `k`) the side of the first mesh's
    /// triangle it lies on, or 3.
    pub sides: Vec<[u8; 3]>,
    /// The place of each vertex.
    pub place: Vec<u32>,
    /// Where each place is, and which way a height of 1 moves it (longer than 1 at sharp corners,
    /// so that the faces there move as far as elsewhere).
    pub at: Vec<Vec3>,
    pub toward: Vec<Vec3>,
    /// The heights of place `p` are read at `reads[first[p]..first[p + 1]]`.
    pub first: Vec<u32>,
    pub reads: Vec<Read>,
}

/// Quick hashing of small integers.
#[derive(Default)]
struct Mix(u64);

impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u32(&mut self, v: u32) {
        self.write_u64(u64::from(v));
    }

    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(23) ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

type Map<K, V> = HashMap<K, V, BuildHasherDefault<Mix>>;

fn pair(a: u32, b: u32) -> u64 {
    (u64::from(a.min(b)) << 32) | u64::from(a.max(b))
}

#[derive(Clone, Copy)]
struct Tri {
    v: [u32; 3],
    from: u32,
    sides: [u8; 3],
    tangents: [Vec4; 3],
}

impl FineMesh {
    /// Splits the triangles of the materials `wanted` says so of until there are about `budget`
    /// triangles in all. (Others are split where they touch those.)
    pub fn new(mesh: &SurfaceMesh, wanted: impl Fn(u32) -> bool, budget: usize) -> FineMesh {
        let mut out = mesh.clone();
        let (lo, hi) = mesh.bounds();
        let grid = 1.0 / ((hi - lo).max_element().max(1e-6) * 1e-6);
        let mut found: Map<(i64, i64, i64), u32> = Map::default();
        let mut at: Vec<Vec3> = Vec::new();
        let mut place: Vec<u32> = mesh
            .positions
            .iter()
            .map(|p| {
                let q = ((*p - lo) * grid).round();
                *found
                    .entry((q.x as i64, q.y as i64, q.z as i64))
                    .or_insert_with(|| {
                        at.push(*p);
                        at.len() as u32 - 1
                    })
            })
            .collect();
        drop(found);
        let wanted: Vec<bool> = {
            let most = mesh.triangle_material.iter().max().map_or(0, |m| m + 1);
            let by: Vec<bool> = (0..most).map(wanted).collect();
            let of = |m: &u32| by[*m as usize];
            mesh.triangle_material.iter().map(of).collect()
        };
        let mut tris: Vec<Tri> = (0..mesh.triangles.len())
            .map(|t| Tri {
                v: mesh.triangles[t],
                from: t as u32,
                sides: [0, 1, 2],
                tangents: mesh
                    .tangents
                    .get(t)
                    .copied()
                    .unwrap_or([Vec4::new(1.0, 0.0, 0.0, 1.0); 3]),
            })
            .collect();
        let longest = side_for(mesh, &wanted, budget);
        for _ in 0..MAX_LEVELS {
            // (The estimate is never this far off; memory is not to run out if it were.)
            if tris.len() > budget.saturating_mul(4) {
                break;
            }
            // The sides to be halved, by the places they join.
            let mut halved: Map<u64, u32> = Map::default();
            for t in tris.iter().filter(|t| wanted[t.from as usize]) {
                // (Each triangle's longest side alone: thin ones stay few and get no thinner.)
                let p = t.v.map(|v| place[v as usize]);
                let long = |k: usize| {
                    let (a, b) = (p[(k + 1) % 3], p[(k + 2) % 3]);
                    at[a as usize].distance(at[b as usize])
                };
                let k = (0..3).max_by(|&a, &b| long(a).total_cmp(&long(b)));
                if let Some(k) = k.filter(|&k| long(k) > longest) {
                    let side = pair(p[(k + 1) % 3], p[(k + 2) % 3]);
                    halved.entry(side).or_insert(u32::MAX);
                }
            }
            if halved.is_empty() {
                break;
            }
            let mut middles: Map<u64, u32> = Map::default();
            let mut middle = |a: u32, b: u32| -> Option<u32> {
                let (pa, pb) = (place[a as usize], place[b as usize]);
                let p = halved.get_mut(&pair(pa, pb))?;
                if *p == u32::MAX {
                    *p = at.len() as u32;
                    at.push((at[pa as usize] + at[pb as usize]) * 0.5);
                }
                Some(*middles.entry(pair(a, b)).or_insert_with(|| {
                    let (i, j) = (a as usize, b as usize);
                    place.push(*p);
                    out.positions.push(at[*p as usize]);
                    let n = out.normals[i] + out.normals[j];
                    let n = n.normalize_or(out.normals[i]);
                    out.normals.push(n);
                    let uv = (out.uvs[i] + out.uvs[j]) * 0.5;
                    out.uvs.push(uv);
                    out.positions.len() as u32 - 1
                }))
            };
            let mut next = Vec::with_capacity(tris.len() * 3);
            for t in &tris {
                // (`m[k]`: the middle of the side across from corner `k`.)
                let m: [Option<u32>; 3] =
                    std::array::from_fn(|k| middle(t.v[(k + 1) % 3], t.v[(k + 2) % 3]));
                split(t, m, &mut next);
            }
            tris = next;
        }

        out.triangles = tris.iter().map(|t| t.v).collect();
        out.tangents = tris.iter().map(|t| t.tangents).collect();
        let from: Vec<u32> = tris.iter().map(|t| t.from).collect();
        let of = |v: &Vec<u32>| -> Vec<u32> {
            let get = |&t: &u32| v.get(t as usize).copied().unwrap_or_default();
            from.iter().map(get).collect()
        };
        out.triangle_object = of(&mesh.triangle_object);
        out.triangle_material = of(&mesh.triangle_material);
        out.triangle_face = of(&mesh.triangle_face);
        out.triangle_tile = of(&mesh.triangle_tile);
        out.authored_uvs = Vec::new();
        let sides = tris.iter().map(|t| t.sides).collect();
        let toward = directions(&out, &place, at.len());
        let (first, reads) = reads(&out, &place, at.len());
        FineMesh {
            surface: out,
            from,
            sides,
            place,
            at,
            toward,
            first,
            reads,
        }
    }

    /// Where the places are when heights move them: `height` says how high the surface is (in the
    /// mesh's units) in a material's texture.
    pub fn moved(&self, height: impl Fn(Read) -> f32) -> Vec<Vec3> {
        (0..self.at.len())
            .map(|p| {
                let reads = &self.reads[self.first[p] as usize..self.first[p + 1] as usize];
                let sum: f32 = reads.iter().map(|r| height(*r)).sum();
                self.at[p] + self.toward[p] * (sum / reads.len().max(1) as f32)
            })
            .collect()
    }

    /// The finer mesh with its places at `at`.
    pub fn placed(&self, at: &[Vec3]) -> SurfaceMesh {
        let mut out = self.surface.clone();
        for (v, p) in out.positions.iter_mut().zip(&self.place) {
            *v = at[*p as usize];
        }
        out
    }
}

/// How long sides may be for `mesh` to have about `budget` triangles once those longer were halved.
fn side_for(mesh: &SurfaceMesh, wanted: &[bool], budget: usize) -> f32 {
    // The longest side and the area of each.
    let sides: Vec<(f32, f32)> = (0..mesh.triangles.len())
        .filter(|&t| wanted[t])
        .map(|t| {
            let [a, b, c] = mesh.triangles[t].map(|i| mesh.positions[i as usize]);
            let long = a.distance(b).max(b.distance(c)).max(c.distance(a));
            (long, (b - a).cross(c - a).length() * 0.5)
        })
        .collect();
    let others = (mesh.triangles.len() - sides.len()) as f64;
    // (Fat triangles become as many as fit into them, thin ones as many as are as long.)
    let pieces = |longest: f32| -> f64 {
        let of = |&(long, area): &(f32, f32)| {
            if long <= longest {
                1.0
            } else {
                f64::from(5.0 * area / (longest * longest) + 1.5 * long / longest).max(2.0)
            }
        };
        sides.iter().map(of).sum::<f64>() + others
    };
    let mut high = sides.iter().map(|s| s.0).fold(1e-9, f32::max);
    let mut low = high * 1e-5;
    for _ in 0..24 {
        let middle = (low * high).sqrt();
        if pieces(middle) > budget as f64 {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// The triangles `t` becomes with the middles `m` of its sides.
fn split(t: &Tri, m: [Option<u32>; 3], out: &mut Vec<Tri>) {
    const IN: u8 = 3;
    let mean = |i: usize, j: usize| {
        let (a, b) = (t.tangents[i], t.tangents[j]);
        let d = (a.truncate() + b.truncate()).normalize_or(a.truncate());
        d.extend(a.w)
    };
    let mut push = |v: [u32; 3], sides: [u8; 3], tangents: [Vec4; 3]| {
        out.push(Tri {
            v,
            from: t.from,
            sides,
            tangents,
        });
    };
    let (v, s, g) = (t.v, t.sides, t.tangents);
    match m.iter().flatten().count() {
        0 => push(v, s, g),
        3 => {
            let [ma, mb, mc] = m.map(|m| m.unwrap_or(0));
            // (Across from a: between b and c.)
            let (ga, gb, gc) = (mean(1, 2), mean(2, 0), mean(0, 1));
            push([v[0], mc, mb], [IN, s[1], s[2]], [g[0], gc, gb]);
            push([mc, v[1], ma], [s[0], IN, s[2]], [gc, g[1], ga]);
            push([mb, ma, v[2]], [s[0], s[1], IN], [gb, ga, g[2]]);
            push([ma, mb, mc], [IN; 3], [ga, gb, gc]);
        }
        1 => {
            let k = m.iter().position(Option::is_some).unwrap_or(0);
            let (a, b, c) = (k, (k + 1) % 3, (k + 2) % 3);
            let mid = m[k].unwrap_or(0);
            let gm = mean(b, c);
            push([v[a], v[b], mid], [s[a], IN, s[c]], [g[a], g[b], gm]);
            push([v[a], mid, v[c]], [s[a], s[b], IN], [g[a], gm, g[c]]);
        }
        _ => {
            // The side across from corner `k` stays whole.
            let k = m.iter().position(Option::is_none).unwrap_or(0);
            let (a, b, c) = (k, (k + 1) % 3, (k + 2) % 3);
            let (ca, ab) = (m[b].unwrap_or(0), m[c].unwrap_or(0));
            let (gca, gab) = (mean(c, a), mean(a, b));
            push([v[a], ab, ca], [IN, s[b], s[c]], [g[a], gab, gca]);
            push([ab, v[b], v[c]], [s[a], IN, s[c]], [gab, g[b], g[c]]);
            push([ab, v[c], ca], [s[b], IN, IN], [gab, g[c], gca]);
        }
    }
}

/// Which way each place moves: the mean of its vertices' normals, longer where they part.
fn directions(mesh: &SurfaceMesh, place: &[u32], places: usize) -> Vec<Vec3> {
    let mut sum = vec![Vec3::ZERO; places];
    for (n, &p) in mesh.normals.iter().zip(place) {
        sum[p as usize] += *n;
    }
    for s in &mut sum {
        *s = s.normalize_or_zero();
    }
    let mut least = vec![1.0f32; places];
    for (n, &p) in mesh.normals.iter().zip(place) {
        let l = &mut least[p as usize];
        *l = l.min(n.dot(sum[p as usize]));
    }
    sum.iter()
        .zip(&least)
        .map(|(n, l)| *n / l.max(1.0 / MAX_MITER))
        .collect()
}

/// Where the height of each place is read: once for each vertex and material at it.
fn reads(mesh: &SurfaceMesh, place: &[u32], places: usize) -> (Vec<u32>, Vec<Read>) {
    let mut material = vec![u32::MAX; mesh.positions.len()];
    // (A vertex of two materials is read in both.)
    let mut more: Vec<(u32, u32)> = Vec::new();
    for (tri, &m) in mesh.triangles.iter().zip(&mesh.triangle_material) {
        for &v in tri {
            let first = &mut material[v as usize];
            if *first == u32::MAX {
                *first = m;
            } else if *first != m {
                more.push((v, m));
            }
        }
    }
    more.sort_unstable();
    more.dedup();
    let all = || {
        let one = material.iter().enumerate();
        one.filter(|(_, m)| **m != u32::MAX)
            .map(|(v, &m)| (v as u32, m))
            .chain(more.iter().copied())
    };
    let mut first = vec![0u32; places + 1];
    for (v, _) in all() {
        let n = &mut first[place[v as usize] as usize + 1];
        *n = (*n + 1).min(MAX_READS as u32);
    }
    for p in 0..places {
        first[p + 1] += first[p];
    }
    let mut next = first.clone();
    let mut reads = vec![
        Read {
            uv: Vec2::ZERO,
            material: 0
        };
        first[places] as usize
    ];
    for (v, material) in all() {
        let p = place[v as usize] as usize;
        if next[p] < first[p + 1] {
            reads[next[p] as usize] = Read {
                uv: mesh.uvs[v as usize],
                material,
            };
            next[p] += 1;
        }
    }
    (first, reads)
}

/// Heights of a texture, read between its texels as graphics cards do.
#[derive(Debug, Clone)]
pub struct HeightMap {
    pub width: u32,
    pub height: u32,
    pub values: Arc<Vec<f32>>,
    /// The texture repeats beyond the square.
    pub repeat: bool,
}

impl HeightMap {
    pub fn read(&self, uv: Vec2) -> f32 {
        let (w, h) = (self.width as i32, self.height as i32);
        let uv = if self.repeat {
            uv - uv.floor()
        } else {
            uv.clamp(Vec2::ZERO, Vec2::ONE)
        };
        let (x, y) = (uv.x * w as f32 - 0.5, uv.y * h as f32 - 0.5);
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let at = |dx: i32, dy: i32| {
            let (x, y) = (x.floor() as i32 + dx, y.floor() as i32 + dy);
            let (x, y) = match self.repeat {
                true => (x.rem_euclid(w), y.rem_euclid(h)),
                false => (x.clamp(0, w - 1), y.clamp(0, h - 1)),
            };
            self.values[(y * w + x) as usize]
        };
        let row = |dy| at(0, dy) * (1.0 - fx) + at(1, dy) * fx;
        row(0) * (1.0 - fy) + row(1) * fy
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    /// How often each side (by its places, in order) is there.
    fn directed(f: &FineMesh) -> HashMap<(u32, u32), i32> {
        let mut n = HashMap::new();
        for t in &f.surface.triangles {
            let p = t.map(|v| f.place[v as usize]);
            for k in 0..3 {
                *n.entry((p[k], p[(k + 1) % 3])).or_insert(0) += 1;
            }
        }
        n
    }

    fn area(m: &SurfaceMesh) -> f32 {
        m.triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| m.positions[i as usize]);
                (b - a).cross(c - a).length() * 0.5
            })
            .sum()
    }

    #[test]
    fn a_finer_mesh_is_the_same_and_closed() {
        for (name, closed) in [
            ("cube", true),
            ("uv_sphere", true),
            ("material_ball", false),
            ("udim_plane", false),
            ("split_seam_plane", false),
        ] {
            let scene = fixtures::by_name(name).expect("a fixture");
            let mesh = SurfaceMesh::from_scene(&scene, 0).expect("uv set");
            let f = FineMesh::new(&mesh, |_| true, 40_000);
            let n = f.surface.triangles.len();
            assert!((12_000..80_000).contains(&n), "{name}: {n} triangles");
            assert!(
                (area(&f.surface) / area(&mesh) - 1.0).abs() < 1e-3,
                "{name}"
            );
            let sides = directed(&f);
            // Each side has its other half, as often as in the first mesh.
            let open = sides
                .iter()
                .filter(|((a, b), n)| a != b && sides.get(&(*b, *a)) != Some(n))
                .count();
            if closed {
                assert_eq!(open, 0, "{name} has {open} open sides");
            }
            for (t, &from) in f.from.iter().enumerate() {
                // Each triangle lies in the one it is of, faces as it does, and its sides on that
                // one's are said right.
                let first = mesh.triangle_positions(from);
                let fine = f.surface.triangle_positions(t as u32);
                let normal = |t: [Vec3; 3]| (t[1] - t[0]).cross(t[2] - t[0]);
                let n = normal(first);
                if n.length() < 1e-9 {
                    continue;
                }
                assert!(normal(fine).dot(n) > 0.0, "{name}: triangle {t} is turned");
                for k in 0..3 {
                    let on = |s: usize, p: Vec3| {
                        let (a, b) = (first[(s + 1) % 3], first[(s + 2) % 3]);
                        (p - a).cross(b - a).length() / (b - a).length() < 1e-4
                    };
                    let (a, b) = (fine[(k + 1) % 3], fine[(k + 2) % 3]);
                    match f.sides[t][k] {
                        3 => assert!((0..3).all(|s| !(on(s, a) && on(s, b))), "{name} {t} {k}"),
                        s => assert!(on(s.into(), a) && on(s.into(), b), "{name} {t} {k}"),
                    }
                }
            }
            let longest = f.surface.triangles.iter().flat_map(|t| {
                let p = t.map(|i| f.surface.positions[i as usize]);
                [
                    p[0].distance(p[1]),
                    p[1].distance(p[2]),
                    p[2].distance(p[0]),
                ]
            });
            let longest = longest.fold(0.0, f32::max);
            let mean = (area(&mesh) / 40_000.0).sqrt();
            assert!(longest < 6.0 * mean, "{name}: {longest} beside {mean}");
        }
    }

    #[test]
    fn it_moves_as_one_and_evenly() {
        // A cube one of whose faces' textures say something else at its seams stays closed, and one
        // height all over makes a larger cube.
        let scene = fixtures::by_name("cube").expect("a fixture");
        let mesh = SurfaceMesh::from_scene(&scene, 0).expect("uv set");
        let f = FineMesh::new(&mesh, |_| true, 5_000);
        let (lo, hi) = mesh.bounds();
        let grown = f.placed(&f.moved(|_| 0.1));
        for p in &grown.positions {
            // (On the surface of the larger one.)
            let d = (*p - (lo + hi) * 0.5).abs() - (hi - lo) * 0.5 - Vec3::splat(0.1);
            assert!(d.max_element().abs() < 1e-4, "{p}");
        }
        let odd = f.moved(|r| (r.uv.x * 40.0).sin() * 0.05 + r.material as f32 * 0.03);
        let moved = f.placed(&odd);
        for (v, &p) in f.place.iter().enumerate() {
            assert_eq!(moved.positions[v], odd[p as usize]);
        }
        assert!(f.reads.iter().any(|r| r.material == 1));
        assert!(
            f.first
                .windows(2)
                .all(|w| w[1] > w[0] && w[1] - w[0] <= MAX_READS as u32)
        );
    }

    #[test]
    fn only_what_is_wanted_is_split() {
        let scene = fixtures::by_name("cube").expect("a fixture");
        let mesh = SurfaceMesh::from_scene(&scene, 0).expect("uv set");
        let f = FineMesh::new(&mesh, |m| m == 0, 20_000);
        let count = |of: &SurfaceMesh, m: u32| {
            of.triangle_material.iter().filter(|&&x| x == m).count() as f32
        };
        let ratio = |m| count(&f.surface, m) / count(&mesh, m);
        assert!(
            ratio(0) > 8.0 && ratio(1) < 4.0,
            "{} {}",
            ratio(0),
            ratio(1)
        );
        let sides = directed(&f);
        assert!(
            sides
                .iter()
                .all(|((a, b), n)| sides.get(&(*b, *a)) == Some(n))
        );
        // Nothing to split: as it was.
        let same = FineMesh::new(&mesh, |_| false, 20_000);
        assert_eq!(same.surface.triangles, mesh.triangles);
    }

    #[test]
    fn heights_are_read_between_texels() {
        let map = |repeat| HeightMap {
            width: 2,
            height: 1,
            values: Arc::new(vec![0.0, 1.0]),
            repeat,
        };
        let at = |m: &HeightMap, u: f32| m.read(Vec2::new(u, 0.3));
        let once = map(false);
        assert_eq!(
            [at(&once, 0.0), at(&once, 0.5), at(&once, 1.4)],
            [0.0, 0.5, 1.0]
        );
        let again = map(true);
        assert_eq!(
            [at(&again, 0.0), at(&again, 1.25), at(&again, -0.25)],
            [0.5, 0.0, 1.0]
        );
    }
}
