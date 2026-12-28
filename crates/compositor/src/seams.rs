//! Seams: where the surface goes on from one UV island into another.
//!
//! Filters and mask blurs read the texels around each one. Texture space ends at an island's
//! border; the surface does not: across a seam it goes on in another island (or elsewhere in
//! the same one). So that what is read around a texel near a border is what lies around it on
//! the surface, every island has an *apron*: the texels beyond its border stand for the surface
//! across the seam nearest to them. An apron texel `p` of the edge `e` stands for the texel at
//! `e.across(p)`: the edge and its partner are one edge of the mesh, and the map between them
//! (a turn, a scale and a shift; mirrored when one of the islands is) lays the partner's
//! island against the border.
//!
//! A texel can be on one island and in the apron of another. The GPU port is `apron_source` in
//! `composite.wgsl`.

use cadmium_mesh::SurfaceMesh;
use cadmium_painting::DirtyRect;
use glam::Vec2;
use std::collections::HashMap;

/// How far aprons reach beyond a border, as a fraction of a tile's width (and at least
/// [`MIN_APRON_TEXELS`]): filters reading further across a seam than this see no more of it.
pub const APRON_FRACTION: f32 = 1.0 / 32.0;

/// See [`APRON_FRACTION`].
pub const MIN_APRON_TEXELS: u32 = 8;

/// Rectangles [`Seams::images`] returns, at most (further ones are merged into them).
pub const MAX_IMAGES: usize = 8;

/// One side of a seam: a border edge of the island `owner`, which the mesh continues across in
/// the island `target`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeamEdge {
    pub owner: u16,
    pub target: u16,
    /// The edge, in texels.
    pub a: [Vec2; 2],
    /// The map across: the rows of its matrix, and its shift.
    pub m: [f32; 4],
    pub t: Vec2,
    /// The sign of `cross(a1 - a0, p - a0)` for points `p` beyond the border.
    pub outside: f32,
}

impl SeamEdge {
    /// Where the surface at `p` (texels, beyond this edge) is in the island across.
    pub fn across(&self, p: Vec2) -> Vec2 {
        Vec2::new(
            self.m[0] * p.x + self.m[1] * p.y + self.t.x,
            self.m[2] * p.x + self.m[3] * p.y + self.t.y,
        )
    }

    /// The inverse of [`SeamEdge::across`].
    fn back(&self, q: Vec2) -> Vec2 {
        let [a, b, c, d] = self.m;
        let det = a * d - b * c;
        let q = q - self.t;
        Vec2::new(d * q.x - b * q.y, a * q.y - c * q.x) / det
    }

    /// Texels from `p` to the edge.
    pub fn distance(&self, p: Vec2) -> f32 {
        let ab = self.a[1] - self.a[0];
        let u = ((p - self.a[0]).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
        p.distance(self.a[0] + ab * u)
    }

    /// The distance from `p` to the edge when `p` is in the edge's apron area: beyond the
    /// border, no further than `reach`, and beside the edge (or past an end of it by no more
    /// than it is away from it, which closes the wedges at corners of a border).
    fn apron_distance(&self, p: Vec2, reach: f32) -> Option<f32> {
        let ab = self.a[1] - self.a[0];
        let len = ab.length();
        let away = ab.perp_dot(p - self.a[0]) * self.outside / len;
        if away <= 0.0 {
            return None;
        }
        let along = (p - self.a[0]).dot(ab) / len;
        let past = (-along).max(along - len).max(0.0);
        if past > away {
            return None;
        }
        let d = self.distance(p);
        (d <= reach).then_some(d)
    }

    /// As the GPU reads it: the matrix; the shift, owner and target; the edge.
    pub fn packed(&self) -> [[f32; 4]; 3] {
        [
            self.m,
            [
                self.t.x,
                self.t.y,
                f32::from(self.owner),
                f32::from(self.target),
            ],
            [self.a[0].x, self.a[0].y, self.a[1].x, self.a[1].y],
        ]
    }
}

/// Ids of the vertices of `material`'s triangles, equal for vertices at one position (and,
/// `with_uv`, one UV): importers split vertices where normals, UVs or objects differ.
/// `u32::MAX` for vertices the material does not use.
pub(crate) fn weld(surface: &SurfaceMesh, material: u32, with_uv: bool) -> Vec<u32> {
    let bits = |v: f32| (v + 0.0).to_bits();
    let mut ids: HashMap<[u32; 5], u32> = HashMap::new();
    let mut out = vec![u32::MAX; surface.positions.len()];
    for (t, tri) in surface.triangles.iter().enumerate() {
        if surface.triangle_material[t] != material {
            continue;
        }
        for &v in tri {
            let v = v as usize;
            if out[v] != u32::MAX {
                continue;
            }
            let (p, uv) = (surface.positions[v], surface.uvs[v]);
            let key = [
                bits(p.x),
                bits(p.y),
                bits(p.z),
                if with_uv { bits(uv.x) } else { 0 },
                if with_uv { bits(uv.y) } else { 0 },
            ];
            let next = ids.len() as u32;
            out[v] = *ids.entry(key).or_insert(next);
        }
    }
    out
}

/// The seams of `material`'s triangles in a `size` texture: both sides of every edge that is a
/// border in UV space (one triangle has it there) and shared by exactly two of the material's
/// triangles on the mesh. `triangle_islands` is the UV island of every triangle.
pub fn seam_edges(
    surface: &SurfaceMesh,
    material: u32,
    size: (u32, u32),
    triangle_islands: &[u16],
) -> Vec<SeamEdge> {
    let by_uv = weld(surface, material, true);
    let by_position = weld(surface, material, false);
    let ours = |t: usize| surface.triangle_material[t] == material;
    let ordered = |a: u32, b: u32| (a.min(b), a.max(b));
    let corners = |t: usize, k: usize| {
        let tri = surface.triangles[t];
        [tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]]
    };
    let mut uses: HashMap<(u32, u32), u32> = HashMap::new();
    for t in (0..surface.triangles.len()).filter(|&t| ours(t)) {
        for k in 0..3 {
            let [a, b, _] = corners(t, k).map(|v| by_uv[v as usize]);
            if a != b {
                *uses.entry(ordered(a, b)).or_insert(0) += 1;
            }
        }
    }
    // Borders in UV space, by where they are on the mesh.
    let mut borders: HashMap<(u32, u32), Vec<(u32, u8)>> = HashMap::new();
    let border = |t: usize, k: usize| {
        let [a, b, _] = corners(t, k).map(|v| by_uv[v as usize]);
        let [pa, pb, _] = corners(t, k).map(|v| by_position[v as usize]);
        (a != b && pa != pb && uses.get(&ordered(a, b)) == Some(&1)).then(|| ordered(pa, pb))
    };
    for t in (0..surface.triangles.len()).filter(|&t| ours(t)) {
        for k in 0..3 {
            if let Some(key) = border(t, k) {
                borders.entry(key).or_default().push((t as u32, k as u8));
            }
        }
    }
    let scale = Vec2::new(size.0 as f32, size.1 as f32);
    let at = |v: u32| surface.uvs[v as usize] * scale;
    let mut edges = Vec::new();
    // In triangle order, so the edges (and with them the aprons) are the same every time.
    for t in (0..surface.triangles.len()).filter(|&t| ours(t)) {
        for k in 0..3 {
            let Some(pair) = border(t, k).and_then(|key| borders.get(&key)) else {
                continue;
            };
            let &[x, y] = pair.as_slice() else {
                continue;
            };
            let (t2, k2) = if x == (t as u32, k as u8) { y } else { x };
            let (v, u) = (corners(t, k), corners(t2 as usize, k2 as usize));
            let (owner, target) = (
                triangle_islands.get(t).copied().unwrap_or(0),
                triangle_islands.get(t2 as usize).copied().unwrap_or(0),
            );
            if owner == 0 || target == 0 {
                continue;
            }
            let (a0, a1, a2) = (at(v[0]), at(v[1]), at(v[2]));
            // The partner's ends, in this edge's order.
            let same_way = by_position[u[0] as usize] == by_position[v[0] as usize];
            let (b0, b1) = if same_way {
                (at(u[0]), at(u[1]))
            } else {
                (at(u[1]), at(u[0]))
            };
            let b2 = at(u[2]);
            let (ea, eb) = (a1 - a0, b1 - b0);
            let la = ea.length_squared();
            let (side_a, side_b) = (ea.perp_dot(a2 - a0), eb.perp_dot(b2 - b0));
            if la < 1e-6 || eb.length_squared() < 1e-6 || side_a == 0.0 || side_b == 0.0 {
                continue;
            }
            // A turn and a scale carry this edge onto its partner and keep sides. That lays
            // this triangle opposite the partner's (the surface goes on) when the two are on
            // different sides of their edges; when they are on the same side, one island is
            // mirrored, and so is the map.
            let m = if (side_a > 0.0) != (side_b > 0.0) {
                let (c, s) = (ea.dot(eb) / la, ea.perp_dot(eb) / la);
                [c, -s, s, c]
            } else {
                let c = (ea.x * eb.x - ea.y * eb.y) / la;
                let s = (ea.x * eb.y + ea.y * eb.x) / la;
                [c, s, s, -c]
            };
            let shift = b0 - Vec2::new(m[0] * a0.x + m[1] * a0.y, m[2] * a0.x + m[3] * a0.y);
            edges.push(SeamEdge {
                owner,
                target,
                a: [a0, a1],
                m,
                t: shift,
                outside: -side_a.signum(),
            });
        }
    }
    edges
}

/// The seams of a Texture Set and the aprons of its islands.
#[derive(Debug, Default)]
pub struct Seams {
    width: u32,
    height: u32,
    pub edges: Vec<SeamEdge>,
    /// Per texel: 1 + the edge whose apron the texel is in, or 0. Empty without seams.
    pub apron: Vec<u32>,
}

impl Seams {
    /// Lays out the aprons of `edges` in a `size` texture: every texel beyond a border, within
    /// `reach` texels of it and not on the border's own island, takes the nearest edge it is
    /// beside, if the texel that edge maps it to is on the island across. `valid` and
    /// `islands` are per texel; islands own a gutter of `gutter` texels beyond their borders.
    pub fn build(
        edges: Vec<SeamEdge>,
        size: (u32, u32),
        valid: &[bool],
        islands: &[u16],
        reach: u32,
        gutter: f32,
    ) -> Seams {
        let (width, height) = size;
        let mut seams = Seams {
            width,
            height,
            edges,
            apron: Vec::new(),
        };
        if seams.edges.is_empty() {
            return seams;
        }
        let reach = reach as f32 + gutter;
        let mut apron = vec![0u32; width as usize * height as usize];
        let edges = &seams.edges;
        // The distance from texel `(x, y)` to edge `k` when it may be in that edge's apron.
        let candidate = |x: i64, y: i64, k: usize| -> Option<(usize, f32)> {
            if x < 0 || y < 0 || x >= width as i64 || y >= height as i64 {
                return None;
            }
            let i = y as usize * width as usize + x as usize;
            let e = &edges[k];
            if valid[i] && islands[i] == e.owner {
                return None;
            }
            let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            e.apron_distance(p, reach).map(|d| (i, d))
        };
        // Gives texel `i` to edge `k` if that is nearer than the edge it has.
        let offer = |apron: &mut [u32], i: usize, k: usize, d: f32| -> bool {
            let held = apron[i];
            if held != 0 {
                let p = Vec2::new(
                    (i as u32 % width) as f32 + 0.5,
                    (i as u32 / width) as f32 + 0.5,
                );
                let held_d = edges[held as usize - 1].distance(p);
                if d > held_d || (d == held_d && k as u32 + 1 >= held) {
                    return false;
                }
            }
            apron[i] = k as u32 + 1;
            true
        };
        // Start just beyond each border (past the island's own gutter)...
        let start = gutter + 2.0;
        let mut frontier: Vec<u32> = Vec::new();
        for (k, e) in edges.iter().enumerate() {
            let lo = e.a[0].min(e.a[1]) - Vec2::splat(start);
            let hi = e.a[0].max(e.a[1]) + Vec2::splat(start);
            for y in lo.y.floor() as i64..=hi.y.floor() as i64 {
                for x in lo.x.floor() as i64..=hi.x.floor() as i64 {
                    if let Some((i, d)) = candidate(x, y, k)
                        && d <= start
                        && offer(&mut apron, i, k, d)
                    {
                        frontier.push(i as u32);
                    }
                }
            }
        }
        // ...and grow outwards, ring by ring.
        while !frontier.is_empty() {
            let mut next = Vec::with_capacity(frontier.len());
            for &i in &frontier {
                let k = apron[i as usize] as usize - 1;
                let (x, y) = ((i % width) as i64, (i / width) as i64);
                for (dx, dy) in [
                    (-1, -1),
                    (0, -1),
                    (1, -1),
                    (-1, 0),
                    (1, 0),
                    (-1, 1),
                    (0, 1),
                    (1, 1),
                ] {
                    if let Some((j, d)) = candidate(x + dx, y + dy, k)
                        && offer(&mut apron, j, k, d)
                    {
                        next.push(j as u32);
                    }
                }
            }
            frontier = next;
        }
        // Keep the texels that stand for a texel of the island across.
        seams.apron = apron;
        let full = DirtyRect {
            x0: 0,
            y0: 0,
            x1: width,
            y1: height,
        };
        let checked = crate::par_bands(full, |band| {
            let mut out = Vec::with_capacity(((band.y1 - band.y0) * width) as usize);
            for y in band.y0..band.y1 {
                for x in 0..width {
                    let label = seams.apron[(y * width + x) as usize];
                    let kept =
                        label != 0 && seams.source(x, y, f32::INFINITY, valid, islands).is_some();
                    out.push(if kept { label } else { 0 });
                }
            }
            out
        });
        seams.apron = checked;
        seams
    }

    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    /// The texel that apron texel `(x, y)` stands for, and the island it continues: for texels
    /// in an apron, no further than `reach` texels from its edge.
    pub fn source(
        &self,
        x: u32,
        y: u32,
        reach: f32,
        valid: &[bool],
        islands: &[u16],
    ) -> Option<(usize, u16)> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let label = *self.apron.get((y * self.width + x) as usize)?;
        if label == 0 {
            return None;
        }
        let e = &self.edges[label as usize - 1];
        let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
        if e.distance(p) > reach {
            return None;
        }
        let q = e.across(p).floor();
        if q.x < 0.0 || q.y < 0.0 || q.x >= self.width as f32 || q.y >= self.height as f32 {
            return None;
        }
        let j = q.y as usize * self.width as usize + q.x as usize;
        (valid[j] && islands[j] == e.target).then_some((j, e.owner))
    }

    /// Where texels of `rect` are shown across seams: rectangles around the apron texels (no
    /// further than `reach` from their edges) that stand for texels of `rect`. What changes in
    /// `rect` changes what is read there too. At most [`MAX_IMAGES`], merged where they are
    /// many; none for a `rect` covering the texture.
    pub fn images(&self, rect: DirtyRect, reach: f32) -> Vec<DirtyRect> {
        let mut out: Vec<DirtyRect> = Vec::new();
        if rect.is_empty()
            || self.is_empty()
            || (rect.x0 == 0 && rect.y0 == 0 && rect.x1 >= self.width && rect.y1 >= self.height)
        {
            return out;
        }
        let area = |r: DirtyRect| u64::from(r.x1 - r.x0) * u64::from(r.y1 - r.y0);
        let touch = |a: DirtyRect, b: DirtyRect| {
            a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1
        };
        let (lo, hi) = (
            Vec2::new(rect.x0 as f32, rect.y0 as f32),
            Vec2::new(rect.x1 as f32, rect.y1 as f32),
        );
        for e in &self.edges {
            // The apron area of the edge that the map carries into `rect`.
            let corners = [lo, Vec2::new(hi.x, lo.y), Vec2::new(lo.x, hi.y), hi].map(|q| e.back(q));
            let (mut a, mut b) = (corners[0], corners[0]);
            for c in &corners[1..] {
                a = a.min(*c);
                b = b.max(*c);
            }
            // Aprons lie beyond the border: beside the edge and up to `reach` past its ends,
            // out to `reach` from it.
            let along = (e.a[1] - e.a[0]).normalize() * reach;
            let out_to = Vec2::new(-along.y, along.x) * e.outside;
            let ends = [e.a[0] - along, e.a[1] + along];
            let band = [ends[0], ends[1], ends[0] + out_to, ends[1] + out_to];
            let (mut lo_band, mut hi_band) = (band[0], band[0]);
            for c in &band[1..] {
                lo_band = lo_band.min(*c);
                hi_band = hi_band.max(*c);
            }
            let (a, b) = (a.max(lo_band), b.min(hi_band));
            let a = a.floor().max(Vec2::ZERO);
            let b = b
                .ceil()
                .min(Vec2::new(self.width as f32, self.height as f32));
            if a.x >= b.x || a.y >= b.y {
                continue;
            }
            let mut image = DirtyRect {
                x0: a.x as u32,
                y0: a.y as u32,
                x1: b.x as u32,
                y1: b.y as u32,
            };
            if image.x0 >= rect.x0
                && image.y0 >= rect.y0
                && image.x1 <= rect.x1
                && image.y1 <= rect.y1
            {
                continue;
            }
            // Merge it with those it touches; past the limit, the two that grow least.
            while let Some(k) = out.iter().position(|&o| touch(o, image)) {
                image = image.union(out.swap_remove(k));
            }
            out.push(image);
            while out.len() > MAX_IMAGES {
                let mut best = (u64::MAX, 0, 1);
                for i in 0..out.len() {
                    for j in i + 1..out.len() {
                        let grown = area(out[i].union(out[j])) - area(out[i]).min(area(out[j]));
                        if grown < best.0 {
                            best = (grown, i, j);
                        }
                    }
                }
                let merged = out[best.1].union(out[best.2]);
                out.swap_remove(best.2);
                out[best.1] = merged;
            }
        }
        out
    }
}

impl Seams {
    /// [`Seams::images`] for readers of up to `reach` texels around a texel (their blurs take
    /// in aprons somewhat further than that: see `filter::blur_apron`).
    pub fn images_within(&self, rect: DirtyRect, reach: u32) -> Vec<DirtyRect> {
        self.images(rect, 2.1 * reach as f32 + 12.0)
    }
}

/// Texels aprons reach beyond a border in a Texture Set whose tiles are `tile_side` long.
pub fn apron_texels(tile_side: u32) -> u32 {
    ((tile_side as f32 * APRON_FRACTION) as u32).max(MIN_APRON_TEXELS)
}
