//! Warped pictures: a picture stretched over a grid of points that lies on the model. The points can
//! be moved one by one, and a grid can be laid over the shape of the surface by itself
//! ([`WarpGrid::fit`]): round corners, over holes, up and down steps.

use crate::texture::TexturePlacement;
use cadmium_mesh::bvh::closest_point_on_triangle;
use cadmium_mesh::{Bvh, SurfaceMesh};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Most columns and rows of a grid.
pub const MAX_WARP: u32 = 16;

/// A point of a grid: where it is, from the model's middle in model sizes (as placements are), and
/// which way the surface faces there.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WarpPoint {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

/// How a grid is laid over the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarpFit {
    /// Along the surface, as a sticker is: lengths are kept, corners are turned, holes are spanned.
    #[default]
    Wrap,
    /// Straight onto the surface along the picture's direction.
    Project,
    /// Not laid on the surface: a flat sheet.
    Flat,
}

impl WarpFit {
    pub const ALL: [WarpFit; 3] = [WarpFit::Wrap, WarpFit::Project, WarpFit::Flat];

    pub fn label(self) -> &'static str {
        match self {
            WarpFit::Wrap => "Wrap",
            WarpFit::Project => "Project",
            WarpFit::Flat => "Flat",
        }
    }
}

/// A grid of points a picture is stretched over.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WarpGrid {
    pub columns: u32,
    pub rows: u32,
    /// Width and height it is laid with, in model sizes.
    pub size: [f32; 2],
    /// How it was last laid.
    #[serde(default)]
    pub fit: WarpFit,
    /// How far from the grid the surface takes the picture, in model sizes (0: by itself, a
    /// quarter of a cell).
    #[serde(default)]
    pub depth: f32,
    /// Points of it were put somewhere by hand: it is not laid anew by itself.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub moved: bool,
    /// `(columns + 1) * (rows + 1)` points, from the picture's lower left, row by row upwards.
    pub points: Vec<WarpPoint>,
}

/// The model a grid is laid on.
#[derive(Debug, Clone, Copy)]
pub struct Ground<'a> {
    pub surface: &'a SurfaceMesh,
    pub bvh: &'a Bvh,
    /// Its bounds, which places are relative to.
    pub lo: Vec3,
    pub hi: Vec3,
}

impl<'a> Ground<'a> {
    pub fn new(surface: &'a SurfaceMesh, bvh: &'a Bvh) -> Self {
        let (lo, hi) = surface.bounds();
        Ground {
            surface,
            bvh,
            lo,
            hi,
        }
    }

    pub fn size(&self) -> f32 {
        (self.hi - self.lo).length().max(1e-6)
    }

    pub fn middle(&self) -> Vec3 {
        (self.lo + self.hi) * 0.5
    }

    /// The point of the surface nearest to `p` within `reach`, of a side facing `toward`, and which
    /// way it faces.
    fn nearest(&self, p: Vec3, toward: Vec3, reach: f32) -> Option<(Vec3, Vec3)> {
        let mut best: Option<(f32, u32, Vec3)> = None;
        self.bvh.for_each_in_sphere(p, reach, |t| {
            if self.surface.face_normal(t).dot(toward) < 1e-3 {
                return;
            }
            let [a, b, c] = self.surface.triangle_positions(t);
            let q = closest_point_on_triangle(p, a, b, c);
            let d = (q - p).length_squared();
            if best.is_none_or(|(least, _, _)| d < least) {
                best = Some((d, t, q));
            }
        });
        best.map(|(_, t, q)| (q, self.normal_at(t, q)))
    }

    /// The shading normal of triangle `t` at `q`, or its own where the shading turns away from it.
    fn normal_at(&self, t: u32, q: Vec3) -> Vec3 {
        let face = self.surface.face_normal(t);
        let [a, b, c] = self.surface.triangle_positions(t);
        let (v0, v1, v2) = (b - a, c - a, q - a);
        let (d00, d01, d11) = (v0.dot(v0), v0.dot(v1), v1.dot(v1));
        let (d20, d21) = (v2.dot(v0), v2.dot(v1));
        let denom = d00 * d11 - d01 * d01;
        if denom <= 0.0 {
            return face;
        }
        let v = ((d11 * d20 - d01 * d21) / denom).clamp(0.0, 1.0);
        let w = ((d00 * d21 - d01 * d20) / denom).clamp(0.0, 1.0);
        let n = self
            .surface
            .interpolate_normal(t, Vec3::new((1.0 - v - w).max(0.0), v, w));
        if n.dot(face) > 0.1 {
            n.normalize()
        } else {
            face
        }
    }

    /// The first surface facing against `dir` from `from` within `far`.
    fn along(&self, from: Vec3, dir: Vec3, far: f32) -> Option<(Vec3, Vec3)> {
        let hit = self.bvh.intersect_where(from, dir * far, 1.0, |t| {
            self.surface.face_normal(t).dot(dir) < -1e-3
        })?;
        let q = from + dir * (far * hit.t);
        Some((q, self.normal_at(hit.triangle, q)))
    }
}

/// A walk over the surface: where it is, which way up is, and where it is going.
#[derive(Debug, Clone, Copy)]
struct Walker {
    at: Vec3,
    up: Vec3,
    ahead: Vec3,
    /// Another direction carried along (the grid's other axis).
    side: Vec3,
}

impl Walker {
    fn face(&mut self, up: Vec3) {
        let turn = Quat::from_rotation_arc(self.up, up);
        let level = |v: Vec3| {
            let v = turn * v;
            (v - up * v.dot(up)).normalize_or(up.any_orthonormal_vector())
        };
        self.ahead = level(self.ahead);
        self.side = level(self.side);
        self.up = up;
    }

    /// Goes `h` further. Where the surface ends, `span` is how far across the next part of it may
    /// lie at about the same level for the way to go straight on.
    fn step(&mut self, ground: &Ground<'_>, h: f32, span: f32) {
        // A wall ahead is climbed.
        if let Some((q, n)) = ground.along(self.at + self.up * (h * 0.25), self.ahead, h)
            && n.dot(self.up) < 0.5
        {
            let ahead = self.up;
            self.at = q;
            let side = self.side;
            self.up = n;
            self.ahead = (ahead - n * ahead.dot(n)).normalize_or(self.ahead);
            self.side = (side - n * side.dot(n)).normalize_or(side);
            return;
        }
        let to = self.at + self.ahead * h;
        if let Some((q, n)) = ground.nearest(to, self.up, h)
            && (q - self.at).dot(self.ahead) > 0.5 * h
        {
            self.at = q;
            self.face(n);
            return;
        }
        // The surface has ended. It may go on across a gap,
        // (looked for at a bounded number of places: cells may be much longer than they are wide)
        let steps = (span / h).ceil().clamp(1.0, 256.0) as u32;
        let apart = h.max(span / steps as f32);
        let goes_on = (1..=steps).any(|k| {
            let over = self.at + self.ahead * (h + apart * k as f32) + self.up * (span * 0.25);
            ground
                .along(over, -self.up, span * 0.5)
                .is_some_and(|(_, n)| n.dot(self.up) > 0.5)
        });
        // or round a corner.
        if !goes_on {
            let below = self.at + self.ahead * (h * 0.05) - self.up * (h * 0.75);
            if let Some((q, n)) = ground.nearest(below, self.ahead, h * 1.5) {
                let ahead = -self.up;
                self.at = q;
                self.ahead = (ahead - n * ahead.dot(n)).normalize_or(self.ahead);
                self.side = (self.side - n * self.side.dot(n)).normalize_or(self.side);
                self.up = n;
                return;
            }
        }
        self.at = to;
    }

    fn walk(&mut self, ground: &Ground<'_>, length: f32, span: f32) {
        let steps = 8;
        for _ in 0..steps {
            self.step(ground, length / steps as f32, span);
        }
    }
}

impl WarpGrid {
    /// A grid of `columns * rows` cells of `size` (in model sizes) laid on the model at
    /// `placement`'s middle, turned as it is.
    pub fn fit(
        ground: &Ground<'_>,
        placement: &TexturePlacement,
        size: [f32; 2],
        [columns, rows]: [u32; 2],
        fit: WarpFit,
    ) -> WarpGrid {
        let (columns, rows) = (columns.clamp(1, MAX_WARP), rows.clamp(1, MAX_WARP));
        let model = ground.size();
        let turn = placement.turn();
        let (right, up, out) = (turn * Vec3::X, turn * Vec3::Y, turn * Vec3::Z);
        let center = placement.center_in(ground.lo, ground.hi);
        let world = size.map(|s| s.max(1e-4) * model);
        let cell = [world[0] / columns as f32, world[1] / rows as f32];
        let node = |c: u32, r: u32| {
            center
                + right * (cell[0] * (c as f32 - columns as f32 * 0.5))
                + up * (cell[1] * (r as f32 - rows as f32 * 0.5))
        };
        let count = ((columns + 1) * (rows + 1)) as usize;
        let mut points: Vec<(Vec3, Vec3)> = Vec::with_capacity(count);
        for r in 0..=rows {
            for c in 0..=columns {
                points.push((node(c, r), out));
            }
        }
        let far = world[0].max(world[1]);
        match fit {
            WarpFit::Flat => {}
            WarpFit::Project => project(ground, &mut points, out, far, columns, rows),
            WarpFit::Wrap => {
                let start = ground
                    .nearest(center, out, far)
                    .or_else(|| ground.along(center + out * far, -out, far * 2.0));
                if let Some((at, n)) = start {
                    let mut middle = Walker {
                        at,
                        up: out,
                        ahead: right,
                        side: up,
                    };
                    middle.face(n);
                    wrap(ground, &mut points, middle, cell, columns, rows);
                }
            }
        }
        let origin = ground.middle();
        WarpGrid {
            columns,
            rows,
            size,
            fit,
            depth: 0.0,
            moved: false,
            points: points
                .into_iter()
                .map(|(p, n)| WarpPoint {
                    position: ((p - origin) / model).to_array(),
                    normal: n.normalize_or(out).to_array(),
                })
                .collect(),
        }
    }

    /// The number of the point at column `c` (from the left) and row `r` (from below).
    pub fn index(&self, c: u32, r: u32) -> usize {
        (r * (self.columns + 1) + c) as usize
    }

    /// Where point `k` is on `ground`, and which way it faces.
    pub fn point(&self, k: usize, ground: &Ground<'_>) -> Option<(Vec3, Vec3)> {
        let p = self.points.get(k)?;
        Some((
            ground.middle() + Vec3::from(p.position) * ground.size(),
            Vec3::from(p.normal).normalize_or(Vec3::Z),
        ))
    }

    /// Moves point `k` to a place of the surface.
    pub fn set_point(&mut self, k: usize, ground: &Ground<'_>, at: Vec3, normal: Vec3) {
        if let Some(p) = self.points.get_mut(k) {
            p.position = ((at - ground.middle()) / ground.size()).to_array();
            p.normal = normal.to_array();
            self.moved = true;
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let cells = 1..=MAX_WARP;
        if !cells.contains(&self.columns) || !cells.contains(&self.rows) {
            return Err(format!(
                "a grid of {} \u{d7} {} is outside 1 to {MAX_WARP}",
                self.columns, self.rows
            ));
        }
        let count = ((self.columns + 1) * (self.rows + 1)) as usize;
        if self.points.len() != count {
            return Err(format!(
                "a grid of {} \u{d7} {} has {count} points, not {}",
                self.columns,
                self.rows,
                self.points.len()
            ));
        }
        let sound = self.points.iter().all(|p| {
            p.position
                .iter()
                .chain(&p.normal)
                .all(|v| v.abs() <= 1000.0)
        });
        if !sound || !self.size.iter().all(|s| (1e-6..=100.0).contains(s)) {
            return Err("a grid's points are too far away".into());
        }
        if !(0.0..=10.0).contains(&self.depth) {
            return Err(format!("depth {} is outside [0, 10]", self.depth));
        }
        Ok(())
    }

    /// How far from it (world units) the surface takes the picture.
    pub fn reach(&self, ground: &Ground<'_>) -> f32 {
        let model = ground.size();
        if self.depth > 0.0 {
            return self.depth * model;
        }
        let cell = (self.size[0] / self.columns as f32).max(self.size[1] / self.rows as f32);
        0.25 * cell * model
    }

    /// The smooth sheet through the points, at `s` (0 at the picture's left, 1 at its right) and `t`
    /// (0 at its bottom, 1 at its top): where it is and which way it faces.
    pub fn sheet(&self, ground: &Ground<'_>, s: f32, t: f32) -> (Vec3, Vec3) {
        let cells = |v: f32, n: u32| {
            let v = v.clamp(0.0, 1.0) * n as f32;
            let k = (v as u32).min(n - 1);
            (k as i32, v - k as f32)
        };
        let ((c, fs), (r, ft)) = (cells(s, self.columns), cells(t, self.rows));
        let (ws, wt) = (spline(fs), spline(ft));
        // A point beyond the edge lies as far on as the last two are apart.
        let at = |c: i32, r: i32| -> (Vec3, Vec3) {
            let (nc, nr) = (self.columns as i32, self.rows as i32);
            let get = |c: i32, r: i32| {
                let p = &self.points[self.index(c as u32, r as u32)];
                (Vec3::from(p.position), Vec3::from(p.normal))
            };
            let along = |r: i32| {
                if c < 0 {
                    let (a, b) = (get(0, r), get(1, r));
                    (a.0 * 2.0 - b.0, a.1)
                } else if c > nc {
                    let (a, b) = (get(nc, r), get(nc - 1, r));
                    (a.0 * 2.0 - b.0, a.1)
                } else {
                    get(c, r)
                }
            };
            if r < 0 {
                let (a, b) = (along(0), along(1));
                (a.0 * 2.0 - b.0, a.1)
            } else if r > nr {
                let (a, b) = (along(nr), along(nr - 1));
                (a.0 * 2.0 - b.0, a.1)
            } else {
                along(r)
            }
        };
        let (mut p, mut n) = (Vec3::ZERO, Vec3::ZERO);
        for (j, wj) in wt.iter().enumerate() {
            for (i, wi) in ws.iter().enumerate() {
                let (q, m) = at(c + i as i32 - 1, r + j as i32 - 1);
                p += q * (wi * wj);
                n += m * (wi * wj);
            }
        }
        (ground.middle() + p * ground.size(), n.normalize_or(Vec3::Z))
    }
}

/// Weights of the four points around a place `f` of the way from the second to the third
/// (Catmull-Rom).
fn spline(f: f32) -> [f32; 4] {
    let (f2, f3) = (f * f, f * f * f);
    [
        0.5 * (-f + 2.0 * f2 - f3),
        0.5 * (2.0 - 5.0 * f2 + 3.0 * f3),
        0.5 * (f + 4.0 * f2 - 3.0 * f3),
        0.5 * (f3 - f2),
    ]
}

/// Lays the points straight onto the surface along `out`; those that miss it are levelled with the
/// ones around them.
fn project(
    ground: &Ground<'_>,
    points: &mut [(Vec3, Vec3)],
    out: Vec3,
    far: f32,
    columns: u32,
    rows: u32,
) {
    let flat: Vec<Vec3> = points.iter().map(|p| p.0).collect();
    let mut height: Vec<Option<f32>> = Vec::with_capacity(points.len());
    for p in points.iter_mut() {
        let hit = ground.along(p.0 + out * far, -out, far * 2.0);
        height.push(hit.map(|(q, _)| (q - p.0).dot(out)));
        if let Some((q, n)) = hit {
            *p = (q, n);
        }
    }
    if height.iter().all(Option::is_some) || height.iter().all(Option::is_none) {
        return;
    }
    let known: Vec<bool> = height.iter().map(Option::is_some).collect();
    let mean = height.iter().flatten().sum::<f32>() / known.iter().filter(|k| **k).count() as f32;
    let mut level: Vec<f32> = height.iter().map(|h| h.unwrap_or(mean)).collect();
    let w = columns as usize + 1;
    for _ in 0..64 {
        let before = level.clone();
        for (k, l) in level.iter_mut().enumerate() {
            if known[k] {
                continue;
            }
            let (c, r) = (k % w, k / w);
            let mut around = Vec::with_capacity(4);
            if c > 0 {
                around.push(before[k - 1]);
            }
            if c + 1 < w {
                around.push(before[k + 1]);
            }
            if r > 0 {
                around.push(before[k - w]);
            }
            if r < rows as usize {
                around.push(before[k + w]);
            }
            *l = around.iter().sum::<f32>() / around.len().max(1) as f32;
        }
    }
    for (k, p) in points.iter_mut().enumerate() {
        if !known[k] {
            *p = (flat[k] + out * level[k], out);
        }
    }
}

/// Lays the points along the surface from its middle: first the middle row, then each column up and
/// down from it.
fn wrap(
    ground: &Ground<'_>,
    points: &mut [(Vec3, Vec3)],
    middle: Walker,
    cell: [f32; 2],
    columns: u32,
    rows: u32,
) {
    let span = cell[0].max(cell[1]);
    let w = columns + 1;
    // From the middle to column (or row) `k` of `n`, in cells.
    let from_middle = |k: u32, n: u32| k as f32 - n as f32 * 0.5;
    let mut starts: Vec<Option<Walker>> = vec![None; w as usize];
    for direction in [1.0f32, -1.0] {
        let mut here = middle;
        here.ahead *= direction;
        let mut gone = 0.0f32;
        let order: Vec<u32> = if direction > 0.0 {
            (0..w).filter(|c| from_middle(*c, columns) >= 0.0).collect()
        } else {
            (0..w)
                .rev()
                .filter(|c| from_middle(*c, columns) < 0.0)
                .collect()
        };
        for c in order {
            let to = from_middle(c, columns).abs();
            if to > gone {
                here.walk(ground, (to - gone) * cell[0], span);
                gone = to;
            }
            // (Up the column: across the way that was gone.)
            starts[c as usize] = Some(Walker {
                ahead: here.side,
                side: here.ahead * direction,
                ..here
            });
        }
    }
    for (c, start) in starts.iter().enumerate() {
        let Some(start) = start else { continue };
        for direction in [1.0f32, -1.0] {
            let mut here = *start;
            here.ahead *= direction;
            let mut gone = 0.0f32;
            let mut order: Vec<u32> = (0..=rows)
                .filter(|r| (from_middle(*r, rows) >= 0.0) == (direction > 0.0))
                .collect();
            if direction < 0.0 {
                order.reverse();
            }
            for r in order {
                let to = from_middle(r, rows).abs();
                if to > gone {
                    here.walk(ground, (to - gone) * cell[1], span);
                    gone = to;
                }
                points[r as usize * w as usize + c] = (here.at, here.up);
            }
        }
    }
}
