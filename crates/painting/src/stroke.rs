use crate::brush::{BrushParams, Tool};
use crate::image::{Projection, Stencil, StrokeView};
use cadmium_material::Channel;
use glam::{Vec3, Vec4};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Values a stroke deposits, per enabled channel, in linear working space. Channels absent from
/// the map are untouched by the stroke (for [`Tool::Erase`], only listed channels are erased).
pub type ChannelValues = BTreeMap<Channel, [f32; 4]>;

/// Optional attachment of a sample to the mesh surface it was painted on. Used to re-attach
/// strokes after a reimport when topology is unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SurfaceRef {
    /// Index into the project's mesh object table (identity is the object path stored there).
    pub object: u32,
    /// Triangle index local to that object.
    pub triangle: u32,
    pub barycentric: [f32; 3],
}

/// One input sample, in world space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StrokeSample {
    pub position: Vec3,
    /// Interpolated shading normal at the hit.
    pub normal: Vec3,
    /// Unit direction of the view ray that produced the sample (camera -> surface).
    pub view_dir: Vec3,
    /// Pen pressure in `[0, 1]` (1 for mouse input).
    pub pressure: f32,
    /// Seconds since the stroke started.
    pub time: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface: Option<SurfaceRef>,
    /// Starts a new segment: no dabs are interpolated between the previous sample and this one
    /// (the pointer left the surface in between).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub segment_start: bool,
    /// Texture coordinates of the sample, for strokes painted in the 2D view.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uv: Option<[f32; 2]>,
    /// The surface's U direction at the sample (UV-aligned stamps).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tangent: Option<[f32; 3]>,
    /// Brush radius at the sample in world units, overriding the brush's (screen-sized
    /// brushes keep a constant size on screen this way).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<f32>,
    /// How far the stroke's opacity is reached at the sample, in `[0, 1]` (all the way when not
    /// given): a path's points each have their own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stroke {
    pub tool: Tool,
    pub brush: BrushParams,
    pub values: ChannelValues,
    /// Seed for stochastic brush features (jitter, scatter). Fixed per stroke for repeatability.
    pub seed: u64,
    pub samples: Vec<StrokeSample>,
    /// The camera the stroke was painted from (screen-space tools need it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view: Option<StrokeView>,
    #[serde(default, skip_serializing_if = "StrokeOptions::is_default")]
    pub options: StrokeOptions,
}

/// Parts of the model that were hidden when a stroke was painted: it does not paint them, and
/// they are not in its way.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HiddenParts {
    /// The mesh's objects by number, in order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub objects: Vec<u32>,
    /// Its material slots (Texture Sets) by number, in order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub materials: Vec<u32>,
    /// UDIM tiles of single materials: `[material slot, tile]`, in order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tiles: Vec<[u32; 2]>,
}

impl HiddenParts {
    pub fn is_empty(&self) -> bool {
        self.objects.is_empty() && self.materials.is_empty() && self.tiles.is_empty()
    }

    pub fn hides(&self, object: u32, material: u32, tile: u32) -> bool {
        self.objects.binary_search(&object).is_ok()
            || self.materials.binary_search(&material).is_ok()
            || self.tiles.binary_search(&[material, tile]).is_ok()
    }

    /// Whether triangle `t` of `surface` is hidden.
    pub fn hides_triangle(&self, surface: &cadmium_mesh::SurfaceMesh, t: u32) -> bool {
        let t = t as usize;
        self.hides(
            surface.triangle_object[t],
            surface.triangle_material[t],
            surface.triangle_tile.get(t).copied().unwrap_or_default(),
        )
    }

    /// The numbers in order, each once (they are looked up by halves).
    pub fn sorted(mut self) -> Self {
        for list in [&mut self.objects, &mut self.materials] {
            list.sort_unstable();
            list.dedup();
        }
        self.tiles.sort_unstable();
        self.tiles.dedup();
        self
    }
}

/// Tool-specific stroke settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StrokeOptions {
    /// Polygon fill: the stroke covers exactly these surface triangles (flattened surface
    /// indices) at full strength instead of placing brush dabs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fill: Option<Vec<u32>>,
    /// Paint images projected from the screen.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projection: Option<Projection>,
    /// Screen-space mask over every dab.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stencil: Option<Stencil>,
    /// Clone: where the source is relative to each painted point, in view units (see
    /// [`crate::ViewFrame::to_view`]).
    pub clone_offset: [f32; 2],
    /// Blur: kernel radius as a fraction of the dab radius.
    pub blur_radius: f32,
    /// Clone, smudge and blur read the visible result of the layers below with this layer on
    /// top, instead of this layer alone (see [`crate::BelowMaps`]).
    pub sample_all: bool,
    /// The path the stroke follows: its samples were made from the path (see
    /// [`StrokePath::curve`]), so the path can be edited and the stroke made again.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<StrokePath>,
    /// A mask over the texture: the stroke paints only as far as this image allows (its red
    /// channel, laid across the whole texture). A quick mask leaves the mask it was on the
    /// strokes painted through it, so they stay as they were painted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<crate::ResourceId>,
    /// What was hidden when it was painted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hidden: Option<HiddenParts>,
    /// The stroke stands for the pictures of a fill layer or a mask laid over a grid of points. The
    /// evaluators are given it so; a project never holds one.
    #[serde(skip)]
    pub warp: Option<std::sync::Arc<crate::laid::WarpedPicture>>,
}

/// One point of a path, on the surface.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PathPoint {
    pub position: Vec3,
    pub normal: Vec3,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface: Option<SurfaceRef>,
    /// The brush's size at the point, as a share of the stroke's.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub size: f32,
    /// How far the stroke's opacity is reached at the point.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub opacity: f32,
    /// How the curve passes the point: it leaves towards `position + handle` and arrives from
    /// `position - handle`, the further the straighter; a handle of no length is a corner.
    /// `None`: smoothly, by the points around it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handle: Option<Vec3>,
}

fn one() -> f32 {
    1.0
}

fn is_one(v: &f32) -> bool {
    *v == 1.0
}

impl PathPoint {
    pub fn new(position: Vec3, normal: Vec3, surface: Option<SurfaceRef>) -> Self {
        PathPoint {
            position,
            normal,
            surface,
            size: 1.0,
            opacity: 1.0,
            handle: None,
        }
    }
}

/// A place along a path's curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurvePoint {
    pub position: Vec3,
    /// The direction to look for the surface along.
    pub normal: Vec3,
    pub size: f32,
    pub opacity: f32,
}

/// What a path is painted as.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PathShape {
    /// The brush drawn along it.
    #[default]
    Line,
    /// What it goes around, filled.
    Fill,
    /// A picture laid along it.
    Ribbon { ribbon: crate::Ribbon },
}

impl PathShape {
    fn is_line(&self) -> bool {
        *self == PathShape::Line
    }
}

/// A path: a curve through points on the surface that a stroke follows.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct StrokePath {
    #[serde(default, skip_serializing_if = "PathShape::is_line")]
    pub shape: PathShape,
    pub points: Vec<PathPoint>,
    /// The curve returns from the last point to the first (with three points or more).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub closed: bool,
}

/// Points of a path's curve, at most (a bound on the work one path asks for).
pub const MAX_PATH_SAMPLES: usize = 20_000;

impl StrokePath {
    /// Whether the curve is a loop. (What is filled is always closed.)
    pub fn is_loop(&self) -> bool {
        (self.closed || self.shape == PathShape::Fill) && self.points.len() > 2
    }

    /// The handle point `k` has, or, when the curve passes it by the points around it, the one
    /// that would make the same curve.
    pub fn handle(&self, k: usize) -> Vec3 {
        let p = &self.points;
        let n = p.len();
        let Some(point) = p.get(k) else {
            return Vec3::ZERO;
        };
        if let Some(h) = point.handle {
            return h;
        }
        let at = |i: usize| p[i].position;
        let around = if self.is_loop() {
            Some((at((k + n - 1) % n), at((k + 1) % n)))
        } else if n < 2 {
            None
        } else if k == 0 {
            Some((at(0) * 2.0 - at(1), at(1)))
        } else if k == n - 1 {
            Some((at(n - 2), at(n - 1) * 2.0 - at(n - 2)))
        } else {
            Some((at(k - 1), at(k + 1)))
        };
        let Some((before, after)) = around else {
            return Vec3::ZERO;
        };
        // The centripetal Catmull-Rom tangent, a third of it along the shorter side.
        let q = point.position;
        let knot = |a: Vec3, b: Vec3| a.distance(b).sqrt().max(1e-6);
        let (t1, t2) = (knot(before, q), knot(q, after));
        let m = (q - before) / t1 - (after - before) / (t1 + t2) + (after - q) / t2;
        m * t1.min(t2) / 3.0
    }

    /// Points along the curve through the path's points, in order and no further apart than
    /// `step`. The curve is a centripetal Catmull-Rom spline: it passes through every point and
    /// neither loops nor overshoots between them. Next to a point with a handle it is the Bezier
    /// curve of the handles. An open path ends at its last point, a closed one back at its
    /// first. Size and opacity change evenly from point to point.
    pub fn curve(&self, step: f32) -> Vec<CurvePoint> {
        let p = &self.points;
        let n = p.len();
        let point = |p: &PathPoint| CurvePoint {
            position: p.position,
            normal: p.normal,
            size: p.size,
            opacity: p.opacity,
        };
        if n < 2 {
            return p.iter().map(point).collect();
        }
        let closed = self.is_loop();
        // The point before the first and after the last of an open path mirror their
        // neighbours, so the curve leaves and arrives straight.
        let at = |i: isize| -> Vec3 {
            if closed {
                p[i.rem_euclid(n as isize) as usize].position
            } else if i < 0 {
                p[0].position * 2.0 - p[1].position
            } else if i >= n as isize {
                p[n - 1].position * 2.0 - p[n - 2].position
            } else {
                p[i as usize].position
            }
        };
        let pieces = if closed { n } else { n - 1 };
        // A piece of the curve: what lies at `t` of the way from point `s` to the next.
        let on_piece = |s: usize, t: f32| -> Vec3 {
            let i = s as isize;
            let (p0, p1, p2, p3) = (at(i - 1), at(i), at(i + 1), at(i + 2));
            let (from, to) = (&p[s], &p[(s + 1) % n]);
            if from.handle.is_some() || to.handle.is_some() {
                let (c1, c2) = (p1 + self.handle(s), p2 - self.handle((s + 1) % n));
                let u = 1.0 - t;
                p1 * (u * u * u)
                    + c1 * (3.0 * u * u * t)
                    + c2 * (3.0 * u * t * t)
                    + p2 * (t * t * t)
            } else {
                catmull_rom(p0, p1, p2, p3, t)
            }
        };
        // The curve between two points is longer than the line between them: measured roughly, so
        // that the steps along it are about `step` long.
        let lengths: Vec<f32> = (0..pieces)
            .map(|s| {
                (0..8)
                    .map(|k| {
                        let (a, b) = (k as f32 / 8.0, (k + 1) as f32 / 8.0);
                        on_piece(s, a).distance(on_piece(s, b))
                    })
                    .sum()
            })
            .collect();
        // A curve that would need too many steps gets longer ones, all of it.
        let room = MAX_PATH_SAMPLES.saturating_sub(pieces + 2).max(1);
        let step = step
            .max(1e-6)
            .max(lengths.iter().sum::<f32>() / room as f32);
        let mut out = Vec::new();
        for (s, &length) in lengths.iter().enumerate() {
            let (from, to) = (&p[s], &p[(s + 1) % n]);
            let (n1, n2) = (from.normal, to.normal);
            let steps = ((length / step).ceil() as usize).clamp(1, 2048);
            if out.len() + steps >= MAX_PATH_SAMPLES {
                break;
            }
            for k in 0..steps {
                let t = k as f32 / steps as f32;
                out.push(CurvePoint {
                    position: on_piece(s, t),
                    normal: n1.lerp(n2, t).normalize_or(n1),
                    size: from.size + (to.size - from.size) * t,
                    opacity: from.opacity + (to.opacity - from.opacity) * t,
                });
            }
        }
        out.push(point(&p[if closed { 0 } else { n - 1 }]));
        out
    }
}

/// [`catmull_rom`] in the plane.
pub fn catmull_rom_2d(
    p0: glam::Vec2,
    p1: glam::Vec2,
    p2: glam::Vec2,
    p3: glam::Vec2,
    t: f32,
) -> glam::Vec2 {
    catmull_rom(
        p0.extend(0.0),
        p1.extend(0.0),
        p2.extend(0.0),
        p3.extend(0.0),
        t,
    )
    .truncate()
}

/// The centripetal Catmull-Rom curve from `p1` (`t` = 0) to `p2` (`t` = 1) with the neighbours
/// `p0` and `p3`.
fn catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let knot = |a: Vec3, b: Vec3| a.distance(b).sqrt().max(1e-6);
    let t1 = knot(p0, p1);
    let t2 = t1 + knot(p1, p2);
    let t3 = t2 + knot(p2, p3);
    let u = t1 + (t2 - t1) * t;
    let a1 = p0 * ((t1 - u) / t1) + p1 * (u / t1);
    let a2 = p1 * ((t2 - u) / (t2 - t1)) + p2 * ((u - t1) / (t2 - t1));
    let a3 = p2 * ((t3 - u) / (t3 - t2)) + p3 * ((u - t2) / (t3 - t2));
    let b1 = a1 * ((t2 - u) / t2) + a2 * (u / t2);
    let b2 = a2 * ((t3 - u) / (t3 - t1)) + a3 * ((u - t1) / (t3 - t1));
    b1 * ((t2 - u) / (t2 - t1)) + b2 * ((u - t1) / (t2 - t1))
}

impl Default for StrokeOptions {
    fn default() -> Self {
        StrokeOptions {
            fill: None,
            projection: None,
            stencil: None,
            clone_offset: [0.0; 2],
            blur_radius: 0.35,
            sample_all: false,
            path: None,
            mask: None,
            hidden: None,
            warp: None,
        }
    }
}

impl StrokeOptions {
    pub fn is_default(&self) -> bool {
        *self == StrokeOptions::default()
    }

    /// Returns a copy with numeric fields clamped into range.
    pub fn sanitized(mut self) -> StrokeOptions {
        let finite = |v: f32, d: f32| if v.is_finite() { v } else { d };
        self.clone_offset = self
            .clone_offset
            .map(|c| finite(c, 0.0).clamp(-100.0, 100.0));
        self.blur_radius = finite(self.blur_radius, 0.35).clamp(0.02, 2.0);
        if let Some(p) = &mut self.projection {
            p.placement = p.placement.sanitized();
        }
        if let Some(s) = &mut self.stencil {
            s.placement = s.placement.sanitized();
        }
        self.hidden = self
            .hidden
            .map(HiddenParts::sorted)
            .filter(|h| !h.is_empty());
        self
    }
}

/// A single stamp evaluated by the rasterizer.
///
/// The stamp lives in the view plane: `right` and `up` are unit vectors spanning it (rotated by
/// the brush angle), `forward` is the view direction. A surface point `p` maps to stamp
/// coordinates `u = dot(p - center, right) / radius`, `v = dot(p - center, up) / (radius * aspect)`
/// and depth `w = dot(p - center, forward) / radius`; the falloff uses `|(u, v, w)|`, so a round,
/// unrotated stamp is the 3D sphere footprint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dab {
    pub center: Vec3,
    pub normal: Vec3,
    pub view_dir: Vec3,
    pub radius: f32,
    pub flow: f32,
    pub right: Vec3,
    pub up: Vec3,
    pub aspect: f32,
    /// Movement since the previous dab of the same symmetric copy (zero at a segment start).
    /// Smudge drags paint along it.
    pub travel: Vec3,
    /// A polygon-fill dab: covers the stroke's fill triangles at full strength.
    pub fill: bool,
    /// Movement since the previous dab in UV-space view units, for strokes painted in the 2D
    /// view (zero otherwise). Smudge drags along it there.
    pub travel_view: glam::Vec2,
    /// How far the stroke's opacity is reached (1 = all the way).
    pub opacity: f32,
    /// Which of the brush's shapes the dab has (see [`BrushParams::shapes`]).
    pub shape: u8,
    /// The dab's random numbers for [`crate::Variation`], in `[-1, 1]`.
    pub vary: [f32; 5],
}

impl Dab {
    /// Stamp coordinates `(u, v, w)` of point `p` (see the type documentation).
    pub fn stamp_coords(&self, p: Vec3) -> Vec3 {
        let d = p - self.center;
        let forward = self.right.cross(self.up);
        Vec3::new(
            d.dot(self.right) / self.radius,
            d.dot(self.up) / (self.radius * self.aspect),
            d.dot(forward) / self.radius,
        )
    }
}

/// Screen-aligned stamp axes for a view direction (camera up ~world +Y), rotated by `angle`
/// radians about the view direction.
pub fn view_frame(view_dir: Vec3, angle: f32) -> (Vec3, Vec3) {
    let forward = view_dir.normalize_or(-Vec3::Z);
    let reference = if forward.y.abs() > 0.999 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let right = forward.cross(reference).normalize();
    let up = right.cross(forward);
    let (s, c) = angle.sin_cos();
    (right * c + up * s, up * c - right * s)
}

/// The stamp axes `(right, up)` for an alignment, rotated by `angle` (see
/// [`crate::Alignment`]). Every frame is orthonormal; `cross(right, up)` is the stamp's depth axis.
fn stamp_frame(
    alignment: crate::Alignment,
    view_dir: Vec3,
    normal: Vec3,
    s: &StrokeSample,
    direction: Option<Vec3>,
    angle: f32,
) -> (Vec3, Vec3) {
    use crate::Alignment;
    if alignment == Alignment::Camera {
        return view_frame(view_dir, angle);
    }
    // The tangent plane, facing away from the surface like the view direction does.
    let forward = -normal;
    let (view_right, _) = view_frame(view_dir, 0.0);
    let reference = match alignment {
        Alignment::Uv => s.tangent.map(Vec3::from).unwrap_or(view_right),
        Alignment::Path => direction.unwrap_or(view_right),
        _ => view_right,
    };
    let mut right = reference - forward * reference.dot(forward);
    if right.length_squared() < 1e-12 {
        right = view_right - forward * view_right.dot(forward);
    }
    let right = right.normalize_or(forward.any_orthonormal_vector());
    let up = forward.cross(right);
    let (sn, cs) = angle.sin_cos();
    (right * cs + up * sn, up * cs - right * sn)
}

/// Deterministic random number in `[0, 1)` for dab `index` of a stroke with `seed`, stream `k`.
fn random(seed: u64, index: u64, k: u64) -> f32 {
    let mut z = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(index.wrapping_mul(0xD1B5_4A32_D192_ED03))
        .wrapping_add(k.wrapping_mul(0x8CB9_2BA7_2F3D_8DD7));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

/// Converts a stream of samples into evenly spaced dabs, with the brush's shape, dynamics
/// (seeded per stroke, so replay is identical) and symmetric copies. Used both live (one sample
/// at a time) and for replay, so both produce identical dabs.
#[derive(Debug, Clone)]
pub struct DabWalker {
    brush: BrushParams,
    seed: u64,
    /// Dabs placed so far (before symmetry); indexes the random streams.
    count: u64,
    last: Option<StrokeSample>,
    /// Distance along the path still to travel before the next dab.
    until_next: f32,
    symmetry: Vec<glam::Mat3>,
    /// Previous dab centre of each symmetric copy (for [`Dab::travel`]).
    previous: Vec<Option<Vec3>>,
    /// Texture coordinates of the previous dab (2D-view strokes, for [`Dab::travel_view`]).
    previous_uv: Option<glam::Vec2>,
    /// The proportions of the 2D view ([`crate::StrokeView::aspect`]).
    aspect: f32,
    /// Distance travelled along the stroke.
    travelled: f32,
    /// The distance fade-ins of older strokes go by (see [`BrushParams::measured_fades`]).
    counted: f32,
    /// Length of the whole stroke once it is known: its end tapers then.
    length: Option<f32>,
}

impl DabWalker {
    pub fn new(brush: BrushParams, seed: u64) -> Self {
        let brush = brush.sanitized();
        DabWalker {
            previous: vec![None; brush.symmetry.transforms().len()],
            previous_uv: None,
            aspect: 1.0,
            travelled: 0.0,
            counted: 0.0,
            length: None,
            symmetry: brush.symmetry.transforms(),
            brush,
            seed,
            count: 0,
            last: None,
            until_next: 0.0,
        }
    }

    /// The view the stroke is painted in.
    pub fn seen_in(mut self, view: Option<&crate::StrokeView>) -> Self {
        self.aspect = view.map_or(1.0, |v| v.aspect);
        self
    }

    /// Tells the walker that the samples to come are the finished stroke `samples`, so that its
    /// end can taper. (A stroke being painted has no end yet: it is painted again, tapered, when
    /// it is finished.)
    pub fn finished(mut self, samples: &[StrokeSample]) -> Self {
        if self.brush.tapers_out() && !samples.is_empty() {
            self.length = Some(
                samples
                    .windows(2)
                    .filter(|w| !w[1].segment_start)
                    .map(|w| w[0].position.distance(w[1].position))
                    .sum(),
            );
        }
        self
    }

    /// Places one dab at `s` (moving in `direction`, if known) and its symmetric copies.
    fn place(&mut self, s: &StrokeSample, direction: Option<Vec3>, out: &mut Vec<Dab>) {
        let b = &self.brush;
        let (seed, i) = (self.seed, self.count);
        self.count += 1;
        let view_dir = s.view_dir.normalize_or(-s.normal);
        let normal = s.normal.normalize_or(-view_dir);
        let mut angle = b.angle_deg.to_radians();
        if b.follow_path
            && b.alignment == crate::Alignment::Camera
            && let Some(dir) = direction
        {
            let (right, up) = view_frame(view_dir, 0.0);
            let (x, y) = (dir.dot(right), dir.dot(up));
            if x * x + y * y > 1e-12 {
                angle += y.atan2(x);
            }
        }
        angle += b.angle_jitter * std::f32::consts::PI * (2.0 * random(seed, i, 1) - 1.0);
        let base_radius = self.base_radius(s);
        let mut radius = base_radius;
        radius *= (1.0 + b.size_jitter * (2.0 * random(seed, i, 0) - 1.0)).max(0.05);
        let mut flow = b.flow_at(s.pressure) * (1.0 - b.flow_jitter * random(seed, i, 2));
        // Fade-ins over the first stretch of the stroke.
        let gone = if b.measured_fades {
            self.travelled
        } else {
            self.counted
        };
        let ramp = |radii: f32| {
            if radii <= 0.0 {
                1.0
            } else {
                (gone / (radii * base_radius)).clamp(0.0, 1.0)
            }
        };
        radius *= ramp(b.size_fade_in).max(0.02);
        flow *= ramp(b.flow_fade_in);
        // Fade-outs over the last stretch, at most half of a short stroke.
        let ramp_out = |radii: f32| match self.length {
            Some(length) if radii > 0.0 && length > 0.0 => {
                let over = (radii * base_radius).min(length * 0.5);
                ((length - self.travelled) / over).clamp(0.0, 1.0)
            }
            _ => 1.0,
        };
        if b.tapers_out() {
            radius *= ramp_out(b.size_fade_out).max(0.02);
        }
        let opacity = s.opacity.unwrap_or(1.0).clamp(0.0, 1.0) * ramp_out(b.opacity_fade_out);
        let (_, shapes) = b.shapes();
        let shape = if shapes > 1 {
            ((random(seed, i, 5) * shapes as f32) as usize).min(shapes - 1) as u8
        } else {
            0
        };
        let vary = if b.variation.is_off() {
            [0.0; 5]
        } else {
            std::array::from_fn(|k| 2.0 * random(seed, i, 6 + k as u64) - 1.0)
        };
        let (right, up) = stamp_frame(b.alignment, view_dir, normal, s, direction, angle);
        let mut center = s.position;
        if b.scatter > 0.0 {
            // Uniform in a disk of `scatter` radii, in the view plane.
            let a = std::f32::consts::TAU * random(seed, i, 3);
            let d = b.scatter * base_radius * random(seed, i, 4).sqrt();
            let (rx, ry) = view_frame(view_dir, 0.0);
            center += (rx * a.cos() + ry * a.sin()) * d;
        }
        let base = Dab {
            center,
            normal: s.normal.normalize_or(Vec3::Y),
            view_dir,
            radius,
            flow,
            right,
            up,
            aspect: b.aspect,
            travel: Vec3::ZERO,
            fill: false,
            travel_view: glam::Vec2::ZERO,
            opacity,
            shape,
            vary,
        };
        let uv = s.uv.map(glam::Vec2::from);
        let travel_view = match (direction, uv, self.previous_uv) {
            (Some(_), Some(uv), Some(prev)) => {
                let at = |uv| crate::image::uv_to_view(uv, self.aspect);
                at(uv) - at(prev)
            }
            _ => glam::Vec2::ZERO,
        };
        self.previous_uv = uv;
        let c = Vec3::from(b.symmetry.center);
        for (m, previous) in self.symmetry.iter().zip(&mut self.previous) {
            let center = c + *m * (base.center - c);
            let travel = match (direction, *previous) {
                (Some(_), Some(p)) => center - p,
                _ => Vec3::ZERO,
            };
            *previous = Some(center);
            out.push(Dab {
                center,
                normal: *m * base.normal,
                view_dir: *m * base.view_dir,
                right: *m * base.right,
                up: *m * base.up,
                travel,
                travel_view,
                ..base
            });
        }
    }

    /// The radius at a sample before dynamics: the sample's own (screen-sized brushes), or
    /// the brush's at its pressure.
    fn base_radius(&self, s: &StrokeSample) -> f32 {
        match s.radius {
            Some(r) if r.is_finite() && r > 0.0 => r,
            _ => self.brush.radius_at(s.pressure),
        }
    }

    fn spacing(&self, s: &StrokeSample) -> f32 {
        (2.0 * self.base_radius(s) * self.brush.spacing).max(1e-6)
    }

    /// Feeds the next sample, appending any dabs it produces to `out`.
    pub fn push(&mut self, sample: StrokeSample, out: &mut Vec<Dab>) {
        let prev = match self.last {
            Some(prev) if !sample.segment_start => prev,
            _ => {
                self.place(&sample, None, out);
                self.until_next = self.spacing(&sample);
                self.last = Some(sample);
                return;
            }
        };
        let delta = sample.position - prev.position;
        let length = delta.length();
        let before = self.travelled;
        let mut travelled = 0.0;
        while length > 0.0 && travelled + self.until_next <= length {
            travelled += self.until_next;
            let t = travelled / length;
            let lerp = |a: f32, b: f32| a + (b - a) * t;
            self.counted += self.until_next;
            self.travelled = before + travelled;
            let s = StrokeSample {
                position: prev.position.lerp(sample.position, t),
                normal: prev.normal.lerp(sample.normal, t),
                view_dir: prev.view_dir.lerp(sample.view_dir, t),
                pressure: lerp(prev.pressure, sample.pressure),
                time: lerp(prev.time, sample.time),
                surface: None,
                segment_start: false,
                tangent: sample.tangent.or(prev.tangent),
                radius: match (prev.radius, sample.radius) {
                    (Some(a), Some(b)) => Some(lerp(a, b)),
                    (a, b) => b.or(a),
                },
                opacity: match (prev.opacity, sample.opacity) {
                    (None, None) => None,
                    (a, b) => Some(lerp(a.unwrap_or(1.0), b.unwrap_or(1.0))),
                },
                uv: match (prev.uv, sample.uv) {
                    (Some(a), Some(b)) => {
                        Some(glam::Vec2::from(a).lerp(glam::Vec2::from(b), t).to_array())
                    }
                    _ => None,
                },
            };
            self.place(&s, Some(delta), out);
            self.until_next = self.spacing(&s);
        }
        self.until_next -= length - travelled;
        self.travelled = before + length;
        self.last = Some(sample);
    }
}

impl Stroke {
    /// Every project resource the stroke references: its brush's alphas and grain, projected
    /// images and stencil.
    pub fn resources(&self) -> Vec<crate::ResourceId> {
        let mut out: Vec<crate::ResourceId> = self
            .brush
            .alphas()
            .filter_map(|a| match a {
                crate::BrushAlpha::Image(id) => Some(id),
                _ => None,
            })
            .collect();
        if let Some(p) = &self.options.projection {
            out.extend(p.images.values().copied());
        }
        if let Some(s) = &self.options.stencil {
            out.push(s.image);
        }
        out.extend(self.options.mask);
        if let Some(PathShape::Ribbon { ribbon }) = self.options.path.as_ref().map(|p| p.shape)
            && let crate::TextureSource::Image(id) = ribbon.picture
        {
            out.push(id);
        }
        out
    }

    /// Uses, for each resource the stroke references ([`Stroke::resources`]), the one `f` says.
    pub fn map_resources(&mut self, f: &dyn Fn(crate::ResourceId) -> crate::ResourceId) {
        self.brush = self.brush.with_alphas(|a| match a {
            crate::BrushAlpha::Image(id) => crate::BrushAlpha::Image(f(id)),
            other => other,
        });
        if let Some(p) = &mut self.options.projection {
            p.images.values_mut().for_each(|id| *id = f(*id));
        }
        if let Some(s) = &mut self.options.stencil {
            s.image = f(s.image);
        }
        if let Some(id) = &mut self.options.mask {
            *id = f(*id);
        }
        if let Some(PathShape::Ribbon { ribbon }) = self.options.path.as_mut().map(|p| &mut p.shape)
            && let crate::TextureSource::Image(id) = &mut ribbon.picture
        {
            *id = f(*id);
        }
    }

    pub fn dabs(&self) -> Vec<Dab> {
        let mut walker = DabWalker::new(self.brush, self.seed)
            .seen_in(self.view.as_ref())
            .finished(&self.samples);
        let mut out = Vec::new();
        for &s in &self.samples {
            walker.push(s, &mut out);
        }
        out
    }

    pub fn value(&self, channel: Channel) -> Option<Vec4> {
        self.values.get(&channel).map(|v| Vec4::from(*v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(points: &[[f32; 3]], closed: bool) -> StrokePath {
        StrokePath {
            shape: PathShape::Line,
            points: points
                .iter()
                .map(|&p| PathPoint::new(Vec3::from(p), Vec3::Z, None))
                .collect(),
            closed,
        }
    }

    #[test]
    fn a_paths_curve_passes_through_its_points() {
        // No points, one point.
        assert!(path(&[], false).curve(0.1).is_empty());
        let one = path(&[[1.0, 2.0, 0.0]], true).curve(0.1);
        assert_eq!((one.len(), one[0].position), (1, Vec3::new(1.0, 2.0, 0.0)));
        // Points in a line give the line, from the first to the last, in steps no longer than
        // asked for.
        let line = path(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]], false).curve(0.25);
        assert_eq!(line[0].position, Vec3::ZERO);
        assert_eq!(line[line.len() - 1].position, Vec3::new(3.0, 0.0, 0.0));
        for pair in line.windows(2) {
            let (a, b) = (pair[0].position, pair[1].position);
            assert!(a.y.abs() < 1e-5 && b.x > a.x, "{a} {b}");
            assert!(a.distance(b) <= 0.3, "{a} {b}");
        }
        // A bent path: every point is on the curve, the curve is smooth (no step turns far
        // from the one before), and it stays near its points (no overshoot or loop).
        let bent = path(
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [2.5, 1.0, 0.0],
            ],
            false,
        );
        let curve = bent.curve(0.05);
        for p in &bent.points {
            assert!(
                curve.iter().any(|c| c.position.distance(p.position) < 1e-5),
                "{} is on the curve",
                p.position
            );
        }
        for w in curve.windows(3) {
            let (a, b) = (
                (w[1].position - w[0].position).normalize(),
                (w[2].position - w[1].position).normalize(),
            );
            assert!(a.dot(b) > 0.9, "a corner at {}", w[1].position);
        }
        for c in &curve {
            let q = c.position;
            assert!(q.x > -0.2 && q.x < 2.7 && q.y > -0.3 && q.y < 1.3, "{q}");
            assert_eq!((c.normal, c.size, c.opacity), (Vec3::Z, 1.0, 1.0));
        }
        // Closed: back at the first point, round all of them; two points cannot close.
        let ring = path(
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            true,
        );
        assert!(ring.is_loop());
        let curve = ring.curve(0.05);
        assert_eq!(curve[0].position, curve[curve.len() - 1].position);
        assert!(
            curve
                .iter()
                .any(|c| c.position.distance(Vec3::new(0.0, 1.0, 0.0)) < 1e-5)
        );
        let open = path(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], true);
        assert!(!open.is_loop());
        assert_eq!(open.curve(0.5).len(), 3);
        // Points in one place and a huge path are bounded work.
        let same = path(&[[1.0, 1.0, 1.0]; 3], false).curve(0.1);
        assert!(same.iter().all(|c| c.position.is_finite()) && same.len() == 3);
        let long = path(&[[0.0, 0.0, 0.0], [1e6, 0.0, 0.0], [2e6, 5.0, 0.0]], false).curve(1e-3);
        assert!(long.len() <= MAX_PATH_SAMPLES, "{}", long.len());
        // (With longer steps, all of them alike, instead of one from where it ran out to the end.)
        let zigzag: Vec<[f32; 3]> = (0..16)
            .map(|k| [k as f32, 10.0 * (k % 2) as f32, 0.0])
            .collect();
        let thin = path(&zigzag, false);
        let curve = thin.curve(1e-3);
        assert!(
            (15_000..=MAX_PATH_SAMPLES).contains(&curve.len()),
            "{}",
            curve.len()
        );
        for w in curve.windows(2) {
            assert!(w[0].position.distance(w[1].position) < 0.03);
        }
        for p in &thin.points {
            assert!(curve.iter().any(|c| c.position.distance(p.position) < 1e-3));
        }
        // A stroke keeps its path when it is saved.
        let mut options = StrokeOptions::default();
        assert!(options.is_default());
        options.path = Some(ring.clone());
        assert!(!options.is_default());
        let json = serde_json::to_string(&options).expect("json");
        let back: StrokeOptions = serde_json::from_str(&json).expect("parse");
        assert_eq!(back.path, Some(ring));
    }

    #[test]
    fn a_paths_points_have_sizes_handles_and_corners() {
        let mut p = path(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], false);
        p.points[1].size = 3.0;
        p.points[2].opacity = 0.0;
        let curve = p.curve(0.05);
        let near = |x: f32, y: f32| {
            let q = Vec3::new(x, y, 0.0);
            *curve
                .iter()
                .min_by(|a, b| a.position.distance(q).total_cmp(&b.position.distance(q)))
                .expect("points")
        };
        assert_eq!(near(0.0, 0.0).size, 1.0);
        assert_eq!(near(1.0, 0.0).size, 3.0);
        assert!((1.7..2.3).contains(&near(0.5, 0.0).size));
        assert_eq!((near(1.0, 1.0).size, near(1.0, 1.0).opacity), (1.0, 0.0));
        // The handles a smooth point would have make the curve it has.
        let smooth = p.curve(0.05);
        let mut handled = p.clone();
        handled.points[1].handle = Some(p.handle(1));
        for (a, b) in smooth.iter().zip(&handled.curve(0.05)) {
            assert!(
                a.position.distance(b.position) < 0.02,
                "{} {}",
                a.position,
                b.position
            );
        }
        // Corners all along: straight lines between the points.
        for q in &mut p.points {
            q.handle = Some(Vec3::ZERO);
        }
        for c in p.curve(0.05) {
            let q = c.position;
            assert!(q.y.abs() < 1e-5 || (q.x - 1.0).abs() < 1e-5, "{q}");
        }
        // A handle pulls the curve its way: up through the middle point.
        p.points[1].handle = Some(Vec3::Y * 0.5);
        assert!(p.curve(0.05).iter().any(|c| c.position.y < -0.05));
        // A point from before has none of it, and saves as it was.
        let old = r#"{"position":[0.0,0.0,0.0],"normal":[0.0,0.0,1.0]}"#;
        let point: PathPoint = serde_json::from_str(old).expect("loads");
        assert_eq!((point.size, point.opacity, point.handle), (1.0, 1.0, None));
        assert_eq!(serde_json::to_string(&point).expect("json"), old);
    }

    fn sample(x: f32, pressure: f32) -> StrokeSample {
        StrokeSample {
            tangent: None,
            radius: None,
            uv: None,
            position: Vec3::new(x, 0.0, 0.0),
            normal: Vec3::Z,
            view_dir: -Vec3::Z,
            pressure,
            time: 0.0,
            surface: None,
            opacity: None,
            segment_start: false,
        }
    }

    #[test]
    fn dabs_are_evenly_spaced_regardless_of_sampling() {
        let brush = BrushParams {
            radius: 0.5,
            spacing: 0.1,
            pressure_size: false,
            ..Default::default()
        };
        let coarse = Stroke {
            tool: Tool::Paint,
            brush,
            values: ChannelValues::new(),
            seed: 0,
            samples: vec![sample(0.0, 1.0), sample(1.05, 1.0)],
            view: None,
            options: StrokeOptions::default(),
        };
        let fine = Stroke {
            samples: (0..=37)
                .map(|i| sample(1.05 * i as f32 / 37.0, 1.0))
                .collect(),
            ..coarse.clone()
        };
        let a: Vec<f32> = coarse.dabs().iter().map(|d| d.center.x).collect();
        let b: Vec<f32> = fine.dabs().iter().map(|d| d.center.x).collect();
        assert_eq!(a.len(), 11);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-5);
        }
    }

    #[test]
    fn segment_start_breaks_interpolation() {
        let brush = BrushParams {
            radius: 0.5,
            spacing: 0.1,
            pressure_size: false,
            ..Default::default()
        };
        let jump = StrokeSample {
            segment_start: true,
            ..sample(10.0, 1.0)
        };
        let s = Stroke {
            tool: Tool::Paint,
            brush,
            values: ChannelValues::new(),
            seed: 0,
            samples: vec![sample(0.0, 1.0), jump],
            view: None,
            options: StrokeOptions::default(),
        };
        let xs: Vec<f32> = s.dabs().iter().map(|d| d.center.x).collect();
        assert_eq!(xs, [0.0, 10.0]);
    }

    #[test]
    fn single_click_produces_one_dab() {
        let s = Stroke {
            tool: Tool::Paint,
            brush: BrushParams::default(),
            values: ChannelValues::new(),
            seed: 0,
            samples: vec![sample(0.0, 0.5)],
            view: None,
            options: StrokeOptions::default(),
        };
        assert_eq!(s.dabs().len(), 1);
    }

    #[test]
    fn stroke_serializes_round_trip() {
        let mut values = ChannelValues::new();
        values.insert(Channel::BaseColor, [1.0, 0.0, 0.0, 1.0]);
        let s = Stroke {
            tool: Tool::Erase,
            brush: BrushParams::default(),
            values,
            seed: 42,
            samples: vec![sample(0.0, 0.5), sample(0.3, 1.0)],
            view: None,
            options: StrokeOptions::default(),
        };
        let json = serde_json::to_string(&s).expect("serialize");
        let back: Stroke = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(s, back);
    }
}
