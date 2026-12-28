//! CPU reference rasterizer: applies strokes to a paint layer's channel textures.
//!
//! This implementation is the correctness reference that any GPU implementation must match
//! within documented tolerances.

use crate::alpha::{AlphaImage, AlphaLibrary, BrushAlpha};
use crate::brush::{MAX_SHAPES, Tool, Variation, falloff};
use crate::image::{
    Decode, ImageLibrary, Placement, Projection, RgbaImage, Stencil, StrokeView, ViewFrame,
    ViewSpace, image_deposit, view_to_uv,
};
use crate::stroke::{Dab, DabWalker, Stroke, StrokeOptions, StrokeSample};
use crate::texel_map::TexelMap;
use cadmium_material::Channel;
use cadmium_mesh::{Bvh, SurfaceMesh};
use glam::Vec4;
use std::collections::BTreeMap;

/// A paint layer's pixels: one premultiplied RGBA buffer per channel the layer has touched.
/// `xyz` holds the premultiplied value, `w` the layer's coverage for that channel.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerRaster {
    width: u32,
    height: u32,
    channels: BTreeMap<Channel, Vec<Vec4>>,
}

impl LayerRaster {
    pub fn new(width: u32, height: u32) -> Self {
        LayerRaster {
            width,
            height,
            channels: BTreeMap::new(),
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn channel(&self, channel: Channel) -> Option<&[Vec4]> {
        self.channels.get(&channel).map(Vec::as_slice)
    }

    /// The channel's buffer, allocated transparent on first use.
    pub fn channel_mut(&mut self, channel: Channel) -> &mut [Vec4] {
        let n = (self.width * self.height) as usize;
        self.channels
            .entry(channel)
            .or_insert_with(|| vec![Vec4::ZERO; n])
    }

    /// Mutable buffers for `channels` (allocated if needed), in ascending channel order.
    /// `channels` must be sorted and free of duplicates.
    pub fn channels_mut(&mut self, channels: &[Channel]) -> Vec<&mut [Vec4]> {
        let n = (self.width * self.height) as usize;
        for c in channels {
            self.channels
                .entry(*c)
                .or_insert_with(|| vec![Vec4::ZERO; n]);
        }
        self.channels
            .iter_mut()
            .filter(|(c, _)| channels.contains(c))
            .map(|(_, v)| v.as_mut_slice())
            .collect()
    }

    pub fn channels(&self) -> impl Iterator<Item = (Channel, &[Vec4])> {
        self.channels.iter().map(|(c, v)| (*c, v.as_slice()))
    }

    pub fn clear(&mut self) {
        self.channels.clear();
    }
}

/// Texel-space rectangle `[x0, x1) * [y0, y1)` that changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirtyRect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl DirtyRect {
    pub const EMPTY: DirtyRect = DirtyRect {
        x0: u32::MAX,
        y0: u32::MAX,
        x1: 0,
        y1: 0,
    };

    pub fn is_empty(&self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1
    }

    pub fn include(&mut self, x: u32, y: u32) {
        self.x0 = self.x0.min(x);
        self.y0 = self.y0.min(y);
        self.x1 = self.x1.max(x + 1);
        self.y1 = self.y1.max(y + 1);
    }

    pub fn union(self, o: DirtyRect) -> DirtyRect {
        DirtyRect {
            x0: self.x0.min(o.x0),
            y0: self.y0.min(o.y0),
            x1: self.x1.max(o.x1),
            y1: self.y1.max(o.y1),
        }
    }
}

/// The composited result of the layers below a layer (finished, straight values with `w = 1`),
/// for strokes that sample all layers. Channels absent from the map are treated as transparent.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BelowMaps {
    pub channels: BTreeMap<Channel, Vec<Vec4>>,
}

/// `layer` (premultiplied, coverage in `w`) over the opaque `below` value: what the layer
/// shows on top of the stack below it.
pub fn over_below(layer: Vec4, below: Vec4) -> Vec4 {
    layer + below.truncate().extend(1.0) * (1.0 - layer.w)
}

/// Everything a stroke needs to know about the surface it paints on.
#[derive(Debug, Clone, Copy)]
pub struct PaintTarget<'a> {
    pub surface: &'a SurfaceMesh,
    /// BVH over all of `surface`'s triangles (indices must match).
    pub bvh: &'a Bvh,
    pub map: &'a TexelMap,
    /// Brush alphas the strokes may use.
    pub alphas: &'a AlphaLibrary,
    /// Projection and stencil images the strokes may use.
    pub images: &'a ImageLibrary,
    /// Material slot of the Texture Set being painted: surface lookups (clone, smudge, blur)
    /// ignore other Texture Sets.
    pub material: u32,
    /// The layers below the painted raster, for strokes that sample all layers.
    pub below: Option<&'a BelowMaps>,
}

const NO_SLOT: u32 = u32::MAX;

/// Number of taps of the blur kernel.
pub const BLUR_TAPS: usize = 16;

/// Blur kernel tap `k`: offset in the dab's stamp plane (unit disk, Vogel spiral) and weight
/// (Gaussian). The GPU brush receives this exact table.
pub fn blur_tap(k: usize) -> (glam::Vec2, f32) {
    let r = ((k as f32 + 0.5) / BLUR_TAPS as f32).sqrt();
    let a = k as f32 * 2.399_963;
    (
        glam::Vec2::new(r * a.cos(), r * a.sin()),
        (-2.0 * r * r).exp(),
    )
}

/// A stroke's constant settings, shared by the CPU rasterizer and the GPU brush.
#[derive(Debug, Clone)]
pub struct StrokeSetup {
    pub tool: Tool,
    pub hardness: f32,
    pub opacity: f32,
    /// Surface points whose shading normal (interpolated across their triangle) has a cosine
    /// with the direction to the viewer at or below this are not painted (backface/grazing
    /// rejection; see [`facing_normal`]).
    pub cos_limit: f32,
    /// Channel values deposited, in channel order.
    pub values: Vec<(Channel, Vec4)>,
    /// Stamp shapes, one of which each dab has ([`Dab::shape`]).
    pub shapes: [BrushAlpha; MAX_SHAPES],
    /// The texture under the stamp, with its repeat's side in world units (none: off).
    pub grain: Option<(BrushAlpha, f32, f32)>,
    pub variation: Variation,
    pub view: Option<StrokeView>,
    pub options: StrokeOptions,
    /// Paint only surfaces the camera sees (see [`crate::BrushParams::occlusion`]).
    pub occlusion: bool,
}

impl StrokeSetup {
    pub fn new(stroke: &Stroke) -> Self {
        let brush = stroke.brush.sanitized();
        StrokeSetup {
            tool: stroke.tool,
            hardness: brush.hardness,
            opacity: brush.opacity,
            // Small epsilon so surfaces exactly edge-on at 90 degrees are excluded.
            cos_limit: brush.backface_angle_deg.to_radians().cos() + 1e-4,
            values: stroke
                .values
                .iter()
                .map(|(c, v)| (*c, Vec4::from(*v)))
                .collect(),
            shapes: brush.shapes().0,
            grain: (!brush.grain.is_off()).then(|| {
                let side = brush.grain.scale * brush.radius;
                (brush.grain.texture, side, brush.grain.depth)
            }),
            variation: brush.variation,
            view: stroke.view,
            options: stroke.options.clone().sanitized(),
            occlusion: brush.occlusion,
        }
    }

    /// The projection, when the stroke paints one (only the paint tool projects).
    pub fn projection(&self) -> Option<&Projection> {
        self.options
            .projection
            .as_ref()
            .filter(|_| self.tool == Tool::Paint)
    }

    /// Whether the stroke paints only surfaces its camera sees.
    pub fn occludes(&self) -> bool {
        self.occlusion && self.view.is_some_and(|v| v.space == ViewSpace::Camera)
    }

    /// Whether the stroke reads the layers below (clone, smudge and blur with
    /// [`StrokeOptions::sample_all`]).
    pub fn samples_below(&self) -> bool {
        self.options.sample_all && self.tool.reads_layer()
    }

    /// Whether a texel's new value depends on which surface point it represents (the tool
    /// reads the layer, or an image is projected), so overlapping samples must be resolved
    /// deterministically.
    pub fn positional(&self) -> bool {
        self.tool.reads_layer()
            || self.projection().is_some()
            || self.options.stencil.is_some()
            || self.occludes()
            || self.grain.is_some()
    }

    /// Whether what dabs deposit into stroke channel `k` differs from dab to dab, so that a
    /// dab's paint covers the ones before it only as far as it is strong itself.
    pub fn varies(&self, k: usize) -> bool {
        let channel = self.values[k].0;
        self.tool == Tool::Paint
            && self.variation.varies(channel)
            && !self
                .projection()
                .is_some_and(|p| p.images.contains_key(&channel))
    }

    /// What `dab` deposits into stroke channel `k` (straight), images aside. The GPU brush is
    /// given these values with each dab.
    pub fn dab_value(&self, k: usize, dab: &Dab) -> Vec4 {
        let (channel, value) = self.values[k];
        if self.varies(k) {
            self.variation.apply(channel, value, dab.vary)
        } else {
            value
        }
    }

    /// Appends the triangles `dab` can paint: the polygon-fill selection, or those within
    /// reach of its sphere (including the gutter extrapolation) facing the viewer within the
    /// brush's backface limit.
    pub fn triangles(&self, target: PaintTarget<'_>, dab: &Dab, out: &mut Vec<u32>) {
        if dab.fill {
            let n = target.map.triangle_count() as u32;
            if let Some(fill) = &self.options.fill {
                out.extend(fill.iter().copied().filter(|&t| t < n));
            }
        } else {
            let from = out.len();
            dab_triangles(target, dab, self.cos_limit, out);
            if let Some(hidden) = &self.options.hidden {
                let mut k = 0;
                out.retain(|&t| {
                    k += 1;
                    k <= from || !hidden.hides_triangle(target.surface, t)
                });
            }
        }
    }

    /// The first surface along a ray that was not hidden when the stroke was painted.
    pub fn first_hit(
        &self,
        target: PaintTarget<'_>,
        origin: glam::Vec3,
        dir: glam::Vec3,
    ) -> Option<cadmium_mesh::RayHit> {
        match &self.options.hidden {
            None => target.bvh.intersect(origin, dir, 1.0),
            Some(hidden) => target.bvh.intersect_where(origin, dir, 1.0, |t| {
                !hidden.hides_triangle(target.surface, t)
            }),
        }
    }
}

/// A stroke's settings and the dabs generated from its samples but not yet applied. Shared by
/// the CPU rasterizer ([`StrokeSession`]) and the GPU brush, so both stamp identical dabs.
#[derive(Debug, Clone)]
pub struct DabQueue {
    pub setup: StrokeSetup,
    brush: crate::BrushParams,
    walker: DabWalker,
    queue: std::collections::VecDeque<Dab>,
    scratch: Vec<Dab>,
    fill_placed: bool,
}

impl DabQueue {
    /// The dabs of `stroke`, whose samples are still to be pushed. A stroke that has its samples
    /// already is a finished one, whose end tapers if its brush says so.
    pub fn new(stroke: &Stroke) -> Self {
        let brush = stroke.brush.sanitized();
        DabQueue {
            setup: StrokeSetup::new(stroke),
            brush,
            walker: DabWalker::new(brush, stroke.seed)
                .seen_in(stroke.view.as_ref())
                .finished(&stroke.samples),
            queue: std::collections::VecDeque::new(),
            scratch: Vec::new(),
            fill_placed: false,
        }
    }

    /// Converts a sample into dabs (queued, not applied). A polygon-fill stroke becomes a
    /// single fill dab at its first sample.
    pub fn push(&mut self, sample: StrokeSample) {
        if self.setup.options.fill.is_some() {
            if !std::mem::replace(&mut self.fill_placed, true) {
                let view_dir = sample.view_dir.normalize_or(-sample.normal);
                let (right, up) = crate::view_frame(view_dir, 0.0);
                self.queue.push_back(Dab {
                    center: sample.position,
                    normal: sample.normal.normalize_or(glam::Vec3::Y),
                    view_dir,
                    radius: self.brush.radius,
                    flow: self.brush.flow,
                    right,
                    up,
                    aspect: 1.0,
                    travel: glam::Vec3::ZERO,
                    fill: true,
                    travel_view: glam::Vec2::ZERO,
                    opacity: 1.0,
                    shape: 0,
                    vary: [0.0; 5],
                });
            }
            return;
        }
        self.scratch.clear();
        self.walker.push(sample, &mut self.scratch);
        self.queue.extend(self.scratch.drain(..));
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    pub fn pop(&mut self) -> Option<Dab> {
        self.queue.pop_front()
    }

    /// Takes every queued dab.
    pub fn drain(&mut self) -> Vec<Dab> {
        self.queue.drain(..).collect()
    }
}

/// Strength of `dab` at surface point `p`: radial falloff over the stamp coordinates times the
/// alpha. The GPU brush (`stamp` in `brush.wgsl`) computes the same.
pub fn stamp(dab: &Dab, p: glam::Vec3, hardness: f32, alpha: Option<&AlphaImage>) -> f32 {
    let q = dab.stamp_coords(p);
    let f = falloff(q.length(), hardness);
    match alpha {
        Some(a) if f > 0.0 => f * a.sample(q.x, q.y),
        _ => f,
    }
}

/// Appends to `out` the triangles a dab can paint: within reach of its sphere (including the
/// gutter extrapolation) and facing the viewer within the brush's backface limit somewhere
/// (the face, or a corner's shading normal). Which of their points are painted is decided per
/// point ([`dab_faces`]), so a stroke's edge at the silhouette follows the smooth surface, not
/// the triangles.
pub fn dab_triangles(target: PaintTarget<'_>, dab: &Dab, cos_limit: f32, out: &mut Vec<u32>) {
    let map = target.map;
    let toward_viewer = -dab.view_dir;
    target
        .bvh
        .for_each_in_sphere(dab.center, dab.radius + map.gutter_reach(), |tri| {
            let faces = |n: glam::Vec3| n.normalize_or_zero().dot(toward_viewer) > cos_limit;
            let corners = target.surface.triangle_normals(tri);
            if faces(map.face_normal(tri)) || corners.into_iter().any(faces) {
                out.push(tri);
            }
        });
}

/// The shading normal at `p` on (or, for gutter samples, beside) the triangle with corners
/// `positions` and corner normals `normals`: the normals interpolated at `p`'s barycentric
/// coordinates (clamped to the triangle), normalized; the face normal where they cancel. The GPU
/// brush (`facing_normal` in `brush.wgsl`) computes the same.
pub fn facing_normal(
    positions: [glam::Vec3; 3],
    normals: [glam::Vec3; 3],
    p: glam::Vec3,
) -> glam::Vec3 {
    let [a, b, c] = positions;
    let (v0, v1, v2) = (b - a, c - a, p - a);
    let (d00, d01, d11) = (v0.dot(v0), v0.dot(v1), v1.dot(v1));
    let (d20, d21) = (v2.dot(v0), v2.dot(v1));
    let denom = d00 * d11 - d01 * d01;
    let face = v0.cross(v1).normalize_or_zero();
    if denom <= 0.0 {
        return face;
    }
    let v = ((d11 * d20 - d01 * d21) / denom).max(0.0);
    let w = ((d00 * d21 - d01 * d20) / denom).max(0.0);
    let u = (1.0 - v - w).max(0.0);
    let n = normals[0] * u + normals[1] * v + normals[2] * w;
    if n.length_squared() <= 1e-12 * (u + v + w) * (u + v + w) {
        return face;
    }
    n.normalize()
}

/// Whether `dab` paints surface point `p` of triangle `tri` as far as facing goes: fills paint
/// every point of their triangles; brush dabs the points whose shading normal faces the viewer
/// within `cos_limit`.
pub fn dab_faces(
    target: PaintTarget<'_>,
    dab: &Dab,
    cos_limit: f32,
    tri: u32,
    p: glam::Vec3,
) -> bool {
    dab.fill
        || facing_normal(
            target.surface.triangle_positions(tri),
            target.surface.triangle_normals(tri),
            p,
        )
        .dot(-dab.view_dir)
            > cos_limit
}

/// A stroke's settings resolved against a target (images looked up, camera inverted). The GPU
/// brush evaluates the same quantities in `brush.wgsl`.
#[derive(Debug)]
pub struct StrokeEval<'a> {
    pub setup: &'a StrokeSetup,
    pub target: PaintTarget<'a>,
    /// The stamp shapes ([`StrokeSetup::shapes`]; none: round).
    shapes: [Option<&'a AlphaImage>; MAX_SHAPES],
    /// The grain's texture, the side of its repeat (world units) and its depth.
    grain: Option<(&'a AlphaImage, f32, f32)>,
    pub frame: Option<ViewFrame>,
    stencil: Option<(&'a Stencil, &'a RgbaImage)>,
    /// The stroke's mask over the texture (see [`crate::StrokeOptions::mask`]).
    mask: Option<&'a RgbaImage>,
    /// Projected image of each stroke channel (aligned with `setup.values`).
    projected: Vec<Option<&'a RgbaImage>>,
    /// The image whose alpha limits where a projection paints (the first projected channel's).
    projection_alpha: Option<&'a RgbaImage>,
    placement: Placement,
    /// The projection maps its images across each stamp instead of the screen.
    brush_space: bool,
}

impl<'a> StrokeEval<'a> {
    pub fn new(setup: &'a StrokeSetup, target: PaintTarget<'a>) -> Self {
        let images = target.images;
        let stencil = setup
            .options
            .stencil
            .as_ref()
            .and_then(|s| Some((s, images.get(s.image)?.as_ref())));
        let projection = setup.projection();
        let projected: Vec<Option<&RgbaImage>> = setup
            .values
            .iter()
            .map(|(c, _)| {
                let id = projection?.images.get(c)?;
                images.get(*id).map(|i| i.as_ref())
            })
            .collect();
        StrokeEval {
            shapes: setup.shapes.map(|a| target.alphas.get(a)),
            grain: setup
                .grain
                .and_then(|(a, side, depth)| Some((target.alphas.get(a)?, side, depth))),
            frame: setup.view.map(|v| v.frame()),
            stencil,
            mask: setup
                .options
                .mask
                .and_then(|id| images.get(id))
                .map(|i| i.as_ref()),
            projection_alpha: projected.iter().flatten().next().copied(),
            projected,
            placement: projection.map(|p| p.placement).unwrap_or_default(),
            brush_space: projection.is_some_and(|p| p.space == crate::ProjectionSpace::Brush),
            setup,
            target,
        }
    }

    /// The stroke's strength at surface point `p` of triangle `tri` (texture coordinates `uv`)
    /// within `dab`'s reach: the stamp (1 for a fill) times [`StrokeEval::limit`].
    pub fn strength(&self, dab: &Dab, p: glam::Vec3, uv: glam::Vec2, tri: u32) -> f32 {
        let f = if dab.fill {
            1.0
        } else {
            let shape = self.shapes[dab.shape as usize % MAX_SHAPES];
            stamp(dab, p, self.setup.hardness, shape)
        };
        if f <= 0.0 || !self.visible(dab, p) {
            return 0.0;
        }
        f * self.limit(p, uv, dab, tri)
    }

    /// How much of the grain's paint reaches surface point `p` of triangle `tri`: the texture
    /// laid along each axis, blended by how far the surface faces it (`grain` in brush.wgsl).
    fn grain_at(&self, p: glam::Vec3, tri: u32) -> f32 {
        let Some((image, side, depth)) = self.grain else {
            return 1.0;
        };
        let surface = self.target.surface;
        let n = facing_normal(
            surface.triangle_positions(tri),
            surface.triangle_normals(tri),
            p,
        );
        let w = (n * n) * (n * n);
        let q = p / side;
        let g = (w.x * image.tiled(q.z, q.y)
            + w.y * image.tiled(q.x, q.z)
            + w.z * image.tiled(q.x, q.y))
            / (w.x + w.y + w.z).max(1e-6);
        1.0 - depth * (1.0 - g)
    }

    /// With occlusion on: whether the camera sees `p` (the first surface along its ray is
    /// within a small tolerance of it). Always true otherwise.
    pub fn visible(&self, dab: &Dab, p: glam::Vec3) -> bool {
        if !self.setup.occludes() {
            return true;
        }
        let Some(frame) = self.frame else {
            return true;
        };
        let Some(view) = frame.to_view(p) else {
            return false;
        };
        let (origin, dir) = frame.ray(view);
        let Some(hit) = self.setup.first_hit(self.target, origin, dir) else {
            return true;
        };
        (origin + dir * hit.t - p).length() <= occlusion_tolerance(dab.radius)
    }

    /// Where surface point `p` (texture coordinates `uv`) lies in the stroke's view.
    pub fn view_of(&self, p: glam::Vec3, uv: glam::Vec2) -> Option<glam::Vec2> {
        self.frame?.point(p, uv)
    }

    /// How much of the brush opacity the stroke may reach at `p` (of triangle `tri`): the grain
    /// times the stencil times the projected image's alpha times the stroke's texture mask (1
    /// without any). Coverage never builds up beyond it.
    pub fn limit(&self, p: glam::Vec3, uv: glam::Vec2, dab: &Dab, tri: u32) -> f32 {
        let mut l = self.grain_at(p, tri);
        if self.stencil.is_none() && self.projection_alpha.is_none() && self.mask.is_none() {
            return l;
        }
        let view = self.view_of(p, uv);
        if let Some(image) = self.mask {
            l *= image.sample(uv, Decode::Data).x;
        }
        if let Some((stencil, image)) = self.stencil {
            let Some(view) = view else {
                return 0.0;
            };
            l *= stencil.value(image, view);
        }
        if let Some(image) = self.projection_alpha {
            l *= self
                .projected_uv(image, p, uv, dab)
                .map_or(0.0, |uv| image.sample(uv, Decode::Data).w);
        }
        l
    }

    /// Where a projected image is read for surface point `p`: on screen (its placement), or
    /// across each dab's stamp when the projection is in brush space.
    fn projected_uv(
        &self,
        image: &RgbaImage,
        p: glam::Vec3,
        uv: glam::Vec2,
        dab: &Dab,
    ) -> Option<glam::Vec2> {
        if self.brush_space {
            let q = dab.stamp_coords(p);
            let iuv = glam::Vec2::new(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
            return if self.placement.tile {
                Some(iuv - iuv.floor())
            } else {
                ((0.0..=1.0).contains(&iuv.x) && (0.0..=1.0).contains(&iuv.y)).then_some(iuv)
            };
        }
        let view = self.view_of(p, uv)?;
        self.placement.image_uv(view, image.aspect())
    }

    /// The texture coordinates of the surface (of this Texture Set) at a position of the
    /// stroke's view: the surface the camera ray through it hits first, or, in UV space, the
    /// texel there when it lies on this Texture Set's surface.
    pub fn surface_uv(&self, view: glam::Vec2) -> Option<glam::Vec2> {
        let frame = self.frame?;
        if frame.space == ViewSpace::Uv {
            let uv = view_to_uv(view, frame.aspect);
            let map = self.target.map;
            let (w, h) = (map.width(), map.height());
            if !(0.0..1.0).contains(&uv.x) || !(0.0..1.0).contains(&uv.y) {
                return None;
            }
            let texel = (uv.y * h as f32) as u32 * w + (uv.x * w as f32) as u32;
            return (map.state(texel) != crate::TexelState::Empty).then_some(uv);
        }
        let (origin, dir) = frame.ray(view);
        self.uv_along(origin, dir)
    }

    /// The texture coordinates of the first surface along a ray, when it is this Texture Set's.
    fn uv_along(&self, origin: glam::Vec3, dir: glam::Vec3) -> Option<glam::Vec2> {
        let hit = self.setup.first_hit(self.target, origin, dir)?;
        let surface = self.target.surface;
        (surface.triangle_material[hit.triangle as usize] == self.target.material)
            .then(|| surface.interpolate_uv(hit.triangle, hit.barycentric))
    }

    /// The surface visible through point `q` (projected to the screen), as texture coordinates. A
    /// stroke without a camera (one along a path) finds what lies under `q` as the dab faces it, no
    /// further off than the dab is large.
    pub fn surface_uv_at(&self, q: glam::Vec3, dab: &Dab) -> Option<glam::Vec2> {
        match &self.frame {
            Some(frame) => self.surface_uv(frame.to_view(q)?),
            None => {
                let down = dab.right.cross(dab.up) * dab.radius;
                self.uv_along(q - down, down * 2.0)
            }
        }
    }

    /// What a paint stroke deposits into stroke channel `k` at `p` (premultiplied).
    fn paint_deposit(&self, k: usize, p: glam::Vec3, uv: glam::Vec2, dab: &Dab) -> Vec4 {
        let channel = self.setup.values[k].0;
        let projected = self.projected[k].and_then(|image| {
            let uv = self.projected_uv(image, p, uv, dab)?;
            Some(image_deposit(image.sample(uv, Decode::for_channel(channel)), channel).0)
        });
        projected.unwrap_or_else(|| self.setup.dab_value(k, dab).truncate().extend(1.0))
    }
}

/// How far (world units) the camera's first hit may lie from a surface point that still counts
/// as visible: texel samples sit on the triangles (or, in the gutter, just beyond them). The GPU
/// brush uses the same rule.
pub fn occlusion_tolerance(radius: f32) -> f32 {
    0.05 * radius + 1e-4
}

/// Bilinear read of a `w * h` raster at texture coordinates `uv` (texel centres at
/// `(i + 0.5) / size`, clamped to the edge). The GPU brush's `raster_sample` matches.
pub fn raster_sample(read: impl Fn(u32) -> Vec4, w: u32, h: u32, uv: glam::Vec2) -> Vec4 {
    let x = (uv.x * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let y = (uv.y * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let (ix, iy) = (x as u32, y as u32);
    let (tx, ty) = (x - ix as f32, y - iy as f32);
    let (jx, jy) = ((ix + 1).min(w - 1), (iy + 1).min(h - 1));
    let a = read(iy * w + ix);
    let b = read(iy * w + jx);
    let c = read(jy * w + ix);
    let d = read(jy * w + jx);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    top + (bottom - top) * ty
}

/// Applies one stroke incrementally. Live painting feeds samples as they arrive; replay feeds a
/// stored stroke's samples. Both run this exact code, so they produce identical pixels.
///
/// Per dab, every texel takes the strongest of its surface samples (ties: the lowest sample
/// index). Paint, erase, clone and blur then build the texel's stroke coverage towards the
/// brush opacity and recompute it from its pre-stroke value: `deposit * m + original * (1 - m)`,
/// where clone and blur read their deposit from the layer as it was before the stroke. Smudge
/// mixes the layer's current value with the current value where the dab came from.
#[derive(Debug)]
pub struct StrokeSession {
    /// Settings and dabs generated from samples but not yet applied (see
    /// [`StrokeSession::process`]).
    dabs: DabQueue,
    tris: Vec<u32>,
    /// Stroke coverage per texel.
    mask: Vec<f32>,
    /// Strength of the dab being applied.
    scratch: Vec<f32>,
    /// Winning sample of each texel for the dab being applied (positional strokes only).
    winner: Vec<u32>,
    dab_touched: Vec<u32>,
    /// Per texel: index into `originals`, or `NO_SLOT`.
    orig_slot: Vec<u32>,
    /// Pre-stroke layer values, `values.len()` entries per touched texel.
    originals: Vec<Vec4>,
    touched: Vec<u32>,
    /// New values computed for the dab being applied: (texel, new coverage, first value).
    updates: Vec<(u32, f32, u32)>,
    update_values: Vec<Vec4>,
}

impl StrokeSession {
    /// Starts a session for `stroke`'s settings; feed its samples with
    /// [`StrokeSession::add_sample`]. (Those it has already only say where it ends: see
    /// [`DabQueue::new`].)
    pub fn new(stroke: &Stroke, map: &TexelMap) -> Self {
        let n = map.texel_count();
        let mut s = StrokeSession {
            dabs: DabQueue::new(stroke),
            tris: Vec::new(),
            mask: vec![0.0; n],
            scratch: vec![0.0; n],
            winner: Vec::new(),
            dab_touched: Vec::new(),
            orig_slot: vec![NO_SLOT; n],
            originals: Vec::new(),
            touched: Vec::new(),
            updates: Vec::new(),
            update_values: Vec::new(),
        };
        s.restart(stroke);
        s
    }

    /// Reuses the session's buffers for another stroke on the same map.
    pub fn restart(&mut self, stroke: &Stroke) {
        for &t in &self.touched {
            self.mask[t as usize] = 0.0;
            self.orig_slot[t as usize] = NO_SLOT;
        }
        self.touched.clear();
        self.originals.clear();
        self.dabs = DabQueue::new(stroke);
        if self.dabs.setup.positional() && self.winner.len() != self.mask.len() {
            self.winner = vec![u32::MAX; self.mask.len()];
        }
    }

    /// Number of texels this stroke has affected so far.
    pub fn touched_texels(&self) -> usize {
        self.touched.len()
    }

    /// Adds a sample and applies all resulting dabs immediately.
    pub fn add_sample(
        &mut self,
        target: PaintTarget<'_>,
        sample: StrokeSample,
        layer: &mut LayerRaster,
    ) -> DirtyRect {
        self.queue_sample(sample);
        self.process(target, layer, None)
    }

    /// Converts a sample into dabs without applying them. Use [`StrokeSession::process`] to apply
    /// queued dabs, possibly over several frames. The result is identical to [`add_sample`]:
    /// only *when* dabs are applied changes.
    ///
    /// [`add_sample`]: StrokeSession::add_sample
    pub fn queue_sample(&mut self, sample: StrokeSample) {
        self.dabs.push(sample);
    }

    /// Dabs waiting to be applied.
    pub fn pending_dabs(&self) -> usize {
        self.dabs.len()
    }

    /// Applies queued dabs in order until the queue is empty or `deadline` has passed (at least
    /// one dab is applied per call so progress is guaranteed). Returns the changed region.
    pub fn process(
        &mut self,
        target: PaintTarget<'_>,
        layer: &mut LayerRaster,
        deadline: Option<std::time::Instant>,
    ) -> DirtyRect {
        let mut dirty = DirtyRect::EMPTY;
        while let Some(dab) = self.dabs.pop() {
            dirty = dirty.union(self.apply_dab(target, &dab, layer));
            if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                break;
            }
        }
        dirty
    }

    fn apply_dab(
        &mut self,
        target: PaintTarget<'_>,
        dab: &Dab,
        layer: &mut LayerRaster,
    ) -> DirtyRect {
        let setup = self.dabs.setup.clone();
        let eval = StrokeEval::new(&setup, target);
        let positional = setup.positional();
        let map = target.map;
        let r2 = dab.radius * dab.radius;
        let (width, height) = (map.width(), map.height());
        // Texture coordinates of a texel's centre.
        let texel_uv = |t: u32| {
            glam::Vec2::new(
                ((t % width) as f32 + 0.5) / width as f32,
                ((t / width) as f32 + 0.5) / height as f32,
            )
        };

        self.tris.clear();
        setup.triangles(target, dab, &mut self.tris);
        let offsets = map.triangle_offsets();
        for &tri in &self.tris {
            let first = offsets[tri as usize];
            for (k, s) in map.samples_of(tri).iter().enumerate() {
                if !dab.fill && (s.position - dab.center).length_squared() >= r2 {
                    continue;
                }
                if !dab_faces(target, dab, setup.cos_limit, tri, s.position) {
                    continue;
                }
                let f = eval.strength(dab, s.position, texel_uv(s.texel), tri);
                if f <= 0.0 {
                    continue;
                }
                let ti = s.texel as usize;
                let index = first + k as u32;
                let slot = &mut self.scratch[ti];
                // Max, not sum: a texel shared by overlapping triangles is one texel.
                if f > *slot || (positional && f == *slot && index < self.winner[ti]) {
                    if *slot == 0.0 {
                        self.dab_touched.push(s.texel);
                    }
                    *slot = f;
                    if positional {
                        self.winner[ti] = index;
                    }
                }
            }
        }

        let nch = setup.values.len();
        let channel_ids: Vec<Channel> = setup.values.iter().map(|(c, _)| *c).collect();
        let below: Vec<Option<&[Vec4]>> = channel_ids
            .iter()
            .map(|c| {
                let maps = target.below.filter(|_| setup.samples_below())?;
                maps.channels.get(c).map(Vec::as_slice)
            })
            .collect();
        let mut buffers = layer.channels_mut(&channel_ids);
        debug_assert_eq!(buffers.len(), nch);

        // Phase 1: compute every new value from the current state (reads only), so the result
        // does not depend on the order texels are visited in.
        self.updates.clear();
        self.update_values.clear();
        for &texel in &self.dab_touched {
            let ti = texel as usize;
            let f = std::mem::replace(&mut self.scratch[ti], 0.0);
            let (p, tri) = if positional {
                let w = std::mem::replace(&mut self.winner[ti], u32::MAX);
                // The triangle whose samples the winner is one of.
                let tri = offsets.partition_point(|&o| o <= w) as u32 - 1;
                (map.samples()[w as usize].position, tri)
            } else {
                (glam::Vec3::ZERO, 0)
            };
            let uv = texel_uv(texel);
            if self.orig_slot[ti] == NO_SLOT {
                self.orig_slot[ti] = (self.originals.len() / nch.max(1)) as u32;
                self.touched.push(texel);
                for buffer in &buffers {
                    self.originals.push(buffer[ti]);
                }
            }
            let base = self.orig_slot[ti] as usize * nch;
            let first = self.update_values.len() as u32;
            let m_old = self.mask[ti];
            // (A texture mask limits by texel: it needs no surface point.)
            let cap = if positional || setup.options.mask.is_some() {
                setup.opacity * dab.opacity * eval.limit(p, uv, dab, tri)
            } else {
                setup.opacity * dab.opacity
            };
            let m = m_old + (cap - m_old).max(0.0) * dab.flow * f;
            let originals = &self.originals;
            let orig_slot = &self.orig_slot;
            // The layers below, when the stroke samples all layers.
            let below = &below;
            let shown = |k: usize, t: u32, v: Vec4| match below[k] {
                Some(b) => over_below(v, b[t as usize]),
                None => v,
            };
            // What the stroke reads at any texel: the layer as it was before the stroke (over
            // the layers below when sampling all layers).
            let pre = |k: usize, t: u32| {
                let v = match orig_slot[t as usize] {
                    NO_SLOT => buffers[k][t as usize],
                    slot => originals[slot as usize * nch + k],
                };
                shown(k, t, v)
            };
            let mix = |d: Vec4, k: usize| d * m + originals[base + k] * (1.0 - m);
            // Where dabs differ, this one goes over the stroke's paint so far as far as it is
            // strong (`a`), instead of giving all of it its own value.
            let a = dab.flow * f;
            let over = |d: Vec4, k: usize| {
                buffers[k][ti] * (1.0 - a)
                    + d * (m - (1.0 - a) * m_old)
                    + originals[base + k] * ((1.0 - m) - (1.0 - a) * (1.0 - m_old))
            };
            let values = &mut self.update_values;
            let ok = match setup.tool {
                Tool::Paint => {
                    values.extend((0..nch).map(|k| {
                        let d = eval.paint_deposit(k, p, uv, dab);
                        if setup.varies(k) {
                            over(d, k)
                        } else {
                            mix(d, k)
                        }
                    }));
                    true
                }
                Tool::Erase => {
                    values.extend((0..nch).map(|k| mix(Vec4::ZERO, k)));
                    true
                }
                Tool::Clone => {
                    let offset = glam::Vec2::from(setup.options.clone_offset);
                    let uv = eval
                        .view_of(p, uv)
                        .and_then(|v| eval.surface_uv(v + offset));
                    if let Some(uv) = uv {
                        values.extend(
                            (0..nch)
                                .map(|k| mix(raster_sample(|t| pre(k, t), width, height, uv), k)),
                        );
                    }
                    uv.is_some()
                }
                Tool::Blur => {
                    let radius = setup.options.blur_radius * dab.radius;
                    let mut sum = vec![Vec4::ZERO; nch];
                    let mut weight = 0.0;
                    for tap in 0..BLUR_TAPS {
                        let (o, w) = blur_tap(tap);
                        let found = match eval.frame {
                            Some(fr) if fr.space == ViewSpace::Uv => eval
                                .view_of(p, uv)
                                .and_then(|v| eval.surface_uv(v + o * radius * fr.uv_scale)),
                            _ => eval
                                .surface_uv_at(p + (dab.right * o.x + dab.up * o.y) * radius, dab),
                        };
                        if let Some(uv) = found {
                            for (k, acc) in sum.iter_mut().enumerate() {
                                *acc += raster_sample(|t| pre(k, t), width, height, uv) * w;
                            }
                            weight += w;
                        }
                    }
                    if weight > 0.0 {
                        values.extend(sum.iter().enumerate().map(|(k, acc)| mix(*acc / weight, k)));
                    }
                    weight > 0.0
                }
                Tool::Smudge => {
                    let uv = match eval.frame {
                        Some(fr) if fr.space == ViewSpace::Uv => (dab.travel_view
                            != glam::Vec2::ZERO)
                            .then(|| {
                                eval.view_of(p, uv)
                                    .and_then(|v| eval.surface_uv(v - dab.travel_view))
                            })
                            .flatten(),
                        _ => (dab.travel != glam::Vec3::ZERO)
                            .then(|| eval.surface_uv_at(p - dab.travel, dab))
                            .flatten(),
                    };
                    if let Some(uv) = uv {
                        let amount = dab.flow * f * setup.opacity * dab.opacity;
                        for (k, buffer) in buffers.iter().enumerate() {
                            let cur = shown(k, texel, buffer[ti]);
                            let src = raster_sample(
                                |t| shown(k, t, buffer[t as usize]),
                                width,
                                height,
                                uv,
                            );
                            values.push(cur + (src - cur) * amount);
                        }
                    }
                    uv.is_some()
                }
            };
            if ok {
                let coverage = if setup.tool == Tool::Smudge { m_old } else { m };
                self.updates.push((texel, coverage, first));
            }
        }

        // Phase 2: write.
        let mut dirty = DirtyRect::EMPTY;
        for &(texel, m, first) in &self.updates {
            let ti = texel as usize;
            self.mask[ti] = m;
            for (k, buffer) in buffers.iter_mut().enumerate() {
                buffer[ti] = self.update_values[first as usize + k];
            }
            dirty.include(texel % width, texel / width);
        }
        self.dab_touched.clear();
        dirty
    }
}

/// Replays `strokes` in order onto `layer`.
pub fn rasterize_strokes<'s>(
    target: PaintTarget<'_>,
    strokes: impl IntoIterator<Item = &'s Stroke>,
    layer: &mut LayerRaster,
) {
    let mut session: Option<StrokeSession> = None;
    for stroke in strokes {
        if stroke.is_laid() {
            crate::laid::LaidPaint::new(target, stroke).apply(target.map.width(), layer);
            continue;
        }
        let s = match &mut session {
            Some(s) => {
                s.restart(stroke);
                s
            }
            None => session.insert(StrokeSession::new(stroke, target.map)),
        };
        for &sample in &stroke.samples {
            s.add_sample(target, sample, layer);
        }
    }
}
