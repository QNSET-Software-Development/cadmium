//! The path tool: strokes that follow a curve through points on the surface.
//!
//! A path is part of its stroke ([`StrokePath`] in the stroke's options). The stroke's samples
//! are made from the path: points along its curve, each moved onto the surface. Editing the
//! path (adding, moving or removing a point, closing it, giving it another brush) makes the
//! stroke again and replaces it in its layer, as one undoable step.

use crate::session::{Level, Session};
use crate::settings::ToolKind;
use crate::tools::StrokeSpec;
use crate::workspace::{Hit, Workspace};
use cadmium_document::{Command, LayerContent, LayerId, MaskEffectKind, StrokeTarget};
use cadmium_mesh::bvh::closest_point_on_triangle;
use cadmium_painting::{
    CurvePoint, PathPoint, PathShape, Ribbon, Stroke, StrokePath, StrokeSample, TextureSource, Tool,
};
use glam::{Vec2, Vec3};

/// What can be done along a path.
pub const PATH_TOOLS: [Tool; 4] = [Tool::Paint, Tool::Erase, Tool::Smudge, Tool::Blur];

/// Whether a path of this shape is laid in one piece.
fn lays(shape: &PathShape) -> bool {
    *shape != PathShape::Line
}

/// How near the pointer must be to a path's point to take hold of it (points of the screen).
pub const GRAB_DISTANCE: f32 = 9.0;

/// How far the pointer must move with a point held before the point moves.
pub const DRAG_START: f32 = 3.0;

/// What of a path the tool has hold of.
#[derive(Debug, Clone, Default)]
pub struct PathState {
    /// The path being made or edited: the stroke at this index of this paint target.
    active: Option<(LayerId, StrokeTarget, usize)>,
    /// Its selected point.
    pub point: Option<usize>,
    /// The point being dragged.
    pub drag: Option<PathDrag>,
}

/// A point of the active path held by the pointer.
#[derive(Debug, Clone, Copy)]
pub struct PathDrag {
    pub point: usize,
    /// Where it was pressed (screen).
    pub from: Vec2,
    /// Where on the surface it has been dragged to, once it has moved.
    pub to: Option<Hit>,
    /// The point's handle is held, not the point: at its far end (`1.0`) or its near one
    /// (`-1.0`).
    pub handle: Option<f32>,
}

impl PathDrag {
    /// The point as it would be if it were let go now.
    pub fn apply(&self, p: &mut PathPoint) {
        let Some(hit) = &self.to else { return };
        match self.handle {
            // (Kept in the surface's plane: a handle is seen, and held, by where it points.)
            Some(end) => {
                let h = (hit.position - p.position) * end;
                p.handle = Some(h - p.normal * h.dot(p.normal));
            }
            None => {
                p.position = hit.position;
                p.normal = hit.normal;
                p.surface = Some(hit.surface);
            }
        }
    }
}

/// How the curve passes a point of a path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointShape {
    /// By the points around it.
    Smooth,
    /// Straight in, straight out.
    Corner,
    /// By a handle of its own.
    Handle,
}

impl PointShape {
    pub const ALL: [PointShape; 3] = [PointShape::Smooth, PointShape::Corner, PointShape::Handle];

    pub fn of(p: &PathPoint) -> PointShape {
        match p.handle {
            None => PointShape::Smooth,
            Some(h) if h == Vec3::ZERO => PointShape::Corner,
            Some(_) => PointShape::Handle,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            PointShape::Smooth => "Smooth",
            PointShape::Corner => "Corner",
            PointShape::Handle => "Handle",
        }
    }
}

/// The path point at a hit on the surface.
fn point_at(hit: &Hit) -> PathPoint {
    PathPoint::new(hit.position, hit.normal, Some(hit.surface))
}

impl Workspace {
    /// The strokes of the current paint target (a paint layer, or a mask's paint effect).
    pub(crate) fn target_strokes(&self) -> Option<(LayerId, StrokeTarget, &[Stroke])> {
        let (layer, target) = self.paint_target().ok()?;
        let l = self.project.texture_sets[self.active_set].layer(layer)?;
        let strokes = match target {
            StrokeTarget::Content => match &l.content {
                LayerContent::Paint { strokes } => strokes,
                _ => return None,
            },
            StrokeTarget::MaskEffect(effect) => match &l.mask.as_ref()?.effect(effect)?.kind {
                MaskEffectKind::Paint { strokes } => strokes,
                _ => return None,
            },
        };
        Some((layer, target, strokes))
    }

    /// The paths of the current paint target: each with the index of its stroke there.
    pub fn paths(&self) -> Vec<(usize, &StrokePath)> {
        self.target_strokes()
            .map(|(_, _, strokes)| {
                strokes
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| Some((i, s.options.path.as_ref()?)))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The point of the surface nearest to `p`, no further than `reach` from it, on a side
    /// facing `toward` (any side when that is zero), of Texture Set slot `set`'s material when
    /// one is given: as a hit seen from straight above the surface.
    pub fn nearest_surface(
        &self,
        p: Vec3,
        toward: Vec3,
        reach: f32,
        set: Option<usize>,
    ) -> Option<Hit> {
        let material = set
            .and_then(|s| self.evaluators.get(s))
            .map(|e| e.material());
        let mut best: Option<(f32, u32, Vec3)> = None;
        self.bvh.for_each_in_sphere(p, reach, |t| {
            if material.is_some_and(|m| self.surface.triangle_material[t as usize] != m) {
                return;
            }
            let [a, b, c] = self.surface.triangle_positions(t);
            if (b - a).cross(c - a).dot(toward) < 0.0 {
                return;
            }
            let q = closest_point_on_triangle(p, a, b, c);
            let d = (q - p).length_squared();
            if d <= reach * reach && best.is_none_or(|(best, _, _)| d < best) {
                best = Some((d, t, q));
            }
        });
        let (_, t, q) = best?;
        let [a, b, c] = self.surface.triangle_positions(t);
        let barycentric = crate::tools::barycentric(q, a, b, c);
        let mut normal = self.surface.interpolate_normal(t, barycentric);
        if normal == Vec3::ZERO {
            normal = self.surface.face_normal(t);
        }
        if normal.dot(toward) < 0.0 {
            normal = -normal;
        }
        Some(self.hit_at(t, barycentric, q, normal, -normal))
    }

    /// The place of Texture Set slot `set`'s surface nearest to `p` along `normal` (either way),
    /// no further than `reach`, on a side that faces that way.
    fn surface_along(&self, p: Vec3, normal: Vec3, reach: f32, set: usize) -> Option<Hit> {
        let material = self.evaluators.get(set)?.material();
        let n = normal.try_normalize()?;
        let cast = |way: Vec3| {
            self.bvh.intersect_where(p, way * reach, 1.0, |t| {
                self.surface.triangle_material[t as usize] == material
                    && self.surface.face_normal(t).dot(n) > 0.2
            })
        };
        let (out, down) = (cast(n), cast(-n));
        let (hit, way) = match (out, down) {
            (Some(a), Some(b)) if b.t < a.t => (b, -n),
            (Some(a), _) => (a, n),
            (None, Some(b)) => (b, -n),
            (None, None) => return None,
        };
        let q = p + way * (reach * hit.t);
        let mut normal = self
            .surface
            .interpolate_normal(hit.triangle, hit.barycentric);
        if normal == Vec3::ZERO {
            normal = self.surface.face_normal(hit.triangle);
        }
        Some(self.hit_at(hit.triangle, hit.barycentric, q, normal, -normal))
    }

    /// The samples of a stroke of radius `radius` along `path`, on Texture Set slot `set`:
    /// points along the path's curve, each moved onto the nearest surface. Where the curve
    /// leaves the surface (further than the path's points are apart), the stroke is broken.
    pub fn path_samples(&self, set: usize, path: &StrokePath, radius: f32) -> Vec<StrokeSample> {
        let mut samples: Vec<StrokeSample> = Vec::new();
        let mut broken = false;
        let varies = path.points.iter().any(|p| p.size != 1.0);
        for (k, on) in self.path_hits(set, path, radius).into_iter().enumerate() {
            let Some((hit, at)) = on else {
                broken = !samples.is_empty();
                continue;
            };
            samples.push(StrokeSample {
                position: hit.position,
                normal: hit.normal,
                view_dir: hit.view_dir,
                pressure: 1.0,
                time: k as f32 * 0.01,
                surface: Some(hit.surface),
                opacity: (at.opacity < 1.0).then_some(at.opacity),
                segment_start: std::mem::take(&mut broken),
                uv: None,
                tangent: (hit.tangent != Vec3::ZERO).then(|| hit.tangent.to_array()),
                radius: varies.then_some(radius * at.size.max(0.01)),
            });
        }
        samples
    }

    /// Where the curve of `path` lies on the surface (see [`Workspace::path_samples`]): a hit
    /// for each point along it, `None` where it has left the surface.
    fn path_hits(
        &self,
        set: usize,
        path: &StrokePath,
        radius: f32,
    ) -> Vec<Option<(Hit, CurvePoint)>> {
        let (lo, hi) = self.surface.bounds();
        let size = (hi - lo).length().max(1e-6);
        let step = match path.shape {
            PathShape::Line => radius * 0.5,
            // (What is filled has its corners where the path has them, however large the brush.)
            PathShape::Fill => (radius * 0.5).min(size * 2.5e-3),
            PathShape::Ribbon { .. } => radius * 0.25,
        }
        .max(size * 2e-4);
        let n = path.points.len();
        let longest = (0..n)
            .filter(|&i| i + 1 < n || path.is_loop())
            .map(|i| {
                path.points[i]
                    .position
                    .distance(path.points[(i + 1) % n].position)
            })
            .fold(0.0f32, f32::max);
        let reach = (longest * 0.75).max(radius * 4.0).max(size * 0.02);
        path.curve(step)
            .into_iter()
            .map(|at| {
                // Near first: most of a curve lies close to the surface.
                let near = (step * 0.5).min(reach);
                if let Some(hit) = self.nearest_surface(at.position, at.normal, near, Some(set)) {
                    return Some((hit, at));
                }
                // Between points far apart it runs deep under a round surface (or high over a
                // hollow one): straight out to it. (The nearest place would jump from facet to
                // facet there.)
                if let Some(hit) = self.surface_along(at.position, at.normal, reach, set) {
                    return Some((hit, at));
                }
                let mut r = (reach / 16.0).max(step);
                loop {
                    if let Some(hit) = self.nearest_surface(at.position, at.normal, r, Some(set)) {
                        break Some((hit, at));
                    }
                    if r >= reach {
                        break None;
                    }
                    r = (r * 2.0).min(reach);
                }
            })
            .collect()
    }

    /// Starts a path at `hit` with the brush and material of `spec`: a stroke of one point so
    /// far, on the current paint target. Returns the stroke's index there.
    pub fn begin_path(&mut self, hit: &Hit, spec: StrokeSpec) -> Result<usize, String> {
        self.add_path(&[*hit], false, spec, |_, _| {})
    }

    /// Adds a path through `points` (on one Texture Set), `closed` or open, with the brush and
    /// material of `spec`, on the current paint target: one stroke, one undo step. `shape` gives
    /// each point its size, opacity and handle. Returns the stroke's index there.
    pub fn add_path(
        &mut self,
        points: &[Hit],
        closed: bool,
        mut spec: StrokeSpec,
        shape: impl Fn(usize, &mut PathPoint),
    ) -> Result<usize, String> {
        self.end_stroke();
        let shape_of = spec
            .options
            .path
            .take()
            .map(|p| p.shape)
            .unwrap_or_default();
        let first = points.first().ok_or("A path needs a point.")?;
        if points.iter().any(|p| p.set != first.set) {
            return Err("A path stays on one Texture Set.".into());
        }
        // A path has no camera: its stamps face the surface, and nothing is projected.
        let mut hit = *first;
        hit.view_dir = -hit.normal;
        let path = StrokePath {
            shape: shape_of,
            points: points
                .iter()
                .enumerate()
                .map(|(k, hit)| {
                    let mut p = point_at(hit);
                    shape(k, &mut p);
                    p
                })
                .collect(),
            closed,
        };
        spec.view = None;
        spec.screen_radius = None;
        spec.options.projection = None;
        spec.options.stencil = None;
        spec.options.fill = None;
        spec.options.path = Some(path.clone());
        let radius = spec.brush.sanitized().radius;
        if path.shape != PathShape::Line {
            // It is laid at once, however long it is.
            let label = spec.label();
            let (set, layer, target, mut stroke) = self.stroke_of(&hit, &spec)?;
            stroke.samples = self.path_samples(set, &path, radius);
            let set = self.project.texture_sets[set].id;
            self.execute(
                label,
                Command::AddStroke {
                    set,
                    layer,
                    target,
                    stroke,
                },
            )?;
            let (_, _, strokes) = self.target_strokes().ok_or("The path was not added.")?;
            return Ok(strokes.len() - 1);
        }
        self.begin_stroke_empty(&hit, spec)?;
        // Along the curve, as the stroke made again from the path would have it.
        for sample in self.path_samples(self.active_set, &path, radius) {
            self.continue_stroke_sample(sample);
        }
        self.end_stroke();
        let (_, _, strokes) = self.target_strokes().ok_or("The path was not added.")?;
        match strokes.last() {
            Some(s) if s.options.path.is_some() => Ok(strokes.len() - 1),
            _ => Err("The path was not added.".into()),
        }
    }

    /// Changes the path of stroke `index` of the current paint target (and, through `edit`,
    /// the stroke's brush and material) and makes the stroke again along it. A path left
    /// without points is removed. One undoable step named `label`.
    pub fn edit_path(
        &mut self,
        index: usize,
        label: &str,
        edit: impl FnOnce(&mut Stroke, &mut StrokePath),
    ) -> Result<(), String> {
        self.edit_path_with(index, label, false, edit)
    }

    /// [`Workspace::edit_path`], as part of the undo step before it when that was the same kind
    /// of edit with `merge` (until [`Workspace::seal`]).
    pub fn edit_path_with(
        &mut self,
        index: usize,
        label: &str,
        merge: bool,
        edit: impl FnOnce(&mut Stroke, &mut StrokePath),
    ) -> Result<(), String> {
        self.end_stroke();
        let set = self.active_set;
        let (layer, target, strokes) = self
            .target_strokes()
            .ok_or("Select the layer the path is on.")?;
        let mut stroke = strokes
            .get(index)
            .filter(|s| s.options.path.is_some())
            .ok_or("There is no such path.")?
            .clone();
        let mut path = stroke.options.path.take().unwrap_or_default();
        edit(&mut stroke, &mut path);
        let stroke = (!path.points.is_empty()).then(|| {
            stroke.samples = self.path_samples(set, &path, stroke.brush.radius);
            stroke.options.path = Some(path);
            stroke
        });
        let command = Command::ReplaceStroke {
            set: self.project.texture_sets[set].id,
            layer,
            target,
            index,
            stroke,
        };
        if merge {
            self.execute_merging(label, command)
        } else {
            self.execute(label, command)
        }
    }
}

impl Session {
    /// The path being made or edited (the index of its stroke in the current paint target),
    /// while it is there: another layer selected, or an undo that took the stroke away, ends
    /// it.
    pub fn active_path(&self) -> Option<usize> {
        let (layer, target, index) = self.path.active?;
        let (l, t, strokes) = self.ws.as_ref()?.target_strokes()?;
        (l == layer && t == target && strokes.get(index)?.options.path.is_some()).then_some(index)
    }

    /// Where a path's point is on screen, when it is on a side of the model that faces the
    /// camera (points on the far side are neither shown nor taken hold of).
    pub fn path_point_on_screen(&self, p: &PathPoint) -> Option<Vec2> {
        (self.camera.towards_viewer(p.position).dot(p.normal) > 0.0)
            .then(|| self.world_to_screen(p.position))
            .flatten()
    }

    /// The path point under screen position `pos`: (its path's stroke index, the point). The
    /// active path's points come first.
    pub fn path_point_at(&self, pos: Vec2) -> Option<(usize, usize)> {
        let ws = self.ws.as_ref()?;
        let active = self.active_path();
        let mut best: Option<(f32, usize, usize)> = None;
        for (index, path) in ws.paths() {
            for (k, p) in path.points.iter().enumerate() {
                let Some(at) = self.path_point_on_screen(p) else {
                    continue;
                };
                let mut d = (at - pos).length();
                if d > GRAB_DISTANCE {
                    continue;
                }
                if Some(index) != active {
                    d += GRAB_DISTANCE;
                }
                if best.is_none_or(|(best, _, _)| d < best) {
                    best = Some((d, index, k));
                }
            }
        }
        best.map(|(_, index, k)| (index, k))
    }

    /// Makes the path of stroke `index` the one being edited, with `point` selected.
    pub fn select_path(&mut self, index: usize, point: Option<usize>) {
        let target = self
            .ws
            .as_ref()
            .and_then(|ws| ws.target_strokes().map(|(l, t, _)| (l, t)));
        self.path.active = target.map(|(l, t)| (l, t, index));
        self.path.point = point;
        self.path.drag = None;
    }

    /// Ends the path being made: the next click starts another.
    pub fn finish_path(&mut self) {
        self.path = PathState::default();
    }

    /// Runs `edit` on the active path as the undo step `label`; reports what goes wrong.
    fn edit_active_path(
        &mut self,
        label: &str,
        edit: impl FnOnce(&mut Stroke, &mut StrokePath),
    ) -> bool {
        let Some(index) = self.active_path() else {
            return false;
        };
        let result = self.ws.as_mut().map(|ws| ws.edit_path(index, label, edit));
        match result {
            Some(Ok(())) => true,
            Some(Err(e)) => {
                self.notify(Level::Warn, e);
                false
            }
            None => false,
        }
    }

    /// A click on the model with the path tool: a point added to the path being made (after
    /// its selected point), or a new path started there with the brush and material in use.
    pub fn add_path_point(&mut self, hit: &Hit) {
        let point = point_at(hit);
        if let Some(index) = self.active_path() {
            if hit.set != self.ws.as_ref().map(|ws| ws.active_set) {
                self.notify(
                    Level::Warn,
                    "A path stays on one Texture Set. Press Enter to finish it first.",
                );
                return;
            }
            let count = self
                .ws
                .as_ref()
                .and_then(|ws| ws.paths().into_iter().find(|(i, _)| *i == index))
                .map_or(0, |(_, path)| path.points.len());
            let at = self.path.point.map_or(count, |k| (k + 1).min(count));
            if self.edit_active_path("Add path point", |_, path| path.points.insert(at, point)) {
                self.path.point = Some(at);
            }
            return;
        }
        let values = self.paint_values();
        let mask_target = self.ws.as_ref().is_some_and(|w| w.active_effect.is_some());
        if values.is_empty() && !mask_target {
            self.notify(Level::Warn, "Tick a channel in Properties to paint.");
            return;
        }
        let spec = match self.path_spec(hit) {
            Ok(spec) => spec,
            Err(e) => {
                self.notify(Level::Warn, e);
                return;
            }
        };
        match self.ws.as_mut().map(|ws| ws.begin_path(hit, spec)) {
            Some(Ok(index)) => self.select_path(index, Some(0)),
            Some(Err(e)) => self.notify(Level::Warn, e),
            None => {}
        }
    }

    /// The brush and material in use, as a path takes them: a brush sized on screen gets the
    /// size it has at `hit` (a path has no camera to keep it by).
    fn path_spec(&mut self, hit: &Hit) -> Result<StrokeSpec, String> {
        let units = self.viewport_units_per_point();
        let mut spec = self.stroke_spec(ToolKind::Path, None, None, units)?;
        spec.tool = self.settings.paint.tools.path_tool;
        let shape = self.path_shape_in_use();
        if shape != PathShape::Line {
            spec.options.path = Some(StrokePath {
                shape,
                ..Default::default()
            });
        }
        if let Some(r) = spec.screen_radius.take()
            && let (Some(view), Some(ws)) = (self.stroke_view(), self.ws.as_ref())
        {
            let scale = crate::tools::uv_scale(&ws.surface, hit.triangle, view.aspect);
            if let Some(world) = crate::tools::world_radius(&view, r, hit.position, scale) {
                spec.brush.radius = world;
            }
        }
        Ok(spec)
    }

    /// The active path and its selected point.
    pub fn selected_path_point(&self) -> Option<(&StrokePath, usize)> {
        let index = self.active_path()?;
        let (_, path) = self
            .ws
            .as_ref()?
            .paths()
            .into_iter()
            .find(|(i, _)| *i == index)?;
        let k = self.path.point.filter(|&k| k < path.points.len())?;
        Some((path, k))
    }

    /// Changes the selected point of the active path as the undo step `label`; steps that
    /// follow each other with `merge` (a slider being dragged) are one.
    fn edit_path_point(&mut self, label: &str, merge: bool, edit: impl FnOnce(&mut PathPoint)) {
        let Some(k) = self.path.point else { return };
        let Some(index) = self.active_path() else {
            return;
        };
        let result = self.ws.as_mut().map(|ws| {
            ws.edit_path_with(index, label, merge, |_, path| {
                if let Some(p) = path.points.get_mut(k) {
                    edit(p);
                }
            })
        });
        if let Some(Err(e)) = result {
            self.notify(Level::Warn, e);
        }
    }

    /// The brush's size at the selected point, as a share of the path's.
    pub fn set_path_point_size(&mut self, size: f32) {
        self.edit_path_point("Path point size", true, |p| p.size = size.clamp(0.01, 10.0));
    }

    pub fn set_path_point_opacity(&mut self, opacity: f32) {
        self.edit_path_point("Path point opacity", true, |p| {
            p.opacity = opacity.clamp(0.0, 1.0)
        });
    }

    /// How the curve passes the selected point. A handle begins as the one that leaves the curve
    /// as it is.
    pub fn set_path_point_shape(&mut self, shape: PointShape) {
        let Some((path, k)) = self.selected_path_point() else {
            return;
        };
        let handle = match shape {
            PointShape::Smooth => None,
            PointShape::Corner => Some(Vec3::ZERO),
            PointShape::Handle => {
                let smooth = StrokePath {
                    shape: path.shape,
                    points: path
                        .points
                        .iter()
                        .enumerate()
                        .map(|(i, p)| PathPoint {
                            handle: p.handle.filter(|_| i != k),
                            ..*p
                        })
                        .collect(),
                    closed: path.closed,
                };
                // (A path of one point has no direction yet.)
                let h = smooth.handle(k);
                Some(if h == Vec3::ZERO {
                    path.points[k].normal.any_orthonormal_vector() * self.brush_radius() * 2.0
                } else {
                    h
                })
            }
        };
        self.edit_path_point("Path point shape", false, |p| p.handle = handle);
    }

    /// The stroke of the active path.
    pub fn active_path_stroke(&self) -> Option<&Stroke> {
        let index = self.active_path()?;
        self.ws.as_ref()?.target_strokes()?.2.get(index)
    }

    /// What the active path (or the next one) does along its curve.
    pub fn path_tool(&self) -> Tool {
        self.active_path_stroke()
            .map_or(self.settings.paint.tools.path_tool, |s| s.tool)
    }

    /// The ribbon used last, or the first one when this project does not have its picture.
    pub fn last_ribbon(&self) -> Ribbon {
        let last = self.settings.paint.tools.path_ribbon;
        last.filter(|r| self.has_picture(r.picture))
            .unwrap_or_default()
    }

    /// Makes the active path, and those started from now on, paint, erase, smudge or blur.
    pub fn set_path_tool(&mut self, tool: Tool) {
        if !PATH_TOOLS.contains(&tool) {
            return;
        }
        self.settings.paint.tools.path_tool = tool;
        let label = match tool {
            Tool::Erase => "Path erases",
            Tool::Smudge => "Path smudges",
            Tool::Blur => "Path blurs",
            _ => "Path paints",
        };
        if self
            .active_path_stroke()
            .is_some_and(|s| s.options.path.as_ref().is_some_and(|p| lays(&p.shape)))
            && tool.reads_layer()
        {
            // (Only a brush can smudge and blur.)
            self.set_path_shape(PathShape::Line);
        }
        self.edit_active_path(label, |stroke, _| stroke.tool = tool);
    }

    /// The shape paths are started with now.
    fn path_shape_in_use(&self) -> PathShape {
        let tools = &self.settings.paint.tools;
        if tools.path_tool.reads_layer() {
            return PathShape::Line;
        }
        match tools.path_shape {
            // An image that is not in this project is not laid.
            PathShape::Ribbon { ribbon } if !self.has_picture(ribbon.picture) => {
                PathShape::Ribbon {
                    ribbon: Ribbon::default(),
                }
            }
            shape => shape,
        }
    }

    fn has_picture(&self, picture: TextureSource) -> bool {
        match picture {
            TextureSource::Image(id) => self
                .ws
                .as_ref()
                .is_some_and(|ws| ws.project.resource(id).is_some()),
            _ => true,
        }
    }

    /// What the active path (or the next one) is painted as.
    pub fn path_shape(&self) -> PathShape {
        self.active_path_stroke()
            .and_then(|s| s.options.path.as_ref())
            .map_or_else(|| self.path_shape_in_use(), |p| p.shape)
    }

    /// Changes what the active path, and those started from now on, are painted as.
    pub fn set_path_shape(&mut self, shape: PathShape) {
        self.set_path_shape_as("Path shape", false, shape);
    }

    /// Changes the ribbon in use; changes that follow each other with `merge` are one step.
    pub fn edit_ribbon(&mut self, merge: bool, edit: impl FnOnce(&mut Ribbon)) {
        if let PathShape::Ribbon { mut ribbon } = self.path_shape() {
            edit(&mut ribbon);
            let ribbon = ribbon.sanitized();
            self.set_path_shape_as("Ribbon", merge, PathShape::Ribbon { ribbon });
        }
    }

    fn set_path_shape_as(&mut self, label: &str, merge: bool, shape: PathShape) {
        self.settings.paint.tools.path_shape = shape;
        if let PathShape::Ribbon { ribbon } = shape {
            self.settings.paint.tools.path_ribbon = Some(ribbon);
        }
        if lays(&shape) && self.path_tool().reads_layer() {
            self.set_path_tool(Tool::Paint);
        }
        let Some(index) = self.active_path() else {
            return;
        };
        if self.path_shape() == shape {
            return;
        }
        let result = self
            .ws
            .as_mut()
            .map(|ws| ws.edit_path_with(index, label, merge, |_, path| path.shape = shape));
        if let Some(Err(e)) = result {
            self.notify(Level::Warn, e);
        }
    }

    /// Adds a copy of the active path beside it in its layer, and takes hold of the copy.
    pub fn duplicate_path(&mut self) {
        let Some((stroke, target)) = self.active_path_stroke().cloned().zip(self.path.active)
        else {
            return;
        };
        let (layer, target, _) = target;
        let Some(ws) = &mut self.ws else { return };
        let set = ws.project.texture_sets[ws.active_set].id;
        let done = ws.execute(
            "Duplicate path",
            Command::AddStroke {
                set,
                layer,
                target,
                stroke,
            },
        );
        match done {
            Ok(()) => {
                let last = ws.target_strokes().map_or(0, |(_, _, s)| s.len());
                self.select_path(last.saturating_sub(1), None);
            }
            Err(e) => self.notify(Level::Warn, e),
        }
    }

    /// Turns the active path round: it starts where it ended.
    pub fn reverse_path(&mut self) {
        let done = self.edit_active_path("Reverse path", |_, path| {
            path.points.reverse();
            for h in path.points.iter_mut().filter_map(|p| p.handle.as_mut()) {
                *h = -*h;
            }
        });
        if done
            && let Some((path, k)) = self.selected_path_point().map(|(p, k)| (p.points.len(), k))
        {
            self.path.point = Some(path - 1 - k);
        }
    }

    /// The current target's paths by name, and which is the active one.
    pub fn path_list(&self) -> (Vec<(usize, String)>, Option<usize>) {
        let paths = self.ws.as_ref().map(|ws| ws.paths()).unwrap_or_default();
        let active = self.active_path();
        let at = paths.iter().position(|(i, _)| Some(*i) == active);
        let names = paths
            .iter()
            .enumerate()
            .map(|(k, (index, p))| {
                let what = match &p.shape {
                    PathShape::Line => "Line".to_owned(),
                    PathShape::Fill => "Filled".to_owned(),
                    PathShape::Ribbon { ribbon } => self.picture_name(ribbon.picture),
                };
                (
                    *index,
                    format!("{}: {what}, {} points", k + 1, p.points.len()),
                )
            })
            .collect();
        (names, at)
    }

    /// What a picture is called.
    pub fn picture_name(&self, picture: TextureSource) -> String {
        match picture {
            TextureSource::Builtin(a) => a.label().to_owned(),
            TextureSource::Ribbon(r) => r.label().to_owned(),
            TextureSource::Image(id) => self
                .ws
                .as_ref()
                .and_then(|ws| ws.project.resource(id))
                .map_or_else(|| "(missing)".to_owned(), |r| r.name.clone()),
        }
    }

    /// The end of the selected point's handle under screen position `pos`: 1 for the far one, -1
    /// for the near one.
    pub fn path_handle_at(&self, pos: Vec2) -> Option<f32> {
        self.path_handles()?
            .into_iter()
            .find(|(at, _)| (*at - pos).length() <= GRAB_DISTANCE)
            .map(|(_, end)| end)
    }

    /// Where the ends of the selected point's handle are on screen, if it has one: each with
    /// which end it is.
    pub fn path_handles(&self) -> Option<Vec<(Vec2, f32)>> {
        let (path, k) = self.selected_path_point()?;
        let mut p = path.points[k];
        if let Some(drag) = self.path.drag.filter(|d| d.point == k) {
            drag.apply(&mut p);
        }
        let h = p.handle.filter(|h| *h != Vec3::ZERO)?;
        self.path_point_on_screen(&p)?;
        Some(
            [1.0, -1.0]
                .into_iter()
                .filter_map(|end| Some((self.world_to_screen(p.position + h * end)?, end)))
                .collect(),
        )
    }

    /// Lets go of a dragged point or handle of the active path.
    pub fn drop_path_drag(&mut self, drag: PathDrag) {
        if drag.handle.is_none() {
            if let Some(hit) = drag.to {
                self.move_path_point(drag.point, &hit);
            }
            return;
        }
        self.path.point = Some(drag.point);
        self.edit_path_point("Turn path point", false, |p| drag.apply(p));
    }

    /// Moves point `point` of the active path to `hit`.
    pub fn move_path_point(&mut self, point: usize, hit: &Hit) {
        if hit.set != self.ws.as_ref().map(|ws| ws.active_set) {
            self.notify(Level::Warn, "A path stays on one Texture Set.");
            return;
        }
        let to = point_at(hit);
        self.edit_active_path("Move path point", |_, path| {
            if let Some(p) = path.points.get_mut(point) {
                *p = PathPoint {
                    size: p.size,
                    opacity: p.opacity,
                    handle: p.handle,
                    ..to
                };
            }
        });
        self.path.point = Some(point);
    }

    /// Removes the selected point of the active path (its last point when none is selected);
    /// the path goes with its last point.
    pub fn delete_path_point(&mut self) {
        let Some(index) = self.active_path() else {
            return;
        };
        let count = self
            .ws
            .as_ref()
            .and_then(|ws| ws.paths().into_iter().find(|(i, _)| *i == index))
            .map_or(0, |(_, path)| path.points.len());
        if count == 0 {
            return;
        }
        let k = self.path.point.unwrap_or(count - 1).min(count - 1);
        if self.edit_active_path("Delete path point", |_, path| {
            path.points.remove(k);
        }) {
            if count == 1 {
                self.finish_path();
            } else {
                self.path.point = Some(k.min(count - 2));
            }
        }
    }

    /// Removes the active path with all its points.
    pub fn delete_path(&mut self) {
        if self.edit_active_path("Delete path", |_, path| path.points.clear()) {
            self.finish_path();
        }
    }

    /// Opens or closes the active path (a closed path returns to its first point).
    pub fn set_path_closed(&mut self, closed: bool) {
        self.edit_active_path(
            if closed { "Close path" } else { "Open path" },
            |_, path| path.closed = closed,
        );
    }

    /// Gives the active path the brush and material in use now.
    pub fn rebrush_path(&mut self) {
        let Some(index) = self.active_path() else {
            return;
        };
        let first = self
            .ws
            .as_ref()
            .and_then(|ws| ws.paths().into_iter().find(|(i, _)| *i == index))
            .and_then(|(_, path)| path.points.first().copied());
        let Some(first) = first else { return };
        let hit = self.ws.as_ref().and_then(|ws| {
            ws.nearest_surface(first.position, first.normal, f32::MAX, Some(ws.active_set))
        });
        let Some(hit) = hit else { return };
        let spec = match self.path_spec(&hit) {
            Ok(spec) => spec,
            Err(e) => {
                self.notify(Level::Warn, e);
                return;
            }
        };
        let mask = self.ws.as_ref().is_some_and(|w| w.active_effect.is_some());
        self.edit_active_path("Change path brush", |stroke, _| {
            // The stroke keeps what a path cannot change: its seed and where symmetry is about.
            let center = stroke.brush.symmetry.center;
            stroke.brush = spec.brush.sanitized();
            stroke.brush.measured_fades = true;
            stroke.brush.symmetry.center = center;
            if !mask {
                stroke.values = spec.values;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keymap::Action;
    use cadmium_material::Channel;
    use std::sync::Arc;

    /// The split-seam plane (z = 0, x from -1 to 1, y from 0 to 1) with the path tool.
    fn session() -> Session {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        s.ws = Some(Workspace::new_project("fixture:split_seam_plane", 128).expect("workspace"));
        s.set_tool(ToolKind::Path);
        s.settings.paint.base_color = [1.0, 0.0, 0.0];
        s
    }

    fn hit(s: &Session, x: f32, y: f32) -> Hit {
        s.ws.as_ref()
            .expect("ws")
            .pick(Vec3::new(x, y, 5.0), -Vec3::Z)
            .expect("on the plane")
    }

    fn strokes(s: &Session) -> Vec<Stroke> {
        let ws = s.ws.as_ref().expect("ws");
        ws.target_strokes().expect("a paint layer").2.to_vec()
    }

    fn points(s: &Session, index: usize) -> Vec<Vec3> {
        strokes(s)[index]
            .options
            .path
            .as_ref()
            .expect("a path")
            .points
            .iter()
            .map(|p| p.position)
            .collect()
    }

    /// The stroke's samples pass within `near` of `p`.
    fn passes(stroke: &Stroke, p: Vec3, near: f32) -> bool {
        stroke.samples.iter().any(|s| s.position.distance(p) < near)
    }

    /// Base colour's red where the plane is at (x, y).
    fn red_at(s: &Session, x: f32, y: f32) -> f32 {
        let ws = s.ws.as_ref().expect("ws");
        let (set, tx, ty) = ws.hit_texel(&hit(s, x, y)).expect("a texel");
        let out = ws.evaluators[set].composite(&ws.project.texture_sets[set], Channel::BaseColor);
        out[(ty * 128 + tx) as usize].x
    }

    #[test]
    fn a_path_is_made_edited_and_undone_point_by_point() {
        let mut s = session();
        assert!(s.active_path().is_none() && strokes(&s).is_empty());
        // Three clicks: one stroke along the curve through them (it bends across the seam at
        // x = 0, which is nothing to a path).
        for (x, y) in [(-0.6, 0.3), (-0.1, 0.7), (0.5, 0.4)] {
            let at = hit(&s, x, y);
            s.add_path_point(&at);
        }
        assert_eq!(s.active_path(), Some(0));
        assert_eq!(s.path.point, Some(2));
        let made = strokes(&s);
        assert_eq!(made.len(), 1);
        assert_eq!(points(&s, 0).len(), 3);
        let stroke = &made[0];
        let radius = stroke.brush.radius;
        assert!(stroke.samples.len() > 10, "{}", stroke.samples.len());
        for (x, y) in [(-0.6, 0.3), (-0.1, 0.7), (0.5, 0.4)] {
            assert!(
                passes(stroke, Vec3::new(x, y, 0.0), radius),
                "through ({x}, {y})"
            );
        }
        for pair in stroke.samples.windows(2) {
            assert!(pair[0].position.distance(pair[1].position) <= radius * 0.8);
            assert!(pair[1].position.z.abs() < 1e-5 && !pair[1].segment_start);
            assert_eq!(pair[1].view_dir, -pair[1].normal);
        }
        assert!(stroke.view.is_none());
        // It is painted: red along the path on both islands, not away from it.
        assert!(red_at(&s, -0.6, 0.3) > 0.9 && red_at(&s, 0.5, 0.4) > 0.9);
        assert!(red_at(&s, 0.8, 0.9) < 0.3 && red_at(&s, -0.8, 0.9) < 0.3);

        // A point moved: the stroke follows, and leaves where it was.
        let to = hit(&s, -0.1, 0.15);
        s.move_path_point(1, &to);
        assert_eq!(strokes(&s).len(), 1);
        let moved = &strokes(&s)[0];
        assert!(passes(moved, Vec3::new(-0.1, 0.15, 0.0), radius));
        assert!(!passes(moved, Vec3::new(-0.1, 0.7, 0.0), radius));
        assert!(red_at(&s, -0.1, 0.15) > 0.9 && red_at(&s, -0.1, 0.7) < 0.3);
        assert_eq!(s.path.point, Some(1));
        // A click adds after the selected point.
        let between = hit(&s, 0.2, 0.2);
        s.add_path_point(&between);
        assert_eq!(points(&s, 0)[2], between.position);
        assert_eq!(points(&s, 0).len(), 4);
        // Closed: the stroke returns to its first point.
        s.set_path_closed(true);
        let closed = &strokes(&s)[0];
        let (first, last) = (closed.samples[0], closed.samples[closed.samples.len() - 1]);
        assert!(first.position.distance(last.position) < 1e-4);
        s.set_path_closed(false);
        // The selected point deleted.
        s.run_action(Action::PathDeletePoint);
        assert_eq!(points(&s, 0).len(), 3);
        assert!(points(&s, 0).iter().all(|p| *p != between.position));

        // Every step is one undo step.
        let ws = s.ws.as_mut().expect("ws");
        for (label, count) in [
            ("Delete path point", 4),
            ("Open path", 4),
            ("Close path", 4),
            ("Add path point", 3),
            ("Move path point", 3),
        ] {
            assert_eq!(ws.history.undo_label(), Some(label));
            ws.undo();
            let now = ws.paths()[0].1.points.len();
            assert_eq!(now, count, "after undoing \u{201c}{label}\u{201d}");
        }
        assert!((ws.paths()[0].1.points[1].position.y - 0.7).abs() < 1e-5);
        for _ in 0..3 {
            ws.undo();
        }
        assert!(ws.paths().is_empty() && ws.target_strokes().expect("layer").2.is_empty());
        // The path is gone, so it is no longer the one being edited.
        assert!(s.active_path().is_none());
        assert!(red_at(&s, -0.6, 0.3) < 0.3);
        let ws = s.ws.as_mut().expect("ws");
        for _ in 0..3 {
            ws.redo();
        }
        assert_eq!(ws.paths()[0].1.points.len(), 3);
        assert_eq!(s.active_path(), Some(0));
    }

    #[test]
    fn paths_are_finished_taken_up_again_rebrushed_and_deleted() {
        let mut s = session();
        s.viewport_rect = glam_rect(800.0, 600.0);
        for (x, y) in [(-0.6, 0.3), (-0.2, 0.6)] {
            let at = hit(&s, x, y);
            s.add_path_point(&at);
        }
        // Enter ends the path; the next click starts another.
        s.run_action(Action::PathFinish);
        assert!(s.active_path().is_none());
        for (x, y) in [(0.3, 0.3), (0.7, 0.6)] {
            let at = hit(&s, x, y);
            s.add_path_point(&at);
        }
        assert_eq!(s.active_path(), Some(1));
        assert_eq!(strokes(&s).len(), 2);
        // A point of the first path, pressed where it is on screen, takes that path up again.
        let first = points(&s, 0)[1];
        let on_screen = s.world_to_screen(first).expect("in view");
        assert_eq!(s.path_point_at(on_screen), Some((0, 1)));
        assert_eq!(s.path_point_at(on_screen + Vec2::splat(40.0)), None);
        s.select_path(0, Some(1));
        assert_eq!(s.active_path(), Some(0));
        // The brush and material in use now, given to it: the other path keeps its own.
        s.settings.paint.base_color = [0.0, 1.0, 0.0];
        s.scale_brush(1.5);
        let wide = s.brush().radius;
        s.rebrush_path();
        let now = strokes(&s);
        assert_eq!(now[0].values[&Channel::BaseColor][..3], [0.0, 1.0, 0.0]);
        assert!((now[0].brush.radius - wide).abs() < 1e-6);
        assert_eq!(now[1].values[&Channel::BaseColor][..3], [1.0, 0.0, 0.0]);
        assert!(now[1].brush.radius < wide);
        assert_eq!(points(&s, 0).len(), 2);
        // Another tool ends the edit and leaves the strokes; another layer has no paths.
        s.set_tool(ToolKind::Paint);
        assert!(s.active_path().is_none() && strokes(&s).len() == 2);
        s.set_tool(ToolKind::Path);
        s.select_path(0, None);
        s.delete_path();
        assert!(s.active_path().is_none());
        assert_eq!(strokes(&s).len(), 1);
        assert_eq!(s.ws.as_ref().expect("ws").paths()[0].0, 0);
        // Deleting the points of a path one by one removes it with the last.
        s.select_path(0, None);
        s.delete_path_point();
        assert_eq!(points(&s, 0).len(), 1);
        s.delete_path_point();
        assert!(strokes(&s).is_empty() && s.active_path().is_none());
        // Deleting with no path does nothing.
        s.delete_path_point();
        s.delete_path();
        s.set_path_closed(true);
        s.rebrush_path();
        assert!(strokes(&s).is_empty());
    }

    /// A path's points have a size, an opacity and a way to pass them, each a change to undo;
    /// and a path can erase.
    #[test]
    fn a_paths_points_are_sized_faded_and_turned() {
        let mut s = session();
        s.viewport_rect = glam_rect(800.0, 600.0);
        s.settings.paint.size = 0.02;
        for (x, y) in [(-0.6, 0.4), (-0.05, 0.4), (-0.05, 0.8)] {
            let at = hit(&s, x, y);
            s.add_path_point(&at);
        }
        let radius = strokes(&s)[0].brush.radius;
        let near = |s: &Session, x: f32, y: f32| {
            let at = Vec3::new(x, y, 0.0);
            let samples = &strokes(s)[0].samples;
            *samples
                .iter()
                .min_by(|a, b| a.position.distance(at).total_cmp(&b.position.distance(at)))
                .expect("samples")
        };
        assert!(near(&s, -0.05, 0.4).radius.is_none(), "as every path was");
        // Dragging a slider is one step.
        s.select_path(0, Some(1));
        s.set_path_point_size(2.0);
        s.set_path_point_size(4.0);
        s.seal_edit();
        let wide = near(&s, -0.05, 0.4).radius.expect("a radius");
        assert!((wide - 4.0 * radius).abs() < 0.2 * radius, "{wide}");
        let end = near(&s, -0.6, 0.4).radius.expect("a radius");
        assert!((end - radius).abs() < 0.1 * radius, "{end}");
        s.set_path_point_opacity(0.0);
        s.seal_edit();
        assert!(near(&s, -0.05, 0.4).opacity.is_some_and(|o| o < 0.1));
        assert!(near(&s, -0.6, 0.4).opacity.is_none_or(|o| o > 0.95));
        let ws = s.ws.as_mut().expect("ws");
        ws.undo();
        ws.undo();
        assert!(near(&s, -0.05, 0.4).radius.is_none());
        assert_eq!(strokes(&s)[0].samples.len(), near_count(&s));

        // A corner: straight in, straight out.
        s.set_path_point_shape(PointShape::Corner);
        for p in &strokes(&s)[0].samples {
            let q = p.position;
            assert!((q.y - 0.4).abs() < 2e-3 || (q.x + 0.05).abs() < 2e-3, "{q}");
        }
        assert!(s.path_handles().is_none(), "a corner has nothing to hold");
        // A handle starts as the smooth curve had it, and turns the curve when it is dragged.
        s.set_path_point_shape(PointShape::Smooth);
        let smooth = strokes(&s)[0].clone();
        s.set_path_point_shape(PointShape::Handle);
        for p in &strokes(&s)[0].samples {
            assert!(passes(&smooth, p.position, 0.03), "{}", p.position);
        }
        let ends = s.path_handles().expect("a handle");
        assert_eq!(ends.len(), 2);
        assert_eq!(s.path_handle_at(ends[0].0), Some(1.0));
        assert_eq!(s.path_handle_at(ends[1].0), Some(-1.0));
        let to = hit(&s, -0.4, 0.7);
        s.drop_path_drag(PathDrag {
            point: 1,
            from: ends[0].0,
            to: Some(to),
            handle: Some(1.0),
        });
        let (path, k) = s.selected_path_point().expect("the point");
        let h = path.points[k].handle.expect("a handle");
        assert!(h.distance(Vec3::new(-0.35, 0.3, 0.0)) < 1e-4, "{h}");
        assert_eq!(path.points[k].position, points(&s, 0)[1], "it stays");
        // Moved, a point keeps its handle.
        let to = hit(&s, -0.1, 0.35);
        s.move_path_point(1, &to);
        let (path, k) = s.selected_path_point().expect("the point");
        assert_eq!(path.points[k].handle, Some(h));

        // Erasing: what was painted under it goes, and comes back when it paints again.
        assert!(red_at(&s, -0.6, 0.4) > 0.9);
        s.set_path_tool(Tool::Erase);
        assert!(s.path_tool() == Tool::Erase && red_at(&s, -0.6, 0.4) < 0.3);
        assert_eq!(strokes(&s)[0].tool, Tool::Erase);
        s.set_path_tool(Tool::Paint);
        assert!(s.path_tool() == Tool::Paint && red_at(&s, -0.6, 0.4) > 0.9);
    }

    #[test]
    fn a_path_between_points_far_apart_runs_smoothly_over_the_surface() {
        let ws = Workspace::new_project("fixture:uv_sphere", 64).expect("workspace");
        let on = |x: f32, y: f32| {
            let p = Vec3::new(x, y, (1.0 - x * x - y * y).max(0.0).sqrt());
            let hit = ws.nearest_surface(p, p, 1.0, None).expect("on the ball");
            point_at(&hit)
        };
        let path = StrokePath {
            points: vec![on(-0.8, 0.13), on(0.8, -0.1)],
            ..Default::default()
        };
        let samples = ws.path_samples(0, &path, 0.02);
        assert!(samples.len() > 50);
        // Its way turns by little from sample to sample, and all of it is on the ball.
        for w in samples.windows(3) {
            let (a, b) = (
                (w[1].position - w[0].position).normalize(),
                (w[2].position - w[1].position).normalize(),
            );
            assert!(a.dot(b) > 0.97, "{} at {}", a.dot(b), w[1].position);
            assert!((w[1].position.length() - 1.0).abs() < 0.01);
        }
    }

    /// Samples the first path's stroke has when it is made again.
    fn near_count(s: &Session) -> usize {
        let ws = s.ws.as_ref().expect("ws");
        let (_, path) = ws.paths()[0];
        ws.path_samples(0, path, strokes(s)[0].brush.radius).len()
    }

    fn glam_rect(w: f32, h: f32) -> crate::geometry::Rect {
        crate::geometry::Rect::from_min_size(Vec2::ZERO, Vec2::new(w, h))
    }

    #[test]
    fn paths_are_saved_with_their_strokes() {
        let mut s = session();
        for (x, y) in [(-0.6, 0.3), (-0.1, 0.7), (0.5, 0.4)] {
            let at = hit(&s, x, y);
            s.add_path_point(&at);
        }
        s.set_path_closed(true);
        let dir = tempfile::tempdir().expect("dir");
        let file = dir.path().join("paths.cdproj");
        let ws = s.ws.as_mut().expect("ws");
        ws.save(Some(&file)).expect("save");
        let before = ws.paths()[0].1.clone();
        let (reopened, _) = Workspace::open_project(&file).expect("open");
        let paths = {
            let mut r = reopened;
            r.active_layer = ws.active_layer;
            r.paths()
                .into_iter()
                .map(|(i, p)| (i, p.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(paths, [(0, before)]);
    }

    #[test]
    fn a_path_cannot_be_painted_where_nothing_can() {
        let mut s = session();
        // No channel to paint: a warning, no stroke.
        s.settings.paint.use_base_color = false;
        s.settings.paint.use_roughness = false;
        s.settings.paint.use_metallic = false;
        s.settings.paint.use_height = false;
        s.settings.paint.use_emissive = false;
        let at = hit(&s, 0.2, 0.5);
        s.add_path_point(&at);
        assert!(strokes(&s).is_empty() && s.active_path().is_none());
        assert!(s.log.iter().any(|e| e.text.contains("Tick a channel")));
    }
}
