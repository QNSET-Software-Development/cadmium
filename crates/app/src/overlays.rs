//! Vector overlays over the 3D view: the symmetry planes and centre, the polygon-fill hover
//! outline and drag rectangle, the clone source, the lazy-mouse string, the eyedropper reticle
//! and the axis gizmo. [`build`] describes them in the view's coordinates; [`paint`] draws them.

use cadmium_core::session::Session;
use cadmium_core::settings::ToolKind;
use glam::{Vec2, Vec3};

/// Straight RGBA (alpha 0-255).
pub type Rgba = [u8; 4];

const ACCENT: (u8, u8, u8) = (232, 232, 232);
const AXIS_COLORS: [(u8, u8, u8); 3] = [(232, 86, 86), (120, 204, 96), (92, 140, 240)];
const NONE: Rgba = [0, 0, 0, 0];

fn rgba((r, g, b): (u8, u8, u8), alpha: f32) -> Rgba {
    [r, g, b, (alpha.clamp(0.0, 1.0) * 255.0).round() as u8]
}

/// One shape, in the view's logical coordinates.
#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    /// Connected segments.
    Line {
        points: Vec<Vec2>,
        stroke: Rgba,
        width: f32,
    },
    /// Separate segments.
    Segments {
        pairs: Vec<[Vec2; 2]>,
        stroke: Rgba,
        width: f32,
    },
    Circle {
        center: Vec2,
        radius: f32,
        stroke: Rgba,
        fill: Rgba,
        width: f32,
    },
    Polygon {
        points: Vec<Vec2>,
        stroke: Rgba,
        fill: Rgba,
        width: f32,
    },
    Label {
        at: Vec2,
        text: String,
        color: Rgba,
    },
}

/// The shapes to draw, built up per frame.
#[derive(Debug, Default)]
pub struct Shapes {
    pub shapes: Vec<Shape>,
}

impl Shapes {
    fn line(&mut self, a: Vec2, b: Vec2, stroke: Rgba, width: f32) {
        self.shapes.push(Shape::Line {
            points: vec![a, b],
            stroke,
            width,
        });
    }

    fn circle(&mut self, center: Vec2, radius: f32, stroke: Rgba, fill: Rgba, width: f32) {
        self.shapes.push(Shape::Circle {
            center,
            radius,
            stroke,
            fill,
            width,
        });
    }

    fn polygon(&mut self, points: &[Vec2], stroke: Rgba, fill: Rgba, width: f32) {
        if !points.is_empty() {
            self.shapes.push(Shape::Polygon {
                points: points.to_vec(),
                stroke,
                fill,
                width,
            });
        }
    }
}

/// The overlays for the session's current state; `size` is the 3D view's logical size.
pub fn build(s: &Session, size: Vec2) -> Shapes {
    let mut out = Shapes::default();
    if s.ws.is_none() {
        return out;
    }
    tool_overlays(s, &mut out);
    symmetry(s, &mut out);
    cursor(s, &mut out);
    gizmo(s, size, &mut out);
    out
}

fn tool_overlays(s: &Session, out: &mut Shapes) {
    let tool = s.settings.paint.tool;
    let accent = rgba(ACCENT, 1.0);
    if tool == ToolKind::Clone {
        if let Some(src) = s
            .clone_source
            .filter(|_| s.clone_space == cadmium_painting::ViewSpace::Camera)
        {
            let c = s.view_to_screen(src);
            out.circle(c, 9.0, accent, NONE, 1.5);
            out.line(c - Vec2::X * 14.0, c + Vec2::X * 14.0, accent, 1.5);
            out.line(c - Vec2::Y * 14.0, c + Vec2::Y * 14.0, accent, 1.5);
        }
        // Where the brush copies from.
        let offset = match (s.clone_offset, s.clone_space) {
            (Some(o), cadmium_painting::ViewSpace::Camera)
                if s.settings.paint.tools.clone_aligned =>
            {
                Some(o)
            }
            _ => None,
        };
        if let (Some(pos), Some(o)) = (s.hover_pos, offset) {
            let from = s.view_to_screen(s.screen_to_view(pos) + o);
            out.circle(
                from,
                s.screen_brush_radius().max(4.0),
                rgba(ACCENT, 0.8),
                NONE,
                1.0,
            );
            out.line(pos, from, rgba((255, 255, 255), 0.25), 1.0);
        }
    }
    // The handles of a projected picture: x red, y green, z blue, as the axes in the corner.
    if let Some(gizmo) = s.gizmo() {
        use cadmium_core::gizmo::Handle;
        let held = s
            .gizmo_drag
            .as_ref()
            .map(|d| d.handle)
            .or_else(|| s.hover_pos.and_then(|p| s.handle_at(p)));
        let color = |axis: usize| [(226, 92, 86), (112, 196, 92), (92, 138, 232)][axis];
        let shade = |axis: usize, handle: Handle, a: f32| {
            if held == Some(handle) {
                rgba((255, 255, 255), a.max(0.95))
            } else {
                rgba(color(axis), a)
            }
        };
        for k in 0..gizmo.outline.len() {
            let (a, b) = (gizmo.outline[k], gizmo.outline[(k + 1) % 4]);
            out.line(a, b, rgba((255, 255, 255), 0.45), 1.0);
        }
        // A grid's lines (those on the far side faintly), and its points.
        for line in &gizmo.lines {
            for near in [false, true] {
                let pairs: Vec<[Vec2; 2]> = line
                    .windows(2)
                    .filter(|w| (w[0].1 && w[1].1) == near)
                    .map(|w| [w[0].0, w[1].0])
                    .collect();
                if !pairs.is_empty() {
                    out.shapes.push(Shape::Segments {
                        pairs,
                        stroke: rgba((255, 255, 255), if near { 0.6 } else { 0.12 }),
                        width: 1.0,
                    });
                }
            }
        }
        for shape in &gizmo.shapes {
            let points = &shape.points;
            match shape.handle {
                Handle::Point(_) => {
                    if let Some((at, _)) = points.first() {
                        let on = held == Some(shape.handle);
                        let fill = if on { accent } else { rgba((24, 25, 28), 0.9) };
                        out.circle(*at, 3.5, rgba((255, 255, 255), 0.9), fill, 1.2);
                    }
                }
                Handle::Turn(k) => {
                    for w in points.windows(2) {
                        // (The far half faintly.)
                        let a = if w[0].1 && w[1].1 { 0.9 } else { 0.18 };
                        out.line(w[0].0, w[1].0, shade(k, shape.handle, a), 1.6);
                    }
                }
                Handle::Move(k) => {
                    if let [(from, _), (tip, _)] = points.as_slice() {
                        let c = shade(k, shape.handle, 0.95);
                        out.line(*from, *tip, c, 2.0);
                        out.circle(*tip, 4.5, c, c, 1.0);
                    }
                }
                Handle::Size | Handle::Middle => {
                    if let Some((at, _)) = points.first() {
                        let on = held == Some(shape.handle);
                        let fill = if on { accent } else { rgba((24, 25, 28), 0.9) };
                        out.circle(*at, 5.0, rgba((255, 255, 255), 0.9), fill, 1.5);
                        if shape.handle == Handle::Size {
                            out.line(gizmo.center, *at, rgba((255, 255, 255), 0.25), 1.0);
                        }
                    }
                }
            }
        }
    }
    if tool == ToolKind::Path
        && let Some(ws) = &s.ws
    {
        let active = s.active_path();
        let (lo, hi) = ws.surface.bounds();
        let step = ((hi - lo).length() / 150.0).max(1e-6);
        for (index, path) in ws.paths() {
            let on = Some(index) == active;
            // The curve through the points as they are: a held point where it is dragged to.
            let mut path = path.clone();
            if on
                && let Some(drag) = s.path.drag
                && let Some(p) = path.points.get_mut(drag.point)
            {
                drag.apply(p);
            }
            let line = rgba(ACCENT, if on { 0.9 } else { 0.4 });
            let curve: Vec<Option<Vec2>> = path
                .curve(step)
                .iter()
                .map(|c| s.world_to_screen(c.position))
                .collect();
            let pairs: Vec<[Vec2; 2]> = curve
                .windows(2)
                .filter_map(|w| Some([w[0]?, w[1]?]))
                .collect();
            if !pairs.is_empty() {
                out.shapes.push(Shape::Segments {
                    pairs,
                    stroke: line,
                    width: if on { 1.5 } else { 1.0 },
                });
            }
            // The selected point's handle: a line through the point with an end to hold on
            // either side.
            if on
                && let Some(handles) = s.path_handles()
                && let Some(p) = s.path.point.and_then(|k| path.points.get(k))
                && let Some(at) = s.path_point_on_screen(p)
            {
                for (end, _) in handles {
                    out.line(at, end, rgba((255, 255, 255), 0.7), 1.0);
                    out.circle(end, 3.5, accent, rgba((24, 25, 28), 0.9), 1.5);
                }
            }
            for (k, p) in path.points.iter().enumerate() {
                let Some(at) = s.path_point_on_screen(p) else {
                    continue;
                };
                let selected = on && s.path.point == Some(k);
                out.circle(
                    at,
                    if selected { 5.5 } else { 4.0 },
                    line,
                    if selected {
                        accent
                    } else {
                        rgba((24, 25, 28), 0.9)
                    },
                    1.5,
                );
            }
        }
    }
    if tool == ToolKind::PolygonFill {
        if let Some((_, _, edges)) = &s.fill_hover {
            let pairs: Vec<[Vec2; 2]> = edges
                .iter()
                .filter_map(|e| Some([s.world_to_screen(e[0])?, s.world_to_screen(e[1])?]))
                .collect();
            if !pairs.is_empty() {
                out.shapes.push(Shape::Segments {
                    pairs,
                    stroke: accent,
                    width: 1.5,
                });
            }
        }
        if let (Some(a), Some(b)) = (s.fill_drag, s.hover_pos)
            && (b - a).length() >= 5.0
        {
            let (lo, hi) = (a.min(b), a.max(b));
            out.polygon(
                &[lo, Vec2::new(hi.x, lo.y), hi, Vec2::new(lo.x, hi.y)],
                accent,
                rgba(ACCENT, 0.12),
                1.0,
            );
        }
    }
}

/// The mirror planes through the symmetry centre, spanning the model, the radial axis and the
/// centre itself, while symmetry is on.
fn symmetry(s: &Session, out: &mut Shapes) {
    let sym = s.settings.paint.brush.symmetry;
    if !sym.is_active() || !s.settings.paint.tool.uses_brush() {
        return;
    }
    let (Some(ws), Some(c)) = (&s.ws, s.symmetry_center()) else {
        return;
    };
    let (lo, hi) = ws.surface.bounds();
    let half = (hi - lo) * 0.55;
    for (axis, &on) in sym.mirror.iter().enumerate() {
        if !on {
            continue;
        }
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let corner = |a: f32, b: f32| {
            let mut p = c;
            p[u] += a * half[u];
            p[v] += b * half[v];
            s.world_to_screen(p)
        };
        let pts: Vec<Vec2> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .iter()
            .filter_map(|&(a, b)| corner(a, b))
            .collect();
        if pts.len() == 4 {
            out.polygon(
                &pts,
                rgba(AXIS_COLORS[axis], 0.6),
                rgba(AXIS_COLORS[axis], 0.08),
                1.0,
            );
        }
    }
    if sym.radial > 1 {
        let mut d = Vec3::ZERO;
        d[sym.axis.min(2) as usize] = half.max_element();
        if let (Some(a), Some(b)) = (s.world_to_screen(c - d), s.world_to_screen(c + d)) {
            out.line(a, b, rgba(ACCENT, 0.8), 1.5);
        }
    }
    if let Some(p) = s.world_to_screen(c) {
        out.circle(p, 3.5, NONE, rgba(ACCENT, 1.0), 0.0);
    }
}

/// The lazy-mouse string and the eyedropper reticle (the brush outline is the view's own).
fn cursor(s: &Session, out: &mut Shapes) {
    let Some(pos) = s.hover_pos else { return };
    if let Some(lazy) = s.lazy
        && s.settings.paint.lazy_mouse > 0.0
        && s.ws.as_ref().is_some_and(|w| w.is_painting())
    {
        out.line(lazy, pos, rgba((255, 255, 255), 0.55), 1.0);
        out.circle(lazy, 3.0, NONE, rgba(ACCENT, 1.0), 0.0);
    }
    if s.settings.paint.tool == ToolKind::Eyedropper {
        let white = rgba((255, 255, 255), 1.0);
        out.circle(pos, 7.0, white, NONE, 1.5);
        out.line(pos - Vec2::X * 12.0, pos - Vec2::X * 4.0, white, 1.5);
        out.line(pos + Vec2::X * 4.0, pos + Vec2::X * 12.0, white, 1.5);
    }
}

/// The world axes as the camera sees them, bottom left.
/// The middle of the axes in the corner of a view of `size`.
pub fn axes_center(size: Vec2) -> Vec2 {
    Vec2::new(44.0, size.y - 44.0)
}

/// The ends of the axes in the corner, the far ones first: where each is, how near, which axis,
/// and the view it stands for (an index into the renderer's `STANDARD_VIEWS`).
fn axis_ends(s: &Session, size: Vec2) -> Vec<(Vec2, f32, usize, usize)> {
    let view = s.camera.view();
    // (Front and back are +-Z, left and right -+X, above and below +-Y.)
    let mut ends: Vec<_> = [
        (Vec3::Z, 2, 0),
        (-Vec3::Z, 2, 1),
        (-Vec3::X, 0, 2),
        (Vec3::X, 0, 3),
        (Vec3::Y, 1, 4),
        (-Vec3::Y, 1, 5),
    ]
    .into_iter()
    .map(|(axis, i, looks)| {
        let v = view.transform_vector3(axis);
        (
            axes_center(size) + Vec2::new(v.x, -v.y) * 24.0,
            v.z,
            i,
            looks,
        )
    })
    .collect();
    ends.sort_by(|a, b| a.1.total_cmp(&b.1));
    ends
}

/// The view a click at `at` on the axes in the corner asks for: the nearest end there.
pub fn axis_at(s: &Session, size: Vec2, at: Vec2) -> Option<usize> {
    axis_ends(s, size)
        .into_iter()
        .rev()
        .find(|(end, ..)| (*end - at).length() <= 8.0)
        .map(|(.., looks)| looks)
}

fn gizmo(s: &Session, size: Vec2, out: &mut Shapes) {
    let center = axes_center(size);
    out.circle(center, 33.0, NONE, [0, 0, 0, 70], 0.0);
    for (end, _, i, looks) in axis_ends(s, size) {
        let color = rgba(AXIS_COLORS[i], 1.0);
        // (The other ends are small and have no name.)
        if !matches!(looks, 0 | 3 | 4) {
            out.circle(end, 4.5, color, [0, 0, 0, 120], 1.2);
            continue;
        }
        out.line(center, end, color, 2.0);
        out.circle(end, 7.0, NONE, color, 0.0);
        out.shapes.push(Shape::Label {
            at: end,
            text: ["X", "Y", "Z"][i].into(),
            color: [0, 0, 0, 255],
        });
    }
}

fn color(c: Rgba) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3])
}

/// Draws `shapes` with their origin at `origin`.
pub fn paint(painter: &egui::Painter, origin: egui::Pos2, shapes: &Shapes) {
    let at = |p: Vec2| origin + egui::vec2(p.x, p.y);
    for shape in &shapes.shapes {
        match shape {
            Shape::Line {
                points,
                stroke,
                width,
            } => {
                painter.add(egui::Shape::line(
                    points.iter().map(|&p| at(p)).collect(),
                    egui::Stroke::new(*width, color(*stroke)),
                ));
            }
            Shape::Segments {
                pairs,
                stroke,
                width,
            } => {
                let stroke = egui::Stroke::new(*width, color(*stroke));
                for [a, b] in pairs {
                    painter.line_segment([at(*a), at(*b)], stroke);
                }
            }
            Shape::Circle {
                center,
                radius,
                stroke,
                fill,
                width,
            } => {
                painter.add(egui::epaint::CircleShape {
                    center: at(*center),
                    radius: *radius,
                    fill: color(*fill),
                    stroke: egui::Stroke::new(*width, color(*stroke)),
                });
            }
            Shape::Polygon {
                points,
                stroke,
                fill,
                width,
            } => {
                painter.add(egui::Shape::convex_polygon(
                    points.iter().map(|&p| at(p)).collect(),
                    color(*fill),
                    egui::Stroke::new(*width, color(*stroke)),
                ));
            }
            Shape::Label {
                at: p,
                text,
                color: c,
            } => {
                painter.text(
                    at(*p),
                    egui::Align2::CENTER_CENTER,
                    text,
                    egui::FontId::proportional(9.5),
                    color(*c),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gizmo_shows_three_labelled_axes() {
        let s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        // No project: nothing.
        assert!(build(&s, Vec2::new(800.0, 600.0)).shapes.is_empty());
        let mut out = Shapes::default();
        gizmo(&s, Vec2::new(800.0, 600.0), &mut out);
        let labels = out
            .shapes
            .iter()
            .filter(|s| matches!(s, Shape::Label { .. }))
            .count();
        assert_eq!(labels, 3);
        // The disc, then a line and a dot per axis, and a ring for its other end.
        assert_eq!(out.shapes.len() - labels, 1 + 3 * 2 + 3);
    }

    #[test]
    fn a_click_on_an_axis_looks_along_it() {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        let size = Vec2::new(800.0, 600.0);
        for want in 0..6 {
            s.camera.look(0.7, 0.4);
            let (at, ..) = axis_ends(&s, size)
                .into_iter()
                .find(|e| e.3 == want)
                .expect("all six");
            assert_eq!(axis_at(&s, size, at), Some(want));
            s.look_along(want);
            assert_eq!(s.standard_view(), Some(want));
            // It now points at the viewer: the one in front is clicked, which turns round.
            assert_eq!(axis_at(&s, size, axes_center(size)), Some(want));
        }
        assert_eq!(axis_at(&s, size, Vec2::new(200.0, 200.0)), None);
    }
}
