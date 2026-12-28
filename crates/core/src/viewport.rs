//! 3D viewport interaction, independent of the UI toolkit: the shell reports each frame's
//! pointer input as a [`PointerFrame`] and [`handle`] moves the camera, paints, fills, picks
//! colours and transforms the projection or stencil image.

use crate::keymap::Modifiers;
use crate::session::{Level, Session};
use crate::settings::ToolKind;
use crate::workspace::{Hit, Workspace};
use glam::Vec2;

/// A pointer button.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Button {
    Primary = 0,
    Secondary = 1,
    Middle = 2,
}

/// One frame of pointer input over the 3D viewport, in the shell's logical screen units.
#[derive(Debug, Clone, Default)]
pub struct PointerFrame {
    /// The pointer, while it is over the viewport (and not over an overlay on it).
    pub hover: Option<Vec2>,
    /// Every position the pointer moved through since the last frame, oldest first.
    pub moves: Vec<Vec2>,
    /// Buttons that went down this frame.
    pub pressed: [bool; 3],
    /// Buttons that went up this frame.
    pub released: [bool; 3],
    /// Buttons held down.
    pub down: [bool; 3],
    /// Buttons dragging, after being pressed in the viewport.
    pub dragging: [bool; 3],
    /// Pointer movement since the last frame while dragging.
    pub drag_delta: Vec2,
    /// Where the current press started.
    pub press_origin: Option<Vec2>,
    /// Wheel scroll over the viewport, in points (+ is away from the user: zoom in).
    pub scroll: f32,
    pub modifiers: Modifiers,
    /// The image-transform key is held (and no text field has keyboard focus).
    pub transform_key: bool,
}

impl PointerFrame {
    pub fn pressed(&self, b: Button) -> bool {
        self.pressed[b as usize]
    }

    pub fn released(&self, b: Button) -> bool {
        self.released[b as usize]
    }

    pub fn down(&self, b: Button) -> bool {
        self.down[b as usize]
    }

    pub fn dragging(&self, b: Button) -> bool {
        self.dragging[b as usize]
    }

    pub fn hovered(&self) -> bool {
        self.hover.is_some()
    }
}

/// The image placement the transform key edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageTarget {
    Projection,
    Stencil,
}

/// The image the transform key edits: the projection with the Projection tool, otherwise the
/// enabled stencil.
pub fn image_target(s: &Session) -> Option<ImageTarget> {
    if s.settings.paint.tool == ToolKind::Projection && !s.projection.images.is_empty() {
        Some(ImageTarget::Projection)
    } else if s.stencil().is_some() && s.settings.paint.tool.uses_brush() {
        Some(ImageTarget::Stencil)
    } else {
        None
    }
}

/// Whether the held transform key moves the projection or stencil image (instead of the camera
/// or the brush).
pub fn transforming_image(s: &Session, f: &PointerFrame) -> bool {
    f.transform_key && image_target(s).is_some()
}

/// Handles one frame of viewport input.
pub fn handle(s: &mut Session, f: &PointerFrame) {
    if s.ws.is_none() {
        return;
    }
    camera(s, f);
    tools(s, f);
}

fn camera(s: &mut Session, f: &PointerFrame) {
    // While an image is being transformed, the mouse moves the image instead.
    if transforming_image(s, f) {
        return;
    }
    // Right-drag or Alt+left orbits, middle-drag or Shift+right pans, wheel zooms, and
    // Ctrl+right-drag turns the light.
    let (alt, shift) = (f.modifiers.alt, f.modifiers.shift);
    let delta = f.drag_delta;
    if f.dragging(Button::Secondary) && f.modifiers.command && !shift {
        s.turn_light(delta.x * 0.5);
        return;
    }
    if (f.dragging(Button::Secondary) && !shift) || (f.dragging(Button::Primary) && alt) {
        s.camera.orbit(delta * 0.008);
    }
    if f.dragging(Button::Middle) || (f.dragging(Button::Secondary) && shift) {
        let height = s.viewport_rect.height().max(1.0);
        s.camera
            .pan(delta / height, s.viewport_rect.width() / height);
    }
    if f.hovered() && f.scroll != 0.0 && !resize_brush_with_wheel(s, f) {
        s.camera.zoom((-f.scroll * 0.0015).exp());
    }
}

/// How fast Ctrl+wheel resizes the brush: a factor of e per this many points of scroll.
const BRUSH_WHEEL_POINTS: f32 = 330.0;

/// Ctrl+wheel resizes the brush of a brush tool (up: larger) instead of zooming the view.
/// Returns whether it did.
pub fn resize_brush_with_wheel(s: &mut Session, f: &PointerFrame) -> bool {
    if !f.modifiers.command
        || !f.hovered()
        || f.scroll == 0.0
        || !s.settings.paint.tool.uses_brush()
    {
        return false;
    }
    s.scale_brush((f.scroll / BRUSH_WHEEL_POINTS).exp());
    true
}

/// Moves a placement by `(dx, dy)` view units. With `constrain`, only along the dominant axis
/// of the whole drag (`drag`: its start and current screen positions).
pub fn constrained_move(
    p: &mut cadmium_painting::Placement,
    dx: f32,
    dy: f32,
    constrain: bool,
    drag: Option<(Vec2, Vec2)>,
) {
    let (mut dx, mut dy) = (dx, dy);
    if constrain && let Some((from, to)) = drag {
        let d = to - from;
        if d.x.abs() >= d.y.abs() {
            dy = 0.0;
        } else {
            dx = 0.0;
        }
    }
    p.center[0] += dx;
    p.center[1] += dy;
}

/// Rotates a placement by `degrees`; with `snap`, its rotation lands on 15-degree steps.
pub fn rotate(p: &mut cadmium_painting::Placement, degrees: f32, snap: bool) {
    let r = (p.rotation_deg + degrees).rem_euclid(360.0);
    p.rotation_deg = if snap {
        ((r / 15.0).round() * 15.0).rem_euclid(360.0)
    } else {
        r
    };
}

/// Drag moves the image, right-drag rotates it, scrolling scales it.
fn transform_image(s: &mut Session, f: &PointerFrame) {
    let Some(target) = image_target(s) else {
        return;
    };
    let h = s.viewport_rect.height().max(1.0);
    let delta = f.drag_delta;
    let scroll = if f.hovered() { f.scroll } else { 0.0 };
    let placement = match target {
        ImageTarget::Projection => &mut s.projection.placement,
        ImageTarget::Stencil => &mut s.stencil_placement,
    };
    if f.dragging(Button::Primary) {
        let latest = f.moves.last().copied().or(f.hover);
        constrained_move(
            placement,
            delta.x / h * 2.0,
            -delta.y / h * 2.0,
            f.modifiers.shift,
            f.press_origin.zip(latest),
        );
    }
    if f.dragging(Button::Secondary) {
        rotate(placement, -delta.x * 0.4, f.modifiers.command);
    }
    if scroll != 0.0 {
        placement.scale = (placement.scale * (scroll * 0.0015).exp()).clamp(0.02, 8.0);
    }
}

/// The path tool. A press on a point of a path takes hold of it: dragged, it moves (to where it
/// is let go on the model); the path it is on becomes the one being edited. A press anywhere
/// else on the model adds a point there to the path being made, or starts a path.
fn path(s: &mut Session, f: &PointerFrame, pressed: bool, up: bool) {
    if pressed {
        let Some(at) = s.hover_pos else { return };
        if let Some(end) = s.path_handle_at(at)
            && let Some(point) = s.path.point
        {
            s.path.drag = Some(crate::paths::PathDrag {
                point,
                from: at,
                to: None,
                handle: Some(end),
            });
        } else if let Some((index, point)) = s.path_point_at(at) {
            s.select_path(index, Some(point));
            s.path.drag = Some(crate::paths::PathDrag {
                point,
                from: at,
                to: None,
                handle: None,
            });
        } else if let Some(hit) = s.hover {
            s.add_path_point(&hit);
        }
        return;
    }
    let Some(mut drag) = s.path.drag else { return };
    if let Some(at) = f.moves.last().copied().or(s.hover_pos)
        && (drag.to.is_some() || (at - drag.from).length() > crate::paths::DRAG_START)
        && let Some(hit) = s.pick_at(at)
    {
        drag.to = Some(hit);
        s.path.drag = Some(drag);
    }
    if up {
        s.path.drag = None;
        if drag.to.is_some() {
            s.drop_path_drag(drag);
        }
    }
}

fn tools(s: &mut Session, f: &PointerFrame) {
    let (alt, ctrl, shift) = (f.modifiers.alt, f.modifiers.command, f.modifiers.shift);
    let pressed = f.pressed(Button::Primary);
    let released = f.released(Button::Primary);
    let down = f.down(Button::Primary);
    let hovered = f.hovered();
    s.hover_pos = f.hover;
    s.hover = s.hover_pos.and_then(|p| s.pick_at(p));
    let painting = s.ws.as_ref().is_some_and(Workspace::is_painting);
    let tool = s.settings.paint.tool;

    if !painting && transforming_image(s, f) {
        s.stroke_armed = false;
        transform_image(s, f);
        return;
    }
    if s.marks_seams() {
        s.stroke_armed = false;
        if let Some(hit) = s.hover.filter(|_| pressed && hovered && !alt && !painting) {
            s.mark_seam_at(hit, shift, ctrl, None);
        }
        return;
    }
    // The handles of a projected picture go before the tools.
    if s.gizmo_drag.is_some() {
        if let Some(&at) = f.moves.last() {
            s.drag_handle(at, ctrl);
        }
        if released || !down {
            s.drop_handle();
        }
        s.stroke_armed = false;
        return;
    }
    if pressed
        && hovered
        && !alt
        && !painting
        && let Some(at) = s.hover_pos
        && s.grab_handle(at)
    {
        s.stroke_armed = false;
        return;
    }
    // Picking the symmetry centre.
    if s.picking_symmetry_center && pressed && hovered {
        if let Some(hit) = s.hover {
            s.settings.paint.symmetry_center = Some(hit.position.to_array());
            s.notify(Level::Info, "Symmetry center set.");
        }
        s.picking_symmetry_center = false;
        return;
    }
    // Picking the parts of the model a layer is limited to.
    if let Some(layer) = s.picking_parts
        && pressed
        && hovered
    {
        if let (Some(hit), Some(ws)) = (s.hover, &mut s.ws)
            && let Err(e) = ws.toggle_part(layer, &hit)
        {
            s.notify(Level::Error, e);
        }
        return;
    }
    // Picking an ID colour for a Color selection mask.
    if let Some((layer, effect, slot)) = s.picking_id_color
        && pressed
        && hovered
    {
        s.picking_id_color = None;
        let color = s.hover.and_then(|hit| s.ws.as_ref()?.baked_id_at(&hit));
        match color {
            Some(c) => {
                if let Some(ws) = &mut s.ws
                    && let Err(e) = ws.set_selected_color(layer, effect, slot, c)
                {
                    s.notify(Level::Error, e);
                }
            }
            None => s.notify(Level::Warn, "No baked ID map there: bake mesh maps first."),
        }
        return;
    }
    // A plugin's tool takes the place of Cadmium's.
    if s.plugins.tool().is_some() {
        let at = f.hover.or(f.moves.last().copied()).and_then(|p| {
            let r = s.viewport_rect;
            let place = (p - r.min) / Vec2::new(r.width().max(1.0), r.height().max(1.0));
            let ray = s.camera.ray(place, r.width() / r.height().max(1.0));
            s.at_pointer(Some(ray), s.hover.as_ref(), p, f.modifiers)
        });
        s.plugin_tool_input(f, at);
        return;
    }
    if tool == ToolKind::PolygonFill {
        fill(s, f, pressed, released || !down, ctrl, alt);
        return;
    }
    if tool == ToolKind::Path {
        path(s, f, pressed && hovered && !alt, released || !down);
        return;
    }
    // Ctrl+click sets the clone source.
    if tool == ToolKind::Clone && ctrl && pressed && !painting && hovered {
        if let Some(pos) = s.hover_pos.filter(|_| s.hover.is_some()) {
            let at = s.screen_to_view(pos);
            s.set_clone_source(cadmium_painting::ViewSpace::Camera, at);
        }
        return;
    }

    if released || !down {
        s.stroke_armed = false;
    }
    if pressed && !alt && hovered && !painting && s.hover.is_none() && tool != ToolKind::Eyedropper
    {
        s.stroke_armed = true;
    }
    // Begin on press over the model, or when an armed drag first reaches it.
    let begin = !painting && !alt && ((pressed && hovered) || (s.stroke_armed && down));
    if begin {
        let Some((hit, at)) = s.hover.zip(s.hover_pos).or_else(|| {
            f.moves
                .iter()
                .rev()
                .find_map(|&p| s.pick_at(p).map(|h| (h, p)))
        }) else {
            return;
        };
        s.stroke_armed = false;
        match tool {
            ToolKind::Eyedropper => {
                if let Some(m) = s.sample_material(&hit) {
                    s.settings.paint.take(&m);
                    s.settings.push_recent_color(m.base_color);
                    s.notify(
                        Level::Info,
                        format!(
                            "Picked {} \u{b7} roughness {:.2} \u{b7} metallic {:.2}",
                            crate::colors::hex_of(m.base_color),
                            m.roughness,
                            m.metallic
                        ),
                    );
                }
            }
            tool => {
                let values = s.paint_values();
                let mask_target = s.ws.as_ref().is_some_and(|w| w.active_effect.is_some());
                if values.is_empty() && !mask_target {
                    s.notify(Level::Warn, "Tick a channel in Properties to paint.");
                    return;
                }
                if tool == ToolKind::Paint && s.settings.paint.use_base_color {
                    let c = s.settings.paint.base_color;
                    s.settings.push_recent_color(c);
                }
                let line = shift && pressed && s.last_stroke_end.is_some();
                let start_at = if line {
                    s.last_stroke_end.and_then(|p| s.world_to_screen(p))
                } else {
                    Some(at)
                };
                let view = s.stroke_view();
                let start_view = start_at.map(|p| s.screen_to_view(p));
                let units = s.viewport_units_per_point();
                let spec = match s.stroke_spec(tool, view, start_view, units) {
                    Ok(spec) if tool == ToolKind::Particles => s.particle_spec(spec, &hit),
                    Ok(spec) => spec,
                    Err(e) => {
                        s.notify(Level::Warn, e);
                        return;
                    }
                };
                let start = move |s: &mut Session, hit: &Hit| {
                    let result = s.ws.as_mut().map(|ws| ws.begin_stroke_with(hit, spec));
                    match result {
                        Some(Err(e)) => {
                            s.notify(Level::Warn, e);
                            false
                        }
                        Some(Ok(())) => true,
                        None => false,
                    }
                };
                if tool == ToolKind::Particles {
                    // The stroke begins with the first particles let go.
                    if start(s, &hit) {
                        s.particles = Default::default();
                        s.emit_particles(&hit, true);
                    }
                } else if line {
                    if let Some(to) = s.hover_pos {
                        straight_line(s, to, start);
                    }
                } else if start(s, &hit) {
                    s.lazy = s.hover_pos;
                    s.smoother = crate::smoothing::Smoother::start(at);
                    s.last_stroke_end = Some(hit.position);
                }
            }
        }
    } else if painting && !s.stroke_in_uv {
        let way = brush_way(s, &f.moves, released || !down);
        let mut hits: Vec<_> = way.iter().map(|&p| s.pick_at(p)).collect();
        if let Some(h) = hits.iter().rev().flatten().next() {
            s.last_stroke_end = Some(h.position);
        }
        if tool == ToolKind::Particles {
            // The brush itself paints nothing: it lets particles go as it moves.
            for h in hits.iter().flatten() {
                s.move_particles(h);
            }
            hits.clear();
        }
        if let Some(ws) = &mut s.ws {
            for h in &hits {
                ws.continue_stroke(h.as_ref());
            }
            if released || !down {
                // Remaining queued dabs finish over the next frames, then the stroke commits.
                ws.release_stroke();
                s.lazy = None;
            }
        }
    }
}

/// Where the brush goes on screen as the pointer makes `moves`: trailing it on a string when
/// lazy mouse is on, and rounded into a curve when smoothing is. `ends` when the pointer has
/// let go.
pub(crate) fn brush_way(s: &mut Session, moves: &[Vec2], ends: bool) -> Vec<Vec2> {
    let lazy_distance = s.settings.paint.lazy_mouse;
    let smooth = s.settings.paint.smooth;
    let mut way = Vec::with_capacity(moves.len());
    for &p in moves {
        let mut at = p;
        if lazy_distance > 0.0 {
            // The brush follows the pointer on a string of `lazy_distance` points.
            let lazy = s.lazy.get_or_insert(p);
            let d = p - *lazy;
            let len = d.length();
            if len <= lazy_distance {
                continue;
            }
            *lazy += d * ((len - lazy_distance) / len);
            at = *lazy;
        }
        if smooth {
            s.smoother.push(at, SMOOTH_STEP, &mut way);
        } else {
            way.push(at);
        }
    }
    // The curve waits for the next report: not for ever.
    if smooth && (ends || moves.is_empty()) {
        s.smoother.catch_up(SMOOTH_STEP, &mut way);
    }
    way
}

/// Points along a rounded stroke are no further apart than this (points of the screen).
const SMOOTH_STEP: f32 = 4.0;

/// Polygon fill: click fills the item under the pointer, dragging a rectangle fills every
/// visible item inside it. Ctrl inverts fill and erase.
fn fill(s: &mut Session, f: &PointerFrame, pressed: bool, up: bool, ctrl: bool, alt: bool) {
    let painting = s.ws.as_ref().is_some_and(Workspace::is_painting);
    if pressed && !alt && f.hovered() && !painting {
        s.fill_drag = s.hover_pos;
    }
    update_fill_hover(s);
    if !up {
        return;
    }
    let Some(start) = s.fill_drag.take() else {
        return;
    };
    let Some(end) = f.hover.or(s.hover_pos) else {
        return;
    };
    let mode = s.settings.paint.tools.fill_mode;
    let (triangles, hit) = if (end - start).length() < 5.0 {
        let Some(hit) = s.pick_at(start) else {
            return;
        };
        let tris =
            s.ws.as_ref()
                .map(|ws| ws.fill_selection(hit.triangle, mode))
                .unwrap_or_default();
        (tris, Some(hit))
    } else {
        let Some(frame) = s.stroke_view().map(|v| v.frame()) else {
            return;
        };
        let (a, b) = (s.screen_to_view(start), s.screen_to_view(end));
        let tris =
            s.ws.as_ref()
                .map(|ws| ws.fill_selection_in_rect(&frame, a.min(b), a.max(b), mode))
                .unwrap_or_default();
        let center = start + (end - start) * 0.5;
        let dir = -s.camera.backward();
        let hit = s.pick_at(center).or_else(|| {
            let ws = s.ws.as_ref()?;
            tris.iter().find_map(|&t| ws.hit_on_triangle(t, dir))
        });
        (tris, hit)
    };
    let Some(hit) = hit else {
        return;
    };
    if triangles.is_empty() {
        s.notify(Level::Warn, "Nothing visible to fill there.");
        return;
    }
    let view = s.stroke_view();
    let units = s.viewport_units_per_point();
    let mut spec = match s.stroke_spec(ToolKind::PolygonFill, view, None, units) {
        Ok(spec) => spec,
        Err(e) => {
            s.notify(Level::Warn, e);
            return;
        }
    };
    if ctrl {
        spec.tool = match spec.tool {
            cadmium_painting::Tool::Erase => cadmium_painting::Tool::Paint,
            _ => cadmium_painting::Tool::Erase,
        };
    }
    spec.options.fill = Some(triangles);
    let result = s.ws.as_mut().map(|ws| {
        let r = ws.begin_stroke_with(&hit, spec);
        ws.release_stroke();
        r
    });
    if let Some(Err(e)) = result {
        s.notify(Level::Warn, e);
    }
    s.fill_hover = None;
}

/// Recomputes the outline of what a polygon-fill click would select under the pointer.
fn update_fill_hover(s: &mut Session) {
    let mode = s.settings.paint.tools.fill_mode;
    let Some(hit) = s.hover.filter(|_| s.fill_drag.is_none()) else {
        s.fill_hover = None;
        return;
    };
    if s.fill_hover
        .as_ref()
        .is_some_and(|(t, m, _)| *t == hit.triangle && *m == mode)
    {
        return;
    }
    let Some(ws) = &s.ws else { return };
    let tris = ws.fill_selection(hit.triangle, mode);
    s.fill_hover = Some((hit.triangle, mode, ws.outline(&tris, 60_000)));
}

/// Paints a straight line from the end of the previous stroke to `to` (Shift-click): the
/// screen-space segment is sampled every two points and projected onto the surface.
fn straight_line(s: &mut Session, to: Vec2, start: impl FnOnce(&mut Session, &Hit) -> bool) {
    let Some(from_world) = s.last_stroke_end else {
        return;
    };
    let Some(from) = s.world_to_screen(from_world) else {
        return;
    };
    let steps = ((to - from).length() / 2.0).ceil().max(1.0) as usize;
    let hits: Vec<_> = (0..=steps)
        .map(|k| s.pick_at(from + (to - from) * (k as f32 / steps as f32)))
        .collect();
    let Some(first) = hits.iter().flatten().next().copied() else {
        return;
    };
    if !start(s, &first) {
        return;
    }
    if let Some(h) = hits.iter().rev().flatten().next() {
        s.last_stroke_end = Some(h.position);
    }
    if let Some(ws) = &mut s.ws {
        for h in hits.iter().skip_while(|h| h.is_none()).skip(1) {
            ws.continue_stroke(h.as_ref());
        }
        ws.release_stroke();
    }
}

/// The context line the viewport shows: Texture Set, layer, tool and a hint for the tool.
pub fn info_line(s: &Session) -> Option<String> {
    use crate::keymap::Action;
    let ws = s.ws.as_ref()?;
    let set = &ws.project.texture_sets[ws.active_set];
    let layer = ws
        .active_layer
        .and_then(|l| set.layer(l))
        .map_or("no layer", |l| l.props.name.as_str());
    if let Some((_, tool)) = s.plugins.tool() {
        return Some(format!(
            "{} \u{b7} {layer} \u{b7} {}",
            set.material, tool.name
        ));
    }
    let tool = s.settings.paint.tool;
    let key = |a: Action| s.settings.keymap.text(a).unwrap_or_else(|| "?".into());
    let hint = match tool {
        ToolKind::Clone if s.clone_source.is_none() => "Ctrl+click to set the source".to_owned(),
        ToolKind::Clone => "Ctrl+click to move the source".to_owned(),
        ToolKind::Projection => format!(
            "hold {}: drag to move, right-drag to rotate, scroll to scale",
            key(Action::TransformImage)
        ),
        ToolKind::PolygonFill => format!(
            "click: fill {} \u{b7} drag: rectangle \u{b7} Ctrl: {}",
            s.settings.paint.tools.fill_mode.label().to_lowercase(),
            if s.settings.paint.tools.fill_erase {
                "fill"
            } else {
                "erase"
            }
        ),
        ToolKind::Path if s.active_path().is_some() => format!(
            "click: add a point \u{b7} drag a point to move it \u{b7} {}: delete it \u{b7} {}: finish",
            key(Action::PathDeletePoint),
            key(Action::PathFinish)
        ),
        ToolKind::Path => "click: start a path \u{b7} click a path's point to edit it".to_owned(),
        ToolKind::Particles => format!(
            "hold and move ({})",
            s.settings
                .paint
                .particles
                .preset_name()
                .unwrap_or("custom")
                .to_lowercase()
        ),
        _ if s.stencil().is_some() => {
            format!("stencil: hold {} to place it", key(Action::TransformImage))
        }
        _ => String::new(),
    };
    let mut text = format!(
        "{}  \u{b7}  {}  \u{b7}  {}",
        set.material,
        layer,
        tool.label()
    );
    if !hint.is_empty() {
        text = format!("{text}  \u{b7}  {hint}");
    }
    // The quick mask: being painted, or limiting what is painted.
    if ws.quick_mask_editing() {
        text = format!(
            "{text}  \u{b7}  painting quick mask ({}: done, {}: swap white/black)",
            key(Action::QuickMask),
            key(Action::SwapMaskColor)
        );
    } else if ws.skew_editing() {
        text = format!(
            "{text}  \u{b7}  painting skew map ({}: swap white/black)",
            key(Action::SwapMaskColor)
        );
    } else if ws.quick_mask_active(ws.active_set) {
        text = format!(
            "{text}  \u{b7}  quick mask on ({}: edit, {}: clear)",
            key(Action::QuickMask),
            key(Action::QuickMaskClear)
        );
    }
    // What is hidden is easily forgotten.
    if !ws.solo_in(ws.active_set).is_empty() {
        text = format!(
            "{text}  \u{b7}  solo ({}: show all)",
            key(Action::SoloLayers)
        );
    }
    if ws.hides_left_out() {
        text = format!("{text}  \u{b7}  only its parts are shown");
    }
    if ws.hidden_count() > 0 {
        let n = ws.hidden_count();
        text = format!(
            "{text}  \u{b7}  {n} part{} hidden ({}: show all)",
            if n == 1 { "" } else { "s" },
            key(Action::ShowAllParts)
        );
    }
    Some(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::ToolKind;

    fn session() -> Session {
        Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        )
    }

    fn wheel(scroll: f32, ctrl: bool) -> PointerFrame {
        PointerFrame {
            hover: Some(Vec2::new(10.0, 10.0)),
            scroll,
            modifiers: Modifiers {
                command: ctrl,
                ..Modifiers::NONE
            },
            ..Default::default()
        }
    }

    #[test]
    fn ctrl_wheel_resizes_the_brush() {
        let mut s = session();
        let size = s.settings.paint.size;
        // A plain wheel zooms instead.
        assert!(!resize_brush_with_wheel(&mut s, &wheel(120.0, false)));
        assert_eq!(s.settings.paint.size, size);
        // Up grows the brush, down shrinks it back.
        assert!(resize_brush_with_wheel(&mut s, &wheel(120.0, true)));
        assert!(s.settings.paint.size > size);
        assert!(resize_brush_with_wheel(&mut s, &wheel(-120.0, true)));
        assert!((s.settings.paint.size - size).abs() < 1e-6);
        // Clamped to the slider's range.
        for _ in 0..100 {
            resize_brush_with_wheel(&mut s, &wheel(120.0, true));
        }
        assert_eq!(s.settings.paint.size, 0.5);
        // A screen-sized brush changes its screen size.
        s.settings.paint.screen_sized = true;
        let screen = s.settings.paint.screen_size;
        resize_brush_with_wheel(&mut s, &wheel(-120.0, true));
        assert!(s.settings.paint.screen_size < screen);
        assert_eq!(s.settings.paint.size, 0.5);
        // Tools without a brush keep Ctrl+wheel for zooming.
        s.set_tool(ToolKind::PolygonFill);
        assert!(!resize_brush_with_wheel(&mut s, &wheel(120.0, true)));
    }

    #[test]
    fn tools_cycle_in_toolbar_order() {
        let mut s = session();
        s.set_tool(ToolKind::ALL[0]);
        s.cycle_tool(-1);
        assert_eq!(s.settings.paint.tool, *ToolKind::ALL.last().expect("tools"));
        s.cycle_tool(1);
        s.cycle_tool(1);
        assert_eq!(s.settings.paint.tool, ToolKind::ALL[1]);
    }
}
