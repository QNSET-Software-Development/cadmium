//! The 2D UV view, independent of the UI toolkit: what it shows, zoom and pan, and painting on
//! the layout. Every tool works here: strokes carry texture coordinates and a UV-space view,
//! while their dabs stay 3D spheres on the surface, so they are seamless like strokes from the
//! 3D view. The shell draws the texture at [`UvView::image`] and reports input as a
//! [`PointerFrame`] to [`handle`].

use crate::geometry::Rect;
use crate::session::{Level, Session};
use crate::settings::ToolKind;
use crate::tools::FillMode;
use crate::viewport::{Button, PointerFrame};
use cadmium_document::MeshMapKind;
use cadmium_material::Channel;
use cadmium_painting::{StrokeView, ViewSpace, uv_to_view, view_to_uv};
use cadmium_renderer::FlatMap;
use glam::Vec2;

/// More UV edges than this are not drawn (the overlay would cost more than it shows).
pub const MAX_EDGES: usize = 400_000;

/// What the 2D view displays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UvSource {
    /// One channel of the material.
    Channel(Channel),
    /// Occlusion, roughness and metalness together, as games are given them.
    Packed,
    /// A baked mesh map.
    MeshMap(MeshMapKind),
    /// The selected layer's mask.
    Mask,
    /// The selected mask effect's own output.
    Effect,
    /// The layout itself, in the colours the UV layout panel is set to.
    Layout,
}

impl UvSource {
    /// What there is to show of the active Texture Set, in groups: its channels, its baked maps,
    /// and what is selected.
    pub fn groups(s: &Session) -> Vec<(&'static str, Vec<UvSource>)> {
        let usual = [
            Channel::BaseColor,
            Channel::Roughness,
            Channel::Metallic,
            Channel::Normal,
            Channel::Height,
        ];
        let mut channels: Vec<UvSource> = usual.map(UvSource::Channel).to_vec();
        if let Some(ws) = &s.ws {
            let others = Channel::ALL.into_iter().filter(|c| !usual.contains(c));
            let set = &ws.project.texture_sets[ws.active_set];
            let has = others.filter(|c| set.channels.contains(c));
            channels.extend(has.map(UvSource::Channel));
        }
        channels.push(UvSource::Packed);
        let baked = MeshMapKind::ALL.map(UvSource::MeshMap).to_vec();
        let selected = vec![UvSource::Mask, UvSource::Effect];
        vec![
            ("Channels", channels),
            ("Baked", baked),
            ("Selected", selected),
            ("Layout", vec![UvSource::Layout]),
        ]
    }

    pub fn label(self, s: &Session) -> String {
        match self {
            UvSource::Channel(c) => s.channel_name(c).to_owned(),
            UvSource::Packed => "AO / Rough / Metal".into(),
            // (They share names with channels: "Normal".)
            UvSource::MeshMap(kind) => format!("{} (baked)", kind.label()),
            UvSource::Mask => "Selected mask".into(),
            UvSource::Effect => "Selected mask effect".into(),
            UvSource::Layout => "UV layout".into(),
        }
    }

    /// What of the material's maps it is.
    pub fn flat(self) -> Option<FlatMap> {
        match self {
            UvSource::Channel(c) => Some(FlatMap::Channel(c)),
            UvSource::Packed => Some(FlatMap::Packed),
            _ => None,
        }
    }

    /// Why nothing is shown for this source, when it has nothing to show.
    pub fn missing_hint(self) -> &'static str {
        match self {
            UvSource::MeshMap(_) => "Not baked yet (Baking panel).",
            UvSource::Mask => "The selected layer has no mask.",
            UvSource::Effect => "Select a mask effect in the Layers panel.",
            UvSource::Layout => "Measuring the layout\u{2026}",
            UvSource::Channel(Channel::Height) => "Nothing in this Texture Set has a height.",
            UvSource::Channel(_) | UvSource::Packed => "This Texture Set has no such channel.",
        }
    }
}

/// What a GPU preview in the 2D view was rendered from; it is rendered again when any part
/// changes (and continuously while a stroke is painted).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreviewKey {
    pub set: usize,
    pub preview: cadmium_gpu_compositor::Preview,
    pub revision: u64,
    pub bake: u64,
}

/// The GPU preview `source` needs (mesh maps the GPU computes, masks, mask effects), or `None`
/// for material maps and the colour mesh maps drawn on the CPU.
pub fn gpu_preview(s: &Session, source: UvSource) -> Option<cadmium_gpu_compositor::Preview> {
    use cadmium_gpu_compositor::{MeshMap, Preview};
    match source {
        UvSource::Channel(_) | UvSource::Packed | UvSource::Layout => None,
        UvSource::MeshMap(MeshMapKind::AmbientOcclusion) => {
            Some(Preview::MeshMap(MeshMap::AmbientOcclusion))
        }
        UvSource::MeshMap(MeshMapKind::Curvature) => Some(Preview::MeshMap(MeshMap::Curvature)),
        UvSource::MeshMap(MeshMapKind::Thickness) => Some(Preview::MeshMap(MeshMap::Thickness)),
        UvSource::MeshMap(_) => None,
        UvSource::Mask => Some(Preview::LayerMask(s.ws.as_ref()?.active_layer?)),
        UvSource::Effect => Some(Preview::Effect(s.ws.as_ref()?.active_effect?)),
    }
}

/// Largest side of a colour mesh-map preview (larger maps are shown subsampled).
pub const MESH_MAP_PREVIEW: u32 = 2048;

/// A colour mesh map (normals, position, height, ID) of `set` as RGBA8 pixels drawn from the
/// baked maps on the CPU: (width, height, pixels). Dark where the UVs leave the texture empty.
pub fn mesh_map_pixels(s: &Session, set: usize, kind: MeshMapKind) -> Option<(u32, u32, Vec<u8>)> {
    mesh_map(s, set, kind, false)
}

/// Any mesh map of `set`, to be laid over the model: what is beside the islands goes on as their
/// edges are, so that no line shows along the seams.
pub fn mesh_map_picture(s: &Session, set: usize, kind: MeshMapKind) -> Option<(u32, u32, Vec<u8>)> {
    let (w, h, mut rgba) = mesh_map(s, set, kind, true)?;
    let (w, h) = (w as usize, h as usize);
    for _ in 0..4 {
        let was = rgba.clone();
        for y in 0..h {
            for x in 0..w {
                let i = 4 * (y * w + x);
                if was[i + 3] != 0 {
                    continue;
                }
                let beside = [
                    (x > 0).then(|| i - 4),
                    (x + 1 < w).then(|| i + 4),
                    (y > 0).then(|| i - 4 * w),
                    (y + 1 < h).then(|| i + 4 * w),
                ];
                if let Some(j) = beside.into_iter().flatten().find(|&j| was[j + 3] != 0) {
                    rgba.copy_within(j..j + 4, i);
                }
            }
        }
    }
    Some((w as u32, h as u32, rgba))
}

/// `clear`: what is not of the model is transparent, else it is dark.
fn mesh_map(
    s: &Session,
    set: usize,
    kind: MeshMapKind,
    clear: bool,
) -> Option<(u32, u32, Vec<u8>)> {
    let ws = s.ws.as_ref()?;
    ws.bake_state(set)?;
    let ev = &ws.evaluators[set];
    let maps = ev.baked()?;
    let step = (maps.width.max(maps.height))
        .div_ceil(MESH_MAP_PREVIEW)
        .max(1);
    let (w, h) = (maps.width.div_ceil(step), maps.height.div_ceil(step));
    let attrs = ev.attributes();
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let i = ((y * step) * maps.width + x * step) as usize;
            if attrs.valid[i] {
                let c = maps.display(kind, i);
                let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba.extend([q(c.x), q(c.y), q(c.z), 255]);
            } else {
                rgba.extend(if clear { [0; 4] } else { [16, 16, 18, 255] });
            }
        }
    }
    Some((w, h, rgba))
}

/// State of the 2D view.
#[derive(Debug, Clone)]
pub struct UvView {
    pub source: UvSource,
    pub wireframe: bool,
    /// The texture's longer side on screen, in points; `None` fits it to the view.
    pub zoom: Option<f32>,
    /// Offset of the texture centre from the view centre, in points.
    pub pan: Vec2,
    /// The view's rectangle and the texture's rectangle inside it, as of the last frame.
    pub rect: Rect,
    pub image: Rect,
    /// UV edges of the layout, and the (mesh generation, set) they were built for.
    edges: Vec<[Vec2; 2]>,
    edges_key: (u64, usize, Option<cadmium_painting::HiddenParts>),
    /// Texture coordinates under the pointer.
    pub hover_uv: Option<Vec2>,
    /// Polygon fill: where a rectangle drag started (screen), and the hover outline (texture
    /// coordinates).
    pub fill_drag: Option<Vec2>,
    pub fill_hover: Option<(u32, FillMode, Vec<[Vec2; 2]>)>,
}

impl Default for UvView {
    fn default() -> Self {
        UvView {
            source: UvSource::Channel(Channel::BaseColor),
            wireframe: true,
            zoom: None,
            pan: Vec2::ZERO,
            rect: Rect::NOTHING,
            image: Rect::NOTHING,
            edges: Vec::new(),
            edges_key: (u64::MAX, 0, None),
            hover_uv: None,
            fill_drag: None,
            fill_hover: None,
        }
    }
}

impl UvView {
    /// Fits the texture to the view again.
    pub fn fit(&mut self) {
        self.zoom = None;
        self.pan = Vec2::ZERO;
    }

    /// The texture's rectangle in `rect` for a `texture`-sized image at the current zoom and pan.
    pub fn layout(&mut self, rect: Rect, texture: (u32, u32)) -> Rect {
        let side = self.zoom.unwrap_or_else(|| fit_side(rect));
        let aspect = texture.0.max(1) as f32 / texture.1.max(1) as f32;
        let size = if aspect >= 1.0 {
            Vec2::new(side, side / aspect)
        } else {
            Vec2::new(side * aspect, side)
        };
        self.rect = rect;
        self.image = Rect::from_min_size(rect.center() + self.pan - size * 0.5, size);
        self.image
    }

    pub fn screen_to_uv(&self, p: Vec2) -> Vec2 {
        (p - self.image.min) / self.image.size().max(Vec2::splat(1e-6))
    }

    pub fn uv_to_screen(&self, uv: Vec2) -> Vec2 {
        self.image.min + uv * self.image.size()
    }

    /// The texture's width by its height, as it is shown.
    pub fn aspect(&self) -> f32 {
        (self.image.width() / self.image.height().max(1e-6)).max(1e-6)
    }

    /// A place in a stroke's view units ([`uv_to_view`]).
    pub fn uv_to_view(&self, uv: Vec2) -> Vec2 {
        uv_to_view(uv, self.aspect())
    }

    pub fn view_to_screen(&self, view: Vec2) -> Vec2 {
        self.uv_to_screen(view_to_uv(view, self.aspect()))
    }

    /// The layout's UV edges for `set` (cached per mesh), or nothing when there are too many to
    /// draw.
    pub fn edges(&mut self, s: &Session, set: usize) -> &[[Vec2; 2]] {
        let Some(ws) = &s.ws else { return &[] };
        let key = (s.mesh_generation, set, ws.hidden().cloned());
        if self.edges_key != key {
            self.edges = ws.uv_edges(set);
            self.edges_key = key;
        }
        if self.edges.len() <= MAX_EDGES {
            &self.edges
        } else {
            &[]
        }
    }
}

fn fit_side(rect: Rect) -> f32 {
    (rect.width().min(rect.height()) - 24.0).max(32.0)
}

/// The brush outline: its centre and radius on screen, where the pointer is over the layout, or
/// over the model in the 3D view beside it.
pub fn brush_cursor(s: &Session, set: usize) -> Option<(Vec2, f32)> {
    if !s.settings.paint.tool.uses_brush() || s.by_hand.is_some() {
        return None;
    }
    let ws = s.ws.as_ref()?;
    let on_model = || {
        let hit = s.hover.filter(|h| h.set == Some(set))?;
        Some(ws.surface.interpolate_uv(hit.triangle, hit.barycentric))
    };
    let uv = s.uv.hover_uv.or_else(on_model)?;
    let hit = ws.pick_uv(set, uv)?;
    let radius = if s.settings.paint.screen_sized {
        s.settings.paint.screen_size
    } else {
        s.brush_radius() * ws.uv_scale(&hit) * 0.5 * s.uv.image.height()
    };
    Some((s.uv.uv_to_screen(uv), radius.max(2.0)))
}

/// The place on the model under the pointer in the 2D view.
pub fn hover_on_model(s: &Session) -> Option<glam::Vec3> {
    let ws = s.ws.as_ref()?;
    Some(ws.pick_uv(ws.active_set, s.uv.hover_uv?)?.position)
}

/// Handles one frame of input over the 2D view, which spans `rect` and shows a `texture`-sized
/// image of Texture Set `set`.
pub fn handle(s: &mut Session, f: &PointerFrame, rect: Rect, texture: (u32, u32), set: usize) {
    // Zoom around the pointer, unless the wheel scales a held image or (Ctrl) the brush.
    let wheel_used = f.scroll != 0.0
        && ((f.transform_key && placement_target(s).is_some())
            || crate::viewport::resize_brush_with_wheel(s, f));
    if let Some(p) = f.hover.filter(|_| f.scroll != 0.0 && !wheel_used) {
        let side = s.uv.zoom.unwrap_or_else(|| fit_side(rect));
        let factor = (f.scroll * 0.0015).exp();
        let center = rect.center() + s.uv.pan;
        s.uv.pan += (p - center) * (1.0 - factor);
        s.uv.zoom = Some((side * factor).clamp(32.0, 40_000.0));
    }
    // Pan with the middle or right button, or Alt+left; the left button is the tool's.
    if !f.transform_key
        && (f.dragging(Button::Middle)
            || f.dragging(Button::Secondary)
            || (f.dragging(Button::Primary) && f.modifiers.alt))
    {
        s.uv.pan += f.drag_delta;
    }
    s.uv.layout(rect, texture);
    s.uv.hover_uv = f
        .hover
        .filter(|p| s.uv.image.contains(*p))
        .map(|p| s.uv.screen_to_uv(p));
    interact(s, f, set);
}

/// The placement a held transform key edits in the 2D view (as in the 3D view).
fn placement_target(s: &mut Session) -> Option<&mut cadmium_painting::Placement> {
    match crate::viewport::image_target(s)? {
        crate::viewport::ImageTarget::Projection => Some(&mut s.projection.placement),
        crate::viewport::ImageTarget::Stencil => Some(&mut s.stencil_placement),
    }
}

/// Brush tools, eyedropper, polygon fill, clone source and image placement.
fn interact(s: &mut Session, f: &PointerFrame, set: usize) {
    let (alt, ctrl) = (f.modifiers.alt, f.modifiers.command);
    let pressed = f.pressed(Button::Primary);
    let up = f.released(Button::Primary) || !f.down(Button::Primary);
    let painting = s.ws.as_ref().is_some_and(|w| w.is_painting());
    if !painting {
        s.stroke_in_uv = false;
    }
    let tool = s.settings.paint.tool;

    // A live stroke started here continues here.
    if painting && s.stroke_in_uv {
        let hits: Vec<_> = crate::viewport::brush_way(s, &f.moves, up)
            .into_iter()
            .map(|at| {
                let uv = s.uv.screen_to_uv(at);
                s.ws.as_ref().and_then(|ws| ws.pick_uv(set, uv))
            })
            .collect();
        if let Some(ws) = &mut s.ws {
            for h in &hits {
                ws.continue_stroke(h.as_ref());
            }
            if up {
                ws.release_stroke();
                s.lazy = None;
            }
        }
        return;
    }
    if painting {
        return;
    }

    if s.arranging().is_some() {
        s.arrange_input(f);
        return;
    }
    if s.marks_seams() {
        if pressed
            && !alt
            && let Some(uv) = s.uv.hover_uv
            && let Some(hit) = s.ws.as_ref().and_then(|ws| ws.pick_uv(set, uv))
        {
            s.mark_seam_at(hit, f.modifiers.shift, ctrl, None);
        }
        return;
    }

    // Holding the transform key places the projection or stencil image.
    if f.transform_key && placement_target(s).is_some() {
        let delta = f.drag_delta;
        // (The texture is 2 view units high.)
        let unit = 2.0 / s.uv.image.height().max(1.0);
        let (dx, dy) = (delta.x * unit, -delta.y * unit);
        let scroll = if f.hovered() { f.scroll } else { 0.0 };
        let drag = f.press_origin.zip(f.moves.last().copied().or(f.hover));
        if let Some(p) = placement_target(s) {
            if f.dragging(Button::Primary) {
                crate::viewport::constrained_move(p, dx, dy, f.modifiers.shift, drag);
            }
            if f.dragging(Button::Secondary) {
                crate::viewport::rotate(p, -delta.x * 0.4, ctrl);
            }
            if scroll != 0.0 {
                p.scale = (p.scale * (scroll * 0.0015).exp()).clamp(0.02, 8.0);
            }
        }
        return;
    }

    // A plugin's tool: a place in the texture is where that is on the model, seen from outside.
    if s.plugins.tool().is_some() {
        let at = f.hover.or(f.moves.last().copied()).and_then(|p| {
            let uv = s.uv.screen_to_uv(p);
            let ws = s.ws.as_ref()?;
            let hit = ws.pick_uv(set, uv);
            let off = ws.model_size() * 1e-3;
            let ray = hit
                .as_ref()
                .map(|h| (h.position + h.normal * off, -h.normal));
            s.at_pointer(ray, hit.as_ref(), p, f.modifiers)
        });
        s.plugin_tool_input(f, at);
        return;
    }
    if tool == ToolKind::PolygonFill {
        fill(s, f, set, pressed, up, ctrl, alt);
        return;
    }
    if matches!(tool, ToolKind::Path | ToolKind::Particles) {
        // Paths and particles are laid on the model: between two points of a UV layout lies
        // whatever is between their islands.
        if pressed && !alt {
            s.notify(
                crate::session::Level::Info,
                format!(
                    "The {} tool works in the 3D view.",
                    tool.label().to_lowercase()
                ),
            );
        }
        return;
    }
    if !pressed || alt {
        return;
    }
    let Some(at) = f.hover else { return };
    let uv = s.uv.screen_to_uv(at);
    if tool == ToolKind::Clone && ctrl {
        s.set_clone_source(ViewSpace::Uv, s.uv.uv_to_view(uv));
        return;
    }
    let Some(hit) = s.ws.as_ref().and_then(|ws| ws.pick_uv(set, uv)) else {
        return;
    };
    if tool == ToolKind::Eyedropper {
        if let Some(m) = s.sample_material(&hit) {
            s.settings.paint.take(&m);
            s.settings.push_recent_color(m.base_color);
        }
        return;
    }
    let mask_target = s.ws.as_ref().is_some_and(|w| w.active_effect.is_some());
    if s.paint_values().is_empty() && !mask_target {
        s.notify(Level::Warn, "Tick a channel in Properties to paint.");
        return;
    }
    let scale = s.ws.as_ref().map_or(0.0, |ws| ws.uv_scale(&hit));
    let units = 2.0 / s.uv.image.height().max(1.0);
    let spec = match s.stroke_spec(
        tool,
        Some(StrokeView::uv(scale, s.uv.aspect())),
        Some(s.uv.uv_to_view(uv)),
        units,
    ) {
        Ok(spec) => spec,
        Err(e) => {
            s.notify(Level::Warn, e);
            return;
        }
    };
    let result = s.ws.as_mut().map(|ws| ws.begin_stroke_with(&hit, spec));
    match result {
        Some(Err(e)) => s.notify(Level::Warn, e),
        Some(Ok(())) => {
            s.stroke_in_uv = true;
            s.lazy = Some(at);
            s.smoother = crate::smoothing::Smoother::start(at);
        }
        None => {}
    }
}

/// Polygon fill: click fills the item under the pointer, a rectangle fills every item whose UV
/// centre lies inside it; Ctrl does the opposite of the mode.
fn fill(
    s: &mut Session,
    f: &PointerFrame,
    set: usize,
    pressed: bool,
    up: bool,
    ctrl: bool,
    alt: bool,
) {
    let mode = s.settings.paint.tools.fill_mode;
    if pressed && !alt && f.hovered() {
        s.uv.fill_drag = f.hover;
    }
    // Hover outline.
    let hover = f.hover.filter(|_| s.uv.fill_drag.is_none()).and_then(|p| {
        let uv = s.uv.screen_to_uv(p);
        s.ws.as_ref()?.pick_uv(set, uv)
    });
    match hover {
        Some(hit)
            if !s
                .uv
                .fill_hover
                .as_ref()
                .is_some_and(|(t, m, _)| *t == hit.triangle && *m == mode) =>
        {
            if let Some(ws) = &s.ws {
                let tris = ws.fill_selection(hit.triangle, mode);
                s.uv.fill_hover = Some((hit.triangle, mode, ws.uv_outline(&tris, 60_000)));
            }
        }
        None => s.uv.fill_hover = None,
        _ => {}
    }
    if !up {
        return;
    }
    let Some(start) = s.uv.fill_drag.take() else {
        return;
    };
    let Some(end) = f.hover else { return };
    let (a, b) = (s.uv.screen_to_uv(start), s.uv.screen_to_uv(end));
    let Some(ws) = &s.ws else { return };
    let (triangles, hit) = if (end - start).length() < 5.0 {
        let Some(hit) = ws.pick_uv(set, a) else {
            return;
        };
        (ws.fill_selection(hit.triangle, mode), hit)
    } else {
        let tris = ws.fill_selection_in_uv_rect(set, a.min(b), a.max(b), mode);
        let Some(hit) = tris.first().and_then(|&t| {
            let [p, q, r] = ws.surface.triangle_uvs(t);
            ws.pick_uv(set, (p + q + r) / 3.0)
        }) else {
            s.notify(Level::Warn, "Nothing to fill inside the rectangle.");
            return;
        };
        (tris, hit)
    };
    let scale = ws.uv_scale(&hit);
    let units = 2.0 / s.uv.image.height().max(1.0);
    let mut spec = match s.stroke_spec(
        ToolKind::PolygonFill,
        Some(StrokeView::uv(scale, s.uv.aspect())),
        hit.uv.map(|uv| s.uv.uv_to_view(uv)),
        units,
    ) {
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
    s.uv.fill_hover = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_fits_and_maps_both_ways() {
        let mut v = UvView::default();
        let rect = Rect::from_min_size(Vec2::new(100.0, 50.0), Vec2::new(424.0, 324.0));
        let image = v.layout(rect, (2048, 1024));
        assert_eq!(image.width(), 300.0);
        assert_eq!(image.height(), 150.0);
        assert_eq!(image.center(), rect.center());
        let uv = Vec2::new(0.25, 0.75);
        assert!((v.screen_to_uv(v.uv_to_screen(uv)) - uv).length() < 1e-5);
        v.pan = Vec2::new(10.0, -5.0);
        v.zoom = Some(600.0);
        let image = v.layout(rect, (1024, 1024));
        assert_eq!(image.center(), rect.center() + Vec2::new(10.0, -5.0));
        assert_eq!(image.width(), 600.0);
        v.fit();
        assert_eq!(v.layout(rect, (1024, 1024)).width(), 300.0);
    }

    #[test]
    fn the_brush_is_seen_at_the_same_place_in_both_views() {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws = crate::workspace::Workspace::new_project("fixture:cube", 64).ok();
        s.uv.layout(
            Rect::from_min_size(Vec2::ZERO, Vec2::splat(400.0)),
            (64, 64),
        );
        assert!(brush_cursor(&s, 0).is_none() && hover_on_model(&s).is_none());
        // The pointer in the 2D view: on the model it is where that texel is.
        let uv = Vec2::new(0.3, 0.4);
        s.uv.hover_uv = Some(uv);
        let (at, radius) = brush_cursor(&s, 0).expect("over the layout");
        let place = hover_on_model(&s).expect("on the model");
        // The pointer at that place in the 3D view: the same circle in the 2D view.
        let hit = s.ws.as_ref().and_then(|ws| ws.pick_uv(0, uv));
        s.uv.hover_uv = None;
        s.hover = hit;
        assert!(hit.is_some_and(|h| (h.position - place).length() < 1e-5));
        let (beside, other) = brush_cursor(&s, 0).expect("over the model");
        assert!((beside - at).length() < 0.05 && (radius - other).abs() < 0.05);
        // On another Texture Set's part it is not in this one's layout.
        assert!(brush_cursor(&s, 1).is_none());
    }

    #[test]
    fn the_channels_a_texture_set_has_can_be_looked_at_one_by_one() {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws = crate::workspace::Workspace::new_project("fixture:cube", 16).ok();
        let all = |s: &Session| -> Vec<UvSource> {
            let groups = UvSource::groups(s).into_iter();
            groups.flat_map(|(_, sources)| sources).collect()
        };
        let coat = UvSource::Channel(Channel::Coat);
        let before = all(&s);
        assert!(!before.contains(&coat));
        assert!(before.contains(&UvSource::Channel(Channel::Height)));
        let set = &mut s.ws.as_mut().expect("open").project.texture_sets[0];
        set.channels.push(Channel::Coat);
        let after = all(&s);
        assert!(after.contains(&coat) && after.len() == before.len() + 1);
        // Each once, with a name; what is of the material is drawn from its maps.
        for (k, source) in after.iter().enumerate() {
            assert!(!after[..k].contains(source) && !source.label(&s).is_empty());
            let of_material = matches!(source, UvSource::Channel(_) | UvSource::Packed);
            assert_eq!(source.flat().is_some(), of_material);
        }
    }
}
