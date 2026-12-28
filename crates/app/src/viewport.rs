//! The 3D view: feeds the pointer to `cadmium_core::viewport`, renders the scene with the
//! renderer when anything it shows changed (straight into a wgpu texture egui draws), and lays
//! the projection and stencil images, the vector overlays, the brush outline, the tool shelf,
//! the display toolbar and the info line over it.

use crate::app::Shell;
use crate::input::PointerInput;
use crate::theme::{self, icons};
use crate::view_windows::ViewWindow;
use cadmium_core::geometry::Rect as FfRect;
use cadmium_core::keymap::Action;
use cadmium_core::session::Session;
use cadmium_core::settings::ToolKind;
use cadmium_document::MeshMapKind;
use cadmium_renderer::{FrameParams, ViewMode};
use glam::Vec2;

/// State of the 3D view between frames.
#[derive(Debug, Default)]
pub struct View3d {
    pub pointer: PointerInput,
    /// What the last frame was rendered from; unchanged frames are not rendered again.
    last_frame: String,
    /// The texture last rendered into.
    shown: Option<wgpu::Texture>,
    /// Where the tool shelf and the display toolbar were drawn over the view last frame. The
    /// pointer there is over them, not over the view (egui still reports the view as hovered
    /// under a button, because the view also senses drags).
    covered: Vec<egui::Rect>,
    /// How wide the display toolbar was last frame with every view mode as a button, and as
    /// it was drawn (to centre it, and to know when the view is too narrow for the buttons).
    toolbar_full: f32,
    toolbar_width: f32,
}

/// Room the display toolbar leaves at the sides of the view: the tool shelf on the left, and
/// as much on the right.
const TOOLBAR_SIDE: f32 = 60.0;

/// The least room the toolbar takes; with less than twice as much it is only the list of views.
const TIGHT: f32 = 64.0;

/// Whether a view `view` wide shows the view modes as a list rather than as buttons: the
/// buttons (`full` wide, 0 before they were ever drawn) do not fit beside the tool shelf.
pub fn compact_toolbar(view: f32, full: f32) -> bool {
    let full = if full > 0.0 { full } else { 560.0 };
    view < full + 2.0 * TOOLBAR_SIDE
}

/// What the mouse does with `tool` over the 3D view, or over the 2D view (`flat`), for the status
/// bar. (What is said at the foot of the 3D view about some of the tools is not said again.)
pub fn mouse_hint(tool: ToolKind, flat: bool) -> String {
    let own = match (tool, flat) {
        (ToolKind::Path | ToolKind::Particles, true) => "This tool works in the 3D view",
        (ToolKind::Paint, true) => "Drag: paint",
        (ToolKind::Erase, true) => "Drag: erase",
        (ToolKind::Paint, false) => "Drag: paint  \u{b7}  Shift+click: straight line",
        (ToolKind::Erase, false) => "Drag: erase  \u{b7}  Shift+click: straight line",
        (ToolKind::Projection, _) => "Drag: paint the image",
        (ToolKind::PolygonFill, true) => "Click: fill  \u{b7}  Drag: fill in a rectangle",
        (ToolKind::Smudge, _) => "Drag: smudge",
        (ToolKind::Clone, true) => "Ctrl+click: set source  \u{b7}  Drag: clone",
        (ToolKind::Clone, false) => "Drag: clone",
        (ToolKind::Blur, _) => "Drag: blur",
        (ToolKind::Eyedropper, _) => "Click: pick material",
        (ToolKind::PolygonFill | ToolKind::Path | ToolKind::Particles, false) => "",
    };
    let size = if tool.uses_brush() {
        "Ctrl+wheel: brush size"
    } else {
        ""
    };
    let ways = match flat {
        true => "Right or middle drag: pan",
        false => "Right drag: orbit  \u{b7}  Middle drag: pan",
    };
    let parts = [own, size, ways, "Wheel: zoom"];
    let said: Vec<&str> = parts.into_iter().filter(|p| !p.is_empty()).collect();
    said.join("  \u{b7}  ")
}

/// How many columns `tools` buttons take in a view `height` high, so that the last of them is
/// above the axes in its corner.
pub fn shelf_columns(tools: usize, height: f32) -> usize {
    let rows = (((height - 118.0) / 32.0) as usize).max(3);
    tools.div_ceil(rows).max(1)
}

/// The view modes that show one of the other channels, for those the project's Texture Sets have.
fn channel_modes(s: &Session) -> Vec<usize> {
    let Some(ws) = &s.ws else { return Vec::new() };
    let sets = &ws.project.texture_sets;
    (ViewMode::MAIN..ViewMode::ALL.len())
        .filter(|&i| {
            matches!(ViewMode::ALL[i], ViewMode::Channel(c)
                if sets.iter().any(|set| set.channels.contains(&c)))
        })
        .collect()
}

/// The view modes that have a button in the toolbar; the others are in its list.
const BUTTONS: usize = 4;

/// Something the 3D view can show: a view mode (its place in [`ViewMode::ALL`]), and of the baked
/// maps which.
#[derive(Debug, Clone, PartialEq)]
pub struct Look {
    mode: usize,
    map: Option<MeshMapKind>,
    label: String,
}

/// What the 3D view can show, in groups: the main modes, the other channels the Texture Sets have,
/// and the baked maps once there are some.
pub fn looks(s: &Session) -> Vec<(&'static str, Vec<Look>)> {
    let of_mode = |mode: usize| Look {
        mode,
        map: None,
        label: s.view_label(ViewMode::ALL[mode]),
    };
    let mut groups = vec![("View", (0..ViewMode::MAIN).map(of_mode).collect())];
    let channels: Vec<Look> = channel_modes(s).into_iter().map(of_mode).collect();
    if !channels.is_empty() {
        groups.push(("Channels", channels));
    }
    let baked = s.ws.as_ref().is_some_and(|ws| {
        let mut sets = 0..ws.project.texture_sets.len();
        sets.any(|i| ws.bake_state(i).is_some())
    });
    let picture = ViewMode::ALL.iter().position(|m| *m == ViewMode::Picture);
    if let Some(mode) = picture.filter(|_| baked) {
        let maps = MeshMapKind::ALL.into_iter().map(|kind| Look {
            mode,
            map: Some(kind),
            label: format!("{} (baked)", kind.label()),
        });
        groups.push(("Baked maps", maps.collect()));
    }
    groups
}

/// The rows of a list to choose from what the 3D view can show, without the first `skip`; true when
/// one was chosen.
pub fn look_rows(ui: &mut egui::Ui, s: &mut Session, skip: usize) -> bool {
    let mut chosen = None;
    for (title, looks) in looks(s) {
        ui.label(
            egui::RichText::new(title.to_uppercase())
                .size(theme::SMALL_FONT_SIZE)
                .color(theme::TEXT_FAINT),
        );
        let main = looks.first().is_some_and(|l| l.mode == 0);
        for look in looks.into_iter().skip(if main { skip } else { 0 }) {
            let on = s.settings.view_mode == look.mode
                && look.map.is_none_or(|m| m == s.settings.view_mesh_map);
            if ui.selectable_label(on, &look.label).clicked() {
                chosen = Some(look);
            }
        }
        ui.add_space(4.0);
    }
    let any = chosen.is_some();
    if let Some(look) = chosen {
        s.settings.view_mode = look.mode;
        if let Some(map) = look.map {
            s.settings.view_mesh_map = map;
        }
    }
    any
}

/// Where the display toolbar starts in a view from `min` to `max`: centred, but clear of the
/// tool shelf, which takes `side` of the view.
pub fn toolbar_left(min: f32, max: f32, width: f32, side: f32) -> f32 {
    ((min + max - width) / 2.0).max(min + side)
}

pub fn tool_icon(tool: ToolKind) -> &'static str {
    match tool {
        ToolKind::Paint => icons::PAINT_BRUSH,
        ToolKind::Erase => icons::ERASER,
        ToolKind::Projection => icons::PROJECTOR,
        ToolKind::PolygonFill => icons::POLYGON,
        ToolKind::Path => icons::PEN_NIB,
        ToolKind::Particles => icons::SHOWER,
        ToolKind::Smudge => icons::FINGERPRINT,
        ToolKind::Clone => icons::STAMP,
        ToolKind::Blur => icons::DROP_HALF,
        ToolKind::Eyedropper => icons::EYEDROPPER,
    }
}

/// An overlay image (projection, stencil) as a rotated, faded quad.
pub fn paint_overlay(
    painter: &egui::Painter,
    texture: egui::TextureId,
    origin: egui::Pos2,
    o: &crate::panels::Overlay,
) {
    let (sin, cos) = o.angle_deg.to_radians().sin_cos();
    let half = o.size * 0.5;
    let corner = |x: f32, y: f32| {
        let v = Vec2::new(x * half.x, y * half.y);
        let r = Vec2::new(v.x * cos - v.y * sin, v.x * sin + v.y * cos) + o.center;
        origin + egui::vec2(r.x, r.y)
    };
    let tint = egui::Color32::from_white_alpha((o.opacity.clamp(0.0, 1.0) * 255.0) as u8);
    let mut mesh = egui::Mesh::with_texture(texture);
    for (p, uv) in [
        (corner(-1.0, -1.0), egui::pos2(0.0, 0.0)),
        (corner(1.0, -1.0), egui::pos2(1.0, 0.0)),
        (corner(1.0, 1.0), egui::pos2(1.0, 1.0)),
        (corner(-1.0, 1.0), egui::pos2(0.0, 1.0)),
    ] {
        mesh.vertices.push(egui::epaint::Vertex {
            pos: p,
            uv,
            color: tint,
        });
    }
    mesh.indices.extend([0, 1, 2, 0, 2, 3]);
    painter.add(egui::Shape::mesh(mesh));
}

/// A small square icon button; `selected` draws it highlighted.
pub fn icon_button(ui: &mut egui::Ui, icon: &str, tooltip: &str, selected: bool) -> egui::Response {
    let r = ui.add(
        egui::Button::selectable(selected, egui::RichText::new(icon).size(17.0))
            .min_size(egui::vec2(30.0, 30.0)),
    );
    r.on_hover_text(tooltip)
}

impl Shell {
    /// The 3D view in `rect`: input, rendering and everything drawn over it.
    pub fn view_3d(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let ctx = ui.ctx().clone();
        let response = ui.interact(rect, ui.id().with("view-3d"), egui::Sense::click_and_drag());
        if response.is_pointer_button_down_on() {
            // Shortcuts work again after clicking the view (text fields give up the keyboard).
            release_keyboard(&ctx);
        }
        let over = response.hovered() && pointer_reaches_view(&ctx, &self.view.covered);
        self.view.pointer.feed(&ctx, rect, over);

        let s = &mut self.session;
        s.viewport_rect = FfRect::from_min_size(Vec2::ZERO, Vec2::new(rect.width(), rect.height()));
        let had_input = self.view.pointer.has_events();
        let mut frame = self.view.pointer.take_frame();
        frame.transform_key = s.settings.keymap.held(
            Action::TransformImage,
            |k| self.held.contains(&k),
            frame.modifiers,
        );
        if had_input || s.ws.as_ref().is_some_and(|w| w.is_painting()) {
            cadmium_core::viewport::handle(s, &frame);
        }
        let stroke_busy = s.sync_gpu();
        if s.settings.paint.tool == ToolKind::Eyedropper && over {
            ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
        }

        // Render when anything shown changed.
        let ppp = ctx.pixels_per_point();
        let size = (
            (rect.width() * ppp).round().max(1.0) as u32,
            (rect.height() * ppp).round().max(1.0) as u32,
        );
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, theme::BG_DEEP);
        s.sync_mesh_map();
        if s.ws.is_some() {
            let brush_visible =
                s.shows_brush() && !cadmium_core::viewport::transforming_image(s, &frame);
            // (With both views shown, what is under the pointer in the 2D view is seen here.)
            let pointed = s.hover.map(|h| h.position);
            let pointed = pointed.or_else(|| cadmium_core::uv_view::hover_on_model(s));
            let params = FrameParams {
                brushes: pointed
                    .filter(|_| brush_visible)
                    .map(|at| s.brush_cursors(at))
                    .unwrap_or_default(),
                ..s.frame()
            };
            s.traces.view_size = size;
            // Light is followed while the view rests, and meanwhile the view is drawn.
            if !s.settings.render.live {
                s.forget_tracing();
            }
            let traced = if s.settings.render.live && params.mode == ViewMode::Lit {
                let changing = stroke_busy
                    || s.job.is_some()
                    || s.ws.as_ref().is_some_and(|w| w.is_painting());
                s.trace_view(size, &params, !changing)
            } else {
                s.stop_tracing();
                None
            };
            let revision = s.ws.as_ref().map_or(0, |w| w.revision);
            let light = s
                .renderer
                .as_ref()
                .map_or(0, cadmium_renderer::Renderer::environment_generation);
            let layout = s.renderer.as_ref().map_or(0, |r| {
                r.layout_changes()
                    + r.display_changes()
                    + r.mesh_changes()
                    + r.tile_changes()
                    + r.picture_changes()
            });
            let key = format!(
                "{params:?}{size:?}{revision} {light} {} {layout} {} {:?}",
                s.mesh_generation,
                s.traces.drawn,
                traced.is_some().then(|| s.trace_news()),
            );
            if (key != self.view.last_frame || stroke_busy)
                && let Some(renderer) = &mut s.renderer
            {
                self.view.last_frame = key;
                match &traced {
                    Some(sums) => renderer.develop(size, &params, sums),
                    None => renderer.render(size, &params),
                };
                self.view.shown = renderer.target_texture().cloned();
            }
        } else if s.busy() {
            // A job has the workspace (a Texture Set is being rebuilt): the last frame stays,
            // dimmed, and is rendered again when the workspace is back.
            self.view.last_frame.clear();
        } else {
            self.view.shown = None;
            self.view.last_frame.clear();
        }
        if let Some(texture) = &self.view.shown {
            let id = self.textures.id(texture);
            let tint = if self.session.ws.is_some() {
                egui::Color32::WHITE
            } else {
                egui::Color32::from_gray(110)
            };
            painter.image(
                id,
                rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                tint,
            );
        }

        let far = match self.session.trace_progress() {
            Some(p) if p.done => None,
            Some(p) => Some(format!("Path tracing: {:.0} of {}", p.samples, p.of)),
            None if self.session.settings.render.live && self.session.preparing_to_trace() => {
                Some("Preparing path tracing\u{2026}".to_owned())
            }
            None if self.session.making_shape() => Some("Subdividing the mesh\u{2026}".to_owned()),
            None => None,
        };
        if let Some(far) = far {
            painter.text(
                rect.right_bottom() - egui::vec2(14.0, 12.0),
                egui::Align2::RIGHT_BOTTOM,
                far,
                egui::FontId::proportional(12.0),
                theme::TEXT_WEAK,
            );
        }

        // Projection and stencil images, vector overlays, the off-model brush outline.
        let r = self.session.viewport_rect;
        let overlays = self.panels.overlays(&self.session, &|v| {
            cadmium_core::session::view_to_screen_in(r, v)
        });
        for o in &overlays {
            if let Some(t) = self.forms.texture(&ctx, &o.image) {
                paint_overlay(&painter, t, rect.min, o);
            }
        }
        let shapes = crate::overlays::build(&self.session, Vec2::new(rect.width(), rect.height()));
        crate::overlays::paint(&painter, rect.min, &shapes);
        let s = &self.session;
        if let Some(p) = s
            .hover_pos
            .filter(|_| over && s.plugins.tool().is_some_and(|(_, t)| !t.brush_cursor))
        {
            let at = rect.min + egui::vec2(p.x, p.y);
            painter.circle(
                at,
                3.0,
                egui::Color32::WHITE,
                egui::Stroke::new(1.0, theme::BG_DEEP),
            );
        }
        let off_model = s.hover.is_none() && s.shows_brush();
        if let Some(p) = s.hover_pos.filter(|_| off_model && over) {
            painter.circle_stroke(
                rect.min + egui::vec2(p.x, p.y),
                s.screen_brush_radius().max(3.0),
                egui::Stroke::new(1.0, egui::Color32::from_white_alpha(200)),
            );
        }

        if s.ws.is_none() {
            match &s.job {
                Some(job) if s.busy() => {
                    painter.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        format!("{}\u{2026}", job.label),
                        egui::FontId::proportional(15.0),
                        theme::TEXT,
                    );
                }
                _ => empty_state(&painter, rect),
            }
            return;
        }
        self.view.covered.clear();
        let shelf = self.tool_shelf(ui, rect);
        self.view.covered.push(shelf);
        self.display_toolbar(ui, rect);
        self.axis_clicks(ui, rect);
        self.view_windows(&ctx, rect);
        if let Some(info) = cadmium_core::viewport::info_line(&self.session) {
            // (Clear of the axes in the corner, however long the names in it are.)
            let galley = theme::one_line(
                &painter,
                &info,
                egui::FontId::proportional(theme::SMALL_FONT_SIZE),
                theme::TEXT,
                (rect.width() - 180.0).max(60.0),
            );
            let at = egui::pos2(rect.center().x - galley.size().x / 2.0, rect.max.y - 34.0);
            painter.rect_filled(
                egui::Rect::from_min_size(at, galley.size()).expand2(egui::vec2(8.0, 4.0)),
                4.0,
                theme::OVERLAY,
            );
            painter.galley(at, galley, theme::TEXT);
        }
    }

    /// The tool buttons down the left side of the view `rect` (the 3D view, or the 2D view
    /// when it is shown alone). Returns the rectangle they cover.
    pub fn tool_shelf(&mut self, ui: &mut egui::Ui, rect: egui::Rect) -> egui::Rect {
        // A view too low for one column of them (and the axes below) has two.
        let count = ToolKind::ALL.len() + self.session.plugins.tools().count();
        let columns = shelf_columns(count, rect.height());
        let wide = columns as f32 * 32.0 + 6.0;
        let area =
            egui::Rect::from_min_size(rect.min + egui::vec2(10.0, 10.0), egui::vec2(wide, 300.0));
        let mut shelf = ui.new_child(egui::UiBuilder::new().max_rect(area));
        let frame = egui::Frame::new()
            .fill(theme::OVERLAY)
            .corner_radius(6)
            .inner_margin(4)
            .show(&mut shelf, |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(2.0, 2.0);
                let mut tools = |ui: &mut egui::Ui| {
                    for &tool in &ToolKind::ALL {
                        let key = self.session.settings.keymap.text(tool.action());
                        let tip = match key {
                            Some(k) => format!("{} ({k})", tool.label()),
                            None => tool.label().to_owned(),
                        };
                        let on = self.session.settings.paint.tool == tool
                            && self.session.plugins.tool().is_none();
                        if icon_button(ui, tool_icon(tool), &tip, on).clicked() {
                            self.session.set_tool(tool);
                        }
                    }
                    self.plugin_tool_buttons(ui);
                };
                if columns > 1 {
                    ui.horizontal_wrapped(tools);
                } else {
                    tools(ui);
                }
            });
        frame.response.rect
    }

    /// The view modes, the grid, lighting and framing, centred along the top of the view.
    fn display_toolbar(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        // A narrow view (a small window, a large interface zoom, the 3D + 2D tab) has no room
        // for six view-mode buttons: they would be cut off, out of reach. It gets a list.
        let compact = compact_toolbar(rect.width(), self.view.toolbar_full);
        let width = if self.view.toolbar_width > 0.0 {
            self.view.toolbar_width
        } else {
            200.0
        };
        // (The shelf may have two columns.)
        let shelf = self.view.covered.first();
        let side = shelf.map_or(TOOLBAR_SIDE, |r| {
            (r.max.x - rect.min.x + 9.0).max(TOOLBAR_SIDE)
        });
        let left = toolbar_left(rect.min.x, rect.max.x, width, side);
        // (As much room as there is beside the tool shelf, wherever it starts: it must not get
        // narrower for being in the middle.)
        let room = rect.width() - side - 14.0;
        // (Hardly any: the list alone. The rest is in the View menu.)
        let tight = room < TIGHT * 2.0;
        let area = egui::Rect::from_min_size(
            egui::pos2(left, rect.min.y + 10.0),
            egui::vec2(room.max(TIGHT), 40.0),
        );
        let mut bar = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(area)
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        bar.set_clip_rect(rect);
        let frame = egui::Frame::new()
            .fill(theme::OVERLAY)
            .corner_radius(6)
            .inner_margin(4)
            .show(&mut bar, |ui| {
                // (As high as the icons from the start, so the words stand in the middle.)
                ui.spacing_mut().interact_size.y = 30.0;
                // (What does not fit beside the rest goes below it, not off the view.)
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(2.0, 2.0);
                    let s = &mut self.session;
                    if compact {
                        let shown = s.view_label(s.view_mode());
                        egui::ComboBox::from_id_salt("view-mode")
                            .selected_text(egui::RichText::new(shown).size(theme::SMALL_FONT_SIZE))
                            .width((room - 8.0).clamp(TIGHT - 8.0, 104.0))
                            .truncate()
                            .height(560.0)
                            .show_ui(ui, |ui| look_rows(ui, s, 0));
                    } else {
                        for (i, mode) in ViewMode::ALL.iter().enumerate().take(BUTTONS) {
                            if ui
                                .add(egui::Button::selectable(
                                    s.settings.view_mode == i,
                                    egui::RichText::new(mode.label()).size(theme::SMALL_FONT_SIZE),
                                ))
                                .clicked()
                            {
                                s.settings.view_mode = i;
                            }
                        }
                        // The others: normals, the UVs, channels one by one, baked maps.
                        let shown = match s.settings.view_mode >= BUTTONS {
                            true => s.view_label(s.view_mode()),
                            false => "More".to_owned(),
                        };
                        egui::ComboBox::from_id_salt("channel-mode")
                            .selected_text(egui::RichText::new(shown).size(theme::SMALL_FONT_SIZE))
                            .width(150.0)
                            .height(560.0)
                            .show_ui(ui, |ui| look_rows(ui, s, BUTTONS));
                    }
                    if tight {
                        return;
                    }
                    ui.separator();
                    // (A narrow view leaves these to the View menu and the keyboard.)
                    if !compact {
                        let toggles = [
                            (
                                icons::GRID,
                                "Ground grid",
                                s.settings.show_grid,
                                Action::ToggleGrid,
                            ),
                            (
                                icons::WIREFRAME,
                                "Wireframe",
                                s.settings.wire.on,
                                Action::ToggleWireframe,
                            ),
                            (
                                icons::SHADOW,
                                "Shadows",
                                s.settings.light.shadows,
                                Action::ToggleShadows,
                            ),
                        ];
                        for (icon, name, on, action) in toggles {
                            let tip = match self.session.settings.keymap.text(action) {
                                Some(key) => format!("{name} ({key})"),
                                None => name.to_owned(),
                            };
                            if icon_button(ui, icon, &tip, on).clicked() {
                                self.action(action);
                            }
                        }
                    }
                    let live = self.session.settings.render.live;
                    for (which, tip) in [
                        (ViewWindow::Light, "Light and background"),
                        (ViewWindow::Cameras, "Cameras"),
                        (ViewWindow::Display, "Display and effects"),
                        (ViewWindow::Render, "Path tracing and images"),
                    ] {
                        let on =
                            self.windows.is_open(which) || (which == ViewWindow::Render && live);
                        if icon_button(ui, which.icon(), tip, on).clicked() {
                            self.windows.toggle(which);
                        }
                    }
                    if icon_button(ui, icons::FRAME, "Frame model (F)", false).clicked() {
                        self.action(Action::FrameModel);
                    }
                });
            });
        let drawn = frame.response.rect.width();
        if (drawn - self.view.toolbar_width).abs() > 0.5 {
            // Centred from the next frame on.
            self.view.toolbar_width = drawn;
            ui.ctx().request_repaint();
        }
        if !compact {
            self.view.toolbar_full = drawn;
        }
        self.view.covered.push(frame.response.rect.intersect(rect));
    }

    /// Clicks on the axes in the corner look along them.
    fn axis_clicks(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let size = Vec2::new(rect.width(), rect.height());
        let center = crate::overlays::axes_center(size);
        let area = egui::Rect::from_center_size(
            rect.min + egui::vec2(center.x, center.y),
            egui::vec2(66.0, 66.0),
        );
        let r = ui.interact(area, ui.id().with("axes"), egui::Sense::click());
        if let Some(p) = r.hover_pos() {
            let at = Vec2::new(p.x - rect.min.x, p.y - rect.min.y);
            let view = crate::overlays::axis_at(&self.session, size, at);
            if let Some(view) = view {
                let name = cadmium_renderer::camera::STANDARD_VIEWS[view]
                    .0
                    .to_lowercase();
                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                if r.clicked() {
                    self.session.look_along(view);
                }
                r.on_hover_text(format!("Look from the {name}"));
            }
        }
        self.view.covered.push(area);
    }
}

/// Whether pointer input belongs to a view rather than to something drawn over it: the pointer
/// is outside every `covered` rectangle (toolbars on the view), and no menu or popup is open
/// (the click that closes one is not also a brush stroke).
pub fn pointer_reaches_view(ctx: &egui::Context, covered: &[egui::Rect]) -> bool {
    if egui::Popup::is_any_open(ctx) {
        return false;
    }
    ctx.input(|i| i.pointer.latest_pos())
        .is_none_or(|p| !covered.iter().any(|r| r.contains(p)))
}

/// Takes keyboard focus from whatever widget has it (a text field), so shortcuts work.
pub fn release_keyboard(ctx: &egui::Context) {
    ctx.memory_mut(|m| {
        if let Some(id) = m.focused() {
            m.surrender_focus(id);
        }
    });
}

/// What the empty view says.
fn empty_state(painter: &egui::Painter, rect: egui::Rect) {
    let c = rect.center();
    painter.text(
        c - egui::vec2(0.0, 40.0),
        egui::Align2::CENTER_CENTER,
        icons::CUBE,
        egui::FontId::proportional(40.0),
        theme::TEXT_FAINT,
    );
    painter.text(
        c,
        egui::Align2::CENTER_CENTER,
        "No project open",
        egui::FontId::proportional(15.0),
        theme::TEXT_WEAK,
    );
    painter.text(
        c + egui::vec2(0.0, 24.0),
        egui::Align2::CENTER_CENTER,
        "New from mesh (Ctrl+N), open a project (Ctrl+O), or drop a file here",
        egui::FontId::proportional(theme::SMALL_FONT_SIZE),
        theme::TEXT_FAINT,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_view_shows_the_channels_and_baked_maps_there_are() {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws = cadmium_core::workspace::Workspace::new_project("fixture:cube", 32).ok();
        let titles = |s: &Session| -> Vec<&str> { looks(s).iter().map(|(t, _)| *t).collect() };
        assert_eq!(looks(&s)[0].1.len(), ViewMode::MAIN);
        assert!(!titles(&s).contains(&"Baked maps"));
        let set = &mut s.ws.as_mut().expect("open").project.texture_sets[1];
        set.channels.push(cadmium_material::Channel::Coat);
        assert!(titles(&s).contains(&"Channels"));
        s.bake();
        s.wait_for_job();
        let all = looks(&s);
        let (_, maps) = all.last().expect("groups");
        assert_eq!(maps.len(), MeshMapKind::ALL.len());
        for (_, group) in &all {
            for look in group {
                assert!(!look.label.is_empty() && look.mode < ViewMode::ALL.len());
            }
        }
    }

    #[test]
    fn the_mouse_hint_is_of_the_view_it_is_over() {
        for tool in ToolKind::ALL {
            let (model, flat) = (mouse_hint(tool, false), mouse_hint(tool, true));
            assert!(model.contains("Right drag: orbit") && !flat.contains("orbit"));
            assert!(!flat.contains("Shift+click"), "lines are of the 3D view");
            assert!(!model.starts_with(' ') && !flat.starts_with(' '));
        }
        assert!(mouse_hint(ToolKind::Path, true).contains("in the 3D view"));
    }

    #[test]
    fn a_low_view_has_its_tools_in_two_columns() {
        assert_eq!(shelf_columns(10, 816.0), 1);
        assert_eq!(shelf_columns(10, 440.0), 1);
        assert_eq!(shelf_columns(10, 370.0), 2);
        assert_eq!(shelf_columns(13, 370.0), 2);
        assert_eq!(shelf_columns(10, 60.0), 4);
    }

    #[test]
    fn a_narrow_view_lists_its_view_modes_and_the_toolbar_is_centred() {
        // Wide enough for the buttons beside the tool shelf, or not.
        assert!(!compact_toolbar(930.0, 540.0));
        assert!(!compact_toolbar(660.0, 540.0));
        assert!(compact_toolbar(659.0, 540.0));
        assert!(compact_toolbar(290.0, 540.0), "the smallest window's view");
        // Before the buttons were ever drawn, their width is a guess.
        assert!(compact_toolbar(290.0, 0.0) && !compact_toolbar(930.0, 0.0));
        // Centred in the view; in a view too narrow for that, clear of the tool shelf.
        assert_eq!(toolbar_left(330.0, 1260.0, 540.0, 60.0), 525.0);
        assert_eq!(toolbar_left(330.0, 620.0, 250.0, 60.0), 390.0);
        assert_eq!(toolbar_left(330.0, 620.0, 250.0, 92.0), 422.0);
    }

    #[test]
    fn the_pointer_on_a_toolbar_does_not_reach_the_view() {
        let ctx = egui::Context::default();
        let toolbar = egui::Rect::from_min_size(egui::pos2(10.0, 10.0), egui::vec2(38.0, 260.0));
        let at = |x: f32, y: f32| {
            let raw = egui::RawInput {
                events: vec![egui::Event::PointerMoved(egui::pos2(x, y))],
                ..Default::default()
            };
            let mut reaches = false;
            let mut out = ctx.run_ui(raw, |ui| {
                reaches = pointer_reaches_view(ui.ctx(), &[toolbar])
            });
            // Nothing is drawn: egui panics in debug builds when texture changes are just dropped.
            out.textures_delta.clear();
            reaches
        };
        assert!(at(400.0, 300.0));
        assert!(!at(20.0, 100.0), "on the tool shelf");
        assert!(at(60.0, 100.0), "beside it");
    }
}
