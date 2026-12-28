//! The dock: the settings' panel layout drawn as two columns beside the views, each split into
//! a top and a bottom area of tabs. A tab dragged onto another area moves its panel there; the
//! column widths and splits the user drags are kept in the layout (and saved with the settings).
//!
//! A panel can also float in a window of its own (its tab's menu, or its tab dragged onto the
//! views): a native window where the system has them (to put on another monitor), otherwise a
//! window inside the main one. Its place and size are kept in the layout too; closing it
//! docks the panel where it was.

use crate::app::Shell;
use crate::theme::{self, icons};
use cadmium_core::layout::{AREA_NAMES, AREAS, FLOATING_MIN_SIZE, PanelKind};
use cadmium_core::words::counted;

/// The window `panel` floats in.
pub fn floating_id(panel: PanelKind) -> egui::ViewportId {
    egui::ViewportId::from_hash_of(("floating-panel", panel.index()))
}

/// What was asked of a floating panel's window.
#[derive(Debug, Clone, Copy, PartialEq)]
enum FloatingAsk {
    /// Dock it where it was before it floated (its window was closed).
    Home,
    /// Dock it in this area.
    Dock(usize),
    /// Keep its window above others, or not.
    OnTop(bool),
}

fn icon(panel: PanelKind) -> &'static str {
    match panel {
        PanelKind::TextureSets => icons::CUBE,
        PanelKind::Layers => icons::STACK,
        PanelKind::Properties => icons::PAINT_BRUSH,
        PanelKind::Baking => icons::SUN,
        PanelKind::Library => icons::GRID,
        PanelKind::Log => icons::INFO,
        PanelKind::Brushes => icons::PALETTE,
        PanelKind::UvLayout => icons::POLYGON,
        PanelKind::Plugins => icons::PART,
        PanelKind::History => icons::HISTORY,
    }
}

/// A panel tab being dragged.
#[derive(Debug, Clone, Copy)]
struct DraggedTab(PanelKind);

/// Width of an empty column while a tab is dragged (so it can be dropped there).
const EMPTY_COLUMN: f32 = 28.0;
/// Narrowest a column with panels can be: every panel's icon tab still fits one area.
const MIN_COLUMN: f32 = 230.0;
/// The height of a row of the Texture Set list.
const SET_ROW: f32 = 26.0;
/// The widest a column may be dragged.
const MAX_COLUMN: f32 = 900.0;
/// The width the views between the columns keep: the columns give way first (in a small
/// window, or at a large interface zoom, they would otherwise leave the views a sliver).
const MIN_VIEWS: f32 = 280.0;

/// The widest the left and right columns (their present widths; `None`: not shown) may be in
/// a window `window` wide. A column may grow into the room the other leaves; when both do not
/// fit beside the views they shrink in proportion, never below [`MIN_COLUMN`].
pub fn column_limits(window: f32, left: Option<f32>, right: Option<f32>) -> (f32, f32) {
    let room = (window - MIN_VIEWS).max(0.0);
    let (l, r) = (left.unwrap_or(0.0), right.unwrap_or(0.0));
    let (l_max, r_max) = if l + r <= room {
        (room - r, room - l)
    } else {
        let over = l + r - room;
        (l - over * l / (l + r), r - over * r / (l + r))
    };
    (
        l_max.clamp(MIN_COLUMN, MAX_COLUMN),
        r_max.clamp(MIN_COLUMN, MAX_COLUMN),
    )
}

/// How a tab strip `room` wide names its tabs: 0, every tab by icon and title (`full` wide
/// together); 1, by icons, with the shown panel's title after them (`shown_extra` wide); 2,
/// icons only (`icons` wide together).
fn tab_titles(full: f32, icons: f32, shown_extra: f32, room: f32) -> u8 {
    if full <= room {
        0
    } else if icons + shown_extra <= room {
        1
    } else {
        2
    }
}

/// A centred icon, title and line for an empty panel.
pub fn empty_state(ui: &mut egui::Ui, icon: &str, title: &str, text: &str) {
    ui.vertical_centered(|ui| {
        ui.add_space(30.0);
        ui.label(
            egui::RichText::new(icon)
                .size(30.0)
                .color(theme::TEXT_FAINT),
        );
        ui.label(egui::RichText::new(title).color(theme::TEXT_WEAK));
        if text.is_empty() {
            return;
        }
        ui.add(
            egui::Label::new(
                egui::RichText::new(text)
                    .size(theme::SMALL_FONT_SIZE)
                    .color(theme::TEXT_FAINT),
            )
            .wrap(),
        );
    });
}

impl Shell {
    /// What a panel without a project says: that there is none, or, while a job has the
    /// project (a Texture Set is being rebuilt), what is being done to it.
    pub fn no_project(&self, ui: &mut egui::Ui, icon: &str, title: &str, text: &str) {
        match &self.session.job {
            Some(job) if self.session.busy() => {
                empty_state(ui, icon, &format!("{}\u{2026}", job.label), "")
            }
            _ => empty_state(ui, icon, title, text),
        }
    }

    /// The left and right dock columns (before the central views).
    pub fn dock(&mut self, ui: &mut egui::Ui) {
        let dragging = egui::DragAndDrop::has_payload_of_type::<DraggedTab>(ui.ctx());
        let limits = {
            let layout = &self.session.settings.layout;
            let shown = |top: usize, width: f32| {
                (!layout.areas[top].is_empty() || !layout.areas[top + 1].is_empty())
                    .then_some(width.max(MIN_COLUMN))
            };
            column_limits(
                ui.ctx().content_rect().width(),
                shown(0, layout.left_width),
                shown(2, layout.right_width),
            )
        };
        for (left, top) in [(true, 0usize), (false, 2usize)] {
            let layout = &self.session.settings.layout;
            let empty = layout.areas[top].is_empty() && layout.areas[top + 1].is_empty();
            if empty && !dragging {
                continue;
            }
            let widest = if left { limits.0 } else { limits.1 };
            let width = if left {
                layout.left_width
            } else {
                layout.right_width
            };
            let id = match (left, empty) {
                (true, false) => "dock-left",
                (false, false) => "dock-right",
                // The drop strip of an empty column is a panel of its own: egui remembers a
                // panel's width by its id, and the strip's must not become the column's once a
                // tab is dropped there.
                (true, true) => "dock-left-drop",
                (false, true) => "dock-right-drop",
            };
            let panel = if left {
                egui::Panel::left(id)
            } else {
                egui::Panel::right(id)
            };
            let panel = if empty {
                panel.resizable(false).exact_size(EMPTY_COLUMN)
            } else {
                panel
                    .resizable(true)
                    .default_size(width)
                    .size_range(MIN_COLUMN..=widest)
            };
            let response = panel
                .frame(
                    egui::Frame::new()
                        .fill(theme::BG_PANEL)
                        .inner_margin(egui::Margin::ZERO),
                )
                .show(ui, |ui| self.column(ui, top));
            if !empty {
                let w = response.response.rect.width();
                let layout = &mut self.session.settings.layout;
                if left {
                    layout.left_width = w;
                } else {
                    layout.right_width = w;
                }
            }
        }
    }

    /// One column: its top area, a splitter and its bottom area (or one area filling it).
    fn column(&mut self, ui: &mut egui::Ui, top: usize) {
        let layout = &self.session.settings.layout;
        let (has_top, has_bottom) = (
            !layout.areas[top].is_empty(),
            !layout.areas[top + 1].is_empty(),
        );
        let full = ui.available_rect_before_wrap();
        let split = if top == 0 {
            layout.left_split
        } else {
            layout.right_split
        };
        let dragging = egui::DragAndDrop::has_payload_of_type::<DraggedTab>(ui.ctx());
        let (top_rect, bottom_rect) = match (has_top, has_bottom) {
            (true, true) => {
                let y = (full.min.y + split).clamp(full.min.y + 60.0, full.max.y - 60.0);
                (
                    egui::Rect::from_min_max(full.min, egui::pos2(full.max.x, y - 3.0)),
                    egui::Rect::from_min_max(egui::pos2(full.min.x, y + 3.0), full.max),
                )
            }
            // While a tab is dragged, the empty area of a column shows as a drop target.
            (true, false) if dragging => {
                let y = full.max.y - 60.0;
                (
                    egui::Rect::from_min_max(full.min, egui::pos2(full.max.x, y)),
                    egui::Rect::from_min_max(egui::pos2(full.min.x, y), full.max),
                )
            }
            (false, true) if dragging => {
                let y = full.min.y + 60.0;
                (
                    egui::Rect::from_min_max(full.min, egui::pos2(full.max.x, y)),
                    egui::Rect::from_min_max(egui::pos2(full.min.x, y), full.max),
                )
            }
            (true, false) => (full, egui::Rect::NOTHING),
            (false, true) => (egui::Rect::NOTHING, full),
            (false, false) => (
                egui::Rect::from_min_max(full.min, egui::pos2(full.max.x, full.center().y)),
                egui::Rect::from_min_max(egui::pos2(full.min.x, full.center().y), full.max),
            ),
        };
        if top_rect.is_positive() {
            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(top_rect));
            self.area(&mut child, top);
        }
        if bottom_rect.is_positive() {
            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(bottom_rect));
            self.area(&mut child, top + 1);
        }
        // The splitter between the two areas.
        if has_top && has_bottom {
            let y = top_rect.max.y + 3.0;
            let handle = egui::Rect::from_min_max(
                egui::pos2(full.min.x, y - 3.0),
                egui::pos2(full.max.x, y + 3.0),
            );
            let r = ui.interact(
                handle,
                ui.id().with(("dock-split", top)),
                egui::Sense::drag(),
            );
            ui.painter().hline(
                full.x_range(),
                y,
                egui::Stroke::new(
                    1.0,
                    if r.hovered() || r.dragged() {
                        theme::ACCENT_DIM
                    } else {
                        theme::BORDER
                    },
                ),
            );
            if r.hovered() || r.dragged() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
            }
            if r.dragged() {
                let layout = &mut self.session.settings.layout;
                let s = if top == 0 {
                    &mut layout.left_split
                } else {
                    &mut layout.right_split
                };
                *s = (y - full.min.y + r.drag_delta().y)
                    .clamp(60.0, (full.height() - 60.0).max(60.0));
            }
        }
        ui.allocate_rect(full, egui::Sense::hover());
    }

    /// One dock area: its tab strip and the shown panel (or a drop target while a tab is
    /// dragged).
    fn area(&mut self, ui: &mut egui::Ui, area: usize) {
        let rect = ui.max_rect();
        let tabs = self.session.settings.layout.areas[area].clone();
        let current = self.session.settings.layout.current[area];
        let dragging = egui::DragAndDrop::payload::<DraggedTab>(ui.ctx());

        // Tab strip.
        let strip = egui::Rect::from_min_size(rect.min, egui::vec2(rect.width(), 28.0));
        ui.painter().rect_filled(strip, 0.0, theme::BG_DEEP);
        let mut strip_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(strip.shrink2(egui::vec2(4.0, 2.0)))
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        strip_ui.spacing_mut().item_spacing.x = 2.0;
        // Tabs that do not fit the strip show only their icons, so none runs off its end out of
        // reach; the shown panel's title then stands after the last of them. (Beside its own
        // icon it pushed the tabs after it aside: each was somewhere else whenever another panel
        // was shown.)
        let titled = |panel: PanelKind| format!("{}  {}", icon(panel), panel.title());
        let font = egui::TextStyle::Button.resolve(strip_ui.style());
        let chrome = strip_ui.spacing().button_padding.x * 2.0 + strip_ui.spacing().item_spacing.x;
        let width_of = |text: String| {
            strip_ui
                .painter()
                .layout_no_wrap(text, font.clone(), theme::TEXT)
                .size()
                .x
                + chrome
        };
        let room = strip_ui.available_width();
        let full: f32 = tabs.iter().map(|&p| width_of(titled(p))).sum();
        let icons: f32 = tabs.iter().map(|&p| width_of(icon(p).to_owned())).sum();
        let shown_extra = tabs
            .get(current)
            .map_or(0.0, |&p| width_of(p.title().to_owned()) + 6.0);
        let compact = tab_titles(full, icons, shown_extra, room);
        for (i, &panel) in tabs.iter().enumerate() {
            let id = strip_ui.id().with(("tab", area, i));
            let on = i == current;
            let text = if compact == 0 {
                titled(panel)
            } else {
                icon(panel).to_owned()
            };
            let label =
                egui::RichText::new(text).color(if on { theme::TEXT } else { theme::TEXT_WEAK });
            let mut r = strip_ui
                .dnd_drag_source(id, DraggedTab(panel), |ui| {
                    ui.add(egui::Button::selectable(on, label))
                })
                .response;
            if compact > 0 {
                r = r.on_hover_text(panel.title());
            }
            if r.clicked() {
                self.session.settings.layout.select(area, i);
            }
            // The tab's menu: into a window of its own, or to another area.
            let menu = strip_ui.interact(r.rect, id.with("menu"), egui::Sense::click());
            menu.context_menu(|ui| {
                if ui.button(format!("{}  Float", icons::FLOAT_OUT)).clicked() {
                    self.session.settings.layout.float_panel(panel, None);
                    ui.close();
                }
                ui.menu_button("Move to", |ui| {
                    for (to, name) in AREA_NAMES.iter().enumerate() {
                        if ui
                            .add_enabled(to != area, egui::Button::new(*name))
                            .clicked()
                        {
                            self.session.settings.layout.move_panel(panel, to);
                            ui.close();
                        }
                    }
                });
            });
        }

        if compact == 1
            && let Some(panel) = tabs.get(current)
        {
            strip_ui.add_space(6.0);
            strip_ui.label(egui::RichText::new(panel.title()).color(theme::TEXT));
        }

        // Content.
        let body = egui::Rect::from_min_max(egui::pos2(rect.min.x, strip.max.y), rect.max);
        let mut body_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(body.shrink2(egui::vec2(8.0, 6.0)))
                .layout(egui::Layout::top_down(egui::Align::Min)),
        );
        if let Some(&panel) = tabs.get(current) {
            body_ui.set_clip_rect(body);
            self.panel(&mut body_ui, panel);
        }

        // Dropping a tab here moves its panel.
        if let Some(payload) = dragging {
            let hovered = ui
                .ctx()
                .pointer_hover_pos()
                .is_some_and(|p| rect.contains(p));
            if hovered {
                ui.painter().rect(
                    rect.shrink(2.0),
                    4.0,
                    egui::Color32::from_rgba_unmultiplied(232, 232, 232, 20),
                    egui::Stroke::new(2.0, theme::ACCENT),
                    egui::StrokeKind::Inside,
                );
                if ui.input(|i| i.pointer.any_released()) {
                    self.session.settings.layout.move_panel(payload.0, area);
                    egui::DragAndDrop::clear_payload(ui.ctx());
                }
            }
        }
        debug_assert!(area < AREAS);
    }

    /// A tab dragged off the dock and let go over the views: its panel floats in a window of
    /// its own, there. (Called after the dock's areas have had the drop.)
    pub fn float_dragged_tab(&mut self, ctx: &egui::Context) {
        let Some(tab) = egui::DragAndDrop::payload::<DraggedTab>(ctx) else {
            return;
        };
        let Some(views) = self.center_rect else {
            return;
        };
        let Some(at) = ctx.pointer_hover_pos().filter(|p| views.contains(*p)) else {
            return;
        };
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("float-here"),
        ));
        let target = views.shrink(8.0);
        painter.rect(
            target,
            6.0,
            egui::Color32::from_rgba_unmultiplied(232, 232, 232, 12),
            egui::Stroke::new(2.0, theme::ACCENT),
            egui::StrokeKind::Inside,
        );
        let text = format!("{}  Drop to float {}", icons::FLOAT_OUT, tab.0.title());
        let galley = painter.layout_no_wrap(
            text,
            egui::TextStyle::Button.resolve(&ctx.global_style()),
            theme::TEXT,
        );
        let label = egui::Rect::from_center_size(
            egui::pos2(target.center().x, target.min.y + 34.0),
            galley.size() + egui::vec2(20.0, 10.0),
        );
        painter.rect_filled(label, 5.0, theme::BG_DEEP);
        painter.galley(label.min + egui::vec2(10.0, 5.0), galley, theme::TEXT);
        if ctx.input(|i| i.pointer.any_released()) {
            // Where the pointer is on the desktop: the window opens with its title under it.
            let origin = ctx.input(|i| i.viewport().inner_rect).map(|r| r.min);
            let position = origin.map(|o| {
                let p = o + at.to_vec2() - egui::vec2(60.0, 12.0);
                [p.x, p.y]
            });
            self.session.settings.layout.float_panel(tab.0, position);
            egui::DragAndDrop::clear_payload(ctx);
        }
    }

    /// The panels floating in windows of their own.
    pub fn floating(&mut self, ctx: &egui::Context) {
        let floating = self.session.settings.layout.floating.clone();
        self.floating_windows
            .retain(|p, _| floating.iter().any(|f| f.panel == *p));
        let main = ctx.input(|i| i.viewport().outer_rect);
        for (k, f) in floating.into_iter().enumerate() {
            // Where and how large its window opens: as it was left, or by the main window's
            // corner. Not followed after that: a window told every frame where it is could
            // not be moved.
            let step = 80.0 + 32.0 * k as f32;
            let (position, size) = *self.floating_windows.entry(f.panel).or_insert_with(|| {
                let position = f
                    .position
                    .map(egui::Pos2::from)
                    .or_else(|| main.map(|r| r.min + egui::vec2(step, step)));
                (position, egui::Vec2::from(f.size))
            });
            let mut builder = egui::ViewportBuilder::default()
                .with_title(format!("{} \u{b7} Cadmium", f.panel.title()))
                .with_inner_size(size)
                .with_min_inner_size(FLOATING_MIN_SIZE)
                // A scripted run never takes the focus from what the user is doing.
                .with_active(!self.scripted)
                .with_window_level(if f.on_top {
                    egui::WindowLevel::AlwaysOnTop
                } else {
                    egui::WindowLevel::Normal
                });
            if let Some(position) = position {
                builder = builder.with_position(position);
            }
            let ask = if ctx.embed_viewports() {
                // No windows of the system's to be had: a window inside the main one, which
                // opens over the views (egui's own would open on the menu bar).
                let at = self.center_rect.map_or(egui::pos2(40.0, 60.0), |r| r.min)
                    + egui::vec2(step - 56.0, step - 56.0);
                egui::Window::new(format!("{} \u{b7} Cadmium", f.panel.title()))
                    .id(egui::Id::new(floating_id(f.panel)))
                    .default_pos(at)
                    .default_size(size)
                    .min_size(FLOATING_MIN_SIZE)
                    .collapsible(false)
                    .show(ctx, |ui| {
                        self.floating_panel(ui, f.panel, egui::ViewportClass::EmbeddedWindow)
                    })
                    .and_then(|shown| shown.inner)
                    .flatten()
            } else {
                ctx.show_viewport_immediate(floating_id(f.panel), builder, |ui, class| {
                    self.floating_panel(ui, f.panel, class)
                })
            };
            let layout = &mut self.session.settings.layout;
            match ask {
                Some(FloatingAsk::Home) => layout.dock_panel(f.panel),
                Some(FloatingAsk::Dock(area)) => layout.move_panel(f.panel, area),
                Some(FloatingAsk::OnTop(on)) => {
                    if let Some(w) = layout.floating_mut(f.panel) {
                        w.on_top = on;
                    }
                }
                None => {}
            }
        }
    }

    /// A floating panel's window: a line with its name and where it can go, and the panel.
    fn floating_panel(
        &mut self,
        ui: &mut egui::Ui,
        panel: PanelKind,
        class: egui::ViewportClass,
    ) -> Option<FloatingAsk> {
        let ctx = ui.ctx().clone();
        // A window of the system's, or (where there are none) one inside the main window.
        let native = class != egui::ViewportClass::EmbeddedWindow;
        let mut ask = None;
        if native {
            // Shortcuts work here as in the main window.
            self.keys_in(&ctx, false);
            let info = ctx.input(|i| i.viewport().clone());
            if info.close_requested() {
                ask = Some(FloatingAsk::Home);
            }
            // Where the window is and how large, for the next time.
            if let Some(w) = self.session.settings.layout.floating_mut(panel) {
                if let Some(r) = info.outer_rect {
                    w.position = Some([r.min.x, r.min.y]);
                }
                if let Some(r) = info.inner_rect.filter(|r| r.is_positive()) {
                    w.size = [r.width(), r.height()];
                }
            }
        }
        let on_top = self
            .session
            .settings
            .layout
            .floating
            .iter()
            .find(|f| f.panel == panel)
            .is_some_and(|f| f.on_top);
        let mut contents = |ui: &mut egui::Ui| {
            let full = ui.available_rect_before_wrap();
            let bar = egui::Rect::from_min_size(full.min, egui::vec2(full.width(), 28.0));
            ui.painter().rect_filled(bar, 0.0, theme::BG_DEEP);
            let mut bar_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(bar.shrink2(egui::vec2(6.0, 2.0)))
                    .layout(egui::Layout::left_to_right(egui::Align::Center)),
            );
            bar_ui.label(
                egui::RichText::new(format!("{}  {}", icon(panel), panel.title()))
                    .color(theme::TEXT),
            );
            bar_ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.menu_button(format!("{}  Dock", icons::DOCK_IN), |ui| {
                    if ui.button("Where it was").clicked() {
                        ask = Some(FloatingAsk::Home);
                        ui.close();
                    }
                    ui.separator();
                    for (area, name) in AREA_NAMES.iter().enumerate() {
                        if ui.button(*name).clicked() {
                            ask = Some(FloatingAsk::Dock(area));
                            ui.close();
                        }
                    }
                });
                if native
                    && ui
                        .add(egui::Button::selectable(on_top, icons::PUSH_PIN))
                        .on_hover_text(if on_top {
                            "Stop keeping on top"
                        } else {
                            "Keep on top"
                        })
                        .clicked()
                {
                    ask = Some(FloatingAsk::OnTop(!on_top));
                }
            });
            let body = egui::Rect::from_min_max(egui::pos2(full.min.x, bar.max.y), full.max);
            let mut body_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(body.shrink2(egui::vec2(8.0, 6.0)))
                    .layout(egui::Layout::top_down(egui::Align::Min)),
            );
            body_ui.set_clip_rect(body);
            self.panel(&mut body_ui, panel);
            ui.allocate_rect(full, egui::Sense::hover());
        };
        if native {
            egui::CentralPanel::no_frame()
                .frame(egui::Frame::new().fill(theme::BG_PANEL))
                .show(ui, contents);
        } else {
            contents(ui);
        }
        ask
    }

    /// Brings `panel` to the front: its tab in the dock, or its own window.
    pub fn show_panel(&mut self, ctx: &egui::Context, panel: PanelKind) {
        if self.session.settings.layout.is_floating(panel) {
            ctx.send_viewport_cmd_to(floating_id(panel), egui::ViewportCommand::Focus);
        } else {
            self.session.settings.layout.show(panel);
        }
    }

    /// The contents of `panel`.
    fn panel(&mut self, ui: &mut egui::Ui, panel: PanelKind) {
        match panel {
            PanelKind::Layers => {
                if self.session.picture_needs_layout() {
                    self.session.measure_layout();
                }
                self.layers_panel(ui);
            }
            PanelKind::Log => self.log_panel(ui),
            PanelKind::TextureSets => self.sets_panel(ui),
            PanelKind::Plugins => self.plugins_panel(ui),
            PanelKind::History => self.history_panel(ui),
            PanelKind::Properties if !self.plugin_tool_rows(ui) => {}
            PanelKind::Properties
            | PanelKind::Baking
            | PanelKind::Library
            | PanelKind::Brushes
            | PanelKind::UvLayout => {
                let (name, form) = match panel {
                    PanelKind::Properties => ("brush", self.panels.build_brush(&self.session)),
                    PanelKind::Baking => ("bake", self.bake.build(&self.session)),
                    PanelKind::UvLayout => {
                        self.session.measure_layout();
                        ("uv", crate::uv_panel::build(&self.session))
                    }
                    PanelKind::Brushes => {
                        let form = self.panels.build_brushes(&self.session);
                        if self.panels.pictures_to_come() {
                            ui.ctx().request_repaint();
                        }
                        ("brushes", form)
                    }
                    _ => ("library", self.panels.build_library(&self.session)),
                };
                let events = self.form_parts(ui, name, ("panel", panel.index()), &form);
                self.apply_form(name, events);
            }
        }
    }

    /// The Texture Sets panel: the model's sets and the active one's settings.
    fn sets_panel(&mut self, ui: &mut egui::Ui) {
        let Some(ws) = &self.session.ws else {
            self.no_project(
                ui,
                icons::CUBE,
                "No mesh",
                "Each material of a mesh becomes a Texture Set.",
            );
            return;
        };
        let objects = ws.scene.objects.len();
        ui.label(
            egui::RichText::new(format!(
                "{} \u{b7} {}",
                counted(objects, "object"),
                counted(ws.surface.triangles.len(), "triangle"),
            ))
            .size(theme::SMALL_FONT_SIZE)
            .color(theme::TEXT_FAINT),
        );
        let mut select = None;
        let mut eye = None;
        // The list scrolls within a share of the panel: a model with many materials otherwise
        // pushes the selected set's settings below it out of the panel.
        let rows = ws.project.texture_sets.len() as f32;
        let list_height = (rows * (SET_ROW + ui.spacing().item_spacing.y))
            .min((ui.available_height() * 0.5).max(3.0 * SET_ROW));
        egui::ScrollArea::vertical()
            .id_salt("set-list")
            .max_height(list_height)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                for (i, t) in ws.project.texture_sets.iter().enumerate() {
                    let on = i == ws.active_set;
                    let part = cadmium_core::parts::PartRef::Set(i);
                    let hidden = ws.is_hidden(part);
                    let mut name = egui::RichText::new(format!("{}  {}", icons::CUBE, t.material));
                    if hidden {
                        name = name.color(theme::TEXT_FAINT);
                    }
                    let row = |ui: &mut egui::Ui| {
                        if let Some(ask) = crate::view_windows::eye_button(ui, hidden) {
                            eye = Some((part, ask));
                        }
                        ui.add_sized(
                            [ui.available_width(), SET_ROW],
                            egui::Button::selectable(on, name).truncate().right_text(
                                egui::RichText::new(ws.resolution_label(i))
                                    .size(theme::SMALL_FONT_SIZE)
                                    // (Faint text does not show on the selected row.)
                                    .color(if on {
                                        theme::TEXT_WEAK
                                    } else {
                                        theme::TEXT_FAINT
                                    }),
                            ),
                        )
                    };
                    let r = ui.horizontal(row).inner.on_hover_text(&t.material);
                    if r.clicked() {
                        select = Some(i);
                    }
                }
            });
        if let Some(i) = select
            && let Some(ws) = &mut self.session.ws
        {
            ws.select_set(i);
        }
        if let Some((part, ask)) = eye {
            self.ask_eye(part, ask);
        }
        egui::ScrollArea::vertical()
            .id_salt("set-props")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_max_width(ui.available_width() - 6.0);
                self.parts_list(ui);
                let rows = self.panels.build_set(&self.session).rows;
                let events = self.forms.show(ui, "set", &rows);
                self.apply_form("set", events);
            });
    }

    /// The History panel: every step, the latest at the bottom, with those undone below it. A click
    /// goes to one.
    fn history_panel(&mut self, ui: &mut egui::Ui) {
        const ROW: f32 = 22.0;
        let Some(ws) = &self.session.ws else {
            self.no_project(ui, icons::HISTORY, "No history", "");
            return;
        };
        let (done, undone) = ws.history.steps();
        let at = done.len();
        let steps: Vec<String> = std::iter::once("Opened")
            .chain(done)
            .chain(undone)
            .map(str::to_owned)
            .collect();
        let mut go = None;
        let mut area = egui::ScrollArea::vertical()
            .id_salt("history")
            .auto_shrink([false, false]);
        // The step it is at comes into view when it changes.
        let key = ui.id().with("at");
        if ui.data(|d| d.get_temp::<usize>(key)) != Some(at) {
            ui.data_mut(|d| d.insert_temp(key, at));
            let row = ROW + ui.spacing().item_spacing.y;
            let middle = (ui.available_height() - row) * 0.5;
            area = area.vertical_scroll_offset((at as f32 * row - middle).max(0.0));
        }
        area.show_rows(ui, ROW, steps.len(), |ui, shown| {
            for k in shown {
                let color = if k <= at {
                    theme::TEXT
                } else {
                    theme::TEXT_FAINT
                };
                let row =
                    egui::Button::selectable(k == at, egui::RichText::new(&steps[k]).color(color));
                let size = [ui.available_width() - 6.0, ROW];
                if ui.add_sized(size, row.truncate().right_text("")).clicked() {
                    go = Some(k);
                }
            }
        });
        if let Some(step) = go {
            self.session.go_to_step(step);
        }
    }

    /// The Log panel: every message, newest first.
    fn log_panel(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("log")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if self.session.log.is_empty() {
                    ui.label(egui::RichText::new("No messages yet.").color(theme::TEXT_FAINT));
                }
                for e in self.session.log.iter().rev() {
                    // The icon, then the text as a block beside it: wrapped within what is
                    // left of the row. (Flowing on from the icon instead, a long word that
                    // cannot be broken, such as a file's or a material's name, started on a
                    // row of its own and could begin left of the panel.)
                    ui.horizontal_top(|ui| {
                        ui.label(
                            egui::RichText::new(theme::level_icon(e.level))
                                .color(theme::level_color(e.level)),
                        );
                        ui.add(egui::Label::new(&e.text).wrap());
                    });
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tabs_lose_their_titles_before_they_leave_the_strip() {
        // Six tabs: 560 points with titles, 204 as icons, the shown one's title 70 more.
        assert_eq!(tab_titles(560.0, 204.0, 70.0, 600.0), 0);
        assert_eq!(tab_titles(560.0, 204.0, 70.0, 322.0), 1);
        assert_eq!(tab_titles(560.0, 204.0, 70.0, 222.0), 2);
        // Icons alone fit the narrowest column.
        const { assert!(204.0 <= MIN_COLUMN - 8.0) };
    }

    #[test]
    fn columns_leave_the_views_their_width() {
        // Room for both: each may grow into what the other leaves.
        assert_eq!(
            column_limits(1600.0, Some(330.0), Some(340.0)),
            (900.0, 900.0)
        );
        assert_eq!(
            column_limits(1000.0, Some(330.0), Some(340.0)),
            (380.0, 390.0)
        );
        // No room (a small window, or a large interface zoom): they shrink in proportion and
        // the views keep their width...
        let (l, r) = column_limits(800.0, Some(330.0), Some(340.0));
        assert!((l + r - (800.0 - MIN_VIEWS)).abs() < 0.01, "{l} + {r}");
        assert!(l < 330.0 && r < 340.0 && l < r);
        // ...until the columns are at their least.
        assert_eq!(
            column_limits(500.0, Some(330.0), Some(340.0)),
            (MIN_COLUMN, MIN_COLUMN)
        );
        // One column alone may take all the room.
        assert_eq!(column_limits(1000.0, Some(330.0), None).0, 720.0);
    }
}
