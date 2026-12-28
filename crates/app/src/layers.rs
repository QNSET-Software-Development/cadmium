//! The layer list: rows of the active Texture Set's layer tree with GPU-rendered content and
//! mask thumbnails, and the list's commands (selection, visibility, folding, renaming, the layer
//! menu and drag-and-drop).

use crate::app::Shell;
use crate::theme::{self, icons};
use cadmium_core::layers::{DropZone, LayerAct, LayerEntry, LayerKind};
use cadmium_core::session::Session;
use cadmium_document::{LabelColor, LayerId, MaskBase};
use cadmium_gpu_compositor::Thumbnail;
use std::collections::{HashMap, HashSet};

/// Thumbnail edge in pixels (rows show them at 30 points; 48 stays sharp at 150 %).
const THUMB_PX: u32 = 48;
/// Height of a layer row.
const ROW_HEIGHT: f32 = 44.0;

#[derive(Default)]
pub struct LayerList {
    /// The rows last shown (drops are resolved against them).
    pub rows: Vec<LayerEntry>,
    /// Groups folded in the tree.
    pub collapsed: HashSet<LayerId>,
    /// GPU thumbnails: the texture of each, by what it shows.
    thumbs: HashMap<Thumbnail, wgpu::Texture>,
    thumbs_key: (u64, u64, usize),
    /// The proportions of the texture they are of: they fill their upper left corner.
    aspect: f32,
    /// The pictures of decals, each with a number that changes with it.
    decals: HashMap<LayerId, (u64, egui::TextureHandle)>,
    /// The layer being renamed and the name typed so far.
    renaming: Option<(LayerId, String)>,
    /// The layer being dragged and where it would drop.
    dragging: Option<LayerId>,
}

impl std::fmt::Debug for LayerList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayerList")
            .field("rows", &self.rows.len())
            .finish_non_exhaustive()
    }
}

fn kind_icon(kind: LayerKind) -> &'static str {
    match kind {
        LayerKind::Paint => icons::PAINT_BRUSH,
        LayerKind::Fill => icons::PAINT_BUCKET,
        LayerKind::Decal => icons::STICKER,
        LayerKind::Group => icons::FOLDER,
        LayerKind::Filter => icons::SLIDERS,
        LayerKind::Linked => icons::LINK,
    }
}

impl LayerList {
    /// Re-renders the thumbnails when the document changed.
    fn refresh_thumbnails(&mut self, s: &mut Session, ctx: &egui::Context) {
        if s.catching_up() {
            return;
        }
        let Some(ws) = &mut s.ws else { return };
        let key = (ws.revision, s.mesh_generation, ws.active_set);
        if key == self.thumbs_key {
            return;
        }
        let Some(gpu) = &mut s.gpu else { return };
        let set = ws.active_set;
        if ws.sync_to(gpu, set).is_err() {
            return;
        }
        self.thumbs_key = key;
        self.aspect = ws.texture_aspect(set);
        let mut decals = HashMap::new();
        let mut layers = Vec::new();
        ws.project.texture_sets[set].walk(&mut |l, _| layers.push(l.id));
        for layer in layers {
            let Some((number, rgba)) = ws.decal_picture(layer, THUMB_PX) else {
                continue;
            };
            let kept = self.decals.remove(&layer).filter(|(n, _)| *n == number);
            let picture = kept.unwrap_or_else(|| {
                let side = THUMB_PX as usize;
                let image = egui::ColorImage::from_rgba_unmultiplied([side, side], &rgba);
                let name = format!("decal {}", layer.0);
                (number, ctx.load_texture(name, image, Default::default()))
            });
            decals.insert(layer, picture);
        }
        self.decals = decals;
        // (Linked copies show what they are of; the layers in them are no rows of the list.)
        let ts = ws.stack(set);
        let mut wanted = Vec::new();
        ts.walk(&mut |l, _| {
            if cadmium_document::is_linked_id(l.id) {
                return;
            }
            if !l.is_group() {
                wanted.push(Thumbnail::Content(l.id));
            }
            if l.mask.is_some() {
                wanted.push(Thumbnail::Mask(l.id));
            }
        });
        self.thumbs.clear();
        for which in wanted {
            if let Some((texture, _)) = gpu.thumbnail(set, ts, which, THUMB_PX) {
                self.thumbs.insert(which, texture.clone());
            }
        }
    }
}

/// Where a drag at `y` (relative to the list's top) over `rows` would drop: the row index and
/// the zone.
pub fn drop_target(rows: &[LayerEntry], y: f32) -> (usize, DropZone) {
    let target = ((y / ROW_HEIGHT).floor().max(0.0) as usize).min(rows.len());
    if target >= rows.len() {
        return (target, DropZone::Bottom);
    }
    let fraction = (y - target as f32 * ROW_HEIGHT) / ROW_HEIGHT;
    let zone = if rows[target].is_group() && fraction > 0.3 && fraction < 0.7 {
        DropZone::Into
    } else if fraction < 0.5 {
        DropZone::Above
    } else {
        DropZone::Below
    };
    (target, zone)
}

/// The least height of the layer list, and what it leaves the selected layer's properties.
const MIN_LIST: f32 = 80.0;
const MIN_PROPERTIES: f32 = 150.0;

impl Shell {
    /// What can be put on the model as a decal.
    pub fn decal_menu(&mut self, ui: &mut egui::Ui) {
        for (label, action) in [
            ("Text", cadmium_core::keymap::Action::AddTextDecal),
            (
                "Image or SVG file\u{2026}",
                cadmium_core::keymap::Action::AddDecal,
            ),
        ] {
            let mut button = egui::Button::new(label);
            if let Some(key) = self.session.settings.keymap.text(action) {
                button = button.shortcut_text(key);
            }
            if ui.add(button).clicked() {
                self.action(action);
                ui.close();
            }
        }
    }

    /// The procedural graphs a new layer can be of: the project's, a new one, the ready-made ones.
    pub fn pattern_menu(&mut self, ui: &mut egui::Ui) {
        use cadmium_core::graphs;
        let Some(ws) = &mut self.session.ws else {
            ui.label("Open a project first.");
            return;
        };
        let own: Vec<cadmium_graph::Graph> = ws
            .project
            .graphs
            .iter()
            .filter(|g| !graphs::is_mask(g))
            .cloned()
            .collect();
        let mut chosen = None;
        let mut edit = false;
        if ui.button("New graph\u{2026}").clicked() {
            let name = ws.free_graph_name("Graph");
            chosen = Some(crate::graph_rows::first(false, &name));
            edit = true;
        }
        if !own.is_empty() {
            ui.menu_button("In this project", |ui| {
                egui::ScrollArea::vertical()
                    .max_height(360.0)
                    .show(ui, |ui| {
                        for g in &own {
                            if ui.button(&g.name).clicked() {
                                chosen = Some(g.clone());
                            }
                        }
                    });
            });
        }
        ui.separator();
        let mut groups: Vec<&str> = Vec::new();
        for p in graphs::presets() {
            if !graphs::is_mask(&p.graph) && !groups.contains(&p.graph.group.as_str()) {
                groups.push(&p.graph.group);
            }
        }
        for group in groups {
            ui.menu_button(group, |ui| {
                for p in graphs::presets() {
                    let g = &p.graph;
                    if g.group == group
                        && !graphs::is_mask(g)
                        && ui.button(&g.name).on_hover_text(&g.info).clicked()
                    {
                        chosen = Some(g.clone());
                    }
                }
            });
        }
        let Some(graph) = chosen else { return };
        ui.close();
        let added = ws.add_graph_layer(&graph, None);
        match added {
            Ok(layer) if edit => {
                let set = &ws.project.texture_sets[ws.active_set];
                let used = set
                    .layer(layer)
                    .and_then(|l| crate::graph_rows::used(l, None));
                if let Some(u) = used {
                    self.graph.show(u.graph);
                }
            }
            Ok(_) => {}
            Err(e) => self.session.notify(cadmium_core::session::Level::Error, e),
        }
    }

    /// The Layers panel: the toolbar, the layer list and the selected layer's properties.
    pub fn layers_panel(&mut self, ui: &mut egui::Ui) {
        if self.session.ws.is_none() {
            self.no_project(ui, icons::STACK, "No layers", "Open a project first.");
            return;
        }
        self.layers.refresh_thumbnails(&mut self.session, ui.ctx());
        let set = {
            let ws = self.session.ws.as_ref().expect("checked above");
            ws.project.texture_sets[ws.active_set]
                .material
                .to_uppercase()
        };
        // The buttons first, from the right: the title takes what is left (a long material name
        // pushed them out of the panel).
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                let icon = egui::RichText::new(icons::STICKER).size(15.0);
                ui.menu_button(icon, |ui| self.decal_menu(ui))
                    .response
                    .on_hover_text("New decal");
                let icon = egui::RichText::new(icons::TREE).size(15.0);
                ui.menu_button(icon, |ui| self.pattern_menu(ui))
                    .response
                    .on_hover_text("New procedural layer");
                for (icon, tip, kind) in [
                    (icons::FOLDER_PLUS, "New group", "group"),
                    (icons::SLIDERS, "New filter layer", "filter"),
                    (icons::PAINT_BUCKET, "New fill layer", "fill"),
                    (icons::PLUS, "New paint layer", "paint"),
                ] {
                    if ui
                        .add(egui::Button::new(egui::RichText::new(icon).size(15.0)).frame(false))
                        .on_hover_text(tip)
                        .clicked()
                    {
                        self.add_layer(kind);
                    }
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!("LAYERS \u{b7} {set}"))
                                .size(theme::SMALL_FONT_SIZE)
                                .strong()
                                .color(theme::TEXT_WEAK),
                        )
                        .truncate(),
                    );
                });
            });
        });
        // A panel too short for both scrolls as a whole: the properties were out of reach there.
        if ui.available_height() < MIN_LIST + MIN_PROPERTIES {
            egui::ScrollArea::vertical()
                .id_salt("layers-short")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_max_width(ui.available_width() - 6.0);
                    let rows = self.layers.rows.len().clamp(1, 6) as f32;
                    let (list, _) = ui.allocate_exact_size(
                        egui::vec2(ui.available_width(), rows * ROW_HEIGHT + 4.0),
                        egui::Sense::hover(),
                    );
                    let mut list = ui.new_child(egui::UiBuilder::new().max_rect(list));
                    self.layer_rows(&mut list);
                    self.layer_properties(ui);
                });
            return;
        }
        // The list leaves the properties below it room, however short the panel is.
        let most = (ui.available_height() - MIN_PROPERTIES).max(MIN_LIST);
        let list_height = self.layer_list_height.clamp(MIN_LIST, most.min(1200.0));
        let (list_rect, _) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), list_height),
            egui::Sense::hover(),
        );
        let mut list_ui = ui.new_child(egui::UiBuilder::new().max_rect(list_rect));
        self.layer_rows(&mut list_ui);

        // The splitter between the list and the properties.
        let (split, r) =
            ui.allocate_exact_size(egui::vec2(ui.available_width(), 6.0), egui::Sense::drag());
        ui.painter().hline(
            split.x_range(),
            split.center().y,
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
            self.layer_list_height = (list_height + r.drag_delta().y).clamp(MIN_LIST, 1200.0);
        }

        egui::ScrollArea::vertical()
            .id_salt("layer-props")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_max_width(ui.available_width() - 6.0);
                self.layer_properties(ui);
            });
    }

    fn layer_properties(&mut self, ui: &mut egui::Ui) {
        let rows = self.panels.build_layer(&self.session).rows;
        let events = self.forms.show(ui, "layer", &rows);
        self.apply_form("layer", events);
    }

    fn layer_rows(&mut self, ui: &mut egui::Ui) {
        let Some(ws) = &self.session.ws else { return };
        self.layers.rows =
            cadmium_core::layers::rows_in(&ws.project, ws.active_set, &self.layers.collapsed);
        if self.layers.rows.is_empty() {
            ui.add(
                egui::Label::new(
                    egui::RichText::new(
                        "No layers. Add one above, or a material from the Library.",
                    )
                    .color(theme::TEXT_FAINT),
                )
                .wrap(),
            );
            return;
        }
        let active = ws.active_layer;
        let mask_focus = ws.active_effect.is_some();
        let rows = self.layers.rows.clone();
        let also: HashSet<LayerId> = rows
            .iter()
            .map(|r| r.id)
            .filter(|&id| ws.is_selected(id) && active != Some(id))
            .collect();
        // The layers shown alone, and the rows in them.
        let alone: Option<HashSet<LayerId>> = Some(ws.solo_in(ws.active_set))
            .filter(|ids| !ids.is_empty())
            .map(|ids| {
                let set = &ws.project.texture_sets[ws.active_set];
                let within = |r: &&LayerEntry| ids.iter().any(|&a| set.is_within(r.id, a));
                rows.iter().filter(within).map(|r| r.id).collect()
            });
        let menu = RowMenu {
            layers: self.session.layer_clips.0.is_some(),
            mask: self.session.layer_clips.1.is_some(),
            others: ws
                .project
                .texture_sets
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != ws.active_set)
                .map(|(i, s)| (i, s.material.clone()))
                .collect(),
            selected: ws.selected_layers().len(),
        };
        let mut acts: Vec<LayerAct> = Vec::new();
        egui::ScrollArea::vertical()
            .id_salt("layer-list")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // (Rows lie close: where a dragged one lands is counted in their height.)
                ui.spacing_mut().item_spacing.y = 0.0;
                let top = ui.cursor().min.y;
                for row in &rows {
                    let selected = active == Some(row.id);
                    let (rect, response) = ui.allocate_exact_size(
                        egui::vec2(ui.available_width(), ROW_HEIGHT),
                        egui::Sense::click_and_drag(),
                    );
                    let painter = ui.painter_at(rect);
                    let fill = if (selected && !mask_focus) || also.contains(&row.id) {
                        theme::BG_ACTIVE
                    } else if selected {
                        theme::BG_HOVER
                    } else if response.hovered() {
                        theme::BG_WIDGET
                    } else {
                        theme::BG_PANEL
                    };
                    painter.rect_filled(rect.shrink2(egui::vec2(0.0, 1.0)), 3.0, fill);
                    if selected && !mask_focus {
                        painter.rect_filled(
                            egui::Rect::from_min_size(rect.min, egui::vec2(2.0, rect.height())),
                            0.0,
                            theme::ACCENT,
                        );
                    }
                    if let Some(color) = row.color {
                        painter.rect_filled(
                            egui::Rect::from_min_size(
                                rect.min + egui::vec2(3.0, 5.0),
                                egui::vec2(3.0, rect.height() - 10.0),
                            ),
                            1.5,
                            theme::label_color(color),
                        );
                    }
                    // What is not shown (hidden, or because others are shown alone) is faint.
                    let shown = match &alone {
                        Some(ids) => ids.contains(&row.id),
                        None => row.visible,
                    };
                    let ink = if shown {
                        theme::TEXT
                    } else {
                        theme::TEXT_FAINT
                    };
                    let mut x = rect.min.x + 8.0 + row.depth as f32 * 14.0;
                    let mid = rect.center().y;
                    // Fold caret.
                    let mut c = slot(ui, &mut x, mid, 14.0);
                    if row.is_group() {
                        let caret = if row.collapsed {
                            icons::CARET_RIGHT
                        } else {
                            icons::CARET_DOWN
                        };
                        if c.add(egui::Button::new(caret).frame(false)).clicked()
                            && !self.layers.collapsed.remove(&row.id)
                        {
                            self.layers.collapsed.insert(row.id);
                        }
                    }
                    // Visibility.
                    let mut c = slot(ui, &mut x, mid, 22.0);
                    let eye = if row.visible {
                        icons::EYE
                    } else {
                        icons::EYE_SLASH
                    };
                    let color = match &alone {
                        Some(ids) if ids.contains(&row.id) => theme::ACCENT,
                        Some(_) => theme::TEXT_FAINT,
                        None => theme::TEXT,
                    };
                    let eye = egui::RichText::new(eye).size(15.0).color(color);
                    let tip = if row.visible { "Hide" } else { "Show" };
                    if c.add(egui::Button::new(eye).frame(false))
                        .on_hover_text(format!("{tip} (Alt+click: solo)"))
                        .clicked()
                    {
                        acts.push(if ui.input(|i| i.modifiers.alt) {
                            LayerAct::Solo(row.id)
                        } else {
                            LayerAct::ToggleVisible(row.id)
                        });
                    }
                    // Content thumbnail (or the kind's icon).
                    let thumb = egui::Rect::from_min_size(
                        egui::pos2(x, mid - 15.0),
                        egui::vec2(30.0, 30.0),
                    );
                    x += 34.0;
                    painter.rect_filled(thumb, 2.0, theme::BG_DEEP);
                    let decal = (row.kind == LayerKind::Decal)
                        .then(|| self.layers.decals.get(&row.id))
                        .flatten()
                        .map(|(_, t)| t.id());
                    match self.layers.thumbs.get(&Thumbnail::Content(row.id)) {
                        _ if let Some(id) = decal => {
                            painter.image(id, thumb, unit_uv(), egui::Color32::WHITE);
                        }
                        Some(t) => {
                            let id = self.textures.id(t);
                            let (at, uv) = fitted(thumb, self.layers.aspect);
                            painter.image(id, at, uv, egui::Color32::WHITE);
                        }
                        None => {
                            painter.text(
                                thumb.center(),
                                egui::Align2::CENTER_CENTER,
                                kind_icon(row.kind),
                                egui::FontId::proportional(15.0),
                                theme::TEXT_WEAK,
                            );
                        }
                    }
                    // Mask thumbnail: click to edit the mask.
                    if row.has_mask {
                        let mask = egui::Rect::from_min_size(
                            egui::pos2(x, mid - 15.0),
                            egui::vec2(30.0, 30.0),
                        );
                        x += 34.0;
                        painter.rect_filled(mask, 2.0, egui::Color32::BLACK);
                        if let Some(t) = self.layers.thumbs.get(&Thumbnail::Mask(row.id)) {
                            let id = self.textures.id(t);
                            let (at, uv) = fitted(mask, self.layers.aspect);
                            painter.image(id, at, uv, egui::Color32::WHITE);
                        }
                        if selected && mask_focus {
                            painter.rect_stroke(
                                mask,
                                2.0,
                                egui::Stroke::new(2.0, theme::ACCENT),
                                egui::StrokeKind::Outside,
                            );
                        }
                        let r = ui.interact(
                            mask,
                            ui.id().with(("mask", row.id.0)),
                            egui::Sense::click(),
                        );
                        if r.clicked() {
                            acts.push(LayerAct::SelectMask(row.id));
                        }
                    }
                    // Name and subtitle, or the rename field.
                    let locked = row.locked || row.locked_above;
                    let marks = f32::from(u8::from(locked) + u8::from(row.limited)) * 17.0;
                    let text_width = (rect.max.x - x - 46.0 - marks).max(30.0);
                    let renaming = self
                        .layers
                        .renaming
                        .as_ref()
                        .is_some_and(|(id, _)| *id == row.id);
                    if renaming {
                        let field = egui::Rect::from_min_size(
                            egui::pos2(x, mid - 11.0),
                            egui::vec2(text_width, 22.0),
                        );
                        let mut c = ui.new_child(egui::UiBuilder::new().max_rect(field));
                        if let Some((_, name)) = &mut self.layers.renaming {
                            let mut out = egui::TextEdit::singleline(name)
                                .desired_width(text_width)
                                .show(&mut c);
                            let r = out.response.clone();
                            if !r.has_focus() && !r.lost_focus() {
                                // Opening: the whole name is selected, so typing replaces it.
                                r.request_focus();
                                let all = egui::text::CCursorRange::two(
                                    egui::text::CCursor::new(0),
                                    egui::text::CCursor::new(name.chars().count()),
                                );
                                out.state.cursor.set_char_range(Some(all));
                                out.state.store(c.ctx(), r.id);
                            }
                            let cancel = c.input(|i| i.key_pressed(egui::Key::Escape));
                            if cancel {
                                self.layers.renaming = None;
                            } else if r.lost_focus() {
                                acts.push(LayerAct::Rename(row.id, name.clone()));
                            }
                        }
                    } else {
                        // (Cut where the opacity begins: a long name ran over it.)
                        let name = theme::one_line(
                            &painter,
                            &format!("{}  {}", kind_icon(row.kind), row.name),
                            egui::FontId::proportional(theme::FONT_SIZE),
                            ink,
                            text_width,
                        );
                        let at = egui::pos2(x, mid - 8.0 - name.size().y / 2.0);
                        painter.galley(at, name, ink);
                        let subtitle = theme::one_line(
                            &painter,
                            &row.subtitle,
                            egui::FontId::proportional(theme::SMALL_FONT_SIZE),
                            theme::TEXT_FAINT,
                            text_width,
                        );
                        let at = egui::pos2(x, mid + 8.0 - subtitle.size().y / 2.0);
                        painter.galley(at, subtitle, theme::TEXT_FAINT);
                    }
                    // What is particular about it: the parts it is limited to, and its lock.
                    let mut mark_x = rect.max.x - 44.0 - marks;
                    if row.limited {
                        painter.text(
                            egui::pos2(mark_x + 8.0, mid),
                            egui::Align2::CENTER_CENTER,
                            icons::PART,
                            egui::FontId::proportional(13.0),
                            theme::TEXT_WEAK,
                        );
                        mark_x += 17.0;
                    }
                    if locked {
                        let at = egui::Rect::from_center_size(
                            egui::pos2(mark_x + 8.0, mid),
                            egui::vec2(17.0, 24.0),
                        );
                        let mut c = ui.new_child(egui::UiBuilder::new().max_rect(at));
                        let color = if row.locked {
                            theme::TEXT
                        } else {
                            theme::TEXT_FAINT
                        };
                        let lock = egui::RichText::new(icons::LOCK).size(13.0).color(color);
                        let tip = if row.locked {
                            "Unlock"
                        } else {
                            "Its group is locked"
                        };
                        if c.add(egui::Button::new(lock).frame(false))
                            .on_hover_text(tip)
                            .clicked()
                            && row.locked
                        {
                            acts.push(LayerAct::ToggleLock(row.id));
                        }
                    }
                    // Opacity, or a delete button while hovered.
                    if response.hovered() && !selected && !locked && also.is_empty() {
                        let del = egui::Rect::from_min_size(
                            egui::pos2(rect.max.x - 30.0, mid - 12.0),
                            egui::vec2(24.0, 24.0),
                        );
                        let mut c = ui.new_child(egui::UiBuilder::new().max_rect(del));
                        if c.add(egui::Button::new(icons::TRASH).frame(false))
                            .on_hover_text("Delete layer")
                            .clicked()
                        {
                            acts.push(LayerAct::Delete(row.id));
                        }
                    } else {
                        painter.text(
                            egui::pos2(rect.max.x - 8.0, mid),
                            egui::Align2::RIGHT_CENTER,
                            format!("{:.0}%", row.opacity * 100.0),
                            egui::FontId::proportional(theme::SMALL_FONT_SIZE),
                            theme::TEXT_WEAK,
                        );
                    }

                    if response.clicked() {
                        let keys = ui.input(|i| i.modifiers);
                        acts.push(if keys.command {
                            LayerAct::SelectAlso(row.id)
                        } else if keys.shift {
                            LayerAct::SelectTo(row.id)
                        } else {
                            LayerAct::Select(row.id)
                        });
                    }
                    // A quick third click (after clicking elsewhere) still renames.
                    let keys = ui.input(|i| i.modifiers.command || i.modifiers.shift);
                    if (response.double_clicked() || response.triple_clicked()) && !keys && !locked
                    {
                        self.layers.renaming = Some((row.id, row.name.clone()));
                    }
                    if response.drag_started_by(egui::PointerButton::Primary) {
                        self.layers.dragging = Some(row.id);
                    }
                    response.context_menu(|ui| {
                        let many = menu.selected > 1 && (selected || also.contains(&row.id));
                        match menu.show(ui, row, many) {
                            Some(MenuPick::Rename) => {
                                self.layers.renaming = Some((row.id, row.name.clone()));
                            }
                            Some(MenuPick::Act(act)) => acts.push(act),
                            None => {}
                        }
                    });
                }

                // Dragging a row: show where it would land; drop on release.
                // (Let go elsewhere, or with Escape, it stays where it was.)
                if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    self.layers.dragging = None;
                }
                if let Some(id) = self.layers.dragging {
                    let list = ui.clip_rect().expand(ROW_HEIGHT);
                    let pointer = ui.ctx().pointer_interact_pos();
                    let released = ui.input(|i| i.pointer.primary_released());
                    if let Some(p) = pointer.filter(|p| list.contains(*p)) {
                        let (target, zone) = drop_target(&rows, p.y - top);
                        let left = ui.min_rect().min.x;
                        let right = ui.min_rect().max.x;
                        let y = top + target as f32 * ROW_HEIGHT;
                        match zone {
                            DropZone::Into => {
                                ui.painter().rect_stroke(
                                    egui::Rect::from_min_max(
                                        egui::pos2(left, y),
                                        egui::pos2(right, y + ROW_HEIGHT),
                                    ),
                                    3.0,
                                    egui::Stroke::new(2.0, theme::ACCENT),
                                    egui::StrokeKind::Inside,
                                );
                            }
                            DropZone::Below => {
                                ui.painter().hline(
                                    left..=right,
                                    y + ROW_HEIGHT,
                                    egui::Stroke::new(2.0, theme::ACCENT),
                                );
                            }
                            _ => {
                                ui.painter().hline(
                                    left..=right,
                                    y,
                                    egui::Stroke::new(2.0, theme::ACCENT),
                                );
                            }
                        }
                        if released {
                            acts.push(LayerAct::Drop {
                                layer: id,
                                target,
                                zone,
                            });
                        }
                    }
                    if released {
                        self.layers.dragging = None;
                    }
                }
                // Room below the last row to drop at the bottom.
                ui.allocate_space(egui::vec2(ui.available_width(), ROW_HEIGHT));
            });

        for act in acts {
            if matches!(act, LayerAct::Rename(..)) {
                self.layers.renaming = None;
            }
            self.session.layer_act(act, &self.layers.rows);
        }
    }

    /// Adds a layer of `kind` ("paint", "fill", "filter" or "group") above the selection.
    pub fn add_layer(&mut self, kind: &str) {
        let Some(ws) = &mut self.session.ws else {
            return;
        };
        let result = match kind {
            "group" => ws.add_group(),
            "fill" => ws.add_layer(true),
            "filter" => ws.add_filter_layer(cadmium_document::FilterKind::defaults()[0]),
            _ => ws.add_layer(false),
        };
        if let Err(e) = result {
            self.session.notify(cadmium_core::session::Level::Error, e);
        }
    }
}

/// What the menu of a layer's row needs to know.
struct RowMenu {
    /// Layers, or a mask, have been copied.
    layers: bool,
    mask: bool,
    /// The other Texture Sets: slot and name.
    others: Vec<(usize, String)>,
    /// How many layers are selected.
    selected: usize,
}

enum MenuPick {
    Rename,
    Act(LayerAct),
}

impl RowMenu {
    /// The menu of `row`; `many`: it is for all selected layers.
    fn show(&self, ui: &mut egui::Ui, row: &LayerEntry, many: bool) -> Option<MenuPick> {
        let id = row.id;
        let locked = row.locked || row.locked_above;
        let mut pick = None;
        let mut item = |ui: &mut egui::Ui, label: &str, on: bool, act: LayerAct| {
            if ui.add_enabled(on, egui::Button::new(label)).clicked() {
                pick = Some(MenuPick::Act(act));
                ui.close();
            }
        };
        if many {
            ui.label(
                egui::RichText::new(format!("{} layers", self.selected))
                    .size(theme::SMALL_FONT_SIZE)
                    .color(theme::TEXT_WEAK),
            );
        }
        item(ui, "Cut", !locked, LayerAct::Cut(id));
        item(ui, "Copy", true, LayerAct::Copy(id));
        item(ui, "Paste", self.layers, LayerAct::Paste(id));
        item(
            ui,
            "Paste as linked copy",
            self.layers,
            LayerAct::PasteLinked(id),
        );
        item(ui, "Duplicate", true, LayerAct::Duplicate(id));
        if self.others.is_empty() {
            item(ui, "Linked copy", true, LayerAct::Link(id, None));
        } else {
            ui.menu_button("Linked copy", |ui| {
                item(ui, "Here", true, LayerAct::Link(id, None));
                ui.separator();
                egui::ScrollArea::vertical()
                    .max_height(320.0)
                    .show(ui, |ui| {
                        for (k, name) in &self.others {
                            let to = LayerAct::Link(id, Some(*k));
                            item(ui, &format!("In {name}"), true, to);
                        }
                    });
            });
        }
        if row.link.is_some() && !many {
            item(ui, "Go to the original", true, LayerAct::SelectOriginal(id));
            item(ui, "Unlink", !locked, LayerAct::Unlink(id));
        }
        ui.separator();
        item(ui, "Group", !locked, LayerAct::Group(id));
        if row.is_group() && !many {
            item(ui, "Ungroup", !locked, LayerAct::Ungroup(id));
        }
        item(ui, "Flattened copy", true, LayerAct::Flatten(id));
        item(ui, "Export as images\u{2026}", true, LayerAct::Export(id));
        ui.separator();
        item(ui, "Solo", true, LayerAct::Solo(id));
        let lock = if row.locked { "Unlock" } else { "Lock" };
        item(ui, lock, true, LayerAct::ToggleLock(id));
        ui.menu_button("Color", |ui| {
            item(ui, "None", true, LayerAct::Color(id, None));
            for c in LabelColor::ALL {
                ui.horizontal(|ui| {
                    let (dot, _) =
                        ui.allocate_exact_size(egui::vec2(10.0, 18.0), egui::Sense::hover());
                    ui.painter()
                        .circle_filled(dot.center(), 5.0, theme::label_color(c));
                    item(ui, c.label(), true, LayerAct::Color(id, Some(c)));
                });
            }
        });
        ui.separator();
        let bare = !row.has_mask && !locked;
        if !many {
            item(
                ui,
                "Add white mask (show all)",
                bare,
                LayerAct::AddMask(id, MaskBase::White),
            );
            item(
                ui,
                "Add black mask (hide all)",
                bare,
                LayerAct::AddMask(id, MaskBase::Black),
            );
            ui.add_enabled_ui(!locked, |ui| {
                ui.menu_button("Apply smart mask", |ui| {
                    for (k, m) in cadmium_core::library::smart_masks().iter().enumerate() {
                        item(ui, m.name, true, LayerAct::SmartMask(id, k));
                    }
                });
            });
            // (A linked copy without a mask of its own has the original's.)
            let masked = row.has_mask || row.link.is_some();
            item(ui, "Copy mask", masked, LayerAct::CopyMask(id));
        }
        item(
            ui,
            "Paste mask",
            self.mask && !locked,
            LayerAct::PasteMask(id),
        );
        if !many {
            item(
                ui,
                "Remove mask",
                row.has_mask && !locked,
                LayerAct::RemoveMask(id),
            );
        }
        ui.separator();
        if !many
            && ui
                .add_enabled(!locked, egui::Button::new("Rename"))
                .clicked()
        {
            pick = Some(MenuPick::Rename);
            ui.close();
            return pick;
        }
        let mut delete = |ui: &mut egui::Ui| {
            if ui
                .add_enabled(!locked, egui::Button::new("Delete"))
                .clicked()
            {
                pick = Some(MenuPick::Act(LayerAct::Delete(id)));
                ui.close();
            }
        };
        delete(ui);
        pick
    }
}

/// A child `ui` for a `w` wide column of a row at `x` (advanced past it).
fn slot(ui: &mut egui::Ui, x: &mut f32, mid: f32, w: f32) -> egui::Ui {
    let r = egui::Rect::from_min_size(egui::pos2(*x, mid - 13.0), egui::vec2(w, 26.0));
    *x += w + 4.0;
    ui.new_child(
        egui::UiBuilder::new()
            .max_rect(r)
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
    )
}

/// Where the thumbnail of a texture `aspect` times as wide as high goes in `rect`, in its middle, and
/// the part of the thumbnail it fills.
fn fitted(rect: egui::Rect, aspect: f32) -> (egui::Rect, egui::Rect) {
    let part = egui::vec2(
        aspect.clamp(0.05, 1.0),
        (1.0 / aspect.max(1e-3)).clamp(0.05, 1.0),
    );
    (
        egui::Rect::from_center_size(rect.center(), rect.size() * part),
        egui::Rect::from_min_size(egui::Pos2::ZERO, part),
    )
}

fn unit_uv() -> egui::Rect {
    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: u64, kind: LayerKind) -> LayerEntry {
        LayerEntry {
            id: LayerId(id),
            parent: None,
            index: 0,
            depth: 0,
            name: String::new(),
            subtitle: String::new(),
            kind,
            visible: true,
            opacity: 1.0,
            has_mask: false,
            collapsed: false,
            locked: false,
            locked_above: false,
            color: None,
            limited: false,
            link: None,
        }
    }

    #[test]
    fn drags_drop_above_below_into_groups_and_at_the_bottom() {
        let rows = [entry(1, LayerKind::Paint), entry(2, LayerKind::Group)];
        assert_eq!(drop_target(&rows, 5.0), (0, DropZone::Above));
        assert_eq!(drop_target(&rows, ROW_HEIGHT * 0.8), (0, DropZone::Below));
        assert_eq!(drop_target(&rows, ROW_HEIGHT * 1.5), (1, DropZone::Into));
        assert_eq!(drop_target(&rows, ROW_HEIGHT * 1.1), (1, DropZone::Above));
        assert_eq!(drop_target(&rows, ROW_HEIGHT * 3.0), (2, DropZone::Bottom));
        assert_eq!(drop_target(&rows, -10.0), (0, DropZone::Above));
    }
}
