//! Draws [`FormRow`]s with egui and reports what changed as [`FormEvent`]s. Labelled rows put
//! a fixed-width label left of their editor so a panel's editors line up.

use crate::form::{FormEvent, FormRow, Picture, RowKind, linear_of};
use crate::theme;
use egui::{Color32, RichText, Sense, Ui, vec2};
use std::collections::{BTreeMap, HashMap};

/// Textures of the pictures shown, and the text being typed into text fields.
#[derive(Default)]
pub struct FormUi {
    textures: HashMap<u64, (egui::TextureHandle, u64)>,
    /// Text typed into a field that has not been confirmed yet, by field: the text, and what
    /// the field showed when typing began.
    typing: HashMap<egui::Id, (String, String)>,
    /// The form a colour is being picked in (dragged in its picker), until the mouse is let go.
    picking: Option<String>,
    /// The next field of several lines is to have the keyboard.
    pub text_wanted: bool,
    /// The sections the user folded (true) or opened (false), by form and title; the others are
    /// as their form has them. Kept in the settings.
    pub folds: BTreeMap<String, bool>,
    frame: u64,
}

impl std::fmt::Debug for FormUi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FormUi")
            .field("textures", &self.textures.len())
            .finish_non_exhaustive()
    }
}

/// The forms whose sections can be folded: the panels', which are long. (The windows' are not.)
const FOLDING: [&str; 7] = ["brush", "layer", "bake", "set", "uv", "library", "brushes"];

/// What a section's fold is kept by. (A name after a middle dot in its title is not part of it.)
fn fold_key(form: &str, title: &str) -> String {
    let title = title.split(" \u{b7} ").next().unwrap_or(title);
    format!("{form}/{}", title.to_lowercase())
}

/// Frames a picture's texture is kept after it was last shown.
const KEEP_FRAMES: u64 = 120;

impl FormUi {
    /// Call once per frame: drops the textures of pictures no longer shown.
    pub fn end_frame(&mut self) {
        self.frame += 1;
        let frame = self.frame;
        self.textures
            .retain(|_, (_, used)| frame.saturating_sub(*used) < KEEP_FRAMES);
    }

    /// The texture of `picture` (none for an empty picture).
    pub fn texture(&mut self, ctx: &egui::Context, picture: &Picture) -> Option<egui::TextureId> {
        let data = picture.data()?;
        let frame = self.frame;
        let entry = self.textures.entry(data.id).or_insert_with(|| {
            let image = egui::ColorImage::from_rgba_unmultiplied(
                [data.width as usize, data.height as usize],
                &data.rgba,
            );
            let handle =
                ctx.load_texture(format!("picture-{}", data.id), image, Default::default());
            (handle, frame)
        });
        entry.1 = frame;
        Some(entry.0.id())
    }

    /// Draws `rows` of the panel `form` and returns what the user changed.
    pub fn show(&mut self, ui: &mut Ui, form: &str, rows: &[FormRow]) -> Vec<FormEvent> {
        let mut out = Vec::new();
        // A colour picked in this form: the pick is over once no mouse button is down.
        if self.picking.as_deref() == Some(form) && !ui.input(|i| i.pointer.any_down()) {
            self.picking = None;
            out.push(FormEvent::Released);
        }
        let folding = FOLDING.contains(&form);
        let mut hidden = false;
        for (k, row) in rows.iter().enumerate() {
            if row.kind == RowKind::Section {
                hidden = false;
                // (A title with nothing under it has nothing to fold.)
                let holds = rows.get(k + 1).is_some_and(|r| r.kind != RowKind::Section);
                if folding && holds {
                    hidden = self.section(ui, form, row);
                    continue;
                }
            } else if hidden {
                continue;
            }
            ui.push_id((form, &row.id, row.kind as u8, &row.label), |ui| {
                if row.indent > 0 {
                    ui.horizontal(|ui| {
                        ui.add_space(12.0 * row.indent as f32);
                        ui.vertical(|ui| self.row(ui, form, row, &mut out));
                    });
                } else {
                    self.row(ui, form, row, &mut out);
                }
            });
        }
        out
    }

    /// The title of a section that can be folded, with what is set in it while it is; returns
    /// whether it is folded. The whole line is clicked.
    fn section(&mut self, ui: &mut Ui, form: &str, row: &FormRow) -> bool {
        let key = fold_key(form, &row.label);
        let mut folded = self.folds.get(&key).copied().unwrap_or(row.folded);
        ui.add_space(6.0);
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 20.0), Sense::hover());
        let r = ui.interact(rect, ui.id().with(("section", &key)), Sense::click());
        r.widget_info(|| {
            egui::WidgetInfo::selected(
                egui::WidgetType::CollapsingHeader,
                true,
                !folded,
                &row.label,
            )
        });
        if r.clicked() {
            folded = !folded;
            if folded == row.folded {
                self.folds.remove(&key);
            } else {
                self.folds.insert(key, folded);
            }
        }
        let painter = ui.painter();
        let color = if r.hovered() || r.has_focus() {
            theme::TEXT
        } else {
            theme::TEXT_WEAK
        };
        if r.has_focus() {
            let stroke = egui::Stroke::new(1.0, theme::ACCENT_DIM);
            painter.rect_stroke(rect, 3.0, stroke, egui::StrokeKind::Inside);
        }
        let font = egui::FontId::proportional(theme::SMALL_FONT_SIZE);
        let caret = if folded {
            theme::icons::CARET_RIGHT
        } else {
            theme::icons::CARET_DOWN
        };
        let left = egui::pos2(rect.min.x + 5.0, rect.center().y);
        painter.text(
            left,
            egui::Align2::CENTER_CENTER,
            caret,
            font.clone(),
            color,
        );
        let room = rect.width() - 16.0;
        let title = theme::one_line(painter, &row.label, font.clone(), color, room);
        let used = title.size().x;
        let at = egui::pos2(rect.min.x + 14.0, rect.center().y - title.size().y * 0.5);
        painter.galley(at, title, color);
        if folded && !row.text.is_empty() && room - used > 40.0 {
            let faint = theme::TEXT_FAINT;
            let now = theme::one_line(painter, &row.text, font, faint, room - used - 12.0);
            let at = egui::pos2(
                rect.max.x - now.size().x - 2.0,
                rect.center().y - now.size().y * 0.5,
            );
            painter.galley(at, now, faint);
        }
        r.on_hover_cursor(egui::CursorIcon::PointingHand);
        folded
    }

    fn row(&mut self, ui: &mut Ui, form: &str, row: &FormRow, out: &mut Vec<FormEvent>) {
        let id = row.id.clone();
        match row.kind {
            RowKind::Section => {
                ui.add_space(8.0);
                // (One line: a title with a long name in it took four.)
                ui.add(
                    egui::Label::new(
                        RichText::new(&row.label)
                            .size(theme::SMALL_FONT_SIZE)
                            .strong()
                            .color(theme::TEXT_WEAK),
                    )
                    .truncate(),
                );
                ui.add_space(2.0);
            }
            RowKind::Hint => {
                ui.add(
                    egui::Label::new(
                        RichText::new(&row.text)
                            .size(theme::SMALL_FONT_SIZE)
                            .color(theme::TEXT_FAINT),
                    )
                    .wrap(),
                );
            }
            RowKind::Info => {
                labelled(ui, &row.label, |ui| {
                    ui.add(
                        egui::Label::new(RichText::new(&row.text).color(theme::TEXT_WEAK)).wrap(),
                    );
                });
            }
            RowKind::Slider => {
                let mut events = Vec::new();
                let toggled = labelled_toggle(ui, row, |ui| {
                    let mut v = row.value;
                    let text_width = 58.0;
                    let spacing = ui.spacing().item_spacing.x * 2.0 + 4.0;
                    let width = (ui.available_width() - text_width - spacing).max(40.0);
                    ui.spacing_mut().slider_width = width;
                    let r = ui.add_enabled(
                        row.enabled,
                        egui::Slider::new(&mut v, row.minimum..=row.maximum).show_value(false),
                    );
                    if r.changed() {
                        events.push(FormEvent::Edit(id.clone(), v));
                    }
                    // A drag ends its undo step when it is let go; a click or a key press on the
                    // slider is a step by itself.
                    let stepped = r.changed() && !r.dragged() && !r.is_pointer_button_down_on();
                    if r.drag_stopped() || (r.clicked() && !r.dragged()) || stepped {
                        events.push(FormEvent::Released);
                    }
                    ui.add_sized(
                        [text_width, theme::ROW_HEIGHT],
                        egui::Label::new(RichText::new(&row.text).color(theme::TEXT_WEAK))
                            .truncate(),
                    );
                });
                if toggled {
                    out.push(FormEvent::Act(id.clone(), -1));
                }
                out.extend(events);
            }
            RowKind::Check => {
                labelled(ui, &row.label, |ui| {
                    if check_box(ui, row.enabled, row.checked, &row.text).clicked() {
                        out.push(FormEvent::Act(id.clone(), -1));
                    }
                });
            }
            RowKind::Dropdown => {
                labelled(ui, &row.label, |ui| {
                    let current = row
                        .options
                        .get(row.index.max(0) as usize)
                        .cloned()
                        .unwrap_or_default();
                    ui.add_enabled_ui(row.enabled, |ui| {
                        egui::ComboBox::from_id_salt((form, &row.id))
                            .selected_text(current)
                            .width(ui.available_width().max(60.0))
                            .height(360.0)
                            .show_ui(ui, |ui| {
                                for (i, option) in row.options.iter().enumerate() {
                                    if ui.selectable_label(i as i32 == row.index, option).clicked()
                                    {
                                        out.push(FormEvent::Act(id.clone(), i as i32));
                                    }
                                }
                            });
                    });
                });
            }
            RowKind::Text if row.live => {
                labelled(ui, &row.label, |ui| {
                    let mut text = row.text.clone();
                    let r = ui.add_enabled(
                        row.enabled,
                        egui::TextEdit::singleline(&mut text).desired_width(ui.available_width()),
                    );
                    if r.changed() {
                        out.push(FormEvent::Text(id.clone(), text));
                    }
                });
            }
            RowKind::Text => {
                labelled(ui, &row.label, |ui| {
                    let key = ui.id().with("text");
                    if let Some(t) =
                        self.text_field(ui, key, &row.text, row.enabled, ui.available_width())
                    {
                        out.push(FormEvent::Text(id.clone(), t));
                    }
                });
            }
            RowKind::Lines => {
                // What is typed stays in the field while it has the keyboard, also while it
                // cannot be shown (an empty text).
                let key = ui.id().with(&id);
                let wanted = std::mem::take(&mut self.text_wanted);
                if wanted {
                    ui.memory_mut(|m| m.request_focus(key));
                }
                let focused = ui.memory(|m| m.has_focus(key));
                let mut text = match self.typing.remove(&key) {
                    Some((text, _)) if focused => text,
                    _ => row.text.clone(),
                };
                let r = ui.add_enabled(
                    row.enabled,
                    egui::TextEdit::multiline(&mut text)
                        .id(key)
                        .desired_rows(2)
                        .desired_width(ui.available_width()),
                );
                if wanted {
                    // All of it is chosen: what is typed takes its place.
                    let mut state = egui::TextEdit::load_state(ui.ctx(), key).unwrap_or_default();
                    let all = egui::text::CCursorRange::two(
                        egui::text::CCursor::new(0),
                        egui::text::CCursor::new(text.chars().count()),
                    );
                    state.cursor.set_char_range(Some(all));
                    state.store(ui.ctx(), key);
                    r.scroll_to_me(None);
                }
                if r.changed() {
                    out.push(FormEvent::Text(id.clone(), text.clone()));
                }
                if r.lost_focus() {
                    out.push(FormEvent::Released);
                } else if ui.memory(|m| m.has_focus(key)) {
                    self.typing.insert(key, (text, String::new()));
                }
            }
            RowKind::Color => {
                let mut events = Vec::new();
                let toggled = labelled_toggle(ui, row, |ui| {
                    let mut c = row.color;
                    let r = ui.add_enabled_ui(row.enabled, |ui| ui.color_edit_button_srgb(&mut c));
                    if r.inner.changed() {
                        events.push(FormEvent::Color(id.clone(), linear_of(c)));
                        // Dragging in the picker is one undo step, ended when the mouse is
                        // let go (see `show`).
                        self.picking = Some(form.to_owned());
                    }
                    let key = ui.id().with("hex");
                    if let Some(t) =
                        self.text_field(ui, key, &row.text, row.enabled, ui.available_width())
                    {
                        // (A colour is one however it is given; what is none may be said so.)
                        events.push(match cadmium_core::colors::parse_hex(&t) {
                            Some(c) => FormEvent::Color(id.clone(), c),
                            None => FormEvent::Text(id.clone(), t),
                        });
                        events.push(FormEvent::Released);
                    }
                });
                if toggled {
                    out.push(FormEvent::Act(id.clone(), -1));
                }
                out.extend(events);
            }
            RowKind::Buttons => {
                // The indent stands outside what wraps: buttons that do not fit beside each
                // other go below the first one, in the editors' column (they went back to the
                // panel's left edge).
                ui.horizontal_top(|ui| {
                    if !row.label.is_empty() {
                        ui.add_space(label_width(ui) + ui.spacing().item_spacing.x);
                    }
                    ui.horizontal_wrapped(|ui| {
                        for (i, label) in row.options.iter().enumerate() {
                            let button = if row.primary && i == 0 {
                                let text = RichText::new(label).color(theme::BG_DEEP).strong();
                                egui::Button::new(text).fill(theme::ACCENT)
                            } else {
                                egui::Button::new(label)
                            };
                            if ui.add_enabled(row.enabled, button).clicked() {
                                out.push(FormEvent::Act(id.clone(), i as i32));
                            }
                        }
                    });
                });
            }
            RowKind::Segmented => {
                labelled(ui, &row.label, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        for (i, label) in row.options.iter().enumerate() {
                            let on = i as i32 == row.index;
                            if ui
                                .add_enabled(row.enabled, egui::Button::selectable(on, label))
                                .clicked()
                            {
                                out.push(FormEvent::Act(id.clone(), i as i32));
                            }
                        }
                    });
                });
            }
            RowKind::Images => {
                let cell = 40.0;
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
                    for (i, picture) in row.images.iter().enumerate() {
                        let texture = self.texture(ui.ctx(), picture);
                        let (rect, r) = ui.allocate_exact_size(vec2(cell, cell), Sense::click());
                        let selected = i as i32 == row.index;
                        let painter = ui.painter();
                        painter.rect_filled(rect, 3.0, theme::BG_DEEP);
                        match texture {
                            Some(t) => {
                                painter.image(
                                    t,
                                    rect.shrink(3.0),
                                    egui::Rect::from_min_max(
                                        egui::pos2(0.0, 0.0),
                                        egui::pos2(1.0, 1.0),
                                    ),
                                    Color32::WHITE,
                                );
                            }
                            None => {
                                painter.text(
                                    rect.center(),
                                    egui::Align2::CENTER_CENTER,
                                    "\u{2014}",
                                    egui::FontId::proportional(14.0),
                                    theme::TEXT_FAINT,
                                );
                            }
                        }
                        let stroke = if selected {
                            egui::Stroke::new(2.0, theme::ACCENT)
                        } else if r.hovered() {
                            egui::Stroke::new(1.0, theme::ACCENT_DIM)
                        } else {
                            egui::Stroke::new(1.0, theme::BORDER)
                        };
                        painter.rect_stroke(rect, 3.0, stroke, egui::StrokeKind::Inside);
                        if r.clicked() {
                            out.push(FormEvent::Act(id.clone(), i as i32));
                        }
                    }
                });
            }
            RowKind::Tiles => self.tiles(ui, row, out),
            RowKind::Wide => {
                let width = ui.available_width();
                let (w, h) = row
                    .image
                    .data()
                    .map_or((3.0, 1.0), |d| (d.width as f32, d.height as f32));
                let (rect, _) = ui.allocate_exact_size(vec2(width, width * h / w), Sense::hover());
                ui.painter().rect_filled(rect, 3.0, theme::BG_DEEP);
                if let Some(t) = self.texture(ui.ctx(), &row.image) {
                    ui.painter().image(t, rect, WHOLE, Color32::WHITE);
                }
            }
            RowKind::Stamp => {
                ui.horizontal(|ui| {
                    let size = 64.0;
                    let (rect, _) = ui.allocate_exact_size(vec2(size, size), Sense::hover());
                    let shown = row.image.data().is_some();
                    let behind = if shown {
                        Color32::BLACK
                    } else {
                        theme::BG_DEEP
                    };
                    ui.painter().rect_filled(rect, 3.0, behind);
                    if let Some(t) = self.texture(ui.ctx(), &row.image) {
                        ui.painter().image(
                            t,
                            rect,
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    }
                    ui.vertical(|ui| {
                        ui.label(RichText::new(&row.label).strong());
                        ui.add(
                            egui::Label::new(
                                RichText::new(&row.text)
                                    .size(theme::SMALL_FONT_SIZE)
                                    .color(theme::TEXT_WEAK),
                            )
                            .wrap(),
                        );
                    });
                });
            }
            RowKind::Item => {
                let frame = egui::Frame::new()
                    .fill(if row.checked {
                        theme::BG_ACTIVE
                    } else {
                        theme::BG_WIDGET
                    })
                    .corner_radius(theme::RADIUS)
                    .inner_margin(egui::Margin::symmetric(6, 4));
                // The pointer is on one of the item's buttons (a click there is the button's).
                let mut on_button = false;
                let r = frame.show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        let [r, g, b] = row.color;
                        let high = if row.text.is_empty() { 20.0 } else { 28.0 };
                        let (tag, _) = ui.allocate_exact_size(vec2(4.0, high), Sense::hover());
                        ui.painter()
                            .rect_filled(tag, 2.0, Color32::from_rgb(r, g, b));
                        // The room the buttons take, so the name and detail get the rest.
                        let font = egui::TextStyle::Button.resolve(ui.style());
                        let padding = ui.spacing().button_padding.x * 2.0;
                        let gap = ui.spacing().item_spacing.x;
                        let buttons_width: f32 = row
                            .options
                            .iter()
                            .map(|label| {
                                let text = ui.painter().layout_no_wrap(
                                    label.clone(),
                                    font.clone(),
                                    Color32::WHITE,
                                );
                                text.size().x + padding + gap
                            })
                            .sum::<f32>()
                            + gap;
                        ui.vertical(|ui| {
                            ui.set_width((ui.available_width() - buttons_width).max(60.0));
                            if row.text.is_empty() {
                                // (In the middle of the buttons' height.)
                                let line = ui.text_style_height(&egui::TextStyle::Body);
                                ui.add_space(((high - line) * 0.5).max(0.0));
                            }
                            ui.add(egui::Label::new(RichText::new(&row.label)).truncate());
                            if !row.text.is_empty() {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&row.text)
                                            .size(theme::SMALL_FONT_SIZE)
                                            .color(theme::TEXT_WEAK),
                                    )
                                    .wrap(),
                                );
                            }
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            for (i, label) in row.options.iter().enumerate().rev() {
                                let b = ui.add_enabled(row.enabled, egui::Button::new(label));
                                on_button |= b.contains_pointer();
                                if b.clicked() {
                                    out.push(FormEvent::Act(id.clone(), i as i32));
                                }
                            }
                        });
                    });
                });
                // A click on the item itself selects it. (Sensing clicks on the frame would put
                // a click area over the buttons drawn before it, and they would never be
                // clicked.)
                if !on_button
                    && r.response.contains_pointer()
                    && ui.input(|i| i.pointer.primary_clicked())
                {
                    out.push(FormEvent::Act(id.clone(), -1));
                }
            }
        }
    }

    /// Tiles in as many columns as fit, each a picture with its name below and a star in its
    /// corner (shown when it is starred, or under the pointer).
    fn tiles(&mut self, ui: &mut Ui, row: &FormRow, out: &mut Vec<FormEvent>) {
        const GAP: f32 = 6.0;
        const NAME: f32 = 17.0;
        let width = ui.available_width();
        let (wide, share) = if row.value > 0.0 {
            (92.0, row.value)
        } else {
            (130.0, 0.36)
        };
        let columns = tile_columns(width, GAP, wide);
        let tile = ((width - GAP * (columns as f32 - 1.0)) / columns as f32).floor();
        let picture = (tile * share).round();
        let tiles: Vec<(usize, &Picture)> = row.images.iter().enumerate().collect();
        ui.spacing_mut().item_spacing.y = GAP;
        for line in tiles.chunks(columns) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = GAP;
                for &(i, image) in line {
                    let (rect, r) =
                        ui.allocate_exact_size(vec2(tile, picture + NAME), Sense::click());
                    if !ui.is_rect_visible(rect) {
                        continue;
                    }
                    let name = row.options.get(i).map_or("", String::as_str);
                    let selected = i as i32 == row.index;
                    let starred = row.marks.get(i).copied().unwrap_or(false);
                    let texture = self.texture(ui.ctx(), image);
                    let painter = ui.painter();
                    let fill = if selected {
                        theme::BG_ACTIVE
                    } else {
                        theme::BG_WIDGET
                    };
                    painter.rect_filled(rect, theme::RADIUS, fill);
                    let shown = egui::Rect::from_min_size(rect.min, vec2(tile, picture));
                    painter.rect_filled(shown.shrink(2.0), 2.0, theme::BG_DEEP);
                    if let Some(t) = texture {
                        painter.image(t, shown.shrink(2.0), WHOLE, Color32::WHITE);
                    }
                    let font = egui::FontId::proportional(theme::SMALL_FONT_SIZE);
                    let color = if selected || r.hovered() {
                        theme::TEXT
                    } else {
                        theme::TEXT_WEAK
                    };
                    let text = theme::one_line(painter, name, font, color, tile - 8.0);
                    painter.galley(
                        egui::pos2(
                            rect.center().x - text.size().x * 0.5,
                            shown.max.y + (NAME - text.size().y) * 0.5 - 1.0,
                        ),
                        text,
                        color,
                    );
                    let border = if selected {
                        egui::Stroke::new(1.5, theme::ACCENT)
                    } else if r.hovered() {
                        egui::Stroke::new(1.0, theme::ACCENT_DIM)
                    } else {
                        egui::Stroke::new(1.0, theme::BORDER)
                    };
                    painter.rect_stroke(rect, theme::RADIUS, border, egui::StrokeKind::Inside);
                    let star = egui::Rect::from_min_size(
                        egui::pos2(rect.max.x - 21.0, rect.min.y + 3.0),
                        vec2(18.0, 18.0),
                    );
                    let can_star = !row.marks.is_empty();
                    let on_star = can_star && r.hover_pos().is_some_and(|p| star.contains(p));
                    if starred || (can_star && r.hovered()) {
                        painter.rect_filled(star, 3.0, theme::BG_DEEP.gamma_multiply(0.8));
                        painter.text(
                            star.center(),
                            egui::Align2::CENTER_CENTER,
                            theme::icons::STAR,
                            egui::FontId::proportional(14.0),
                            match (starred, on_star) {
                                (true, _) => theme::STARRED,
                                (false, true) => theme::TEXT,
                                (false, false) => theme::TEXT_FAINT,
                            },
                        );
                    }
                    if r.clicked() {
                        let on_star =
                            can_star && r.interact_pointer_pos().is_some_and(|p| star.contains(p));
                        let id = if on_star {
                            format!("{}-star", row.id)
                        } else {
                            row.id.clone()
                        };
                        out.push(FormEvent::Act(id, i as i32));
                        // (Clicks are counted wherever they are: the second on a tile may be
                        // the third in a row.)
                        if !on_star && (r.double_clicked() || r.triple_clicked()) {
                            out.push(FormEvent::Act(format!("{}-open", row.id), i as i32));
                        }
                    }
                    r.on_hover_text(if on_star {
                        if starred {
                            "Remove from favorites"
                        } else {
                            "Add to favorites"
                        }
                    } else {
                        name
                    });
                }
            });
        }
    }

    /// A single-line text field showing `current`; returns the text when the user confirms a
    /// change (Enter, or leaving the field). Escape leaves the field without changing anything.
    fn text_field(
        &mut self,
        ui: &mut Ui,
        key: egui::Id,
        current: &str,
        enabled: bool,
        width: f32,
    ) -> Option<String> {
        // Typed text counts only while the field has the keyboard: a field that lost it unseen
        // (its panel was hidden, its window closed) shows the current value again.
        let focused = ui.memory(|m| m.has_focus(key));
        let (mut text, retargeted) = field_text(self.typing.remove(&key), focused, current);
        let r = ui.add_enabled(
            enabled,
            egui::TextEdit::singleline(&mut text)
                .id(key)
                .desired_width(width),
        );
        if ui.memory(|m| m.has_focus(key)) {
            self.typing.insert(key, (text, current.to_owned()));
            return None;
        }
        let cancelled = ui.input(|i| i.key_pressed(egui::Key::Escape));
        (r.lost_focus() && !cancelled && !retargeted && text != current).then_some(text)
    }
}

/// The whole of a texture.
const WHOLE: egui::Rect = egui::Rect {
    min: egui::pos2(0.0, 0.0),
    max: egui::pos2(1.0, 1.0),
};

/// Columns of tiles about `tile` points wide in a panel `width` wide: two at least.
fn tile_columns(width: f32, gap: f32, tile: f32) -> usize {
    (((width + gap) / (tile + gap)) as usize).clamp(2, 12)
}

/// Room a row's leading check box takes from its label.
const TOGGLE_WIDTH: f32 = 24.0;

/// The label column's width in `ui`: [`theme::LABEL_WIDTH`], less in a narrow panel so the
/// editors keep most of the row.
fn label_width(ui: &Ui) -> f32 {
    theme::LABEL_WIDTH.min(ui.available_width() * 0.4).max(64.0)
}

/// What a text field shows: `typed` (the text and the value it was typed over) while the field
/// has the keyboard and still shows that value, otherwise `current`. The flag tells that the
/// field shows something else than when typing began (another layer was selected, the value
/// was undone): what was typed belonged to that, so it is dropped, never applied to this.
fn field_text(typed: Option<(String, String)>, focused: bool, current: &str) -> (String, bool) {
    match typed.filter(|_| focused) {
        Some((text, original)) if original == current => (text, false),
        Some(_) => (current.to_owned(), true),
        None => (current.to_owned(), false),
    }
}

/// A row with `label` in the label column and `editor` beside it.
pub fn labelled(ui: &mut Ui, label: &str, editor: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        ui.set_min_height(theme::ROW_HEIGHT);
        // (An empty label still takes the label column, so editors line up.)
        let width = label_width(ui);
        label_cell(ui, width, RichText::new(label).color(theme::TEXT_WEAK));
        editor(ui);
    });
}

/// [`labelled`] with the row's leading check box (channel rows) when it has one; returns
/// whether that check box was clicked.
fn labelled_toggle(ui: &mut Ui, row: &FormRow, editor: impl FnOnce(&mut Ui)) -> bool {
    let mut toggled = false;
    ui.horizontal(|ui| {
        ui.set_min_height(theme::ROW_HEIGHT);
        let mut width = label_width(ui);
        if row.toggle {
            toggled = check_box(ui, true, row.checked, "").clicked();
            width -= TOGGLE_WIDTH;
        } else if row.under_toggle {
            // (As wide as a check box without a caption.)
            ui.add_space(TOGGLE_WIDTH + 2.0);
            width -= TOGGLE_WIDTH;
        }
        let color = if row.enabled {
            theme::TEXT_WEAK
        } else {
            theme::TEXT_FAINT
        };
        label_cell(ui, width, RichText::new(&row.label).color(color));
        editor(ui);
    });
    toggled
}

/// A check box whose box shows against the panel when it is unchecked (egui's own is filled
/// with the widget colour only, which is close to the panel's).
pub fn check_box(ui: &mut Ui, enabled: bool, checked: bool, text: &str) -> egui::Response {
    ui.scope(|ui| {
        let w = &mut ui.visuals_mut().widgets;
        w.inactive.bg_fill = theme::BG_DEEP;
        w.inactive.bg_stroke = egui::Stroke::new(1.0, theme::CHECK_BORDER);
        w.hovered.bg_fill = theme::BG_DEEP;
        w.hovered.bg_stroke = egui::Stroke::new(1.0, theme::TEXT_WEAK);
        w.active.bg_stroke = egui::Stroke::new(1.0, theme::ACCENT);
        w.noninteractive.bg_fill = theme::BG_PANEL;
        w.noninteractive.bg_stroke = egui::Stroke::new(1.0, theme::BORDER);
        // A caption longer than the row wraps; left to overflow, it would widen the panel's
        // contents and push every row below it past the panel's edge.
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
        let mut on = checked;
        ui.add_enabled(enabled, egui::Checkbox::new(&mut on, text))
    })
    .inner
}

/// A label left-aligned in a cell `width` wide (cut short when longer).
fn label_cell(ui: &mut Ui, width: f32, text: RichText) {
    ui.allocate_ui_with_layout(
        vec2(width, theme::ROW_HEIGHT),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_min_width(width);
            ui.add(egui::Label::new(text).truncate());
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_fill_the_width_they_have() {
        assert_eq!(tile_columns(100.0, 6.0, 130.0), 2);
        assert_eq!(tile_columns(310.0, 6.0, 130.0), 2);
        assert_eq!(tile_columns(420.0, 6.0, 130.0), 3);
        assert_eq!(tile_columns(9000.0, 6.0, 130.0), 12);
        assert_eq!(tile_columns(310.0, 6.0, 92.0), 3);
    }

    /// Clicks and double clicks on tiles, as egui counts them.
    #[test]
    fn tiles_are_chosen_by_a_click_and_opened_by_two() {
        let ctx = egui::Context::default();
        let mut ui_state = FormUi::default();
        let mut form = crate::form::Form::default();
        let tile = |name: &str| (Picture::default(), name.to_owned(), false);
        let three = vec![tile("a"), tile("b"), tile("c")];
        form.tiles("t", three, None).square();
        // One frame of a 300 point wide window at `time`.
        let mut frame = |time: f64, events: Vec<egui::Event>| -> Vec<FormEvent> {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    vec2(300.0, 400.0),
                )),
                time: Some(time),
                events,
                ..Default::default()
            };
            let mut out = Vec::new();
            let mut full = ctx.run_ui(input, |ui| out = ui_state.show(ui, "f", &form.rows));
            full.textures_delta.clear();
            out
        };
        let button = |x: f32, pressed: bool| egui::Event::PointerButton {
            pos: egui::pos2(x, 40.0),
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        let mut click = |time: f64, x: f32| -> Vec<FormEvent> {
            frame(time, vec![egui::Event::PointerMoved(egui::pos2(x, 40.0))]);
            let mut out = frame(time + 0.02, vec![button(x, true)]);
            out.extend(frame(time + 0.04, vec![button(x, false)]));
            out
        };
        let act = |id: &str, i: i32| FormEvent::Act(id.into(), i);
        assert_eq!(click(1.0, 40.0), [act("t", 0)]);
        // Two soon after on the next tile: a third click in a row, which opens it as well.
        assert_eq!(click(1.1, 140.0)[0], act("t", 1));
        let twice = click(1.2, 140.0);
        assert_eq!(twice, [act("t", 1), act("t-open", 1)]);
        // Two slow clicks only choose.
        assert_eq!(click(5.0, 240.0), [act("t", 2)]);
        assert_eq!(click(6.0, 240.0), [act("t", 2)]);
        assert_eq!(click(6.1, 240.0), [act("t", 2), act("t-open", 2)]);
    }

    #[test]
    fn typed_text_belongs_to_the_value_it_was_typed_over() {
        let typed = || Some(("Rust".to_owned(), "Layer 1".to_owned()));
        // Still typing over the same value.
        assert_eq!(field_text(typed(), true, "Layer 1"), ("Rust".into(), false));
        // Another layer was selected under the field: its name shows, and nothing is applied.
        assert_eq!(
            field_text(typed(), true, "Layer 2"),
            ("Layer 2".into(), true)
        );
        // The field lost the keyboard while it was not drawn: the value shows again.
        assert_eq!(
            field_text(typed(), false, "Layer 1"),
            ("Layer 1".into(), false)
        );
        assert_eq!(field_text(None, true, "Layer 1"), ("Layer 1".into(), false));
    }
}
