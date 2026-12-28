//! Plugins in the window: their menu, their panels and tools, the window that manages them, and
//! what they ask the user.

use crate::app::Shell;
use crate::dock::empty_state;
use crate::form::{Form, FormEvent};
use crate::theme::{self, icons};
use cadmium_core::layout::PanelKind;
use cadmium_core::plugins::{Place, PlaceKind, Status};
use cadmium_core::session::{Level, Session};
use cadmium_plugins::Permission;
use cadmium_plugins::rows::Row;
use serde_json::{Value, json};
use std::path::PathBuf;

/// The window that manages plugins.
#[derive(Debug, Default)]
pub struct PluginsWindow {
    pub open: bool,
    /// The plugin whose details are shown.
    chosen: Option<String>,
    /// The plugin the user is asked about before it is turned on.
    agree: Option<String>,
    /// The plugin the user is asked about before it is deleted.
    remove: Option<String>,
    /// A plugin that is being started: its folder, id and name.
    new: Option<(PathBuf, String, String)>,
    note: Option<String>,
}

/// What a plugin's state is called, and in which colour.
fn state_of(s: &Session, id: &str) -> (String, egui::Color32) {
    let Some(p) = s.plugins.get(id) else {
        return (String::new(), theme::TEXT_WEAK);
    };
    match &p.status {
        Status::Off if s.plugins.is_enabled(id) => ("wants more than before".into(), theme::WARN),
        Status::Off => ("off".into(), theme::TEXT_FAINT),
        Status::Unfit(_) => ("cannot run".into(), theme::WARN),
        Status::Starting => ("starting\u{2026}".into(), theme::TEXT_WEAK),
        Status::On if p.trouble.is_some() => ("on, not up to date".into(), theme::WARN),
        Status::On => ("on".into(), theme::SUCCESS),
        Status::Failed(_) => ("failed".into(), theme::ERROR),
    }
}

/// A number as a slider shows it.
fn number_text(v: f64, whole: bool, unit: &str) -> String {
    let text = match whole {
        true => format!("{v:.0}"),
        false if v.abs() >= 100.0 => format!("{v:.1}"),
        false => format!("{v:.3}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned(),
    };
    match unit {
        "" => text,
        unit => format!("{text} {unit}"),
    }
}

/// The rows of a plugin as rows of a form, named by their places.
fn form_of(rows: &[Row]) -> Form {
    let mut f = Form::default();
    for (i, row) in rows.iter().enumerate() {
        let id = i.to_string();
        match row {
            Row::Section(text) => f.section(text),
            Row::Text(text) => f.hint(text),
            Row::Value { label, text } => f.info(label, text),
            Row::Slider {
                label,
                value,
                min,
                max,
                whole,
                log,
                unit,
                info,
                change,
            } => {
                let text = number_text(*value, *whole, unit);
                let (v, range) = (*value as f32, (*min as f32, *max as f32));
                let made = match log {
                    true => f.log_slider(&id, label, v, range, text),
                    false => f.slider(&id, label, v, range, text),
                };
                made.enabled_if(change.is_some());
                if !info.is_empty() {
                    f.hint(info);
                }
            }
            Row::Toggle { label, on, change } => {
                f.check(&id, "", label, *on).enabled_if(change.is_some());
            }
            Row::Choice {
                label,
                choices,
                chosen,
                ..
            } => f.dropdown(&id, label, choices.clone(), *chosen),
            Row::Field { label, text, .. } => {
                f.text(&id, label, text);
            }
            Row::Color { label, color, .. } => {
                let linear = cadmium_core::colors::parse_hex(color).unwrap_or([0.0; 3]);
                f.color(&id, label, linear);
            }
            Row::Buttons(all) => {
                let labels: Vec<&str> = all.iter().map(|(l, _)| l.as_str()).collect();
                f.buttons(&id, &labels, false);
            }
        }
    }
    f
}

/// What `event` changes in `rows`: the row, which of its buttons, and its new value.
fn change_of(rows: &[Row], event: &FormEvent) -> Option<(usize, usize, Option<Value>)> {
    let row = |id: &str| {
        let i: usize = id.parse().ok()?;
        Some((i, rows.get(i)?))
    };
    match event {
        FormEvent::Edit(id, v) => match row(id)? {
            (
                i,
                Row::Slider {
                    min,
                    max,
                    whole,
                    log,
                    ..
                },
            ) => {
                let v = if *log {
                    10f64.powf(f64::from(*v))
                } else {
                    f64::from(*v)
                };
                // (Sliders work in single precision: 0.3 is to be 0.3.)
                let v = (v * 1e6).round() / 1e6;
                let v = if *whole { v.round() } else { v }.clamp(*min, *max);
                Some((i, 0, Some(json!(v))))
            }
            _ => None,
        },
        FormEvent::Text(id, t) => match row(id)? {
            (
                i,
                Row::Slider {
                    min,
                    max,
                    whole,
                    unit,
                    ..
                },
            ) => {
                let t = t
                    .trim()
                    .trim_end_matches(unit.as_str())
                    .trim()
                    .replace(',', ".");
                let v = t.parse::<f64>().ok().filter(|v| v.is_finite())?;
                let v = if *whole { v.round() } else { v };
                Some((i, 0, Some(json!(v.clamp(*min, *max)))))
            }
            (i, Row::Field { .. }) => Some((i, 0, Some(json!(t)))),
            (i, Row::Color { .. }) => {
                let c = cadmium_core::colors::parse_hex(t)?;
                Some((i, 0, Some(json!(cadmium_core::colors::hex_of(c)))))
            }
            _ => None,
        },
        FormEvent::Act(id, n) => match row(id)? {
            (i, Row::Toggle { on, .. }) => Some((i, 0, Some(json!(!on)))),
            (i, Row::Choice { .. }) => Some((i, 0, Some(json!((*n).max(0))))),
            (i, Row::Buttons(_)) => Some((i, (*n).max(0) as usize, None)),
            _ => None,
        },
        FormEvent::Color(id, c) => match row(id)? {
            (i, Row::Color { .. }) => Some((i, 0, Some(json!(cadmium_core::colors::hex_of(*c))))),
            _ => None,
        },
        FormEvent::Released => None,
    }
}

impl Shell {
    /// The Plugins menu: what they add, and managing them.
    pub fn plugins_menu(&mut self, ui: &mut egui::Ui) {
        struct Entry {
            plugin: String,
            action: String,
            info: String,
            key: Option<String>,
            on: bool,
        }
        let s = &self.session;
        let mut groups: Vec<(String, Vec<Entry>)> = Vec::new();
        for (p, a) in s.plugins.actions() {
            let entry = Entry {
                plugin: p.id.clone(),
                action: a.name.clone(),
                info: a.info.clone(),
                key: s.plugin_key(&p.id, &a.name).map(|b| b.text()),
                on: s.ws.is_some() || !a.needs_project,
            };
            match groups.last_mut().filter(|(name, _)| name == p.name()) {
                Some((_, all)) => all.push(entry),
                None => groups.push((p.name().to_owned(), vec![entry])),
            }
        }
        /// The entries whose names start with `at`, those with more parts in submenus.
        fn level(
            ui: &mut egui::Ui,
            entries: &[&Entry],
            at: &str,
            run: &mut Option<(String, String)>,
        ) {
            let mut done: Vec<&str> = Vec::new();
            for e in entries {
                let rest = &e.action[at.len()..];
                if let Some((menu, _)) = rest
                    .split_once('/')
                    .filter(|(m, r)| !m.is_empty() && !r.is_empty())
                {
                    if done.contains(&menu) {
                        continue;
                    }
                    done.push(menu);
                    let inside = format!("{at}{menu}/");
                    let all: Vec<&Entry> = entries
                        .iter()
                        .filter(|e| e.action.starts_with(&inside))
                        .copied()
                        .collect();
                    ui.menu_button(menu, |ui| level(ui, &all, &inside, run));
                    continue;
                }
                let mut button = egui::Button::new(rest);
                if let Some(key) = &e.key {
                    button = button.shortcut_text(key);
                }
                let r = ui.add_enabled(e.on, button);
                let r = if e.info.is_empty() {
                    r
                } else {
                    r.on_hover_text(&e.info)
                };
                if r.clicked() {
                    *run = Some((e.plugin.clone(), e.action.clone()));
                    ui.close();
                }
            }
        }
        let mut run = None;
        for (name, entries) in &groups {
            let entries: Vec<&Entry> = entries.iter().collect();
            if groups.len() > 1 {
                ui.menu_button(name, |ui| level(ui, &entries, "", &mut run));
            } else {
                level(ui, &entries, "", &mut run);
            }
        }
        if !groups.is_empty() {
            ui.separator();
        }
        if ui.button("Plugins panel").clicked() {
            let ctx = ui.ctx().clone();
            self.show_panel(&ctx, PanelKind::Plugins);
            ui.close();
        }
        if ui.button("Manage plugins\u{2026}").clicked() {
            self.plugins.open = true;
            ui.close();
        }
        if let Some((plugin, action)) = run {
            self.session.run_plugin_action(&plugin, &action);
        }
    }

    /// File, Import with a plugin.
    pub fn import_menu(&mut self, ui: &mut egui::Ui) {
        let all: Vec<(String, String, String)> = self
            .session
            .plugins
            .importers()
            .map(|(p, i)| (p.id.clone(), i.name.clone(), i.extensions.join(", ")))
            .collect();
        if all.is_empty() {
            return;
        }
        ui.menu_button("Import with a plugin", |ui| {
            for (plugin, name, extensions) in &all {
                if ui
                    .button(format!("{name} ({extensions})\u{2026}"))
                    .clicked()
                {
                    ui.close();
                    self.session.import_with_plugin(plugin, name, None);
                }
            }
        });
    }

    /// The Plugins panel: the sections plugins add.
    pub fn plugins_panel(&mut self, ui: &mut egui::Ui) {
        let panels: Vec<(String, String, String, String, bool)> = self
            .session
            .plugins
            .panels()
            .map(|(p, x)| {
                (
                    p.id.clone(),
                    p.name().to_owned(),
                    x.name.clone(),
                    x.info.clone(),
                    x.open,
                )
            })
            .collect();
        if panels.is_empty() {
            empty_state(ui, icons::PART, "No plugin panels", "");
            ui.add_space(8.0);
            ui.vertical_centered(|ui| {
                if ui.button("Manage plugins\u{2026}").clicked() {
                    self.plugins.open = true;
                }
            });
            return;
        }
        egui::ScrollArea::vertical()
            .id_salt("plugins")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (id, plugin, name, info, open) in panels {
                    let r = egui::CollapsingHeader::new(&name)
                        .id_salt((&id, &name))
                        .default_open(open)
                        .show(ui, |ui| {
                            if !info.is_empty() {
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(&info)
                                            .size(theme::SMALL_FONT_SIZE)
                                            .color(theme::TEXT_FAINT),
                                    )
                                    .wrap(),
                                );
                            }
                            let kind = PlaceKind::Panel;
                            self.plugin_rows(
                                ui,
                                &id,
                                &Place {
                                    kind,
                                    name: name.clone(),
                                },
                            );
                        });
                    r.header_response
                        .on_hover_text(format!("From the plugin \u{201c}{plugin}\u{201d}"));
                }
            });
    }

    /// The rows a plugin shows in `place`.
    pub fn plugin_rows(&mut self, ui: &mut egui::Ui, id: &str, place: &Place) {
        self.session.look_at_rows(id, place);
        let Some(shown) = self.session.shown_rows(id, place) else {
            return;
        };
        if let Some(e) = &shown.failure {
            ui.horizontal_top(|ui| {
                ui.label(egui::RichText::new(icons::WARNING).color(theme::ERROR));
                ui.add(egui::Label::new(e).wrap());
            });
            return;
        }
        let rows = shown.rows.clone();
        let form = form_of(&rows);
        let events = self
            .forms
            .show(ui, &format!("plugin/{id}/{}", place.name), &form.rows);
        for event in events {
            if event == FormEvent::Released {
                self.session.plugin_row_released();
                continue;
            }
            if let Some((row, button, value)) = change_of(&rows, &event) {
                let changed = self
                    .session
                    .change_plugin_row(id, place, row, button, value);
                if let Err(e) = changed {
                    self.session.notify(Level::Error, e);
                }
            }
        }
    }

    /// The settings of the plugin's tool in use, at the top of Properties. Whether Cadmium's own
    /// follow (it paints with the brush).
    pub fn plugin_tool_rows(&mut self, ui: &mut egui::Ui) -> bool {
        let Some((id, plugin, name, info, brush)) = self.session.plugins.tool().map(|(p, t)| {
            let info = t.info.clone();
            (
                p.id.clone(),
                p.name().to_owned(),
                t.name.clone(),
                info,
                t.brush_cursor,
            )
        }) else {
            return true;
        };
        let mut head = Form::default();
        head.section(&name);
        if !info.is_empty() {
            head.hint(&info);
        }
        head.hint(&format!("A tool of the plugin \u{201c}{plugin}\u{201d}."));
        self.forms.show(ui, "plugin-tool", &head.rows);
        let kind = PlaceKind::Tool;
        self.plugin_rows(ui, &id, &Place { kind, name });
        if brush {
            ui.add_space(4.0);
            ui.separator();
        }
        brush
    }

    /// The buttons of the plugins' tools, below Cadmium's.
    pub fn plugin_tool_buttons(&mut self, ui: &mut egui::Ui) {
        let used = self
            .session
            .plugins
            .tool()
            .map(|(p, t)| (p.id.clone(), t.name.clone()));
        let tools: Vec<(String, String, String, String)> = self
            .session
            .plugins
            .tools()
            .map(|(p, t)| {
                (
                    p.id.clone(),
                    p.name().to_owned(),
                    t.name.clone(),
                    t.symbol.clone(),
                )
            })
            .collect();
        if tools.is_empty() {
            return;
        }
        ui.separator();
        for (id, plugin, name, symbol) in tools {
            let on = used.as_ref().is_some_and(|(i, n)| *i == id && *n == name);
            let tip = format!("{name} ({plugin})");
            if crate::viewport::icon_button(ui, &symbol, &tip, on).clicked() {
                if on {
                    self.session.leave_plugin_tool();
                } else {
                    self.session.use_plugin_tool(&id, &name);
                }
            }
        }
    }

    /// Whether a plugin has a question open, or the user waits for one: the keyboard is not the
    /// project's then.
    pub fn plugin_has_the_user(&self) -> bool {
        self.session.plugins.question.is_some()
            || self.plugins.agree.is_some()
            || self.plugins.remove.is_some()
            || self.plugins.new.is_some()
            || self.session.plugin_working().is_some()
    }

    /// The windows about plugins.
    pub fn plugin_windows(&mut self, ctx: &egui::Context) {
        self.manage_plugins(ctx);
        self.agree_window(ctx);
        self.remove_window(ctx);
        self.new_window(ctx);
        self.plugin_question(ctx);
        self.plugin_waits(ctx);
    }

    /// What a plugin asks.
    fn plugin_question(&mut self, ctx: &egui::Context) {
        let Some(q) = self.session.plugins.question.clone() else {
            return;
        };
        let mut answer = None;
        let mut stop = false;
        let r = egui::Modal::new(egui::Id::new("plugin-question")).show(ctx, |ui| {
            ui.set_width(420.0);
            ui.heading(&q.title);
            ui.add(egui::Label::new(&q.text).wrap());
            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                for (i, label) in q.buttons.iter().enumerate() {
                    if ui.button(label).clicked() {
                        answer = Some(Some(i));
                    }
                }
            });
            if q.again {
                ui.add_space(4.0);
                stop = ui.button("Stop the plugin").clicked();
            }
        });
        if stop {
            self.session.stop_plugin(&q.id);
            return;
        }
        if r.should_close() && answer.is_none() {
            answer = Some(None);
        }
        if let Some(answer) = answer {
            self.session.answer_plugin(answer);
        }
    }

    /// A plugin that takes a while: the project is its until it is done, or stopped.
    fn plugin_waits(&mut self, ctx: &egui::Context) {
        let Some(w) = self.session.plugin_working() else {
            return;
        };
        let mut stop = false;
        egui::Modal::new(egui::Id::new("plugin-works")).show(ctx, |ui| {
            ui.set_width(320.0);
            ui.heading(&w.label);
            ui.horizontal(|ui| {
                ui.spinner();
                let doing = match &self.session.job {
                    Some(job) => format!("{}: {}\u{2026}", w.plugin, job.label),
                    None => format!("{} is working\u{2026}", w.plugin),
                };
                ui.label(doing);
            });
            if let Some(p) = self.session.job.as_ref().and_then(|j| j.progress.as_ref()) {
                ui.add(egui::ProgressBar::new(p.fraction()).desired_height(8.0));
            }
            ui.add_space(8.0);
            stop = ui.button("Stop").clicked();
        });
        if stop {
            self.session.stop_plugin(&w.id);
        }
        ctx.request_repaint_after(std::time::Duration::from_millis(50));
    }

    /// What a plugin may do, before it is turned on.
    fn agree_window(&mut self, ctx: &egui::Context) {
        let Some(id) = self.plugins.agree.clone() else {
            return;
        };
        let Some((name, by, has_code, permissions)) = self.session.plugins.get(&id).and_then(|p| {
            let m = p.manifest()?;
            Some((
                m.name.clone(),
                m.author.clone(),
                m.has_code(),
                m.permissions.clone(),
            ))
        }) else {
            self.plugins.agree = None;
            return;
        };
        let mut answer = None;
        let r = egui::Modal::new(egui::Id::new("plugin-agree")).show(ctx, |ui| {
            ui.set_width(440.0);
            ui.heading(format!("Turn on \u{201c}{name}\u{201d}?"));
            let by = match by.trim() {
                "" => "Its author is not named.".to_owned(),
                by => format!("By {by}. (The plugin says so itself.)"),
            };
            ui.label(egui::RichText::new(by).color(theme::TEXT_WEAK));
            ui.add_space(6.0);
            if !has_code {
                ui.label("It holds materials, graphs or environments, and no code.");
            } else if permissions.is_empty() {
                ui.label("It is a program. It can look at the open project, and change nothing.");
            } else {
                ui.label("It is a program. It can look at the open project, and wants to:");
                for p in &permissions {
                    let (icon, color) = match p {
                        Permission::AllFiles => (icons::WARNING, theme::WARN),
                        _ => (icons::CHECK, theme::TEXT_WEAK),
                    };
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(icon).color(color));
                        ui.label(p.text());
                    });
                }
            }
            if has_code {
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(
                        "It has no access to the internet and starts no other programs.",
                    )
                    .size(theme::SMALL_FONT_SIZE)
                    .color(theme::TEXT_FAINT),
                );
            }
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui.button("Turn on").clicked() {
                    answer = Some(true);
                }
                if ui.button("Cancel").clicked() {
                    answer = Some(false);
                }
            });
        });
        if r.should_close() && answer.is_none() {
            answer = Some(false);
        }
        if let Some(on) = answer {
            self.plugins.agree = None;
            if on {
                self.session.enable_plugin(&id, true);
            }
        }
    }

    fn remove_window(&mut self, ctx: &egui::Context) {
        let Some(id) = self.plugins.remove.clone() else {
            return;
        };
        let name = self
            .session
            .plugins
            .get(&id)
            .map_or_else(|| id.clone(), |p| p.name().to_owned());
        let mut answer = None;
        let r = egui::Modal::new(egui::Id::new("plugin-remove")).show(ctx, |ui| {
            ui.set_width(400.0);
            ui.heading(format!("Delete \u{201c}{name}\u{201d}?"));
            ui.label("Its files are deleted from Cadmium's plugins folder.");
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui.button("Delete").clicked() {
                    answer = Some(true);
                }
                if ui.button("Cancel").clicked() {
                    answer = Some(false);
                }
            });
        });
        if r.should_close() && answer.is_none() {
            answer = Some(false);
        }
        if let Some(yes) = answer {
            self.plugins.remove = None;
            if yes && let Err(e) = self.session.remove_plugin(&id) {
                self.session.notify(Level::Error, e);
            }
        }
    }

    fn new_window(&mut self, ctx: &egui::Context) {
        let Some((folder, id, name)) = &mut self.plugins.new else {
            return;
        };
        let mut answer = None;
        let r = egui::Modal::new(egui::Id::new("plugin-new")).show(ctx, |ui| {
            ui.set_width(440.0);
            ui.heading("New plugin");
            ui.add(egui::Label::new(folder.display().to_string()).wrap());
            crate::form_ui::labelled(ui, "Name", |ui| {
                ui.text_edit_singleline(name);
            });
            crate::form_ui::labelled(ui, "Id", |ui| {
                ui.text_edit_singleline(id);
            });
            ui.label(
                egui::RichText::new("Cannot be changed later. Your name and the plugin's, in small letters: anna.edge-wear")
                    .size(theme::SMALL_FONT_SIZE)
                    .color(theme::TEXT_FAINT),
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui.button("Create").clicked() {
                    answer = Some(true);
                }
                if ui.button("Cancel").clicked() {
                    answer = Some(false);
                }
            });
        });
        if r.should_close() && answer.is_none() {
            answer = Some(false);
        }
        match answer {
            None => {}
            Some(false) => self.plugins.new = None,
            Some(true) => {
                let version = env!("CARGO_PKG_VERSION");
                let about = &cadmium_core::plugins::authors::command_about;
                let made = cadmium_plugins::sdk::new_plugin(
                    folder,
                    id.trim(),
                    name.trim(),
                    version,
                    about,
                )
                .and_then(|()| self.session.link_plugin(folder));
                match made {
                    Ok(id) => {
                        self.plugins.new = None;
                        self.plugins.chosen = Some(id.clone());
                        // (It is the user's own, just made: there is nothing to ask.)
                        self.session.enable_plugin(&id, true);
                        self.session.notify(
                            Level::Success,
                            "Plugin created. It reloads when its files change.",
                        );
                    }
                    Err(e) => self.session.notify(Level::Error, e),
                }
            }
        }
    }

    fn manage_plugins(&mut self, ctx: &egui::Context) {
        if !self.plugins.open {
            return;
        }
        let mut open = true;
        let most = crate::dialogs::window_limit(ctx);
        egui::Window::new("Plugins")
            .open(&mut open)
            .pivot(egui::Align2::CENTER_CENTER)
            .default_pos(ctx.content_rect().center())
            .collapsible(false)
            .resizable(true)
            .default_size(egui::vec2(560.0, 560.0).min(most))
            .max_size(most)
            .show(ctx, |ui| {
                let mut top = Form::default();
                top.buttons(
                    "top",
                    &[
                        "Install\u{2026}",
                        "Add from folder\u{2026}",
                        "New plugin\u{2026}",
                    ],
                    false,
                );
                let mut events = self.forms.show(ui, "plugins", &top.rows);
                if let Some(note) = &self.plugins.note {
                    ui.label(note);
                }
                ui.separator();
                egui::ScrollArea::vertical()
                    .id_salt("plugins-window")
                    .auto_shrink([false, false])
                    .show(ui, |ui| events.extend(self.plugin_list(ui)));
                for event in events {
                    if let FormEvent::Act(id, i) = event {
                        self.plugins_act(&id, i.max(0) as usize);
                    }
                }
            });
        if !open {
            self.plugins.open = false;
        }
    }

    /// The plugins, one with its details.
    fn plugin_list(&mut self, ui: &mut egui::Ui) -> Vec<FormEvent> {
        let ids: Vec<String> = self
            .session
            .plugins
            .list
            .iter()
            .map(|p| p.id.clone())
            .collect();
        if ids.is_empty() {
            empty_state(
                ui,
                icons::PART,
                "No plugins",
                "Install a .cdplugin file, or start from an example with \u{201c}New plugin\u{2026}\u{201d}.",
            );
            return Vec::new();
        }
        let mut events = Vec::new();
        for id in ids {
            let Some(p) = self.session.plugins.get(&id) else {
                continue;
            };
            let version = p
                .manifest()
                .map(|m| m.version.to_string())
                .unwrap_or_default();
            let name = p.name().to_owned();
            let can_run = p.package.is_ok();
            let on = self.session.plugins.is_enabled(&id)
                && self.session.plugins.not_agreed(&id).is_empty();
            let (state, color) = state_of(&self.session, &id);
            let chosen = self.plugins.chosen.as_deref() == Some(&id);
            ui.push_id(("plugin", &id), |ui| {
                ui.horizontal(|ui| {
                    if crate::form_ui::check_box(ui, can_run, on, "").clicked() {
                        events.push(FormEvent::Act(format!("turn/{id}"), i32::from(!on)));
                    }
                    let row = egui::Button::selectable(chosen, format!("{name}  {version}"))
                        .right_text(
                            egui::RichText::new(state)
                                .size(theme::SMALL_FONT_SIZE)
                                .color(color),
                        )
                        .truncate();
                    if ui
                        .add_sized([ui.available_width(), theme::ROW_HEIGHT], row)
                        .clicked()
                    {
                        events.push(FormEvent::Act(format!("choose/{id}"), 0));
                    }
                });
                if chosen {
                    let rows = self.plugin_details(&id).rows;
                    ui.indent("details", |ui| {
                        events.extend(self.forms.show(ui, &format!("plugin-details/{id}"), &rows));
                    });
                    ui.add_space(6.0);
                }
            });
        }
        events
    }

    fn plugin_details(&self, id: &str) -> Form {
        let mut f = Form::default();
        let s = &self.session;
        let Some(p) = s.plugins.get(id) else {
            return f;
        };
        match &p.status {
            Status::Unfit(why) => f.hint(why),
            Status::Failed(e) => f.hint(&format!("Failed to run: {e}")),
            Status::Off if s.plugins.is_enabled(id) => {
                f.hint("This version asks for more permissions. Turn it on to review them.");
            }
            _ => {}
        }
        if let Some(e) = &p.trouble {
            f.hint(&format!("Still running the previous version: {e}"));
        }
        if let Some(m) = p.manifest() {
            if !m.description.is_empty() {
                f.hint(&m.description);
            }
            for (label, text) in [
                ("Author", &m.author),
                ("License", &m.license),
                ("Website", &m.homepage),
            ] {
                if !text.is_empty() {
                    f.info(label, text);
                }
            }
            if !m.requires.is_empty() {
                let all: Vec<String> = m
                    .requires
                    .iter()
                    .map(|(id, v)| format!("{id} {v}"))
                    .collect();
                f.info("Requires", &all.join(", "));
            }
            let may: Vec<&str> = m.permissions.iter().map(|p| p.text()).collect();
            f.info(
                "Permissions",
                &match (m.has_code(), may.is_empty()) {
                    (false, _) => "None (no code)".to_owned(),
                    (true, true) => "Read the open project".to_owned(),
                    _ => may.join("; "),
                },
            );
            if m.permissions.contains(&Permission::Files) {
                let folders = s.plugins.folders_of(id);
                for (i, folder) in folders.iter().enumerate() {
                    f.item(
                        &format!("folder.{i}/{id}"),
                        &folder.display().to_string(),
                        "",
                        [200, 200, 200],
                        &["Remove"],
                    );
                }
                f.buttons(&format!("allow/{id}"), &["Allow a folder\u{2026}"], false);
            }
        }
        f.info("Id", id);
        f.info("Folder", &p.folder.display().to_string());
        f.buttons(
            &format!("ops/{id}"),
            &[
                "Reload",
                "Open folder",
                if p.linked {
                    "Remove from list"
                } else {
                    "Delete\u{2026}"
                },
            ],
            false,
        );
        if !p.log.is_empty() {
            f.section("Output");
            for line in p.log.iter().rev().take(40) {
                let mark = if line.error { "\u{26a0} " } else { "" };
                f.hint(&format!("{mark}{}", line.text));
            }
        }
        f
    }

    fn plugins_act(&mut self, what: &str, i: usize) {
        use cadmium_core::dialog::FileDialog;
        let s = &mut self.session;
        if what == "top" {
            self.plugins.note = None;
            match i {
                0 => {
                    let file = FileDialog::new()
                        .set_title("Install a plugin")
                        .add_filter("Plugins", &[cadmium_plugins::package::EXTENSION, "zip"])
                        .pick_file();
                    if let Some(file) = file {
                        self.install_plugin(&file);
                    }
                }
                1 => {
                    let folder = FileDialog::new()
                        .set_title("The folder of the plugin")
                        .pick_folder();
                    if let Some(folder) = folder {
                        match s.link_plugin(&folder) {
                            Ok(id) => {
                                self.plugins.chosen = Some(id.clone());
                                self.ask_to_turn_on(id);
                            }
                            Err(e) => s.notify(Level::Error, e),
                        }
                    }
                }
                _ => {
                    let folder = FileDialog::new()
                        .set_title("An empty folder for the new plugin")
                        .pick_folder();
                    if let Some(folder) = folder {
                        let name = folder
                            .file_name()
                            .map_or("My plugin".into(), |n| n.to_string_lossy().into_owned());
                        let word: String = name
                            .to_lowercase()
                            .chars()
                            .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
                            .collect();
                        let id = format!("me.{}", word.trim_matches('-'));
                        self.plugins.new = Some((folder, id, name));
                    }
                }
            }
            return;
        }
        let Some((what, id)) = what.split_once('/') else {
            return;
        };
        let id = id.to_owned();
        match what {
            "choose" => {
                let same = self.plugins.chosen.as_deref() == Some(&id);
                self.plugins.chosen = (!same).then_some(id);
            }
            "turn" if i == 1 => self.ask_to_turn_on(id),
            "turn" => s.enable_plugin(&id, false),
            "allow" => {
                if let Some(folder) = FileDialog::new()
                    .set_title("A folder the plugin may use")
                    .pick_folder()
                {
                    s.allow_plugin_folder(&id, folder, true);
                }
            }
            "ops" => match i {
                0 => s.restart_plugin(&id),
                1 => {
                    let folder = s.plugins.get(&id).map(|p| p.folder.clone());
                    if let Some(folder) = folder {
                        self.show_folder(&folder);
                    }
                }
                _ if s.plugins.get(&id).is_some_and(|p| p.linked) => {
                    if let Err(e) = s.remove_plugin(&id) {
                        s.notify(Level::Error, e);
                    }
                }
                _ => self.plugins.remove = Some(id),
            },
            _ => {
                let Some(k) = what
                    .strip_prefix("folder.")
                    .and_then(|k| k.parse::<usize>().ok())
                else {
                    return;
                };
                if let Some(folder) = s.plugins.folders_of(&id).get(k).cloned() {
                    s.allow_plugin_folder(&id, folder, false);
                }
            }
        }
    }

    /// Installs the package `file`, and asks whether it is to be turned on.
    pub fn install_plugin(&mut self, file: &std::path::Path) {
        match self.session.install_plugin(file) {
            Ok(id) => {
                self.plugins.open = true;
                self.plugins.chosen = Some(id.clone());
                self.ask_to_turn_on(id);
            }
            Err(e) => self.session.notify(Level::Error, e),
        }
    }

    /// Turns plugin `id` on, after asking when there is something to agree to.
    fn ask_to_turn_on(&mut self, id: String) {
        let s = &mut self.session;
        let Some(p) = s.plugins.get(&id) else { return };
        if p.package.is_err() {
            return;
        }
        // (What only holds data is asked about too when it comes from outside: it is the first
        // time it is used.)
        if s.plugins.is_enabled(&id) && s.plugins.not_agreed(&id).is_empty() {
            return;
        }
        self.plugins.agree = Some(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::form::linear_of;

    fn hex(c: [u8; 3]) -> String {
        cadmium_core::colors::hex_of(linear_of(c))
    }

    fn rows() -> Vec<Row> {
        let change = Some(1);
        vec![
            Row::Slider {
                label: "Amount".into(),
                value: 0.5,
                min: 0.0,
                max: 2.0,
                whole: false,
                log: false,
                unit: "cm".into(),
                info: "How much".into(),
                change,
            },
            Row::Slider {
                label: "Count".into(),
                value: 100.0,
                min: 1.0,
                max: 1000.0,
                whole: true,
                log: true,
                unit: String::new(),
                info: String::new(),
                change,
            },
            Row::Toggle {
                label: "On".into(),
                on: true,
                change,
            },
            Row::Color {
                label: "Tint".into(),
                color: "#102030".into(),
                change,
            },
            Row::Buttons(vec![("A".into(), change), ("B".into(), None)]),
        ]
    }

    #[test]
    fn rows_become_a_form_and_changes_values() {
        let rows = rows();
        let form = form_of(&rows);
        // (The slider's explanation is a row more.)
        assert_eq!(form.rows.len(), 6);
        assert_eq!(form.rows[0].text, "0.5 cm");
        assert_eq!(
            (form.rows[2].value, form.rows[2].text.as_str()),
            (2.0, "100")
        );
        let change = |e: FormEvent| change_of(&rows, &e);
        let edit = |id: &str, v: f32| change(FormEvent::Edit(id.into(), v));
        assert_eq!(edit("0", 0.3), Some((0, 0, Some(json!(0.3)))));
        assert_eq!(edit("1", 1.0), Some((1, 0, Some(json!(10.0)))));
        let typed = |id: &str, t: &str| change(FormEvent::Text(id.into(), t.into()));
        assert_eq!(typed("0", "1,25 cm"), Some((0, 0, Some(json!(1.25)))));
        assert_eq!(typed("0", "9"), Some((0, 0, Some(json!(2.0)))));
        assert_eq!(typed("0", "much"), None);
        assert_eq!(
            change(FormEvent::Act("2".into(), -1)),
            Some((2, 0, Some(json!(false))))
        );
        assert_eq!(change(FormEvent::Act("4".into(), 1)), Some((4, 1, None)));
        let c = change(FormEvent::Color("3".into(), linear_of([255, 0, 0])));
        assert_eq!(c, Some((3, 0, Some(json!(hex([255, 0, 0]))))));
        assert_eq!(edit("9", 1.0), None);
    }
}
