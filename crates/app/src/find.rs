//! Find a command (Ctrl+K): everything that can be done, by typing some of its name: the commands of
//! the menus, plugins' entries, panels, windows, and what is in the library and on the brush shelf.

use crate::app::Shell;
use crate::theme;
use crate::view_windows::ViewWindow;
use cadmium_core::brush_library::{self, BrushRef};
use cadmium_core::keymap::Action;
use cadmium_core::layout::PanelKind;
use cadmium_core::session::Session;
use cadmium_core::user_library::{self, Entry};

/// The most that is listed.
const LISTED: usize = 12;

#[derive(Debug, Clone, PartialEq)]
pub enum Hit {
    Action(Action),
    /// A plugin's, and which of its entries.
    Plugin(String, String),
    Panel(PanelKind),
    Window(ViewWindow),
    Library(Entry),
    Brush(BrushRef),
    FirstSteps,
}

/// One thing that can be done, what it is called, and what is shown beside that.
#[derive(Debug, Clone)]
struct Command {
    hit: Hit,
    label: String,
    aside: String,
}

#[derive(Debug, Default)]
pub struct Find {
    pub open: bool,
    text: String,
    at: usize,
    /// What was run last, the latest first.
    last: Vec<Hit>,
}

impl Find {
    pub fn show(&mut self) {
        self.open = true;
        self.text.clear();
        self.at = 0;
    }
}

/// How well `words` fit `label` (less is better); none where one of them is not in it.
fn fit(label: &str, words: &[String]) -> Option<usize> {
    let label = label.to_lowercase();
    let mut far = 0;
    for w in words {
        let at = label.find(w.as_str())?;
        let begins = label
            .match_indices(w.as_str())
            .any(|(i, _)| i == 0 || !label[..i].ends_with(char::is_alphanumeric));
        far += match (at, begins) {
            (0, _) => 0,
            (_, true) => 1,
            _ => 4,
        };
    }
    Some(far)
}

/// Everything that can be done.
fn commands(s: &Session) -> Vec<Command> {
    let mut all = Vec::new();
    let mut add = |hit: Hit, label: String, aside: String| {
        all.push(Command { hit, label, aside });
    };
    for action in Action::ALL {
        // (One is held, not pressed; the other is this window.)
        if matches!(action, Action::TransformImage | Action::FindCommand) {
            continue;
        }
        let key = s.settings.keymap.text(action).unwrap_or_default();
        add(Hit::Action(action), action.label().into(), key);
    }
    for (p, a) in s.plugins.actions() {
        let key = s.plugin_key(&p.id, &a.name).map(|b| b.text());
        let aside = key.unwrap_or_else(|| p.name().to_owned());
        add(
            Hit::Plugin(p.id.clone(), a.name.clone()),
            a.name.clone(),
            aside,
        );
    }
    for panel in PanelKind::ALL {
        let label = format!("Show {}", panel.title());
        add(Hit::Panel(panel), label, "Panel".into());
    }
    for (window, label) in [
        (ViewWindow::Light, "Light, shadows and background"),
        (ViewWindow::Cameras, "Cameras and field of view"),
        (
            ViewWindow::Display,
            "Display, displacement and lens effects",
        ),
        (ViewWindow::Render, "Path tracing and images of the view"),
    ] {
        add(Hit::Window(window), label.into(), "Window".into());
    }
    add(Hit::FirstSteps, "First steps".into(), "Help".into());
    let mine = &s.settings.library;
    for item in user_library::entries(mine) {
        if let Some((name, _)) = user_library::about(item.item, mine) {
            let aside = match item.item.is_mask() {
                true => "Mask",
                false => "Material",
            };
            add(Hit::Library(item.item), name, aside.into());
        }
    }
    let brushes = &s.settings.brush_presets;
    for brush in brush_library::all(brushes) {
        if let Some(preset) = brush.get(brushes) {
            add(Hit::Brush(brush), preset.name.clone(), "Brush".into());
        }
    }
    all
}

/// Those that `text` is some of the name of, the best first; with no text, those of `last`.
fn found(all: Vec<Command>, text: &str, last: &[Hit]) -> Vec<Command> {
    let words: Vec<String> = text.split_whitespace().map(str::to_lowercase).collect();
    if words.is_empty() {
        let of = |hit: &Hit| all.iter().find(|c| c.hit == *hit).cloned();
        return last.iter().filter_map(of).collect();
    }
    let mut fits: Vec<(usize, Command)> = all
        .into_iter()
        .filter_map(|c| {
            // (What it is counts too, but less: "brush" finds the brushes after what is called so.)
            let named = fit(&c.label, &words);
            let any = || fit(&format!("{} {}", c.label, c.aside), &words).map(|f| f + 10);
            Some((named.or_else(any)?, c))
        })
        .collect();
    fits.sort_by_key(|(far, c)| (*far, c.label.len()));
    fits.into_iter().map(|(_, c)| c).take(LISTED).collect()
}

impl Shell {
    pub fn find_window(&mut self, ctx: &egui::Context) {
        if !self.find.open {
            return;
        }
        let list = found(commands(&self.session), &self.find.text, &self.find.last);
        let mut run = None;
        let id = egui::Id::new("find");
        let area =
            egui::Modal::default_area(id).anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 84.0));
        let r = egui::Modal::new(id).area(area).show(ctx, |ui| {
            ui.set_width(460.0_f32.min(ctx.content_rect().width() - 40.0));
            let pressed = |ui: &mut egui::Ui, key| {
                ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, key))
            };
            if pressed(ui, egui::Key::ArrowDown) {
                self.find.at += 1;
            }
            if pressed(ui, egui::Key::ArrowUp) {
                self.find.at = self.find.at.saturating_sub(1);
            }
            let enter = pressed(ui, egui::Key::Enter);
            let field = ui.add(
                egui::TextEdit::singleline(&mut self.find.text)
                    .id(id.with("text"))
                    .hint_text("Command, panel, material, brush\u{2026}")
                    .font(egui::FontId::proportional(15.0))
                    .desired_width(f32::INFINITY),
            );
            field.request_focus();
            if field.changed() {
                self.find.at = 0;
            }
            self.find.at = self.find.at.min(list.len().saturating_sub(1));
            ui.add_space(6.0);
            for (k, c) in list.iter().enumerate() {
                let aside = egui::RichText::new(&c.aside)
                    .size(theme::SMALL_FONT_SIZE)
                    .color(theme::TEXT_WEAK);
                let row = egui::Button::selectable(k == self.find.at, &c.label)
                    .truncate()
                    .right_text(aside);
                if ui.add_sized([ui.available_width(), 25.0], row).clicked() {
                    run = Some(c.hit.clone());
                }
            }
            if list.is_empty() {
                let text = if self.find.text.trim().is_empty() {
                    "Try bake, mirror, rust or export."
                } else {
                    "No matches."
                };
                ui.label(egui::RichText::new(text).color(theme::TEXT_FAINT));
            }
            if enter {
                run = list.get(self.find.at).map(|c| c.hit.clone());
            }
        });
        if r.should_close() {
            self.find.open = false;
        }
        if let Some(hit) = run {
            self.find.open = false;
            self.find.last.retain(|h| *h != hit);
            self.find.last.insert(0, hit.clone());
            self.find.last.truncate(6);
            self.run_hit(ctx, hit);
        }
    }

    fn run_hit(&mut self, ctx: &egui::Context, hit: Hit) {
        match hit {
            Hit::Action(action) => self.action(action),
            Hit::Plugin(plugin, entry) => {
                self.session.run_plugin_action(&plugin, &entry);
            }
            Hit::Panel(panel) => self.show_panel(ctx, panel),
            Hit::Window(window) => self.windows.show(window),
            Hit::Library(entry) => self.panels.use_library(&mut self.session, entry),
            Hit::Brush(brush) => {
                self.session.settings.use_brush(brush);
                self.show_panel(ctx, PanelKind::Properties);
            }
            Hit::FirstSteps => self.start.steps = true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn labels(s: &Session, text: &str) -> Vec<String> {
        let list = found(commands(s), text, &[]);
        list.into_iter().map(|c| c.label).collect()
    }

    #[test]
    fn commands_are_found_by_some_of_their_name() {
        let s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        assert_eq!(labels(&s, "export tex")[0], "Export textures");
        assert_eq!(labels(&s, "TEX export")[0], "Export textures");
        assert_eq!(labels(&s, "bak")[0], "Show Baking");
        assert_eq!(labels(&s, "rusty")[0], "Rusty Iron");
        assert_eq!(labels(&s, "oil br")[0], "Oil brush");
        // What begins with it comes before what has it somewhere.
        assert!(labels(&s, "save")[0].starts_with("Save"));
        assert!(labels(&s, "no such thing").is_empty());
        assert!(labels(&s, "e").len() <= LISTED);
        // With nothing typed: what was done last.
        let last = [Hit::Action(Action::Undo)];
        let list = found(commands(&s), " ", &last);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].label, "Undo");
    }

    #[test]
    fn every_command_is_there_once() {
        let s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        let all = commands(&s);
        for (k, c) in all.iter().enumerate() {
            assert!(!c.label.is_empty());
            assert!(all[..k].iter().all(|o| o.hit != c.hit), "{}", c.label);
        }
    }
}
