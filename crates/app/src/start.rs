//! What greets who starts: the start window (a new project, a project from before), the New project
//! window, and the first steps, which follow what is done and show where the next one is.

use crate::app::Shell;
use crate::form::{Form, FormEvent};
use crate::panels::NEW_PROJECT_RESOLUTIONS;
use crate::theme::{self, icons};
use cadmium_core::keymap::Action;
use cadmium_core::layout::PanelKind;
use cadmium_core::making::{Making, Template};
use cadmium_core::session::{PendingAction, Session, short_name};
use cadmium_core::settings::ToolKind;
use cadmium_core::workspace::{FIXTURE_PREFIX, UvTiles};
use cadmium_document::LayerContent;

/// The most projects the start window lists.
const RECENT: usize = 7;

#[derive(Debug, Default)]
pub struct StartWindows {
    pub welcome: bool,
    /// The new project being set up.
    pub making: Option<Making>,
    pub steps: bool,
}

/// What was asked of the start window.
enum Ask {
    New,
    Open,
    Recent(String),
    Steps,
    Close,
}

/// One of the first steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Model,
    Bake,
    Material,
    Paint,
    Save,
    Export,
}

impl Step {
    const ALL: [Step; 6] = [
        Step::Model,
        Step::Bake,
        Step::Material,
        Step::Paint,
        Step::Save,
        Step::Export,
    ];

    /// Its title, how it is done, and what its button is called.
    fn texts(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Step::Model => (
                "Open a model",
                "glTF, FBX, OBJ, USD or Alembic. Each material becomes a Texture Set. Missing UVs are made.",
                "Choose a model\u{2026}",
            ),
            Step::Bake => (
                "Bake mesh maps",
                "Materials use them to find edges and hollows. Add a high poly to bake its detail.",
                "Show Baking",
            ),
            Step::Material => (
                "Add a material",
                "Double-click one in the Library. It is added as editable layers. Repeat for each Texture Set.",
                "Show Library",
            ),
            Step::Paint => (
                "Paint",
                "Add a paint layer above the material and drag over the model. Color is in Properties, more brushes are in Brushes. Right-drag orbits, middle-drag pans, the wheel zooms.",
                "Select the brush",
            ),
            Step::Save => (
                "Save the project",
                "The model, bakes and layers go into one file.",
                "Save\u{2026}",
            ),
            Step::Export => (
                "Export textures",
                "Choose a preset (Unreal, Unity, glTF\u{2026}) and a folder.",
                "Export\u{2026}",
            ),
        }
    }

    fn done(self, s: &Session) -> bool {
        let Some(ws) = &s.ws else { return false };
        let any = |wanted: &dyn Fn(&LayerContent) -> bool| {
            let mut found = false;
            for set in &ws.project.texture_sets {
                set.walk(&mut |l, _| found |= wanted(&l.content));
            }
            found
        };
        match self {
            Step::Model => !ws
                .project
                .mesh
                .path
                .to_string_lossy()
                .starts_with(FIXTURE_PREFIX),
            Step::Bake => (0..ws.project.texture_sets.len()).any(|i| ws.bake_state(i).is_some()),
            Step::Material => any(&|c| matches!(c, LayerContent::Fill { .. })),
            Step::Paint => {
                any(&|c| matches!(c, LayerContent::Paint { strokes } if !strokes.is_empty()))
            }
            Step::Save => ws.project_path.is_some(),
            Step::Export => matches!(s.last_export, Some(Ok(_))),
        }
    }
}

fn file_name(path: &str) -> String {
    short_name(path)
}

/// The rows of the New project window.
fn build(s: &Session, m: &Making) -> Form {
    let mut f = Form::default();
    f.info("Model", &file_name(&m.mesh));
    f.buttons("model", &["Another model\u{2026}"], true);
    let sizes = NEW_PROJECT_RESOLUTIONS;
    f.dropdown(
        "size",
        "Texture size",
        sizes.iter().map(|r| format!("{r} \u{d7} {r}")).collect(),
        sizes.iter().position(|r| *r == m.resolution).unwrap_or(2),
    );
    f.dropdown(
        "surface",
        "Surface",
        Template::ALL.map(|t| t.label().to_owned()).to_vec(),
        Template::ALL
            .iter()
            .position(|t| *t == m.template)
            .unwrap_or(0),
    );
    let export = &s.settings.export;
    let presets = export.all_presets();
    let chosen = export.chosen().name;
    f.dropdown(
        "for",
        "Textures for",
        presets.iter().map(|p| p.name.clone()).collect(),
        presets.iter().position(|p| p.name == chosen).unwrap_or(0),
    );
    f.segmented(
        "uvs",
        "UVs",
        &["Automatic", "One square", "UDIM tiles"],
        match m.uvs {
            Some(UvTiles::Fold) => 1,
            Some(UvTiles::Udim) => 2,
            _ => 0,
        },
    );
    f.hint("You can change these later.");

    f.section("High poly");
    if m.high_poly.is_empty() {
        f.hint(
            "A more detailed model to bake from. Parts named \u{201c}\u{2026}_low\u{201d} take detail from \u{201c}\u{2026}_high\u{201d}.",
        );
    }
    for (i, path) in m.high_poly.iter().enumerate() {
        let id = format!("high.{i}");
        f.item(&id, &file_name(path), "", [180; 3], &["Remove"]);
    }
    f.buttons("add-high", &["Add high-poly models\u{2026}"], false);
    f.check("bake", "Mesh maps", "Bake after creating", m.bake);
    f.foot();
    f.buttons("do", &["Create", "Cancel"], false).primary();
    f
}

/// What a change in the New project window does; true when the project is to be made.
fn event(s: &mut Session, making: &mut Option<Making>, event: FormEvent) -> bool {
    let Some(m) = making else { return false };
    let FormEvent::Act(id, i) = event else {
        return false;
    };
    let k = usize::try_from(i).unwrap_or(0);
    match id.as_str() {
        "model" => {
            if let Some(mesh) = s.choose_mesh_dialog() {
                m.mesh = mesh;
            }
        }
        "size" => m.resolution = NEW_PROJECT_RESOLUTIONS[k.min(NEW_PROJECT_RESOLUTIONS.len() - 1)],
        "surface" => m.template = Template::ALL[k.min(Template::ALL.len() - 1)],
        "for" => {
            if let Some(p) = s.settings.export.all_presets().get(k) {
                s.settings.export.preset.clone_from(&p.name);
            }
        }
        "uvs" => {
            m.uvs = match k {
                1 => Some(UvTiles::Fold),
                2 => Some(UvTiles::Udim),
                _ => None,
            }
        }
        "add-high" => {
            for path in s.choose_high_poly_dialog() {
                if !m.high_poly.contains(&path) {
                    m.high_poly.push(path);
                }
            }
        }
        "bake" => m.bake = !m.bake,
        "do" if i == 0 => return true,
        "do" => *making = None,
        _ => {
            let at = id.strip_prefix("high.").and_then(|k| k.parse().ok());
            if let Some(at) = at.filter(|&at: &usize| i == 0 && at < m.high_poly.len()) {
                m.high_poly.remove(at);
            }
        }
    }
    false
}

/// A wide button with a line under its title.
fn wide_button(ui: &mut egui::Ui, icon: &str, title: &str, detail: &str) -> egui::Response {
    let size = egui::vec2(ui.available_width(), 46.0);
    let (rect, r) = ui.allocate_exact_size(size, egui::Sense::click());
    r.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, title));
    let on = r.hovered() || r.has_focus();
    let painter = ui.painter();
    let fill = if on {
        theme::BG_HOVER
    } else {
        theme::BG_WIDGET
    };
    painter.rect_filled(rect, theme::RADIUS, fill);
    if r.has_focus() {
        let stroke = egui::Stroke::new(1.0, theme::ACCENT);
        painter.rect_stroke(rect, theme::RADIUS, stroke, egui::StrokeKind::Inside);
    }
    painter.text(
        egui::pos2(rect.min.x + 22.0, rect.center().y),
        egui::Align2::CENTER_CENTER,
        icon,
        egui::FontId::proportional(20.0),
        theme::TEXT,
    );
    let room = rect.width() - 52.0;
    for (text, size, color, y) in [
        (title, theme::FONT_SIZE + 1.0, theme::TEXT, 7.0),
        (detail, theme::SMALL_FONT_SIZE, theme::TEXT_WEAK, 25.0),
    ] {
        let font = egui::FontId::proportional(size);
        let line = theme::one_line(painter, text, font, color, room);
        painter.galley(rect.min + egui::vec2(44.0, y), line, color);
    }
    r.on_hover_cursor(egui::CursorIcon::PointingHand)
}

fn heading(ui: &mut egui::Ui, text: &str) {
    ui.label(
        egui::RichText::new(text)
            .size(theme::SMALL_FONT_SIZE)
            .strong()
            .color(theme::TEXT_WEAK),
    );
    ui.add_space(2.0);
}

impl Shell {
    /// File -> New from mesh: asks for the model, then for the rest in the New project window.
    pub fn new_project(&mut self) {
        if let Some(mesh) = self.session.choose_mesh_dialog() {
            let size = self.session.settings.new_resolution;
            self.start.making = Some(Making::new(mesh, size));
            self.start.welcome = false;
        }
    }

    /// The windows of this module.
    pub fn start_windows(&mut self, ctx: &egui::Context) {
        self.welcome_window(ctx);
        self.new_project_window(ctx);
        self.steps_window(ctx);
    }

    fn welcome_window(&mut self, ctx: &egui::Context) {
        // (What was left by a crash is asked about first.)
        if !self.start.welcome || !self.session.recoverable.is_empty() {
            return;
        }
        let wordmark = self.wordmark.texture(ctx);
        let recent: Vec<String> = self.session.settings.recent.clone();
        let mut show = self.session.settings.show_welcome;
        let mut ask = None;
        let width = 640.0_f32.min(crate::dialogs::window_limit(ctx).x);
        let frame = egui::Frame::popup(&ctx.global_style()).inner_margin(20);
        let modal = egui::Modal::new(egui::Id::new("welcome")).frame(frame);
        let r = modal.show(ctx, |ui| {
            ui.set_width(width);
            // (The menus' shortcuts work here, too.)
            let pressed = |ui: &mut egui::Ui, key| {
                ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, key))
            };
            if pressed(ui, egui::Key::N) {
                ask = Some(Ask::New);
            } else if pressed(ui, egui::Key::O) {
                ask = Some(Ask::Open);
            }
            ui.vertical_centered(|ui| {
                crate::splash::show_wordmark(ui, wordmark.as_ref(), 340.0);
            });
            ui.add_space(16.0);
            ui.spacing_mut().item_spacing.x = 16.0;
            ui.columns(2, |columns| {
                let ui = &mut columns[0];
                heading(ui, "START");
                for (icon, title, detail, what) in [
                    (
                        icons::CUBE,
                        "New project",
                        "glTF, FBX, OBJ, USD, Alembic",
                        Ask::New,
                    ),
                    (icons::FOLDER, "Open project", ".cdproj", Ask::Open),
                    (
                        icons::SPARKLE,
                        "First steps",
                        "A guide from model to exported textures",
                        Ask::Steps,
                    ),
                    (icons::PAINT_BRUSH, "Try it", "Paint on a cube", Ask::Close),
                ] {
                    if wide_button(ui, icon, title, detail).clicked() {
                        ask = Some(what);
                    }
                }
                let ui = &mut columns[1];
                heading(ui, "RECENT");
                if recent.is_empty() {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new("Or drop a model or project here.")
                                .color(theme::TEXT_FAINT),
                        )
                        .wrap(),
                    );
                }
                for path in recent.iter().take(RECENT) {
                    let text = egui::RichText::new(file_name(path));
                    let row = egui::Button::selectable(false, text).truncate();
                    let size = [ui.available_width(), theme::ROW_HEIGHT];
                    if ui.add_sized(size, row).on_hover_text(path).clicked() {
                        ask = Some(Ask::Recent(path.clone()));
                    }
                }
            });
            ui.add_space(12.0);
            ui.horizontal(|ui| {
                let text = "Show when there is no project to reopen";
                if crate::form_ui::check_box(ui, true, show, text).clicked() {
                    show = !show;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(cadmium_core::diagnostics::version())
                            .size(theme::SMALL_FONT_SIZE)
                            .color(theme::TEXT_FAINT),
                    );
                });
            });
        });
        self.session.settings.show_welcome = show;
        if r.should_close() && ask.is_none() {
            ask = Some(Ask::Close);
        }
        match ask {
            None => {}
            // (It stays where nothing was chosen.)
            Some(Ask::New) => self.new_project(),
            Some(Ask::Open) => {
                self.session.open_project_dialog();
                self.start.welcome = !self.session.busy();
            }
            Some(Ask::Recent(path)) => {
                self.start.welcome = false;
                self.session.request(PendingAction::Open(path));
            }
            Some(Ask::Steps) => {
                self.start.welcome = false;
                self.start.steps = true;
            }
            Some(Ask::Close) => self.start.welcome = false,
        }
    }

    fn new_project_window(&mut self, ctx: &egui::Context) {
        let Some(making) = &self.start.making else {
            return;
        };
        let form = build(&self.session, making);
        let mut open = true;
        let mut events = Vec::new();
        let most = crate::dialogs::window_limit(ctx);
        egui::Window::new("New project")
            .open(&mut open)
            .pivot(egui::Align2::CENTER_CENTER)
            .default_pos(ctx.content_rect().center())
            .collapsible(false)
            .resizable(true)
            .default_size(egui::vec2(480.0, 470.0).min(most))
            .max_size(most)
            .show(ctx, |ui| {
                events = self.form_parts(ui, "new", "new project", &form);
            });
        for e in events {
            if event(&mut self.session, &mut self.start.making, e)
                && let Some(making) = self.start.making.take()
            {
                self.session.make_project(making);
            }
        }
        if !open {
            self.start.making = None;
        }
    }

    /// The first steps, in a corner of the view: those done, the next one with a button that
    /// brings it up, and those to come.
    fn steps_window(&mut self, ctx: &egui::Context) {
        if !self.start.steps || self.start.welcome {
            return;
        }
        let done = Step::ALL.map(|step| step.done(&self.session));
        let next = done.iter().position(|d| !d);
        let views = self.center_rect.unwrap_or_else(|| ctx.content_rect());
        let mut open = true;
        let mut go = None;
        egui::Window::new("First steps")
            .open(&mut open)
            .pivot(egui::Align2::LEFT_BOTTOM)
            .default_pos(views.left_bottom() + egui::vec2(92.0, -48.0))
            .constrain_to(views)
            .collapsible(false)
            .auto_sized()
            .show(ctx, |ui| {
                ui.set_width(280.0_f32.min(views.width() - 110.0).max(180.0));
                for (k, step) in Step::ALL.into_iter().enumerate() {
                    let (title, text, button) = step.texts();
                    let (mark, color) = match (done[k], next == Some(k)) {
                        (true, _) => (icons::CHECK.to_owned(), theme::SUCCESS),
                        (false, true) => ((k + 1).to_string(), theme::TEXT),
                        (false, false) => ((k + 1).to_string(), theme::TEXT_FAINT),
                    };
                    ui.horizontal(|ui| {
                        let (at, _) =
                            ui.allocate_exact_size(egui::vec2(18.0, 18.0), egui::Sense::hover());
                        ui.painter().text(
                            at.center(),
                            egui::Align2::CENTER_CENTER,
                            mark,
                            egui::FontId::proportional(theme::FONT_SIZE),
                            color,
                        );
                        let title = egui::RichText::new(title);
                        ui.label(if next == Some(k) {
                            title.strong()
                        } else {
                            title.color(theme::TEXT_WEAK)
                        });
                    });
                    if next == Some(k) {
                        ui.indent(("step", k), |ui| {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(text)
                                        .size(theme::SMALL_FONT_SIZE)
                                        .color(theme::TEXT_WEAK),
                                )
                                .wrap(),
                            );
                            if ui.button(button).clicked() {
                                go = Some(step);
                            }
                        });
                        ui.add_space(4.0);
                    }
                }
                if next.is_none() {
                    ui.add_space(4.0);
                    ui.add(egui::Label::new("Done. Ctrl+K finds any command.").wrap());
                }
            });
        self.start.steps = open;
        match go {
            None => {}
            Some(Step::Model) => self.new_project(),
            Some(Step::Bake) => self.show_panel(ctx, PanelKind::Baking),
            Some(Step::Material) => self.show_panel(ctx, PanelKind::Library),
            Some(Step::Paint) => {
                // (On a layer that can be painted.)
                let layer =
                    self.session.ws.as_ref().and_then(|ws| {
                        ws.project.texture_sets[ws.active_set].layer(ws.active_layer?)
                    });
                if !layer.is_some_and(|l| matches!(l.content, LayerContent::Paint { .. })) {
                    self.action(Action::AddPaintLayer);
                }
                self.session.set_tool(ToolKind::Paint);
                self.show_panel(ctx, PanelKind::Properties);
            }
            Some(Step::Save) => self.action(Action::Save),
            Some(Step::Export) => self.action(Action::ExportTextures),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn a_new_project_is_made_as_it_was_set_up() {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        let mut making = Some(Making::new("fixture:cube".into(), 2048));
        let act = |s: &mut Session, m: &mut Option<Making>, id: &str, i: i32| {
            event(s, m, FormEvent::Act(id.into(), i))
        };
        act(&mut s, &mut making, "size", 0);
        act(&mut s, &mut making, "surface", 2);
        act(&mut s, &mut making, "uvs", 1);
        act(&mut s, &mut making, "for", 2);
        let m = making.clone().expect("being set up");
        assert_eq!(
            (m.resolution, m.template, m.uvs),
            (
                NEW_PROJECT_RESOLUTIONS[0],
                Template::Coated,
                Some(UvTiles::Fold)
            )
        );
        let presets = s.settings.export.all_presets();
        assert_eq!(s.settings.export.chosen().name, presets[2].name);
        // Every row shows what was chosen.
        let form = build(&s, &m);
        let index = |id: &str| form.rows.iter().find(|r| r.id == id).expect("a row").index;
        assert_eq!(
            (index("size"), index("surface"), index("uvs"), index("for")),
            (0, 2, 1, 2)
        );
        assert!(act(&mut s, &mut making, "do", 0), "made");
        assert!(!act(&mut s, &mut making, "do", 1) && making.is_none());
    }

    #[test]
    fn the_first_steps_follow_what_is_done() {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        assert!(Step::ALL.iter().all(|step| !step.done(&s)));
        s.ws = cadmium_core::workspace::Workspace::new_project("fixture:cube", 64).ok();
        assert!(!Step::Model.done(&s), "a demo is not one's own model");
        assert!(!Step::Material.done(&s) && !Step::Paint.done(&s));
        let ws = s.ws.as_mut().expect("open");
        ws.add_layer(true).expect("a fill");
        assert!(Step::Material.done(&s) && !Step::Paint.done(&s) && !Step::Save.done(&s));
    }
}
