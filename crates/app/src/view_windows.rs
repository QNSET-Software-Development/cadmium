//! The small windows over the 3D view: the light (environment, main light, shadows, background,
//! wireframe), the cameras, and how the picture is shown ([`crate::view_effects`]). They stay open
//! while the model is looked at and painted, so what they change is seen.

use crate::app::Shell;
use crate::form::{Form, FormEvent, Picture};
use crate::theme::{self, icons};
use cadmium_core::cameras;
use cadmium_core::lighting::{Backdrop, LightSettings, MainLight, WireSettings};
use cadmium_core::presets::PresetKind;
use cadmium_core::session::Session;
use cadmium_renderer::camera::{FOV_RANGE, STANDARD_VIEWS};
use cadmium_renderer::environment::THUMBNAIL;
use std::collections::HashMap;
use std::sync::Arc;

/// How wide the windows are.
const WIDTH: f32 = 350.0;

/// The windows over the 3D view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewWindow {
    Light,
    Cameras,
    Display,
    Render,
}

impl ViewWindow {
    fn title(self) -> &'static str {
        match self {
            ViewWindow::Light => "Light",
            ViewWindow::Cameras => "Cameras",
            ViewWindow::Display => "Display",
            ViewWindow::Render => "Render",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            ViewWindow::Light => icons::SUN,
            ViewWindow::Cameras => icons::CAMERA,
            ViewWindow::Display => icons::APERTURE,
            ViewWindow::Render => icons::SPARKLE,
        }
    }
}

#[derive(Debug, Default)]
pub struct ViewWindows {
    /// The open ones, the last opened last, and whether the user moved it.
    open: Vec<(ViewWindow, bool)>,
    /// The environments' pictures, with what they were made of.
    pictures: HashMap<String, (Arc<Vec<u8>>, Picture)>,
    /// The project's camera last looked from: its name can be changed.
    camera: Option<usize>,
}

fn labels<const N: usize>(all: [&'static str; N]) -> [&'static str; N] {
    all
}

impl ViewWindows {
    pub fn is_open(&self, which: ViewWindow) -> bool {
        self.open.iter().any(|(w, _)| *w == which)
    }

    /// Opens `which` where they all open, by the view's upper right corner: it takes the place
    /// of the one that is there. One the user moved somewhere else stays.
    pub fn show(&mut self, which: ViewWindow) {
        self.open.retain(|(w, moved)| *moved && *w != which);
        self.open.push((which, false));
    }

    pub fn toggle(&mut self, which: ViewWindow) {
        if self.is_open(which) {
            self.open.retain(|(w, _)| *w != which);
        } else {
            self.show(which);
        }
    }

    /// Closes the one opened last; false when none is open.
    pub fn close_last(&mut self) -> bool {
        self.open.pop().is_some()
    }

    fn picture(&mut self, s: &Session, id: &str) -> Picture {
        let Some(pixels) = s.environments.thumbnail(id) else {
            return Picture::default();
        };
        if let Some((from, picture)) = self.pictures.get(id)
            && Arc::ptr_eq(from, pixels)
        {
            return picture.clone();
        }
        let picture = Picture::new(THUMBNAIL.0, THUMBNAIL.1, pixels.as_ref().clone());
        self.pictures
            .insert(id.to_owned(), (pixels.clone(), picture.clone()));
        picture
    }

    pub fn build_light(&mut self, s: &Session) -> Form {
        let mut f = Form::default();
        let l = &s.settings.light;
        let entries = s.environments.entries();
        let chosen = entries.iter().position(|e| e.id == l.environment);
        crate::preset_rows::build(&mut f, s, PresetKind::Light);
        f.section("Environment");
        let tiles = entries
            .iter()
            .map(|e| (self.picture(s, &e.id), e.name.clone(), false))
            .collect();
        f.tiles("environment", tiles, chosen).shaped(0.5).plain();
        if let Some(e) = chosen.map(|k| &entries[k])
            && !e.own
        {
            f.hint(&e.description);
        }
        let own = chosen.is_some_and(|k| entries[k].own);
        let delete = format!("{}  Delete", icons::TRASH);
        let import = format!("{}  Import an HDRI\u{2026}", icons::PLUS);
        if own {
            f.buttons("environment-file", &[&import, &delete], false);
        } else {
            f.buttons("environment-file", &[&import], false);
        }
        f.slider(
            "rotation",
            "Rotation",
            l.rotation,
            (-180.0, 180.0),
            format!("{:.0}\u{b0}", l.rotation),
        );
        let bright = s.settings.environment;
        f.slider(
            "intensity",
            "Brightness",
            bright,
            (0.0, 3.0),
            format!("{bright:.2}"),
        );
        let exposure = s.settings.exposure;
        f.log_slider(
            "exposure",
            "Exposure",
            exposure,
            (0.1, 4.0),
            format!("{exposure:.2}"),
        );

        f.section("Main light");
        let from = MainLight::ALL
            .iter()
            .position(|m| *m == l.main)
            .unwrap_or(0);
        f.segmented(
            "main",
            "Source",
            &labels(MainLight::ALL.map(MainLight::label)),
            from,
        );
        let environment = s.renderer.as_ref().map(|r| r.environment());
        let none = l.main == MainLight::Environment
            && environment.is_some_and(|e| e.sun.is_none() && !e.camera_lights);
        if none {
            f.hint("This environment has no sun.");
        } else {
            f.slider(
                "strength",
                "Brightness",
                l.strength,
                (0.0, 3.0),
                format!("{:.2}", l.strength),
            );
        }
        if l.main == MainLight::Placed {
            f.slider(
                "angle",
                "Direction",
                l.angle,
                (-180.0, 180.0),
                format!("{:.0}\u{b0}", l.angle),
            );
            f.slider(
                "height",
                "Height",
                l.height,
                (-10.0, 90.0),
                format!("{:.0}\u{b0}", l.height),
            );
        }

        f.section("Shadows");
        f.check("shadows", "", "Show shadows", l.shadows);
        if l.shadows {
            f.unit("shadow-strength", "Darkness", l.shadow_strength);
            f.unit("shadow-softness", "Softness", l.shadow_softness);
            f.check("ground-shadow", "", "Ground shadow", l.ground_shadow);
        }

        f.section("Background");
        let behind = Backdrop::ALL
            .iter()
            .position(|b| *b == l.backdrop)
            .unwrap_or(0);
        f.segmented(
            "backdrop",
            "",
            &labels(Backdrop::ALL.map(Backdrop::label)),
            behind,
        );
        match l.backdrop {
            Backdrop::Dark => {}
            Backdrop::Environment => {
                f.unit("backdrop-blur", "Blur", l.backdrop_blur);
            }
            Backdrop::Color => {
                f.color("backdrop-color", "Color", l.backdrop_color);
            }
        }

        f.section("Wireframe");
        let w = &s.settings.wire;
        f.check("wire", "", "Show wireframe", w.on);
        if w.on {
            f.unit("wire-opacity", "Opacity", w.opacity);
            f.color("wire-color", "Color", w.color);
        }
        f.buttons("light-reset", &["Reset"], false);
        f
    }

    pub fn light_event(&mut self, s: &mut Session, event: FormEvent) {
        let kind = PresetKind::Light;
        let done = match &event {
            FormEvent::Act(id, i) => crate::preset_rows::act(s, kind, id, *i),
            FormEvent::Text(id, text) => crate::preset_rows::text(s, kind, id, text),
            _ => false,
        };
        if done {
            return;
        }
        let l = &mut s.settings.light;
        match event {
            FormEvent::Edit(id, v) => match id.as_str() {
                "rotation" => l.rotation = v.clamp(-180.0, 180.0),
                "intensity" => s.settings.environment = v.clamp(0.0, 3.0),
                "exposure" => s.settings.exposure = 10f32.powf(v).clamp(0.1, 4.0),
                "strength" => l.strength = v.clamp(0.0, 3.0),
                "angle" => l.angle = v.clamp(-180.0, 180.0),
                "height" => l.height = v.clamp(-10.0, 90.0),
                "shadow-strength" => l.shadow_strength = v.clamp(0.0, 1.0),
                "shadow-softness" => l.shadow_softness = v.clamp(0.0, 1.0),
                "backdrop-blur" => l.backdrop_blur = v.clamp(0.0, 1.0),
                "wire-opacity" => s.settings.wire.opacity = v.clamp(0.0, 1.0),
                _ => {}
            },
            FormEvent::Act(id, i) => {
                let at = usize::try_from(i).unwrap_or(0);
                match id.as_str() {
                    "environment" => {
                        if let Some(e) = s.environments.entries().get(at) {
                            s.choose_environment(&e.id);
                        }
                    }
                    "environment-file" if i == 0 => s.import_environment_dialog(),
                    "environment-file" => {
                        let id = s.settings.light.environment.clone();
                        s.delete_environment(&id);
                    }
                    "main" => l.main = MainLight::ALL.get(at).copied().unwrap_or_default(),
                    "shadows" => l.shadows = !l.shadows,
                    "ground-shadow" => l.ground_shadow = !l.ground_shadow,
                    "backdrop" => l.backdrop = Backdrop::ALL.get(at).copied().unwrap_or_default(),
                    "wire" => s.settings.wire.on = !s.settings.wire.on,
                    "light-reset" => {
                        s.settings.light = LightSettings::default();
                        s.settings.wire = WireSettings::default();
                        (s.settings.exposure, s.settings.environment) = (1.0, 1.0);
                    }
                    _ => {}
                }
            }
            FormEvent::Color(id, c) => match id.as_str() {
                "backdrop-color" => l.backdrop_color = c,
                "wire-color" => s.settings.wire.color = c,
                _ => {}
            },
            FormEvent::Text(..) | FormEvent::Released => {}
        }
    }

    pub fn build_cameras(&mut self, s: &Session) -> Form {
        let mut f = Form::default();
        let c = &s.camera;
        f.section("View");
        f.segmented(
            "lens",
            "",
            &["Perspective", "Orthographic"],
            usize::from(c.ortho),
        );
        let degrees = c.fov_y.to_degrees();
        f.slider(
            "fov",
            "Field of view",
            degrees,
            (10.0, FOV_RANGE.1.to_degrees()),
            format!("{degrees:.0}\u{b0}"),
        )
        .enabled_if(!c.ortho);
        let names = STANDARD_VIEWS.map(|v| v.0);
        f.buttons("axis-a", &names[..3], false);
        f.buttons("axis-b", &names[3..], false);
        f.section("Saved cameras");
        let saved = s.ws.as_ref().map_or(&[][..], |ws| &ws.project.view.cameras);
        if self.camera.is_some_and(|k| k >= saved.len()) {
            self.camera = None;
        }
        for (k, camera) in saved.iter().enumerate() {
            let detail = if camera.ortho {
                "orthographic".to_owned()
            } else {
                format!("perspective, {:.0}\u{b0}", camera.fov_y.to_degrees())
            };
            let here = cameras::saved(camera.name.clone(), c) == *camera;
            f.item(
                &format!("camera.{k}"),
                &camera.name,
                &detail,
                if here { [232, 232, 232] } else { [90, 90, 90] },
                &[icons::REFRESH, icons::TRASH],
            )
            .selected(self.camera == Some(k));
        }
        if let Some(k) = self.camera {
            f.text(&format!("name.{k}"), "Name", &saved[k].name);
        }
        if saved.is_empty() {
            f.hint("No saved cameras.");
        } else {
            f.hint(&format!(
                "{} updates a camera to the current view.",
                icons::REFRESH
            ));
        }
        f.buttons("save-camera", &["Save this view"], false)
            .enabled_if(s.ws.is_some());
        f
    }

    pub fn camera_event(&mut self, s: &mut Session, event: FormEvent) {
        let number = |id: &str| {
            id.split_once('.')
                .and_then(|(_, k)| k.parse::<usize>().ok())
        };
        match event {
            FormEvent::Edit(id, v) if id == "fov" => {
                s.camera.set_fov(v.to_radians());
                s.settings.field_of_view = s.camera.fov_y.to_degrees();
            }
            FormEvent::Act(id, i) => match (id.as_str(), number(&id)) {
                ("lens", _) => s.camera.ortho = i == 1,
                ("axis-a", _) => s.look_along(usize::try_from(i).unwrap_or(0)),
                ("axis-b", _) => s.look_along(3 + usize::try_from(i).unwrap_or(0)),
                ("save-camera", _) => {
                    s.save_camera();
                    let kept = s.ws.as_ref().map_or(0, |ws| ws.project.view.cameras.len());
                    self.camera = kept.checked_sub(1);
                }
                (_, Some(k)) => match i {
                    0 => s.update_camera(k),
                    1 => {
                        s.change_camera(k, "Delete camera", None);
                        self.camera = None;
                    }
                    _ => {
                        s.use_camera(k);
                        self.camera = Some(k);
                    }
                },
                _ => {}
            },
            FormEvent::Text(id, name) => {
                if let Some(k) = number(&id) {
                    s.rename_camera(k, &name);
                }
            }
            _ => {}
        }
    }
}

impl Shell {
    /// Draws the open windows over the 3D view `rect`.
    pub fn view_windows(&mut self, ctx: &egui::Context, rect: egui::Rect) {
        for (which, moved) in self.windows.open.clone() {
            let form = match which {
                ViewWindow::Light => {
                    let waker = self.session.waker.clone();
                    self.session.environments.want_thumbnails(&waker);
                    self.windows.build_light(&self.session)
                }
                ViewWindow::Cameras => self.windows.build_cameras(&self.session),
                ViewWindow::Display => crate::view_effects::build(&self.session),
                ViewWindow::Render => crate::view_render::build(&mut self.session),
            };
            for e in self.view_window(ctx, rect, which, moved, &form) {
                match which {
                    ViewWindow::Light => self.windows.light_event(&mut self.session, e),
                    ViewWindow::Cameras => self.windows.camera_event(&mut self.session, e),
                    ViewWindow::Display => crate::view_effects::event(&mut self.session, e),
                    ViewWindow::Render => crate::view_render::event(&mut self.session, e),
                }
            }
        }
    }

    fn view_window(
        &mut self,
        ctx: &egui::Context,
        rect: egui::Rect,
        which: ViewWindow,
        moved: bool,
        form: &Form,
    ) -> Vec<FormEvent> {
        // At the view's right side, under its toolbar.
        let width = WIDTH.min(rect.width() - 24.0).max(200.0);
        // (Placed by its right corner: how wide it is with its frame is not known yet.)
        let at = egui::pos2(rect.max.x - 12.0, rect.min.y + 58.0);
        let mut events = Vec::new();
        let mut open = true;
        let title = which.title();
        let mut window = egui::Window::new(format!("{}  {title}", which.icon()))
            .id(egui::Id::new(("view window", title)))
            .open(&mut open)
            .pivot(egui::Align2::RIGHT_TOP)
            .default_pos(at);
        if !moved && !ctx.input(|i| i.pointer.any_down()) {
            window = window.current_pos(at);
        }
        let shown = window
            .constrain_to(rect)
            .collapsible(false)
            .auto_sized()
            .show(ctx, |ui| {
                ui.set_width(width);
                egui::ScrollArea::vertical()
                    .max_height((rect.height() - 130.0).max(120.0))
                    .show(ui, |ui| {
                        ui.set_width(width - 12.0);
                        events = self.forms.show(ui, title, &form.rows);
                    });
            });
        if let Some(shown) = shown
            && shown.response.dragged()
            && let Some((_, moved)) = self.windows.open.iter_mut().find(|(w, _)| *w == which)
        {
            *moved = true;
        }
        if !open {
            self.windows.open.retain(|(w, _)| *w != which);
        }
        events
    }

    /// The parts of the model in the Texture Sets panel: each can be hidden.
    pub fn parts_list(&mut self, ui: &mut egui::Ui) {
        use cadmium_core::parts::PartRef;
        let Some(ws) = &self.session.ws else { return };
        let count = ws.scene.objects.len();
        if count < 2 {
            return;
        }
        let mut done = None;
        egui::CollapsingHeader::new(format!("Parts of the model ({count})"))
            .id_salt("parts")
            .show(ui, |ui| {
                // A long list is searched.
                if count > 12 {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.part_search)
                            .hint_text("Search")
                            .desired_width(f32::INFINITY),
                    );
                } else {
                    self.part_search.clear();
                }
                let wanted = self.part_search.trim().to_lowercase();
                let found: Vec<usize> = (0..count)
                    .filter(|&o| {
                        wanted.is_empty()
                            || ws.scene.objects[o].path.to_lowercase().contains(&wanted)
                    })
                    .collect();
                if found.is_empty() {
                    ui.label(egui::RichText::new("No matches.").color(theme::TEXT_FAINT));
                }
                let row = 22.0;
                egui::ScrollArea::vertical()
                    .id_salt("part-list")
                    .max_height(row * 10.0)
                    .auto_shrink([false, true])
                    .show_rows(ui, row, found.len(), |ui, shown| {
                        for &o in &found[shown] {
                            let part = PartRef::Object(o);
                            let hidden = ws.is_hidden(part);
                            ui.horizontal(|ui| {
                                if let Some(ask) = eye_button(ui, hidden) {
                                    done = Some((part, ask));
                                }
                                let object = &ws.scene.objects[o];
                                let color = if hidden {
                                    theme::TEXT_FAINT
                                } else {
                                    theme::TEXT
                                };
                                let name = egui::RichText::new(&object.name).color(color);
                                let r = ui
                                    .add(egui::Button::new(name).frame(false).truncate())
                                    .on_hover_text(&object.path);
                                if r.clicked() {
                                    done = Some((part, EyeAsk::LookAt));
                                }
                            });
                        }
                    });
            });
        if let Some((part, ask)) = done {
            self.ask_eye(part, ask);
        }
    }

    /// Does what was asked of a part.
    pub fn ask_eye(&mut self, part: cadmium_core::parts::PartRef, ask: EyeAsk) {
        let Some(ws) = &mut self.session.ws else {
            return;
        };
        let done = match ask {
            EyeAsk::Toggle => {
                let hide = !ws.is_hidden(part);
                ws.set_hidden(&[part], hide)
            }
            EyeAsk::Alone => ws.show_alone(part),
            EyeAsk::LookAt => {
                if let Some((lo, hi)) = ws.part_bounds(part) {
                    self.session.camera.frame_part(lo, hi);
                }
                return;
            }
        };
        self.session.parts_changed(done);
    }
}

/// What a click on a part's row asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EyeAsk {
    Toggle,
    Alone,
    LookAt,
}

/// The eye before a part's name.
pub fn eye_button(ui: &mut egui::Ui, hidden: bool) -> Option<EyeAsk> {
    let (icon, color, tip) = if hidden {
        (icons::EYE_SLASH, theme::TEXT_FAINT, "Show")
    } else {
        (icons::EYE, theme::TEXT_WEAK, "Hide")
    };
    let text = egui::RichText::new(icon).size(15.0).color(color);
    let r = ui
        .add(
            egui::Button::new(text)
                .frame(false)
                .min_size(egui::vec2(20.0, 20.0)),
        )
        .on_hover_text(format!("{tip} (Alt+click: solo)"));
    r.clicked().then(|| {
        if ui.input(|i| i.modifiers.alt) {
            EyeAsk::Alone
        } else {
            EyeAsk::Toggle
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::form::RowKind;

    fn session() -> Session {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        s.ws = cadmium_core::workspace::Workspace::new_project("fixture:cube", 64).ok();
        s
    }

    fn ids(f: &Form) -> Vec<&str> {
        f.rows.iter().map(|r| r.id.as_str()).collect()
    }

    #[test]
    fn a_window_takes_the_place_of_the_one_there_but_not_of_one_moved_away() {
        let mut w = ViewWindows::default();
        w.show(ViewWindow::Light);
        w.show(ViewWindow::Cameras);
        assert!(w.is_open(ViewWindow::Cameras) && !w.is_open(ViewWindow::Light));
        w.open[0].1 = true;
        w.toggle(ViewWindow::Render);
        assert!(w.is_open(ViewWindow::Cameras) && w.is_open(ViewWindow::Render));
        w.toggle(ViewWindow::Render);
        assert!(!w.is_open(ViewWindow::Render));
        assert!(w.close_last() && !w.close_last());
    }

    #[test]
    fn the_light_window_shows_what_applies() {
        let mut s = session();
        let mut w = ViewWindows::default();
        let form = w.build_light(&s);
        assert!(!ids(&form).contains(&"shadow-softness") && !ids(&form).contains(&"angle"));
        let tiles = form
            .rows
            .iter()
            .find(|r| r.kind == RowKind::Tiles)
            .expect("tiles");
        assert_eq!((tiles.index, tiles.options[0].as_str()), (0, "Studio"));
        for (id, i) in [
            ("shadows", -1),
            ("main", 2),
            ("backdrop", 1),
            ("wire", -1),
            ("environment", 4),
        ] {
            w.light_event(&mut s, FormEvent::Act(id.into(), i));
        }
        assert_eq!(s.settings.light.environment, "Sunset");
        let form = w.build_light(&s);
        for id in [
            "shadow-softness",
            "ground-shadow",
            "angle",
            "height",
            "backdrop-blur",
            "wire-opacity",
        ] {
            assert!(ids(&form).contains(&id), "{id}");
        }
        // Every slider changes its own setting, and stays in its range.
        for row in form.rows.iter().filter(|r| r.kind == RowKind::Slider) {
            let before = s.settings.clone();
            let to = row.minimum + (row.maximum - row.minimum) * 0.7;
            w.light_event(&mut s, FormEvent::Edit(row.id.clone(), to));
            assert_ne!(s.settings, before, "{}", row.id);
            let now = w.build_light(&s);
            let now = now
                .rows
                .iter()
                .find(|r| r.id == row.id)
                .expect("still there");
            assert!(
                (now.value - to).abs() < 1e-3,
                "{}: {} {to}",
                row.id,
                now.value
            );
        }
        w.light_event(&mut s, FormEvent::Act("light-reset".into(), 0));
        assert_eq!(s.settings, Default::default());
    }

    #[test]
    fn cameras_are_saved_used_renamed_and_deleted() {
        let mut s = session();
        let mut w = ViewWindows::default();
        let act = |w: &mut ViewWindows, s: &mut Session, id: &str, i: i32| {
            w.camera_event(s, FormEvent::Act(id.into(), i));
        };
        act(&mut w, &mut s, "axis-b", 1);
        assert_eq!(s.standard_view(), Some(4), "from above");
        act(&mut w, &mut s, "lens", 1);
        act(&mut w, &mut s, "save-camera", 0);
        act(&mut w, &mut s, "lens", 0);
        act(&mut w, &mut s, "axis-a", 0);
        w.camera_event(&mut s, FormEvent::Edit("fov".into(), 70.0));
        assert!((s.settings.field_of_view - 70.0).abs() < 1e-3);
        w.camera_event(&mut s, FormEvent::Text("name.0".into(), "Plan".into()));
        let form = w.build_cameras(&s);
        let item = form
            .rows
            .iter()
            .find(|r| r.id == "camera.0")
            .expect("listed");
        assert_eq!(
            (item.label.as_str(), item.text.as_str()),
            ("Plan", "orthographic")
        );
        act(&mut w, &mut s, "camera.0", -1);
        assert!(s.camera.ortho && s.standard_view() == Some(4));
        // It takes another view, and goes.
        act(&mut w, &mut s, "axis-a", 2);
        act(&mut w, &mut s, "camera.0", 0);
        act(&mut w, &mut s, "axis-a", 0);
        act(&mut w, &mut s, "camera.0", -1);
        assert_eq!(s.standard_view(), Some(2));
        act(&mut w, &mut s, "camera.0", 1);
        assert!(s.ws.as_ref().expect("open").project.view.cameras.is_empty());
        assert!(!ids(&w.build_cameras(&s)).contains(&"name.0"));
    }
}
