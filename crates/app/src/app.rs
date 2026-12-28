//! The shell: the egui app around a [`Session`]. Each frame it collects finished jobs, applies
//! shortcuts, draws the menus, the dock, the 3D and 2D views and the dialogs (each view feeding
//! its pointer input to the session and showing what the session rendered), and routes what the
//! user changed in the panels back to the session.

use crate::form::FormEvent;
use crate::form_ui::FormUi;
use crate::gpu_textures::GpuTextures;
use crate::theme::{self, icons};
use cadmium_core::keymap::{Action, Key, KeyPress};
use cadmium_core::session::{PendingAction, Session};
use eframe::egui_wgpu;
use std::collections::HashSet;
use std::time::Duration;

/// How often changed settings are written to disk.
const SETTINGS_SAVE_INTERVAL: Duration = Duration::from_secs(10);

/// Shell state next to the session.
pub struct Shell {
    pub session: Session,
    pub textures: GpuTextures,
    pub forms: FormUi,
    pub panels: crate::panels::Panels,
    pub bake: crate::bake::BakePanel,
    pub export: crate::export::ExportDialog,
    pub files: crate::files::FilesDialog,
    pub plugins: crate::plugins::PluginsWindow,
    pub layers: crate::layers::LayerList,
    pub view: crate::viewport::View3d,
    pub uv: crate::uv::UvView,
    pub graph: crate::graph_editor::GraphEditor,
    pub start: crate::start::StartWindows,
    pub find: crate::find::Find,
    /// Keys held down (for hold-to-use shortcuts such as the image transform key).
    pub held: HashSet<Key>,
    /// 0: the 3D view; 1: the 2D view; 2: both, side by side.
    pub center_tab: u8,
    /// Where the views are in the window (notifications appear in their corner, clear of the
    /// panels).
    pub center_rect: Option<egui::Rect>,
    pub about_open: bool,
    /// The splash screen, while the application starts (see `splash.rs`).
    pub splash: Option<crate::splash::Splash>,
    /// The wordmark, for the splash screen and the About window.
    pub wordmark: crate::splash::Wordmark,
    /// The Preferences window's tab while it is open (0 General, 1 Keyboard).
    pub prefs_tab: Option<u8>,
    /// Height of the layer list above the layer properties.
    pub layer_list_height: f32,
    /// Where and how large each floating panel's window was opened (see `dock.rs`).
    pub floating_windows: std::collections::HashMap<
        cadmium_core::layout::PanelKind,
        (Option<egui::Pos2>, egui::Vec2),
    >,
    pub automation: Option<crate::automation::Automation>,
    /// Settings are not saved (scripted runs without a settings file of their own).
    pub ephemeral: bool,
    /// The last copy the system's clipboard was told of.
    clipboard_told: u64,
    /// A UI script runs the application: no window of it may take the focus.
    pub scripted: bool,
    /// The settings as last written to disk, and when they were last compared with the
    /// current ones (changes are saved as they are made, not only on a clean exit).
    saved_settings: Option<cadmium_core::settings::Settings>,
    settings_checked: std::time::Instant,
    /// Quitting: the window may close.
    closing: bool,
    /// A text field had the keyboard at the end of the last frame.
    was_typing: bool,
    /// The light and the cameras, over the 3D view.
    pub windows: crate::view_windows::ViewWindows,
    /// What is searched for in the list of the model's parts.
    pub part_search: String,
    title: String,
    /// The window had the focus in the last frame.
    focused: bool,
    effects_prepared: bool,
    /// Files dropped on the window that are waiting for the pointer's place.
    drops: Option<Drops>,
}

/// Files dropped on the window.
struct Drops {
    paths: Vec<std::path::PathBuf>,
    since: std::time::Instant,
    /// The pointer was heard of since.
    found: bool,
}

impl Drops {
    fn new(paths: Vec<std::path::PathBuf>) -> Self {
        Drops {
            paths,
            since: std::time::Instant::now(),
            found: false,
        }
    }
}

impl std::fmt::Debug for Shell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shell")
            .field("session", &self.session)
            .finish_non_exhaustive()
    }
}

impl Shell {
    pub fn new(session: Session, render: egui_wgpu::RenderState) -> Self {
        let mut forms = FormUi::default();
        forms.folds.clone_from(&session.settings.folds);
        Shell {
            session,
            textures: GpuTextures::new(render),
            forms,
            panels: Default::default(),
            bake: Default::default(),
            export: Default::default(),
            files: Default::default(),
            plugins: Default::default(),
            focused: true,
            effects_prepared: false,
            layers: Default::default(),
            view: Default::default(),
            uv: Default::default(),
            graph: Default::default(),
            start: Default::default(),
            find: Default::default(),
            held: HashSet::new(),
            center_tab: 0,
            center_rect: None,
            about_open: false,
            splash: None,
            wordmark: Default::default(),
            prefs_tab: None,
            layer_list_height: DEFAULT_LAYER_LIST_HEIGHT,
            floating_windows: Default::default(),
            automation: None,
            ephemeral: false,
            clipboard_told: 0,
            scripted: false,
            saved_settings: None,
            settings_checked: std::time::Instant::now(),
            closing: false,
            was_typing: false,
            windows: Default::default(),
            part_search: String::new(),
            title: String::new(),
            drops: None,
        }
    }

    /// Opens what was dropped on the window, once it is known where. (Nothing is heard of the
    /// pointer while files are dragged: it tells where it is right after.)
    fn take_drops(&mut self, ctx: &egui::Context) {
        let Some(drops) = &mut self.drops else { return };
        let there = drops.found || drops.since.elapsed().as_millis() > 400 || self.scripted;
        if !there {
            drops.found = ctx.input(|i| {
                let moved = |e: &egui::Event| matches!(e, egui::Event::PointerMoved(_));
                i.events.iter().any(moved)
            });
            ctx.request_repaint();
            return;
        }
        let known = drops.found || self.scripted;
        let paths = std::mem::take(&mut drops.paths);
        self.drops = None;
        // A plugin's package is installed.
        let (packages, paths): (Vec<_>, Vec<_>) = paths.into_iter().partition(|p| {
            p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case(cadmium_plugins::package::EXTENSION))
        });
        for package in &packages {
            self.install_plugin(package);
        }
        if paths.is_empty() {
            return;
        }
        let hit = self.session.hover.filter(|_| known);
        self.session.dropped_at(&paths, hit.as_ref());
    }

    /// Runs a menu or shortcut action.
    pub fn action(&mut self, action: Action) {
        match self.session.run_action(action) {
            Some(Action::Preferences) => self.prefs_tab = Some(0),
            Some(Action::ShowShortcuts) => self.prefs_tab = Some(1),
            Some(Action::ExportTextures) => self.export.show(false),
            Some(Action::ExportModel) => self.export.show(true),
            Some(Action::ProjectFiles) => self.files.show(&mut self.session),
            Some(Action::GraphEditor) => self.graph.toggle(&self.session),
            Some(Action::NewFromMesh) => self.new_project(),
            Some(Action::FindCommand) => self.find.show(),
            _ => {}
        }
    }

    /// Routes what changed in panel `form` to its handlers.
    pub fn apply_form(&mut self, form: &str, events: Vec<FormEvent>) {
        let s = &mut self.session;
        // A text that was just added is typed in at once.
        self.forms.text_wanted |= std::mem::take(&mut s.text_wanted);
        if s.settings.folds != self.forms.folds {
            s.settings.folds.clone_from(&self.forms.folds);
        }
        for event in events {
            match (form, event) {
                ("files", FormEvent::Act(id, i)) => self.files.act(s, &id, i),
                ("export", FormEvent::Edit(id, v)) => self.export.edit(s, &id, v),
                ("export", FormEvent::Act(id, i)) => self.export.act(s, &id, i),
                ("export", FormEvent::Text(id, t)) => self.export.text(s, &id, &t),
                ("bake", FormEvent::Edit(id, v)) => self.bake.edit(s, &id, v),
                ("bake", FormEvent::Act(id, i)) => self.bake.act(s, &id, i),
                ("bake", FormEvent::Text(id, t)) => self.bake.text(s, &id, &t),
                ("bake", FormEvent::Released) => s.seal_edit(),
                ("uv", FormEvent::Edit(id, v)) => crate::uv_panel::edit(s, &id, v),
                ("uv", FormEvent::Act(id, i)) => {
                    crate::uv_panel::act(s, &id, i);
                    // (Where it is done has to be seen.)
                    let elsewhere = match id.as_str() {
                        "mark-seams" => s.marks_seams() && self.center_tab == 1,
                        "arrange" => s.arranging().is_some() && self.center_tab == 0,
                        _ => false,
                    };
                    if elsewhere {
                        self.center_tab = 2;
                    }
                }
                ("uv", FormEvent::Text(id, t)) => crate::uv_panel::text(s, &id, &t),
                ("uv", _) => {}
                (_, FormEvent::Edit(id, v)) => self.panels.edit(s, form, &id, v),
                (_, FormEvent::Act(id, i)) => self.panels.act(s, form, &id, i),
                (_, FormEvent::Text(id, t)) => self.panels.text(s, form, &id, &t),
                (_, FormEvent::Color(id, c)) => self.panels.color(s, form, &id, c),
                (_, FormEvent::Released) => self.panels.released(s, form),
            }
        }
        if let Some(graph) = self.panels.open_graph.take() {
            self.graph.show(graph);
        }
        if let Some(panel) = self.panels.show_panel.take() {
            self.session.settings.layout.show(panel);
        }
    }

    /// Shortcuts: key presses while no text field has the keyboard.
    fn keys(&mut self, ctx: &egui::Context) {
        self.keys_in(ctx, true);
    }

    /// The shortcuts pressed in the window `ctx` is showing. The main window also keeps which
    /// keys are `held` (for hold-to-use shortcuts, which work on its views); a floating
    /// panel's window passes its presses on and leaves that alone.
    pub fn keys_in(&mut self, ctx: &egui::Context, held: bool) {
        // A dialog asking a question has the keyboard: no shortcut edits the project under it.
        let modal = self.session.pending.is_some()
            || self.session.uv_question.is_some()
            || !self.session.recoverable.is_empty()
            || self.about_open
            || self.start.welcome
            || self.find.open
            || self.plugin_has_the_user()
            || self.splash.is_some();
        let typing = ctx.egui_wants_keyboard_input() || modal;
        let events: Vec<egui::Event> = ctx.input(|i| i.events.clone());
        for event in events {
            // (The window tells of these as what they do, not as keys.)
            let clipboard = |key| (key, true, false, egui::Modifiers::COMMAND);
            let (key, pressed, repeat, modifiers) = match event {
                egui::Event::Key {
                    key,
                    pressed,
                    repeat,
                    modifiers,
                    ..
                } => (key, pressed, repeat, modifiers),
                egui::Event::Copy => clipboard(egui::Key::C),
                egui::Event::Cut => clipboard(egui::Key::X),
                egui::Event::Paste(_) => clipboard(egui::Key::V),
                _ => continue,
            };
            let Some(key) = crate::keys::key_of(key) else {
                continue;
            };
            if !pressed {
                self.held.remove(&key);
                continue;
            }
            let modifiers = crate::keys::modifiers_of(modifiers);
            // Recording a shortcut in Preferences takes the press.
            if !repeat && self.panels.record_key(&mut self.session, key, modifiers) {
                continue;
            }
            // Escape closes the Export or Preferences window (when it did not just leave a
            // text field: that Escape was the field's).
            if key == Key::Escape
                && modifiers == cadmium_core::keymap::Modifiers::NONE
                && !self.was_typing
                && !modal
                && self.close_top_window()
            {
                continue;
            }
            if typing {
                continue;
            }
            if matches!(key, Key::Escape | Key::Enter)
                && modifiers == cadmium_core::keymap::Modifiers::NONE
                && !modal
                && self.session.by_hand_key(key == Key::Enter)
            {
                continue;
            }
            // The graph editor's canvas has some keys of its own while it was clicked last.
            if held && self.graph.has_keys() && self.graph.key(&mut self.session, key, modifiers) {
                continue;
            }
            if held {
                self.held.insert(key);
            }
            let press = KeyPress {
                key,
                modifiers,
                repeat,
            };
            match self.session.settings.keymap.triggered(press, false) {
                Some(Action::TransformImage) => {}
                None => {
                    if let Some((plugin, entry)) = self.session.plugin_action_for(press) {
                        self.session.run_plugin_action(&plugin, &entry);
                    }
                }
                Some(action) => self.action(action),
            }
        }
        // A key let go while the window was not looking (it lost the focus) is not held.
        if held {
            self.held.retain(|&k| {
                crate::keys::egui_key(k).is_some_and(|key| ctx.input(|i| i.key_down(key)))
            });
        }
    }

    /// After layers were copied: puts their names on the system's clipboard. ("Paste" only reaches
    /// the application while there is something there.) A script leaves the user's clipboard alone.
    fn tell_clipboard(&mut self, ctx: &egui::Context) {
        if self.clipboard_told == self.session.clipboard_generation {
            return;
        }
        self.clipboard_told = self.session.clipboard_generation;
        let (layers, mask) = &self.session.layer_clips;
        if let Some(clip) = layers.as_ref().or(mask.as_ref())
            && !self.ephemeral
        {
            ctx.copy_text(clip.label());
        }
    }

    /// Writes the settings to disk if they changed since they were last written.
    fn save_settings(&mut self) {
        if self.ephemeral || self.saved_settings.as_ref() == Some(&self.session.settings) {
            return;
        }
        crate::persist::save(&self.session.settings);
        self.saved_settings = Some(self.session.settings.clone());
    }

    /// Saves changed settings every few seconds: a preset, a smart material or a shortcut made
    /// an hour ago must not depend on the application closing cleanly.
    fn keep_settings_saved(&mut self) {
        if self.saved_settings.is_none() {
            // What was loaded is what is on disk.
            self.saved_settings = Some(self.session.settings.clone());
        }
        if self.settings_checked.elapsed() >= SETTINGS_SAVE_INTERVAL {
            self.settings_checked = std::time::Instant::now();
            self.save_settings();
        }
    }

    /// Ends the application: a clean exit leaves nothing to recover, and settings are saved.
    pub fn quit(&mut self, ctx: &egui::Context) {
        self.session.forget_recovered();
        if let Some(r) = &mut self.session.recovery {
            r.finish();
        }
        self.save_settings();
        self.closing = true;
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }

    /// The window's close button: closes unless there are unsaved changes (then asks).
    fn close_requested(&mut self, ctx: &egui::Context) {
        if self.closing {
            return;
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        if self.session.ws.as_ref().is_some_and(|w| w.modified) {
            // Asks about the unsaved changes; while the project is being saved or rebuilt it
            // says what it is waiting for (the close button must never do nothing at all).
            self.session.request(PendingAction::Quit);
        } else {
            self.quit(ctx);
        }
    }

    /// Closes the window on top (Export, then Preferences); false when none is open.
    fn close_top_window(&mut self) -> bool {
        if self.start.making.is_some() {
            self.start.making = None;
        } else if self.files.open {
            self.files.open = false;
        } else if self.plugins.open {
            self.plugins.open = false;
        } else if self.export.open {
            self.export.open = false;
        } else if self.prefs_tab.is_some() {
            self.prefs_tab = None;
        } else {
            // (Escape also ends a path: that comes first while one is being made.)
            return self.session.active_path().is_none() && self.windows.close_last();
        }
        true
    }

    /// The form `name`: the rows that stay above and below, and the others scrolling between
    /// them. (`salt` tells one scrolled place from another.)
    pub fn form_parts(
        &mut self,
        ui: &mut egui::Ui,
        name: &str,
        salt: impl std::hash::Hash + std::fmt::Debug + Copy,
        form: &crate::form::Form,
    ) -> Vec<FormEvent> {
        let (above, rows, below) = form.parts();
        let mut events = self.forms.show(ui, name, above);
        if !above.is_empty() {
            ui.add_space(4.0);
            ui.separator();
        }
        if !below.is_empty() {
            egui::Panel::bottom(ui.id().with(("below", salt)))
                .resizable(false)
                .frame(egui::Frame::new().inner_margin(egui::Margin {
                    top: 6,
                    ..Default::default()
                }))
                .show(ui, |ui| events.extend(self.forms.show(ui, name, below)));
        }
        egui::ScrollArea::vertical()
            .id_salt(salt)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // (Clear of the scroll bar, which lies over the contents.)
                ui.set_max_width(ui.available_width() - 6.0);
                events.extend(self.forms.show(ui, name, rows));
            });
        events
    }

    /// The 3D view, the 2D view or both, under their tabs.
    fn center(&mut self, ui: &mut egui::Ui) {
        let rect = ui.max_rect();
        self.center_rect = Some(rect);
        let bar = egui::Rect::from_min_size(rect.min, egui::vec2(rect.width(), 30.0));
        // (Without this the strip shows whatever the window was cleared with.)
        ui.painter().rect_filled(bar, 0.0, theme::BG_DEEP);
        let mut tabs = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(bar.shrink2(egui::vec2(6.0, 3.0)))
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        tabs.spacing_mut().item_spacing.x = 2.0;
        // (In a narrow window the names go, not the tabs.)
        let named = rect.width() >= 340.0;
        for (i, (icon, title)) in [
            (icons::CUBE, "3D View"),
            (icons::GRID, "2D UV View"),
            (icons::FRAME, "3D + 2D"),
        ]
        .iter()
        .enumerate()
        {
            let text = match named {
                true => format!("{icon}  {title}"),
                false => (*icon).to_owned(),
            };
            let mut tab = tabs.add(egui::Button::selectable(self.center_tab == i as u8, text));
            if !named {
                tab = tab.on_hover_text(*title);
            }
            if tab.clicked() {
                self.center_tab = i as u8;
                self.graph.whole = false;
            }
        }
        if tabs
            .add(egui::Button::selectable(
                self.graph.open,
                match named {
                    true => format!("{}  Graph", icons::TREE),
                    false => icons::TREE.to_owned(),
                },
            ))
            .on_hover_text("The graph editor (Shift+G)")
            .clicked()
        {
            self.graph.toggle(&self.session);
        }
        let whole = egui::Rect::from_min_max(egui::pos2(rect.min.x, bar.max.y), rect.max);
        let body = self.graph_below(ui, whole);
        if !body.is_positive() {
            // The graph editor has it all; what the views show is kept up to date.
            self.view.pointer.take_frame();
            self.uv.pointer.take_frame();
            self.session.sync_gpu();
            ui.allocate_rect(rect, egui::Sense::hover());
            return;
        }
        match self.center_tab {
            1 => {
                self.view.pointer.take_frame();
                self.view_uv(ui, body);
                self.uv_tool_shelf(ui, body);
                self.session.sync_gpu();
            }
            2 => {
                let mid = body.center().x;
                let left = egui::Rect::from_min_max(body.min, egui::pos2(mid - 1.0, body.max.y));
                let right = egui::Rect::from_min_max(egui::pos2(mid + 1.0, body.min.y), body.max);
                self.uv.covered.clear();
                self.view_uv(ui, right);
                self.view_3d(ui, left);
                ui.painter()
                    .vline(mid, body.y_range(), egui::Stroke::new(2.0, theme::BORDER));
            }
            _ => {
                self.uv.pointer.take_frame();
                self.view_3d(ui, body);
            }
        }
        self.draw_flat();
        ui.allocate_rect(rect, egui::Sense::hover());
    }

    /// Saves a screenshot the UI script asked for.
    fn screenshots(&mut self, ctx: &egui::Context) {
        crate::automation::save_screenshots(ctx);
    }
}

/// The height the layer list starts at (above the layer's properties).
const DEFAULT_LAYER_LIST_HEIGHT: f32 = 230.0;

impl Shell {
    /// View -> Reset panel layout: every panel back in its place, the columns and the layer
    /// list at their first sizes. egui remembers the width a column was dragged to by the
    /// panel's id: that is forgotten here and now, before the columns are next laid out.
    /// (Forgotten a frame later, the columns had already been shown at their dragged widths
    /// and those written back into the layout that had just been reset: the widths stayed.)
    pub fn reset_layout(&mut self, ctx: &egui::Context) {
        self.session.settings.layout = Default::default();
        self.floating_windows.clear();
        self.layer_list_height = DEFAULT_LAYER_LIST_HEIGHT;
        ctx.memory_mut(|m| {
            for id in ["dock-left", "dock-right"] {
                m.data
                    .remove::<egui::containers::panel::PanelState>(egui::Id::new(id));
            }
        });
    }

    /// Asks for the fonts the names on screen need: the project and its Texture Sets, layers
    /// and images, recent files, presets, and what is being typed.
    fn fonts_for_names(&self, ctx: &egui::Context) {
        let s = &self.session;
        theme::fonts_for(ctx, &self.title);
        if let Some(ws) = &s.ws {
            for set in &ws.project.texture_sets {
                theme::fonts_for(ctx, &set.material);
            }
            ws.project.texture_sets[ws.active_set]
                .walk(&mut |layer, _| theme::fonts_for(ctx, &layer.props.name));
            for r in &ws.project.resources {
                theme::fonts_for(ctx, &r.name);
            }
        }
        for recent in s.settings.recent.iter() {
            theme::fonts_for(ctx, recent);
        }
        for preset in &s.settings.brush_presets {
            theme::fonts_for(ctx, &preset.name);
        }
        for toast in &s.toasts {
            theme::fonts_for(ctx, &toast.text);
        }
        ctx.input(|i| {
            for e in &i.events {
                match e {
                    egui::Event::Text(t) | egui::Event::Paste(t) => theme::fonts_for(ctx, t),
                    egui::Event::Ime(
                        egui::ImeEvent::Preedit { text: t, .. } | egui::ImeEvent::Commit(t),
                    ) => {
                        theme::fonts_for(ctx, t);
                    }
                    _ => {}
                }
            }
        });
    }
}

impl eframe::App for Shell {
    fn raw_input_hook(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
        let Some(a) = &mut self.automation else {
            return;
        };
        let quit = a.drive(ctx, raw);
        let dropped = std::mem::take(&mut a.dropped);
        if !dropped.is_empty() {
            self.drops = Some(Drops::new(dropped));
        }
        if quit {
            self.quit(ctx);
        }
    }

    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let zoom = self.session.settings.ui_scale.clamp(0.5, 3.0);
        if (ctx.zoom_factor() - zoom).abs() > 1e-3 {
            ctx.set_zoom_factor(zoom);
        }
        self.screenshots(ctx);
        let dropped: Vec<std::path::PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_owned())
                .collect()
        });
        if !dropped.is_empty() {
            self.drops = Some(Drops::new(dropped));
        }
        self.take_drops(ctx);
        if ctx.input(|i| i.viewport().close_requested()) {
            self.close_requested(ctx);
        }
        let s = &mut self.session;
        s.poll_job();
        s.walk_history();
        s.poll_files();
        s.poll_picture();
        s.poll_plugins();
        if !self.effects_prepared
            && s.ws.is_some()
            && let Some(renderer) = &s.renderer
        {
            // (Once the first model is shown: starting is not to wait for it.)
            self.effects_prepared = true;
            renderer.prepare_effects();
        }
        let focused = ctx.input(|i| i.focused);
        if focused && !std::mem::replace(&mut self.focused, focused) {
            s.returned_to();
        }
        self.focused = focused;
        s.sync_environment();
        s.sync_display();
        s.maybe_auto_bake();
        s.maybe_autosave();
        self.keep_settings_saved();
        self.keys(ctx);
        self.tell_clipboard(ctx);
        if std::mem::take(&mut self.session.quit_requested) {
            self.quit(ctx);
        }
        // Names in scripts the interface's own fonts lack get the system's fonts (once).
        self.fonts_for_names(ctx);
        let title = self.session.window_title();
        if title != self.title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.title = title;
        }
        // Keep frames coming while something moves on its own; otherwise egui repaints on input.
        let s = &self.session;
        let active = s.job.is_some()
            || s.is_saving()
            || s.making_picture()
            || s.plugins.is_busy()
            || s.ws.as_ref().is_some_and(|w| w.is_painting())
            || !s.toasts.is_empty()
            || self.automation.as_ref().is_some_and(|a| !a.finished);
        ctx.request_repaint_after(if active {
            Duration::from_millis(16)
        } else {
            Duration::from_millis(500)
        });
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        // While the application starts the window is the splash screen.
        if self.splash_screen(ui) {
            self.textures.end_frame();
            self.forms.end_frame();
            return;
        }
        egui::Panel::top("menu")
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_DEEP)
                    .inner_margin(egui::Margin::symmetric(6, 2)),
            )
            .show(ui, |ui| self.menu_bar(ui));
        egui::Panel::bottom("status")
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_DEEP)
                    .inner_margin(egui::Margin::symmetric(10, 4)),
            )
            .show(ui, |ui| self.status_bar(ui));
        self.dock(ui);
        egui::CentralPanel::no_frame().show(ui, |ui| self.center(ui));
        self.float_dragged_tab(&ctx);
        self.floating(&ctx);
        self.dialogs(&ctx);
        self.toasts(&ctx);
        self.textures.end_frame();
        self.forms.end_frame();
        self.was_typing = ctx.egui_wants_keyboard_input();
    }

    fn on_exit(&mut self) {
        // The window closed without going through the shell (e.g. the system ended it).
        if !self.closing {
            self.session.ended_by_the_system();
            self.save_settings();
        }
    }
}
