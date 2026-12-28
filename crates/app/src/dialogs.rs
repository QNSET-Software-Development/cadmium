//! The menu bar, the status bar, notifications and the dialogs: About, unsaved changes,
//! recovering autosaves, Preferences (with the shortcut list) and Export.

use crate::app::Shell;
use crate::theme::{self, icons};
use crate::view_windows::ViewWindow;
use cadmium_core::keymap::Action;
use cadmium_core::session::PendingAction;

/// A menu entry running `action`, showing its shortcut.
fn item(ui: &mut egui::Ui, shell: &mut Shell, label: &str, action: Action) {
    let mut button = egui::Button::new(label);
    if let Some(key) = shell.session.settings.keymap.text(action) {
        button = button.shortcut_text(key);
    }
    if ui.add(button).clicked() {
        shell.action(action);
        ui.close();
    }
}

/// The largest contents a window inside the application may have: it has to fit, title bar and
/// all, or its last rows and its resize handle are off the screen and out of reach (a small
/// application window, or a large interface zoom).
pub fn window_limit(ctx: &egui::Context) -> egui::Vec2 {
    (ctx.content_rect().size() - egui::vec2(32.0, 72.0)).max(egui::vec2(240.0, 160.0))
}

impl Shell {
    /// The File, Edit, View and Help menus.
    pub fn menu_bar(&mut self, ui: &mut egui::Ui) {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                item(ui, self, "New from mesh\u{2026}", Action::NewFromMesh);
                item(ui, self, "Open project\u{2026}", Action::OpenProject);
                item(ui, self, "Replace mesh\u{2026}", Action::ReplaceMesh);
                item(ui, self, "Import material\u{2026}", Action::ImportMaterial);
                self.import_menu(ui);
                ui.menu_button("Open recent", |ui| {
                    let recent = self.session.settings.recent.clone();
                    for path in &recent {
                        if ui.button(path).clicked() {
                            self.session.request(PendingAction::Open(path.clone()));
                            ui.close();
                        }
                    }
                    if !recent.is_empty() {
                        ui.separator();
                    }
                    if ui
                        .add_enabled(!recent.is_empty(), egui::Button::new("Clear list"))
                        .clicked()
                    {
                        self.session.settings.recent.clear();
                        ui.close();
                    }
                });
                ui.menu_button("Open demo mesh", |ui| {
                    for name in cadmium_mesh::fixtures::NAMES {
                        if ui.button(name.replace('_', " ")).clicked() {
                            self.session.request(PendingAction::Open(format!(
                                "{}{name}",
                                cadmium_core::workspace::FIXTURE_PREFIX
                            )));
                            ui.close();
                        }
                    }
                });
                ui.separator();
                item(ui, self, "Save", Action::Save);
                item(ui, self, "Save as\u{2026}", Action::SaveAs);
                item(ui, self, "Export textures\u{2026}", Action::ExportTextures);
                item(ui, self, "Export model\u{2026}", Action::ExportModel);
                item(
                    ui,
                    self,
                    "Save image of the view\u{2026}",
                    Action::SavePicture,
                );
                ui.separator();
                item(ui, self, "Project files\u{2026}", Action::ProjectFiles);
                ui.separator();
                item(ui, self, "Preferences\u{2026}", Action::Preferences);
                if ui.button("Quit").clicked() {
                    self.session.request(PendingAction::Quit);
                    ui.close();
                }
            });
            ui.menu_button("Edit", |ui| {
                let (undo, redo) = self.session.ws.as_ref().map_or((None, None), |w| {
                    (
                        w.history.undo_label().map(str::to_owned),
                        w.history.redo_label().map(str::to_owned),
                    )
                });
                for (label, action, what) in
                    [(undo, Action::Undo, "Undo"), (redo, Action::Redo, "Redo")]
                {
                    let text = match &label {
                        Some(l) => format!("{what} {l}"),
                        None => what.to_owned(),
                    };
                    let mut button = egui::Button::new(text);
                    if let Some(key) = self.session.settings.keymap.text(action) {
                        button = button.shortcut_text(key);
                    }
                    if ui.add_enabled(label.is_some(), button).clicked() {
                        self.action(action);
                        ui.close();
                    }
                }
                ui.separator();
                item(ui, self, "New paint layer", Action::AddPaintLayer);
                item(ui, self, "New fill layer", Action::AddFillLayer);
                if ui.button("New filter layer").clicked() {
                    self.add_layer("filter");
                    ui.close();
                }
                item(ui, self, "New group", Action::AddGroup);
                ui.menu_button("New decal", |ui| self.decal_menu(ui));
                ui.menu_button("New procedural layer", |ui| self.pattern_menu(ui));
                ui.separator();
                item(ui, self, "Cut layers", Action::CutLayers);
                item(ui, self, "Copy layers", Action::CopyLayers);
                item(ui, self, "Paste layers", Action::PasteLayers);
                item(ui, self, "Paste as linked copies", Action::PasteLinked);
                item(ui, self, "Duplicate layers", Action::DuplicateLayers);
                item(ui, self, "Group selected layers", Action::GroupLayers);
                item(ui, self, "Flattened copy", Action::FlattenLayers);
                item(
                    ui,
                    self,
                    "Show only the selected layers",
                    Action::SoloLayers,
                );
                item(ui, self, "Lock or unlock", Action::LockLayers);
                item(ui, self, "Delete layers", Action::DeleteLayers);
                ui.separator();
                let editing = self
                    .session
                    .ws
                    .as_ref()
                    .is_some_and(|ws| ws.quick_mask_editing());
                item(
                    ui,
                    self,
                    if editing {
                        "Quick mask: done"
                    } else {
                        "Paint quick mask"
                    },
                    Action::QuickMask,
                );
                item(ui, self, "Invert quick mask", Action::QuickMaskInvert);
                item(ui, self, "Clear quick mask", Action::QuickMaskClear);
                ui.separator();
                item(
                    ui,
                    self,
                    "Keyboard shortcuts\u{2026}",
                    Action::ShowShortcuts,
                );
            });
            ui.menu_button("View", |ui| {
                item(ui, self, "Frame model", Action::FrameModel);
                ui.menu_button("Look from", |ui| {
                    item(ui, self, "Front", Action::ViewFront);
                    item(ui, self, "Back", Action::ViewBack);
                    item(ui, self, "Left", Action::ViewLeft);
                    item(ui, self, "Right", Action::ViewRight);
                    item(ui, self, "Top", Action::ViewTop);
                    item(ui, self, "Bottom", Action::ViewBottom);
                });
                item(
                    ui,
                    self,
                    "Perspective / orthographic",
                    Action::TogglePerspective,
                );
                item(ui, self, "Save this view", Action::SaveCamera);
                if ui.button("Cameras\u{2026}").clicked() {
                    self.windows.show(ViewWindow::Cameras);
                    ui.close();
                }
                ui.separator();
                if ui.button("Light and background\u{2026}").clicked() {
                    self.windows.show(ViewWindow::Light);
                    ui.close();
                }
                if ui.button("Display and effects\u{2026}").clicked() {
                    self.windows.show(ViewWindow::Display);
                    ui.close();
                }
                if ui.button("Path tracing and images\u{2026}").clicked() {
                    self.windows.show(ViewWindow::Render);
                    ui.close();
                }
                item(ui, self, "Toggle path tracing", Action::TogglePathTracing);
                item(ui, self, "Toggle shadows", Action::ToggleShadows);
                item(ui, self, "Toggle wireframe", Action::ToggleWireframe);
                item(ui, self, "Toggle ground grid", Action::ToggleGrid);
                ui.separator();
                item(ui, self, "Graph editor", Action::GraphEditor);
                ui.separator();
                item(
                    ui,
                    self,
                    "Show only the active Texture Set",
                    Action::IsolateSet,
                );
                item(ui, self, "Show all parts", Action::ShowAllParts);
                ui.separator();
                ui.menu_button("Show", |ui| {
                    if crate::viewport::look_rows(ui, &mut self.session, 0) {
                        ui.close();
                    }
                });
                ui.separator();
                item(ui, self, "Zoom in", Action::ZoomIn);
                item(ui, self, "Zoom out", Action::ZoomOut);
                item(ui, self, "Actual size", Action::ZoomReset);
                ui.separator();
                ui.menu_button("Panels", |ui| {
                    use cadmium_core::layout::PanelKind;
                    for panel in PanelKind::ALL {
                        let floating = self.session.settings.layout.is_floating(panel);
                        let label = if floating {
                            format!("{} (in its own window)", panel.title())
                        } else {
                            panel.title().to_owned()
                        };
                        if ui.button(label).clicked() {
                            let ctx = ui.ctx().clone();
                            self.show_panel(&ctx, panel);
                            ui.close();
                        }
                    }
                    ui.separator();
                    let any = !self.session.settings.layout.floating.is_empty();
                    if ui
                        .add_enabled(any, egui::Button::new("Dock all floating panels"))
                        .clicked()
                    {
                        self.session.settings.layout.dock_all();
                        ui.close();
                    }
                });
                if ui.button("Reset panel layout").clicked() {
                    self.reset_layout(ui.ctx());
                    ui.close();
                }
            });
            ui.menu_button("Plugins", |ui| self.plugins_menu(ui));
            ui.menu_button("Help", |ui| {
                item(ui, self, "Find a command\u{2026}", Action::FindCommand);
                item(ui, self, "Shortcut reference", Action::ShowShortcuts);
                if ui.button("First steps").clicked() {
                    self.start.steps = true;
                    ui.close();
                }
                if ui.button("Start window").clicked() {
                    self.start.welcome = true;
                    ui.close();
                }
                ui.separator();
                if ui.button("Show log folder").clicked() {
                    self.show_log_folder();
                    ui.close();
                }
                if ui.button("About Cadmium").clicked() {
                    self.about_open = true;
                    ui.close();
                }
            });
        });
    }

    /// Opens the folder with this run's log and the crash reports in the system's file manager
    /// (what belongs with a problem report).
    fn show_log_folder(&mut self) {
        use cadmium_core::session::Level;
        let Some(dir) = cadmium_core::diagnostics::dir() else {
            self.session
                .notify(Level::Info, "No log folder in this run.");
            return;
        };
        let _ = std::fs::create_dir_all(&dir);
        self.show_folder(&dir);
    }

    /// Opens `dir` in the system's file manager.
    pub fn show_folder(&mut self, dir: &std::path::Path) {
        use cadmium_core::session::Level;
        // A scripted run opens nothing on the desktop.
        if self.automation.is_some() {
            self.session
                .notify(Level::Info, format!("Log folder: {}", dir.display()));
            return;
        }
        let program = if cfg!(windows) {
            "explorer"
        } else if cfg!(target_os = "macos") {
            "open"
        } else {
            "xdg-open"
        };
        match std::process::Command::new(program).arg(dir).spawn() {
            Ok(_) => {}
            Err(e) => self.session.notify(
                Level::Warn,
                format!("Could not open {}: {e}", dir.display()),
            ),
        }
    }

    /// The file, Texture Set, pointer position, job progress and GPU along the bottom.
    pub fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 16.0;
            let s = &self.session;
            let small = |t: String| egui::RichText::new(t).size(theme::SMALL_FONT_SIZE);
            match &s.ws {
                Some(ws) => {
                    ui.label(small(format!(
                        "{}{}",
                        ws.display_name(),
                        if ws.modified { " \u{2022}" } else { "" }
                    )));
                    let set = &ws.project.texture_sets[ws.active_set];
                    ui.label(
                        small(format!(
                            "{} \u{b7} {}",
                            set.material,
                            ws.resolution_label(ws.active_set)
                        ))
                        .color(theme::TEXT_WEAK),
                    );
                }
                // (While a job has the project, the job below says what is going on.)
                None if s.busy() => {}
                None => {
                    ui.label(small("No project".into()));
                }
            }
            if let Some(h) = s.hover {
                ui.label(
                    egui::RichText::new(format!(
                        "{:.3}, {:.3}, {:.3}",
                        h.position.x, h.position.y, h.position.z
                    ))
                    .monospace()
                    .size(theme::SMALL_FONT_SIZE)
                    .color(theme::TEXT_WEAK),
                );
            }
            let mut cancel = false;
            if s.is_saving() {
                ui.label(small("Saving\u{2026}".into()));
                ui.spinner();
            }
            if let Some(job) = &s.job {
                ui.label(small(format!("{}\u{2026}", job.label)));
                if let Some(p) = &job.progress {
                    ui.add(
                        egui::ProgressBar::new(p.fraction())
                            .desired_width(120.0)
                            .desired_height(8.0),
                    );
                    cancel = ui.small_button("Cancel").clicked();
                } else {
                    ui.spinner();
                }
            }
            if cancel {
                self.session.cancel_bake();
            }
            // What the mouse does, where nothing is going on and there is room for it.
            // (Not beside the graph editor, which has its own ways.)
            let s = &self.session;
            let flat = match self.center_tab {
                0 => Some(false),
                1 => Some(true),
                2 => Some(s.uv.hover_uv.is_some()),
                _ => None,
            };
            let idle = s.ws.is_some() && s.job.is_none() && s.plugins.tool().is_none();
            if let Some(flat) = flat.filter(|_| idle) {
                let hint = match s.by_hand_hint(flat) {
                    Some(hint) => hint.to_owned(),
                    None => crate::viewport::mouse_hint(s.settings.paint.tool, flat),
                };
                let font = egui::FontId::proportional(theme::SMALL_FONT_SIZE);
                let width = ui.painter().layout_no_wrap(hint.clone(), font, theme::TEXT);
                if width.size().x + 260.0 < ui.available_width() {
                    ui.label(small(hint).color(theme::TEXT_FAINT));
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(&self.session.gpu_label)
                        .size(theme::SMALL_FONT_SIZE)
                        .color(theme::TEXT_FAINT),
                );
            });
        });
    }

    /// Notifications in the bottom right corner of the views (clear of the panels beside
    /// them), newest at the bottom.
    pub fn toasts(&mut self, ctx: &egui::Context) {
        let now = std::time::Instant::now();
        self.session.toasts.retain(|t| t.until > now);
        if self.session.toasts.is_empty() {
            return;
        }
        let views = self.center_rect.unwrap_or_else(|| ctx.content_rect());
        egui::Area::new(egui::Id::new("toasts"))
            .pivot(egui::Align2::RIGHT_BOTTOM)
            // (Above the line at the foot of the view that says what is painted with what.)
            .fixed_pos(views.right_bottom() - egui::vec2(12.0, 44.0))
            .order(egui::Order::Foreground)
            .interactable(false)
            .show(ctx, |ui| {
                ui.set_max_width((views.width() - 24.0).clamp(160.0, 420.0));
                for t in &self.session.toasts {
                    egui::Frame::new()
                        .fill(theme::BG_WIDGET)
                        .stroke(egui::Stroke::new(1.0, theme::BORDER))
                        .corner_radius(6)
                        .inner_margin(egui::Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(theme::level_icon(t.level))
                                        .color(theme::level_color(t.level)),
                                );
                                ui.add(egui::Label::new(&t.text).wrap());
                            });
                        });
                    ui.add_space(4.0);
                }
            });
    }

    /// The modal dialogs and the Preferences and Export windows.
    pub fn dialogs(&mut self, ctx: &egui::Context) {
        self.unsaved_prompt(ctx);
        self.uv_prompt(ctx);
        self.recovery_prompt(ctx);
        if self.about_open {
            let wordmark = self.wordmark.texture(ctx);
            let r = egui::Modal::new(egui::Id::new("about")).show(ctx, |ui| {
                ui.set_width(420.0);
                ui.vertical_centered(|ui| {
                    crate::splash::show_wordmark(ui, wordmark.as_ref(), 360.0);
                });
                ui.add_space(8.0);
                ui.label(cadmium_core::diagnostics::version());
                ui.label("Open-source 3D texture painter.");
                ui.label(cadmium_core::diagnostics::credit());
                ui.label(egui::RichText::new(&self.session.gpu_label).color(theme::TEXT_WEAK));
                ui.add_space(8.0);
                ui.button("Close").clicked()
            });
            if r.inner || r.should_close() {
                self.about_open = false;
            }
        }
        self.start_windows(ctx);
        self.preferences(ctx);
        self.export_window(ctx);
        self.files_window(ctx);
        self.plugin_windows(ctx);
        self.find_window(ctx);
    }

    fn unsaved_prompt(&mut self, ctx: &egui::Context) {
        let prompt = match (&self.session.pending, &self.session.ws) {
            (Some(PendingAction::Quit), Some(ws)) => {
                format!("Save the changes to {} before quitting?", ws.display_name())
            }
            (Some(PendingAction::Open(target)), Some(ws)) => format!(
                "Save the changes to {} before opening {}?",
                ws.display_name(),
                cadmium_core::session::short_name(target)
            ),
            (Some(PendingAction::Recover(r)), Some(ws)) => format!(
                "Save the changes to {} before recovering {}?",
                ws.display_name(),
                r.note.name
            ),
            _ => return,
        };
        let mut answer = None;
        let r = egui::Modal::new(egui::Id::new("unsaved")).show(ctx, |ui| {
            ui.set_width(420.0);
            ui.heading("Unsaved changes");
            ui.add(egui::Label::new(prompt).wrap());
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui.button("Save").clicked() {
                    answer = Some(0);
                }
                if ui.button("Don't save").clicked() {
                    answer = Some(1);
                }
                if ui.button("Cancel").clicked() {
                    answer = Some(2);
                }
            });
        });
        if r.should_close() && answer.is_none() {
            answer = Some(2);
        }
        if let Some(answer) = answer
            && let Some(action) = self.session.pending.take()
        {
            match answer {
                0 => self.session.save(false, Some(action)),
                1 => self.session.perform(action),
                _ => {}
            }
        }
    }

    /// Asks how a mesh's UVs outside the 0-1 square are to be read (folded is the first, the
    /// usual answer for a layout that looks tiled).
    fn uv_prompt(&mut self, ctx: &egui::Context) {
        let Some(q) = &self.session.uv_question else {
            return;
        };
        let name = cadmium_core::session::short_name(&q.target);
        let odd = q.stats.crossing + q.stats.outside_range;
        let what = format!(
            "{name}: {} of {} triangles lie outside the 0\u{2013}1 square; {odd} cross a tile edge or lie beyond the UDIM range. As UDIM: {} tile{}.",
            q.stats.outside_square,
            q.stats.triangles,
            q.stats.tiles,
            if q.stats.tiles == 1 { "" } else { "s" }
        );
        let mut answer = None;
        let r = egui::Modal::new(egui::Id::new("uv-tiles")).show(ctx, |ui| {
            ui.set_width(460.0);
            ui.heading("How should the UVs be read?");
            ui.add(egui::Label::new(what).wrap());
            ui.add_space(6.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(
                        "Fold into 0\u{2013}1: one texture, repeated. For tiling textures, and shells moved outside the square (mirrored, stacked).",
                    )
                    .size(theme::SMALL_FONT_SIZE)
                    .color(theme::TEXT_WEAK),
                )
                .wrap(),
            );
            ui.add(
                egui::Label::new(
                    egui::RichText::new(
                        "UDIM tiles: one texture and one exported file per tile.",
                    )
                    .size(theme::SMALL_FONT_SIZE)
                    .color(theme::TEXT_WEAK),
                )
                .wrap(),
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                // Folding is the usual answer: it is marked, and Enter chooses it.
                let fold = ui.add(egui::Button::new("Fold into 0\u{2013}1").selected(true));
                if fold.clicked() || ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    answer = Some(Some(true));
                }
                if ui.button("Paint as UDIM tiles").clicked() {
                    answer = Some(Some(false));
                }
                if ui.button("Cancel").clicked() {
                    answer = Some(None);
                }
            });
        });
        if r.should_close() && answer.is_none() {
            answer = Some(None);
        }
        if let Some(answer) = answer {
            self.session.answer_uvs(answer);
        }
    }

    fn recovery_prompt(&mut self, ctx: &egui::Context) {
        // (Not over the question what becomes of the open project, nor while one is recovered.)
        let s = &self.session;
        if s.recoverable.is_empty() || s.pending.is_some() || s.job.is_some() {
            return;
        }
        let mut recover = None;
        let mut discard = None;
        let mut later = false;
        egui::Modal::new(egui::Id::new("recover")).show(ctx, |ui| {
            ui.set_width(480.0);
            ui.heading("Recover unsaved work?");
            ui.add(egui::Label::new("Cadmium did not close normally. Autosaves:").wrap());
            for (i, r) in self.session.recoverable.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        // (Names and paths may be long: they leave the buttons their room.)
                        ui.set_max_width(ui.available_width() - 160.0);
                        ui.add(egui::Label::new(&r.note.name).truncate());
                        let path = r
                            .note
                            .project_path
                            .as_ref()
                            .map_or_else(|| "never saved".to_owned(), |p| p.display().to_string());
                        let when = cadmium_core::words::ago(r.saved.elapsed().unwrap_or_default());
                        let when = match r.saved_since {
                            true => format!("Autosaved {when}, before the project was last saved."),
                            false => format!("Autosaved {when}"),
                        };
                        let path = egui::RichText::new(path)
                            .size(theme::SMALL_FONT_SIZE)
                            .color(theme::TEXT_WEAK);
                        ui.add(egui::Label::new(path).truncate());
                        let color = if r.saved_since {
                            theme::WARN
                        } else {
                            theme::TEXT_WEAK
                        };
                        let when = egui::RichText::new(when)
                            .size(theme::SMALL_FONT_SIZE)
                            .color(color);
                        ui.add(egui::Label::new(when).wrap());
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Discard").clicked() {
                            discard = Some(i);
                        }
                        if ui.button("Recover").clicked() {
                            recover = Some(i);
                        }
                    });
                });
            }
            if let Some(dir) = cadmium_core::diagnostics::dir() {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!("Logs and crash reports: {}", dir.display()))
                            .size(theme::SMALL_FONT_SIZE)
                            .color(theme::TEXT_FAINT),
                    )
                    .wrap(),
                );
            }
            ui.add_space(8.0);
            if ui.button("Decide later").clicked() {
                later = true;
            }
        });
        if let Some(i) = recover {
            let r = self.session.recoverable[i].clone();
            self.session.request(PendingAction::Recover(Box::new(r)));
        } else if let Some(i) = discard {
            let r = self.session.recoverable.remove(i);
            cadmium_core::recovery::Recovery::discard(&r);
        } else if later {
            self.session.recoverable.clear();
        }
    }

    fn preferences(&mut self, ctx: &egui::Context) {
        let Some(tab) = self.prefs_tab else {
            self.panels.capture = None;
            self.panels.plugin_capture = None;
            return;
        };
        let mut open = true;
        let mut tab = tab;
        let most = window_limit(ctx);
        egui::Window::new("Preferences")
            .open(&mut open)
            .pivot(egui::Align2::CENTER_CENTER)
            .default_pos(ctx.content_rect().center())
            .collapsible(false)
            .resizable(true)
            .default_size(egui::vec2(560.0, 620.0).min(most))
            .max_size(most)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .add(egui::Button::selectable(
                            tab == 0,
                            format!("{}  General", icons::SUN),
                        ))
                        .clicked()
                    {
                        tab = 0;
                    }
                    if ui
                        .add(egui::Button::selectable(
                            tab == 1,
                            format!("{}  Keyboard", icons::GRID),
                        ))
                        .clicked()
                    {
                        tab = 1;
                    }
                });
                ui.separator();
                let (name, form) = if tab == 0 {
                    ("prefs", self.panels.build_prefs(&self.session))
                } else {
                    ("keys", self.panels.build_keys(&self.session))
                };
                let events = self.form_parts(ui, name, ("prefs", tab), &form);
                self.apply_form(name, events);
            });
        self.prefs_tab = open.then_some(tab);
    }

    fn files_window(&mut self, ctx: &egui::Context) {
        if !self.files.open {
            return;
        }
        let mut open = true;
        let most = window_limit(ctx);
        egui::Window::new("Project files")
            .open(&mut open)
            .pivot(egui::Align2::CENTER_CENTER)
            .default_pos(ctx.content_rect().center())
            .collapsible(false)
            .resizable(true)
            .default_size(egui::vec2(560.0, 560.0).min(most))
            .max_size(most)
            .show(ctx, |ui| {
                let form = self.files.build(&self.session);
                let events = self.form_parts(ui, "files", "files", &form);
                self.apply_form("files", events);
            });
        if !open {
            self.files.open = false;
        }
    }

    fn export_window(&mut self, ctx: &egui::Context) {
        if !self.export.open {
            return;
        }
        let mut open = true;
        let most = window_limit(ctx);
        egui::Window::new("Export")
            .open(&mut open)
            .pivot(egui::Align2::CENTER_CENTER)
            .default_pos(ctx.content_rect().center())
            .collapsible(false)
            .resizable(true)
            .default_size(egui::vec2(560.0, 640.0).min(most))
            .max_size(most)
            .show(ctx, |ui| {
                let form = self.export.build(&self.session);
                let events = self.form_parts(ui, "export", "export", &form);
                self.apply_form("export", events);
            });
        if !open {
            self.export.open = false;
        }
    }
}
