//! The crash report window: what went wrong, in a window of its own, after Cadmium has
//! stopped. It is shown by the watcher (`watcher.rs`) when the run it waited for crashed, or by
//! a new process (`cadmium --crash-report <file>`) that a crashing unwatched run starts. Either
//! way it is a fresh process: whatever failed (the window, the graphics) is gone with the run.

use crate::theme;
use cadmium_core::diagnostics::{self, Report};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// The facts the window lists, in order, with their labels.
const FACTS: [(&str, &str); 6] = [
    ("Error", "What happened"),
    ("Where", "Where"),
    ("Time", "When"),
    ("Program", "Build"),
    ("Graphics", "Graphics"),
    ("Project", "Project"),
];

/// How the window is shown.
#[derive(Debug, Default)]
pub struct Options {
    /// The arguments "Restart Cadmium" starts the program with.
    pub restart: Vec<String>,
    /// A UI script to drive the window with (tests): it is then never activated, and nothing
    /// it does opens anything on the desktop.
    pub script: Option<String>,
    /// Where the window is put (x, y; tests).
    pub at: Option<[f32; 2]>,
}

/// The lines the window shows under the heading: each fact the report states, labelled.
pub fn summary(report: &Report) -> Vec<(&'static str, String)> {
    FACTS
        .iter()
        .filter_map(|(name, label)| report.fact(name).map(|v| (*label, v.to_owned())))
        .collect()
}

/// Shows the crash report at `path` until the window is closed. Without a window (no graphics
/// at all), a message box says where the report is instead.
pub fn show(path: &Path, options: Options) {
    let report = match std::fs::read_to_string(path) {
        Ok(text) => diagnostics::parse_report(&text),
        Err(e) => diagnostics::parse_report(&format!(
            "{}\n\nError:    the report could not be read ({e})\nLog:      {}\n",
            diagnostics::REPORT_TITLE,
            path.display()
        )),
    };
    let automation = match &options.script {
        Some(file) => match std::fs::read_to_string(file)
            .map_err(|e| e.to_string())
            .and_then(|text| crate::automation::Automation::from_script(&text))
        {
            Ok(a) => Some(a),
            Err(e) => {
                log::error!("crash window script {file}: {e}");
                return;
            }
        },
        None => None,
    };
    let scripted = automation.is_some();
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Cadmium \u{b7} crash report")
        .with_inner_size([780.0, 600.0])
        .with_min_inner_size([560.0, 420.0])
        .with_active(!scripted);
    if let Some(at) = options.at {
        viewport = viewport.with_position(at);
    }
    let native = eframe::NativeOptions {
        viewport,
        centered: options.at.is_none(),
        persist_window: false,
        ..Default::default()
    };
    let window = CrashWindow {
        report,
        path: path.to_owned(),
        restart: options.restart,
        automation,
        copied: None,
        note: None,
        wordmark: Default::default(),
    };
    let shown = eframe::run_native(
        "Cadmium crash report",
        native,
        Box::new(move |cc| {
            theme::install_fonts(&cc.egui_ctx);
            theme::apply(&cc.egui_ctx);
            Ok(Box::new(window))
        }),
    );
    if let Err(e) = shown {
        log::error!("no crash report window: {e}");
        if !scripted {
            diagnostics::error_box(
                "Cadmium crashed",
                &format!("Report saved to:\n{}", path.display()),
            );
        }
    }
}

struct CrashWindow {
    report: Report,
    path: PathBuf,
    restart: Vec<String>,
    automation: Option<crate::automation::Automation>,
    /// When the report was last copied (the button says so for a moment).
    copied: Option<Instant>,
    /// What the last button did, when it could not.
    note: Option<String>,
    wordmark: crate::splash::Wordmark,
}

impl CrashWindow {
    fn scripted(&self) -> bool {
        self.automation.is_some()
    }

    /// Starts Cadmium again (its autosaved work is offered for recovery).
    fn restart(&mut self, ctx: &egui::Context) {
        if self.scripted() {
            log::info!("crash window: restart asked for (not in a scripted run)");
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        let started = std::env::current_exe()
            .and_then(|exe| std::process::Command::new(exe).args(&self.restart).spawn());
        match started {
            Ok(_) => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            Err(e) => self.note = Some(format!("Cadmium could not be started again: {e}")),
        }
    }

    /// Shows the report's file in the file manager.
    fn show_file(&mut self) {
        if self.scripted() {
            log::info!("crash window: the report is {}", self.path.display());
            return;
        }
        let shown = if cfg!(windows) {
            std::process::Command::new("explorer")
                .arg(format!("/select,{}", self.path.display()))
                .spawn()
        } else {
            let folder = self.path.parent().unwrap_or(Path::new("."));
            let program = if cfg!(target_os = "macos") {
                "open"
            } else {
                "xdg-open"
            };
            std::process::Command::new(program).arg(folder).spawn()
        };
        if let Err(e) = shown {
            self.note = Some(format!("The report is {} ({e}).", self.path.display()));
        }
    }
}

impl eframe::App for CrashWindow {
    fn raw_input_hook(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
        if let Some(a) = &mut self.automation
            && a.drive(ctx, raw)
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        crate::automation::save_screenshots(ctx);
        if self
            .copied
            .is_some_and(|t| t.elapsed() < Duration::from_secs(2))
        {
            ctx.request_repaint_after(Duration::from_millis(200));
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let wordmark = self.wordmark.texture(&ctx);
        let small = |text: &str| {
            egui::RichText::new(text)
                .size(theme::SMALL_FONT_SIZE)
                .color(theme::TEXT_FAINT)
        };
        // The buttons along the bottom.
        let mut restart = false;
        let mut show_file = false;
        egui::Panel::bottom("crash-buttons")
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_DEEP)
                    .inner_margin(egui::Margin::symmetric(20, 12)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.button("Restart Cadmium").clicked() {
                        restart = true;
                    }
                    let copied = self
                        .copied
                        .is_some_and(|t| t.elapsed() < Duration::from_secs(2));
                    let label = if copied { "Copied" } else { "Copy report" };
                    if ui.button(label).clicked() {
                        // (Not in a scripted run: the clipboard is the user's.)
                        if self.automation.is_none() {
                            ctx.copy_text(self.report.text.clone());
                        }
                        self.copied = Some(Instant::now());
                    }
                    if ui.button("Show file").clicked() {
                        show_file = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Close").clicked() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    });
                });
                if let Some(note) = &self.note {
                    ui.label(egui::RichText::new(note).color(theme::TEXT_WEAK));
                }
            });
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_PANEL)
                    .inner_margin(egui::Margin::symmetric(22, 18)),
            )
            .show(ui, |ui| {
                crate::splash::show_wordmark(ui, wordmark.as_ref(), 190.0);
                ui.add_space(10.0);
                ui.label(
                    egui::RichText::new("Cadmium crashed")
                        .size(20.0)
                        .color(theme::TEXT),
                );
                ui.add_space(4.0);
                ui.add(
                    egui::Label::new(
                        egui::RichText::new("Autosaved work can be recovered at the next start.")
                            .color(theme::TEXT_WEAK),
                    )
                    .wrap(),
                );
                ui.add_space(12.0);
                egui::Grid::new("crash-facts")
                    .num_columns(2)
                    .spacing([16.0, 6.0])
                    .show(ui, |ui| {
                        for (label, value) in summary(&self.report) {
                            ui.label(egui::RichText::new(label).color(theme::TEXT_WEAK));
                            ui.add(egui::Label::new(&value).wrap());
                            ui.end_row();
                        }
                        ui.label(egui::RichText::new("Report").color(theme::TEXT_WEAK));
                        ui.add(egui::Label::new(self.path.display().to_string()).wrap());
                        ui.end_row();
                    });
                ui.add_space(12.0);
                ui.label(small("Full report"));
                egui::ScrollArea::both()
                    .id_salt("crash-report")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let mut text = self.report.text.as_str();
                        ui.add(
                            egui::TextEdit::multiline(&mut text)
                                .font(egui::TextStyle::Monospace)
                                .desired_width(f32::INFINITY)
                                .frame(egui::Frame::NONE),
                        );
                    });
            });
        if restart {
            self.restart(&ctx);
        }
        if show_file {
            self.show_file();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_lists_what_the_report_states() {
        let report = diagnostics::parse_report(
            "Cadmium crash report\n\nProgram:  Cadmium 0.0.1 (build x)\nTime:     2026-11-17 20:00:00 UTC\nSystem:   windows x86_64\nGraphics: NVIDIA GeForce RTX 3060 Ti \u{b7} Vulkan\nThread:   main\nError:    attempt to divide by zero\nWhere:    crates/core/src/tools.rs:12:5\n\nBacktrace:\n",
        );
        assert_eq!(
            summary(&report),
            [
                ("What happened", "attempt to divide by zero".to_owned()),
                ("Where", "crates/core/src/tools.rs:12:5".to_owned()),
                ("When", "2026-11-17 20:00:00 UTC".to_owned()),
                ("Build", "Cadmium 0.0.1 (build x)".to_owned()),
                (
                    "Graphics",
                    "NVIDIA GeForce RTX 3060 Ti \u{b7} Vulkan".to_owned()
                ),
            ]
        );
    }
}
