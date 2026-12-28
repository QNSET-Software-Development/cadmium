//! The splash screen: while Cadmium starts, its window is a small borderless one in the middle
//! of the screen with the wordmark and what is being loaded; once the first project has opened
//! it becomes the main window (decorated, resizable, maximized or where it was asked to be).
//!
//! The window turns into the main one rather than a second window opening: there is one native
//! window from the start, so nothing flickers between two, and the main window's panels are
//! never laid out at the splash screen's size (they would remember it).

use crate::app::Shell;
use crate::theme;
use std::time::{Duration, Instant};

/// The wordmark: the artwork (`assets/cadmium-wordmark.svg`) as a browser draws it, at twice
/// its size. Its filters (noise, displacement, lighting) look as intended only as browsers draw
/// them, so the picture is made with one, headless:
/// `msedge --headless=new --default-background-color=00000000 --window-size=1576,288
/// --screenshot=cadmium-wordmark.png page.html`, the page showing the SVG 1576x288.
const WORDMARK_PNG: &[u8] = include_bytes!("../assets/cadmium-wordmark.png");

/// The splash screen's size (points).
pub const SPLASH_SIZE: [f32; 2] = [640.0, 360.0];
/// The main window's size when it is not maximized at first (points).
pub const MAIN_SIZE: [f32; 2] = [1440.0, 860.0];
/// The least the main window can be (points).
pub const MAIN_MIN_SIZE: [f32; 2] = [960.0, 600.0];
/// How long the splash screen shows at the least, so it never only flickers.
const LEAST_SHOWN: Duration = Duration::from_millis(1200);
/// How long the window may take to become the main window's size before the main window is
/// drawn anyway (a screen smaller than the least main window, say).
const BECOMING: Duration = Duration::from_millis(1500);
/// How long the graphics card's shaders are waited for at the most.
const LONGEST_PREPARING: Duration = Duration::from_secs(90);
/// The width the wordmark is drawn at (points).
const WORDMARK_WIDTH: f32 = 520.0;

/// How the main window is to be once the splash screen is done.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MainWindow {
    /// Maximized (the desktop application's start).
    Maximized,
    /// At this place and size (`--window-rect`: x, y, width, height).
    Rect([f32; 4]),
}

/// The splash screen, while it shows.
#[derive(Debug)]
pub struct Splash {
    shown: Instant,
    /// What opens at startup, for the status line.
    opening: String,
    main: MainWindow,
    /// The textures were painted for the first frame of the main window.
    painted: bool,
    /// The status line has said that they are being painted.
    told_painting: bool,
    /// When the window was told to become the main window. Until it is that large, nothing
    /// of the main window is drawn: its panels would size themselves to the splash screen and
    /// remember it.
    becoming: Option<Instant>,
}

impl Splash {
    /// The splash screen of a start that opens `opening` (a path, or a demo), after which the
    /// window is to be `main`.
    pub fn new(opening: &str, main: MainWindow) -> Splash {
        let prefix = cadmium_core::workspace::FIXTURE_PREFIX;
        let opening = match opening.strip_prefix(prefix) {
            Some(demo) => format!("the demo {}", demo.replace('_', " ")),
            None => cadmium_core::session::short_name(opening),
        };
        Splash {
            shown: Instant::now(),
            opening,
            main,
            painted: false,
            told_painting: false,
            becoming: None,
        }
    }
}

/// The wordmark as a texture (loaded once; drawn smaller with mipmaps).
#[derive(Default)]
pub struct Wordmark(Option<egui::TextureHandle>);

impl std::fmt::Debug for Wordmark {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Wordmark")
            .field(&self.0.as_ref().map(|t| t.size()))
            .finish()
    }
}

impl Wordmark {
    pub fn texture(&mut self, ctx: &egui::Context) -> Option<egui::TextureHandle> {
        if self.0.is_none() {
            let image = wordmark_image()?;
            let options = egui::TextureOptions {
                mipmap_mode: Some(egui::TextureFilter::Linear),
                ..egui::TextureOptions::LINEAR
            };
            self.0 = Some(ctx.load_texture("cadmium-wordmark", image, options));
        }
        self.0.clone()
    }
}

/// The wordmark `width` points wide, or the name in letters if it cannot be shown.
pub fn show_wordmark(ui: &mut egui::Ui, wordmark: Option<&egui::TextureHandle>, width: f32) {
    match wordmark {
        Some(texture) => {
            let size = texture.size_vec2();
            let height = width * size.y / size.x.max(1.0);
            ui.add(egui::Image::new(texture).fit_to_exact_size(egui::vec2(width, height)));
        }
        None => {
            ui.label(egui::RichText::new("CADMIUM").size(width / 10.0).strong());
        }
    }
}

/// The wordmark's pixels.
pub fn wordmark_image() -> Option<egui::ColorImage> {
    let raw = cadmium_image_io::decode_png_raw(WORDMARK_PNG).ok()?;
    let cadmium_image_io::RawPixels::U8(pixels) = &raw.pixels else {
        return None;
    };
    (raw.components == 4).then(|| {
        egui::ColorImage::from_rgba_unmultiplied([raw.width as usize, raw.height as usize], pixels)
    })
}

/// The window commands that turn the splash screen into the main window `main`, on a monitor
/// `monitor` points large (when known).
pub fn become_main_window(
    main: MainWindow,
    monitor: Option<egui::Vec2>,
) -> Vec<egui::ViewportCommand> {
    use egui::ViewportCommand as C;
    let mut commands = vec![
        C::Decorations(true),
        C::Resizable(true),
        C::MinInnerSize(egui::Vec2::from(MAIN_MIN_SIZE)),
    ];
    match main {
        MainWindow::Rect([x, y, w, h]) => {
            commands.push(C::InnerSize(egui::vec2(w, h)));
            commands.push(C::OuterPosition(egui::pos2(x, y)));
        }
        MainWindow::Maximized => {
            // Its size and place when it is not maximized: the usual size, in the middle.
            let size = egui::Vec2::from(MAIN_SIZE);
            commands.push(C::InnerSize(size));
            if let Some(monitor) = monitor {
                let corner = ((monitor - size) / 2.0).max(egui::Vec2::ZERO);
                commands.push(C::OuterPosition(corner.to_pos2()));
            }
            commands.push(C::Maximized(true));
        }
    }
    commands
}

/// A soft orange glow fading out from `centre` to an ellipse of radii `radii`.
fn glow(centre: egui::Pos2, radii: egui::Vec2) -> egui::Shape {
    const RIM: u32 = 72;
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(
        centre,
        egui::Color32::from_rgba_unmultiplied(255, 110, 20, 34),
    );
    for k in 0..RIM {
        let a = std::f32::consts::TAU * k as f32 / RIM as f32;
        let p = centre + egui::vec2(a.cos() * radii.x, a.sin() * radii.y);
        mesh.colored_vertex(p, egui::Color32::TRANSPARENT);
        mesh.add_triangle(0, 1 + k, 1 + (k + 1) % RIM);
    }
    egui::Shape::mesh(mesh)
}

impl Shell {
    /// The splash screen, while the application starts: it fills the window, and once the
    /// first project has opened (or failed to, or a question needs the user) the window
    /// becomes the main one. Returns true while this frame is the splash screen's.
    pub fn splash_screen(&mut self, ui: &mut egui::Ui) -> bool {
        let Some(splash) = &mut self.splash else {
            return false;
        };
        let ctx = ui.ctx().clone();
        // Becoming the main window: drawn once it is at least the main window's least size.
        if let Some(since) = splash.becoming {
            let size = ctx.content_rect().size();
            let grown = size.x >= MAIN_MIN_SIZE[0] - 1.0 && size.y >= MAIN_MIN_SIZE[1] - 1.0;
            if grown || since.elapsed() >= BECOMING {
                self.splash = None;
                return false;
            }
            egui::CentralPanel::no_frame().show(ui, |ui| {
                ui.painter().rect_filled(ui.max_rect(), 0.0, theme::BG_DEEP);
            });
            ctx.request_repaint_after(Duration::from_millis(16));
            return true;
        }
        let s = &self.session;
        let preparing = s
            .preparing()
            .filter(|_| splash.shown.elapsed() < LONGEST_PREPARING);
        let loading = s.job.is_some() || preparing.is_some();
        // A question for the user (unsaved work, how to read UVs, work to recover) needs the
        // main window.
        let asked = s.pending.is_some() || s.uv_question.is_some() || !s.recoverable.is_empty();
        // What is open is painted while this still shows: the main window comes with it.
        let paint = !asked && !loading && !splash.painted;
        if paint && splash.told_painting {
            self.session.paint_textures();
            splash.painted = true;
        }
        splash.told_painting |= paint;
        let s = &self.session;
        if asked || (!loading && splash.painted && splash.shown.elapsed() >= LEAST_SHOWN) {
            let monitor = ctx.input(|i| i.viewport().monitor_size);
            for command in become_main_window(splash.main, monitor) {
                ctx.send_viewport_cmd(command);
            }
            splash.becoming = Some(Instant::now());
            ctx.request_repaint();
        }
        let status = match &s.job {
            Some(job) if !job.label.is_empty() && !job.label.starts_with("Opening") => {
                format!("{}\u{2026}", job.label.trim_end_matches('\u{2026}'))
            }
            _ if s.job.is_none() && preparing.is_none() => {
                "Painting the textures\u{2026}".to_owned()
            }
            _ => format!("Opening {}\u{2026}", splash.opening),
        };
        // (Said when it takes long enough to be noticed.)
        let status = match preparing {
            Some((done, total)) if splash.shown.elapsed() >= LEAST_SHOWN => format!(
                "Preparing shaders for your graphics card, {done} of {total} (only after an update)\u{2026}"
            ),
            _ => status,
        };
        let wordmark = self.wordmark.texture(&ctx);
        let time = ctx.input(|i| i.time) as f32;
        egui::CentralPanel::no_frame().show(ui, |ui| {
            let rect = ui.max_rect();
            let painter = ui.painter().clone();
            painter.rect_filled(rect, 0.0, theme::BG_DEEP);
            // A soft glow behind the wordmark, in its colours.
            painter.add(glow(
                rect.center() - egui::vec2(0.0, 34.0),
                egui::vec2(330.0, 150.0),
            ));
            painter.rect_stroke(
                rect.shrink(0.5),
                0.0,
                egui::Stroke::new(1.0, theme::BORDER),
                egui::StrokeKind::Inside,
            );
            // The wordmark, a little above the middle.
            let mark = egui::Rect::from_center_size(
                rect.center() - egui::vec2(0.0, 34.0),
                egui::vec2(WORDMARK_WIDTH, WORDMARK_WIDTH * 288.0 / 1576.0),
            );
            let mut mark_ui = ui.new_child(egui::UiBuilder::new().max_rect(mark));
            show_wordmark(&mut mark_ui, wordmark.as_ref(), WORDMARK_WIDTH);
            // What is being loaded, and the version, along the bottom.
            let small = |text: &str, color| {
                egui::RichText::new(text)
                    .size(theme::SMALL_FONT_SIZE)
                    .color(color)
            };
            let bottom = egui::Rect::from_min_max(
                egui::pos2(rect.min.x + 24.0, rect.max.y - 58.0),
                egui::pos2(rect.max.x - 24.0, rect.max.y - 14.0),
            );
            let mut text_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(bottom)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
            );
            text_ui.horizontal(|ui| {
                ui.label(small(&status, theme::TEXT_WEAK));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(small(
                        &cadmium_core::diagnostics::version(),
                        theme::TEXT_FAINT,
                    ));
                });
            });
            text_ui.add_space(2.0);
            let by = cadmium_core::diagnostics::credit();
            text_ui.label(small(&by, theme::TEXT_FAINT));
            // A thin line along the bottom edge with a stretch of light moving along it.
            let line = egui::Rect::from_min_max(egui::pos2(rect.min.x, rect.max.y - 3.0), rect.max);
            painter.rect_filled(line, 0.0, theme::BG_PANEL);
            let span = line.width() * 0.25;
            let x = line.min.x - span + (time * 0.55).fract() * (line.width() + span);
            let lit = egui::Rect::from_min_max(
                egui::pos2(x.max(line.min.x), line.min.y),
                egui::pos2((x + span).min(line.max.x), line.max.y),
            );
            if lit.is_positive() {
                painter.rect_filled(lit, 0.0, egui::Color32::from_rgb(255, 140, 30));
            }
        });
        ctx.request_repaint_after(Duration::from_millis(30));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wordmark_is_the_artwork_in_its_colours() {
        let image = wordmark_image().expect("the picture");
        // Twice the artwork's size (788x144).
        assert_eq!(image.size, [1576, 288]);
        let width = image.size[0];
        let at = |x: usize, y: usize| image.pixels[y * width + x];
        // Clear around the letters, painted on them.
        assert_eq!(at(0, 0).a(), 0);
        let opaque = image.pixels.iter().filter(|c| c.a() > 200).count();
        assert!(opaque > image.pixels.len() / 4, "{opaque}");
        // The paint's average colour over a stretch of columns (letters only).
        let paint = |from: usize, to: usize| {
            let (mut sum, mut n) = ([0u32; 3], 0u32);
            for y in 0..image.size[1] {
                for x in from..to {
                    let c = at(x, y);
                    if c.a() > 250 {
                        sum = [
                            sum[0] + c.r() as u32,
                            sum[1] + c.g() as u32,
                            sum[2] + c.b() as u32,
                        ];
                        n += 1;
                    }
                }
            }
            assert!(n > 100, "paint in columns {from} to {to}");
            sum.map(|v| v / n)
        };
        let (c, m) = (paint(0, 160), paint(1400, 1576));
        // Yellow at the C, red at the last M.
        assert!(c[0] > 180 && c[1] > 130 && c[2] < 110, "{c:?}");
        assert!(m[0] > 150 && m[1] < 100 && m[2] < 110, "{m:?}");
    }

    #[test]
    fn the_splash_screen_becomes_the_main_window() {
        use egui::ViewportCommand as C;
        // The desktop start: decorated, resizable, the usual size in the middle, maximized.
        let commands = become_main_window(MainWindow::Maximized, Some(egui::vec2(1920.0, 1080.0)));
        assert_eq!(
            commands,
            [
                C::Decorations(true),
                C::Resizable(true),
                C::MinInnerSize(egui::vec2(960.0, 600.0)),
                C::InnerSize(egui::vec2(1440.0, 860.0)),
                C::OuterPosition(egui::pos2(240.0, 110.0)),
                C::Maximized(true),
            ]
        );
        // A monitor smaller than the window: in its corner. Unknown: not moved.
        let small = become_main_window(MainWindow::Maximized, Some(egui::vec2(1280.0, 720.0)));
        assert!(small.contains(&C::OuterPosition(egui::pos2(0.0, 0.0))));
        let unknown = become_main_window(MainWindow::Maximized, None);
        assert!(!unknown.iter().any(|c| matches!(c, C::OuterPosition(_))));
        // A place and size asked for: there, not maximized.
        let rect = become_main_window(MainWindow::Rect([-1880.0, 40.0, 1600.0, 900.0]), None);
        assert!(rect.contains(&C::InnerSize(egui::vec2(1600.0, 900.0))));
        assert!(rect.contains(&C::OuterPosition(egui::pos2(-1880.0, 40.0))));
        assert!(!rect.iter().any(|c| matches!(c, C::Maximized(_))));
        // What the window shows while it starts.
        assert_eq!(
            Splash::new("fixture:step_block", MainWindow::Maximized).opening,
            "the demo step block"
        );
        assert_eq!(
            Splash::new("C:/art/crate.cdproj", MainWindow::Maximized).opening,
            "crate.cdproj"
        );
    }
}
