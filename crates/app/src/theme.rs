//! The look: one set of colour, size and type tokens (neutral greys with white highlights, in
//! the manner of Substance Painter), egui's style built from them, and the Phosphor icon font.

use egui::{Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Stroke, Visuals};

pub const ACCENT: Color32 = Color32::from_rgb(0xe8, 0xe8, 0xe8);
pub const ACCENT_DIM: Color32 = Color32::from_rgb(0x4d, 0x4d, 0x4d);
pub const BG_DEEP: Color32 = Color32::from_rgb(0x12, 0x12, 0x12);
pub const BG_PANEL: Color32 = Color32::from_rgb(0x1d, 0x1d, 0x1d);
pub const BG_WIDGET: Color32 = Color32::from_rgb(0x2a, 0x2a, 0x2a);
pub const BG_HOVER: Color32 = Color32::from_rgb(0x35, 0x35, 0x35);
pub const BG_ACTIVE: Color32 = Color32::from_rgb(0x42, 0x42, 0x42);
pub const BORDER: Color32 = Color32::from_rgb(0x30, 0x30, 0x30);
/// The outline of an unchecked check box.
pub const CHECK_BORDER: Color32 = Color32::from_rgb(0x5a, 0x5a, 0x5a);
pub const TEXT: Color32 = Color32::from_rgb(0xe4, 0xe4, 0xe4);
/// Labels, and what is beside the point. Reads at 7:1 on a panel and 4.5:1 on a selected row.
pub const TEXT_WEAK: Color32 = Color32::from_rgb(0xb0, 0xb0, 0xb0);
/// Hints and asides: still 4.5:1 on a panel (what WCAG asks of small text), but not on a
/// selected row, which takes [`TEXT_WEAK`].
pub const TEXT_FAINT: Color32 = Color32::from_rgb(0x88, 0x88, 0x88);
pub const WARN: Color32 = Color32::from_rgb(0xe8, 0xb6, 0x48);
/// The star of a favourite.
pub const STARRED: Color32 = Color32::from_rgb(0xf0, 0xc4, 0x4c);
pub const ERROR: Color32 = Color32::from_rgb(0xec, 0x62, 0x58);
pub const SUCCESS: Color32 = Color32::from_rgb(0x70, 0xc8, 0x7c);
pub const OVERLAY: Color32 = Color32::from_rgba_premultiplied(0x11, 0x11, 0x11, 0xd9);

/// Height of a property row.
pub const ROW_HEIGHT: f32 = 24.0;
/// Width of a property row's label column (less in a narrow panel; see `form_ui`).
pub const LABEL_WIDTH: f32 = 104.0;
pub const FONT_SIZE: f32 = 12.5;
pub const SMALL_FONT_SIZE: f32 = 11.0;
pub const RADIUS: u8 = 4;

/// Phosphor icon code points (the font is a fallback of every text style, so icons can sit in
/// any label).
pub mod icons {
    pub const PAINT_BRUSH: &str = "\u{E6F0}";
    pub const ERASER: &str = "\u{E21E}";
    pub const PROJECTOR: &str = "\u{E658}";
    pub const POLYGON: &str = "\u{E6D0}";
    pub const PEN_NIB: &str = "\u{E3AC}";
    pub const SHOWER: &str = "\u{E776}";
    pub const PUSH_PIN: &str = "\u{E3E2}";
    pub const FLOAT_OUT: &str = "\u{E5DE}";
    pub const DOCK_IN: &str = "\u{E5DC}";
    pub const FINGERPRINT: &str = "\u{E23E}";
    pub const STAMP: &str = "\u{EA48}";
    pub const DROP_HALF: &str = "\u{E566}";
    pub const EYEDROPPER: &str = "\u{E568}";
    pub const EYE: &str = "\u{E220}";
    pub const EYE_SLASH: &str = "\u{E224}";
    pub const PAINT_BUCKET: &str = "\u{E392}";
    pub const FOLDER: &str = "\u{E24A}";
    pub const FOLDER_PLUS: &str = "\u{E258}";
    pub const SLIDERS: &str = "\u{E434}";
    pub const STICKER: &str = "\u{E5AC}";
    pub const PLUS: &str = "\u{E3D4}";
    pub const TRASH: &str = "\u{E4A6}";
    pub const CUBE: &str = "\u{E1DA}";
    pub const GRID: &str = "\u{E296}";
    pub const SUN: &str = "\u{E472}";
    pub const FRAME: &str = "\u{E1D0}";
    pub const CAMERA: &str = "\u{E10E}";
    pub const APERTURE: &str = "\u{E00A}";
    pub const SPARKLE: &str = "\u{E6A2}";
    pub const WIREFRAME: &str = "\u{EC7C}";
    pub const SHADOW: &str = "\u{E18C}";
    pub const REFRESH: &str = "\u{E094}";
    pub const WARNING: &str = "\u{E4E0}";
    pub const CHECK: &str = "\u{E184}";
    pub const INFO: &str = "\u{E2CE}";
    pub const STACK: &str = "\u{E466}";
    pub const CARET_DOWN: &str = "\u{E136}";
    pub const CARET_RIGHT: &str = "\u{E13A}";
    pub const STAR: &str = "\u{E46A}";
    pub const PALETTE: &str = "\u{E6C8}";
    pub const LOCK: &str = "\u{E2FA}";
    pub const LINK: &str = "\u{E2E2}";
    pub const HISTORY: &str = "\u{E1A0}";
    pub const TREE: &str = "\u{E67C}";
    pub const PART: &str = "\u{E596}";
}

/// The colour of a layer's label.
pub fn label_color(color: cadmium_document::LabelColor) -> Color32 {
    use cadmium_document::LabelColor::*;
    match color {
        Red => Color32::from_rgb(214, 72, 72),
        Orange => Color32::from_rgb(222, 134, 58),
        Yellow => Color32::from_rgb(214, 190, 68),
        Green => Color32::from_rgb(98, 176, 92),
        Blue => Color32::from_rgb(82, 142, 220),
        Purple => Color32::from_rgb(158, 108, 208),
        Grey => Color32::from_rgb(150, 150, 150),
    }
}

/// `text` on one line no wider than `width`, ending in "..." where it is cut. Names are the
/// user's (layers, materials, files) and may be any length: drawn whole they run over whatever
/// is beside them.
pub fn one_line(
    painter: &egui::Painter,
    text: &str,
    font: egui::FontId,
    color: Color32,
    width: f32,
) -> std::sync::Arc<egui::Galley> {
    let mut job = egui::text::LayoutJob::simple_singleline(text.to_owned(), font, color);
    job.wrap = egui::text::TextWrapping {
        max_width: width.max(0.0),
        max_rows: 1,
        break_anywhere: true,
        overflow_character: Some('\u{2026}'),
    };
    painter.layout_job(job)
}

/// A script the interface's own fonts have no glyphs for. Each has fonts of the system that
/// do, read only when text in that script first appears (a layer's or a material's name, a
/// file, what is typed): they are large (the Chinese, Japanese and Korean ones 10 to 20 MB
/// each), and most sessions never need them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Script {
    Japanese,
    Korean,
    /// Chinese characters (also those in Japanese and Korean text).
    Han,
    /// Everything else: Arabic, Hebrew, Thai, the Indic scripts, symbols.
    Other,
}

/// The script `c` needs a system font for, or `None` when the interface's own fonts have it
/// (Latin, Greek, Cyrillic, punctuation, arrows and shapes, and the icons).
pub fn script_of(c: char) -> Option<Script> {
    Some(match c as u32 {
        0..=0x052F | 0x1E00..=0x1FFF | 0x2000..=0x206F | 0x2190..=0x21FF | 0x2500..=0x25FF => {
            return None;
        }
        // The private use area: the icon font.
        0xE000..=0xF8FF => return None,
        0x3040..=0x30FF | 0x31F0..=0x31FF | 0xFF65..=0xFF9F => Script::Japanese,
        0x1100..=0x11FF | 0x3130..=0x318F | 0xA960..=0xA97F | 0xAC00..=0xD7FF => Script::Korean,
        0x2E80..=0x303F
        | 0x3400..=0x4DBF
        | 0x4E00..=0x9FFF
        | 0xF900..=0xFAFF
        | 0xFE30..=0xFE4F
        | 0xFF00..=0xFF64
        | 0xFFA0..=0xFFEF
        | 0x20000..=0x3FFFF => Script::Han,
        _ => Script::Other,
    })
}

/// The system's fonts for `script`, best first; with `all`, every one that is there is added
/// (small fonts that each cover different scripts), otherwise the first that is.
fn script_fonts(script: Script) -> (Vec<std::path::PathBuf>, bool) {
    let (names, all): (&[&str], bool) = if cfg!(target_os = "windows") {
        match script {
            Script::Japanese => (&["YuGothM.ttc", "meiryo.ttc", "msgothic.ttc"], false),
            Script::Korean => (&["malgun.ttf"], false),
            Script::Han => (&["msyh.ttc", "msjh.ttc", "simsun.ttc"], false),
            Script::Other => (
                &["segoeui.ttf", "seguisym.ttf", "LeelawUI.ttf", "Nirmala.ttc"],
                true,
            ),
        }
    } else if cfg!(target_os = "macos") {
        match script {
            Script::Japanese => (&["/System/Library/Fonts/Hiragino Sans GB.ttc"], false),
            Script::Korean => (&["/System/Library/Fonts/AppleSDGothicNeo.ttc"], false),
            Script::Han => (&["/System/Library/Fonts/PingFang.ttc"], false),
            Script::Other => (
                &["/System/Library/Fonts/Supplemental/Arial Unicode.ttf"],
                true,
            ),
        }
    } else {
        match script {
            Script::Japanese | Script::Korean | Script::Han => (
                &[
                    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
                ],
                false,
            ),
            Script::Other => (
                &[
                    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                ],
                true,
            ),
        }
    };
    let root = if cfg!(target_os = "windows") {
        std::env::var_os("WINDIR")
            .or_else(|| std::env::var_os("SystemRoot"))
            .map_or_else(|| "C:\\Windows".into(), std::path::PathBuf::from)
            .join("Fonts")
    } else {
        std::path::PathBuf::new()
    };
    (names.iter().map(|n| root.join(n)).collect(), all)
}

/// Where a font's baseline lies in its line (from the top of the line to the baseline, less
/// half the line's height), in ems: egui puts the glyphs of a fallback font on a row so that
/// the font's line is centred on the line of the family's first font, so two fonts whose
/// baselines lie differently in their lines do not share a baseline. `None` for a file that
/// is not a font.
fn baseline_in_line(bytes: &[u8]) -> Option<f32> {
    use skrifa::MetadataProvider;
    let font = skrifa::FontRef::from_index(bytes, 0).ok()?;
    let m = font.metrics(
        skrifa::instance::Size::unscaled(),
        skrifa::instance::LocationRef::default(),
    );
    let em = f32::from(m.units_per_em);
    // The line is ascent - descent + leading high (descent is negative).
    let centre = (m.ascent + m.descent - m.leading) / (2.0 * em);
    (em > 0.0 && centre.is_finite()).then_some(centre)
}

/// How far down (in ems) the glyphs of the system font `bytes` are moved so that they stand
/// on the baseline of the interface's own text. Without it Chinese, Japanese and Korean text
/// stood a few pixels above the Latin letters and digits of the same line (Yu Gothic's line
/// is half as high again as its glyphs, all of it above them).
fn baseline_shift(bytes: &[u8]) -> f32 {
    static OWN: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    let own = OWN.get_or_init(|| {
        let fonts = own_fonts();
        let first = fonts.families.get(&FontFamily::Proportional)?.first()?;
        baseline_in_line(&fonts.font_data.get(first)?.font)
    });
    match (*own, baseline_in_line(bytes)) {
        // (More than half an em would be a font with nonsense for metrics: left alone.)
        (Some(own), Some(font)) if (own - font).abs() <= 0.5 => own - font,
        _ => 0.0,
    }
}

/// The fonts of the system to add for `script`: (a name for egui, the file's bytes) each,
/// checked to be fonts egui can read.
fn read_script_fonts(script: Script) -> Vec<(String, Vec<u8>)> {
    let (paths, all) = script_fonts(script);
    let mut out = Vec::new();
    for path in paths {
        let small_enough = std::fs::metadata(&path).is_ok_and(|m| m.len() <= MAX_FONT_BYTES);
        let Some(bytes) = small_enough.then(|| std::fs::read(&path).ok()).flatten() else {
            continue;
        };
        if !readable_font(&bytes) {
            log::warn!("{}: not a font egui can read; left out", path.display());
            continue;
        }
        let name = path.file_name().map_or_else(
            || format!("{script:?}"),
            |n| n.to_string_lossy().into_owned(),
        );
        out.push((format!("system-{name}"), bytes));
        if !all {
            break;
        }
    }
    out
}

/// Scripts whose fonts were asked for already (found or not: each is looked for once).
static SCRIPTS_ASKED: std::sync::Mutex<Vec<Script>> = std::sync::Mutex::new(Vec::new());

/// Sees to it that `text` can be drawn: a script in it that the interface's fonts lack has
/// its system fonts read in the background and added as fallbacks (the text shows as boxes
/// for the moment that takes). Cheap to call for every name every frame.
pub fn fonts_for(ctx: &egui::Context, text: &str) {
    if text.is_ascii() {
        return;
    }
    for script in text.chars().filter_map(script_of) {
        {
            let Ok(mut asked) = SCRIPTS_ASKED.lock() else {
                return;
            };
            if asked.contains(&script) {
                continue;
            }
            asked.push(script);
        }
        let ctx = ctx.clone();
        let _ = std::thread::Builder::new()
            .name("fonts".into())
            .spawn(move || {
                let fonts = read_script_fonts(script);
                log::info!("{} system font(s) added for {script:?} text", fonts.len());
                for (name, bytes) in fonts {
                    let tweak = egui::FontTweak {
                        y_offset_factor: baseline_shift(&bytes),
                        ..Default::default()
                    };
                    ctx.add_font(egui::epaint::text::FontInsert::new(
                        &name,
                        FontData::from_owned(bytes).tweak(tweak),
                        vec![
                            egui::epaint::text::InsertFontFamily {
                                family: FontFamily::Proportional,
                                priority: egui::epaint::text::FontPriority::Lowest,
                            },
                            egui::epaint::text::InsertFontFamily {
                                family: FontFamily::Monospace,
                                priority: egui::epaint::text::FontPriority::Lowest,
                            },
                        ],
                    ));
                }
                ctx.request_repaint();
            });
    }
}

/// Whether egui can read the font file `bytes` (its first face). egui panics on one it
/// cannot, so a system font is only added once it has passed the same reader.
fn readable_font(bytes: &[u8]) -> bool {
    skrifa::FontRef::from_index(bytes, 0).is_ok()
}

/// The largest font file read as a fallback.
const MAX_FONT_BYTES: u64 = 40 << 20;

/// The interface's own fonts: egui's, the icon font and, for symbols, egui's monospace font.
fn own_fonts() -> FontDefinitions {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "phosphor".into(),
        std::sync::Arc::new(FontData::from_static(include_bytes!(
            "../assets/Phosphor.ttf"
        ))),
    );
    for family in [FontFamily::Proportional, FontFamily::Monospace] {
        fonts
            .families
            .entry(family)
            .or_default()
            .push("phosphor".into());
    }
    // Some symbols the interface uses (triangles, a dot, an arrow) are only in egui's monospace
    // font: without it as a last fallback they are drawn as empty boxes in ordinary text.
    if fonts.font_data.contains_key("Hack") {
        fonts
            .families
            .entry(FontFamily::Proportional)
            .or_default()
            .push("Hack".into());
    }
    fonts
}

/// Installs the interface's own fonts. Fonts for other scripts come from the system when
/// text needs them ([`fonts_for`]).
pub fn install_fonts(ctx: &egui::Context) {
    ctx.set_fonts(own_fonts());
}

/// The dark style from the tokens above.
pub fn apply(ctx: &egui::Context) {
    ctx.options_mut(|o| {
        // Interface zoom is Cadmium's own setting and shortcuts (View -> Zoom in/out).
        o.zoom_with_keyboard = false;
        // A text field gives up the keyboard when the mouse goes down elsewhere, not when it
        // comes up: what was typed is applied before that click changes what the field edits
        // (typing a layer's name and then clicking another layer renamed the other layer).
        o.input_options.surrender_focus_on = egui::SurrenderFocusOn::Presses;
    });
    let radius = CornerRadius::same(RADIUS);
    let mut v = Visuals::dark();
    v.override_text_color = Some(TEXT);
    v.panel_fill = BG_PANEL;
    v.window_fill = BG_PANEL;
    v.window_stroke = Stroke::new(1.0, BORDER);
    v.window_corner_radius = CornerRadius::same(6);
    v.menu_corner_radius = radius;
    v.extreme_bg_color = BG_DEEP;
    v.faint_bg_color = BG_WIDGET;
    v.code_bg_color = BG_WIDGET;
    v.selection.bg_fill = ACCENT_DIM;
    v.selection.stroke = Stroke::new(1.0, ACCENT);
    v.hyperlink_color = ACCENT;
    v.warn_fg_color = WARN;
    v.error_fg_color = ERROR;
    v.slider_trailing_fill = true;
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = BG_PANEL;
    w.noninteractive.weak_bg_fill = BG_PANEL;
    w.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    w.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_WEAK);
    w.noninteractive.corner_radius = radius;
    for (state, bg) in [
        (&mut w.inactive, BG_WIDGET),
        (&mut w.hovered, BG_HOVER),
        (&mut w.active, BG_ACTIVE),
        (&mut w.open, BG_ACTIVE),
    ] {
        state.bg_fill = bg;
        state.weak_bg_fill = bg;
        state.bg_stroke = Stroke::NONE;
        state.corner_radius = radius;
        state.expansion = 0.0;
    }
    w.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    w.hovered.fg_stroke = Stroke::new(1.0, TEXT);
    w.active.fg_stroke = Stroke::new(1.0, ACCENT);
    w.hovered.bg_stroke = Stroke::new(1.0, ACCENT_DIM);
    // The same dark look whatever the system theme.
    ctx.set_theme(egui::ThemePreference::Dark);
    ctx.set_visuals_of(egui::Theme::Dark, v.clone());
    ctx.set_visuals_of(egui::Theme::Light, v);
    ctx.all_styles_mut(|style| {
        use egui::{FontId, TextStyle};
        style.text_styles = [
            (TextStyle::Small, FontId::proportional(SMALL_FONT_SIZE)),
            (TextStyle::Body, FontId::proportional(FONT_SIZE)),
            (TextStyle::Button, FontId::proportional(FONT_SIZE)),
            (TextStyle::Heading, FontId::proportional(15.0)),
            (TextStyle::Monospace, FontId::monospace(FONT_SIZE)),
        ]
        .into();
        style.spacing.item_spacing = egui::vec2(6.0, 4.0);
        style.spacing.button_padding = egui::vec2(8.0, 3.0);
        style.spacing.interact_size.y = 20.0;
        style.spacing.slider_width = 120.0;
        style.spacing.combo_width = 120.0;
        style.spacing.scroll.floating = true;
    });
}

/// The colour of a message level (0 info, 1 success, 2 warning, 3 error).
pub fn level_color(level: cadmium_core::session::Level) -> Color32 {
    use cadmium_core::session::Level;
    match level {
        Level::Info => TEXT_WEAK,
        Level::Success => SUCCESS,
        Level::Warn => WARN,
        Level::Error => ERROR,
    }
}

/// The icon of a message level.
pub fn level_icon(level: cadmium_core::session::Level) -> &'static str {
    use cadmium_core::session::Level;
    match level {
        Level::Info => icons::INFO,
        Level::Success => icons::CHECK,
        Level::Warn | Level::Error => icons::WARNING,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_line_cuts_long_names_and_leaves_short_ones() {
        let ctx = egui::Context::default();
        let font = egui::FontId::proportional(FONT_SIZE);
        let mut checked = false;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let painter = ui.painter();
            let long = "A very long layer name that goes on and on and on and on and on and on";
            let cut = one_line(painter, long, font.clone(), TEXT, 120.0);
            assert_eq!(cut.rows.len(), 1);
            assert!(cut.size().x <= 121.0, "{}", cut.size().x);
            assert!(cut.elided, "cut short, with an ellipsis");
            let whole = one_line(painter, "Layer 1", font.clone(), TEXT, 120.0);
            assert!(!whole.elided && whole.rows.len() == 1);
            // No room at all is still one (empty or one-character) line, not a panic.
            assert!(one_line(painter, long, font.clone(), TEXT, 0.0).rows.len() <= 1);
            checked = true;
        });
        // Nothing is drawn: egui panics in debug builds when texture changes are just dropped.
        out.textures_delta.clear();
        assert!(checked);
    }

    /// A file that is not a font is told apart (egui would panic on it); the interface's own
    /// font and this machine's system fonts pass, egui takes them all, and text in the scripts
    /// they are for is laid out.
    #[test]
    fn fallback_fonts_are_moved_onto_the_interfaces_baseline() {
        // The interface's own font needs no move; what is not a font gets none.
        let fonts = own_fonts();
        let first = &fonts.families[&FontFamily::Proportional][0];
        let own = &fonts.font_data[first].font;
        assert_eq!(baseline_shift(own), 0.0);
        assert_eq!(baseline_shift(b"not a font"), 0.0);
        // The baseline lies below the middle of the line (letters stand in its upper part).
        let centre = baseline_in_line(own).expect("a font");
        assert!((0.1..0.5).contains(&centre), "{centre}");
    }

    /// What WCAG asks of small text: 4.5:1.
    #[test]
    fn hints_and_labels_can_be_read() {
        let light = |c: Color32| {
            let [r, g, b] = [c.r(), c.g(), c.b()]
                .map(|v| cadmium_material::color::srgb_to_linear(f32::from(v) / 255.0));
            0.2126 * r + 0.7152 * g + 0.0722 * b
        };
        let contrast = |text: Color32, on: Color32| {
            let (a, b) = (light(text) + 0.05, light(on) + 0.05);
            a.max(b) / a.min(b)
        };
        for on in [BG_DEEP, BG_PANEL] {
            for text in [TEXT, TEXT_WEAK, TEXT_FAINT, WARN, SUCCESS, ERROR] {
                assert!(contrast(text, on) >= 4.5, "{text:?} on {on:?}");
            }
        }
        for on in [BG_WIDGET, BG_HOVER, BG_ACTIVE] {
            for text in [TEXT, TEXT_WEAK] {
                assert!(contrast(text, on) >= 4.5, "{text:?} on {on:?}");
            }
        }
        assert!(
            contrast(BG_DEEP, ACCENT) >= 7.0,
            "the button a window is for"
        );
    }

    #[test]
    fn system_fonts_are_checked_before_egui_gets_them() {
        assert!(!readable_font(b"not a font at all"));
        assert!(!readable_font(&[]));
        assert!(readable_font(include_bytes!("../assets/Phosphor.ttf")));
        // What needs a system font, and which: the interface's own cover Latin, Greek and
        // Cyrillic, punctuation, arrows and the icons.
        for own in "Layer 1 \u{2013} \u{dc}n\u{ef}c\u{f6}d\u{e9} \u{395}\u{3bb}\u{3bb}\u{3b7}\u{3bd}\u{3b9}\u{3ba}\u{3ac} \u{420}\u{443}\u{441}\u{441}\u{43a}\u{438}\u{439} \u{2192} \u{25b2} \u{25cf}".chars() {
            assert_eq!(script_of(own), None, "{own:?}");
        }
        assert_eq!(script_of('\u{E4E0}'), None, "an icon");
        assert_eq!(script_of('\u{306e}'), Some(Script::Japanese));
        assert_eq!(script_of('\u{d55c}'), Some(Script::Korean));
        assert_eq!(script_of('\u{540d}'), Some(Script::Han));
        assert_eq!(script_of('\u{639}'), Some(Script::Other));
        assert_eq!(script_of('\u{e44}'), Some(Script::Other));
        // This machine's fonts for every script, as they would be added.
        let mut fonts = own_fonts();
        let mut added = 0;
        for script in [Script::Other, Script::Japanese, Script::Korean, Script::Han] {
            let found = read_script_fonts(script);
            if script != Script::Other {
                assert!(found.len() <= 1, "one font for {script:?}");
            }
            for (name, bytes) in found {
                // Each stands on the interface's baseline: moved by less than half an em.
                let shift = baseline_shift(&bytes);
                assert!(shift.abs() <= 0.5, "{name}: {shift}");
                println!("{name}: moved down {shift:.3} em");
                fonts.font_data.insert(
                    name.clone(),
                    std::sync::Arc::new(FontData::from_owned(bytes)),
                );
                fonts
                    .families
                    .entry(FontFamily::Proportional)
                    .or_default()
                    .push(name);
                added += 1;
            }
        }
        let ctx = egui::Context::default();
        ctx.set_fonts(fonts);
        let mut drawn = false;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let g = one_line(
                ui.painter(),
                "\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{540d}\u{524d} \u{d55c}\u{ad6d}\u{c5b4} \u{627}\u{644}\u{639}\u{631}\u{628}\u{64a}\u{629} \u{395}\u{3bb}\u{3bb}\u{3b7}\u{3bd}\u{3b9}\u{3ba}\u{3ac}",
                egui::FontId::proportional(FONT_SIZE),
                TEXT,
                400.0,
            );
            drawn = g.rows.len() == 1;
        });
        out.textures_delta.clear();
        assert!(drawn, "{added} system fonts");
        println!("{added} system fonts were added on this machine");
    }
}
