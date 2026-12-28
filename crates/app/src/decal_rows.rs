//! The rows for decals: what a text says and how it is set, the grid a picture is stretched over, and
//! the ribbon laid along a path. The layer panel and the path tool both show text.

use crate::form::Form;
use cadmium_core::pictures;
use cadmium_core::workspace::Workspace;
use cadmium_image_io::vector::{FontStyle, font_families};
use cadmium_image_io::{TextAlign, TextSpec};
use cadmium_painting::{
    BuiltinRibbon, MAX_WARP, RIBBON_CAP, RIBBON_STRETCH, Ribbon, RibbonFit, TextureSource, WarpFit,
    WarpGrid,
};

fn at<T: PartialEq>(all: &[T], v: &T) -> usize {
    all.iter().position(|x| x == v).unwrap_or(0)
}

/// The styles of the font of `t`, and which of them it has.
fn styles(t: &TextSpec) -> (Vec<FontStyle>, usize) {
    let own = FontStyle {
        italic: t.italic,
        weight: t.weight,
    };
    let styles = font_families()
        .get(&t.font)
        .cloned()
        .unwrap_or_else(|| vec![own]);
    // The nearest it has.
    let k = (0..styles.len())
        .min_by_key(|&k| {
            let s = styles[k];
            (s.italic != own.italic, s.weight.abs_diff(own.weight))
        })
        .unwrap_or(0);
    (styles, k)
}

/// What a text says and how it is set. `p` starts the rows' ids.
pub fn text_rows(f: &mut Form, p: &str, t: &TextSpec) {
    let id = |name: &str| format!("{p}{name}");
    f.lines(&id("text"), &t.text);
    let mut names: Vec<String> = font_families().keys().cloned().collect();
    let k = names.iter().position(|n| *n == t.font).unwrap_or_else(|| {
        names.push(format!("{} (not installed)", t.font));
        names.len() - 1
    });
    f.dropdown(&id("font"), "Font", names, k);
    let (styles, k) = styles(t);
    if styles.len() > 1 {
        let labels = styles.iter().map(|s| s.label()).collect();
        f.dropdown(&id("style"), "Style", labels, k);
    }
    if t.text.contains('\n') {
        let labels = TextAlign::ALL.map(TextAlign::label);
        f.segmented(
            &id("align"),
            "Lines",
            &labels,
            at(&TextAlign::ALL, &t.align),
        );
        f.slider(
            &id("line"),
            "Line spacing",
            t.line,
            (0.6, 3.0),
            format!("{:.0}%", t.line * 100.0),
        );
    }
    f.slider(
        &id("spacing"),
        "Letter spacing",
        t.spacing,
        (-0.1, 1.0),
        format!("{:.0}%", t.spacing * 100.0),
    );
    let shown = if t.outline > 0.0 {
        format!("{:.1}%", t.outline * 100.0)
    } else {
        "solid".into()
    };
    f.slider(&id("outline"), "Outline", t.outline, (0.0, 0.1), shown);
    if !t.has_font() {
        f.hint("Font not installed: editing the text changes its font.");
    }
}

/// Applies a slider of [`text_rows`].
pub fn text_edit(t: &mut TextSpec, id: &str, v: f32) {
    match id {
        "line" => t.line = v,
        "spacing" => t.spacing = if v.abs() < 0.005 { 0.0 } else { v },
        "outline" => t.outline = if v < 0.001 { 0.0 } else { v },
        _ => {}
    }
}

pub fn text_act(t: &mut TextSpec, id: &str, i: i32) {
    let i = i.max(0) as usize;
    match id {
        "font" => {
            if let Some((name, _)) = font_families().iter().nth(i) {
                t.font.clone_from(name);
                let (styles, k) = styles(t);
                (t.italic, t.weight) = (styles[k].italic, styles[k].weight);
            }
        }
        "style" => {
            if let Some(s) = styles(t).0.get(i) {
                (t.italic, t.weight) = (s.italic, s.weight);
            }
        }
        "align" => {
            if let Some(&a) = TextAlign::ALL.get(i) {
                t.align = a;
            }
        }
        _ => {}
    }
}

/// The grid a picture is stretched over.
pub fn grid_rows(f: &mut Form, p: &str, g: &WarpGrid) {
    let id = |name: &str| format!("{p}{name}");
    f.section("Grid");
    let most = (1.0, MAX_WARP as f32);
    for (name, label, v) in [
        ("grid-columns", "Columns", g.columns),
        ("grid-rows", "Rows", g.rows),
    ] {
        f.slider(&id(name), label, v as f32, most, v.to_string());
    }
    let labels = WarpFit::ALL.map(WarpFit::label);
    f.segmented(&id("grid-fit"), "Mode", &labels, at(&WarpFit::ALL, &g.fit));
    let shown = if g.depth > 0.0 {
        format!("{:.0}%", g.depth * 100.0)
    } else {
        "auto".into()
    };
    f.slider(&id("grid-depth"), "Depth", g.depth, (0.0, 0.5), shown);
    f.buttons(&id("grid-lay"), &["Reset grid"], false);
    f.hint(if g.moved {
        "Drag the points on the model."
    } else {
        "Drag the points on the model. Wrap follows corners and holes; Project goes straight."
    });
}

/// Applies a slider of [`grid_rows`]; returns whether it is one.
pub fn grid_edit(g: &mut WarpGrid, id: &str, v: f32) {
    let count = v.round().clamp(1.0, MAX_WARP as f32) as u32;
    match id {
        "grid-columns" => g.columns = count,
        "grid-rows" => g.rows = count,
        "grid-depth" => g.depth = if v < 0.005 { 0.0 } else { v },
        _ => {}
    }
}

/// What the ribbon's list begins with, before its pictures.
const RIBBON_FIRST: [&str; 2] = ["New text\u{2026}", "Import image\u{2026}"];

/// The pictures a ribbon can take: the built-in ribbons, then the project's images and the
/// textures that repeat.
fn ribbon_sources(ws: &Workspace) -> Vec<(TextureSource, String)> {
    BuiltinRibbon::ALL
        .iter()
        .map(|r| (TextureSource::Ribbon(*r), r.label().to_owned()))
        .chain(pictures::sources(ws))
        .collect()
}

/// What was chosen in the ribbon's list of pictures.
pub enum RibbonChoice {
    Picture(TextureSource),
    Text,
    Import,
}

pub fn ribbon_choice(ws: &Workspace, i: i32) -> Option<RibbonChoice> {
    let sources = ribbon_sources(ws);
    let i = usize::try_from(i).ok()?;
    match i.checked_sub(RIBBON_FIRST.len()) {
        None if i == 0 => Some(RibbonChoice::Text),
        None => Some(RibbonChoice::Import),
        Some(k) => sources.get(k).map(|(s, _)| RibbonChoice::Picture(*s)),
    }
}

/// The ribbon laid along a path. `closed`: the path has no ends.
pub fn ribbon_rows(
    f: &mut Form,
    p: &str,
    ws: &Workspace,
    r: &Ribbon,
    text: Option<&TextSpec>,
    closed: bool,
) {
    let id = |name: &str| format!("{p}{name}");
    f.section("Ribbon");
    let sources = ribbon_sources(ws);
    let k = sources.iter().position(|(s, _)| *s == r.picture);
    let mut names: Vec<String> = RIBBON_FIRST
        .iter()
        .map(|n| (*n).to_owned())
        .chain(sources.into_iter().map(|(_, n)| n))
        .collect();
    let k = k.map(|k| k + RIBBON_FIRST.len()).unwrap_or_else(|| {
        names.push("(missing)".into());
        names.len() - 1
    });
    f.dropdown(&id("picture"), "Image", names, k);
    if let Some(t) = text {
        text_rows(f, &id("t."), t);
        f.section("Along the path");
    }
    let labels = RibbonFit::ALL.map(RibbonFit::label);
    f.segmented(&id("fit"), "Mode", &labels, at(&RibbonFit::ALL, &r.fit));
    if r.fit != RibbonFit::Stretch {
        f.log_slider(
            &id("stretch"),
            "Length",
            r.stretch,
            RIBBON_STRETCH,
            format!("{:.0}%", r.stretch * 100.0),
        );
    }
    if r.fit == RibbonFit::Repeat && !closed {
        for (name, label, v) in [("start", "Start", r.start), ("end", "End", r.end)] {
            let shown = if v > 0.0 {
                format!("{:.0}%", v * 100.0)
            } else {
                "none".into()
            };
            f.slider(&id(name), label, v, (0.0, RIBBON_CAP), shown);
        }
    }
    if r.fit == RibbonFit::Once {
        f.unit(&id("where"), "Where", r.align);
    }
    f.slider(
        &id("offset"),
        "Offset",
        r.offset,
        (-1.0, 1.0),
        format!("{:.2}", r.offset),
    );
    f.check(&id("flip-u"), "Flip", "Horizontal", r.flip[0]);
    f.check(&id("flip-v"), "", "Vertical", r.flip[1]);
    if matches!(r.picture, TextureSource::Image(_)) {
        f.check(&id("colors"), "Paints", "Image colors", r.colors);
    }
    if !matches!(r.picture, TextureSource::Builtin(_)) {
        f.check(&id("relief"), "", "Height from brightness", r.relief);
    }
    if r.fit == RibbonFit::Repeat && !closed {
        f.hint("Start and End: the image's left and right parts, shown only at the path's ends.");
    }
}

/// Applies a slider of [`ribbon_rows`].
pub fn ribbon_edit(r: &mut Ribbon, id: &str, v: f32) {
    match id {
        "stretch" => r.stretch = 10f32.powf(v),
        "start" => r.start = v,
        "end" => r.end = v,
        "where" => r.align = v,
        "offset" => r.offset = if v.abs() < 0.005 { 0.0 } else { v },
        _ => {}
    }
}

pub fn ribbon_act(r: &mut Ribbon, id: &str, i: i32) {
    match id {
        "fit" => {
            if let Some(&fit) = RibbonFit::ALL.get(i.max(0) as usize) {
                r.fit = fit;
            }
        }
        "flip-u" => r.flip[0] = !r.flip[0],
        "flip-v" => r.flip[1] = !r.flip[1],
        "colors" => r.colors = !r.colors,
        "relief" => r.relief = !r.relief,
        _ => {}
    }
}
