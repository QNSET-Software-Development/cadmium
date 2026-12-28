//! Pictures made of shapes: SVG files, and text.
//!
//! An SVG file is kept as it is and drawn at whatever size it is needed at ([`VectorImage`]).
//! Text is kept as an SVG file as well: the outlines of its letters, with what they were made of
//! ([`TextSpec`]) in the file. A project with text therefore looks the same on a computer without
//! the font; the font is only needed to change the text.

use fontdb::{Database, Style};
use resvg::{tiny_skia, usvg};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::{Arc, OnceLock};

/// Longest side an SVG file is first drawn at (larger where it is needed larger).
pub const VECTOR_SIDE: u32 = 2048;

/// The longest side, and the most pixels, an SVG file is ever drawn at.
const MAX_SIDE: u32 = 8192;
const MAX_PIXELS: u64 = 1 << 24;

/// The element of the SVG file that holds what a text was made of.
const TEXT_ID: &str = "cadmium-text";

/// Whether a file is SVG, by its start.
pub fn is_svg(bytes: &[u8]) -> bool {
    let head = &bytes[..bytes.len().min(4096)];
    let head = head.strip_prefix(b"\xef\xbb\xbf").unwrap_or(head);
    let head = String::from_utf8_lossy(head);
    let start = head.trim_start();
    start.starts_with("<svg")
        || ((start.starts_with("<?xml") || start.starts_with("<!")) && start.contains("<svg"))
}

/// The fonts of the computer and the few that come with Cadmium.
pub fn fonts() -> &'static Arc<Database> {
    static FONTS: OnceLock<Arc<Database>> = OnceLock::new();
    FONTS.get_or_init(|| {
        let mut db = Database::new();
        for font in [
            epaint_default_fonts::UBUNTU_LIGHT,
            epaint_default_fonts::HACK_REGULAR,
            epaint_default_fonts::NOTO_EMOJI_REGULAR,
        ] {
            db.load_font_data(font.to_vec());
        }
        db.load_system_fonts();
        // What a family that is not there falls back to.
        for set in [
            Database::set_serif_family,
            Database::set_sans_serif_family,
            Database::set_cursive_family,
            Database::set_fantasy_family,
        ] {
            set(&mut db, DEFAULT_FONT);
        }
        db.set_monospace_family("Hack");
        Arc::new(db)
    })
}

/// A font that is always there.
pub const DEFAULT_FONT: &str = "Ubuntu";

/// One style of a font: its weight (400: regular, 700: bold) and whether it is italic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FontStyle {
    pub italic: bool,
    pub weight: u16,
}

impl FontStyle {
    pub fn label(self) -> String {
        let weight = match self.weight {
            0..=149 => "Thin",
            150..=249 => "Extra Light",
            250..=349 => "Light",
            350..=449 => "Regular",
            450..=549 => "Medium",
            550..=649 => "Semibold",
            650..=749 => "Bold",
            750..=849 => "Extra Bold",
            _ => "Black",
        };
        match (self.italic, weight) {
            (false, w) => w.to_owned(),
            (true, "Regular") => "Italic".to_owned(),
            (true, w) => format!("{w} Italic"),
        }
    }
}

/// The fonts text can have, by name, each with its styles.
pub fn font_families() -> &'static BTreeMap<String, Vec<FontStyle>> {
    static FAMILIES: OnceLock<BTreeMap<String, Vec<FontStyle>>> = OnceLock::new();
    FAMILIES.get_or_init(|| {
        let mut out: BTreeMap<String, Vec<FontStyle>> = BTreeMap::new();
        for face in fonts().faces() {
            let Some((family, _)) = face.families.first() else {
                continue;
            };
            // (Names that start so are the system's own, not for use.)
            if family.starts_with(['.', '@']) {
                continue;
            }
            let style = FontStyle {
                italic: face.style != Style::Normal,
                weight: face.weight.0,
            };
            let styles = out.entry(family.clone()).or_default();
            if !styles.contains(&style) {
                styles.push(style);
            }
        }
        out.values_mut().for_each(|s| s.sort());
        out
    })
}

fn options() -> usvg::Options<'static> {
    let mut o = usvg::Options {
        fontdb: fonts().clone(),
        font_family: DEFAULT_FONT.to_owned(),
        ..Default::default()
    };
    // A project has to be whole by itself: files an SVG file only names are not looked for.
    o.image_href_resolver.resolve_string = Box::new(|_, _| None);
    o
}

/// An SVG file, read and ready to be drawn.
#[derive(Clone)]
pub struct VectorImage {
    tree: usvg::Tree,
}

impl std::fmt::Debug for VectorImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let size = self.tree.size();
        write!(f, "VectorImage({} \u{d7} {})", size.width(), size.height())
    }
}

impl VectorImage {
    pub fn read(bytes: &[u8]) -> Result<Self, String> {
        let tree = usvg::Tree::from_data(bytes, &options())
            .map_err(|e| format!("this SVG file cannot be read: {e}"))?;
        Ok(VectorImage { tree })
    }

    /// Pixels it is drawn at, `side` at its longest side.
    pub fn pixels(&self, side: u32) -> (u32, u32) {
        let size = self.tree.size();
        let scale = side as f32 / size.width().max(size.height()).max(1e-6);
        let px = |v: f32| ((v * scale).round() as u32).clamp(1, side.max(1));
        (px(size.width()), px(size.height()))
    }

    /// Whether it can be drawn at this size.
    pub fn fits(width: u32, height: u32) -> bool {
        width.max(height) <= MAX_SIDE && u64::from(width) * u64::from(height) <= MAX_PIXELS
    }

    /// Draws it: 8-bit RGBA (sRGB, straight alpha), top row first. Where it is empty the pixels
    /// have the colour of what is beside them, so that nothing dark shows at its edges when it is
    /// read between pixels.
    pub fn draw(&self, width: u32, height: u32) -> Option<Vec<u8>> {
        if width == 0 || height == 0 || !Self::fits(width, height) {
            return None;
        }
        let size = self.tree.size();
        let mut pixmap = tiny_skia::Pixmap::new(width, height)?;
        let scale = tiny_skia::Transform::from_scale(
            width as f32 / size.width(),
            height as f32 / size.height(),
        );
        resvg::render(&self.tree, scale, &mut pixmap.as_mut());
        let mut rgba = pixmap.take_demultiplied();
        bleed(&mut rgba, width as usize, height as usize);
        Some(rgba)
    }
}

/// Gives empty pixels the colour of the ones around them, further off that of the nearest one in
/// the row (or of the row above).
fn bleed(rgba: &mut [u8], w: usize, h: usize) {
    let filled: Vec<bool> = rgba.chunks_exact(4).map(|p| p[3] > 0).collect();
    if filled.iter().all(|f| *f) || !filled.iter().any(|f| *f) {
        return;
    }
    let mut row: Vec<[u8; 3]> = vec![[0; 3]; w];
    for y in 0..h {
        let mut any = false;
        // (From left to right, then what lies before the first one from right to left.)
        let mut last = None;
        for (x, slot) in row.iter_mut().enumerate() {
            let i = y * w + x;
            if filled[i] {
                last = Some([rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]]);
                any = true;
            }
            if let Some(c) = last {
                *slot = c;
            }
        }
        if any {
            let first = (0..w).find(|x| filled[y * w + x]).unwrap_or(0);
            let c = row[first];
            row[..first].fill(c);
        }
        for (x, &beside) in row.iter().enumerate() {
            let i = y * w + x;
            if filled[i] {
                continue;
            }
            let (mut sum, mut n) = ([0u32; 3], 0u32);
            for (dx, dy) in [
                (-1i64, 0i64),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (1, -1),
                (-1, 1),
                (1, 1),
            ] {
                let (px, py) = (x as i64 + dx, y as i64 + dy);
                if px < 0 || py < 0 || px >= w as i64 || py >= h as i64 {
                    continue;
                }
                let k = py as usize * w + px as usize;
                if filled[k] {
                    for c in 0..3 {
                        sum[c] += u32::from(rgba[k * 4 + c]);
                    }
                    n += 1;
                }
            }
            let c = if n > 0 {
                sum.map(|v| (v / n) as u8)
            } else {
                beside
            };
            rgba[i * 4..i * 4 + 3].copy_from_slice(&c);
        }
    }
}

/// An SVG file whose text is turned into shapes, so that it looks the same without the fonts;
/// `None` when it has none.
pub fn text_to_shapes(bytes: &[u8]) -> Result<Option<Vec<u8>>, String> {
    let image = VectorImage::read(bytes)?;
    if !image.tree.has_text_nodes() {
        return Ok(None);
    }
    let options = usvg::WriteOptions {
        preserve_text: false,
        ..Default::default()
    };
    Ok(Some(image.tree.to_string(&options).into_bytes()))
}

/// How the lines of a text lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextAlign {
    Left,
    #[default]
    Center,
    Right,
}

impl TextAlign {
    pub const ALL: [TextAlign; 3] = [TextAlign::Left, TextAlign::Center, TextAlign::Right];

    pub fn label(self) -> &'static str {
        match self {
            TextAlign::Left => "Left",
            TextAlign::Center => "Center",
            TextAlign::Right => "Right",
        }
    }
}

/// A text and how it is set. Lengths are in heights of the type.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextSpec {
    /// One or more lines.
    pub text: String,
    /// The font, by the name of its family.
    pub font: String,
    pub weight: u16,
    pub italic: bool,
    pub align: TextAlign,
    /// Added between letters.
    pub spacing: f32,
    /// From line to line.
    pub line: f32,
    /// Only the letters' outlines, this thick (0: solid letters).
    pub outline: f32,
}

impl Default for TextSpec {
    fn default() -> Self {
        TextSpec {
            text: "Text".into(),
            font: DEFAULT_FONT.into(),
            weight: 400,
            italic: false,
            align: TextAlign::Center,
            spacing: 0.0,
            line: 1.2,
            outline: 0.0,
        }
    }
}

/// Most letters of one text.
pub const MAX_TEXT: usize = 2000;

/// Units of the SVG file to the height of the type.
const EM: f32 = 200.0;

impl TextSpec {
    /// The settings in the ranges the interface offers.
    pub fn sanitized(mut self) -> Self {
        let within = |v: f32, lo: f32, hi: f32, d: f32| {
            if v.is_finite() { v.clamp(lo, hi) } else { d }
        };
        self.spacing = within(self.spacing, -0.2, 2.0, 0.0);
        self.line = within(self.line, 0.5, 4.0, 1.2);
        self.outline = within(self.outline, 0.0, 0.2, 0.0);
        self.weight = self.weight.clamp(100, 950);
        self.text = self
            .text
            .replace("\r\n", "\n")
            .chars()
            .map(|c| if c == '\t' { ' ' } else { c })
            .filter(|c| *c == '\n' || !c.is_control())
            .take(MAX_TEXT)
            .collect();
        self
    }

    /// Whether its font is on this computer.
    pub fn has_font(&self) -> bool {
        font_families().contains_key(&self.font)
    }

    /// The text as an SVG file: the outlines of its letters in white, cropped to them, and what
    /// it was made of.
    pub fn to_svg(&self) -> Result<Vec<u8>, String> {
        let spec = self.clone().sanitized();
        let lines: Vec<&str> = spec.text.split('\n').collect();
        if lines.iter().all(|l| l.trim().is_empty()) {
            return Err("The text is empty.".into());
        }
        let anchor = match spec.align {
            TextAlign::Left => "start",
            TextAlign::Center => "middle",
            TextAlign::Right => "end",
        };
        let mut source = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"10\" height=\"10\">\
             <g font-family=\"{}\" font-size=\"{EM}\" font-weight=\"{}\" font-style=\"{}\" \
             letter-spacing=\"{}\" text-anchor=\"{anchor}\" xml:space=\"preserve\">",
            escape(&spec.font),
            spec.weight,
            if spec.italic { "italic" } else { "normal" },
            spec.spacing * EM,
        );
        for (k, line) in lines.iter().enumerate() {
            let y = k as f32 * spec.line * EM;
            let _ = write!(source, "<text x=\"0\" y=\"{y}\">{}</text>", escape(line));
        }
        source.push_str("</g></svg>");
        let tree = usvg::Tree::from_str(&source, &options()).map_err(|e| e.to_string())?;
        let mut shape = Shape::default();
        shape.add(tree.root());
        let (Some([x0, y0, x1, y1]), false) = (shape.bounds, shape.path.is_empty()) else {
            return Err("None of the text's letters is in the font.".into());
        };
        // As high as its lines are, whatever letters are in them: a text that gets its first "g"
        // keeps its size.
        let last = (lines.len() - 1) as f32 * spec.line * EM;
        let (y0, y1) = (y0.min(-0.76 * EM), y1.max(last + 0.24 * EM));
        // Room for the outline, and a hair so that the edge pixels are empty.
        let room = spec.outline * EM * 0.5 + EM * 0.01;
        let (x, y) = (x0 - room, y0 - room);
        let (w, h) = (x1 - x0 + 2.0 * room, y1 - y0 + 2.0 * room);
        let paint = if spec.outline > 0.0 {
            format!(
                "fill=\"none\" stroke=\"#fff\" stroke-width=\"{:.2}\" stroke-linejoin=\"round\"",
                spec.outline * EM
            )
        } else {
            "fill=\"#fff\"".to_owned()
        };
        let made_of = serde_json::to_string(&spec).map_err(|e| e.to_string())?;
        Ok(format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w:.2}\" height=\"{h:.2}\" \
             viewBox=\"{x:.2} {y:.2} {w:.2} {h:.2}\">\n<desc id=\"{TEXT_ID}\">{}</desc>\n\
             <path {paint} d=\"{}\"/>\n</svg>\n",
            escape(&made_of),
            shape.path,
        )
        .into_bytes())
    }

    /// What the text in an SVG file was made of, when it is one of these.
    pub fn of(bytes: &[u8]) -> Option<TextSpec> {
        // (Looked for before the whole file is read: most are not.)
        let id = format!("id=\"{TEXT_ID}\"");
        let head = &bytes[..bytes.len().min(16 * 1024)];
        if !head.windows(id.len()).any(|w| w == id.as_bytes()) {
            return None;
        }
        let text = std::str::from_utf8(bytes).ok()?;
        let doc = usvg::roxmltree::Document::parse(text).ok()?;
        let desc = doc
            .descendants()
            .find(|n| n.attribute("id") == Some(TEXT_ID))?;
        serde_json::from_str(desc.text()?).ok()
    }

    /// The width and height of the text in one of these files. The height of its type is the same
    /// in all of them.
    pub fn extent(bytes: &[u8]) -> Option<(f32, f32)> {
        let text = std::str::from_utf8(bytes).ok()?;
        let head = &text[..text.find('>')?];
        let value = |name: &str| -> Option<f32> {
            let rest = &head[head.find(&format!(" {name}=\""))? + name.len() + 3..];
            rest[..rest.find('"')?].parse().ok()
        };
        Some((value("width")?, value("height")?)).filter(|(w, h)| *w > 0.0 && *h > 0.0)
    }

    /// A short name for it: its first words.
    pub fn title(&self) -> String {
        let words: Vec<&str> = self.text.split_whitespace().collect();
        let mut out: String = words.join(" ").chars().take(24).collect();
        if out.len() < words.join(" ").len() {
            out.push('\u{2026}');
        }
        if out.is_empty() { "Text".into() } else { out }
    }
}

fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            c => out.push(c),
        }
    }
    out
}

/// The outlines in a tree, as one path.
#[derive(Default)]
struct Shape {
    path: String,
    /// `[left, top, right, bottom]`.
    bounds: Option<[f32; 4]>,
}

impl Shape {
    fn add(&mut self, group: &usvg::Group) {
        for node in group.children() {
            match node {
                usvg::Node::Group(g) => self.add(g),
                usvg::Node::Text(t) => self.add(t.flattened()),
                usvg::Node::Path(p) => self.add_path(p),
                usvg::Node::Image(_) => {}
            }
        }
    }

    fn add_path(&mut self, path: &usvg::Path) {
        use tiny_skia::PathSegment;
        let Some(path) = path.data().clone().transform(path.abs_transform()) else {
            return;
        };
        let b = path.compute_tight_bounds().unwrap_or(path.bounds());
        let b = [b.left(), b.top(), b.right(), b.bottom()];
        self.bounds = Some(match self.bounds {
            None => b,
            Some(o) => [
                o[0].min(b[0]),
                o[1].min(b[1]),
                o[2].max(b[2]),
                o[3].max(b[3]),
            ],
        });
        let out = &mut self.path;
        for s in path.segments() {
            // (Writing to a string cannot fail.)
            let _ = match s {
                PathSegment::MoveTo(p) => write!(out, "M{:.2} {:.2}", p.x, p.y),
                PathSegment::LineTo(p) => write!(out, "L{:.2} {:.2}", p.x, p.y),
                PathSegment::QuadTo(a, p) => {
                    write!(out, "Q{:.2} {:.2} {:.2} {:.2}", a.x, a.y, p.x, p.y)
                }
                PathSegment::CubicTo(a, b, p) => write!(
                    out,
                    "C{:.2} {:.2} {:.2} {:.2} {:.2} {:.2}",
                    a.x, a.y, b.x, b.y, p.x, p.y
                ),
                PathSegment::Close => write!(out, "Z"),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOGO: &str = r##"<?xml version="1.0"?>
<!-- a red disc on the left, a blue square on the right -->
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100">
<circle cx="50" cy="50" r="40" fill="#ff0000"/><rect x="110" y="10" width="80" height="80" fill="#0000ff"/>
</svg>"##;

    fn pixel(rgba: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * w + x) * 4) as usize;
        [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
    }

    #[test]
    fn svg_files_are_drawn_at_any_size() {
        assert!(is_svg(LOGO.as_bytes()));
        assert!(!is_svg(b"\x89PNG\r\n") && !is_svg(b"<html><body/></html>"));
        let image = VectorImage::read(LOGO.as_bytes()).expect("read");
        assert_eq!(image.pixels(400), (400, 200));
        for side in [100, 1000] {
            let (w, h) = image.pixels(side);
            let px = image.draw(w, h).expect("drawn");
            assert_eq!(pixel(&px, w, w / 4, h / 2), [255, 0, 0, 255]);
            assert_eq!(pixel(&px, w, w * 3 / 4, h / 2), [0, 0, 255, 255]);
            // Beside the shapes it is empty, in their colour.
            let corner = pixel(&px, w, 0, h / 2);
            assert_eq!(corner, [255, 0, 0, 0]);
        }
        assert!(image.draw(100_000, 50_000).is_none(), "far too large");
        assert!(VectorImage::read(b"<svg").is_err());
    }

    #[test]
    fn an_svg_file_reads_no_other_files() {
        let dir = tempfile::tempdir().expect("dir");
        let secret = dir.path().join("secret.png");
        crate::write_rgba8_png(&secret, 1, 1, &[1, 2, 3, 255]).expect("written");
        let svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"8\" height=\"8\">\
             <image href=\"{}\" width=\"8\" height=\"8\"/></svg>",
            secret.display()
        );
        let image = VectorImage::read(svg.as_bytes()).expect("read");
        assert!(image.draw(8, 8).expect("drawn").iter().all(|v| *v == 0));
    }

    #[test]
    fn text_is_outlines_that_remember_what_they_were() {
        let spec = TextSpec {
            text: "\u{c7}A\u{11e} & <br>\n\u{130}ki".into(),
            spacing: 0.1,
            ..Default::default()
        };
        let svg = spec.to_svg().expect("set");
        assert!(is_svg(&svg));
        // No letters in the file but in its description.
        let text = String::from_utf8(svg.clone()).expect("text");
        assert!(!text.contains("<text") && text.contains("<path"));
        assert_eq!(TextSpec::of(&svg).as_ref(), Some(&spec));
        assert_eq!(TextSpec::of(LOGO.as_bytes()), None);
        let (width, height) = TextSpec::extent(&svg).expect("its size");
        assert!(
            width > 1.5 * EM && height > 1.2 * EM,
            "{width} \u{d7} {height}"
        );
        assert_eq!(spec.title(), "\u{c7}A\u{11e} & <br> \u{130}ki");
        let image = VectorImage::read(&svg).expect("read");
        let (w, h) = image.pixels(256);
        assert!(w > h, "{w} \u{d7} {h}");
        let px = image.draw(w, h).expect("drawn");
        let ink = px.chunks(4).filter(|p| p[3] > 128).count() as f32 / (w * h) as f32;
        assert!((0.04..0.6).contains(&ink), "{ink}");
        assert!(px.chunks(4).all(|p| p[..3] == [255; 3]), "white all over");
        assert!(
            TextSpec {
                text: " \n ".into(),
                ..spec
            }
            .to_svg()
            .is_err()
        );
    }

    #[test]
    fn text_settings_change_its_shape() {
        let size = |spec: &TextSpec| {
            let image = VectorImage::read(&spec.to_svg().expect("set")).expect("read");
            let s = image.tree.size();
            (s.width(), s.height())
        };
        let ink = |spec: &TextSpec| {
            let image = VectorImage::read(&spec.to_svg().expect("set")).expect("read");
            let px = image.draw(300, 100).expect("drawn");
            px.chunks(4).map(|p| f32::from(p[3]) / 255.0).sum::<f32>()
        };
        let one = TextSpec {
            text: "HILL".into(),
            ..Default::default()
        };
        let wide = TextSpec {
            spacing: 0.5,
            ..one.clone()
        };
        let two = TextSpec {
            text: "HILL\nHILL".into(),
            ..one.clone()
        };
        let (a, b, c) = (size(&one), size(&wide), size(&two));
        assert!(b.0 > a.0 + 1.4 * EM && (b.1 - a.1).abs() < 1.0);
        assert!((c.1 - a.1 - 1.2 * EM).abs() < 1.0 && (c.0 - a.0).abs() < 1.0);
        let lines = TextSpec {
            outline: 0.01,
            ..one.clone()
        };
        assert!(ink(&lines) < 0.8 * ink(&one));
    }

    #[test]
    fn text_in_svg_files_becomes_shapes() {
        assert_eq!(text_to_shapes(LOGO.as_bytes()), Ok(None));
        let svg = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"90\" height=\"30\">\
                   <text x=\"5\" y=\"24\" font-size=\"24\" font-family=\"Ubuntu\">Label</text></svg>";
        let shapes = text_to_shapes(svg.as_bytes())
            .expect("read")
            .expect("it has text");
        assert!(!String::from_utf8_lossy(&shapes).contains("<text"));
        let draw = |b: &[u8]| VectorImage::read(b).expect("read").draw(90, 30);
        assert_eq!(draw(svg.as_bytes()), draw(&shapes));
    }

    #[test]
    fn there_are_fonts_everywhere() {
        let families = font_families();
        for f in [DEFAULT_FONT, "Hack"] {
            assert!(!families[f].is_empty(), "{f}");
        }
        assert!(TextSpec::default().has_font());
        let label = |weight, italic| FontStyle { weight, italic }.label();
        assert_eq!(label(400, false), "Regular");
        assert_eq!(label(400, true), "Italic");
        assert_eq!(label(700, true), "Bold Italic");
    }
}
