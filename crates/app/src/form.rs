//! Data-driven panel rows. The panels describe themselves as a list of [`FormRow`]s each frame
//! (`build_*` in `panels.rs`, the Baking panel, the Export dialog); `form_ui.rs` draws them with
//! egui and reports what the user changed as [`FormEvent`]s, which go back to the panel's
//! `edit`, `act`, `text`, `color` and `released` handlers by row id.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// What a row shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RowKind {
    /// A section title.
    #[default]
    Section,
    /// A slider between `minimum` and `maximum` showing `text`.
    Slider,
    /// A check box captioned `text`.
    Check,
    /// A drop-down of `options`, `index` chosen.
    Dropdown,
    /// A text field showing `text`.
    Text,
    /// A colour swatch (`color`, sRGB) with its hex `text`.
    Color,
    /// Buttons side by side (`options`).
    Buttons,
    /// A paragraph of help.
    Hint,
    /// Buttons of which `index` is selected.
    Segmented,
    /// A grid of `images`, `index` selected.
    Images,
    /// A label and a read-only `text`.
    Info,
    /// A large `image` with a title (`label`) and `text`.
    Stamp,
    /// A list item: name (`label`), description (`text`), a colour tag and buttons.
    Item,
    /// Pictures (`images`) with names (`options`) in columns, `index` selected; `marks` are
    /// starred. A picture is `value` of its width high (0: wide, for strokes). A click on a
    /// tile's star reports the row's id with `-star` added, a double click with `-open`.
    Tiles,
    /// `image` across the panel's width.
    Wide,
    /// A field of several lines across the panel's width, showing `text`. Every change is reported
    /// as it is typed.
    Lines,
}

/// A picture shown in a form (brush alphas, project images, the brush stamp): straight RGBA8
/// pixels with an id the drawing code caches its texture by. The default is an empty picture
/// ("no image").
#[derive(Debug, Clone, Default)]
pub struct Picture(Option<Arc<PictureData>>);

#[derive(Debug)]
pub struct PictureData {
    pub id: u64,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Picture {
    /// A picture of `width` * `height` RGBA8 pixels.
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Picture {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        debug_assert_eq!(rgba.len(), (width * height * 4) as usize);
        Picture(Some(Arc::new(PictureData {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            width,
            height,
            rgba,
        })))
    }

    pub fn data(&self) -> Option<&PictureData> {
        self.0.as_deref()
    }

    pub fn id(&self) -> u64 {
        self.0.as_ref().map_or(0, |d| d.id)
    }
}

impl PartialEq for Picture {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}

/// An sRGB display colour for a linear colour.
pub fn color_of(linear: [f32; 3]) -> [u8; 3] {
    linear.map(|v| cadmium_material::color::quantize_u8(cadmium_material::color::linear_to_srgb(v)))
}

/// The linear colour of a display colour.
pub fn linear_of(c: [u8; 3]) -> [f32; 3] {
    c.map(|v| cadmium_material::color::srgb_to_linear(v as f32 / 255.0))
}

/// One row of a panel.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FormRow {
    pub kind: RowKind,
    pub id: String,
    pub label: String,
    pub value: f32,
    pub minimum: f32,
    pub maximum: f32,
    pub text: String,
    /// A leading check box (channel rows): `checked` is its state.
    pub toggle: bool,
    pub checked: bool,
    pub enabled: bool,
    pub index: i32,
    /// sRGB.
    pub color: [u8; 3],
    pub indent: i32,
    /// A text row reports every change as it is typed (a search field), not only when it is
    /// confirmed.
    pub live: bool,
    /// The row continues the toggled row above it: its label starts where that row's does,
    /// past the check box.
    pub under_toggle: bool,
    pub options: Vec<String>,
    pub images: Vec<Picture>,
    pub image: Picture,
    /// Tiles that are starred.
    pub marks: Vec<bool>,
    /// Buttons: the first is what the rows above it are for.
    pub primary: bool,
    /// A section that is folded until it is opened (see `FormUi::folds`).
    pub folded: bool,
}

/// What the user did to a row: the row's id and the change.
#[derive(Debug, Clone, PartialEq)]
pub enum FormEvent {
    /// A slider moved to a value.
    Edit(String, f32),
    /// A button, check box (index -1), drop-down entry or picture was chosen.
    Act(String, i32),
    /// A text field was confirmed.
    Text(String, String),
    /// A colour was picked (linear RGB).
    Color(String, [f32; 3]),
    /// A slider was let go (ends a merged undo step).
    Released,
}

/// Rows of one panel.
#[derive(Default)]
pub struct Form {
    pub rows: Vec<FormRow>,
    /// The first rows, which stay in view while the others scroll.
    pub pinned: usize,
    /// The row from which on they stay in view below the others: what the panel is for (its
    /// "Bake", its "Export") is not to be scrolled to.
    pub foot: Option<usize>,
}

impl std::fmt::Debug for Form {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Form")
            .field("rows", &self.rows.len())
            .finish()
    }
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

impl Form {
    fn push(&mut self, row: FormRow) -> &mut FormRow {
        self.rows.push(FormRow {
            enabled: true,
            ..row
        });
        self.rows.last_mut().expect("just pushed")
    }

    pub fn section(&mut self, title: &str) {
        self.push(FormRow {
            kind: RowKind::Section,
            label: title.to_uppercase(),
            ..Default::default()
        });
    }

    /// A section that is folded at first, for what is seldom needed. `now` says beside its title
    /// what is set in it (empty: nothing out of the ordinary), so nothing works unseen.
    pub fn seldom(&mut self, title: &str, now: &str) {
        self.push(FormRow {
            kind: RowKind::Section,
            label: title.to_uppercase(),
            text: now.into(),
            folded: true,
            ..Default::default()
        });
    }

    pub fn hint(&mut self, text: &str) {
        self.push(FormRow {
            kind: RowKind::Hint,
            text: text.into(),
            ..Default::default()
        });
    }

    pub fn info(&mut self, label: &str, text: &str) {
        self.push(FormRow {
            kind: RowKind::Info,
            label: label.into(),
            text: text.into(),
            ..Default::default()
        });
    }

    /// A linear slider showing `text`.
    pub fn slider(
        &mut self,
        id: &str,
        label: &str,
        value: f32,
        range: (f32, f32),
        text: String,
    ) -> &mut FormRow {
        self.push(FormRow {
            kind: RowKind::Slider,
            id: id.into(),
            label: label.into(),
            value,
            minimum: range.0,
            maximum: range.1,
            text,
            ..Default::default()
        })
    }

    /// A slider over `[0, 1]` showing two decimals.
    pub fn unit(&mut self, id: &str, label: &str, value: f32) -> &mut FormRow {
        self.slider(id, label, value, (0.0, 1.0), format!("{value:.2}"))
    }

    /// A logarithmic slider: the row's value is log10 of `value`.
    pub fn log_slider(
        &mut self,
        id: &str,
        label: &str,
        value: f32,
        range: (f32, f32),
        text: String,
    ) -> &mut FormRow {
        self.slider(
            id,
            label,
            value.max(1e-9).log10(),
            (range.0.log10(), range.1.log10()),
            text,
        )
    }

    pub fn check(&mut self, id: &str, label: &str, caption: &str, checked: bool) -> &mut FormRow {
        self.push(FormRow {
            kind: RowKind::Check,
            id: id.into(),
            label: label.into(),
            text: caption.into(),
            checked,
            ..Default::default()
        })
    }

    pub fn dropdown(&mut self, id: &str, label: &str, options: Vec<String>, index: usize) {
        self.push(FormRow {
            kind: RowKind::Dropdown,
            id: id.into(),
            label: label.into(),
            options,
            index: index as i32,
            ..Default::default()
        });
    }

    pub fn segmented(&mut self, id: &str, label: &str, options: &[&str], index: usize) {
        self.push(FormRow {
            kind: RowKind::Segmented,
            id: id.into(),
            label: label.into(),
            options: strings(options),
            index: index as i32,
            ..Default::default()
        });
    }

    pub fn text(&mut self, id: &str, label: &str, text: &str) -> &mut FormRow {
        self.push(FormRow {
            kind: RowKind::Text,
            id: id.into(),
            label: label.into(),
            text: text.into(),
            ..Default::default()
        })
    }

    pub fn lines(&mut self, id: &str, text: &str) {
        self.push(FormRow {
            kind: RowKind::Lines,
            id: id.into(),
            text: text.into(),
            ..Default::default()
        });
    }

    /// A colour (linear RGB) with its hex text.
    pub fn color(&mut self, id: &str, label: &str, linear: [f32; 3]) -> &mut FormRow {
        self.push(FormRow {
            kind: RowKind::Color,
            id: id.into(),
            label: label.into(),
            color: color_of(linear),
            text: cadmium_core::colors::hex_of(linear),
            ..Default::default()
        })
    }

    /// Buttons side by side; `indent` aligns them with the editors of labelled rows.
    pub fn buttons(&mut self, id: &str, labels: &[&str], indent: bool) -> &mut FormRow {
        self.push(FormRow {
            kind: RowKind::Buttons,
            id: id.into(),
            label: if indent { " ".into() } else { String::new() },
            options: strings(labels),
            ..Default::default()
        })
    }

    pub fn images(&mut self, id: &str, images: Vec<Picture>, index: usize) {
        self.push(FormRow {
            kind: RowKind::Images,
            id: id.into(),
            images,
            index: index as i32,
            ..Default::default()
        });
    }

    /// The rows so far stay in view while those that follow scroll.
    pub fn pin(&mut self) {
        self.pinned = self.rows.len();
    }

    /// The rows that follow stay in view below the ones so far.
    pub fn foot(&mut self) {
        self.foot = Some(self.rows.len());
    }

    /// The rows above, those that scroll, and those below.
    pub fn parts(&self) -> (&[FormRow], &[FormRow], &[FormRow]) {
        let (rows, foot) = self.rows.split_at(self.foot.unwrap_or(self.rows.len()));
        let (pinned, rows) = rows.split_at(self.pinned.min(rows.len()));
        (pinned, rows, foot)
    }

    /// Wide pictures with names; `starred` of them are marked.
    pub fn tiles(
        &mut self,
        id: &str,
        tiles: Vec<(Picture, String, bool)>,
        selected: Option<usize>,
    ) -> &mut FormRow {
        let mut row = FormRow {
            kind: RowKind::Tiles,
            id: id.into(),
            index: selected.map_or(-1, |k| k as i32),
            ..Default::default()
        };
        for (picture, name, starred) in tiles {
            row.images.push(picture);
            row.options.push(name);
            row.marks.push(starred);
        }
        self.push(row)
    }

    pub fn wide(&mut self, image: Picture) {
        self.push(FormRow {
            kind: RowKind::Wide,
            image,
            ..Default::default()
        });
    }

    pub fn stamp(&mut self, image: Picture, title: &str, detail: &str) {
        self.push(FormRow {
            kind: RowKind::Stamp,
            image,
            label: title.into(),
            text: detail.into(),
            ..Default::default()
        });
    }

    /// A list item: name, description, a colour tag (sRGB) and buttons.
    pub fn item(
        &mut self,
        id: &str,
        name: &str,
        detail: &str,
        tag: [u8; 3],
        buttons: &[&str],
    ) -> &mut FormRow {
        self.push(FormRow {
            kind: RowKind::Item,
            id: id.into(),
            label: name.into(),
            text: detail.into(),
            color: tag,
            options: strings(buttons),
            ..Default::default()
        })
    }
}

impl FormRow {
    /// Adds the leading channel check box.
    pub fn toggled(&mut self, on: bool) -> &mut Self {
        self.toggle = true;
        self.checked = on;
        self.enabled = on;
        self
    }

    /// Buttons: the first is what the rows above it are for, and stands out.
    pub fn primary(&mut self) -> &mut Self {
        self.primary = true;
        self
    }

    pub fn enabled_if(&mut self, on: bool) -> &mut Self {
        self.enabled = on;
        self
    }

    pub fn indented(&mut self, level: i32) -> &mut Self {
        self.indent = level;
        self
    }

    pub fn selected(&mut self, on: bool) -> &mut Self {
        self.checked = on;
        self
    }

    /// A text row that reports every change as it is typed.
    pub fn live(&mut self) -> &mut Self {
        self.live = true;
        self
    }

    /// Tiles: their pictures are `height` of their width high.
    pub fn shaped(&mut self, height: f32) -> &mut Self {
        self.value = height;
        self
    }

    /// Tiles: they cannot be starred.
    pub fn plain(&mut self) -> &mut Self {
        self.marks.clear();
        self
    }

    /// Tiles: their pictures are as high as they are wide.
    pub fn square(&mut self) -> &mut Self {
        self.value = 1.0;
        self
    }

    /// The row continues the toggled row above it (lines its label up past the check box).
    pub fn under_toggle(&mut self) -> &mut Self {
        self.under_toggle = true;
        self
    }
}

/// A grayscale buffer (`size` * `size`) as a picture: white on black.
pub fn gray_image(pixels: &[u8], size: u32) -> Picture {
    let rgba = pixels.iter().flat_map(|&v| [v, v, v, 255]).collect();
    Picture::new(size, size, rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_round_trip_and_pictures_compare_by_identity() {
        let linear = linear_of([200, 100, 50]);
        assert_eq!(color_of(linear), [200, 100, 50]);
        let a = gray_image(&[0, 255, 128, 64], 2);
        assert_eq!(a.data().map(|d| d.rgba.len()), Some(16));
        assert_eq!(a, a.clone());
        assert_ne!(a, gray_image(&[0, 255, 128, 64], 2));
        assert_eq!(Picture::default().id(), 0);
    }

    #[test]
    fn rows_are_built_enabled() {
        let mut f = Form::default();
        f.section("Brush");
        f.unit("hardness", "Hardness", 0.25).toggled(false);
        f.buttons("ops", &["A", "B"], true);
        assert_eq!(f.rows[0].label, "BRUSH");
        assert_eq!(f.rows[1].text, "0.25");
        assert!(f.rows[1].toggle && !f.rows[1].enabled);
        assert_eq!(f.rows[2].options, ["A", "B"]);
        assert_eq!(f.rows[2].label, " ");
    }

    #[test]
    fn a_form_has_rows_that_stay_above_and_below() {
        let mut f = Form::default();
        f.hint("a");
        assert_eq!(f.parts().1.len(), 1);
        f.pin();
        f.hint("b");
        f.hint("c");
        f.foot();
        f.buttons("do", &["Do"], false);
        let (above, rows, below) = f.parts();
        assert_eq!((above.len(), rows.len(), below.len()), (1, 2, 1));
        assert_eq!(below[0].id, "do");
    }
}
