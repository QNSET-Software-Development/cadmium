//! Brush alphas and presets for the brush panel, shared by the shells: the alpha choices,
//! grayscale thumbnails of alphas and of the stamp as painted, alpha import, and saving,
//! naming and deleting the user's presets.

use crate::session::{Level, Session};
use crate::settings::{BrushPreset, MaterialValues};
use cadmium_painting::{AlphaImage, BrushAlpha, BrushParams, BuiltinAlpha, brush::falloff};

/// The alphas to choose from: round, the built-ins, then the project's imported images, each
/// with its name.
pub fn alpha_choices(s: &Session) -> Vec<(BrushAlpha, String)> {
    let mut choices: Vec<(BrushAlpha, String)> = vec![(BrushAlpha::Round, "Round".into())];
    choices.extend(
        BuiltinAlpha::ALL
            .iter()
            .map(|&b| (BrushAlpha::Builtin(b), b.label().to_owned())),
    );
    if let Some(ws) = &s.ws {
        for r in &ws.project.resources {
            if r.kind == cadmium_document::ResourceKind::BrushAlpha {
                choices.push((BrushAlpha::Image(r.id), r.name.clone()));
            }
        }
    }
    choices
}

/// A `size`^2 grayscale thumbnail of an alpha (round: the soft falloff), or `None` when an
/// imported alpha is not loaded.
pub fn alpha_pixels(s: &Session, alpha: BrushAlpha, size: usize) -> Option<Vec<u8>> {
    let library = s.ws.as_ref().map(|ws| ws.alphas().clone());
    // Built-in alphas need no project.
    let image = match &library {
        Some(l) => l.get(alpha),
        None => cadmium_painting::AlphaLibrary::builtins().get(alpha),
    };
    if image.is_none() && alpha != BrushAlpha::Round {
        return None;
    }
    let mut pixels = Vec::with_capacity(size * size);
    for y in 0..size {
        for x in 0..size {
            let u = (x as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let v = 1.0 - (y as f32 + 0.5) / size as f32 * 2.0;
            let value = match image {
                Some(a) => a.sample(u, v),
                None => falloff((u * u + v * v).sqrt(), 0.3),
            };
            pixels.push((value * 255.0).round() as u8);
        }
    }
    Some(pixels)
}

/// A `size`^2 grayscale picture of the stamp as the brush paints it (rotation, aspect, hardness
/// and alpha).
pub fn stamp_pixels(brush: &BrushParams, image: Option<&AlphaImage>, size: usize) -> Vec<u8> {
    let (sin, cos) = brush.angle_deg.to_radians().sin_cos();
    let mut pixels = Vec::with_capacity(size * size);
    for y in 0..size {
        for x in 0..size {
            let sx = (x as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let sy = 1.0 - (y as f32 + 0.5) / size as f32 * 2.0;
            // Screen point -> stamp coordinates (inverse rotation, then aspect).
            let u = sx * cos + sy * sin;
            let v = (-sx * sin + sy * cos) / brush.aspect.max(0.05);
            let f = falloff((u * u + v * v).sqrt(), brush.hardness);
            let a = image.map_or(1.0, |img| img.sample(u, v));
            pixels.push(((f * a) * 255.0).round() as u8);
        }
    }
    pixels
}

impl Session {
    /// Asks for an image and imports it as a brush alpha (embedded in the project), then uses
    /// it.
    pub fn import_alpha_dialog(&mut self) {
        if self.ws.is_none() {
            return;
        }
        let Some(path) = crate::dialog::FileDialog::new()
            .set_title("Import brush alpha")
            .add_filter("Images", &crate::session::IMAGE_EXTENSIONS)
            .pick_file()
        else {
            return;
        };
        let name = crate::pictures::stem(&path);
        let result = crate::files::ImageFile::read(&path)
            .and_then(|file| self.ws.as_mut().ok_or_else(String::new)?.import_alpha(file));
        match result {
            Ok(id) => {
                self.settings.paint.brush.alpha = BrushAlpha::Image(id);
                self.notify(
                    Level::Success,
                    format!("Imported brush alpha \u{201c}{name}\u{201d}"),
                );
            }
            Err(e) => self.notify(Level::Error, e),
        }
    }

    /// Removes an imported alpha from the project (undoable); a brush using it goes round.
    pub fn remove_alpha(&mut self, id: cadmium_painting::ResourceId) {
        let Some(ws) = &mut self.ws else { return };
        match ws.remove_alpha(id) {
            Ok(()) => {
                let brush = &mut self.settings.paint.brush;
                *brush = brush.without_alphas(|a| a == BrushAlpha::Image(id));
            }
            Err(e) => self.notify(Level::Error, e),
        }
    }

    /// Saves the current brush as the user's preset `name` (replacing one of the same name) in
    /// `group` (empty: the user's own), with the material it paints if `material`.
    pub fn save_brush_preset(&mut self, name: &str, group: &str, material: bool) {
        let name = name.trim();
        if name.is_empty() {
            return;
        }
        let paint = &self.settings.paint;
        let preset = BrushPreset {
            group: group.trim().to_owned(),
            material: material.then(|| MaterialValues::of(paint)),
            ..BrushPreset::capture(name, paint)
        };
        match self
            .settings
            .brush_presets
            .iter_mut()
            .find(|p| p.name == name)
        {
            Some(existing) => *existing = preset,
            None => self.settings.brush_presets.push(preset),
        }
        self.notify(
            Level::Success,
            format!("Saved the brush \u{201c}{name}\u{201d}"),
        );
    }

    /// Deletes the user's preset at `index`.
    pub fn delete_brush_preset(&mut self, index: usize) {
        if index < self.settings.brush_presets.len() {
            let removed = self.settings.brush_presets.remove(index);
            self.notify(
                Level::Info,
                format!("Deleted the brush \u{201c}{}\u{201d}", removed.name),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_save_replace_and_delete() {
        use crate::brush_library::{BrushRef, builtin_brush_presets, current};
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        assert_eq!(alpha_choices(&s).len(), 1 + BuiltinAlpha::ALL.len());
        let is = |s: &Session| current(&s.settings.paint, &s.settings.brush_presets);
        let first = &builtin_brush_presets()[0];
        first.apply(&mut s.settings.paint);
        assert_eq!(is(&s), Some(BrushRef::Builtin(0)));
        s.settings.paint.brush.hardness = 0.123;
        assert_eq!(is(&s), None);
        s.save_brush_preset("Mine", "", false);
        s.settings.paint.size = 0.2;
        s.save_brush_preset(" Mine ", "Set dressing", true);
        assert_eq!(s.settings.brush_presets.len(), 1);
        assert_eq!(s.settings.brush_presets[0].group, "Set dressing");
        assert!(s.settings.brush_presets[0].material.is_some());
        assert_eq!(is(&s), Some(BrushRef::Mine(0)));
        s.save_brush_preset("  ", "", false);
        assert_eq!(s.settings.brush_presets.len(), 1, "a brush needs a name");
        // A preset of the user's with a built-in one's name is another preset: a brush that
        // is the built-in one is not the user's (whose "Delete" it would offer).
        first.apply(&mut s.settings.paint);
        s.settings.paint.brush.hardness = 0.321;
        s.save_brush_preset(&first.name, "", false);
        assert_eq!(is(&s), Some(BrushRef::Mine(1)));
        first.apply(&mut s.settings.paint);
        assert_eq!(is(&s), Some(BrushRef::Builtin(0)));
        s.delete_brush_preset(1);
        s.delete_brush_preset(0);
        assert!(s.settings.brush_presets.is_empty());
        let round = alpha_pixels(&s, BrushAlpha::Round, 8).expect("round");
        assert!(round[3 * 8 + 3] > round[0]);
        let stamp = stamp_pixels(&s.settings.paint.brush, None, 8);
        assert_eq!(stamp.len(), 64);
    }
}
