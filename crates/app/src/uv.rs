//! The 2D UV view: picks the texture to show (material maps and GPU previews as wgpu
//! textures, colour mesh maps as CPU images), forwards input to `cadmium_core::uv_view`, and
//! draws the UDIM tile cells, the UV wireframe and fill outline (rasterized at screen pixels),
//! the projection and stencil images, the brush cursor, the clone source and the fill
//! rectangle over it.

use crate::app::Shell;
use crate::input::PointerInput;
use crate::theme;
use cadmium_core::geometry::Rect as FfRect;
use cadmium_core::settings::ToolKind;
use cadmium_core::uv_layout::LayoutKey;
use cadmium_core::uv_view::{PreviewKey, UvSource, gpu_preview, mesh_map_pixels};
use cadmium_painting::ViewSpace;
use glam::Vec2;

/// What the shown texture was made from.
#[derive(Debug, Clone, PartialEq)]
enum Shown {
    Preview(PreviewKey, u64),
    MeshMap(usize, cadmium_document::MeshMapKind, u64),
    Layout(usize, LayoutKey),
}

/// The texture the view shows.
#[derive(Clone)]
enum Texture {
    Gpu(wgpu::Texture),
    Cpu(egui::TextureHandle),
}

/// State of the 2D view between frames.
#[derive(Default)]
pub struct UvView {
    pub pointer: PointerInput,
    /// What lies on the canvas (the tool buttons, when the 2D view is shown alone): the
    /// pointer over it does not reach the canvas.
    pub covered: Vec<egui::Rect>,
    shown: Option<(Shown, (u32, u32), Texture)>,
    /// The channel to draw this frame, once the strokes of the frame are in the maps.
    flat: Option<Flat>,
    overlay_key: String,
    overlay: Option<egui::TextureHandle>,
}

/// What is to be drawn of a Texture Set's maps, and where the whole texture is in the picture.
#[derive(Debug, Clone, Copy)]
struct Flat {
    set: usize,
    what: cadmium_renderer::FlatMap,
    shown: [f32; 4],
}

impl std::fmt::Debug for UvView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UvView")
            .field("shown", &self.shown.as_ref().map(|(k, size, _)| (k, size)))
            .finish_non_exhaustive()
    }
}

impl Shell {
    /// The tool buttons on the 2D view in `rect`, for when it is shown without the 3D view
    /// (whose buttons they are otherwise): there the tools could only be chosen by their
    /// keys.
    pub fn uv_tool_shelf(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        self.uv.covered.clear();
        if self.session.ws.is_none() {
            return;
        }
        let canvas = egui::Rect::from_min_max(egui::pos2(rect.min.x, rect.min.y + 32.0), rect.max);
        let shelf = self.tool_shelf(ui, canvas);
        self.uv.covered.push(shelf);
    }

    /// The 2D view in `rect`: its toolbar along the top and the canvas below.
    pub fn view_uv(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let ctx = ui.ctx().clone();
        let bar = egui::Rect::from_min_size(rect.min, egui::vec2(rect.width(), 32.0));
        let canvas = egui::Rect::from_min_max(egui::pos2(rect.min.x, bar.max.y), rect.max);
        ui.painter().rect_filled(rect, 0.0, theme::BG_DEEP);
        self.uv_toolbar(ui, bar);

        let Some(ws) = &self.session.ws else {
            self.uv.pointer.take_frame();
            return;
        };
        let set = ws.active_set;
        let response = ui.interact(
            canvas,
            ui.id().with("view-uv"),
            egui::Sense::click_and_drag(),
        );
        if response.is_pointer_button_down_on() {
            crate::viewport::release_keyboard(&ctx);
        }
        let over =
            response.hovered() && crate::viewport::pointer_reaches_view(&ctx, &self.uv.covered);
        self.uv.pointer.feed(&ctx, canvas, over);
        let painter = ui.painter_at(canvas);

        let Some(size) = self.uv_texture(&ctx, set) else {
            painter.text(
                canvas.center(),
                egui::Align2::CENTER_CENTER,
                self.session.uv.source.missing_hint(),
                egui::FontId::proportional(theme::FONT_SIZE),
                theme::TEXT_WEAK,
            );
            self.uv.pointer.take_frame();
            return;
        };
        let s = &mut self.session;
        let local = FfRect::from_min_size(Vec2::ZERO, Vec2::new(canvas.width(), canvas.height()));
        let mut frame = self.uv.pointer.take_frame();
        frame.transform_key = s.settings.keymap.held(
            cadmium_core::keymap::Action::TransformImage,
            |k| self.held.contains(&k),
            frame.modifiers,
        );
        cadmium_core::uv_view::handle(s, &frame, local, size, set);

        let at = |p: Vec2| canvas.min + egui::vec2(p.x, p.y);
        let image = s.uv.image;
        let image_rect = egui::Rect::from_min_max(at(image.min), at(image.max));
        // Checkerboard-free dark backing so transparent texels read as "nothing".
        painter.rect_filled(image_rect, 0.0, egui::Color32::from_gray(8));
        if let Some(what) = s.uv.source.flat()
            && let Some(renderer) = &mut s.renderer
        {
            // The piece of it that is seen, at the screen's resolution. (Shown now and drawn when
            // the frame's strokes are in the maps, see `draw_flat`.)
            let scale = ctx.pixels_per_point();
            let px = |v: f32| (v * scale).round().max(1.0) as u32;
            let texture = renderer.flat_target((px(canvas.width()), px(canvas.height())));
            painter.image(
                self.textures.id(texture),
                canvas,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
            let (at, size) = (image.min / local.size(), image.size() / local.size());
            self.uv.flat = Some(Flat {
                set,
                what,
                shown: [at.x, at.y, size.x, size.y],
            });
        } else if let Some((_, _, texture)) = &self.uv.shown {
            let id = match texture {
                Texture::Gpu(t) => self.textures.id(t),
                Texture::Cpu(h) => h.id(),
            };
            painter.image(
                id,
                image_rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        }

        // UDIM tile cells.
        let s = &self.session;
        let layout = s.ws.as_ref().and_then(|ws| ws.udim_layout(set)).cloned();
        if let Some(l) = &layout {
            let full =
                s.ws.as_ref()
                    .map_or([0; 2], |ws| ws.project.texture_sets[set].resolution);
            for (k, t) in l.tiles.iter().enumerate() {
                let [x, y, w, h] = l.tile_fraction(k);
                let min = image.min + Vec2::new(x, y) * image.size();
                let cell = egui::Rect::from_min_size(
                    at(min),
                    egui::vec2(w * image.width(), h * image.height()),
                );
                painter.rect_stroke(
                    cell,
                    0.0,
                    egui::Stroke::new(1.0, egui::Color32::from_white_alpha(70)),
                    egui::StrokeKind::Inside,
                );
                let size = cadmium_core::workspace::size_text(l.tile_size(k, full));
                painter.text(
                    cell.min + egui::vec2(6.0, 4.0),
                    egui::Align2::LEFT_TOP,
                    format!("{t} \u{b7} {size}"),
                    egui::FontId::proportional(theme::SMALL_FONT_SIZE),
                    egui::Color32::from_white_alpha(170),
                );
            }
        }

        // UV edges and the fill outline.
        self.uv_overlay(&ctx, set, canvas);
        if let Some(h) = &self.uv.overlay {
            painter.image(
                h.id(),
                canvas,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        }

        // The box round the islands that are moved, with its grips.
        if let Some([lo, hi]) = self.session.arranging().and_then(|a| a.drawn().bounds) {
            let (lo, hi) = (image.min + lo * image.size(), image.min + hi * image.size());
            let stroke = egui::Stroke::new(1.0, egui::Color32::from_white_alpha(200));
            let frame = egui::Rect::from_min_max(at(lo), at(hi));
            painter.rect_stroke(frame, 0.0, stroke, egui::StrokeKind::Middle);
            for corner in [
                frame.left_top(),
                frame.right_top(),
                frame.right_bottom(),
                frame.left_bottom(),
            ] {
                let grip = egui::Rect::from_center_size(corner, egui::Vec2::splat(8.0));
                painter.rect_filled(grip, 1.0, egui::Color32::WHITE);
            }
            let turn = frame.center_top() - egui::vec2(0.0, cadmium_core::by_hand::TURN_HANDLE);
            painter.line_segment([frame.center_top(), turn], stroke);
            painter.circle_filled(turn, 5.0, egui::Color32::WHITE);
        }

        // Projection and stencil images.
        let uv_state = self.session.uv.clone();
        let overlays = self
            .panels
            .overlays(&self.session, &|v| uv_state.view_to_screen(v));
        for o in &overlays {
            if let Some(t) = self.forms.texture(&ctx, &o.image) {
                crate::viewport::paint_overlay(&painter, t, canvas.min, o);
            }
        }

        let s = &mut self.session;
        let tool = s.settings.paint.tool;
        let accent = egui::Stroke::new(1.5, theme::ACCENT);
        if let Some((centre, r)) = cadmium_core::uv_view::brush_cursor(s, set) {
            // (Fainter where it only shows what is under the pointer in the 3D view.)
            let here = s.uv.hover_uv.and(frame.hover);
            let alpha = if here.is_some() { 220 } else { 120 };
            painter.circle_stroke(
                at(here.unwrap_or(centre)),
                r,
                egui::Stroke::new(1.0, egui::Color32::from_white_alpha(alpha)),
            );
        }
        if let Some(src) = s
            .clone_source
            .filter(|_| tool == ToolKind::Clone && s.clone_space == ViewSpace::Uv)
        {
            let c = at(s.uv.view_to_screen(src));
            painter.circle_stroke(c, 9.0, accent);
            painter.line_segment(
                [c - egui::vec2(14.0, 0.0), c + egui::vec2(14.0, 0.0)],
                accent,
            );
            painter.line_segment(
                [c - egui::vec2(0.0, 14.0), c + egui::vec2(0.0, 14.0)],
                accent,
            );
        }
        if let Some((a, b)) = s.uv.fill_drag.zip(frame.hover)
            && tool == ToolKind::PolygonFill
            && (b - a).length() >= 5.0
        {
            let r = egui::Rect::from_two_pos(at(a), at(b));
            painter.rect(
                r,
                0.0,
                egui::Color32::from_rgba_unmultiplied(232, 232, 232, 30),
                egui::Stroke::new(1.0, theme::ACCENT),
                egui::StrokeKind::Inside,
            );
        }

        // Where the pointer is in UV space.
        let readout = match (s.uv.hover_uv, &layout) {
            (Some(uv), Some(l)) => l
                .from_atlas(uv)
                .map(|(tile, uv)| format!("{tile} \u{b7} UV {:.4}, {:.4}", uv.x, uv.y)),
            (Some(uv), None) => Some(format!("UV {:.4}, {:.4}", uv.x, uv.y)),
            _ => None,
        };
        if let Some(text) = readout {
            // On a plate: the texture under it may be any colour.
            let galley = painter.layout_no_wrap(
                text,
                egui::FontId::monospace(theme::SMALL_FONT_SIZE),
                theme::TEXT,
            );
            let at = canvas.left_bottom() + egui::vec2(12.0, -12.0 - galley.size().y);
            painter.rect_filled(
                egui::Rect::from_min_size(at, galley.size()).expand2(egui::vec2(6.0, 3.0)),
                4.0,
                theme::OVERLAY,
            );
            painter.galley(at, galley, theme::TEXT);
        }
    }

    /// Draws the channel the 2D view shows. To be called once a frame, after `Session::sync_gpu`: what
    /// was painted in this frame is seen in it.
    pub fn draw_flat(&mut self) {
        let Some(flat) = self.uv.flat.take() else {
            return;
        };
        let s = &mut self.session;
        let params = s.frame();
        let heights = s.gpu.as_ref().and_then(|g| g.heights(flat.set));
        if let Some(renderer) = &mut s.renderer {
            renderer.draw_flat(flat.set, flat.what, flat.shown, &params, heights);
        }
    }

    /// The Texture Set name, the source picker, the wireframe toggle and Fit.
    fn uv_toolbar(&mut self, ui: &mut egui::Ui, bar: egui::Rect) {
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(bar.shrink2(egui::vec2(8.0, 4.0)))
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        let ui = &mut child;
        let s = &mut self.session;
        if let Some(ws) = &s.ws {
            ui.label(
                egui::RichText::new(&ws.project.texture_sets[ws.active_set].material).strong(),
            );
        }
        egui::ComboBox::from_id_salt("uv-source")
            .selected_text(s.uv.source.label(s))
            .width(170.0)
            .height(560.0)
            .show_ui(ui, |ui| {
                for (title, sources) in UvSource::groups(s) {
                    ui.label(
                        egui::RichText::new(title.to_uppercase())
                            .size(theme::SMALL_FONT_SIZE)
                            .color(theme::TEXT_FAINT),
                    );
                    for src in sources {
                        let text = src.label(s);
                        if ui.selectable_label(src == s.uv.source, text).clicked() {
                            s.uv.source = src;
                        }
                    }
                    ui.add_space(4.0);
                }
            });
        if ui
            .add(egui::Button::selectable(s.uv.wireframe, "UV edges"))
            .clicked()
        {
            s.uv.wireframe = !s.uv.wireframe;
        }
        if ui.button("Fit").clicked() {
            s.uv.fit();
        }
        if s.arranging().is_some() {
            ui.separator();
            if ui.button("Rotate").on_hover_text("90\u{b0} left").clicked() {
                s.turn_islands(1);
            }
            let apply = egui::Button::new("Apply").selected(true);
            if ui.add_enabled(!s.busy(), apply).clicked() {
                s.apply_islands();
            }
            if ui.button("Cancel").clicked() {
                s.arrange_islands(false);
            }
        }
    }

    /// Selects the texture for the current source; returns its size.
    fn uv_texture(&mut self, ctx: &egui::Context, set: usize) -> Option<(u32, u32)> {
        let s = &mut self.session;
        let source = s.uv.source;
        if source == UvSource::Layout {
            let key = Shown::Layout(set, s.layout_key()?);
            if let Some((k, size, _)) = &self.uv.shown
                && *k == key
            {
                return Some(*size);
            }
            let colors = s.layout_colors()?;
            let (w, h, rgba) = s.ws.as_ref()?.layout_pixels(set, &colors);
            let image = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
            let handle = ctx.load_texture("uv-layout", image, Default::default());
            self.uv.shown = Some((key, (w, h), Texture::Cpu(handle)));
            return Some((w, h));
        }
        if let Some(what) = source.flat() {
            use cadmium_material::Channel;
            use cadmium_renderer::{FlatMap, MapKind};
            let ts = &s.ws.as_ref()?.project.texture_sets[set];
            let there = match what {
                FlatMap::Channel(Channel::Height) => s.gpu.as_ref()?.heights(set).is_some(),
                FlatMap::Channel(c) => c.is_standard() || ts.channels.contains(&c),
                FlatMap::Packed => true,
            };
            let maps = s.renderer.as_ref()?.map_texture(set, MapKind::BaseColor)?;
            return there.then(|| (maps.width(), maps.height()));
        }
        let preview = gpu_preview(s, source);
        let behind = s.catching_up();
        let ws = s.ws.as_mut()?;
        let painting = ws.is_painting();
        let shown = match source {
            UvSource::MeshMap(kind) if preview.is_none() => {
                let generation = ws.evaluators[set].bake_generation();
                ws.bake_state(set)?;
                let key = Shown::MeshMap(set, kind, generation);
                match &self.uv.shown {
                    Some((k, size, t)) if *k == key => (key, *size, t.clone()),
                    _ => {
                        let (w, h, rgba) = mesh_map_pixels(s, set, kind)?;
                        let image = egui::ColorImage::from_rgba_unmultiplied(
                            [w as usize, h as usize],
                            &rgba,
                        );
                        let handle = ctx.load_texture("uv-mesh-map", image, Default::default());
                        (key, (w, h), Texture::Cpu(handle))
                    }
                }
            }
            _ => {
                let preview = preview?;
                if matches!(preview, cadmium_gpu_compositor::Preview::MeshMap(_))
                    && ws.bake_state(set).is_none()
                {
                    return None;
                }
                let key = PreviewKey {
                    set,
                    preview,
                    revision: ws.revision,
                    bake: ws.evaluators[set].bake_generation(),
                };
                let fresh = matches!(&self.uv.shown, Some((Shown::Preview(k, _), _, _)) if *k == key)
                    && !painting;
                if fresh || (behind && self.uv.shown.is_some()) {
                    return self.uv.shown.as_ref().map(|(_, size, _)| *size);
                }
                let gpu = s.gpu.as_mut()?;
                ws.sync_to(gpu, set).ok()?;
                let (texture, generation) = gpu.preview(set, ws.stack(set), preview)?;
                let size = (texture.width(), texture.height());
                (
                    Shown::Preview(key, generation),
                    size,
                    Texture::Gpu(texture.clone()),
                )
            }
        };
        let size = shown.1;
        self.uv.shown = Some(shown);
        Some(size)
    }

    /// Rasterizes the UV edges and the polygon-fill outline over the canvas at screen pixels,
    /// when the view, the layout or the outline changed.
    fn uv_overlay(&mut self, ctx: &egui::Context, set: usize, canvas: egui::Rect) {
        let s = &mut self.session;
        let scale = ctx.pixels_per_point();
        let (w, h) = (
            (canvas.width() * scale).round().max(1.0) as u32,
            (canvas.height() * scale).round().max(1.0) as u32,
        );
        let fill =
            s.uv.fill_hover
                .as_ref()
                .filter(|_| s.settings.paint.tool == ToolKind::PolygonFill)
                .map(|(t, m, _)| (*t, *m));
        let key = format!(
            "{:?}{w}x{h}{}{set}{}{fill:?}{:?}{}",
            s.uv.image,
            s.mesh_generation,
            s.uv.wireframe,
            s.arranging().map(|a| a.state()),
            s.seams_state()
        );
        if key == self.uv.overlay_key {
            return;
        }
        self.uv.overlay_key = key;
        if !s.uv.wireframe && fill.is_none() && s.by_hand.is_none() {
            self.uv.overlay = None;
            return;
        }
        let mut buffer = vec![0u8; (w * h * 4) as usize];
        let image = s.uv.image;
        let to_px = |uv: Vec2| (image.min + uv * image.size()) * scale;
        let seams = s.seam_lines(set);
        let arranged = s.arranging().map(|a| a.drawn());
        let mut uv = std::mem::take(&mut s.uv);
        if uv.wireframe {
            // (Where the islands were stays to be seen, faintly.)
            let alpha = if arranged.is_some() { 45 } else { 110 };
            let color = [56, 189, 168, alpha];
            for [a, b] in uv.edges(s, set) {
                line(&mut buffer, w, h, to_px(*a), to_px(*b), color);
            }
        }
        if let Some((_, _, edges)) = uv.fill_hover.as_ref().filter(|_| fill.is_some()) {
            let color = [56, 189, 168, 255];
            for [a, b] in edges {
                line(&mut buffer, w, h, to_px(*a), to_px(*b), color);
            }
        }
        s.uv = uv;
        // (Two pixels wide.)
        let mut thick = |[a, b]: &[Vec2; 2], color: [u8; 4]| {
            for off in [Vec2::ZERO, Vec2::X, Vec2::Y] {
                line(&mut buffer, w, h, to_px(*a) + off, to_px(*b) + off, color);
            }
        };
        seams.iter().for_each(|e| thick(e, [255, 70, 40, 255]));
        if let Some(a) = &arranged {
            a.others.iter().for_each(|e| thick(e, [150, 210, 200, 220]));
            a.selected
                .iter()
                .for_each(|e| thick(e, [255, 217, 77, 255]));
        }
        let image = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &buffer);
        match &mut self.uv.overlay {
            Some(handle) => handle.set(image, egui::TextureOptions::NEAREST),
            None => {
                self.uv.overlay =
                    Some(ctx.load_texture("uv-overlay", image, egui::TextureOptions::NEAREST))
            }
        }
    }
}

/// Draws a one-pixel line (DDA) into an RGBA8 buffer of `w` * `h`, clipped to it.
fn line(buffer: &mut [u8], w: u32, h: u32, a: Vec2, b: Vec2, color: [u8; 4]) {
    let (w, h) = (w as i64, h as i64);
    let bounds = (Vec2::splat(-1.0), Vec2::new(w as f32, h as f32));
    // Skip segments entirely outside.
    if (a.x < bounds.0.x && b.x < bounds.0.x)
        || (a.y < bounds.0.y && b.y < bounds.0.y)
        || (a.x > bounds.1.x && b.x > bounds.1.x)
        || (a.y > bounds.1.y && b.y > bounds.1.y)
    {
        return;
    }
    let steps = (b - a).abs().max_element().ceil().clamp(1.0, 20_000.0) as usize;
    for k in 0..=steps {
        let p = a + (b - a) * (k as f32 / steps as f32);
        let (x, y) = (p.x.round() as i64, p.y.round() as i64);
        if x >= 0 && y >= 0 && x < w && y < h {
            let i = ((y * w + x) * 4) as usize;
            buffer[i..i + 4].copy_from_slice(&color);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_clipped_and_drawn() {
        let mut b = vec![0u8; 8 * 8 * 4];
        let c = [1, 2, 3, 255];
        line(&mut b, 8, 8, Vec2::new(-4.0, 2.0), Vec2::new(20.0, 2.0), c);
        let row: Vec<u8> = (0..8).map(|x| b[(2 * 8 + x) * 4 + 3]).collect();
        assert_eq!(row, [255; 8]);
        line(
            &mut b,
            8,
            8,
            Vec2::new(-5.0, -5.0),
            Vec2::new(-1.5, -9.0),
            c,
        );
        assert_eq!(b.chunks(4).filter(|p| p[3] > 0).count(), 8);
    }
}
