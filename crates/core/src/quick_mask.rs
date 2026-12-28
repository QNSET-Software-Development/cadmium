//! The quick mask: a mask painted for the moment that limits the strokes painted after it.
//!
//! A Texture Set's quick mask is a *guide* layer at the top of its stack: a red fill whose mask
//! is the quick mask. It is painted like any mask (white lets strokes through), shown over the
//! model only while it is being painted, and left out of everything the Texture Set gives
//! (exports, what the eyedropper picks, what other layers read).
//!
//! While a Texture Set has a quick mask with paint on it, every stroke painted on its other
//! layers carries the mask as it was then (an image of it, kept in the project): strokes stay
//! as they were painted whatever becomes of the quick mask afterwards.

use crate::session::{Level, Session};
use crate::workspace::Workspace;
use cadmium_document::{
    Command, GuideKind, Layer, LayerContent, LayerId, Mask, MaskBase, MaskEffect, MaskEffectKind,
    Resource, ResourceKind,
};
use cadmium_material::Channel;
use cadmium_painting::{ChannelValues, ResourceId};

/// The name of a quick mask's layer.
pub const QUICK_MASK_NAME: &str = "Quick mask";

/// The name of the images strokes keep of the quick mask they were painted through.
pub const QUICK_MASK_IMAGE: &str = "Quick mask (as painted through)";

/// How strongly the quick mask shows over the model while it is painted.
const OVERLAY_OPACITY: f32 = 0.55;

impl Workspace {
    /// The quick mask of Texture Set slot `set`: its guide layer and the paint effect of its
    /// mask.
    pub fn quick_mask(&self, set: usize) -> Option<(LayerId, LayerId)> {
        let layers = &self.project.texture_sets.get(set)?.layers;
        let layer = layers.iter().rev().find(|l| is_quick_mask(l))?;
        let effect = layer
            .mask
            .as_ref()?
            .effects
            .iter()
            .find(|e| matches!(e.kind, MaskEffectKind::Paint { .. }))?;
        Some((layer.id, effect.id))
    }

    /// Whether the active Texture Set's quick mask is what the brush paints now.
    pub fn quick_mask_editing(&self) -> bool {
        self.quick_mask(self.active_set)
            .is_some_and(|(l, e)| self.active_layer == Some(l) && self.active_effect == Some(e))
    }

    /// Whether strokes on Texture Set slot `set` are limited by its quick mask: it has paint
    /// on it, or is inverted (an empty quick mask limits nothing).
    pub fn quick_mask_active(&self, set: usize) -> bool {
        self.quick_mask_strokes(set).is_some()
    }

    /// The strokes of the quick mask and whether it is inverted, while it limits strokes.
    fn quick_mask_strokes(
        &self,
        set: usize,
    ) -> Option<(LayerId, &[cadmium_painting::Stroke], bool)> {
        let (layer, effect) = self.quick_mask(set)?;
        let mask = self.project.texture_sets[set]
            .layer(layer)?
            .mask
            .as_ref()
            .filter(|m| m.enabled)?;
        let MaskEffectKind::Paint { strokes } = &mask.effect(effect)?.kind else {
            return None;
        };
        (!strokes.is_empty() || mask.invert).then_some((layer, strokes.as_slice(), mask.invert))
    }

    /// Makes the active Texture Set's quick mask what the brush paints, adding it (empty) when
    /// the set has none.
    pub fn begin_quick_mask(&mut self) -> Result<(), String> {
        self.end_stroke();
        let set = self.active_set;
        if self.quick_mask(set).is_none() {
            let mut values = ChannelValues::new();
            values.insert(Channel::BaseColor, [1.0, 0.05, 0.05, 1.0]);
            let mut layer =
                Layer::fill(LayerId(self.project.allocate_id()), QUICK_MASK_NAME, values);
            layer.guide = true;
            layer.props.opacity = OVERLAY_OPACITY;
            let mut mask = Mask::new(MaskBase::Black);
            mask.effects
                .push(MaskEffect::paint(LayerId(self.project.allocate_id())));
            layer.mask = Some(mask);
            let ts = &self.project.texture_sets[set];
            self.execute(
                "Quick mask",
                Command::InsertLayer {
                    set: ts.id,
                    parent: None,
                    index: ts.layers.len(),
                    layer,
                },
            )?;
        }
        let (layer, effect) = self
            .quick_mask(set)
            .ok_or("The quick mask could not be added.")?;
        self.active_layer = Some(layer);
        self.active_effect = Some(effect);
        Ok(())
    }

    /// Turns the active Texture Set's quick mask inside out (what was let through is kept
    /// out).
    pub fn invert_quick_mask(&mut self) -> Result<(), String> {
        self.end_stroke();
        let set = self.active_set;
        let (layer, _) = self.quick_mask(set).ok_or("No quick mask to invert.")?;
        let ts = &self.project.texture_sets[set];
        let mut mask = ts
            .layer(layer)
            .and_then(|l| l.mask.clone())
            .ok_or("The quick mask has no mask.")?;
        mask.invert = !mask.invert;
        self.execute(
            "Invert quick mask",
            Command::SetLayerMask {
                set: ts.id,
                layer,
                mask: Some(mask),
            },
        )
    }

    /// Removes the active Texture Set's quick mask: strokes are no longer limited.
    pub fn clear_quick_mask(&mut self) -> Result<(), String> {
        self.end_stroke();
        let set = self.active_set;
        let Some((layer, _)) = self.quick_mask(set) else {
            return Ok(());
        };
        let editing = self.quick_mask_editing();
        let id = self.project.texture_sets[set].id;
        self.execute("Clear quick mask", Command::RemoveLayer { set: id, layer })?;
        if editing || self.active_layer == Some(layer) {
            let layers = &self.project.texture_sets[set].layers;
            self.active_layer = layers.iter().rev().find(|l| !l.guide).map(|l| l.id);
            self.active_effect = None;
        }
        Ok(())
    }

    /// The image of Texture Set slot `set`'s quick mask for a stroke on `target` to carry:
    /// what the mask lets through, texel by texel, as it is now. `None` when no quick mask
    /// limits the stroke (there is none, it is empty, or it is what is being painted).
    pub(crate) fn quick_mask_image(&mut self, set: usize, target: LayerId) -> Option<ResourceId> {
        use std::hash::{Hash, Hasher};
        let (guide, strokes, invert) = self.quick_mask_strokes(set)?;
        if guide == target {
            return None;
        }
        // Made once for each state of the mask.
        let ev = &self.evaluators[set];
        let (w, h) = (ev.map().width(), ev.map().height());
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        serde_json::to_vec(strokes).ok()?.hash(&mut hasher);
        (invert, w, h, set).hash(&mut hasher);
        let key = hasher.finish();
        if let Some((k, id)) = self.quick_snapshot
            && k == key
            && self.project.resource(id).is_some()
        {
            return Some(id);
        }
        let coverage = ev.rasterize_coverage(&self.surface, &self.bvh, strokes);
        let pixels: Vec<u8> = coverage
            .iter()
            .map(|&c| {
                let v = if invert { 1.0 - c } else { c };
                (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
            })
            .collect();
        let bytes = cadmium_image_io::encode_png_raw(&cadmium_image_io::RawImage {
            width: w,
            height: h,
            components: 1,
            pixels: cadmium_image_io::RawPixels::U8(pixels),
        })
        .ok()?;
        let resource = Resource::new(QUICK_MASK_IMAGE, ResourceKind::Image, bytes);
        let id = resource.id;
        if self.project.resource(id).is_none() {
            // Not an undo step of its own: it is part of the stroke about to be painted.
            let (_, affected) = self.project.apply(Command::AddResource { resource }).ok()?;
            self.refresh(affected);
        }
        self.quick_snapshot = Some((key, id));
        Some(id)
    }
}

impl Session {
    /// The quick mask key: starts painting the active Texture Set's quick mask (adding one
    /// when there is none), or, while it is being painted, goes back to the layer that was
    /// painted before, with the mask left on.
    pub fn toggle_quick_mask(&mut self) {
        let Some(ws) = &mut self.ws else { return };
        if ws.quick_mask_editing() {
            ws.end_stroke();
            let set = &ws.project.texture_sets[ws.active_set];
            let back = self
                .quick_mask_return
                .take()
                .filter(|(layer, _)| layer.is_some_and(|l| set.layer(l).is_some_and(|l| !l.guide)));
            let (layer, effect) = back.unwrap_or_else(|| {
                (
                    set.layers.iter().rev().find(|l| !l.guide).map(|l| l.id),
                    None,
                )
            });
            ws.active_layer = layer;
            ws.active_effect = effect;
            let on = ws.quick_mask_active(ws.active_set);
            self.notify(
                Level::Info,
                if on {
                    "Quick mask on: strokes stay inside it."
                } else {
                    "The quick mask is empty: strokes paint everywhere."
                },
            );
            return;
        }
        let before = (ws.active_layer, ws.active_effect);
        match ws.begin_quick_mask() {
            Ok(()) => {
                self.quick_mask_return = Some(before);
                // White lets strokes through.
                self.settings.paint.mask_value = 1.0;
            }
            Err(e) => self.notify(Level::Warn, e),
        }
    }

    pub fn invert_quick_mask(&mut self) {
        if let Some(Err(e)) = self.ws.as_mut().map(|ws| ws.invert_quick_mask()) {
            self.notify(Level::Warn, e);
        }
    }

    pub fn clear_quick_mask(&mut self) {
        self.quick_mask_return = None;
        if let Some(Err(e)) = self.ws.as_mut().map(|ws| ws.clear_quick_mask()) {
            self.notify(Level::Warn, e);
        }
    }
}

/// Whether `layer` shows in a layer list as the quick mask.
pub fn is_quick_mask(layer: &Layer) -> bool {
    layer.guide
        && layer.guide_kind == GuideKind::QuickMask
        && matches!(layer.content, LayerContent::Fill { .. })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::Hit;
    use cadmium_painting::{BrushParams, Tool};
    use glam::Vec3;
    use std::sync::Arc;

    /// The split-seam plane (z = 0, x from -1 to 1, y from 0 to 1).
    fn session() -> Session {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        s.ws = Some(Workspace::new_project("fixture:split_seam_plane", 128).expect("workspace"));
        s
    }

    fn hit(ws: &Workspace, x: f32, y: f32) -> Hit {
        ws.pick(Vec3::new(x, y, 5.0), -Vec3::Z)
            .expect("on the plane")
    }

    /// A hard stroke of `radius` along y = 1/2 from `x0` to `x1`, of `colour` (on a mask: white).
    fn stroke(ws: &mut Workspace, x0: f32, x1: f32, radius: f32, colour: [f32; 3]) {
        let mut values = ChannelValues::new();
        values.insert(Channel::BaseColor, [colour[0], colour[1], colour[2], 1.0]);
        let brush = BrushParams {
            radius,
            hardness: 1.0,
            ..Default::default()
        };
        let start = hit(ws, x0, 0.5);
        ws.begin_stroke(&start, Tool::Paint, brush, values, 1.0)
            .expect("a stroke");
        for k in 1..=16 {
            let at = hit(ws, x0 + (x1 - x0) * k as f32 / 16.0, 0.5);
            ws.continue_stroke(Some(&at));
        }
        ws.end_stroke();
    }

    /// Base colour where the plane is at (x, y), as exported.
    fn colour(ws: &Workspace, x: f32, y: f32) -> [f32; 3] {
        let (set, tx, ty) = ws.hit_texel(&hit(ws, x, y)).expect("a texel");
        let out = ws.evaluators[set].composite(&ws.project.texture_sets[set], Channel::BaseColor);
        let v = out[(ty * 128 + tx) as usize];
        [v.x, v.y, v.z]
    }

    fn images(ws: &Workspace) -> usize {
        ws.project
            .resources
            .iter()
            .filter(|r| r.name == QUICK_MASK_IMAGE)
            .count()
    }

    #[test]
    fn a_quick_mask_limits_the_strokes_painted_after_it() {
        let mut s = session();
        let plain = colour(s.ws.as_ref().expect("ws"), -0.5, 0.5);
        let layer = s.ws.as_ref().expect("ws").active_layer;
        // The key: a quick mask is added and is what the brush paints.
        s.toggle_quick_mask();
        let ws = s.ws.as_mut().expect("ws");
        assert!(ws.quick_mask_editing() && !ws.quick_mask_active(0));
        let (guide, effect) = ws.quick_mask(0).expect("a quick mask");
        assert_eq!(
            (ws.active_layer, ws.active_effect),
            (Some(guide), Some(effect))
        );
        let top = ws.project.texture_sets[0].layers.last().expect("layers");
        assert!(top.id == guide && top.guide && top.props.name == QUICK_MASK_NAME);
        // Painted over the left half (x < 0)...
        stroke(ws, -0.9, -0.3, 0.45, [1.0; 3]);
        assert!(ws.quick_mask_active(0));
        // ...and it is never part of what the Texture Set gives: no red tint anywhere.
        assert_eq!(colour(ws, -0.5, 0.5), plain);
        assert_eq!(images(ws), 0);
        // The key again: back on the layer, with the mask on.
        s.toggle_quick_mask();
        let ws = s.ws.as_mut().expect("ws");
        assert_eq!((ws.active_layer, ws.active_effect), (layer, None));
        assert!(!ws.quick_mask_editing() && ws.quick_mask_active(0));
        assert!(s.log.iter().any(|e| e.text.contains("Quick mask on")));

        // A stroke across the whole plane paints only where the mask lets it.
        let ws = s.ws.as_mut().expect("ws");
        stroke(ws, -0.9, 0.9, 0.2, [0.0, 1.0, 0.0]);
        assert_eq!(colour(ws, -0.5, 0.5), [0.0, 1.0, 0.0]);
        assert_eq!(colour(ws, 0.5, 0.5), plain);
        // It carries the mask as an image of the project; a second stroke shares it.
        assert_eq!(images(ws), 1);
        stroke(ws, -0.9, 0.9, 0.1, [0.0, 0.0, 1.0]);
        assert_eq!(images(ws), 1);
        assert_eq!(colour(ws, -0.5, 0.5), [0.0, 0.0, 1.0]);
        assert_eq!(colour(ws, 0.5, 0.5), plain);
        ws.project.validate().expect("valid");

        // Inverted: the next stroke paints the other side; the earlier ones stay.
        s.invert_quick_mask();
        let ws = s.ws.as_mut().expect("ws");
        stroke(ws, -0.9, 0.9, 0.05, [1.0, 1.0, 0.0]);
        assert_eq!(colour(ws, 0.5, 0.5), [1.0, 1.0, 0.0]);
        assert_eq!(colour(ws, -0.5, 0.5), [0.0, 0.0, 1.0]);
        assert_eq!(images(ws), 2);

        // Cleared: strokes are free again, and the masked ones keep their masks.
        s.clear_quick_mask();
        let ws = s.ws.as_mut().expect("ws");
        assert!(ws.quick_mask(0).is_none() && !ws.quick_mask_active(0));
        assert_eq!(ws.active_layer, layer);
        assert_eq!(colour(ws, 0.5, 0.5), [1.0, 1.0, 0.0]);
        assert_eq!(colour(ws, -0.5, 0.5), [0.0, 0.0, 1.0]);
        stroke(ws, -0.9, 0.9, 0.02, [1.0, 0.0, 1.0]);
        assert_eq!(colour(ws, 0.5, 0.5), [1.0, 0.0, 1.0]);
        assert_eq!(colour(ws, -0.5, 0.5), [1.0, 0.0, 1.0]);

        // Saved and opened again, everything is as it was painted.
        let dir = tempfile::tempdir().expect("dir");
        let file = dir.path().join("masked.cdproj");
        ws.save(Some(&file)).expect("save");
        let (reopened, _) = Workspace::open_project(&file).expect("open");
        for (x, y) in [
            (-0.5, 0.5),
            (0.5, 0.5),
            (-0.5, 0.66),
            (0.5, 0.46),
            (-0.5, 0.9),
        ] {
            assert_eq!(colour(&reopened, x, y), colour(ws, x, y), "at ({x}, {y})");
        }
        assert_eq!(images(&reopened), 2);

        // Undone to before the masked strokes, saved and opened: their images are gone.
        while ws.history.undo_label().is_some() {
            ws.undo();
        }
        assert_eq!(colour(ws, -0.5, 0.5), plain);
        assert!(ws.quick_mask(0).is_none());
        ws.save(Some(&file)).expect("save");
        let (reopened, _) = Workspace::open_project(&file).expect("open");
        assert_eq!(images(&reopened), 0);
        // And redone, the strokes are masked as they were.
        while ws.history.redo_label().is_some() {
            ws.redo();
        }
        assert_eq!(colour(ws, 0.5, 0.5), [1.0, 0.0, 1.0]);
        assert_eq!(colour(ws, -0.5, 0.66), [0.0, 1.0, 0.0]);
    }

    #[test]
    fn an_empty_quick_mask_limits_nothing_and_goes_away_cleanly() {
        let mut s = session();
        // Nothing to invert or clear yet.
        s.invert_quick_mask();
        assert!(s.log.iter().any(|e| e.text.contains("No quick mask")));
        s.clear_quick_mask();
        // Added and left empty: strokes paint everywhere, with no image made.
        s.toggle_quick_mask();
        s.toggle_quick_mask();
        assert!(s.log.iter().any(|e| e.text.contains("empty")));
        let ws = s.ws.as_mut().expect("ws");
        assert!(ws.quick_mask(0).is_some() && !ws.quick_mask_active(0));
        stroke(ws, -0.9, 0.9, 0.2, [0.0, 1.0, 0.0]);
        assert_eq!(colour(ws, 0.5, 0.5), [0.0, 1.0, 0.0]);
        assert_eq!(images(ws), 0);
        // Inverted while empty, it lets everything through.
        s.invert_quick_mask();
        let ws = s.ws.as_mut().expect("ws");
        assert!(ws.quick_mask_active(0));
        stroke(ws, -0.9, 0.9, 0.1, [0.0, 0.0, 1.0]);
        assert_eq!(colour(ws, 0.5, 0.5), [0.0, 0.0, 1.0]);
        // Selecting another layer while painting the mask simply ends that.
        s.toggle_quick_mask();
        let ws = s.ws.as_mut().expect("ws");
        assert!(ws.quick_mask_editing());
        ws.active_layer = ws.project.texture_sets[0].layers.first().map(|l| l.id);
        ws.active_effect = None;
        assert!(!ws.quick_mask_editing());
        // The key then starts painting it again, and clearing it puts a layer back.
        s.toggle_quick_mask();
        assert!(s.ws.as_ref().expect("ws").quick_mask_editing());
        s.clear_quick_mask();
        let ws = s.ws.as_ref().expect("ws");
        assert!(ws.quick_mask(0).is_none() && ws.active_layer.is_some());
        assert_eq!(ws.history.undo_label(), Some("Clear quick mask"));
    }
}
