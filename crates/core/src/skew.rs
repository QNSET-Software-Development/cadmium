//! Painting the bake's skew map.
//!
//! Bake rays leave the paint mesh along its smoothed normals, which lean near its edges and
//! make the detail projected there lean too. Where the skew map is painted, rays leave
//! straight instead (see `cadmium_baking`'s `skew` module).
//!
//! A Texture Set's skew map is a *guide* layer, like the quick mask: a blue fill at the top of
//! the stack whose mask is the map. It is painted like any mask (white straightens the rays),
//! shown over the model only while it is being painted, and left out of everything the Texture
//! Set gives. Its strokes are saved with the project, and a bake remembers which map it was
//! made with, so the Baking panel can tell when the map has been painted since.

use crate::session::{Level, Session};
use crate::workspace::Workspace;
use cadmium_document::{
    Command, GuideKind, Layer, LayerId, Mask, MaskBase, MaskEffect, MaskEffectKind,
};
use cadmium_material::Channel;
use cadmium_painting::{ChannelValues, ResourceId, Stroke};

/// The name of a skew map's layer.
pub const SKEW_NAME: &str = "Bake skew";

/// How strongly the skew map shows over the model while it is painted.
const OVERLAY_OPACITY: f32 = 0.6;

/// Whether `layer` is a Texture Set's skew map.
pub fn is_skew_map(layer: &Layer) -> bool {
    layer.guide && layer.guide_kind == GuideKind::BakeSkew
}

impl Workspace {
    /// The skew map of Texture Set slot `set`: its guide layer and the paint effect of its
    /// mask.
    pub fn skew_map(&self, set: usize) -> Option<(LayerId, LayerId)> {
        let layers = &self.project.texture_sets.get(set)?.layers;
        let layer = layers.iter().rev().find(|l| is_skew_map(l))?;
        let effect = layer
            .mask
            .as_ref()?
            .effects
            .iter()
            .find(|e| matches!(e.kind, MaskEffectKind::Paint { .. }))?;
        Some((layer.id, effect.id))
    }

    /// Whether the active Texture Set's skew map is what the brush paints now.
    pub fn skew_editing(&self) -> bool {
        self.skew_map(self.active_set)
            .is_some_and(|(l, e)| self.active_layer == Some(l) && self.active_effect == Some(e))
    }

    /// The strokes painted on Texture Set slot `set`'s skew map; `None` without any.
    pub fn skew_strokes(&self, set: usize) -> Option<&[Stroke]> {
        let (layer, effect) = self.skew_map(set)?;
        let mask = self.project.texture_sets[set].layer(layer)?.mask.as_ref()?;
        let MaskEffectKind::Paint { strokes } = &mask.effect(effect)?.kind else {
            return None;
        };
        (!strokes.is_empty()).then_some(strokes.as_slice())
    }

    /// Whether Texture Set slot `set`'s bakes use its skew map: there is one with paint on it,
    /// and a high poly whose projection it turns.
    fn skew_used(&self, set: usize) -> bool {
        self.project
            .texture_sets
            .get(set)
            .is_some_and(|s| !s.bake.high_poly.is_empty())
            && self.skew_strokes(set).is_some()
    }

    /// What identifies the skew map a bake of Texture Set slot `set` would be made with now
    /// (0: none).
    pub fn skew_fingerprint(&self, set: usize) -> u64 {
        if !self.skew_used(set) {
            return 0;
        }
        let bytes = self
            .skew_strokes(set)
            .and_then(|strokes| serde_json::to_vec(strokes).ok())
            .unwrap_or_default();
        // (Never 0, which says "none".)
        ResourceId::of(&bytes).0.max(1)
    }

    /// The skew map as painted, for a bake of Texture Set slot `set`: for every texel how
    /// much of it is painted (0 to 1), and what identifies the map.
    pub(crate) fn skew_painted(&self, set: usize) -> Option<(Vec<f32>, u64)> {
        if !self.skew_used(set) {
            return None;
        }
        let strokes = self.skew_strokes(set)?;
        let coverage = self.evaluators[set].rasterize_coverage(&self.surface, &self.bvh, strokes);
        Some((coverage, self.skew_fingerprint(set)))
    }

    /// Makes the active Texture Set's skew map what the brush paints, adding it (empty) when
    /// the set has none.
    pub fn begin_skew(&mut self) -> Result<(), String> {
        self.end_stroke();
        let set = self.active_set;
        if self.skew_map(set).is_none() {
            let mut values = ChannelValues::new();
            values.insert(Channel::BaseColor, [0.05, 0.45, 1.0, 1.0]);
            let mut layer = Layer::fill(LayerId(self.project.allocate_id()), SKEW_NAME, values);
            layer.guide = true;
            layer.guide_kind = GuideKind::BakeSkew;
            layer.props.opacity = OVERLAY_OPACITY;
            let mut mask = Mask::new(MaskBase::Black);
            mask.effects
                .push(MaskEffect::paint(LayerId(self.project.allocate_id())));
            layer.mask = Some(mask);
            let ts = &self.project.texture_sets[set];
            self.execute(
                "Skew map",
                Command::InsertLayer {
                    set: ts.id,
                    parent: None,
                    index: ts.layers.len(),
                    layer,
                },
            )?;
        }
        let (layer, effect) = self
            .skew_map(set)
            .ok_or("The skew map could not be added.")?;
        self.active_layer = Some(layer);
        self.active_effect = Some(effect);
        Ok(())
    }

    /// Removes the active Texture Set's skew map: every ray leaves along the smoothed normals
    /// again.
    pub fn clear_skew(&mut self) -> Result<(), String> {
        self.end_stroke();
        let set = self.active_set;
        let Some((layer, _)) = self.skew_map(set) else {
            return Ok(());
        };
        let editing = self.skew_editing();
        let id = self.project.texture_sets[set].id;
        self.execute("Clear skew map", Command::RemoveLayer { set: id, layer })?;
        if editing || self.active_layer == Some(layer) {
            let layers = &self.project.texture_sets[set].layers;
            self.active_layer = layers.iter().rev().find(|l| !l.guide).map(|l| l.id);
            self.active_effect = None;
        }
        Ok(())
    }
}

impl Session {
    /// Starts painting the active Texture Set's skew map (adding one when there is none), or,
    /// while it is being painted, goes back to the layer that was painted before. Painting
    /// done, the mesh maps are baked again when the Texture Set's settings say so and its
    /// bake was made with another map.
    pub fn toggle_skew(&mut self) {
        let Some(ws) = &mut self.ws else { return };
        if ws.skew_editing() {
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
            let rebake = set.bake.skew_rebake;
            ws.active_layer = layer;
            ws.active_effect = effect;
            if rebake && ws.bake_state(ws.active_set) == Some(false) && !self.is_baking() {
                self.notify(Level::Info, "Rebaking with the new skew map\u{2026}");
                self.bake();
            }
            return;
        }
        let before = (ws.active_layer, ws.active_effect);
        match ws.begin_skew() {
            Ok(()) => {
                self.quick_mask_return = Some(before);
                // White straightens the rays.
                self.settings.paint.mask_value = 1.0;
            }
            Err(e) => self.notify(Level::Warn, e),
        }
    }

    /// Removes the active Texture Set's skew map.
    pub fn clear_skew(&mut self) {
        if let Some(Err(e)) = self.ws.as_mut().map(|ws| ws.clear_skew()) {
            self.notify(Level::Warn, e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::ToolKind;
    use cadmium_document::LayerContent;
    use glam::Vec3;
    use std::sync::Arc;

    fn session() -> Session {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        s.ws = Some(Workspace::new_project("fixture:split_seam_plane", 64).expect("workspace"));
        s.set_tool(ToolKind::Paint);
        s
    }

    /// A stroke across the plane at height `y` on whatever the brush paints now.
    fn stroke(s: &mut Session, y: f32) {
        let spec = s
            .stroke_spec(ToolKind::Paint, None, None, 1.0)
            .expect("a stroke");
        let ws = s.ws.as_mut().expect("ws");
        let hit = |ws: &Workspace, x: f32| {
            ws.pick(Vec3::new(x, y, 5.0), -Vec3::Z)
                .expect("on the plane")
        };
        let first = hit(ws, -0.6);
        ws.begin_stroke_with(&first, spec).expect("begun");
        for x in [-0.2, 0.2, 0.6] {
            let h = hit(ws, x);
            ws.continue_stroke(Some(&h));
        }
        ws.end_stroke();
    }

    #[test]
    fn the_skew_map_is_a_guide_of_its_own_painted_like_a_mask() {
        let mut s = session();
        s.settings.paint.size = 0.1;
        let ws = s.ws.as_ref().expect("ws");
        assert!(ws.skew_map(0).is_none() && !ws.skew_editing());
        assert_eq!(ws.skew_fingerprint(0), 0);
        let layer = ws.active_layer;

        // Painting it: a guide layer of its own kind, at the top, the brush on its mask.
        s.toggle_skew();
        let ws = s.ws.as_ref().expect("ws");
        assert!(ws.skew_editing());
        let top = ws.project.texture_sets[0].layers.last().expect("a layer");
        assert!(is_skew_map(top) && top.props.name == SKEW_NAME);
        assert!(!crate::quick_mask::is_quick_mask(top));
        assert!(matches!(top.content, LayerContent::Fill { .. }));
        assert_eq!(s.settings.paint.mask_value, 1.0);
        stroke(&mut s, 0.5);
        let ws = s.ws.as_ref().expect("ws");
        assert_eq!(ws.skew_strokes(0).map(<[Stroke]>::len), Some(1));
        // Without a high poly its rays are not projected: the map turns nothing yet.
        assert_eq!(ws.skew_fingerprint(0), 0);
        assert!(ws.skew_painted(0).is_none());

        // A quick mask beside it is another guide; each is found as itself.
        s.toggle_skew();
        let ws = s.ws.as_ref().expect("ws");
        assert!(!ws.skew_editing() && ws.active_layer == layer);
        s.toggle_quick_mask();
        stroke(&mut s, 0.2);
        s.toggle_quick_mask();
        let ws = s.ws.as_ref().expect("ws");
        let (skew, quick) = (
            ws.skew_map(0).expect("skew"),
            ws.quick_mask(0).expect("quick"),
        );
        assert_ne!(skew.0, quick.0);
        assert_eq!(ws.skew_strokes(0).map(<[Stroke]>::len), Some(1));
        assert!(ws.quick_mask_active(0));

        // With a high poly named, the map is what a bake would be made with.
        s.edit_bake(true, |b| b.high_poly = vec!["high.obj".into()]);
        let ws = s.ws.as_ref().expect("ws");
        let print = ws.skew_fingerprint(0);
        assert_ne!(print, 0);
        let (painted, same) = ws.skew_painted(0).expect("painted");
        assert_eq!(same, print);
        // Painted along y = 0.5, nowhere near the plane's top.
        let at = |x: f32, y: f32| {
            let hit = ws
                .pick(Vec3::new(x, y, 5.0), -Vec3::Z)
                .expect("on the plane");
            let (_, tx, ty) = ws.hit_texel(&hit).expect("a texel");
            painted[(ty * 64 + tx) as usize]
        };
        assert!(
            at(0.3, 0.5) > 0.9 && at(-0.4, 0.5) > 0.9,
            "{}",
            at(0.3, 0.5)
        );
        assert_eq!(at(0.3, 0.9), 0.0);
        // Another stroke: another map.
        s.toggle_skew();
        stroke(&mut s, 0.8);
        s.toggle_skew();
        let ws = s.ws.as_ref().expect("ws");
        assert_ne!(ws.skew_fingerprint(0), print);
        assert!(
            ws.skew_painted(0)
                .expect("painted")
                .0
                .iter()
                .any(|&v| v > 0.9)
        );

        // It is in nothing the Texture Set gives: the composite is as without it.
        let composite = |s: &Session| {
            let ws = s.ws.as_ref().expect("ws");
            ws.evaluators[0].composite(&ws.project.texture_sets[0], Channel::BaseColor)
        };
        let with = composite(&s);
        // Cleared: gone, in one step; undone: back.
        s.clear_skew();
        let ws = s.ws.as_mut().expect("ws");
        assert!(ws.skew_map(0).is_none() && ws.skew_fingerprint(0) == 0);
        assert!(ws.quick_mask(0).is_some());
        assert_eq!(ws.history.undo_label(), Some("Clear skew map"));
        assert_eq!(composite(&s), with);
        s.ws.as_mut().expect("ws").undo();
        assert_eq!(
            s.ws.as_ref()
                .expect("ws")
                .skew_strokes(0)
                .map(<[Stroke]>::len),
            Some(2)
        );
    }
}
