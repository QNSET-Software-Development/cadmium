//! Decals: fill layers cut out by a picture, and pictures stretched over a grid of points on the
//! model.
//!
//! The evaluators know neither. Before anything is computed ([`crate::Project::resolved`]) a layer
//! that is cut out gets a mask of its shape, and pictures over a grid become a stroke that is laid
//! in one piece ([`cadmium_painting::WarpedPicture`]), so that a warped fill is a paint layer to
//! them.

use crate::links::linked_id;
use crate::{
    FillTextures, Layer, LayerContent, LayerId, LayerProps, Mask, MaskBase, MaskEffect,
    MaskEffectKind,
};
use cadmium_material::Channel;
use cadmium_painting::{
    BrushParams, ChannelValues, Component, Stroke, StrokeOptions, SurfaceTexture, TexturePlacement,
    TextureProjection, Tool, WarpGrid, WarpedPicture,
};
use std::collections::BTreeMap;
use std::sync::Arc;

/// What the identifiers of a decal's own mask and of the layer inside it are made of.
const SHAPE: LayerId = LayerId(u64::MAX >> 2);
const INSIDE: LayerId = LayerId((u64::MAX >> 2) - 1);

impl FillTextures {
    /// The grid its pictures are stretched over, when they are.
    pub fn grid(&self) -> Option<&WarpGrid> {
        self.warp
            .as_deref()
            .filter(|_| self.placement.projection == TextureProjection::Warp)
    }

    /// It holds nothing a fill of plain values does not.
    pub fn is_empty(&self) -> bool {
        self.channels.is_empty() && self.shape.is_none() && self.graph.is_none()
    }

    /// The pictures it has: its channels', and the one that cuts it out.
    pub fn pictures(&self) -> impl Iterator<Item = &SurfaceTexture> {
        self.channels.values().chain(&self.shape)
    }
}

/// A shape is how far its picture is there, unless it says which part of it counts.
fn shape_of(texture: &SurfaceTexture) -> SurfaceTexture {
    SurfaceTexture {
        component: match texture.component {
            Component::Color => Component::Alpha,
            c => c,
        },
        ..*texture
    }
}

fn warped(
    values: ChannelValues,
    grid: &WarpGrid,
    placement: &TexturePlacement,
    channels: BTreeMap<Channel, SurfaceTexture>,
    shape: Option<SurfaceTexture>,
) -> Stroke {
    Stroke {
        tool: Tool::Paint,
        brush: BrushParams::default(),
        values,
        seed: 0,
        samples: Vec::new(),
        view: None,
        options: StrokeOptions {
            warp: Some(Arc::new(WarpedPicture {
                grid: grid.clone(),
                placement: *placement,
                channels,
                shape,
            })),
            ..Default::default()
        },
    }
}

impl Layer {
    /// Whether the layer, or one in it, is given to the evaluators as something else.
    pub fn has_decals(&self) -> bool {
        let content = match &self.content {
            LayerContent::Fill { textures, .. } => textures
                .as_ref()
                .is_some_and(|t| t.shape.is_some() || t.grid().is_some()),
            LayerContent::Group { children } => children.iter().any(Layer::has_decals),
            _ => false,
        };
        content
            || self.mask.iter().flat_map(|m| &m.effects).any(|e| {
                matches!(&e.kind, MaskEffectKind::Texture { placement, warp: Some(_), .. }
                    if placement.projection == TextureProjection::Warp)
            })
    }

    /// Makes the layer, and those in it, what the evaluators know.
    pub(crate) fn lay_out(&mut self) {
        for e in self.mask.iter_mut().flat_map(|m| &mut m.effects) {
            if let MaskEffectKind::Texture {
                texture,
                placement,
                warp: Some(grid),
            } = &e.kind
                && placement.projection == TextureProjection::Warp
            {
                let stroke = warped(
                    ChannelValues::from([(Channel::Opacity, [1.0; 4])]),
                    grid,
                    placement,
                    BTreeMap::from([(Channel::Opacity, *texture)]),
                    None,
                );
                e.kind = MaskEffectKind::Paint {
                    strokes: vec![stroke],
                };
            }
        }
        match &mut self.content {
            LayerContent::Group { children } => children.iter_mut().for_each(Layer::lay_out),
            LayerContent::Fill {
                values,
                textures: Some(t),
            } => {
                if let Some(grid) = t.grid() {
                    let mut all = values.clone();
                    for c in t.channels.keys() {
                        all.entry(*c).or_insert([0.0, 0.0, 0.0, 1.0]);
                    }
                    let shape = t.shape.as_ref().map(shape_of);
                    let stroke = warped(all, grid, &t.placement, t.channels.clone(), shape);
                    self.content = LayerContent::Paint {
                        strokes: vec![stroke],
                    };
                } else if let Some(shape) = t.shape.take() {
                    let effect = MaskEffect::texture(
                        linked_id(self.id, SHAPE),
                        shape_of(&shape),
                        t.placement,
                    );
                    self.cut_out(effect);
                }
            }
            _ => {}
        }
    }

    /// Limits the layer to where `shape` is. A mask it has already goes to a group around it, which
    /// takes its place.
    fn cut_out(&mut self, shape: MaskEffect) {
        let mut mask = Mask::new(MaskBase::Black);
        mask.effects.push(shape);
        if self.mask.is_none() {
            self.mask = Some(mask);
            return;
        }
        let own = self.mask.replace(mask);
        let inside = linked_id(self.id, INSIDE);
        let parts = self.parts.take();
        let props = LayerProps {
            opacity: 1.0,
            blend: Default::default(),
            channels: BTreeMap::new(),
            ..self.props.clone()
        };
        let mut group = Layer::group(self.id, &self.props.name, Vec::new());
        group.props = props;
        group.mask = own;
        group.parts = parts;
        let mut child = std::mem::replace(self, group);
        child.id = inside;
        if let LayerContent::Group { children } = &mut self.content {
            children.push(child);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Command, DocError, Project};
    use cadmium_painting::{BuiltinAlpha, TextureSource, WarpFit, WarpPoint};

    fn picture() -> SurfaceTexture {
        SurfaceTexture::new(TextureSource::Builtin(BuiltinAlpha::Star))
    }

    fn grid() -> WarpGrid {
        WarpGrid {
            columns: 1,
            rows: 1,
            size: [0.2, 0.2],
            fit: WarpFit::Flat,
            depth: 0.0,
            moved: false,
            points: vec![
                WarpPoint {
                    position: [0.0; 3],
                    normal: [0.0, 0.0, 1.0],
                };
                4
            ],
        }
    }

    fn with(projection: TextureProjection, mask: bool) -> (Project, LayerId) {
        let mut p = crate::tests::project();
        let id = LayerId(p.allocate_id());
        let values = ChannelValues::from([(Channel::Roughness, [0.4, 0.4, 0.4, 1.0])]);
        let mut layer = Layer::fill(id, "Decal", values.clone());
        layer.content = LayerContent::Fill {
            values,
            textures: Some(Box::new(FillTextures {
                channels: [(Channel::BaseColor, picture())].into(),
                placement: TexturePlacement {
                    projection,
                    ..Default::default()
                },
                shape: Some(picture()),
                warp: Some(Box::new(grid())),
                graph: None,
            })),
        };
        layer.props.opacity = 0.5;
        layer.mask = mask.then(|| Mask::new(MaskBase::White));
        let set = p.texture_sets[0].id;
        p.apply(Command::InsertLayer {
            set,
            parent: None,
            index: 1,
            layer,
        })
        .expect("inserted");
        (p, id)
    }

    #[test]
    fn a_shape_becomes_the_layers_mask() {
        let (p, id) = with(TextureProjection::Planar, false);
        p.validate().expect("sound");
        let set = p.resolved(0).expect("laid out");
        let layer = set.layer(id).expect("there");
        assert!(!layer.has_decals());
        let mask = layer.mask.as_ref().expect("cut out");
        assert_eq!(mask.base, MaskBase::Black);
        assert!(
            matches!(&mask.effects[..], [MaskEffect { kind: MaskEffectKind::Texture { texture, .. }, .. }]
                if texture.component == Component::Alpha)
        );
        // The grid is not used while the pictures lie otherwise.
        assert!(matches!(layer.content, LayerContent::Fill { .. }));
        // The same numbers every time.
        assert_eq!(p.resolved(0), Some(set));
    }

    #[test]
    fn a_shape_and_a_mask_both_count() {
        let (p, id) = with(TextureProjection::Planar, true);
        let set = p.resolved(0).expect("laid out");
        let outer = set.layer(id).expect("in its place");
        assert_eq!(outer.mask.as_ref().expect("its own").base, MaskBase::White);
        assert_eq!(outer.props.opacity, 1.0);
        let LayerContent::Group { children } = &outer.content else {
            panic!("a group around it");
        };
        assert_eq!(children[0].props.opacity, 0.5);
        let mask = children[0].mask.as_ref().expect("its shape");
        assert_eq!((mask.base, mask.effects.len()), (MaskBase::Black, 1));
        assert!(crate::is_linked_id(children[0].id));
    }

    #[test]
    fn a_warped_fill_is_paint_to_the_evaluators() {
        let (mut p, id) = with(TextureProjection::Warp, false);
        let of = |p: &Project| p.resolved(0).expect("laid out").layer(id).cloned();
        let layer = of(&p).expect("there");
        assert!(layer.mask.is_none(), "its shape is in the stroke");
        let LayerContent::Paint { strokes } = &layer.content else {
            panic!("paint");
        };
        assert!(strokes[0].is_laid());
        assert_eq!(strokes[0].values.len(), 2, "both channels");
        // In masks as well.
        let set = p.texture_sets[0].id;
        let effect = LayerId(p.allocate_id());
        let mut mask = Mask::new(MaskBase::Black);
        let placement = TexturePlacement {
            projection: TextureProjection::Warp,
            ..Default::default()
        };
        let mut e = MaskEffect::texture(effect, picture(), placement);
        if let MaskEffectKind::Texture { warp, .. } = &mut e.kind {
            *warp = Some(Box::new(grid()));
        }
        mask.effects.push(e);
        p.apply(Command::SetLayerMask {
            set,
            layer: id,
            mask: Some(mask),
        })
        .expect("set");
        p.validate().expect("sound");
        let mask = of(&p).expect("there").mask.expect("a mask");
        assert!(
            matches!(&mask.effects[0], MaskEffect { id, kind: MaskEffectKind::Paint { strokes }, .. }
                if *id == effect && strokes[0].is_laid())
        );
    }

    #[test]
    fn a_warped_picture_needs_a_sound_grid() {
        let (mut p, id) = with(TextureProjection::Warp, false);
        let set = p.texture_sets[0].id;
        let content = p.texture_sets[0].layer(id).expect("there").content.clone();
        let change = |edit: &dyn Fn(&mut FillTextures)| {
            let mut content = content.clone();
            if let LayerContent::Fill {
                textures: Some(t), ..
            } = &mut content
            {
                edit(t);
            }
            content
        };
        for wrong in [
            change(&|t| t.warp = None),
            change(&|t| t.warp.as_mut().expect("grid").points.truncate(3)),
            change(&|t| t.warp.as_mut().expect("grid").columns = 1000),
        ] {
            let done = p.apply(Command::SetLayerContent {
                set,
                layer: id,
                content: wrong,
            });
            assert!(matches!(done, Err(DocError::InvalidValue(_))));
        }
    }
}
