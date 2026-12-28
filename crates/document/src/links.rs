//! Linked copies: layers that show what another layer (of the same or another Texture Set) holds,
//! and follow it. A linked copy keeps its own name, visibility, opacity, blending and parts, and
//! may have a mask of its own; its content (and, without one of its own, its mask) is the
//! original's.
//!
//! They are stored as references and put together before anything is computed
//! ([`Project::resolved`]): evaluation then knows ordinary layers only. The layers and effects
//! inside a copy get identifiers of their own, always the same ones, so each copy has its own
//! rasters: strokes are painted again on the copy's own Texture Set, where they reach it.

use crate::{
    DocError, Layer, LayerContent, LayerId, MAX_GROUP_DEPTH, MaskEffectKind, Project, TextureSet,
    TextureSetId,
};
use std::collections::HashMap;

/// Most layers a Texture Set may come to with its linked copies put together (copies of groups of
/// copies multiply).
pub const MAX_RESOLVED_LAYERS: usize = 4096;

/// The identifier of `inner` inside the linked copy `copy`. The project's own identifiers count up
/// from 1 and never have the highest bit.
pub fn linked_id(copy: LayerId, inner: LayerId) -> LayerId {
    let mix = |mut x: u64| {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    };
    let seed = mix(copy.0.wrapping_add(0x9e37_79b9_7f4a_7c15));
    LayerId(mix(seed ^ inner.0) | 1 << 63)
}

/// Whether an identifier is one of those inside a linked copy (no layer of the document).
pub fn is_linked_id(id: LayerId) -> bool {
    id.0 >> 63 != 0
}

impl Layer {
    /// What a linked copy is of.
    pub fn link(&self) -> Option<(TextureSetId, LayerId)> {
        match self.content {
            LayerContent::Linked { set, layer } => Some((set, layer)),
            _ => None,
        }
    }

    /// Whether the layer is, or holds, a linked copy.
    pub fn has_links(&self) -> bool {
        match &self.content {
            LayerContent::Linked { .. } => true,
            LayerContent::Group { children } => children.iter().any(Layer::has_links),
            _ => false,
        }
    }
}

impl Project {
    pub fn has_links(&self) -> bool {
        self.texture_sets
            .iter()
            .any(|s| s.layers.iter().any(Layer::has_links))
    }

    /// Whether some Texture Set is not evaluated as it is ([`Project::resolved`]).
    pub fn needs_resolving(&self) -> bool {
        self.texture_sets
            .iter()
            .flat_map(|s| &s.layers)
            .any(|l| l.has_links() || l.has_decals() || l.has_graphs())
    }

    /// Texture Set `set` as the evaluators know it: its linked copies standing as what they are of,
    /// its decals as masked and painted layers, and its graphs put together. `None` when it has
    /// none of these (it is then what it is).
    pub fn resolved(&self, set: usize) -> Option<TextureSet> {
        let set = self.texture_sets.get(set)?;
        let special = |l: &Layer| l.has_links() || l.has_decals() || l.has_graphs();
        if !set.layers.iter().any(special) {
            return None;
        }
        let mut out = set.clone();
        for l in &mut out.layers {
            self.resolve(l, 0);
            l.lay_out();
            l.for_each_graph_mut(&mut |g| g.resolve(&self.graphs));
        }
        Some(out)
    }

    /// Puts the linked copies in `layer` together. A copy whose original is gone holds nothing.
    pub fn resolve(&self, layer: &mut Layer, depth: usize) {
        if let Some((set, source)) = layer.link() {
            let source = self.texture_set(set).and_then(|s| s.layer(source));
            let Some(source) = source.filter(|_| depth < MAX_GROUP_DEPTH) else {
                layer.content = LayerContent::Group {
                    children: Vec::new(),
                };
                return;
            };
            let mut copy = source.clone();
            let mut ids = HashMap::from([(copy.id, layer.id)]);
            renumber(&mut copy, layer.id, &mut ids);
            reanchor(&mut copy, &ids);
            layer.content = copy.content;
            if layer.mask.is_none() {
                layer.mask = copy.mask;
            }
            layer.tiled = layer.tiled.or(copy.tiled);
            self.resolve(layer, depth + 1);
        } else if let LayerContent::Group { children } = &mut layer.content {
            for c in children {
                self.resolve(c, depth + 1);
            }
        }
    }

    /// The linked copies of layer `layer`, wherever they are.
    pub fn links_to(&self, layer: LayerId) -> Vec<(TextureSetId, LayerId)> {
        let mut out = Vec::new();
        for set in &self.texture_sets {
            set.walk(&mut |l, _| {
                if l.link().is_some_and(|(_, of)| of == layer) {
                    out.push((set.id, l.id));
                }
            });
        }
        out
    }

    /// No linked copy is inside what it is a copy of, and what the copies come to is neither too
    /// deep nor too much.
    pub(crate) fn check_links(&self) -> Result<(), DocError> {
        if !self.has_links() {
            return Ok(());
        }
        for set in &self.texture_sets {
            let (mut path, mut count) = (Vec::new(), 0);
            for l in &set.layers {
                self.check_link(l, 0, &mut path, &mut count)?;
            }
        }
        Ok(())
    }

    fn check_link(
        &self,
        layer: &Layer,
        depth: usize,
        path: &mut Vec<LayerId>,
        count: &mut usize,
    ) -> Result<(), DocError> {
        *count += 1;
        if *count > MAX_RESOLVED_LAYERS {
            return Err(DocError::TooManyLinks);
        }
        if path.contains(&layer.id) {
            return Err(DocError::LinkCycle);
        }
        if depth >= MAX_GROUP_DEPTH {
            return Err(DocError::TooDeep);
        }
        path.push(layer.id);
        match &layer.content {
            LayerContent::Linked { set, layer: of } => {
                if let Some(source) = self.texture_set(*set).and_then(|s| s.layer(*of)) {
                    self.check_link(source, depth, path, count)?;
                }
            }
            LayerContent::Group { children } => {
                for c in children {
                    self.check_link(c, depth + 1, path, count)?;
                }
            }
            _ => {}
        }
        path.pop();
        Ok(())
    }
}

/// Gives the layers and effects in `layer` (not itself) the identifiers they have in `copy`.
fn renumber(layer: &mut Layer, copy: LayerId, ids: &mut HashMap<LayerId, LayerId>) {
    for e in layer.mask.iter_mut().flat_map(|m| &mut m.effects) {
        e.id = linked_id(copy, e.id);
    }
    if let LayerContent::Group { children } = &mut layer.content {
        for c in children {
            let id = linked_id(copy, c.id);
            ids.insert(c.id, id);
            c.id = id;
            renumber(c, copy, ids);
        }
    }
}

/// Anchors to layers inside the copy read the copy's.
fn reanchor(layer: &mut Layer, ids: &HashMap<LayerId, LayerId>) {
    for e in layer.mask.iter_mut().flat_map(|m| &mut m.effects) {
        if let MaskEffectKind::Anchor { layer: target, .. } = &mut e.kind
            && let Some(&new) = ids.get(target)
        {
            *target = new;
        }
    }
    if let LayerContent::Group { children } = &mut layer.content {
        for c in children {
            reanchor(c, ids);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Command, Mask, MaskBase, MaskEffect};
    use cadmium_material::Channel;

    fn insert(p: &mut Project, set: usize, parent: Option<LayerId>, layer: Layer) -> LayerId {
        let id = layer.id;
        let set = p.texture_sets[set].id;
        let index = p
            .texture_set(set)
            .and_then(|s| s.children(parent))
            .map_or(0, Vec::len);
        p.apply(Command::InsertLayer {
            set,
            parent,
            index,
            layer,
        })
        .expect("inserted");
        id
    }

    fn two_sets() -> Project {
        let mut p = crate::tests::project();
        p.add_texture_set("Other".into(), [64, 64]);
        p
    }

    #[test]
    fn a_copy_follows_its_original() {
        let mut p = two_sets();
        let [group, inner, effect, copy, twin] = std::array::from_fn(|_| LayerId(p.allocate_id()));
        let mut child = Layer::fill(inner, "Inner", Default::default());
        let mut mask = Mask::new(MaskBase::White);
        mask.effects
            .push(MaskEffect::anchor(effect, inner, Channel::Height));
        child.mask = Some(mask);
        insert(&mut p, 0, None, Layer::group(group, "Group", vec![child]));
        let of = p.texture_sets[0].id;
        assert!(!p.has_links() && p.resolved(0).is_none());
        let mut link = Layer::linked(copy, "Copy", of, group);
        link.props.opacity = 0.5;
        insert(&mut p, 1, None, link);
        insert(&mut p, 0, None, Layer::linked(twin, "Twin", of, group));
        assert_eq!(p.links_to(group).len(), 2);

        let other = p.resolved(1).expect("it has a linked copy");
        let shown = other.layer(copy).expect("the copy keeps its number");
        assert_eq!(
            (shown.props.name.as_str(), shown.props.opacity),
            ("Copy", 0.5)
        );
        let LayerContent::Group { children } = &shown.content else {
            panic!("a group, like the original");
        };
        let id = linked_id(copy, inner);
        assert!(is_linked_id(id) && !is_linked_id(inner));
        assert_eq!(children[0].id, id);
        let anchor = &children[0].mask.as_ref().expect("mask").effects[0];
        assert_eq!(anchor.id, linked_id(copy, effect));
        assert!(matches!(anchor.kind, MaskEffectKind::Anchor { layer, .. } if layer == id));
        // The same numbers every time, and others in another copy.
        assert_eq!(p.resolved(1).as_ref(), Some(&other));
        assert!(p.resolved(0).expect("linked").layer(id).is_none());

        // The original's content changes: so does the copy's.
        p.apply(Command::RemoveLayer {
            set: of,
            layer: inner,
        })
        .expect("removed");
        let shown = p.resolved(1).expect("linked");
        assert!(matches!(&shown.layer(copy).expect("copy").content,
            LayerContent::Group { children } if children.is_empty()));
        // Without its original it holds nothing, and the project is still valid.
        p.apply(Command::RemoveLayer {
            set: of,
            layer: group,
        })
        .expect("removed");
        assert!(p.resolved(1).expect("linked").layer(copy).is_some());
        p.validate().expect("valid");
    }

    #[test]
    fn a_mask_of_its_own_stands_for_the_originals() {
        let mut p = two_sets();
        let [fill, copy] = std::array::from_fn(|_| LayerId(p.allocate_id()));
        let mut layer = Layer::fill(fill, "Fill", Default::default());
        layer.mask = Some(Mask::new(MaskBase::Black));
        insert(&mut p, 0, None, layer);
        let of = p.texture_sets[0].id;
        insert(&mut p, 1, None, Layer::linked(copy, "Copy", of, fill));
        let base = |p: &Project| {
            let set = p.resolved(1).expect("linked");
            set.layer(copy)?.mask.as_ref().map(|m| m.base)
        };
        assert_eq!(base(&p), Some(MaskBase::Black));
        let set = p.texture_sets[1].id;
        p.apply(Command::SetLayerMask {
            set,
            layer: copy,
            mask: Some(Mask::new(MaskBase::White)),
        })
        .expect("mask");
        assert_eq!(base(&p), Some(MaskBase::White));
    }

    #[test]
    fn a_copy_cannot_be_inside_its_original() {
        let mut p = two_sets();
        let [a, b, in_a, in_b, loose] = std::array::from_fn(|_| LayerId(p.allocate_id()));
        insert(&mut p, 0, None, Layer::group(a, "A", vec![]));
        insert(&mut p, 1, None, Layer::group(b, "B", vec![]));
        let (one, two) = (p.texture_sets[0].id, p.texture_sets[1].id);
        let before = p.clone();
        let into = |set, parent, layer| Command::InsertLayer {
            set,
            parent: Some(parent),
            index: 0,
            layer,
        };
        let e = p.apply(into(one, a, Layer::linked(in_a, "Copy", one, a)));
        assert_eq!(e, Err(DocError::LinkCycle));
        assert_eq!(p, before, "nothing changed");
        // Nor by way of another group.
        p.apply(into(one, a, Layer::linked(in_a, "Copy", two, b)))
            .expect("B in A");
        let e = p.apply(into(two, b, Layer::linked(in_b, "Copy", one, a)));
        assert_eq!(e, Err(DocError::LinkCycle));
        // Nor by moving it there.
        insert(&mut p, 0, None, Layer::linked(loose, "Copy", one, a));
        let e = p.apply(Command::MoveLayer {
            set: one,
            layer: loose,
            parent: Some(a),
            to_index: 0,
        });
        assert_eq!(e, Err(DocError::LinkCycle));
        p.validate().expect("valid");
    }

    #[test]
    fn copies_of_copies_are_kept_within_bounds() {
        let mut p = two_sets();
        let of = p.texture_sets[0].id;
        let mut last = LayerId(p.allocate_id());
        insert(
            &mut p,
            0,
            None,
            Layer::fill(last, "Fill", Default::default()),
        );
        let mut refused = None;
        for _ in 0..MAX_GROUP_DEPTH + 1 {
            let [group, a, b, c] = std::array::from_fn(|_| LayerId(p.allocate_id()));
            let children = [a, b, c]
                .map(|id| Layer::linked(id, "Copy", of, last))
                .to_vec();
            let index = p.texture_sets[0].layers.len();
            if let Err(e) = p.apply(Command::InsertLayer {
                set: of,
                parent: None,
                index,
                layer: Layer::group(group, "Group", children),
            }) {
                refused = Some(e);
                break;
            }
            last = group;
        }
        assert_eq!(refused, Some(DocError::TooManyLinks));
        let mut n = 0;
        p.resolved(0).expect("linked").walk(&mut |_, _| n += 1);
        assert!(n <= MAX_RESOLVED_LAYERS);
    }
}
