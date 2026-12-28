//! The layer stack as panels show it: a flattened tree (top layer first, collapsed groups
//! folded), where a dragged layer lands, and the layer commands of the layer menu.

use crate::layer_ops::LayerClip;
use crate::session::{Level, Session};
use crate::workspace::Workspace;
use cadmium_document::{
    BlendMode, LabelColor, LayerContent, LayerId, Mask, MaskBase, MaskEffect, MaskEffectKind,
    Project, TextureSet, TextureSetId,
};
use std::collections::HashSet;

/// What a layer is, for its icon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// A fill that a picture cuts out.
    Decal,
    Paint,
    Fill,
    Group,
    Filter,
    /// A linked copy.
    Linked,
}

/// One visible row of the layer tree.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerEntry {
    pub id: LayerId,
    /// The group holding the layer (`None` at the root) and its index in that list (bottom 0).
    pub parent: Option<LayerId>,
    pub index: usize,
    pub depth: usize,
    pub name: String,
    pub subtitle: String,
    pub kind: LayerKind,
    pub visible: bool,
    pub opacity: f32,
    pub has_mask: bool,
    pub collapsed: bool,
    pub locked: bool,
    /// A group that holds it is locked.
    pub locked_above: bool,
    pub color: Option<LabelColor>,
    /// Limited to some parts of the model.
    pub limited: bool,
    /// What a linked copy is of.
    pub link: Option<(TextureSetId, LayerId)>,
}

impl LayerEntry {
    pub fn is_group(&self) -> bool {
        self.kind == LayerKind::Group
    }
}

fn plural(n: usize, word: &str) -> String {
    format!("{n} {word}{}", if n == 1 { "" } else { "s" })
}

/// The rows of `set`'s layer tree, top layer first; the children of `collapsed` groups are left
/// out.
pub fn rows(set: &TextureSet, collapsed: &HashSet<LayerId>) -> Vec<LayerEntry> {
    fn collect(
        layers: &[cadmium_document::Layer],
        parent: Option<LayerId>,
        depth: usize,
        locked_above: bool,
        collapsed: &HashSet<LayerId>,
        out: &mut Vec<LayerEntry>,
    ) {
        for (index, layer) in layers.iter().enumerate().rev() {
            let (kind, mut subtitle) = match &layer.content {
                LayerContent::Paint { strokes } => (
                    LayerKind::Paint,
                    format!("Paint \u{b7} {}", plural(strokes.len(), "stroke")),
                ),
                LayerContent::Fill { .. } if crate::quick_mask::is_quick_mask(layer) => {
                    (LayerKind::Fill, "Quick mask \u{b7} not exported".to_owned())
                }
                LayerContent::Fill { .. } if crate::skew::is_skew_map(layer) => (
                    LayerKind::Fill,
                    "Bake skew map \u{b7} not exported".to_owned(),
                ),
                LayerContent::Fill {
                    textures: Some(t), ..
                } if t.shape.is_some() => (LayerKind::Decal, "Decal".to_owned()),
                LayerContent::Fill { .. } if layer.tiled.is_some() => {
                    (LayerKind::Fill, "Tiled material".to_owned())
                }
                LayerContent::Fill {
                    textures: Some(t), ..
                } if t.graph.is_some() => (LayerKind::Fill, "Procedural fill".to_owned()),
                LayerContent::Fill { .. } => (LayerKind::Fill, "Fill".to_owned()),
                LayerContent::Group { children } => (
                    LayerKind::Group,
                    format!("Group \u{b7} {}", plural(children.len(), "layer")),
                ),
                LayerContent::Filter { filter } => (
                    LayerKind::Filter,
                    format!("Filter \u{b7} {}", filter.kind.label()),
                ),
                LayerContent::Linked { .. } => (LayerKind::Linked, "Linked copy".to_owned()),
            };
            if layer.props.blend != BlendMode::Normal {
                let blend = layer.props.blend.label_for(layer.is_group());
                subtitle = format!("{subtitle} \u{b7} {blend}");
            }
            if !layer.props.channels.is_empty() {
                subtitle = format!("{subtitle} \u{b7} by channel");
            }
            let is_collapsed = collapsed.contains(&layer.id);
            out.push(LayerEntry {
                id: layer.id,
                parent,
                index,
                depth,
                name: layer.props.name.clone(),
                subtitle,
                kind,
                visible: layer.props.visible,
                opacity: layer.props.opacity,
                has_mask: layer.mask.is_some(),
                collapsed: is_collapsed,
                locked: layer.props.locked,
                locked_above,
                color: layer.props.color,
                limited: layer.parts.is_some(),
                link: layer.link(),
            });
            if let LayerContent::Group { children } = &layer.content
                && !is_collapsed
            {
                let locked = locked_above || layer.props.locked;
                collect(children, Some(layer.id), depth + 1, locked, collapsed, out);
            }
        }
    }
    let mut out = Vec::new();
    collect(&set.layers, None, 0, false, collapsed, &mut out);
    out
}

/// [`rows`] of Texture Set `set` of `project`, linked copies saying what they are of.
pub fn rows_in(project: &Project, set: usize, collapsed: &HashSet<LayerId>) -> Vec<LayerEntry> {
    let set = &project.texture_sets[set];
    let mut out = rows(set, collapsed);
    for row in &mut out {
        let Some((of_set, of)) = row.link else {
            continue;
        };
        let there = project.texture_set(of_set);
        let of = match there.and_then(|s| s.layer(of)) {
            Some(l) if of_set == set.id => format!("Copy of {}", l.props.name),
            Some(l) => {
                let from = there.map_or("", |s| s.material.as_str());
                format!("Copy of {} in {from}", l.props.name)
            }
            None => "Copy of a layer that is gone".to_owned(),
        };
        row.subtitle = row.subtitle.replacen("Linked copy", &of, 1);
    }
    out
}

/// Where a dragged layer is dropped relative to a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropZone {
    /// Above the row (on top of it in the stack).
    Above,
    /// Into the row's group, on top of its children.
    Into,
    Below,
    /// Below every row: the bottom of the root stack.
    Bottom,
}

/// The parent and index a layer dropped at row `target` (`zone`) moves to, as
/// [`Command::MoveLayer`] takes them; `None` when the drop is invalid (into itself) or changes
/// nothing.
pub fn drop_destination(
    set: &TextureSet,
    rows: &[LayerEntry],
    dragged: LayerId,
    target: usize,
    zone: DropZone,
) -> Option<(Option<LayerId>, usize)> {
    let (from_parent, from_index) = set.locate(dragged)?;
    let (parent, mut index) = drop_place(set, rows, target, zone);
    if parent.is_some_and(|g| set.is_within(g, dragged)) {
        return None;
    }
    if parent == from_parent && from_index < index {
        index -= 1;
    }
    (parent != from_parent || index != from_index).then_some((parent, index))
}

/// The list and the place in it (as it is now) that a drop at row `target` (`zone`) means.
fn drop_place(
    set: &TextureSet,
    rows: &[LayerEntry],
    target: usize,
    zone: DropZone,
) -> (Option<LayerId>, usize) {
    match (zone, rows.get(target)) {
        (DropZone::Into, Some(row)) if row.is_group() => {
            (Some(row.id), set.children(Some(row.id)).map_or(0, Vec::len))
        }
        (DropZone::Above | DropZone::Into, Some(row)) => (row.parent, row.index + 1),
        // Just below an open group's row is above its first child row: the top of the group,
        // where the drop line is drawn (not below the whole group, rows further down).
        (DropZone::Below, Some(row))
            if row.is_group()
                && !row.collapsed
                && set.children(Some(row.id)).is_some_and(|c| !c.is_empty()) =>
        {
            (Some(row.id), set.children(Some(row.id)).map_or(0, Vec::len))
        }
        (DropZone::Below, Some(row)) => (row.parent, row.index),
        _ => (None, 0),
    }
}

/// A command from the layer list or its menu. Those for a layer that is one of several selected
/// are for all of them.
#[derive(Debug, Clone, PartialEq)]
pub enum LayerAct {
    Select(LayerId),
    /// Selects the layer with those selected already, or takes it out of them.
    SelectAlso(LayerId),
    /// Selects the rows from the active layer to this one.
    SelectTo(LayerId),
    /// Selects the layer's mask for editing (its topmost paint effect).
    SelectMask(LayerId),
    ToggleVisible(LayerId),
    /// Shows only the layer, or everything again.
    Solo(LayerId),
    ToggleLock(LayerId),
    Color(LayerId, Option<LabelColor>),
    Rename(LayerId, String),
    Copy(LayerId),
    Cut(LayerId),
    /// Pastes above the layer.
    Paste(LayerId),
    PasteLinked(LayerId),
    CopyMask(LayerId),
    PasteMask(LayerId),
    /// Adds a linked copy above the layer, or on top of another Texture Set (its slot).
    Link(LayerId, Option<usize>),
    Unlink(LayerId),
    SelectOriginal(LayerId),
    /// Adds a flattened copy, and hides the layers.
    Flatten(LayerId),
    /// Asks for a folder and writes the layers there.
    Export(LayerId),
    Duplicate(LayerId),
    Group(LayerId),
    Ungroup(LayerId),
    Delete(LayerId),
    AddMask(LayerId, MaskBase),
    SmartMask(LayerId, usize),
    RemoveMask(LayerId),
    /// Drops `layer` at row `target` of `rows`.
    Drop {
        layer: LayerId,
        target: usize,
        zone: DropZone,
    },
}

impl Workspace {
    /// The layers a command for `layer` is for: all selected ones, if it is one of them.
    fn meant(&self, layer: LayerId) -> Vec<LayerId> {
        if self.is_selected(layer) {
            self.selected_layers()
        } else {
            vec![layer]
        }
    }

    /// The mask of `layer`, to paste onto others.
    pub fn copy_mask(&self, layer: LayerId) -> Result<LayerClip, String> {
        // (A linked copy without a mask of its own has the original's. Not as the layers are put
        // together: there pictures that are warped have become strokes, which no file holds.)
        let mut l = self.set().layer(layer).ok_or("layer not found")?.clone();
        self.project.resolve(&mut l, 0);
        let mask = l.mask.take();
        let mask = mask.ok_or_else(|| format!("\u{201c}{}\u{201d} has no mask.", l.props.name))?;
        self.clip_of_mask(layer, mask)
    }

    /// Gives `layers` copies of a copied mask, in place of theirs. Returns what there is to say.
    pub fn paste_mask(
        &mut self,
        clip: &LayerClip,
        layers: &[LayerId],
    ) -> Result<Option<String>, String> {
        let set = self.project.texture_sets[self.active_set].id;
        let (masks, mut commands, note) = self.arriving(clip)?;
        let mask = masks.into_iter().next().and_then(|l| l.mask);
        let mask = mask.ok_or("No mask was copied.")?;
        for &layer in layers {
            let mut mask = mask.clone();
            for e in &mut mask.effects {
                e.id = self.new_id();
            }
            commands.push(cadmium_document::Command::SetLayerMask {
                set,
                layer,
                mask: Some(mask),
            });
        }
        self.execute("Paste mask", cadmium_document::Command::Batch(commands))?;
        Ok(note)
    }

    /// Selects the rows from the active layer to `layer`.
    fn select_to(&mut self, layer: LayerId, rows: &[LayerEntry]) {
        let at = |id| rows.iter().position(|r| Some(r.id) == id);
        match (at(self.active_layer), at(Some(layer))) {
            (Some(a), Some(b)) => {
                let ids = rows[a.min(b)..=a.max(b)].iter().map(|r| r.id);
                let active = rows[a].id;
                self.select_layers(active, ids);
            }
            _ => self.select_layers(layer, []),
        }
    }

    /// Applies the layer list commands that need no more than the workspace. `clips` holds the
    /// copied layers and the copied mask. Returns what there is to say of it.
    fn layer_command(
        &mut self,
        act: LayerAct,
        rows: &[LayerEntry],
        clips: &mut (Option<LayerClip>, Option<LayerClip>),
    ) -> Result<Option<String>, String> {
        let set = &self.project.texture_sets[self.active_set];
        let set_id = set.id;
        const NOTHING: &str = "Nothing has been copied yet.";
        match act {
            LayerAct::Select(id) => {
                if set.layer(id).is_some() {
                    self.active_layer = Some(id);
                    self.active_effect = None;
                    self.also_selected = (None, Vec::new());
                }
            }
            LayerAct::SelectAlso(id) => self.toggle_selected(id),
            LayerAct::SelectTo(id) => self.select_to(id, rows),
            LayerAct::SelectMask(id) => {
                if self.active_layer != Some(id) {
                    self.also_selected = (None, Vec::new());
                }
                self.active_layer = Some(id);
                // The topmost paint effect, so the brush paints the mask right away.
                self.active_effect = set
                    .layer(id)
                    .and_then(|l| l.mask.as_ref())
                    .and_then(|m| {
                        m.effects
                            .iter()
                            .rev()
                            .find(|e| matches!(e.kind, MaskEffectKind::Paint { .. }))
                            .or(m.effects.last())
                    })
                    .map(|e| e.id);
            }
            LayerAct::ToggleVisible(id) => {
                let show = set.layer(id).is_some_and(|l| !l.props.visible);
                let meant = self.meant(id);
                self.edit_layers("Toggle visibility", &meant, false, |p| p.visible = show)?;
            }
            LayerAct::Solo(id) => {
                let meant = self.meant(id);
                self.toggle_solo(&meant);
            }
            LayerAct::ToggleLock(id) => {
                let lock = set.layer(id).is_some_and(|l| !l.props.locked);
                let label = if lock { "Lock" } else { "Unlock" };
                let meant = self.meant(id);
                self.edit_layers(label, &meant, false, |p| p.locked = lock)?;
            }
            LayerAct::Color(id, color) => {
                let meant = self.meant(id);
                self.edit_layers("Layer color", &meant, false, |p| p.color = color)?;
            }
            LayerAct::Rename(id, name) => {
                let unchanged = set.layer(id).is_some_and(|l| l.props.name == name.trim());
                if !unchanged && !name.trim().is_empty() {
                    self.rename_layer(id, name.trim())?;
                }
            }
            LayerAct::Copy(id) => clips.0 = Some(self.copy_layers(&self.meant(id))?),
            LayerAct::Cut(id) => {
                let meant = self.meant(id);
                let clip = self.copy_layers(&meant)?;
                self.delete_layers(&meant)?;
                clips.0 = Some(clip);
            }
            LayerAct::Paste(id) => {
                let clip = clips.0.as_ref().ok_or(NOTHING)?;
                self.active_layer = Some(id);
                return Ok(self.paste_layers(clip)?.1);
            }
            LayerAct::PasteLinked(id) => {
                let clip = clips.0.as_ref().ok_or(NOTHING)?;
                self.active_layer = Some(id);
                self.paste_linked(clip)?;
            }
            LayerAct::CopyMask(id) => clips.1 = Some(self.copy_mask(id)?),
            LayerAct::PasteMask(id) => {
                let clip = clips.1.as_ref().ok_or("No mask has been copied yet.")?;
                let meant = self.meant(id);
                return self.paste_mask(clip, &meant);
            }
            LayerAct::Link(id, to) => {
                let meant = self.meant(id);
                if let Some(to) = to.filter(|&t| t != self.active_set) {
                    self.select_set(to);
                } else {
                    let top = meant.last().copied().unwrap_or(id);
                    self.active_layer = Some(top);
                }
                self.link_layers(set_id, &meant)?;
            }
            LayerAct::Unlink(id) => self.unlink(id)?,
            LayerAct::SelectOriginal(id) => self.select_original(id)?,
            LayerAct::Duplicate(id) => self.duplicate_layers(&self.meant(id))?,
            LayerAct::Group(id) => {
                self.group_layers(&self.meant(id))?;
            }
            LayerAct::Ungroup(id) => self.ungroup(id)?,
            LayerAct::Delete(id) => self.delete_layers(&self.meant(id))?,
            LayerAct::AddMask(id, base) => {
                // A new mask starts with a paint effect so it can be painted immediately.
                let effect = self.new_id();
                let mask = Mask {
                    effects: vec![MaskEffect::paint(effect)],
                    ..Mask::new(base)
                };
                self.set_mask(id, Some(mask), "Add mask", false)?;
                self.active_layer = Some(id);
                self.active_effect = Some(effect);
            }
            LayerAct::SmartMask(id, i) => {
                if let Some(smart) = crate::library::smart_masks().get(i) {
                    let mask = (smart.build)(&mut self.project);
                    self.set_mask(id, Some(mask), "Apply smart mask", false)?;
                    self.active_layer = Some(id);
                }
            }
            LayerAct::RemoveMask(id) => self.set_mask(id, None, "Remove mask", false)?,
            LayerAct::Drop {
                layer,
                target,
                zone,
            } => {
                let meant = self.meant(layer);
                if let [layer] = meant.as_slice() {
                    let to = drop_destination(set_of(self), rows, *layer, target, zone);
                    if let Some((parent, to_index)) = to {
                        let layer = *layer;
                        let cmd = cadmium_document::Command::MoveLayer {
                            set: set_id,
                            layer,
                            parent,
                            to_index,
                        };
                        self.execute("Move layer", cmd)?;
                    }
                } else {
                    let (parent, index) = drop_place(set_of(self), rows, target, zone);
                    self.move_layers(&meant, parent, index)?;
                }
            }
            // (These read the graphics card: see `Session::layer_act`.)
            LayerAct::Flatten(_) | LayerAct::Export(_) => {}
        }
        Ok(None)
    }
}

fn set_of(ws: &Workspace) -> &TextureSet {
    &ws.project.texture_sets[ws.active_set]
}

impl Session {
    /// Applies a layer list command to the active Texture Set (undoable where it edits).
    pub fn layer_act(&mut self, act: LayerAct, rows: &[LayerEntry]) {
        let Some(ws) = &mut self.ws else { return };
        let copied = matches!(
            act,
            LayerAct::Copy(_) | LayerAct::Cut(_) | LayerAct::CopyMask(_)
        );
        let result = match act {
            LayerAct::Flatten(id) => {
                let meant = ws.meant(id);
                self.start_flatten(&meant).map(|()| None)
            }
            LayerAct::Export(id) => {
                let meant = ws.meant(id);
                self.export_layers_dialog(&meant).map(|()| None)
            }
            act => ws.layer_command(act, rows, &mut self.layer_clips),
        };
        match result {
            Err(e) => self.notify(Level::Error, e),
            Ok(Some(note)) => self.notify(Level::Info, note),
            Ok(None) if copied => {
                self.clipboard_generation += 1;
            }
            Ok(None) => {}
        }
    }

    /// Runs one of the keyboard's actions on the selected layers.
    pub(crate) fn layers_action(&mut self, action: crate::keymap::Action) {
        use crate::keymap::Action;
        let Some(id) = self.ws.as_ref().and_then(|ws| ws.active_layer) else {
            // (An empty Texture Set can still be pasted into.)
            let linked = action == Action::PasteLinked;
            if let (Action::PasteLayers | Action::PasteLinked, Some(ws)) = (action, &mut self.ws)
                && let Some(clip) = &self.layer_clips.0
            {
                let done = if linked {
                    ws.paste_linked(clip).map(|_| None)
                } else {
                    ws.paste_layers(clip).map(|(_, note)| note)
                };
                match done {
                    Err(e) => self.notify(Level::Error, e),
                    Ok(Some(note)) => self.notify(Level::Info, note),
                    Ok(None) => {}
                }
            }
            return;
        };
        let act = match action {
            Action::CopyLayers => LayerAct::Copy(id),
            Action::CutLayers => LayerAct::Cut(id),
            Action::PasteLayers => LayerAct::Paste(id),
            Action::PasteLinked => LayerAct::PasteLinked(id),
            Action::DuplicateLayers => LayerAct::Duplicate(id),
            Action::DeleteLayers => LayerAct::Delete(id),
            Action::GroupLayers => LayerAct::Group(id),
            Action::SoloLayers => LayerAct::Solo(id),
            Action::LockLayers => LayerAct::ToggleLock(id),
            Action::FlattenLayers => LayerAct::Flatten(id),
            _ => return,
        };
        self.layer_act(act, &[]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session_with_layers() -> (Session, Vec<LayerId>) {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws =
            Some(crate::workspace::Workspace::new_project("fixture:cube", 64).expect("workspace"));
        let ws = s.ws.as_mut().expect("workspace");
        // Bottom to top: a, b, group g.
        ws.add_layer(false).expect("a");
        ws.add_layer(false).expect("b");
        ws.add_group().expect("g");
        let set = &ws.project.texture_sets[ws.active_set];
        let ids = set.layers.iter().map(|l| l.id).collect();
        (s, ids)
    }

    fn set(s: &Session) -> &TextureSet {
        let ws = s.ws.as_ref().expect("workspace");
        &ws.project.texture_sets[ws.active_set]
    }

    #[test]
    fn rows_fold_collapsed_groups() {
        let (mut s, ids) = session_with_layers();
        let g = *ids.last().expect("group");
        s.layer_act(
            LayerAct::Drop {
                layer: ids[0],
                target: 0,
                zone: DropZone::Into,
            },
            &rows(set(&s), &HashSet::new()),
        );
        let open = rows(set(&s), &HashSet::new());
        assert_eq!(open.len(), ids.len());
        assert_eq!(open[0].id, g);
        assert_eq!(open[1].parent, Some(g));
        assert_eq!(open[1].depth, 1);
        let folded = rows(set(&s), &HashSet::from([g]));
        assert_eq!(folded.len(), ids.len() - 1);
        assert!(folded[0].collapsed);
    }

    #[test]
    fn drops_move_layers_and_undo() {
        let (mut s, ids) = session_with_layers();
        let top = |s: &Session| set(s).layers.last().map(|l| l.id);
        let r = rows(set(&s), &HashSet::new());
        let bottom = ids[0];
        // Bottom layer above the top row.
        s.layer_act(
            LayerAct::Drop {
                layer: bottom,
                target: 0,
                zone: DropZone::Above,
            },
            &r,
        );
        assert_eq!(top(&s), Some(bottom));
        s.undo(false);
        assert_eq!(set(&s).layers[0].id, bottom);
        // Dropping a layer just below itself changes nothing.
        let r = rows(set(&s), &HashSet::new());
        let last = r.len() - 1;
        assert_eq!(
            drop_destination(set(&s), &r, r[last].id, last, DropZone::Below),
            None
        );
        // A group cannot go into itself.
        let g = r[0].id;
        assert_eq!(drop_destination(set(&s), &r, g, 0, DropZone::Into), None);
        // To the bottom.
        let r = rows(set(&s), &HashSet::new());
        s.layer_act(
            LayerAct::Drop {
                layer: g,
                target: r.len(),
                zone: DropZone::Bottom,
            },
            &r,
        );
        assert_eq!(set(&s).layers[0].id, g);
    }

    /// Just below an open group's row is the top of the group; below a folded (or empty)
    /// group's row is below the group.
    #[test]
    fn dropping_below_an_open_group_goes_to_its_top() {
        let (mut s, ids) = session_with_layers();
        let (a, b, g) = (ids[0], ids[1], *ids.last().expect("group"));
        // Rows, top first: g, ..., b, a. Put a into the group.
        let r = rows(set(&s), &HashSet::new());
        s.layer_act(
            LayerAct::Drop {
                layer: a,
                target: 0,
                zone: DropZone::Into,
            },
            &r,
        );
        // Rows: g, (a), b. b dropped just below g's row lands above a, inside g.
        let r = rows(set(&s), &HashSet::new());
        assert_eq!(
            drop_destination(set(&s), &r, b, 0, DropZone::Below),
            Some((Some(g), 1))
        );
        // With g folded its row stands for the whole group: below it is below the group, in
        // the list the group is in.
        let folded = rows(set(&s), &HashSet::from([g]));
        let below = drop_destination(set(&s), &folded, b, 0, DropZone::Below);
        assert!(matches!(below, Some((None, _))), "{below:?}");
        s.layer_act(
            LayerAct::Drop {
                layer: b,
                target: 0,
                zone: DropZone::Below,
            },
            &r,
        );
        let children: Vec<LayerId> = set(&s)
            .children(Some(g))
            .expect("group")
            .iter()
            .map(|l| l.id)
            .collect();
        assert_eq!(children, [a, b], "bottom first: b is on top");
        // A group never goes into itself this way either.
        let r = rows(set(&s), &HashSet::new());
        assert_eq!(drop_destination(set(&s), &r, g, 0, DropZone::Below), None);
    }

    /// Layers that were selected together are not again because one of them becomes the active one.
    #[test]
    fn a_masks_layer_is_selected_alone() {
        let (mut s, ids) = session_with_layers();
        let (a, b, c) = (ids[0], ids[1], ids[2]);
        let r = rows(set(&s), &HashSet::new());
        let all = |s: &Session| s.ws.as_ref().expect("ws").all_selected();
        s.layer_act(LayerAct::Select(a), &r);
        s.layer_act(LayerAct::SelectAlso(b), &r);
        assert_eq!(all(&s).len(), 2);
        let active = s.ws.as_ref().and_then(|w| w.active_layer).expect("one");
        s.layer_act(LayerAct::SelectMask(active), &r);
        assert_eq!(all(&s).len(), 2, "its own mask changes nothing");
        s.layer_act(LayerAct::SelectMask(c), &r);
        assert_eq!(all(&s), [c]);
        s.layer_act(LayerAct::SelectMask(active), &r);
        assert_eq!(all(&s), [active]);
    }

    #[test]
    fn menu_commands_edit_the_layer() {
        let (mut s, ids) = session_with_layers();
        let a = ids[0];
        s.layer_act(LayerAct::Rename(a, "  Rust  ".into()), &[]);
        assert_eq!(
            set(&s).layer(a).map(|l| l.props.name.as_str()),
            Some("Rust")
        );
        s.layer_act(LayerAct::AddMask(a, MaskBase::Black), &[]);
        assert!(set(&s).layer(a).is_some_and(|l| l.mask.is_some()));
        let ws = s.ws.as_ref().expect("workspace");
        assert_eq!(ws.active_layer, Some(a));
        assert!(ws.active_effect.is_some());
        s.layer_act(LayerAct::Select(a), &[]);
        assert!(s.ws.as_ref().is_some_and(|w| w.active_effect.is_none()));
        s.layer_act(LayerAct::SelectMask(a), &[]);
        assert!(s.ws.as_ref().is_some_and(|w| w.active_effect.is_some()));
        s.layer_act(LayerAct::RemoveMask(a), &[]);
        assert!(set(&s).layer(a).is_some_and(|l| l.mask.is_none()));
        s.layer_act(LayerAct::SmartMask(a, 0), &[]);
        assert!(set(&s).layer(a).is_some_and(|l| l.mask.is_some()));
        s.layer_act(LayerAct::ToggleVisible(a), &[]);
        assert!(set(&s).layer(a).is_some_and(|l| !l.props.visible));
        let before = set(&s).layers.len();
        s.layer_act(LayerAct::Duplicate(a), &[]);
        assert_eq!(set(&s).layers.len(), before + 1);
        s.layer_act(LayerAct::Delete(a), &[]);
        assert!(set(&s).layer(a).is_none());
    }
}
