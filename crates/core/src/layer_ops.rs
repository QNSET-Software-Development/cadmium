//! What is done to layers as a whole, one or several at once: selecting, deleting, duplicating,
//! grouping, moving, copying and pasting them (into other Texture Sets and projects too), linked
//! copies, locks, and showing some of them alone.

use crate::graphs::images_with;
use crate::library::portable_layer;
use crate::workspace::{Workspace, locked, reassign_ids};
use cadmium_document::{
    ChannelMix, Command, Layer, LayerContent, LayerId, LayerParts, LayerProps, Resource,
    TextureSet, TextureSetId,
};
use cadmium_material::Channel;
use std::collections::{HashMap, HashSet};

/// Layers that were copied, to be pasted: into any Texture Set, and into other projects.
#[derive(Debug, Clone)]
pub struct LayerClip {
    project: uuid::Uuid,
    set: TextureSetId,
    /// The mesh they were painted on (its file and what was in it).
    mesh: (std::path::PathBuf, String),
    /// Bottom to top, as they are, and with linked copies standing as what they are of.
    layers: Vec<Layer>,
    whole: Vec<Layer>,
    /// The images they use, and the graphs (each after those in it).
    images: Vec<Resource>,
    graphs: Vec<cadmium_graph::Graph>,
    /// What the project's own channels among theirs are called.
    channel_names: crate::channels::ChannelNames,
}

impl LayerClip {
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// What was copied, in words.
    pub fn label(&self) -> String {
        match self.layers.as_slice() {
            [one] => format!("\u{201c}{}\u{201d}", one.props.name),
            all => format!("{} layers", all.len()),
        }
    }
}

/// The identifiers of `layer` and every layer in it.
fn ids_in(layer: &Layer, out: &mut HashSet<LayerId>) {
    out.insert(layer.id);
    if let LayerContent::Group { children } = &layer.content {
        children.iter().for_each(|c| ids_in(c, out));
    }
}

/// Forgets which parts of the model `layer` and the layers in it are limited to: another Texture
/// Set has others.
fn drop_parts(layer: &mut Layer) {
    layer.parts = None;
    if let LayerContent::Group { children } = &mut layer.content {
        children.iter_mut().for_each(drop_parts);
    }
}

/// A locked layer in `layer` (or itself).
fn locked_in(layer: &Layer) -> Option<&Layer> {
    if layer.props.locked {
        return Some(layer);
    }
    match &layer.content {
        LayerContent::Group { children } => children.iter().find_map(locked_in),
        _ => None,
    }
}

/// Makes `mix` how `props` treats `channel`; what is as the layer treats every channel is not kept.
pub fn set_channel_mix(props: &mut LayerProps, channel: Channel, mix: ChannelMix) {
    if mix == ChannelMix::default() {
        props.channels.remove(&channel);
    } else {
        props.channels.insert(channel, mix);
    }
}

/// Where layers are, by their identifiers only: to work out moves before making them.
struct Places(HashMap<Option<LayerId>, Vec<LayerId>>);

impl Places {
    fn of(set: &TextureSet) -> Places {
        fn go(layers: &[Layer], parent: Option<LayerId>, out: &mut Places) {
            out.0.insert(parent, layers.iter().map(|l| l.id).collect());
            for l in layers {
                if let LayerContent::Group { children } = &l.content {
                    go(children, Some(l.id), out);
                }
            }
        }
        let mut out = Places(HashMap::new());
        go(&set.layers, None, &mut out);
        out
    }

    fn take(&mut self, layer: LayerId) {
        self.0.values_mut().for_each(|l| l.retain(|&i| i != layer));
    }
}

impl Workspace {
    pub(crate) fn set(&self) -> &TextureSet {
        &self.project.texture_sets[self.active_set]
    }

    /// The commands that `cmd` comes to may not change a locked layer (or one in a locked group),
    /// but for whether it is shown, its lock and its colour. (Undoing and redoing do not ask.)
    pub(crate) fn check_locks(&self, cmd: &Command) -> Result<(), String> {
        let free = |set: TextureSetId, layer: LayerId| {
            let found = self.project.texture_set(set).and_then(|s| s.lock_on(layer));
            found.map_or(Ok(()), |l| Err(locked(l)))
        };
        match cmd {
            Command::AddStroke { set, layer, .. }
            | Command::RemoveLastStroke { set, layer, .. }
            | Command::ReplaceStroke { set, layer, .. }
            | Command::InsertStroke { set, layer, .. }
            | Command::SetLayerContent { set, layer, .. }
            | Command::SetLayerMask { set, layer, .. }
            | Command::SetLayerParts { set, layer, .. }
            | Command::SetLayerTiled { set, layer, .. } => free(*set, *layer),
            Command::RemoveLayer { set, layer } => {
                free(*set, *layer)?;
                let found = self.project.texture_set(*set).and_then(|s| s.layer(*layer));
                found.and_then(locked_in).map_or(Ok(()), |l| Err(locked(l)))
            }
            Command::MoveLayer {
                set, layer, parent, ..
            } => {
                free(*set, *layer)?;
                parent.map_or(Ok(()), |p| free(*set, p))
            }
            Command::InsertLayer { set, parent, .. } => parent.map_or(Ok(()), |p| free(*set, p)),
            Command::SetLayerProps { set, layer, props } => {
                let set = self.project.texture_set(*set);
                let Some(l) = set.and_then(|s| s.layer(*layer)) else {
                    return Ok(());
                };
                let same = LayerProps {
                    visible: l.props.visible,
                    locked: l.props.locked,
                    color: l.props.color,
                    ..props.clone()
                };
                match set.and_then(|s| s.lock_on(*layer)) {
                    Some(on) if same != l.props => Err(locked(on)),
                    _ => Ok(()),
                }
            }
            Command::Batch(commands) => commands.iter().try_for_each(|c| self.check_locks(c)),
            _ => Ok(()),
        }
    }

    // ----- Selecting ----------------------------------------------------------------------------

    /// Whether `layer` is one of the selected layers.
    pub fn is_selected(&self, layer: LayerId) -> bool {
        self.active_layer == Some(layer)
            || (self.also_selected.0 == self.active_layer && self.also_selected.1.contains(&layer))
    }

    /// Makes `active` the selected layer, and `others` selected with it.
    pub fn select_layers(&mut self, active: LayerId, others: impl IntoIterator<Item = LayerId>) {
        if self.active_layer != Some(active) {
            self.active_layer = Some(active);
            self.active_effect = None;
        }
        let others = others.into_iter().filter(|&l| l != active).collect();
        self.also_selected = (Some(active), others);
    }

    /// Adds `layer` to the selected ones, or takes it out.
    pub fn toggle_selected(&mut self, layer: LayerId) {
        let mut all = self.all_selected();
        if let Some(k) = all.iter().position(|&l| l == layer) {
            // (One layer always stays selected.)
            all.remove(k);
            let next = self.active_layer.filter(|&a| a != layer);
            if let Some(active) = next.or(all.last().copied()) {
                self.select_layers(active, all);
            }
        } else {
            self.select_layers(layer, all);
        }
    }

    /// Every selected layer, in the order of the stack.
    pub(crate) fn all_selected(&self) -> Vec<LayerId> {
        let mut out = Vec::new();
        self.set().walk(&mut |l, _| {
            if self.is_selected(l.id) {
                out.push(l.id);
            }
        });
        out
    }

    /// Selects what was selected, as far as it is still there.
    pub(crate) fn select_again(
        &mut self,
        set: usize,
        layer: Option<LayerId>,
        effect: Option<LayerId>,
        others: &[LayerId],
    ) {
        if set >= self.project.texture_sets.len() {
            return;
        }
        let there = |l: &LayerId| self.project.texture_sets[set].layer(*l).is_some();
        let layer = layer.filter(there);
        let others: Vec<LayerId> = others.iter().copied().filter(there).collect();
        if self.active_set != set {
            self.select_set(set);
        }
        if let Some(layer) = layer {
            self.select_layers(layer, others);
            let mask = self.project.texture_sets[set].layer(layer);
            let mask = mask.and_then(|l| l.mask.as_ref());
            self.active_effect = effect.filter(|e| mask.is_some_and(|m| m.effect(*e).is_some()));
        }
    }

    /// The selected layers, bottom to top. Those in a selected group come with it.
    pub fn selected_layers(&self) -> Vec<LayerId> {
        self.outermost(&self.all_selected())
    }

    /// `layers` in the order of the stack, each once, without those in others of them.
    pub(crate) fn outermost(&self, layers: &[LayerId]) -> Vec<LayerId> {
        fn go(list: &[Layer], wanted: &[LayerId], out: &mut Vec<LayerId>) {
            for l in list {
                if wanted.contains(&l.id) {
                    out.push(l.id);
                } else if let LayerContent::Group { children } = &l.content {
                    go(children, wanted, out);
                }
            }
        }
        let mut out = Vec::new();
        go(&self.set().layers, layers, &mut out);
        out
    }

    // ----- Showing alone ------------------------------------------------------------------------

    /// The layers of Texture Set `set` shown alone (none: all are shown).
    pub fn solo_in(&self, set: usize) -> &[LayerId] {
        match &self.solo {
            Some((s, layers)) if *s == set => layers,
            _ => &[],
        }
    }

    /// Shows only `layers` of the active Texture Set (and what is in them), or all of them again
    /// when they are shown alone already. Exports and the project do not know of it.
    pub fn toggle_solo(&mut self, layers: &[LayerId]) {
        let layers = self.outermost(layers);
        let same = self.solo_in(self.active_set) == layers;
        self.set_solo((!same && !layers.is_empty()).then_some(layers));
    }

    pub fn set_solo(&mut self, layers: Option<Vec<LayerId>>) {
        let before = self.solo.take();
        self.solo = layers.map(|l| (self.active_set, l));
        if before == self.solo {
            return;
        }
        // (The views and thumbnails are drawn again when this counts up.)
        self.revision += 1;
        let sets = [before, self.solo.clone()];
        for (set, _) in sets.into_iter().flatten() {
            self.recomposite(set);
        }
    }

    /// Layers shown alone that are gone are not waited for.
    pub(crate) fn check_solo(&mut self) {
        let Some((set, layers)) = &self.solo else {
            return;
        };
        let there = self.project.texture_sets.get(*set);
        if !layers
            .iter()
            .any(|&l| there.is_some_and(|s| s.layer(l).is_some()))
        {
            self.set_solo(None);
        }
    }

    // ----- Changing -----------------------------------------------------------------------------

    /// Changes attributes of `layers`, as one step to undo (`merge`: part of a continuous edit).
    pub fn edit_layers(
        &mut self,
        label: &str,
        layers: &[LayerId],
        merge: bool,
        change: impl Fn(&mut LayerProps),
    ) -> Result<(), String> {
        let set = self.set();
        let mut commands = Vec::new();
        for &id in layers {
            let Some(l) = set.layer(id) else { continue };
            let mut props = l.props.clone();
            change(&mut props);
            if props != l.props {
                commands.push(Command::SetLayerProps {
                    set: set.id,
                    layer: id,
                    props,
                });
            }
        }
        let cmd = match commands.len() {
            0 => return Ok(()),
            1 => commands.remove(0),
            _ => Command::Batch(commands),
        };
        if merge {
            self.execute_merging(label, cmd)
        } else {
            self.execute(label, cmd)
        }
    }

    /// Limits `layers` to parts of the model.
    pub fn set_layer_parts(
        &mut self,
        layer: LayerId,
        parts: Option<LayerParts>,
    ) -> Result<(), String> {
        let l = self.set().layer(layer).ok_or("layer not found")?;
        let parts = parts.filter(|p| !p.is_empty());
        if l.parts == parts {
            return Ok(());
        }
        let set = self.set().id;
        self.execute(
            "Limit to parts",
            Command::SetLayerParts { set, layer, parts },
        )
    }

    /// Deletes `layers`. Linked copies of them (and of layers in them) that stay do not lose what
    /// they show: the first becomes a layer of its own, and the others copies of it.
    pub fn delete_layers(&mut self, layers: &[LayerId]) -> Result<(), String> {
        let layers = self.outermost(layers);
        let set = self.set();
        let set_id = set.id;
        let mut gone = HashSet::new();
        for l in layers.iter().filter_map(|&l| set.layer(l)) {
            ids_in(l, &mut gone);
        }
        let mut commands = Vec::new();
        let mut sources: Vec<LayerId> = gone.iter().copied().collect();
        sources.sort_unstable();
        for source in sources {
            let mut copies = self.project.links_to(source);
            copies.retain(|(_, id)| !gone.contains(id));
            // (One that shows the original's mask can stand in for it.)
            let plain = |&(set, id): &(TextureSetId, LayerId)| {
                let l = self.project.texture_set(set).and_then(|s| s.layer(id));
                l.is_some_and(|l| l.mask.is_none())
            };
            let Some(first) = copies.iter().position(plain).or(Some(0)) else {
                continue;
            };
            if copies.is_empty() {
                continue;
            }
            let heir = copies.remove(first);
            commands.extend(self.unlinking(heir.0, heir.1)?);
            for (set, layer) in copies {
                commands.push(Command::SetLayerContent {
                    set,
                    layer,
                    content: LayerContent::Linked {
                        set: heir.0,
                        layer: heir.1,
                    },
                });
            }
        }
        commands.extend(
            layers
                .iter()
                .map(|&layer| Command::RemoveLayer { set: set_id, layer }),
        );
        match (layers.len(), commands.len()) {
            (0, _) => Ok(()),
            (1, 1) => self.execute("Delete layer", commands.remove(0)),
            (1, _) => self.execute("Delete layer", Command::Batch(commands)),
            (n, _) => self.execute(&format!("Delete {n} layers"), Command::Batch(commands)),
        }
    }

    /// The commands that make linked copy `layer` of `set` a layer of its own, as it is now.
    fn unlinking(&mut self, set: TextureSetId, layer: LayerId) -> Result<[Command; 2], String> {
        let there = self.project.texture_set(set).ok_or("no such Texture Set")?;
        let (parent, index) = there.locate(layer).ok_or("layer not found")?;
        let mut whole = there.layer(layer).ok_or("layer not found")?.clone();
        self.project.resolve(&mut whole, 0);
        reassign_ids(&mut whole, &mut self.project);
        whole.id = layer;
        Ok([
            Command::RemoveLayer { set, layer },
            Command::InsertLayer {
                set,
                parent,
                index,
                layer: whole,
            },
        ])
    }

    /// Makes linked copy `layer` a layer of its own: it no longer follows the original.
    pub fn unlink(&mut self, layer: LayerId) -> Result<(), String> {
        let l = self.set().layer(layer).ok_or("layer not found")?;
        if l.link().is_none() {
            return Err(format!(
                "\u{201c}{}\u{201d} is not a linked copy.",
                l.props.name
            ));
        }
        let set = self.set().id;
        let commands = self.unlinking(set, layer)?;
        self.execute("Unlink layer", Command::Batch(commands.to_vec()))
    }

    /// Selects what linked copy `layer` is a copy of, in whichever Texture Set it is.
    pub fn select_original(&mut self, layer: LayerId) -> Result<(), String> {
        let l = self.set().layer(layer).ok_or("layer not found")?;
        let (set, of) = l
            .link()
            .ok_or_else(|| format!("\u{201c}{}\u{201d} is not a linked copy.", l.props.name))?;
        let gone = "Its original is no longer there.";
        let set = self.project.texture_sets.iter().position(|s| s.id == set);
        let set = set.ok_or(gone)?;
        if self.project.texture_sets[set].layer(of).is_none() {
            return Err(gone.into());
        }
        self.select_set(set);
        self.select_layers(of, []);
        Ok(())
    }

    /// Duplicates `layers` just above the topmost of them, with fresh identifiers.
    pub fn duplicate_layers(&mut self, layers: &[LayerId]) -> Result<(), String> {
        let layers = self.outermost(layers);
        let set = self.set();
        let copies: Vec<Layer> = layers
            .iter()
            .filter_map(|&l| set.layer(l).cloned())
            .map(|mut l| {
                l.props.name = format!("{} copy", l.props.name);
                l.props.locked = false;
                l
            })
            .collect();
        let above = layers.last().copied().ok_or("no layer is selected")?;
        let (parent, index) = set.locate(above).ok_or("layer not found")?;
        let label = match copies.len() {
            1 => "Duplicate layer".to_owned(),
            n => format!("Duplicate {n} layers"),
        };
        self.insert_layers(&label, Vec::new(), copies, parent, index + 1)
            .map(|_| ())
    }

    /// Inserts copies of `layers` (bottom to top) at `index` of `parent`, with fresh identifiers,
    /// and selects them. `before` puts what they use in the project, in the same undo step.
    fn insert_layers(
        &mut self,
        label: &str,
        before: Vec<Command>,
        mut layers: Vec<Layer>,
        parent: Option<LayerId>,
        index: usize,
    ) -> Result<Vec<LayerId>, String> {
        let set = self.set().id;
        // (Together, so that copies and anchors among them stay among them.)
        let mut holder = Layer::group(LayerId(0), "", std::mem::take(&mut layers));
        reassign_ids(&mut holder, &mut self.project);
        let LayerContent::Group { children } = holder.content else {
            return Err("nothing to insert".into());
        };
        let children: Vec<Layer> = children
            .into_iter()
            .map(|l| self.with_real_sizes(l))
            .collect();
        let ids: Vec<LayerId> = children.iter().map(|l| l.id).collect();
        let insert = children
            .into_iter()
            .enumerate()
            .map(|(k, layer)| Command::InsertLayer {
                set,
                parent,
                index: index + k,
                layer,
            });
        let mut commands: Vec<Command> = before.into_iter().chain(insert).collect();
        match commands.len() {
            0 => return Err("nothing to insert".into()),
            1 => self.execute(label, commands.remove(0))?,
            _ => self.execute(label, Command::Batch(commands))?,
        }
        if let Some((&top, rest)) = ids.split_last() {
            self.select_layers(top, rest.iter().copied());
            self.active_effect = None;
        }
        Ok(ids)
    }

    /// Puts `layers` into a new group where the topmost of them was.
    pub fn group_layers(&mut self, layers: &[LayerId]) -> Result<LayerId, String> {
        let layers = self.outermost(layers);
        let top = layers.last().copied().ok_or("no layer is selected")?;
        let group = LayerId(self.project.allocate_id());
        let set = self.set();
        let (parent, index) = set.locate(top).ok_or("layer not found")?;
        let set = set.id;
        let mut commands = vec![Command::InsertLayer {
            set,
            parent,
            index: index + 1,
            layer: Layer::group(group, "Group", Vec::new()),
        }];
        commands.extend(
            layers
                .iter()
                .enumerate()
                .map(|(to_index, &layer)| Command::MoveLayer {
                    set,
                    layer,
                    parent: Some(group),
                    to_index,
                }),
        );
        let label = match layers.len() {
            1 => "Group layer".to_owned(),
            n => format!("Group {n} layers"),
        };
        self.execute(&label, Command::Batch(commands))?;
        self.select_layers(group, []);
        self.active_effect = None;
        Ok(group)
    }

    /// Moves `layers` into the list of `parent`, to lie just below the layer that is at `index`
    /// there now (at the end of the list: on top), in the order they have.
    pub fn move_layers(
        &mut self,
        layers: &[LayerId],
        parent: Option<LayerId>,
        index: usize,
    ) -> Result<(), String> {
        let layers = self.outermost(layers);
        let set = self.set();
        if let Some(p) = parent
            && layers.iter().any(|&l| set.is_within(p, l))
        {
            return Err("a group cannot be moved into itself".into());
        }
        let mut places = Places::of(set);
        let list = places.0.get(&parent).ok_or("that is not a group")?;
        // The nearest layer above that place that is not itself moved.
        let next = list
            .iter()
            .skip(index)
            .find(|l| !layers.contains(l))
            .copied();
        let before = places.0.clone();
        let mut commands = Vec::new();
        for &layer in &layers {
            places.take(layer);
            let list = places.0.entry(parent).or_default();
            let to_index = next
                .and_then(|n| list.iter().position(|&l| l == n))
                .unwrap_or(list.len());
            list.insert(to_index, layer);
            commands.push(Command::MoveLayer {
                set: set.id,
                layer,
                parent,
                to_index,
            });
        }
        if places.0 == before {
            return Ok(());
        }
        match commands.len() {
            1 => self.execute("Move layer", commands.remove(0)),
            n => self.execute(&format!("Move {n} layers"), Command::Batch(commands)),
        }
    }

    // ----- Copying ------------------------------------------------------------------------------

    /// Takes copies of `layers`, to paste.
    pub fn copy_layers(&self, layers: &[LayerId]) -> Result<LayerClip, String> {
        let layers = self.outermost(layers);
        let set = self.set();
        let layers: Vec<Layer> = layers
            .iter()
            .filter_map(|&l| set.layer(l).cloned())
            .collect();
        if layers.is_empty() {
            return Err("No layer is selected.".into());
        }
        if let Some(guide) = layers.iter().find(|l| l.guide) {
            return Err(format!(
                "\u{201c}{}\u{201d} belongs to its Texture Set.",
                guide.props.name
            ));
        }
        let mut whole = layers.clone();
        let mut used = HashSet::new();
        let mut graphs: Vec<cadmium_graph::Graph> = Vec::new();
        for l in &mut whole {
            self.project.resolve(l, 0);
            for g in crate::graphs::used_by(&self.project, l) {
                if !graphs.iter().any(|h| h.id == g.id) {
                    graphs.push(g);
                }
            }
            images_with(l, &graphs, &mut used);
        }
        let resources = self.project.resources.iter();
        Ok(LayerClip {
            project: self.project.id,
            set: set.id,
            mesh: self.mesh_key(),
            layers,
            channel_names: crate::channels::names_for(&self.project, &whole, &graphs),
            whole,
            graphs,
            images: resources
                .filter(|r| used.contains(&r.id))
                .cloned()
                .collect(),
        })
    }

    fn mesh_key(&self) -> (std::path::PathBuf, String) {
        let mesh = &self.project.mesh;
        (mesh.path.clone(), mesh.sha256.clone())
    }

    /// `mask` (of `layer`) as a copy: on a layer that holds nothing else.
    pub(crate) fn clip_of_mask(
        &self,
        layer: LayerId,
        mask: cadmium_document::Mask,
    ) -> Result<LayerClip, String> {
        let mut holder = Layer::fill(layer, "Mask", Default::default());
        holder.mask = Some(mask);
        holder.for_each_graph_mut(&mut |g| g.flat = None);
        let mut used = HashSet::new();
        let graphs = crate::graphs::used_by(&self.project, &holder);
        images_with(&holder, &graphs, &mut used);
        let resources = self.project.resources.iter();
        Ok(LayerClip {
            project: self.project.id,
            set: self.set().id,
            mesh: self.mesh_key(),
            layers: vec![holder.clone()],
            channel_names: crate::channels::names_for(
                &self.project,
                std::slice::from_ref(&holder),
                &graphs,
            ),
            whole: vec![holder],
            graphs,
            images: resources
                .filter(|r| used.contains(&r.id))
                .cloned()
                .collect(),
        })
    }

    /// Pastes copied layers above the selected one. In another project their strokes come along
    /// only if it is of the same mesh. Returns the new layers, and what there is to say of it.
    pub fn paste_layers(
        &mut self,
        clip: &LayerClip,
    ) -> Result<(Vec<LayerId>, Option<String>), String> {
        let (layers, before, note) = self.arriving(clip)?;
        let (parent, index) = self.place_above_active();
        let label = match layers.len() {
            1 => "Paste layer".to_owned(),
            n => format!("Paste {n} layers"),
        };
        let ids = self.insert_layers(&label, before, layers, parent, index)?;
        Ok((ids, note))
    }

    /// Copied layers as they come to be here, what brings the images and graphs they use that are
    /// not here yet, and what there is to say of it.
    #[allow(clippy::type_complexity)]
    pub(crate) fn arriving(
        &mut self,
        clip: &LayerClip,
    ) -> Result<(Vec<Layer>, Vec<Command>, Option<String>), String> {
        let here = clip.project == self.project.id;
        let mut note = None;
        let mut layers = clip.layers.clone();
        if !here {
            layers = clip.whole.clone();
            let mesh = self.mesh_key();
            let same = if clip.mesh.1.is_empty() {
                clip.mesh.0 == mesh.0
            } else {
                clip.mesh.1 == mesh.1
            };
            if !same {
                let strokes = |l: &Layer| {
                    let mut n = 0;
                    l.each_stroke(&mut |_| n += 1);
                    n
                };
                let painted = layers.iter().any(|l| strokes(l) > 0 || l.is_group());
                layers = layers.iter().map(portable_layer).collect();
                if painted {
                    note = Some("Strokes stay with the model they were painted on.".into());
                }
            }
        } else {
            // A linked copy whose original has gone since is pasted as what it showed.
            for (l, whole) in layers.iter_mut().zip(&clip.whole) {
                if !self.originals_exist(l) {
                    *l = whole.clone();
                }
            }
        }
        if !here || self.set().id != clip.set {
            layers.iter_mut().for_each(drop_parts);
        }
        // Graphs of this project stay what they are now, whatever was changed since.
        let gone = clip
            .graphs
            .iter()
            .filter(|g| !here || self.project.graph(g.id).is_none());
        let mut gone: Vec<_> = gone.cloned().collect();
        let named = if here {
            Vec::new()
        } else {
            crate::channels::settle(&self.project, &clip.channel_names, &mut layers, &mut gone)
        };
        let graphs = crate::graphs::bring_with(&mut self.project, &gone, &mut layers);
        let mut used = HashSet::new();
        layers
            .iter()
            .for_each(|l| images_with(l, &graphs, &mut used));
        let mut images = Vec::new();
        for r in clip.images.iter().filter(|r| used.contains(&r.id)) {
            match self.project.resource(r.id) {
                Some(old) if old.kind == r.kind => {}
                Some(_) => {
                    return Err(format!(
                        "\u{201c}{}\u{201d} is imported here as something else (a brush alpha or an image).",
                        r.name
                    ));
                }
                None => images.push(r.clone()),
            }
        }
        let mut before = crate::graphs::adding(images, graphs);
        before.extend(named);
        Ok((layers, before, note))
    }

    /// The Texture Sets (slots) with linked copies of `layer` of the active one, or of a group it is
    /// in: its strokes are painted there as well.
    pub fn sets_following(&self, layer: LayerId) -> Vec<usize> {
        let mut seen = HashSet::new();
        let mut open = vec![(self.active_set, layer)];
        while let Some((set, layer)) = open.pop() {
            let ts = &self.project.texture_sets[set];
            for source in ts.ancestors(layer).into_iter().chain([layer]) {
                for (to, copy) in self.project.links_to(source) {
                    let slot = self.project.texture_sets.iter().position(|s| s.id == to);
                    if let Some(slot) = slot
                        && seen.insert((slot, copy))
                    {
                        open.push((slot, copy));
                    }
                }
            }
        }
        let mut sets: Vec<usize> = seen.into_iter().map(|(set, _)| set).collect();
        sets.sort_unstable();
        sets.dedup();
        sets
    }

    /// Whether what `layer` (or a layer in it) is a linked copy of is there.
    fn originals_exist(&self, layer: &Layer) -> bool {
        match &layer.content {
            LayerContent::Linked { set, layer } => self
                .project
                .texture_set(*set)
                .is_some_and(|s| s.layer(*layer).is_some()),
            LayerContent::Group { children } => children.iter().all(|c| self.originals_exist(c)),
            _ => true,
        }
    }

    /// Pastes linked copies of the copied layers: they follow the originals.
    pub fn paste_linked(&mut self, clip: &LayerClip) -> Result<Vec<LayerId>, String> {
        if clip.project != self.project.id {
            return Err("Linked copies follow layers of the same project.".into());
        }
        let ids: Vec<LayerId> = clip.layers.iter().map(|l| l.id).collect();
        self.link_layers(clip.set, &ids)
    }

    /// Adds linked copies of `layers` of Texture Set `set` above the selected layer.
    pub fn link_layers(
        &mut self,
        set: TextureSetId,
        layers: &[LayerId],
    ) -> Result<Vec<LayerId>, String> {
        let here = self.set().id == set;
        let from = self
            .project
            .texture_set(set)
            .ok_or("That Texture Set is no longer there.")?;
        let mut copies = Vec::new();
        for &id in layers {
            let l = from.layer(id).ok_or("The layer is no longer there.")?;
            if l.guide {
                return Err(format!(
                    "\u{201c}{}\u{201d} belongs to its Texture Set.",
                    l.props.name
                ));
            }
            // (A copy of a copy follows the original itself, unless its mask is its own.)
            let (of_set, of) = match l.link() {
                Some(link) if l.mask.is_none() => link,
                _ => (set, id),
            };
            let mut copy = Layer::linked(LayerId(0), &l.props.name, of_set, of);
            copy.props = LayerProps {
                locked: false,
                ..l.props.clone()
            };
            copy.parts = l.parts.clone().filter(|_| here);
            copies.push(copy);
        }
        // Just above, but never inside, what they are copies of.
        let (mut parent, mut index) = self.place_above_active();
        while let Some(p) = parent
            && here
            && layers.iter().any(|&l| self.set().is_within(p, l))
        {
            let (up, at) = self.set().locate(p).ok_or("layer not found")?;
            (parent, index) = (up, at + 1);
        }
        let label = match copies.len() {
            1 => "Linked copy".to_owned(),
            n => format!("{n} linked copies"),
        };
        self.insert_linked(&label, copies, parent, index)
    }

    /// [`Workspace::insert_layers`] for linked copies: what they are copies of may have the
    /// identifiers of layers inserted with them.
    fn insert_linked(
        &mut self,
        label: &str,
        copies: Vec<Layer>,
        parent: Option<LayerId>,
        index: usize,
    ) -> Result<Vec<LayerId>, String> {
        let copies = copies
            .into_iter()
            .map(|mut l| {
                l.id = LayerId(self.project.allocate_id());
                l
            })
            .collect();
        self.insert_layers(label, Vec::new(), copies, parent, index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{DropZone, LayerAct, rows, rows_in};
    use crate::session::Session;
    use crate::tools::StrokeSpec;
    use cadmium_document::{BlendMode, Mask, MaskBase};
    use cadmium_painting::{BrushParams, ChannelValues, Tool};
    use glam::Vec3;

    const COLOR: Channel = Channel::BaseColor;

    fn session(target: &str) -> Session {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws = Some(Workspace::new_project(target, 64).expect("workspace"));
        s
    }

    fn ws(s: &mut Session) -> &mut Workspace {
        s.ws.as_mut().expect("workspace")
    }

    /// The names of the active Texture Set's layers, bottom to top, groups before what is in them.
    fn names(w: &Workspace) -> Vec<String> {
        let mut out = Vec::new();
        w.set().walk(&mut |l, depth| {
            out.push(format!("{}{}", "-".repeat(depth), l.props.name));
        });
        out
    }

    fn fill(w: &mut Workspace, name: &str, rough: f32) -> LayerId {
        let mut values = ChannelValues::new();
        values.insert(Channel::Roughness, [rough; 4]);
        let id = w.new_id();
        w.insert_layer("Add", Layer::fill(id, name, values))
            .expect("inserted");
        id
    }

    /// A clean Texture Set with fills a, b, c and d, bottom to top.
    fn four(w: &mut Workspace) -> [LayerId; 4] {
        let first = w.set().layers[0].id;
        let ids = [("a", 0.1), ("b", 0.2), ("c", 0.3), ("d", 0.4)].map(|(n, v)| fill(w, n, v));
        w.delete_layers(&[first]).expect("deleted");
        ids
    }

    /// Paints a line on layer `layer` of the active Texture Set.
    fn paint(w: &mut Workspace, layer: LayerId, from: Vec3, dir: Vec3) {
        w.select_layers(layer, []);
        w.update_hidden();
        let hit = w.pick(from, dir).expect("on the model");
        let mut values = ChannelValues::new();
        values.insert(COLOR, [0.0, 0.0, 1.0, 1.0]);
        let brush = BrushParams {
            radius: 0.25,
            hardness: 1.0,
            // (Round the edges of a cube, too.)
            backface_angle_deg: 180.0,
            ..Default::default()
        };
        w.begin_stroke_with(&hit, StrokeSpec::new(Tool::Paint, brush, values, 1.0))
            .expect("begins");
        w.end_stroke();
    }

    fn painted(w: &Workspace, set: usize) -> usize {
        let map = w.evaluators[set].composite(w.stack(set), COLOR);
        map.iter().filter(|v| v.z > 0.9 && v.x < 0.1).count()
    }

    #[test]
    fn several_layers_are_selected_and_changed_together() {
        let mut s = session("fixture:cube");
        let w = ws(&mut s);
        let [a, b, c, d] = four(w);
        w.select_layers(b, []);
        w.toggle_selected(d);
        assert_eq!(w.selected_layers(), [b, d]);
        assert_eq!(w.active_layer, Some(d));
        w.edit_layers("Fade", &[b, d], true, |p| p.opacity = 0.5)
            .expect("faded");
        w.edit_layers("Fade", &[b, d], true, |p| p.opacity = 0.25)
            .expect("faded");
        let opacity = |w: &Workspace, id| w.set().layer(id).map(|l| l.props.opacity);
        assert_eq!((opacity(w, b), opacity(w, c)), (Some(0.25), Some(1.0)));
        w.undo();
        assert_eq!(opacity(w, d), Some(1.0), "one step for the whole drag");
        // Taking the active one out makes another active; one always stays.
        w.toggle_selected(d);
        assert_eq!((w.selected_layers(), w.active_layer), (vec![b], Some(b)));
        w.toggle_selected(b);
        assert_eq!(w.selected_layers(), [b]);
        // Selecting something else elsewhere forgets the others.
        w.toggle_selected(c);
        w.active_layer = Some(a);
        assert_eq!(w.selected_layers(), [a]);

        // By way of the list: from here to there, then grouped, moved, and deleted.
        let r = rows(ws(&mut s).set(), &HashSet::new());
        s.layer_act(LayerAct::Select(d), &r);
        s.layer_act(LayerAct::SelectTo(b), &r);
        assert_eq!(ws(&mut s).selected_layers(), [b, c, d]);
        s.layer_act(LayerAct::Group(c), &r);
        assert_eq!(names(ws(&mut s)), ["a", "Group", "-b", "-c", "-d"]);
        s.layer_act(LayerAct::Select(b), &r);
        s.layer_act(LayerAct::SelectAlso(d), &r);
        let r = rows(ws(&mut s).set(), &HashSet::new());
        let drop = |target, zone| LayerAct::Drop {
            layer: d,
            target,
            zone,
        };
        s.layer_act(drop(r.len(), DropZone::Bottom), &r);
        assert_eq!(names(ws(&mut s)), ["b", "d", "a", "Group", "-c"]);
        s.undo(false);
        assert_eq!(names(ws(&mut s)), ["a", "Group", "-b", "-c", "-d"]);
        // Dropped on top of the one between them they close up.
        s.layer_act(drop(2, DropZone::Above), &r);
        assert_eq!(names(ws(&mut s)), ["a", "Group", "-c", "-b", "-d"]);
        s.layer_act(LayerAct::Delete(d), &r);
        assert_eq!(names(ws(&mut s)), ["a", "Group", "-c"]);
        s.undo(false);
        assert_eq!(names(ws(&mut s)).len(), 5, "one step");
    }

    #[test]
    fn locked_layers_are_left_alone() {
        let mut s = session("fixture:cube");
        let w = ws(&mut s);
        let [a, b, _, _] = four(w);
        let group = w.group_layers(&[a, b]).expect("grouped");
        w.edit_layers("Lock", &[group], false, |p| p.locked = true)
            .expect("locked");
        let before = w.project.clone();
        let same = |w: &Workspace| w.project.texture_sets == before.texture_sets;
        let mask = Some(Mask::new(MaskBase::White));
        for e in [
            w.delete_layers(&[a]),
            w.delete_layers(&[group]),
            w.edit_layers("Fade", &[a], false, |p| p.opacity = 0.5),
            w.edit_layers("Fade", &[group], true, |p| p.opacity = 0.5),
            w.set_mask(b, mask, "Mask", false),
            w.move_layers(&[a], None, 0),
            w.set_layer_parts(
                a,
                Some(LayerParts {
                    tiles: [1001].into(),
                    ..Default::default()
                }),
            ),
        ] {
            let e = e.expect_err("locked");
            assert!(e.contains("\u{201c}Group\u{201d} is locked"), "{e}");
        }
        assert!(same(w));
        // Nor is anything put into it, or painted.
        w.select_layers(b, []);
        assert!(w.add_layer(false).is_err() && same(w));
        assert!(w.paint_target().expect_err("locked").contains("locked"));
        // It can be shown and hidden, marked, copied, and unlocked.
        w.edit_layers("Hide", &[a, group], false, |p| p.visible = false)
            .expect("hidden");
        w.duplicate_layers(&[group]).expect("copied");
        assert!(!w.set().layers.last().expect("copy").props.locked);
        w.edit_layers("Unlock", &[group], false, |p| p.locked = false)
            .expect("unlocked");
        w.delete_layers(&[group]).expect("deleted");
        // Undo does not ask.
        for _ in 0..5 {
            w.undo();
        }
        assert!(!w.set().layer(group).is_some_and(|l| l.props.locked));
    }

    #[test]
    fn layers_are_pasted_into_other_texture_sets_and_projects() {
        let mut s = session("fixture:cube");
        let w = ws(&mut s);
        let paper = w.set().layers[0].id;
        paint(w, paper, Vec3::new(0.1, 0.1, 5.0), -Vec3::Z);
        let set = w.active_set;
        assert!(painted(w, set) > 0);
        let layer = w.active_layer.expect("a layer");
        w.set_layer_parts(
            layer,
            Some(LayerParts {
                only: true,
                objects: [w.scene.objects[0].path.clone()].into(),
                ..Default::default()
            }),
        )
        .expect("limited");
        let clip = w.copy_layers(&[layer]).expect("copied");
        assert_eq!(
            (clip.len(), clip.label()),
            (1, "\u{201c}Layer 1\u{201d}".to_owned())
        );
        let strokes = |w: &Workspace, id| {
            let mut n = 0;
            if let Some(l) = w.set().layer(id) {
                l.each_stroke(&mut |_| n += 1);
            }
            n
        };
        let (ids, note) = w.paste_layers(&clip).expect("pasted");
        assert_eq!((strokes(w, ids[0]), note), (1, None));
        assert!(w.set().layer(ids[0]).expect("copy").parts.is_some());
        // Into the other Texture Set: with its strokes, on all of it.
        w.select_set(1 - set);
        let (ids, _) = w.paste_layers(&clip).expect("pasted");
        assert_eq!(strokes(w, ids[0]), 1);
        assert!(w.set().layer(ids[0]).expect("copy").parts.is_none());
        w.project.validate().expect("valid");
        // Into a project of the same model, and of another one.
        let mut same = session("fixture:cube");
        let (ids, note) = ws(&mut same).paste_layers(&clip).expect("pasted");
        assert_eq!((strokes(ws(&mut same), ids[0]), note), (1, None));
        assert!(ws(&mut same).paste_linked(&clip).is_err());
        let mut other = session("fixture:cylinder");
        let (ids, note) = ws(&mut other).paste_layers(&clip).expect("pasted");
        assert_eq!(strokes(ws(&mut other), ids[0]), 0);
        assert!(note.expect("a word on it").contains("Strokes stay"));
        ws(&mut other).project.validate().expect("valid");
    }

    #[test]
    fn a_linked_copy_is_painted_with_its_original() {
        let mut s = session("fixture:cube");
        let w = ws(&mut s);
        let original = w.set().layers[0].id;
        let (here, other) = (w.active_set, 1 - w.active_set);
        let from = w.set().id;
        w.select_set(other);
        let blank = painted(w, other);
        let copy = w.link_layers(from, &[original]).expect("linked")[0];
        w.edit_layers("Fade", &[copy], false, |p| p.blend = BlendMode::Normal)
            .expect("its own");
        // Where both Texture Sets are in the brush's reach, both are painted.
        w.select_set(here);
        let edge = (0..w.surface.triangles.len() as u32)
            .flat_map(|t| w.surface.triangle_positions(t))
            .find(|p| {
                let of = |m| {
                    (0..w.surface.triangles.len() as u32).any(|t| {
                        w.surface.triangle_material[t as usize] == m
                            && w.surface
                                .triangle_positions(t)
                                .iter()
                                .any(|q| q.distance(*p) < 1e-5)
                    })
                };
                of(w.evaluators[here].material()) && of(w.evaluators[other].material())
            })
            .expect("they meet");
        let t = (0..w.surface.triangles.len() as u32)
            .filter(|&t| w.surface.triangle_material[t as usize] == w.evaluators[here].material())
            .find(|&t| {
                w.surface
                    .triangle_positions(t)
                    .iter()
                    .any(|q| q.distance(edge) < 1e-5)
            })
            .expect("a triangle there");
        let n = w.surface.face_normal(t);
        let middle = w.surface.triangle_positions(t).iter().sum::<Vec3>() / 3.0;
        let at = edge.lerp(middle, 0.2);
        paint(w, original, at + n * 0.5, -n);
        assert!(painted(w, here) > 0);
        assert!(painted(w, other) > blank, "the copy has the stroke as well");
        // Undone and redone together.
        w.undo();
        assert_eq!((painted(w, here), painted(w, other)), (0, blank));
        w.redo();
        let both = (painted(w, here), painted(w, other));
        assert!(both.1 > blank);
        // The original deleted: the copy holds what it showed, and says so no longer.
        w.delete_layers(&[original]).expect("deleted");
        assert_eq!(painted(w, other), both.1);
        let heir = w.project.texture_sets[other]
            .layer(copy)
            .expect("still there");
        assert!(heir.link().is_none() && matches!(heir.content, LayerContent::Paint { .. }));
        w.undo();
        assert!(
            w.project.texture_sets[other]
                .layer(copy)
                .is_some_and(|l| l.link().is_some())
        );
        assert_eq!((painted(w, here), painted(w, other)), both);
        w.project.validate().expect("valid");
    }

    #[test]
    fn linked_copies_outlive_their_original() {
        let mut s = session("fixture:cube");
        let w = ws(&mut s);
        let [a, b, _, _] = four(w);
        let set = w.set().id;
        w.set_mask(a, Some(Mask::new(MaskBase::Black)), "Mask", false)
            .expect("mask");
        let of = |w: &Workspace, id| w.set().layer(id).and_then(Layer::link).map(|(_, l)| l);
        let [masked, first, second] = [0; 3].map(|_| w.link_layers(set, &[a]).expect("linked")[0]);
        w.set_mask(masked, Some(Mask::new(MaskBase::White)), "Mask", false)
            .expect("its own");
        // A copy of a copy follows the original; one with a mask of its own is followed itself.
        let again = w.link_layers(set, &[first]).expect("linked")[0];
        assert_eq!(of(w, again), Some(a));
        let seen = w.link_layers(set, &[masked]).expect("linked")[0];
        assert_eq!(of(w, seen), Some(masked));
        // The rows say what they are of.
        let all = rows_in(&w.project, w.active_set, &HashSet::new());
        let row = all.iter().find(|r| r.id == first).expect("row");
        assert_eq!(row.subtitle, "Copy of a");
        w.delete_layers(&[a, b]).expect("deleted");
        // One without a mask of its own stands in, with the mask it showed.
        let heir = w.set().layer(first).expect("there");
        assert!(heir.link().is_none());
        assert_eq!(heir.mask.as_ref().map(|m| m.base), Some(MaskBase::Black));
        for id in [masked, second, again] {
            assert_eq!(of(w, id), Some(first));
        }
        w.project.validate().expect("valid");
        assert!(w.unlink(first).is_err(), "it is no copy now");
        w.unlink(second).expect("unlinked");
        assert_eq!(of(w, second), None);
        w.select_original(again).expect("found");
        assert_eq!(w.active_layer, Some(first));
        // A copy duplicated with its original follows the duplicate.
        w.duplicate_layers(&[first, again]).expect("duplicated");
        let pair = w.selected_layers();
        assert_eq!(of(w, pair[1]), Some(pair[0]));
        // Deleting a group with both leaves nothing to look after.
        w.group_layers(&pair).expect("grouped");
        let group = w.active_layer.expect("group");
        w.link_layers(set, &[group]).expect("linked");
        assert_eq!(w.set().ancestors(w.active_layer.expect("copy")), []);
        w.delete_layers(&[group]).expect("deleted");
        w.project.validate().expect("valid");
    }

    #[test]
    fn layers_shown_alone_are_only_shown_so() {
        let mut s = session("fixture:cube");
        let w = ws(&mut s);
        let [a, b, _, _] = four(w);
        let before = w.project.clone();
        let (revision, _) = (w.revision, w.take_pending());
        w.toggle_solo(&[b, a]);
        assert_eq!(w.solo_in(w.active_set), [a, b]);
        // The view is composited and drawn again.
        assert!(w.revision > revision && !w.take_pending().is_empty());
        assert_eq!((&w.project, w.solo_in(5).len()), (&before, 0));
        w.toggle_solo(&[a, b]);
        assert!(w.solo_in(w.active_set).is_empty());
        w.toggle_solo(&[a]);
        w.delete_layers(&[a]).expect("deleted");
        assert!(w.solo_in(w.active_set).is_empty(), "nothing is left alone");
    }

    #[test]
    fn a_layer_is_painted_only_where_it_is() {
        // Two walls, one behind the other.
        let dir = tempfile::tempdir().expect("dir");
        let quad = |name: &str, z: f32, first: usize| {
            let at = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
            let u = if first == 1 { 0.0 } else { 0.5 };
            let v: String = at.map(|(x, y)| format!("v {x} {y} {z}\n")).concat();
            let t: String = [(0.02, 0.02), (0.48, 0.02), (0.48, 0.48), (0.02, 0.48)]
                .map(|(s, t)| format!("vt {} {t}\n", s + u))
                .concat();
            let f: String = (first..first + 4).map(|k| format!(" {k}/{k}")).collect();
            format!("o {name}\n{v}{t}usemtl wall\nf{f}\n")
        };
        let file = dir.path().join("walls.obj");
        std::fs::write(&file, quad("Front", 0.5, 1) + &quad("Back", -0.5, 5)).expect("write");
        let mut s = session(&file.display().to_string());
        let w = ws(&mut s);
        let layer = w.set().layers[0].id;
        let (objects, tiles) = w.parts_of_set(0);
        assert_eq!((objects.len(), tiles.len()), (2, 0));
        let back = w.scene.objects.iter().position(|o| o.name.contains("Back"));
        let back = w.scene.objects[back.expect("there")].path.clone();
        w.set_layer_parts(
            layer,
            Some(LayerParts {
                only: true,
                objects: [back].into(),
                ..Default::default()
            }),
        )
        .expect("limited");
        w.update_hidden();
        assert!(w.hides_left_out());
        let hit = w.pick(Vec3::new(0.0, 0.0, 5.0), -Vec3::Z).expect("a wall");
        assert!((hit.position.z + 0.5).abs() < 1e-4, "through the front one");
        paint(w, layer, Vec3::new(0.0, 0.0, 5.0), -Vec3::Z);
        let on_back = painted(w, 0);
        assert!(on_back > 0);
        // The stroke knows: with the layer everywhere again, the front is still untouched.
        w.set_layer_parts(layer, None).expect("everywhere");
        assert_eq!(painted(w, 0), on_back);
        assert!(!w.hides_left_out());
        // Clicking the model names parts, and takes them away again.
        let front = w.pick(Vec3::new(0.0, 0.0, 5.0), -Vec3::Z).expect("a wall");
        w.toggle_part(layer, &front).expect("named");
        let parts = w.set().layer(layer).and_then(|l| l.parts.clone());
        let parts = parts.expect("limited");
        assert!(parts.only && parts.objects.iter().all(|o| o.contains("Front")));
        assert_eq!(painted(w, 0), 0, "the back is left out now");
        w.toggle_part(layer, &front).expect("taken away");
        assert!(w.set().layer(layer).is_some_and(|l| l.parts.is_none()));
        // A fill layer hides nothing: it is not painted.
        let f = fill(w, "Fill", 0.5);
        w.toggle_part(f, &front).expect("named");
        w.update_hidden();
        assert!(!w.hides_left_out());
    }

    #[test]
    fn a_flattened_copy_looks_the_same() {
        let mut s = session("fixture:udim_plane");
        let w = ws(&mut s);
        let [a, b, c, d] = four(w);
        w.edit_layers("Mix", &[b, c], false, |p| {
            p.blend = BlendMode::Multiply;
            p.opacity = 0.6;
        })
        .expect("mixed");
        paint_height(w, d);
        let look = |w: &Workspace| Channel::ALL.map(|ch| w.evaluators[0].composite(w.stack(0), ch));
        let before = look(ws(&mut s));
        let flat = s.flatten(&[b, c]).expect("flattened");
        let w = ws(&mut s);
        let shown = |w: &Workspace, id| w.set().layer(id).is_some_and(|l| l.props.visible);
        assert!(shown(w, a) && !shown(w, b) && !shown(w, c) && shown(w, d));
        // A picture for each tile, limited to it, above the layers they are of.
        let set = w.set();
        assert_eq!(set.locate(flat), Some((None, 3)));
        let LayerContent::Group { children } = &set.layer(flat).expect("there").content else {
            panic!("tiles are apart");
        };
        assert_eq!(children.len(), 3);
        let far = |a: &[glam::Vec4], b: &[glam::Vec4]| {
            // (Off the surface there are no parts to be on.)
            let on = &w.evaluators[0].attributes().valid;
            let off = a.iter().zip(b).map(|(a, b)| (*a - *b).abs().max_element());
            off.zip(on)
                .filter(|(_, on)| **on)
                .fold(0.0f32, |m, (d, _)| m.max(d))
        };
        for (k, now) in look(w).iter().enumerate() {
            let off = far(&before[k], now);
            assert!(off < 1.6 / 255.0, "{:?}: {off}", Channel::ALL[k]);
        }
        w.project.validate().expect("valid");
        w.undo();
        assert!(shown(w, b) && w.set().layer(flat).is_none());
        // And to files, one for each channel and tile, and the mask of a single layer.
        w.set_mask(b, Some(Mask::new(MaskBase::White)), "Mask", false)
            .expect("mask");
        let dir = tempfile::tempdir().expect("dir");
        let files = s.export_layers(&[b], dir.path()).expect("written");
        let mut files: Vec<String> = files
            .iter()
            .filter_map(|f| Some(f.file_name()?.to_string_lossy().into_owned()))
            .collect();
        files.sort();
        assert_eq!(files.len(), 6, "{files:?}");
        assert!(files[0].contains("_b_Mask.1001.png"), "{files:?}");
        assert!(files[5].contains("_b_Roughness.1011.png"), "{files:?}");
        // What is hidden leaves nothing to flatten.
        let w = ws(&mut s);
        w.edit_layers("Hide", &[b], false, |p| p.visible = false)
            .expect("hidden");
        assert!(s.flatten(&[b]).is_err());
        // (It is written to files all the same when it is asked for.)
        let files = s.export_layers(&[b], dir.path()).expect("written");
        assert_eq!(files.len(), 6);
    }

    /// Gives fill layer `layer` a height as well.
    fn paint_height(w: &mut Workspace, layer: LayerId) {
        let set = w.set().id;
        let mut values = ChannelValues::new();
        values.insert(Channel::Height, [0.25; 4]);
        let content = LayerContent::Fill {
            values,
            textures: None,
        };
        w.execute(
            "Height",
            Command::SetLayerContent {
                set,
                layer,
                content,
            },
        )
        .expect("set");
    }

    #[test]
    fn masks_are_copied_from_layer_to_layer() {
        let mut s = session("fixture:cube");
        let w = ws(&mut s);
        let [a, b, c, _] = four(w);
        let e = w.new_id();
        let mut mask = Mask::new(MaskBase::Black);
        mask.effects
            .push(cadmium_document::MaskEffect::fill(e, 0.5));
        w.set_mask(a, Some(mask), "Mask", false).expect("mask");
        s.layer_act(LayerAct::CopyMask(a), &[]);
        ws(&mut s).select_layers(b, [c]);
        s.layer_act(LayerAct::PasteMask(b), &[]);
        let w = ws(&mut s);
        let effect = |id| {
            let l = w.set().layer(id).and_then(|l| l.mask.as_ref());
            l.map(|m| (m.base, m.effects[0].id))
        };
        let (Some((base, one)), Some((_, two))) = (effect(b), effect(c)) else {
            panic!("both have one");
        };
        assert_eq!(base, MaskBase::Black);
        assert!(one != two && one != e, "each effect is its own");
        w.project.validate().expect("valid");
    }
}
