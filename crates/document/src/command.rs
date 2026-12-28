use crate::{
    BakeSettings, Layer, LayerContent, LayerId, LayerProps, Mask, MaskEffectKind, Project,
    Resource, ResourceId, TextureSetId,
};
use cadmium_graph::{Graph, GraphError, GraphId};
use cadmium_painting::Stroke;
use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum DocError {
    #[error("texture set {0:?} does not exist")]
    NoSuchTextureSet(TextureSetId),
    #[error("layer {0:?} does not exist")]
    NoSuchLayer(LayerId),
    #[error("layer {0:?} cannot hold strokes")]
    NotAPaintLayer(LayerId),
    #[error("layer {0:?} has no strokes to remove")]
    NoStroke(LayerId),
    #[error("{0:?} is not a group")]
    NotAGroup(LayerId),
    #[error("a group cannot be moved into itself")]
    Cycle,
    #[error("a linked copy cannot be inside the layer it is a copy of")]
    LinkCycle,
    #[error(
        "the linked copies come to more than {} layers",
        crate::MAX_RESOLVED_LAYERS
    )]
    TooManyLinks,
    #[error("groups can be nested {} deep at most", crate::MAX_GROUP_DEPTH - 1)]
    TooDeep,
    #[error("index {0} is out of range")]
    IndexOutOfRange(usize),
    #[error("unsupported schema version {0}")]
    SchemaVersion(u32),
    #[error("identifier {0} is duplicated or out of range")]
    InvalidId(u64),
    #[error("invalid resolution {0:?}")]
    InvalidResolution([u32; 2]),
    #[error("invalid value: {0}")]
    InvalidValue(String),
    #[error("resource {0:?} does not exist")]
    NoSuchResource(ResourceId),
    #[error("the project already contains this resource")]
    DuplicateResource(ResourceId),
    #[error("resource {0:?} is used by strokes and cannot be removed")]
    ResourceInUse(ResourceId),
    #[error("there is no graph {}", .0.0)]
    NoSuchGraph(GraphId),
    #[error("the graph is used and cannot be removed")]
    GraphInUse(GraphId),
    #[error("{0}")]
    Graph(GraphError),
}

/// Where a stroke is painted: the layer's own content or one of its mask's paint effects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StrokeTarget {
    Content,
    MaskEffect(LayerId),
}

/// A reversible document edit. [`Project::apply`] returns the command that undoes it.
// Commands are built once per user action and kept in the history; a stroke-sized variant costs
// nothing that boxing would save.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    AddStroke {
        set: TextureSetId,
        layer: LayerId,
        target: StrokeTarget,
        stroke: Stroke,
    },
    RemoveLastStroke {
        set: TextureSetId,
        layer: LayerId,
        target: StrokeTarget,
    },
    /// Replaces stroke `index` of a paint layer (or of a mask's paint effect), or removes it
    /// (`None`): a path edited, or deleted.
    ReplaceStroke {
        set: TextureSetId,
        layer: LayerId,
        target: StrokeTarget,
        index: usize,
        stroke: Option<Stroke>,
    },
    /// Puts a stroke back at `index` (undoes a removal).
    InsertStroke {
        set: TextureSetId,
        layer: LayerId,
        target: StrokeTarget,
        index: usize,
        stroke: Stroke,
    },
    /// Inserts into the group `parent` (`None` = top level) at `index` (bottom = 0).
    InsertLayer {
        set: TextureSetId,
        parent: Option<LayerId>,
        index: usize,
        layer: Layer,
    },
    RemoveLayer {
        set: TextureSetId,
        layer: LayerId,
    },
    /// Moves a layer into `parent` at `to_index` (index in the destination list after removal).
    MoveLayer {
        set: TextureSetId,
        layer: LayerId,
        parent: Option<LayerId>,
        to_index: usize,
    },
    SetLayerProps {
        set: TextureSetId,
        layer: LayerId,
        props: LayerProps,
    },
    SetLayerContent {
        set: TextureSetId,
        layer: LayerId,
        content: LayerContent,
    },
    SetLayerMask {
        set: TextureSetId,
        layer: LayerId,
        mask: Option<Mask>,
    },
    /// The parts of the model a layer is limited to.
    SetLayerParts {
        set: TextureSetId,
        layer: LayerId,
        parts: Option<crate::LayerParts>,
    },
    /// Whether a fill layer is a tiled material.
    SetLayerTiled {
        set: TextureSetId,
        layer: LayerId,
        tiled: Option<crate::TiledMaterial>,
    },
    SetResolution {
        set: TextureSetId,
        resolution: [u32; 2],
    },
    /// Paints UDIM tile `tile` at the Texture Set's resolution halved `scale` times.
    SetTileScale {
        set: TextureSetId,
        tile: u32,
        scale: u8,
    },
    SetBakeSettings {
        set: TextureSetId,
        settings: BakeSettings,
    },
    /// Stores (or clears) a Texture Set's baked mesh maps.
    SetBaked {
        set: TextureSetId,
        baked: Option<crate::SharedBake>,
    },
    /// Which channels the Texture Set has (is exported with, and its layers offer).
    SetChannels {
        set: TextureSetId,
        channels: Vec<cadmium_material::Channel>,
    },
    /// What the project calls one of its own channels (`None`: as it is called without a name).
    SetChannelName {
        channel: cadmium_material::Channel,
        name: Option<String>,
    },
    /// How strongly height shades the normal map, in `[0, MAX_HEIGHT_SCALE]`.
    SetHeightScale {
        set: TextureSetId,
        scale: f32,
    },
    /// What the surface of a Texture Set is like where no channel says so.
    SetSurface {
        set: TextureSetId,
        surface: cadmium_material::SurfaceSettings,
    },
    /// Embeds a resource (an imported brush alpha) in the project.
    AddResource {
        resource: Resource,
    },
    /// Removes an embedded resource no stroke uses.
    RemoveResource {
        id: ResourceId,
    },
    /// The file a resource is from.
    SetResourceSource {
        id: ResourceId,
        source: Option<crate::FileSource>,
    },
    /// Where the mesh's file is, and whether the project carries a copy of it. (The mesh stays: its
    /// checksum and its UVs are not changed by this.)
    SetMeshFile {
        path: std::path::PathBuf,
        embed: bool,
    },
    /// The project's cameras and hidden parts.
    SetView(crate::ProjectView),
    /// The UVs made for the mesh (`None`: those of its file).
    SetUvs(Option<crate::SharedUvs>),
    /// The seams marked by hand.
    SetSeams(Vec<crate::ObjectSeams>),
    /// How many metres a length of one in the mesh is.
    SetUnit(f64),
    /// Puts a graph in the project, or in the place of the one with its identifier.
    SetGraph(Box<Graph>),
    /// Removes a graph nothing uses.
    RemoveGraph(GraphId),
    /// All layers of a Texture Set at once: what changes with the model's UVs.
    SetLayers {
        set: TextureSetId,
        layers: Vec<Layer>,
    },
    /// Several commands applied as one step (all or nothing).
    Batch(Vec<Command>),
}

/// What a command sets, for collapsing a continuous edit (a slider drag) into one undo step:
/// only commands that set the same thing on the same layer or Texture Set are one edit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EditTarget {
    LayerProps(TextureSetId, LayerId),
    LayerContent(TextureSetId, LayerId),
    LayerMask(TextureSetId, LayerId),
    BakeSettings(TextureSetId),
    HeightScale(TextureSetId),
    Surface(TextureSetId),
    Stroke(TextureSetId, LayerId, StrokeTarget, usize),
    Graph(GraphId),
    /// The same edit of several layers.
    Several(Vec<EditTarget>),
}

impl Command {
    /// The value this command sets, if it is one a continuous edit changes (its inverse sets
    /// the same one back).
    pub(crate) fn edit_target(&self) -> Option<EditTarget> {
        match self {
            Command::SetLayerProps { set, layer, .. } => Some(EditTarget::LayerProps(*set, *layer)),
            Command::SetLayerContent { set, layer, .. } => {
                Some(EditTarget::LayerContent(*set, *layer))
            }
            Command::SetLayerMask { set, layer, .. } => Some(EditTarget::LayerMask(*set, *layer)),
            Command::SetBakeSettings { set, .. } => Some(EditTarget::BakeSettings(*set)),
            Command::SetHeightScale { set, .. } => Some(EditTarget::HeightScale(*set)),
            Command::SetSurface { set, .. } => Some(EditTarget::Surface(*set)),
            Command::SetGraph(graph) => Some(EditTarget::Graph(graph.id)),
            Command::ReplaceStroke {
                set,
                layer,
                target,
                index,
                stroke: Some(_),
            } => Some(EditTarget::Stroke(*set, *layer, *target, *index)),
            Command::Batch(commands) => {
                let mut targets = commands
                    .iter()
                    .map(Command::edit_target)
                    .collect::<Option<Vec<_>>>()?;
                // (Undone, they come in the opposite order.)
                targets.sort_by_key(|t| match t {
                    EditTarget::LayerProps(set, layer)
                    | EditTarget::LayerContent(set, layer)
                    | EditTarget::LayerMask(set, layer)
                    | EditTarget::Stroke(set, layer, ..) => (set.0, layer.0),
                    EditTarget::BakeSettings(set)
                    | EditTarget::HeightScale(set)
                    | EditTarget::Surface(set) => (set.0, 0),
                    EditTarget::Graph(id) => (u64::MAX, id.0),
                    EditTarget::Several(_) => (0, 0),
                });
                Some(EditTarget::Several(targets))
            }
            _ => None,
        }
    }
}

/// What an applied command invalidated, so caches can be updated minimally.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Affected {
    /// One layer's content or mask changed; its caches must be re-evaluated.
    LayerContent { set: TextureSetId, layer: LayerId },
    /// Only the strokes of one layer (or of its mask) changed.
    Strokes { set: TextureSetId, layer: LayerId },
    /// Stack order, visibility or blend parameters changed; recomposite only.
    Stack { set: TextureSetId },
    /// The layers of several Texture Sets changed.
    Stacks,
    /// Resolution changed: every raster of the set must be rebuilt.
    TextureSet { set: TextureSetId },
    /// Bake settings changed: existing mesh maps are stale.
    Bake { set: TextureSetId },
    /// Project resources changed (brush alphas and images available to strokes), or its graphs:
    /// what uses them is found by comparing (see [`Project::resolved`]).
    Resources,
    /// Cameras, hidden parts or the unit changed: nothing that is computed.
    View,
    /// The mesh's UVs changed: everything is.
    Uvs,
}

impl Project {
    /// The images of `textures` are in the project.
    fn check_images<'a>(
        &self,
        textures: impl IntoIterator<Item = &'a cadmium_painting::SurfaceTexture>,
    ) -> Result<(), DocError> {
        match textures
            .into_iter()
            .filter_map(|t| t.image())
            .find(|id| self.resource(*id).is_none())
        {
            Some(id) => Err(DocError::NoSuchResource(id)),
            None => Ok(()),
        }
    }

    /// The graph can be evaluated, and its images are in the project.
    pub(crate) fn check_graph(&self, graph: &Graph) -> Result<(), DocError> {
        self.check_images(graph.textures())?;
        graph.validate(&self.graphs).map_err(DocError::Graph)
    }

    /// The graphs `layer` itself uses are in the project, and its uses of them are sound.
    pub(crate) fn check_uses(&self, layer: &Layer) -> Result<(), DocError> {
        match layer.graph_uses().find(|u| self.graph(u.graph).is_none()) {
            Some(u) => Err(DocError::NoSuchGraph(u.graph)),
            None => Ok(()),
        }
    }

    /// The pictures of `layer` and the layers in it are valid, and their images are in the
    /// project; and so are their graphs.
    fn check_pictures(&self, layer: &Layer) -> Result<(), DocError> {
        self.check_uses(layer)?;
        if let Some(id) = layer
            .texture_images()
            .into_iter()
            .find(|id| self.resource(*id).is_none())
        {
            return Err(DocError::NoSuchResource(id));
        }
        match &layer.content {
            LayerContent::Fill {
                textures: Some(t), ..
            } => t.validate().map_err(DocError::InvalidValue)?,
            LayerContent::Group { children } => {
                children.iter().try_for_each(|c| self.check_pictures(c))?;
            }
            _ => {}
        }
        for e in layer.mask.iter().flat_map(|m| &m.effects) {
            if let MaskEffectKind::Texture { .. } | MaskEffectKind::Graph { .. } = &e.kind {
                e.kind.validate().map_err(DocError::InvalidValue)?;
            }
        }
        Ok(())
    }

    /// Applies `cmd`, returning its inverse and what it affected. On error the project is
    /// unchanged.
    pub fn apply(&mut self, cmd: Command) -> Result<(Command, Affected), DocError> {
        // (Only these can put a linked copy inside what it is a copy of.)
        let places = matches!(
            cmd,
            Command::InsertLayer { .. }
                | Command::MoveLayer { .. }
                | Command::SetLayerContent { .. }
        );
        let done = self.apply_command(cmd)?;
        if places && let Err(e) = self.check_links() {
            self.apply_command(done.0)?;
            return Err(e);
        }
        Ok(done)
    }

    fn apply_command(&mut self, cmd: Command) -> Result<(Command, Affected), DocError> {
        match cmd {
            Command::AddStroke {
                set,
                layer,
                target,
                stroke,
            } => {
                if let Some(id) = stroke
                    .resources()
                    .into_iter()
                    .find(|id| self.resource(*id).is_none())
                {
                    return Err(DocError::NoSuchResource(id));
                }
                strokes_mut(self, set, layer, target)?.push(stroke);
                Ok((
                    Command::RemoveLastStroke { set, layer, target },
                    Affected::Strokes { set, layer },
                ))
            }
            Command::RemoveLastStroke { set, layer, target } => {
                let stroke = strokes_mut(self, set, layer, target)?
                    .pop()
                    .ok_or(DocError::NoStroke(layer))?;
                Ok((
                    Command::AddStroke {
                        set,
                        layer,
                        target,
                        stroke,
                    },
                    Affected::Strokes { set, layer },
                ))
            }
            Command::ReplaceStroke {
                set,
                layer,
                target,
                index,
                stroke,
            } => {
                if let Some(id) = stroke
                    .iter()
                    .flat_map(|s| s.resources())
                    .find(|id| self.resource(*id).is_none())
                {
                    return Err(DocError::NoSuchResource(id));
                }
                let strokes = strokes_mut(self, set, layer, target)?;
                if index >= strokes.len() {
                    return Err(DocError::NoStroke(layer));
                }
                let inverse = match stroke {
                    Some(new) => Command::ReplaceStroke {
                        set,
                        layer,
                        target,
                        index,
                        stroke: Some(std::mem::replace(&mut strokes[index], new)),
                    },
                    None => Command::InsertStroke {
                        set,
                        layer,
                        target,
                        index,
                        stroke: strokes.remove(index),
                    },
                };
                Ok((inverse, Affected::Strokes { set, layer }))
            }
            Command::InsertStroke {
                set,
                layer,
                target,
                index,
                stroke,
            } => {
                if let Some(id) = stroke
                    .resources()
                    .into_iter()
                    .find(|id| self.resource(*id).is_none())
                {
                    return Err(DocError::NoSuchResource(id));
                }
                let strokes = strokes_mut(self, set, layer, target)?;
                if index > strokes.len() {
                    return Err(DocError::NoStroke(layer));
                }
                strokes.insert(index, stroke);
                Ok((
                    Command::ReplaceStroke {
                        set,
                        layer,
                        target,
                        index,
                        stroke: None,
                    },
                    Affected::Strokes { set, layer },
                ))
            }
            Command::InsertLayer {
                set,
                parent,
                index,
                layer,
            } => {
                let mut ids = Vec::new();
                collect_ids(&layer, &mut ids);
                check_filters(&layer)?;
                self.check_pictures(&layer)?;
                let next = self.next_id;
                let s = self.texture_set_mut(set)?;
                for id in &ids {
                    if id.0 >= next || s.layer(*id).is_some() || s.mask_effect(*id).is_some() {
                        return Err(DocError::InvalidId(id.0));
                    }
                }
                let id = layer.id;
                // A stack nested too deeply could not be composited or saved: it is refused
                // here, when it would come about, not when the project is saved.
                if s.depth_in(parent)
                    .ok_or(DocError::NotAGroup(parent.unwrap_or(id)))?
                    + layer.height()
                    >= crate::MAX_GROUP_DEPTH
                {
                    return Err(DocError::TooDeep);
                }
                let list = s
                    .children_mut(parent)
                    .ok_or(DocError::NotAGroup(parent.unwrap_or(id)))?;
                if index > list.len() {
                    return Err(DocError::IndexOutOfRange(index));
                }
                list.insert(index, layer);
                Ok((
                    Command::RemoveLayer { set, layer: id },
                    Affected::Stack { set },
                ))
            }
            Command::RemoveLayer { set, layer } => {
                let s = self.texture_set_mut(set)?;
                let (parent, index) = s.locate(layer).ok_or(DocError::NoSuchLayer(layer))?;
                let list = s.children_mut(parent).ok_or(DocError::NoSuchLayer(layer))?;
                let removed = list.remove(index);
                Ok((
                    Command::InsertLayer {
                        set,
                        parent,
                        index,
                        layer: removed,
                    },
                    Affected::Stack { set },
                ))
            }
            Command::MoveLayer {
                set,
                layer,
                parent,
                to_index,
            } => {
                let s = self.texture_set_mut(set)?;
                let (from_parent, from_index) =
                    s.locate(layer).ok_or(DocError::NoSuchLayer(layer))?;
                if let Some(p) = parent {
                    if s.is_within(p, layer) {
                        return Err(DocError::Cycle);
                    }
                    if !s.layer(p).is_some_and(Layer::is_group) {
                        return Err(DocError::NotAGroup(p));
                    }
                }
                // Validate the destination before mutating anything.
                let dest_len =
                    s.children(parent).map_or(0, Vec::len) - usize::from(parent == from_parent);
                if to_index > dest_len {
                    return Err(DocError::IndexOutOfRange(to_index));
                }
                let height = s.layer(layer).map_or(0, Layer::height);
                if s.depth_in(parent).ok_or(DocError::NoSuchLayer(layer))? + height
                    >= crate::MAX_GROUP_DEPTH
                {
                    return Err(DocError::TooDeep);
                }
                let moved = s
                    .children_mut(from_parent)
                    .ok_or(DocError::NoSuchLayer(layer))?
                    .remove(from_index);
                s.children_mut(parent)
                    .ok_or(DocError::NoSuchLayer(layer))?
                    .insert(to_index, moved);
                Ok((
                    Command::MoveLayer {
                        set,
                        layer,
                        parent: from_parent,
                        to_index: from_index,
                    },
                    Affected::Stack { set },
                ))
            }
            Command::SetLayerProps { set, layer, props } => {
                props.validate().map_err(DocError::InvalidValue)?;
                let l = layer_mut(self, set, layer)?;
                let old = std::mem::replace(&mut l.props, props);
                Ok((
                    Command::SetLayerProps {
                        set,
                        layer,
                        props: old,
                    },
                    Affected::Stack { set },
                ))
            }
            Command::SetLayerContent {
                set,
                layer,
                content,
            } => {
                if let LayerContent::Fill {
                    textures: Some(t), ..
                } = &content
                {
                    t.validate().map_err(DocError::InvalidValue)?;
                    self.check_images(t.pictures())?;
                    if let Some(g) = &t.graph
                        && self.graph(g.graph).is_none()
                    {
                        return Err(DocError::NoSuchGraph(g.graph));
                    }
                }
                let l = layer_mut(self, set, layer)?;
                // Groups are restructured with Insert/Remove/Move so ids stay consistent.
                if l.is_group() != matches!(content, LayerContent::Group { .. }) {
                    return Err(DocError::InvalidValue(
                        "cannot change a layer to or from a group".into(),
                    ));
                }
                if let LayerContent::Filter { filter } = &content {
                    filter.validate().map_err(DocError::InvalidValue)?;
                }
                let old = std::mem::replace(&mut l.content, content);
                Ok((
                    Command::SetLayerContent {
                        set,
                        layer,
                        content: old,
                    },
                    Affected::LayerContent { set, layer },
                ))
            }
            Command::SetLayerMask { set, layer, mask } => {
                if let Some(m) = &mask {
                    for e in &m.effects {
                        if let MaskEffectKind::Texture { texture, .. } = &e.kind {
                            e.kind.validate().map_err(DocError::InvalidValue)?;
                            self.check_images([texture])?;
                        }
                        if let MaskEffectKind::Graph { graph, .. } = &e.kind {
                            e.kind.validate().map_err(DocError::InvalidValue)?;
                            if self.graph(graph.graph).is_none() {
                                return Err(DocError::NoSuchGraph(graph.graph));
                            }
                        }
                    }
                    let next = self.next_id;
                    let s = self.texture_set_mut(set)?;
                    let mut ids = std::collections::HashSet::new();
                    for e in &m.effects {
                        let owned_elsewhere = s
                            .mask_effect(e.id)
                            .is_some_and(|(owner, _)| owner.id != layer)
                            || s.layer(e.id).is_some();
                        if e.id.0 >= next || owned_elsewhere || !ids.insert(e.id) {
                            return Err(DocError::InvalidId(e.id.0));
                        }
                        if !(0.0..=1.0).contains(&e.opacity) {
                            return Err(DocError::InvalidValue(format!(
                                "mask effect opacity {}",
                                e.opacity
                            )));
                        }
                    }
                }
                let l = layer_mut(self, set, layer)?;
                let old = std::mem::replace(&mut l.mask, mask);
                Ok((
                    Command::SetLayerMask {
                        set,
                        layer,
                        mask: old,
                    },
                    Affected::LayerContent { set, layer },
                ))
            }
            Command::SetLayerParts { set, layer, parts } => {
                let l = layer_mut(self, set, layer)?;
                let parts = parts.filter(|p| !p.is_empty());
                let old = std::mem::replace(&mut l.parts, parts);
                Ok((
                    Command::SetLayerParts {
                        set,
                        layer,
                        parts: old,
                    },
                    Affected::Stack { set },
                ))
            }
            Command::SetLayerTiled { set, layer, tiled } => {
                if let Some(t) = &tiled {
                    t.validate().map_err(DocError::InvalidValue)?;
                }
                let l = layer_mut(self, set, layer)?;
                let old = std::mem::replace(&mut l.tiled, tiled);
                Ok((
                    Command::SetLayerTiled {
                        set,
                        layer,
                        tiled: old,
                    },
                    Affected::Stack { set },
                ))
            }
            Command::SetResolution { set, resolution } => {
                let [w, h] = resolution;
                if !(1..=16384).contains(&w) || !(1..=16384).contains(&h) {
                    return Err(DocError::InvalidResolution(resolution));
                }
                let s = self.texture_set_mut(set)?;
                let old = std::mem::replace(&mut s.resolution, resolution);
                Ok((
                    Command::SetResolution {
                        set,
                        resolution: old,
                    },
                    Affected::TextureSet { set },
                ))
            }
            Command::SetTileScale { set, tile, scale } => {
                if scale > crate::MAX_TILE_HALVINGS {
                    return Err(DocError::InvalidValue(format!("tile scale {scale}")));
                }
                let s = self.texture_set_mut(set)?;
                let old = if scale == 0 {
                    s.tile_scales.remove(&tile)
                } else {
                    s.tile_scales.insert(tile, scale)
                };
                Ok((
                    Command::SetTileScale {
                        set,
                        tile,
                        scale: old.unwrap_or(0),
                    },
                    Affected::TextureSet { set },
                ))
            }
            Command::SetHeightScale { set, scale } => {
                if !(0.0..=crate::MAX_HEIGHT_SCALE).contains(&scale) {
                    return Err(DocError::InvalidValue(format!("height scale {scale}")));
                }
                let s = self.texture_set_mut(set)?;
                let old = std::mem::replace(&mut s.height_scale, scale);
                Ok((
                    Command::SetHeightScale { set, scale: old },
                    Affected::Stack { set },
                ))
            }
            Command::SetSurface { set, surface } => {
                surface.validate().map_err(DocError::InvalidValue)?;
                let s = self.texture_set_mut(set)?;
                let old = std::mem::replace(&mut s.surface, surface);
                Ok((
                    Command::SetSurface { set, surface: old },
                    // (How it is lit, not what is painted.)
                    Affected::View,
                ))
            }
            Command::SetChannels { set, channels } => {
                let distinct: std::collections::BTreeSet<_> = channels.iter().collect();
                if channels.is_empty() || distinct.len() != channels.len() {
                    return Err(DocError::InvalidValue(
                        "a Texture Set has one or more channels, each once".into(),
                    ));
                }
                let s = self.texture_set_mut(set)?;
                let old = std::mem::replace(&mut s.channels, channels);
                Ok((
                    Command::SetChannels { set, channels: old },
                    Affected::Stack { set },
                ))
            }
            Command::SetChannelName { channel, name } => {
                let old = match name {
                    Some(name) => {
                        self.check_channel_name(channel, &name)?;
                        self.channel_names.insert(channel, name)
                    }
                    None => self.channel_names.remove(&channel),
                };
                Ok((
                    Command::SetChannelName { channel, name: old },
                    Affected::View,
                ))
            }
            Command::SetBaked { set, baked } => {
                if let Some(b) = &baked {
                    b.settings.validate().map_err(DocError::InvalidValue)?;
                }
                let s = self.texture_set_mut(set)?;
                let old = std::mem::replace(&mut s.baked, baked);
                Ok((
                    Command::SetBaked { set, baked: old },
                    Affected::Bake { set },
                ))
            }
            Command::SetBakeSettings { set, settings } => {
                settings.validate().map_err(DocError::InvalidValue)?;
                if let Some(id) = settings.images().find(|id| self.resource(*id).is_none()) {
                    return Err(DocError::NoSuchResource(id));
                }
                let s = self.texture_set_mut(set)?;
                let old = std::mem::replace(&mut s.bake, settings);
                Ok((
                    Command::SetBakeSettings { set, settings: old },
                    Affected::Bake { set },
                ))
            }
            Command::SetView(view) => {
                view.validate().map_err(DocError::InvalidValue)?;
                let old = std::mem::replace(&mut self.view, view);
                Ok((Command::SetView(old), Affected::View))
            }
            Command::SetUvs(uvs) => {
                uvs.iter().try_for_each(|u| u.validate())?;
                let old = std::mem::replace(&mut self.uvs, uvs);
                Ok((Command::SetUvs(old), Affected::Uvs))
            }
            Command::SetSeams(seams) => {
                crate::uvs::check_seams(&seams)?;
                let old = std::mem::replace(&mut self.seams, seams);
                Ok((Command::SetSeams(old), Affected::View))
            }
            Command::SetUnit(unit) => {
                crate::uvs::check_unit(unit)?;
                let old = std::mem::replace(&mut self.unit, unit);
                Ok((Command::SetUnit(old), Affected::View))
            }
            Command::SetLayers { set, layers } => {
                let mut ids = Vec::new();
                layers.iter().for_each(|l| collect_ids(l, &mut ids));
                let count = ids.len();
                ids.sort_unstable();
                ids.dedup();
                if let Some(id) = ids.iter().find(|id| id.0 >= self.next_id) {
                    return Err(DocError::InvalidId(id.0));
                }
                if ids.len() != count {
                    return Err(DocError::InvalidValue("a layer is there twice".into()));
                }
                layers.iter().try_for_each(check_filters)?;
                let s = self.texture_set_mut(set)?;
                let old = std::mem::replace(&mut s.layers, layers);
                Ok((
                    Command::SetLayers { set, layers: old },
                    Affected::Stack { set },
                ))
            }
            Command::AddResource { resource } => {
                if self.resource(resource.id).is_some() {
                    return Err(DocError::DuplicateResource(resource.id));
                }
                if resource.id != ResourceId::of(&resource.data) {
                    return Err(DocError::InvalidValue(
                        "resource identifier does not match its data".into(),
                    ));
                }
                let id = resource.id;
                self.resources.push(resource);
                Ok((Command::RemoveResource { id }, Affected::Resources))
            }
            Command::RemoveResource { id } => {
                if self.resource_in_use(id) {
                    return Err(DocError::ResourceInUse(id));
                }
                let index = self
                    .resources
                    .iter()
                    .position(|r| r.id == id)
                    .ok_or(DocError::NoSuchResource(id))?;
                let resource = self.resources.remove(index);
                Ok((Command::AddResource { resource }, Affected::Resources))
            }
            Command::SetGraph(graph) => {
                let id = graph.id;
                if id.0 >= self.next_id {
                    return Err(DocError::InvalidId(id.0));
                }
                self.check_images(graph.textures())?;
                let old = match self.graphs.iter().position(|g| g.id == id) {
                    Some(at) => Some((at, std::mem::replace(&mut self.graphs[at], *graph))),
                    None => {
                        // (By their identifiers: one that comes back is where it was.)
                        let at = self.graphs.partition_point(|g| g.id < id);
                        self.graphs.insert(at, *graph);
                        None
                    }
                };
                // It, and those it is used in, can still be evaluated.
                if let Err(e) = self.graphs.iter().try_for_each(|g| self.check_graph(g)) {
                    match old {
                        Some((at, g)) => self.graphs[at] = g,
                        None => self.graphs.retain(|g| g.id != id),
                    }
                    return Err(e);
                }
                let inverse = match old {
                    Some((_, g)) => Command::SetGraph(Box::new(g)),
                    None => Command::RemoveGraph(id),
                };
                Ok((inverse, Affected::Resources))
            }
            Command::RemoveGraph(id) => {
                if self.graph_in_use(id) {
                    return Err(DocError::GraphInUse(id));
                }
                let at = self.graphs.iter().position(|g| g.id == id);
                let graph = self.graphs.remove(at.ok_or(DocError::NoSuchGraph(id))?);
                Ok((Command::SetGraph(Box::new(graph)), Affected::Resources))
            }
            Command::SetResourceSource { id, source } => {
                let resource = self
                    .resources
                    .iter_mut()
                    .find(|r| r.id == id)
                    .ok_or(DocError::NoSuchResource(id))?;
                let source = std::mem::replace(&mut resource.source, source);
                Ok((Command::SetResourceSource { id, source }, Affected::View))
            }
            Command::SetMeshFile { path, embed } => {
                let path = std::mem::replace(&mut self.mesh.path, path);
                let embed = std::mem::replace(&mut self.mesh.embed, embed);
                Ok((Command::SetMeshFile { path, embed }, Affected::View))
            }
            Command::Batch(commands) => {
                let mut inverses = Vec::with_capacity(commands.len());
                let mut affected: Option<Affected> = None;
                for cmd in commands {
                    match self.apply(cmd) {
                        Ok((inverse, a)) => {
                            inverses.push(inverse);
                            affected = Some(match affected {
                                None => a,
                                Some(prev) if prev == a => a,
                                Some(Affected::Uvs) => Affected::Uvs,
                                Some(_) if a == Affected::Uvs => a,
                                // Resources and hidden parts are looked at by every refresh.
                                Some(Affected::Resources | Affected::View) => a,
                                Some(prev) if matches!(a, Affected::Resources | Affected::View) => {
                                    prev
                                }
                                // Different kinds or layers: recomposite the whole stack.
                                Some(prev) => match (affected_set(prev), affected_set(a)) {
                                    (Some(set), Some(other)) if set == other => {
                                        Affected::Stack { set }
                                    }
                                    _ => Affected::Stacks,
                                },
                            });
                        }
                        Err(e) => {
                            // Roll back what was applied so the project is unchanged.
                            for inverse in inverses.into_iter().rev() {
                                let _ = self.apply(inverse);
                            }
                            return Err(e);
                        }
                    }
                }
                inverses.reverse();
                let affected =
                    affected.ok_or_else(|| DocError::InvalidValue("empty batch".into()))?;
                Ok((Command::Batch(inverses), affected))
            }
        }
    }
}

/// The Texture Set something happened in, if it is one.
fn affected_set(a: Affected) -> Option<TextureSetId> {
    match a {
        Affected::LayerContent { set, .. }
        | Affected::Strokes { set, .. }
        | Affected::Stack { set }
        | Affected::TextureSet { set }
        | Affected::Bake { set } => Some(set),
        Affected::Stacks | Affected::Resources | Affected::View | Affected::Uvs => None,
    }
}

/// Checks the settings of every filter layer in `layer`.
fn check_filters(layer: &Layer) -> Result<(), DocError> {
    match &layer.content {
        LayerContent::Filter { filter } => filter.validate().map_err(DocError::InvalidValue),
        LayerContent::Group { children } => children.iter().try_for_each(check_filters),
        _ => Ok(()),
    }
}

fn collect_ids(layer: &Layer, out: &mut Vec<LayerId>) {
    out.push(layer.id);
    if let Some(m) = &layer.mask {
        out.extend(m.effects.iter().map(|e| e.id));
    }
    if let LayerContent::Group { children } = &layer.content {
        for c in children {
            collect_ids(c, out);
        }
    }
}

fn layer_mut(p: &mut Project, set: TextureSetId, layer: LayerId) -> Result<&mut Layer, DocError> {
    p.texture_set_mut(set)?
        .layer_mut(layer)
        .ok_or(DocError::NoSuchLayer(layer))
}

fn strokes_mut(
    p: &mut Project,
    set: TextureSetId,
    layer: LayerId,
    target: StrokeTarget,
) -> Result<&mut Vec<Stroke>, DocError> {
    let l = layer_mut(p, set, layer)?;
    match target {
        StrokeTarget::Content => match &mut l.content {
            LayerContent::Paint { strokes } => Ok(strokes),
            _ => Err(DocError::NotAPaintLayer(layer)),
        },
        StrokeTarget::MaskEffect(effect) => match l
            .mask
            .as_mut()
            .and_then(|m| m.effect_mut(effect))
            .map(|e| &mut e.kind)
        {
            Some(MaskEffectKind::Paint { strokes }) => Ok(strokes),
            _ => Err(DocError::NotAPaintLayer(effect)),
        },
    }
}
