//! The canonical project document.
//!
//! Everything here is *authored* state: what the artist did, not what it rasterized to. The
//! document is free of GPU, UI and raster types so it can be tested, scripted and migrated
//! independently.
//!
//! All mutations go through [`Command`]s applied with [`Project::apply`], which returns the
//! inverse command. [`History`] builds undo/redo on that single mutation path.

mod bake;
mod command;
mod decals;
mod filter;
mod history;
mod links;
mod mask;
mod parts;
mod resource;
mod tiled;
mod uvs;
mod view;

pub use bake::{
    BakeMaps, BakeSettings, IdSource, ImportedMap, MAX_BAKE_ANTIALIASING, MadeFrom, MatchMode,
    MeshMapKind, SharedBake, StoredBake, StoredImage, StoredMap,
};
pub use cadmium_painting::ResourceId;
pub use command::{Affected, Command, DocError, StrokeTarget};
pub use filter::{
    FilterKind, LayerFilter, MAX_FILTER_RADIUS, MAX_FILTER_STRENGTH, MAX_GRADIENT_STOPS,
    MAX_SHARPEN_AMOUNT,
};
pub use history::History;
pub use links::{MAX_RESOLVED_LAYERS, is_linked_id, linked_id};
pub use mask::{
    BLUR_OFFSETS, CURVE_IDENTITY, Mask, MaskBase, MaskBlend, MaskEffect, MaskEffectKind, curve,
    levels,
};
pub use parts::LayerParts;
pub use resource::{FileSource, ReadAs, Resource, ResourceKind, base64_bytes};
pub use tiled::TiledMaterial;
pub use uvs::{MadeUvs, ObjectSeams, ObjectUvs, SharedUvs, UNIT_RANGE};
pub use view::{MAX_CAMERAS, ProjectView, SavedCamera};

use cadmium_graph::{Graph, GraphId, GraphUse};
use cadmium_material::{Channel, SurfaceSettings};
use cadmium_painting::{
    ChannelValues, Stroke, SurfaceTexture, TexturePlacement, TextureProjection, WarpGrid,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;
use uuid::Uuid;

/// Current on-disk schema version. Bump on any breaking change and add a migration.
///
/// * 1: flat paint/fill layer stack.
/// * 2: layer groups, layer masks with effect stacks (paint, fill, generators, levels), all
///   blend modes, per-Texture-Set bake settings.
/// * 3: embedded resources (imported brush alphas); brush shape, dynamics and symmetry in
///   stroke brush settings.
/// * 4: painting tools, stroke cameras, projections, stencils, image resources, height relief.
/// * 5: high-poly bake settings (sources, cage, anti-aliasing, map selection) and baked mesh
///   maps stored with each Texture Set.
/// * 6: the mesh embedding choice (projects are ZIP packages from here on; the container is
///   independent of the schema).
/// * 7: filter layers, anchors to the stack's result.
/// * 8 to 10: see `cadmium_project_io`'s migrations.
/// * 11: the bake's skew map (a guide layer of its own kind, its settings, and what a stored
///   bake was made with).
/// * 12: richer brushes (several shapes, grain, variation, tapered ends, new built-in alphas) and
///   paths whose points have a size, an opacity and a handle.
/// * 13: pictures in fill layers and masks, laid on the model by a projection.
/// * 14: saved cameras, hidden parts of the model, and strokes that know what was hidden when
///   they were painted.
/// * 15: linked copies of layers, layers limited to parts of the model, opacity and blending per
///   channel, locked layers and colour labels.
/// * 16: fills cut out by a picture, pictures warped over a grid, ribbons and filled paths, SVG
///   files and text among the images.
/// * 17: UVs made for the model, and how large it is in metres.
/// * 18: files images are from, textures that are not square, what bakes were made of.
/// * 19: OpenPBR's channels, and what the surface of a Texture Set is like all over.
/// * 20: procedural graphs, custom channels, tiled materials.
pub const SCHEMA_VERSION: u32 = 21;

/// Version of the evaluation engine. Procedural and stroke results are reproducible for a given
/// engine version.
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Maximum nesting depth of layer groups.
pub const MAX_GROUP_DEPTH: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TextureSetId(pub u64);

/// Identifies a layer or a mask effect (they share one id space).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LayerId(pub u64);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub schema_version: u32,
    pub engine_version: String,
    pub id: Uuid,
    pub mesh: MeshSource,
    /// Mesh object identity table. [`cadmium_painting::SurfaceRef::object`] indexes into it.
    pub objects: Vec<ObjectRecord>,
    pub texture_sets: Vec<TextureSet>,
    /// Files embedded in the project (imported brush alphas).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resources: Vec<Resource>,
    /// The procedural graphs its fills and masks use.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub graphs: Vec<Graph>,
    /// What the project calls its own channels ([`Channel::CUSTOM`]), where it has a name for them:
    /// the same in every Texture Set, as graphs and copies of layers go from one to another.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub channel_names: BTreeMap<Channel, String>,
    /// Next free identifier for texture sets, layers, mask effects and graphs.
    pub next_id: u64,
    /// In a material file: what the one layer it holds is called in the library.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<MaterialCard>,
    /// Its cameras and what is hidden.
    #[serde(default, skip_serializing_if = "ProjectView::is_default")]
    pub view: ProjectView,
    /// UVs made for the mesh, in place of those its file has.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uvs: Option<SharedUvs>,
    /// Seams marked by hand, for unwrapping.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seams: Vec<ObjectSeams>,
    /// How many metres a length of one in the mesh is.
    #[serde(default = "uvs::metre", skip_serializing_if = "uvs::is_metre")]
    pub unit: f64,
}

/// What a material file says of the material (or mask) it holds.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaterialCard {
    pub name: String,
    /// The group it is shown in (empty: the user's own).
    pub group: String,
    /// Words it is found by.
    pub tags: String,
    /// It is the layer's mask, not the layer.
    pub mask: bool,
}

/// How to reproduce the mesh import.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshSource {
    /// Path as given at import; relative paths are resolved against the project file.
    pub path: PathBuf,
    /// Hex SHA-256 of the file at import time, for change detection. Empty for fixtures.
    pub sha256: String,
    pub uv_set: u32,
    /// Carry the mesh inside the project file (the default), so the project opens without the
    /// original file. Off links the file by path and hash only (for very large meshes).
    #[serde(default = "yes")]
    pub embed: bool,
    /// The mesh's UVs are folded into the 0-1 square when it is read (every triangle moved by
    /// whole units: see `cadmium_mesh::MeshObject::fold_uvs`), rather than painted as UDIM
    /// tiles: for textures that repeat and for shells parked outside the square.
    #[serde(default)]
    pub fold_uvs: bool,
    /// Triangles that reach over an edge of the square are cut there before they are folded, so that
    /// all of them can be painted. (Off in projects from before that was done, whose triangles have
    /// other numbers.)
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cut_uvs: bool,
}

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectRecord {
    /// Stable identity path from the importer.
    pub path: String,
}

/// One Texture Set: the textures for one material slot of the mesh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextureSet {
    pub id: TextureSetId,
    /// Name of the source material slot; the key for re-matching after reimport.
    pub material: String,
    pub resolution: [u32; 2],
    pub channels: Vec<Channel>,
    /// Bottom to top.
    pub layers: Vec<Layer>,
    #[serde(default)]
    pub bake: BakeSettings,
    /// How strongly the height channel shades the normal map (0 = not at all). See
    /// `cadmium_compositor::height_normal`.
    #[serde(default = "one")]
    pub height_scale: f32,
    /// The last bake's maps, saved with the project.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baked: Option<SharedBake>,
    /// UDIM tiles painted below the Texture Set's resolution: tile -> halvings (1 = half the
    /// resolution, 2 = a quarter, ...). Tiles not listed use the full resolution.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tile_scales: BTreeMap<u32, u8>,
    /// What its surface is like where no channel says so.
    #[serde(default, skip_serializing_if = "SurfaceSettings::is_default")]
    pub surface: SurfaceSettings,
}

fn one() -> f32 {
    1.0
}

/// Most halvings of a UDIM tile's resolution ([`TextureSet::tile_scales`]).
pub const MAX_TILE_HALVINGS: u8 = 7;

/// Largest [`TextureSet::height_scale`].
pub const MAX_HEIGHT_SCALE: f32 = 10.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Layer {
    pub id: LayerId,
    #[serde(flatten)]
    pub props: LayerProps,
    pub content: LayerContent,
    /// Optional mask limiting where the layer applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<Mask>,
    /// The parts of the model it is limited to (everywhere without).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parts: Option<LayerParts>,
    /// A fill that games lay over the model themselves, for its detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiled: Option<TiledMaterial>,
    /// A guide: drawn over the model while it is being edited and left out of everything the
    /// Texture Set gives (exports, what the eyedropper picks, what other layers read). The
    /// quick mask is one.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub guide: bool,
    /// What a guide is for.
    #[serde(default, skip_serializing_if = "GuideKind::is_quick_mask")]
    pub guide_kind: GuideKind,
}

/// What a guide layer ([`Layer::guide`]) is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuideKind {
    /// The quick mask: limits the strokes painted after it.
    #[default]
    QuickMask,
    /// The bake's skew map: where it is painted, bake rays leave the paint mesh straight.
    BakeSkew,
}

impl GuideKind {
    fn is_quick_mask(&self) -> bool {
        *self == GuideKind::QuickMask
    }
}

/// Layer attributes that can be edited without touching content.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerProps {
    pub name: String,
    pub visible: bool,
    pub opacity: f32,
    pub blend: BlendMode,
    /// Channels the layer treats differently from the others.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub channels: BTreeMap<Channel, ChannelMix>,
    /// Nothing about the layer (or in it) can be changed but whether it is shown.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub locked: bool,
    /// The colour it is marked with in the layer list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<LabelColor>,
}

impl LayerProps {
    /// What a new layer has.
    pub fn new(name: &str) -> LayerProps {
        LayerProps {
            name: name.to_owned(),
            visible: true,
            opacity: 1.0,
            blend: BlendMode::Normal,
            channels: BTreeMap::new(),
            locked: false,
            color: None,
        }
    }

    /// How the layer combines with `channel` of what is below it: with which opacity and blend
    /// mode, or `None` when it leaves the channel alone. (Normals only blend as Normal:
    /// component-wise modes mean nothing for them.)
    pub fn mix(&self, channel: Channel) -> Option<(f32, BlendMode)> {
        let own = self.channels.get(&channel);
        if own.is_some_and(|m| !m.visible) {
            return None;
        }
        let opacity = self.opacity * own.map_or(1.0, |m| m.opacity);
        let blend = own.and_then(|m| m.blend).unwrap_or(self.blend);
        let blend = if channel == Channel::Normal {
            BlendMode::Normal
        } else {
            blend
        };
        (opacity > 0.0).then_some((opacity, blend))
    }

    /// Whether the opacities are in range. Says which is not.
    fn validate(&self) -> Result<(), String> {
        let range = 0.0..=1.0;
        if !range.contains(&self.opacity) {
            return Err(format!("opacity {}", self.opacity));
        }
        match self
            .channels
            .iter()
            .find(|(_, m)| !range.contains(&m.opacity))
        {
            Some((c, m)) => Err(format!("opacity {} of {}", m.opacity, c.display_name())),
            None => Ok(()),
        }
    }
}

/// How a layer treats one channel, beside how it treats them all.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ChannelMix {
    pub visible: bool,
    /// Times the layer's opacity.
    pub opacity: f32,
    /// Instead of the layer's blend mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blend: Option<BlendMode>,
}

impl Default for ChannelMix {
    fn default() -> Self {
        ChannelMix {
            visible: true,
            opacity: 1.0,
            blend: None,
        }
    }
}

/// A colour layers are marked with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LabelColor {
    Red,
    Orange,
    Yellow,
    Green,
    Blue,
    Purple,
    Grey,
}

impl LabelColor {
    pub const ALL: [LabelColor; 7] = [
        LabelColor::Red,
        LabelColor::Orange,
        LabelColor::Yellow,
        LabelColor::Green,
        LabelColor::Blue,
        LabelColor::Purple,
        LabelColor::Grey,
    ];

    pub fn label(self) -> &'static str {
        match self {
            LabelColor::Red => "Red",
            LabelColor::Orange => "Orange",
            LabelColor::Yellow => "Yellow",
            LabelColor::Green => "Green",
            LabelColor::Blue => "Blue",
            LabelColor::Purple => "Purple",
            LabelColor::Grey => "Gray",
        }
    }
}

/// How a layer combines with what is below it, per channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Overlay,
    Add,
    Subtract,
    Darken,
    Lighten,
    Difference,
    /// The colour of the layer in the lightness and strength of what is below.
    Hue,
    /// How strong the layer's colours are, on those below.
    Saturation,
    /// The layer's colour in the lightness of what is below.
    Color,
    /// The layer's lightness on the colours below.
    Luminosity,
    /// Of groups: put together by itself, then laid as Normal. (A group that is Normal passes what
    /// is below it through to the layers in it.) For other layers the same as Normal.
    Isolated,
}

impl BlendMode {
    /// The modes of groups.
    pub const OF_GROUPS: [BlendMode; 14] = [
        BlendMode::Normal,
        BlendMode::Isolated,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Overlay,
        BlendMode::Add,
        BlendMode::Subtract,
        BlendMode::Darken,
        BlendMode::Lighten,
        BlendMode::Difference,
        BlendMode::Hue,
        BlendMode::Saturation,
        BlendMode::Color,
        BlendMode::Luminosity,
    ];

    /// The modes of all other layers.
    pub const ALL: [BlendMode; 13] = [
        BlendMode::Normal,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Overlay,
        BlendMode::Add,
        BlendMode::Subtract,
        BlendMode::Darken,
        BlendMode::Lighten,
        BlendMode::Difference,
        BlendMode::Hue,
        BlendMode::Saturation,
        BlendMode::Color,
        BlendMode::Luminosity,
    ];

    /// The modes to choose from for a layer that is a `group` or is not.
    pub fn choices(group: bool) -> &'static [BlendMode] {
        match group {
            true => &BlendMode::OF_GROUPS,
            false => &BlendMode::ALL,
        }
    }

    /// What the mode is called for a layer that is a `group` or is not.
    pub fn label_for(self, group: bool) -> &'static str {
        match self {
            BlendMode::Normal if group => "Pass through",
            _ => self.label(),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            BlendMode::Normal => "Normal",
            BlendMode::Multiply => "Multiply",
            BlendMode::Screen => "Screen",
            BlendMode::Overlay => "Overlay",
            BlendMode::Add => "Add",
            BlendMode::Subtract => "Subtract",
            BlendMode::Darken => "Darken",
            BlendMode::Lighten => "Lighten",
            BlendMode::Difference => "Difference",
            BlendMode::Hue => "Hue",
            BlendMode::Saturation => "Saturation",
            BlendMode::Color => "Color",
            BlendMode::Luminosity => "Luminosity",
            BlendMode::Isolated => "Normal",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LayerContent {
    /// Authored strokes, in application order.
    Paint { strokes: Vec<Stroke> },
    /// Channel values over the whole Texture Set: one value each, or a picture.
    Fill {
        values: ChannelValues,
        /// Pictures some channels take instead of their value, and where they lie.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        textures: Option<Box<FillTextures>>,
    },
    /// Child layers, bottom to top, composited in place (pass-through) and then faded by the
    /// group's opacity and mask; or by themselves, and then blended (see [`BlendMode::Isolated`]).
    Group { children: Vec<Layer> },
    /// Changes the result of the layers below (blur, levels, ...), faded by the layer's opacity
    /// and mask and combined by its blend mode.
    Filter { filter: LayerFilter },
    /// What another layer holds, followed as it changes (see [`Project::resolved`]).
    Linked { set: TextureSetId, layer: LayerId },
}

/// The pictures of a fill layer: which channels take one, and where they all lie.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FillTextures {
    pub channels: BTreeMap<Channel, SurfaceTexture>,
    pub placement: TexturePlacement,
    /// A picture that cuts the whole layer out: it is only where this picture is, by its alpha.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape: Option<SurfaceTexture>,
    /// The grid the pictures are stretched over ([`TextureProjection::Warp`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warp: Option<Box<WarpGrid>>,
    /// A graph that gives channels: those it gives, it gives instead of pictures and values.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph: Option<Box<GraphUse>>,
}

impl FillTextures {
    pub fn validate(&self) -> Result<(), String> {
        self.placement.validate()?;
        check_grid(&self.placement, self.warp.as_deref())?;
        if let Some(graph) = &self.graph {
            check_use(graph, &self.placement)?;
        }
        self.pictures().try_for_each(SurfaceTexture::validate)
    }
}

/// What a use of a graph sets are numbers, and the graph is laid in a way graphs can be.
pub(crate) fn check_use(with: &GraphUse, placement: &TexturePlacement) -> Result<(), String> {
    if placement.projection == TextureProjection::Warp {
        return Err("a graph cannot be stretched over a grid of points".into());
    }
    match with
        .values
        .iter()
        .find(|(_, v)| !v.iter().all(|c| c.is_finite()))
    {
        Some((key, _)) => Err(format!("{key} is no number")),
        None => Ok(()),
    }
}

/// A warped picture has a grid, and it is sound.
pub(crate) fn check_grid(
    placement: &TexturePlacement,
    grid: Option<&WarpGrid>,
) -> Result<(), String> {
    match grid {
        Some(g) => g.validate(),
        None if placement.projection == TextureProjection::Warp => {
            Err("a warped picture needs a grid".into())
        }
        None => Ok(()),
    }
}

/// Characters in the name of a channel.
pub const MAX_CHANNEL_NAME: usize = 40;

/// A channel's name as it is compared: its letters and digits.
fn plain_name(name: &str) -> String {
    let letters = name.chars().filter(|c| c.is_alphanumeric());
    letters.flat_map(char::to_lowercase).collect()
}

/// Channels created for new Texture Sets: the metallic/roughness set.
pub const DEFAULT_CHANNELS: [Channel; 5] = [
    Channel::BaseColor,
    Channel::Metallic,
    Channel::Roughness,
    Channel::Normal,
    Channel::Height,
];

impl Project {
    /// Creates a project with one Texture Set per material slot, each holding one empty paint
    /// layer.
    pub fn new(
        mesh: MeshSource,
        object_paths: impl IntoIterator<Item = String>,
        materials: impl IntoIterator<Item = String>,
        resolution: [u32; 2],
    ) -> Project {
        let mut p = Project {
            schema_version: SCHEMA_VERSION,
            engine_version: ENGINE_VERSION.to_owned(),
            id: Uuid::new_v4(),
            mesh,
            objects: object_paths
                .into_iter()
                .map(|path| ObjectRecord { path })
                .collect(),
            texture_sets: Vec::new(),
            resources: Vec::new(),
            graphs: Vec::new(),
            channel_names: BTreeMap::new(),
            next_id: 1,
            material: None,
            view: ProjectView::default(),
            uvs: None,
            seams: Vec::new(),
            unit: 1.0,
        };
        for material in materials {
            p.add_texture_set(material, resolution);
        }
        p
    }

    /// Adds a Texture Set for the material slot `material` as a new project has them: the
    /// usual channels and one empty paint layer. (Not a command: Texture Sets follow the
    /// mesh's materials, when a project is made and when its mesh is replaced.)
    pub fn add_texture_set(&mut self, material: String, resolution: [u32; 2]) -> TextureSetId {
        let id = TextureSetId(self.allocate_id());
        let layer = Layer::paint(LayerId(self.allocate_id()), "Layer 1");
        self.texture_sets.push(TextureSet {
            id,
            material,
            resolution,
            channels: DEFAULT_CHANNELS.to_vec(),
            layers: vec![layer],
            bake: BakeSettings::default(),
            height_scale: 1.0,
            baked: None,
            tile_scales: BTreeMap::new(),
            surface: SurfaceSettings::default(),
        });
        id
    }

    pub fn allocate_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn texture_set(&self, id: TextureSetId) -> Option<&TextureSet> {
        self.texture_sets.iter().find(|s| s.id == id)
    }

    pub(crate) fn texture_set_mut(
        &mut self,
        id: TextureSetId,
    ) -> Result<&mut TextureSet, DocError> {
        self.texture_sets
            .iter_mut()
            .find(|s| s.id == id)
            .ok_or(DocError::NoSuchTextureSet(id))
    }

    /// Checks invariants that deserialized or scripted input might violate.
    pub fn resource(&self, id: ResourceId) -> Option<&Resource> {
        self.resources.iter().find(|r| r.id == id)
    }

    pub fn graph(&self, id: GraphId) -> Option<&Graph> {
        self.graphs.iter().find(|g| g.id == id)
    }

    /// What `channel` is called in this project.
    pub fn channel_name(&self, channel: Channel) -> &str {
        match self.channel_names.get(&channel) {
            Some(name) => name,
            None => channel.display_name(),
        }
    }

    /// The channel called `name` (or known as `name` in files), however it is written:
    /// `Base Color`, `base_color`, `basecolor`.
    pub fn channel_named(&self, name: &str) -> Option<Channel> {
        let plain = plain_name(name);
        let all = || Channel::ALL.into_iter();
        all()
            .find(|c| plain_name(c.key()) == plain)
            .or_else(|| all().find(|c| plain_name(self.channel_name(*c)) == plain))
    }

    /// Whether `name` can be what `channel` is called: only the project's own channels have other
    /// names, and no two channels the same.
    pub fn check_channel_name(&self, channel: Channel, name: &str) -> Result<(), DocError> {
        let wrong = |e: String| Err(DocError::InvalidValue(e));
        if !channel.is_custom() {
            return wrong(format!("{} keeps its name", channel.display_name()));
        }
        let plain = plain_name(name);
        if plain.is_empty() || name.trim() != name || name.chars().count() > MAX_CHANNEL_NAME {
            return wrong(format!("a channel cannot be called {name:?}"));
        }
        let taken = Channel::ALL
            .into_iter()
            .filter(|c| *c != channel)
            .any(|c| plain_name(c.key()) == plain || plain_name(self.channel_name(c)) == plain);
        if taken {
            return wrong(format!("there is a channel {name:?} already"));
        }
        Ok(())
    }

    /// Whether any fill, mask or other graph in the project uses graph `id`.
    pub fn graph_in_use(&self, id: GraphId) -> bool {
        if self.graphs.iter().any(|g| g.uses().any(|u| u == id)) {
            return true;
        }
        let mut used = false;
        for set in &self.texture_sets {
            set.walk(&mut |l, _| used |= l.graph_uses().any(|u| u.graph == id));
        }
        used
    }

    /// Whether any stroke, fill, mask or graph in the project uses resource `id`.
    pub fn resource_in_use(&self, id: ResourceId) -> bool {
        let mut used = self
            .graphs
            .iter()
            .any(|g| g.textures().any(|t| t.image() == Some(id)));
        for set in &self.texture_sets {
            used |= set.bake.images().any(|i| i == id);
            set.walk(&mut |l, _| {
                if used {
                    return;
                }
                used |= l.images().contains(&id);
            });
        }
        used
    }

    pub fn validate(&self) -> Result<(), DocError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(DocError::SchemaVersion(self.schema_version));
        }
        self.view.validate().map_err(DocError::InvalidValue)?;
        uvs::check_unit(self.unit)?;
        if self.mesh.uv_set >= 16 {
            return Err(DocError::InvalidValue(format!(
                "no mesh has a UV set {}",
                self.mesh.uv_set
            )));
        }
        self.uvs.iter().try_for_each(|u| u.validate())?;
        uvs::check_seams(&self.seams)?;
        for (channel, name) in &self.channel_names {
            self.check_channel_name(*channel, name)?;
        }
        let mut resource_ids = std::collections::HashSet::new();
        for r in &self.resources {
            if r.id != ResourceId::of(&r.data) || !resource_ids.insert(r.id) {
                return Err(DocError::InvalidValue(format!(
                    "resource {:?} has a wrong or duplicate identifier",
                    r.name
                )));
            }
        }
        if let Some(set) = self
            .texture_sets
            .iter()
            .find(|s| !(0.0..=MAX_HEIGHT_SCALE).contains(&s.height_scale))
        {
            return Err(DocError::InvalidValue(format!(
                "height scale {} of {:?}",
                set.height_scale, set.material
            )));
        }
        for set in &self.texture_sets {
            set.surface.validate().map_err(|e| {
                DocError::InvalidValue(format!("surface of {:?}: {e}", set.material))
            })?;
            set.bake.validate().map_err(|e| {
                DocError::InvalidValue(format!("bake settings of {:?}: {e}", set.material))
            })?;
            if let Some(b) = &set.baked {
                b.settings.validate().map_err(|e| {
                    DocError::InvalidValue(format!("stored bake of {:?}: {e}", set.material))
                })?;
            }
        }
        let mut missing = None;
        for set in &self.texture_sets {
            let images = set.bake.images().find(|id| !resource_ids.contains(id));
            missing = missing.or(images);
            set.walk(&mut |l, _| {
                if let Some(id) = l.images().into_iter().find(|id| !resource_ids.contains(id)) {
                    missing = Some(id);
                }
            });
        }
        if let Some(id) = missing {
            return Err(DocError::NoSuchResource(id));
        }
        let mut seen = std::collections::HashSet::new();
        for g in &self.graphs {
            if !seen.insert(g.id.0) || g.id.0 >= self.next_id {
                return Err(DocError::InvalidId(g.id.0));
            }
            self.check_graph(g)?;
        }
        for set in &self.texture_sets {
            let mut result = Ok(());
            set.walk(&mut |l, _| {
                if result.is_ok() {
                    result = self.check_uses(l);
                }
            });
            result?;
        }
        let object_count = self.objects.len() as u32;
        let check_strokes = |strokes: &[Stroke], owner: u64| -> Result<(), DocError> {
            let samples = || strokes.iter().flat_map(|s| &s.samples);
            let bad_ref = samples()
                .filter_map(|s| s.surface)
                .any(|r| r.object >= object_count);
            let non_finite = samples().any(|s| !s.position.is_finite() || !s.pressure.is_finite());
            if bad_ref || non_finite {
                return Err(DocError::InvalidValue(format!(
                    "{owner} contains invalid stroke samples"
                )));
            }
            Ok(())
        };
        for set in &self.texture_sets {
            if !seen.insert(set.id.0) || set.id.0 >= self.next_id {
                return Err(DocError::InvalidId(set.id.0));
            }
            let [w, h] = set.resolution;
            if !(1..=16384).contains(&w) || !(1..=16384).contains(&h) {
                return Err(DocError::InvalidResolution(set.resolution));
            }
            if let Some((tile, k)) = set
                .tile_scales
                .iter()
                .find(|(_, k)| **k > MAX_TILE_HALVINGS)
            {
                return Err(DocError::InvalidValue(format!(
                    "tile {tile} is halved {k} times (at most {MAX_TILE_HALVINGS})"
                )));
            }
            let mut result = Ok(());
            set.walk(&mut |layer, depth| {
                if result.is_err() {
                    return;
                }
                result = (|| {
                    if depth >= MAX_GROUP_DEPTH {
                        return Err(DocError::InvalidValue(format!(
                            "layer {} is nested too deeply",
                            layer.id.0
                        )));
                    }
                    if !seen.insert(layer.id.0) || layer.id.0 >= self.next_id {
                        return Err(DocError::InvalidId(layer.id.0));
                    }
                    layer.props.validate().map_err(|e| {
                        DocError::InvalidValue(format!("layer {}: {e}", layer.id.0))
                    })?;
                    if let LayerContent::Paint { strokes } = &layer.content {
                        check_strokes(strokes, layer.id.0)?;
                    }
                    if let LayerContent::Fill {
                        textures: Some(t), ..
                    } = &layer.content
                    {
                        t.validate().map_err(|e| {
                            DocError::InvalidValue(format!("fill layer {}: {e}", layer.id.0))
                        })?;
                    }
                    if let LayerContent::Filter { filter } = &layer.content {
                        filter.validate().map_err(|e| {
                            DocError::InvalidValue(format!("filter layer {}: {e}", layer.id.0))
                        })?;
                    }
                    if let Some(mask) = &layer.mask {
                        for e in &mask.effects {
                            if !seen.insert(e.id.0) || e.id.0 >= self.next_id {
                                return Err(DocError::InvalidId(e.id.0));
                            }
                            if !(0.0..=1.0).contains(&e.opacity) {
                                return Err(DocError::InvalidValue(format!(
                                    "mask effect {} opacity {}",
                                    e.id.0, e.opacity
                                )));
                            }
                            if let MaskEffectKind::Paint { strokes } = &e.kind {
                                check_strokes(strokes, e.id.0)?;
                            }
                        }
                    }
                    Ok(())
                })();
            });
            result?;
        }
        self.check_links()
    }
}

impl TextureSet {
    /// The stack as it is below `layer`: every layer composited before it, with the groups that
    /// contain it kept (their opacity and masks still apply) but cut off at it. `None` if the
    /// layer does not exist.
    pub fn below(&self, layer: LayerId) -> Option<TextureSet> {
        fn cut(layers: &[Layer], id: LayerId) -> Option<Vec<Layer>> {
            for (i, l) in layers.iter().enumerate() {
                if l.id == id {
                    return Some(layers[..i].to_vec());
                }
                if let LayerContent::Group { children } = &l.content
                    && let Some(inner) = cut(children, id)
                {
                    let mut out = layers[..i].to_vec();
                    let mut group = l.clone();
                    group.content = LayerContent::Group { children: inner };
                    out.push(group);
                    return Some(out);
                }
            }
            None
        }
        let layers = cut(&self.layers, layer)?;
        Some(TextureSet {
            layers,
            ..self.clone_shallow()
        })
    }

    /// The set's settings without its layers.
    pub fn clone_shallow(&self) -> TextureSet {
        TextureSet {
            id: self.id,
            material: self.material.clone(),
            resolution: self.resolution,
            channels: self.channels.clone(),
            layers: Vec::new(),
            bake: self.bake.clone(),
            height_scale: self.height_scale,
            baked: self.baked.clone(),
            tile_scales: self.tile_scales.clone(),
            surface: self.surface,
        }
    }

    /// The set as it is with only `alone` shown, and what is in them: every other layer is hidden
    /// but the groups that hold them. For showing, not for saving: strokes are left out.
    pub fn soloed(&self, alone: &[LayerId]) -> TextureSet {
        fn go(layers: &[Layer], alone: &[LayerId], within: bool) -> (Vec<Layer>, bool) {
            let mut any = false;
            let layers = layers
                .iter()
                .map(|l| {
                    let picked = within || alone.contains(&l.id);
                    let mut holds = false;
                    let content = match &l.content {
                        LayerContent::Group { children } => {
                            let (children, found) = go(children, alone, picked);
                            holds = found;
                            LayerContent::Group { children }
                        }
                        LayerContent::Paint { .. } => LayerContent::Paint {
                            strokes: Vec::new(),
                        },
                        other => other.clone(),
                    };
                    let mut props = l.props.clone();
                    // (What is shown alone is shown, hidden or not.)
                    props.visible = holds || alone.contains(&l.id) || (within && l.props.visible);
                    any |= picked || holds;
                    let mask = l.mask.clone().map(|mut m| {
                        for e in &mut m.effects {
                            if let MaskEffectKind::Paint { strokes } = &mut e.kind {
                                strokes.clear();
                            }
                        }
                        m
                    });
                    Layer {
                        id: l.id,
                        props,
                        content,
                        mask,
                        parts: l.parts.clone(),
                        tiled: l.tiled,
                        guide: l.guide,
                        guide_kind: l.guide_kind,
                    }
                })
                .collect();
            (layers, any)
        }
        TextureSet {
            layers: go(&self.layers, alone, false).0,
            ..self.clone_shallow()
        }
    }

    /// The layers composited before `layer`, one after another as they are just below it: what
    /// lies below the groups that hold it, then what lies below it in each. Those groups are not
    /// finished there, so their opacity, mask and parts do not count.
    pub fn just_below(&self, layer: LayerId) -> Option<Vec<Layer>> {
        fn find(layers: &[Layer], id: LayerId, out: &mut Vec<Layer>) -> bool {
            for l in layers {
                if l.id == id {
                    return true;
                }
                if let LayerContent::Group { children } = &l.content {
                    let before = out.len();
                    if find(children, id, out) {
                        return true;
                    }
                    out.truncate(before);
                }
                out.push(l.clone());
            }
            false
        }
        let mut out = Vec::new();
        find(&self.layers, layer, &mut out).then_some(out)
    }

    /// The groups that hold `layer`, the outermost first.
    pub fn ancestors(&self, layer: LayerId) -> Vec<LayerId> {
        let mut out = Vec::new();
        let mut at = layer;
        while let Some((Some(parent), _)) = self.locate(at) {
            out.push(parent);
            at = parent;
        }
        out.reverse();
        out
    }

    /// The locked layer that keeps `layer` from being changed: itself or a group that holds it.
    pub fn lock_on(&self, layer: LayerId) -> Option<&Layer> {
        self.ancestors(layer)
            .into_iter()
            .chain([layer])
            .filter_map(|id| self.layer(id))
            .find(|l| l.props.locked)
    }

    /// Visits every layer depth-first (parents before children), with its nesting depth.
    pub fn walk<'a>(&'a self, f: &mut dyn FnMut(&'a Layer, usize)) {
        fn go<'a>(layers: &'a [Layer], depth: usize, f: &mut dyn FnMut(&'a Layer, usize)) {
            for l in layers {
                f(l, depth);
                if let LayerContent::Group { children } = &l.content {
                    go(children, depth + 1, f);
                }
            }
        }
        go(&self.layers, 0, f);
    }

    /// Every stroke of the Texture Set, to change in place: the paint layers' and those of
    /// the Paint effects of masks, at any depth. (For moving a project to another mesh, not
    /// for editing: nothing is recorded for undo.)
    pub fn for_each_stroke_mut(&mut self, f: &mut dyn FnMut(&mut Stroke)) {
        fn go(layers: &mut [Layer], f: &mut dyn FnMut(&mut Stroke)) {
            for l in layers {
                if let Some(mask) = &mut l.mask {
                    for e in &mut mask.effects {
                        if let MaskEffectKind::Paint { strokes } = &mut e.kind {
                            strokes.iter_mut().for_each(&mut *f);
                        }
                    }
                }
                match &mut l.content {
                    LayerContent::Paint { strokes } => strokes.iter_mut().for_each(&mut *f),
                    LayerContent::Group { children } => go(children, f),
                    _ => {}
                }
            }
        }
        go(&mut self.layers, f);
    }

    /// This set without its layers and its bake.
    pub fn bare(&self) -> TextureSet {
        TextureSet {
            id: self.id,
            material: self.material.clone(),
            resolution: self.resolution,
            channels: self.channels.clone(),
            layers: Vec::new(),
            bake: self.bake.clone(),
            height_scale: self.height_scale,
            baked: None,
            tile_scales: self.tile_scales.clone(),
            surface: self.surface,
        }
    }

    /// Visits where every picture of the set lies (those of fills and of masks), with the grid it
    /// may be stretched over.
    pub fn for_each_placement_mut(
        &mut self,
        f: &mut dyn FnMut(
            &mut cadmium_painting::TexturePlacement,
            &mut Option<Box<cadmium_painting::WarpGrid>>,
        ),
    ) {
        type Visit<'a> = dyn FnMut(
                &mut cadmium_painting::TexturePlacement,
                &mut Option<Box<cadmium_painting::WarpGrid>>,
            ) + 'a;
        fn go(layers: &mut [Layer], f: &mut Visit<'_>) {
            for l in layers {
                for e in l.mask.iter_mut().flat_map(|m| &mut m.effects) {
                    if let MaskEffectKind::Texture {
                        placement, warp, ..
                    } = &mut e.kind
                    {
                        f(placement, warp);
                    } else if let MaskEffectKind::Graph { placement, .. } = &mut e.kind {
                        f(placement, &mut None);
                    }
                }
                match &mut l.content {
                    LayerContent::Fill {
                        textures: Some(t), ..
                    } => f(&mut t.placement, &mut t.warp),
                    LayerContent::Group { children } => go(children, f),
                    _ => {}
                }
            }
        }
        go(&mut self.layers, f);
    }

    /// Finds a layer anywhere in the tree.
    pub fn layer(&self, id: LayerId) -> Option<&Layer> {
        fn find(layers: &[Layer], id: LayerId) -> Option<&Layer> {
            layers.iter().find_map(|l| {
                if l.id == id {
                    Some(l)
                } else if let LayerContent::Group { children } = &l.content {
                    find(children, id)
                } else {
                    None
                }
            })
        }
        find(&self.layers, id)
    }

    pub fn layer_mut(&mut self, id: LayerId) -> Option<&mut Layer> {
        fn find(layers: &mut [Layer], id: LayerId) -> Option<&mut Layer> {
            for l in layers {
                if l.id == id {
                    return Some(l);
                }
                if let LayerContent::Group { children } = &mut l.content
                    && let Some(found) = find(children, id)
                {
                    return Some(found);
                }
            }
            None
        }
        find(&mut self.layers, id)
    }

    /// The parent group (`None` for the root list) and index of a layer.
    pub fn locate(&self, id: LayerId) -> Option<(Option<LayerId>, usize)> {
        fn find(
            layers: &[Layer],
            parent: Option<LayerId>,
            id: LayerId,
        ) -> Option<(Option<LayerId>, usize)> {
            for (i, l) in layers.iter().enumerate() {
                if l.id == id {
                    return Some((parent, i));
                }
                if let LayerContent::Group { children } = &l.content
                    && let Some(found) = find(children, Some(l.id), id)
                {
                    return Some(found);
                }
            }
            None
        }
        find(&self.layers, None, id)
    }

    /// Index of a layer within its own parent list (kept for callers that work on one level).
    pub fn layer_index(&self, id: LayerId) -> Option<usize> {
        self.locate(id).map(|(_, i)| i)
    }

    /// The child list of `parent` (`None` = root).
    pub fn children(&self, parent: Option<LayerId>) -> Option<&Vec<Layer>> {
        match parent {
            None => Some(&self.layers),
            Some(p) => match &self.layer(p)?.content {
                LayerContent::Group { children } => Some(children),
                _ => None,
            },
        }
    }

    pub(crate) fn children_mut(&mut self, parent: Option<LayerId>) -> Option<&mut Vec<Layer>> {
        match parent {
            None => Some(&mut self.layers),
            Some(p) => match &mut self.layer_mut(p)?.content {
                LayerContent::Group { children } => Some(children),
                _ => None,
            },
        }
    }

    /// The layer owning a mask effect, and the effect.
    pub fn mask_effect(&self, effect: LayerId) -> Option<(&Layer, &MaskEffect)> {
        let mut found = None;
        self.walk(&mut |l, _| {
            if found.is_none()
                && let Some(e) = l
                    .mask
                    .as_ref()
                    .and_then(|m| m.effects.iter().find(|e| e.id == effect))
            {
                found = Some((l, e));
            }
        });
        found
    }

    /// Whether an anchor in the mask of layer `owner` can read the stack's result at layer
    /// `target`: the target must be composited before the owner, so it is below it and does not
    /// contain it. Other stack anchors have no effect.
    pub fn stack_anchor_valid(&self, owner: LayerId, target: LayerId) -> bool {
        owner != target
            && !self.is_within(owner, target)
            && self.below(owner).is_some_and(|b| b.layer(target).is_some())
    }

    /// How many levels of groups the stack has (0: no group holds a layer).
    pub fn height(&self) -> usize {
        self.layers.iter().map(Layer::height).max().unwrap_or(0)
    }

    /// How deep the layers directly in `parent` are (0: the top level), if it is a group.
    pub fn depth_in(&self, parent: Option<LayerId>) -> Option<usize> {
        let Some(parent) = parent else {
            return Some(0);
        };
        let mut found = None;
        self.walk(&mut |l, depth| {
            if l.id == parent && l.is_group() {
                found = Some(depth + 1);
            }
        });
        found
    }

    /// Whether `ancestor` contains `id` (or is it).
    pub fn is_within(&self, id: LayerId, ancestor: LayerId) -> bool {
        self.layer(ancestor).is_some_and(|a| {
            let mut hit = a.id == id;
            if let LayerContent::Group { children } = &a.content {
                fn contains(layers: &[Layer], id: LayerId) -> bool {
                    layers.iter().any(|l| l.id == id || matches!(&l.content, LayerContent::Group { children } if contains(children, id)))
                }
                hit |= contains(children, id);
            }
            hit
        })
    }
}

impl Layer {
    /// The strokes of `target`: the layer's own, or those of a paint effect of its mask.
    pub fn strokes_of(&self, target: StrokeTarget) -> Option<&[cadmium_painting::Stroke]> {
        match (target, &self.content) {
            (StrokeTarget::Content, LayerContent::Paint { strokes }) => Some(strokes),
            (StrokeTarget::Content, _) => None,
            (StrokeTarget::MaskEffect(id), _) => match &self.mask.as_ref()?.effect(id)?.kind {
                MaskEffectKind::Paint { strokes } => Some(strokes),
                _ => None,
            },
        }
    }

    /// How many levels of layers the layer holds: 0 unless it is a group with layers in it.
    pub fn height(&self) -> usize {
        match &self.content {
            LayerContent::Group { children } => {
                children.iter().map(|c| c.height() + 1).max().unwrap_or(0)
            }
            _ => 0,
        }
    }

    fn with(id: LayerId, name: &str, content: LayerContent) -> Layer {
        Layer {
            id,
            props: LayerProps::new(name),
            content,
            mask: None,
            parts: None,
            tiled: None,
            guide: false,
            guide_kind: GuideKind::QuickMask,
        }
    }

    pub fn paint(id: LayerId, name: &str) -> Layer {
        Layer::with(
            id,
            name,
            LayerContent::Paint {
                strokes: Vec::new(),
            },
        )
    }

    pub fn fill(id: LayerId, name: &str, values: ChannelValues) -> Layer {
        let textures = None;
        Layer::with(id, name, LayerContent::Fill { values, textures })
    }

    pub fn group(id: LayerId, name: &str, children: Vec<Layer>) -> Layer {
        Layer::with(id, name, LayerContent::Group { children })
    }

    pub fn filter(id: LayerId, name: &str, filter: LayerFilter) -> Layer {
        Layer::with(id, name, LayerContent::Filter { filter })
    }

    /// A linked copy of `layer` in Texture Set `set`.
    pub fn linked(id: LayerId, name: &str, set: TextureSetId, layer: LayerId) -> Layer {
        Layer::with(id, name, LayerContent::Linked { set, layer })
    }

    pub fn is_group(&self) -> bool {
        matches!(self.content, LayerContent::Group { .. })
    }

    /// Whether strokes of this layer's content read the layers below it (clone, smudge or blur
    /// sampling all layers), so the content must be rebuilt when they change.
    pub fn samples_below(&self) -> bool {
        matches!(&self.content, LayerContent::Paint { strokes }
            if strokes.iter().any(|s| s.options.sample_all && s.tool.reads_layer()))
    }

    /// The uses of graphs of this layer itself: its fill's and its mask's (not its children's).
    pub fn graph_uses(&self) -> impl Iterator<Item = &GraphUse> {
        let fill = match &self.content {
            LayerContent::Fill {
                textures: Some(t), ..
            } => t.graph.as_deref(),
            _ => None,
        };
        let effects = self.mask.iter().flat_map(|m| &m.effects);
        fill.into_iter()
            .chain(effects.filter_map(|e| match &e.kind {
                MaskEffectKind::Graph { graph, .. } => Some(&**graph),
                _ => None,
            }))
    }

    /// Calls `f` with every use of a graph in this layer and its children.
    pub fn for_each_graph_mut(&mut self, f: &mut dyn FnMut(&mut GraphUse)) {
        match &mut self.content {
            LayerContent::Fill {
                textures: Some(t), ..
            } => {
                if let Some(graph) = &mut t.graph {
                    f(graph);
                }
            }
            LayerContent::Group { children } => {
                children.iter_mut().for_each(|c| c.for_each_graph_mut(f));
            }
            _ => {}
        }
        for e in self.mask.iter_mut().flat_map(|m| &mut m.effects) {
            if let MaskEffectKind::Graph { graph, .. } = &mut e.kind {
                f(graph);
            }
        }
    }

    /// Puts what the layer, and those in it, hold for each channel on the channel `f` names for it.
    pub fn map_channels(&mut self, f: &dyn Fn(Channel) -> Channel) {
        fn keys<V>(of: &mut BTreeMap<Channel, V>, f: &dyn Fn(Channel) -> Channel) {
            let all = std::mem::take(of).into_iter();
            of.extend(all.map(|(c, v)| (f(c), v)));
        }
        let strokes = |all: &mut Vec<Stroke>| {
            for s in all {
                keys(&mut s.values, f);
                if let Some(p) = &mut s.options.projection {
                    keys(&mut p.images, f);
                }
            }
        };
        keys(&mut self.props.channels, f);
        match &mut self.content {
            LayerContent::Paint { strokes: all } => strokes(all),
            LayerContent::Fill { values, textures } => {
                keys(values, f);
                if let Some(t) = textures {
                    keys(&mut t.channels, f);
                }
            }
            LayerContent::Filter { filter } => {
                filter.channels.iter_mut().for_each(|c| *c = f(*c));
            }
            LayerContent::Group { children } => {
                children.iter_mut().for_each(|c| c.map_channels(f));
            }
            LayerContent::Linked { .. } => {}
        }
        for e in self.mask.iter_mut().flat_map(|m| &mut m.effects) {
            match &mut e.kind {
                MaskEffectKind::Paint { strokes: all } => strokes(all),
                MaskEffectKind::Anchor { channel, .. } => *channel = f(*channel),
                _ => {}
            }
        }
    }

    /// Whether the layer, or one in it, uses a graph.
    pub fn has_graphs(&self) -> bool {
        self.graph_uses().next().is_some()
            || matches!(&self.content, LayerContent::Group { children }
                if children.iter().any(Layer::has_graphs))
    }

    /// The images this layer itself uses: its strokes', its pictures' and its mask's (not its
    /// children's, and not those of the graphs it uses).
    pub fn images(&self) -> Vec<ResourceId> {
        let mut out = Vec::new();
        self.each_stroke(&mut |s| out.extend(s.resources()));
        out.extend(self.texture_images());
        out
    }

    /// Uses, for each image this layer and its children use, the one `f` says.
    pub fn map_images(&mut self, f: &dyn Fn(ResourceId) -> ResourceId) {
        let texture = |t: &mut SurfaceTexture| {
            if let cadmium_painting::TextureSource::Image(id) = &mut t.source {
                *id = f(*id);
            }
        };
        match &mut self.content {
            LayerContent::Paint { strokes } => strokes.iter_mut().for_each(|s| s.map_resources(f)),
            LayerContent::Fill {
                textures: Some(t), ..
            } => {
                let t = &mut **t;
                t.channels
                    .values_mut()
                    .chain(&mut t.shape)
                    .for_each(texture);
            }
            LayerContent::Group { children } => children.iter_mut().for_each(|c| c.map_images(f)),
            _ => {}
        }
        for e in self.mask.iter_mut().flat_map(|m| &mut m.effects) {
            match &mut e.kind {
                MaskEffectKind::Paint { strokes } => {
                    strokes.iter_mut().for_each(|s| s.map_resources(f));
                }
                MaskEffectKind::Texture { texture: t, .. } => texture(t),
                _ => {}
            }
        }
    }

    /// Of [`Layer::images`], those of pictures (of a fill, and of its mask).
    pub fn texture_images(&self) -> Vec<ResourceId> {
        let mut out = Vec::new();
        if let LayerContent::Fill {
            textures: Some(t), ..
        } = &self.content
        {
            out.extend(t.pictures().filter_map(SurfaceTexture::image));
        }
        for e in self.mask.iter().flat_map(|m| &m.effects) {
            if let MaskEffectKind::Texture { texture, .. } = &e.kind {
                out.extend(texture.image());
            }
        }
        out
    }

    /// Visits this layer's own strokes (content and mask paint effects), not its children's.
    pub fn each_stroke(&self, f: &mut dyn FnMut(&Stroke)) {
        if let LayerContent::Paint { strokes } = &self.content {
            strokes.iter().for_each(&mut *f);
        }
        if let Some(mask) = &self.mask {
            for e in &mask.effects {
                if let MaskEffectKind::Paint { strokes } = &e.kind {
                    strokes.iter().for_each(&mut *f);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn project() -> Project {
        Project::new(
            MeshSource {
                path: "fixture:cube".into(),
                sha256: String::new(),
                uv_set: 0,
                embed: true,
                fold_uvs: false,
                cut_uvs: false,
            },
            ["cube".to_owned()],
            ["Side".to_owned(), "Cap".to_owned()],
            [512, 512],
        )
    }

    #[test]
    fn channels_mix_as_the_layer_does_unless_told_otherwise() {
        let mut props = LayerProps::new("Layer");
        props.opacity = 0.5;
        props.blend = BlendMode::Multiply;
        assert_eq!(
            props.mix(Channel::Roughness),
            Some((0.5, BlendMode::Multiply))
        );
        assert_eq!(props.mix(Channel::Normal), Some((0.5, BlendMode::Normal)));
        let own = ChannelMix {
            opacity: 0.5,
            blend: Some(BlendMode::Add),
            ..Default::default()
        };
        props.channels.insert(Channel::Roughness, own);
        props.channels.insert(Channel::Normal, own);
        let off = ChannelMix {
            visible: false,
            ..own
        };
        props.channels.insert(Channel::Metallic, off);
        assert_eq!(props.mix(Channel::Roughness), Some((0.25, BlendMode::Add)));
        assert_eq!(props.mix(Channel::Normal), Some((0.25, BlendMode::Normal)));
        assert_eq!(props.mix(Channel::Metallic), None);
        assert_eq!(props.mix(Channel::Height), Some((0.5, BlendMode::Multiply)));
        props.opacity = 0.0;
        assert_eq!(props.mix(Channel::Height), None);

        // Out of range it is refused; what is as usual is not written.
        let mut p = project();
        let (set, layer) = (p.texture_sets[0].id, p.texture_sets[0].layers[0].id);
        let plain = serde_json::to_string(&p.texture_sets[0].layers[0]).expect("json");
        for key in ["channels", "locked", "color", "parts"] {
            assert!(!plain.contains(key), "{plain}");
        }
        let mut props = LayerProps::new("Layer");
        let bad = ChannelMix {
            opacity: 1.5,
            ..own
        };
        props.channels.insert(Channel::Height, bad);
        let set_props = |props| Command::SetLayerProps { set, layer, props };
        assert!(p.apply(set_props(props.clone())).is_err());
        props.channels.insert(Channel::Height, own);
        p.apply(set_props(props)).expect("in range");
        let text = serde_json::to_string(&p).expect("json");
        assert_eq!(serde_json::from_str::<Project>(&text).expect("back"), p);
    }

    /// bottom, group [ low, inner [ deep ], high ], top
    fn nested() -> (TextureSet, [LayerId; 7]) {
        let mut p = project();
        let ids: [LayerId; 7] = std::array::from_fn(|_| LayerId(p.allocate_id()));
        let [bottom, group, low, inner, deep, high, top] = ids;
        let fill = |id| Layer::fill(id, "Fill", Default::default());
        let within = vec![
            fill(low),
            Layer::group(inner, "Inner", vec![fill(deep)]),
            fill(high),
        ];
        let mut set = p.texture_sets[0].clone();
        set.layers = vec![
            fill(bottom),
            Layer::group(group, "Group", within),
            fill(top),
        ];
        (set, ids)
    }

    #[test]
    fn a_layer_shown_alone_hides_all_but_what_holds_it() {
        let (mut set, [bottom, group, low, inner, deep, high, top]) = nested();
        set.layer_mut(high).expect("layer").props.visible = false;
        let shown = |set: &TextureSet| {
            let mut out = Vec::new();
            set.walk(&mut |l, _| out.extend(l.props.visible.then_some(l.id)));
            out
        };
        assert_eq!(shown(&set.soloed(&[deep])), [group, inner, deep]);
        // A group with what is in it, as far as that is shown.
        assert_eq!(shown(&set.soloed(&[group])), [group, low, inner, deep]);
        // A hidden layer is shown when it is asked for.
        assert_eq!(shown(&set.soloed(&[high, bottom])), [bottom, group, high]);
        assert_eq!(shown(&set.soloed(&[top])), [top]);
    }

    #[test]
    fn layers_know_what_is_below_and_around_them() {
        let (mut set, [bottom, group, low, inner, deep, high, top]) = nested();
        let below = |set: &TextureSet, id| -> Vec<LayerId> {
            let layers = set.just_below(id).expect("a layer");
            layers.iter().map(|l| l.id).collect()
        };
        assert_eq!(below(&set, bottom), []);
        assert_eq!(below(&set, deep), [bottom, low]);
        assert_eq!(below(&set, high), [bottom, low, inner]);
        assert_eq!(below(&set, top), [bottom, group]);
        assert!(set.just_below(LayerId(999)).is_none());
        assert_eq!(set.ancestors(deep), [group, inner]);
        assert_eq!(set.ancestors(top), []);
        assert!(set.lock_on(deep).is_none());
        set.layer_mut(group).expect("group").props.locked = true;
        assert_eq!(set.lock_on(deep).map(|l| l.id), Some(group));
        assert!(set.lock_on(top).is_none());
    }

    #[test]
    fn cameras_and_hidden_parts_are_a_step_to_undo() {
        let mut p = project();
        let set = p.texture_sets[0].id;
        let camera = SavedCamera {
            name: "Front".into(),
            target: [0.0; 3],
            distance: 3.0,
            yaw: 0.0,
            pitch: 0.0,
            fov_y: 0.7,
            ortho: false,
        };
        let mut view = ProjectView {
            cameras: vec![camera.clone()],
            hidden_sets: [set].into(),
            hidden_objects: ["cube".to_owned()].into(),
        };
        assert!(view.hides() && view.free_name("Front") == "Front 2");
        let mut history = History::default();
        let affected = history
            .execute(&mut p, "Hide", Command::SetView(view.clone()))
            .expect("applies");
        assert_eq!(affected, Affected::View);
        // It is in the file, and only when there is something.
        let json = serde_json::to_string(&p).expect("json");
        assert_eq!(serde_json::from_str::<Project>(&json).expect("reads"), p);
        assert!(
            !serde_json::to_string(&project())
                .expect("json")
                .contains("\"view\"")
        );
        history.undo(&mut p).expect("undone");
        assert!(p.view.is_default());
        history.redo(&mut p).expect("again");
        assert_eq!(p.view, view);
        // With another change it does not hide what that one affects.
        let both = Command::Batch(vec![
            Command::SetView(ProjectView::default()),
            Command::SetHeightScale { set, scale: 2.0 },
            Command::SetView(view.clone()),
        ]);
        let (_, affected) = p.apply(both).expect("applies");
        assert_eq!(affected, Affected::Stack { set });
        // Cameras that are nowhere are refused.
        for bad in [f32::NAN, 0.0, -1.0] {
            view.cameras[0].distance = bad;
            assert!(p.apply(Command::SetView(view.clone())).is_err());
        }
        p.view.cameras = vec![SavedCamera {
            fov_y: 9.0,
            ..camera
        }];
        assert!(p.validate().is_err());
    }

    #[test]
    fn new_project_has_one_set_per_material() {
        let p = project();
        assert_eq!(p.texture_sets.len(), 2);
        assert_eq!(p.texture_sets[1].material, "Cap");
        assert_eq!(p.texture_sets[0].layers.len(), 1);
        p.validate().expect("valid");
    }

    #[test]
    fn validate_rejects_duplicate_ids() {
        let mut p = project();
        let dup = p.texture_sets[0].layers[0].clone();
        p.texture_sets[1].layers.push(dup);
        assert!(matches!(p.validate(), Err(DocError::InvalidId(_))));
    }

    #[test]
    fn json_round_trip_with_groups_and_masks() {
        let mut p = project();
        let child = Layer::paint(LayerId(p.allocate_id()), "Inner");
        let mut group = Layer::group(LayerId(p.allocate_id()), "Group", vec![child]);
        let effect = MaskEffect::generator(
            LayerId(p.allocate_id()),
            cadmium_procedural::Generator::defaults()[0],
        );
        group.mask = Some(Mask {
            effects: vec![effect],
            ..Mask::new(MaskBase::Black)
        });
        group.props.blend = BlendMode::Overlay;
        p.texture_sets[0].layers.push(group);
        p.validate().expect("valid");
        let json = serde_json::to_string(&p).expect("serialize");
        let back: Project = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(p, back);
    }

    #[test]
    fn tree_queries() {
        let mut p = project();
        let inner = LayerId(p.allocate_id());
        let gid = LayerId(p.allocate_id());
        p.texture_sets[0]
            .layers
            .push(Layer::group(gid, "G", vec![Layer::paint(inner, "Inner")]));
        let set = &p.texture_sets[0];
        assert_eq!(set.locate(inner), Some((Some(gid), 0)));
        assert_eq!(set.locate(gid), Some((None, 1)));
        assert!(set.is_within(inner, gid));
        assert!(!set.is_within(gid, inner));
        let mut depths = Vec::new();
        set.walk(&mut |l, d| depths.push((l.id, d)));
        assert_eq!(depths.last(), Some(&(inner, 1)));
    }

    #[test]
    fn resources_are_embedded_referenced_and_protected() {
        use cadmium_painting::{BrushAlpha, BrushParams, StrokeSample, Tool};
        let mut p = project();
        let resource = Resource::new("grunge", ResourceKind::BrushAlpha, vec![1, 2, 3, 4, 5]);
        let id = resource.id;
        // A stroke cannot reference a resource the project does not have.
        let set = p.texture_sets[0].id;
        let layer = p.texture_sets[0].layers[0].id;
        let stroke = Stroke {
            view: None,
            options: Default::default(),
            tool: Tool::Paint,
            brush: BrushParams {
                alpha: BrushAlpha::Image(id),
                ..Default::default()
            },
            values: Default::default(),
            seed: 1,
            samples: vec![StrokeSample {
                tangent: None,
                radius: None,
                uv: None,
                position: glam::Vec3::ZERO,
                normal: glam::Vec3::Z,
                view_dir: -glam::Vec3::Z,
                pressure: 1.0,
                time: 0.0,
                surface: None,
                opacity: None,
                segment_start: false,
            }],
        };
        let add_stroke = Command::AddStroke {
            set,
            layer,
            target: StrokeTarget::Content,
            stroke,
        };
        assert_eq!(
            p.apply(add_stroke.clone()),
            Err(DocError::NoSuchResource(id))
        );
        let (undo_add, a) = p
            .apply(Command::AddResource {
                resource: resource.clone(),
            })
            .expect("add");
        assert_eq!(a, Affected::Resources);
        assert_eq!(
            p.apply(Command::AddResource { resource }),
            Err(DocError::DuplicateResource(id))
        );
        let (undo_stroke, _) = p.apply(add_stroke).expect("stroke");
        assert!(p.resource_in_use(id));
        assert_eq!(
            p.apply(Command::RemoveResource { id }),
            Err(DocError::ResourceInUse(id))
        );
        p.validate().expect("valid");
        // Serialization round-trips the embedded bytes.
        let json = serde_json::to_string(&p).expect("json");
        assert!(json.contains("\"data\":\"AQIDBAU=\""), "base64 payload");
        let back: Project = serde_json::from_str(&json).expect("parse");
        assert_eq!(back, p);
        // Undo in order: the stroke, then the resource.
        p.apply(undo_stroke).expect("undo stroke");
        p.apply(undo_add).expect("undo add");
        assert!(p.resources.is_empty());
        // A tampered identifier is rejected.
        let mut bad = Resource::new("x", ResourceKind::BrushAlpha, vec![9]);
        bad.id = ResourceId(1);
        p.resources.push(bad);
        assert!(matches!(p.validate(), Err(DocError::InvalidValue(_))));
    }

    #[test]
    fn below_cuts_the_stack_at_a_layer() {
        let mut p = project();
        let id = |p: &mut Project| LayerId(p.allocate_id());
        let a = Layer::paint(id(&mut p), "A");
        let b = Layer::paint(id(&mut p), "B");
        let c = Layer::paint(id(&mut p), "C");
        let (bid, cid) = (b.id, c.id);
        let mut group = Layer::group(id(&mut p), "G", vec![b, c]);
        group.props.opacity = 0.5;
        let top = Layer::paint(id(&mut p), "Top");
        let top_id = top.id;
        let set = &mut p.texture_sets[0];
        set.layers = vec![a.clone(), group, top];
        // Inside a group: the layers before the group, then the group cut at the layer.
        let below = set.below(cid).expect("below");
        assert_eq!(below.layers.len(), 2);
        assert_eq!(below.layers[0].id, a.id);
        match &below.layers[1].content {
            LayerContent::Group { children } => {
                assert_eq!(children.iter().map(|l| l.id).collect::<Vec<_>>(), vec![bid]);
            }
            _ => panic!("group kept"),
        }
        assert_eq!(
            below.layers[1].props.opacity, 0.5,
            "group settings still apply"
        );
        // The bottom layer of a group sees an empty group; the top layer sees everything else.
        assert!(matches!(&set.below(bid).expect("below").layers[1].content,
            LayerContent::Group { children } if children.is_empty()));
        assert_eq!(set.below(top_id).expect("below").layers.len(), 2);
        assert!(set.below(a.id).expect("below").layers.is_empty());
        assert!(set.below(LayerId(999)).is_none());
    }

    #[test]
    fn filter_layers_round_trip_and_are_validated() {
        let mut p = project();
        let set = p.texture_sets[0].id;
        let blur = LayerFilter::new(FilterKind::Blur { radius: 0.01 }, vec![Channel::Roughness]);
        let layer = Layer::filter(LayerId(p.allocate_id()), "Blur", blur.clone());
        let id = layer.id;
        p.apply(Command::InsertLayer {
            set,
            parent: None,
            index: 1,
            layer,
        })
        .expect("insert");
        p.validate().expect("valid");
        let json = serde_json::to_string(&p).expect("json");
        assert!(json.contains("\"kind\":\"filter\""), "{json}");
        let back: Project = serde_json::from_str(&json).expect("parse");
        assert_eq!(back, p);
        // Out-of-range settings are refused, and the layer stays a filter.
        let bad = LayerFilter::new(FilterKind::Blur { radius: 1.0 }, vec![]);
        let set_bad = Command::SetLayerContent {
            set,
            layer: id,
            content: LayerContent::Filter {
                filter: bad.clone(),
            },
        };
        assert!(matches!(p.apply(set_bad), Err(DocError::InvalidValue(_))));
        let insert_bad = Command::InsertLayer {
            set,
            parent: None,
            index: 0,
            layer: Layer::filter(LayerId(p.allocate_id()), "Bad", bad),
        };
        assert!(matches!(
            p.apply(insert_bad),
            Err(DocError::InvalidValue(_))
        ));
        assert!(matches!(
            p.texture_sets[0].layer(id).map(|l| &l.content),
            Some(LayerContent::Filter { filter }) if *filter == blur
        ));
    }

    #[test]
    fn stack_anchors_read_only_layers_composited_before_their_owner() {
        let mut p = project();
        let id = |p: &mut Project| LayerId(p.allocate_id());
        let a = Layer::paint(id(&mut p), "A");
        let b = Layer::paint(id(&mut p), "B");
        let (aid, bid) = (a.id, b.id);
        let group = Layer::group(id(&mut p), "G", vec![b]);
        let gid = group.id;
        let top = Layer::paint(id(&mut p), "Top");
        let top_id = top.id;
        let set = &mut p.texture_sets[0];
        set.layers = vec![a, group, top];
        assert!(set.stack_anchor_valid(top_id, aid));
        assert!(set.stack_anchor_valid(top_id, gid));
        assert!(set.stack_anchor_valid(top_id, bid));
        assert!(set.stack_anchor_valid(bid, aid));
        // Not itself, not a layer above, not a group holding the owner, not inside the group
        // whose mask is anchored.
        assert!(!set.stack_anchor_valid(top_id, top_id));
        assert!(!set.stack_anchor_valid(aid, top_id));
        assert!(!set.stack_anchor_valid(bid, gid));
        assert!(!set.stack_anchor_valid(gid, bid));
        // Old projects' anchors read paint.
        let old: MaskEffectKind =
            serde_json::from_str(r#"{"kind":"anchor","layer":3,"channel":"height"}"#)
                .expect("parse");
        assert_eq!(
            old,
            MaskEffectKind::Anchor {
                layer: LayerId(3),
                channel: Channel::Height,
                stack: false
            }
        );
        let json = serde_json::to_string(&old).expect("json");
        assert!(
            !json.contains("stack"),
            "paint anchors save as before: {json}"
        );
    }

    #[test]
    fn height_scale_is_undoable_and_validated() {
        let mut p = project();
        let set = p.texture_sets[0].id;
        assert_eq!(p.texture_sets[0].height_scale, 1.0);
        let (undo, affected) = p
            .apply(Command::SetHeightScale { set, scale: 2.5 })
            .expect("set");
        assert_eq!(affected, Affected::Stack { set });
        assert_eq!(p.texture_sets[0].height_scale, 2.5);
        p.apply(undo).expect("undo");
        assert_eq!(p.texture_sets[0].height_scale, 1.0);
        for bad in [-0.1, MAX_HEIGHT_SCALE + 1.0, f32::NAN] {
            assert!(
                p.apply(Command::SetHeightScale { set, scale: bad })
                    .is_err()
            );
        }
        p.texture_sets[0].height_scale = f32::INFINITY;
        assert!(matches!(p.validate(), Err(DocError::InvalidValue(_))));
    }

    #[test]
    fn projection_and_stencil_images_are_protected_resources() {
        use cadmium_painting::{Placement, Projection, Stencil, StrokeSample, Tool};
        let mut p = project();
        let photo = Resource::new("photo", ResourceKind::Image, vec![7; 16]);
        let mask = Resource::new("mask", ResourceKind::Image, vec![8; 16]);
        let (pid, mid) = (photo.id, mask.id);
        let set = p.texture_sets[0].id;
        let layer = p.texture_sets[0].layers[0].id;
        let mut stroke = Stroke {
            view: None,
            options: Default::default(),
            tool: Tool::Paint,
            brush: Default::default(),
            values: Default::default(),
            seed: 1,
            samples: vec![StrokeSample {
                tangent: None,
                radius: None,
                uv: None,
                position: glam::Vec3::ZERO,
                normal: glam::Vec3::Z,
                view_dir: -glam::Vec3::Z,
                pressure: 1.0,
                time: 0.0,
                surface: None,
                opacity: None,
                segment_start: false,
            }],
        };
        stroke.options.projection = Some(Projection {
            space: Default::default(),
            images: [(cadmium_material::Channel::BaseColor, pid)].into(),
            placement: Placement::default(),
        });
        stroke.options.stencil = Some(Stencil {
            image: mid,
            placement: Placement::default(),
            invert: false,
        });
        let add = Command::AddStroke {
            set,
            layer,
            target: StrokeTarget::Content,
            stroke,
        };
        p.apply(Command::AddResource { resource: photo })
            .expect("photo");
        assert_eq!(p.apply(add.clone()), Err(DocError::NoSuchResource(mid)));
        p.apply(Command::AddResource { resource: mask })
            .expect("mask");
        p.apply(add).expect("stroke");
        for id in [pid, mid] {
            assert!(p.resource_in_use(id));
            assert_eq!(
                p.apply(Command::RemoveResource { id }),
                Err(DocError::ResourceInUse(id))
            );
        }
        p.validate().expect("valid");
        let back: Project =
            serde_json::from_str(&serde_json::to_string(&p).expect("json")).expect("parse");
        assert_eq!(back, p);
        // Validation catches a stroke whose image went missing.
        p.resources.retain(|r| r.id != mid);
        assert_eq!(p.validate(), Err(DocError::NoSuchResource(mid)));
    }
}
