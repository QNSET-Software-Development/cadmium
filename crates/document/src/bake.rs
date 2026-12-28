//! Mesh-map bake settings and baked maps stored with the project.
//!
//! A bake projects one or more high-poly meshes onto the paint mesh (or bakes the paint mesh
//! itself when there are none) and produces per-texel mesh maps. The maps are stored in the
//! project so they survive without the high-poly files.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

/// The mesh maps a bake produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeshMapKind {
    /// Tangent-space normal (MikkTSpace, OpenGL convention) of the high poly.
    Normal,
    /// World-space normal of the high poly.
    WorldNormal,
    /// World position, normalized to the paint mesh's bounding box.
    Position,
    /// Distance between the high and low poly (0.5 = on the low poly, above = outward).
    Height,
    /// Colour identifying high-poly parts (see [`IdSource`]).
    Id,
    AmbientOcclusion,
    Curvature,
    Thickness,
    /// Where the high poly was found (1) or missed (0), averaged over a texel's samples; 1
    /// everywhere without a high poly.
    Opacity,
    /// The mean unoccluded direction of the ambient-occlusion rays, in tangent space like
    /// [`MeshMapKind::Normal`].
    BentNormal,
}

impl MeshMapKind {
    pub const ALL: [MeshMapKind; 10] = [
        MeshMapKind::Normal,
        MeshMapKind::WorldNormal,
        MeshMapKind::Position,
        MeshMapKind::Height,
        MeshMapKind::Id,
        MeshMapKind::AmbientOcclusion,
        MeshMapKind::Curvature,
        MeshMapKind::Thickness,
        MeshMapKind::Opacity,
        MeshMapKind::BentNormal,
    ];

    pub fn label(self) -> &'static str {
        match self {
            MeshMapKind::Normal => "Normal",
            MeshMapKind::WorldNormal => "World space normal",
            MeshMapKind::Position => "Position",
            MeshMapKind::Height => "Height",
            MeshMapKind::Id => "ID",
            MeshMapKind::AmbientOcclusion => "Ambient occlusion",
            MeshMapKind::Curvature => "Curvature",
            MeshMapKind::Thickness => "Thickness",
            MeshMapKind::Opacity => "Opacity",
            MeshMapKind::BentNormal => "Bent normal",
        }
    }

    /// File-name suffix for exported maps.
    pub fn file_suffix(self) -> &'static str {
        match self {
            MeshMapKind::Normal => "normal_base",
            MeshMapKind::WorldNormal => "world_space_normals",
            MeshMapKind::Position => "position",
            MeshMapKind::Height => "height_base",
            MeshMapKind::Id => "id",
            MeshMapKind::AmbientOcclusion => "ambient_occlusion",
            MeshMapKind::Curvature => "curvature",
            MeshMapKind::Thickness => "thickness",
            MeshMapKind::Opacity => "opacity",
            MeshMapKind::BentNormal => "bent_normals",
        }
    }
}

/// Which maps a bake computes. Maps left out keep their previous result (or a neutral value
/// when there is none).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BakeMaps {
    pub normal: bool,
    pub world_normal: bool,
    pub position: bool,
    pub height: bool,
    pub id: bool,
    pub ao: bool,
    pub curvature: bool,
    pub thickness: bool,
    pub opacity: bool,
    pub bent_normal: bool,
}

impl Default for BakeMaps {
    fn default() -> Self {
        BakeMaps {
            normal: true,
            world_normal: true,
            position: true,
            height: true,
            id: true,
            ao: true,
            curvature: true,
            thickness: true,
            opacity: true,
            bent_normal: true,
        }
    }
}

impl BakeMaps {
    pub const NONE: BakeMaps = BakeMaps {
        normal: false,
        world_normal: false,
        position: false,
        height: false,
        id: false,
        ao: false,
        curvature: false,
        thickness: false,
        opacity: false,
        bent_normal: false,
    };

    /// Whether any of them is made texel by texel with rays (curvature is made of the others).
    pub fn needs_projection(&self) -> bool {
        BakeMaps {
            curvature: false,
            ..*self
        } != BakeMaps::NONE
    }

    pub fn get(&self, kind: MeshMapKind) -> bool {
        match kind {
            MeshMapKind::Normal => self.normal,
            MeshMapKind::WorldNormal => self.world_normal,
            MeshMapKind::Position => self.position,
            MeshMapKind::Height => self.height,
            MeshMapKind::Id => self.id,
            MeshMapKind::AmbientOcclusion => self.ao,
            MeshMapKind::Curvature => self.curvature,
            MeshMapKind::Thickness => self.thickness,
            MeshMapKind::Opacity => self.opacity,
            MeshMapKind::BentNormal => self.bent_normal,
        }
    }

    pub fn get_mut(&mut self, kind: MeshMapKind) -> &mut bool {
        match kind {
            MeshMapKind::Normal => &mut self.normal,
            MeshMapKind::WorldNormal => &mut self.world_normal,
            MeshMapKind::Position => &mut self.position,
            MeshMapKind::Height => &mut self.height,
            MeshMapKind::Id => &mut self.id,
            MeshMapKind::AmbientOcclusion => &mut self.ao,
            MeshMapKind::Curvature => &mut self.curvature,
            MeshMapKind::Thickness => &mut self.thickness,
            MeshMapKind::Opacity => &mut self.opacity,
            MeshMapKind::BentNormal => &mut self.bent_normal,
        }
    }
}

/// What gives high-poly parts their ID colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdSource {
    /// One colour per high-poly object (hashed from its name).
    #[default]
    Object,
    /// One colour per high-poly material.
    Material,
    /// The high poly's vertex colours (white where it has none).
    VertexColor,
}

impl IdSource {
    pub const ALL: [IdSource; 3] = [IdSource::Object, IdSource::Material, IdSource::VertexColor];

    pub fn label(self) -> &'static str {
        match self {
            IdSource::Object => "Mesh name",
            IdSource::Material => "Material",
            IdSource::VertexColor => "Vertex color",
        }
    }
}

/// How low-poly parts find their high-poly counterparts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchMode {
    /// Rays hit any high-poly part.
    #[default]
    Always,
    /// Rays from a low-poly object only hit high-poly objects with the same name, once the
    /// low and high suffixes are removed (`bolt_low` matches `bolt_high`).
    ByName,
}

/// A map that was baked elsewhere, which takes the place of one that would be baked here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportedMap {
    /// The pictures (of the project's resources), by UDIM tile; 1001 for a Texture Set without.
    pub tiles: BTreeMap<u32, crate::ResourceId>,
    /// A normal map with its green the other way round (DirectX).
    #[serde(default, skip_serializing_if = "is_false")]
    pub directx: bool,
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// Settings for baking mesh maps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BakeSettings {
    /// Rays per texel for ambient occlusion.
    pub ao_rays: u32,
    /// Occlusion search distance as a fraction of the model size.
    pub ao_distance: f32,
    /// Width over which edges and cavities register in the curvature map, as a fraction of the
    /// model size.
    pub curvature_width: f32,
    /// Rays per texel for thickness.
    pub thickness_rays: u32,
    /// Thickness search distance as a fraction of the model size.
    pub thickness_distance: f32,
    /// High-poly mesh files projected onto the paint mesh, as given (relative paths resolve
    /// against the project file). Empty: the paint mesh is its own source.
    pub high_poly: Vec<String>,
    pub match_mode: MatchMode,
    pub low_suffix: String,
    pub high_suffix: String,
    /// How far outside the low poly rays start, as a fraction of the model size.
    pub frontal_distance: f32,
    /// How far inside the low poly rays reach, as a fraction of the model size.
    pub rear_distance: f32,
    /// Cast rays along normals averaged across hard edges, so split vertices do not leave gaps.
    pub average_normals: bool,
    /// A cage mesh (the paint mesh's topology, pushed outward): rays start on it instead of at
    /// the frontal distance.
    pub cage: Option<String>,
    /// Save the high-poly and cage meshes in the project, so it can be re-baked without the
    /// files (the files are still used while they exist).
    pub embed_sources: bool,
    /// Without a cage mesh: make a cage that hugs the high poly (rays start just outside the
    /// nearest high-poly surface, up to the frontal distance; see
    /// `cadmium_baking::auto_cage`).
    pub auto_cage: bool,
    /// Samples per texel side (1 = one sample; 2, 3 or 4 = 4, 9 or 16 samples).
    pub antialiasing: u32,
    /// Ignore hits on high-poly faces that point away from the ray's origin.
    pub ignore_backfaces: bool,
    pub id_source: IdSource,
    pub maps: BakeMaps,
    /// Where the skew map is painted, rays leave the paint mesh straight (along its faces'
    /// own normals). Near hard edges that opens gaps between the faces: with this on, rays
    /// there keep their smoothed directions.
    pub skew_protect_edges: bool,
    /// How far from a hard edge rays are kept smoothed, as a fraction of the model size.
    pub skew_edge_distance: f32,
    /// How abruptly the protection ends: 0 fades over the whole distance, towards 1 it ends
    /// at once, half way.
    pub skew_edge_contrast: f32,
    /// Bake again when the skew map has been painted (when painting it is done).
    pub skew_rebake: bool,
    /// Maps that were baked elsewhere: they are read, not baked.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub imported: BTreeMap<MeshMapKind, ImportedMap>,
}

impl Default for BakeSettings {
    fn default() -> Self {
        BakeSettings {
            ao_rays: 48,
            ao_distance: 0.25,
            curvature_width: 0.02,
            thickness_rays: 16,
            thickness_distance: 0.3,
            high_poly: Vec::new(),
            match_mode: MatchMode::Always,
            low_suffix: "_low".into(),
            high_suffix: "_high".into(),
            frontal_distance: 0.01,
            rear_distance: 0.01,
            average_normals: true,
            cage: None,
            auto_cage: false,
            embed_sources: false,
            antialiasing: 1,
            ignore_backfaces: true,
            id_source: IdSource::Object,
            maps: BakeMaps::default(),
            skew_protect_edges: true,
            skew_edge_distance: 0.01,
            skew_edge_contrast: 0.5,
            skew_rebake: true,
            imported: BTreeMap::new(),
        }
    }
}

/// Largest [`BakeSettings::antialiasing`].
pub const MAX_BAKE_ANTIALIASING: u32 = 4;

impl BakeSettings {
    /// Checks value ranges; the message names the first bad setting.
    pub fn validate(&self) -> Result<(), String> {
        let fraction = |v: f32| v.is_finite() && v > 0.0 && v <= 10.0;
        if !(1..=MAX_BAKE_ANTIALIASING).contains(&self.antialiasing) {
            return Err(format!("antialiasing {}", self.antialiasing));
        }
        for (name, v) in [
            ("ambient occlusion distance", self.ao_distance),
            ("curvature width", self.curvature_width),
            ("thickness distance", self.thickness_distance),
            ("frontal distance", self.frontal_distance),
            ("rear distance", self.rear_distance),
        ] {
            if !fraction(v) {
                return Err(format!("{name} {v}"));
            }
        }
        if self.ao_rays == 0 || self.thickness_rays == 0 {
            return Err("ray counts must be positive".into());
        }
        let d = self.skew_edge_distance;
        if !(d.is_finite() && (0.0..=10.0).contains(&d)) {
            return Err(format!("skew edge distance {d}"));
        }
        let c = self.skew_edge_contrast;
        if !(c.is_finite() && (0.0..=1.0).contains(&c)) {
            return Err(format!("skew edge contrast {c}"));
        }
        Ok(())
    }

    /// What identifies the settings map `kind` depends on. The files are not in it (they may have
    /// moved, or changed while their names did not), nor is the skew map (see
    /// [`BakeSettings::skew_fingerprint`]).
    pub fn fingerprint(&self, kind: MeshMapKind) -> u64 {
        if let Some(map) = self.imported.get(&kind) {
            let bytes = serde_json::to_vec(&("imported", map)).unwrap_or_default();
            return crate::ResourceId::of(&bytes).0;
        }
        let plain = BakeSettings::default();
        let mut s = BakeSettings {
            high_poly: Vec::new(),
            cage: None,
            embed_sources: plain.embed_sources,
            maps: plain.maps,
            skew_protect_edges: plain.skew_protect_edges,
            skew_edge_distance: plain.skew_edge_distance,
            skew_edge_contrast: plain.skew_edge_contrast,
            skew_rebake: plain.skew_rebake,
            imported: BTreeMap::new(),
            ..self.clone()
        };
        if !matches!(
            kind,
            MeshMapKind::AmbientOcclusion | MeshMapKind::BentNormal
        ) {
            (s.ao_rays, s.ao_distance) = (plain.ao_rays, plain.ao_distance);
        }
        if kind != MeshMapKind::Thickness {
            s.thickness_rays = plain.thickness_rays;
            s.thickness_distance = plain.thickness_distance;
        }
        if kind != MeshMapKind::Curvature {
            s.curvature_width = plain.curvature_width;
        }
        if kind != MeshMapKind::Id {
            s.id_source = plain.id_source;
        }
        if !self.has_high_poly() {
            s.match_mode = plain.match_mode;
            s.low_suffix = plain.low_suffix;
            s.high_suffix = plain.high_suffix;
            s.frontal_distance = plain.frontal_distance;
            s.rear_distance = plain.rear_distance;
            s.auto_cage = plain.auto_cage;
        }
        let sources = (self.has_high_poly(), self.cage.is_some());
        let bytes = serde_json::to_vec(&(s, sources)).unwrap_or_default();
        crate::ResourceId::of(&bytes).0
    }

    /// What identifies the skew map `painted` (0: none) as these settings use it.
    pub fn skew_fingerprint(&self, painted: u64) -> u64 {
        if painted == 0 {
            return 0;
        }
        let mut bytes = painted.to_le_bytes().to_vec();
        bytes.push(u8::from(self.skew_protect_edges));
        if self.skew_protect_edges {
            bytes.extend(self.skew_edge_distance.to_le_bytes());
            bytes.extend(self.skew_edge_contrast.to_le_bytes());
        }
        crate::ResourceId::of(&bytes).0.max(1)
    }

    /// These settings for what is baked here alone, without the maps from elsewhere.
    pub fn baked_here(&self) -> BakeSettings {
        let mut s = BakeSettings {
            imported: BTreeMap::new(),
            ..self.clone()
        };
        for kind in self.imported.keys() {
            *s.maps.get_mut(*kind) = false;
        }
        s
    }

    /// The pictures of maps that were baked elsewhere.
    pub fn images(&self) -> impl Iterator<Item = crate::ResourceId> {
        let all = self.imported.values();
        all.flat_map(|m| m.tiles.values().copied())
    }

    /// Whether the bake projects other meshes onto the paint mesh.
    pub fn has_high_poly(&self) -> bool {
        !self.high_poly.is_empty()
    }
}

/// One baked map, losslessly encoded as a PNG (see `cadmium_baking` for the encodings).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredMap {
    pub kind: MeshMapKind,
    #[serde(with = "crate::base64_bytes")]
    pub png: Vec<u8>,
}

/// What a baked map was made from: when it is the same now, making it again gives the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MadeFrom {
    /// The settings it depends on ([`BakeSettings::fingerprint`]).
    pub settings: u64,
    /// The paint mesh, the high polys and the cage (0: not known).
    pub sources: u64,
    /// The skew map ([`BakeSettings::skew_fingerprint`]; 0: none).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub skew: u64,
}

/// An image of a bake that is not one of its maps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredImage {
    #[serde(with = "crate::base64_bytes")]
    pub png: Vec<u8>,
}

/// Baked mesh maps saved with a Texture Set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredBake {
    /// The settings the maps were baked with.
    pub settings: BakeSettings,
    pub resolution: [u32; 2],
    /// Bounding box the position map is normalized to: min xyz, then max xyz.
    pub bounds: [f32; 6],
    pub maps: Vec<StoredMap>,
    /// The UDIM tile sizes the maps were baked with ([`crate::TextureSet::tile_scales`]): the
    /// maps fit only that atlas layout.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tile_scales: BTreeMap<u32, u8>,
    /// What identifies the skew map the maps were baked with (0: none), to tell when it has
    /// been painted since.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub skew: u64,
    /// What each map was made from. (Bakes from before schema 18 do not say.)
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub made: BTreeMap<MeshMapKind, MadeFrom>,
    /// How far the skew map `skew` turned the rays of each texel (16-bit gray); none where it
    /// turned none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turned: Option<StoredImage>,
}

impl StoredBake {
    /// What map `kind` was made from, as far as it is known.
    pub fn made_from(&self, kind: MeshMapKind) -> MadeFrom {
        if self.made.is_empty() {
            return MadeFrom {
                settings: self.settings.fingerprint(kind),
                sources: 0,
                skew: self.settings.skew_fingerprint(self.skew),
            };
        }
        self.made.get(&kind).copied().unwrap_or_default()
    }
}

fn is_zero(v: &u64) -> bool {
    *v == 0
}

/// Shared so cloning a Texture Set (undo, layer-below snapshots) does not copy the maps.
pub type SharedBake = Arc<StoredBake>;
