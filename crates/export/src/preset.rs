//! Export presets (output templates): which files an export writes, and which channel or baked
//! map feeds each component of each file. A preset can pack several sources into one file (the
//! occlusion/roughness/metallic maps game engines expect) and invert a source (smoothness from
//! roughness). Built-in presets cover separate maps, glTF, Unreal Engine and Unity; users save
//! their own.
//!
//! Exporting is split so that GPU readback can stay on the thread that owns the GPU:
//! [`required_sources`] lists what a Texture Set's export reads, the caller turns each into a
//! [`Plane`] of encoded values, and [`write_set`] packs, pads, resizes and writes the files.

use crate::ExportError;
use cadmium_document::MeshMapKind;
use cadmium_image_io::{BitDepth, FileFormat, Layout, write_image_bands};
use cadmium_material::normal::{self, NormalConvention};
use cadmium_material::space::ColorSpace;
use cadmium_material::{Channel, Semantics, color};
use cadmium_painting::dilate::dilate_u16;
use glam::{Vec3, Vec4};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

/// Where one component of an output file comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// Component `component` (0 = R ... 3 = A) of a material channel, encoded for files: sRGB for
    /// colour channels, the preset's normal convention for normals, mid-grey-centred height.
    /// Single-value channels ignore `component`.
    Channel {
        channel: Channel,
        component: u8,
    },
    /// The ambient occlusion channel multiplied by the baked ambient occlusion (each 1 when
    /// absent): what engines expect in an occlusion map.
    Occlusion,
    /// A baked single-value mesh map (ambient occlusion, curvature, thickness, height, opacity).
    MeshMap(MeshMapKind),
    /// Constant 0 or 1.
    Zero,
    One,
    /// Component `component` of the **diffuse** colour of the specular/glossiness workflow:
    /// base colour where the surface is not metal, black where it is
    /// (`base * (1 - metallic)`, in linear light, written sRGB).
    Diffuse {
        component: u8,
    },
    /// Component `component` of the **specular** colour of the specular/glossiness workflow:
    /// the 4 % of a dielectric where the surface is not metal, the base colour where it is
    /// (`0.04 * (1 - metallic) + base * metallic`, in linear light, written sRGB).
    /// (Glossiness is roughness, inverted: an inverted input.)
    Specular {
        component: u8,
    },
    /// Component `component` of the fuzz colour times how much fuzz there is, written sRGB: what
    /// glTF calls sheen.
    Sheen {
        component: u8,
    },
    /// The direction highlights are stretched in, as glTF has it: the cosine (component 0) or sine
    /// (1) of the anisotropy angle, -1 to 1 written as 0 to 1.
    AnisotropyDirection {
        component: u8,
    },
}

/// What a dielectric reflects at normal incidence, as the metallic/roughness workflow has it.
pub const DIELECTRIC_SPECULAR: f32 = 0.04;

/// The diffuse and specular colours (linear) of the specular/glossiness workflow for a
/// linear base colour component `base` and `metallic` ([`Source::Diffuse`],
/// [`Source::Specular`]).
pub fn diffuse_specular(base: f32, metallic: f32) -> (f32, f32) {
    let m = metallic.clamp(0.0, 1.0);
    (base * (1.0 - m), DIELECTRIC_SPECULAR * (1.0 - m) + base * m)
}

impl Source {
    pub fn channel(channel: Channel) -> Source {
        Source::Channel {
            channel,
            component: 0,
        }
    }

    /// A short, readable name ("Base color R", "Roughness", "Mixed AO"). `name`: what the project
    /// calls a channel.
    pub fn label<'a>(self, name: &dyn Fn(Channel) -> &'a str) -> String {
        match self {
            Source::Channel { channel, component } if channel.components() > 1 => {
                format!(
                    "{} {}",
                    name(channel),
                    ["R", "G", "B", "A"][component.min(3) as usize]
                )
            }
            Source::Channel { channel, .. } => name(channel).to_owned(),
            Source::Occlusion => "Mixed AO".into(),
            Source::MeshMap(kind) => format!("Baked {}", kind.label()),
            Source::Zero => "Black (0)".into(),
            Source::One => "White (1)".into(),
            Source::Diffuse { component } => {
                format!("Diffuse {}", ["R", "G", "B"][component.min(2) as usize])
            }
            Source::Specular { component } => {
                format!("Specular {}", ["R", "G", "B"][component.min(2) as usize])
            }
            Source::Sheen { component } => {
                format!("Sheen {}", ["R", "G", "B"][component.min(2) as usize])
            }
            Source::AnisotropyDirection { component } => {
                format!(
                    "Anisotropy direction {}",
                    ["X", "Y"][component.min(1) as usize]
                )
            }
        }
    }

    /// The channel this source is read from (for one that is made of two, the one it is about).
    pub fn reads(self) -> Option<Channel> {
        match self {
            Source::Channel { channel, .. } => Some(channel),
            Source::Diffuse { .. } | Source::Specular { .. } => Some(Channel::BaseColor),
            Source::Sheen { .. } => Some(Channel::Fuzz),
            Source::AnisotropyDirection { .. } => Some(Channel::Anisotropy),
            _ => None,
        }
    }

    /// The two sources this one is made of, for one that is ([`Source::make`]).
    pub fn made_of(self) -> Option<[Source; 2]> {
        let of = |channel, component| Source::Channel { channel, component };
        Some(match self {
            Source::Diffuse { component } | Source::Specular { component } => [
                of(Channel::BaseColor, component.min(2)),
                of(Channel::Metallic, 0),
            ],
            Source::Sheen { component } => [
                of(Channel::FuzzColor, component.min(2)),
                of(Channel::Fuzz, 0),
            ],
            Source::AnisotropyDirection { .. } => {
                [of(Channel::AnisotropyAngle, 0), of(Channel::Anisotropy, 0)]
            }
            _ => return None,
        })
    }

    /// Its value (as files have it) of those of what it is made of.
    pub fn make(self, a: f32, b: f32, coding: Coding) -> f32 {
        let light = |v: f32| match coding.curved {
            true => color::srgb_to_linear(v),
            false => v,
        };
        let dark = |v: f32| coding.number(v);
        match self {
            Source::Diffuse { .. } => dark(diffuse_specular(light(a), b).0),
            Source::Specular { .. } => dark(diffuse_specular(light(a), b).1),
            Source::Sheen { .. } => dark(light(a) * b),
            Source::AnisotropyDirection { component } => {
                let turn = a * std::f32::consts::TAU;
                0.5 + 0.5
                    * if component == 0 {
                        turn.cos()
                    } else {
                        turn.sin()
                    }
            }
            _ => a,
        }
    }

    /// The value is a colour's.
    pub fn is_color(self) -> bool {
        match self {
            Source::Channel { channel, .. } => channel.semantics() == Semantics::Color,
            Source::Diffuse { .. } | Source::Specular { .. } | Source::Sheen { .. } => true,
            _ => false,
        }
    }

    /// Every source a preset editor offers.
    pub fn all() -> Vec<Source> {
        let mut v = Vec::new();
        for c in Channel::ALL {
            for k in 0..c.components().max(1) as u8 {
                v.push(Source::Channel {
                    channel: c,
                    component: k,
                });
            }
            // Base colour's alpha is its opacity in many engines; offer the opacity channel.
        }
        v.push(Source::Occlusion);
        for k in [
            MeshMapKind::AmbientOcclusion,
            MeshMapKind::Curvature,
            MeshMapKind::Thickness,
            MeshMapKind::Height,
            MeshMapKind::Opacity,
        ] {
            v.push(Source::MeshMap(k));
        }
        v.push(Source::Zero);
        v.push(Source::One);
        for component in 0..3 {
            v.push(Source::Diffuse { component });
        }
        for component in 0..3 {
            v.push(Source::Specular { component });
        }
        for component in 0..3 {
            v.push(Source::Sheen { component });
        }
        for component in 0..2 {
            v.push(Source::AnisotropyDirection { component });
        }
        v
    }
}

/// One component of an output file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Input {
    pub source: Source,
    /// Write `1 - value` (for example smoothness from roughness).
    #[serde(default)]
    pub invert: bool,
}

impl Input {
    pub fn new(source: Source) -> Input {
        Input {
            source,
            invert: false,
        }
    }

    pub fn inverted(source: Source) -> Input {
        Input {
            source,
            invert: true,
        }
    }
}

/// Component layout of an output file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MapLayout {
    Gray,
    Rgb,
    Rgba,
}

impl MapLayout {
    pub const ALL: [MapLayout; 3] = [MapLayout::Gray, MapLayout::Rgb, MapLayout::Rgba];

    pub fn components(self) -> usize {
        match self {
            MapLayout::Gray => 1,
            MapLayout::Rgb => 3,
            MapLayout::Rgba => 4,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            MapLayout::Gray => "Gray",
            MapLayout::Rgb => "RGB",
            MapLayout::Rgba => "RGBA",
        }
    }

    fn image_layout(self) -> Layout {
        match self {
            MapLayout::Gray => Layout::Gray,
            MapLayout::Rgb => Layout::Rgb,
            MapLayout::Rgba => Layout::Rgba,
        }
    }
}

/// Bits per component of an output file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Bits {
    /// 16 bits for height (to avoid terracing), 8 otherwise.
    #[default]
    Auto,
    Eight,
    Sixteen,
}

impl Bits {
    pub const ALL: [Bits; 3] = [Bits::Auto, Bits::Eight, Bits::Sixteen];

    pub fn label(self) -> &'static str {
        match self {
            Bits::Auto => "Auto",
            Bits::Eight => "8-bit",
            Bits::Sixteen => "16-bit",
        }
    }
}

/// One file per Texture Set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutputMap {
    /// File name without extension. Tokens: `$project`, `$textureSet`, `$udim`, and `$channel`:
    /// what the project calls the channel the map is read from ([`ExportPreset::named`]).
    pub name: String,
    pub layout: MapLayout,
    /// One input per component of `layout` (missing ones read as 0, alpha as 1).
    pub inputs: Vec<Input>,
    #[serde(default)]
    pub bits: Bits,
}

impl OutputMap {
    pub fn new(name: &str, layout: MapLayout, inputs: Vec<Input>) -> OutputMap {
        OutputMap {
            name: name.into(),
            layout,
            inputs,
            bits: Bits::Auto,
        }
    }

    /// The input feeding component `k` (absent ones: 0, or 1 for alpha).
    pub fn input(&self, k: usize) -> Input {
        self.inputs.get(k).copied().unwrap_or(Input::new(if k == 3 {
            Source::One
        } else {
            Source::Zero
        }))
    }

    /// The channels this map reads.
    fn channels(&self) -> impl Iterator<Item = Channel> + '_ {
        (0..self.layout.components()).filter_map(|k| self.input(k).source.reads())
    }

    /// Whether the map is written for a Texture Set with `channels`: maps that read channels
    /// need at least one of them (an emissive map is skipped for sets without emission).
    pub fn applies_to(&self, channels: &[Channel]) -> bool {
        let mut reads = self.channels().peekable();
        reads.peek().is_none() || self.channels().any(|c| channels.contains(&c))
    }

    fn depth(&self) -> BitDepth {
        match self.bits {
            Bits::Eight => BitDepth::Eight,
            Bits::Sixteen => BitDepth::Sixteen,
            Bits::Auto => {
                let height = (0..self.layout.components()).any(|k| {
                    matches!(
                        self.input(k).source,
                        Source::Channel {
                            channel: Channel::Height,
                            ..
                        } | Source::MeshMap(MeshMapKind::Height)
                    )
                });
                if height {
                    BitDepth::Sixteen
                } else {
                    BitDepth::Eight
                }
            }
        }
    }
}

/// A set of output files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportPreset {
    pub name: String,
    /// Green-channel convention of normal maps.
    pub normal: NormalConvention,
    pub maps: Vec<OutputMap>,
}

impl ExportPreset {
    /// The preset with `$channel` in its file names replaced: by what `name` calls the first
    /// channel a map reads, without its spaces.
    pub fn named<'a>(&self, name: &dyn Fn(Channel) -> &'a str) -> ExportPreset {
        let mut named = self.clone();
        for map in &mut named.maps {
            if map.name.contains("$channel") {
                let channel = map.channels().next();
                let called = channel.map_or(String::new(), |c| name(c).replace(' ', ""));
                map.name = map.name.replace("$channel", &called);
            }
        }
        named
    }
}

/// File type of exported maps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportFormat {
    #[default]
    Png,
    Tga,
    Tiff,
    /// 8-bit, with loss. Maps with alpha are written as PNG: a JPEG file has none.
    #[serde(alias = "jpg")]
    Jpeg,
    /// Floating point: half where the others have 8 bits, full where they have 16. Colours are
    /// linear light, as programs expect in an EXR file.
    Exr,
}

impl ExportFormat {
    pub const ALL: [ExportFormat; 5] = [
        ExportFormat::Png,
        ExportFormat::Tga,
        ExportFormat::Tiff,
        ExportFormat::Jpeg,
        ExportFormat::Exr,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ExportFormat::Png => "PNG",
            ExportFormat::Tga => "TGA (8-bit)",
            ExportFormat::Tiff => "TIFF",
            ExportFormat::Jpeg => "JPEG (8-bit, smaller, with loss)",
            ExportFormat::Exr => "EXR (floating point)",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            ExportFormat::Png => "png",
            ExportFormat::Tga => "tga",
            ExportFormat::Tiff => "tif",
            ExportFormat::Jpeg => "jpg",
            ExportFormat::Exr => "exr",
        }
    }

    /// What `map` is written as when this is chosen.
    pub fn of(self, map: &OutputMap) -> ExportFormat {
        if self == ExportFormat::Jpeg && map.layout == MapLayout::Rgba {
            ExportFormat::Png
        } else {
            self
        }
    }

    /// How colours are kept on their way into files of this type, for `space`.
    pub fn coding(self, space: ColorSpace) -> Coding {
        Coding {
            space,
            // (EXR files have light itself: the curve is only there to keep dark parts exact in
            // 16 bits, and is undone when they are written.)
            curved: self == ExportFormat::Exr || !space.is_linear(),
        }
    }

    fn file_format(self, map: &OutputMap, quality: u8) -> FileFormat {
        match self {
            ExportFormat::Png => FileFormat::Png,
            ExportFormat::Tga => FileFormat::Tga,
            ExportFormat::Tiff => FileFormat::Tiff,
            ExportFormat::Jpeg => FileFormat::Jpeg(quality),
            ExportFormat::Exr => {
                let components = map.layout.components();
                let color = |k| k < components && map.input(k).source.is_color();
                FileFormat::Exr([0, 1, 2, 3].map(color))
            }
        }
    }
}

fn ch(channel: Channel) -> Input {
    Input::new(Source::channel(channel))
}

fn rgb(channel: Channel) -> Vec<Input> {
    (0..3)
        .map(|k| {
            Input::new(Source::Channel {
                channel,
                component: k,
            })
        })
        .collect()
}

fn rgba(channel: Channel, alpha: Input) -> Vec<Input> {
    let mut v = rgb(channel);
    v.push(alpha);
    v
}

/// The presets that ship with Cadmium.
pub fn builtin_presets() -> Vec<ExportPreset> {
    use Channel::*;
    use MapLayout::*;
    let separate = |prefix: &str| -> Vec<OutputMap> {
        vec![
            OutputMap::new(&format!("{prefix}BaseColor"), Rgb, rgb(BaseColor)),
            OutputMap::new(&format!("{prefix}Roughness"), Gray, vec![ch(Roughness)]),
            OutputMap::new(&format!("{prefix}Metallic"), Gray, vec![ch(Metallic)]),
            OutputMap::new(&format!("{prefix}Normal"), Rgb, rgb(Normal)),
            OutputMap::new(&format!("{prefix}Height"), Gray, vec![ch(Height)]),
            OutputMap::new(
                &format!("{prefix}AmbientOcclusion"),
                Gray,
                vec![ch(AmbientOcclusion)],
            ),
            OutputMap::new(&format!("{prefix}Opacity"), Gray, vec![ch(Opacity)]),
            OutputMap::new(&format!("{prefix}Emissive"), Rgb, rgb(Emissive)),
        ]
    };
    // A map of its own for a channel.
    let alone = |name: String, c: Channel| match c.components() {
        3 => OutputMap::new(&name, Rgb, rgb(c)),
        _ => OutputMap::new(&name, Gray, vec![ch(c)]),
    };
    let others = || Channel::ALL.into_iter().filter(|c| !c.is_standard());
    let separate = |prefix: &str| -> Vec<OutputMap> {
        let mut maps = separate(prefix);
        maps.extend(others().map(|c| {
            // (The project's own are called what it calls them.)
            let name = match c.is_custom() {
                true => "$channel".to_owned(),
                false => c.display_name().replace(' ', ""),
            };
            alone(format!("{prefix}{name}"), c)
        }));
        maps
    };
    let orm = vec![Input::new(Source::Occlusion), ch(Roughness), ch(Metallic)];
    vec![
        ExportPreset {
            name: "Separate maps".into(),
            normal: NormalConvention::OpenGl,
            maps: separate("$project_$textureSet_"),
        },
        ExportPreset {
            name: "glTF PBR metal/roughness".into(),
            normal: NormalConvention::OpenGl,
            maps: vec![
                OutputMap::new("$textureSet_baseColor", Rgba, rgba(BaseColor, ch(Opacity))),
                OutputMap::new("$textureSet_occlusionRoughnessMetallic", Rgb, orm.clone()),
                OutputMap::new("$textureSet_normal", Rgb, rgb(Normal)),
                OutputMap::new("$textureSet_emissive", Rgb, rgb(Emissive)),
            ],
        },
        ExportPreset {
            name: "Unreal Engine (packed)".into(),
            normal: NormalConvention::DirectX,
            maps: vec![
                OutputMap::new("T_$textureSet_BaseColor", Rgb, rgb(BaseColor)),
                OutputMap::new("T_$textureSet_OcclusionRoughnessMetallic", Rgb, orm),
                OutputMap::new("T_$textureSet_Normal", Rgb, rgb(Normal)),
                OutputMap::new("T_$textureSet_Emissive", Rgb, rgb(Emissive)),
                OutputMap::new("T_$textureSet_Height", Gray, vec![ch(Height)]),
            ],
        },
        ExportPreset {
            name: "Unity (Built-in / URP)".into(),
            normal: NormalConvention::OpenGl,
            maps: vec![
                OutputMap::new(
                    "$textureSet_AlbedoTransparency",
                    Rgba,
                    rgba(BaseColor, ch(Opacity)),
                ),
                OutputMap::new(
                    "$textureSet_MetallicSmoothness",
                    Rgba,
                    vec![
                        ch(Metallic),
                        ch(Metallic),
                        ch(Metallic),
                        Input::inverted(Source::channel(Roughness)),
                    ],
                ),
                OutputMap::new("$textureSet_Normal", Rgb, rgb(Normal)),
                OutputMap::new(
                    "$textureSet_Occlusion",
                    Gray,
                    vec![Input::new(Source::Occlusion)],
                ),
                OutputMap::new("$textureSet_Emission", Rgb, rgb(Emissive)),
                OutputMap::new("$textureSet_Height", Gray, vec![ch(Height)]),
            ],
        },
        ExportPreset {
            // The older workflow some renderers and engines still take: diffuse and specular
            // colours made of base colour and metallic, and glossiness for roughness.
            name: "Specular / glossiness".into(),
            normal: NormalConvention::OpenGl,
            maps: vec![
                OutputMap::new(
                    "$textureSet_Diffuse",
                    Rgb,
                    (0..3)
                        .map(|component| Input::new(Source::Diffuse { component }))
                        .collect(),
                ),
                OutputMap::new(
                    "$textureSet_Specular",
                    Rgb,
                    (0..3)
                        .map(|component| Input::new(Source::Specular { component }))
                        .collect(),
                ),
                OutputMap::new(
                    "$textureSet_Glossiness",
                    Gray,
                    vec![Input::inverted(Source::channel(Roughness))],
                ),
                OutputMap::new("$textureSet_Normal", Rgb, rgb(Normal)),
                OutputMap::new(
                    "$textureSet_Occlusion",
                    Gray,
                    vec![Input::new(Source::Occlusion)],
                ),
                OutputMap::new("$textureSet_Emissive", Rgb, rgb(Emissive)),
                OutputMap::new("$textureSet_Height", Gray, vec![ch(Height)]),
            ],
        },
        ExportPreset {
            name: "Unity HDRP".into(),
            normal: NormalConvention::OpenGl,
            maps: vec![
                OutputMap::new("$textureSet_BaseMap", Rgba, rgba(BaseColor, ch(Opacity))),
                // Metallic, occlusion, detail mask, smoothness.
                OutputMap::new(
                    "$textureSet_MaskMap",
                    Rgba,
                    vec![
                        ch(Metallic),
                        Input::new(Source::Occlusion),
                        Input::new(Source::Zero),
                        Input::inverted(Source::channel(Roughness)),
                    ],
                ),
                OutputMap::new("$textureSet_Normal", Rgb, rgb(Normal)),
                OutputMap::new("$textureSet_Emissive", Rgb, rgb(Emissive)),
                OutputMap::new("$textureSet_Height", Gray, vec![ch(Height)]),
            ],
        },
        ExportPreset {
            // Every parameter of OpenPBR 1.1 by the name the standard has for it.
            name: "OpenPBR".into(),
            normal: NormalConvention::OpenGl,
            maps: [
                (BaseColor, "base_color"),
                (Metallic, "base_metalness"),
                (Roughness, "specular_roughness"),
                (Normal, "geometry_normal"),
                (Opacity, "geometry_opacity"),
                (Emissive, "emission_color"),
                (SpecularLevel, "specular_weight"),
                (SpecularColor, "specular_color"),
                (Anisotropy, "specular_roughness_anisotropy"),
                (AnisotropyAngle, "specular_anisotropy_angle"),
                (Coat, "coat_weight"),
                (CoatColor, "coat_color"),
                (CoatRoughness, "coat_roughness"),
                (Fuzz, "fuzz_weight"),
                (FuzzColor, "fuzz_color"),
                (FuzzRoughness, "fuzz_roughness"),
                (Subsurface, "subsurface_weight"),
                (SubsurfaceColor, "subsurface_color"),
                (Transmission, "transmission_weight"),
                (TransmissionColor, "transmission_color"),
                (ThinFilm, "thin_film_weight"),
                (ThinFilmThickness, "thin_film_thickness"),
                (Height, "displacement"),
            ]
            .map(|(c, name)| alone(format!("$textureSet_{name}"), c))
            .to_vec(),
        },
    ]
}

/// Values of one source for every texel of a Texture Set, encoded for files (`[0, 1]`,
/// quantized to 16 bits to keep 8K exports affordable).
pub type Plane = Vec<u16>;

/// How colours are written: in the primaries of a space, along sRGB's curve or as light.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Coding {
    pub space: ColorSpace,
    pub curved: bool,
}

impl Default for Coding {
    fn default() -> Self {
        Coding {
            space: ColorSpace::Srgb,
            curved: true,
        }
    }
}

impl Coding {
    fn number(self, light: f32) -> f32 {
        match self.curved {
            true => color::linear_to_srgb(light),
            false => light,
        }
    }

    fn color(self, light: Vec3) -> Vec3 {
        // (What another space has of a colour is never below nothing, but for rounding.)
        let light = self.space.light_from_working(light).max(Vec3::ZERO);
        light.map(|v| self.number(v))
    }
}

/// Encodes a linear working value of `channel` for files and returns component `k`.
pub fn encode_component(
    channel: Channel,
    v: Vec4,
    k: u8,
    convention: NormalConvention,
    coding: Coding,
) -> f32 {
    let k = k.min(3) as usize;
    match channel {
        Channel::Normal => {
            if k == 3 {
                1.0
            } else {
                normal::encode(v.truncate(), convention)[k]
            }
        }
        // Signed height in [-0.5, 0.5] maps to [0, 1] with 0 at mid-grey.
        Channel::Height => v.x + 0.5,
        _ if channel.semantics() == Semantics::Color && k < 3 => match coding.space {
            ColorSpace::Srgb | ColorSpace::LinearSrgb => coding.number(v[k]),
            _ => coding.color(v.truncate())[k],
        },
        _ if channel.components() == 1 => v.x,
        _ => v[k],
    }
    .clamp(0.0, 1.0)
}

/// Quantizes encoded values to a plane.
pub fn to_plane(values: impl Iterator<Item = f32>) -> Plane {
    values
        .map(|v| color::quantize_u16(v.clamp(0.0, 1.0)))
        .collect()
}

/// Every source the maps of `preset` that apply to a set with `channels` read (constants
/// excluded).
pub fn required_sources(preset: &ExportPreset, channels: &[Channel]) -> BTreeSet<Source> {
    let mut out = BTreeSet::new();
    for map in preset.maps.iter().filter(|m| m.applies_to(channels)) {
        for k in 0..map.layout.components() {
            let s = map.input(k).source;
            if !matches!(s, Source::Zero | Source::One) {
                out.insert(s);
            }
        }
    }
    out
}

/// Makes a file token: letters, digits, `-` and `_`; anything else becomes `_`.
pub fn file_token(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// The file name (with extension) of `map` for a Texture Set.
/// The file a map is written to. For a UDIM tile, `$udim` in the name becomes the tile number;
/// without it the number goes before the extension (`T_Body_BaseColor.1001.png`, the usual UDIM
/// file convention).
pub fn map_file_name(
    map: &OutputMap,
    project: &str,
    set: &str,
    format: ExportFormat,
    udim: Option<u32>,
) -> String {
    let format = format.of(map);
    let tile = udim.map(|t| t.to_string()).unwrap_or_default();
    let stem = map
        .name
        .replace("$project", &file_token(project))
        .replace("$textureSet", &file_token(set))
        .replace("$udim", &tile);
    let stem = file_token(&stem);
    match udim {
        Some(t) if !map.name.contains("$udim") => format!("{stem}.{t}.{}", format.extension()),
        _ => format!("{stem}.{}", format.extension()),
    }
}

/// Options of one export run.
#[derive(Debug, Clone, PartialEq)]
pub struct WriteOptions {
    pub format: ExportFormat,
    /// Gutter padding passes, in texels at the Texture Set's resolution.
    pub padding: u32,
    /// Output edge length; `None` keeps the Texture Set's resolution. Smaller sizes are
    /// box-filtered after padding.
    pub size: Option<u32>,
    /// Of JPEG files, from 1 to 100.
    pub quality: u8,
    /// The space colours are written in.
    pub space: ColorSpace,
    /// What the project calls its own channels, for the list of what is in the files.
    pub channel_names: std::collections::BTreeMap<Channel, String>,
}

/// The quality JPEG files are written with unless another is asked for.
pub const JPEG_QUALITY: u8 = 95;

impl Default for WriteOptions {
    fn default() -> Self {
        WriteOptions {
            format: ExportFormat::Png,
            padding: 16,
            size: None,
            quality: JPEG_QUALITY,
            space: ColorSpace::Srgb,
            channel_names: Default::default(),
        }
    }
}

/// One Texture Set's data for [`write_set`].
#[derive(Debug)]
pub struct SetData {
    pub name: String,
    pub channels: Vec<Channel>,
    pub width: u32,
    pub height: u32,
    /// Texels covered by UV islands (padding grows content from these).
    pub valid: Vec<bool>,
    pub planes: HashMap<Source, Plane>,
    /// For a UDIM Texture Set, each tile and its rectangle `[x, y, width, height]` in the
    /// texture (an atlas); each tile becomes its own files. Empty otherwise.
    pub udims: Vec<(u32, [u32; 4])>,
    /// What its surface is like all over (for models exported with their materials).
    pub surface: cadmium_material::SurfaceSettings,
}

impl SetData {
    /// The parts written as separate files: each UDIM tile, or the whole texture.
    pub fn regions(&self) -> Vec<(Option<u32>, [u32; 4])> {
        if self.udims.is_empty() {
            vec![(None, [0, 0, self.width, self.height])]
        } else {
            self.udims.iter().map(|&(t, r)| (Some(t), r)).collect()
        }
    }
}

/// A written file, for the manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WrittenFile {
    pub texture_set: String,
    /// The UDIM tile the file holds (UDIM Texture Sets only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udim: Option<u32>,
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub layout: MapLayout,
    pub bits: u8,
    /// What each component holds, in order.
    pub components: Vec<String>,
}

/// The size a `w` * `h` map is written at when its longer side is to be `size` (or as it is).
fn output_size(w: u32, h: u32, size: Option<u32>) -> (u32, u32) {
    match size {
        Some(size) if size < w.max(h) => {
            ((w * size / w.max(h)).max(1), (h * size / w.max(h)).max(1))
        }
        _ => (w, h),
    }
}

/// The source rows `[from, to)` that row `y` of a map box-filtered from `h` rows down to `oh`
/// averages (and the same for columns).
fn box_span(y: u32, h: u32, oh: u32) -> (u32, u32) {
    (y * h / oh, ((y + 1) * h / oh).max(y * h / oh + 1))
}

/// The texels of a map that are packed, padded and resized at a time (see [`write_set`]).
pub const BAND_TEXELS: usize = 2 << 20;

/// Packs, pads, resizes and writes `preset`'s maps for one Texture Set into `dir`.
/// `progress(file)` is called before each file.
///
/// A map is made and written **a band of rows at a time**, so that no more than a band of it
/// is ever held: about [`BAND_TEXELS`] texels (some twenty megabytes for an RGBA map), where
/// the whole of an 8192^2 map was half a gigabyte, its coverage and its 8-bit copy as much
/// again. The file is what writing it whole would give, texel for texel: padding reaches
/// `padding` texels, so a band is padded together with that many rows above and below it,
/// and box-filtered rows only ever average the source rows of their own band.
pub fn write_set(
    preset: &ExportPreset,
    set: &SetData,
    project: &str,
    dir: &Path,
    options: &WriteOptions,
    progress: &mut dyn FnMut(&str),
) -> Result<Vec<WrittenFile>, ExportError> {
    write_set_in_bands(preset, set, project, dir, options, progress, BAND_TEXELS)
}

/// [`write_set`] with bands of about `band_texels` texels.
fn write_set_in_bands(
    preset: &ExportPreset,
    set: &SetData,
    project: &str,
    dir: &Path,
    options: &WriteOptions,
    progress: &mut dyn FnMut(&str),
    band_texels: usize,
) -> Result<Vec<WrittenFile>, ExportError> {
    std::fs::create_dir_all(dir).map_err(|source| ExportError::CreateDir {
        path: dir.to_owned(),
        source,
    })?;
    let w = set.width;
    let pad = options.padding;
    let mut written = Vec::new();
    for map in preset.maps.iter().filter(|m| m.applies_to(&set.channels)) {
        for (udim, [rx, ry, rw, rh]) in set.regions() {
            let file = map_file_name(map, project, &set.name, options.format, udim);
            progress(&file);
            let comps = map.layout.components();
            let (ow, oh) = output_size(rw, rh, options.size);
            let resized = (ow, oh) != (rw, rh);
            // What each component is read from.
            let inputs: Vec<(Input, Option<u16>, Option<&Plane>)> = (0..comps)
                .map(|k| {
                    let input = map.input(k);
                    let constant = match input.source {
                        Source::Zero => Some(0),
                        Source::One => Some(u16::MAX),
                        _ => None,
                    };
                    (input, constant, set.planes.get(&input.source))
                })
                .collect();
            // The output rows of a band: their source rows are about `band_texels` texels,
            // and at least four times the padding (the rows a band is padded with above and
            // below it are then at most half as many again).
            let source_rows = (band_texels / rw.max(1) as usize)
                .max(4 * pad as usize)
                .max(1) as u64;
            let band_rows = (source_rows * u64::from(oh) / u64::from(rh.max(1))).max(1) as u32;
            let mut next_row = 0u32;
            let mut band = |out: &mut Vec<u16>| {
                let (o0, o1) = (next_row, next_row.saturating_add(band_rows).min(oh));
                next_row = o1;
                if o0 >= o1 {
                    return;
                }
                // The source rows these output rows are made of, and the rows they are
                // padded with: `m0..m1` of the region.
                let (s0, s1) = if resized {
                    (box_span(o0, rh, oh).0, box_span(o1 - 1, rh, oh).1)
                } else {
                    (o0, o1)
                };
                let (m0, m1) = (s0.saturating_sub(pad), s1.saturating_add(pad).min(rh));
                let (rows, n) = (m1 - m0, (rw * (m1 - m0)) as usize);
                // Texel `i` of these rows in the set's texture.
                let at = |i: usize| ((ry + m0 + i as u32 / rw) * w + rx + i as u32 % rw) as usize;
                // Interleaved 16-bit components, the planes' own precision: a map never
                // needs a floating-point copy.
                let mut data = vec![0u16; n * comps];
                for (k, &(input, constant, plane)) in inputs.iter().enumerate() {
                    for i in 0..n {
                        let v = match (constant, plane) {
                            (Some(c), _) => c,
                            (None, Some(plane)) => plane[at(i)],
                            (None, None) => 0,
                        };
                        data[i * comps + k] = if input.invert { u16::MAX - v } else { v };
                    }
                }
                let mut valid: Vec<bool> = (0..n).map(|i| set.valid[at(i)]).collect();
                dilate_u16(&mut data, comps, &mut valid, rw, rows, pad);
                drop(valid);
                if !resized {
                    let row = rw as usize * comps;
                    out.extend_from_slice(
                        &data[(s0 - m0) as usize * row..(s1 - m0) as usize * row],
                    );
                    return;
                }
                // Box-filtered: each output texel the rounded mean of its source texels.
                out.reserve(((o1 - o0) * ow) as usize * comps);
                for y in o0..o1 {
                    let (y0, y1) = box_span(y, rh, oh);
                    for x in 0..ow {
                        let (x0, x1) = box_span(x, rw, ow);
                        let count = u64::from((y1 - y0) * (x1 - x0));
                        for k in 0..comps {
                            let mut sum = 0u64;
                            for sy in y0..y1 {
                                for sx in x0..x1 {
                                    sum +=
                                        u64::from(data[((sy - m0) * rw + sx) as usize * comps + k]);
                                }
                            }
                            out.push(((sum + count / 2) / count) as u16);
                        }
                    }
                }
            };
            let format = options.format.of(map);
            let mut depth = map.depth();
            if matches!(format, ExportFormat::Tga | ExportFormat::Jpeg) {
                depth = BitDepth::Eight;
            }
            let path = dir.join(&file);
            write_image_bands(
                &path,
                ow,
                oh,
                map.layout.image_layout(),
                depth,
                format.file_format(map, options.quality),
                &mut band,
            )?;
            written.push(WrittenFile {
                texture_set: set.name.clone(),
                udim,
                path,
                width: ow,
                height: oh,
                layout: map.layout,
                bits: match (depth, format) {
                    (BitDepth::Eight, ExportFormat::Exr) => 16,
                    (BitDepth::Sixteen, ExportFormat::Exr) => 32,
                    (BitDepth::Eight, _) => 8,
                    (BitDepth::Sixteen, _) => 16,
                },
                components: (0..comps)
                    .map(|k| {
                        let input = map.input(k);
                        let names = &options.channel_names;
                        let label = input.source.label(&|c| match names.get(&c) {
                            Some(name) => name,
                            None => c.display_name(),
                        });
                        if input.invert {
                            format!("1 \u{2212} {label}")
                        } else {
                            label
                        }
                    })
                    .collect(),
            });
        }
    }
    Ok(written)
}

/// The record of an export, written next to the files as JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub project: String,
    pub preset: String,
    pub normal_convention: NormalConvention,
    pub format: ExportFormat,
    #[serde(default)]
    pub color_space: ColorSpace,
    pub files: Vec<WrittenFile>,
    /// The Texture Sets whose tiled materials are apart, and how they are put together again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layered: Vec<crate::layered::LayeredSet>,
}

impl Manifest {
    /// Writes the manifest as `<project>_export.json` in `dir` and returns its path.
    pub fn write(&self, dir: &Path) -> Result<PathBuf, ExportError> {
        let path = dir.join(format!("{}_export.json", file_token(&self.project)));
        let text = serde_json::to_string_pretty(self).map_err(|e| ExportError::Manifest {
            path: path.clone(),
            message: e.to_string(),
        })?;
        std::fs::write(&path, text).map_err(|e| ExportError::Manifest {
            path: path.clone(),
            message: e.to_string(),
        })?;
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_data(planes: HashMap<Source, Plane>) -> SetData {
        SetData {
            name: "Body Paint".into(),
            channels: vec![Channel::BaseColor, Channel::Roughness, Channel::Metallic],
            width: 4,
            height: 4,
            valid: vec![true; 16],
            planes,
            udims: Vec::new(),
            surface: Default::default(),
        }
    }

    #[test]
    fn builtin_presets_cover_engines_and_round_trip() {
        let presets = builtin_presets();
        let names: Vec<_> = presets.iter().map(|p| p.name.as_str()).collect();
        assert!(names.contains(&"Unreal Engine (packed)"));
        assert!(names.iter().any(|n| n.starts_with("Unity")));
        assert!(names.iter().any(|n| n.starts_with("glTF")));
        let unreal = &presets[2];
        assert_eq!(unreal.normal, NormalConvention::DirectX);
        for p in &presets {
            let json = serde_json::to_string(p).expect("json");
            assert_eq!(
                &serde_json::from_str::<ExportPreset>(&json).expect("parse"),
                p
            );
            for m in &p.maps {
                assert_eq!(
                    m.inputs.len(),
                    m.layout.components(),
                    "{} {}",
                    p.name,
                    m.name
                );
            }
        }
    }

    #[test]
    fn maps_without_their_channels_are_skipped() {
        let gltf = &builtin_presets()[1];
        let channels = [
            Channel::BaseColor,
            Channel::Roughness,
            Channel::Metallic,
            Channel::Normal,
        ];
        let names: Vec<_> = gltf
            .maps
            .iter()
            .filter(|m| m.applies_to(&channels))
            .map(|m| m.name.as_str())
            .collect();
        assert!(!names.iter().any(|n| n.contains("emissive")));
        assert!(
            names
                .iter()
                .any(|n| n.contains("occlusionRoughnessMetallic"))
        );
        let needed = required_sources(gltf, &channels);
        assert!(needed.contains(&Source::Occlusion));
        assert!(needed.contains(&Source::channel(Channel::Roughness)));
        assert!(!needed.contains(&Source::Zero));
    }

    #[test]
    fn packed_maps_hold_their_sources_and_inversions() {
        let dir = tempfile::tempdir().expect("dir");
        let preset = ExportPreset {
            name: "test".into(),
            normal: NormalConvention::OpenGl,
            maps: vec![OutputMap::new(
                "$textureSet_packed",
                MapLayout::Rgba,
                vec![
                    Input::new(Source::channel(Channel::Metallic)),
                    Input::new(Source::Occlusion),
                    Input::new(Source::Zero),
                    Input::inverted(Source::channel(Channel::Roughness)),
                ],
            )],
        };
        let planes = HashMap::from([
            (Source::channel(Channel::Metallic), vec![65535; 16]),
            (Source::Occlusion, vec![32768; 16]),
            (Source::channel(Channel::Roughness), vec![16384; 16]),
        ]);
        let files = write_set(
            &preset,
            &set_data(planes),
            "proj",
            dir.path(),
            &WriteOptions::default(),
            &mut |_| {},
        )
        .expect("write");
        assert_eq!(files.len(), 1);
        assert!(files[0].path.ends_with("Body_Paint_packed.png"));
        assert_eq!(files[0].components[3], "1 \u{2212} Roughness");
        let img = cadmium_image_io::read_png(&files[0].path).expect("read");
        assert_eq!(img.layout, Layout::Rgba);
        let px = &img.data[..4];
        assert!((px[0] - 1.0).abs() < 1e-3);
        assert!((px[1] - 0.5).abs() < 3e-3);
        assert_eq!(px[2], 0.0);
        assert!((px[3] - 0.75).abs() < 3e-3);
    }

    /// A map as it was made before maps were written in bands: all of it packed, padded and
    /// box-filtered at once.
    fn whole_map(
        map: &OutputMap,
        set: &SetData,
        [rx, ry, rw, rh]: [u32; 4],
        options: &WriteOptions,
    ) -> (Vec<u16>, u32, u32) {
        let comps = map.layout.components();
        let n = (rw * rh) as usize;
        let at = |i: usize| ((ry + i as u32 / rw) * set.width + rx + i as u32 % rw) as usize;
        let mut data = vec![0u16; n * comps];
        for k in 0..comps {
            let input = map.input(k);
            for i in 0..n {
                let v = match input.source {
                    Source::Zero => 0,
                    Source::One => u16::MAX,
                    source => set.planes.get(&source).map_or(0, |p| p[at(i)]),
                };
                data[i * comps + k] = if input.invert { u16::MAX - v } else { v };
            }
        }
        let mut valid: Vec<bool> = (0..n).map(|i| set.valid[at(i)]).collect();
        dilate_u16(&mut data, comps, &mut valid, rw, rh, options.padding);
        let (ow, oh) = output_size(rw, rh, options.size);
        if (ow, oh) == (rw, rh) {
            return (data, rw, rh);
        }
        let mut out = Vec::new();
        for y in 0..oh {
            let (y0, y1) = box_span(y, rh, oh);
            for x in 0..ow {
                let (x0, x1) = box_span(x, rw, ow);
                let count = u64::from((y1 - y0) * (x1 - x0));
                for k in 0..comps {
                    let sum: u64 = (y0..y1)
                        .flat_map(|sy| (x0..x1).map(move |sx| (sy, sx)))
                        .map(|(sy, sx)| u64::from(data[(sy * rw + sx) as usize * comps + k]))
                        .sum();
                    out.push(((sum + count / 2) / count) as u16);
                }
            }
        }
        (out, ow, oh)
    }

    #[test]
    fn maps_written_in_bands_are_the_maps_made_whole() {
        let dir = tempfile::tempdir().expect("dir");
        let (w, h) = (37u32, 29u32);
        let n = (w * h) as usize;
        let pattern = |seed: u32| -> Plane {
            (0..n as u32)
                .map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(seed * 977) >> 11) as u16)
                .collect()
        };
        let rough = Source::channel(Channel::Roughness);
        let metal = Source::channel(Channel::Metallic);
        let height = Source::channel(Channel::Height);
        let mut set = SetData {
            name: "Wall".into(),
            channels: vec![Channel::Roughness, Channel::Metallic, Channel::Height],
            width: w,
            height: h,
            // Islands with gaps between them, a hole, and nothing at all along one edge.
            valid: (0..n as u32)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    x < 30 && (x / 6 + y / 5) % 3 != 0 && (x, y) != (8, 8)
                })
                .collect(),
            planes: HashMap::from([
                (rough, pattern(1)),
                (metal, pattern(2)),
                (height, pattern(3)),
            ]),
            udims: Vec::new(),
            surface: Default::default(),
        };
        let mut packed = OutputMap::new(
            "packed",
            MapLayout::Rgba,
            vec![
                Input::new(rough),
                Input::inverted(metal),
                Input::new(Source::One),
                Input::new(height),
            ],
        );
        packed.bits = Bits::Sixteen;
        let preset = ExportPreset {
            name: "bands".into(),
            normal: NormalConvention::OpenGl,
            // One map at 16 bits, one at 8.
            maps: vec![
                packed,
                OutputMap::new("grey", MapLayout::Gray, vec![Input::new(rough)]),
            ],
        };
        let mut checked = 0;
        for udims in [vec![], vec![(1001, [0, 0, 18, h]), (1002, [18, 0, 19, h])]] {
            set.udims = udims;
            for padding in [0, 3, 40] {
                for size in [None, Some(16), Some(7)] {
                    // A band of one row (or of four times the padding), of a few rows, and
                    // the whole map in one band.
                    for band_texels in [1, 200, BAND_TEXELS] {
                        let options = WriteOptions {
                            format: ExportFormat::Png,
                            padding,
                            size,
                            ..Default::default()
                        };
                        let files = write_set_in_bands(
                            &preset,
                            &set,
                            "p",
                            dir.path(),
                            &options,
                            &mut |_| {},
                            band_texels,
                        )
                        .expect("write");
                        assert_eq!(files.len(), 2 * set.regions().len());
                        for file in &files {
                            let map = preset
                                .maps
                                .iter()
                                .find(|m| m.layout == file.layout)
                                .expect("its map");
                            let region = set
                                .regions()
                                .into_iter()
                                .find(|(udim, _)| *udim == file.udim)
                                .expect("its region")
                                .1;
                            let (expected, ow, oh) = whole_map(map, &set, region, &options);
                            assert_eq!((file.width, file.height), (ow, oh));
                            let image = cadmium_image_io::read_png(&file.path).expect("read");
                            assert_eq!((image.width, image.height), (ow, oh));
                            let scale = if file.bits == 16 { 65535.0 } else { 255.0 };
                            for (i, (&got, &want)) in image.data.iter().zip(&expected).enumerate() {
                                let want = if file.bits == 16 {
                                    f32::from(want)
                                } else {
                                    (f32::from(want) / 65535.0 * 255.0).round()
                                };
                                assert!(
                                    (got * scale - want).abs() < 0.01,
                                    "{:?} padding {padding} size {size:?} bands of {band_texels}: value {i} is {} for {want}",
                                    file.path.file_name(),
                                    got * scale
                                );
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 2 * 3 * 3 * 3 + 4 * 3 * 3 * 3);
    }

    #[test]
    fn diffuse_and_specular_are_made_of_base_colour_and_metallic() {
        // Not metal: the base colour is the diffuse colour, and 4 % is reflected.
        assert_eq!(diffuse_specular(0.5, 0.0), (0.5, DIELECTRIC_SPECULAR));
        // Metal: nothing is diffuse, and the base colour is what is reflected.
        assert_eq!(diffuse_specular(0.5, 1.0), (0.0, 0.5));
        // Between: a mix that keeps what is reflected and scattered within what comes in.
        let (d, s) = diffuse_specular(0.8, 0.25);
        assert!((d - 0.6).abs() < 1e-6 && (s - 0.23).abs() < 1e-6, "{d} {s}");
        assert_eq!(diffuse_specular(0.5, 7.0), diffuse_specular(0.5, 1.0));
        // They are read from the base colour: a map of them is written for sets that have it.
        let map = OutputMap::new(
            "d",
            MapLayout::Rgb,
            (0..3)
                .map(|component| Input::new(Source::Diffuse { component }))
                .collect(),
        );
        assert!(map.applies_to(&[Channel::BaseColor]));
        assert!(!map.applies_to(&[Channel::Height]));
        assert_eq!(
            Source::Specular { component: 1 }.label(&|c| c.display_name()),
            "Specular G"
        );
        // The preset is there, and its sources are offered to user presets.
        let preset = builtin_presets()
            .into_iter()
            .find(|p| p.name == "Specular / glossiness")
            .expect("the preset");
        let sources = required_sources(&preset, &DEFAULT);
        assert!(sources.contains(&Source::Diffuse { component: 2 }));
        assert!(Source::all().contains(&Source::Specular { component: 0 }));
    }

    const DEFAULT: [Channel; 5] = [
        Channel::BaseColor,
        Channel::Metallic,
        Channel::Roughness,
        Channel::Normal,
        Channel::Height,
    ];

    #[test]
    fn jpeg_keeps_alpha_out_and_exr_holds_light() {
        let dir = tempfile::tempdir().expect("dir");
        let gltf = &builtin_presets()[1];
        let base = |component| Source::Channel {
            channel: Channel::BaseColor,
            component,
        };
        let planes: HashMap<Source, Plane> = (0..3)
            .map(|k| (base(k), vec![32768; 16]))
            .chain([(Source::channel(Channel::Roughness), vec![32768; 16])])
            .collect();
        let write = |format| {
            let options = WriteOptions {
                format,
                ..Default::default()
            };
            let data = set_data(planes.clone());
            write_set(gltf, &data, "p", dir.path(), &options, &mut |_| {}).expect("written")
        };
        let kinds = |files: &[WrittenFile]| -> Vec<(String, u8)> {
            let kind = |f: &WrittenFile| f.path.extension().expect("one").to_string_lossy().into();
            files.iter().map(|f| (kind(f), f.bits)).collect()
        };
        // Base colour has the opacity in its alpha.
        let jpeg = kinds(&write(ExportFormat::Jpeg));
        assert_eq!(jpeg, [("png".into(), 8), ("jpg".into(), 8)]);
        let files = write(ExportFormat::Exr);
        assert_eq!(kinds(&files), [("exr".into(), 16), ("exr".into(), 16)]);
        // Middle grey on the screen is a fifth of the light; roughness is a plain number.
        let png = |i: usize, meaning| {
            let bytes = std::fs::read(&files[i].path).expect("written");
            cadmium_image_io::flattened(&bytes, meaning, ColorSpace::Srgb)
                .expect("reads")
                .expect("floats")
        };
        use cadmium_image_io::{Meaning, decode_image};
        let green = |bytes: Vec<u8>| decode_image(&bytes).expect("a picture").rgba[1];
        // (Half floating point: to the nearest step or the one beside it.)
        for (file, meaning, want) in [
            (0, Meaning::Value, 55),
            (0, Meaning::Color, 128),
            (1, Meaning::Value, 128),
        ] {
            let got = green(png(file, meaning));
            assert!(got.abs_diff(want) <= 1, "{got} for {want}");
        }
    }

    #[test]
    fn smaller_sizes_are_box_filtered_and_formats_written() {
        let dir = tempfile::tempdir().expect("dir");
        let preset = ExportPreset {
            name: "rough".into(),
            normal: NormalConvention::OpenGl,
            maps: vec![OutputMap::new(
                "r",
                MapLayout::Gray,
                vec![Input::new(Source::channel(Channel::Roughness))],
            )],
        };
        // Columns alternate black and white: a 2x reduction averages them to grey.
        let plane: Plane = (0..16)
            .map(|i| if i % 2 == 0 { 0 } else { 65535 })
            .collect();
        let data = set_data(HashMap::from([(
            Source::channel(Channel::Roughness),
            plane,
        )]));
        for format in ExportFormat::ALL {
            let files = write_set(
                &preset,
                &data,
                "p",
                dir.path(),
                &WriteOptions {
                    format,
                    padding: 0,
                    size: Some(2),
                    ..Default::default()
                },
                &mut |_| {},
            )
            .expect("write");
            assert_eq!((files[0].width, files[0].height), (2, 2));
            assert!(
                files[0]
                    .path
                    .extension()
                    .is_some_and(|e| e == format.extension())
            );
            assert!(files[0].path.exists());
        }
        let img = cadmium_image_io::read_png(&dir.path().join("r.png")).expect("read");
        assert!((img.data[0] - 0.5).abs() < 0.01);
    }

    #[test]
    fn colors_are_written_in_the_space_that_is_wanted() {
        let color = Vec4::new(0.6, 0.3, 0.1, 1.0);
        let gl = NormalConvention::OpenGl;
        for space in ColorSpace::ALL {
            for format in [ExportFormat::Png, ExportFormat::Exr] {
                let coding = format.coding(space);
                let value = |c, v, k| encode_component(c, v, k, gl, coding);
                let written = Vec3::from([0, 1, 2].map(|k| value(Channel::BaseColor, color, k)));
                // (The curve is undone in EXR files.)
                let read = match format {
                    ExportFormat::Exr => {
                        space.light_to_working(written.map(cadmium_material::color::srgb_to_linear))
                    }
                    _ => space.to_working(written),
                };
                assert!(
                    (read - color.truncate()).abs().max_element() < 1e-4,
                    "{space:?}"
                );
                // Values are none of its business, nor is grey of its primaries.
                assert_eq!(value(Channel::Roughness, Vec4::splat(0.3), 0), 0.3);
                let grey = value(Channel::BaseColor, Vec4::splat(0.2), 1);
                assert!((grey - coding.number(0.2)).abs() < 1e-5);
                // Diffuse of what is half metal is half of it, in any space.
                let diffuse = Source::Diffuse { component: 0 }.make(grey, 0.5, coding);
                assert!(
                    (diffuse - coding.number(0.1)).abs() < 1e-4,
                    "{space:?} {diffuse}"
                );
            }
        }
    }

    #[test]
    fn components_encode_by_channel_semantics() {
        let grey = Vec4::splat(0.5);
        assert_eq!(
            encode_component(
                Channel::Roughness,
                grey,
                0,
                NormalConvention::OpenGl,
                Coding::default()
            ),
            0.5
        );
        assert!(
            (encode_component(
                Channel::BaseColor,
                grey,
                0,
                NormalConvention::OpenGl,
                Coding::default()
            ) - 0.735_357)
                .abs()
                < 1e-4
        );
        let up = Vec4::new(0.0, 1.0, 0.0, 0.0);
        let gl = encode_component(
            Channel::Normal,
            up,
            1,
            NormalConvention::OpenGl,
            Coding::default(),
        );
        let dx = encode_component(
            Channel::Normal,
            up,
            1,
            NormalConvention::DirectX,
            Coding::default(),
        );
        assert!((gl - 1.0).abs() < 1e-6 && dx.abs() < 1e-6);
        assert_eq!(
            encode_component(
                Channel::Height,
                Vec4::ZERO,
                0,
                NormalConvention::OpenGl,
                Coding::default()
            ),
            0.5
        );
        assert_eq!(
            map_file_name(
                &builtin_presets()[2].maps[0],
                "My Proj",
                "Car Body",
                ExportFormat::Tga,
                None,
            ),
            "T_Car_Body_BaseColor.tga"
        );
        assert_eq!(
            map_file_name(
                &builtin_presets()[2].maps[0],
                "My Proj",
                "Car Body",
                ExportFormat::Png,
                Some(1012),
            ),
            "T_Car_Body_BaseColor.1012.png"
        );
        let mut named = builtin_presets()[2].maps[0].clone();
        named.name = "$textureSet_$udim_color".into();
        assert_eq!(
            map_file_name(&named, "p", "Body", ExportFormat::Png, Some(1001)),
            "Body_1001_color.png"
        );
    }
}
