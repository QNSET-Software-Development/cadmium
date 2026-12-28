//! Material channel definitions and the colour/data rules every other crate must follow.
//!
//! **All painting and compositing math happens in linear values.** Colour channels are converted
//! to and from sRGB only at the boundaries (colour pickers, 8-bit storage, image import/export).
//! Data channels (normal, roughness, metallic, height, AO, opacity) are never gamma-transformed.

use glam::{Vec3, Vec4};
use serde::{Deserialize, Serialize};

pub mod color;
pub mod display;
mod maps;
pub mod normal;
pub mod ocio;
pub mod openpbr;
pub mod space;

pub use maps::ExtraMap;
pub use openpbr::SurfaceSettings;

/// How a channel's values must be interpreted when crossing an encoding boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Semantics {
    /// Display-referred colour: stored linearly, encoded with the sRGB transfer function in
    /// 8-bit images.
    Color,
    /// Non-colour data: stored and exported as-is.
    Data,
}

/// What a Texture Set can be painted with: the metallic/roughness channels, and those of the rest
/// of OpenPBR 1.1 ([`openpbr`]). Their order is that of the compositor's shader, and the first
/// [`Channel::STANDARD`] are all a Texture Set without OpenPBR's others works with: new ones go to
/// the end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Channel {
    BaseColor,
    Metallic,
    Roughness,
    Normal,
    Height,
    AmbientOcclusion,
    Opacity,
    Emissive,
    /// How strongly the surface under its coat reflects (`specular_weight`).
    SpecularLevel,
    /// The tint of those reflections; of a metal, of its edges (`specular_color`).
    SpecularColor,
    /// How stretched highlights are (`specular_roughness_anisotropy`)...
    Anisotropy,
    /// ...and which way: turns of the tangent.
    AnisotropyAngle,
    /// A clear coat over everything but fuzz (`coat_weight`, `coat_color`, `coat_roughness`).
    Coat,
    CoatColor,
    CoatRoughness,
    /// Fibres or dust on top (`fuzz_weight`, `fuzz_color`, `fuzz_roughness`).
    Fuzz,
    FuzzColor,
    FuzzRoughness,
    /// Light that goes in and comes out nearby (`subsurface_weight`, `subsurface_color`).
    Subsurface,
    SubsurfaceColor,
    /// Light that goes through (`transmission_weight`, `transmission_color`).
    Transmission,
    TransmissionColor,
    /// A film as thin as light's waves are long (`thin_film_weight`), and how thick it is, in
    /// thousandths of a millimetre (`thin_film_thickness`).
    ThinFilm,
    ThinFilmThickness,
    /// What it means is up to the project: channels the surface makes nothing of, painted and
    /// exported for what reads them in a game (wetness, wear, which team's colour goes where).
    /// Four of one value each...
    #[serde(rename = "custom_1")]
    Custom1,
    #[serde(rename = "custom_2")]
    Custom2,
    #[serde(rename = "custom_3")]
    Custom3,
    #[serde(rename = "custom_4")]
    Custom4,
    /// ...and four colours.
    #[serde(rename = "custom_color_1")]
    CustomColor1,
    #[serde(rename = "custom_color_2")]
    CustomColor2,
    #[serde(rename = "custom_color_3")]
    CustomColor3,
    #[serde(rename = "custom_color_4")]
    CustomColor4,
}

impl Channel {
    /// The metallic/roughness channels.
    pub const STANDARD: usize = 8;

    /// Those a surface is made of: the ones after them are the project's own.
    pub const SURFACE: usize = 24;

    /// The project's own channels: four of one value, then four colours.
    pub const CUSTOM: [Channel; 8] = [
        Channel::Custom1,
        Channel::Custom2,
        Channel::Custom3,
        Channel::Custom4,
        Channel::CustomColor1,
        Channel::CustomColor2,
        Channel::CustomColor3,
        Channel::CustomColor4,
    ];

    pub const ALL: [Channel; 32] = [
        Channel::BaseColor,
        Channel::Metallic,
        Channel::Roughness,
        Channel::Normal,
        Channel::Height,
        Channel::AmbientOcclusion,
        Channel::Opacity,
        Channel::Emissive,
        Channel::SpecularLevel,
        Channel::SpecularColor,
        Channel::Anisotropy,
        Channel::AnisotropyAngle,
        Channel::Coat,
        Channel::CoatColor,
        Channel::CoatRoughness,
        Channel::Fuzz,
        Channel::FuzzColor,
        Channel::FuzzRoughness,
        Channel::Subsurface,
        Channel::SubsurfaceColor,
        Channel::Transmission,
        Channel::TransmissionColor,
        Channel::ThinFilm,
        Channel::ThinFilmThickness,
        Channel::Custom1,
        Channel::Custom2,
        Channel::Custom3,
        Channel::Custom4,
        Channel::CustomColor1,
        Channel::CustomColor2,
        Channel::CustomColor3,
        Channel::CustomColor4,
    ];

    /// Its place in [`Channel::ALL`].
    pub fn index(self) -> usize {
        self as usize
    }

    /// One of the metallic/roughness channels.
    pub fn is_standard(self) -> bool {
        self.index() < Channel::STANDARD
    }

    /// One of the project's own channels ([`Channel::CUSTOM`]).
    pub fn is_custom(self) -> bool {
        self.index() >= Channel::SURFACE
    }

    /// How many of [`Channel::ALL`], from the first, there are to work with for `channels` to be
    /// among them: the standard ones, those of a surface, or all.
    pub fn span<'a>(channels: impl IntoIterator<Item = &'a Channel>) -> usize {
        let last = channels.into_iter().map(|c| c.index()).max().unwrap_or(0);
        [Channel::STANDARD, Channel::SURFACE]
            .into_iter()
            .find(|n| last < *n)
            .unwrap_or(Channel::ALL.len())
    }

    /// Whether it holds a colour (and not one value, or a direction).
    pub fn is_color(self) -> bool {
        self.semantics() == Semantics::Color
    }

    pub fn semantics(self) -> Semantics {
        match self {
            Channel::BaseColor
            | Channel::Emissive
            | Channel::SpecularColor
            | Channel::CoatColor
            | Channel::FuzzColor
            | Channel::SubsurfaceColor
            | Channel::TransmissionColor
            | Channel::CustomColor1
            | Channel::CustomColor2
            | Channel::CustomColor3
            | Channel::CustomColor4 => Semantics::Color,
            _ => Semantics::Data,
        }
    }

    /// The part of the surface it is of, as lists of channels show them.
    pub fn group(self) -> &'static str {
        match self {
            c if c.is_standard() => "Standard",
            c if c.is_custom() => "Custom",
            Channel::SpecularLevel
            | Channel::SpecularColor
            | Channel::Anisotropy
            | Channel::AnisotropyAngle => "Reflections",
            Channel::Coat | Channel::CoatColor | Channel::CoatRoughness => "Coat",
            Channel::Fuzz | Channel::FuzzColor | Channel::FuzzRoughness => "Fuzz",
            Channel::Subsurface | Channel::SubsurfaceColor => "Subsurface",
            Channel::Transmission | Channel::TransmissionColor => "Transmission",
            _ => "Thin film",
        }
    }

    /// Its name in files, settings and scripts.
    pub fn key(self) -> &'static str {
        match self {
            Channel::BaseColor => "base_color",
            Channel::Metallic => "metallic",
            Channel::Roughness => "roughness",
            Channel::Normal => "normal",
            Channel::Height => "height",
            Channel::AmbientOcclusion => "ambient_occlusion",
            Channel::Opacity => "opacity",
            Channel::Emissive => "emissive",
            Channel::SpecularLevel => "specular_level",
            Channel::SpecularColor => "specular_color",
            Channel::Anisotropy => "anisotropy",
            Channel::AnisotropyAngle => "anisotropy_angle",
            Channel::Coat => "coat",
            Channel::CoatColor => "coat_color",
            Channel::CoatRoughness => "coat_roughness",
            Channel::Fuzz => "fuzz",
            Channel::FuzzColor => "fuzz_color",
            Channel::FuzzRoughness => "fuzz_roughness",
            Channel::Subsurface => "subsurface",
            Channel::SubsurfaceColor => "subsurface_color",
            Channel::Transmission => "transmission",
            Channel::TransmissionColor => "transmission_color",
            Channel::ThinFilm => "thin_film",
            Channel::ThinFilmThickness => "thin_film_thickness",
            Channel::Custom1 => "custom_1",
            Channel::Custom2 => "custom_2",
            Channel::Custom3 => "custom_3",
            Channel::Custom4 => "custom_4",
            Channel::CustomColor1 => "custom_color_1",
            Channel::CustomColor2 => "custom_color_2",
            Channel::CustomColor3 => "custom_color_3",
            Channel::CustomColor4 => "custom_color_4",
        }
    }

    /// Number of meaningful components (1 = scalar, 3 = RGB/XYZ).
    pub fn components(self) -> usize {
        match self {
            Channel::Normal => 3,
            c if c.is_color() => 3,
            _ => 1,
        }
    }

    /// Value of an untouched texel, in linear working space. Normal is a tangent-space vector
    /// (not an encoded colour); height is signed around zero.
    pub fn default_value(self) -> Vec4 {
        match self {
            // sRGB 128 mid-grey (linear 0.2158).
            Channel::BaseColor => Vec4::new(0.215_861, 0.215_861, 0.215_861, 1.0),
            Channel::Roughness => Vec4::splat(0.5),
            Channel::Normal => Vec3::Z.extend(0.0),
            Channel::AmbientOcclusion | Channel::Opacity => Vec4::ONE,
            Channel::Metallic | Channel::Height | Channel::Emissive => Vec4::ZERO,
            // OpenPBR's own.
            Channel::SpecularLevel
            | Channel::SpecularColor
            | Channel::CoatColor
            | Channel::FuzzColor
            | Channel::TransmissionColor => Vec4::ONE,
            Channel::FuzzRoughness | Channel::ThinFilmThickness => Vec4::splat(0.5),
            Channel::SubsurfaceColor => Vec4::new(0.8, 0.8, 0.8, 1.0),
            Channel::Anisotropy
            | Channel::AnisotropyAngle
            | Channel::Coat
            | Channel::CoatRoughness
            | Channel::Fuzz
            | Channel::Subsurface
            | Channel::Transmission
            | Channel::ThinFilm
            | Channel::Custom1
            | Channel::Custom2
            | Channel::Custom3
            | Channel::Custom4
            | Channel::CustomColor1
            | Channel::CustomColor2
            | Channel::CustomColor3
            | Channel::CustomColor4 => Vec4::ZERO,
        }
    }

    /// What it is called where the project has no name of its own for it.
    pub fn display_name(self) -> &'static str {
        match self {
            Channel::BaseColor => "Base Color",
            Channel::Metallic => "Metallic",
            Channel::Roughness => "Roughness",
            Channel::Normal => "Normal",
            Channel::Height => "Height",
            Channel::AmbientOcclusion => "Ambient Occlusion",
            Channel::Opacity => "Opacity",
            Channel::Emissive => "Emissive",
            Channel::SpecularLevel => "Specular Level",
            Channel::SpecularColor => "Specular Color",
            Channel::Anisotropy => "Anisotropy",
            Channel::AnisotropyAngle => "Anisotropy Angle",
            Channel::Coat => "Coat",
            Channel::CoatColor => "Coat Color",
            Channel::CoatRoughness => "Coat Roughness",
            Channel::Fuzz => "Fuzz",
            Channel::FuzzColor => "Fuzz Color",
            Channel::FuzzRoughness => "Fuzz Roughness",
            Channel::Subsurface => "Subsurface",
            Channel::SubsurfaceColor => "Subsurface Color",
            Channel::Transmission => "Transmission",
            Channel::TransmissionColor => "Transmission Color",
            Channel::ThinFilm => "Thin Film",
            Channel::ThinFilmThickness => "Thin Film Thickness",
            Channel::Custom1 => "Custom 1",
            Channel::Custom2 => "Custom 2",
            Channel::Custom3 => "Custom 3",
            Channel::Custom4 => "Custom 4",
            Channel::CustomColor1 => "Custom Color 1",
            Channel::CustomColor2 => "Custom Color 2",
            Channel::CustomColor3 => "Custom Color 3",
            Channel::CustomColor4 => "Custom Color 4",
        }
    }
}

/// A linear-light RGB colour. The type exists so that sRGB-encoded values cannot be passed
/// where linear values are expected without an explicit conversion.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct LinearRgb(pub [f32; 3]);

impl LinearRgb {
    pub fn from_srgb8(rgb: [u8; 3]) -> Self {
        LinearRgb(rgb.map(|c| color::srgb_to_linear(c as f32 / 255.0)))
    }

    pub fn to_srgb8(self) -> [u8; 3] {
        self.0.map(|c| color::quantize_u8(color::linear_to_srgb(c)))
    }

    pub fn from_srgb(rgb: [f32; 3]) -> Self {
        LinearRgb(rgb.map(color::srgb_to_linear))
    }

    pub fn to_srgb(self) -> [f32; 3] {
        self.0.map(color::linear_to_srgb)
    }

    pub fn to_vec3(self) -> Vec3 {
        Vec3::from(self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_colour_channels_are_gamma_encoded() {
        for c in Channel::ALL {
            let named = matches!(c, Channel::Emissive) || c.key().contains("_color");
            assert_eq!(c.semantics() == Semantics::Color, named, "{c:?}");
            assert_eq!(c.components() == 3, named || c == Channel::Normal, "{c:?}");
        }
    }

    #[test]
    fn channels_are_listed_in_order_and_named_as_files_name_them() {
        for (k, c) in Channel::ALL.into_iter().enumerate() {
            assert_eq!(c.index(), k);
            assert_eq!(
                serde_json::to_string(&c).expect("json"),
                format!("\"{}\"", c.key())
            );
            assert_eq!(c.is_standard(), c.group() == "Standard");
            assert_eq!(c.is_custom(), c.group() == "Custom");
            assert_eq!(c.is_custom(), Channel::CUSTOM.contains(&c));
            assert_eq!(
                c.display_name().to_lowercase().replace(' ', "_"),
                c.key(),
                "scripts find a channel by either name"
            );
        }
    }

    #[test]
    fn channels_are_worked_with_by_the_part_that_is_needed() {
        use Channel::*;
        assert_eq!(Channel::span(&[]), 8);
        assert_eq!(Channel::span(&[BaseColor, Emissive]), 8);
        assert_eq!(Channel::span(&[SpecularLevel]), 24);
        assert_eq!(Channel::span(&[ThinFilmThickness, Height]), 24);
        assert_eq!(Channel::span(&[Height, Custom1]), 32);
    }

    #[test]
    fn srgb8_round_trips_exactly() {
        for v in 0..=255u8 {
            assert_eq!(LinearRgb::from_srgb8([v, v, v]).to_srgb8(), [v, v, v]);
        }
    }
}
