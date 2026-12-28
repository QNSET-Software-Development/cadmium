//! How the viewport is given the channels.

use crate::Channel;

/// The viewport's maps of what base colour, occlusion, roughness, metallic and normal maps do not
/// hold: each four 8-bit values, colours encoded. A Texture Set has those its channels need, as
/// the layers of one texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExtraMap {
    /// Emissive, and opacity.
    Emission,
    /// Specular colour and level.
    Specular,
    /// Coat colour and weight.
    Coat,
    Fuzz,
    Subsurface,
    Transmission,
    /// Anisotropy and its angle, the roughness of the coat and of the fuzz.
    Fine,
    /// The thin film's weight and thickness.
    Film,
    /// The project's own channels: each a colour and a value.
    Custom1,
    Custom2,
    Custom3,
    Custom4,
}

impl ExtraMap {
    pub const COUNT: usize = 12;

    /// The first of them, which say what the surface looks like.
    pub const SURFACE: usize = 8;

    pub const ALL: [ExtraMap; ExtraMap::COUNT] = [
        ExtraMap::Emission,
        ExtraMap::Specular,
        ExtraMap::Coat,
        ExtraMap::Fuzz,
        ExtraMap::Subsurface,
        ExtraMap::Transmission,
        ExtraMap::Fine,
        ExtraMap::Film,
        ExtraMap::Custom1,
        ExtraMap::Custom2,
        ExtraMap::Custom3,
        ExtraMap::Custom4,
    ];

    /// The one that holds `channel` (`None`: one of the first three maps does).
    pub fn of(channel: Channel) -> Option<ExtraMap> {
        Some(match channel {
            Channel::BaseColor
            | Channel::Metallic
            | Channel::Roughness
            | Channel::Normal
            | Channel::Height
            | Channel::AmbientOcclusion => return None,
            Channel::Emissive | Channel::Opacity => ExtraMap::Emission,
            Channel::SpecularLevel | Channel::SpecularColor => ExtraMap::Specular,
            Channel::Coat | Channel::CoatColor => ExtraMap::Coat,
            Channel::Fuzz | Channel::FuzzColor => ExtraMap::Fuzz,
            Channel::Subsurface | Channel::SubsurfaceColor => ExtraMap::Subsurface,
            Channel::Transmission | Channel::TransmissionColor => ExtraMap::Transmission,
            Channel::Anisotropy
            | Channel::AnisotropyAngle
            | Channel::CoatRoughness
            | Channel::FuzzRoughness => ExtraMap::Fine,
            Channel::ThinFilm | Channel::ThinFilmThickness => ExtraMap::Film,
            Channel::Custom1 | Channel::CustomColor1 => ExtraMap::Custom1,
            Channel::Custom2 | Channel::CustomColor2 => ExtraMap::Custom2,
            Channel::Custom3 | Channel::CustomColor3 => ExtraMap::Custom3,
            Channel::Custom4 | Channel::CustomColor4 => ExtraMap::Custom4,
        })
    }

    /// The colour in its first three values and the value in its fourth, for those that hold such
    /// a pair (the others hold four values).
    pub fn pair(self) -> Option<(Channel, Channel)> {
        Some(match self {
            ExtraMap::Emission => (Channel::Emissive, Channel::Opacity),
            ExtraMap::Specular => (Channel::SpecularColor, Channel::SpecularLevel),
            ExtraMap::Coat => (Channel::CoatColor, Channel::Coat),
            ExtraMap::Fuzz => (Channel::FuzzColor, Channel::Fuzz),
            ExtraMap::Subsurface => (Channel::SubsurfaceColor, Channel::Subsurface),
            ExtraMap::Transmission => (Channel::TransmissionColor, Channel::Transmission),
            ExtraMap::Custom1 => (Channel::CustomColor1, Channel::Custom1),
            ExtraMap::Custom2 => (Channel::CustomColor2, Channel::Custom2),
            ExtraMap::Custom3 => (Channel::CustomColor3, Channel::Custom3),
            ExtraMap::Custom4 => (Channel::CustomColor4, Channel::Custom4),
            ExtraMap::Fine | ExtraMap::Film => return None,
        })
    }

    /// For each map, the layer a Texture Set with `channels` has it in; and how many layers
    /// that makes.
    pub fn layers(channels: &[Channel]) -> ([Option<u32>; ExtraMap::COUNT], u32) {
        let mut count = 0;
        let layers = ExtraMap::ALL.map(|m| {
            channels
                .iter()
                .any(|&c| ExtraMap::of(c) == Some(m))
                .then(|| {
                    count += 1;
                    count - 1
                })
        });
        (layers, count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every channel is in one map, and a Texture Set has the maps of its channels, no more.
    #[test]
    fn a_texture_set_has_the_maps_its_channels_need() {
        let (none, count) = ExtraMap::layers(&[Channel::BaseColor, Channel::Height]);
        assert_eq!((none, count), ([None; ExtraMap::COUNT], 0));
        let (some, count) = ExtraMap::layers(&[
            Channel::BaseColor,
            Channel::CoatRoughness,
            Channel::Coat,
            Channel::Opacity,
        ]);
        assert_eq!(count, 3);
        let at = |m: ExtraMap| some[m as usize];
        assert_eq!(at(ExtraMap::Emission), Some(0));
        assert_eq!(at(ExtraMap::Coat), Some(1));
        assert_eq!(at(ExtraMap::Fine), Some(2));
        assert_eq!(at(ExtraMap::Fuzz), None);
        let (all, count) = ExtraMap::layers(&Channel::ALL);
        assert_eq!(count as usize, ExtraMap::COUNT);
        assert!(all.iter().all(Option::is_some));
        for (k, m) in ExtraMap::ALL.into_iter().enumerate() {
            assert_eq!(m as usize, k);
            if let Some((color, value)) = m.pair() {
                assert!(color.is_color() && !value.is_color());
                assert_eq!([color, value].map(ExtraMap::of), [Some(m); 2]);
            }
        }
    }
}
