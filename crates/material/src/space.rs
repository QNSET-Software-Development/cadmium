//! Colour spaces: what the numbers of a picture's colours mean. Everything is painted and blended
//! in linear light of the Rec. 709 primaries (those of sRGB); pictures can come in, and textures go
//! out, in others.

use glam::{DMat3, DVec3, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// The primaries of a space and its white, as CIE xy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Primaries {
    pub red: [f64; 2],
    pub green: [f64; 2],
    pub blue: [f64; 2],
    pub white: [f64; 2],
}

pub const D65: [f64; 2] = [0.3127, 0.3290];
/// The white of ACES, near D60.
pub const ACES_WHITE: [f64; 2] = [0.32168, 0.33767];

impl Primaries {
    pub const REC709: Primaries = Primaries {
        red: [0.64, 0.33],
        green: [0.30, 0.60],
        blue: [0.15, 0.06],
        white: D65,
    };
    pub const REC2020: Primaries = Primaries {
        red: [0.708, 0.292],
        green: [0.170, 0.797],
        blue: [0.131, 0.046],
        white: D65,
    };
    pub const P3_D65: Primaries = Primaries {
        red: [0.680, 0.320],
        green: [0.265, 0.690],
        blue: [0.150, 0.060],
        white: D65,
    };
    pub const P3_D60: Primaries = Primaries {
        white: ACES_WHITE,
        ..Primaries::P3_D65
    };
    pub const P3_DCI: Primaries = Primaries {
        white: [0.314, 0.351],
        ..Primaries::P3_D65
    };
    pub const AP0: Primaries = Primaries {
        red: [0.7347, 0.2653],
        green: [0.0, 1.0],
        blue: [0.0001, -0.0770],
        white: ACES_WHITE,
    };
    pub const AP1: Primaries = Primaries {
        red: [0.713, 0.293],
        green: [0.165, 0.830],
        blue: [0.128, 0.044],
        white: ACES_WHITE,
    };

    /// Its colours as CIE XYZ, white having a Y of 1.
    pub fn to_xyz(&self) -> DMat3 {
        let xyz = |[x, y]: [f64; 2]| DVec3::new(x / y, 1.0, (1.0 - x - y) / y);
        // (A primary may have no light of its own: y of 0.)
        let column = |[x, y]: [f64; 2]| DVec3::new(x, y, 1.0 - x - y);
        let m = DMat3::from_cols(column(self.red), column(self.green), column(self.blue));
        let scale = m.inverse() * xyz(self.white);
        m * DMat3::from_diagonal(scale)
    }

    /// Its linear colours as those of `other`; what is white in one is white in the other
    /// (Bradford's adaptation).
    pub fn to(&self, other: &Primaries) -> DMat3 {
        other.to_xyz().inverse() * adaptation(self.white, other.white) * self.to_xyz()
    }
}

/// XYZ seen under one white as it looks under another (Bradford).
pub fn adaptation(from: [f64; 2], to: [f64; 2]) -> DMat3 {
    if from == to {
        return DMat3::IDENTITY;
    }
    let cones = DMat3::from_cols(
        DVec3::new(0.8951, -0.7502, 0.0389),
        DVec3::new(0.2664, 1.7135, -0.0685),
        DVec3::new(-0.1614, 0.0367, 1.0296),
    );
    let white = |[x, y]: [f64; 2]| cones * DVec3::new(x / y, 1.0, (1.0 - x - y) / y);
    let scale = white(to) / white(from);
    cones.inverse() * DMat3::from_diagonal(scale) * cones
}

/// The colour spaces pictures are read in and textures written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorSpace {
    #[default]
    Srgb,
    /// Linear light of sRGB's primaries (Rec. 709).
    LinearSrgb,
    AcesCg,
    #[serde(rename = "aces2065_1")]
    Aces2065,
    DisplayP3,
    LinearRec2020,
}

/// Matrices from the working space and to it, by [`ColorSpace`].
fn matrices() -> &'static [(DMat3, DMat3); 6] {
    static MADE: OnceLock<[(DMat3, DMat3); 6]> = OnceLock::new();
    MADE.get_or_init(|| {
        ColorSpace::ALL.map(|s| {
            let m = Primaries::REC709.to(&s.primaries());
            (m, m.inverse())
        })
    })
}

impl ColorSpace {
    pub const ALL: [ColorSpace; 6] = [
        ColorSpace::Srgb,
        ColorSpace::LinearSrgb,
        ColorSpace::AcesCg,
        ColorSpace::Aces2065,
        ColorSpace::DisplayP3,
        ColorSpace::LinearRec2020,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ColorSpace::Srgb => "sRGB",
            ColorSpace::LinearSrgb => "Linear sRGB (Rec. 709)",
            ColorSpace::AcesCg => "ACEScg",
            ColorSpace::Aces2065 => "ACES2065-1",
            ColorSpace::DisplayP3 => "Display P3",
            ColorSpace::LinearRec2020 => "Linear Rec. 2020",
        }
    }

    pub fn primaries(self) -> Primaries {
        match self {
            ColorSpace::Srgb | ColorSpace::LinearSrgb => Primaries::REC709,
            ColorSpace::AcesCg => Primaries::AP1,
            ColorSpace::Aces2065 => Primaries::AP0,
            ColorSpace::DisplayP3 => Primaries::P3_D65,
            ColorSpace::LinearRec2020 => Primaries::REC2020,
        }
    }

    /// Its numbers are light itself (others have sRGB's curve).
    pub fn is_linear(self) -> bool {
        !matches!(self, ColorSpace::Srgb | ColorSpace::DisplayP3)
    }

    /// One number of light as this space writes it.
    pub fn encode(self, light: f32) -> f32 {
        match self.is_linear() {
            true => light,
            false => crate::color::linear_to_srgb(light),
        }
    }

    pub fn decode(self, value: f32) -> f32 {
        match self.is_linear() {
            true => value,
            false => crate::color::srgb_to_linear(value),
        }
    }

    /// Working light as light of this space's primaries.
    pub fn light_from_working(self, light: Vec3) -> Vec3 {
        match self {
            ColorSpace::Srgb | ColorSpace::LinearSrgb => light,
            _ => (matrices()[self as usize].0 * light.as_dvec3()).as_vec3(),
        }
    }

    pub fn light_to_working(self, light: Vec3) -> Vec3 {
        match self {
            ColorSpace::Srgb | ColorSpace::LinearSrgb => light,
            _ => (matrices()[self as usize].1 * light.as_dvec3()).as_vec3(),
        }
    }

    /// A working colour (linear) as this space writes it.
    pub fn from_working(self, light: Vec3) -> Vec3 {
        self.light_from_working(light).map(|v| self.encode(v))
    }

    /// A colour as this space writes it as a working one (linear; what sRGB cannot show is below 0
    /// or above 1).
    pub fn to_working(self, value: Vec3) -> Vec3 {
        self.light_to_working(value.map(|v| self.decode(v)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrices_are_the_published_ones() {
        let near = |m: DMat3, rows: [[f64; 3]; 3], what: &str| {
            for (r, row) in rows.iter().enumerate() {
                for (c, v) in row.iter().enumerate() {
                    let got = m.col(c)[r];
                    assert!((got - v).abs() < 2e-4, "{what} {r} {c}: {got} {v}");
                }
            }
        };
        near(
            Primaries::REC709.to_xyz(),
            [
                [0.412_39, 0.357_58, 0.180_48],
                [0.212_64, 0.715_17, 0.072_19],
                [0.019_33, 0.119_19, 0.950_53],
            ],
            "Rec. 709 to XYZ",
        );
        near(
            Primaries::REC709.to(&Primaries::AP1),
            [
                [0.613_10, 0.339_52, 0.047_38],
                [0.070_19, 0.916_35, 0.013_45],
                [0.020_62, 0.109_57, 0.869_81],
            ],
            "Rec. 709 to AP1",
        );
        near(
            Primaries::AP1.to(&Primaries::AP0),
            [
                [0.695_45, 0.140_68, 0.163_87],
                [0.044_79, 0.859_67, 0.095_53],
                [-0.005_53, 0.004_03, 1.001_50],
            ],
            "AP1 to AP0",
        );
        near(
            Primaries::REC709.to(&Primaries::P3_D65),
            [
                [0.822_46, 0.177_54, 0.0],
                [0.033_19, 0.966_81, 0.0],
                [0.017_08, 0.072_40, 0.910_52],
            ],
            "Rec. 709 to P3",
        );
    }

    #[test]
    fn colors_come_back_and_grey_stays_grey() {
        for s in ColorSpace::ALL {
            for c in [
                Vec3::new(0.8, 0.1, 0.3),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::ONE,
            ] {
                let back = s.to_working(s.from_working(c));
                assert!((back - c).abs().max_element() < 1e-4, "{s:?} {c} {back}");
            }
            let grey = s.from_working(Vec3::splat(0.18));
            let expected = s.encode(0.18);
            assert!((grey - expected).abs().max_element() < 1e-5, "{s:?} {grey}");
            // Larger spaces hold all of sRGB.
            let red = s.light_from_working(Vec3::X);
            assert!(red.min_element() > -1e-5, "{s:?} {red}");
            let name = serde_json::to_string(&s).expect("named");
            assert_eq!(serde_json::from_str::<ColorSpace>(&name).expect("read"), s);
        }
    }
}
