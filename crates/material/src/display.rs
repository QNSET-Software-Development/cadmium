//! Display transforms: how light, which has no upper end, is shown on a screen, which has.
//! `shaders/render/display.wgsl` is a port of it.

use crate::color::srgb_to_linear;
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// The transforms there are. (Their order is that of the shader's numbers.)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisplayTransform {
    /// Narkowicz's fit of ACES.
    #[default]
    Film,
    /// Light as it is, cut off at white: base colours look as they are painted in light of 1.
    Standard,
    /// Hill's fit of the ACES 1.0 output for sRGB screens.
    Aces,
    /// A fit of Sobotka's AgX. (Blender's own is in the configuration that comes with it.)
    Agx,
    /// Khronos' neutral transform, for true colours of products.
    Neutral,
    /// A [`DisplayTable`]: a view of an OpenColorIO configuration, or a LUT file.
    Table,
}

impl DisplayTransform {
    pub const ALL: [DisplayTransform; 6] = [
        DisplayTransform::Film,
        DisplayTransform::Standard,
        DisplayTransform::Aces,
        DisplayTransform::Agx,
        DisplayTransform::Neutral,
        DisplayTransform::Table,
    ];

    pub fn label(self) -> &'static str {
        match self {
            DisplayTransform::Film => "Film (ACES-like)",
            DisplayTransform::Standard => "Standard (sRGB)",
            DisplayTransform::Aces => "ACES 1.0",
            DisplayTransform::Agx => "AgX",
            DisplayTransform::Neutral => "Neutral (Khronos)",
            DisplayTransform::Table => "From a file",
        }
    }

    /// `light` (linear Rec. 709, exposed) as it is shown: linear, 0 to 1, to be encoded as sRGB.
    pub fn show(self, light: Vec3, table: Option<&DisplayTable>) -> Vec3 {
        let x = light.max(Vec3::ZERO);
        let clamp = |v: Vec3| v.clamp(Vec3::ZERO, Vec3::ONE);
        match self {
            DisplayTransform::Film => {
                clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14))
            }
            DisplayTransform::Standard => clamp(x),
            DisplayTransform::Aces => aces(x),
            DisplayTransform::Agx => agx(x),
            DisplayTransform::Neutral => neutral(x),
            DisplayTransform::Table => table.map_or(clamp(x), |t| t.show(x)),
        }
    }
}

fn rows(v: Vec3, m: [[f32; 3]; 3]) -> Vec3 {
    Vec3::from(m.map(|r| v.dot(Vec3::from(r))))
}

fn aces(x: Vec3) -> Vec3 {
    let c = rows(
        x,
        [
            [0.59719, 0.35458, 0.04823],
            [0.07600, 0.90834, 0.01566],
            [0.02840, 0.13383, 0.83777],
        ],
    );
    let r = (c * (c + 0.024_578_6) - 0.000_090_537) / (c * (0.983_729 * c + 0.432_951) + 0.238_081);
    rows(
        r,
        [
            [1.60475, -0.53108, -0.07367],
            [-0.10208, 1.10813, -0.00605],
            [-0.00327, -0.07276, 1.07602],
        ],
    )
    .clamp(Vec3::ZERO, Vec3::ONE)
}

fn agx(x: Vec3) -> Vec3 {
    // Into Rec. 2020, and its primaries drawn in...
    let wide = rows(
        x,
        [
            [0.6274, 0.3293, 0.0433],
            [0.0691, 0.9195, 0.0113],
            [0.0164, 0.0880, 0.8956],
        ],
    );
    let inset = rows(
        wide,
        [
            [0.856_627_15, 0.095_121_24, 0.048_251_606],
            [0.137_318_97, 0.761_242, 0.101_439_04],
            [0.111_898_21, 0.076_799_42, 0.811_302_37],
        ],
    );
    // ...the curve, over 16.5 stops...
    let e = inset
        .max(Vec3::splat(1e-10))
        .map(|v| ((v.log2() + 12.47393) / 16.499_999).clamp(0.0, 1.0));
    let s = e.map(|x| {
        let (x2, x4) = (x * x, x * x * x * x);
        15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
            - 0.00232
    });
    // ...and back out.
    let outset = rows(
        s,
        [
            [1.127_100_6, -0.110_606_64, -0.016_493_939],
            [-0.141_329_76, 1.157_823_7, -0.016_493_939],
            [-0.141_329_76, -0.110_606_64, 1.251_936_4],
        ],
    );
    let l = outset.max(Vec3::ZERO).map(|v| v.powf(2.2));
    rows(
        l,
        [
            [1.6605, -0.5876, -0.0728],
            [-0.1246, 1.1329, -0.0083],
            [-0.0182, -0.1006, 1.1187],
        ],
    )
    .clamp(Vec3::ZERO, Vec3::ONE)
}

fn neutral(x: Vec3) -> Vec3 {
    const START: f32 = 0.8 - 0.04;
    let low = x.min_element();
    let offset = if low < 0.08 {
        low - 6.25 * low * low
    } else {
        0.04
    };
    let c = x - offset;
    let peak = c.max_element();
    if peak < START {
        return c.clamp(Vec3::ZERO, Vec3::ONE);
    }
    let d = 1.0 - START;
    let top = 1.0 - d * d / (peak + d - START);
    let g = 1.0 - 1.0 / (0.15 * (peak - top) + 1.0);
    (c * (top / peak))
        .lerp(Vec3::splat(top), g)
        .clamp(Vec3::ZERO, Vec3::ONE)
}

/// A display transform as a cube of colours: encoded ones, for light from 2^-12 to 2^8, evenly in
/// stops along each side.
#[derive(Debug, Clone, PartialEq)]
pub struct DisplayTable {
    pub side: usize,
    /// Red fastest, then green, then blue.
    pub colors: Vec<Vec3>,
}

/// The darkest light a table tells from black, and how many stops it goes over.
pub const TABLE_LOW: f32 = -12.0;
pub const TABLE_STOPS: f32 = 20.0;

impl DisplayTable {
    pub const SIDE: usize = 64;

    /// The table of `show`, which takes linear light and gives encoded colours.
    pub fn of(side: usize, show: impl Fn(Vec3) -> Vec3) -> DisplayTable {
        let light = |k: usize| {
            if k == 0 {
                0.0
            } else {
                (TABLE_LOW + TABLE_STOPS * k as f32 / (side - 1) as f32).exp2()
            }
        };
        let mut colors = Vec::with_capacity(side * side * side);
        for b in 0..side {
            for g in 0..side {
                for r in 0..side {
                    colors.push(show(Vec3::new(light(r), light(g), light(b))));
                }
            }
        }
        DisplayTable { side, colors }
    }

    /// The linear colour shown for `light`.
    pub fn show(&self, light: Vec3) -> Vec3 {
        let last = self.side - 1;
        let at = light.map(|v| {
            ((v.max(1e-10).log2() - TABLE_LOW) / TABLE_STOPS).clamp(0.0, 1.0) * last as f32
        });
        let low = at.map(|v| v.floor().min((last - 1) as f32));
        let f = at - low;
        let [x, y, z] = low.to_array().map(|v| v as usize);
        let c = |dx: usize, dy: usize, dz: usize| {
            self.colors[((z + dz) * self.side + y + dy) * self.side + x + dx]
        };
        let row = |dy, dz| c(0, dy, dz).lerp(c(1, dy, dz), f.x);
        let plane = |dz| row(0, dz).lerp(row(1, dz), f.y);
        plane(0)
            .lerp(plane(1), f.z)
            .clamp(Vec3::ZERO, Vec3::ONE)
            .map(srgb_to_linear)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::linear_to_srgb;

    /// Every transform keeps black black (nearly), greys grey, and brighter light brighter.
    #[test]
    fn transforms_keep_greys_and_order() {
        let table = DisplayTable::of(DisplayTable::SIDE, |v| agx(v).map(linear_to_srgb));
        for t in DisplayTransform::ALL {
            assert!(
                t.show(Vec3::ZERO, Some(&table)).max_element() < 0.005,
                "{t:?}"
            );
            let mut before = -1.0;
            for stop in -9..9 {
                let grey = t.show(Vec3::splat(2.0f32.powi(stop)), Some(&table));
                let [r, g, b] = grey.to_array();
                assert!(
                    (r - g).abs() < 0.01 && (b - g).abs() < 0.01,
                    "{t:?}: {grey}"
                );
                assert!(g >= before - 1e-4, "{t:?} at {stop}");
                before = g;
            }
            assert!(before > 0.8, "{t:?}: white is {before}");
        }
        // As a table a transform looks as it does itself.
        for light in [
            Vec3::new(0.18, 0.18, 0.18),
            Vec3::new(1.5, 0.2, 0.05),
            Vec3::new(0.02, 0.4, 3.0),
        ] {
            let off = (table.show(light) - agx(light)).abs().max_element();
            assert!(off < 0.01, "{light}: {off}");
        }
    }

    #[test]
    fn neutral_leaves_colours_as_they_are_painted() {
        // (But for the 4% a surface reflects, which it takes off again.)
        let seen = Vec3::new(0.5, 0.2, 0.1);
        let shown = DisplayTransform::Neutral.show(seen + 0.04, None);
        assert!((shown - seen).abs().max_element() < 1e-5, "{shown}");
        assert_eq!(DisplayTransform::Standard.show(seen * 4.0, None).x, 1.0);
    }
}
