//! Filter layers: they change the result of the stack below them (per channel) instead of
//! contributing content of their own, faded by the layer's opacity and mask.

use cadmium_material::{Channel, Semantics};
use serde::{Deserialize, Serialize};

/// Largest blur, sharpen, high-pass, bevel or emboss radius, as a fraction of the (UDIM tile's)
/// texture width.
pub const MAX_FILTER_RADIUS: f32 = 0.1;

/// Largest sharpen amount.
pub const MAX_SHARPEN_AMOUNT: f32 = 4.0;

/// Largest emboss strength and height-to-normal strength.
pub const MAX_FILTER_STRENGTH: f32 = 10.0;

/// Most colour stops of a gradient map.
pub const MAX_GRADIENT_STOPS: usize = 4;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerFilter {
    pub kind: FilterKind,
    /// The channels the filter changes; the others pass through untouched.
    pub channels: Vec<Channel>,
}

impl LayerFilter {
    pub fn new(kind: FilterKind, channels: Vec<Channel>) -> LayerFilter {
        LayerFilter { kind, channels }
    }

    /// Whether the filter changes `channel`: it is ticked and the kind works on it.
    pub fn applies_to(&self, channel: Channel) -> bool {
        self.channels.contains(&channel) && self.kind.supports(channel)
    }

    /// Checks the parameters are in range.
    pub fn validate(&self) -> Result<(), String> {
        let check = |name: &str, v: f32, lo: f32, hi: f32| {
            if (lo..=hi).contains(&v) {
                Ok(())
            } else {
                Err(format!("{name} {v} is outside [{lo}, {hi}]"))
            }
        };
        let radius = |name: &str, r: f32| check(name, r, 0.0, MAX_FILTER_RADIUS);
        match self.kind {
            FilterKind::Blur { radius: r } => radius("blur radius", r),
            FilterKind::Sharpen { radius: r, amount } => {
                radius("sharpen radius", r)?;
                check("sharpen amount", amount, 0.0, MAX_SHARPEN_AMOUNT)
            }
            FilterKind::HighPass { radius: r } => radius("high-pass radius", r),
            FilterKind::Levels { low, high, gamma } => {
                check("levels low", low, 0.0, 1.0)?;
                check("levels high", high, 0.0, 1.0)?;
                check("levels gamma", gamma, 0.05, 10.0)
            }
            FilterKind::ColorCorrection {
                hue,
                saturation,
                brightness,
                contrast,
            } => {
                check("hue", hue, -0.5, 0.5)?;
                check("saturation", saturation, 0.0, 2.0)?;
                check("brightness", brightness, -1.0, 1.0)?;
                check("contrast", contrast, 0.0, 2.0)
            }
            FilterKind::Emboss {
                radius: r,
                angle,
                strength,
            } => {
                radius("emboss distance", r)?;
                check("emboss angle", angle, 0.0, 1.0)?;
                check("emboss strength", strength, 0.0, MAX_FILTER_STRENGTH)
            }
            FilterKind::Bevel {
                width, threshold, ..
            } => {
                radius("bevel width", width)?;
                check("bevel threshold", threshold, -1.0, 1.0)
            }
            FilterKind::GradientMap { stops, count } => {
                if !(2..=MAX_GRADIENT_STOPS as u32).contains(&count) {
                    return Err(format!(
                        "a gradient map has 2 to {MAX_GRADIENT_STOPS} stops"
                    ));
                }
                let used = &stops[..count as usize];
                for s in used {
                    check("gradient stop position", s[0], 0.0, 1.0)?;
                    for c in &s[1..] {
                        check("gradient stop color", *c, 0.0, 1.0)?;
                    }
                }
                if used.windows(2).any(|w| w[1][0] < w[0][0]) {
                    return Err("gradient stops must be in order".into());
                }
                Ok(())
            }
            FilterKind::HeightToNormal { strength } => check(
                "height-to-normal strength",
                strength,
                0.0,
                MAX_FILTER_STRENGTH,
            ),
            FilterKind::NormalToHeight {
                strength,
                radius: r,
            } => {
                radius("normal-to-height radius", r)?;
                check(
                    "normal-to-height strength",
                    strength,
                    0.0,
                    MAX_FILTER_STRENGTH,
                )
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FilterKind {
    /// A Gaussian blur over `radius` (a fraction of the texture width), in texture space.
    Blur { radius: f32 },
    /// Unsharp masking: the difference from a blur over `radius`, `amount` times, added back.
    Sharpen { radius: f32, amount: f32 },
    /// The detail finer than `radius`: the difference from a blur, around mid-grey.
    HighPass { radius: f32 },
    /// Remaps values: at or under `low` become 0, at or over `high` become 1, with `gamma`
    /// shaping the midtones (each component).
    Levels { low: f32, high: f32, gamma: f32 },
    /// Hue shift (turns), saturation, brightness and contrast. Colours are corrected as
    /// sRGB-encoded values; other channels take brightness and contrast only.
    ColorCorrection {
        hue: f32,
        saturation: f32,
        brightness: f32,
        contrast: f32,
    },
    /// Relief lit from `angle` (turns, 0 = from +u): the difference between the values
    /// `radius` (a fraction of the texture width) towards and away from the light, `strength`
    /// times, around mid-grey.
    Emboss {
        radius: f32,
        angle: f32,
        strength: f32,
    },
    /// Rounds the edges of raised height: where height is above `threshold`, it falls to the
    /// threshold over `width` (a fraction of the texture width) towards the edge of that area.
    Bevel { width: f32, threshold: f32 },
    /// Maps colours' brightness through `count` colour stops `[position, r, g, b]` (positions
    /// in order; linear colours, blended as they look).
    GradientMap {
        stops: [[f32; 4]; MAX_GRADIENT_STOPS],
        count: u32,
    },
    /// Adds the slopes of the stack's height (`strength` times) to its normals.
    HeightToNormal { strength: f32 },
    /// The height whose slopes the stack's normals are (`strength` times): the inverse of
    /// height to normal, for the features up to about `radius` (a fraction of the texture
    /// width) across. Larger shapes are left flat.
    NormalToHeight { strength: f32, radius: f32 },
}

impl FilterKind {
    /// One of each kind with neutral or typical settings, in menu order.
    pub fn defaults() -> [FilterKind; 10] {
        [
            FilterKind::Blur { radius: 0.005 },
            FilterKind::Sharpen {
                radius: 0.003,
                amount: 1.0,
            },
            FilterKind::HighPass { radius: 0.01 },
            FilterKind::Levels {
                low: 0.0,
                high: 1.0,
                gamma: 1.0,
            },
            FilterKind::ColorCorrection {
                hue: 0.0,
                saturation: 1.0,
                brightness: 0.0,
                contrast: 1.0,
            },
            FilterKind::Emboss {
                radius: 0.002,
                angle: 0.125,
                strength: 2.0,
            },
            FilterKind::Bevel {
                width: 0.01,
                threshold: 0.0,
            },
            FilterKind::GradientMap {
                stops: [
                    [0.0, 0.02, 0.01, 0.005],
                    [0.5, 0.6, 0.25, 0.05],
                    [1.0, 1.0, 0.95, 0.8],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                count: 3,
            },
            FilterKind::HeightToNormal { strength: 1.0 },
            FilterKind::NormalToHeight {
                strength: 1.0,
                radius: 0.05,
            },
        ]
    }

    pub fn label(&self) -> &'static str {
        match self {
            FilterKind::Blur { .. } => "Blur",
            FilterKind::Sharpen { .. } => "Sharpen",
            FilterKind::HighPass { .. } => "High Pass",
            FilterKind::Levels { .. } => "Levels",
            FilterKind::ColorCorrection { .. } => "Color Correction",
            FilterKind::Emboss { .. } => "Emboss",
            FilterKind::Bevel { .. } => "Bevel",
            FilterKind::GradientMap { .. } => "Gradient Map",
            FilterKind::HeightToNormal { .. } => "Height to Normal",
            FilterKind::NormalToHeight { .. } => "Normal to Height",
        }
    }

    /// Whether the kind works on `channel`. Normals are vectors: only blurs and sharpening
    /// apply to them, and height-to-normal writes them. Bevel shapes height; gradient maps
    /// colour.
    pub fn supports(&self, channel: Channel) -> bool {
        let colour = channel.semantics() == Semantics::Color;
        match self {
            FilterKind::Blur { .. } | FilterKind::Sharpen { .. } => true,
            FilterKind::HighPass { .. }
            | FilterKind::Levels { .. }
            | FilterKind::ColorCorrection { .. }
            | FilterKind::Emboss { .. } => channel != Channel::Normal,
            FilterKind::Bevel { .. } => channel == Channel::Height,
            FilterKind::GradientMap { .. } => colour,
            FilterKind::HeightToNormal { .. } => channel == Channel::Normal,
            FilterKind::NormalToHeight { .. } => channel == Channel::Height,
        }
    }

    /// The blur the kind is computed from (blur, sharpen, high pass, bevel): its radius.
    pub fn radius(&self) -> Option<f32> {
        match *self {
            FilterKind::Blur { radius }
            | FilterKind::Sharpen { radius, .. }
            | FilterKind::HighPass { radius }
            | FilterKind::NormalToHeight { radius, .. } => Some(radius),
            FilterKind::Bevel { width, .. } => Some(width),
            _ => None,
        }
    }

    /// Whether the result at a texel depends on the stack at other texels.
    pub fn reads_neighbours(&self) -> bool {
        self.radius().is_some()
            || matches!(
                self,
                FilterKind::Emboss { .. } | FilterKind::HeightToNormal { .. }
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid_and_kinds_pick_their_channels() {
        for kind in FilterKind::defaults() {
            let f = LayerFilter::new(kind, Channel::ALL.to_vec());
            f.validate().expect("valid");
            let normals = matches!(
                kind,
                FilterKind::Blur { .. }
                    | FilterKind::Sharpen { .. }
                    | FilterKind::HeightToNormal { .. }
            );
            assert_eq!(f.applies_to(Channel::Normal), normals, "{kind:?}");
        }
        let f = LayerFilter::new(FilterKind::Blur { radius: 0.5 }, vec![Channel::Roughness]);
        assert!(f.validate().is_err());
        assert!(!f.applies_to(Channel::BaseColor));
        let bevel = FilterKind::defaults()[6];
        assert!(bevel.supports(Channel::Height) && !bevel.supports(Channel::Roughness));
        let mut gradient = FilterKind::defaults()[7];
        assert!(gradient.supports(Channel::Emissive) && !gradient.supports(Channel::Metallic));
        if let FilterKind::GradientMap { stops, .. } = &mut gradient {
            stops[1][0] = 0.0;
            stops[0][0] = 0.6;
        }
        assert!(
            LayerFilter::new(gradient, vec![]).validate().is_err(),
            "stops out of order"
        );
    }
}
