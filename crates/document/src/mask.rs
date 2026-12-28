//! Layer masks: a base value plus a stack of effects, evaluated bottom to top.

use crate::LayerId;
use cadmium_painting::{Stroke, SurfaceTexture, TexturePlacement};
use cadmium_procedural::Generator;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mask {
    pub enabled: bool,
    pub invert: bool,
    /// Value before any effect: White shows the layer everywhere, Black hides it.
    pub base: MaskBase,
    /// Bottom to top.
    pub effects: Vec<MaskEffect>,
}

impl Mask {
    pub fn new(base: MaskBase) -> Mask {
        Mask {
            enabled: true,
            invert: false,
            base,
            effects: Vec::new(),
        }
    }

    pub fn effect(&self, id: LayerId) -> Option<&MaskEffect> {
        self.effects.iter().find(|e| e.id == id)
    }

    pub fn effect_mut(&mut self, id: LayerId) -> Option<&mut MaskEffect> {
        self.effects.iter_mut().find(|e| e.id == id)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskBase {
    White,
    Black,
}

impl MaskBase {
    pub fn value(self) -> f32 {
        match self {
            MaskBase::White => 1.0,
            MaskBase::Black => 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaskEffect {
    pub id: LayerId,
    pub name: String,
    pub enabled: bool,
    pub opacity: f32,
    pub blend: MaskBlend,
    pub kind: MaskEffectKind,
}

impl MaskEffect {
    fn with(id: LayerId, name: &str, blend: MaskBlend, kind: MaskEffectKind) -> MaskEffect {
        MaskEffect {
            id,
            name: name.to_owned(),
            enabled: true,
            opacity: 1.0,
            blend,
            kind,
        }
    }

    pub fn paint(id: LayerId) -> MaskEffect {
        MaskEffect::with(
            id,
            "Paint",
            MaskBlend::Normal,
            MaskEffectKind::Paint {
                strokes: Vec::new(),
            },
        )
    }

    pub fn fill(id: LayerId, value: f32) -> MaskEffect {
        MaskEffect::with(
            id,
            "Fill",
            MaskBlend::Normal,
            MaskEffectKind::Fill { value },
        )
    }

    pub fn generator(id: LayerId, generator: Generator) -> MaskEffect {
        MaskEffect::with(
            id,
            generator.label(),
            MaskBlend::Normal,
            MaskEffectKind::Generator { generator },
        )
    }

    pub fn texture(
        id: LayerId,
        texture: SurfaceTexture,
        placement: TexturePlacement,
    ) -> MaskEffect {
        MaskEffect::with(
            id,
            "Image",
            MaskBlend::Normal,
            MaskEffectKind::Texture {
                texture,
                placement,
                warp: None,
            },
        )
    }

    pub fn graph(id: LayerId, graph: cadmium_graph::GraphUse, name: &str) -> MaskEffect {
        MaskEffect::with(
            id,
            name,
            MaskBlend::Normal,
            MaskEffectKind::Graph {
                graph: Box::new(graph),
                placement: TexturePlacement::default(),
            },
        )
    }

    pub fn levels(id: LayerId) -> MaskEffect {
        MaskEffect::with(
            id,
            "Levels",
            MaskBlend::Normal,
            MaskEffectKind::Levels {
                low: 0.0,
                high: 1.0,
                gamma: 1.0,
            },
        )
    }

    /// A curve that leaves the mask unchanged until edited.
    pub fn curve(id: LayerId) -> MaskEffect {
        MaskEffect::with(
            id,
            "Curve",
            MaskBlend::Normal,
            MaskEffectKind::Curve {
                points: CURVE_IDENTITY,
            },
        )
    }

    pub fn blur(id: LayerId) -> MaskEffect {
        MaskEffect::with(
            id,
            "Blur",
            MaskBlend::Normal,
            MaskEffectKind::Blur { radius: 0.004 },
        )
    }

    pub fn warp(id: LayerId) -> MaskEffect {
        MaskEffect::with(
            id,
            "Warp",
            MaskBlend::Normal,
            MaskEffectKind::Warp {
                intensity: 0.004,
                scale: 0.05,
                seed: 8,
            },
        )
    }

    /// Reads `layer`'s painted `channel` (an anchor point).
    pub fn anchor(id: LayerId, layer: LayerId, channel: cadmium_material::Channel) -> MaskEffect {
        MaskEffect::with(
            id,
            "Anchor",
            MaskBlend::Normal,
            MaskEffectKind::Anchor {
                layer,
                channel,
                stack: false,
            },
        )
    }

    /// Reads the stack's result in `channel` just above `layer` (an anchor point on the stack).
    pub fn stack_anchor(
        id: LayerId,
        layer: LayerId,
        channel: cadmium_material::Channel,
    ) -> MaskEffect {
        MaskEffect::with(
            id,
            "Anchor",
            MaskBlend::Normal,
            MaskEffectKind::Anchor {
                layer,
                channel,
                stack: true,
            },
        )
    }
}

/// Curve points at inputs 0, 1/4, 1/2, 3/4 and 1 that leave values unchanged.
pub const CURVE_IDENTITY: [f32; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

/// Applies a curve through `points` (outputs at inputs 0, 1/4, 1/2, 3/4, 1), linear between them.
pub fn curve(value: f32, points: &[f32; 5]) -> f32 {
    let x = value.clamp(0.0, 1.0) * 4.0;
    let k = (x.floor() as usize).min(3);
    let t = x - k as f32;
    (points[k] + (points[k + 1] - points[k]) * t).clamp(0.0, 1.0)
}

/// Sample offsets of the blur filter (unit disc; the centre is sampled too). Shared with the
/// GPU (`BLUR_OFFSETS` in `composite.wgsl`).
pub const BLUR_OFFSETS: [[f32; 2]; 12] = [
    [0.2041, 0.0],
    [-0.2607, 0.2388],
    [0.0399, -0.4547],
    [0.3286, 0.4286],
    [-0.6030, -0.1067],
    [0.5712, -0.3634],
    [-0.1911, 0.7107],
    [-0.3644, -0.7016],
    [0.7906, 0.2887],
    [-0.8224, 0.3395],
    [0.3965, -0.8472],
    [0.2930, 0.9341],
];

/// How an effect combines with the mask value below it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskBlend {
    #[default]
    Normal,
    Multiply,
    Add,
    Subtract,
    Max,
    Min,
}

impl MaskBlend {
    pub const ALL: [MaskBlend; 6] = [
        MaskBlend::Normal,
        MaskBlend::Multiply,
        MaskBlend::Add,
        MaskBlend::Subtract,
        MaskBlend::Max,
        MaskBlend::Min,
    ];

    pub fn label(self) -> &'static str {
        match self {
            MaskBlend::Normal => "Normal",
            MaskBlend::Multiply => "Multiply",
            MaskBlend::Add => "Add",
            MaskBlend::Subtract => "Subtract",
            MaskBlend::Max => "Lighten (max)",
            MaskBlend::Min => "Darken (min)",
        }
    }

    /// Combines `below` with `value` applied at `alpha`.
    pub fn apply(self, below: f32, value: f32, alpha: f32) -> f32 {
        let blended = match self {
            MaskBlend::Normal => value,
            MaskBlend::Multiply => below * value,
            MaskBlend::Add => below + value,
            MaskBlend::Subtract => below - value,
            MaskBlend::Max => below.max(value),
            MaskBlend::Min => below.min(value),
        };
        (below + (blended - below) * alpha).clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MaskEffectKind {
    /// Painted strokes; the stroke's Opacity channel value is the painted mask value.
    Paint { strokes: Vec<Stroke> },
    /// A constant value.
    Fill { value: f32 },
    /// A procedural generator.
    Generator { generator: Generator },
    /// Remaps the mask value below: values at or under `low` become 0, at or over `high`
    /// become 1, with `gamma` shaping the midtones.
    Levels { low: f32, high: f32, gamma: f32 },
    /// Remaps the mask value below through a curve (see [`curve`]).
    Curve { points: [f32; 5] },
    /// Softens the mask below over `radius` (a fraction of the texture width), in texture
    /// space. Earlier blurs and warps in the same mask are not repeated for the samples.
    Blur { radius: f32 },
    /// Displaces the mask below by world-space noise: up to `intensity` (a fraction of the
    /// texture width), with features `scale` (a fraction of the model size) apart.
    Warp {
        intensity: f32,
        scale: f32,
        seed: u32,
    },
    /// An anchor point: the painted `channel` of another paint `layer` in the same Texture Set
    /// (colours by luminance; height raised above mid-grey), where that layer has paint. With
    /// `stack`, the stack's finished result in `channel` just above `layer` instead (any layer
    /// composited before the masked one; see [`crate::TextureSet::stack_anchor_valid`]).
    Anchor {
        layer: LayerId,
        channel: cadmium_material::Channel,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        stack: bool,
    },
    /// A picture laid on the model (its brightness, or one of its components).
    Texture {
        texture: SurfaceTexture,
        placement: TexturePlacement,
        /// The grid it is stretched over ([`cadmium_painting::TextureProjection::Warp`]).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        warp: Option<Box<cadmium_painting::WarpGrid>>,
    },
    /// A procedural graph: its mask output, or its first (by its brightness). What it reads as
    /// "below" is the mask's value so far.
    Graph {
        graph: Box<cadmium_graph::GraphUse>,
        placement: TexturePlacement,
    },
}

/// The widest a mask's blur, and the farthest its warp, as a fraction of the texture width.
pub const MAX_MASK_REACH: f32 = 0.05;

impl MaskEffectKind {
    /// Whether every setting is in the range the interface offers (scripts set them freely).
    /// Says which is not.
    pub fn validate(&self) -> Result<(), String> {
        let within = |name: &str, v: f32, lo: f32, hi: f32| {
            if (lo..=hi).contains(&v) {
                Ok(())
            } else {
                Err(format!("{name} {v} is outside [{lo}, {hi}]"))
            }
        };
        match self {
            MaskEffectKind::Paint { .. } | MaskEffectKind::Anchor { .. } => Ok(()),
            MaskEffectKind::Texture {
                texture,
                placement,
                warp,
            } => {
                texture.validate()?;
                crate::check_grid(placement, warp.as_deref())?;
                placement.validate()
            }
            MaskEffectKind::Graph { graph, placement } => {
                crate::check_use(graph, placement)?;
                placement.validate()
            }
            MaskEffectKind::Fill { value } => within("value", *value, 0.0, 1.0),
            MaskEffectKind::Generator { generator } => generator.validate(),
            MaskEffectKind::Levels { low, high, gamma } => {
                within("low", *low, 0.0, 1.0)?;
                within("high", *high, 0.0, 1.0)?;
                within("gamma", *gamma, 0.05, 10.0)
            }
            MaskEffectKind::Curve { points } => points
                .iter()
                .try_for_each(|p| within("curve point", *p, 0.0, 1.0)),
            MaskEffectKind::Blur { radius } => within("radius", *radius, 0.0, MAX_MASK_REACH),
            MaskEffectKind::Warp {
                intensity, scale, ..
            } => {
                within("intensity", *intensity, 0.0, MAX_MASK_REACH)?;
                within("scale", *scale, 0.005, 0.5)
            }
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            MaskEffectKind::Paint { .. } => "Paint",
            MaskEffectKind::Fill { .. } => "Fill",
            MaskEffectKind::Generator { generator } => generator.label(),
            MaskEffectKind::Levels { .. } => "Levels",
            MaskEffectKind::Curve { .. } => "Curve",
            MaskEffectKind::Blur { .. } => "Blur",
            MaskEffectKind::Warp { .. } => "Warp",
            MaskEffectKind::Anchor { .. } => "Anchor",
            MaskEffectKind::Texture { .. } => "Picture",
            MaskEffectKind::Graph { .. } => "Graph",
        }
    }

    /// Filters change the value below instead of contributing their own (no blend mode, no
    /// output to preview on their own).
    pub fn is_filter(&self) -> bool {
        matches!(
            self,
            MaskEffectKind::Levels { .. }
                | MaskEffectKind::Curve { .. }
                | MaskEffectKind::Blur { .. }
                | MaskEffectKind::Warp { .. }
        )
    }

    /// How far (in texels of a `width`-wide texture) the effect reads around a texel.
    pub fn reach(&self, width: u32) -> u32 {
        let w = width as f32;
        match self {
            MaskEffectKind::Blur { radius } => (radius.max(0.0) * w).ceil() as u32 + 1,
            MaskEffectKind::Warp { intensity, .. } => (intensity.max(0.0) * w).ceil() as u32 + 1,
            _ => 0,
        }
    }
}

/// Applies a levels remap.
pub fn levels(value: f32, low: f32, high: f32, gamma: f32) -> f32 {
    let t = ((value - low) / (high - low).max(1e-4)).clamp(0.0, 1.0);
    t.powf(1.0 / gamma.clamp(0.05, 10.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effect_settings_are_checked_against_the_interfaces_ranges() {
        use cadmium_procedural::{Generator, NoiseMask};
        // Every effect and generator as it is made is valid.
        let id = LayerId(1);
        for e in [
            MaskEffect::paint(id),
            MaskEffect::fill(id, 0.5),
            MaskEffect::levels(id),
            MaskEffect::curve(id),
            MaskEffect::blur(id),
            MaskEffect::warp(id),
        ] {
            e.kind
                .validate()
                .unwrap_or_else(|err| panic!("{}: {err}", e.name));
        }
        for g in Generator::defaults() {
            g.validate()
                .unwrap_or_else(|err| panic!("{}: {err}", g.label()));
        }
        // What the interface cannot set is refused, by name.
        for (bad, word) in [
            (MaskEffectKind::Fill { value: 1.5 }, "value"),
            (
                MaskEffectKind::Levels {
                    low: 0.0,
                    high: 1.0,
                    gamma: 0.0,
                },
                "gamma",
            ),
            (MaskEffectKind::Blur { radius: f32::NAN }, "radius"),
            (
                MaskEffectKind::Warp {
                    intensity: 0.01,
                    scale: 40.0,
                    seed: 1,
                },
                "scale",
            ),
            (
                MaskEffectKind::Generator {
                    generator: Generator::Noise(NoiseMask {
                        octaves: 0,
                        ..Default::default()
                    }),
                },
                "octaves",
            ),
            (
                MaskEffectKind::Generator {
                    generator: Generator::Noise(NoiseMask {
                        level: f32::INFINITY,
                        ..Default::default()
                    }),
                },
                "level",
            ),
        ] {
            let e = bad.validate().expect_err(word);
            assert!(e.contains(word), "{e}");
        }
    }

    #[test]
    fn blends() {
        assert_eq!(MaskBlend::Normal.apply(0.2, 0.8, 1.0), 0.8);
        assert!((MaskBlend::Normal.apply(0.2, 0.8, 0.5) - 0.5).abs() < 1e-6);
        assert_eq!(MaskBlend::Subtract.apply(0.5, 0.8, 1.0), 0.0);
        assert!((MaskBlend::Multiply.apply(0.5, 0.5, 1.0) - 0.25).abs() < 1e-6);
        assert_eq!(MaskBlend::Max.apply(0.3, 0.1, 1.0), 0.3);
    }

    #[test]
    fn levels_remap() {
        assert_eq!(levels(0.2, 0.25, 0.75, 1.0), 0.0);
        assert_eq!(levels(0.8, 0.25, 0.75, 1.0), 1.0);
        assert!((levels(0.5, 0.25, 0.75, 1.0) - 0.5).abs() < 1e-6);
    }
}
