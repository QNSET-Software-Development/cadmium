//! The brushes that ship with Cadmium, in groups, and what the brush shelf shows: which brushes
//! match a search, the user's favourites and the brushes used last.

use crate::settings::{BrushPreset, PaintSettings, Settings};
use crate::shelf::{self, Item};
use cadmium_painting::{Alignment, BrushAlpha, BrushParams, BuiltinAlpha as A, Grain, Variation};
use std::sync::OnceLock;

/// The groups of the built-in brushes, in the order they are shown.
pub const GROUPS: [&str; 11] = [
    "Basics",
    "Paint",
    "Dry media",
    "Ink and spray",
    "Dirt",
    "Damage",
    "Cloth",
    "Hardware",
    "Surfaces",
    "Nature",
    "Stamps",
];

/// The group a saved brush is in unless it names another.
pub const MINE: &str = "My brushes";

/// A brush of the shelf: a built-in one or one of the user's, by its place in its list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BrushRef {
    Builtin(usize),
    Mine(usize),
}

impl BrushRef {
    pub fn get(self, mine: &[BrushPreset]) -> Option<&BrushPreset> {
        match self {
            BrushRef::Builtin(k) => builtin_brush_presets().get(k),
            BrushRef::Mine(k) => mine.get(k),
        }
    }

    /// What favourites and recent brushes are kept by: it survives brushes being added.
    pub fn key(self, mine: &[BrushPreset]) -> String {
        let name = self.get(mine).map_or("", |p| p.name.as_str());
        match self {
            BrushRef::Builtin(_) => name.to_owned(),
            BrushRef::Mine(_) => format!("mine/{name}"),
        }
    }
}

/// Every brush there is: the user's, then the built-in ones.
pub fn all(mine: &[BrushPreset]) -> impl Iterator<Item = BrushRef> {
    (0..mine.len())
        .map(BrushRef::Mine)
        .chain((0..builtin_brush_presets().len()).map(BrushRef::Builtin))
}

/// The brush called `name` (any case; the user's first).
pub fn find(name: &str, mine: &[BrushPreset]) -> Option<BrushRef> {
    let called = |name: &str| {
        let name = name.trim().to_lowercase();
        all(mine).find(|b| b.get(mine).is_some_and(|p| p.name.to_lowercase() == name))
    };
    called(name).or_else(|| called(crate::names::current(name)))
}

fn items(mine: &[BrushPreset]) -> Vec<Item<BrushRef>> {
    all(mine)
        .filter_map(|b| {
            let p = b.get(mine)?;
            Some(Item {
                item: b,
                key: b.key(mine),
                group: group_of(p).to_owned(),
                text: p.name.clone(),
            })
        })
        .collect()
}

/// What the shelf can show: all brushes, favourites, those used last, and each group.
pub fn filters(mine: &[BrushPreset]) -> Vec<String> {
    shelf::filters(&items(mine), &GROUPS)
}

fn group_of(p: &BrushPreset) -> &str {
    if p.group.trim().is_empty() {
        MINE
    } else {
        p.group.trim()
    }
}

/// The brushes to show for the shelf's group and a search text, in titled groups.
pub fn shown(settings: &Settings, search: &str) -> Vec<(String, Vec<BrushRef>)> {
    settings
        .brush_shelf
        .shown(&items(&settings.brush_presets), search)
}

impl Settings {
    /// Takes up a brush of the shelf (and its material, when it was saved with one).
    pub fn use_brush(&mut self, brush: BrushRef) {
        let Some(preset) = brush.get(&self.brush_presets).cloned() else {
            return;
        };
        preset.apply(&mut self.paint);
        let key = brush.key(&self.brush_presets);
        self.brush_shelf.used(key);
    }

    pub fn is_favourite(&self, brush: BrushRef) -> bool {
        self.brush_shelf
            .is_favourite(&brush.key(&self.brush_presets))
    }

    pub fn toggle_favourite(&mut self, brush: BrushRef) {
        let key = brush.key(&self.brush_presets);
        self.brush_shelf.toggle_favourite(&key);
    }
}

/// Which brush of the shelf the one in `paint` is, unchanged (symmetry aside, which is not part
/// of a preset); `None` when it is none of them. A built-in one goes before one of the user's
/// that is the same.
pub fn current(paint: &PaintSettings, mine: &[BrushPreset]) -> Option<BrushRef> {
    let same = |p: &BrushPreset| {
        let mut b = p.brush;
        b.symmetry = paint.brush.symmetry;
        b == paint.brush && (p.size - paint.size).abs() < 1e-6
    };
    builtin_brush_presets()
        .iter()
        .position(same)
        .map(BrushRef::Builtin)
        .or_else(|| mine.iter().position(same).map(BrushRef::Mine))
}

/// Brushes that ship with the application.
pub fn builtin_brush_presets() -> &'static [BrushPreset] {
    static PRESETS: OnceLock<Vec<BrushPreset>> = OnceLock::new();
    PRESETS.get_or_init(presets)
}

fn stamp(alpha: A) -> BrushAlpha {
    BrushAlpha::Builtin(alpha)
}

fn also(alphas: &[A]) -> [Option<BrushAlpha>; 3] {
    std::array::from_fn(|k| alphas.get(k).map(|&a| stamp(a)))
}

fn grain(texture: A, scale: f32, depth: f32) -> Grain {
    Grain {
        texture: stamp(texture),
        scale,
        depth,
    }
}

fn presets() -> Vec<BrushPreset> {
    let base = BrushParams::default();
    // Stamps drawn to their own edge, not faded by the round falloff.
    let full = BrushParams {
        hardness: 1.0,
        ..base
    };
    // Drawn along the stroke, lying on the surface.
    let along = BrushParams {
        alignment: Alignment::Path,
        ..full
    };
    // Turned every way, for marks that should not repeat.
    let loose = BrushParams {
        angle_jitter: 1.0,
        ..full
    };
    let light = |lightness: f32| Variation {
        lightness,
        ..Default::default()
    };
    let mut out = Vec::new();
    let mut add = |group: usize, list: Vec<(&str, f32, BrushParams)>| {
        out.extend(list.into_iter().map(|(name, size, brush)| BrushPreset {
            name: name.into(),
            group: GROUPS[group].into(),
            size,
            brush,
            material: None,
        }));
    };

    add(
        0,
        vec![
            (
                "Basic soft",
                0.03,
                BrushParams {
                    hardness: 0.2,
                    ..base
                },
            ),
            (
                "Basic hard",
                0.03,
                BrushParams {
                    hardness: 0.9,
                    ..base
                },
            ),
            (
                "Airbrush",
                0.06,
                BrushParams {
                    hardness: 0.0,
                    flow: 0.08,
                    spacing: 0.05,
                    ..base
                },
            ),
            (
                "Marker",
                0.02,
                BrushParams {
                    hardness: 0.95,
                    opacity: 0.75,
                    spacing: 0.05,
                    ..base
                },
            ),
            (
                "Tapered",
                0.02,
                BrushParams {
                    hardness: 0.85,
                    spacing: 0.05,
                    size_fade_in: 5.0,
                    size_fade_out: 5.0,
                    ..base
                },
            ),
            (
                "Fine liner",
                0.004,
                BrushParams {
                    hardness: 0.85,
                    spacing: 0.08,
                    size_fade_in: 6.0,
                    size_fade_out: 8.0,
                    ..base
                },
            ),
            (
                "Soft wash",
                0.08,
                BrushParams {
                    hardness: 0.0,
                    flow: 0.25,
                    opacity: 0.4,
                    spacing: 0.06,
                    ..base
                },
            ),
            (
                "Square",
                0.03,
                BrushParams {
                    alpha: stamp(A::Square),
                    hardness: 1.0,
                    spacing: 0.15,
                    ..base
                },
            ),
            (
                "Square along the stroke",
                0.03,
                BrushParams {
                    alpha: stamp(A::Square),
                    spacing: 0.04,
                    ..along
                },
            ),
        ],
    );

    add(
        1,
        vec![
            (
                "Bristle brush",
                0.03,
                BrushParams {
                    alpha: stamp(A::Bristles),
                    spacing: 0.02,
                    flow: 0.5,
                    size_fade_in: 1.0,
                    opacity_fade_out: 5.0,
                    ..along
                },
            ),
            (
                "Flat brush",
                0.035,
                BrushParams {
                    alpha: stamp(A::FlatBristles),
                    spacing: 0.025,
                    flow: 0.7,
                    opacity_fade_out: 4.0,
                    ..along
                },
            ),
            (
                "Dry brush",
                0.04,
                BrushParams {
                    alpha: stamp(A::DryBrush),
                    spacing: 0.35,
                    flow: 0.8,
                    grain: grain(A::Canvas, 2.0, 0.6),
                    opacity_fade_out: 6.0,
                    ..along
                },
            ),
            (
                "Fan brush",
                0.04,
                BrushParams {
                    alpha: stamp(A::Fan),
                    spacing: 0.03,
                    flow: 0.45,
                    opacity_fade_out: 5.0,
                    ..along
                },
            ),
            (
                "Oil brush",
                0.035,
                BrushParams {
                    alpha: stamp(A::Bristles),
                    more_alphas: also(&[A::FlatBristles]),
                    spacing: 0.05,
                    flow: 0.7,
                    variation: Variation {
                        lightness: 0.16,
                        saturation: 0.15,
                        ..light(0.0)
                    },
                    opacity_fade_out: 4.0,
                    ..along
                },
            ),
            (
                "Watercolor",
                0.06,
                BrushParams {
                    alpha: stamp(A::Cloud),
                    angle_jitter: 1.0,
                    size_jitter: 0.4,
                    scatter: 0.25,
                    spacing: 0.22,
                    flow: 0.35,
                    opacity: 0.55,
                    grain: grain(A::Paper, 2.5, 0.45),
                    variation: light(0.08),
                    ..full
                },
            ),
            (
                "Gouache",
                0.04,
                BrushParams {
                    alpha: stamp(A::DryBrush),
                    more_alphas: also(&[A::Square]),
                    spacing: 0.12,
                    flow: 0.9,
                    grain: grain(A::Paper, 3.0, 0.25),
                    variation: light(0.06),
                    ..along
                },
            ),
            (
                "Sponge",
                0.06,
                BrushParams {
                    alpha: stamp(A::Sponge),
                    spacing: 0.45,
                    size_jitter: 0.25,
                    flow: 0.85,
                    ..loose
                },
            ),
            (
                "Paint roller",
                0.07,
                BrushParams {
                    alpha: stamp(A::Roller),
                    spacing: 0.22,
                    flow: 0.8,
                    ..along
                },
            ),
            (
                "Palette knife",
                0.04,
                BrushParams {
                    alpha: stamp(A::Bar),
                    angle_deg: 90.0,
                    spacing: 0.04,
                    grain: grain(A::Stone, 3.0, 0.4),
                    variation: light(0.12),
                    ..along
                },
            ),
        ],
    );

    add(
        2,
        vec![
            (
                "Pencil",
                0.006,
                BrushParams {
                    hardness: 0.7,
                    flow: 0.7,
                    spacing: 0.08,
                    grain: grain(A::Paper, 10.0, 0.75),
                    ..base
                },
            ),
            (
                "Graphite side",
                0.03,
                BrushParams {
                    hardness: 0.3,
                    flow: 0.35,
                    opacity: 0.8,
                    aspect: 0.5,
                    spacing: 0.06,
                    grain: grain(A::Paper, 2.5, 0.95),
                    ..base
                },
            ),
            (
                "Chalk",
                0.03,
                BrushParams {
                    alpha: stamp(A::Chalk),
                    hardness: 0.9,
                    spacing: 0.1,
                    follow_path: true,
                    flow: 0.8,
                    ..base
                },
            ),
            (
                "Charcoal",
                0.03,
                BrushParams {
                    alpha: stamp(A::Charcoal),
                    spacing: 0.14,
                    flow: 0.55,
                    grain: grain(A::Paper, 3.0, 0.8),
                    ..loose
                },
            ),
            (
                "Crayon",
                0.02,
                BrushParams {
                    hardness: 0.85,
                    spacing: 0.06,
                    flow: 0.9,
                    grain: grain(A::Paper, 4.0, 1.0),
                    variation: light(0.08),
                    ..base
                },
            ),
            (
                "Pastel",
                0.035,
                BrushParams {
                    alpha: stamp(A::Charcoal),
                    more_alphas: also(&[A::Cloud]),
                    spacing: 0.1,
                    flow: 0.7,
                    grain: grain(A::Canvas, 3.0, 0.7),
                    variation: light(0.12),
                    ..loose
                },
            ),
            (
                "Hatching",
                0.04,
                BrushParams {
                    alpha: stamp(A::Hatch),
                    hardness: 0.9,
                    spacing: 0.5,
                    ..base
                },
            ),
        ],
    );

    add(
        3,
        vec![
            (
                "Ink pen",
                0.008,
                BrushParams {
                    hardness: 0.95,
                    spacing: 0.04,
                    size_fade_in: 3.0,
                    size_fade_out: 6.0,
                    size_jitter: 0.08,
                    ..base
                },
            ),
            (
                "Ink blots",
                0.03,
                BrushParams {
                    alpha: stamp(A::Ink),
                    spacing: 1.3,
                    size_jitter: 0.7,
                    scatter: 0.4,
                    ..loose
                },
            ),
            (
                "Splatter",
                0.05,
                BrushParams {
                    alpha: stamp(A::Splatter),
                    hardness: 1.0,
                    spacing: 0.6,
                    angle_jitter: 1.0,
                    size_jitter: 0.4,
                    scatter: 0.5,
                    ..base
                },
            ),
            (
                "Splashes",
                0.05,
                BrushParams {
                    alpha: stamp(A::Splash),
                    more_alphas: also(&[A::Droplets]),
                    spacing: 0.9,
                    size_jitter: 0.6,
                    scatter: 0.5,
                    ..loose
                },
            ),
            (
                "Droplets",
                0.05,
                BrushParams {
                    alpha: stamp(A::Droplets),
                    spacing: 0.8,
                    size_jitter: 0.4,
                    scatter: 0.4,
                    ..loose
                },
            ),
            (
                "Spray",
                0.05,
                BrushParams {
                    alpha: stamp(A::Spray),
                    hardness: 1.0,
                    spacing: 0.3,
                    angle_jitter: 1.0,
                    flow: 0.6,
                    ..base
                },
            ),
            (
                "Fine spray",
                0.05,
                BrushParams {
                    alpha: stamp(A::FineSpray),
                    spacing: 0.2,
                    flow: 0.7,
                    ..loose
                },
            ),
            (
                "Spray can",
                0.05,
                BrushParams {
                    alpha: stamp(A::FineSpray),
                    more_alphas: also(&[A::Cloud, A::FineSpray]),
                    spacing: 0.08,
                    flow: 0.3,
                    size_jitter: 0.2,
                    ..loose
                },
            ),
            (
                "Overspray",
                0.04,
                BrushParams {
                    alpha: stamp(A::FineSpray),
                    more_alphas: also(&[A::Speckle]),
                    spacing: 0.3,
                    scatter: 1.6,
                    flow: 0.5,
                    ..loose
                },
            ),
            (
                "Speckles",
                0.05,
                BrushParams {
                    alpha: stamp(A::Speckle),
                    spacing: 0.4,
                    scatter: 0.6,
                    size_jitter: 0.4,
                    ..loose
                },
            ),
        ],
    );

    add(
        4,
        vec![
            (
                "Grunge",
                0.06,
                BrushParams {
                    alpha: stamp(A::Grunge),
                    hardness: 0.8,
                    spacing: 0.4,
                    angle_jitter: 1.0,
                    flow: 0.7,
                    ..base
                },
            ),
            (
                "Dust",
                0.07,
                BrushParams {
                    alpha: stamp(A::Dust),
                    more_alphas: also(&[A::Cloud]),
                    spacing: 0.3,
                    flow: 0.35,
                    opacity: 0.8,
                    size_jitter: 0.3,
                    scatter: 0.3,
                    ..loose
                },
            ),
            (
                "Soot",
                0.07,
                BrushParams {
                    alpha: stamp(A::Cloud),
                    spacing: 0.18,
                    flow: 0.22,
                    size_jitter: 0.5,
                    scatter: 0.4,
                    ..loose
                },
            ),
            (
                "Smears",
                0.05,
                BrushParams {
                    alpha: stamp(A::Smear),
                    spacing: 1.0,
                    flow: 0.8,
                    size_jitter: 0.3,
                    angle_jitter: 0.06,
                    scatter: 0.3,
                    ..along
                },
            ),
            (
                "Water stains",
                0.05,
                BrushParams {
                    alpha: stamp(A::Stain),
                    spacing: 0.9,
                    size_jitter: 0.7,
                    scatter: 0.6,
                    flow: 0.8,
                    ..loose
                },
            ),
            (
                "Drips",
                0.05,
                BrushParams {
                    alpha: stamp(A::Drip),
                    spacing: 0.55,
                    size_jitter: 0.4,
                    ..full
                },
            ),
            (
                "Fingerprints",
                0.02,
                BrushParams {
                    alpha: stamp(A::Fingerprint),
                    spacing: 1.4,
                    angle_jitter: 0.25,
                    scatter: 0.8,
                    flow: 0.8,
                    opacity: 0.8,
                    ..full
                },
            ),
            (
                "Rust patches",
                0.05,
                BrushParams {
                    alpha: stamp(A::Grunge),
                    more_alphas: also(&[A::Flakes, A::Cloud]),
                    spacing: 0.28,
                    size_jitter: 0.5,
                    scatter: 0.4,
                    flow: 0.8,
                    variation: Variation {
                        hue: 0.05,
                        lightness: 0.3,
                        saturation: 0.2,
                        roughness: 0.15,
                        height: 0.1,
                    },
                    ..loose
                },
            ),
            (
                "Mud",
                0.06,
                BrushParams {
                    alpha: stamp(A::Splash),
                    more_alphas: also(&[A::Splatter, A::Droplets, A::Ink]),
                    spacing: 0.55,
                    size_jitter: 0.6,
                    scatter: 0.6,
                    variation: Variation {
                        lightness: 0.12,
                        height: 0.2,
                        ..Default::default()
                    },
                    ..loose
                },
            ),
            (
                "Peeling flakes",
                0.06,
                BrushParams {
                    alpha: stamp(A::Flakes),
                    spacing: 0.7,
                    size_jitter: 0.4,
                    scatter: 0.3,
                    ..loose
                },
            ),
        ],
    );

    add(
        5,
        vec![
            (
                "Scratch",
                0.05,
                BrushParams {
                    alpha: stamp(A::Scratch),
                    spacing: 1.1,
                    size_jitter: 0.4,
                    angle_jitter: 0.04,
                    scatter: 0.25,
                    ..along
                },
            ),
            (
                "Fine scratches",
                0.05,
                BrushParams {
                    alpha: stamp(A::Scratches),
                    spacing: 0.6,
                    size_jitter: 0.4,
                    scatter: 0.4,
                    angle_jitter: 0.12,
                    ..along
                },
            ),
            (
                "Scratches every way",
                0.05,
                BrushParams {
                    alpha: stamp(A::Scratches),
                    more_alphas: also(&[A::Scratch]),
                    spacing: 0.6,
                    size_jitter: 0.5,
                    scatter: 0.6,
                    ..loose
                },
            ),
            (
                "Cracks",
                0.06,
                BrushParams {
                    alpha: stamp(A::Crack),
                    spacing: 0.88,
                    angle_jitter: 0.03,
                    ..along
                },
            ),
            (
                "Chipped paint",
                0.04,
                BrushParams {
                    alpha: stamp(A::Chips),
                    spacing: 0.7,
                    size_jitter: 0.6,
                    scatter: 0.5,
                    ..loose
                },
            ),
            (
                "Scuffs",
                0.06,
                BrushParams {
                    alpha: stamp(A::Scuff),
                    spacing: 0.8,
                    size_jitter: 0.4,
                    scatter: 0.4,
                    flow: 0.8,
                    angle_jitter: 0.08,
                    ..along
                },
            ),
            (
                "Impacts",
                0.04,
                BrushParams {
                    alpha: stamp(A::Impact),
                    spacing: 1.8,
                    size_jitter: 0.6,
                    scatter: 0.8,
                    ..loose
                },
            ),
        ],
    );

    add(
        6,
        vec![
            (
                "Stitches",
                0.012,
                BrushParams {
                    alpha: stamp(A::Stitch),
                    spacing: 0.8,
                    ..along
                },
            ),
            (
                "Cross stitches",
                0.015,
                BrushParams {
                    alpha: stamp(A::CrossStitch),
                    spacing: 0.62,
                    ..along
                },
            ),
            (
                "Zigzag stitches",
                0.015,
                BrushParams {
                    alpha: stamp(A::ZigzagStitch),
                    spacing: 0.8,
                    ..along
                },
            ),
            (
                "Zip",
                0.02,
                BrushParams {
                    alpha: stamp(A::Zipper),
                    spacing: 0.6,
                    ..along
                },
            ),
            (
                "Buttons",
                0.02,
                BrushParams {
                    alpha: stamp(A::Button),
                    spacing: 2.2,
                    ..along
                },
            ),
            (
                "Canvas",
                0.06,
                BrushParams {
                    hardness: 0.6,
                    grain: grain(A::Canvas, 2.0, 1.0),
                    ..base
                },
            ),
            (
                "Denim",
                0.06,
                BrushParams {
                    hardness: 0.6,
                    grain: grain(A::Denim, 2.0, 1.0),
                    ..base
                },
            ),
            (
                "Knit",
                0.06,
                BrushParams {
                    hardness: 0.6,
                    grain: grain(A::Knit, 2.0, 1.0),
                    ..base
                },
            ),
        ],
    );

    let bolt = |alpha, spacing| BrushParams {
        alpha: stamp(alpha),
        spacing,
        ..along
    };
    add(
        7,
        vec![
            ("Rivets", 0.012, bolt(A::Rivet, 2.0)),
            ("Hex bolts", 0.018, bolt(A::HexBolt, 2.4)),
            (
                "Cross screws",
                0.015,
                BrushParams {
                    angle_jitter: 1.0,
                    ..bolt(A::CrossScrew, 2.4)
                },
            ),
            (
                "Slot screws",
                0.015,
                BrushParams {
                    angle_jitter: 1.0,
                    ..bolt(A::SlotScrew, 2.4)
                },
            ),
            ("Vents", 0.03, bolt(A::Vent, 1.4)),
        ],
    );

    let surface = |texture, scale| BrushParams {
        hardness: 0.6,
        grain: grain(texture, scale, 1.0),
        ..base
    };
    add(
        8,
        vec![
            ("Leather", 0.06, surface(A::Leather, 3.0)),
            ("Concrete", 0.06, surface(A::Concrete, 4.0)),
            ("Wood grain", 0.06, surface(A::WoodGrain, 4.0)),
            ("Brushed metal", 0.06, surface(A::BrushedMetal, 4.0)),
            ("Stone", 0.06, surface(A::Stone, 4.0)),
            ("Carbon fiber", 0.06, surface(A::CarbonFibre, 2.5)),
            ("Tread plate", 0.06, surface(A::TreadPlate, 3.0)),
            ("Halftone", 0.06, surface(A::Halftone, 3.0)),
            ("Noise", 0.06, surface(A::Noise, 3.0)),
        ],
    );

    add(
        9,
        vec![
            (
                "Leaves",
                0.025,
                BrushParams {
                    alpha: stamp(A::Leaf),
                    spacing: 0.9,
                    size_jitter: 0.5,
                    scatter: 1.0,
                    variation: Variation {
                        hue: 0.08,
                        lightness: 0.3,
                        saturation: 0.2,
                        ..light(0.0)
                    },
                    ..loose
                },
            ),
            (
                "Grass",
                0.04,
                BrushParams {
                    alpha: stamp(A::Grass),
                    spacing: 0.3,
                    size_jitter: 0.5,
                    angle_jitter: 0.04,
                    scatter: 0.2,
                    variation: Variation {
                        hue: 0.04,
                        ..light(0.25)
                    },
                    ..full
                },
            ),
            (
                "Fur",
                0.03,
                BrushParams {
                    alpha: stamp(A::Fur),
                    spacing: 0.25,
                    size_jitter: 0.4,
                    angle_jitter: 0.06,
                    scatter: 0.3,
                    variation: light(0.25),
                    ..along
                },
            ),
            (
                "Feathers",
                0.03,
                BrushParams {
                    alpha: stamp(A::Feather),
                    spacing: 0.75,
                    size_jitter: 0.3,
                    angle_jitter: 0.1,
                    scatter: 0.3,
                    variation: light(0.15),
                    ..along
                },
            ),
            (
                "Pebbles",
                0.05,
                BrushParams {
                    alpha: stamp(A::Pebbles),
                    spacing: 0.75,
                    size_jitter: 0.3,
                    scatter: 0.2,
                    variation: Variation {
                        height: 0.1,
                        ..light(0.2)
                    },
                    ..loose
                },
            ),
        ],
    );

    let shape = |alpha| BrushParams {
        alpha: stamp(alpha),
        spacing: 1.2,
        ..along
    };
    add(
        10,
        vec![
            (
                "Star stamp",
                0.04,
                BrushParams {
                    alpha: stamp(A::Star),
                    hardness: 1.0,
                    spacing: 1.2,
                    size_jitter: 0.3,
                    angle_jitter: 0.3,
                    ..base
                },
            ),
            ("Rings", 0.03, shape(A::Ring)),
            ("Triangles", 0.03, shape(A::Triangle)),
            ("Hexagons", 0.03, shape(A::Hexagon)),
            ("Rounded squares", 0.03, shape(A::RoundedSquare)),
            ("Crosses", 0.03, shape(A::Cross)),
            ("Arrows", 0.03, shape(A::Chevron)),
            ("Dashes", 0.015, shape(A::Bar)),
        ],
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_brushes_are_valid_named_once_and_grouped() {
        let presets = builtin_brush_presets();
        assert!(presets.len() > 80, "{}", presets.len());
        for (k, p) in presets.iter().enumerate() {
            assert_eq!(
                p.brush.sanitized(),
                p.brush,
                "{} is within its ranges",
                p.name
            );
            assert!((0.001..=0.5).contains(&p.size), "{}", p.name);
            assert!(GROUPS.contains(&p.group.as_str()), "{}", p.name);
            assert!(!p.brush.symmetry.is_active() && p.material.is_none());
            assert!(
                presets[..k]
                    .iter()
                    .all(|q| q.name.to_lowercase() != p.name.to_lowercase()),
                "two brushes called {}",
                p.name
            );
            // Picking a brush up and asking which it is gives that brush: no two are the same.
            let mut paint = PaintSettings::default();
            p.apply(&mut paint);
            assert_eq!(
                current(&paint, &[]),
                Some(BrushRef::Builtin(k)),
                "{}",
                p.name
            );
        }
        for g in GROUPS {
            assert!(presets.iter().filter(|p| p.group == g).count() >= 5, "{g}");
        }
        // The nine there were keep their names (saved keys and scripts use them).
        for name in [
            "Basic soft",
            "Basic hard",
            "Square",
            "Splatter",
            "Spray",
            "Grunge",
            "Chalk",
            "Hatching",
            "Star stamp",
        ] {
            assert!(find(name, &[]).is_some(), "{name}");
        }
    }

    #[test]
    fn every_built_in_brush_paints_something() {
        // (Thin marks, a scratch's say, are few pixels at this size.)
        let empty: Vec<(&str, usize)> = builtin_brush_presets()
            .iter()
            .map(|p| {
                let px = cadmium_painting::stroke_preview(
                    &p.brush,
                    cadmium_painting::AlphaLibrary::builtins(),
                    [0.7; 3],
                    96,
                    32,
                );
                let painted = px.chunks(4).filter(|c| c[3] > 40).count();
                (p.name.as_str(), painted)
            })
            .filter(|(_, painted)| *painted < 20)
            .collect();
        assert!(empty.is_empty(), "these paint next to nothing: {empty:?}");
    }

    #[test]
    #[ignore = "writes a picture of every built-in brush's stroke, to look at"]
    fn picture_of_all_brushes() {
        let Ok(path) = std::env::var("CADMIUM_BRUSH_SHEET") else {
            return;
        };
        let (tw, th, across) = (240usize, 86usize, 6);
        let all = builtin_brush_presets();
        let (w, h) = (tw * across, th * all.len().div_ceil(across));
        let mut out = vec![0x16u8; w * h * 3];
        for (k, p) in all.iter().enumerate() {
            let color = if p.brush.variation.hue > 0.0 || p.brush.variation.saturation > 0.0 {
                [0.42, 0.24, 0.06]
            } else {
                [0.66; 3]
            };
            let builtins = cadmium_painting::AlphaLibrary::builtins();
            let px =
                cadmium_painting::stroke_preview(&p.brush, builtins, color, tw as u32, th as u32);
            let (cx, cy) = (k % across * tw, k / across * th);
            for (i, c) in px.chunks(4).enumerate() {
                let at = ((cy + i / tw) * w + cx + i % tw) * 3;
                let a = f32::from(c[3]) / 255.0;
                for j in 0..3 {
                    let under = f32::from(out[at + j]);
                    out[at + j] = (f32::from(c[j]) * a + under * (1.0 - a)) as u8;
                }
            }
        }
        let mut file = format!("P6\n{w} {h}\n255\n").into_bytes();
        file.extend(out);
        std::fs::write(path, file).expect("write");
    }

    #[test]
    fn the_shelf_filters_searches_and_remembers() {
        let mut s = Settings::default();
        let count = |s: &Settings, search: &str| -> usize {
            shown(s, search).iter().map(|(_, l)| l.len()).sum()
        };
        assert_eq!(count(&s, ""), builtin_brush_presets().len());
        assert_eq!(shown(&s, "")[0].0, "Basics");
        // By name, by group, by several words in any order; nothing found is nothing shown.
        assert!(count(&s, "scratch") >= 3);
        assert_eq!(count(&s, "hardware"), 5);
        assert_eq!(count(&s, "BOLTS hex"), 1);
        assert!(shown(&s, "no such brush").is_empty());
        // One group.
        s.brush_shelf.group = "Cloth".into();
        assert_eq!(shown(&s, "").len(), 1);
        assert_eq!(count(&s, ""), 8);
        // The user's own brushes: in their group, first, found by their key after another is
        // added before them.
        let mut paint = PaintSettings::default();
        paint.brush.hardness = 0.11;
        s.brush_presets
            .push(BrushPreset::capture("My soft one", &paint));
        s.brush_shelf.group.clear();
        assert_eq!(shown(&s, "")[0].0, MINE);
        s.toggle_favourite(BrushRef::Mine(0));
        s.toggle_favourite(BrushRef::Builtin(3));
        s.use_brush(BrushRef::Mine(0));
        s.use_brush(BrushRef::Builtin(3));
        s.use_brush(BrushRef::Mine(0));
        assert_eq!(s.paint.brush.hardness, 0.11);
        s.brush_presets
            .insert(0, BrushPreset::capture("Another", &paint));
        s.brush_shelf.group = "Favorites".into();
        assert_eq!(
            shown(&s, "")[0].1,
            [BrushRef::Mine(1), BrushRef::Builtin(3)]
        );
        s.brush_shelf.group = "Used last".into();
        assert_eq!(
            shown(&s, "")[0].1,
            [BrushRef::Mine(1), BrushRef::Builtin(3)]
        );
        s.toggle_favourite(BrushRef::Mine(1));
        assert!(!s.is_favourite(BrushRef::Mine(1)) && s.is_favourite(BrushRef::Builtin(3)));
        // A deleted brush is no longer shown.
        s.brush_presets.clear();
        assert_eq!(shown(&s, "")[0].1, [BrushRef::Builtin(3)]);
        assert!(filters(&[]).contains(&"Damage".to_owned()));
    }
}
