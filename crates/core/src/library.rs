//! Built-in Smart Materials and Smart Masks.
//!
//! These are ordinary document data: groups of fill layers whose masks use generators. Nothing
//! is baked into them, so they adapt to any mesh through its baked mesh maps and stay fully
//! editable after insertion. All values are original, physically plausible
//! numbers; no third-party presets are used.

use crate::channels::ChannelNames;
use cadmium_document::{
    Layer, LayerContent, LayerId, Mask, MaskBase, MaskBlend, MaskEffect, MaskEffectKind, Project,
};
use cadmium_material::{Channel, LinearRgb};
use cadmium_painting::ChannelValues;
use cadmium_procedural::{
    Breakup, CellMode, Cellular, Directional, Dirt, EdgeWear, Generator, Gradient, MeshMapInput,
    MeshMapMask, NoiseMask, NoiseStyle, Scratches,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct SmartMaterial {
    pub name: &'static str,
    /// The group it is shown in (one of [`crate::materials::GROUPS`]).
    pub group: &'static str,
    /// Words it is found by besides its name and group.
    pub tags: &'static str,
    pub description: &'static str,
    pub make: Make,
}

/// How a material's layers are made.
#[derive(Debug, Clone)]
pub enum Make {
    By(fn(&mut Project) -> Layer),
    Surface(crate::materials::Surface),
}

impl SmartMaterial {
    /// Its layers, with ids from `project`.
    pub fn build(&self, project: &mut Project) -> Layer {
        match &self.make {
            Make::By(build) => build(project),
            Make::Surface(s) => s.build(project, self.name),
        }
    }
}

#[derive(Debug)]
pub struct SmartMask {
    pub name: &'static str,
    pub description: &'static str,
    pub build: fn(&mut Project) -> Mask,
}

pub(crate) fn id(p: &mut Project) -> LayerId {
    LayerId(p.allocate_id())
}

/// A fill layer setting base colour (sRGB), roughness and metallic.
pub(crate) fn material(
    p: &mut Project,
    name: &str,
    srgb: [u8; 3],
    roughness: f32,
    metallic: f32,
) -> Layer {
    let c = LinearRgb::from_srgb8(srgb).0;
    let mut v = ChannelValues::new();
    v.insert(Channel::BaseColor, [c[0], c[1], c[2], 1.0]);
    v.insert(Channel::Roughness, [roughness; 4]);
    v.insert(Channel::Metallic, [metallic; 4]);
    Layer::fill(id(p), name, v)
}

/// A fill layer setting only roughness (e.g. polished edges).
fn roughness_only(p: &mut Project, name: &str, roughness: f32) -> Layer {
    let mut v = ChannelValues::new();
    v.insert(Channel::Roughness, [roughness; 4]);
    Layer::fill(id(p), name, v)
}

pub(crate) fn generator_mask(
    p: &mut Project,
    base: MaskBase,
    effects: &[(Generator, MaskBlend, f32)],
) -> Mask {
    let effects = effects
        .iter()
        .map(|&(g, blend, opacity)| {
            let mut e = MaskEffect::generator(id(p), g);
            e.blend = blend;
            e.opacity = opacity;
            e
        })
        .collect();
    Mask {
        effects,
        ..Mask::new(base)
    }
}

pub(crate) fn with_mask(mut layer: Layer, mask: Mask) -> Layer {
    layer.mask = Some(mask);
    layer
}

pub(crate) fn edge_wear(level: f32, amount: f32, seed: u32) -> Generator {
    Generator::EdgeWear(EdgeWear {
        level,
        contrast: 0.65,
        breakup: Breakup {
            amount,
            scale: 0.06,
            seed,
        },
    })
}

pub(crate) fn dirt(level: f32, seed: u32) -> Generator {
    Generator::Dirt(Dirt {
        level,
        contrast: 0.45,
        cavity_weight: 0.45,
        breakup: Breakup {
            amount: 0.6,
            scale: 0.05,
            seed,
        },
    })
}

fn noise(scale: f32, level: f32, seed: u32) -> Generator {
    Generator::Noise(NoiseMask {
        scale,
        octaves: 5,
        level,
        contrast: 0.45,
        seed,
        ..Default::default()
    })
}

/// Every built-in material: the hand-built ones, then those of [`crate::materials`].
pub fn smart_materials() -> Vec<SmartMaterial> {
    let mut all = vec![
        SmartMaterial {
            name: "Painted Steel",
            group: "Paint and plastic",
            tags: "steel red worn chipped machine",
            description: "Red paint over steel, chipped on edges, grime in cavities.",
            make: Make::By(|p| {
                let steel = material(p, "Bare steel", [196, 199, 199], 0.35, 1.0);
                let paint_mask = generator_mask(
                    p,
                    MaskBase::White,
                    &[(edge_wear(0.4, 0.6, 11), MaskBlend::Subtract, 1.0)],
                );
                let paint = with_mask(material(p, "Paint", [150, 28, 22], 0.42, 0.0), paint_mask);
                let grime_mask = generator_mask(
                    p,
                    MaskBase::Black,
                    &[(dirt(0.45, 12), MaskBlend::Normal, 0.85)],
                );
                let grime = with_mask(material(p, "Grime", [60, 48, 38], 0.92, 0.0), grime_mask);
                Layer::group(id(p), "Painted Steel", vec![steel, paint, grime])
            }),
        },
        SmartMaterial {
            name: "Rusty Iron",
            group: "Metal",
            tags: "iron rust old",
            description: "Dark iron with patchy rust collecting in cavities and broken up by noise.",
            make: Make::By(|p| {
                let iron = material(p, "Iron", [82, 80, 78], 0.55, 1.0);
                let rust_mask = generator_mask(
                    p,
                    MaskBase::Black,
                    &[
                        (noise(0.12, 0.35, 21), MaskBlend::Normal, 1.0),
                        (dirt(0.55, 22), MaskBlend::Max, 1.0),
                    ],
                );
                let rust = with_mask(material(p, "Rust", [128, 62, 30], 0.9, 0.0), rust_mask);
                let shine_mask = generator_mask(
                    p,
                    MaskBase::Black,
                    &[(edge_wear(0.3, 0.4, 23), MaskBlend::Normal, 1.0)],
                );
                let shine = with_mask(
                    material(p, "Worn edges", [200, 202, 204], 0.25, 1.0),
                    shine_mask,
                );
                Layer::group(id(p), "Rusty Iron", vec![iron, rust, shine])
            }),
        },
        SmartMaterial {
            name: "Worn Gold",
            group: "Metal",
            tags: "yellow old dirty",
            description: "Gold with polished edges and dark tarnish in cavities.",
            make: Make::By(|p| {
                let gold = material(p, "Gold", [255, 195, 86], 0.3, 1.0);
                let tarnish_mask = generator_mask(
                    p,
                    MaskBase::Black,
                    &[(dirt(0.5, 31), MaskBlend::Normal, 0.9)],
                );
                let tarnish = with_mask(
                    material(p, "Tarnish", [120, 90, 40], 0.65, 1.0),
                    tarnish_mask,
                );
                let polish_mask = generator_mask(
                    p,
                    MaskBase::Black,
                    &[(edge_wear(0.45, 0.3, 32), MaskBlend::Normal, 1.0)],
                );
                let polish = with_mask(roughness_only(p, "Polished edges", 0.12), polish_mask);
                Layer::group(id(p), "Worn Gold", vec![gold, tarnish, polish])
            }),
        },
        SmartMaterial {
            name: "Aged Copper",
            group: "Metal",
            tags: "copper patina green old",
            description: "Copper with green patina settling in cavities and on upward faces.",
            make: Make::By(|p| {
                let copper = material(p, "Copper", [242, 163, 135], 0.35, 1.0);
                let up = Generator::Directional(Directional {
                    level: 0.35,
                    ..Default::default()
                });
                let patina_mask = generator_mask(
                    p,
                    MaskBase::Black,
                    &[
                        (dirt(0.55, 41), MaskBlend::Normal, 1.0),
                        (up, MaskBlend::Max, 0.7),
                        (noise(0.08, 0.6, 42), MaskBlend::Multiply, 1.0),
                    ],
                );
                let patina = with_mask(
                    material(p, "Patina", [70, 150, 120], 0.85, 0.0),
                    patina_mask,
                );
                Layer::group(id(p), "Aged Copper", vec![copper, patina])
            }),
        },
        SmartMaterial {
            name: "Dusty Plastic",
            group: "Paint and plastic",
            tags: "dust old device",
            description: "Blue plastic with dust settling on top and a little grime underneath.",
            make: Make::By(|p| {
                let plastic = material(p, "Plastic", [40, 90, 170], 0.45, 0.0);
                let top = Generator::Directional(Directional::default());
                let dust_mask = generator_mask(
                    p,
                    MaskBase::Black,
                    &[
                        (top, MaskBlend::Normal, 0.85),
                        (noise(0.05, 0.65, 51), MaskBlend::Multiply, 1.0),
                    ],
                );
                let dust = with_mask(material(p, "Dust", [200, 192, 175], 0.95, 0.0), dust_mask);
                let bottom = Generator::Gradient(Gradient::default());
                let grime_mask = generator_mask(
                    p,
                    MaskBase::Black,
                    &[
                        (bottom, MaskBlend::Normal, 0.5),
                        (dirt(0.4, 52), MaskBlend::Max, 0.6),
                    ],
                );
                let grime = with_mask(material(p, "Grime", [70, 66, 60], 0.9, 0.0), grime_mask);
                Layer::group(id(p), "Dusty Plastic", vec![plastic, dust, grime])
            }),
        },
    ];
    all.extend(crate::materials::surfaces());
    all
}

pub fn smart_masks() -> Vec<SmartMask> {
    vec![
        SmartMask {
            name: "Edge wear",
            description: "Worn convex edges.",
            build: |p| {
                generator_mask(
                    p,
                    MaskBase::Black,
                    &[(edge_wear(0.45, 0.5, 61), MaskBlend::Normal, 1.0)],
                )
            },
        },
        SmartMask {
            name: "Cavity dirt",
            description: "Dirt in cavities and occluded areas.",
            build: |p| {
                generator_mask(
                    p,
                    MaskBase::Black,
                    &[(dirt(0.5, 62), MaskBlend::Normal, 1.0)],
                )
            },
        },
        SmartMask {
            name: "Top dust",
            description: "Upward-facing surfaces.",
            build: |p| {
                generator_mask(
                    p,
                    MaskBase::Black,
                    &[(
                        Generator::Directional(Directional::default()),
                        MaskBlend::Normal,
                        1.0,
                    )],
                )
            },
        },
        SmartMask {
            name: "Bottom grime",
            description: "Fades in toward the bottom of the model.",
            build: |p| {
                generator_mask(
                    p,
                    MaskBase::Black,
                    &[(
                        Generator::Gradient(Gradient::default()),
                        MaskBlend::Normal,
                        1.0,
                    )],
                )
            },
        },
        SmartMask {
            name: "Grunge patches",
            description: "Large noisy patches.",
            build: |p| {
                generator_mask(
                    p,
                    MaskBase::Black,
                    &[(noise(0.15, 0.4, 63), MaskBlend::Normal, 1.0)],
                )
            },
        },
        SmartMask {
            name: "Turbulent grunge",
            description: "Billowy, uneven grime.",
            build: |p| {
                generator_mask(
                    p,
                    MaskBase::Black,
                    &[(
                        Generator::Noise(NoiseMask {
                            scale: 0.12,
                            level: 0.45,
                            contrast: 0.5,
                            style: NoiseStyle::Turbulent,
                            seed: 64,
                            ..Default::default()
                        }),
                        MaskBlend::Normal,
                        1.0,
                    )],
                )
            },
        },
        SmartMask {
            name: "Scratches",
            description: "Fine scratches in patches, running sideways.",
            build: |p| {
                generator_mask(
                    p,
                    MaskBase::Black,
                    &[(
                        Generator::Scratches(Scratches {
                            density: 0.55,
                            seed: 65,
                            ..Default::default()
                        }),
                        MaskBlend::Normal,
                        1.0,
                    )],
                )
            },
        },
        SmartMask {
            name: "Cracks",
            description: "Crazed cracks in irregular areas.",
            build: |p| {
                generator_mask(
                    p,
                    MaskBase::Black,
                    &[
                        (
                            Generator::Cellular(Cellular {
                                mode: CellMode::Edges,
                                scale: 0.05,
                                level: 0.12,
                                contrast: 0.9,
                                seed: 66,
                                ..Default::default()
                            }),
                            MaskBlend::Normal,
                            1.0,
                        ),
                        (noise(0.2, 0.55, 67), MaskBlend::Multiply, 1.0),
                    ],
                )
            },
        },
        SmartMask {
            name: "Rust spots",
            description: "Scattered round spots, softened.",
            build: |p| {
                let mut mask = generator_mask(
                    p,
                    MaskBase::Black,
                    &[
                        (
                            Generator::Cellular(Cellular {
                                mode: CellMode::Spots,
                                scale: 0.04,
                                jitter: 1.0,
                                level: 0.35,
                                contrast: 0.6,
                                seed: 68,
                            }),
                            MaskBlend::Normal,
                            1.0,
                        ),
                        (noise(0.1, 0.6, 69), MaskBlend::Multiply, 1.0),
                    ],
                );
                mask.effects.push(MaskEffect {
                    kind: MaskEffectKind::Blur { radius: 0.002 },
                    ..MaskEffect::blur(id(p))
                });
                mask
            },
        },
        SmartMask {
            name: "Cavities",
            description: "Concave areas from the baked curvature.",
            build: |p| {
                generator_mask(
                    p,
                    MaskBase::Black,
                    &[(
                        Generator::MeshMap(MeshMapMask {
                            map: MeshMapInput::Curvature,
                            invert: true,
                            level: 0.35,
                            contrast: 0.6,
                        }),
                        MaskBlend::Normal,
                        1.0,
                    )],
                )
            },
        },
    ]
}

/// A user's smart material: a layer (usually a group) saved from a project.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UserMaterial {
    pub name: String,
    /// The group it is shown in (empty: the user's own).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub group: String,
    /// Words it is found by.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tags: String,
    /// The images its pictures are made of (kept as files: see [`crate::user_library`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageName>,
    /// The graphs it uses, each after those in it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub graphs: Vec<cadmium_graph::Graph>,
    /// What the project it is from calls those of its own channels it has.
    #[serde(default, skip_serializing_if = "ChannelNames::is_empty")]
    pub channel_names: ChannelNames,
    /// The plugin's file it is from, when it is not the user's own.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub plugin: String,
    pub layer: Layer,
}

/// A user's smart mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UserMask {
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tags: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageName>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub graphs: Vec<cadmium_graph::Graph>,
    #[serde(default, skip_serializing_if = "ChannelNames::is_empty")]
    pub channel_names: ChannelNames,
    /// The plugin's file it is from, when it is not the user's own.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub plugin: String,
    pub mask: Mask,
}

/// An image a saved material uses: what it is found by, and what it is called.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageName {
    pub id: cadmium_painting::ResourceId,
    pub name: String,
}

/// The user's own smart materials and masks, kept in the settings.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserLibrary {
    pub materials: Vec<UserMaterial>,
    pub masks: Vec<UserMask>,
}

/// Prepares a mask for reuse in other projects: painted strokes and anchors belong to this
/// project's mesh and layers, so they are left out (a paint effect stays, empty).
fn portable_mask(mask: &Mask, keep_anchors_to: &std::collections::HashSet<LayerId>) -> Mask {
    let mut m = mask.clone();
    m.effects.retain(|e| match &e.kind {
        MaskEffectKind::Anchor { layer, .. } => keep_anchors_to.contains(layer),
        _ => true,
    });
    for e in &mut m.effects {
        if let MaskEffectKind::Paint { strokes } = &mut e.kind {
            strokes.clear();
        }
    }
    m
}

/// `layer` without project-specific data: strokes cleared, anchors outside it removed, on every part
/// of the model, not locked. (Linked copies in it are to be put together first: see
/// `Project::resolve`.)
pub fn portable_layer(layer: &Layer) -> Layer {
    fn ids(l: &Layer, out: &mut std::collections::HashSet<LayerId>) {
        out.insert(l.id);
        if let LayerContent::Group { children } = &l.content {
            for c in children {
                ids(c, out);
            }
        }
    }
    fn strip(l: &mut Layer, inside: &std::collections::HashSet<LayerId>) {
        if let Some(mask) = &l.mask {
            l.mask = Some(portable_mask(mask, inside));
        }
        l.parts = None;
        l.props.locked = false;
        match &mut l.content {
            LayerContent::Paint { strokes } => strokes.clear(),
            LayerContent::Group { children } => {
                for c in children {
                    strip(c, inside);
                }
            }
            LayerContent::Fill { .. }
            | LayerContent::Filter { .. }
            | LayerContent::Linked { .. } => {}
        }
    }
    let mut inside = std::collections::HashSet::new();
    ids(layer, &mut inside);
    let mut copy = layer.clone();
    strip(&mut copy, &inside);
    copy
}

impl UserLibrary {
    /// Saves `layer` as smart material `name` (replacing one of the same name).
    pub fn save_material(&mut self, name: &str, layer: &Layer) {
        self.add_material(UserMaterial {
            name: name.trim().to_owned(),
            group: String::new(),
            tags: String::new(),
            images: Vec::new(),
            graphs: Vec::new(),
            channel_names: ChannelNames::new(),
            plugin: String::new(),
            layer: portable_layer(layer),
        });
    }

    /// Adds a material (replacing one of the same name).
    pub fn add_material(&mut self, entry: UserMaterial) {
        match self.materials.iter_mut().find(|m| m.name == entry.name) {
            Some(m) => *m = entry,
            None => self.materials.push(entry),
        }
    }

    /// Saves `mask` as smart mask `name` (replacing one of the same name).
    pub fn save_mask(&mut self, name: &str, mask: &Mask) {
        self.add_mask(UserMask {
            name: name.trim().to_owned(),
            tags: String::new(),
            images: Vec::new(),
            graphs: Vec::new(),
            channel_names: ChannelNames::new(),
            plugin: String::new(),
            mask: portable_mask(mask, &Default::default()),
        });
    }

    /// Adds a mask (replacing one of the same name).
    pub fn add_mask(&mut self, entry: UserMask) {
        match self.masks.iter_mut().find(|m| m.name == entry.name) {
            Some(m) => *m = entry,
            None => self.masks.push(entry),
        }
    }
}

/// A copy of the user's material `m` with ids allocated from `project`.
pub fn instantiate_material(m: &UserMaterial, project: &mut Project) -> Layer {
    let mut layer = m.layer.clone();
    crate::workspace::reassign_ids(&mut layer, project);
    layer
}

/// A copy of the user's mask `m` with ids allocated from `project`.
pub fn instantiate_mask(m: &UserMask, project: &mut Project) -> Mask {
    let mut mask = m.mask.clone();
    for e in &mut mask.effects {
        e.id = id(project);
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadmium_document::{Command, MeshSource};

    #[test]
    fn every_preset_inserts_into_a_valid_project() {
        let mut p = Project::new(
            MeshSource {
                path: "fixture:cube".into(),
                sha256: String::new(),
                uv_set: 0,
                embed: true,
                fold_uvs: false,
                cut_uvs: false,
            },
            ["cube".to_owned()],
            ["Side".to_owned()],
            [64, 64],
        );
        let set = p.texture_sets[0].id;
        for m in smart_materials() {
            let layer = m.build(&mut p);
            p.apply(Command::InsertLayer {
                set,
                parent: None,
                index: 0,
                layer,
            })
            .expect(m.name);
        }
        let target = p.texture_sets[0]
            .layers
            .last()
            .map(|l| l.id)
            .expect("layer");
        for m in smart_masks() {
            let mask = (m.build)(&mut p);
            p.apply(Command::SetLayerMask {
                set,
                layer: target,
                mask: Some(mask),
            })
            .expect(m.name);
        }
        p.validate().expect("valid");
    }

    #[test]
    fn user_presets_travel_without_strokes_and_keep_inner_anchors() {
        let mut p = Project::new(
            MeshSource {
                path: "fixture:cube".into(),
                sha256: String::new(),
                uv_set: 0,
                embed: true,
                fold_uvs: false,
                cut_uvs: false,
            },
            ["cube".to_owned()],
            ["Side".to_owned()],
            [64, 64],
        );
        // A group: a painted layer, and a fill masked by an anchor to it and to an outsider.
        let painted = Layer::paint(id(&mut p), "Painted");
        let painted_id = painted.id;
        let outsider = id(&mut p);
        let mut fill = material(&mut p, "Rust", [120, 50, 20], 0.8, 0.0);
        fill.mask = Some(Mask {
            effects: vec![
                MaskEffect::anchor(id(&mut p), painted_id, Channel::Height),
                MaskEffect::anchor(id(&mut p), outsider, Channel::Height),
                MaskEffect::paint(id(&mut p)),
            ],
            ..Mask::new(MaskBase::Black)
        });
        let group = Layer::group(id(&mut p), "Mine", vec![painted, fill]);
        let mut lib = UserLibrary::default();
        lib.save_material("  Mine ", &group);
        lib.save_material("Mine", &group);
        assert_eq!(lib.materials.len(), 1, "same name replaces");
        let saved = &lib.materials[0];
        let LayerContent::Group { children } = &saved.layer.content else {
            panic!("group")
        };
        let effects = &children[1].mask.as_ref().expect("mask").effects;
        assert_eq!(effects.len(), 2, "the outside anchor is dropped");

        // Inserting allocates new ids and the anchor follows the copied paint layer.
        let copy = instantiate_material(saved, &mut p);
        let LayerContent::Group { children } = &copy.content else {
            panic!("group")
        };
        assert_ne!(children[0].id, painted_id);
        match &children[1].mask.as_ref().expect("mask").effects[0].kind {
            MaskEffectKind::Anchor { layer, .. } => assert_eq!(*layer, children[0].id),
            other => panic!("{other:?}"),
        }
        lib.save_mask("Spots", group_mask(&children[1]));
        let set = p.texture_sets[0].id;
        p.apply(Command::InsertLayer {
            set,
            parent: None,
            index: 0,
            layer: copy.clone(),
        })
        .expect("insert");
        let mask = instantiate_mask(&lib.masks[0], &mut p);
        assert!(
            mask.effects
                .iter()
                .all(|e| !matches!(e.kind, MaskEffectKind::Anchor { .. }))
        );
        let json = serde_json::to_string(&lib).expect("json");
        assert_eq!(
            serde_json::from_str::<UserLibrary>(&json).expect("parse"),
            lib
        );
        p.validate().expect("valid");
    }

    fn group_mask(l: &Layer) -> &Mask {
        l.mask.as_ref().expect("mask")
    }
}
