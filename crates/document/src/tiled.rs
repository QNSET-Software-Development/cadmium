//! Tiled materials: fill layers of one small picture over and over (bricks, cloth, bare metal),
//! which a game keeps once and lays over the model itself, at more detail than the Texture Set's own
//! textures have room for. What the Texture Set is given of them is where they are.

use crate::{BlendMode, Layer, LayerContent, Project};
use cadmium_graph::NodeKind;
use cadmium_material::Channel;
use cadmium_painting::{Repeat, TextureProjection};
use serde::{Deserialize, Serialize};

/// How a fill layer is a tiled material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TiledMaterial {
    /// Texels of one repeat, across and down ([`TiledMaterial::SIZES`]).
    pub size: u32,
}

impl Default for TiledMaterial {
    fn default() -> Self {
        TiledMaterial { size: 1024 }
    }
}

impl TiledMaterial {
    pub const SIZES: [u32; 6] = [128, 256, 512, 1024, 2048, 4096];

    pub fn validate(&self) -> Result<(), String> {
        match TiledMaterial::SIZES.contains(&self.size) {
            true => Ok(()),
            false => Err(format!("a tile cannot be {} texels wide", self.size)),
        }
    }
}

/// Nodes that look at where on the model they are.
fn looks_at_the_model(kind: &NodeKind) -> bool {
    matches!(
        kind,
        NodeKind::MeshMaps
            | NodeKind::IdColor
            | NodeKind::Facing { .. }
            | NodeKind::Extent { .. }
            | NodeKind::Below { .. }
    )
}

const OF_THE_MODEL: &str = "Its graph reads the model or the layers below, so it does not repeat.";

impl Layer {
    /// The channels a fill gives (none for other layers), as its graph is put together.
    pub fn fills(&self) -> Vec<Channel> {
        let LayerContent::Fill { values, textures } = &self.content else {
            return Vec::new();
        };
        let mut all: Vec<Channel> = values.keys().copied().collect();
        if let Some(t) = textures {
            all.extend(t.channels.keys());
            let flat = t.graph.as_ref().and_then(|g| g.flat.as_deref());
            all.extend(flat.into_iter().flat_map(|f| f.channels()));
        }
        all.sort();
        all.dedup();
        all
    }

    /// Why the layer cannot be a tiled material as it is (`None`: it can).
    pub fn tiling_problem(&self) -> Option<&'static str> {
        let LayerContent::Fill { values, textures } = &self.content else {
            return Some("Only a fill layer can be a tiled material.");
        };
        if !self.props.only_covers() {
            return Some("Set its blending to Normal.");
        }
        let Some(t) = textures else {
            return values.is_empty().then_some("It has no channels.");
        };
        if t.shape.is_some() {
            return Some("A decal does not repeat.");
        }
        if t.channels.is_empty() && t.graph.is_none() {
            return values.is_empty().then_some("It has no channels.");
        }
        if t.placement.projection != TextureProjection::Uv || t.placement.repeat != Repeat::Tile {
            return Some("Set its projection to UV and repeat it.");
        }
        let flat = t.graph.as_ref().and_then(|g| g.flat.as_deref());
        flat.is_some_and(|f| f.nodes.iter().any(|n| looks_at_the_model(&n.kind)))
            .then_some(OF_THE_MODEL)
    }
}

impl crate::LayerProps {
    /// Whether a layer with these covers what is below it, in every channel, and does nothing else
    /// with it.
    pub fn only_covers(&self) -> bool {
        let normal = |b: BlendMode| matches!(b, BlendMode::Normal | BlendMode::Isolated);
        normal(self.blend) && self.channels.values().all(|m| m.blend.is_none_or(normal))
    }
}

impl Project {
    /// [`Layer::tiling_problem`] for a layer of this project as it is written: a linked copy as what
    /// it is of, and with its graph put together.
    pub fn tiling_problem(&self, layer: &Layer) -> Option<&'static str> {
        let mut whole = Layer {
            mask: None,
            ..layer.clone()
        };
        self.resolve(&mut whole, 0);
        whole.for_each_graph_mut(&mut |g| g.resolve(&self.graphs));
        whole.tiling_problem()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Command, FillTextures, LayerId, MeshSource, TextureSetId};

    #[test]
    fn only_fills_that_repeat_are_tiled_materials() {
        let mesh = MeshSource {
            path: "fixture".into(),
            sha256: String::new(),
            uv_set: 0,
            embed: true,
            fold_uvs: false,
            cut_uvs: false,
        };
        let one = |s: &str| std::iter::once(s.to_owned());
        let mut p = Project::new(mesh, one("o"), one("m"), [64, 64]);
        let set: TextureSetId = p.texture_sets[0].id;
        let id = LayerId(p.allocate_id());
        let why = |p: &Project, l: &Layer| p.tiling_problem(l);
        assert!(why(&p, &Layer::paint(id, "Paint")).is_some());
        let mut fill = Layer::fill(id, "Fill", Default::default());
        assert!(why(&p, &fill).is_some(), "it gives nothing");
        let LayerContent::Fill { values, textures } = &mut fill.content else {
            panic!("a fill");
        };
        values.insert(Channel::Roughness, [0.5; 4]);
        *textures = Some(Box::default());
        assert_eq!(why(&p, &fill), None);
        let change = |f: &dyn Fn(&mut FillTextures)| {
            let mut l = fill.clone();
            let LayerContent::Fill {
                textures: Some(t), ..
            } = &mut l.content
            else {
                panic!("a fill");
            };
            let picture = cadmium_painting::TextureSource::Image(cadmium_painting::ResourceId(1));
            let picture = cadmium_painting::SurfaceTexture::new(picture);
            t.channels.insert(Channel::Metallic, picture);
            f(t);
            l
        };
        assert_eq!(why(&p, &change(&|t| t.placement.size = 0.1)), None);
        assert!(why(&p, &change(&|t| t.placement.repeat = Repeat::Once)).is_some());
        let around = TextureProjection::Triplanar;
        assert!(why(&p, &change(&|t| t.placement.projection = around)).is_some());
        let mut darker = fill.clone();
        darker.props.blend = BlendMode::Multiply;
        assert!(why(&p, &darker).is_some());

        // A linked copy is one with its original, and may have a size of its own.
        fill.tiled = Some(TiledMaterial { size: 256 });
        let copy = LayerId(p.allocate_id());
        let mut linked = Layer::linked(copy, "Copy", set, id);
        assert_eq!(
            why(&p, &linked),
            None.or(Some("Only a fill layer can be a tiled material."))
        );
        p.texture_sets[0].layers = vec![fill];
        assert_eq!(why(&p, &linked), None);
        p.texture_sets[0].layers.push(linked.clone());
        let size = |p: &Project| p.resolved(0).expect("links").layers[1].tiled;
        assert_eq!(size(&p), Some(TiledMaterial { size: 256 }));
        linked.tiled = Some(TiledMaterial { size: 512 });
        p.texture_sets[0].layers[1] = linked;
        assert_eq!(size(&p), Some(TiledMaterial { size: 512 }));

        let odd = Some(TiledMaterial { size: 300 });
        let layer = id;
        assert!(
            p.apply(Command::SetLayerTiled {
                set,
                layer,
                tiled: odd
            })
            .is_err()
        );
    }
}
