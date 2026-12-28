//! What an export of tiled materials writes besides textures: how a game's shader puts them together.
//!
//! A Texture Set with tiled materials is written as its *unique* textures (all that is not the tiled
//! materials'), the *weights* of the materials, and one repeat of each. At a place with the UVs `uv`
//! a material's tile is read at [`LayeredMaterial::uv`] and has the weight `w`; then
//!
//! * values and colours (in linear light) are `unique * (1 - sum(w)) + sum(w * tile)`;
//! * occlusion is `unique * (1 - sum(w) + sum(w * tile))`;
//! * normals are the unique ones with
//!   `d = normalize((0, 0, 1) * (1 - sum(w)) + sum(w * turned(tile)))` laid over them by a
//!   reoriented blend: with `t = unique + (0, 0, 1)` and `u = d * (-1, -1, 1)` they are
//!   `t * dot(t, u) / t.z - u` (Unreal calls it BlendAngleCorrectedNormals, Unity Normal Blend with
//!   the mode Reoriented).
//!
//! The sums are over the materials that give the channel; the others do not count there.

use crate::preset::{Input, MapLayout, OutputMap, Source, WrittenFile};
use cadmium_material::Channel;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Tiled materials of a Texture Set, as they were written.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayeredSet {
    pub texture_set: String,
    /// All that is not theirs.
    pub unique: Vec<PathBuf>,
    /// Pictures of four weights each (red, green, blue, alpha), as the files of their UDIM tiles or
    /// one file.
    pub weights: Vec<Vec<PathBuf>>,
    pub materials: Vec<LayeredMaterial>,
    /// How values and colours, occlusion, and normals are put together.
    pub rules: Rules,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayeredMaterial {
    pub name: String,
    /// Which of [`LayeredSet::weights`] has its weight, and in which component.
    pub weights: usize,
    pub component: char,
    /// The channels it gives. It does not count for the others.
    pub channels: Vec<String>,
    /// Texels of its tile, across and down.
    pub size: u32,
    /// Repeats across and up the square of a UV tile, and how it is turned there.
    pub repeats: [f32; 2],
    pub rotation_deg: f32,
    /// The place in the tile, to the right and up, of the UVs `(u, v)` (v up, whole numbers counting
    /// UDIM tiles): `x = uv[0][0] u + uv[0][1] v + uv[0][2]`, `y` likewise with `uv[1]`.
    pub uv: [[f32; 3]; 2],
    /// Its normals turned to the surface: `x * right + y * up`.
    pub right: [f32; 2],
    pub up: [f32; 2],
    pub files: Vec<PathBuf>,
}

/// The formulas, for whoever reads the file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rules {
    pub values: String,
    pub occlusion: String,
    pub normals: String,
}

impl Default for Rules {
    fn default() -> Self {
        Rules {
            values: "unique * (1 - sum(w)) + sum(w * tile), colors in linear light".into(),
            occlusion: "unique * (1 - sum(w) + sum(w * tile))".into(),
            normals: "d = normalize((0, 0, 1) * (1 - sum(w)) + sum(w * (tile.x * right + tile.y * up, tile.z))), laid over unique by a reoriented blend: t = unique + (0, 0, 1), u = d * (-1, -1, 1), t * dot(t, u) / t.z - u".into(),
        }
    }
}

/// The channels whose planes the weights are written from. (None is of a colour: those are taken for
/// sRGB, and made linear where a file is.)
pub const WEIGHTS: [Channel; 8] = [
    Channel::Custom1,
    Channel::Custom2,
    Channel::Custom3,
    Channel::Custom4,
    Channel::Coat,
    Channel::Fuzz,
    Channel::Subsurface,
    Channel::Transmission,
];

/// The pictures of the weights of `count` materials.
pub fn weight_maps(count: usize) -> Vec<OutputMap> {
    let input = |k: usize| {
        Input::new(match k < count {
            true => Source::channel(WEIGHTS[k]),
            false => Source::Zero,
        })
    };
    (0..count.min(WEIGHTS.len()).div_ceil(4))
        .map(|m| {
            let name = format!("$textureSet_Weights{}", m + 1);
            let inputs = (4 * m..4 * m + 4).map(input).collect();
            OutputMap::new(&name, MapLayout::Rgba, inputs)
        })
        .collect()
}

/// The names under which the tiles of `materials` of Texture Set `set` are written, each its own.
pub fn tile_names(set: &str, materials: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let token = crate::preset::file_token;
    for name in materials {
        let first = format!("{set}_{}", name.trim());
        let mut called = first.clone();
        let mut n = 2;
        while out
            .iter()
            .any(|o| token(o).eq_ignore_ascii_case(&token(&called)))
        {
            called = format!("{first}_{n}");
            n += 1;
        }
        out.push(called);
    }
    out
}

/// What all that is not the tiled materials' is written as.
pub fn unique_name(set: &str) -> String {
    format!("{set}_Unique")
}

/// The paths of `files`.
pub fn paths(files: &[WrittenFile]) -> Vec<PathBuf> {
    files.iter().map(|f| f.path.clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_go_four_to_a_picture_and_tiles_have_names_of_their_own() {
        assert_eq!(weight_maps(3).len(), 1);
        let two = weight_maps(6);
        assert_eq!(two.len(), 2);
        assert_eq!(two[1].input(1).source, Source::channel(Channel::Fuzz));
        assert!(WEIGHTS.iter().all(|c| !Source::channel(*c).is_color()));
        assert_eq!(two[1].input(3).source, Source::Zero, "not opaque");
        let names = tile_names("Body", &["Old Bricks", "old/bricks", "Steel"]);
        assert_eq!(
            names,
            ["Body_Old Bricks", "Body_old/bricks_2", "Body_Steel"]
        );
    }
}
