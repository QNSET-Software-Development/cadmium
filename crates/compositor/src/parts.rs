//! Which part of the model (object and UDIM tile) every texel is on, for layers that are limited to
//! some of them.

use cadmium_document::LayerParts;
use cadmium_mesh::SurfaceMesh;
use cadmium_painting::TexelMap;
use std::collections::HashMap;

/// The parts of a Texture Set's surface, and the texels on each.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PartMap {
    /// Per texel: 1 + the number of its part, or 0 off the surface.
    pub texels: Vec<u16>,
    /// The path of each part's object, and its UDIM tile.
    pub parts: Vec<(String, u32)>,
}

impl PartMap {
    /// The parts of the triangles in `map`, `objects` naming the mesh's objects.
    pub fn build(surface: &SurfaceMesh, map: &TexelMap, objects: &[String]) -> PartMap {
        let mut out = PartMap {
            texels: vec![0; map.texel_count()],
            parts: Vec::new(),
        };
        let mut numbers: HashMap<(u32, u32), u16> = HashMap::new();
        for t in 0..map.triangle_count() as u32 {
            let samples = map.samples_of(t);
            if samples.is_empty() {
                continue;
            }
            let object = surface.triangle_object[t as usize];
            let tile = surface.triangle_tile.get(t as usize).copied();
            let tile = tile.unwrap_or(cadmium_mesh::udim::FIRST_TILE);
            let next = out.parts.len().min(usize::from(u16::MAX) - 1) as u16 + 1;
            let part = *numbers.entry((object, tile)).or_insert(next);
            if usize::from(part) > out.parts.len() {
                let path = objects.get(object as usize).cloned().unwrap_or_default();
                out.parts.push((path, tile));
            }
            for s in samples {
                // (A texel shared by triangles is the first one's, as in the surface attributes.)
                let texel = &mut out.texels[s.texel as usize];
                if *texel == 0 {
                    *texel = part;
                }
            }
        }
        out
    }

    /// For each value in `texels`: whether a layer limited to `parts` is there.
    pub fn shown(&self, parts: &LayerParts) -> Vec<bool> {
        std::iter::once(false)
            .chain(self.parts.iter().map(|(o, tile)| parts.shows(o, *tile)))
            .collect()
    }

    /// [`PartMap::shown`] as bits, the lowest first, for the GPU.
    pub fn bits(&self, parts: &LayerParts) -> Vec<u32> {
        let shown = self.shown(parts);
        let word = |w: &[bool]| {
            let set = w.iter().enumerate().filter(|(_, s)| **s);
            set.fold(0, |word, (k, _)| word | 1 << k)
        };
        shown.chunks(32).map(word).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_hold_every_part() {
        let map = PartMap {
            texels: Vec::new(),
            parts: (0..40).map(|k| (format!("o{k}"), 1001 + k % 2)).collect(),
        };
        let parts = LayerParts {
            only: true,
            objects: ["o0", "o31", "o39"].map(String::from).into(),
            tiles: Default::default(),
        };
        let shown = map.shown(&parts);
        assert!(!shown[0], "off the surface there is no layer");
        assert_eq!(shown.iter().filter(|s| **s).count(), 3);
        let bits = map.bits(&parts);
        assert_eq!(bits.len(), 2);
        for (k, s) in shown.iter().enumerate() {
            assert_eq!(bits[k / 32] >> (k % 32) & 1 == 1, *s, "part {k}");
        }
    }
}
