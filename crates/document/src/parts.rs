//! Which parts of the model a layer is on (a geometry mask).

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// The parts of the model a layer is limited to, or left off. Parts are named, so they are found
/// again on a revised mesh.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LayerParts {
    /// The parts named are the only ones the layer is on; else they are the ones it is left off.
    pub only: bool,
    /// Objects of the mesh, by their paths ([`crate::ObjectRecord::path`]).
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub objects: BTreeSet<String>,
    /// UDIM tiles, by their numbers.
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub tiles: BTreeSet<u32>,
}

impl LayerParts {
    /// Nothing is named: the layer is everywhere.
    pub fn is_empty(&self) -> bool {
        self.objects.is_empty() && self.tiles.is_empty()
    }

    /// Whether the layer is on the object at `object`, as far as objects go.
    pub fn on_object(&self, object: &str) -> bool {
        let named = self.objects.contains(object);
        if self.only {
            named || self.objects.is_empty()
        } else {
            !named
        }
    }

    /// Whether the layer is on `tile`, as far as tiles go.
    pub fn on_tile(&self, tile: u32) -> bool {
        let named = self.tiles.contains(&tile);
        if self.only {
            named || self.tiles.is_empty()
        } else {
            !named
        }
    }

    /// Whether the layer is on `tile` of the object at `object`.
    pub fn shows(&self, object: &str, tile: u32) -> bool {
        self.on_object(object) && self.on_tile(tile)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_are_named_to_be_in_or_out() {
        let mut p = LayerParts::default();
        assert!(p.is_empty() && p.shows("a", 1001));
        p.objects.insert("a".into());
        assert!(!p.shows("a", 1001) && p.shows("b", 1001));
        p.only = true;
        assert!(p.shows("a", 1001) && !p.shows("b", 1001));
        p.tiles.insert(1002);
        assert!(!p.shows("a", 1001) && p.shows("a", 1002) && !p.shows("b", 1002));
        p.only = false;
        assert!(p.shows("b", 1001) && !p.shows("b", 1002) && !p.shows("a", 1001));
    }
}
