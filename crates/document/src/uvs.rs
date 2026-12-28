//! UVs made for the model in Cadmium, and how large the model is.

use crate::DocError;
use cadmium_mesh::unwrap::UnwrapSettings;
use glam::Vec2;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

/// UVs that take the place of the mesh file's.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MadeUvs {
    /// The materials they were made for, by name, and how: to make them again for a mesh that
    /// has changed.
    pub materials: BTreeMap<String, UnwrapSettings>,
    /// The objects that have some. Others keep the file's.
    pub objects: Vec<ObjectUvs>,
}

/// The UVs of one object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectUvs {
    /// [`crate::ObjectRecord::path`].
    pub object: String,
    /// Those of the corners of each of its triangles, in the order of the file. (Triangles of
    /// materials nothing was made for have the ones the file gives them.)
    #[serde(with = "corners")]
    pub corners: Vec<[Vec2; 3]>,
}

/// Seams marked by hand on one object, for unwrapping it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectSeams {
    /// [`crate::ObjectRecord::path`].
    pub object: String,
    /// The sides of its triangles they lie along, in order: 3 * triangle + side, which goes from
    /// that corner to the next, as the file has them.
    pub sides: Vec<u32>,
}

pub(crate) fn check_seams(seams: &[ObjectSeams]) -> Result<(), DocError> {
    let mut seen = std::collections::HashSet::new();
    for s in seams {
        let sorted = s.sides.windows(2).all(|w| w[0] < w[1]);
        if !sorted || s.sides.is_empty() || !seen.insert(&s.object) {
            return Err(DocError::InvalidValue(format!(
                "the seams marked on {:?}",
                s.object
            )));
        }
    }
    Ok(())
}

/// Shared so cloning a project (undo, autosave) does not copy them.
pub type SharedUvs = Arc<MadeUvs>;

impl MadeUvs {
    pub(crate) fn validate(&self) -> Result<(), DocError> {
        let mut seen = std::collections::HashSet::new();
        for o in &self.objects {
            let finite = o.corners.iter().flatten().all(|p| p.is_finite());
            if !finite || !seen.insert(&o.object) {
                return Err(DocError::InvalidValue(format!(
                    "the UVs made for {:?}",
                    o.object
                )));
            }
        }
        Ok(())
    }
}

/// Little-endian 32-bit floats (u, v; three corners to a triangle) as base64.
mod corners {
    use crate::resource::base64_bytes;
    use glam::Vec2;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(corners: &[[Vec2; 3]], s: S) -> Result<S::Ok, S::Error> {
        let mut bytes = Vec::with_capacity(corners.len() * 24);
        for p in corners.iter().flatten() {
            bytes.extend(p.x.to_le_bytes());
            bytes.extend(p.y.to_le_bytes());
        }
        s.serialize_str(&base64_bytes::encode(&bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<[Vec2; 3]>, D::Error> {
        let text = String::deserialize(d)?;
        let bytes = base64_bytes::decode(&text).map_err(serde::de::Error::custom)?;
        if bytes.len() % 24 != 0 {
            return Err(serde::de::Error::custom("UVs that are cut short"));
        }
        let number = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let corner = |b: &[u8]| Vec2::new(number(&b[..4]), number(&b[4..8]));
        Ok(bytes
            .chunks_exact(24)
            .map(|t| [corner(&t[..8]), corner(&t[8..16]), corner(&t[16..])])
            .collect())
    }
}

/// How large a length of one in the mesh file may be, in metres.
pub const UNIT_RANGE: (f64, f64) = (1e-9, 1e9);

pub(crate) fn metre() -> f64 {
    1.0
}

pub(crate) fn is_metre(v: &f64) -> bool {
    *v == 1.0
}

pub(crate) fn check_unit(metres: f64) -> Result<(), DocError> {
    if (UNIT_RANGE.0..=UNIT_RANGE.1).contains(&metres) {
        Ok(())
    } else {
        Err(DocError::InvalidValue(format!("a unit of {metres} meters")))
    }
}
