//! What a project keeps of how it is looked at: its cameras, and the parts of the model that are
//! hidden.

use crate::TextureSetId;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Most cameras a project keeps.
pub const MAX_CAMERAS: usize = 200;

/// A place to look from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedCamera {
    pub name: String,
    /// What it looks at, and from how far.
    pub target: [f32; 3],
    pub distance: f32,
    /// Radians about the vertical, and above the horizon.
    pub yaw: f32,
    pub pitch: f32,
    /// The vertical field of view, in radians.
    pub fov_y: f32,
    /// Without perspective.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ortho: bool,
}

impl SavedCamera {
    pub fn validate(&self) -> Result<(), String> {
        let numbers = [self.distance, self.yaw, self.pitch, self.fov_y];
        if !self.target.iter().chain(&numbers).all(|v| v.is_finite()) {
            return Err(format!(
                "camera \u{201c}{}\u{201d} is not made of numbers",
                self.name
            ));
        }
        if self.distance <= 0.0 || !(0.01..3.1).contains(&self.fov_y) {
            return Err(format!(
                "camera \u{201c}{}\u{201d} has a distance of {} and a field of view of {}",
                self.name, self.distance, self.fov_y
            ));
        }
        Ok(())
    }
}

/// How a project is looked at.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProjectView {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cameras: Vec<SavedCamera>,
    /// Texture Sets that are not shown.
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub hidden_sets: BTreeSet<TextureSetId>,
    /// Objects of the mesh that are not shown, by their paths (as in the project's table; a
    /// path the mesh does not have hides nothing).
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub hidden_objects: BTreeSet<String>,
}

impl ProjectView {
    pub fn is_default(&self) -> bool {
        *self == ProjectView::default()
    }

    /// Whether anything may be hidden.
    pub fn hides(&self) -> bool {
        !self.hidden_sets.is_empty() || !self.hidden_objects.is_empty()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.cameras.len() > MAX_CAMERAS {
            return Err(format!("more than {MAX_CAMERAS} cameras"));
        }
        self.cameras.iter().try_for_each(SavedCamera::validate)
    }

    /// `name`, or `name 2`, `name 3`...: the first no camera has.
    pub fn free_name(&self, name: &str) -> String {
        let taken = |n: &str| self.cameras.iter().any(|c| c.name == n);
        if !taken(name) {
            return name.to_owned();
        }
        (2..)
            .map(|k| format!("{name} {k}"))
            .find(|n| !taken(n))
            .unwrap_or_default()
    }
}
