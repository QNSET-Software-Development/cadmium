//! What a new project is made with, beyond its mesh: how large its textures are, what kind of
//! surface it is for, how its UVs are read and what it is baked from. (Everything can be changed
//! later.)

use crate::session::{PendingAction, Session};
use crate::workspace::{UvTiles, Workspace};
use cadmium_document::MatchMode;
use cadmium_material::Channel;
use cadmium_material::openpbr::OpacityMode;

/// What the surfaces of a new project are like: the channels its Texture Sets start with, and how
/// they are shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Template {
    #[default]
    Solid,
    CutOut,
    Coated,
    Cloth,
    Glass,
    Skin,
}

impl Template {
    pub const ALL: [Template; 6] = [
        Template::Solid,
        Template::CutOut,
        Template::Coated,
        Template::Cloth,
        Template::Glass,
        Template::Skin,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Template::Solid => "Solid (metal, wood, stone, plastic)",
            Template::CutOut => "With holes (leaves, fences)",
            Template::Coated => "With a clear coat (car paint, varnish)",
            Template::Cloth => "Cloth",
            Template::Glass => "Glass and liquids",
            Template::Skin => "Skin and wax",
        }
    }

    /// The channels it has beside those every Texture Set has.
    pub fn channels(self) -> &'static [Channel] {
        use Channel::*;
        match self {
            // (Opacity is one every Texture Set has.)
            Template::Solid | Template::CutOut => &[],
            Template::Coated => &[Coat, CoatRoughness],
            Template::Cloth => &[Fuzz, FuzzColor, FuzzRoughness],
            Template::Glass => &[Transmission, TransmissionColor],
            Template::Skin => &[Subsurface, SubsurfaceColor],
        }
    }
}

/// A new project, as it was asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct Making {
    /// A mesh file, or `fixture:<name>`.
    pub mesh: String,
    pub resolution: u32,
    pub template: Template,
    /// How UVs outside the 0-1 square are read; none: as they look, asking where that is not
    /// clear.
    pub uvs: Option<UvTiles>,
    /// Meshes with the detail the new project's maps are baked from.
    pub high_poly: Vec<String>,
    /// Bake the mesh maps as soon as it is open.
    pub bake: bool,
}

impl Making {
    pub fn new(mesh: String, resolution: u32) -> Making {
        Making {
            mesh,
            resolution,
            template: Template::default(),
            uvs: None,
            high_poly: Vec::new(),
            bake: true,
        }
    }

    /// Makes the project it was opened as what was asked for (before anything can be undone).
    pub(crate) fn apply(&self, ws: &mut Workspace) {
        // Parts named "..._low" are for high polys named "..._high".
        let low = cadmium_document::BakeSettings::default().low_suffix;
        let named = |o: &cadmium_mesh::MeshObject| o.name.to_lowercase().ends_with(&low);
        let by_name = ws.scene.objects.iter().any(named);
        for set in &mut ws.project.texture_sets {
            for &c in self.template.channels() {
                if !set.channels.contains(&c) {
                    set.channels.push(c);
                }
            }
            if self.template == Template::CutOut {
                set.surface.opacity = OpacityMode::Cutout;
            }
            set.bake.high_poly.clone_from(&self.high_poly);
            if by_name && !self.high_poly.is_empty() {
                set.bake.match_mode = MatchMode::ByName;
            }
        }
    }
}

impl Session {
    /// Opens a new project made as `making` says (asking about unsaved changes first).
    pub fn make_project(&mut self, making: Making) {
        self.settings.new_resolution = making.resolution;
        let target = making.mesh.clone();
        self.making = Some(making);
        self.ask(PendingAction::Open(target));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::Session;
    use std::sync::Arc;

    #[test]
    fn a_project_is_made_as_asked_and_nothing_of_it_is_undone() {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        let mut making = Making::new("fixture:cube".into(), 64);
        making.template = Template::Coated;
        making.high_poly = vec!["high.obj".into()];
        making.bake = false;
        s.make_project(making);
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("open");
        assert!(ws.history.undo_label().is_none() && !ws.modified);
        for set in &ws.project.texture_sets {
            assert_eq!(set.resolution, [64, 64]);
            assert!(set.channels.contains(&Channel::Coat));
            assert_eq!(set.bake.high_poly, ["high.obj"]);
            // (The cube's part is not called "_low".)
            assert_eq!(set.bake.match_mode, MatchMode::Always);
        }
        assert_eq!(s.settings.new_resolution, 64);
        // The next one opened is not made like it.
        assert!(s.making.is_none());
        s.perform(PendingAction::Open("fixture:cube".into()));
        s.wait_for_job();
        let set = &s.ws.as_ref().expect("open").project.texture_sets[0];
        assert!(!set.channels.contains(&Channel::Coat) && set.bake.high_poly.is_empty());
    }

    #[test]
    fn the_maps_are_baked_at_once_if_wanted() {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        s.make_project(Making::new("fixture:cube".into(), 64));
        s.wait_for_job();
        assert!(s.ws.as_ref().is_some_and(|ws| ws.bake_state(0).is_some()));
    }
}
