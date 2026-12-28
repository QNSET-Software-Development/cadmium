//! Hiding parts of the model: Texture Sets and objects of the mesh. What is hidden is not drawn,
//! is not clicked on, and strokes painted meanwhile leave it alone.

use crate::keymap::Action;
use crate::session::{Level, Session};
use crate::workspace::Workspace;
use cadmium_document::{Command, ProjectView};
use cadmium_painting::HiddenParts;
use glam::Vec3;

/// A part that can be hidden.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PartRef {
    /// Texture Set slot.
    Set(usize),
    /// Object of the scene.
    Object(usize),
}

/// What decides what is hidden: the Texture Set, layer and mask effect being painted, the state
/// of the project, and whether the parts a painted layer is not on are hidden.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HiddenFor {
    set: usize,
    layer: Option<cadmium_document::LayerId>,
    effect: Option<cadmium_document::LayerId>,
    revision: u64,
    focus: bool,
}

impl Workspace {
    /// Looks up what is hidden, if anything it depends on has changed: the project's hidden parts,
    /// and while a layer limited to some parts is painted, the others.
    pub fn update_hidden(&mut self) {
        let now = HiddenFor {
            set: self.active_set,
            layer: self.active_layer,
            effect: self.active_effect,
            revision: self.revision,
            focus: self.focus_parts,
        };
        if self.hidden_for != Some(now) {
            self.hidden_for = Some(now);
            self.hidden = self.find_hidden();
        }
    }

    /// The parts of the active Texture Set that the layer being painted is not on.
    fn left_out(&self) -> HiddenParts {
        let mut out = HiddenParts::default();
        let (Some(layer), true) = (self.active_layer, self.focus_parts) else {
            return out;
        };
        let ts = &self.project.texture_sets[self.active_set];
        let ev = &self.evaluators[self.active_set];
        let holders = ts.ancestors(layer).into_iter().chain([layer]);
        let limits: Vec<_> = holders
            .filter_map(|id| ts.layer(id)?.parts.as_ref())
            .collect();
        let Some(map) = ev.parts().filter(|_| !limits.is_empty()) else {
            return out;
        };
        if self.paint_target().is_err() {
            return out;
        }
        for (path, tile) in &map.parts {
            if !limits.iter().all(|l| l.on_object(path)) {
                let object = self.scene.objects.iter().position(|o| &o.path == path);
                out.objects.extend(object.map(|o| o as u32));
            }
            if !limits.iter().all(|l| l.on_tile(*tile)) {
                out.tiles.push([ev.material(), *tile]);
            }
        }
        out
    }

    /// Adds what was hit to the parts `layer` is limited to, or takes it out: its object, or in a
    /// Texture Set of one object and several UDIM tiles, its tile.
    pub fn toggle_part(
        &mut self,
        layer: cadmium_document::LayerId,
        hit: &crate::workspace::Hit,
    ) -> Result<(), String> {
        let set = &self.project.texture_sets[self.active_set];
        let l = set.layer(layer).ok_or("The layer is no longer there.")?;
        if hit.set != Some(self.active_set) {
            return Err(format!(
                "That is not part of \u{201c}{}\u{201d}.",
                set.material
            ));
        }
        let mut parts = l.parts.clone().unwrap_or(cadmium_document::LayerParts {
            only: true,
            ..Default::default()
        });
        let (objects, _) = self.parts_of_set(self.active_set);
        if objects.len() > 1 {
            let path = self.scene.objects[self.hit_object(hit)].path.clone();
            if !parts.objects.remove(&path) {
                parts.objects.insert(path);
            }
        } else {
            let tile = self.surface.triangle_tile[hit.triangle as usize];
            if !parts.tiles.remove(&tile) {
                parts.tiles.insert(tile);
            }
        }
        self.set_layer_parts(layer, Some(parts))
    }

    /// The objects of the mesh that have some of Texture Set `set` (scene numbers), and its UDIM
    /// tiles (none without UDIMs).
    pub fn parts_of_set(&self, set: usize) -> (Vec<usize>, Vec<u32>) {
        let material = self.evaluators[set].material();
        let s = &self.surface;
        let mut there = vec![false; self.scene.objects.len()];
        for (o, m) in s.triangle_object.iter().zip(&s.triangle_material) {
            if *m == material {
                there[*o as usize] = true;
            }
        }
        let objects = (0..there.len()).filter(|&o| there[o]).collect();
        let tiles = self.udim_layout(set).map(|l| l.tiles.clone());
        (objects, tiles.unwrap_or_default())
    }

    /// Whether parts are hidden because the layer being painted is not on them.
    pub fn hides_left_out(&self) -> bool {
        !self.left_out().is_empty()
    }

    /// The object of the scene a hit is on.
    pub fn hit_object(&self, hit: &crate::workspace::Hit) -> usize {
        self.surface.triangle_object[hit.triangle as usize] as usize
    }

    /// The path an object of the scene is known by in the project.
    pub fn object_path(&self, object: usize) -> Option<&str> {
        let record = self.project_object(object)?;
        self.project.objects.get(record).map(|o| o.path.as_str())
    }

    /// What the project hides, in the mesh's own numbers.
    fn find_hidden(&self) -> Option<HiddenParts> {
        let view = &self.project.view;
        let mut hidden = self.left_out();
        if !view.hides() {
            return Some(hidden.sorted()).filter(|h| !h.is_empty());
        }
        let objects = (0..self.scene.objects.len())
            .filter(|&o| {
                self.object_path(o)
                    .is_some_and(|p| view.hidden_objects.contains(p))
            })
            .map(|o| o as u32);
        hidden.objects.extend(objects);
        let materials = self
            .material_to_set
            .iter()
            .enumerate()
            .filter(|(_, set)| {
                set.and_then(|s| self.project.texture_sets.get(s))
                    .is_some_and(|s| view.hidden_sets.contains(&s.id))
            })
            .map(|(m, _)| m as u32);
        hidden.materials.extend(materials);
        Some(hidden.sorted()).filter(|h| !h.is_empty())
    }

    /// What is hidden now, in the mesh's own numbers.
    pub fn hidden(&self) -> Option<&HiddenParts> {
        self.hidden.as_ref()
    }

    pub fn is_hidden(&self, part: PartRef) -> bool {
        let view = &self.project.view;
        match part {
            PartRef::Set(set) => self
                .project
                .texture_sets
                .get(set)
                .is_some_and(|s| view.hidden_sets.contains(&s.id)),
            PartRef::Object(object) => self
                .object_path(object)
                .is_some_and(|p| view.hidden_objects.contains(p)),
        }
    }

    /// Whether triangle `t` is shown.
    pub fn shows_triangle(&self, t: u32) -> bool {
        self.hidden
            .as_ref()
            .is_none_or(|h| !h.hides_triangle(&self.surface, t))
    }

    /// The box around what is shown (around everything, when nothing is).
    pub fn shown_bounds(&self) -> (Vec3, Vec3) {
        if self.hidden.is_none() {
            return self.surface.bounds();
        }
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for t in (0..self.surface.triangles.len() as u32).filter(|&t| self.shows_triangle(t)) {
            for p in self.surface.triangle_positions(t) {
                (lo, hi) = (lo.min(p), hi.max(p));
            }
        }
        if lo.is_finite() {
            (lo, hi)
        } else {
            self.surface.bounds()
        }
    }

    /// The box around a part.
    pub fn part_bounds(&self, part: PartRef) -> Option<(Vec3, Vec3)> {
        let s = &self.surface;
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for t in 0..s.triangles.len() {
            let is = match part {
                PartRef::Object(o) => s.triangle_object[t] as usize == o,
                PartRef::Set(set) => {
                    let m = s.triangle_material[t] as usize;
                    self.material_to_set.get(m) == Some(&Some(set))
                }
            };
            if is {
                for p in s.triangle_positions(t as u32) {
                    (lo, hi) = (lo.min(p), hi.max(p));
                }
            }
        }
        lo.is_finite().then_some((lo, hi))
    }

    /// How many parts are hidden.
    pub fn hidden_count(&self) -> usize {
        let view = &self.project.view;
        let sets = self.project.texture_sets.iter();
        let objects = (0..self.scene.objects.len()).filter_map(|o| self.object_path(o));
        sets.filter(|s| view.hidden_sets.contains(&s.id)).count()
            + objects.filter(|p| view.hidden_objects.contains(*p)).count()
    }

    /// Changes the project's cameras or hidden parts, as one step to undo. Nothing is recorded
    /// when `change` changes nothing.
    pub fn edit_view(
        &mut self,
        label: &str,
        change: impl FnOnce(&mut ProjectView),
    ) -> Result<bool, String> {
        let mut view = self.project.view.clone();
        change(&mut view);
        if view == self.project.view {
            return Ok(false);
        }
        self.execute(label, Command::SetView(view))?;
        Ok(true)
    }

    /// What a part is called.
    pub fn part_name(&self, part: PartRef) -> String {
        match part {
            PartRef::Set(set) => self
                .project
                .texture_sets
                .get(set)
                .map(|s| s.material.clone()),
            PartRef::Object(o) => self.scene.objects.get(o).map(|o| o.name.clone()),
        }
        .unwrap_or_default()
    }

    /// Hides or shows `parts`.
    pub fn set_hidden(&mut self, parts: &[PartRef], hide: bool) -> Result<bool, String> {
        let mut sets = Vec::new();
        let mut objects = Vec::new();
        for &part in parts {
            match part {
                PartRef::Set(set) => sets.extend(self.project.texture_sets.get(set).map(|s| s.id)),
                PartRef::Object(o) => objects.extend(self.object_path(o).map(str::to_owned)),
            }
        }
        let verb = if hide { "Hide" } else { "Show" };
        let label = match parts {
            [one] => format!("{verb} {}", self.part_name(*one)),
            _ => format!("{verb} {} parts", parts.len()),
        };
        self.edit_view(&label, |view| {
            for id in sets {
                if hide {
                    view.hidden_sets.insert(id);
                } else {
                    view.hidden_sets.remove(&id);
                }
            }
            for path in objects {
                if hide {
                    view.hidden_objects.insert(path);
                } else {
                    view.hidden_objects.remove(&path);
                }
            }
        })
    }

    /// Whether `part` is the only one of its kind shown.
    pub fn is_alone(&self, part: PartRef) -> bool {
        self.siblings(part)
            .all(|p| self.is_hidden(p) == (p != part))
    }

    /// All parts of `part`'s kind.
    fn siblings(&self, part: PartRef) -> impl Iterator<Item = PartRef> + use<> {
        let (sets, objects) = match part {
            PartRef::Set(_) => (self.project.texture_sets.len(), 0),
            PartRef::Object(_) => (0, self.scene.objects.len()),
        };
        (0..sets)
            .map(PartRef::Set)
            .chain((0..objects).map(PartRef::Object))
    }

    /// Shows `part` and hides all others of its kind; when it is alone already, shows them
    /// again.
    pub fn show_alone(&mut self, part: PartRef) -> Result<bool, String> {
        let alone = self.is_alone(part);
        let all: Vec<PartRef> = self.siblings(part).collect();
        let sets: Vec<_> = self.project.texture_sets.iter().map(|s| s.id).collect();
        let paths: Vec<_> = (0..self.scene.objects.len())
            .map(|o| self.object_path(o).unwrap_or_default().to_owned())
            .collect();
        let label = if alone {
            "Show the other parts".to_owned()
        } else {
            format!("Show only {}", self.part_name(part))
        };
        self.edit_view(&label, |view| {
            for p in all {
                let hide = !alone && p != part;
                match p {
                    PartRef::Set(s) if hide => view.hidden_sets.insert(sets[s]),
                    PartRef::Set(s) => view.hidden_sets.remove(&sets[s]),
                    PartRef::Object(o) if hide => view.hidden_objects.insert(paths[o].clone()),
                    PartRef::Object(o) => view.hidden_objects.remove(&paths[o]),
                };
            }
        })
    }

    /// Shows `parts` and hides all others of their kinds.
    pub fn show_only(&mut self, parts: &[PartRef]) -> Result<bool, String> {
        let kinds = [PartRef::Set(0), PartRef::Object(0)];
        let mut hide = Vec::new();
        for kind in kinds {
            let same = |p: &&PartRef| std::mem::discriminant(*p) == std::mem::discriminant(&kind);
            if parts.iter().any(|p| same(&p)) {
                hide.extend(self.siblings(kind).filter(|p| !parts.contains(p)));
            }
        }
        let mut view = self.project.view.clone();
        for (part, on) in hide
            .iter()
            .map(|p| (*p, true))
            .chain(parts.iter().map(|p| (*p, false)))
        {
            match part {
                PartRef::Set(s) => {
                    let Some(id) = self.project.texture_sets.get(s).map(|s| s.id) else {
                        continue;
                    };
                    if on {
                        view.hidden_sets.insert(id);
                    } else {
                        view.hidden_sets.remove(&id);
                    }
                }
                PartRef::Object(o) => {
                    let Some(path) = self.object_path(o).map(str::to_owned) else {
                        continue;
                    };
                    if on {
                        view.hidden_objects.insert(path);
                    } else {
                        view.hidden_objects.remove(&path);
                    }
                }
            }
        }
        self.edit_view(&format!("Show only {} parts", parts.len()), |v| *v = view)
    }

    pub fn show_all(&mut self) -> Result<bool, String> {
        self.edit_view("Show everything", |view| {
            view.hidden_sets.clear();
            view.hidden_objects.clear();
        })
    }
}

impl Session {
    /// Runs one of the actions on hidden parts.
    pub(crate) fn parts_action(&mut self, action: Action) {
        let Some(ws) = &mut self.ws else { return };
        let under = self.hover.map(|h| PartRef::Object(ws.hit_object(&h)));
        let done = match (action, under) {
            (Action::ShowAllParts, _) => ws.show_all(),
            (Action::IsolateSet, _) => ws.show_alone(PartRef::Set(ws.active_set)),
            (_, None) => {
                self.notify(Level::Info, "Point at a part of the model first.");
                return;
            }
            (Action::HidePart, Some(part)) => ws.set_hidden(&[part], true),
            (_, Some(part)) => ws.show_alone(part),
        };
        self.parts_changed(done);
    }

    /// After parts were hidden or shown: what was under the pointer may not be.
    pub fn parts_changed(&mut self, done: Result<bool, String>) {
        match done {
            Err(e) => self.notify(Level::Error, e),
            Ok(_) => {
                self.hover = self.hover_pos.and_then(|p| self.pick_at(p));
                self.fill_hover = None;
            }
        }
    }

    /// Gives the renderer what is shown.
    pub(crate) fn sync_parts(&mut self) {
        let (Some(ws), Some(renderer)) = (&self.ws, &mut self.renderer) else {
            return;
        };
        let materials: Vec<Option<usize>> = ws.material_to_set.clone();
        let hidden = ws.hidden();
        let is = |m: u32, set| materials.get(m as usize) == Some(&Some(set));
        renderer.set_visible(|set, object, tile| {
            hidden.is_none_or(|h| {
                h.objects.binary_search(&object).is_err()
                    && !h.materials.iter().any(|&m| is(m, set))
                    && !h.tiles.iter().any(|&[m, t]| t == tile && is(m, set))
            })
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::StrokeSpec;
    use cadmium_material::Channel;
    use cadmium_painting::{BrushParams, ChannelValues, StrokeView, Tool};

    /// Two cubes behind each other (seen from +Z) of two objects, in two materials.
    fn two_cubes() -> Workspace {
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("two.obj");
        let mut text = String::new();
        for (k, z) in [(0, 1.0), (1, -1.0)] {
            text += &format!(
                "o {}\nusemtl {}\n",
                ["Front", "Rear"][k],
                ["Glass", "Body"][k]
            );
            for (x, y) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
                text += &format!("v {x} {y} {z}\n");
            }
            text += "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n";
            let (v, n) = (k * 4, k + 1);
            text += &format!(
                "f {}/{}/{n} {}/{}/{n} {}/{}/{n} {}/{}/{n}\n",
                v + 1,
                v + 1,
                v + 2,
                v + 2,
                v + 3,
                v + 3,
                v + 4,
                v + 4
            );
        }
        std::fs::write(&path, text).expect("write");
        Workspace::new_project(&path.to_string_lossy(), 64).expect("opens")
    }

    fn values() -> ChannelValues {
        [(Channel::BaseColor, [1.0, 0.0, 0.0, 1.0])].into()
    }

    fn painted(ws: &Workspace, set: usize) -> usize {
        let map = ws.evaluators[set].composite(&ws.project.texture_sets[set], Channel::BaseColor);
        map.iter().filter(|c| c.x > 0.8 && c.y < 0.3).count()
    }

    #[test]
    fn hidden_parts_are_looked_through() {
        let mut ws = two_cubes();
        assert_eq!(ws.scene.objects.len(), 2);
        let look = |ws: &Workspace| {
            ws.pick(Vec3::new(0.1, 0.1, 5.0), -Vec3::Z)
                .map(|h| ws.hit_object(&h))
        };
        assert_eq!(look(&ws), Some(0));
        // By its object, by its Texture Set, and both.
        let front = PartRef::Object(0);
        assert_eq!(ws.set_hidden(&[front], true), Ok(true));
        assert_eq!(ws.set_hidden(&[front], true), Ok(false), "it is already");
        assert!(ws.is_hidden(front) && !ws.is_hidden(PartRef::Object(1)));
        assert_eq!(look(&ws), Some(1));
        let (lo, hi) = ws.shown_bounds();
        assert_eq!((lo.z, hi.z), (-1.0, -1.0));
        let body = ws
            .pick(Vec3::new(0.1, 0.1, 5.0), -Vec3::Z)
            .expect("hit")
            .set;
        ws.set_hidden(&[PartRef::Set(body.expect("a set"))], true)
            .expect("hidden");
        assert_eq!(look(&ws), None);
        // It is a step like any other.
        assert_eq!(ws.undo().as_deref(), Some("Hide Body"));
        assert_eq!(look(&ws), Some(1));
        assert_eq!(ws.redo().as_deref(), Some("Hide Body"));
        assert_eq!(ws.show_all(), Ok(true));
        assert_eq!(look(&ws), Some(0));
        assert_eq!(ws.show_all(), Ok(false));
        // Alone, and back.
        ws.show_alone(PartRef::Object(1)).expect("alone");
        assert!(ws.is_alone(PartRef::Object(1)) && ws.is_hidden(front));
        ws.show_alone(front).expect("the other one");
        assert!(!ws.is_hidden(front) && ws.is_hidden(PartRef::Object(1)));
        ws.show_alone(front).expect("back");
        assert!(ws.hidden().is_none());
    }

    #[test]
    fn strokes_leave_hidden_parts_alone_for_good() {
        let mut ws = two_cubes();
        let hit = ws
            .pick(Vec3::new(0.0, 0.0, 5.0), -Vec3::Z)
            .expect("the front");
        let glass = hit.set.expect("set");
        let body = 1 - glass;
        // A brush that sees through nothing, as large as both.
        let brush = BrushParams {
            radius: 0.2,
            hardness: 1.0,
            occlusion: true,
            ..Default::default()
        };
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let view = glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y);
        let lens = glam::camera::rh::proj::directx::perspective(0.8, 1.0, 0.1, 100.0);
        let mut spec = StrokeSpec::new(Tool::Paint, brush, values(), 1.0);
        spec.view = Some(StrokeView::new(lens * view, 1.0));
        // The rear plane is painted through the hidden front one...
        ws.set_hidden(&[PartRef::Object(0)], true).expect("hidden");
        let behind = ws.pick(eye, -Vec3::Z).expect("the rear");
        assert_eq!(behind.set, Some(body));
        ws.begin_stroke_with(&behind, spec.clone()).expect("begins");
        ws.end_stroke();
        let done = painted(&ws, body);
        assert!(done > 100, "{done}");
        // ...and stays painted when everything is shown again and the stroke repainted.
        ws.show_all().expect("shown");
        let set = &ws.project.texture_sets[body];
        let mut fresh =
            cadmium_compositor::SetEvaluator::new(&ws.surface, set, ws.evaluators[body].material());
        fresh.sync(&ws.surface, &ws.bvh, set);
        let map = fresh.composite(set, Channel::BaseColor);
        assert_eq!(map.iter().filter(|c| c.x > 0.8 && c.y < 0.3).count(), done);
        // With the front shown, the same stroke is stopped by it.
        ws.undo();
        ws.undo();
        ws.undo();
        assert_eq!(painted(&ws, body), 0);
        ws.begin_stroke_with(&behind, spec).expect("begins");
        ws.end_stroke();
        assert_eq!(painted(&ws, body), 0, "the front is in the way");
    }

    #[test]
    fn numbers_follow_the_parts_to_a_new_mesh() {
        // The rear plane is filled with the front one hidden; then the mesh comes with its
        // objects and materials the other way round, and one more triangle in front.
        let dir = tempfile::tempdir().expect("dir");
        let quad = |z: f32| format!("v -1 -1 {z}\nv 1 -1 {z}\nv 1 1 {z}\nv -1 1 {z}\n");
        let coords = "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n";
        let old = format!(
            "{coords}o Front\nusemtl Glass\n{}f 1/1 2/2 3/3 4/4\no Rear\nusemtl Body\n{}f 5/1 6/2 7/3 8/4\n",
            quad(1.0),
            quad(-1.0)
        );
        let new = format!(
            "{coords}o Extra\nusemtl Body\nv 5 5 5\nv 6 5 5\nv 5 6 5\nf 1/1 2/2 3/3\no Rear\nusemtl Body\n{}f 4/1 5/2 6/3 7/4\no Front\nusemtl Glass\n{}f 8/1 9/2 10/3 11/4\n",
            quad(-1.0),
            quad(1.0)
        );
        let (a, b) = (dir.path().join("a.obj"), dir.path().join("b.obj"));
        std::fs::write(&a, old).expect("write");
        std::fs::write(&b, new).expect("write");
        let mut ws = Workspace::new_project(&a.to_string_lossy(), 64).expect("opens");
        ws.set_hidden(&[PartRef::Object(0)], true).expect("hidden");
        let hit = ws
            .pick(Vec3::new(0.1, 0.1, 5.0), -Vec3::Z)
            .expect("the rear");
        let mut spec = StrokeSpec::new(Tool::Paint, BrushParams::default(), values(), 1.0);
        spec.options.fill = Some(ws.fill_selection(hit.triangle, crate::tools::FillMode::Object));
        assert_eq!(spec.options.fill, Some(vec![2, 3]));
        ws.begin_stroke_with(&hit, spec).expect("begins");
        ws.end_stroke();
        assert_eq!(painted(&ws, hit.set.expect("set")), 64 * 64);
        let next = ws.with_mesh(&b).expect("replaced");
        let set = next
            .project
            .texture_sets
            .iter()
            .position(|s| s.material == "Body")
            .expect("there");
        let mut strokes = Vec::new();
        next.project.texture_sets[set].walk(&mut |l, _| {
            if let cadmium_document::LayerContent::Paint { strokes: s } = &l.content {
                strokes.extend(s.clone());
            }
        });
        assert_eq!(strokes[0].options.fill, Some(vec![1, 2]));
        let hidden = strokes[0].options.hidden.as_ref().expect("kept");
        assert_eq!(
            (hidden.objects.as_slice(), hidden.materials.len()),
            (&[2u32][..], 0)
        );
        assert!(painted(&next, set) > 64 * 64 * 9 / 10);
        // What the project hides is known by its name.
        assert!(next.is_hidden(PartRef::Object(2)) && !next.is_hidden(PartRef::Object(0)));
    }

    #[test]
    fn a_dab_skips_the_hidden_object_beside_it() {
        // Both planes in one Texture Set, side by side: a dab over their border.
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("pair.obj");
        let text = "o Left\nusemtl M\nv -1 0 0\nv 0 0 0\nv 0 1 0\nv -1 1 0\n\
                    vt 0 0\nvt 0.5 0\nvt 0.5 1\nvt 0 1\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1 4/4/1\n\
                    o Right\nusemtl M\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n\
                    vt 0.5 0\nvt 1 0\nvt 1 1\nvt 0.5 1\nf 5/5/1 6/6/1 7/7/1 8/8/1\n";
        std::fs::write(&path, text).expect("write");
        let mut ws = Workspace::new_project(&path.to_string_lossy(), 64).expect("opens");
        let right = PartRef::Object(1);
        ws.set_hidden(&[right], true).expect("hidden");
        let hit = ws.pick(Vec3::new(-0.05, 0.5, 5.0), -Vec3::Z).expect("left");
        let brush = BrushParams {
            radius: 0.3,
            hardness: 1.0,
            ..Default::default()
        };
        ws.begin_stroke_with(&hit, StrokeSpec::new(Tool::Paint, brush, values(), 1.0))
            .expect("begins");
        ws.end_stroke();
        let set = &ws.project.texture_sets[0];
        let map = ws.evaluators[0].composite(set, Channel::BaseColor);
        let red = |right: bool| {
            map.iter()
                .enumerate()
                // (Texels at the border belong to either side.)
                .filter(|(i, _)| if right { i % 64 >= 34 } else { i % 64 < 32 })
                .filter(|(_, c)| c.x > 0.8 && c.y < 0.3)
                .count()
        };
        assert!(
            red(false) > 50 && red(true) == 0,
            "{} {}",
            red(false),
            red(true)
        );
        // A polygon fill of everything leaves it out too.
        let all = ws.fill_selection(hit.triangle, crate::tools::FillMode::Material);
        assert!(!all.is_empty() && all.iter().all(|&t| ws.shows_triangle(t)));
    }
}
