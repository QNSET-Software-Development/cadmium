//! UVs made for the model: put on its mesh, made anew, and what was painted and laid by the old
//! ones carried over to the new.

use crate::words::counted;
use crate::workspace::{Workspace, effective_tile_scales};
use cadmium_document::{
    Command, Layer, LayerContent, MadeUvs, MaskEffectKind, ObjectUvs, Project, Resource,
    ResourceId, ResourceKind, SharedUvs,
};
use cadmium_image_io::{RawImage, RawPixels};
use cadmium_material::Channel;
use cadmium_mesh::unwrap::{Seams, UnwrapSettings, unwrap};
use cadmium_mesh::{LayoutStats, Scene, SurfaceMesh, UvIslands, udim};
use cadmium_painting::{
    SurfaceTexture, TexelMap, TexturePlacement, TextureProjection, TextureSource, ViewSpace,
};
use glam::{Vec2, Vec3};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

/// Says how far it is (0 to 1); returns whether to go on.
pub type Told<'a> = &'a (dyn Fn(f32) -> bool + Sync);

/// What new UVs came to.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UvReport {
    /// For each material they were made for: how many islands, and how much they are stretched.
    pub made: Vec<(String, usize, f32)>,
    /// What could not be carried over to them.
    pub lost: Vec<String>,
    /// Mesh maps had been baked, for the old ones.
    pub rebake: bool,
}

impl UvReport {
    /// In a sentence.
    pub fn summary(&self) -> String {
        let islands: usize = self.made.iter().map(|m| m.1).sum();
        let stretch = self.made.iter().map(|m| m.2).fold(0.0, f32::max);
        format!(
            "{islands} UV island{}, stretched by {:.0} % at most",
            if islands == 1 { "" } else { "s" },
            stretch * 100.0
        )
    }
}

/// A mesh with the project's UVs on it, and as its file has it (if they are not the file's).
pub(crate) struct Laid {
    pub scene: Scene,
    pub file: Option<Arc<Scene>>,
}

/// Seams marked by hand, as unwrapping takes them.
pub(crate) fn seam_sides(
    scene: &Scene,
    seams: &[cadmium_document::ObjectSeams],
) -> BTreeMap<usize, BTreeSet<u32>> {
    let object = |path: &str| scene.objects.iter().position(|o| o.path == path);
    let sides = |s: &cadmium_document::ObjectSeams| s.sides.iter().copied().collect();
    let all = seams.iter();
    all.filter_map(|s| Some((object(&s.object)?, sides(s))))
        .collect()
}

/// Puts `uvs` on `scene`. Returns the objects that have other triangles than they were made for.
pub(crate) fn lay(scene: &mut Scene, uvs: &MadeUvs, uv_set: usize) -> Vec<String> {
    // (What was laid out here does not go on over the texture's edges.)
    for (k, material) in scene.materials.iter().enumerate() {
        if uvs.materials.contains_key(&material.name) {
            scene.wraps.remove(&(k as u32));
        }
    }
    uvs.objects
        .iter()
        .filter(|o| !scene.set_corner_uvs(&o.object, uv_set, &o.corners))
        .map(|o| o.object.clone())
        .collect()
}

/// Puts the UVs of `project` on its mesh as the file has it, making those that are missing: those
/// of an object that has changed since, or that never had any. Returns what to tell about it.
pub(crate) fn prepare(scene: Scene, project: &mut Project) -> Result<(Laid, Vec<String>), String> {
    let uv_set = project.mesh.uv_set as usize;
    if project.uvs.is_none() && scene.materials_without_uvs(uv_set).is_empty() {
        return Ok((Laid { scene, file: None }, Vec::new()));
    }
    let mut laid = scene.clone();
    let mut notices = Vec::new();
    let mut again: BTreeMap<u32, UnwrapSettings> = BTreeMap::new();
    let number = |name: &str| scene.materials.iter().position(|m| m.name == name);
    if let Some(uvs) = project.uvs.clone() {
        let changed = lay(&mut laid, &uvs, uv_set);
        let there: Vec<_> = scene
            .objects
            .iter()
            .filter(|o| {
                changed.contains(&o.path) || !uvs.objects.iter().any(|u| u.object == o.path)
            })
            .flat_map(|o| o.triangle_material.iter().copied())
            .collect::<BTreeSet<u32>>()
            .into_iter()
            .collect();
        for (name, settings) in &uvs.materials {
            if let Some(m) = number(name).map(|m| m as u32).filter(|m| there.contains(m)) {
                again.insert(m, *settings);
            }
        }
        if !changed.is_empty() {
            let kept = MadeUvs {
                objects: uvs
                    .objects
                    .iter()
                    .filter(|o| !changed.contains(&o.object))
                    .cloned()
                    .collect(),
                materials: uvs.materials.clone(),
            };
            project.uvs = Some(Arc::new(kept));
        }
        if !again.is_empty() {
            notices.push(
                "The mesh changed, so its UVs were made again with the same settings.".into(),
            );
        }
    }
    let bare: Vec<u32> = laid
        .materials_without_uvs(uv_set)
        .into_iter()
        .filter(|m| !again.contains_key(m))
        .collect();
    if !bare.is_empty() {
        let names: Vec<String> = bare
            .iter()
            .filter_map(|m| Some(scene.materials.get(*m as usize)?.name.clone()))
            .collect();
        notices.push(format!(
            "No UVs for {}: unwrapped automatically. Change them in UV Layout.",
            crate::workspace::some_of(&names, 4)
        ));
        // (What has UVs keeps them; the rest is cut and all of it packed.)
        let settings = UnwrapSettings {
            seams: Seams::Keep,
            flatten: false,
            ..Default::default()
        };
        let shape = |m: u32| {
            let name = &scene.materials.get(m as usize)?.name;
            let set = project.texture_sets.iter().find(|s| s.material == *name)?;
            Some(crate::workspace::shape_of(set.resolution))
        };
        again.extend(bare.into_iter().map(|m| {
            let shape = shape(m).unwrap_or(1.0);
            (m, UnwrapSettings { shape, ..settings })
        }));
    }
    if !again.is_empty() {
        laid.seams = seam_sides(&laid, &project.seams);
        let made = make(&laid, project.uvs.as_deref(), uv_set, &again, &|_| true)?;
        laid.seams.clear();
        lay(&mut laid, &made.0, uv_set);
        project.uvs = Some(Arc::new(made.0));
    }
    let file = project.uvs.is_some().then(|| Arc::new(scene));
    Ok((Laid { scene: laid, file }, notices))
}

/// What was made: UVs, and for each material how many islands and how much they are stretched.
type Made = (MadeUvs, Vec<(String, usize, f32)>);

/// Makes UVs for some materials of `scene` (which has the project's UVs on it), beside those there
/// are already.
pub(crate) fn make(
    scene: &Scene,
    before: Option<&MadeUvs>,
    uv_set: usize,
    how: &BTreeMap<u32, UnwrapSettings>,
    told: Told<'_>,
) -> Result<Made, String> {
    let mut uvs = before.cloned().unwrap_or_default();
    let mut said = Vec::new();
    let mut corners: BTreeMap<u32, Vec<[Vec2; 3]>> = BTreeMap::new();
    let total = how.len().max(1) as f32;
    for (k, (&material, settings)) in how.iter().enumerate() {
        let part = |p: f32| told((k as f32 + p) / total);
        let made = match unwrap(scene, material, uv_set, settings, &part) {
            Ok(made) => made,
            // (A material on nothing needs none.)
            Err(cadmium_mesh::unwrap::UnwrapError::Nothing) => continue,
            Err(e) => return Err(e.to_string()),
        };
        for (object, triangle, uv) in &made.corners {
            let all = corners
                .entry(*object)
                .or_insert_with(|| corner_uvs(scene, *object as usize, uv_set));
            all[*triangle as usize] = *uv;
        }
        let name = scene.materials[material as usize].name.clone();
        uvs.materials.insert(name.clone(), settings.sanitized());
        said.push((name, made.islands, made.stretch));
    }
    for (object, corners) in corners {
        let path = scene.objects[object as usize].path.clone();
        uvs.objects.retain(|o| o.object != path);
        uvs.objects.push(ObjectUvs {
            object: path,
            corners,
        });
    }
    uvs.objects.sort_by(|a, b| a.object.cmp(&b.object));
    Ok((uvs, said))
}

/// The UVs of an object's triangles, corner by corner (zero where it has none).
pub(crate) fn corner_uvs(scene: &Scene, object: usize, uv_set: usize) -> Vec<[Vec2; 3]> {
    let o = &scene.objects[object];
    let uvs = o
        .uv_sets
        .get(uv_set)
        .filter(|u| u.len() == o.positions.len());
    let at = |i: u32| {
        uvs.and_then(|u| u.get(i as usize).copied())
            .filter(|p| p.is_finite())
            .unwrap_or_default()
    };
    o.triangles.iter().map(|t| t.map(at)).collect()
}

/// How a cage is split like the paint mesh, whose vertices its UVs may have split.
#[derive(Debug, Clone, Default)]
pub(crate) struct Splitting {
    /// The file's UVs were folded into the 0-1 square.
    pub fold: bool,
    /// ... and cut at its edges before.
    pub cut: bool,
    pub uv_set: usize,
    pub uvs: Option<SharedUvs>,
    /// What the paint mesh's objects are called, in their order.
    pub paths: Vec<String>,
}

impl Splitting {
    /// Splits `cage` as the paint mesh is.
    pub fn apply(&self, cage: &mut Scene) {
        if self.fold {
            cage.fold_uvs(self.uv_set, self.cut);
        }
        let Some(uvs) = &self.uvs else { return };
        let own: Vec<String> = cage.objects.iter().map(|o| o.path.clone()).collect();
        for (path, own) in self.paths.iter().zip(own) {
            if let Some(o) = uvs.objects.iter().find(|o| &o.object == path) {
                cage.set_corner_uvs(&own, self.uv_set, &o.corners);
            }
        }
    }
}

impl Workspace {
    /// How a cage has to be split to have this mesh's vertices.
    pub(crate) fn splitting(&self) -> Splitting {
        Splitting {
            fold: self.project.mesh.fold_uvs,
            cut: self.project.mesh.cut_uvs,
            uv_set: self.project.mesh.uv_set as usize,
            uvs: self.project.uvs.clone(),
            paths: self.scene.objects.iter().map(|o| o.path.clone()).collect(),
        }
    }

    /// The mesh as its file has it.
    pub(crate) fn file_scene(&self) -> &Scene {
        self.file_scene.as_deref().unwrap_or(&self.scene)
    }

    /// The materials whose UVs were made here rather than read from the file.
    pub fn has_made_uvs(&self, set: usize) -> bool {
        self.project.uvs.as_ref().is_some_and(|u| {
            u.materials
                .contains_key(&self.project.texture_sets[set].material)
        })
    }

    /// Whether the mesh's file has UVs for Texture Set `set`.
    pub fn file_has_uvs(&self, set: usize) -> bool {
        let bare = self
            .file_scene()
            .materials_without_uvs(self.project.mesh.uv_set as usize);
        !bare.contains(&self.evaluators[set].material)
    }

    /// What Texture Set `set`'s UV layout is like. (Takes a moment for a large mesh: see
    /// [`crate::session::Session::measure_layout`].)
    pub fn layout_stats(&self, set: usize) -> LayoutStats {
        let shape = crate::workspace::shape_of(self.project.texture_sets[set].resolution);
        let material = self.evaluators[set].material;
        UvIslands::find(&self.surface).stats(&self.surface, material, shape)
    }

    /// Unwraps the Texture Sets `sets` as `settings` say, and carries over what is on them. One
    /// step to undo.
    pub fn unwrap(
        &mut self,
        sets: &[usize],
        settings: &UnwrapSettings,
        told: Told<'_>,
    ) -> Result<UvReport, String> {
        let settings = settings.sanitized();
        let how: BTreeMap<u32, UnwrapSettings> = sets
            .iter()
            .filter_map(|&s| {
                let shape =
                    crate::workspace::shape_of(self.project.texture_sets.get(s)?.resolution);
                let own = UnwrapSettings { shape, ..settings };
                Some((self.evaluators.get(s)?.material, own))
            })
            .filter(|(m, _)| *m != u32::MAX)
            .collect();
        if how.is_empty() {
            return Err("The mesh has nothing with this material.".into());
        }
        // (Carrying over and evaluating again is the last tenth.)
        let early = |p: f32| told(0.9 * p);
        let uv_set = self.project.mesh.uv_set as usize;
        let mut marked = None;
        if !self.project.seams.is_empty() {
            let mut scene = self.scene.clone();
            scene.seams = seam_sides(&scene, &self.project.seams);
            marked = Some(scene);
        }
        let (uvs, made) = make(
            marked.as_ref().unwrap_or(&self.scene),
            self.project.uvs.as_deref(),
            uv_set,
            &how,
            &early,
        )?;
        let label = if settings.flatten {
            "Unwrap"
        } else {
            "Pack UV islands"
        };
        let mut report = self.change_uvs(label, Some(uvs))?;
        report.made = made;
        Ok(report)
    }

    /// Goes back to the UVs in the mesh's file, for the Texture Sets `sets`. (What has none there
    /// keeps those made for it.)
    pub fn restore_file_uvs(&mut self, sets: &[usize]) -> Result<UvReport, String> {
        let uv_set = self.project.mesh.uv_set as usize;
        let Some(mut uvs) = self.project.uvs.as_deref().cloned() else {
            return Err("These are the original UVs.".into());
        };
        let file = self.file_scene().clone();
        let bare = file.materials_without_uvs(uv_set);
        let back: Vec<u32> = sets
            .iter()
            .filter_map(|&s| Some(self.evaluators.get(s)?.material))
            .filter(|m| !bare.contains(m))
            .collect();
        if back.is_empty() {
            return Err("The mesh file has no UVs.".into());
        }
        let named = |m: &u32| file.materials.get(*m as usize).map(|m| m.name.as_str());
        let names: Vec<&str> = back.iter().filter_map(named).collect();
        uvs.materials.retain(|m, _| !names.contains(&m.as_str()));
        for (k, object) in file.objects.iter().enumerate() {
            let Some(o) = uvs.objects.iter_mut().find(|o| o.object == object.path) else {
                continue;
            };
            let old = corner_uvs(&file, k, uv_set);
            for ((c, old), m) in o.corners.iter_mut().zip(old).zip(&object.triangle_material) {
                if back.contains(m) {
                    *c = old;
                }
            }
        }
        // Objects without anything made are the file's again.
        uvs.objects.retain(|o| {
            let object = file.objects.iter().find(|f| f.path == o.object);
            object.is_some_and(|f| {
                f.triangle_material
                    .iter()
                    .any(|m| named(m).is_some_and(|name| uvs.materials.contains_key(name)))
            })
        });
        let uvs = (!uvs.objects.is_empty()).then_some(uvs);
        self.change_uvs("Restore original UVs", uvs)
    }

    /// Gives the mesh the UVs `uvs` (the file's without), and carries over what is laid out by
    /// those it has.
    pub(crate) fn change_uvs(
        &mut self,
        label: &str,
        uvs: Option<MadeUvs>,
    ) -> Result<UvReport, String> {
        self.end_stroke();
        let uv_set = self.project.mesh.uv_set as usize;
        let mut scene = self.file_scene().clone();
        if let Some(uvs) = &uvs {
            lay(&mut scene, uvs, uv_set);
        }
        let surface = SurfaceMesh::from_scene(&scene, uv_set).map_err(|e| e.to_string())?;
        let changed = self.differing(&surface);
        if changed.is_empty() && uvs.as_ref() == self.project.uvs.as_deref() {
            return Err("The UVs would not change.".into());
        }
        let mut report = UvReport::default();
        let mut commands = Vec::new();
        for &set in &changed {
            let ts = &self.project.texture_sets[set];
            let id = ts.id;
            if ts.baked.is_some() {
                report.rebake = true;
                commands.push(Command::SetBaked {
                    set: id,
                    baked: None,
                });
            }
            if !ts.bake.imported.is_empty() {
                report.lost.push(format!(
                    "{}: the mesh maps that were baked elsewhere were for the UVs before",
                    ts.material
                ));
                commands.push(Command::SetBakeSettings {
                    set: id,
                    settings: cadmium_document::BakeSettings {
                        imported: BTreeMap::new(),
                        ..ts.bake.clone()
                    },
                });
            }
            commands.extend(ts.tile_scales.keys().map(|&tile| Command::SetTileScale {
                set: id,
                tile,
                scale: 0,
            }));
            // Many tiles may be more than a texture can hold.
            let material = self.evaluators[set].material;
            let mut resolution = ts.resolution;
            let fits = |r| crate::workspace::within_limits(surface.texture_size(material, r));
            while resolution[0].max(resolution[1]) > 256 && !fits(resolution) {
                resolution = resolution.map(|r| (r / 2).max(1));
            }
            if resolution != ts.resolution {
                report.lost.push(format!(
                    "{}: its tiles together would be too large, so each has {} now",
                    ts.material,
                    crate::workspace::size_text(resolution)
                ));
                commands.push(Command::SetResolution {
                    set: id,
                    resolution,
                });
            }
        }
        commands.push(Command::SetUvs(uvs.map(Arc::new)));
        let mut before = Vec::new();
        for &set in &changed {
            let (layers, resources) = self.carried_over(set, &surface, &mut report);
            before.extend(
                resources
                    .into_iter()
                    .map(|resource| Command::AddResource { resource }),
            );
            if let Some(layers) = layers {
                commands.push(Command::SetLayers {
                    set: self.project.texture_sets[set].id,
                    layers,
                });
            }
        }
        before.extend(commands);
        self.quick_snapshot = None;
        self.execute_whatever_is_locked(label, Command::Batch(before))?;
        Ok(report)
    }

    /// The Texture Sets whose UVs are others on `surface` (this mesh with other UVs).
    fn differing(&self, surface: &SurfaceMesh) -> Vec<usize> {
        let mut out = BTreeSet::new();
        for t in 0..self.surface.triangles.len() as u32 {
            let material = self.surface.triangle_material[t as usize] as usize;
            let Some(set) = self.material_to_set.get(material).copied().flatten() else {
                continue;
            };
            if !out.contains(&set)
                && self.surface.authored_triangle_uvs(t) != surface.authored_triangle_uvs(t)
            {
                out.insert(set);
            }
        }
        out.into_iter().collect()
    }

    /// Lays the mesh out by the project's UVs, after they changed. Returns the Texture Sets that
    /// have others now.
    pub(crate) fn lay_out_again(&mut self) -> Vec<usize> {
        let uv_set = self.project.mesh.uv_set as usize;
        let file = self
            .file_scene
            .take()
            .unwrap_or_else(|| Arc::new(self.scene.clone()));
        let mut scene = (*file).clone();
        if let Some(uvs) = &self.project.uvs {
            lay(&mut scene, uvs, uv_set);
            self.file_scene = Some(file);
        }
        let mut surface = match SurfaceMesh::from_scene(&scene, uv_set) {
            Ok(s) => s,
            Err(e) => {
                log::error!("the mesh cannot be laid out: {e}");
                return Vec::new();
            }
        };
        let changed = self.differing(&surface);
        for (set, ev) in self.project.texture_sets.iter().zip(&self.evaluators) {
            surface.set_tile_scales(ev.material, &effective_tile_scales(set));
        }
        self.diagnostics = cadmium_mesh::validate(&scene);
        self.scene = scene;
        self.replace_surface(surface);
        for &i in &changed {
            self.evaluators[i].surface_changed();
            self.forget_bake(i);
        }
        changed
    }

    /// What lies on Texture Set `set`, for the UVs of `surface`: its layers, if any of them differ,
    /// and pictures they need.
    fn carried_over(
        &mut self,
        set: usize,
        surface: &SurfaceMesh,
        report: &mut UvReport,
    ) -> (Option<Vec<Layer>>, Vec<Resource>) {
        let ts = &self.project.texture_sets[set];
        let material = self.evaluators[set].material;
        let mut layers = ts.layers.clone();
        let (old_tiles, new_tiles) = (
            tiles_of(&self.surface, material),
            tiles_of(surface, material),
        );
        let mut over = Over {
            old: self.surface.clone(),
            new: surface,
            offsets: self.object_offsets(),
            material,
            resolution: ts.resolution,
            resources: &self.project.resources,
            maps: HashMap::new(),
            done: HashMap::new(),
            added: Vec::new(),
            tiles_differ: old_tiles != new_tiles,
            tiles: new_tiles,
            next_id: self.project.next_id,
            flat: 0,
            unlimited: 0,
            untouched: 0,
        };
        over.layers(&mut layers);
        self.size_layers(set, &mut layers, surface, self.project.unit);
        let name = &ts.material;
        if over.flat > 0 {
            report.lost.push(format!(
                "{name}: {} made in the 2D view with a stencil, an image or a copying tool followed the old layout and may look different",
                counted(over.flat, "stroke")
            ));
        }
        if over.unlimited > 0 {
            report.lost.push(format!(
                "{name}: limited to UDIM tiles that are others now, and so shown everywhere: {}",
                counted(over.unlimited, "layer")
            ));
        }
        if over.untouched > 0 {
            report.lost.push(format!(
                "{name}: {} laid by the UVs could not be split over the new tiles",
                counted(over.untouched, "mask picture")
            ));
        }
        let (added, next_id) = (std::mem::take(&mut over.added), over.next_id);
        drop(over);
        self.project.next_id = next_id;
        let differ = layers != self.project.texture_sets[set].layers;
        (differ.then_some(layers), added)
    }

    #[cfg(test)]
    fn set_layer(&self, id: cadmium_document::LayerId) -> &Layer {
        self.project.texture_sets[0].layer(id).expect("a layer")
    }

    /// The first surface triangle of each object of the project's list.
    fn object_offsets(&self) -> Vec<Option<u32>> {
        let mut out = vec![None; self.project.objects.len()];
        let mut first = 0;
        for (k, o) in self.scene.objects.iter().enumerate() {
            if let Some(slot) = self.project_object(k).and_then(|p| out.get_mut(p)) {
                *slot = Some(first);
            }
            first += o.triangles.len() as u32;
        }
        out
    }
}

fn tiles_of(surface: &SurfaceMesh, material: u32) -> Vec<u32> {
    surface
        .udim_layout(material)
        .map_or(vec![udim::FIRST_TILE], |l| l.tiles.clone())
}

/// A picture for one of the new tiles.
type Moved = (u32, ResourceId);

/// Carries what lies on one Texture Set from one layout to another.
struct Over<'a> {
    old: Arc<SurfaceMesh>,
    new: &'a SurfaceMesh,
    offsets: Vec<Option<u32>>,
    material: u32,
    resolution: [u32; 2],
    resources: &'a [Resource],
    /// Which texel is where on the new layout, by the size of a tile.
    maps: HashMap<[u32; 2], TexelMap>,
    /// Pictures carried over: what they are by the old one, what they are for and the tiles they
    /// were on, for each new tile.
    done: HashMap<(ResourceId, PictureFor, Vec<u32>), Vec<Moved>>,
    added: Vec<Resource>,
    tiles: Vec<u32>,
    tiles_differ: bool,
    next_id: u64,
    /// Strokes that depended on the old layout, layers no longer limited to tiles, and mask
    /// pictures left as they were.
    flat: usize,
    unlimited: usize,
    untouched: usize,
}

/// What a picture holds, as far as it matters to moving its texels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PictureFor {
    Values,
    /// Directions in the surface's own frame, and how `x` and `y` are turned over.
    Normals(bool, bool),
}

/// Whether a picture simply covers the UV square: it was made for the layout. (One that repeats is
/// a pattern: it follows the new UVs.)
fn covers_the_square(p: &TexturePlacement) -> bool {
    let plain = TexturePlacement::default();
    p.projection == TextureProjection::Uv
        && p.size == plain.size
        && p.rotation_deg == plain.rotation_deg
        && p.offset == plain.offset
}

/// Whether a picture laid at size 1 with this stretch covers tiles of `tile` texels.
fn covers(tile: [u32; 2], picture: (u32, u32), stretch: f32) -> bool {
    (stretch / cadmium_painting::covering_stretch(tile, picture) - 1.0).abs() < 0.01
}

/// Lets the images that cover tiles of `from` texels cover those of `to` texels. (Patterns that
/// repeat keep their proportions; so do built-in pictures.)
fn keep_covering(
    layers: &mut [Layer],
    from: [u32; 2],
    to: [u32; 2],
    size_of: &dyn Fn(ResourceId) -> Option<(u32, u32)>,
) {
    let fit = |p: &mut TexturePlacement, pictures: &mut dyn Iterator<Item = &SurfaceTexture>| {
        if !covers_the_square(p) {
            return;
        }
        let mut pictures = pictures;
        let size = (&mut pictures).find_map(|t| match t.source {
            TextureSource::Image(id) => size_of(id),
            _ => None,
        });
        if let Some(size) = size.filter(|s| covers(from, *s, p.stretch)) {
            p.stretch = cadmium_painting::covering_stretch(to, size);
        }
    };
    for l in layers {
        for e in l.mask.iter_mut().flat_map(|m| &mut m.effects) {
            if let MaskEffectKind::Texture {
                texture, placement, ..
            } = &mut e.kind
            {
                fit(placement, &mut std::iter::once(&*texture));
            }
        }
        match &mut l.content {
            LayerContent::Fill {
                textures: Some(t), ..
            } => {
                let t = &mut **t;
                fit(&mut t.placement, &mut t.channels.values().chain(&t.shape));
            }
            LayerContent::Group { children } => keep_covering(children, from, to, size_of),
            _ => {}
        }
    }
}

impl Workspace {
    /// Gives Texture Set `set` another resolution (per tile). When its shape changes, images that
    /// cover the texture go on covering it.
    pub fn change_resolution(&mut self, set: usize, resolution: [u32; 2]) -> Result<(), String> {
        let ts = self
            .project
            .texture_sets
            .get(set)
            .ok_or("There is no such Texture Set.")?;
        let change = Command::SetResolution {
            set: ts.id,
            resolution,
        };
        let mut layers = ts.layers.clone();
        if crate::workspace::shape_of(ts.resolution) != crate::workspace::shape_of(resolution) {
            keep_covering(&mut layers, ts.resolution, resolution, &|id| {
                let r = self.project.resources.iter().find(|r| r.id == id)?;
                cadmium_image_io::image_size(&r.data).ok()
            });
        }
        if layers == ts.layers {
            return self.execute("Change resolution", change);
        }
        let layers = Command::SetLayers { set: ts.id, layers };
        self.execute_whatever_is_locked("Change resolution", Command::Batch(vec![change, layers]))
    }
}

impl Over<'_> {
    fn layers(&mut self, layers: &mut [Layer]) {
        for l in layers {
            self.layer(l);
        }
    }

    fn layer(&mut self, l: &mut Layer) {
        for e in l.mask.iter_mut().flat_map(|m| &mut m.effects) {
            match &mut e.kind {
                MaskEffectKind::Paint { strokes } => {
                    strokes.iter_mut().for_each(|s| self.stroke(s));
                }
                MaskEffectKind::Texture {
                    texture, placement, ..
                } if covers_the_square(placement) => {
                    let Some(new) =
                        self.picture(texture, placement.stretch, PictureFor::Values, &|_| true)
                    else {
                        continue;
                    };
                    match new[..] {
                        [(_, id)] => texture.source = TextureSource::Image(id),
                        _ => self.untouched += 1,
                    }
                }
                _ => {}
            }
        }
        let limit = l.parts.clone().filter(|p| !p.tiles.is_empty());
        let on = |t: u32| limit.as_ref().is_none_or(|p| p.on_tile(t));
        let mut split = None;
        // Whether what the layer shows is limited by its pictures from here on.
        let mut limited = false;
        match &mut l.content {
            LayerContent::Paint { strokes } => strokes.iter_mut().for_each(|s| self.stroke(s)),
            LayerContent::Group { children } => self.layers(children),
            LayerContent::Fill {
                values,
                textures: Some(t),
            } if covers_the_square(&t.placement) && t.warp.is_none() => {
                let mut new: BTreeMap<u32, cadmium_document::FillTextures> = self
                    .tiles
                    .iter()
                    .map(|&tile| (tile, (**t).clone()))
                    .collect();
                let mut some = false;
                let stretch = t.placement.stretch;
                let mut put = |over: &mut Self,
                               texture: &SurfaceTexture,
                               what: PictureFor,
                               set: &dyn Fn(&mut cadmium_document::FillTextures, ResourceId)| {
                    for (tile, id) in over.picture(texture, stretch, what, &on).unwrap_or_default() {
                        if let Some(t) = new.get_mut(&tile) {
                            set(t, id);
                            some = true;
                        }
                    }
                };
                for (&c, texture) in &t.channels {
                    let what = if c == Channel::Normal {
                        PictureFor::Normals(texture.high[0] < 0.0, texture.high[1] < 0.0)
                    } else {
                        PictureFor::Values
                    };
                    put(self, texture, what, &|t, id| {
                        if let Some(x) = t.channels.get_mut(&c) {
                            x.source = TextureSource::Image(id);
                        }
                    });
                }
                if let Some(shape) = &t.shape {
                    put(self, shape, PictureFor::Values, &|t, id| {
                        if let Some(x) = &mut t.shape {
                            x.source = TextureSource::Image(id);
                        }
                    });
                }
                limited = some && values.is_empty();
                if some && self.tiles.len() == 1 && self.tiles[0] == udim::FIRST_TILE {
                    if let Some((_, only)) = new.into_iter().next() {
                        **t = only;
                    }
                } else if some {
                    split = Some((values.clone(), new));
                }
            }
            _ => {}
        }
        if self.tiles_differ
            && let Some(parts) = &mut l.parts
            && !parts.tiles.is_empty()
        {
            parts.tiles.clear();
            self.unlimited += usize::from(!limited);
            if parts.is_empty() {
                l.parts = None;
            }
        }
        // A picture for each tile: a fill on each of them, together where the one was.
        if let Some((values, new)) = split {
            let children = new
                .into_iter()
                .map(|(tile, textures)| {
                    self.next_id += 1;
                    let id = cadmium_document::LayerId(self.next_id - 1);
                    let mut fill = Layer::fill(id, &tile.to_string(), values.clone());
                    fill.content = LayerContent::Fill {
                        values: values.clone(),
                        textures: Some(Box::new(textures)),
                    };
                    fill.parts = Some(cadmium_document::LayerParts {
                        only: true,
                        tiles: [tile].into(),
                        ..Default::default()
                    });
                    fill
                })
                .collect();
            l.content = LayerContent::Group { children };
        }
    }

    /// The surface triangle a stroke's point is on.
    fn triangle(&self, at: &cadmium_painting::SurfaceRef) -> Option<u32> {
        let t = (*self.offsets.get(at.object as usize)?)? + at.triangle;
        (self.new.triangle_material.get(t as usize) == Some(&self.material)).then_some(t)
    }

    /// A stroke lies in space: only what it says of the layout is moved.
    fn stroke(&mut self, s: &mut cadmium_painting::Stroke) {
        let mut scale = None;
        for sample in &mut s.samples {
            let Some((t, at)) = sample
                .surface
                .and_then(|at| Some((self.triangle(&at)?, at.barycentric)))
            else {
                continue;
            };
            if let Some(uv) = &mut sample.uv {
                let [a, b, c] = self.new.triangle_uvs(t);
                *uv = (a * at[0] + b * at[1] + c * at[2]).to_array();
                scale.get_or_insert_with(|| {
                    let [w, h] = self.new.texture_size(self.material, self.resolution);
                    let aspect = w as f32 / h.max(1) as f32;
                    (crate::tools::uv_scale(self.new, t, aspect), aspect)
                });
            }
            if let Some(tangent) = &mut sample.tangent {
                *tangent = crate::tools::uv_tangent(self.new, t).to_array();
            }
        }
        if let Some(view) = s.view.as_mut().filter(|v| v.space == ViewSpace::Uv) {
            if let Some((scale, aspect)) = scale {
                (view.uv_scale, view.aspect) = (scale, aspect);
            }
            let plain = matches!(
                s.tool,
                cadmium_painting::Tool::Paint | cadmium_painting::Tool::Erase
            );
            if !plain || s.options.stencil.is_some() || s.options.projection.is_some() {
                self.flat += 1;
            }
        }
        if let Some(id) = s.options.mask
            && let Some(new) = self.whole(id)
        {
            s.options.mask = Some(new);
        }
    }

    /// The picture `texture` for each new tile (`None`: it is not one that lies on the layout).
    fn picture(
        &mut self,
        texture: &SurfaceTexture,
        stretch: f32,
        what: PictureFor,
        on: &dyn Fn(u32) -> bool,
    ) -> Option<Vec<(u32, ResourceId)>> {
        let TextureSource::Image(id) = texture.source else {
            return None;
        };
        let on: Vec<u32> = tiles_of(&self.old, self.material)
            .into_iter()
            .filter(|&t| on(t))
            .collect();
        let key = (id, what, on);
        if let Some(done) = self.done.get(&key) {
            return Some(done.clone());
        }
        let resources = self.resources;
        let resource = resources.iter().find(|r| r.id == id)?;
        let size = cadmium_image_io::image_size(&resource.data).ok()?;
        if !covers(self.resolution, size, stretch) {
            return None;
        }
        let image = read(&resource.data)?;
        let side = [image.width, image.height];
        let cells = self.cells(side);
        self.map(side);
        let map = &self.maps[&side];
        let whole = tiles_of(&self.old, self.material).len() == key.2.len();
        // (Where it did not show there is nothing now: that takes an alpha.)
        let source = Pixels::new(&image, !whole);
        let moved = self.moved(map, &source, what, |old_tile, uv| {
            let at = uv - udim::tile_origin(old_tile);
            key.2.contains(&old_tile).then_some(at)
        });
        let stride = map.width();
        let mut out = Vec::new();
        for (tile, [x, y, w, h]) in cells {
            let part = moved.part(stride, [x, y, w, h]);
            let data = cadmium_image_io::encode_png_raw(&part).ok()?;
            let name = if self.tiles.len() > 1 {
                format!("{} {tile}", resource.name)
            } else {
                resource.name.clone()
            };
            out.push((tile, self.add(&name, data)));
        }
        self.done.insert(key, out.clone());
        Some(out)
    }

    /// An image as large as the whole texture (a quick mask's), for the new layout.
    fn whole(&mut self, id: ResourceId) -> Option<ResourceId> {
        let key = (id, PictureFor::Values, Vec::new());
        if let Some(done) = self.done.get(&key) {
            return done.first().map(|d| d.1);
        }
        let resources = self.resources;
        let resource = resources.iter().find(|r| r.id == id)?;
        let image = read(&resource.data)?;
        let side = self.resolution;
        self.map(side);
        let source = Pixels::new(&image, false);
        let old = self.old.clone();
        let map = &self.maps[&side];
        let moved = self.moved_by(map, &source, PictureFor::Values, |t, w| {
            let [a, b, c] = old.triangle_uvs(t);
            Some(a * w.x + b * w.y + c * w.z)
        });
        let part = moved.part(map.width(), [0, 0, map.width(), map.height()]);
        let data = cadmium_image_io::encode_png_raw(&part).ok()?;
        let new = self.add(&resource.name, data);
        self.done.insert(key, vec![(udim::FIRST_TILE, new)]);
        Some(new)
    }

    fn add(&mut self, name: &str, data: Vec<u8>) -> ResourceId {
        let resource = Resource::new(name, ResourceKind::Image, data);
        let id = resource.id;
        let there = |r: &Resource| r.id == id;
        if !self.resources.iter().any(there) && !self.added.iter().any(there) {
            self.added.push(resource);
        }
        id
    }

    /// Where the new tiles lie in their texture, a tile being `side` large.
    fn cells(&self, side: [u32; 2]) -> Vec<(u32, [u32; 4])> {
        let Some(layout) = self.new.udim_layout(self.material) else {
            return vec![(udim::FIRST_TILE, [0, 0, side[0], side[1]])];
        };
        let size = layout.texture_size(side);
        let whole = Vec2::new(size[0] as f32, size[1] as f32);
        layout
            .tiles
            .iter()
            .map(|&t| {
                let o = udim::tile_origin(t);
                let a = (layout.to_atlas(t, o) * whole).round().as_uvec2();
                let b = (layout.to_atlas(t, o + Vec2::ONE) * whole)
                    .round()
                    .as_uvec2();
                (t, [a.x, a.y, b.x - a.x, b.y - a.y])
            })
            .collect()
    }

    fn map(&mut self, side: [u32; 2]) {
        let (new, material) = (self.new, self.material);
        self.maps.entry(side).or_insert_with(|| {
            let [w, h] = new.texture_size(material, side);
            TexelMap::build(
                new,
                material,
                w,
                h,
                cadmium_compositor::DEFAULT_GUTTER_TEXELS,
            )
        });
    }

    /// `source` read at each texel of the new layout: `at` says where, by the UDIM tile and the
    /// UVs it had.
    fn moved(
        &self,
        map: &TexelMap,
        source: &Pixels,
        what: PictureFor,
        at: impl Fn(u32, Vec2) -> Option<Vec2> + Sync,
    ) -> Pixels {
        let old = &self.old;
        self.moved_by(map, source, what, |t, w| {
            let [a, b, c] = old.authored_triangle_uvs(t);
            at(old.triangle_tile[t as usize], a * w.x + b * w.y + c * w.z)
        })
    }

    fn moved_by(
        &self,
        map: &TexelMap,
        source: &Pixels,
        what: PictureFor,
        at: impl Fn(u32, Vec3) -> Option<Vec2> + Sync,
    ) -> Pixels {
        let mut out = Pixels {
            width: map.width(),
            height: map.height(),
            ..source.empty()
        };
        let n = source.components;
        out.values = vec![0.0; map.texel_count() * n];
        let mut known = vec![false; map.texel_count()];
        let turns = |t: u32| match what {
            PictureFor::Normals(x, y) if n >= 3 => Some(turn_of(&self.old, self.new, t, x, y)),
            _ => None,
        };
        // (Triangles side by side on several threads, then their texels written.)
        let count = map.triangle_count() as u32;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8)) as u32;
        let step = count.div_ceil(threads).max(1);
        let parts: Vec<Vec<(u32, [f32; 4])>> = std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..threads)
                .map(|k| {
                    let (at, turns) = (&at, &turns);
                    scope.spawn(move || {
                        let mut out = Vec::new();
                        for t in k * step..((k + 1) * step).min(count) {
                            let samples = map.samples_of(t);
                            if samples.is_empty() {
                                continue;
                            }
                            let [a, b, c] = self.new.triangle_positions(t);
                            let turn = turns(t);
                            for s in samples {
                                let w = crate::tools::barycentric(s.position, a, b, c);
                                let Some(uv) = at(t, w) else { continue };
                                let mut v = source.read(uv);
                                if let Some([x, y]) = turn {
                                    let p = Vec2::new(v[0], v[1]) * 2.0 - Vec2::ONE;
                                    v[0] = (x.dot(p) * 0.5 + 0.5).clamp(0.0, 1.0);
                                    v[1] = (y.dot(p) * 0.5 + 0.5).clamp(0.0, 1.0);
                                }
                                out.push((s.texel, v));
                            }
                        }
                        out
                    })
                })
                .collect();
            jobs.into_iter().flat_map(|j| j.join()).collect()
        });
        for (texel, v) in parts.into_iter().flatten() {
            let i = texel as usize;
            // (The first triangle on a texel has it, as when it is composited.)
            if !std::mem::replace(&mut known[i], true) {
                out.values[i * n..(i + 1) * n].copy_from_slice(&v[..n]);
            }
        }
        // Around the islands: what they have on average, for smaller copies of the picture.
        if !source.has_alpha() {
            let mut sum = [0.0f64; 4];
            let count = known.iter().filter(|k| **k).count().max(1) as f64;
            for (i, _) in known.iter().enumerate().filter(|(_, k)| **k) {
                (0..n).for_each(|k| sum[k] += f64::from(out.values[i * n + k]));
            }
            for (i, _) in known.iter().enumerate().filter(|(_, k)| !**k) {
                (0..n).for_each(|k| out.values[i * n + k] = (sum[k] / count) as f32);
            }
        }
        out
    }
}

/// How directions in triangle `t`'s old frame read in its new one: the rows of a matrix. `x` and
/// `y`: whether the picture has them turned over.
fn turn_of(old: &SurfaceMesh, new: &SurfaceMesh, t: u32, x: bool, y: bool) -> [Vec2; 2] {
    let frame = |s: &SurfaceMesh| {
        let u = crate::tools::uv_tangent(s, t);
        let n = s.face_normal(t);
        // (Up in the picture: against v, which points down.)
        let up = n.cross(u);
        let side = cadmium_mesh::uv_raster::signed_area2(s.triangle_uvs(t));
        (u, if side > 0.0 { -up } else { up })
    };
    let ((a, b), (c, d)) = (frame(old), frame(new));
    if a == Vec3::ZERO || c == Vec3::ZERO {
        return [Vec2::X, Vec2::Y];
    }
    let flip = Vec2::new(if x { -1.0 } else { 1.0 }, if y { -1.0 } else { 1.0 });
    [
        Vec2::new(c.dot(a), c.dot(b)) * flip * flip.x,
        Vec2::new(d.dot(a), d.dot(b)) * flip * flip.y,
    ]
}

/// A picture's file as pixels, as exactly as it is there.
fn read(data: &[u8]) -> Option<RawImage> {
    if let Ok(image) = cadmium_image_io::decode_png_raw(data) {
        return Some(image);
    }
    let image = cadmium_image_io::decode_image(data).ok()?;
    Some(RawImage {
        width: image.width,
        height: image.height,
        components: 4,
        pixels: RawPixels::U8(image.rgba),
    })
}

/// A picture to read between its pixels.
struct Pixels {
    width: u32,
    height: u32,
    components: usize,
    deep: bool,
    /// 0 to 1.
    values: Vec<f32>,
}

impl Pixels {
    fn new(image: &RawImage, alpha: bool) -> Pixels {
        let mut values: Vec<f32> = match &image.pixels {
            RawPixels::U8(v) => v.iter().map(|v| f32::from(*v) / 255.0).collect(),
            RawPixels::U16(v) => v.iter().map(|v| f32::from(*v) / 65535.0).collect(),
        };
        let mut components = image.components as usize;
        if alpha && matches!(components, 1 | 3) {
            values = values
                .chunks_exact(components)
                .flat_map(|p| p.iter().copied().chain([1.0]))
                .collect();
            components += 1;
        }
        Pixels {
            width: image.width,
            height: image.height,
            components,
            deep: matches!(image.pixels, RawPixels::U16(_)),
            values,
        }
    }

    fn empty(&self) -> Pixels {
        Pixels {
            values: Vec::new(),
            ..*self
        }
    }

    fn has_alpha(&self) -> bool {
        matches!(self.components, 2 | 4)
    }

    /// The picture at `uv` (it repeats), from the four pixels around it, each by its alpha.
    fn read(&self, uv: Vec2) -> [f32; 4] {
        let (w, h) = (self.width as i64, self.height as i64);
        let p = uv * Vec2::new(w as f32, h as f32) - Vec2::splat(0.5);
        let f = p - p.floor();
        let (x, y) = (p.x.floor() as i64, p.y.floor() as i64);
        let n = self.components;
        let mut out = [0.0; 4];
        let mut solid = 0.0;
        for (dx, dy, share) in [
            (0, 0, (1.0 - f.x) * (1.0 - f.y)),
            (1, 0, f.x * (1.0 - f.y)),
            (0, 1, (1.0 - f.x) * f.y),
            (1, 1, f.x * f.y),
        ] {
            let (x, y) = ((x + dx).rem_euclid(w), (y + dy).rem_euclid(h));
            let v = &self.values[(y * w + x) as usize * n..][..n];
            let alpha = if self.has_alpha() { v[n - 1] } else { 1.0 };
            let colors = if self.has_alpha() { n - 1 } else { n };
            for k in 0..colors {
                out[k] += v[k] * share * alpha;
            }
            solid += share * alpha;
        }
        if self.has_alpha() {
            if solid > 0.0 {
                out[..n - 1].iter_mut().for_each(|v| *v /= solid);
            }
            out[n - 1] = solid;
        }
        out
    }

    /// A rectangle `[x, y, width, height]` of it, `stride` being its width.
    fn part(&self, stride: u32, [x, y, w, h]: [u32; 4]) -> RawImage {
        let n = self.components;
        let rows = (y..y + h).flat_map(|row| {
            let at = (row * stride + x) as usize * n;
            self.values[at..at + w as usize * n].iter().copied()
        });
        let pixels = if self.deep {
            RawPixels::U16(rows.map(|v| (v * 65535.0 + 0.5) as u16).collect())
        } else {
            RawPixels::U8(rows.map(|v| (v * 255.0 + 0.5) as u8).collect())
        };
        RawImage {
            width: w,
            height: h,
            components: n as u8,
            pixels,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::StrokeSpec;
    use crate::workspace::Hit;
    use cadmium_document::{FillTextures, LayerId, LayerParts};
    use cadmium_painting::{BrushParams, ChannelValues, Tool};

    fn cube() -> Workspace {
        Workspace::new_project("fixture:cube", 256).expect("workspace")
    }

    /// Paints a blob in the middle of each side of the cube that is in Texture Set 0.
    fn paint(ws: &mut Workspace, color: [f32; 4]) {
        for (k, dir) in [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z]
            .into_iter()
            .enumerate()
        {
            let side = dir.cross(Vec3::Y) * (0.1 * k as f32 - 0.1);
            let hit = ws.pick(dir * 4.0 + side, -dir).expect("on the model");
            assert_eq!(hit.set, Some(0));
            let brush = BrushParams {
                radius: 0.2,
                hardness: 1.0,
                ..Default::default()
            };
            let values = ChannelValues::from([(Channel::BaseColor, color)]);
            ws.begin_stroke_with(&hit, StrokeSpec::new(Tool::Paint, brush, values, 1.0))
                .expect("begins");
            ws.end_stroke();
        }
    }

    /// Points all over Texture Set 0's surface, away from the edges of its triangles.
    fn points(ws: &Workspace) -> Vec<Hit> {
        let s = &ws.surface;
        (0..s.triangles.len() as u32)
            .filter(|&t| ws.material_to_set[s.triangle_material[t as usize] as usize] == Some(0))
            .map(|t| {
                let w = Vec3::new(0.4, 0.35, 0.25);
                let n = s.face_normal(t);
                ws.hit_at(t, w, s.interpolate_position(t, w), n, -n)
            })
            .collect()
    }

    fn colors(ws: &Workspace) -> Vec<Vec3> {
        points(ws)
            .iter()
            .map(|h| Vec3::from(ws.sample_material(h).expect("a colour").base_color))
            .collect()
    }

    /// The share of the points that have another colour.
    fn apart(a: &[Vec3], b: &[Vec3]) -> f32 {
        assert_eq!(a.len(), b.len());
        let other = |(a, b): &(&Vec3, &Vec3)| (**a - **b).abs().max_element() > 0.1;
        a.iter().zip(b).filter(other).count() as f32 / a.len() as f32
    }

    fn go(ws: &mut Workspace, settings: UnwrapSettings) -> UvReport {
        ws.unwrap(&[0], &settings, &|_| true).expect("unwrapped")
    }

    #[test]
    fn paint_stays_on_the_model_when_it_is_unwrapped_and_undo_takes_it_back() {
        let mut ws = cube();
        paint(&mut ws, [1.0, 0.0, 0.0, 1.0]);
        let (before, file) = (colors(&ws), ws.surface.clone());
        let map = ws.evaluators[0].composite(ws.stack(0), Channel::BaseColor);
        let generation = ws.evaluators[0].map_generation();
        assert!(!ws.has_made_uvs(0) && ws.file_has_uvs(0));
        ws.take_surface_changed();

        let report = go(&mut ws, UnwrapSettings::default());
        assert_eq!(report.made.len(), 1);
        assert_eq!((report.made[0].0.as_str(), report.made[0].1), ("Side", 4));
        assert!(report.lost.is_empty() && !report.rebake, "{report:?}");
        assert!(ws.has_made_uvs(0) && !ws.has_made_uvs(1) && ws.take_surface_changed());
        assert!(
            ws.evaluators[0].map_generation() > generation,
            "the card notices"
        );
        assert_eq!(ws.layout_stats(0).islands, 4);
        assert!(apart(&before, &colors(&ws)) < 0.02);
        let other = ws.evaluators[0].composite(ws.stack(0), Channel::BaseColor);
        assert_ne!(map, other, "laid out in another way");
        // The other Texture Set is as it was.
        let caps = |s: &SurfaceMesh| -> Vec<[Vec2; 3]> {
            (0..s.triangles.len() as u32)
                .filter(|&t| s.triangle_material[t as usize] == 1)
                .map(|t| s.triangle_uvs(t))
                .collect()
        };
        assert_eq!(caps(&file), caps(&ws.surface));

        ws.undo().expect("undone");
        assert_eq!(
            ws.evaluators[0].composite(ws.stack(0), Channel::BaseColor),
            map
        );
        assert!(!ws.has_made_uvs(0) && ws.file_scene.is_none());
        ws.redo().expect("again");
        assert_eq!(
            ws.evaluators[0].composite(ws.stack(0), Channel::BaseColor),
            other
        );
        // Back to the file's, as a step of its own.
        ws.restore_file_uvs(&[0]).expect("restored");
        assert_eq!(
            ws.evaluators[0].composite(ws.stack(0), Channel::BaseColor),
            map
        );
        assert!(ws.project.uvs.is_none());
        assert!(ws.restore_file_uvs(&[0]).is_err(), "they are the file's");
        // Told to stop, nothing changes.
        let stopped = ws.unwrap(&[0], &UnwrapSettings::default(), &|_| false);
        assert!(stopped.is_err() && ws.project.uvs.is_none());
    }

    #[test]
    fn a_mesh_without_uvs_gets_some_and_keeps_them_in_the_project() {
        let dir = tempfile::tempdir().expect("dir");
        let mesh = dir.path().join("bare.obj");
        std::fs::write(
            &mesh,
            "o Box\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\nusemtl M\nf 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n",
        )
        .expect("written");
        let mut ws = Workspace::new_project(&mesh.to_string_lossy(), 128).expect("workspace");
        assert!(
            ws.notices.iter().any(|n| n.contains("No UVs for")),
            "{:?}",
            ws.notices
        );
        assert!(!ws.file_has_uvs(0) && ws.has_made_uvs(0));
        let stats = ws.layout_stats(0);
        assert!(stats.islands == 6 && stats.overlapping == 0.0, "{stats:?}");
        assert!(
            ws.restore_file_uvs(&[0]).is_err(),
            "there are none to go back to"
        );
        let file = dir.path().join("bare.cdproj");
        ws.save(Some(&file)).expect("saved");
        let (again, warnings) = Workspace::open_project(&file).expect("opened");
        assert!(
            warnings.is_empty() && again.notices.is_empty(),
            "{:?}",
            again.notices
        );
        assert_eq!(again.surface.uvs, ws.surface.uvs);
        assert_eq!(again.project.uvs, ws.project.uvs);

        // The mesh it is painted on comes back with another shape, then with other triangles.
        let text = std::fs::read_to_string(&mesh).expect("read");
        let taller = dir.path().join("taller.obj");
        std::fs::write(&taller, text.replace("v 0 1 1", "v 0 1.5 1")).expect("written");
        let revised = ws.with_mesh(&taller).expect("replaced");
        assert_eq!(
            revised.surface.uvs, ws.surface.uvs,
            "the same triangles keep theirs"
        );
        let open = dir.path().join("open.obj");
        std::fs::write(&open, text.replace("f 4 1 5 8\n", "")).expect("written");
        let revised = ws.with_mesh(&open).expect("replaced");
        assert_eq!(revised.layout_stats(0).islands, 5);
        assert!(
            revised.notices.iter().any(|n| n.contains("made again")),
            "{:?}",
            revised.notices
        );
    }

    /// A picture that shows where it is: red across, green up.
    fn chart(side: u32) -> RawImage {
        let px = |i: u32| {
            let (x, y) = (i % side, i / side);
            [
                (x * 255 / (side - 1)) as u8,
                255 - (y * 255 / (side - 1)) as u8,
                40,
            ]
        };
        RawImage {
            width: side,
            height: side,
            components: 3,
            pixels: RawPixels::U8((0..side * side).flat_map(px).collect()),
        }
    }

    /// A fill layer with `image` in `channel`, laid by the UVs.
    fn laid(ws: &mut Workspace, image: &RawImage, channel: Channel) -> LayerId {
        let data = cadmium_image_io::encode_png_raw(image).expect("encoded");
        let resource = Resource::new("chart", ResourceKind::Image, data);
        let mut textures = FillTextures::default();
        let texture = SurfaceTexture::new(TextureSource::Image(resource.id));
        textures.channels.insert(channel, texture);
        let id = ws.new_id();
        let mut layer = Layer::fill(id, "Chart", Default::default());
        layer.content = LayerContent::Fill {
            values: Default::default(),
            textures: Some(Box::new(textures)),
        };
        let set = ws.project.texture_sets[0].id;
        ws.execute(
            "Chart",
            Command::Batch(vec![
                Command::AddResource { resource },
                Command::InsertLayer {
                    set,
                    parent: None,
                    index: 0,
                    layer,
                },
            ]),
        )
        .expect("added");
        id
    }

    #[test]
    fn pictures_laid_by_the_uvs_stay_where_they_are_on_the_model() {
        let mut ws = cube();
        let layer = laid(&mut ws, &chart(256), Channel::BaseColor);
        // A pattern that repeats is no picture of the layout: it follows the new one.
        let pattern = laid(&mut ws, &chart(16), Channel::Emissive);
        let set = ws.project.texture_sets[0].id;
        let mut content = ws.set_layer(pattern).content.clone();
        let LayerContent::Fill {
            textures: Some(t), ..
        } = &mut content
        else {
            panic!("a fill");
        };
        t.placement.size = 0.25;
        ws.execute(
            "Repeat",
            Command::SetLayerContent {
                set,
                layer: pattern,
                content,
            },
        )
        .expect("set");
        let mut props = ws.set_layer(layer).props.clone();
        props.locked = true;
        ws.execute("Lock", Command::SetLayerProps { set, layer, props })
            .expect("locked");
        let before = colors(&ws);
        let resources = ws.project.resources.len();
        go(&mut ws, UnwrapSettings::default());
        let after = colors(&ws);
        for (a, b) in before.iter().zip(&after) {
            assert!((*a - *b).abs().max_element() < 0.03, "{a} {b}");
        }
        assert_eq!(ws.project.resources.len(), resources + 1);
        let source = |ws: &Workspace, id, c| match &ws.set_layer(id).content {
            LayerContent::Fill {
                textures: Some(t), ..
            } => t.channels[&c].source,
            _ => panic!("a fill"),
        };
        assert_eq!(
            source(&ws, pattern, Channel::Emissive),
            TextureSource::Image(ws.project.resources[1].id)
        );
        ws.undo();
        assert_eq!(colors(&ws), before);
        assert_eq!(ws.project.resources.len(), resources);
    }

    #[test]
    fn pictures_and_paint_stay_when_a_textures_shape_changes() {
        let mut ws = cube();
        laid(&mut ws, &chart(256), Channel::BaseColor);
        paint(&mut ws, [0.0, 0.0, 1.0, 1.0]);
        let before = colors(&ws);
        ws.change_resolution(0, [512, 128]).expect("changed");
        assert_eq!(ws.texture_aspect(0), 4.0);
        assert!(apart(&before, &colors(&ws)) < 0.03);
        // New UVs are made for the shape: a texel is as large both ways.
        let settings = UnwrapSettings {
            seams: Seams::HardSurface,
            ..Default::default()
        };
        go(&mut ws, settings);
        assert!(apart(&before, &colors(&ws)) < 0.06);
        let stats = ws.layout_stats(0);
        assert!(
            stats.stretch < 0.02 && stats.overlapping == 0.0,
            "{stats:?}"
        );
        assert_eq!(ws.project.uvs.as_ref().expect("made").materials.len(), 1);
        ws.undo();
        ws.undo();
        assert_eq!(ws.project.texture_sets[0].resolution, [256, 256]);
        assert_eq!(colors(&ws), before);
    }

    #[test]
    fn pictures_are_split_over_tiles_and_put_together_again() {
        let mut ws = cube();
        let layer = laid(&mut ws, &chart(256), Channel::BaseColor);
        paint(&mut ws, [0.0, 0.0, 1.0, 1.0]);
        let before = colors(&ws);
        let tiles = UnwrapSettings {
            tiles: 4,
            ..Default::default()
        };
        go(&mut ws, tiles);
        assert_eq!(ws.udim_layout(0).map(|l| l.tiles.len()), Some(4));
        let LayerContent::Group { children } = &ws.set_layer(layer).content else {
            panic!("a picture for each tile");
        };
        assert_eq!(children.len(), 4);
        assert!(children.iter().all(|c| c.parts.is_some()));
        assert!(apart(&before, &colors(&ws)) < 0.03);
        // On one tile again each of them is only where it was.
        let report = go(&mut ws, UnwrapSettings::default());
        assert!(report.lost.is_empty(), "{report:?}");
        assert!(ws.udim_layout(0).is_none());
        assert!(apart(&before, &colors(&ws)) < 0.03);
        // A layer that was limited to a tile without a picture is everywhere, and that is said.
        go(&mut ws, tiles);
        let set = ws.project.texture_sets[0].id;
        let paint = ws.project.texture_sets[0].layers.last().expect("there").id;
        ws.execute(
            "Limit",
            Command::SetLayerParts {
                set,
                layer: paint,
                parts: Some(LayerParts {
                    only: true,
                    tiles: [1002].into(),
                    ..Default::default()
                }),
            },
        )
        .expect("limited");
        let report = go(&mut ws, UnwrapSettings::default());
        assert_eq!(report.lost.len(), 1, "{report:?}");
        assert!(ws.set_layer(paint).parts.is_none());
    }

    #[test]
    fn normal_maps_turn_with_the_layout() {
        let mut ws = cube();
        // Leaning towards the picture's right everywhere.
        let image = RawImage {
            width: 64,
            height: 64,
            components: 3,
            pixels: RawPixels::U8([204u8, 128, 230].repeat(64 * 64)),
        };
        laid(&mut ws, &image, Channel::Normal);
        let world = |ws: &Workspace| -> Vec<Vec3> {
            let map = ws.evaluators[0].composite(ws.stack(0), Channel::Normal);
            let size = Vec2::new(
                ws.evaluators[0].map().width() as f32,
                ws.evaluators[0].map().height() as f32,
            );
            points(ws)
                .iter()
                .map(|h| {
                    let uv = ws.surface.interpolate_uv(h.triangle, h.barycentric) * size;
                    let n = map[(uv.y as u32 * size.x as u32 + uv.x as u32) as usize];
                    let t = ws.surface.tangents[h.triangle as usize][0];
                    let side = h.normal.cross(t.truncate()) * t.w;
                    t.truncate() * n.x + side * n.y + h.normal * n.z
                })
                .collect()
        };
        let before = world(&ws);
        assert!(before.iter().all(|n| (n.length() - 1.0).abs() < 0.1));
        // Lying on its side, a direction is another one in the picture, and the same on the model.
        for facing in cadmium_mesh::unwrap::Facing::ALL {
            let settings = UnwrapSettings {
                facing,
                ..Default::default()
            };
            go(&mut ws, settings);
            for (a, b) in before.iter().zip(world(&ws)) {
                assert!(a.distance(b) < 0.08, "{facing:?}: {a} {b}");
            }
            ws.undo();
        }
    }

    #[test]
    fn bakes_are_dropped_and_a_cage_still_fits() {
        let mut ws = cube();
        let progress = cadmium_baking::Progress::default();
        ws.bake_all(&progress).expect("baked");
        let baked = ws.project.texture_sets[0].baked.clone();
        assert!(baked.is_some() && ws.evaluators[0].baked().is_some());
        let report = go(&mut ws, UnwrapSettings::default());
        assert!(report.rebake && ws.project.texture_sets[0].baked.is_none());
        assert!(ws.evaluators[0].baked().is_none() && ws.evaluators[1].baked().is_some());
        let cage = crate::workspace::read_cage(
            std::path::Path::new("fixture:cube"),
            &ws.splitting(),
            &ws.surface,
        )
        .expect("the same vertices");
        assert_eq!(cage.len(), ws.surface.positions.len());
        ws.undo();
        assert_eq!(ws.project.texture_sets[0].baked, baked);
        assert!(ws.evaluators[0].baked().is_some());
    }

    #[test]
    fn a_quick_mask_still_limits_what_was_painted_through_it() {
        let mut ws = cube();
        ws.begin_quick_mask().expect("a mask");
        let hit = ws
            .pick(Vec3::new(0.15, 0.0, 4.0), Vec3::NEG_Z)
            .expect("on the model");
        let values = ChannelValues::from([(Channel::Opacity, [1.0; 4])]);
        let brush = BrushParams {
            radius: 0.2,
            hardness: 1.0,
            ..Default::default()
        };
        ws.begin_stroke_with(&hit, StrokeSpec::new(Tool::Paint, brush, values, 1.0))
            .expect("begins");
        ws.end_stroke();
        let first = ws.project.texture_sets[0].layers[0].id;
        ws.select_layers(first, []);
        ws.active_effect = None;
        paint(&mut ws, [1.0, 0.0, 0.0, 1.0]);
        let mut masks = 0;
        ws.project.texture_sets[0]
            .clone()
            .for_each_stroke_mut(&mut |s| masks += usize::from(s.options.mask.is_some()));
        assert!(masks > 0, "painted through the mask");
        let before = colors(&ws);
        assert!(before.iter().any(|c| c.x > 0.9 && c.y < 0.1));
        go(&mut ws, UnwrapSettings::default());
        assert!(apart(&before, &colors(&ws)) < 0.03);
    }

    /// A wall whose texture repeats over it can be painted everywhere, and shows on every repeat;
    /// projects from before its triangles were cut open as they were.
    #[test]
    fn all_of_a_wall_with_a_repeating_texture_is_painted() {
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("wall.obj");
        let wall = "o wall\nv 0 0 0\nv 4 0 0\nv 4 2 0\nv 0 2 0\nvt -0.3 0\nvt 2.2 0\nvt 2.2 1.25\nvt -0.3 1.25\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1 4/4/1\n";
        std::fs::write(&path, wall).expect("written");
        let made = Workspace::new_project_with(
            &path.to_string_lossy(),
            64,
            false,
            crate::workspace::UvTiles::Fold,
        );
        let Ok(crate::workspace::NewProject::Opened(mut ws)) = made else {
            panic!("it opens");
        };
        assert!(ws.project.mesh.fold_uvs && ws.project.mesh.cut_uvs && ws.repeats(0));
        let paint = |ws: &mut Workspace, x: f32, y: f32| {
            let hit = ws
                .pick(Vec3::new(x, y, 5.0), Vec3::NEG_Z)
                .expect("on the wall");
            let brush = BrushParams {
                radius: 0.15,
                hardness: 1.0,
                ..Default::default()
            };
            let red = ChannelValues::from([(Channel::BaseColor, [1.0, 0.0, 0.0, 1.0])]);
            ws.begin_stroke_with(&hit, StrokeSpec::new(Tool::Paint, brush, red, 1.0))
                .expect("begins");
            ws.end_stroke();
        };
        let shown = |ws: &Workspace, x: f32, y: f32| {
            let hit = ws
                .pick(Vec3::new(x, y, 5.0), Vec3::NEG_Z)
                .expect("on the wall");
            let (set, tx, ty) = ws.hit_texel(&hit).expect("a texel");
            let ev = &ws.evaluators[set];
            let px = ev.composite(&ws.project.texture_sets[set], Channel::BaseColor);
            px[(ty * ev.map().width() + tx) as usize].x
        };
        // (One repeat is 1.6 wide. At 3.8 the second triangle's texture used to end.)
        for (x, y) in [(0.1, 1.9), (3.8, 0.1), (2.05, 1.0)] {
            assert!(shown(&ws, x, y) < 0.9);
            paint(&mut ws, x, y);
            assert!(shown(&ws, x, y) > 0.99, "{x}, {y}");
        }
        assert!(shown(&ws, 2.05 + 1.6, 1.0) > 0.99, "the next repeat");
        // Saved and opened, it is the same wall.
        let file = dir.path().join("wall.cdproj");
        ws.save(Some(&file)).expect("saved");
        let back = Workspace::open_project(&file).expect("opened").0;
        assert_eq!(back.surface.triangles, ws.surface.triangles);
        assert!(shown(&back, 3.8, 0.1) > 0.99);
        // A project of before keeps its triangles until its mesh is read again.
        let mut old = ws.project.clone();
        old.mesh.cut_uvs = false;
        old.texture_sets[0].layers.clear();
        let mut plain = crate::workspace::load_scene(&path).expect("read").0;
        plain.fold_uvs(0, false);
        let old = Workspace::from_parts(plain, old, None, false).expect("opened");
        assert_eq!(old.surface.triangles.len(), 2);
        let new = old.with_mesh(&path).expect("replaced");
        assert_eq!(new.surface.triangles, ws.surface.triangles);
    }
}
