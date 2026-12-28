//! Mesh maps that were baked elsewhere: read from picture files, they take the place of those that
//! would be baked here.

use crate::files::ImageFile;
use crate::pictures::{tile_in, with_other_tiles, words};
use crate::session::{Level, Session};
use crate::workspace::Workspace;
use cadmium_baking::BakedMaps;
use cadmium_baking::maps::{oct_encode16, unorm16};
use cadmium_document::{Command, ImportedMap, MeshMapKind, ReadAs, ResourceKind};
use cadmium_mesh::udim;
use glam::{Vec3, Vec4};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// What the picture called `stem` is by the names bakers give their files, and whether it is a
/// normal map with its green the other way round.
pub fn kind_of(stem: &str) -> Option<(MeshMapKind, bool)> {
    let words = words(tile_in(stem).0);
    // (How large it is says nothing: "AO_4k", "id_2048".)
    let last: Vec<&str> = words
        .iter()
        .map(String::as_str)
        .filter(|w| {
            let digits = w.trim_end_matches('k');
            digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit())
        })
        .collect();
    use MeshMapKind::*;
    // From the end, the longest run of words first: "World_Space_Normals" before "Normals".
    for skip in 0..last.len().min(3) {
        let end = last.len() - skip;
        for run in (1..=3.min(end)).rev() {
            let found = match last[end - run..end].concat().as_str() {
                "bentnormal" | "bentnormals" | "bent" | "normalbent" | "normalsbent" => BentNormal,
                "worldspacenormal" | "worldspacenormals" | "worldnormal" | "worldnormals"
                | "wsnormal" | "wsnormals" | "normalws" | "normalworld" | "normalsworld"
                | "normalobject" | "normalsobject" | "objectnormal" | "objectnormals" | "wsn" => {
                    WorldNormal
                }
                "normaldx" | "normaldirectx" | "nordx" | "nrmdx" | "directx" => {
                    return Some((Normal, true));
                }
                "normal" | "normals" | "normalbase" | "basenormal" | "normaltangent"
                | "normalstangent" | "tangentnormal" | "normalgl" | "normalopengl" | "norgl"
                | "opengl" | "nor" | "nrm" | "norm" => Normal,
                "position" | "positions" | "pos" => Position,
                "height" | "heightbase" | "displacement" | "disp" => Height,
                "id" | "ids" | "idmap" | "matid" | "materialid" | "colorid" | "colourid"
                | "objectid" | "meshid" | "partid" => Id,
                "ao" | "ambientocclusion" | "occlusion" | "mixedao" => AmbientOcclusion,
                "curvature" | "curve" | "curv" => Curvature,
                "thickness" | "thick" => Thickness,
                "opacity" | "alpha" => Opacity,
                _ => continue,
            };
            return Some((found, false));
        }
    }
    None
}

/// A picture file for a map.
#[derive(Debug)]
pub struct MapFile {
    pub kind: MeshMapKind,
    pub directx: bool,
    /// The UDIM tile it is for, where it says.
    pub tile: Option<u32>,
    pub file: ImageFile,
}

/// A map's pictures, as a bake reads them.
#[derive(Debug, Clone)]
pub(crate) struct Pictures {
    pub tiles: Vec<(u32, Arc<Vec<u8>>)>,
    pub directx: bool,
}

/// A picture, read at any size.
struct Picture {
    size: [usize; 2],
    image: cadmium_image_io::DecodedImage,
}

impl Picture {
    fn read(bytes: &[u8]) -> Result<Picture, String> {
        // (As large as it is: Texture Sets may be larger than the pictures layers use.)
        let image = cadmium_image_io::decode_image_whole(bytes).map_err(|e| e.to_string())?;
        Ok(Picture {
            size: [image.width as usize, image.height as usize],
            image,
        })
    }

    /// Pixel `i`, 0 to 1, as the file has it.
    fn pixel(&self, i: usize) -> Vec4 {
        let at = 4 * i;
        match &self.image.deep {
            Some(deep) => Vec4::from_array(std::array::from_fn(|k| deep[at + k].into())) / 65535.0,
            None => {
                let p = &self.image.rgba;
                Vec4::from_array(std::array::from_fn(|k| p[at + k].into())) / 255.0
            }
        }
    }

    /// The value of pixel `(x, y)` of the picture made `size` large. `whole`: colours are not mixed.
    fn at(&self, [x, y]: [usize; 2], size: [usize; 2], whole: bool) -> Vec4 {
        let [w, h] = self.size;
        let pixel = |x: usize, y: usize| self.pixel(y.min(h - 1) * w + x.min(w - 1));
        if self.size == size {
            return pixel(x, y);
        }
        if whole {
            return pixel(
                (2 * x + 1) * w / (2 * size[0]),
                (2 * y + 1) * h / (2 * size[1]),
            );
        }
        // Along each side: the pixels it is made of, and how much each counts.
        let along = |at: usize, from: usize, to: usize| -> (usize, Vec<f32>) {
            let scale = from as f32 / to as f32;
            if scale > 1.0 {
                let (a, b) = (at as f32 * scale, (at + 1) as f32 * scale);
                let first = a.floor() as usize;
                let last = (b.ceil() as usize).min(from).max(first + 1);
                let part = |k: usize| (b.min((k + 1) as f32) - a.max(k as f32)).max(0.0);
                (first, (first..last).map(part).collect())
            } else {
                let p = ((at as f32 + 0.5) * scale - 0.5).max(0.0);
                let f = p.fract();
                (p as usize, vec![1.0 - f, f])
            }
        };
        let (x0, xs) = along(x, w, size[0]);
        let (y0, ys) = along(y, h, size[1]);
        let (mut sum, mut all) = (Vec4::ZERO, 0.0);
        for (j, wy) in ys.iter().enumerate() {
            for (i, wx) in xs.iter().enumerate() {
                sum += pixel(x0 + i, y0 + j) * (wx * wy);
                all += wx * wy;
            }
        }
        sum / all.max(1e-9)
    }
}

/// Puts the `pictures` of map `kind` into `maps`; `tiles` says where each UDIM tile is (none: there
/// is one square).
pub(crate) fn read_into(
    maps: &mut BakedMaps,
    kind: MeshMapKind,
    pictures: &Pictures,
    tiles: Option<&cadmium_mesh::UdimLayout>,
) -> Result<(), String> {
    let whole = [0.0, 0.0, 1.0, 1.0];
    let (width, height) = (maps.width as usize, maps.height as usize);
    for (tile, bytes) in &pictures.tiles {
        let place = match tiles {
            None => whole,
            Some(l) => match l.index(*tile) {
                Some(k) => l.tile_fraction(k),
                // (The model has nothing on that tile.)
                None => continue,
            },
        };
        let picture = Picture::read(bytes)
            .map_err(|e| format!("the {} map cannot be read: {e}", kind.label()))?;
        let edge = |v: f32, n: usize| (v * n as f32).round() as usize;
        let (x0, y0) = (edge(place[0], width), edge(place[1], height));
        let size = [
            edge(place[0] + place[2], width).min(width) - x0,
            edge(place[1] + place[3], height).min(height) - y0,
        ];
        for y in 0..size[1] {
            for x in 0..size[0] {
                let v = picture.at([x, y], size, kind == MeshMapKind::Id);
                let i = (y0 + y) * width + x0 + x;
                let normal = |turned: bool| {
                    let mut n = v.truncate() * 2.0 - 1.0;
                    if turned {
                        n.y = -n.y;
                    }
                    // (In 8 bits there is no middle: 128 is it.)
                    if n.x.abs() < 0.005 && n.y.abs() < 0.005 && n.z > 0.0 {
                        n = Vec3::Z;
                    }
                    oct_encode16(n.normalize_or(Vec3::Z))
                };
                match kind {
                    MeshMapKind::Normal => maps.normal[i] = normal(pictures.directx),
                    MeshMapKind::BentNormal => maps.bent_normal[i] = normal(pictures.directx),
                    MeshMapKind::WorldNormal => {
                        let n = v.truncate() * 2.0 - 1.0;
                        maps.world_normal[i] = oct_encode16(n.normalize_or(Vec3::Y));
                    }
                    MeshMapKind::Position => {
                        maps.position[i] = v.truncate().to_array().map(unorm16);
                    }
                    MeshMapKind::Id => {
                        let [r, g, b, _] = v.to_array().map(|c| (c * 255.0).round() as u8);
                        maps.id[i] = [r, g, b, 255];
                    }
                    MeshMapKind::Height => maps.heights[i] = unorm16(v.x),
                    MeshMapKind::AmbientOcclusion => maps.ao[i] = unorm16(v.x),
                    MeshMapKind::Curvature => maps.curvature[i] = unorm16(v.x),
                    MeshMapKind::Thickness => maps.thickness[i] = unorm16(v.x),
                    MeshMapKind::Opacity => maps.opacity[i] = unorm16(v.x),
                }
            }
        }
    }
    Ok(())
}

impl Workspace {
    /// Takes `files` as mesh maps of Texture Set `set`: from now on they are read, not baked. One
    /// step to undo.
    pub fn import_mesh_maps(&mut self, set: usize, files: Vec<MapFile>) -> Result<(), String> {
        self.end_stroke();
        let first = match self.udim_layout(set) {
            Some(l) => l.tiles.first().copied(),
            None => None,
        };
        let mut settings = self.project.texture_sets[set].bake.clone();
        let mut added: Vec<cadmium_document::Resource> = Vec::new();
        let mut new: BTreeMap<MeshMapKind, ImportedMap> = BTreeMap::new();
        // Without tiles there is one square: the file without a number is it, or the first tile's.
        let mut files = files;
        if first.is_none() {
            files.sort_by_key(|f| f.tile.is_some_and(|t| t != udim::FIRST_TILE));
        }
        for f in files {
            let tile = match first {
                Some(first) => f.tile.unwrap_or(first),
                None => udim::FIRST_TILE,
            };
            // Of two files for the same (a normal map for DirectX and one for OpenGL, or that of a
            // tile the model is not on) the first is taken.
            let there = new.get(&f.kind);
            if there.is_some_and(|m| m.directx != f.directx || m.tiles.contains_key(&tile)) {
                continue;
            }
            let read_as = match f.kind {
                MeshMapKind::Normal | MeshMapKind::WorldNormal | MeshMapKind::BentNormal => {
                    ReadAs::Normal
                }
                MeshMapKind::Id => ReadAs::Color,
                _ => ReadAs::Value,
            };
            let name = f.file.name.clone();
            let resource = f
                .file
                .resource(ResourceKind::Image, read_as)
                .map_err(|e| format!("{name}: {e}"))?;
            let there = self.project.resources.iter().chain(&added);
            let resource = crate::files::of_its_own(resource, there);
            cadmium_image_io::image_size(&resource.data).map_err(|e| format!("{name}: {e}"))?;
            let map = new.entry(f.kind).or_insert_with(|| ImportedMap {
                tiles: BTreeMap::new(),
                directx: f.directx,
            });
            map.tiles.insert(tile, resource.id);
            let known = |r: &cadmium_document::Resource| r.id == resource.id;
            if !self.project.resources.iter().any(known) && !added.iter().any(known) {
                added.push(resource);
            }
        }
        if new.is_empty() {
            return Err("there are no maps to import".into());
        }
        settings.imported.extend(new);
        let mut job = self.bake_job_with(&settings, set, &added);
        job.only_imported = true;
        let outcome = job
            .run(&cadmium_baking::Progress::default())
            .map_err(|e| match e {
                crate::workspace::BakeFailure::Failed(e) => e,
                crate::workspace::BakeFailure::Cancelled => "it was canceled".into(),
            })?;
        let mut before: Vec<Command> = added
            .into_iter()
            .map(|resource| Command::AddResource { resource })
            .collect();
        before.push(Command::SetBakeSettings {
            set: self.project.texture_sets[set].id,
            settings,
        });
        self.install_with("Import mesh maps", before, outcome.bakes)
    }

    /// Lets the map from elsewhere go: it is baked here again the next time.
    pub fn drop_mesh_map(&mut self, set: usize, kind: MeshMapKind) -> Result<(), String> {
        let ts = &self.project.texture_sets[set];
        let mut settings = ts.bake.clone();
        let map = settings.imported.remove(&kind);
        let map = map.ok_or(format!("the {} map is not from a file", kind.label()))?;
        let id = ts.id;
        // Its pictures go with it, unless something else uses them.
        let mut after = self.project.clone();
        let mut commands = vec![Command::SetBakeSettings { set: id, settings }];
        after
            .apply(commands[0].clone())
            .map_err(|e| e.to_string())?;
        let ids: BTreeSet<_> = map.tiles.values().copied().collect();
        let free = ids.into_iter().filter(|id| !after.resource_in_use(*id));
        commands.extend(free.map(|id| Command::RemoveResource { id }));
        self.execute("Remove imported map", Command::Batch(commands))
    }
}

/// `paths` as map files: with the other tiles of UDIM sets, and each as what its name says or as
/// `kind`. Those whose names say nothing come second.
pub fn map_files(
    paths: &[PathBuf],
    kind: Option<MeshMapKind>,
    directx: Option<bool>,
) -> Result<(Vec<MapFile>, Vec<String>), String> {
    let (mut files, mut unknown) = (Vec::new(), Vec::new());
    for path in with_other_tiles(paths) {
        let file = ImageFile::read(&path)?;
        let said = kind_of(&file.name);
        let Some((is, turned)) = kind.map(|k| (k, said.is_some_and(|s| s.1))).or(said) else {
            unknown.push(file.name);
            continue;
        };
        files.push(MapFile {
            kind: is,
            directx: directx.unwrap_or(turned),
            tile: tile_in(&file.name).1,
            file,
        });
    }
    Ok((files, unknown))
}

impl Session {
    /// Asks for picture files of mesh maps, and takes them.
    pub fn import_mesh_maps_dialog(&mut self, kind: Option<MeshMapKind>) {
        let picked = crate::dialog::FileDialog::new()
            .set_title("Import mesh maps")
            .add_filter("Images", &crate::session::IMAGE_EXTENSIONS)
            .pick_files();
        if let Some(paths) = picked.filter(|p| !p.is_empty()) {
            self.import_mesh_maps(&paths, kind, None);
        }
    }

    /// Takes picture files as mesh maps of the active Texture Set, in the background.
    pub fn import_mesh_maps(
        &mut self,
        paths: &[PathBuf],
        kind: Option<MeshMapKind>,
        directx: Option<bool>,
    ) {
        let Some(ws) = &self.ws else { return };
        let set = ws.active_set;
        let paths: Vec<PathBuf> = paths.iter().map(|p: &PathBuf| Path::to_owned(p)).collect();
        self.spawn_with_workspace("Importing mesh maps", None, move |ws| {
            let (files, unknown) = map_files(&paths, kind, directx)?;
            let left = match unknown.as_slice() {
                [] => String::new(),
                some => format!(
                    " Not recognized: {}. Choose the map under \u{201c}Import as\u{201d}.",
                    crate::workspace::some_of(some, 4)
                ),
            };
            if files.is_empty() {
                return Err(format!("No map type in the file names.{left}"));
            }
            let kinds: BTreeSet<&str> = files.iter().map(|f| f.kind.label()).collect();
            let kinds: Vec<&str> = kinds.into_iter().collect();
            let said = format!("Imported {}.{left}", kinds.join(", "));
            ws.import_mesh_maps(set, files)?;
            Ok(said)
        });
    }

    /// Lets the active Texture Set's map from elsewhere go.
    pub fn drop_mesh_map(&mut self, kind: MeshMapKind) {
        let Some(ws) = &mut self.ws else { return };
        if let Err(e) = ws.drop_mesh_map(ws.active_set, kind) {
            self.notify(Level::Error, e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::PendingAction;

    #[test]
    fn maps_are_known_by_what_bakers_call_them() {
        use MeshMapKind::*;
        for (name, kind) in [
            ("Body_normal_base", Normal),
            ("crate_Normal", Normal),
            ("Body_world_space_normals.1002", WorldNormal),
            ("lid-bent_normals", BentNormal),
            ("Body_ambient_occlusion", AmbientOcclusion),
            ("bodyAO", AmbientOcclusion),
            ("Body_AO_4k", AmbientOcclusion),
            ("Body_curvature", Curvature),
            ("Body_position", Position),
            ("Body_thickness", Thickness),
            ("Body_MatID", Id),
            ("Body_id", Id),
            ("Body_height_base", Height),
            ("Body_opacity", Opacity),
        ] {
            assert_eq!(kind_of(name), Some((kind, false)), "{name}");
        }
        assert_eq!(kind_of("Body_Normal_DX"), Some((Normal, true)));
        assert_eq!(kind_of("Body"), None);
        // The names maps are exported by here come back as what they are.
        for kind in MeshMapKind::ALL {
            let name = format!("Side_{}", kind.file_suffix());
            assert_eq!(kind_of(&name), Some((kind, false)), "{name}");
        }
    }

    #[test]
    fn exported_maps_come_back_as_they_were_and_are_not_baked_again() {
        let waker = Arc::new(|| {});
        let mut s = Session::new(None, String::new(), Default::default(), waker);
        s.settings.new_resolution = 64;
        s.perform(PendingAction::Open("fixture:cube".into()));
        s.wait_for_job();
        s.edit_bake(true, |b| b.ao_rays = 8);
        s.bake();
        s.wait_for_job();
        let dir = tempfile::tempdir().expect("dir");
        let ws = s.ws.as_mut().expect("open");
        let set = ws.active_set;
        let written = ws.export_mesh_maps(set, dir.path()).expect("written");
        let baked = ws.evaluators[set].baked().expect("baked").clone();
        // All of them, over a set that has none.
        let id = ws.project.texture_sets[set].id;
        ws.execute(
            "Forget",
            Command::SetBaked {
                set: id,
                baked: None,
            },
        )
        .expect("gone");
        assert!(ws.evaluators[set].baked().is_none());
        s.import_mesh_maps(&written, None, None);
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("open");
        assert_eq!(ws.history.undo_label(), Some("Import mesh maps"));
        let got = ws.evaluators[set].baked().expect("there").clone();
        assert_eq!(
            (&got.id, &got.ao, &got.position),
            (&baked.id, &baked.ao, &baked.position)
        );
        for i in 0..got.texel_count() {
            assert!(got.normal_at(i).distance(baked.normal_at(i)) < 1e-3);
            assert!(got.world_normal_at(i).distance(baked.world_normal_at(i)) < 1e-3);
            let bent = |m: &BakedMaps| m.display(MeshMapKind::BentNormal, i);
            assert!(bent(&got).distance(bent(&baked)) < 2e-3);
        }
        assert_eq!(ws.bake_state(set), Some(true), "nothing is left to bake");
        assert_eq!(ws.project.texture_sets[set].bake.imported.len(), 10);
        // One that is let go is baked here again, and the others stay.
        s.drop_mesh_map(MeshMapKind::Curvature);
        let ws = s.ws.as_ref().expect("open");
        assert_eq!(ws.stale_maps(set), Some(vec![MeshMapKind::Curvature]));
        s.bake();
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("open");
        assert_eq!(ws.bake_state(set), Some(true));
        let again = ws.evaluators[set].baked().expect("baked").clone();
        assert_eq!(again.ao, got.ao);
        // Saved with the project, and read at another resolution, too.
        let path = dir.path().join("maps.cdproj");
        s.save_to(path.clone(), None);
        s.wait_for_job();
        s.perform(PendingAction::Open(path.display().to_string()));
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("open");
        assert_eq!(ws.bake_state(set), Some(true));
        s.set_resolution(set, [128, 128]);
        s.wait_for_job();
        s.bake();
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("open");
        let large = ws.evaluators[set].baked().expect("baked");
        assert_eq!(large.width, 128);
        assert_eq!(large.id[0], got.id[0]);
        assert_eq!(ws.bake_state(set), Some(true));
        // New UVs: the pictures were for the ones before.
        let settings = s.settings.uv.unwrap;
        s.unwrap(vec![set], settings);
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("open");
        assert!(ws.project.texture_sets[set].bake.imported.is_empty());
        assert!(s.log.iter().any(|e| e.text.contains("baked elsewhere")));
        s.undo(false);
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("open");
        assert_eq!(ws.project.texture_sets[set].bake.imported.len(), 9);
    }

    #[test]
    fn pictures_are_read_at_any_size() {
        // (Of values in 65535ths, told as those.)
        struct Told(Picture);
        impl Told {
            fn new(size: [usize; 2], values: &[u16]) -> Told {
                Told(Picture {
                    size,
                    image: cadmium_image_io::DecodedImage {
                        width: size[0] as u32,
                        height: size[1] as u32,
                        rgba: Vec::new(),
                        deep: Some(values.iter().flat_map(|v| [*v; 4]).collect()),
                    },
                })
            }
            fn at(&self, at: [usize; 2], size: [usize; 2], whole: bool) -> Vec4 {
                let v = self.0.at(at, size, whole) * 65535.0;
                (v * 1000.0).round() / 1000.0
            }
        }
        let p = Told::new([4, 2], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(p.at([3, 1], [4, 2], false).x, 7.0);
        // Half as large, a pixel is the middle of four.
        assert_eq!(p.at([0, 0], [2, 1], false).x, 2.5);
        // Larger, what lies between lies between; colours that name parts are not mixed.
        let v = p.at([3, 0], [8, 2], false).x;
        assert!((1.0..2.0).contains(&v), "{v}");
        assert_eq!(p.at([3, 0], [8, 2], true).x, 1.0);
        // Three to two: the one in the middle belongs to both.
        let q = Told::new([3, 1], &[0, 3, 6]);
        assert!((q.at([0, 0], [2, 1], false).x - 1.0).abs() < 1e-3);
    }

    /// Several files for one map: the one that is for this model's texture, and one kind of normal
    /// map.
    #[test]
    fn one_file_is_taken_for_each_map() {
        let waker = Arc::new(|| {});
        let mut s = Session::new(None, String::new(), Default::default(), waker);
        s.settings.new_resolution = 64;
        s.perform(PendingAction::Open("fixture:cube".into()));
        s.wait_for_job();
        let dir = tempfile::tempdir().expect("dir");
        let png = |name: &str, color: [u8; 4]| {
            let path = dir.path().join(name);
            let data: Vec<u8> = color.repeat(16);
            cadmium_image_io::write_rgba8_png(&path, 4, 4, &data).expect("png");
            path
        };
        // Tile 1002 is another model's: whichever is chosen, 1001 is this one's.
        png("Body_AO.1001.png", [51, 51, 51, 255]);
        let other = png("Body_AO.1002.png", [204, 204, 204, 255]);
        let dx = png("Body_Normal_DirectX.png", [128, 200, 230, 255]);
        let gl = png("Body_Normal_OpenGL.png", [128, 56, 230, 255]);
        s.import_mesh_maps(&[other, dx, gl], None, None);
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("open");
        let set = ws.active_set;
        let maps = ws.evaluators[set].baked().expect("there");
        assert!((f32::from(maps.ao[0]) / 65535.0 - 0.2).abs() < 0.01);
        assert!(maps.normal_at(0).y < -0.4, "{}", maps.normal_at(0));
        assert_eq!(ws.project.texture_sets[set].bake.imported.len(), 2);
        assert_eq!(
            ws.image_resources().count(),
            2,
            "nothing is kept for nothing"
        );
    }

    /// Maps that were baked from another high poly stay known as those when one is imported.
    #[test]
    fn an_imported_map_makes_no_old_bake_new() {
        let waker = Arc::new(|| {});
        let mut s = Session::new(None, String::new(), Default::default(), waker);
        s.settings.new_resolution = 64;
        s.perform(PendingAction::Open("fixture:cube".into()));
        s.wait_for_job();
        s.edit_bake(true, |b| b.ao_rays = 8);
        s.bake();
        s.wait_for_job();
        let set = s.ws.as_ref().expect("open").active_set;
        let stale = |s: &Session| s.ws.as_ref().expect("open").stale_maps(set);
        assert_eq!(stale(&s), Some(vec![]));
        s.edit_bake(true, |b| b.high_poly = vec!["fixture:uv_sphere".into()]);
        let before = stale(&s).expect("baked");
        assert!(before.contains(&MeshMapKind::AmbientOcclusion));
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("Side_curvature.png");
        cadmium_image_io::write_rgba8_png(&path, 2, 2, &[90; 16]).expect("png");
        s.import_mesh_maps(&[path], None, None);
        s.wait_for_job();
        let after = stale(&s).expect("baked");
        assert!(after.contains(&MeshMapKind::AmbientOcclusion), "{after:?}");
        assert!(!after.contains(&MeshMapKind::Curvature), "{after:?}");
    }
}
