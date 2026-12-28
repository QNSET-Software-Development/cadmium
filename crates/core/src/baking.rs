//! The Baking panel's actions on the active Texture Set, shared by the shells.

use crate::session::{Level, Session};
use crate::uv_view::UvSource;
use cadmium_document::{BakeSettings, Command, MeshMapKind};

/// Mesh formats a high poly or cage can be loaded from.
pub const MESH_EXTENSIONS: [&str; 9] = [
    "obj", "gltf", "glb", "fbx", "usd", "usda", "usdc", "usdz", "abc",
];

/// Whether the active Texture Set is baked: `None` not baked, `Some(true)` up to date,
/// `Some(false)` baked with other settings.
pub fn bake_status(s: &Session) -> Option<bool> {
    let ws = s.ws.as_ref()?;
    ws.bake_state(ws.active_set)
}

/// The maps of the active Texture Set's bake that baking would make again.
pub fn stale_maps(s: &Session) -> Vec<MeshMapKind> {
    s.ws.as_ref()
        .and_then(|ws| ws.stale_maps(ws.active_set))
        .unwrap_or_default()
}

/// The file name of a path, for display.
pub fn file_name(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .map_or_else(|| path.to_owned(), |n| n.to_string_lossy().into_owned())
}

impl Session {
    /// The active Texture Set's bake settings.
    pub fn bake_settings(&self) -> Option<BakeSettings> {
        let ws = self.ws.as_ref()?;
        Some(ws.project.texture_sets[ws.active_set].bake.clone())
    }

    /// Changes the active Texture Set's bake settings. `discrete` edits (buttons, pickers) are
    /// their own undo step; continuous ones (slider drags) merge until [`Session::seal_edit`].
    pub fn edit_bake(&mut self, discrete: bool, edit: impl FnOnce(&mut BakeSettings)) {
        let Some(ws) = &mut self.ws else { return };
        let ts = &ws.project.texture_sets[ws.active_set];
        let mut settings = ts.bake.clone();
        edit(&mut settings);
        if settings == ts.bake {
            return;
        }
        let cmd = Command::SetBakeSettings {
            set: ts.id,
            settings,
        };
        let result = if discrete {
            ws.execute("Bake settings", cmd)
        } else {
            ws.execute_merging("Bake settings", cmd)
        };
        if let Err(e) = result {
            self.notify(Level::Error, e);
        }
    }

    /// Ends a continuous edit (the slider was released): the next edit is a new undo step.
    pub fn seal_edit(&mut self) {
        if let Some(ws) = &mut self.ws {
            ws.seal();
        }
    }

    /// Asks for high-poly meshes; empty when none were chosen.
    pub fn choose_high_poly_dialog(&self) -> Vec<String> {
        let paths = crate::dialog::FileDialog::new()
            .set_title("Add high-poly meshes")
            .add_filter("Meshes", &MESH_EXTENSIONS)
            .pick_files();
        let texts = paths.into_iter().flatten();
        texts.map(|p| p.to_string_lossy().into_owned()).collect()
    }

    /// Asks for high-poly meshes and adds them to the active Texture Set's bake.
    pub fn add_high_poly_dialog(&mut self) {
        let paths = self.choose_high_poly_dialog();
        if paths.is_empty() {
            return;
        }
        self.edit_bake(true, |b| {
            for p in paths {
                if !b.high_poly.contains(&p) {
                    b.high_poly.push(p);
                }
            }
        });
    }

    /// Asks for a cage mesh for the active Texture Set's bake.
    pub fn choose_cage_dialog(&mut self) {
        let Some(p) = crate::dialog::FileDialog::new()
            .set_title("Choose a cage mesh")
            .add_filter("Meshes", &MESH_EXTENSIONS)
            .pick_file()
        else {
            return;
        };
        self.use_cage(&p);
    }

    /// Makes the mesh file `path` the cage of the active Texture Set's bake, if it can be
    /// one: a mesh that is not the paint mesh pushed outwards (other vertices or triangles)
    /// is refused now, with the reason, not when the bake it was chosen for fails.
    pub fn use_cage(&mut self, path: &std::path::Path) {
        let Some(ws) = &self.ws else { return };
        if let Err(e) = crate::workspace::read_cage(path, &ws.splitting(), &ws.surface) {
            let name = crate::session::short_name(&path.to_string_lossy());
            self.notify(Level::Error, format!("{name} cannot be the cage: {e}."));
            return;
        }
        self.edit_bake(true, |b| b.cage = Some(path.to_string_lossy().into_owned()));
    }

    /// Uses the active Texture Set's bake settings for every Texture Set (one undo step).
    pub fn apply_bake_to_all(&mut self) {
        let Some(ws) = &mut self.ws else { return };
        let ts = &ws.project.texture_sets[ws.active_set];
        let (id, settings) = (ts.id, ts.bake.clone());
        let commands = ws
            .project
            .texture_sets
            .iter()
            .filter(|t| t.id != id)
            .map(|t| Command::SetBakeSettings {
                set: t.id,
                settings: BakeSettings {
                    // (Pictures are for the UVs of one.)
                    imported: t.bake.imported.clone(),
                    ..settings.clone()
                },
            })
            .collect();
        if let Err(e) = ws.execute("Apply bake settings to all sets", Command::Batch(commands)) {
            self.notify(Level::Error, e);
        }
    }

    /// Resets the active Texture Set's bake settings.
    pub fn reset_bake(&mut self) {
        self.edit_bake(true, |b| *b = BakeSettings::default());
    }

    /// Asks for a folder and writes the active Texture Set's baked maps there as PNG files.
    pub fn export_mesh_maps_dialog(&mut self) {
        let Some(dir) = crate::dialog::FileDialog::new()
            .set_title("Export mesh maps to")
            .pick_folder()
        else {
            return;
        };
        let Some(ws) = &self.ws else { return };
        match ws.export_mesh_maps(ws.active_set, &dir) {
            Ok(files) => self.notify(
                Level::Success,
                format!("Exported {} mesh maps to {}", files.len(), dir.display()),
            ),
            Err(e) => self.notify(Level::Error, e),
        }
    }

    /// Shows a baked map in the 2D view.
    pub fn show_mesh_map(&mut self, kind: MeshMapKind) {
        self.uv.source = UvSource::MeshMap(kind);
        self.notify(Level::Info, format!("2D view: {}", kind.label()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cage_of_another_mesh_is_refused_when_it_is_chosen() {
        let dir = tempfile::tempdir().expect("dir");
        // A square; the same square pushed out (its cage); and two squares (not its cage).
        let square = |z: f32, extra: bool| {
            let mut obj = format!(
                "v 0 0 {z}
v 1 0 {z}
v 1 1 {z}
v 0 1 {z}
"
            );
            if extra {
                obj += "v 2 0 0
v 3 0 0
v 3 1 0
v 2 1 0
";
            }
            obj += "vt 0.1 0.1
vt 0.9 0.1
vt 0.9 0.9
vt 0.1 0.9
vn 0 0 1
";
            obj += "f 1/1/1 2/2/1 3/3/1 4/4/1
";
            if extra {
                obj += "f 5/1/1 6/2/1 7/3/1 8/4/1
";
            }
            obj
        };
        let file = |name: &str, text: String| {
            let path = dir.path().join(name);
            std::fs::write(&path, text).expect("write");
            path
        };
        let low = file("low.obj", square(0.0, false));
        let cage = file("cage.obj", square(0.1, false));
        let other = file("other.obj", square(0.1, true));
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws = Some(
            crate::workspace::Workspace::new_project(&low.to_string_lossy(), 32)
                .expect("workspace"),
        );
        s.use_cage(&other);
        assert_eq!(s.bake_settings().expect("settings").cage, None);
        let said = s.log.last().expect("a message");
        assert_eq!(said.level, Level::Error);
        assert!(
            said.text.contains("other.obj cannot be the cage") && said.text.contains("8 vertices"),
            "{}",
            said.text
        );
        // Neither can a file that is not a mesh, or is not there.
        s.use_cage(&dir.path().join("missing.obj"));
        assert_eq!(s.bake_settings().expect("settings").cage, None);
        assert!(
            s.log
                .last()
                .expect("a message")
                .text
                .contains("cannot be the cage")
        );
        // Its own cage is taken, as one undo step.
        s.use_cage(&cage);
        assert_eq!(
            s.bake_settings().expect("settings").cage.as_deref(),
            Some(&*cage.to_string_lossy())
        );
        s.undo(false);
        assert_eq!(s.bake_settings().expect("settings").cage, None);
    }

    #[test]
    fn bake_edits_merge_until_sealed_and_apply_to_all() {
        let ws = crate::workspace::Workspace::new_project(
            &format!("{}cube", crate::workspace::FIXTURE_PREFIX),
            64,
        )
        .expect("workspace");
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws = Some(ws);
        let defaults = BakeSettings::default();
        s.edit_bake(false, |b| b.ao_rays = 10);
        s.edit_bake(false, |b| b.ao_rays = 20);
        s.seal_edit();
        s.edit_bake(true, |b| b.antialiasing = 2);
        assert_eq!(s.bake_settings().expect("settings").ao_rays, 20);
        // Two undo steps: the merged drag and the discrete edit.
        s.undo(false);
        let b = s.bake_settings().expect("settings");
        assert_eq!((b.ao_rays, b.antialiasing), (20, defaults.antialiasing));
        s.undo(false);
        assert_eq!(
            s.bake_settings().expect("settings").ao_rays,
            defaults.ao_rays
        );
        s.undo(true);
        s.undo(true);
        s.apply_bake_to_all();
        let ws = s.ws.as_ref().expect("ws");
        assert!(
            ws.project
                .texture_sets
                .iter()
                .all(|t| t.bake.antialiasing == 2)
        );
        s.reset_bake();
        assert_eq!(s.bake_settings(), Some(BakeSettings::default()));
        assert_eq!(bake_status(&s), None);
    }

    /// A ball of radius `r` as an OBJ file, with a vertex colour for each corner.
    fn ball(path: &std::path::Path, r: f32) {
        use std::fmt::Write;
        let (n, m) = (24, 12);
        let mut text = String::from("o ball\n");
        for j in 0..=m {
            for i in 0..=n {
                let (a, b) = (
                    i as f32 / n as f32 * std::f32::consts::TAU,
                    j as f32 / m as f32 * std::f32::consts::PI,
                );
                let p = [b.sin() * a.cos(), b.cos(), -b.sin() * a.sin()].map(|v| v * r);
                let c = i as f32 / n as f32;
                writeln!(text, "v {} {} {} {c} 0.5 0.2", p[0], p[1], p[2]).expect("text");
            }
        }
        for j in 0..m {
            for i in 0..n {
                let at = |i, j| j * (n + 1) + i + 1;
                let (a, b) = (at(i, j), at(i + 1, j));
                let (c, d) = (at(i, j + 1), at(i + 1, j + 1));
                writeln!(text, "f {a} {c} {d}\nf {a} {d} {b}").expect("text");
            }
        }
        std::fs::write(path, text).expect("written");
    }

    /// Bakes what changed and checks that it is what baking everything gives; returns the maps of
    /// the first Texture Set that were made.
    fn bake_and_compare(s: &mut Session, objects: Option<&str>) -> Vec<MeshMapKind> {
        let ws = s.ws.as_mut().expect("ws");
        let run = |ws: &crate::workspace::Workspace, everything: bool| {
            let mut job = ws.bake_job();
            if everything {
                job.everything();
            }
            if let Some(name) = objects {
                job.only_objects(vec![name.to_owned()]).expect("an object");
            }
            job.run(&Default::default()).expect("baked")
        };
        let (quick, whole) = (run(ws, false), run(ws, true));
        let id = ws.project.texture_sets[0].id;
        let made = quick.bakes.iter().find(|b| b.set == id);
        let made = made.map_or(Vec::new(), |b| b.made.clone());
        ws.install_bakes(quick.bakes);
        for whole in &whole.bakes {
            let i = ws.set_index(whole.set).expect("the set");
            let maps = ws.evaluators[i].baked().expect("baked");
            for kind in MeshMapKind::ALL {
                let mut other = (*whole.maps).clone();
                other.copy_map(kind, maps);
                assert!(other == *whole.maps, "{kind:?} differs after {made:?}");
            }
            let stored = ws.project.texture_sets[i].baked.as_ref().expect("stored");
            assert!(stored.maps == whole.stored.maps, "stored as made");
            if objects.is_none() {
                // (Of some objects, what the others are made from is told apart.)
                assert!(maps.skew == whole.maps.skew && maps.turned == whole.maps.turned);
                assert_eq!(ws.stale_maps(i), Some(Vec::new()));
            }
        }
        made
    }

    #[test]
    fn baking_what_changed_is_baking_everything() {
        use MeshMapKind as K;
        let dir = tempfile::tempdir().expect("dir");
        let (high, moved) = (dir.path().join("ball.obj"), dir.path().join("b/ball.obj"));
        ball(&high, 0.6);
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws = Some(
            crate::workspace::Workspace::new_project("fixture:split_seam_plane", 64).expect("ws"),
        );
        s.settings.paint.size = 0.1;
        s.edit_bake(true, |b| {
            b.high_poly = vec![high.to_string_lossy().into_owned()];
            (b.frontal_distance, b.rear_distance) = (0.4, 0.4);
            (b.ao_rays, b.thickness_rays) = (8, 4);
            b.skew_protect_edges = false;
        });
        assert_eq!(bake_and_compare(&mut s, None), K::ALL);
        assert!(bake_and_compare(&mut s, None).is_empty());

        type Edit = fn(&mut BakeSettings);
        let edits: [(Edit, &[K]); 8] = [
            (|b| b.ao_rays = 9, &[K::AmbientOcclusion, K::BentNormal]),
            (|b| b.curvature_width = 0.05, &[K::Curvature]),
            (|b| b.thickness_distance = 0.2, &[K::Thickness]),
            (
                |b| b.id_source = cadmium_document::IdSource::VertexColor,
                &[K::Id],
            ),
            (|b| b.embed_sources = true, &[]),
            (|b| b.antialiasing = 2, &K::ALL),
            // Left out, normals are kept as they are; curvature is still of those there would be.
            (
                |b| (b.maps.world_normal, b.frontal_distance) = (false, 0.35),
                &[
                    K::Normal,
                    K::Position,
                    K::Height,
                    K::Id,
                    K::AmbientOcclusion,
                    K::Curvature,
                    K::Thickness,
                    K::Opacity,
                    K::BentNormal,
                ],
            ),
            (|b| b.maps.world_normal = true, &[K::WorldNormal]),
        ];
        for (edit, made) in edits {
            s.edit_bake(true, edit);
            let stale = stale_maps(&s);
            assert_eq!(bake_and_compare(&mut s, None), made);
            assert_eq!(stale, made);
        }

        // The file elsewhere is the same file; with other contents it is not.
        std::fs::create_dir_all(dir.path().join("b")).expect("folder");
        std::fs::rename(&high, &moved).expect("moved");
        s.edit_bake(true, |b| {
            b.high_poly = vec![moved.to_string_lossy().into_owned()];
        });
        assert_eq!(bake_status(&s), Some(false));
        assert!(bake_and_compare(&mut s, None).is_empty());
        assert_eq!(bake_status(&s), Some(true));
        ball(&moved, 0.55);
        assert_eq!(bake_and_compare(&mut s, None), K::ALL);

        // It stays known through a saved project.
        let file = dir.path().join("a.cdproj");
        let ws = s.ws.as_mut().expect("ws");
        ws.save(Some(&file)).expect("saved");
        let (ws, _) = crate::workspace::Workspace::open_project(&file).expect("opened");
        s.ws = Some(ws);
        assert_eq!(bake_status(&s), Some(true));
        assert!(bake_and_compare(&mut s, None).is_empty());
    }

    /// Two sheets side by side facing Z, `left` and `right`, whose normals lean outwards.
    fn sheets(path: &std::path::Path) {
        let mut text = String::new();
        for (k, name) in ["left", "right"].into_iter().enumerate() {
            let (x, u) = (k as f32 * 1.1 - 1.05, k as f32 * 0.5);
            let v = 4 * k;
            text += &format!(
                "o {name}\nv {x} -0.5 0\nv {} -0.5 0\nv {} 0.5 0\nv {x} 0.5 0\n",
                x + 1.0,
                x + 1.0
            );
            for (a, b) in [(0.02, 0.1), (0.48, 0.1), (0.48, 0.9), (0.02, 0.9)] {
                text += &format!("vt {} {b}\n", u + a);
            }
            text += "vn -0.6 0 0.8\nvn 0.6 0 0.8\nvn 0.6 0 0.8\nvn -0.6 0 0.8\n";
            let c = [1, 2, 3, 4].map(|i| i + v);
            text += &format!(
                "f {0}/{0}/{0} {1}/{1}/{1} {2}/{2}/{2} {3}/{3}/{3}\n",
                c[0], c[1], c[2], c[3]
            );
        }
        std::fs::write(path, text).expect("written");
    }

    /// Paints the skew map at `x` across the sheets.
    fn dab(s: &mut Session, x: f32) {
        s.set_tool(crate::settings::ToolKind::Paint);
        s.settings.paint.size = 0.08;
        s.toggle_skew();
        let spec = s
            .stroke_spec(crate::settings::ToolKind::Paint, None, None, 1.0)
            .expect("a stroke");
        let ws = s.ws.as_mut().expect("ws");
        let hit = ws
            .pick(glam::Vec3::new(x, 0.1, 5.0), -glam::Vec3::Z)
            .expect("on a sheet");
        ws.begin_stroke_with(&hit, spec).expect("begun");
        ws.end_stroke();
        s.toggle_skew();
    }

    #[test]
    fn a_painted_skew_map_is_baked_where_it_changed() {
        let dir = tempfile::tempdir().expect("dir");
        let (high, low) = (dir.path().join("ball.obj"), dir.path().join("low.obj"));
        ball(&high, 1.2);
        sheets(&low);
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws =
            Some(crate::workspace::Workspace::new_project(&low.to_string_lossy(), 64).expect("ws"));
        s.edit_bake(true, |b| {
            b.high_poly = vec![high.to_string_lossy().into_owned()];
            (b.frontal_distance, b.rear_distance) = (0.8, 0.4);
            (b.ao_rays, b.thickness_rays) = (8, 4);
            (b.ignore_backfaces, b.average_normals) = (false, false);
            b.skew_rebake = false;
        });
        assert_eq!(bake_and_compare(&mut s, None), MeshMapKind::ALL);
        let baked = |s: &Session| {
            s.ws.as_ref().expect("ws").evaluators[0]
                .baked()
                .expect("baked")
                .clone()
        };
        let texel = |s: &Session, x: f32| {
            let ws = s.ws.as_ref().expect("ws");
            let hit = ws
                .pick(glam::Vec3::new(x, 0.1, 5.0), -glam::Vec3::Z)
                .expect("hit");
            let (_, x, y) = ws.hit_texel(&hit).expect("a texel");
            (y * 64 + x) as usize
        };
        let (left, right) = (texel(&s, -0.8), texel(&s, 0.8));

        // One dab: the maps are made again, at its texels.
        let first = baked(&s);
        dab(&mut s, -0.8);
        assert_eq!(stale_maps(&s), MeshMapKind::ALL);
        assert_eq!(bake_and_compare(&mut s, None), MeshMapKind::ALL);
        let second = baked(&s);
        assert!(second.turned[left] > 0 && second.turned[right] == 0);
        assert_ne!(
            second.position[left], first.position[left],
            "a straight ray"
        );
        assert_eq!(second.position[right], first.position[right]);
        // (Only there: what is elsewhere is not looked at.)
        dab(&mut s, 0.8);
        let mut marked = (*second).clone();
        (marked.ao[left], marked.ao[right]) = (12345, 12345);
        let ws = s.ws.as_mut().expect("ws");
        ws.evaluators[0].set_baked(Some(std::sync::Arc::new(marked)));
        let bakes = ws.bake_job().run(&Default::default()).expect("baked").bakes;
        assert_eq!(bakes[0].maps.ao[left], 12345);
        assert_ne!(bakes[0].maps.ao[right], 12345);
        ws.evaluators[0].set_baked(Some(second));
        assert_eq!(bake_and_compare(&mut s, None), MeshMapKind::ALL);

        // How the hard edges are kept from it, and other settings, at the same time.
        s.edit_bake(true, |b| {
            (b.skew_edge_distance, b.curvature_width) = (0.1, 0.04)
        });
        assert_eq!(bake_and_compare(&mut s, None), MeshMapKind::ALL);
        s.edit_bake(true, |b| b.curvature_width = 0.06);
        assert_eq!(bake_and_compare(&mut s, None), [MeshMapKind::Curvature]);
        dab(&mut s, -0.4);
        assert_eq!(bake_and_compare(&mut s, None), MeshMapKind::ALL);

        // One object at a time, and then everything.
        dab(&mut s, -0.6);
        dab(&mut s, 0.6);
        s.edit_bake(true, |b| (b.ao_distance, b.curvature_width) = (0.2, 0.08));
        assert_eq!(bake_and_compare(&mut s, Some("left")), MeshMapKind::ALL);
        assert_eq!(bake_status(&s), Some(false), "the other is as it was");
        assert_eq!(bake_and_compare(&mut s, None), MeshMapKind::ALL);
        assert_eq!(bake_status(&s), Some(true));
        s.clear_skew();
        assert_eq!(bake_and_compare(&mut s, None), MeshMapKind::ALL);
        assert!(baked(&s).turned.is_empty());
    }
}
