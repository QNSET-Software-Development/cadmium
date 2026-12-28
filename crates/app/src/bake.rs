//! The Baking panel: the active Texture Set's bake settings as form rows, and their edits
//! applied through the session.

use crate::form::Form;
use cadmium_core::baking::{bake_status, file_name};
use cadmium_core::presets::PresetKind;
use cadmium_core::session::Session;
use cadmium_document::{BakeSettings, IdSource, MAX_BAKE_ANTIALIASING, MatchMode, MeshMapKind};

fn percent(v: f32) -> String {
    format!("{:.2}%", v * 100.0)
}

/// The panel's state the session does not keep: which part of the model "Bake" bakes.
#[derive(Debug, Default)]
pub struct BakePanel {
    /// 0: every object; k: the model's object k - 1 alone.
    scope: usize,
    /// What the next imported map is: 0: what its name says; k: map k - 1.
    read_as: usize,
}

impl BakePanel {
    pub fn build(&mut self, s: &Session) -> Form {
        let mut f = Form::default();
        let (Some(b), Some(ws)) = (s.bake_settings(), &s.ws) else {
            f.hint("Open a project first.");
            return f;
        };
        let status = bake_status(s);
        let baking = s.is_baking();
        let set = &ws.project.texture_sets[ws.active_set];
        let objects = &ws.surface.object_names;
        let [w, h] = set.resolution;

        f.section(&format!("Mesh maps \u{b7} {}", set.material));
        f.info(
            "Status",
            &match status {
                None => "Not baked".to_owned(),
                Some(true) => format!("Baked at {w}\u{d7}{h}"),
                Some(false) => "Changed since it was baked".to_owned(),
            },
        );
        let stale = cadmium_core::baking::stale_maps(s);
        if !stale.is_empty() {
            let names: Vec<&str> = stale.iter().map(|k| k.label()).collect();
            f.hint(&format!("Will rebake: {}.", names.join(", ")));
        }
        if status.is_none() {
            f.hint("Generators such as edge wear and dirt need mesh maps.");
        }

        crate::preset_rows::build(&mut f, s, PresetKind::Bake);

        f.section("High poly");
        if b.high_poly.is_empty() {
            f.hint("None: baked from the paint mesh, with flat normals.");
        }
        for (i, file) in b.high_poly.iter().enumerate() {
            f.item(
                &format!("high.{i}"),
                &file_name(file),
                "",
                [180, 180, 180],
                &["Remove"],
            );
        }
        f.buttons("add-high", &["Add high-poly meshes\u{2026}"], false);
        if !b.high_poly.is_empty() {
            f.check("embed-sources", "Save in project", "", b.embed_sources);
            f.segmented(
                "match",
                "Match",
                &["Always", "By mesh name"],
                usize::from(b.match_mode == MatchMode::ByName),
            );
            if b.match_mode == MatchMode::ByName {
                f.text("low-suffix", "Low suffix", &b.low_suffix);
                f.text("high-suffix", "High suffix", &b.high_suffix);
            }
            f.log_slider(
                "frontal",
                "Frontal distance",
                b.frontal_distance,
                (10f32.powf(-3.3), 10f32.powf(-0.3)),
                percent(b.frontal_distance),
            );
            f.log_slider(
                "rear",
                "Rear distance",
                b.rear_distance,
                (10f32.powf(-3.3), 10f32.powf(-0.3)),
                percent(b.rear_distance),
            );
            f.check("smooth-rays", "Smooth rays", "", b.average_normals);
            f.check("skip-backfaces", "Skip backfaces", "", b.ignore_backfaces);
            match &b.cage {
                Some(cage) => {
                    f.info("Cage", &file_name(cage));
                    f.buttons("clear-cage", &["Remove cage"], true);
                }
                None => {
                    f.info("Cage", "None");
                    f.buttons("choose-cage", &["Choose\u{2026}"], true);
                    f.check("auto-cage", "Automatic cage", "", b.auto_cage);
                    if b.auto_cage {
                        f.hint(
                            "Starts rays just outside the high poly, up to the frontal distance.",
                        );
                    }
                }
            }

            f.check("show-cage", "", "Show cage", s.cage_view.on);
            if s.making_cage() {
                f.hint("Fitting the cage\u{2026}");
            } else if s.cage_view.on {
                f.hint("The high poly should lie inside the blue surface.");
            }

            // The skew map: where rays leave the paint mesh straight.
            f.seldom("Skew correction", "");
            let editing = ws.skew_editing();
            let strokes = ws
                .skew_map(ws.active_set)
                .and_then(|_| ws.skew_strokes(ws.active_set))
                .map_or(0, <[_]>::len);
            let painted = match strokes {
                0 => "Not painted".to_owned(),
                1 => "1 stroke".to_owned(),
                n => format!("{n} strokes"),
            };
            f.info(
                "Skew map",
                &if editing {
                    format!("Painting \u{b7} {}", painted.to_lowercase())
                } else {
                    painted
                },
            );
            match (editing, strokes) {
                (true, _) => f.buttons("skew-ops", &["Done", "Clear"], false),
                (false, 0) => f.buttons("skew-ops", &["Paint the skew map"], false),
                (false, _) => f.buttons("skew-ops", &["Paint", "Clear"], false),
            };
            f.hint("Paint where projected detail leans near edges: rays leave straight there.");
            if editing || strokes > 0 {
                f.check(
                    "skew-edges",
                    "Hard edges",
                    "Keep rays smooth",
                    b.skew_protect_edges,
                );
                if b.skew_protect_edges {
                    f.log_slider(
                        "skew-distance",
                        "Distance",
                        b.skew_edge_distance.max(0.001),
                        (0.001, 0.2),
                        percent(b.skew_edge_distance),
                    );
                    f.unit("skew-contrast", "Contrast", b.skew_edge_contrast);
                }
                f.check("skew-rebake", "When done", "Rebake", b.skew_rebake);
            }
        }

        f.section("Output");
        f.dropdown(
            "aa",
            "Anti-aliasing",
            (1..=MAX_BAKE_ANTIALIASING)
                .map(|k| match k {
                    1 => "None".to_owned(),
                    k => format!("{k}\u{d7}{k} samples"),
                })
                .collect(),
            b.antialiasing.saturating_sub(1) as usize,
        );
        f.dropdown(
            "id-source",
            "ID from",
            IdSource::ALL.iter().map(|i| i.label().to_owned()).collect(),
            IdSource::ALL
                .iter()
                .position(|&i| i == b.id_source)
                .unwrap_or(0),
        );
        for (i, &k) in MeshMapKind::ALL.iter().enumerate() {
            f.check(
                &format!("map.{i}"),
                if i == 0 { "Maps to bake" } else { "" },
                k.label(),
                b.maps.get(k),
            );
        }
        f.hint("Unticked maps keep their last bake.");

        f.section("Imported maps");
        for (kind, map) in &b.imported {
            let names: Vec<&str> = map
                .tiles
                .values()
                .filter_map(|id| Some(ws.project.resource(*id)?.name.as_str()))
                .collect();
            let detail = match names.as_slice() {
                [one] => (*one).to_owned(),
                some => format!("{} images", some.len()),
            };
            let at = MeshMapKind::ALL.iter().position(|k| k == kind).unwrap_or(0);
            f.item(
                &format!("imported.{at}"),
                kind.label(),
                &detail,
                [180, 180, 180],
                &["Remove"],
            );
        }
        f.dropdown(
            "read-as",
            "Import as",
            std::iter::once("Detect from file name".to_owned())
                .chain(MeshMapKind::ALL.iter().map(|k| k.label().to_owned()))
                .collect(),
            self.read_as,
        );
        f.buttons("import-maps", &["Import mesh maps\u{2026}"], false)
            .enabled_if(!s.busy());
        f.hint("Replace baked maps until removed. Must match the current UVs.");

        f.seldom("Ambient occlusion", "");
        f.log_slider(
            "ao-rays",
            "Rays",
            b.ao_rays as f32,
            (10f32.powf(0.6), 10f32.powf(2.41)),
            b.ao_rays.to_string(),
        );
        f.log_slider(
            "ao-distance",
            "Distance",
            b.ao_distance,
            (0.01, 1.0),
            format!("{:.3}", b.ao_distance),
        );
        f.seldom("Curvature", "");
        f.log_slider(
            "curvature",
            "Edge width",
            b.curvature_width,
            (0.001, 0.1),
            format!("{:.4}", b.curvature_width),
        );
        f.seldom("Thickness", "");
        f.log_slider(
            "thickness-rays",
            "Rays",
            b.thickness_rays as f32,
            (10f32.powf(0.6), 10f32.powf(2.11)),
            b.thickness_rays.to_string(),
        );
        f.log_slider(
            "thickness-distance",
            "Distance",
            b.thickness_distance,
            (0.01, 1.0),
            format!("{:.3}", b.thickness_distance),
        );

        if status.is_some() {
            f.section("Show in 2D view");
            let labels: Vec<&str> = MeshMapKind::ALL.iter().map(|k| k.label()).collect();
            for (row, chunk) in labels.chunks(2).enumerate() {
                f.buttons(&format!("show.{}", row * 2), chunk, false);
            }
            f.buttons("export", &["Export mesh maps\u{2026}"], false);
        }

        // What the panel is for is always in sight.
        f.foot();
        if objects.len() > 1 {
            if self.scope > objects.len() {
                self.scope = 0;
            }
            f.dropdown(
                "scope",
                "Bake",
                std::iter::once("All objects".to_owned())
                    .chain(objects.iter().cloned())
                    .collect(),
                self.scope,
            );
            if self.scope > 0 {
                f.hint("The rest keeps its last bake.");
            }
        } else {
            self.scope = 0;
        }
        let bake = if baking {
            "Baking\u{2026}"
        } else if self.scope > 0 {
            "Bake this object"
        } else {
            "Bake mesh maps"
        };
        let mut buttons = vec![bake];
        if ws.project.texture_sets.len() > 1 {
            buttons.push("Apply to all sets");
        }
        if b != BakeSettings::default() {
            buttons.push("Defaults");
        }
        f.buttons("bake-ops", &buttons, false).primary();
        if status.is_some() && !baking {
            f.buttons("bake-all", &["Rebake all"], false);
        }
        f
    }

    /// A slider edit (`value` is the log10 of the setting).
    pub fn edit(&mut self, s: &mut Session, field: &str, value: f32) {
        if field == "skew-contrast" {
            // (A plain slider: the value itself.)
            s.edit_bake(false, |b| b.skew_edge_contrast = value.clamp(0.0, 1.0));
            return;
        }
        let v = 10f32.powf(value);
        s.edit_bake(false, |b| match field {
            "frontal" => b.frontal_distance = v,
            "rear" => b.rear_distance = v,
            "ao-rays" => b.ao_rays = v.round() as u32,
            "ao-distance" => b.ao_distance = v,
            "curvature" => b.curvature_width = v,
            "thickness-rays" => b.thickness_rays = v.round() as u32,
            "thickness-distance" => b.thickness_distance = v,
            "skew-distance" => b.skew_edge_distance = v,
            _ => {}
        });
    }

    pub fn text(&mut self, s: &mut Session, field: &str, text: &str) {
        if crate::preset_rows::text(s, PresetKind::Bake, field, text) {
            return;
        }
        let text = text.to_owned();
        s.edit_bake(true, |b| match field {
            "low-suffix" => b.low_suffix = text,
            "high-suffix" => b.high_suffix = text,
            _ => {}
        });
    }

    /// The object chosen to be baked; `None`: all of them.
    fn objects(&self, s: &Session) -> Option<Vec<String>> {
        let names = &s.ws.as_ref()?.surface.object_names;
        Some(vec![names.get(self.scope.checked_sub(1)?)?.clone()])
    }

    /// A button, picker or check box.
    pub fn act(&mut self, s: &mut Session, name: &str, i: i32) {
        if crate::preset_rows::act(s, PresetKind::Bake, name, i) {
            return;
        }
        if let Some(k) = name
            .strip_prefix("high.")
            .and_then(|k| k.parse::<usize>().ok())
        {
            if i < 0 {
                return;
            }
            s.edit_bake(true, |b| {
                if k < b.high_poly.len() {
                    b.high_poly.remove(k);
                }
            });
            return;
        }
        if let Some(k) = name
            .strip_prefix("imported.")
            .and_then(|k| k.parse::<usize>().ok())
        {
            if i >= 0
                && let Some(&kind) = MeshMapKind::ALL.get(k)
            {
                s.drop_mesh_map(kind);
            }
            return;
        }
        let i = i.max(0) as usize;
        if let Some(k) = name
            .strip_prefix("map.")
            .and_then(|k| k.parse::<usize>().ok())
        {
            if let Some(&kind) = MeshMapKind::ALL.get(k) {
                s.edit_bake(true, |b| {
                    let on = b.maps.get_mut(kind);
                    *on = !*on;
                });
            }
            return;
        }
        if let Some(k) = name
            .strip_prefix("show.")
            .and_then(|k| k.parse::<usize>().ok())
        {
            if let Some(&kind) = MeshMapKind::ALL.get(k + i) {
                s.show_mesh_map(kind);
            }
            return;
        }
        match name {
            "add-high" => s.add_high_poly_dialog(),
            "match" => s.edit_bake(true, |b| {
                b.match_mode = if i == 1 {
                    MatchMode::ByName
                } else {
                    MatchMode::Always
                }
            }),
            "smooth-rays" => s.edit_bake(true, |b| b.average_normals = !b.average_normals),
            "skip-backfaces" => s.edit_bake(true, |b| b.ignore_backfaces = !b.ignore_backfaces),
            "clear-cage" => s.edit_bake(true, |b| b.cage = None),
            "show-cage" => s.show_cage(!s.cage_view.on),
            "auto-cage" => s.edit_bake(true, |b| b.auto_cage = !b.auto_cage),
            "skew-ops" => match i {
                0 => s.toggle_skew(),
                _ => s.clear_skew(),
            },
            "skew-edges" => s.edit_bake(true, |b| b.skew_protect_edges = !b.skew_protect_edges),
            "skew-rebake" => s.edit_bake(true, |b| b.skew_rebake = !b.skew_rebake),
            "embed-sources" => s.edit_bake(true, |b| b.embed_sources = !b.embed_sources),
            "choose-cage" => s.choose_cage_dialog(),
            "aa" => s.edit_bake(true, |b| {
                b.antialiasing = (i as u32 + 1).min(MAX_BAKE_ANTIALIASING)
            }),
            "id-source" => {
                if let Some(&src) = IdSource::ALL.get(i) {
                    s.edit_bake(true, |b| b.id_source = src);
                }
            }
            "scope" => self.scope = i,
            "read-as" => self.read_as = i,
            "import-maps" => {
                let kind = self.read_as.checked_sub(1);
                s.import_mesh_maps_dialog(kind.and_then(|k| MeshMapKind::ALL.get(k).copied()));
            }
            "bake-all" => {
                let objects = self.objects(s);
                s.bake_everything(objects);
            }
            "bake-ops" => match i {
                0 => {
                    let objects = self.objects(s);
                    s.bake_objects(objects);
                }
                _ => {
                    let multi =
                        s.ws.as_ref()
                            .is_some_and(|w| w.project.texture_sets.len() > 1);
                    if i == 1 && multi {
                        s.apply_bake_to_all();
                    } else {
                        s.reset_bake();
                    }
                }
            },
            "export" => s.export_mesh_maps_dialog(),
            _ => {}
        }
    }
}
