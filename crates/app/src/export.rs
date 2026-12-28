//! The Export dialog: output folder, preset, file type, size and padding, the Texture Sets to
//! export, the files that will be written (or were), and an editor for the user's presets
//! (which file each output is, and which channel or baked map feeds each of its components).
//! Or the model itself with its textures on it: what kind of file, how fine, and whether the
//! painted height becomes its shape.

use crate::form::Form;
use cadmium_core::export::{EXPORT_SIZES, ExportRequest, planned_files};
use cadmium_core::session::{Level, Session};
use cadmium_export::model::{MAX_SUBDIVISIONS, MAX_TRIANGLES, ModelFormat};
use cadmium_export::preset::{Bits, ExportFormat, Input, MapLayout, OutputMap, Source};
use cadmium_material::normal::NormalConvention;
use cadmium_material::space::ColorSpace;
use std::path::PathBuf;

#[derive(Debug, Default)]
pub struct ExportDialog {
    pub open: bool,
    /// The model is exported, not its textures alone.
    model: bool,
    /// Texture Sets left out of the export (by index), and the project they are of: another
    /// project's sets are all exported again.
    skipped: Vec<usize>,
    skipped_of: Option<u128>,
    /// Feedback from the last preset edit.
    note: Option<String>,
}

/// Files the dialog lists by name (the rest are counted).
const LISTED_FILES: usize = 40;

/// The sources an output can read, as the preset editor offers them: of channels like the project's
/// own, those it has and those `preset` reads.
fn offered(s: &Session, preset: &cadmium_export::preset::ExportPreset) -> Vec<Source> {
    let own =
        s.ws.as_ref()
            .map(|ws| ws.own_channels())
            .unwrap_or_default();
    let read = |x: &Source| {
        let mut inputs = preset.maps.iter().flat_map(|m| &m.inputs);
        inputs.any(|i| i.source == *x)
    };
    let known = |x: &Source| match x.reads() {
        Some(c) => !c.is_custom() || own.contains(&c) || read(x),
        None => true,
    };
    Source::all().into_iter().filter(known).collect()
}

fn size_label(size: u32) -> String {
    if size == 0 {
        "Texture Set size".into()
    } else {
        format!("{size} \u{d7} {size}")
    }
}

impl ExportDialog {
    /// Opens it for the textures, or for the model.
    pub fn show(&mut self, model: bool) {
        self.open = true;
        self.model = model;
    }

    /// The folder exports go to: the last one used, else `textures` next to the project.
    fn folder(s: &Session) -> Option<PathBuf> {
        s.settings.export.folder.clone().or_else(|| {
            s.ws.as_ref()?
                .project_path
                .as_deref()?
                .parent()
                .map(|d| d.join("textures"))
        })
    }

    /// The export the dialog describes.
    fn request(&self, s: &Session) -> Option<ExportRequest> {
        let dir = Self::folder(s)?;
        let mut req = if self.model {
            s.model_request(s.model_path(&dir)?)
        } else {
            s.export_request(dir)
        };
        req.sets.retain(|i| !self.skipped.contains(i));
        Some(req)
    }

    pub fn build(&mut self, s: &Session) -> Form {
        let mut f = Form::default();
        let Some(ws) = &s.ws else {
            match &s.job {
                // An export holds the project while it reads the Texture Sets.
                Some(job) if s.is_exporting() => {
                    f.section("Output");
                    f.hint(&format!(
                        "{}\u{2026} You can go on working once every Texture Set is read.",
                        job.label
                    ));
                    f.buttons("do", &["Cancel export", "Close"], false);
                }
                _ => f.hint("Open a project first."),
            }
            return f;
        };
        if self.skipped_of != Some(ws.project.id.as_u128()) {
            self.skipped_of = Some(ws.project.id.as_u128());
            self.skipped.clear();
        }
        let st = &s.settings.export;
        f.segmented(
            "what",
            "Export",
            &["Textures", "Model"],
            usize::from(self.model),
        );
        f.section("Output");
        let folder = Self::folder(s)
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        f.text("folder", "Folder", &folder);
        f.buttons("browse", &["Choose folder\u{2026}"], true);
        if self.model {
            self.model_rows(&mut f, s);
        } else {
            Self::texture_rows(&mut f, s);
        }
        if !self.model || st.model.textures {
            f.dropdown(
                "size",
                "Size",
                EXPORT_SIZES.iter().map(|&x| size_label(x)).collect(),
                EXPORT_SIZES.iter().position(|&x| x == st.size).unwrap_or(0),
            );
            if st.size > 0
                && ws
                    .project
                    .texture_sets
                    .iter()
                    .any(|t| t.resolution[0].max(t.resolution[1]) < st.size)
            {
                f.hint(
                    "Smaller Texture Sets are repainted at this size. The project is not changed.",
                );
                f.check("bake", "", "Rebake mesh maps at this size", st.bake);
                if !st.bake {
                    f.hint("Existing mesh maps will be enlarged.");
                }
            }
            let tiled = |t: &cadmium_document::TextureSet| {
                let mut any = false;
                t.walk(&mut |l, _| any |= l.tiled.is_some());
                any
            };
            if !self.model && ws.project.texture_sets.iter().any(tiled) {
                f.check("layered", "", "Separate tiled materials", st.layered);
                if st.layered {
                    f.hint("For shaders that tile them: textures without them (_Unique), weights (_Weights) and one repeat of each. The manifest has the formulas.");
                }
            }
            f.slider(
                "padding",
                "Padding",
                st.padding as f32,
                (0.0, 64.0),
                format!("{} px", st.padding),
            );
            if !self.model && s.plugins.exporters().next().is_some() {
                f.section("With the textures");
                for (i, (p, e)) in s.plugins.exporters().enumerate() {
                    let key = cadmium_core::plugins::entry_key(&p.id, &e.name);
                    let label = format!("{}  ({})", e.name, p.name());
                    f.check(
                        &format!("plugin.{i}"),
                        "",
                        &label,
                        st.plugins.contains(&key),
                    );
                    if !e.info.is_empty() {
                        f.hint(&e.info);
                    }
                }
            }
            f.section(if self.model {
                "Textures of"
            } else {
                "Texture Sets"
            });
            for (i, set) in ws.project.texture_sets.iter().enumerate() {
                f.check(
                    &format!("set.{i}"),
                    "",
                    &format!("{}  ({})", set.material, ws.resolution_label(i)),
                    !self.skipped.contains(&i),
                );
            }
        }

        let exporting = s.is_exporting();
        // The preset's editor comes before the list of files: that list can be long.
        if !self.model && st.is_user_preset(&st.chosen().name) {
            self.preset_editor(&mut f, s);
        }
        self.files(&mut f, s);
        f.foot();
        if let Some(p) = s.bake_progress().filter(|_| exporting) {
            f.hint(&format!("Exporting\u{2026} {:.0}%", p.fraction() * 100.0));
        }
        if Self::folder(s).is_none() {
            f.hint("Choose an output folder first.");
        }
        f.buttons(
            "do",
            &[if exporting { "Cancel export" } else { "Export" }, "Close"],
            false,
        )
        .primary();
        f
    }

    /// What kind of model file, and how its mesh is written.
    fn model_rows(&self, f: &mut Form, s: &Session) {
        let Some(ws) = &s.ws else { return };
        let m = &s.settings.export.model;
        f.dropdown(
            "m-format",
            "File type",
            ModelFormat::ALL.map(|x| x.label().to_owned()).to_vec(),
            ModelFormat::ALL
                .iter()
                .position(|x| *x == m.format)
                .unwrap_or(0),
        );
        f.check("m-textures", "", "Include textures", m.textures);
        if m.format.has_polygons() && m.subdivide == 0 {
            f.check("m-polygons", "", "Keep quads and n-gons", m.polygons);
        }
        let count = (ws.surface.triangles.len() as u64) << (2 * m.subdivide.min(MAX_SUBDIVISIONS));
        f.slider(
            "m-subdivide",
            "Subdivide",
            m.subdivide as f32,
            (0.0, MAX_SUBDIVISIONS as f32),
            if m.subdivide == 0 {
                "Off".into()
            } else {
                format!("{}\u{d7}", 1u32 << (2 * m.subdivide.min(MAX_SUBDIVISIONS)))
            },
        );
        f.check("m-relief", "", "Displace by painted height", m.relief);
        if m.relief {
            let depth = m.relief_depth * ws.model_size();
            f.log_slider(
                "m-depth",
                "Relief depth",
                m.relief_depth,
                (0.0005, 0.5),
                s.length(depth),
            );
        }
        if m.subdivide > 0 || m.relief {
            f.hint(&if count > MAX_TRIANGLES {
                format!("{count} triangles: at most {MAX_TRIANGLES} can be written.")
            } else {
                let hint = if m.relief {
                    " Displacement needs a fine mesh."
                } else {
                    ""
                };
                format!("{count} triangles.{hint}")
            });
        }
    }

    /// Which preset the textures are written with, and what kind of files they are.
    fn texture_rows(f: &mut Form, s: &Session) {
        let st = &s.settings.export;
        let presets = st.all_presets();
        let chosen = st.chosen();
        let index = presets
            .iter()
            .position(|p| p.name == chosen.name)
            .unwrap_or(0);
        f.dropdown(
            "preset",
            "Preset",
            presets.iter().map(|p| p.name.clone()).collect(),
            index,
        );
        let user = st.is_user_preset(&chosen.name);
        if user {
            f.buttons("preset-ops", &["Duplicate", "Delete preset"], true);
        } else {
            f.buttons("preset-ops", &["Duplicate to edit"], true);
        }
        f.buttons(
            "preset-files",
            &["Save as a file\u{2026}", "Load a file\u{2026}"],
            true,
        );
        f.dropdown(
            "format",
            "File type",
            ExportFormat::ALL
                .iter()
                .map(|x| x.label().to_owned())
                .collect(),
            ExportFormat::ALL
                .iter()
                .position(|&x| x == st.format)
                .unwrap_or(0),
        );
        f.dropdown(
            "space",
            "Colors in",
            ColorSpace::ALL.map(|c| c.label().to_owned()).to_vec(),
            ColorSpace::ALL
                .iter()
                .position(|c| *c == st.color_space)
                .unwrap_or(0),
        );
        if st.color_space.is_linear() && st.format != ExportFormat::Exr {
            f.hint("8 bits band in the dark parts of linear light. Use 16-bit maps or EXR.");
        }
        match st.format {
            ExportFormat::Jpeg => {
                f.slider(
                    "quality",
                    "Quality",
                    f32::from(st.quality),
                    (1.0, 100.0),
                    st.quality.to_string(),
                );
                f.hint("JPEG degrades normal and packed maps. Maps with alpha are written as PNG.");
            }
            ExportFormat::Exr => {
                f.hint("Colors are written linear. 16-bit maps become 32-bit, others 16-bit.");
            }
            _ => {}
        }
    }

    /// What was written, or what will be.
    fn files(&self, f: &mut Form, s: &Session) {
        let exporting = s.is_exporting();
        match &s.last_export {
            Some(Ok(report)) if !exporting => {
                let count = report.files.len() + report.model.len();
                let files = if count == 1 { "file" } else { "files" };
                f.section(&format!("Written ({count} {files})"));
                for path in &report.model {
                    f.info("Model", &path.display().to_string());
                }
                for file in report.files.iter().take(LISTED_FILES) {
                    let name = file
                        .path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    f.info(
                        &file.texture_set,
                        &format!(
                            "{name}  \u{b7}  {}\u{d7}{} {}-bit",
                            file.width, file.height, file.bits
                        ),
                    );
                }
                if report.files.len() > LISTED_FILES {
                    f.hint(&format!(
                        "\u{2026} and {} more.",
                        report.files.len() - LISTED_FILES
                    ));
                }
                if let Some(manifest) = &report.manifest {
                    f.hint(&format!("Manifest: {}", manifest.display()));
                }
            }
            _ => {
                let folder = Self::folder(s).unwrap_or_default();
                if self.model {
                    if let Some(path) = s.model_path(&folder) {
                        f.section("File");
                        f.info("Model", &path.display().to_string());
                        let m = &s.settings.export.model;
                        if m.textures && !m.format.holds_textures() {
                            f.hint("Textures go into a folder beside it.");
                        }
                    }
                    return;
                }
                let mut req = s.export_request(folder);
                req.sets.retain(|i| !self.skipped.contains(i));
                let files = planned_files(s, &req);
                f.section(&format!("Files ({})", files.len()));
                if files.is_empty() {
                    f.hint("Nothing to write: tick a Texture Set, or add an output to the preset.");
                }
                if let Some(name) = cadmium_core::export::clashing_file(&files) {
                    f.hint(&format!(
                        "Two outputs have the same file name, {name}. Rename one, or add $textureSet."
                    ));
                }
                for (set, name) in files.iter().take(LISTED_FILES) {
                    f.info(set, name);
                }
                if files.len() > LISTED_FILES {
                    f.hint(&format!(
                        "\u{2026} and {} more.",
                        files.len() - LISTED_FILES
                    ));
                }
            }
        }
    }

    fn preset_editor(&self, f: &mut Form, s: &Session) {
        let p = s.settings.export.chosen();
        f.section("Preset");
        f.text("p-name", "Name", &p.name);
        f.segmented(
            "p-normal",
            "Normal maps",
            &["OpenGL (Y+)", "DirectX (Y\u{2212})"],
            usize::from(p.normal == NormalConvention::DirectX),
        );
        if let Some(note) = &self.note {
            f.hint(note);
        }
        // (The project's own channels by its names; those it has no use for are not offered, unless
        // the preset reads them.)
        let sources = offered(s, &p);
        let labels: Vec<String> = sources
            .iter()
            .map(|x| x.label(&|c| s.channel_name(c)))
            .collect();
        for (m, map) in p.maps.iter().enumerate() {
            f.section(&format!("Output {}", m + 1));
            f.text(&format!("map.{m}.name"), "File", &map.name);
            f.segmented(
                &format!("map.{m}.layout"),
                "Layout",
                &MapLayout::ALL.map(MapLayout::label),
                MapLayout::ALL
                    .iter()
                    .position(|&l| l == map.layout)
                    .unwrap_or(0),
            );
            f.segmented(
                &format!("map.{m}.bits"),
                "Bits",
                &Bits::ALL.map(Bits::label),
                Bits::ALL.iter().position(|&b| b == map.bits).unwrap_or(0),
            );
            let names = ["R", "G", "B", "A"];
            for (k, name) in names.iter().enumerate().take(map.layout.components()) {
                let input = map.input(k);
                let label = if map.layout == MapLayout::Gray {
                    "Value"
                } else {
                    name
                };
                f.dropdown(
                    &format!("map.{m}.src.{k}"),
                    label,
                    labels.clone(),
                    sources.iter().position(|&x| x == input.source).unwrap_or(0),
                );
                f.check(
                    &format!("map.{m}.inv.{k}"),
                    "",
                    "Invert (1 \u{2212} value)",
                    input.invert,
                )
                .indented(1);
            }
            f.buttons(&format!("map.{m}.ops"), &["Remove output"], true);
        }
        f.buttons("add-map", &["Add output"], false);
        f.hint("File names can use $project, $textureSet and $channel. Outputs whose channels a Texture Set lacks are skipped.");
    }

    pub fn edit(&mut self, s: &mut Session, id: &str, v: f32) {
        let st = &mut s.settings.export;
        match id {
            "padding" => st.padding = v.round().clamp(0.0, 64.0) as u32,
            "quality" => st.quality = v.round().clamp(1.0, 100.0) as u8,
            "m-subdivide" => {
                st.model.subdivide = v.round().clamp(0.0, MAX_SUBDIVISIONS as f32) as u32;
            }
            "m-depth" => st.model.relief_depth = 10f32.powf(v).clamp(0.0001, 1.0),
            _ => {}
        }
    }

    pub fn act(&mut self, s: &mut Session, id: &str, i: i32) {
        let i = i.max(0) as usize;
        if let Some(k) = id.strip_prefix("plugin.").and_then(|k| k.parse().ok()) {
            let named = s.plugins.exporters().nth(k);
            let key = named.map(|(p, e)| cadmium_core::plugins::entry_key(&p.id, &e.name));
            if let Some(key) = key {
                let chosen = &mut s.settings.export.plugins;
                match chosen.iter().position(|c| *c == key) {
                    Some(at) => drop(chosen.remove(at)),
                    None => chosen.push(key),
                }
            }
            return;
        }
        let st = &mut s.settings.export;
        match id {
            "what" => {
                self.model = i == 1;
                if !s.is_exporting() {
                    s.last_export = None;
                }
            }
            "m-format" => st.model.format = ModelFormat::ALL[i.min(ModelFormat::ALL.len() - 1)],
            "m-textures" => st.model.textures = !st.model.textures,
            "m-polygons" => st.model.polygons = !st.model.polygons,
            "bake" => st.bake = !st.bake,
            "layered" => st.layered = !st.layered,
            "m-relief" => st.model.relief = !st.model.relief,
            "browse" => {
                let mut dialog =
                    cadmium_core::dialog::FileDialog::new().set_title("Export textures to folder");
                if let Some(dir) = Self::folder(s) {
                    dialog = dialog.set_directory(dir);
                }
                if let Some(dir) = dialog.pick_folder() {
                    s.settings.export.folder = Some(dir);
                }
            }
            "preset" => {
                if let Some(p) = st.all_presets().get(i) {
                    st.preset = p.name.clone();
                    self.note = None;
                }
            }
            "preset-files" if i == 0 => s.save_export_preset_dialog(),
            "preset-files" => {
                s.load_export_presets_dialog();
                self.note = None;
            }
            "preset-ops" if i == 0 => {
                let name = st.duplicate_chosen();
                self.note = Some(format!("Created \u{201c}{name}\u{201d}."));
            }
            "preset-ops" => {
                let name = st.preset.clone();
                st.delete_preset(&name);
                s.notify(
                    Level::Info,
                    format!("Deleted export preset \u{201c}{name}\u{201d}."),
                );
            }
            "format" => st.format = ExportFormat::ALL[i.min(ExportFormat::ALL.len() - 1)],
            "space" => st.color_space = ColorSpace::ALL.get(i).copied().unwrap_or_default(),
            "size" => st.size = EXPORT_SIZES[i.min(EXPORT_SIZES.len() - 1)],
            "do" if i == 0 => self.export(s),
            "do" => self.open = false,
            "add-map" => {
                let name = st.preset.clone();
                if let Some(p) = st.user_preset_mut(&name) {
                    let n = p.maps.len() + 1;
                    p.maps.push(OutputMap::new(
                        &format!("$textureSet_Output{n}"),
                        MapLayout::Gray,
                        vec![Input::new(Source::channel(
                            cadmium_material::Channel::Roughness,
                        ))],
                    ));
                }
            }
            "p-normal" => {
                let name = st.preset.clone();
                if let Some(p) = st.user_preset_mut(&name) {
                    p.normal = if i == 1 {
                        NormalConvention::DirectX
                    } else {
                        NormalConvention::OpenGl
                    };
                }
            }
            _ => {
                if let Some(rest) = id.strip_prefix("set.")
                    && let Ok(set) = rest.parse::<usize>()
                {
                    if !self.skipped.contains(&set) {
                        self.skipped.push(set);
                    } else {
                        self.skipped.retain(|&x| x != set);
                    }
                } else if let Some(rest) = id.strip_prefix("map.") {
                    self.edit_map(s, rest, i);
                }
            }
        }
    }

    /// `rest` is `<map>.<field>[.<component>]`.
    fn edit_map(&mut self, s: &mut Session, rest: &str, i: usize) {
        let parts: Vec<&str> = rest.split('.').collect();
        let (Some(m), Some(field)) = (
            parts.first().and_then(|x| x.parse::<usize>().ok()),
            parts.get(1),
        ) else {
            return;
        };
        let k = parts.get(2).and_then(|x| x.parse::<usize>().ok());
        let name = s.settings.export.preset.clone();
        let sources = offered(s, &s.settings.export.chosen());
        let Some(p) = s.settings.export.user_preset_mut(&name) else {
            return;
        };
        if *field == "ops" {
            if m < p.maps.len() {
                p.maps.remove(m);
            }
            return;
        }
        let Some(map) = p.maps.get_mut(m) else { return };
        // Keep one input per component.
        let fill = |map: &mut OutputMap| {
            let n = map.layout.components();
            while map.inputs.len() < n {
                let k = map.inputs.len();
                map.inputs.push(map.input(k));
            }
            map.inputs.truncate(n);
        };
        match (*field, k) {
            ("layout", _) => {
                map.layout = MapLayout::ALL[i.min(2)];
                fill(map);
            }
            ("bits", _) => map.bits = Bits::ALL[i.min(2)],
            ("src", Some(k)) => {
                fill(map);
                if let (Some(input), Some(&src)) = (map.inputs.get_mut(k), sources.get(i)) {
                    input.source = src;
                }
            }
            ("inv", Some(k)) => {
                fill(map);
                if let Some(input) = map.inputs.get_mut(k) {
                    input.invert = !input.invert;
                }
            }
            _ => {}
        }
    }

    pub fn text(&mut self, s: &mut Session, id: &str, text: &str) {
        let text = text.trim();
        if id == "folder" {
            let path = PathBuf::from(text);
            if text.is_empty() {
                s.settings.export.folder = None;
            } else if path.is_absolute() {
                s.settings.export.folder = Some(path);
            } else {
                // (A relative path would be relative to wherever Cadmium was started from.)
                s.notify(
                    Level::Warn,
                    format!("\u{201c}{text}\u{201d} is not a full path."),
                );
            }
            return;
        }
        let name = s.settings.export.preset.clone();
        if id == "p-name" {
            if text == name {
                return;
            }
            self.note = Some(if s.settings.export.rename_preset(&name, text) {
                format!("Renamed to \u{201c}{text}\u{201d}.")
            } else {
                format!("\u{201c}{text}\u{201d} is empty or already used.")
            });
            return;
        }
        if let Some(rest) = id.strip_prefix("map.")
            && let Some(m) = rest
                .strip_suffix(".name")
                .and_then(|x| x.parse::<usize>().ok())
            && let Some(map) = s
                .settings
                .export
                .user_preset_mut(&name)
                .and_then(|p| p.maps.get_mut(m))
            && !text.is_empty()
        {
            map.name = text.to_owned();
        }
    }

    fn export(&mut self, s: &mut Session) {
        if s.is_exporting() {
            s.cancel_bake();
            return;
        }
        match self.request(s) {
            Some(req) => {
                s.settings.export.folder = Some(req.dir.clone());
                s.last_export = None;
                s.start_export(req);
            }
            None => s.notify(Level::Warn, "Choose an output folder first."),
        }
    }
}
