//! Texture export through presets: the export settings kept between sessions, the user's own
//! presets, and the background export job. The composited channels are read back here, on the
//! thread that owns the GPU, and reduced to the encoded planes the chosen preset reads; packing,
//! padding, resizing and writing the files run in the background with progress and cancel.
//!
//! An export is of the project as it was when it began. Every chosen Texture Set is read
//! first, one per frame, while the session holds the workspace (as it does while a Texture
//! Set is rebuilt): nothing can be edited until the last is read, and what is edited after
//! that is not in the files. Only an export whose planes would not fit in memory together
//! (several 8K sets) is read as the writer catches up instead, at most two sets ahead: edits
//! made meanwhile then reach the sets not yet read, and the log says so.
//!
//! A Texture Set that is worked on smaller than the files are to be is made again at that size
//! for the export, a UDIM tile at a time (see [`crate::enlarge`]).

use crate::enlarge::Enlarged;
use crate::layered::{self, Apart, Writing};
use crate::session::{Level, Session};
use crate::words::counted;
use crate::workspace::{BakeShared, Workspace};
use cadmium_document::MeshMapKind;
use cadmium_export::model::{
    self, HeightField, MaterialFiles, ModelFormat, ModelOptions, Role, Solid,
};
use cadmium_export::preset::Coding;
use cadmium_export::preset::{
    self, ExportFormat, ExportPreset, Input, MapLayout, OutputMap, Plane, SetData, Source,
    WriteOptions, WrittenFile,
};
use cadmium_material::Channel;
use cadmium_painting::DirtyRect;
use glam::Vec4;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Sender;

/// Output sizes offered for exports (0: each Texture Set's own resolution).
pub const EXPORT_SIZES: [u32; 7] = [0, 256, 512, 1024, 2048, 4096, 8192];

/// Export choices remembered between sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportSettings {
    /// Name of the chosen preset (built-in or the user's).
    pub preset: String,
    pub format: ExportFormat,
    /// Output edge length; 0 keeps each Texture Set's resolution. Texture Sets that are worked on
    /// smaller are painted again at this size.
    pub size: u32,
    /// Bake the mesh maps of those at this size, too.
    pub bake: bool,
    /// Gutter padding, in texels.
    pub padding: u32,
    /// Of JPEG files, from 1 to 100.
    pub quality: u8,
    /// The space colours are written in.
    pub color_space: cadmium_material::space::ColorSpace,
    /// The last output folder.
    pub folder: Option<PathBuf>,
    /// Tiled materials are written apart ([`ExportRequest::layered`]).
    pub layered: bool,
    /// The user's presets.
    pub presets: Vec<ExportPreset>,
    /// How the model itself is exported.
    pub model: ModelSettings,
    /// What plugins write with the textures: their exporters, as `plugin/name`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub plugins: Vec<String>,
}

/// How the model is exported.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelSettings {
    pub format: ModelFormat,
    /// With its textures, or the mesh and its UVs alone.
    pub textures: bool,
    /// Faces keep all their corners, where the format can.
    pub polygons: bool,
    /// Every triangle is cut into four, this many times.
    pub subdivide: u32,
    /// The painted height becomes the model's shape.
    pub relief: bool,
    /// How far from the lowest to the highest, as a share of the model's size.
    pub relief_depth: f32,
}

impl Default for ModelSettings {
    fn default() -> Self {
        ModelSettings {
            format: ModelFormat::Glb,
            textures: true,
            polygons: true,
            subdivide: 0,
            relief: false,
            relief_depth: 0.02,
        }
    }
}

/// The model to write with an export.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelRequest {
    pub path: PathBuf,
    pub format: ModelFormat,
    pub textures: bool,
    pub options: ModelOptions,
}

/// The textures a model file of `format` has, and what each is on it.
fn model_maps(format: ModelFormat) -> Vec<(Role, OutputMap)> {
    let one = |channel| vec![Input::new(Source::channel(channel))];
    let three = |channel| -> Vec<Input> {
        (0..3)
            .map(|component| Input::new(Source::Channel { channel, component }))
            .collect()
    };
    let map = |role, name: &str, layout, inputs| {
        let map = OutputMap::new(&format!("$textureSet_{name}"), layout, inputs);
        (role, map)
    };
    let normal = map(
        Role::Normal,
        "Normal",
        MapLayout::Rgb,
        three(Channel::Normal),
    );
    let emissive = map(
        Role::Emissive,
        "Emissive",
        MapLayout::Rgb,
        three(Channel::Emissive),
    );
    if matches!(format, ModelFormat::Obj | ModelFormat::Fbx) {
        return vec![
            map(
                Role::BaseColor,
                "BaseColor",
                MapLayout::Rgb,
                three(Channel::BaseColor),
            ),
            map(
                Role::Roughness,
                "Roughness",
                MapLayout::Gray,
                one(Channel::Roughness),
            ),
            map(
                Role::Metallic,
                "Metallic",
                MapLayout::Gray,
                one(Channel::Metallic),
            ),
            normal,
            emissive,
            map(
                Role::Opacity,
                "Opacity",
                MapLayout::Gray,
                one(Channel::Opacity),
            ),
        ];
    }
    let mut color = three(Channel::BaseColor);
    color.extend(one(Channel::Opacity));
    let mut orm = vec![Input::new(Source::Occlusion)];
    orm.extend(one(Channel::Roughness));
    orm.extend(one(Channel::Metallic));
    let with = |color: Channel, value: Channel| -> Vec<Input> {
        let mut v = three(color);
        v.extend(one(value));
        v
    };
    let zero = || Input::new(Source::Zero);
    let pair = |a: Channel, b: Channel| -> Vec<Input> {
        vec![
            Input::new(Source::channel(a)),
            Input::new(Source::channel(b)),
            zero(),
        ]
    };
    // What glTF's extensions and OpenPBR in USD hold (maps without their channels are left out).
    let mut others = vec![
        map(
            Role::Specular,
            "Specular",
            MapLayout::Rgba,
            with(Channel::SpecularColor, Channel::SpecularLevel),
        ),
        map(
            Role::Coat,
            "Coat",
            MapLayout::Rgb,
            pair(Channel::Coat, Channel::CoatRoughness),
        ),
        map(
            Role::ThinFilm,
            "ThinFilm",
            MapLayout::Rgb,
            pair(Channel::ThinFilm, Channel::ThinFilmThickness),
        ),
        map(
            Role::Anisotropy,
            "Anisotropy",
            MapLayout::Rgb,
            vec![
                Input::new(Source::AnisotropyDirection { component: 0 }),
                Input::new(Source::AnisotropyDirection { component: 1 }),
                Input::new(Source::channel(Channel::Anisotropy)),
            ],
        ),
    ];
    if matches!(format, ModelFormat::Glb | ModelFormat::Gltf) {
        let mut sheen: Vec<Input> = (0..3)
            .map(|component| Input::new(Source::Sheen { component }))
            .collect();
        sheen.extend(one(Channel::FuzzRoughness));
        others.push(map(Role::Sheen, "Sheen", MapLayout::Rgba, sheen));
        others.push(map(
            Role::Transmission,
            "Transmission",
            MapLayout::Gray,
            one(Channel::Transmission),
        ));
    } else {
        others.extend([
            map(
                Role::CoatColor,
                "CoatColor",
                MapLayout::Rgb,
                three(Channel::CoatColor),
            ),
            map(
                Role::Fuzz,
                "Fuzz",
                MapLayout::Rgba,
                with(Channel::FuzzColor, Channel::Fuzz),
            ),
            map(
                Role::FuzzRoughness,
                "FuzzRoughness",
                MapLayout::Gray,
                one(Channel::FuzzRoughness),
            ),
            map(
                Role::Subsurface,
                "Subsurface",
                MapLayout::Rgba,
                with(Channel::SubsurfaceColor, Channel::Subsurface),
            ),
            map(
                Role::Transmission,
                "Transmission",
                MapLayout::Rgba,
                with(Channel::TransmissionColor, Channel::Transmission),
            ),
        ]);
    }
    let mut maps = vec![
        map(Role::BaseColor, "BaseColor", MapLayout::Rgba, color),
        map(Role::Orm, "OcclusionRoughnessMetallic", MapLayout::Rgb, orm),
        normal,
        emissive,
    ];
    maps.extend(others);
    maps
}

/// A folder for files on their way into another, gone with them when it is done.
struct Passing(PathBuf);

impl Passing {
    fn new() -> Result<Passing, String> {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let name = format!(
            "cadmium-model-{}-{}",
            std::process::id(),
            COUNT.fetch_add(1, Ordering::Relaxed)
        );
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir(&dir).map_err(|e| format!("{} cannot be made: {e}", dir.display()))?;
        Ok(Passing(dir))
    }
}

impl Drop for Passing {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.0) {
            log::warn!("{} is left behind: {e}", self.0.display());
        }
    }
}

impl Default for ExportSettings {
    fn default() -> Self {
        ExportSettings {
            preset: preset::builtin_presets()[0].name.clone(),
            format: ExportFormat::Png,
            size: 0,
            bake: true,
            padding: 16,
            quality: preset::JPEG_QUALITY,
            color_space: Default::default(),
            folder: None,
            layered: false,
            presets: Vec::new(),
            model: ModelSettings::default(),
            plugins: Vec::new(),
        }
    }
}

/// What files with an export preset end in.
pub const PRESET_EXTENSION: &str = "cdexport";
/// Most output maps a preset from a file may have, and the largest file that is read.
const MOST_MAPS: usize = 256;
const MOST_BYTES: u64 = 4 << 20;

/// An export preset as a file, to give to others.
#[derive(Serialize, Deserialize)]
struct PresetFile {
    /// The version of what follows.
    cadmium_export_preset: u32,
    preset: ExportPreset,
}

pub fn is_preset_file(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(PRESET_EXTENSION))
}

/// Writes `preset` to a file others can load.
pub fn write_preset(path: &Path, preset: &ExportPreset) -> Result<(), String> {
    let file = PresetFile {
        cadmium_export_preset: 1,
        preset: preset.clone(),
    };
    let text = serde_json::to_string_pretty(&file).map_err(|e| e.to_string())?;
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Reads a preset from a file written by [`write_preset`].
pub fn read_preset(path: &Path) -> Result<ExportPreset, String> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let bad = |e: &str| format!("\u{201c}{name}\u{201d} is not an export preset: {e}");
    let size = std::fs::metadata(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    if size > MOST_BYTES {
        return Err(bad("it is too large"));
    }
    let text = std::fs::read_to_string(path).map_err(|e| bad(&e.to_string()))?;
    let file: serde_json::Value = serde_json::from_str(&text).map_err(|e| bad(&e.to_string()))?;
    match file["cadmium_export_preset"].as_u64() {
        Some(1) => {}
        Some(_) => return Err(bad("it was made by a newer Cadmium")),
        None => return Err(bad("it does not say it is one")),
    }
    let PresetFile { mut preset, .. } =
        serde_json::from_value(file).map_err(|e| bad(&e.to_string()))?;
    if preset.maps.is_empty() || preset.maps.len() > MOST_MAPS {
        return Err(bad(&format!("it has {} maps", preset.maps.len())));
    }
    if preset.name.trim().is_empty() {
        let stem = path.file_stem().unwrap_or_default();
        preset.name = stem.to_string_lossy().into_owned();
    }
    preset.name = preset.name.trim().to_owned();
    Ok(preset)
}

impl ExportSettings {
    /// Takes `preset` among the user's and chooses it; by another name where there is another one
    /// called that. Returns the name.
    pub fn add_preset(&mut self, mut preset: ExportPreset) -> String {
        let all = self.all_presets();
        // (The same one again is the one there is.)
        if !all.contains(&preset) {
            let taken = |n: &str| all.iter().any(|p| p.name == n);
            if taken(&preset.name) {
                let base = preset.name.clone();
                let mut numbered = (2..).map(|k| format!("{base} {k}"));
                preset.name = numbered.find(|n| !taken(n)).unwrap_or(base);
            }
            self.presets.push(preset.clone());
        }
        self.preset = preset.name.clone();
        preset.name
    }

    /// Built-in presets, then the user's.
    pub fn all_presets(&self) -> Vec<ExportPreset> {
        let mut all = preset::builtin_presets();
        all.extend(self.presets.iter().cloned());
        all
    }

    /// The chosen preset (the first built-in one if it no longer exists).
    pub fn chosen(&self) -> ExportPreset {
        let all = self.all_presets();
        all.iter()
            .find(|p| p.name == self.preset)
            .cloned()
            .unwrap_or_else(|| all[0].clone())
    }

    /// Whether `name` is one of the user's presets (editable).
    pub fn is_user_preset(&self, name: &str) -> bool {
        self.presets.iter().any(|p| p.name == name)
    }

    /// Copies the chosen preset as a new user preset with a unique name and chooses it.
    pub fn duplicate_chosen(&mut self) -> String {
        let mut copy = self.chosen();
        let base = copy.name.trim_end_matches(" (copy)").to_owned();
        let all: Vec<String> = self.all_presets().into_iter().map(|p| p.name).collect();
        let mut name = format!("{base} (copy)");
        let mut n = 2;
        while all.contains(&name) {
            name = format!("{base} (copy {n})");
            n += 1;
        }
        copy.name = name.clone();
        self.presets.push(copy);
        self.preset = name.clone();
        name
    }

    /// Deletes the user's preset `name`; the first built-in preset is chosen if it was.
    pub fn delete_preset(&mut self, name: &str) {
        self.presets.retain(|p| p.name != name);
        if self.preset == name {
            self.preset = preset::builtin_presets()[0].name.clone();
        }
    }

    /// Renames the user's preset `from` (names stay unique; returns false if taken or empty).
    pub fn rename_preset(&mut self, from: &str, to: &str) -> bool {
        let to = to.trim();
        if to.is_empty() || self.all_presets().iter().any(|p| p.name == to) {
            return false;
        }
        match self.presets.iter_mut().find(|p| p.name == from) {
            Some(p) => {
                p.name = to.to_owned();
                if self.preset == from {
                    self.preset = to.to_owned();
                }
                true
            }
            None => false,
        }
    }

    /// The user's preset `name`, for editing.
    pub fn user_preset_mut(&mut self, name: &str) -> Option<&mut ExportPreset> {
        self.presets.iter_mut().find(|p| p.name == name)
    }
}

/// One export run.
#[derive(Debug, Clone)]
pub struct ExportRequest {
    pub dir: PathBuf,
    pub preset: ExportPreset,
    /// Texture Set indices.
    pub sets: Vec<usize>,
    pub options: WriteOptions,
    /// The model with these textures on it, in place of the textures alone (they are made as its
    /// format needs them, whatever the preset).
    pub model: Option<ModelRequest>,
    /// Bake the mesh maps at the size of the files, where that is larger than what is worked on
    /// (they are enlarged otherwise).
    pub bake: bool,
    /// Texture Sets with tiled materials are written as what is not theirs, their weights, and one
    /// repeat of each (not for a model: its format has nothing for them).
    pub layered: bool,
    /// What plugins write afterwards (`plugin/name`).
    pub plugins: Vec<String>,
}

/// What is read of a Texture Set for an export.
struct ReadSet {
    data: SetData,
    /// Its tiled materials, where they are written apart.
    apart: Option<Box<Apart>>,
}

/// The parts of Texture Set `set` an export at `size` reads.
fn parts_of(ws: &Workspace, set: usize, size: Option<u32>) -> Vec<Part> {
    let by = ws.doublings(set, size);
    match ws.udim_layout(set) {
        Some(l) if by > 0 => l
            .tiles
            .iter()
            .map(|&t| Part {
                set,
                tile: Some(t),
                by,
            })
            .collect(),
        _ => vec![Part {
            set,
            tile: None,
            by,
        }],
    }
}

impl ExportRequest {
    /// What is read of each Texture Set: what the maps need, and the height for the model's shape.
    /// Whether tiled materials are written apart.
    fn apart(&self) -> bool {
        self.layered && self.model.is_none()
    }

    fn reading(&self) -> ExportPreset {
        let mut preset = self.preset.clone();
        if self
            .model
            .as_ref()
            .is_some_and(|m| m.options.displace.is_some())
        {
            let height = Input::new(Source::channel(Channel::Height));
            preset
                .maps
                .push(OutputMap::new("height", MapLayout::Gray, vec![height]));
        }
        preset
    }
}

/// What an export wrote.
#[derive(Debug, Clone, PartialEq)]
pub struct ExportReport {
    pub dir: PathBuf,
    /// The textures (none, where they are inside the model's file).
    pub files: Vec<WrittenFile>,
    /// The list of the textures as a file (not for a model, which names them itself).
    pub manifest: Option<PathBuf>,
    /// The model's files, itself first.
    pub model: Vec<PathBuf>,
    /// The preset it was made with.
    pub preset: String,
    /// What plugins are to write with it (`plugin/name`).
    pub plugins: Vec<String>,
}

/// What an export reads at a time: a Texture Set, or a UDIM tile of one that is made larger than
/// it is worked on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Part {
    set: usize,
    tile: Option<u32>,
    /// How many times it is doubled (0: it is read as it is).
    by: u32,
}

/// The slot the graphics card paints enlarged Texture Sets in.
const ENLARGED_SLOT: usize = usize::MAX;

/// A Texture Set being enlarged in the background.
type Making = (
    std::sync::mpsc::Receiver<Result<Enlarged, String>>,
    Arc<cadmium_baking::Progress>,
);

/// Texture Sets a running export has still to read. They are read on the thread that owns the
/// GPU: all of them first while the workspace is held, or (an export too large for that) each
/// once the writer has at most one set left before it.
pub(crate) struct ExportFeed {
    preset: ExportPreset,
    coding: Coding,
    /// Tiled materials are written apart.
    layered: bool,
    sets: VecDeque<Part>,
    /// Bake the mesh maps of what is enlarged, and what those bakes use together.
    bake: Option<Arc<BakeShared>>,
    making: Option<Making>,
    tx: Sender<Result<ReadSet, String>>,
    /// Sets sent to the writer.
    read: usize,
    /// Sets the writer has finished with.
    written: Arc<AtomicUsize>,
    /// Sets the export reads in all.
    total: usize,
    /// Every set is read before anything can be edited: between reads the workspace is kept
    /// here, out of the session's (and so the interface's) reach.
    snapshot: bool,
    held: Option<Box<crate::workspace::Workspace>>,
}

/// The most memory the planes of an export may take for all its Texture Sets to be read
/// before any is written (an export of the project as it was when it began).
pub const SNAPSHOT_BYTES: u64 = 2 << 30;

/// The job's label while it writes.
const EXPORT_LABEL: &str = "Exporting textures";

/// Most sets read and not yet written: one being written and one waiting.
const SETS_IN_FLIGHT: usize = 2;

/// A file name two of `files` (the result of [`planned_files`]) share, if any: the second
/// would be written over the first. Names differing only in case are one file on Windows and
/// macOS.
pub fn clashing_file(files: &[(String, String)]) -> Option<&str> {
    let mut seen = std::collections::HashSet::new();
    files
        .iter()
        .find(|(_, name)| !seen.insert(name.to_lowercase()))
        .map(|(_, name)| name.as_str())
}

/// The files an export would write: (Texture Set, file name).
pub fn planned_files(s: &Session, req: &ExportRequest) -> Vec<(String, String)> {
    let Some(ws) = &s.ws else { return Vec::new() };
    let project = ws.export_name();
    let preset = req.preset.named(&|c| ws.project.channel_name(c));
    let mut out = Vec::new();
    for &i in &req.sets {
        let Some(set) = ws.project.texture_sets.get(i) else {
            continue;
        };
        let tiles: Vec<Option<u32>> = match ws.udim_layout(i) {
            Some(l) => l.tiles.iter().map(|&t| Some(t)).collect(),
            None => vec![None],
        };
        if req.apart() {
            let stack = ws.stack(i);
            let tiled = ws.evaluators[i].tiled(stack);
            if !tiled.is_empty() {
                let how = (project.as_str(), &preset, req);
                let relief = stack.height_scale;
                let (name, channels) = (&set.material, &set.channels);
                out.extend(layered::planned(
                    name, &tiled, relief, &tiles, channels, how,
                ));
                continue;
            }
        }
        let maps = preset.maps.iter();
        for map in maps.filter(|m| m.applies_to(&set.channels)) {
            for &udim in &tiles {
                out.push((
                    set.material.clone(),
                    preset::map_file_name(map, &project, &set.material, req.options.format, udim),
                ));
            }
        }
    }
    out
}

/// What a model needs to know of the Texture Sets that were read for it, by material.
#[derive(Default)]
struct About {
    files: std::collections::BTreeMap<u32, MaterialFiles>,
    heights: HashMap<u32, HeightField>,
}

impl About {
    /// Notes the textures `written` of the Texture Set `d`, how solid it is and its height.
    fn note(
        &mut self,
        m: &ModelRequest,
        scene: &cadmium_mesh::Scene,
        mut d: SetData,
        written: &[WrittenFile],
        preset: &ExportPreset,
        project: &str,
    ) {
        let Some(material) = scene.materials.iter().position(|x| x.name == d.name) else {
            return;
        };
        let material = material as u32;
        let mut files = MaterialFiles::default();
        for ((role, _), map) in model_maps(m.format).iter().zip(&preset.maps) {
            for (udim, _) in d.regions() {
                let name = preset::map_file_name(map, project, &d.name, ExportFormat::Png, udim);
                let found = written
                    .iter()
                    .find(|w| w.udim == udim && w.path.file_name().is_some_and(|n| *n == *name));
                if let Some(w) = found {
                    files.files.insert((*role, udim), w.path.clone());
                }
            }
        }
        if d.channels.contains(&Channel::Opacity)
            && let Some(opacity) = d.planes.get(&Source::channel(Channel::Opacity))
        {
            files.solid = model::solidity(opacity, &d.valid);
        }
        // (A UDIM tile at a time: together they are the material's.)
        let all = self.files.entry(material).or_default();
        all.files.extend(files.files);
        if solidity_rank(files.solid) > solidity_rank(all.solid) {
            all.solid = files.solid;
        }
        all.surface = d.surface;
        let height = Source::channel(Channel::Height);
        if m.options.displace.is_some()
            && let Some(values) = d.planes.remove(&height)
        {
            let field = HeightField {
                width: d.width,
                height: d.height,
                values,
                tiles: std::mem::take(&mut d.udims),
            };
            match self.heights.get_mut(&material) {
                Some(all) => below(all, field),
                None => {
                    self.heights.insert(material, field);
                }
            }
        }
    }

    /// Everything was noted: what is solid needs no opacity.
    fn finish(&mut self) {
        for files in self.files.values_mut() {
            if files.solid == Solid::All {
                files.files.retain(|(role, _), _| *role != Role::Opacity);
            }
        }
    }
}

fn solidity_rank(solid: Solid) -> u8 {
    match solid {
        Solid::All => 0,
        Solid::CutOut => 1,
        Solid::Blended => 2,
    }
}

/// Puts the height field `more` under `all`, as one.
fn below(all: &mut HeightField, more: HeightField) {
    let width = all.width.max(more.width);
    let mut values = Vec::with_capacity((width * (all.height + more.height)) as usize);
    for field in [&*all, &more] {
        for row in field.values.chunks(field.width.max(1) as usize) {
            values.extend_from_slice(row);
            values.resize(values.len().next_multiple_of(width as usize), 32768);
        }
    }
    let top = all.height;
    all.tiles.extend(
        more.tiles
            .iter()
            .map(|&(t, [x, y, w, h])| (t, [x, y + top, w, h])),
    );
    (all.width, all.height, all.values) = (width, top + more.height, values);
}

impl Session {
    /// The export request the remembered settings describe: every Texture Set, into `dir`.
    pub fn export_request(&self, dir: PathBuf) -> ExportRequest {
        let st = &self.settings.export;
        ExportRequest {
            dir,
            preset: st.chosen(),
            sets: (0..self.ws.as_ref().map_or(0, |w| w.project.texture_sets.len())).collect(),
            options: WriteOptions {
                format: st.format,
                padding: st.padding,
                quality: st.quality.clamp(1, 100),
                size: (st.size > 0).then_some(st.size),
                space: st.color_space,
                channel_names: Default::default(),
            },
            model: None,
            bake: self.settings.export.bake,
            layered: self.settings.export.layered,
            plugins: self.settings.export.plugins.clone(),
        }
    }

    /// The export of the model the remembered settings describe, with every Texture Set, into
    /// `path`.
    pub fn model_request(&self, path: PathBuf) -> ExportRequest {
        let st = &self.settings.export.model;
        let format = path
            .extension()
            .and_then(|e| ModelFormat::from_extension(&e.to_string_lossy()))
            .unwrap_or(st.format);
        let (size, unit) = self
            .ws
            .as_ref()
            .map_or((1.0, 1.0), |w| (w.model_size(), w.project.unit));
        let mut req = self.export_request(path.parent().unwrap_or(std::path::Path::new("")).into());
        req.options.format = ExportFormat::Png;
        // (Models say their textures are sRGB.)
        req.options.space = Default::default();
        req.preset = ExportPreset {
            name: format.label().into(),
            normal: cadmium_material::normal::NormalConvention::OpenGl,
            maps: if st.textures {
                model_maps(format).into_iter().map(|(_, m)| m).collect()
            } else {
                Vec::new()
            },
        };
        req.model = Some(ModelRequest {
            path,
            format,
            textures: st.textures,
            options: ModelOptions {
                polygons: st.polygons,
                subdivide: st.subdivide,
                displace: st.relief.then_some(st.relief_depth * size),
                unit,
            },
        });
        if req.reading().maps.is_empty() {
            // (Nothing of the Texture Sets is needed.)
            req.sets.clear();
        }
        req
    }

    /// The file the model is exported to by default: named after the project, in the folder
    /// exports go to.
    pub fn model_path(&self, dir: &std::path::Path) -> Option<PathBuf> {
        let name = cadmium_export::file_token(&self.ws.as_ref()?.export_name());
        let format = self.settings.export.model.format;
        Some(dir.join(format!("{name}.{}", format.extension())))
    }

    /// Reduces Texture Set `set` to the planes `preset` reads.
    fn set_data(
        &mut self,
        set: usize,
        preset: &ExportPreset,
        coding: Coding,
        layered: bool,
    ) -> Result<ReadSet, String> {
        self.flush_gpu()?;
        let ws = self.ws.as_mut().ok_or("No project is open.")?;
        let udims = match ws.udim_layout(set) {
            Some(l) => {
                let res = ws.project.texture_sets[set].resolution;
                l.tiles
                    .iter()
                    .enumerate()
                    .map(|(k, &t)| {
                        let (x, y, tw, th) = l.tile_rect(k, res);
                        (t, [x, y, tw, th])
                    })
                    .collect()
            }
            None => Vec::new(),
        };
        let gpu = match &mut self.gpu {
            Some(gpu) if ws.gpu_painting() => {
                // (All of it, whatever is shown alone.)
                if gpu.set_solo(set, &[]) {
                    ws.recomposite(set);
                }
                let stack = crate::workspace::stack_of(&ws.linked, &ws.project, set);
                gpu.sync(set, stack, &mut ws.evaluators[set], &ws.surface, &ws.bvh)
                    .map_err(|e| e.to_string())?;
                Some((&*gpu, set))
            }
            _ => None,
        };
        let how = (preset, coding, layered);
        read_set(ws.stack(set), &ws.evaluators[set], gpu, None, udims, how)
    }

    /// Paints what was enlarged and reduces it to the planes `preset` reads.
    fn enlarged_data(
        &mut self,
        mut made: Enlarged,
        preset: &ExportPreset,
        coding: Coding,
        layered: bool,
    ) -> Result<ReadSet, String> {
        if let Some(note) = made.note.take() {
            self.notify(Level::Warn, note);
        }
        let painting = self.ws.as_ref().is_some_and(|ws| ws.gpu_painting());
        let mut gpu = self.gpu.as_mut().filter(|_| painting);
        if let Some(gpu) = gpu.as_deref_mut() {
            gpu.rest_all();
            let ev = &mut made.evaluator;
            gpu.sync(ENLARGED_SLOT, &made.stack, ev, &made.surface, &made.bvh)
                .map_err(|e| {
                    gpu.forget(ENLARGED_SLOT);
                    e.to_string()
                })?;
        }
        let (crop, udims) = match made.tile {
            Some((tile, rect)) => (Some(rect), vec![(tile, [0, 0, rect[2], rect[3]])]),
            None => (None, Vec::new()),
        };
        let slot = gpu.as_deref().map(|gpu| (gpu, ENLARGED_SLOT));
        let how = (preset, coding, layered);
        let data = read_set(&made.stack, &made.evaluator, slot, crop, udims, how);
        if let Some(gpu) = gpu {
            gpu.forget(ENLARGED_SLOT);
        }
        data
    }
}

/// Reduces a Texture Set to the planes `preset` reads: the layers `stack` as `ev` evaluates them, or
/// the graphics card in the slot given with it. Of the texture only `crop` is wanted, if that is
/// given; `udims` are its tiles there. With `layered`, the tiled materials are apart.
fn read_set(
    stack: &cadmium_document::TextureSet,
    ev: &cadmium_compositor::SetEvaluator,
    gpu: Option<(&cadmium_gpu_compositor::GpuCompositor, usize)>,
    crop: Option<[u32; 4]>,
    udims: Vec<(u32, [u32; 4])>,
    (preset, coding, layered): (&ExportPreset, Coding, bool),
) -> Result<ReadSet, String> {
    let (name, channels) = (stack.material.clone(), stack.channels.clone());
    let surface = stack.surface;
    let map = ev.map();
    let atlas = (map.width(), map.height());
    let [x0, y0, width, height] = crop.unwrap_or([0, 0, atlas.0, atlas.1]);
    // The texel of the texture that texel `i` of what is read is.
    let whole = |i: usize| {
        let (x, y) = (
            x0 as usize + i % width as usize,
            y0 as usize + i / width as usize,
        );
        y * atlas.0 as usize + x
    };
    let n = (width * height) as usize;
    let mut valid = map.valid_mask();
    if crop.is_some() {
        valid = (0..n).map(|i| valid[whole(i)]).collect();
    }
    let apart = match layered {
        true => Apart::of(stack, ev, gpu, [x0, y0, width, height])?,
        false => None,
    };
    // The finished values of a channel, handed on in runs of rows (or pieces of them).
    let read = |channel: Channel, f: &mut dyn FnMut(&[Vec4])| -> Result<(), String> {
        let mut y = 0;
        let mut rows = |band: &[Vec4]| {
            if crop.is_none() {
                return f(band);
            }
            for row in band.chunks(atlas.0 as usize) {
                if y >= y0 && y < y0 + height {
                    f(&row[x0 as usize..(x0 + width) as usize]);
                }
                y += 1;
            }
        };
        match gpu {
            Some((gpu, slot)) => gpu
                .export_channel_bands(slot, channel, &mut rows)
                .ok_or_else(|| format!("Could not read back {}.", channel.display_name())),
            None => {
                rows(&ev.composite(stack, channel));
                Ok(())
            }
        }
    };
    // The same without the tiled materials, where those are apart.
    let bands = |channel: Channel, f: &mut dyn FnMut(&[Vec4])| -> Result<(), String> {
        let Some(apart) = &apart else {
            return read(channel, f);
        };
        let mut done = 0;
        read(channel, &mut |band| {
            let mut band = band.to_vec();
            for piece in rows_of(done, band.len(), width as usize) {
                let (x, y) = (piece.start as u32 % width, piece.start as u32 / width);
                let n = piece.len() as u32;
                let (across, down) = (n.min(width), n.div_ceil(width));
                let rect = DirtyRect {
                    x0: x0 + x,
                    y0: y0 + y,
                    x1: x0 + x + across,
                    y1: y0 + y + down,
                };
                let there = &apart.weights[piece.clone()];
                let of = &mut band[piece.start - done..piece.end - done];
                ev.without_tiles(stack, &apart.tiled, channel, rect, there, of);
            }
            done += band.len();
            f(&band);
        })
    };
    // Baked maps (nearest texel when baked at another resolution), straight into 16-bit
    // planes.
    let baked = ev.baked();
    let sample = |kind: MeshMapKind, fallback: f32, i: usize| -> f32 {
        match baked {
            Some(maps) => {
                let i = whole(i) as u32;
                let (x, y) = (i % atlas.0, i / atlas.0);
                let bx = (x * maps.width / atlas.0).min(maps.width - 1);
                let by = (y * maps.height / atlas.1).min(maps.height - 1);
                maps.display(kind, (by * maps.width + bx) as usize).x
            }
            None => fallback,
        }
    };
    let planes = reduce((preset, coding), &channels, n, &bands, &sample)?;
    Ok(ReadSet {
        data: SetData {
            name,
            channels,
            width,
            height,
            valid,
            planes,
            udims,
            surface,
        },
        apart: apart.map(Box::new),
    })
}

/// The texels `start` to `start + count` of rows `width` long, in runs of whole rows and pieces of
/// one.
fn rows_of(start: usize, count: usize, width: usize) -> Vec<std::ops::Range<usize>> {
    let end = start + count;
    let mut out = Vec::new();
    let mut at = start;
    while at < end {
        let next = match at % width {
            0 if end - at >= width => end - (end - at) % width,
            x => (at + width - x).min(end),
        };
        out.push(at..next);
        at = next;
    }
    out
}

/// Hands on the finished values of a channel, in runs.
type Bands<'a> = dyn Fn(Channel, &mut dyn FnMut(&[Vec4])) -> Result<(), String> + 'a;

/// Reduces `n` texels of `channels`, which `bands` gives, to the planes `preset` reads. `sample`
/// gives a mesh map at a texel, or the value it has where there is none.
pub(crate) fn reduce(
    (preset, coding): (&ExportPreset, Coding),
    channels: &[Channel],
    n: usize,
    bands: &Bands<'_>,
    sample: &dyn Fn(MeshMapKind, f32, usize) -> f32,
) -> Result<HashMap<Source, Plane>, String> {
    let sources = preset::required_sources(preset, channels);
    // Each channel is read back once and split into the components the preset uses.
    // Diffuse and specular (the specular/glossiness workflow) are made of base colour and
    // metallic: those are read for them, whether or not the preset writes them too.
    let mut by_channel: HashMap<Channel, Vec<u8>> = HashMap::new();
    for s in &sources {
        match *s {
            Source::Channel { channel, component } => {
                by_channel.entry(channel).or_default().push(component);
            }
            _ => {
                for part in s.made_of().into_iter().flatten() {
                    if let Source::Channel { channel, component } = part {
                        by_channel.entry(channel).or_default().push(component);
                    }
                }
            }
        }
    }
    let mut planes: HashMap<Source, Plane> = HashMap::new();
    let mut ao_channel: Option<Plane> = None;
    let wants_occlusion = sources.contains(&Source::Occlusion);
    for &channel in channels {
        let mut comps = by_channel.remove(&channel).unwrap_or_default();
        let ao = wants_occlusion && channel == Channel::AmbientOcclusion;
        if comps.is_empty() && !ao {
            continue;
        }
        comps.sort_unstable();
        comps.dedup();
        // Encoded band by band: the float channel is never whole in memory.
        let mut outs: Vec<(u8, Plane)> = comps
            .iter()
            .map(|&k| (k, Plane::with_capacity(n)))
            .collect();
        let mut ao_plane = ao.then(|| Plane::with_capacity(n));
        let normal = preset.normal;
        bands(channel, &mut |band| {
            for (k, plane) in &mut outs {
                plane
                    .extend(preset::to_plane(band.iter().map(|&v| {
                        preset::encode_component(channel, v, *k, normal, coding)
                    })));
            }
            if let Some(p) = &mut ao_plane {
                p.extend(preset::to_plane(band.iter().map(|v| v.x)));
            }
        })?;
        for (k, plane) in outs {
            planes.insert(
                Source::Channel {
                    channel,
                    component: k,
                },
                plane,
            );
        }
        if ao_plane.is_some() {
            ao_channel = ao_plane;
        }
    }
    // Channels the set does not have read as their default value.
    for (channel, comps) in by_channel {
        let v = channel.default_value();
        for k in comps {
            let e = preset::encode_component(channel, v, k, preset.normal, coding);
            planes.insert(
                Source::Channel {
                    channel,
                    component: k,
                },
                vec![cadmium_material::color::quantize_u16(e); n],
            );
        }
    }
    // Those made of two channels, from their planes (as files have them); what was read only to
    // make them is let go.
    for s in &sources {
        let Some([a, b]) = s.made_of() else { continue };
        let (Some(a), Some(b)) = (planes.get(&a), planes.get(&b)) else {
            continue;
        };
        let value = |v: u16| f32::from(v) / 65535.0;
        let plane: Plane = a
            .iter()
            .zip(b)
            .map(|(&a, &b)| {
                cadmium_material::color::quantize_u16(s.make(value(a), value(b), coding))
            })
            .collect();
        planes.insert(*s, plane);
    }
    planes.retain(|s, _| sources.contains(s));
    for s in &sources {
        match *s {
            Source::MeshMap(kind) => {
                let fallback = match kind {
                    MeshMapKind::AmbientOcclusion | MeshMapKind::Opacity => 1.0,
                    _ => 0.5,
                };
                planes.insert(
                    *s,
                    preset::to_plane((0..n).map(|i| sample(kind, fallback, i))),
                );
            }
            Source::Occlusion => {
                let baked_ao = |i| sample(MeshMapKind::AmbientOcclusion, 1.0, i);
                let plane = match &ao_channel {
                    Some(ao) => {
                        preset::to_plane((0..n).map(|i| baked_ao(i) * f32::from(ao[i]) / 65535.0))
                    }
                    None => preset::to_plane((0..n).map(baked_ao)),
                };
                planes.insert(*s, plane);
            }
            _ => {}
        }
    }
    Ok(planes)
}

impl Session {
    /// Exports in the background with progress and cancel; the result is in
    /// [`Session::last_export`]. Each Texture Set is read when the writer is ready for it (see
    /// [`ExportFeed`]), so edits made while an export runs reach the sets not yet read.
    pub fn start_export(&mut self, mut req: ExportRequest) {
        if self.is_exporting() {
            return;
        }
        if let Some(job) = &self.job {
            let text = format!(
                "Exporting has to wait: \u{201c}{}\u{201d} is still running.",
                job.label
            );
            self.notify(Level::Warn, text);
            return;
        }
        let Some(ws) = &self.ws else { return };
        if req.sets.is_empty() && req.model.is_none() {
            self.notify(Level::Warn, "Choose at least one Texture Set to export.");
            return;
        }
        if let Some(&i) = req
            .sets
            .iter()
            .find(|&&i| i >= ws.project.texture_sets.len())
        {
            self.notify(
                Level::Error,
                format!("Export failed: there is no Texture Set {}.", i + 1),
            );
            return;
        }
        let project = ws.export_name();
        let total: usize = req
            .sets
            .iter()
            .map(|&i| {
                let channels = &ws.project.texture_sets[i].channels;
                req.preset
                    .maps
                    .iter()
                    .filter(|m| m.applies_to(channels))
                    .count()
            })
            .sum();
        let total = match req.apart() {
            // (With the weights and the tiles.)
            true => planned_files(self, &req).len(),
            false => total,
        };
        if total == 0 && req.model.is_none() {
            let text = format!(
                "Nothing to export: \u{201c}{}\u{201d} has no output for the chosen Texture Sets.",
                req.preset.name
            );
            self.notify(Level::Warn, text);
            return;
        }
        // The model's own geometry, as it is now, and whether it can be made that fine.
        let scene = req.model.as_ref().map(|_| ws.scene.clone());
        let uv_set = ws.project.mesh.uv_set as usize;
        if let Some(m) = &req.model {
            let count = (ws.surface.triangles.len() as u64) << (2 * m.options.subdivide.min(6));
            if m.options.subdivide > 0 && count > model::MAX_TRIANGLES {
                let e = model::ModelError::TooFine(count);
                self.notify(Level::Error, format!("Export failed: {e}."));
                return;
            }
        }
        req.preset = req.preset.named(&|c| ws.project.channel_name(c));
        req.options.channel_names = ws.project.channel_names.clone();
        // Each file once: a second output of the same name would silently replace the first.
        let planned = planned_files(self, &req);
        if let Some(name) = clashing_file(&planned) {
            let text = format!(
                "Export failed: two outputs have the same file name, {name}. Rename one, or add $textureSet."
            );
            self.notify(Level::Error, text);
            return;
        }
        let Some(ws) = &self.ws else { return };
        let size = req.options.size;
        let parts: Vec<Part> = req
            .sets
            .iter()
            .flat_map(|&i| parts_of(ws, i, size))
            .collect();
        if let Some(p) = parts
            .iter()
            .find(|p| p.by > 0 && !ws.can_double(p.set, p.tile, p.by))
        {
            let text = format!(
                "Export failed: {} cannot be made that large. Choose a smaller size.",
                ws.project.texture_sets[p.set].material
            );
            self.notify(Level::Error, text);
            return;
        }
        // The planes of every chosen set, were they all read before any is written: two bytes
        // a texel for each source the preset reads, and a byte for its coverage.
        let snapshot_bytes: u64 = req
            .sets
            .iter()
            .map(|&i| {
                let [w, h] = ws.texture_size(i, ws.project.texture_sets[i].resolution);
                let sources =
                    preset::required_sources(&req.reading(), &ws.project.texture_sets[i].channels);
                let texels = (u64::from(w) * u64::from(h)) << (2 * ws.doublings(i, size));
                texels * (2 * sources.len() as u64 + 1)
            })
            .sum();
        let snapshot = snapshot_bytes <= SNAPSHOT_BYTES && crate::memory::available(snapshot_bytes);
        if !snapshot {
            self.log_only(
                Level::Info,
                format!(
                    "Large export (about {}): each Texture Set is read when its turn comes, with the edits made until then.",
                    crate::memory::size_label(snapshot_bytes)
                ),
            );
        }
        let (tx, rx) = std::sync::mpsc::channel::<Result<ReadSet, String>>();
        let written = Arc::new(AtomicUsize::new(0));
        let progress = Arc::new(cadmium_baking::Progress::default());
        progress.begin(EXPORT_LABEL, total);
        let (p, done, waker) = (progress.clone(), written.clone(), self.waker());
        let feed = ExportFeed {
            preset: req.reading(),
            coding: req.options.format.coding(req.options.space),
            layered: req.apart(),
            total: parts.len(),
            sets: parts.into(),
            bake: req.bake.then(Default::default),
            making: None,
            tx,
            read: 0,
            written,
            snapshot,
            held: None,
        };
        self.spawn(crate::session::JobKind::Export, EXPORT_LABEL, move || {
            let mut files = Vec::new();
            let run = || -> Result<ExportReport, String> {
                // Textures that go into the model's file are written to pass on; others lie in a
                // folder of their own beside it.
                let passing = match &req.model {
                    Some(m) if m.textures && m.format.holds_textures() => Some(Passing::new()?),
                    _ => None,
                };
                let dir = match (&passing, &req.model) {
                    (Some(p), _) => p.0.clone(),
                    (None, Some(m)) => {
                        let stem = m.path.file_stem().unwrap_or_default().to_string_lossy();
                        req.dir.join(format!("{stem}_textures"))
                    }
                    (None, None) => req.dir.clone(),
                };
                let mut about = About::default();
                let mut layered: Vec<cadmium_export::layered::LayeredSet> = Vec::new();
                let writing = Writing {
                    preset: &req.preset,
                    project: &project,
                    dir: &dir,
                    options: &req.options,
                };
                // Ends when every set was sent (or reading stopped).
                for d in rx {
                    let ReadSet { data: d, apart } =
                        d.map_err(|e| format!("Export failed: {e}"))?;
                    let mut cancelled = false;
                    let mut wrote = |_: &str| {
                        cancelled |= p.is_cancelled();
                        p.advance(1);
                    };
                    if let Some(apart) = apart {
                        // (Its tiles once, where it is read in parts.)
                        let first = layered.last().is_none_or(|l| l.texture_set != d.name);
                        let written = writing.write(d, &apart, first, &mut layered, &mut wrote);
                        files.extend(written.map_err(|e| e.to_string())?);
                        done.fetch_add(1, Ordering::Release);
                        waker();
                        if cancelled || p.is_cancelled() {
                            return Err(format!(
                                "Export canceled after {}.",
                                counted(files.len(), "file")
                            ));
                        }
                        continue;
                    }
                    let written = if req.preset.maps.is_empty() {
                        Vec::new()
                    } else {
                        let (preset, options) = (&req.preset, &req.options);
                        preset::write_set(preset, &d, &project, &dir, options, &mut wrote)
                            .map_err(|e| e.to_string())?
                    };
                    if let (Some(m), Some(scene)) = (&req.model, &scene) {
                        about.note(m, scene, d, &written, &req.preset, &project);
                    }
                    files.extend(written);
                    done.fetch_add(1, Ordering::Release);
                    waker();
                    if cancelled || p.is_cancelled() {
                        return Err(format!(
                            "Export canceled after {}.",
                            counted(files.len(), "file")
                        ));
                    }
                }
                if p.is_cancelled() {
                    return Err(format!(
                        "Export canceled after {}.",
                        counted(files.len(), "file")
                    ));
                }
                if let (Some(m), Some(scene)) = (&req.model, &scene) {
                    about.finish();
                    p.begin("Writing the model", 1);
                    std::fs::create_dir_all(&req.dir)
                        .map_err(|e| format!("{} cannot be made: {e}", req.dir.display()))?;
                    let written = model::write_model(
                        &m.path,
                        m.format,
                        scene,
                        uv_set,
                        &m.options,
                        &about.files,
                        &about.heights,
                    )
                    .map_err(|e| format!("Export failed: {e}."))?;
                    if passing.is_some() {
                        files.clear();
                    }
                    return Ok(ExportReport {
                        dir: req.dir.clone(),
                        files: files.clone(),
                        manifest: None,
                        model: written,
                        preset: req.preset.name.clone(),
                        plugins: Vec::new(),
                    });
                }
                let manifest = preset::Manifest {
                    project: project.clone(),
                    preset: req.preset.name.clone(),
                    normal_convention: req.preset.normal,
                    format: req.options.format,
                    color_space: req.options.space,
                    files: files.clone(),
                    layered,
                }
                .write(&req.dir)
                .map_err(|e| e.to_string())?;
                Ok(ExportReport {
                    dir: req.dir.clone(),
                    files: files.clone(),
                    manifest: Some(manifest),
                    model: Vec::new(),
                    preset: req.preset.name.clone(),
                    plugins: req.plugins.clone(),
                })
            };
            crate::session::JobDone::Exported(run())
        });
        if let Some(job) = &mut self.job {
            job.progress = Some(progress);
        }
        self.export_feed = Some(feed);
        self.feed_export();
    }

    /// Whether an export is reading its Texture Sets with the workspace held (nothing can be
    /// edited until it has them all).
    pub fn export_holds_workspace(&self) -> bool {
        self.export_feed.as_ref().is_some_and(|f| f.held.is_some())
    }

    /// Ends the reading of a running export: the workspace it held is the session's again.
    pub(crate) fn end_export_feed(&mut self) {
        if let Some(feed) = self.export_feed.take()
            && let Some(ws) = feed.held
        {
            self.ws = Some(*ws);
        }
    }

    /// Reads the next Texture Set of a running export: the next one each call while the
    /// workspace is held (so the interface draws in between and shows which), or, for an export
    /// too large for that, as many as the writer is ready for. Called from
    /// [`Session::poll_job`] and [`Session::wait_for_job`].
    pub(crate) fn feed_export(&mut self) {
        while let Some(mut feed) = self.export_feed.take() {
            // (Reading needs the workspace where the session has it.)
            if let Some(ws) = feed.held.take() {
                self.ws = Some(*ws);
            }
            let cancelled = self.bake_progress().is_none_or(|p| p.is_cancelled());
            let Some(&part) = feed.sets.front() else {
                return; // Every set was sent: dropping the feed ends the writer's list.
            };
            if cancelled {
                if let Some((_, making)) = &feed.making {
                    making.cancel();
                }
                return;
            }
            if !feed.snapshot && feed.read - feed.written.load(Ordering::Acquire) >= SETS_IN_FLIGHT
            {
                self.export_feed = Some(feed);
                return;
            }
            if feed.snapshot || part.by > 0 {
                let name = self.ws.as_ref().map_or_else(String::new, |ws| {
                    let name = ws.project.texture_sets[part.set].material.clone();
                    part.tile.map_or(name.clone(), |t| format!("{name} {t}"))
                });
                let doing = if part.by > 0 { "painting" } else { "reading" };
                if let Some(job) = &mut self.job {
                    job.label = format!(
                        "{EXPORT_LABEL}: {doing} {name} ({} of {})",
                        feed.read + 1,
                        feed.total
                    );
                }
            }
            let data = if part.by == 0 {
                self.set_data(part.set, &feed.preset, feed.coding, feed.layered)
            } else {
                let Some(made) = self.enlarge(&mut feed, part) else {
                    // It is being made.
                    if feed.snapshot {
                        feed.held = self.ws.take().map(Box::new);
                    }
                    self.export_feed = Some(feed);
                    return;
                };
                let (preset, coding) = (&feed.preset, feed.coding);
                made.and_then(|made| self.enlarged_data(made, preset, coding, feed.layered))
            };
            let failed = data.is_err();
            if feed.tx.send(data).is_err() || failed {
                return; // The writer stopped, or reading failed and the writer reports it.
            }
            feed.sets.pop_front();
            feed.read += 1;
            if feed.snapshot {
                if let Some(job) = &mut self.job {
                    job.label = EXPORT_LABEL.to_owned();
                }
                if feed.sets.is_empty() {
                    return; // All read: the workspace is the session's again.
                }
                feed.held = self.ws.take().map(Box::new);
                self.export_feed = Some(feed);
                return; // One set a call.
            }
            self.export_feed = Some(feed);
        }
    }

    /// What `part` was enlarged to, once it is made; the first call begins with it, in the
    /// background.
    fn enlarge(&mut self, feed: &mut ExportFeed, part: Part) -> Option<Result<Enlarged, String>> {
        use std::sync::mpsc::TryRecvError;
        if let Some((rx, _)) = &feed.making {
            let made = match rx.try_recv() {
                Ok(made) => made,
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => {
                    Err("making the textures larger ended early".to_owned())
                }
            };
            feed.making = None;
            return Some(made);
        }
        if let Err(e) = self.flush_gpu() {
            return Some(Err(e));
        }
        let ws = self.ws.as_ref()?;
        let baker = self.gpu.as_ref().map(|gpu| gpu.baker());
        let bake = feed.bake.as_ref().map(|shared| (shared, baker));
        let work = ws.enlarging(part.set, part.tile, part.by, bake);
        let (tx, rx) = std::sync::mpsc::channel();
        let progress = Arc::new(cadmium_baking::Progress::default());
        let (p, waker) = (progress.clone(), self.waker());
        std::thread::spawn(move || {
            let _ = tx.send(work.run(&p));
            waker();
        });
        feed.making = Some((rx, progress));
        None
    }

    /// Exports with the remembered settings into `dir`, waiting for the result (scripts and
    /// headless use).
    pub fn export_blocking(&mut self, req: ExportRequest) -> Result<ExportReport, String> {
        self.export_blocking_with(req, &mut |_| {})
    }

    /// [`Session::export_blocking`], calling `tick` now and then while it runs.
    pub fn export_blocking_with(
        &mut self,
        req: ExportRequest,
        tick: &mut dyn FnMut(&Session),
    ) -> Result<ExportReport, String> {
        let mark = self.begin_export(req);
        self.wait_for_job_with(tick);
        self.exported(mark)
    }

    /// Starts an export whose result [`Session::exported`] gives when its job is over, with what
    /// this returns.
    pub(crate) fn begin_export(&mut self, req: ExportRequest) -> u64 {
        // An export that does not start must not answer with the one before it.
        self.last_export = None;
        let mark = self.log_mark();
        self.start_export(req);
        mark
    }

    /// What came of the export [`Session::begin_export`] started.
    pub(crate) fn exported(&self, mark: u64) -> Result<ExportReport, String> {
        match self.last_export.clone() {
            Some(result) => result,
            // It did not start: the last thing said is why.
            None => Err(self
                .log_since(mark)
                .iter()
                .rev()
                .find(|e| matches!(e.level, Level::Warn | Level::Error))
                .map_or_else(|| "Nothing was exported.".to_owned(), |e| e.text.clone())),
        }
    }

    /// Handles a finished export job.
    pub(crate) fn finish_export(&mut self, result: Result<ExportReport, String>) {
        self.end_export_feed();
        match &result {
            Ok(r) => {
                let text = match r.model.first() {
                    Some(path) => format!("Exported the model to {}", path.display()),
                    None => format!(
                        "Exported {} to {}",
                        counted(r.files.len(), "file"),
                        r.dir.display()
                    ),
                };
                self.notify(Level::Success, text);
            }
            Err(e) => self.notify(Level::Error, e.clone()),
        }
        if let Ok(r) = &result {
            let report = self.report_for_plugins(r);
            let folder = r.dir.clone();
            self.plugins_after_export(&report, &folder, &r.plugins);
        }
        self.last_export = Some(result);
    }

    /// What plugins are told of an export.
    fn report_for_plugins(&self, r: &ExportReport) -> serde_json::Value {
        let shown = |p: &PathBuf| p.display().to_string();
        serde_json::json!({
            "folder": shown(&r.dir),
            "name": self.ws.as_ref().map(crate::workspace::Workspace::export_name),
            "preset": r.preset,
            "manifest": r.manifest.as_ref().map(shown),
            "model": r.model.first().map(shown),
            "files": r.files.iter().map(|f| serde_json::json!({
                "path": shown(&f.path),
                "texture_set": f.texture_set,
                "udim": f.udim,
                "width": f.width,
                "height": f.height,
                "bits": f.bits,
                "components": f.components,
            })).collect::<Vec<_>>(),
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::workspace::Workspace;

    fn session() -> Session {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws = Some(Workspace::new_project("fixture:cube", 32).expect("workspace"));
        s
    }

    /// A preset is given to others as a file, which is not trusted to be one.
    #[test]
    fn presets_go_from_one_to_another_as_files() {
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("mine.cdexport");
        let mut mine = ExportSettings::default();
        let name = mine.duplicate_chosen();
        mine.presets[0].maps.truncate(2);
        assert!(mine.rename_preset(&name, "Studio house"));
        write_preset(&path, &mine.chosen()).expect("written");
        let mut theirs = session();
        theirs.load_export_presets(std::slice::from_ref(&path));
        let st = &mut theirs.settings.export;
        assert_eq!(st.preset, "Studio house");
        assert_eq!(st.presets, mine.presets);
        // Once more it is the same one; another by that name gets a number.
        st.add_preset(read_preset(&path).expect("read"));
        assert_eq!(st.presets.len(), 1);
        let mut other = mine.chosen();
        other.maps.truncate(1);
        assert_eq!(st.add_preset(other), "Studio house 2");
        // What is no preset says so and changes nothing.
        let maps = serde_json::to_value(&mine.presets[0]).expect("value");
        for (text, said) in [
            ("{", "not an export preset"),
            ("{\"a\": 1}", "does not say"),
            ("{\"cadmium_export_preset\": 7}", "newer"),
            (
                "{\"cadmium_export_preset\": 1, \"preset\": {\"name\": 3}}",
                "not an export preset",
            ),
            (
                &serde_json::json!({"cadmium_export_preset": 1,
                    "preset": {"name": "x", "normal": maps["normal"], "maps": []}})
                .to_string(),
                "0 maps",
            ),
        ] {
            std::fs::write(&path, text).expect("written");
            let e = read_preset(&path).expect_err(text);
            assert!(e.contains(said), "{text}: {e}");
        }
        theirs.load_export_presets(&[path]);
        assert_eq!(theirs.settings.export.presets.len(), 2);
    }

    #[test]
    fn presets_duplicate_rename_and_delete() {
        let mut st = ExportSettings {
            preset: "Unreal Engine (packed)".into(),
            ..Default::default()
        };
        let name = st.duplicate_chosen();
        assert_eq!(name, "Unreal Engine (packed) (copy)");
        assert!(st.is_user_preset(&name));
        assert_eq!(st.chosen().maps, preset::builtin_presets()[2].maps);
        assert_eq!(st.duplicate_chosen(), "Unreal Engine (packed) (copy 2)");
        assert!(
            !st.rename_preset(&name, "Separate maps"),
            "taken by a built-in"
        );
        assert!(st.rename_preset(&name, "Game"));
        st.preset = "Game".into();
        st.delete_preset("Game");
        assert_eq!(st.preset, "Separate maps");
        assert_eq!(st.presets.len(), 1);
        let json = serde_json::to_string(&st).expect("json");
        assert_eq!(
            serde_json::from_str::<ExportSettings>(&json).expect("parse"),
            st
        );
    }

    #[test]
    fn exports_every_set_with_a_packed_preset_and_a_manifest() {
        let mut s = session();
        let dir = tempfile::tempdir().expect("dir");
        s.settings.export.preset = "Unreal Engine (packed)".into();
        s.settings.export.size = 16;
        let req = s.export_request(dir.path().to_owned());
        let sets = req.sets.len();
        assert!(sets >= 2, "the cube has two Texture Sets");
        let planned = planned_files(&s, &req);
        let report = s.export_blocking(req).expect("export");
        assert_eq!(report.files.len(), planned.len());
        // Base colour, ORM, normal and height per set (no emissive channel).
        assert_eq!(report.files.len(), sets * 4);
        let orm = report
            .files
            .iter()
            .find(|f| {
                f.path
                    .to_string_lossy()
                    .contains("OcclusionRoughnessMetallic")
            })
            .expect("orm");
        assert_eq!(orm.components, ["Mixed AO", "Roughness", "Metallic"]);
        assert_eq!((orm.width, orm.height), (16, 16));
        let img = cadmium_image_io::read_png(&orm.path).expect("read");
        // Unbaked: AO 1; default roughness 0.5, metallic 0.
        assert!((img.data[0] - 1.0).abs() < 0.01);
        assert!((img.data[1] - 0.5).abs() < 0.01);
        assert!(img.data[2] < 0.01);
        let manifest: preset::Manifest = serde_json::from_str(
            &std::fs::read_to_string(report.manifest.as_ref().expect("a manifest"))
                .expect("manifest"),
        )
        .expect("parse");
        assert_eq!(manifest.files, report.files);
        assert_eq!(manifest.preset, "Unreal Engine (packed)");
    }

    /// A mesh of five squares, each with a material of its own: five Texture Sets.
    pub(crate) fn five_sets(dir: &std::path::Path) -> Workspace {
        let mut obj = String::new();
        for i in 0..5 {
            let x = i as f32 * 1.5;
            obj += &format!(
                "v {x} 0 0\nv {} 0 0\nv {} 1 0\nv {x} 1 0\n",
                x + 1.0,
                x + 1.0
            );
        }
        obj += "vt 0.1 0.1\nvt 0.9 0.1\nvt 0.9 0.9\nvt 0.1 0.9\nvn 0 0 1\n";
        for i in 0..5 {
            let b = i * 4 + 1;
            obj += &format!(
                "usemtl M{}\nf {b}/1/1 {}/2/1 {}/3/1 {}/4/1\n",
                i + 1,
                b + 1,
                b + 2,
                b + 3
            );
        }
        let path = dir.join("five.obj");
        std::fs::write(&path, obj).expect("write");
        Workspace::new_project(&path.to_string_lossy(), 32).expect("workspace")
    }

    #[test]
    fn sets_are_read_as_the_writer_catches_up() {
        let mut s = session();
        let dir = tempfile::tempdir().expect("dir");
        s.ws = Some(five_sets(dir.path()));
        s.settings.export.size = 16;
        let mut req = s.export_request(dir.path().join("out"));
        // Five sets to write, as an export too large to read them all first (no memory to
        // spare): they are read as the writer catches up, the workspace staying open.
        assert_eq!(req.sets, [0, 1, 2, 3, 4]);
        crate::memory::with_limit(0, || s.start_export(req.clone()));
        assert!(s.ws.is_some() && !s.busy());
        let feed = s.export_feed.as_ref().expect("reading");
        let written = feed.written.load(Ordering::Acquire);
        assert!(feed.read - written <= SETS_IN_FLIGHT, "{} read", feed.read);
        assert_eq!(feed.read + feed.sets.len(), 5);
        s.wait_for_job();
        assert!(s.export_feed.is_none());
        let report = s.last_export.clone().expect("done").expect("exported");
        assert_eq!(report.files.len(), planned_files(&s, &req).len());

        // Cancelling stops reading; the writer reports it.
        crate::memory::with_limit(0, || s.start_export(req.clone()));
        s.bake_progress().expect("progress").cancel();
        s.wait_for_job();
        assert!(s.export_feed.is_none());
        let e = s.last_export.clone().expect("done").expect_err("canceled");
        assert!(e.contains("canceled"), "{e}");

        // A set that is not there fails before anything runs.
        req.sets = vec![0, 7];
        s.last_export = None;
        s.start_export(req);
        assert!(s.job.is_none() && s.export_feed.is_none() && s.last_export.is_none());
        assert!(s.log.last().expect("log").text.contains("no Texture Set 8"));
    }

    /// An export is of the project as it was when it began: every set is read while the
    /// workspace is held, and what is edited once it is back is not in the files.
    #[test]
    fn an_export_is_of_the_project_as_it_was_when_it_began() {
        let mut s = session();
        let dir = tempfile::tempdir().expect("dir");
        s.ws = Some(five_sets(dir.path()));
        s.settings.export.size = 16;
        let out = dir.path().join("out");
        let req = s.export_request(out.clone());
        s.start_export(req);
        // The workspace is held while the sets are read, one a call, and the job says which.
        assert!(s.busy() && s.ws.is_none() && s.export_holds_workspace());
        let mut reads = 1;
        while s.ws.is_none() {
            let label = s.job.as_ref().expect("job").label.clone();
            assert_eq!(label, "Exporting textures", "between reads");
            s.feed_export();
            reads += 1;
            assert!(reads <= 5, "five sets, five reads");
        }
        assert_eq!(reads, 5);
        assert!(
            !s.busy() && s.is_exporting(),
            "writing goes on in the background"
        );
        // An edit of the last set now (a red fill over it) is not in its file.
        let ws = s.ws.as_mut().expect("ws");
        ws.select_set(4);
        let id = ws
            .add_new_layer(crate::workspace::NewLayer::Fill, None)
            .expect("fill");
        let set = ws.project.texture_sets[4].id;
        let mut red = cadmium_painting::ChannelValues::new();
        red.insert(Channel::BaseColor, [1.0, 0.0, 0.0, 1.0]);
        ws.execute(
            "Fill values",
            cadmium_document::Command::SetLayerContent {
                set,
                layer: id,
                content: cadmium_document::LayerContent::Fill {
                    values: red,
                    textures: None,
                },
            },
        )
        .expect("red");
        s.wait_for_job();
        let report = s.last_export.clone().expect("done").expect("exported");
        let base = report
            .files
            .iter()
            .find(|f| f.texture_set == "M5" && f.path.to_string_lossy().contains("BaseColor"))
            .expect("M5 base color");
        let img = cadmium_image_io::read_png(&base.path).expect("read");
        let (r, g) = (img.data[0], img.data[1]);
        assert!(
            (r - g).abs() < 0.01,
            "gray as when Export was pressed, not red: {r} {g}"
        );

        // Cancelling while the sets are read gives the workspace back.
        let req = s.export_request(out);
        s.start_export(req);
        assert!(s.ws.is_none());
        s.cancel_bake();
        s.wait_for_job();
        assert!(s.ws.is_some() && !s.busy() && s.export_feed.is_none());
        let e = s.last_export.clone().expect("done").expect_err("canceled");
        assert!(e.contains("canceled"), "{e}");
    }

    #[test]
    fn outputs_that_share_a_file_and_presets_without_outputs_are_refused() {
        let mut s = session();
        let dir = tempfile::tempdir().expect("dir");
        let out = dir.path().join("out");
        s.settings.export.duplicate_chosen();
        let name = s.settings.export.preset.clone();
        // Two outputs of one name (differing in case only): the second would replace the first.
        let preset = s.settings.export.user_preset_mut(&name).expect("preset");
        preset.maps[1].name = preset.maps[0].name.to_uppercase();
        let req = s.export_request(out.clone());
        assert!(clashing_file(&planned_files(&s, &req)).is_some());
        let e = s.export_blocking(req).expect_err("refused");
        assert!(e.contains("same file"), "{e}");
        assert!(!out.exists(), "nothing was written");
        // A file name without $textureSet clashes between Texture Sets, not within one.
        let preset = s.settings.export.user_preset_mut(&name).expect("preset");
        preset.maps.truncate(1);
        preset.maps[0].name = "Albedo".into();
        let mut req = s.export_request(out.clone());
        assert!(s.export_blocking(req.clone()).is_err());
        req.sets = vec![0];
        assert_eq!(s.export_blocking(req).expect("one set").files.len(), 1);
        // No outputs at all.
        s.settings
            .export
            .user_preset_mut(&name)
            .expect("preset")
            .maps
            .clear();
        let req = s.export_request(out);
        let e = s.export_blocking(req).expect_err("nothing");
        assert!(e.contains("Nothing to export"), "{e}");
    }

    /// Paints red across x = 1 on the UDIM plane, from tile 1001 into 1002.
    pub(crate) fn paint_across(ws: &mut Workspace) {
        let hits: Vec<_> = (0..9)
            .filter_map(|i| {
                let x = 0.8 + 0.05 * i as f32;
                ws.pick(glam::Vec3::new(x, 0.5, 5.0), -glam::Vec3::Z)
            })
            .collect();
        assert_eq!(hits.len(), 9);
        let mut red = cadmium_painting::ChannelValues::new();
        red.insert(Channel::BaseColor, [1.0, 0.0, 0.0, 1.0]);
        ws.begin_stroke(
            &hits[0],
            cadmium_painting::Tool::Paint,
            cadmium_painting::BrushParams {
                radius: 0.1,
                ..Default::default()
            },
            red,
            1.0,
        )
        .expect("begin");
        for h in &hits[1..] {
            ws.continue_stroke(Some(h));
        }
        ws.end_stroke();
    }

    /// UDIM tiles painted smaller pack into a smaller atlas, keep their paint (strokes replay),
    /// export at their own size, and undo back to the full-size layout.
    #[test]
    fn udim_tiles_paint_and_export_at_their_own_resolution() {
        let mut s = session();
        s.ws = Some(Workspace::new_project("fixture:udim_plane", 256).expect("workspace"));
        let ws = s.ws.as_mut().expect("ws");
        paint_across(ws);
        let set = ws.project.texture_sets[0].id;
        for (tile, scale) in [(1002, 1), (1011, 2)] {
            ws.execute(
                "Tile resolution",
                cadmium_document::Command::SetTileScale { set, tile, scale },
            )
            .expect("scale");
        }
        // 256^2 + 128^2 + 64^2: two 256^2 slots side by side.
        assert_eq!(
            (
                ws.evaluators[0].map().width(),
                ws.evaluators[0].map().height()
            ),
            (512, 256)
        );
        assert_eq!(ws.tile_resolution(0, 1002), [128; 2]);
        assert_eq!(ws.tile_resolution(0, 1011), [64; 2]);
        assert_eq!(ws.resolution_label(0), "up to 256\u{b2} \u{d7} 3 tiles");
        assert!(ws.take_surface_changed(), "the UVs moved");

        let dir = tempfile::tempdir().expect("dir");
        s.settings.export.preset = "Separate maps".into();
        s.settings.export.size = 0;
        let req = s.export_request(dir.path().to_owned());
        let report = s.export_blocking(req).expect("export");
        let base = |tile: u32| {
            report
                .files
                .iter()
                .find(|f| f.udim == Some(tile) && f.path.to_string_lossy().contains("BaseColor"))
                .unwrap_or_else(|| panic!("no base color for {tile}"))
        };
        assert_eq!((base(1001).width, base(1001).height), (256, 256));
        assert_eq!((base(1002).width, base(1002).height), (128, 128));
        assert_eq!((base(1011).width, base(1011).height), (64, 64));
        // The stroke was replayed into the new layout: 1002's left edge is red.
        let img = cadmium_image_io::read_png(&base(1002).path).expect("read");
        let comps = img.data.len() / (img.width * img.height) as usize;
        let reddest = (0..16)
            .flat_map(|x| (0..img.height).map(move |y| (x, y)))
            .map(|(x, y)| {
                let i = (y * img.width + x) as usize * comps;
                img.data[i] - img.data[i + 1]
            })
            .fold(0.0f32, f32::max);
        assert!(
            reddest > 0.5,
            "1002 is painted at its left edge ({reddest})"
        );

        // Undo both: the full-size grid again.
        let ws = s.ws.as_mut().expect("ws");
        ws.undo();
        ws.undo();
        assert_eq!(
            (
                ws.evaluators[0].map().width(),
                ws.evaluators[0].map().height()
            ),
            (512, 512)
        );
        assert!(ws.project.texture_sets[0].tile_scales.is_empty());
        // Too small to halve: 64^2 tiles stay whole.
        ws.execute(
            "Resolution",
            cadmium_document::Command::SetResolution {
                set,
                resolution: [64, 64],
            },
        )
        .expect("resolution");
        ws.execute(
            "Tile resolution",
            cadmium_document::Command::SetTileScale {
                set,
                tile: 1002,
                scale: 1,
            },
        )
        .expect("scale");
        assert_eq!(ws.tile_resolution(0, 1002), [64; 2]);
    }

    /// A stroke across a UDIM tile border lands in both tiles' files; each tile is its own
    /// file named with its tile number, at the Texture Set's resolution.
    #[test]
    fn textures_need_not_be_square() {
        let mut s = session();
        s.ws = Some(Workspace::new_project("fixture:udim_plane", 128).expect("workspace"));
        s.set_resolution(0, [128, 64]);
        s.wait_for_job();
        let ws = s.ws.as_mut().expect("ws");
        assert_eq!(ws.resolution_label(0), "128 \u{d7} 64 \u{d7} 3 tiles");
        let map = ws.evaluators[0].map();
        assert_eq!((map.width(), map.height()), (256, 128), "2 \u{d7} 2 tiles");
        assert_eq!(ws.tile_resolution(0, 1002), [128, 64]);
        // (No side of a tile is below 64 texels.)
        assert_eq!(crate::workspace::tile_sizes([128, 64]), [[128, 64]]);
        assert_eq!(
            crate::workspace::tile_sizes([512, 128]),
            [[512, 128], [256, 64]]
        );
        paint_across(ws);
        let dir = tempfile::tempdir().expect("dir");
        s.settings.export.preset = "Separate maps".into();
        for (size, want) in [(0, (128, 64)), (32, (32, 16))] {
            s.settings.export.size = size;
            let req = s.export_request(dir.path().to_owned());
            let report = s.export_blocking(req).expect("export");
            assert!(!report.files.is_empty());
            for f in &report.files {
                assert_eq!((f.width, f.height), want);
                let read = cadmium_image_io::read_png(&f.path).expect("read");
                assert_eq!((read.width, read.height), want);
            }
        }
        // It is saved, and undone.
        let file = dir.path().join("wide.cdproj");
        let ws = s.ws.as_mut().expect("ws");
        ws.save(Some(&file)).expect("saves");
        let (again, _) = Workspace::open_project(&file).expect("opens");
        assert_eq!(again.project.texture_sets[0].resolution, [128, 64]);
        while s
            .ws
            .as_ref()
            .is_some_and(|w| w.history.undo_label().is_some())
        {
            s.undo(false);
            s.wait_for_job();
        }
        let ws = s.ws.as_ref().expect("ws");
        assert_eq!(ws.project.texture_sets[0].resolution, [128, 128]);
    }

    #[test]
    fn udim_sets_export_one_file_per_tile() {
        let mut s = session();
        s.ws = Some(Workspace::new_project("fixture:udim_plane", 32).expect("workspace"));
        let ws = s.ws.as_mut().expect("ws");
        assert_eq!(ws.udim_layout(0).expect("udim").tiles, [1001, 1002, 1011]);
        assert_eq!(
            (
                ws.evaluators[0].map().width(),
                ws.evaluators[0].map().height()
            ),
            (64, 64),
            "a 2 \u{d7} 2 atlas of 32\u{b2} tiles"
        );
        assert_eq!(ws.resolution_label(0), "32\u{b2} \u{d7} 3 tiles");
        paint_across(ws);

        let dir = tempfile::tempdir().expect("dir");
        s.settings.export.preset = "Separate maps".into();
        s.settings.export.size = 0;
        let req = s.export_request(dir.path().to_owned());
        let planned = planned_files(&s, &req);
        let report = s.export_blocking(req).expect("export");
        assert_eq!(report.files.len(), planned.len());
        let base = |tile: u32| {
            let f = report
                .files
                .iter()
                .find(|f| {
                    f.udim == Some(tile)
                        && f.path
                            .to_string_lossy()
                            .ends_with(&format!("BaseColor.{tile}.png"))
                })
                .unwrap_or_else(|| panic!("no base color file for {tile}"));
            assert_eq!((f.width, f.height), (32, 32));
            cadmium_image_io::read_png(&f.path).expect("read")
        };
        let reddest = |img: &cadmium_image_io::Image, columns: std::ops::Range<u32>| {
            let comps = img.data.len() / (img.width * img.height) as usize;
            columns
                .flat_map(|x| (0..img.height).map(move |y| (x, y)))
                .map(|(x, y)| {
                    let i = (y * img.width + x) as usize * comps;
                    img.data[i] - img.data[i + 1]
                })
                .fold(0.0f32, f32::max)
        };
        // The stroke ends at the right edge of 1001 and starts at the left edge of 1002.
        let (t1, t2, t3) = (base(1001), base(1002), base(1011));
        assert!(
            reddest(&t1, 24..32) > 0.5,
            "1001 is painted at its right edge"
        );
        assert!(reddest(&t1, 0..8) < 0.1, "1001's left edge is not");
        assert!(reddest(&t2, 0..8) > 0.5, "1002 is painted at its left edge");
        assert!(reddest(&t3, 0..32) < 0.1, "1011 is untouched");
        let manifest: preset::Manifest = serde_json::from_str(
            &std::fs::read_to_string(report.manifest.as_ref().expect("a manifest"))
                .expect("manifest"),
        )
        .expect("parse");
        assert_eq!(manifest.files, report.files);
    }
}
