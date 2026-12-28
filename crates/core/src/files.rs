//! The files a project is made of: its mesh, the meshes its bakes read and the images that were
//! imported. The project has copies of what it needs, so nothing is lost when one of them moves
//! or changes; here it is told which did, they are found again, and what changed is taken over.

use crate::session::{Level, Session};
use crate::workspace::{Workspace, resolve_source};
use cadmium_document::{Command, FileSource, Layer, ReadAs, Resource, ResourceId, ResourceKind};
use cadmium_image_io::Meaning;
use cadmium_material::space::ColorSpace;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant, SystemTime};

/// An image on its way into the project.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageFile {
    pub name: String,
    pub bytes: Vec<u8>,
    /// The file it is from, if it is from one.
    pub path: Option<PathBuf>,
}

impl ImageFile {
    pub fn read(path: &Path) -> Result<ImageFile, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(ImageFile {
            name: crate::pictures::stem(path),
            bytes,
            // (Found again wherever the program is started from.)
            path: Some(std::path::absolute(path).unwrap_or_else(|_| path.to_owned())),
        })
    }

    /// The resource it is in the project: the file as it is, but for floating-point numbers, which
    /// are kept as 16-bit ones for what they are used as.
    pub fn resource(self, kind: ResourceKind, read_as: ReadAs) -> Result<Resource, String> {
        self.resource_in(kind, read_as, ColorSpace::Srgb)
    }

    /// [`ImageFile::resource`] of a file whose colours are in `space`.
    pub fn resource_in(
        self,
        kind: ResourceKind,
        read_as: ReadAs,
        space: ColorSpace,
    ) -> Result<Resource, String> {
        let meaning = match read_as {
            ReadAs::Color => Meaning::Color,
            ReadAs::Value => Meaning::Value,
            ReadAs::Normal => Meaning::Normal,
        };
        let hash = ResourceId::of(&self.bytes);
        let flattened = cadmium_image_io::flattened(&self.bytes, meaning, space)
            .map_err(|e| format!("Not a usable image: {e}"))?;
        let read_as = if flattened.is_some() {
            read_as
        } else {
            ReadAs::Color
        };
        let bytes = match flattened {
            Some(new) => new,
            None => crate::decals::whole_image(self.bytes)?,
        };
        let source = self.path.map(|path| FileSource {
            path,
            hash,
            read_as,
            space,
        });
        Ok(Resource {
            source,
            ..Resource::new(&self.name, kind, bytes)
        })
    }
}

/// Whether two resources are from different files.
fn elsewhere(a: &Resource, b: &Resource) -> bool {
    matches!((&a.source, &b.source), (Some(a), Some(b)) if a.path != b.path)
}

/// `new` as a resource of its own if one of `there` has the same contents from another file (two
/// plain black maps, say): each of them may change later.
pub(crate) fn of_its_own<'a>(
    mut new: Resource,
    there: impl Iterator<Item = &'a Resource> + Clone,
) -> Resource {
    const PNG: &[u8] = b"\x89PNG";
    let Some(path) = new.source.as_ref().map(|s| s.path.clone()) else {
        return new;
    };
    if new.data.starts_with(PNG) && there.clone().any(|r| r.id == new.id && elsewhere(r, &new)) {
        // (What follows the end of a PNG is not looked at.)
        let own = ResourceId::of(path.to_string_lossy().as_bytes());
        new.data.extend(own.0.to_le_bytes());
        new.id = ResourceId::of(&new.data);
    }
    new
}

impl<N: Into<String>> From<(N, Vec<u8>)> for ImageFile {
    fn from((name, bytes): (N, Vec<u8>)) -> Self {
        ImageFile {
            name: name.into(),
            bytes,
            path: None,
        }
    }
}

/// What a floating-point picture for `channel` (`None`: a mask) is read as.
pub fn read_as_for(channel: Option<cadmium_material::Channel>) -> ReadAs {
    use cadmium_material::{Channel, Semantics};
    match channel {
        Some(Channel::Normal) => ReadAs::Normal,
        Some(c) if c.semantics() == Semantics::Color => ReadAs::Color,
        _ => ReadAs::Value,
    }
}

/// What a file is in the project.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum FileUse {
    /// The mesh that is painted.
    Mesh,
    /// A high poly or a cage, by the path the bake settings have.
    Bake(String),
    Image(ResourceId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FileState {
    /// It is what the project has.
    Same,
    /// It is there, and something else than when it was read.
    Changed,
    Missing,
}

impl FileState {
    pub fn label(self) -> &'static str {
        match self {
            FileState::Same => "up to date",
            FileState::Changed => "changed since",
            FileState::Missing => "not found",
        }
    }
}

/// A file's length and when it was written: a glance at whether it is still the same.
type Stamp = (u64, Option<SystemTime>);

/// A file the project is made of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectFile {
    pub is: FileUse,
    pub name: String,
    pub path: PathBuf,
    /// The project has a copy: it can do without the file.
    pub copy: bool,
    /// What was found (`None`: nobody looked yet).
    pub state: Option<FileState>,
    /// What it was when it was read.
    was: Option<Checksum>,
    stamp: Option<Stamp>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Checksum {
    Sha256(String),
    Id(ResourceId),
}

impl Checksum {
    fn fits(&self, path: &Path) -> bool {
        match self {
            Checksum::Sha256(was) => {
                was.is_empty() || cadmium_project_io::hash_file(path).is_ok_and(|h| h == *was)
            }
            Checksum::Id(was) => std::fs::read(path).is_ok_and(|b| ResourceId::of(&b) == *was),
        }
    }
}

impl ProjectFile {
    /// Looks at the file, or takes over what was found `before` when it was not touched since.
    fn look(&mut self, before: &[ProjectFile]) {
        self.stamp = std::fs::metadata(&self.path)
            .ok()
            .filter(|m| m.is_file())
            .map(|m| (m.len(), m.modified().ok()));
        if self.stamp.is_none() {
            self.state = Some(FileState::Missing);
            return;
        }
        let known = before
            .iter()
            .find(|f| f.path == self.path && f.was == self.was && f.stamp == self.stamp);
        self.state = known.and_then(|f| f.state).or_else(|| {
            let same = self.was.as_ref().is_none_or(|w| w.fits(&self.path));
            Some(if same {
                FileState::Same
            } else {
                FileState::Changed
            })
        });
    }
}

/// The files `project`, stored at `home`, names: its models first, and how many those are. (Nothing
/// is looked for.)
pub(crate) fn files_named(
    project: &cadmium_document::Project,
    home: &Path,
) -> (Vec<PathBuf>, usize) {
    let bakes = project.texture_sets.iter().map(|s| &s.bake);
    let stored = project.mesh.path.to_string_lossy().into_owned();
    let mut out: Vec<PathBuf> = std::iter::once(&stored)
        .chain(bakes.flat_map(|b| b.high_poly.iter().chain(&b.cage)))
        .filter(|p| !p.starts_with(crate::workspace::FIXTURE_PREFIX))
        .map(|p| resolve_source(Some(home), p))
        .collect();
    let models = out.len();
    let sources = project.resources.iter().filter_map(|r| r.source.as_ref());
    out.extend(sources.map(|s| s.path.clone()));
    (out, models)
}

impl Workspace {
    /// The files the project is made of. (Nobody looks at them here.)
    pub fn files(&self) -> Vec<ProjectFile> {
        let mut out = Vec::new();
        let home = self.project_path.as_deref();
        let name = |p: &Path| {
            p.file_name()
                .map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into())
        };
        let mesh = &self.project.mesh;
        let stored = mesh.path.to_string_lossy();
        if !stored.starts_with(crate::workspace::FIXTURE_PREFIX) {
            out.push(ProjectFile {
                is: FileUse::Mesh,
                name: name(&mesh.path),
                path: resolve_source(home, &stored),
                copy: mesh.embed,
                state: None,
                was: Some(Checksum::Sha256(mesh.sha256.clone())),
                stamp: None,
            });
        }
        let mut seen = HashSet::new();
        for b in self.project.texture_sets.iter().map(|s| &s.bake) {
            for stored in b.high_poly.iter().chain(&b.cage) {
                if !stored.starts_with(crate::workspace::FIXTURE_PREFIX) && seen.insert(stored) {
                    let path = resolve_source(home, stored);
                    out.push(ProjectFile {
                        is: FileUse::Bake(stored.clone()),
                        name: name(&path),
                        path,
                        copy: b.embed_sources,
                        state: None,
                        was: None,
                        stamp: None,
                    });
                }
            }
        }
        for r in &self.project.resources {
            if let Some(s) = &r.source {
                out.push(ProjectFile {
                    is: FileUse::Image(r.id),
                    name: r.name.clone(),
                    path: s.path.clone(),
                    copy: true,
                    state: None,
                    was: Some(Checksum::Id(s.hash)),
                    stamp: None,
                });
            }
        }
        out
    }

    /// Says where some of the project's files are now (one step to undo). What is in them is taken
    /// over by [`Workspace::update_images`], or by replacing the mesh.
    pub fn point_to(&mut self, files: &[(FileUse, PathBuf)]) -> Result<(), String> {
        let mut commands = Vec::new();
        let mut moved: HashMap<&str, String> = HashMap::new();
        for (file, path) in files {
            let path = std::path::absolute(path).unwrap_or_else(|_| path.clone());
            match file {
                FileUse::Mesh => commands.push(Command::SetMeshFile {
                    path,
                    embed: self.project.mesh.embed,
                }),
                FileUse::Bake(stored) => {
                    moved.insert(stored, path.to_string_lossy().into_owned());
                }
                FileUse::Image(id) => {
                    let source = self.project.resource(*id).and_then(|r| r.source.clone());
                    let source = source.ok_or("That image is not from a file.")?;
                    commands.push(Command::SetResourceSource {
                        id: *id,
                        source: Some(FileSource { path, ..source }),
                    });
                }
            }
        }
        for set in &self.project.texture_sets {
            let mut settings = set.bake.clone();
            for p in settings.high_poly.iter_mut().chain(&mut settings.cage) {
                if let Some(new) = moved.get(p.as_str()) {
                    p.clone_from(new);
                }
            }
            if settings != set.bake {
                commands.push(Command::SetBakeSettings {
                    set: set.id,
                    settings,
                });
            }
        }
        if commands.is_empty() {
            return Err("There is no such file in the project.".into());
        }
        self.execute("Find files", Command::Batch(commands))
    }

    /// Reads the images `ids` from their files again and puts them wherever they were used (one step
    /// to undo). Returns what each became.
    pub fn update_images(
        &mut self,
        ids: &[ResourceId],
    ) -> Result<HashMap<ResourceId, ResourceId>, String> {
        self.read_images_again(ids, None, "Update images")
    }

    /// Says what space the colours of an image are in (one step to undo): it is read again, from
    /// its file or, where that is gone and the project has it as it was, from there. Returns what
    /// it became.
    pub fn set_image_space(
        &mut self,
        id: ResourceId,
        space: ColorSpace,
    ) -> Result<ResourceId, String> {
        let now = self.project.resource(id).and_then(|r| r.source.as_ref());
        if now.is_some_and(|s| s.space == space) {
            return Ok(id);
        }
        let became = self.read_images_again(&[id], Some(space), "Change color space")?;
        Ok(became.get(&id).copied().unwrap_or(id))
    }

    fn read_images_again(
        &mut self,
        ids: &[ResourceId],
        space: Option<ColorSpace>,
        what: &str,
    ) -> Result<HashMap<ResourceId, ResourceId>, String> {
        self.end_stroke();
        let mut became: HashMap<ResourceId, ResourceId> = HashMap::new();
        let mut added: Vec<Resource> = Vec::new();
        let mut commands = Vec::new();
        for id in ids {
            let old = self
                .project
                .resource(*id)
                .ok_or("There is no such image.")?;
            let source = old.source.clone().ok_or("That image is not from a file.")?;
            let file = match ImageFile::read(&source.path) {
                Ok(f) => f,
                Err(_) if space.is_some() && source.hash == old.id => ImageFile {
                    name: old.name.clone(),
                    bytes: old.data.clone(),
                    path: Some(source.path.clone()),
                },
                Err(e) => return Err(e),
            };
            let file = ImageFile {
                name: old.name.clone(),
                ..file
            };
            let new = file
                .resource_in(old.kind, source.read_as, space.unwrap_or(source.space))
                .map_err(|e| format!("{}: {e}", source.path.display()))?;
            if old.kind == ResourceKind::BrushAlpha {
                cadmium_image_io::decode_alpha(&new.data).map(|_| ())
            } else {
                cadmium_image_io::image_size(&new.data).map(|_| ())
            }
            .map_err(|e| format!("{} is not a usable image: {e}", source.path.display()))?;
            let others = self.project.resources.iter().filter(|r| r.id != *id);
            let new = of_its_own(new, others.chain(&added));
            if new.id == *id {
                // (The same picture in another file: only that is new.)
                commands.push(Command::SetResourceSource {
                    id: *id,
                    source: new.source,
                });
                continue;
            }
            became.insert(*id, new.id);
            let there = |r: &Resource| r.id == new.id;
            if !self.project.resources.iter().any(there) && !added.iter().any(there) {
                added.push(new);
            }
        }
        commands.extend(
            added
                .into_iter()
                .map(|resource| Command::AddResource { resource }),
        );
        let to = |id: ResourceId| became.get(&id).copied().unwrap_or(id);
        for graph in &self.project.graphs {
            let mut g = graph.clone();
            for t in g.textures_mut() {
                if let cadmium_painting::TextureSource::Image(id) = &mut t.source {
                    *id = to(*id);
                }
            }
            if g != *graph {
                commands.push(Command::SetGraph(Box::new(g)));
            }
        }
        for set in &self.project.texture_sets {
            let mut settings = set.bake.clone();
            for id in settings
                .imported
                .values_mut()
                .flat_map(|m| m.tiles.values_mut())
            {
                *id = to(*id);
            }
            if settings != set.bake {
                commands.push(Command::SetBakeSettings {
                    set: set.id,
                    settings,
                });
            }
            let mut layers: Vec<Layer> = set.layers.clone();
            layers.iter_mut().for_each(|l| l.map_images(&to));
            if layers != set.layers {
                commands.push(Command::SetLayers {
                    set: set.id,
                    layers,
                });
            }
        }
        commands.extend(
            became
                .keys()
                .filter(|id| !became.values().any(|new| new == *id))
                .map(|&id| Command::RemoveResource { id }),
        );
        if commands.is_empty() {
            return Ok(became);
        }
        self.quick_snapshot = None;
        self.execute_whatever_is_locked(what, Command::Batch(commands))?;
        Ok(became)
    }

    /// Whether the project file has a copy of the mesh in it.
    pub fn embed_mesh(&mut self, embed: bool) -> Result<(), String> {
        let path = self.project.mesh.path.clone();
        self.execute(
            if embed {
                "Keep the mesh in the project"
            } else {
                "Link the mesh"
            },
            Command::SetMeshFile { path, embed },
        )
    }
}

/// What to do about images that changed on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WhenChanged {
    #[default]
    Tell,
    /// They are read again by themselves.
    Update,
    Nothing,
}

impl WhenChanged {
    pub const ALL: [WhenChanged; 3] =
        [WhenChanged::Tell, WhenChanged::Update, WhenChanged::Nothing];

    pub fn label(self) -> &'static str {
        match self {
            WhenChanged::Tell => "Tell me that images changed",
            WhenChanged::Update => "Update the images",
            WhenChanged::Nothing => "Do nothing",
        }
    }
}

/// The project's files as they were found, looked at in the background.
#[derive(Debug, Default)]
pub struct Files {
    pub list: Vec<ProjectFile>,
    looking: Option<Receiver<Vec<ProjectFile>>>,
    looked: Option<Instant>,
    /// What the user was told about, so that it is said once.
    told: HashSet<(PathBuf, Option<Stamp>)>,
}

/// Files are not looked at again sooner than this when the window is returned to.
const PAUSE: Duration = Duration::from_secs(2);

/// Folders are searched this deep, and this many files and folders at most.
const DEPTH: usize = 12;
const MOST: usize = 400_000;

/// The files in `folder` and below called one of `names` (in lower case).
fn search(folder: &Path, names: &HashSet<String>) -> HashMap<String, Vec<PathBuf>> {
    let mut out: HashMap<String, Vec<PathBuf>> = HashMap::new();
    let mut folders = std::collections::VecDeque::from([(folder.to_owned(), 0)]);
    let mut seen = 0;
    while let Some((folder, depth)) = folders.pop_front() {
        for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            seen += 1;
            if seen > MOST {
                return out;
            }
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            // (Links are not followed: they may lead in circles.)
            if kind.is_dir() && depth < DEPTH {
                folders.push_back((entry.path(), depth + 1));
            } else if kind.is_file() {
                let name = entry.file_name().to_string_lossy().to_lowercase();
                if names.contains(&name) {
                    out.entry(name).or_default().push(entry.path());
                }
            }
        }
    }
    out
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default()
}

impl Session {
    /// Looks at the project's files in the background; what changed is dealt with as the settings
    /// say when that is done.
    pub fn look_at_files(&mut self) {
        let Some(ws) = &self.ws else { return };
        if self.files.looking.is_some() {
            return;
        }
        let mut files = ws.files();
        let before = std::mem::take(&mut self.files.list);
        self.files.list.clone_from(&before);
        self.files.looked = Some(Instant::now());
        if files.is_empty() {
            self.files.list.clear();
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let waker = self.waker();
        std::thread::spawn(move || {
            files.iter_mut().for_each(|f| f.look(&before));
            let _ = tx.send(files);
            waker();
        });
        self.files.looking = Some(rx);
    }

    /// The window has the focus again: something may have been changed elsewhere.
    pub fn returned_to(&mut self) {
        let due = self.files.looked.is_none_or(|t| t.elapsed() > PAUSE);
        if due && self.settings.when_files_change != WhenChanged::Nothing {
            self.look_at_files();
        }
    }

    /// Whether the files are being looked at.
    pub fn looking_at_files(&self) -> bool {
        self.files.looking.is_some()
    }

    /// Takes what was found about the files (each frame).
    pub fn poll_files(&mut self) {
        let Some(rx) = &self.files.looking else {
            // A project that was just opened: its files may have changed since it was saved.
            if self.files.looked.is_none() && self.ws.is_some() {
                self.returned_to();
            }
            return;
        };
        match rx.try_recv() {
            Ok(found) => {
                self.files.looking = None;
                self.found(found);
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => self.files.looking = None,
        }
    }

    /// Looks at the files, and waits for it.
    pub fn look_at_files_now(&mut self) -> &[ProjectFile] {
        self.files.looking = None;
        let mut files = self.ws.as_ref().map(Workspace::files).unwrap_or_default();
        let before = std::mem::take(&mut self.files.list);
        files.iter_mut().for_each(|f| f.look(&before));
        self.files.list = files;
        self.files.looked = Some(Instant::now());
        &self.files.list
    }

    fn found(&mut self, found: Vec<ProjectFile>) {
        self.files.list = found;
        let new: Vec<ProjectFile> = self
            .files
            .list
            .iter()
            .filter(|f| f.state == Some(FileState::Changed))
            .filter(|f| !self.files.told.contains(&(f.path.clone(), f.stamp)))
            .cloned()
            .collect();
        if !new.is_empty() {
            let paths: Vec<String> = new.iter().map(|f| f.path.display().to_string()).collect();
            let event = serde_json::json!({ "event": "files_changed", "files": paths });
            self.tell_plugins(event, None);
        }
        if new.is_empty() || self.settings.when_files_change == WhenChanged::Nothing {
            return;
        }
        let busy = self.job.is_some() || self.ws.as_ref().is_some_and(|w| w.is_painting());
        let images: Vec<ResourceId> = new
            .iter()
            .filter_map(|f| match f.is {
                FileUse::Image(id) => Some(id),
                _ => None,
            })
            .collect();
        let update = self.settings.when_files_change == WhenChanged::Update;
        if update && !images.is_empty() {
            if busy {
                // (Told next time.)
                self.files.looked = None;
                return;
            }
            self.update_images(&images);
        }
        let told: Vec<&ProjectFile> = new
            .iter()
            .filter(|f| !update || !matches!(f.is, FileUse::Image(_)))
            .collect();
        if !told.is_empty() {
            let names: Vec<String> = told
                .iter()
                .map(|f| format!("\u{201c}{}\u{201d}", f.name))
                .collect();
            self.notify(
                Level::Info,
                format!(
                    "Changed on disk: {}. Update in File \u{2192} Project files\u{2026}",
                    crate::workspace::some_of(&names, 4)
                ),
            );
        }
        self.files
            .told
            .extend(new.into_iter().map(|f| (f.path, f.stamp)));
    }

    /// Reads images from their files again (see [`Workspace::update_images`]).
    pub fn update_images(&mut self, ids: &[ResourceId]) {
        let Some(ws) = &mut self.ws else { return };
        match ws.update_images(ids) {
            Ok(became) => {
                self.use_updated(&became);
                let text = match ids.len() {
                    1 => "Updated 1 image from its file".to_owned(),
                    n => format!("Updated {n} images from their files"),
                };
                self.notify(Level::Success, text);
            }
            Err(e) => self.notify(Level::Error, format!("The images were not updated. {e}")),
        }
        self.look_at_files();
    }

    /// Says what space the colours of an image are in (see [`Workspace::set_image_space`]).
    pub fn set_image_space(&mut self, id: ResourceId, space: ColorSpace) {
        let Some(ws) = &mut self.ws else { return };
        match ws.set_image_space(id, space) {
            Ok(new) => self.use_updated(&[(id, new)].into()),
            Err(e) => self.notify(Level::Error, format!("The image stays as it is. {e}")),
        }
        self.look_at_files();
    }

    /// The brush, the stencil and the projection use what images became.
    pub(crate) fn use_updated(&mut self, became: &HashMap<ResourceId, ResourceId>) {
        let to = |id: ResourceId| became.get(&id).copied().unwrap_or(id);
        let brush = &mut self.settings.paint.brush;
        *brush = brush.with_alphas(|a| match a {
            cadmium_painting::BrushAlpha::Image(id) => cadmium_painting::BrushAlpha::Image(to(id)),
            other => other,
        });
        self.stencil_image = self.stencil_image.map(to);
        self.projection
            .images
            .values_mut()
            .for_each(|id| *id = to(*id));
    }

    /// Takes over what changed in `file`: reads the image again, or replaces the mesh.
    pub fn update_file(&mut self, file: &ProjectFile) {
        match &file.is {
            FileUse::Image(id) => self.update_images(&[*id]),
            FileUse::Mesh => self.replace_mesh(file.path.clone()),
            FileUse::Bake(_) => {}
        }
    }

    /// Asks where `file` is now.
    pub fn find_file_dialog(&mut self, file: &ProjectFile) {
        let kinds: (&str, &[&str]) = match file.is {
            FileUse::Image(_) => ("Images", &crate::session::IMAGE_EXTENSIONS),
            _ => ("Meshes", &crate::baking::MESH_EXTENSIONS),
        };
        let picked = crate::dialog::FileDialog::new()
            .set_title(&format!("Where is {}?", file.name))
            .add_filter(kinds.0, kinds.1)
            .pick_file();
        if let Some(path) = picked {
            self.point_to(vec![(file.is.clone(), path)]);
        }
    }

    fn point_to(&mut self, files: Vec<(FileUse, PathBuf)>) {
        let Some(ws) = &mut self.ws else { return };
        if let Err(e) = ws.point_to(&files) {
            self.notify(Level::Error, e);
        }
        self.look_at_files();
    }

    /// Asks for a folder and looks there for the files that were not found.
    pub fn find_files_dialog(&mut self) {
        let picked = crate::dialog::FileDialog::new()
            .set_title("Look for the missing files in")
            .pick_folder();
        if let Some(folder) = picked {
            match self.find_files_in(&folder) {
                Ok(0) => self.notify(
                    Level::Warn,
                    format!("None of the missing files are in {}.", folder.display()),
                ),
                Ok(n) => self.notify(Level::Success, format!("Found {n} of the missing files")),
                Err(e) => self.notify(Level::Error, e),
            }
        }
    }

    /// Looks for the files that are missing in `folder` and below, by their names, and says how many
    /// were found. Where there are several of a name, the one that is what the project read counts.
    pub fn find_files_in(&mut self, folder: &Path) -> Result<usize, String> {
        if !folder.is_dir() {
            return Err(format!("{} is not a folder.", folder.display()));
        }
        let missing: Vec<ProjectFile> = self
            .look_at_files_now()
            .iter()
            .filter(|f| f.state == Some(FileState::Missing))
            .cloned()
            .collect();
        let names = missing.iter().map(|f| file_name(&f.path)).collect();
        let there = search(folder, &names);
        let found: Vec<(FileUse, PathBuf)> = missing
            .into_iter()
            .filter_map(|f| {
                let all = there.get(&file_name(&f.path))?;
                let right = f
                    .was
                    .as_ref()
                    .and_then(|was| all.iter().find(|p| was.fits(p)));
                Some((f.is, right.or(all.first())?.clone()))
            })
            .collect();
        if found.is_empty() {
            return Ok(0);
        }
        let ws = self.ws.as_mut().ok_or("No project is open.")?;
        ws.point_to(&found)?;
        self.look_at_files_now();
        Ok(found.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadmium_document::LayerContent;
    use cadmium_image_io::{RawImage, RawPixels, encode_png_raw};
    use cadmium_material::Channel;

    fn png(rgba: [u8; 4], side: u32) -> Vec<u8> {
        encode_png_raw(&RawImage {
            width: side,
            height: side,
            components: 4,
            pixels: RawPixels::U8(rgba.repeat((side * side) as usize)),
        })
        .expect("a PNG")
    }

    fn session(model: &str) -> Session {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws = Some(Workspace::new_project(model, 64).expect("workspace"));
        s
    }

    fn base(s: &Session) -> glam::Vec3 {
        let ws = s.ws.as_ref().expect("ws");
        let map = ws.evaluators[0].composite(ws.stack(0), Channel::BaseColor);
        let all = ws.evaluators[0].attributes();
        let i = all.valid.iter().position(|v| *v).expect("a texel");
        map[i].truncate()
    }

    fn states(s: &mut Session) -> Vec<(String, FileState)> {
        let files = s.look_at_files_now().iter();
        files
            .map(|f| (f.name.clone(), f.state.expect("looked at")))
            .collect()
    }

    #[test]
    fn changed_images_are_read_again_wherever_they_are_used() {
        let dir = tempfile::tempdir().expect("dir");
        let rust = dir.path().join("rust.png");
        std::fs::write(&rust, png([255, 0, 0, 255], 4)).expect("written");
        let mut s = session("fixture:cube");
        let ws = s.ws.as_mut().expect("ws");
        ws.add_material_of(
            [ImageFile::read(&rust).expect("read")],
            None,
            crate::pictures::first_placement(),
        )
        .expect("a material");
        let old = ws.project.resources[0].id;
        s.stencil_image = Some(old);
        assert_eq!(states(&mut s), [("rust".into(), FileState::Same)]);
        assert_eq!(base(&s), glam::Vec3::X);
        std::fs::write(&rust, png([0, 255, 0, 255], 8)).expect("written");
        assert_eq!(states(&mut s), [("rust".into(), FileState::Changed)]);
        s.update_images(&[old]);
        assert_eq!(base(&s), glam::Vec3::Y);
        assert_eq!(states(&mut s), [("rust".into(), FileState::Same)]);
        let ws = s.ws.as_mut().expect("ws");
        assert_eq!(ws.project.resources.len(), 1, "the old one is gone");
        let new = ws.project.resources[0].id;
        assert!(new != old && s.stencil_image == Some(new));
        assert!(ws.project.validate().is_ok());
        // One step to undo.
        assert_eq!(ws.undo().as_deref(), Some("Update images"));
        assert_eq!(base(&s), glam::Vec3::X);
        assert_eq!(states(&mut s), [("rust".into(), FileState::Changed)]);
        // By itself, if that is wanted, once the window is returned to.
        s.settings.when_files_change = WhenChanged::Update;
        s.files.looked = None;
        s.returned_to();
        while s.looking_at_files() {
            s.poll_files();
            std::thread::yield_now();
        }
        assert_eq!(base(&s), glam::Vec3::Y);
        // A file that is no image any more changes nothing.
        std::fs::write(&rust, b"nothing").expect("written");
        let ws = s.ws.as_mut().expect("ws");
        let id = ws.project.resources[0].id;
        assert!(ws.update_images(&[id]).is_err());
        assert_eq!(base(&s), glam::Vec3::Y);
    }

    #[test]
    fn files_that_moved_are_found_by_their_names() {
        let dir = tempfile::tempdir().expect("dir");
        let at = |p: &str| dir.path().join(p);
        std::fs::create_dir_all(at("new/deep/er")).expect("folders");
        std::fs::create_dir_all(at("new/other")).expect("folders");
        let cube = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n";
        for (name, bytes) in [
            ("mesh.obj", cube.as_bytes().to_vec()),
            ("high.obj", cube.as_bytes().to_vec()),
            ("wall.png", png([0, 0, 255, 255], 4)),
        ] {
            std::fs::write(at(name), bytes).expect("written");
        }
        let mut s = session(&at("mesh.obj").to_string_lossy());
        let ws = s.ws.as_mut().expect("ws");
        ws.import_image(
            ImageFile::read(&at("wall.png")).expect("read"),
            ReadAs::Color,
        )
        .expect("imported");
        s.edit_bake(true, |b| {
            b.high_poly = vec![at("high.obj").to_string_lossy().into_owned()];
        });
        assert!(states(&mut s).iter().all(|f| f.1 == FileState::Same));
        std::fs::rename(at("mesh.obj"), at("new/mesh.obj")).expect("moved");
        std::fs::rename(at("high.obj"), at("new/other/High.obj")).expect("moved");
        std::fs::rename(at("wall.png"), at("new/deep/er/wall.png")).expect("moved");
        // (Another of the name, that is found first.)
        std::fs::write(at("new/wall.png"), png([9; 4], 4)).expect("written");
        assert!(states(&mut s).iter().all(|f| f.1 == FileState::Missing));
        assert_eq!(s.find_files_in(&at("nowhere")).ok(), None);
        assert_eq!(s.find_files_in(&at("new")), Ok(3));
        let found: Vec<PathBuf> = s.files.list.iter().map(|f| f.path.clone()).collect();
        assert_eq!(
            found,
            [
                at("new/mesh.obj"),
                at("new/other/High.obj"),
                at("new/deep/er/wall.png")
            ]
        );
        assert!(states(&mut s).iter().all(|f| f.1 == FileState::Same));
        // It is kept in the project, and is one step to undo.
        let file = at("a.cdproj");
        let ws = s.ws.as_mut().expect("ws");
        ws.save(Some(&file)).expect("saved");
        let (mut again, warnings) = Workspace::open_project(&file).expect("opened");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(again.files().len(), 3);
        assert_eq!(again.files()[2].path, at("new/deep/er/wall.png"));
        ws.undo();
        assert_eq!(ws.files()[0].path, at("mesh.obj"));
        // A project that only has a link needs the mesh: beside it is good enough.
        again.embed_mesh(false).expect("linked");
        again.save(Some(&file)).expect("saved");
        std::fs::remove_file(at("new/mesh.obj")).expect("gone");
        let error = Workspace::open_project(&file).expect_err("no mesh");
        assert!(error.contains("beside the project"), "{error}");
        std::fs::write(at("mesh.obj"), cube).expect("beside");
        let (again, _) = Workspace::open_project(&file).expect("opened");
        assert_eq!(again.project.mesh.path, at("mesh.obj"));
    }

    #[test]
    fn floating_point_images_are_kept_for_what_they_are_used_as() {
        let dir = tempfile::tempdir().expect("dir");
        let write = |name: &str, color: bool| {
            let path = dir.path().join(name);
            let data = vec![32768u16; 16 * 3];
            let format = cadmium_image_io::FileFormat::Exr([color; 4]);
            cadmium_image_io::write_image_u16(
                &path,
                4,
                4,
                cadmium_image_io::Layout::Rgb,
                data,
                cadmium_image_io::BitDepth::Sixteen,
                format,
            )
            .expect("written");
            path
        };
        let files = [
            write("Wall_Color.exr", true),
            write("Wall_Rough.exr", false),
        ];
        let mut s = session("fixture:cube");
        s.import_material_files(&files);
        let ws = s.ws.as_ref().expect("ws");
        assert_eq!(ws.project.resources.len(), 2, "{:?}", s.log_since(0));
        let i = ws.evaluators[0]
            .attributes()
            .valid
            .iter()
            .position(|v| *v)
            .expect("a texel");
        let at = |c| ws.evaluators[0].composite(ws.stack(0), c)[i].x;
        // Half as bright on screen is a fifth of the light; a value is a value.
        assert!((at(Channel::BaseColor) - 0.2140).abs() < 2e-3);
        assert!((at(Channel::Roughness) - 0.5).abs() < 2e-3);
        // (What they were read as is known when they are read again.)
        assert!(states(&mut s).iter().all(|f| f.1 == FileState::Same));
    }

    /// The same colour in files of different spaces is the same colour.
    #[test]
    fn images_are_read_in_the_space_they_are_in() {
        let dir = tempfile::tempdir().expect("dir");
        let light = glam::Vec3::new(0.5, 0.2, 0.05);
        let write = |name: &str, c: glam::Vec3, exr: bool| {
            let path = dir.path().join(name);
            let one = c.to_array().map(cadmium_material::color::quantize_u16);
            let format = match exr {
                true => cadmium_image_io::FileFormat::Exr([false; 4]),
                false => cadmium_image_io::FileFormat::Png,
            };
            cadmium_image_io::write_image_u16(
                &path,
                4,
                4,
                cadmium_image_io::Layout::Rgb,
                one.repeat(16),
                cadmium_image_io::BitDepth::Sixteen,
                format,
            )
            .expect("written");
            path
        };
        let p3 = write(
            "P3_Color.png",
            ColorSpace::DisplayP3.from_working(light),
            false,
        );
        let cg = write("Cg_Color.exr", ColorSpace::AcesCg.from_working(light), true);
        for (path, space) in [(p3, ColorSpace::DisplayP3), (cg, ColorSpace::AcesCg)] {
            let mut s = session("fixture:cube");
            s.import_material_files(std::slice::from_ref(&path));
            let ws = s.ws.as_mut().expect("ws");
            let id = ws.project.resources[0].id;
            let color = |ws: &Workspace| {
                let valid = &ws.evaluators[0].attributes().valid;
                let i = valid.iter().position(|v| *v).expect("a texel");
                ws.evaluators[0].composite(ws.stack(0), Channel::BaseColor)[i].truncate()
            };
            let off = |ws: &Workspace| (color(ws) - light).abs().max_element();
            assert!(off(ws) > 0.01, "read as sRGB it is another colour");
            let new = ws.set_image_space(id, space).expect("read again");
            assert!(off(ws) < 3e-3, "{space:?}: {} {light}", color(ws));
            let source = ws.project.resource(new).and_then(|r| r.source.clone());
            assert_eq!(source.expect("known").space, space);
            // One step, undone as one.
            ws.undo();
            assert!(off(ws) > 0.01 && ws.project.resource(id).is_some());
            ws.redo();
            assert!(off(ws) < 3e-3);
            // The file is gone: what the project has is as good, if it is as the file was.
            std::fs::remove_file(&path).expect("removed");
            let back = ws.set_image_space(new, ColorSpace::Srgb);
            assert!(back.is_err(), "it was made into another one");
            ws.undo();
            let again = ws.set_image_space(id, space);
            assert_eq!(again.is_ok(), space == ColorSpace::DisplayP3, "{again:?}");
        }
    }

    #[test]
    fn a_file_for_each_tile_makes_a_fill_on_each() {
        let dir = tempfile::tempdir().expect("dir");
        for (tile, color) in [
            (1001, [255, 0, 0, 255]),
            (1002, [0, 255, 0, 255]),
            (1011, [0, 0, 255, 255]),
            (1050, [9; 4]),
        ] {
            let path = dir.path().join(format!("Hull_Color.{tile}.png"));
            std::fs::write(path, png(color, 4)).expect("written");
        }
        let mut s = session("fixture:udim_plane");
        // (One of them is enough: the others are beside it.)
        s.import_material_files(&[dir.path().join("Hull_Color.1002.png")]);
        let ws = s.ws.as_ref().expect("ws");
        let layer = ws.project.texture_sets[0]
            .layer(ws.active_layer.expect("selected"))
            .expect("there");
        let LayerContent::Group { children } = &layer.content else {
            panic!("a group");
        };
        assert_eq!(
            (layer.props.name.as_str(), children.len()),
            ("Hull Color", 3)
        );
        let map = ws.evaluators[0].composite(ws.stack(0), Channel::BaseColor);
        let width = ws.evaluators[0].map().width();
        for (k, want) in [glam::Vec3::X, glam::Vec3::Y, glam::Vec3::Z]
            .into_iter()
            .enumerate()
        {
            let [x, y, w, h] = ws.evaluators[0].tile_cells()[k];
            let i = ((y + h / 2) * width + x + w / 2) as usize;
            assert_eq!(map[i].truncate(), want, "tile {k}");
        }
        assert_eq!(ws.project.resources.len(), 3);
    }

    #[test]
    fn relief_of_older_projects_stays_as_strong() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../project_io/tests/fixtures/v17_project.cdproj");
        let (ws, _) = Workspace::open_project(&path).expect("opened");
        // (Three tiles on two by two.)
        assert_eq!(ws.project.texture_sets[0].height_scale, 2.0);
        let layers = &ws.project.texture_sets[0].layers;
        let strengths: Vec<f32> = layers
            .iter()
            .filter_map(|l| match &l.content {
                LayerContent::Filter { filter } => match filter.kind {
                    cadmium_document::FilterKind::HeightToNormal { strength } => Some(strength),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(strengths, [3.0]);
        // Saved, it is of this version, and stays.
        let dir = tempfile::tempdir().expect("dir");
        let (mut ws, file) = (ws, dir.path().join("new.cdproj"));
        ws.save(Some(&file)).expect("saved");
        let (again, _) = Workspace::open_project(&file).expect("opened");
        assert_eq!(again.project.texture_sets[0].height_scale, 2.0);
    }
}
