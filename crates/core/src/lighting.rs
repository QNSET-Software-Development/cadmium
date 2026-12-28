//! The light and the look of the 3D view: which environment stands around the model, how it is
//! turned, the main light, shadows, what is behind the model, the wireframe. All of it is a
//! setting of the user's, not of the project.
//!
//! Environments that come with the application are made by `cadmium_renderer::environment`; the
//! user's own pictures (HDRIs) are copied into a folder next to the settings.

use crate::session::{Level, Session};
use cadmium_renderer::environment::{self, BUILT_IN, EnvironmentMap, Panorama, STUDIO, THUMBNAIL};
use cadmium_renderer::{Background, LightFrom, Lighting, ShadowLook, Wireframe};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};

/// File types an environment can be read from.
pub const ENVIRONMENT_FILES: [&str; 6] = ["hdr", "exr", "png", "jpg", "jpeg", "tif"];
/// Those that hold light rather than a picture: dropped on the window, they are environments.
pub const LIGHT_FILES: [&str; 2] = ["hdr", "exr"];

/// Where the main light comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MainLight {
    /// The environment's own: its sun, or the studio's lamps.
    #[default]
    Environment,
    /// Over the viewer's shoulder.
    Camera,
    /// Where the user put it.
    Placed,
}

impl MainLight {
    pub const ALL: [MainLight; 3] = [MainLight::Environment, MainLight::Camera, MainLight::Placed];

    pub fn label(self) -> &'static str {
        match self {
            MainLight::Environment => "Environment",
            MainLight::Camera => "Camera",
            MainLight::Placed => "Custom",
        }
    }
}

/// What is behind the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backdrop {
    #[default]
    Dark,
    Environment,
    Color,
}

impl Backdrop {
    pub const ALL: [Backdrop; 3] = [Backdrop::Dark, Backdrop::Environment, Backdrop::Color];

    pub fn label(self) -> &'static str {
        match self {
            Backdrop::Dark => "Dark",
            Backdrop::Environment => "Environment",
            Backdrop::Color => "Color",
        }
    }
}

/// The light in the 3D view (with [`crate::settings::Settings`]' exposure and environment
/// brightness).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LightSettings {
    /// A built-in environment's name, or the name of a file in the environments folder.
    pub environment: String,
    /// Degrees the environment is turned.
    pub rotation: f32,
    pub main: MainLight,
    /// The main light's brightness.
    pub strength: f32,
    /// Where a placed light is: degrees round the model, and above the ground.
    pub angle: f32,
    pub height: f32,
    pub shadows: bool,
    pub shadow_strength: f32,
    pub shadow_softness: f32,
    /// The model throws a shadow on the ground.
    pub ground_shadow: bool,
    pub backdrop: Backdrop,
    pub backdrop_blur: f32,
    /// Linear RGB.
    pub backdrop_color: [f32; 3],
}

impl Default for LightSettings {
    fn default() -> Self {
        LightSettings {
            environment: STUDIO.into(),
            rotation: 0.0,
            main: MainLight::Environment,
            strength: 1.0,
            angle: 40.0,
            height: 45.0,
            shadows: false,
            shadow_strength: 0.85,
            shadow_softness: 0.3,
            ground_shadow: true,
            backdrop: Backdrop::Dark,
            backdrop_blur: 0.35,
            backdrop_color: [0.18, 0.18, 0.18],
        }
    }
}

/// The wireframe over the model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WireSettings {
    pub on: bool,
    /// Linear RGB.
    pub color: [f32; 3],
    pub opacity: f32,
}

impl Default for WireSettings {
    fn default() -> Self {
        WireSettings {
            on: false,
            color: [0.9, 0.9, 0.9],
            opacity: 0.55,
        }
    }
}

impl WireSettings {
    pub fn look(&self) -> Option<Wireframe> {
        self.on.then_some(Wireframe {
            color: self.color,
            opacity: self.opacity,
        })
    }
}

impl LightSettings {
    /// The light as the renderer takes it, with the environment as bright as `intensity`.
    pub fn look(&self, intensity: f32) -> Lighting {
        Lighting {
            intensity,
            rotation: self.rotation,
            light: match self.main {
                MainLight::Environment => LightFrom::Environment,
                MainLight::Camera => LightFrom::Camera,
                MainLight::Placed => {
                    LightFrom::Direction(environment::from_angles(self.angle, self.height))
                }
            },
            strength: self.strength,
            shadows: self.shadows.then_some(ShadowLook {
                strength: self.shadow_strength,
                softness: self.shadow_softness,
                ground: self.ground_shadow,
            }),
            background: match self.backdrop {
                Backdrop::Dark => Background::Dark,
                Backdrop::Environment => Background::Environment(self.backdrop_blur),
                Backdrop::Color => Background::Color(self.backdrop_color),
            },
        }
    }
}

/// An environment to choose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvironmentEntry {
    /// What the settings call it ([`LightSettings::environment`]).
    pub id: String,
    /// What it is called.
    pub name: String,
    pub description: String,
    /// The user's own, which can be deleted.
    pub own: bool,
}

type Loaded = Result<EnvironmentMap, String>;

/// An environment being made ready in the background.
struct Loading {
    name: String,
    rx: Receiver<Loaded>,
}

/// The environments there are, and the one being made ready.
#[derive(Default)]
pub struct EnvironmentStore {
    folder: Option<PathBuf>,
    own: Vec<String>,
    /// Those of plugins, by file name.
    offered: Vec<(String, PathBuf)>,
    /// What the renderer has.
    shown: String,
    loading: Option<Loading>,
    /// Pictures being read and copied: each gives the name it is kept under.
    imports: Vec<Receiver<(String, Loaded)>>,
    thumbnails: HashMap<String, Arc<Vec<u8>>>,
    drawing: Option<Receiver<(String, Vec<u8>)>>,
}

impl std::fmt::Debug for EnvironmentStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnvironmentStore")
            .field("folder", &self.folder)
            .field("own", &self.own)
            .field("shown", &self.shown)
            .finish_non_exhaustive()
    }
}

fn is_environment(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| ENVIRONMENT_FILES.contains(&e.to_ascii_lowercase().as_str()))
}

/// Whether a file dropped on the window is an environment.
pub fn is_light_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| LIGHT_FILES.contains(&e.to_ascii_lowercase().as_str()))
}

fn read_environment(path: &Path) -> Loaded {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    prepare(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn prepare(bytes: &[u8]) -> Loaded {
    let image = cadmium_image_io::decode_light(bytes).map_err(|e| e.to_string())?;
    // A picture of all directions is twice as wide as high.
    let shape = image.width as f32 / image.height.max(1) as f32;
    if !(1.6..2.5).contains(&shape) {
        return Err(format!(
            "it is {} \u{d7} {}: an environment is a panorama twice as wide as it is high",
            image.width, image.height
        ));
    }
    EnvironmentMap::new(&Panorama {
        width: image.width,
        height: image.height,
        data: image.data,
    })
}

impl EnvironmentStore {
    /// The user's environments are kept in `folder`.
    pub fn in_folder(folder: PathBuf) -> Self {
        let mut store = EnvironmentStore {
            folder: Some(folder),
            ..Default::default()
        };
        store.look_again();
        store
    }

    /// Lists the folder again.
    fn look_again(&mut self) {
        self.own = self
            .folder
            .as_ref()
            .and_then(|f| std::fs::read_dir(f).ok())
            .into_iter()
            .flatten()
            .filter_map(|e| Some(e.ok()?.path()))
            .filter(|p| p.is_file() && is_environment(p))
            .filter_map(|p| Some(p.file_name()?.to_str()?.to_owned()))
            .collect();
        self.own.sort_by_key(|n| n.to_lowercase());
    }

    /// Offers the pictures `files` (of plugins) too, in the place of those offered before.
    pub(crate) fn offer(&mut self, files: Vec<PathBuf>) {
        self.offered = files
            .into_iter()
            .filter_map(|f| Some((f.file_name()?.to_str()?.to_owned(), f)))
            .collect();
    }

    fn path(&self, name: &str) -> Option<PathBuf> {
        if !self.own.iter().any(|n| n == name)
            && let Some((_, file)) = self.offered.iter().find(|(n, _)| n == name)
        {
            return Some(file.clone());
        }
        self.own
            .iter()
            .any(|n| n == name)
            .then(|| Some(self.folder.as_ref()?.join(name)))?
    }

    /// The environments to choose from: those that come with the application, then the user's.
    pub fn entries(&self) -> Vec<EnvironmentEntry> {
        let built_in = BUILT_IN.iter().map(|b| EnvironmentEntry {
            id: b.name.into(),
            name: b.name.into(),
            description: b.description.into(),
            own: false,
        });
        let own = self.own.iter().map(|n| EnvironmentEntry {
            id: n.clone(),
            name: display_name(n),
            description: n.clone(),
            own: true,
        });
        let offered = self.offered.iter().filter(|(n, _)| !self.own.contains(n));
        let offered = offered.map(|(n, _)| EnvironmentEntry {
            id: n.clone(),
            name: display_name(n),
            description: format!("{n}, of a plugin"),
            own: false,
        });
        built_in.chain(own).chain(offered).collect()
    }

    /// The environment `id`, read or made at once: for a session without a renderer. (The studio,
    /// where it cannot be.)
    pub fn now(&self, id: &str) -> EnvironmentMap {
        let made = match self.path(id) {
            Some(p) => read_environment(&p).ok(),
            None => EnvironmentMap::built_in(id),
        };
        made.unwrap_or_else(|| EnvironmentMap::built_in(STUDIO).expect("built in"))
    }

    pub fn is_loading(&self) -> bool {
        self.loading.is_some() || !self.imports.is_empty()
    }

    /// A small picture of environment `id` ([`THUMBNAIL`] pixels, sRGB with alpha), once it is
    /// drawn.
    pub fn thumbnail(&self, id: &str) -> Option<&Arc<Vec<u8>>> {
        self.thumbnails.get(id)
    }

    /// Draws the pictures there are none of yet, in the background.
    pub fn want_thumbnails(&mut self, waker: &crate::session::Waker) {
        if self.drawing.is_some() {
            return;
        }
        let missing: Vec<(String, Option<PathBuf>)> = self
            .entries()
            .into_iter()
            .filter(|e| !self.thumbnails.contains_key(&e.id))
            .map(|e| (self.path(&e.id), e.id))
            .map(|(path, id)| (id, path))
            .collect();
        if missing.is_empty() {
            return;
        }
        let (tx, rx) = channel();
        let waker = waker.clone();
        self.drawing = Some(rx);
        std::thread::spawn(move || {
            for (id, path) in missing {
                let kept = path.as_deref().map(thumbnail_file);
                let picture = kept
                    .as_deref()
                    .and_then(read_thumbnail)
                    .or_else(|| {
                        let Some(p) = &path else {
                            return EnvironmentMap::built_in_thumbnail(&id);
                        };
                        let map = read_environment(p).ok()?;
                        if let Some(file) = &kept {
                            write_thumbnail(file, &map.thumbnail);
                        }
                        Some(map.thumbnail)
                    })
                    // (One that cannot be read is black, and not tried over and over.)
                    .unwrap_or_else(|| [0, 0, 0, 255].repeat((THUMBNAIL.0 * THUMBNAIL.1) as usize));
                if tx.send((id, picture)).is_err() {
                    return;
                }
                waker();
            }
        });
    }
}

/// The picture of an environment is kept beside it, so that it need not be read to be listed.
fn thumbnail_file(path: &Path) -> PathBuf {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    path.with_file_name("thumbnails")
        .join(format!("{name}.png"))
}

fn read_thumbnail(file: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(file).ok()?;
    let (w, h, rgba) = cadmium_image_io::decode_rgba8(&bytes).ok()?;
    ((w, h) == THUMBNAIL).then_some(rgba)
}

fn write_thumbnail(file: &Path, rgba: &[u8]) {
    let written = file
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .map_err(|e| e.to_string())
        .and_then(|()| {
            cadmium_image_io::write_rgba8_png(file, THUMBNAIL.0, THUMBNAIL.1, rgba)
                .map_err(|e| e.to_string())
        });
    if let Err(e) = written {
        log::warn!("no thumbnail in {}: {e}", file.display());
    }
}

/// The name to keep `bytes` under in `folder`: `name`, unless another picture has it already.
fn free_name(folder: &Path, name: &str, bytes: &[u8]) -> String {
    let free = |n: &str| {
        let there = folder.join(n);
        !there.exists() || std::fs::read(&there).is_ok_and(|b| b == bytes)
    };
    let path = Path::new(name);
    let part = |p: Option<&std::ffi::OsStr>| p.unwrap_or_default().to_string_lossy().into_owned();
    let (stem, ext) = (part(path.file_stem()), part(path.extension()));
    std::iter::once(name.to_owned())
        .chain((2..1000).map(|k| format!("{stem} {k}.{ext}")))
        .find(|n| free(n))
        .unwrap_or_else(|| name.to_owned())
}

/// A file's name as it is shown: `studio_small_03_4k.hdr` is "studio small 03 4k".
fn display_name(file: &str) -> String {
    let stem = Path::new(file)
        .file_stem()
        .map_or(file.to_owned(), |s| s.to_string_lossy().into_owned());
    stem.replace(['_', '-'], " ")
}

impl Session {
    /// Chooses the environment `id` (made ready in the background).
    pub fn choose_environment(&mut self, id: &str) {
        self.settings.light.environment = id.to_owned();
    }

    /// Brings the renderer the environment the settings name, and takes in what was read in the
    /// background. Called every frame.
    pub fn sync_environment(&mut self) {
        self.finish_imports();
        let store = &mut self.environments;
        if let Some(rx) = &store.drawing {
            loop {
                match rx.try_recv() {
                    Ok((id, picture)) => {
                        store.thumbnails.insert(id, Arc::new(picture));
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        store.drawing = None;
                        break;
                    }
                }
            }
        }
        let Some(renderer) = &mut self.renderer else {
            return;
        };
        if store.shown.is_empty() {
            // (What a renderer starts with.)
            store.shown = STUDIO.into();
        }
        if let Some(loading) = &store.loading {
            match loading.rx.try_recv() {
                Err(std::sync::mpsc::TryRecvError::Empty) => return,
                Ok(Ok(map)) => {
                    store.shown = loading.name.clone();
                    store
                        .thumbnails
                        .insert(loading.name.clone(), Arc::new(map.thumbnail.clone()));
                    store.loading = None;
                    renderer.set_environment(map);
                }
                other => {
                    let name = display_name(&loading.name);
                    let why = match other {
                        Ok(Err(e)) => e,
                        _ => "it could not be read".into(),
                    };
                    if self.settings.light.environment == loading.name {
                        self.settings.light.environment = store.shown.clone();
                    }
                    store.loading = None;
                    self.notify(
                        Level::Error,
                        format!("The environment \u{201c}{name}\u{201d} cannot be used: {why}"),
                    );
                    return;
                }
            }
        }
        let wanted = &self.settings.light.environment;
        if *wanted == store.shown {
            return;
        }
        let path = store.path(wanted);
        if path.is_none() && !BUILT_IN.iter().any(|b| b.name == wanted) {
            // Deleted, or of another installation.
            let name = display_name(wanted);
            self.settings.light.environment = STUDIO.into();
            self.notify(
                Level::Warn,
                format!("Environment \u{201c}{name}\u{201d} not found: using Studio."),
            );
            return;
        }
        let (tx, rx) = channel();
        let (name, waker) = (wanted.clone(), self.waker.clone());
        store.loading = Some(Loading {
            name: name.clone(),
            rx,
        });
        std::thread::spawn(move || {
            let map = match path {
                Some(p) => read_environment(&p),
                None => EnvironmentMap::built_in(&name).ok_or_else(|| "it is unknown".into()),
            };
            let _ = tx.send(map);
            waker();
        });
    }

    /// Asks for pictures to use as environments.
    pub fn import_environment_dialog(&mut self) {
        let files = crate::dialog::FileDialog::new()
            .set_title("Import an environment")
            .add_filter("Environments (HDR, EXR, panoramas)", &ENVIRONMENT_FILES)
            .pick_files();
        for f in files.unwrap_or_default() {
            self.import_environment(&f);
        }
    }

    /// Copies a panorama to the user's environments and chooses it, once it is read.
    pub fn import_environment(&mut self, file: &Path) {
        let Some(folder) = self.environments.folder.clone() else {
            self.notify(Level::Error, "No folder to keep environments in.");
            return;
        };
        let Some(name) = file.file_name().map(|n| n.to_string_lossy().into_owned()) else {
            return;
        };
        let from = file.to_owned();
        let (tx, rx) = channel();
        let waker = self.waker.clone();
        self.environments.imports.push(rx);
        self.log_only(Level::Info, format!("Reading {}\u{2026}", from.display()));
        std::thread::spawn(move || {
            let mut kept = name;
            let done = std::fs::read(&from)
                .map_err(|e| format!("{}: {e}", from.display()))
                .and_then(|bytes| {
                    let map = prepare(&bytes)?;
                    std::fs::create_dir_all(&folder)
                        .map_err(|e| format!("{}: {e}", folder.display()))?;
                    kept = free_name(&folder, &kept, &bytes);
                    let to = folder.join(&kept);
                    if !to.exists() {
                        std::fs::write(&to, &bytes)
                            .map_err(|e| format!("{}: {e}", to.display()))?;
                    }
                    write_thumbnail(&thumbnail_file(&to), &map.thumbnail);
                    Ok(map)
                });
            let _ = tx.send((kept, done));
            waker();
        });
    }

    fn finish_imports(&mut self) {
        let mut done = Vec::new();
        self.environments.imports.retain(|rx| match rx.try_recv() {
            Err(std::sync::mpsc::TryRecvError::Empty) => true,
            Ok(read) => {
                done.push(read);
                false
            }
            Err(_) => {
                done.push(("The image".into(), Err("it could not be read".into())));
                false
            }
        });
        for (name, map) in done {
            match map {
                Ok(map) => {
                    let store = &mut self.environments;
                    store.look_again();
                    store
                        .thumbnails
                        .insert(name.clone(), Arc::new(map.thumbnail.clone()));
                    store.shown = name.clone();
                    store.loading = None;
                    if let Some(r) = &mut self.renderer {
                        r.set_environment(map);
                    }
                    self.choose_environment(&name);
                    self.notify(
                        Level::Success,
                        format!(
                            "Environment \u{201c}{}\u{201d} imported.",
                            display_name(&name)
                        ),
                    );
                }
                Err(e) => self.notify(
                    Level::Error,
                    format!("Cannot use \u{201c}{name}\u{201d} as an environment: {e}"),
                ),
            }
        }
    }

    /// Deletes one of the user's environments (its copy, not the file it was imported from).
    pub fn delete_environment(&mut self, id: &str) {
        let Some(path) = self.environments.path(id) else {
            return;
        };
        let deleted = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(thumbnail_file(&path));
        self.environments.look_again();
        self.environments.thumbnails.remove(id);
        match deleted {
            Ok(()) => {
                if self.settings.light.environment == id {
                    self.choose_environment(STUDIO);
                }
                self.notify(
                    Level::Info,
                    format!("Environment \u{201c}{}\u{201d} deleted.", display_name(id)),
                );
            }
            Err(e) => self.notify(Level::Error, format!("{}: {e}", path.display())),
        }
    }

    /// Turns the light by `degrees`: the environment, or a light the user placed.
    pub fn turn_light(&mut self, degrees: f32) {
        let l = &mut self.settings.light;
        let wrap = |a: f32| (a + 180.0).rem_euclid(360.0) - 180.0;
        l.rotation = wrap(l.rotation + degrees);
        if l.main == MainLight::Placed {
            l.angle = wrap(l.angle - degrees);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Radiance HDR file, flat (uncompressed) pixels.
    fn hdr(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
        let mut out =
            format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n").into_bytes();
        for y in 0..height {
            for x in 0..width {
                out.extend(pixel(x, y));
            }
        }
        out
    }

    fn session(folder: &Path) -> Session {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        s.environments = EnvironmentStore::in_folder(folder.to_owned());
        s
    }

    fn wait(s: &mut Session, until: impl Fn(&Session) -> bool) {
        let from = std::time::Instant::now();
        while !until(s) {
            s.sync_environment();
            assert!(from.elapsed().as_secs() < 60, "it takes too long");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    #[test]
    fn environments_are_imported_kept_and_deleted() {
        let dir = tempfile::tempdir().expect("dir");
        let folder = dir.path().join("environments");
        let mut s = session(&folder);
        assert_eq!(s.environments.entries().len(), BUILT_IN.len());
        let file = dir.path().join("little_sky.hdr");
        // Bright above (exponent 130: 2 to 4), dark below.
        let bytes = hdr(32, 16, |_, y| {
            if y < 8 {
                [128, 160, 255, 130]
            } else {
                [90, 80, 70, 125]
            }
        });
        std::fs::write(&file, &bytes).expect("write");
        s.import_environment(&file);
        assert!(s.environments.is_loading());
        wait(&mut s, |s| !s.environments.is_loading());
        assert_eq!(s.settings.light.environment, "little_sky.hdr");
        let entry = s.environments.entries().pop().expect("the new one");
        assert_eq!((entry.name.as_str(), entry.own), ("little sky", true));
        assert_eq!(
            std::fs::read(folder.join("little_sky.hdr")).expect("kept"),
            bytes
        );
        let small = s.environments.thumbnail("little_sky.hdr").expect("drawn");
        assert!(small[2] > 150 && small[2] > small[0], "blue at the top");
        assert!(small[small.len() - 2] < 60, "dark at the bottom");
        // The next start finds it, with its picture (not made again: from the file kept).
        let mut next = session(&folder);
        assert_eq!(next.environments.entries().len(), BUILT_IN.len() + 1);
        let waker = next.waker.clone();
        next.environments.want_thumbnails(&waker);
        wait(&mut next, |s| s.environments.drawing.is_none());
        assert!(
            next.environments
                .entries()
                .iter()
                .all(|e| next.environments.thumbnail(&e.id).is_some())
        );
        // What is not a panorama is refused, and nothing is kept of it.
        let square = dir.path().join("square.hdr");
        std::fs::write(&square, hdr(16, 16, |_, _| [128, 128, 128, 128])).expect("write");
        let broken = dir.path().join("broken.exr");
        std::fs::write(&broken, b"no picture").expect("write");
        for f in [&square, &broken] {
            s.import_environment(f);
            wait(&mut s, |s| !s.environments.is_loading());
            let last = s.log.last().expect("said");
            assert_eq!(last.level, Level::Error, "{}", last.text);
        }
        assert_eq!(s.settings.light.environment, "little_sky.hdr");
        assert_eq!(s.environments.entries().len(), BUILT_IN.len() + 1);
        // Another picture of the same name is kept beside it; the same one again is not.
        std::fs::create_dir(dir.path().join("other")).expect("dir");
        let other = dir.path().join("other").join("little_sky.hdr");
        std::fs::write(&other, hdr(32, 16, |_, _| [99, 99, 99, 129])).expect("write");
        for (f, name, count) in [
            (&other, "little_sky 2.hdr", 2),
            (&file, "little_sky.hdr", 2),
        ] {
            s.import_environment(f);
            wait(&mut s, |s| !s.environments.is_loading());
            assert_eq!(s.settings.light.environment, name);
            assert_eq!(s.environments.entries().len(), BUILT_IN.len() + count);
        }
        s.delete_environment("little_sky 2.hdr");
        // Deleted: the copy, not the original; and the studio is back.
        s.delete_environment("little_sky.hdr");
        assert_eq!(s.settings.light.environment, STUDIO);
        assert!(file.exists() && !folder.join("little_sky.hdr").exists());
        assert_eq!(s.environments.entries().len(), BUILT_IN.len());
        // A built-in one cannot be.
        s.delete_environment("Sunset");
        assert_eq!(s.environments.entries().len(), BUILT_IN.len());
    }

    #[test]
    fn a_picture_of_light_dropped_on_the_window_is_an_environment() {
        let dir = tempfile::tempdir().expect("dir");
        let mut s = session(&dir.path().join("environments"));
        let file = dir.path().join("Yard.HDR");
        std::fs::write(&file, hdr(8, 4, |_, _| [128, 128, 128, 129])).expect("write");
        s.dropped_together(&[file]);
        wait(&mut s, |s| !s.environments.is_loading());
        assert_eq!(s.settings.light.environment, "Yard.HDR");
        assert!(
            s.pending.is_none() && s.job.is_none(),
            "not taken for a mesh"
        );
    }

    #[test]
    fn settings_say_what_the_renderer_does() {
        let mut l = LightSettings::default();
        assert_eq!(l.look(1.0), Lighting::default());
        l.shadows = true;
        l.main = MainLight::Placed;
        (l.angle, l.height) = (90.0, 0.0);
        l.backdrop = Backdrop::Environment;
        let look = l.look(0.5);
        assert_eq!(look.intensity, 0.5);
        assert!(
            matches!(look.light, LightFrom::Direction(d) if (d - glam::Vec3::X).length() < 1e-5)
        );
        assert!(look.shadows.is_some_and(|s| s.ground));
        assert_eq!(look.background, Background::Environment(0.35));
        assert!(WireSettings::default().look().is_none());
        // Settings of an earlier version have none of it: the view looks as it did.
        let old: LightSettings = serde_json::from_str("{}").expect("reads");
        assert_eq!(old, LightSettings::default());
    }

    #[test]
    fn the_light_is_turned() {
        let dir = tempfile::tempdir().expect("dir");
        let mut s = session(dir.path());
        s.turn_light(200.0);
        assert_eq!(s.settings.light.rotation, -160.0);
        s.settings.light.main = MainLight::Placed;
        let before = environment::from_angles(s.settings.light.angle, 0.0);
        s.turn_light(30.0);
        // A placed light goes round with the environment.
        let after = environment::from_angles(s.settings.light.angle, 0.0);
        assert!((after - environment::turned(before, 30.0)).length() < 1e-4);
    }
}
