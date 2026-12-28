//! The plugins there are: installing, turning on and off, starting, starting anew when their
//! files change, and what is remembered about them.

use super::runs::Seen;
use super::{Adds, Plugin, Side, Status};
use crate::session::{Level, Session};
use cadmium_plugins::{
    Access, Failure, Here, Manifest, Package, Permission, Running, Script, package,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How often the plugins' files are looked at.
const LOOK: Duration = Duration::from_millis(1000);

/// A line of a plugin's log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Line {
    pub error: bool,
    pub text: String,
}

/// Where a session keeps its plugins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Folders {
    /// The installed ones, each in the folder of its id.
    pub plugins: PathBuf,
    /// What they write for themselves, by id.
    pub data: PathBuf,
    /// What the user decided.
    pub file: PathBuf,
}

impl Folders {
    /// Those in Cadmium's folder `storage`.
    pub fn in_storage(storage: &Path) -> Folders {
        Folders {
            plugins: storage.join("plugins"),
            data: storage.join("plugin-data"),
            file: storage.join("plugins.json"),
        }
    }
}

/// What the user decided about a plugin.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PluginKeep {
    pub enabled: bool,
    pub allowed: BTreeSet<Permission>,
    pub folders: Vec<PathBuf>,
}

/// What the user decided about plugins.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Kept {
    pub plugins: BTreeMap<String, PluginKeep>,
    /// Folders of plugins used from where they are.
    pub linked: Vec<PathBuf>,
}

impl Session {
    /// Uses the plugins in `folders`: reads them, and starts those that are on.
    pub fn use_plugins(&mut self, folders: Folders) {
        self.plugins.kept = match std::fs::read_to_string(&folders.file) {
            Ok(text) => serde_json::from_str(&text).unwrap_or_else(|e| {
                // (Then none is on: what they were allowed is not known.)
                log::warn!("{}: {e}", folders.file.display());
                Kept::default()
            }),
            Err(_) => Kept::default(),
        };
        self.plugins.folders = Some(folders);
        self.find_plugins();
    }

    fn keep_plugins(&self) {
        let Some(folders) = &self.plugins.folders else {
            return;
        };
        let write = || -> std::io::Result<()> {
            if let Some(dir) = folders.file.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let part = folders.file.with_extension("json.part");
            std::fs::write(&part, serde_json::to_string_pretty(&self.plugins.kept)?)?;
            std::fs::rename(&part, &folders.file)
        };
        if let Err(e) = write() {
            log::warn!("{}: {e}", folders.file.display());
        }
    }

    /// Reads which plugins there are again; starts those that are new and on, and stops those that
    /// are gone.
    pub fn find_plugins(&mut self) {
        let mut found: Vec<(PathBuf, bool, Result<Package, String>)> = Vec::new();
        for folder in &self.plugins.kept.linked {
            found.push((folder.clone(), true, Package::read(folder)));
        }
        if let Some(folders) = &self.plugins.folders {
            for (folder, package) in package::installed(&folders.plugins) {
                found.push((folder, false, package));
            }
        }
        let id_of = |folder: &Path, p: &Result<Package, String>| match p {
            Ok(p) => p.manifest.id.clone(),
            Err(_) => folder
                .file_name()
                .map_or_else(|| "?".into(), |n| n.to_string_lossy().into_owned()),
        };
        // (One that is being worked on goes before the installed one with its id.)
        let mut ids = BTreeSet::new();
        found.retain(|(folder, _, p)| ids.insert(id_of(folder, p)));
        for k in 0..self.plugins.list.len() {
            let folder = &self.plugins.list[k].folder;
            if !found.iter().any(|(f, _, _)| f == folder) {
                self.end_plugin(k);
            }
        }
        self.plugins
            .list
            .retain(|p| found.iter().any(|(folder, _, _)| *folder == p.folder));
        for (folder, linked, package) in found {
            let id = id_of(&folder, &package);
            if let Some(p) = self.plugins.list.iter_mut().find(|p| p.folder == folder) {
                p.id = id;
                p.linked = linked;
                p.package = package;
                continue;
            }
            self.plugins.list.push(Plugin {
                id,
                folder,
                linked,
                package,
                status: Status::Off,
                trouble: None,
                log: VecDeque::new(),
                side: None,
                coming: None,
                queue: VecDeque::new(),
                now: None,
                stamps: BTreeMap::new(),
            });
        }
        self.plugins.list.sort_by_key(|p| p.name().to_lowercase());
        self.settle_plugins();
    }

    /// Starts and stops plugins until those run that are to.
    fn settle_plugins(&mut self) {
        for k in 0..self.plugins.list.len() {
            let wanted = self.unfit(k);
            if !matches!(wanted, Ok(true)) {
                self.end_plugin(k);
            }
            let p = &mut self.plugins.list[k];
            match wanted {
                Err(why) => p.status = Status::Unfit(why),
                Ok(false) => {
                    p.trouble = None;
                    p.status = Status::Off;
                }
                Ok(true) => {
                    if p.side.is_none() && p.coming.is_none() {
                        self.start_plugin(k);
                    }
                }
            }
        }
        self.plugins_changed();
    }

    /// Whether plugin `k` is to run, or why it cannot.
    fn unfit(&self, k: usize) -> Result<bool, String> {
        let p = &self.plugins.list[k];
        let manifest = &p.package.as_ref().map_err(Clone::clone)?.manifest;
        if let Some(why) = manifest.unfit(&self.plugins.cadmium) {
            return Err(why);
        }
        if !self.plugins.is_enabled(&p.id) || !self.plugins.not_agreed(&p.id).is_empty() {
            return Ok(false);
        }
        self.libraries(manifest, &mut Vec::new()).map(|_| true)
    }

    /// The packages of the plugins `manifest` requires, and of those they require.
    fn libraries(
        &self,
        manifest: &Manifest,
        inside: &mut Vec<String>,
    ) -> Result<BTreeMap<String, Package>, String> {
        let mut out = BTreeMap::new();
        inside.push(manifest.id.clone());
        for (id, versions) in &manifest.requires {
            if inside.contains(id) {
                return Err(format!(
                    "It requires \u{201c}{id}\u{201d}, which requires it."
                ));
            }
            let found = self.plugins.get(id).and_then(|p| p.package.as_ref().ok());
            let Some(found) = found else {
                return Err(format!(
                    "It needs the plugin \u{201c}{id}\u{201d} ({versions}), which is not installed."
                ));
            };
            let version = &found.manifest.version;
            if !versions.matches(version) {
                return Err(format!(
                    "It needs \u{201c}{}\u{201d} {versions}, and {version} is installed.",
                    found.manifest.name
                ));
            }
            out.extend(self.libraries(&found.manifest, inside)?);
            out.insert(id.clone(), found.clone());
        }
        inside.pop();
        Ok(out)
    }

    /// Starts plugin `k`; one that runs is replaced when the new one has started.
    fn start_plugin(&mut self, k: usize) {
        let libraries = {
            let Ok(package) = &self.plugins.list[k].package else {
                return;
            };
            self.libraries(&package.manifest, &mut Vec::new())
        };
        let cadmium = self.plugins.cadmium.to_string();
        let id = self.plugins.list[k].id.clone();
        let kept = self
            .plugins
            .kept
            .plugins
            .get(&id)
            .cloned()
            .unwrap_or_default();
        let folders = self.plugins.folders.clone();
        let waker = self.waker();
        let testing = self.plugins.testing;
        let p = &mut self.plugins.list[k];
        let (Ok(package), Ok(libraries)) = (p.package.clone(), libraries) else {
            return;
        };
        p.stamps = package.stamps();
        let manifest = package.manifest.clone();
        let mut access = Access {
            own: package.folder.clone(),
            data: folders.as_ref().map(|f| f.data.join(&id)),
            folders: kept.folders,
            never: folders.map_or_else(Vec::new, |f| {
                let storage = f.file.parent().map(Path::to_owned);
                [Some(f.plugins), Some(f.data), Some(f.file), storage]
                    .into_iter()
                    .flatten()
                    .collect()
            }),
            ..Default::default()
        };
        access.from_permissions(manifest.permissions.iter().copied());
        let access = Arc::new(Mutex::new(access));
        if !manifest.has_code() {
            // (Only data: there is nothing to run.)
            p.status = Status::On;
            return;
        }
        let here = Here {
            permissions: manifest.permissions.clone(),
            access: access.clone(),
            memory: Default::default(),
        };
        let started = Running::start(&id, here, waker, move |_| {
            let script = Script::new(package, libraries, cadmium);
            if testing { script.with_tests() } else { script }
        });
        self.started(k, manifest, access, started);
    }

    fn started(
        &mut self,
        k: usize,
        manifest: Manifest,
        access: Arc<Mutex<Access>>,
        started: Result<Running, String>,
    ) {
        let p = &mut self.plugins.list[k];
        match started {
            Ok(running) => {
                let side = Side {
                    running,
                    manifest,
                    adds: Adds::default(),
                    access,
                    since: Instant::now(),
                };
                if p.side.is_none() {
                    p.status = Status::Starting;
                }
                p.coming = Some(side);
            }
            Err(e) => {
                let failure = Failure::from(e);
                p.fail("", &failure);
                p.status = Status::Failed(failure);
            }
        }
    }

    /// Adds an extension that is part of the program (or of a test) instead of a folder: Rust code
    /// with the same API as every plugin.
    pub fn add_extension<E: cadmium_plugins::Extension>(
        &mut self,
        manifest: Manifest,
        make: impl FnOnce() -> E + Send + 'static,
    ) {
        let id = manifest.id.clone();
        let access = Arc::new(Mutex::new(Access::default()));
        let here = Here {
            permissions: manifest.permissions.clone(),
            access: access.clone(),
            memory: Default::default(),
        };
        let started = Running::start(&id, here, self.waker(), move |_| make());
        self.plugins.list.push(Plugin {
            id,
            folder: PathBuf::new(),
            linked: false,
            package: Ok(Package {
                folder: PathBuf::new(),
                manifest: manifest.clone(),
            }),
            status: Status::Starting,
            trouble: None,
            log: VecDeque::new(),
            side: None,
            coming: None,
            queue: VecDeque::new(),
            now: None,
            stamps: BTreeMap::new(),
        });
        let k = self.plugins.list.len() - 1;
        self.started(k, manifest, access, started);
    }

    /// Installs the plugin in the package or folder at `path`. It is not turned on by this, and
    /// what an earlier version was allowed is asked for again.
    pub fn install_plugin(&mut self, path: &Path) -> Result<String, String> {
        let plugins = self
            .plugins
            .folder()
            .ok_or("this session keeps no plugins")?
            .to_owned();
        let manifest = package::peek(path)?;
        let id = manifest.id.clone();
        if let Some(k) = self.plugins.index(&id) {
            if self.plugins.list[k].linked {
                return Err(format!(
                    "\u{201c}{}\u{201d} is used from the folder it is worked on in: take that out of the list first",
                    manifest.name
                ));
            }
            // (Windows does not replace files that are in use; none are, but its thread may read.)
            self.end_plugin(k);
        }
        std::fs::create_dir_all(&plugins).map_err(|e| format!("{}: {e}", plugins.display()))?;
        let installed = package::install(path, &plugins);
        if installed.is_ok()
            && let Some(k) = self.plugins.kept.plugins.get_mut(&id)
        {
            (k.enabled, k.allowed) = (false, BTreeSet::new());
            self.keep_plugins();
        }
        self.find_plugins();
        installed.map(|_| id)
    }

    /// Uses the plugin in `folder` from there, for its author: it starts anew when its files
    /// change.
    pub fn link_plugin(&mut self, folder: &Path) -> Result<String, String> {
        let mut folder = std::path::absolute(folder).unwrap_or_else(|_| folder.to_owned());
        // (Only Windows takes a `..` out by itself, and no plugin may use a path that has one.)
        if folder.components().any(|c| c == Component::ParentDir) {
            folder = folder.canonicalize().unwrap_or(folder);
        }
        let package = Package::read(&folder)?;
        if !self.plugins.kept.linked.contains(&folder) {
            self.plugins.kept.linked.push(folder);
            self.keep_plugins();
        }
        self.find_plugins();
        Ok(package.manifest.id)
    }

    /// Takes plugin `id` away: an installed one is deleted (with what the user decided about it;
    /// what it wrote for itself stays), one used from its author's folder is only left out.
    pub fn remove_plugin(&mut self, id: &str) -> Result<(), String> {
        let k = self.plugins.index(id).ok_or("there is no such plugin")?;
        self.end_plugin(k);
        let p = &self.plugins.list[k];
        let (folder, linked) = (p.folder.clone(), p.linked);
        if linked {
            self.plugins.kept.linked.retain(|f| *f != folder);
        } else {
            let plugins = self
                .plugins
                .folder()
                .ok_or("this session keeps no plugins")?;
            // (Only ever a folder of Cadmium's own.)
            if folder.parent() != Some(plugins) {
                return Err(format!("{} is not an installed plugin", folder.display()));
            }
            std::fs::remove_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        }
        self.plugins.kept.plugins.remove(id);
        self.keep_plugins();
        self.find_plugins();
        Ok(())
    }

    /// Turns plugin `id` on, allowed what it asks for in its manifest, or off.
    pub fn enable_plugin(&mut self, id: &str, on: bool) {
        let wanted = self
            .plugins
            .get(id)
            .and_then(Plugin::manifest)
            .map(|m| m.permissions.clone())
            .unwrap_or_default();
        let kept = self.plugins.kept.plugins.entry(id.to_owned()).or_default();
        kept.enabled = on;
        if on {
            kept.allowed = wanted;
        }
        self.keep_plugins();
        self.settle_plugins();
    }

    /// Lets plugin `id` use the files in `folder`, or no longer.
    pub fn allow_plugin_folder(&mut self, id: &str, folder: PathBuf, allow: bool) {
        let kept = self.plugins.kept.plugins.entry(id.to_owned()).or_default();
        kept.folders.retain(|f| *f != folder);
        if allow {
            kept.folders.push(folder);
        }
        let folders = kept.folders.clone();
        self.keep_plugins();
        if let Some(side) = self.plugins.get(id).and_then(|p| p.side.as_ref())
            && let Ok(mut access) = side.access.lock()
        {
            access.folders = folders;
            access.from_permissions(side.manifest.permissions.iter().copied());
        }
    }

    /// Starts plugin `id` anew, from its files as they are.
    pub fn restart_plugin(&mut self, id: &str) {
        let Some(k) = self.plugins.index(id) else {
            return;
        };
        let p = &mut self.plugins.list[k];
        let read = Package::read(&p.folder);
        match (&read, &p.side) {
            // A manifest that is being typed stops nothing.
            (Err(e), Some(_)) => {
                let failure = Failure::from(e.clone());
                p.stamps = p.package.as_ref().map(Package::stamps).unwrap_or_default();
                p.fail("Not started anew", &failure);
                p.trouble = Some(failure);
                return;
            }
            (Ok(new), _) if new.manifest.id != p.id => {
                self.find_plugins();
                return;
            }
            _ => p.package = read,
        }
        match self.unfit(k) {
            Ok(true) => self.start_plugin(k),
            _ => self.settle_plugins(),
        }
    }

    /// Starts plugins anew whose files changed.
    pub(super) fn look_at_plugins(&mut self) {
        if self.plugins.headless || self.plugins.looked.elapsed() < LOOK {
            return;
        }
        self.plugins.looked = Instant::now();
        let changed: Vec<String> = self
            .plugins
            .list
            .iter()
            .filter(|p| p.linked && p.coming.is_none() && p.now.is_none())
            .filter(|p| !p.stamps.is_empty() || matches!(p.status, Status::Unfit(_)))
            .filter(|p| {
                let now = Package {
                    folder: p.folder.clone(),
                    manifest: match p.manifest() {
                        Some(m) => m.clone(),
                        // (One that could not be read: when it can be.)
                        None => return Package::read(&p.folder).is_ok(),
                    },
                }
                .stamps();
                !p.stamps.is_empty() && now != p.stamps
            })
            .map(|p| p.id.clone())
            .collect();
        for id in changed {
            self.restart_plugin(&id);
        }
    }

    /// What plugins add changed: graphs, materials and environments are offered, or no longer.
    pub(super) fn plugins_changed(&mut self) {
        self.plugins.settle_tool();
        let mut graphs: Vec<cadmium_graph::Graph> = Vec::new();
        let mut environments = Vec::new();
        let mut materials = Vec::new();
        for p in &mut self.plugins.list {
            if p.status != Status::On {
                continue;
            }
            graphs.extend(p.adds().into_iter().flat_map(|a| a.graphs.iter().cloned()));
            let Ok(package) = &p.package else { continue };
            let mut wrong = Vec::new();
            for file in package.data_files("graphs", &["json"]) {
                let read = std::fs::read_to_string(&file)
                    .map_err(|e| e.to_string())
                    .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
                    .and_then(|v| super::asks::graph_of(&v, &p.package));
                match read {
                    Ok(g) => graphs.push(g),
                    Err(e) => wrong.push(format!("{}: {e}", file.display())),
                }
            }
            environments.extend(package.data_files("environments", &["hdr", "exr"]));
            for file in package.data_files("materials", &[crate::user_library::EXTENSION]) {
                materials.push((p.id.clone(), package.manifest.name.clone(), file));
            }
            for w in wrong {
                if p.log.back().is_none_or(|l| l.text != w) {
                    p.say(true, w);
                }
            }
        }
        let mut names = BTreeSet::new();
        graphs.retain(|g| crate::graphs::is_free(&g.name) && names.insert(g.name.to_lowercase()));
        crate::graphs::offer(graphs);
        self.environments.offer(environments);
        for e in self.sync_plugin_materials(&materials) {
            self.log_only(Level::Warn, e);
        }
        self.plugins.seen = self.plugins.seen.take().or_else(|| Some(Seen::of(self)));
    }
}
