//! Plugins in a session: which there are and are on, what they add, and doing what they ask.
//!
//! A plugin runs on its own thread (`cadmium_plugins`). The session looks at the plugins'
//! messages once a frame ([`Session::poll_plugins`]) and answers them with the commands of the
//! scripting ([`crate::script::Commands`]), so plugins and scripts do the same things the same
//! way. Everything a plugin does in one go (an entry of the menu, a stroke of its tool, a file it
//! imports) is one undo step, and only one plugin changes the project at a time.

mod asks;
pub mod authors;
mod keep;
mod runs;
#[cfg(test)]
mod tests;

pub use keep::{Folders, Kept, Line, PluginKeep};
pub use runs::{Place, PlaceKind, Question, Ticket, Work, Working};

use crate::keymap::Binding;
use cadmium_plugins::rows::Row;
use cadmium_plugins::{Access, Failure, Manifest, Package, Permission, Running, Version};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime};

/// An entry of the Plugins menu.
#[derive(Debug, Clone, PartialEq)]
pub struct Action {
    /// With `/` between the names of submenus.
    pub name: String,
    pub info: String,
    /// The shortcut it asks for.
    pub shortcut: Option<Binding>,
    /// It is for an open project.
    pub needs_project: bool,
    run: u32,
}

/// Rows a plugin shows, and how far they are.
#[derive(Debug, Clone, Default)]
pub struct Shown {
    pub rows: Vec<Row>,
    /// Why there are none.
    pub failure: Option<String>,
    make: Option<u32>,
    /// They are to be made again when they are next looked at.
    stale: bool,
    /// They are being made.
    asked: bool,
}

/// A section of the Plugins panel.
#[derive(Debug, Clone)]
pub struct Panel {
    pub name: String,
    pub info: String,
    /// It starts unfolded.
    pub open: bool,
    pub shown: Shown,
}

/// A tool beside Cadmium's own.
#[derive(Debug, Clone)]
pub struct Tool {
    pub name: String,
    pub info: String,
    /// What its button shows.
    pub symbol: String,
    /// It shows the brush's circle.
    pub brush_cursor: bool,
    pub shown: Shown,
    press: Option<u32>,
    drag: Option<u32>,
    release: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Importer {
    pub name: String,
    pub extensions: Vec<String>,
    run: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Exporter {
    pub name: String,
    pub info: String,
    run: u32,
}

/// What a plugin adds.
#[derive(Debug, Clone, Default)]
pub struct Adds {
    pub actions: Vec<Action>,
    pub panels: Vec<Panel>,
    pub tools: Vec<Tool>,
    pub importers: Vec<Importer>,
    pub exporters: Vec<Exporter>,
    /// Its functions by the event they want.
    events: BTreeMap<String, Vec<u32>>,
    graphs: Vec<cadmium_graph::Graph>,
    /// The functions of its tests, by file and name (when it is being tested).
    pub tests: Vec<(String, String, u32)>,
}

/// A plugin's code while it runs.
#[derive(Debug)]
struct Side {
    running: Running,
    manifest: Manifest,
    adds: Adds,
    access: Arc<Mutex<Access>>,
    since: Instant,
}

/// How a plugin is.
#[derive(Debug, Clone, PartialEq)]
pub enum Status {
    /// The user has not turned it on (or off again).
    Off,
    /// It cannot run here: it cannot be read, is for another Cadmium, or misses a plugin.
    Unfit(String),
    Starting,
    On,
    /// It could not start, or crashed.
    Failed(Failure),
}

/// A plugin of the session.
#[derive(Debug)]
pub struct Plugin {
    pub id: String,
    pub folder: PathBuf,
    /// It is used from where its author works on it, not from Cadmium's own folder.
    pub linked: bool,
    pub package: Result<Package, String>,
    pub status: Status,
    /// What went wrong when it was last started anew from changed files (the version before runs
    /// on).
    pub trouble: Option<Failure>,
    /// What it printed and what went wrong, the newest last.
    pub log: VecDeque<Line>,
    side: Option<Side>,
    /// The next version, while it starts.
    coming: Option<Side>,
    queue: VecDeque<runs::Queued>,
    now: Option<runs::Now>,
    stamps: BTreeMap<PathBuf, Option<SystemTime>>,
}

impl Plugin {
    /// What it is called.
    pub fn name(&self) -> &str {
        match &self.package {
            Ok(p) => &p.manifest.name,
            Err(_) => &self.id,
        }
    }

    pub fn manifest(&self) -> Option<&Manifest> {
        self.package.as_ref().ok().map(|p| &p.manifest)
    }

    /// What it adds, while it is on.
    pub fn adds(&self) -> Option<&Adds> {
        self.side.as_ref().map(|s| &s.adds)
    }

    /// The most lines its log keeps.
    const LOG: usize = 500;

    fn say(&mut self, error: bool, text: impl Into<String>) {
        if self.log.len() >= Plugin::LOG {
            self.log.pop_front();
        }
        self.log.push_back(Line {
            error,
            text: text.into(),
        });
    }

    fn fail(&mut self, what: &str, failure: &Failure) {
        let mut text = match what.is_empty() {
            true => failure.to_string(),
            false => format!("{what}: {failure}"),
        };
        for at in failure.trace.iter() {
            text.push_str("\n    ");
            text.push_str(at);
        }
        self.say(true, text);
    }
}

/// The plugins of a session.
#[derive(Debug)]
pub struct Plugins {
    /// Where they are kept; `None` in a session that keeps nothing (scripts, tests).
    folders: Option<Folders>,
    /// What the user decided about them.
    kept: Kept,
    pub list: Vec<Plugin>,
    pub cadmium: Version,
    /// The plugin's tool that is used instead of Cadmium's, by plugin and name.
    tool: Option<(String, String)>,
    stroke: Option<runs::Stroke>,
    /// The plugin that is changing the project.
    holder: Option<String>,
    /// What a plugin asks the user.
    pub question: Option<Question>,
    /// The last edit made by dragging a plugin's slider, which the next of the same joins.
    merging: Option<(String, usize)>,
    /// What events are told from.
    seen: Option<runs::Seen>,
    looked: Instant,
    next_ticket: u64,
    results: HashMap<u64, Result<serde_json::Value, Failure>>,
    /// Plugins are started with their tests.
    pub(crate) testing: bool,
    /// Nobody is there to answer questions, and no window's frames to keep.
    pub headless: bool,
}

impl Default for Plugins {
    fn default() -> Self {
        let version = Version::parse(env!("CARGO_PKG_VERSION"));
        Plugins {
            folders: None,
            kept: Kept::default(),
            list: Vec::new(),
            cadmium: version.unwrap_or_else(|_| Version::new(0, 0, 0)),
            tool: None,
            stroke: None,
            holder: None,
            question: None,
            merging: None,
            seen: None,
            looked: Instant::now(),
            next_ticket: 1,
            results: HashMap::new(),
            testing: false,
            headless: false,
        }
    }
}

impl Plugins {
    pub fn get(&self, id: &str) -> Option<&Plugin> {
        self.list.iter().find(|p| p.id == id)
    }

    fn index(&self, id: &str) -> Option<usize> {
        self.list.iter().position(|p| p.id == id)
    }

    /// The folder installed plugins are in.
    pub fn folder(&self) -> Option<&Path> {
        self.folders.as_ref().map(|f| f.plugins.as_path())
    }

    /// Whether plugin `id` was turned on by the user.
    pub fn is_enabled(&self, id: &str) -> bool {
        self.kept.plugins.get(id).is_some_and(|k| k.enabled)
    }

    /// The permissions plugin `id` wants that the user has not agreed to.
    pub fn not_agreed(&self, id: &str) -> BTreeSet<Permission> {
        let agreed = self.kept.plugins.get(id).map(|k| &k.allowed);
        let wanted = self.get(id).and_then(Plugin::manifest);
        wanted
            .into_iter()
            .flat_map(|m| &m.permissions)
            .filter(|p| agreed.is_none_or(|a| !a.contains(p)))
            .copied()
            .collect()
    }

    /// The folders plugin `id` may use files in.
    pub fn folders_of(&self, id: &str) -> &[PathBuf] {
        self.kept.plugins.get(id).map_or(&[], |k| &k.folders)
    }

    /// Every entry of the Plugins menu, with its plugin.
    pub fn actions(&self) -> impl Iterator<Item = (&Plugin, &Action)> {
        self.list
            .iter()
            .filter_map(|p| Some((p, p.adds()?)))
            .flat_map(|(p, a)| a.actions.iter().map(move |x| (p, x)))
    }

    pub fn tools(&self) -> impl Iterator<Item = (&Plugin, &Tool)> {
        self.list
            .iter()
            .filter_map(|p| Some((p, p.adds()?)))
            .flat_map(|(p, a)| a.tools.iter().map(move |x| (p, x)))
    }

    pub fn panels(&self) -> impl Iterator<Item = (&Plugin, &Panel)> {
        self.list
            .iter()
            .filter_map(|p| Some((p, p.adds()?)))
            .flat_map(|(p, a)| a.panels.iter().map(move |x| (p, x)))
    }

    pub fn importers(&self) -> impl Iterator<Item = (&Plugin, &Importer)> {
        self.list
            .iter()
            .filter_map(|p| Some((p, p.adds()?)))
            .flat_map(|(p, a)| a.importers.iter().map(move |x| (p, x)))
    }

    pub fn exporters(&self) -> impl Iterator<Item = (&Plugin, &Exporter)> {
        self.list
            .iter()
            .filter_map(|p| Some((p, p.adds()?)))
            .flat_map(|(p, a)| a.exporters.iter().map(move |x| (p, x)))
    }

    /// The plugin's tool in use.
    pub fn tool(&self) -> Option<(&Plugin, &Tool)> {
        let (id, name) = self.tool.as_ref()?;
        self.tools().find(|(p, t)| p.id == *id && t.name == *name)
    }

    /// Whether anything is being done, or waits to be.
    pub fn is_busy(&self) -> bool {
        self.list.iter().any(|p| {
            p.now.is_some()
                || !p.queue.is_empty()
                || p.coming.is_some()
                || p.status == Status::Starting
        })
    }

    /// Forgets the tool of a plugin that no longer has it.
    fn settle_tool(&mut self) {
        if self.tool.is_some() && self.tool().is_none() {
            self.tool = None;
            self.stroke = None;
        }
    }
}

/// What a plugin's entry is called in the keymap and the export settings.
pub fn entry_key(plugin: &str, name: &str) -> String {
    format!("{plugin}/{name}")
}
