//! Calling plugins and answering them, a little each frame.

use super::asks::Reply;
use super::{Shown, Status, entry_key};
use crate::script::{Commands, Finish};
use crate::session::{Level, Session};
use crate::viewport::{Button, PointerFrame};
use cadmium_document::LayerId;
use cadmium_plugins::access::Grant;
use cadmium_plugins::rows::{self, Row};
use cadmium_plugins::{Failure, Message, Next};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// How long a frame answers plugins: a plugin that asks for many small things gets them done in
/// few frames, and the window stays smooth.
const FRAME: Duration = Duration::from_millis(10);

/// How long to wait for the next thing a plugin asks once it was answered.
const NEXT: Duration = Duration::from_millis(3);

/// How long rows, events and the like may compute without asking for anything.
const LIMIT: Duration = Duration::from_secs(10);

/// How long starting may take.
const START: Duration = Duration::from_secs(20);

/// After this time what a plugin does is shown, with a button to stop it.
const SHOWN_AFTER: Duration = Duration::from_millis(400);

/// Which kind of thing shows rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaceKind {
    Panel,
    Tool,
}

/// A panel or a tool of a plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Place {
    pub kind: PlaceKind,
    pub name: String,
}

/// Something a plugin is to do.
#[derive(Debug, Clone, PartialEq)]
pub enum Work {
    /// An entry of the menu.
    Action(String),
    /// The rows of a panel or tool.
    Rows(Place),
    /// The user changed a row (`button`: which of several), to `value`. `label`: what the row or
    /// button they used says.
    Change {
        place: Place,
        row: usize,
        label: String,
        button: usize,
        value: Option<Value>,
    },
    Event(Value),
    /// The tool of this name.
    Press(String, Value),
    Drag(String, Value),
    Release(String, Value),
    Import {
        name: String,
        path: PathBuf,
    },
    Export {
        name: String,
        report: Value,
        folder: PathBuf,
    },
    /// One of its tests.
    Test(u32),
}

impl Work {
    /// What the user is told is being done.
    fn label(&self) -> String {
        match self {
            Work::Action(name) => name.rsplit('/').next().unwrap_or(name).to_owned(),
            Work::Import { name, .. } | Work::Export { name, .. } => name.clone(),
            Work::Rows(p) => p.name.clone(),
            Work::Change { place, .. } => place.name.clone(),
            Work::Event(e) => e["event"].as_str().unwrap_or("event").to_owned(),
            Work::Press(..) | Work::Drag(..) | Work::Release(..) => "Tool".into(),
            Work::Test(_) => "Test".into(),
        }
    }

    /// The user waits for it: it takes as long as it takes, and they can stop it.
    fn is_wanted(&self) -> bool {
        !matches!(self, Work::Rows(_) | Work::Event(_))
    }

    /// The undo step it makes goes on in what comes next.
    fn goes_on(&self) -> bool {
        matches!(self, Work::Press(..) | Work::Drag(..))
    }
}

/// Names a piece of work, to ask what came of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ticket(u64);

#[derive(Debug)]
pub(super) struct Queued {
    /// Zero when nobody asks what came of it.
    pub ticket: u64,
    pub work: Work,
}

/// What a plugin that asked waits for.
pub(super) enum Waits {
    /// Until the project can be changed.
    Turn { name: String, params: Value },
    /// The session's job.
    Job(Finish, Kept),
    /// Something that is looked at now and then.
    Poll(crate::script::Poll, Kept),
    /// The user's answer.
    Answer,
    /// The user's answer to whether the open project may go; then `name` is done.
    MayGo { name: String, params: Value },
    /// Saving before that.
    Saved { name: String, params: Value },
    /// It returned, while a job had the project.
    End(Result<Value, Failure>),
}

impl std::fmt::Debug for Waits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Waits::Turn { .. } => "Turn",
            Waits::Job(..) => "Job",
            Waits::Poll(..) => "Poll",
            Waits::Answer => "Answer",
            Waits::MayGo { .. } => "MayGo",
            Waits::Saved { .. } => "Saved",
            Waits::End(_) => "End",
        })
    }
}

/// What a plugin is doing.
#[derive(Debug)]
pub(super) struct Now {
    pub ticket: u64,
    pub work: Work,
    pub since: Instant,
    /// When it was last answered: it has been computing since.
    pub heard: Instant,
    pub waits: Option<Waits>,
    /// It changed the project.
    pub edited: bool,
    /// Why it was stopped, if not by the user.
    pub stopped: Option<String>,
    /// It has asked for something.
    pub talks: bool,
    /// How many questions it asked the user.
    pub questions: u32,
}

/// What the user is told of a plugin that takes a while.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Working {
    pub plugin: String,
    pub id: String,
    pub label: String,
}

/// A question of a plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Question {
    /// The plugin's id.
    pub id: String,
    pub title: String,
    pub text: String,
    pub buttons: Vec<String>,
    /// It has asked several times already: the user may want to stop it.
    pub again: bool,
}

/// A stroke of a plugin's tool.
#[derive(Debug, Clone, Default)]
pub(super) struct Stroke {
    rays: Vec<Value>,
}

/// What is selected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Selected {
    set: usize,
    layer: Option<LayerId>,
    effect: Option<LayerId>,
    layers: Vec<LayerId>,
}

impl Selected {
    pub fn of(s: &Session) -> Option<Selected> {
        let ws = s.ws.as_ref()?;
        Some(Selected {
            set: ws.active_set,
            layer: ws.active_layer,
            effect: ws.active_effect,
            layers: ws.all_selected(),
        })
    }
}

/// What a command leaves as it is: the user's selection, and what was said before it.
#[derive(Debug, Clone)]
pub(super) struct Kept {
    generation: u64,
    selected: Option<Selected>,
    log: u64,
    toasts: usize,
}

impl Kept {
    pub fn of(s: &Session) -> Kept {
        Kept {
            generation: s.mesh_generation,
            selected: Selected::of(s),
            log: s.log_mark(),
            toasts: s.toasts.len(),
        }
    }
}

/// What events are told from.
#[derive(Debug, Clone)]
pub(super) struct Seen {
    project: crate::script::Watched,
    selected: Option<Selected>,
}

impl Seen {
    pub fn of(s: &Session) -> Seen {
        Seen {
            project: crate::script::Watched::of(s),
            selected: Selected::of(s),
        }
    }
}

impl Session {
    // ----- What the user does ---------------------------------------------------------------

    /// Has plugin `id` do `work` when it has done what it is at. The ticket tells what came of it
    /// ([`Session::plugin_result`]).
    pub fn plugin_work(&mut self, id: &str, work: Work) -> Result<Ticket, String> {
        let k = self
            .plugins
            .index(id)
            .ok_or_else(|| format!("there is no plugin \u{201c}{id}\u{201d}"))?;
        let p = &mut self.plugins.list[k];
        if p.side.is_none() && p.coming.is_none() {
            return Err(format!("\u{201c}{}\u{201d} is not on", p.name()));
        }
        let ticket = self.plugins.next_ticket;
        self.plugins.next_ticket += 1;
        self.queue(k, work, ticket);
        Ok(Ticket(ticket))
    }

    fn queue(&mut self, k: usize, work: Work, ticket: u64) {
        let queue = &mut self.plugins.list[k].queue;
        // A function that is still to hear of a change hears of the last one.
        let news = |e: &Value| matches!(e["event"].as_str(), Some("changed" | "selected"));
        if let Work::Event(new) = &work
            && news(new)
        {
            for q in queue.iter_mut().rev() {
                let Work::Event(e) = &mut q.work else { break };
                if !news(e) {
                    break;
                }
                if e["event"] == new["event"] && e["run"] == new["run"] {
                    e.clone_from(new);
                    return;
                }
            }
        }
        // What says the same again, or goes on from it, takes its place.
        if let Some(last) = queue.back_mut() {
            let same = match (&last.work, &work) {
                (
                    Work::Change {
                        place: a,
                        row: b,
                        button: c,
                        value: Some(_),
                        ..
                    },
                    Work::Change {
                        place,
                        row,
                        button,
                        value: Some(_),
                        ..
                    },
                ) => (a, b, c) == (place, row, button),
                (Work::Drag(a, _), Work::Drag(b, _)) => a == b,
                _ => false,
            };
            if same {
                last.work = work;
                return;
            }
        }
        queue.push_back(Queued { ticket, work });
    }

    /// What came of the work with `ticket`, once it is over.
    pub fn plugin_result(&mut self, ticket: Ticket) -> Option<Result<Value, Failure>> {
        self.plugins.results.remove(&ticket.0)
    }

    /// The shortcut of entry `name` of plugin `id`'s menu.
    pub fn plugin_key(&self, id: &str, name: &str) -> Option<crate::keymap::Binding> {
        // (Of two that ask for the same, the first has it.)
        let mut taken = Vec::new();
        for (p, a) in self.plugins.actions() {
            let entry = entry_key(&p.id, &a.name);
            let binding = self.settings.keymap.plugin_binding(&entry, a.shortcut);
            let binding = binding.filter(|b| !taken.contains(b));
            if p.id == id && a.name == name {
                return binding;
            }
            taken.extend(binding);
        }
        None
    }

    /// The plugin's entry a key press is for: its plugin, and its name.
    pub fn plugin_action_for(&self, press: crate::keymap::KeyPress) -> Option<(String, String)> {
        if press.repeat {
            return None;
        }
        self.plugins
            .actions()
            .find(|(p, a)| {
                self.plugin_key(&p.id, &a.name)
                    .is_some_and(|b| b.matches(press.key, press.modifiers))
            })
            .map(|(p, a)| (p.id.clone(), a.name.clone()))
    }

    /// Chooses entry `name` of plugin `id`'s menu.
    pub fn run_plugin_action(&mut self, id: &str, name: &str) {
        let known = self
            .plugins
            .actions()
            .find(|(p, a)| p.id == id && a.name == name);
        if known.is_some_and(|(_, a)| a.needs_project && self.ws.is_none()) {
            self.notify(Level::Warn, "Open a project first.");
            return;
        }
        if let Err(e) = self.plugin_work(id, Work::Action(name.into())) {
            self.notify(Level::Error, e);
        }
    }

    /// The rows of `place` of plugin `id` are looked at: they are made again if they have to be.
    pub fn look_at_rows(&mut self, id: &str, place: &Place) {
        let Some(k) = self.plugins.index(id) else {
            return;
        };
        let waiting = |q: &Queued| matches!(&q.work, Work::Change { place: p, .. } if p == place);
        if self.plugins.list[k].queue.iter().any(waiting) {
            return;
        }
        let Some(shown) = self.shown_mut(k, place) else {
            return;
        };
        if shown.make.is_some() && shown.stale && !shown.asked {
            shown.asked = true;
            self.queue(k, Work::Rows(place.clone()), 0);
            (self.waker())();
        }
    }

    /// The rows of `place` of plugin `id`, as they are.
    pub fn shown_rows(&self, id: &str, place: &Place) -> Option<&Shown> {
        let adds = self.plugins.get(id)?.adds()?;
        match place.kind {
            PlaceKind::Panel => {
                let panel = adds.panels.iter().find(|p| p.name == place.name);
                panel.map(|p| &p.shown)
            }
            PlaceKind::Tool => {
                let tool = adds.tools.iter().find(|t| t.name == place.name);
                tool.map(|t| &t.shown)
            }
        }
    }

    pub(super) fn shown_mut(&mut self, k: usize, place: &Place) -> Option<&mut Shown> {
        let adds = &mut self.plugins.list[k].side.as_mut()?.adds;
        match place.kind {
            PlaceKind::Panel => adds
                .panels
                .iter_mut()
                .find(|p| p.name == place.name)
                .map(|p| &mut p.shown),
            PlaceKind::Tool => adds
                .tools
                .iter_mut()
                .find(|t| t.name == place.name)
                .map(|t| &mut t.shown),
        }
    }

    /// The user changed row `row` of `place` (`button`: which of its buttons) to `value`.
    pub fn change_plugin_row(
        &mut self,
        id: &str,
        place: &Place,
        row: usize,
        button: usize,
        value: Option<Value>,
    ) -> Result<Ticket, String> {
        let k = self.plugins.index(id).ok_or("the plugin is gone")?;
        let label = self
            .shown_rows(id, place)
            .and_then(|shown| said_by(shown.rows.get(row)?, button))
            .unwrap_or_default()
            .to_owned();
        // It is shown as it was put at once; the plugin's own rows follow.
        if let Some(shown) = self.shown_mut(k, place)
            && let Some(shown) = shown.rows.get_mut(row)
            && let Some(v) = &value
        {
            match shown {
                Row::Slider { value, whole, .. } => {
                    let v = v.as_f64().unwrap_or(*value);
                    *value = if *whole { v.round() } else { v };
                }
                Row::Toggle { on, .. } => *on = v.as_bool().unwrap_or(*on),
                Row::Choice { chosen, .. } => {
                    *chosen = v.as_u64().map_or(*chosen, |v| v as usize);
                }
                Row::Field { text, .. } | Row::Color { color: text, .. } => {
                    *text = v.as_str().unwrap_or(text).to_owned();
                }
                _ => {}
            }
        }
        self.plugin_work(
            id,
            Work::Change {
                place: place.clone(),
                row,
                label,
                button,
                value,
            },
        )
    }

    /// A slider was let go: the next change is an undo step of its own.
    pub fn plugin_row_released(&mut self) {
        self.plugins.merging = None;
    }

    /// Uses a plugin's tool instead of Cadmium's.
    pub fn use_plugin_tool(&mut self, id: &str, name: &str) {
        self.end_plugin_stroke(None);
        self.plugins.tool = Some((id.into(), name.into()));
        self.plugins.settle_tool();
    }

    /// Goes back to Cadmium's tools.
    pub fn leave_plugin_tool(&mut self) {
        self.end_plugin_stroke(None);
        self.plugins.tool = None;
    }

    /// Ends the stroke of the plugin's tool, if there is one: at `at`, or where it is.
    fn end_plugin_stroke(&mut self, at: Option<Value>) {
        let Some(stroke) = self.plugins.stroke.take() else {
            return;
        };
        let Some((id, name)) = self.plugins.tool.clone() else {
            return;
        };
        let Some(k) = self.plugins.index(&id) else {
            return;
        };
        let mut all = at.unwrap_or_else(|| json!({}));
        all["rays"] = json!(stroke.rays);
        self.queue(k, Work::Release(name, all), 0);
    }

    /// The importer for `path`, by plugin and name, when Cadmium does not read such files itself.
    pub fn importer_for(&self, path: &std::path::Path) -> Option<(String, String)> {
        let extension = path.extension()?.to_string_lossy().to_lowercase();
        self.plugins
            .importers()
            .find(|(_, i)| i.extensions.contains(&extension))
            .map(|(p, i)| (p.id.clone(), i.name.clone()))
    }

    /// Has importer `name` of plugin `id` read `path`, or a file the user chooses.
    pub fn import_with_plugin(&mut self, id: &str, name: &str, path: Option<PathBuf>) {
        let found = self
            .plugins
            .importers()
            .find(|(p, i)| p.id == id && i.name == name);
        let Some((_, importer)) = found else {
            return;
        };
        let extensions = importer.extensions.clone();
        let path = path.or_else(|| {
            let known: Vec<&str> = extensions.iter().map(String::as_str).collect();
            crate::dialog::FileDialog::new()
                .set_title(&format!("Import: {name}"))
                .add_filter(name, &known)
                .pick_file()
        });
        let Some(path) = path else { return };
        let name = name.to_owned();
        if let Err(e) = self.plugin_work(id, Work::Import { name, path }) {
            self.notify(Level::Error, e);
        }
    }

    /// Answers a plugin's question with button `answer`, or not (`None`).
    pub fn answer_plugin(&mut self, answer: Option<usize>) {
        let Some(question) = self.plugins.question.take() else {
            return;
        };
        let Some(k) = self.plugins.index(&question.id) else {
            return;
        };
        let Some(now) = &mut self.plugins.list[k].now else {
            return;
        };
        match now.waits.take() {
            Some(Waits::MayGo { name, params }) => {
                // (The buttons: [save and go on,] go on without saving, leave it.)
                let left = answer.map(|a| question.buttons.len() - a.min(question.buttons.len()));
                match left {
                    Some(3) => {
                        now.waits = Some(Waits::Saved { name, params });
                        self.save(false, None);
                    }
                    Some(2) => self.do_for(k, &name, params, true),
                    _ => self.reply(
                        k,
                        Err(Failure::from("the user kept the open project".to_owned())),
                    ),
                }
            }
            Some(Waits::Answer) => {
                self.reply(k, Ok(answer.map_or(Value::Null, |a| json!(a))));
            }
            other => now.waits = other,
        }
    }

    /// The plugin that has been at something for a while, for the user to wait for or stop.
    pub fn plugin_working(&self) -> Option<Working> {
        self.plugins.list.iter().find_map(|p| {
            let now = p.now.as_ref()?;
            let long = now.since.elapsed() > SHOWN_AFTER;
            let asks = matches!(now.waits, Some(Waits::Answer | Waits::MayGo { .. }));
            (long && !asks && (now.work.is_wanted() || now.edited)).then(|| Working {
                plugin: p.name().to_owned(),
                id: p.id.clone(),
                label: now.work.label(),
            })
        })
    }

    /// Stops what plugin `id` does.
    pub fn stop_plugin(&mut self, id: &str) {
        if let Some(k) = self.plugins.index(id) {
            self.stop_at(k, None);
        }
    }

    fn stop_at(&mut self, k: usize, why: Option<String>) {
        // (What the user asked for meanwhile is still done when something else took too long.)
        let late = why.is_some();
        self.drop_queue(k, |w| matches!(w, Work::Rows(_)) || (late && w.is_wanted()));
        let p = &mut self.plugins.list[k];
        let (Some(now), Some(side)) = (&mut p.now, &p.side) else {
            return;
        };
        now.stopped = now.stopped.take().or(why);
        side.running.stop();
        let waits = now.waits.take();
        match waits {
            Some(w @ Waits::End(_)) => now.waits = Some(w),
            Some(w) => {
                let baking = matches!(w, Waits::Job(..));
                if self
                    .plugins
                    .question
                    .as_ref()
                    .is_some_and(|q| q.id == self.plugins.list[k].id)
                {
                    self.plugins.question = None;
                }
                if baking {
                    self.cancel_bake();
                }
                self.reply(k, Err(Failure::stopped()));
            }
            None => {}
        }
    }

    /// Drops what waits to be done by plugin `k`, but what `keeps` says so of. Who asks what came
    /// of it hears that it was stopped.
    pub(super) fn drop_queue(&mut self, k: usize, keeps: impl Fn(&Work) -> bool) {
        let queue = &mut self.plugins.list[k].queue;
        let (kept, dropped): (VecDeque<Queued>, Vec<Queued>) = {
            let (kept, dropped): (Vec<_>, Vec<_>) = queue.drain(..).partition(|q| keeps(&q.work));
            (kept.into(), dropped)
        };
        *queue = kept;
        for q in dropped.iter().filter(|q| q.ticket != 0) {
            self.plugins
                .results
                .insert(q.ticket, Err(Failure::stopped()));
        }
    }

    /// Plugin `k` runs no more: what it was at and what was still to be done are over.
    pub(super) fn end_plugin(&mut self, k: usize) {
        self.drop_queue(k, |_| false);
        let p = &mut self.plugins.list[k];
        (p.side, p.coming) = (None, None);
        let (now, id) = (p.now.take(), p.id.clone());
        if let Some(now) = now.filter(|n| n.ticket != 0) {
            self.plugins
                .results
                .insert(now.ticket, Err(Failure::stopped()));
        }
        if self.plugins.question.as_ref().is_some_and(|q| q.id == id) {
            self.plugins.question = None;
        }
    }

    // ----- A frame --------------------------------------------------------------------------

    /// Answers the plugins and calls them: once a frame.
    pub fn poll_plugins(&mut self) {
        self.settle_group();
        if self.plugins.list.is_empty() {
            return;
        }
        self.look_at_plugins();
        self.plugin_events(None);
        let until = Instant::now() + FRAME;
        for k in 0..self.plugins.list.len() {
            self.poll_coming(k);
            while k < self.plugins.list.len() && self.poll_one(k, until) {
                if Instant::now() > until && !self.plugins.headless {
                    (self.waker())();
                    break;
                }
            }
        }
    }

    /// Waits until no plugin does anything (a session without a window's frames).
    pub fn wait_for_plugins(&mut self) {
        if self.plugins.list.is_empty() {
            return;
        }
        // (Once in any case: something may have happened they want to know of.)
        self.poll_plugins();
        while self.plugins.is_busy() {
            self.poll_job();
            self.poll_plugins();
            if self.job.is_some() || self.is_saving() {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    /// Hears from a plugin that is starting.
    fn poll_coming(&mut self, k: usize) {
        loop {
            let p = &mut self.plugins.list[k];
            // (The one that runs finishes first.)
            if p.now.is_some() {
                return;
            }
            let Some(side) = &p.coming else { return };
            let late = side.since.elapsed() > START;
            let wait = if self.plugins.headless {
                NEXT
            } else {
                Duration::ZERO
            };
            match side.running.next(wait) {
                Next::Message(Message::Asked { name, params }) => {
                    self.asked_while_starting(k, &name, params)
                }
                Next::Message(Message::Printed(text)) => p.say(false, text),
                Next::Message(Message::Loaded(Ok(()))) => {
                    // (Not the first time: it was running, or the last thing it said is why not.)
                    let anew = p.side.is_some() || p.log.back().is_some_and(|l| l.error);
                    if anew {
                        p.say(false, "Started anew.");
                    }
                    let name = p.name().to_owned();
                    p.side = p.coming.take();
                    p.trouble = None;
                    p.status = Status::On;
                    if let Some(side) = &mut p.side {
                        side.adds
                            .panels
                            .iter_mut()
                            .for_each(|x| x.shown.stale = true);
                        side.adds
                            .tools
                            .iter_mut()
                            .for_each(|x| x.shown.stale = true);
                    }
                    if anew {
                        self.notify(
                            Level::Success,
                            format!("\u{201c}{name}\u{201d} started anew."),
                        );
                    }
                    // (What was to be heard is told by the numbers its functions had.)
                    self.drop_queue(k, |w| !matches!(w, Work::Event(_)));
                    self.plugins_changed();
                    return;
                }
                Next::Message(Message::Loaded(Err(e))) => return self.did_not_start(k, e),
                Next::Message(Message::Returned(_)) => {}
                Next::Gone => {
                    return self
                        .did_not_start(k, Failure::new("Crash", "it crashed while it started"));
                }
                Next::Nothing if late => {
                    return self.did_not_start(
                        k,
                        Failure::new("DeadlineError", "it did not finish starting"),
                    );
                }
                Next::Nothing => return,
            }
        }
    }

    fn did_not_start(&mut self, k: usize, failure: Failure) {
        let p = &mut self.plugins.list[k];
        p.coming = None;
        let name = p.name().to_owned();
        let text = if p.side.is_some() {
            p.fail("The changed files were not used", &failure);
            p.trouble = Some(failure.clone());
            format!("\u{201c}{name}\u{201d} goes on as it was: {failure}")
        } else {
            p.fail("It did not start", &failure);
            p.status = Status::Failed(failure.clone());
            self.drop_queue(k, |_| false);
            format!("The plugin \u{201c}{name}\u{201d} did not start: {failure}")
        };
        self.notify(Level::Error, text);
        self.plugins_changed();
    }

    /// Goes on with plugin `k`; whether there may be more to do at once.
    fn poll_one(&mut self, k: usize, until: Instant) -> bool {
        let headless = self.plugins.headless;
        let p = &mut self.plugins.list[k];
        let Some(side) = &p.side else { return false };
        let Some(now) = &mut p.now else {
            // (What it still says from its last call.)
            if let Next::Message(Message::Printed(text)) = side.running.next(Duration::ZERO) {
                p.say(false, text);
                return true;
            }
            return match p.queue.pop_front() {
                Some(q) => {
                    self.begin_work(k, q);
                    true
                }
                None => false,
            };
        };
        if let Some(waits) = now.waits.take() {
            return self.go_on(k, waits);
        }
        let left = until.saturating_duration_since(Instant::now());
        let wait = match (headless, now.talks) {
            (true, _) => NEXT,
            (false, true) => left.min(NEXT),
            (false, false) => Duration::ZERO,
        };
        match side.running.next(wait) {
            Next::Message(Message::Asked { name, params }) => {
                now.talks = true;
                self.do_for(k, &name, params, false);
                true
            }
            Next::Message(Message::Printed(text)) => {
                p.say(false, text);
                true
            }
            Next::Message(Message::Returned(result)) => {
                self.returned(k, result);
                true
            }
            Next::Message(Message::Loaded(_)) => true,
            Next::Nothing => {
                if !now.work.is_wanted() && now.stopped.is_none() && now.heard.elapsed() > LIMIT {
                    self.stop_at(k, Some("it computed for too long, and was stopped".into()));
                }
                false
            }
            Next::Gone => {
                let failure = Failure::new("Crash", "it crashed");
                self.returned(k, Err(failure.clone()));
                self.end_plugin(k);
                self.plugins.list[k].status = Status::Failed(failure);
                self.plugins_changed();
                false
            }
        }
    }

    /// Looks whether what plugin `k` waits for is there.
    fn go_on(&mut self, k: usize, waits: Waits) -> bool {
        let busy = self.busy()
            || self
                .job
                .as_ref()
                .is_some_and(|j| j.kind != crate::session::JobKind::Bake);
        let put_back = |s: &mut Session, waits| {
            if let Some(now) = &mut s.plugins.list[k].now {
                now.waits = Some(waits);
            }
            false
        };
        match waits {
            Waits::Turn { name, params } => {
                self.do_for(k, &name, params, false);
                let waiting = self.plugins.list[k]
                    .now
                    .as_ref()
                    .is_some_and(|n| n.waits.is_some());
                !waiting
            }
            Waits::Job(finish, kept) => {
                if self.job.is_some() || self.is_saving() {
                    return put_back(self, Waits::Job(finish, kept));
                }
                let result = finish(&mut Commands { session: self });
                self.command_done(k, result, kept);
                true
            }
            Waits::Poll(mut poll, kept) => match poll(&mut Commands { session: self }) {
                None => put_back(self, Waits::Poll(poll, kept)),
                Some(result) => {
                    self.command_done(k, result, kept);
                    true
                }
            },
            Waits::Saved { name, params } => {
                if self.is_saving() || busy {
                    return put_back(self, Waits::Saved { name, params });
                }
                if self.ws.as_ref().is_some_and(|w| w.modified) {
                    // (It was not saved: the user gave no name, or it failed.)
                    self.reply(
                        k,
                        Err(Failure::from("the open project was not saved".to_owned())),
                    );
                } else {
                    self.do_for(k, &name, params, true);
                }
                true
            }
            Waits::End(result) => {
                if self.ws.is_none() && busy {
                    return put_back(self, Waits::End(result));
                }
                self.returned(k, result);
                true
            }
            waits @ (Waits::Answer | Waits::MayGo { .. }) => {
                if self.plugins.headless {
                    self.answer_nobody(k, waits);
                    return true;
                }
                put_back(self, waits)
            }
        }
    }

    /// In a session without a user, questions stay unanswered; and what is open is the script's.
    fn answer_nobody(&mut self, k: usize, waits: Waits) {
        self.plugins.question = None;
        match waits {
            Waits::MayGo { name, params } => self.do_for(k, &name, params, true),
            _ => self.reply(k, Ok(Value::Null)),
        }
    }

    /// Answers what plugin `k` asked.
    pub(super) fn reply(&mut self, k: usize, answer: Result<Value, Failure>) {
        let p = &mut self.plugins.list[k];
        if let (Some(side), Some(now)) = (&p.side, &mut p.now) {
            now.heard = Instant::now();
            side.running.answer(answer);
        }
    }

    /// Does what plugin `k` asked, or notes what it waits for.
    fn do_for(&mut self, k: usize, name: &str, params: Value, agreed: bool) {
        if self.plugins.list[k]
            .now
            .as_ref()
            .is_some_and(|n| n.stopped.is_some())
        {
            return self.reply(k, Err(Failure::stopped()));
        }
        match self.answer_for(k, name, params, agreed) {
            Reply::Done(answer) => self.reply(k, answer),
            Reply::Waits(waits) => {
                if let Some(now) = &mut self.plugins.list[k].now {
                    now.waits = Some(waits);
                }
            }
        }
    }

    /// A command is over: its answer, with the errors the session told of meanwhile, and the
    /// user's selection as it was.
    pub(super) fn command_done(&mut self, k: usize, result: Result<Value, String>, kept: Kept) {
        let result = self.settled(result, kept);
        self.reply(k, result.map_err(Failure::from));
    }

    pub(super) fn settled(
        &mut self,
        result: Result<Value, String>,
        kept: Kept,
    ) -> Result<Value, String> {
        let result = match self.plugins.headless {
            // (No frames bring what was painted to the graphics card.)
            true => result.and_then(|v| self.flush_gpu().map(|()| v)),
            false => result,
        };
        if self.mesh_generation == kept.generation
            && let (Some(ws), Some(s)) = (&mut self.ws, kept.selected)
        {
            ws.select_again(s.set, s.layer, s.effect, &s.layers);
        }
        let errors: Vec<String> = self
            .log_since(kept.log)
            .iter()
            .filter(|e| e.level == Level::Error)
            .map(|e| e.text.clone())
            .collect();
        if errors.is_empty() {
            return result;
        }
        // (The plugin tells of them, or deals with them: they are no longer the session's.)
        let new = (self.log_mark() - kept.log) as usize;
        for e in self.log.iter_mut().rev().take(new) {
            if e.level == Level::Error {
                e.level = Level::Warn;
            }
        }
        let from = kept.toasts.min(self.toasts.len());
        let mut later = self.toasts.split_off(from);
        later.retain(|t| t.level != Level::Error);
        self.toasts.extend(later);
        Err(errors.join("\n"))
    }

    // ----- Calls ----------------------------------------------------------------------------

    /// The function `work` calls, with what it is given.
    fn call_of(&mut self, k: usize, work: &Work) -> Option<(u32, Vec<Value>)> {
        let adds = &self.plugins.list[k].side.as_ref()?.adds;
        let tool = |name: &str| adds.tools.iter().find(|t| t.name == name);
        Some(match work {
            Work::Action(name) => (adds.actions.iter().find(|a| a.name == *name)?.run, vec![]),
            Work::Rows(place) => (self.shown_mut(k, place)?.make?, vec![]),
            Work::Change {
                place,
                row,
                label,
                button,
                value,
            } => {
                let row = self.shown_mut(k, place)?.rows.get(*row)?;
                // (The rows may have been made anew since, and be others.)
                if said_by(row, *button) != Some(label) {
                    return None;
                }
                let change = match row {
                    Row::Slider { change, .. }
                    | Row::Toggle { change, .. }
                    | Row::Choice { change, .. }
                    | Row::Field { change, .. }
                    | Row::Color { change, .. } => (*change)?,
                    Row::Buttons(all) => return Some((all.get(*button)?.1?, vec![])),
                    _ => return None,
                };
                (change, vec![value.clone()?])
            }
            Work::Press(name, at) => (tool(name)?.press?, vec![at.clone()]),
            Work::Drag(name, at) => (tool(name)?.drag?, vec![at.clone()]),
            Work::Release(name, stroke) => (tool(name)?.release?, vec![stroke.clone()]),
            Work::Import { name, path } => {
                let shown =
                    |p: Option<&std::ffi::OsStr>| p.map(|s| s.to_string_lossy().into_owned());
                (
                    adds.importers.iter().find(|i| i.name == *name)?.run,
                    vec![json!({
                        "path": path.display().to_string(),
                        "name": shown(path.file_stem()),
                        "folder": path.parent().map(|p| p.display().to_string()),
                    })],
                )
            }
            Work::Export { name, report, .. } => (
                adds.exporters.iter().find(|e| e.name == *name)?.run,
                vec![report.clone()],
            ),
            Work::Test(f) => (*f, vec![]),
            // (Events are queued one to a function.)
            Work::Event(e) => {
                let run = e["run"].as_u64()? as u32;
                let mut e = e.clone();
                e.as_object_mut()?.remove("run");
                (run, vec![e])
            }
        })
    }

    fn begin_work(&mut self, k: usize, q: Queued) {
        let call = self.call_of(k, &q.work);
        let grants = match &q.work {
            Work::Import { path, .. } => path.parent().map(|p| Grant {
                path: p.to_owned(),
                write: false,
            }),
            Work::Export { folder, .. } => Some(Grant {
                path: folder.clone(),
                write: true,
            }),
            _ => None,
        };
        let ends = match &q.work {
            Work::Release(name, _) => Some(name.clone()),
            _ => None,
        };
        let Some((handler, args)) = call else {
            // It has no function for it (any more).
            if q.ticket != 0 {
                let wanted = q.work.is_wanted()
                    && !matches!(q.work, Work::Press(..) | Work::Drag(..) | Work::Release(..));
                let result = match wanted {
                    true => Err(Failure::new(
                        "StateError",
                        format!("the plugin has no \u{201c}{}\u{201d}", q.work.label()),
                    )),
                    false => Ok(Value::Null),
                };
                self.plugins.results.insert(q.ticket, result);
            }
            if let Some(name) = ends {
                self.end_group(k, &name, None);
            }
            if let Work::Rows(place) = &q.work
                && let Some(shown) = self.shown_mut(k, place)
            {
                shown.asked = false;
            }
            return;
        };
        if !matches!(q.work, Work::Change { value: Some(_), .. } | Work::Rows(_)) {
            self.plugins.merging = None;
        }
        let p = &mut self.plugins.list[k];
        let Some(side) = &p.side else { return };
        if let Ok(mut access) = side.access.lock() {
            access.during_call = grants.into_iter().collect();
        }
        side.running.call(handler, args);
        p.now = Some(Now {
            ticket: q.ticket,
            work: q.work,
            since: Instant::now(),
            heard: Instant::now(),
            waits: None,
            edited: false,
            stopped: None,
            talks: false,
            questions: 0,
        });
    }

    /// What plugin `k` was called for is over.
    fn returned(&mut self, k: usize, result: Result<Value, Failure>) {
        let held = self.plugins.holder.as_deref() == Some(self.plugins.list[k].id.as_str());
        if held && self.ws.is_none() && self.busy() {
            // (The project comes back first: its undo steps are to be put together.)
            if let Some(now) = &mut self.plugins.list[k].now {
                now.waits = Some(Waits::End(result));
            }
            return;
        }
        let Some(now) = self.plugins.list[k].now.take() else {
            return;
        };
        if let Some(side) = &self.plugins.list[k].side
            && let Ok(mut access) = side.access.lock()
        {
            access.during_call.clear();
        }
        let label = now.work.label();
        let queued = |q: &Queued| matches!(q.work, Work::Drag(..) | Work::Release(..));
        let more = self.plugins.stroke.is_some() || self.plugins.list[k].queue.iter().any(queued);
        if held && !(now.work.goes_on() && more) {
            let label = match &now.work {
                Work::Press(name, _) | Work::Drag(name, _) | Work::Release(name, _) => name.clone(),
                _ => label.clone(),
            };
            // What dragging a slider does is one step.
            let key = match &now.work {
                Work::Change {
                    place,
                    row,
                    value: Some(_),
                    ..
                } => Some(format!("{}/{}/{row}", self.plugins.list[k].id, place.name)),
                _ => None,
            };
            self.end_group(k, &label, key);
        }
        let p = &mut self.plugins.list[k];
        if let Some(side) = &mut p.side
            && !matches!(now.work, Work::Rows(_))
        {
            side.adds
                .panels
                .iter_mut()
                .for_each(|x| x.shown.stale = true);
            side.adds
                .tools
                .iter_mut()
                .for_each(|x| x.shown.stale = true);
        }
        if let Work::Rows(place) = &now.work {
            self.rows_made(k, place, &result);
        }
        match &result {
            Ok(_) => {}
            Err(e) if e.is_stopped() && now.stopped.is_none() => {
                let text = format!(
                    "\u{201c}{}\u{201d} was stopped.",
                    self.plugins.list[k].name()
                );
                self.plugins.list[k].say(false, format!("{label}: stopped"));
                if now.work.is_wanted() {
                    self.notify(Level::Info, text);
                }
            }
            Err(e) => {
                let failure = match &now.stopped {
                    Some(why) => Failure::new("DeadlineError", why.clone()),
                    None => e.clone(),
                };
                let p = &mut self.plugins.list[k];
                p.fail(&label, &failure);
                let mut text = format!("{}: {label}: {failure}", p.name());
                if now.edited {
                    text.push_str(" (Undo takes back what it did.)");
                }
                // (A panel shows its own failure.)
                if !matches!(now.work, Work::Rows(_) | Work::Test(_)) {
                    self.notify(Level::Error, text);
                }
            }
        }
        if now.ticket != 0 {
            self.plugins.results.insert(now.ticket, result);
        }
        let id = self.plugins.list[k].id.clone();
        self.plugin_events(Some(&id));
        (self.waker())();
    }

    fn rows_made(&mut self, k: usize, place: &Place, result: &Result<Value, Failure>) {
        // (Changes that are waiting are still shown as they were put.)
        let changing = self.plugins.list[k]
            .queue
            .iter()
            .any(|q| matches!(&q.work, Work::Change { place: p, .. } if p == place));
        let Some(shown) = self.shown_mut(k, place) else {
            return;
        };
        shown.asked = false;
        shown.stale = changing;
        match result
            .as_ref()
            .map_err(ToString::to_string)
            .and_then(rows::read)
        {
            Ok(mut rows) => {
                if changing {
                    // The functions are the new ones, the values those the user put.
                    for (new, old) in rows.iter_mut().zip(&shown.rows) {
                        keep_value(new, old);
                    }
                }
                (shown.rows, shown.failure) = (rows, None);
            }
            Err(e) => (shown.rows, shown.failure) = (Vec::new(), Some(e)),
        }
    }

    // ----- Undo steps -----------------------------------------------------------------------

    /// Plugin `k` is about to change the project: what it does from now on is one step.
    pub(super) fn begin_group(&mut self, k: usize) {
        let id = self.plugins.list[k].id.clone();
        if let Some(now) = &mut self.plugins.list[k].now {
            now.edited = true;
        }
        if let Some(ws) = &mut self.ws {
            // (Another project it opened meanwhile has steps of its own to put together.)
            let held = self.plugins.holder.as_deref() == Some(id.as_str());
            if held && ws.history.group_start().is_some() {
                return;
            }
            ws.history.begin_group();
            self.plugins.holder = Some(id);
        }
    }

    /// The step is over. Steps with the same `key` after one another are one.
    fn end_group(&mut self, k: usize, label: &str, key: Option<String>) {
        if self.plugins.holder.as_deref() == Some(self.plugins.list[k].id.as_str()) {
            self.close_group(label, key);
        }
    }

    /// Ends the step of a plugin that is gone, or whose stroke came to no end.
    fn settle_group(&mut self) {
        let Some(id) = &self.plugins.holder else {
            return;
        };
        if self.ws.is_none() && self.busy() {
            return;
        }
        let plugin = self.plugins.get(id);
        let of_stroke =
            |q: &Queued| matches!(q.work, Work::Press(..) | Work::Drag(..) | Work::Release(..));
        let strokes = self.plugins.stroke.is_some()
            && self.plugins.tool.as_ref().is_some_and(|(of, _)| of == id);
        let at_it =
            plugin.is_some_and(|p| strokes || p.now.is_some() || p.queue.iter().any(of_stroke));
        if !at_it {
            let label = plugin.map_or("Plugin", |p| p.name()).to_owned();
            self.close_group(&label, None);
        }
    }

    fn close_group(&mut self, label: &str, key: Option<String>) {
        self.plugins.holder = None;
        let Some(ws) = &mut self.ws else { return };
        let joins = match (&key, &self.plugins.merging) {
            (Some(key), Some((last, steps))) => {
                key == last && ws.history.group_start() == Some(*steps)
            }
            _ => false,
        };
        let made = ws.history.end_group(label, joins);
        self.plugins.merging = key.filter(|_| made).map(|key| (key, ws.history.undo_len()));
    }

    // ----- Events ---------------------------------------------------------------------------

    /// Tells the plugins that want to know what happened since they were last told; not the
    /// plugin `by`, which did it.
    fn plugin_events(&mut self, by: Option<&str>) {
        // (In the middle of what a plugin does nothing is told: it is one change.)
        if self.plugins.holder.is_some() || self.busy() {
            return;
        }
        if self.ws.as_ref().is_some_and(|w| w.is_painting()) {
            return;
        }
        let now = Seen::of(self);
        let Some(before) = self.plugins.seen.replace(now.clone()) else {
            return;
        };
        let (was, is) = (&before.project, &now.project);
        if was == is && before.selected == now.selected {
            return;
        }
        // Everything that shows the project is looked at again.
        for p in &mut self.plugins.list {
            if let Some(side) = &mut p.side {
                side.adds
                    .panels
                    .iter_mut()
                    .for_each(|x| x.shown.stale = true);
                side.adds
                    .tools
                    .iter_mut()
                    .for_each(|x| x.shown.stale = true);
            }
        }
        let other = was.generation != is.generation || was.open != is.open;
        if other && was.open {
            self.tell_plugins(json!({ "event": "closed", "path": shown(&was.path) }), by);
        }
        let Some(ws) = &self.ws else { return };
        let sets: Vec<String> = ws
            .project
            .texture_sets
            .iter()
            .map(|t| t.material.clone())
            .collect();
        let set = sets.get(ws.active_set).cloned();
        let name = ws.export_name();
        if other {
            let opened = json!({
                "event": "opened", "name": name, "path": shown(&is.path), "texture_sets": sets,
            });
            self.tell_plugins(opened, by);
            return;
        }
        let baked: Vec<&String> = sets
            .iter()
            .zip(is.bakes.iter().zip(&was.bakes))
            .filter(|(_, (now, before))| now != before && now.is_some())
            .map(|(name, _)| name)
            .collect();
        let baked = (!baked.is_empty()).then(|| json!({ "event": "baked", "texture_sets": baked }));
        if was.revision != is.revision {
            self.tell_plugins(json!({ "event": "changed", "texture_set": set }), by);
        }
        if let Some(e) = baked {
            self.tell_plugins(e, by);
        }
        if before.selected != now.selected {
            let layer = now.selected.and_then(|s| s.layer).map(|l| l.0);
            let e = json!({ "event": "selected", "texture_set": set, "layer": layer });
            self.tell_plugins(e, by);
        }
    }

    /// Tells the plugins of `event`, but not the plugin `by`, which did it.
    pub(crate) fn tell_plugins(&mut self, mut event: Value, by: Option<&str>) {
        event["by"] = json!(by);
        let name = event["event"].as_str().unwrap_or_default().to_owned();
        for k in 0..self.plugins.list.len() {
            let p = &self.plugins.list[k];
            let Some(side) = p.side.as_ref().filter(|_| by != Some(p.id.as_str())) else {
                continue;
            };
            for run in side.adds.events.get(&name).cloned().unwrap_or_default() {
                let mut e = event.clone();
                e["run"] = json!(run);
                self.queue(k, Work::Event(e), 0);
            }
        }
    }

    /// An export into `folder` is over: tells the plugins, and has those that write something of
    /// their own do it.
    pub(crate) fn plugins_after_export(
        &mut self,
        report: &Value,
        folder: &std::path::Path,
        wanted: &[String],
    ) {
        let by = self.plugins.holder.clone();
        let mut event = report.clone();
        event["event"] = json!("exported");
        self.tell_plugins(event, by.as_deref());
        for k in 0..self.plugins.list.len() {
            let p = &self.plugins.list[k];
            let names: Vec<String> = p
                .adds()
                .into_iter()
                .flat_map(|a| &a.exporters)
                .map(|e| e.name.clone())
                .filter(|n| wanted.contains(&entry_key(&p.id, n)))
                .collect();
            for name in names {
                let (report, folder) = (report.clone(), folder.to_owned());
                self.queue(
                    k,
                    Work::Export {
                        name,
                        report,
                        folder,
                    },
                    0,
                );
            }
        }
    }

    /// The project was saved at `path`: tells the plugins.
    pub(crate) fn plugins_after_save(&mut self, path: &std::path::Path) {
        let by = self.plugins.holder.clone();
        let event = json!({ "event": "saved", "path": path.display().to_string() });
        self.tell_plugins(event, by.as_deref());
    }

    // ----- Tools ----------------------------------------------------------------------------

    /// One frame of pointer input for the plugin's tool in use; `at` says what is under the
    /// pointer (as `pick` does).
    pub(crate) fn plugin_tool_input(&mut self, f: &PointerFrame, at: Option<Value>) {
        let Some((id, name)) = self.plugins.tool.clone() else {
            return;
        };
        let Some(k) = self.plugins.index(&id) else {
            return;
        };
        let ray = at
            .as_ref()
            .map(|a| a["ray"].clone())
            .filter(|r| !r.is_null());
        let first = f.pressed(Button::Primary) && f.hovered() && !f.modifiers.alt;
        if first && self.plugins.stroke.is_none() {
            let Some(at) = at else { return };
            self.plugins.stroke = Some(Stroke {
                rays: ray.into_iter().collect(),
            });
            self.queue(k, Work::Press(name, at), 0);
            return;
        }
        let Some(stroke) = &mut self.plugins.stroke else {
            return;
        };
        let up = f.released(Button::Primary) || !f.down(Button::Primary);
        if let Some(ray) = ray
            && stroke.rays.last() != Some(&ray)
        {
            stroke.rays.push(ray);
            if !up && let Some(at) = &at {
                self.queue(k, Work::Drag(name, at.clone()), 0);
            }
        }
        if up {
            self.end_plugin_stroke(at);
        }
    }

    /// Uses tool `name` of plugin `id` over `rays`, from the press to the release.
    pub fn stroke_with_plugin(
        &mut self,
        id: &str,
        name: &str,
        rays: &[Value],
    ) -> Result<Ticket, String> {
        if !self
            .plugins
            .tools()
            .any(|(p, t)| p.id == id && t.name == name)
        {
            return Err(format!("the plugin has no tool \u{201c}{name}\u{201d}"));
        }
        self.use_plugin_tool(id, name);
        let ats: Vec<Value> = rays
            .iter()
            .map(|r| self.at_ray(r))
            .collect::<Result<_, _>>()?;
        let (Some(first), Some(last)) = (ats.first(), ats.last()) else {
            return Err("\u{201c}rays\u{201d} is empty".into());
        };
        let mut all = last.clone();
        all["rays"] = json!(rays);
        self.plugins.stroke = Some(Stroke::default());
        self.plugin_work(id, Work::Press(name.into(), first.clone()))?;
        for at in &ats[1..] {
            // (One after the other: nothing is left out.)
            self.plugin_work(id, Work::Drag(name.into(), at.clone()))?;
            self.run_queue(id);
        }
        self.run_queue(id);
        self.plugins.stroke = None;
        self.plugin_work(id, Work::Release(name.into(), all))
    }

    fn run_queue(&mut self, id: &str) {
        while self
            .plugins
            .get(id)
            .is_some_and(|p| p.now.is_some() || !p.queue.is_empty())
        {
            self.poll_job();
            self.poll_plugins();
        }
    }
}

/// What row `row` says, or its button `button`.
fn said_by(row: &Row, button: usize) -> Option<&str> {
    match row {
        Row::Buttons(all) => all.get(button).map(|(label, _)| label.as_str()),
        row => Some(row.label()),
    }
}

fn shown(path: &Option<PathBuf>) -> Option<String> {
    path.as_ref().map(|p| p.display().to_string())
}

/// Gives `new` the value `old` has, when they are the same row.
fn keep_value(new: &mut Row, old: &Row) {
    if new.label() != old.label() {
        return;
    }
    match (new, old) {
        (Row::Slider { value, .. }, Row::Slider { value: was, .. }) => *value = *was,
        (Row::Toggle { on, .. }, Row::Toggle { on: was, .. }) => *on = *was,
        (Row::Choice { chosen, .. }, Row::Choice { chosen: was, .. }) => *chosen = *was,
        (Row::Field { text, .. }, Row::Field { text: was, .. })
        | (Row::Color { color: text, .. }, Row::Color { color: was, .. }) => text.clone_from(was),
        _ => {}
    }
}
