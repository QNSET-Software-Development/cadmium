//! Running plugins. Each runs on a thread of its own and does one thing at a time: it is called
//! ([`Running::call`]), asks for what it needs meanwhile ([`Message::Asked`], answered with
//! [`Running::answer`]), and returns. So a plugin that computes for long, or never ends, keeps
//! nothing else waiting, and the project is only ever changed by the thread that has it.
//!
//! What runs is an [`Extension`]: a script ([`crate::script::Script`]), or Rust code built into
//! the program, which gets the same [`Api`] and nothing else of the application.

use crate::api::{self, Answers};
use crate::here::Here;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

/// Wakes the application's thread: there is a message.
pub type Waker = Arc<dyn Fn() + Send + Sync>;

/// How a function stands in what plugins send: `{"$handler": 7}`, to be called by its number.
pub const HANDLER: &str = "$handler";

/// The most messages waiting to be read: a plugin that prints in a loop waits for its reader.
const WAITING: usize = 512;

/// The longest text one `print` shows.
const LONGEST_PRINT: usize = 4_000;

/// The number of the function `v` stands for.
pub fn handler_in(v: &Value) -> Option<u32> {
    v.get(HANDLER)?.as_u64().and_then(|n| u32::try_from(n).ok())
}

/// Why something a plugin did failed, for its author.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Failure {
    /// Such as `RuntimeError`, `TypeError`, `Stopped`.
    pub kind: String,
    pub message: String,
    pub hint: String,
    /// Where in the plugin, when it is known.
    pub file: Box<str>,
    pub line: u32,
    /// The calls that led there, the innermost first.
    pub trace: Box<[String]>,
}

impl Failure {
    /// The kind of a plugin that was stopped.
    pub const STOPPED: &'static str = "Stopped";

    pub fn new(kind: &str, message: impl Into<String>) -> Failure {
        Failure {
            kind: kind.into(),
            message: message.into(),
            ..Default::default()
        }
    }

    pub fn stopped() -> Failure {
        Failure::new(Failure::STOPPED, "it was stopped")
    }

    pub fn is_stopped(&self) -> bool {
        self.kind == Failure::STOPPED
    }
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Failure::new("CadmiumError", message)
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (self.file.is_empty(), self.line) {
            (true, _) => {}
            (false, 0) => write!(f, "{}: ", self.file)?,
            (false, line) => write!(f, "{}:{line}: ", self.file)?,
        }
        write!(f, "{}", self.message)?;
        if !self.hint.is_empty() {
            write!(f, " ({})", self.hint.trim_end_matches('.'))?;
        }
        Ok(())
    }
}

impl std::error::Error for Failure {}

/// What a plugin sends.
#[derive(Debug, Clone, PartialEq)]
pub enum Message {
    /// It has started, and added what it adds; or it could not.
    Loaded(Result<(), Failure>),
    /// It wants `name` of the API done, and waits for the answer.
    Asked {
        name: String,
        params: Value,
    },
    /// The call is over, with what the function gave.
    Returned(Result<Value, Failure>),
    Printed(String),
}

enum Order {
    Call { handler: u32, args: Vec<Value> },
    Answer(Result<Value, Failure>),
}

type StopHook = Box<dyn Fn() + Send>;

#[derive(Default)]
struct Stopping {
    wanted: AtomicBool,
    /// Interrupts what is computed.
    hook: Mutex<Option<StopHook>>,
}

/// What a plugin's code is given to work with.
pub struct Api {
    to: SyncSender<Message>,
    from: Receiver<Order>,
    waker: Waker,
    stopping: Arc<Stopping>,
    here: Here,
}

impl std::fmt::Debug for Api {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Api")
            .field("here", &self.here)
            .finish_non_exhaustive()
    }
}

/// Sends what a plugin prints.
#[derive(Clone)]
pub struct Printer {
    to: SyncSender<Message>,
    waker: Waker,
}

impl std::fmt::Debug for Printer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Printer").finish_non_exhaustive()
    }
}

impl Printer {
    pub fn print(&self, text: &str) {
        let mut text = text.to_owned();
        if let Some((end, _)) = text.char_indices().nth(LONGEST_PRINT) {
            text.truncate(end);
            text.push('\u{2026}');
        }
        if self.to.send(Message::Printed(text)).is_ok() {
            (self.waker)();
        }
    }
}

impl Api {
    fn send(&self, message: Message) -> Result<(), Failure> {
        self.to.send(message).map_err(|_| Failure::stopped())?;
        (self.waker)();
        Ok(())
    }

    /// Calls function `name` of the API ([`api::FUNCTIONS`]) with `params`: its arguments and
    /// options by name. Waits for the answer.
    pub fn call(&mut self, name: &str, params: Value) -> Result<Value, Failure> {
        let f = api::function(name).ok_or_else(|| {
            Failure::new(
                "NameError",
                format!("there is no function \u{201c}{name}\u{201d}"),
            )
        })?;
        if self.stopping.wanted.load(Ordering::Relaxed) {
            return Err(Failure::stopped());
        }
        if let Some(needs) = f.needs.filter(|p| !self.here.permissions.contains(p)) {
            return Err(Failure {
                hint: format!(
                    "add \"{}\" to \u{201c}permissions\u{201d} in plugin.json",
                    needs.key()
                ),
                ..Failure::new(
                    "PermissionError",
                    format!(
                        "{name} needs the permission \u{201c}{}\u{201d}",
                        needs.key()
                    ),
                )
            });
        }
        if f.answers == Answers::Here {
            return self
                .here
                .answer(name, &params)
                .map_err(|e| Failure::new("CadmiumError", format!("{name}: {e}")));
        }
        self.ask(name, params)
    }

    /// Hands over the functions of the plugin's tests, by file and name.
    pub(crate) fn tell_tests(&mut self, tests: Value) -> Result<(), Failure> {
        self.ask("tests", tests).map(|_| ())
    }

    fn ask(&mut self, name: &str, params: Value) -> Result<Value, Failure> {
        self.send(Message::Asked {
            name: name.into(),
            params,
        })?;
        match self.from.recv() {
            Ok(Order::Answer(answer)) => answer,
            Ok(Order::Call { .. }) | Err(_) => Err(Failure::stopped()),
        }
    }

    /// A function of the plugin's own, for the settings of what it adds.
    pub fn handler(number: u32) -> Value {
        serde_json::json!({ HANDLER: number })
    }

    pub fn printer(&self) -> Printer {
        Printer {
            to: self.to.clone(),
            waker: self.waker.clone(),
        }
    }

    /// `hook` is called, on another thread, when the plugin is to stop what it does.
    pub fn on_stop(&self, hook: impl Fn() + Send + 'static) {
        *self
            .stopping
            .hook
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(Box::new(hook));
    }

    /// Whether it is to stop what it does.
    pub fn is_stopped(&self) -> bool {
        self.stopping.wanted.load(Ordering::Relaxed)
    }
}

/// What runs as a plugin. It is made, and used, on the plugin's own thread.
pub trait Extension {
    /// Adds what the plugin adds (`api.call("action", ...)` and so on), giving its functions
    /// numbers ([`Api::handler`]).
    fn load(&mut self, api: &mut Api) -> Result<(), Failure>;

    /// Calls function `handler` with `args`.
    fn call(&mut self, handler: u32, args: Vec<Value>, api: &mut Api) -> Result<Value, Failure>;
}

/// A plugin that was started.
pub struct Running {
    to: std::sync::mpsc::Sender<Order>,
    from: Receiver<Message>,
    stopping: Arc<Stopping>,
}

impl std::fmt::Debug for Running {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Running").finish_non_exhaustive()
    }
}

/// What a message box holds.
#[derive(Debug, Clone, PartialEq)]
pub enum Next {
    Message(Message),
    Nothing,
    /// The plugin's thread has ended: it crashed.
    Gone,
}

impl Running {
    /// Starts what `make` makes, on a thread called `name`. Its first message is
    /// [`Message::Loaded`], after what it asks for on the way.
    pub fn start<E: Extension>(
        name: &str,
        here: Here,
        waker: Waker,
        make: impl FnOnce(&Api) -> E + Send + 'static,
    ) -> Result<Running, String> {
        let (to, orders) = std::sync::mpsc::channel();
        let (messages, from) = std::sync::mpsc::sync_channel(WAITING);
        let stopping = Arc::new(Stopping::default());
        let mut api = Api {
            to: messages,
            from: orders,
            waker,
            stopping: stopping.clone(),
            here,
        };
        std::thread::Builder::new()
            .name(format!("plugin {name}"))
            .stack_size(8 << 20)
            .spawn(move || {
                let mut extension = make(&api);
                let loaded = extension.load(&mut api);
                let ok = loaded.is_ok();
                if api.send(Message::Loaded(loaded)).is_err() || !ok {
                    return;
                }
                while let Ok(order) = api.from.recv() {
                    let Order::Call { handler, args } = order else {
                        continue;
                    };
                    let result = extension.call(handler, args, &mut api);
                    if api.send(Message::Returned(result)).is_err() {
                        return;
                    }
                }
            })
            .map_err(|e| format!("could not start a thread: {e}"))?;
        Ok(Running { to, from, stopping })
    }

    /// Calls function `handler` of the plugin, which has returned from its last call. It ends
    /// with [`Message::Returned`].
    pub fn call(&self, handler: u32, args: Vec<Value>) {
        self.stopping.wanted.store(false, Ordering::Relaxed);
        let _ = self.to.send(Order::Call { handler, args });
    }

    /// Answers what the plugin asked.
    pub fn answer(&self, answer: Result<Value, Failure>) {
        let _ = self.to.send(Order::Answer(answer));
    }

    /// The next message, waited for at most `wait`.
    pub fn next(&self, wait: Duration) -> Next {
        let got = if wait.is_zero() {
            self.from.try_recv().map_err(|e| e == TryRecvError::Empty)
        } else {
            self.from
                .recv_timeout(wait)
                .map_err(|e| e == RecvTimeoutError::Timeout)
        };
        match got {
            Ok(message) => Next::Message(message),
            Err(true) => Next::Nothing,
            Err(false) => Next::Gone,
        }
    }

    /// Has the plugin stop what it does. (It still returns, soon; what it asked is to be
    /// answered with [`Failure::stopped`].)
    pub fn stop(&self) {
        self.stopping.wanted.store(true, Ordering::Relaxed);
        let hook = self
            .stopping
            .hook
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(hook) = hook.as_ref() {
            hook();
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        // Its thread ends when it next looks; nobody waits for it.
        self.stop();
    }
}

/// `options` and what was `given` by name, together.
pub(crate) fn together(options: Value, given: Value) -> Result<Value, Failure> {
    let mut all = match options {
        Value::Null => Map::new(),
        Value::Object(all) => all,
        other => {
            return Err(Failure::new(
                "TypeError",
                format!("the options are a dict, or null, not {other}"),
            ));
        }
    };
    if let Value::Object(given) = given {
        all.extend(given);
    }
    Ok(Value::Object(all))
}
