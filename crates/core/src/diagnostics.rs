//! What is there to send when something goes wrong: the log of each run, written to a file, and,
//! when Cadmium stops because of an internal error (a panic), a crash report with the error,
//! where it happened, a backtrace and the last log lines. The release desktop app has no
//! console, so without these a crash left no trace at all.
//!
//! [`init`] sets both up, once, at the start of the program.
//!
//! The desktop application runs watched (`cadmium_app`'s watcher): a small process starts it
//! and waits. When it ends because of a panic the report is written here; when it ends any
//! other way the system calls a crash (an access violation in a driver, running out of memory,
//! a stack overflow), nothing of the program runs any more, so the watcher writes the report
//! from the run's log ([`exit_report`]). Either way the watcher shows it in a window. The two
//! talk through a small file ([`WATCH_FILE_ENV`]): the run writes its log's and its report's
//! paths there.

use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

/// Log files of earlier runs that are kept (the oldest are deleted when a run starts).
pub const KEEP_LOGS: usize = 10;
/// Crash reports that are kept.
pub const KEEP_REPORTS: usize = 20;
/// Log lines a crash report ends with.
const RECENT_LINES: usize = 200;
/// The most a run writes to its log file. A message repeated every frame (a driver warning,
/// say) must not fill the disk; the lines a crash report quotes are kept beyond this.
const MAX_LOG_BYTES: u64 = 16 << 20;
/// What is logged unless `RUST_LOG` says otherwise.
const DEFAULT_FILTER: &str = "info,wgpu_core=warn,wgpu_hal=warn,naga=warn";
/// Set (to anything) in the environment of a run that a watcher waits for.
pub const WATCHED_ENV: &str = "CADMIUM_WATCHED";
/// The file a watched run writes its log's and crash report's paths to (`log <path>`,
/// `report <path>`) and the facts a crash report states (`note <name>=<value>`), a line each.
pub const WATCH_FILE_ENV: &str = "CADMIUM_WATCH_FILE";
/// The exit code of a Rust program that ended with a panic.
pub const PANIC_EXIT_CODE: i32 = 101;

/// How a run reports.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// The folder for the run's log file and for crash reports (none: stderr only).
    pub dir: Option<PathBuf>,
    /// Write the log to a file in `dir` as well as to stderr (the desktop app does; the
    /// console modes do not, their caller has stderr).
    pub log_file: bool,
    /// Tell the user about a crash in a message box. Never in scripted or console runs:
    /// nothing may open on the desktop there, and nobody is there to close it.
    pub dialogs: bool,
}

struct State {
    dir: Option<PathBuf>,
    log_file: Option<PathBuf>,
    /// The last complete log lines, and the line being written.
    recent: VecDeque<String>,
    partial: String,
    /// Facts a crash report states (graphics card, open project), by name.
    notes: Vec<(String, String)>,
    last_report: Option<PathBuf>,
}

static STATE: Mutex<State> = Mutex::new(State {
    dir: None,
    log_file: None,
    recent: VecDeque::new(),
    partial: String::new(),
    notes: Vec::new(),
    last_report: None,
});

fn state() -> std::sync::MutexGuard<'static, State> {
    // A panic while the state was held must not keep the crash report from being written.
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Who made Cadmium: named in the About window and on the splash screen.
pub const AUTHOR: &str = "\u{130}smail Kuzey Pulat";

/// Who made Cadmium, and the license it is under.
pub fn credit() -> String {
    format!("Created by {AUTHOR} \u{b7} MIT license")
}

/// The program's name and version, with the build it is from when it has a name
/// (`tools/package.ps1` sets `CADMIUM_BUILD` for it).
pub fn version() -> String {
    match option_env!("CADMIUM_BUILD") {
        Some(build) if !build.is_empty() => {
            format!("Cadmium {} (build {build})", env!("CARGO_PKG_VERSION"))
        }
        _ => format!("Cadmium {}", env!("CARGO_PKG_VERSION")),
    }
}

/// Where logs and crash reports go by default: `logs` in Cadmium's storage folder.
pub fn default_dir() -> Option<PathBuf> {
    crate::storage_dir(crate::APP_NAME).map(|d| d.join("logs"))
}

/// The folder this run's log file and crash reports go to, if any.
pub fn dir() -> Option<PathBuf> {
    state().dir.clone()
}

/// This run's log file, if it writes one.
pub fn log_file() -> Option<PathBuf> {
    state().log_file.clone()
}

/// The crash report written last in this run (a background task that died leaves one while
/// the application carries on).
pub fn last_report() -> Option<PathBuf> {
    state().last_report.clone()
}

/// States `value` under `name` in crash reports from now on (replacing an earlier value).
pub fn note(name: &str, value: impl Into<String>) {
    let value = value.into();
    // A crash the system ends the run for leaves the watcher to write the report: it states
    // these too. (On one line: a value's line breaks become spaces.)
    tell_watcher(&format!("note {name}={}", value.replace(['\r', '\n'], " ")));
    let mut s = state();
    match s.notes.iter_mut().find(|(n, _)| n == name) {
        Some(entry) => entry.1 = value,
        None => s.notes.push((name.to_owned(), value)),
    }
}

/// Tells the watcher (if a watcher waits for this run) `line`.
fn tell_watcher(line: &str) {
    let Some(file) = std::env::var_os(WATCH_FILE_ENV) else {
        return;
    };
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(file)
    {
        let _ = writeln!(f, "{line}");
    }
}

/// What a watched run told its watcher (see [`WATCH_FILE_ENV`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Watched {
    /// The run's log file.
    pub log: Option<PathBuf>,
    /// The crash report it wrote (after a panic).
    pub report: Option<PathBuf>,
    /// The facts its crash reports state, each with its latest value.
    pub notes: Vec<(String, String)>,
}

/// Reads what a watched run told its watcher; the last line of each kind (and of each note)
/// counts, anything else is ignored.
pub fn read_watch_file(text: &str) -> Watched {
    let mut out = Watched::default();
    for line in text.lines() {
        match line.split_once(' ') {
            Some(("log", path)) => out.log = Some(PathBuf::from(path)),
            Some(("report", path)) => out.report = Some(PathBuf::from(path)),
            Some(("note", fact)) => {
                if let Some((name, value)) = fact.split_once('=') {
                    match out.notes.iter_mut().find(|(n, _)| n == name) {
                        Some(entry) => entry.1 = value.to_owned(),
                        None => out.notes.push((name.to_owned(), value.to_owned())),
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Starts logging (to stderr and, when asked, to a file in `options.dir`) and makes panics
/// write a crash report. Call once, first thing.
pub fn init(options: Options) {
    let started = SystemTime::now();
    let mut file = None;
    if let Some(dir) = &options.dir
        && options.log_file
    {
        match open_log(dir, started) {
            Ok((f, path)) => {
                file = Some(f);
                tell_watcher(&format!("log {}", path.display()));
                state().log_file = Some(path);
            }
            Err(e) => eprintln!("cadmium: no log file in {}: {e}", dir.display()),
        }
    }
    state().dir = options.dir.clone();
    // (An earlier logger stays: tests may start several sessions in one process.)
    let _ =
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(DEFAULT_FILTER))
            .target(env_logger::Target::Pipe(Box::new(Tee {
                file,
                room: MAX_LOG_BYTES,
            })))
            .try_init();
    install_panic_hook(options.dialogs);
    // (Not in the console modes: their stderr is the caller's, who asked for something else.)
    if options.log_file {
        log::info!(
            "{} on {} {}",
            version(),
            std::env::consts::OS,
            std::env::consts::ARCH
        );
    }
}

/// Creates this run's log file in `dir` (creating the folder) and deletes the oldest logs
/// beyond [`KEEP_LOGS`].
fn open_log(dir: &Path, started: SystemTime) -> std::io::Result<(std::fs::File, PathBuf)> {
    std::fs::create_dir_all(dir)?;
    prune(dir, "cadmium-", ".log", KEEP_LOGS - 1);
    let path = unused_path(dir, &format!("cadmium-{}", file_stamp(started)), "log");
    let file = std::fs::File::create(&path)?;
    Ok((file, path))
}

/// `dir/stem.ext`, or `dir/stem-2.ext` and so on when that exists (two runs in one second).
fn unused_path(dir: &Path, stem: &str, ext: &str) -> PathBuf {
    let mut path = dir.join(format!("{stem}.{ext}"));
    let mut n = 2;
    while path.exists() {
        path = dir.join(format!("{stem}-{n}.{ext}"));
        n += 1;
    }
    path
}

/// Deletes the oldest files named `prefix...suffix` in `dir` so that at most `keep` remain.
/// Their names carry their time, so sorting by name sorts by age. Only Cadmium's own logs and
/// reports match; anything else in the folder is left alone.
fn prune(dir: &Path, prefix: &str, suffix: &str, keep: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut names: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(prefix) && n.ends_with(suffix))
        })
        .collect();
    names.sort();
    let excess = names.len().saturating_sub(keep);
    for old in &names[..excess] {
        let _ = std::fs::remove_file(old);
    }
}

/// Sends the log to stderr, to the run's log file and to the lines a crash report quotes.
struct Tee {
    file: Option<std::fs::File>,
    /// Bytes the file may still take.
    room: u64,
}

impl Tee {
    /// Writes `buf` to the log file while there is room; the write that runs out of it says
    /// so in the file, and the file takes no more.
    fn write_file(&mut self, buf: &[u8]) {
        let Some(file) = &mut self.file else { return };
        if (buf.len() as u64) <= self.room {
            self.room -= buf.len() as u64;
            let _ = file.write_all(buf);
        } else {
            let _ = file.write_all(b"(This log file is full: later messages are not in it.)\n");
            self.file = None;
        }
    }
}

impl Write for Tee {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        // (The release desktop app has no stderr on Windows: that write fails, which is fine.)
        let _ = std::io::stderr().write_all(buf);
        self.write_file(buf);
        let mut s = state();
        let State {
            recent, partial, ..
        } = &mut *s;
        push_lines(recent, partial, &String::from_utf8_lossy(buf), RECENT_LINES);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        let _ = std::io::stderr().flush();
        if let Some(file) = &mut self.file {
            let _ = file.flush();
        }
        Ok(())
    }
}

/// Adds `text` to the lines kept for crash reports: complete lines go to `recent` (the oldest
/// leave beyond `cap`), an unfinished one waits in `partial`.
fn push_lines(recent: &mut VecDeque<String>, partial: &mut String, text: &str, cap: usize) {
    partial.push_str(text);
    while let Some(end) = partial.find('\n') {
        let line: String = partial.drain(..=end).collect();
        recent.push_back(line.trim_end().to_owned());
        while recent.len() > cap {
            recent.pop_front();
        }
    }
}

/// `t` as UTC date and time: (year, month, day, hour, minute, second).
fn utc(t: SystemTime) -> (i64, u32, u32, u32, u32, u32) {
    let secs = t
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs();
    let (days, rest) = ((secs / 86_400) as i64, (secs % 86_400) as u32);
    // Days since 1970-01-01 to a date (Howard Hinnant's `civil_from_days`).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let mp = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * mp + 2) / 5 + 1) as u32;
    let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    (year, month, day, rest / 3_600, rest % 3_600 / 60, rest % 60)
}

/// `t` as "2026-11-11 20:15:03 UTC".
pub fn time_stamp(t: SystemTime) -> String {
    let (y, mo, d, h, mi, s) = utc(t);
    format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{s:02} UTC")
}

/// `t` as "2026-11-11_20-15-03", for file names (which then sort by time).
fn file_stamp(t: SystemTime) -> String {
    let (y, mo, d, h, mi, s) = utc(t);
    format!("{y:04}-{mo:02}-{d:02}_{h:02}-{mi:02}-{s:02}")
}

/// What a crash report says.
#[derive(Debug, Clone, Default)]
struct Crash {
    time: String,
    thread: String,
    message: String,
    /// `file:line:column` of the panic.
    location: String,
    backtrace: String,
    notes: Vec<(String, String)>,
    log_file: Option<PathBuf>,
    recent: Vec<String>,
}

impl Crash {
    fn text(&self) -> String {
        let mut out = String::new();
        let mut line = |name: &str, value: &str| {
            out.push_str(&format!("{name:<10}{value}\n"));
        };
        line("Program:", &version());
        line("Time:", &self.time);
        line(
            "System:",
            &format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
        );
        for (name, value) in &self.notes {
            line(&format!("{name}:"), value);
        }
        line("Thread:", &self.thread);
        line("Error:", &self.message);
        line("Where:", &self.location);
        if let Some(log) = &self.log_file {
            line("Log:", &log.display().to_string());
        }
        // Frames without names (a build without debug symbols) are resolved from their
        // addresses and this one, a function of the program at a known place in it.
        out.push_str(&format!(
            "\nBacktrace (cadmium_core::diagnostics::init is at {:#x}):\n{}\n",
            init as *const () as usize, self.backtrace
        ));
        out.push_str(&format!("\nLast {} log lines:\n", self.recent.len()));
        for l in &self.recent {
            out.push_str(l);
            out.push('\n');
        }
        out
    }
}

/// Writes `crash` to a new report file in `dir` and returns its path. The oldest reports
/// beyond [`KEEP_REPORTS`] are deleted.
fn write_report(dir: &Path, crash: &Crash, now: SystemTime) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    prune(dir, "crash-", ".txt", KEEP_REPORTS - 1);
    let path = unused_path(dir, &format!("crash-{}", file_stamp(now)), "txt");
    std::fs::write(&path, format!("{REPORT_TITLE}\n\n{}", crash.text()))?;
    Ok(path)
}

/// Shows an error in the system's message box (where nothing better can be shown).
pub fn error_box(title: &str, text: &str) {
    rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title(title)
        .set_description(text)
        .set_buttons(rfd::MessageButtons::Ok)
        .show();
}

/// The first line of every crash report.
pub const REPORT_TITLE: &str = "Cadmium crash report";

/// What ended a run that exited with `code`, when that was a crash: a panic, or an exception
/// the system ended the program for (Windows' status codes). `None` for an ordinary end (0),
/// an error the program reported itself (1: a start that failed, which says why) and an end
/// from outside (Task Manager's "End task" ends a program with 1 too).
pub fn describe_exit(code: i32) -> Option<String> {
    if code == PANIC_EXIT_CODE {
        return Some("an internal error (a panic)".into());
    }
    let status = code as u32;
    if status < 0xC000_0000 {
        return None;
    }
    let what = match status {
        0xC000_0005 => "an access violation (memory that could not be read or written)",
        0xC000_00FD => "a stack overflow",
        0xC000_0409 => {
            "a fatal error the program stopped itself for (out of memory, or a stack overflow)"
        }
        0xC000_0374 => "heap corruption",
        0xC000_001D => "an illegal instruction",
        0xC000_0094 => "a division by zero",
        0xC000_0017 | 0xC000_012D => "running out of memory",
        0xC000_0142 => "a library that failed to start (a missing or broken DLL)",
        0xC000_0135 => "a missing DLL",
        _ => "an exception",
    };
    Some(format!("{what} (exception {status:#010X})"))
}

/// Writes a crash report for a run that ended with `code` without a report of its own (the
/// system ended it: see [`describe_exit`]), from what it told its watcher (`run`: its log
/// file's last lines and its facts), to a new file in `dir`. Returns its path.
pub fn exit_report(
    dir: &Path,
    code: i32,
    run: &Watched,
    now: SystemTime,
) -> std::io::Result<PathBuf> {
    let log = run.log.as_deref();
    let recent = log
        .and_then(|log| std::fs::read(log).ok())
        .map(|bytes| {
            let text = String::from_utf8_lossy(&bytes);
            let lines: Vec<&str> = text.lines().collect();
            let from = lines.len().saturating_sub(RECENT_LINES);
            lines[from..].iter().map(|l| (*l).to_owned()).collect()
        })
        .unwrap_or_default();
    let crash = Crash {
        time: time_stamp(now),
        thread: "main".into(),
        message: format!(
            "Cadmium was ended by the system: {}",
            describe_exit(code).unwrap_or_else(|| format!("exit code {code}"))
        ),
        location: "not known (no backtrace: the program could not run any more)".into(),
        backtrace: "(none: the system ended the program; the log below shows what it was \
                    doing)"
            .into(),
        notes: run.notes.clone(),
        log_file: log.map(Path::to_owned),
        recent,
    };
    write_report(dir, &crash, now)
}

/// A crash report as read back: the whole text and its first lines' facts, by name
/// (`Program`, `Time`, `Error`, `Where`, `Graphics`, ...).
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub text: String,
    pub facts: Vec<(String, String)>,
}

impl Report {
    /// The fact `name` (without its colon), if the report states it.
    pub fn fact(&self, name: &str) -> Option<&str> {
        self.facts
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Reads a crash report's facts from its text: the `Name:  value` lines after its title, up to
/// the first blank line after them.
pub fn parse_report(text: &str) -> Report {
    let mut facts = Vec::new();
    for line in text
        .lines()
        .skip_while(|l| l.trim() == REPORT_TITLE || l.trim().is_empty())
    {
        if line.trim().is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':')
            && !name.contains(' ')
            && !name.is_empty()
        {
            facts.push((name.to_owned(), value.trim().to_owned()));
        }
    }
    Report {
        text: text.to_owned(),
        facts,
    }
}

/// Makes a panic write a crash report (and, with `dialogs`, tell the user where it is when the
/// panic is the application's own thread's, which ends the application).
fn install_panic_hook(dialogs: bool) {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let now = SystemTime::now();
        let thread = std::thread::current();
        let main = thread.name() == Some("main");
        let (dir, crash) = {
            let s = state();
            let crash = Crash {
                time: time_stamp(now),
                thread: thread.name().unwrap_or("a background task").to_owned(),
                message: info.payload_as_str().unwrap_or("(no message)").to_owned(),
                location: info
                    .location()
                    .map_or_else(|| "unknown".to_owned(), |l| l.to_string()),
                // (`{:#}`: every frame with its address, named or not.)
                backtrace: format!("{:#}", std::backtrace::Backtrace::force_capture()),
                notes: s.notes.clone(),
                log_file: s.log_file.clone(),
                recent: s.recent.iter().cloned().collect(),
            };
            (s.dir.clone(), crash)
        };
        // The usual message on stderr, as without the hook.
        default(info);
        let report = dir.and_then(|dir| match write_report(&dir, &crash, now) {
            Ok(path) => Some(path),
            Err(e) => {
                eprintln!("cadmium: no crash report in {}: {e}", dir.display());
                None
            }
        });
        if let Some(path) = &report {
            eprintln!("cadmium: crash report written to {}", path.display());
            // In the log file too (written directly: the logger may be what panicked).
            if let Some(log) = &crash.log_file
                && let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(log)
            {
                let _ = writeln!(
                    f,
                    "PANIC in {} at {}: {}\ncrash report: {}",
                    crash.thread,
                    crash.location,
                    crash.message,
                    path.display()
                );
            }
            tell_watcher(&format!("report {}", path.display()));
            state().last_report = Some(path.clone());
        }
        // Unwatched (a watched run's watcher shows the report itself): the report in a window
        // of its own, a new process (this one is ending, and whatever failed may be its window
        // or its graphics). A message box when that cannot be started.
        if dialogs
            && main
            && let Some(path) = &report
            && let Ok(exe) = std::env::current_exe()
            && std::process::Command::new(exe)
                .arg("--crash-report")
                .arg(path)
                .spawn()
                .is_ok()
        {
            return;
        }
        if dialogs && main {
            let saved = match &report {
                Some(path) => format!("Report saved to:\n{}", path.display()),
                None => format!("{}\n({})", crash.message, crash.location),
            };
            rfd::MessageDialog::new()
                .set_level(rfd::MessageLevel::Error)
                .set_title("Cadmium crashed")
                .set_description(format!(
                    "{saved}\n\nAutosaved work can be recovered at the next start."
                ))
                .set_buttons(rfd::MessageButtons::Ok)
                .show();
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(secs: u64) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_secs(secs)
    }

    #[test]
    fn times_are_written_as_utc_dates() {
        assert_eq!(time_stamp(at(0)), "1970-01-01 00:00:00 UTC");
        assert_eq!(time_stamp(at(951_868_799)), "2000-02-29 23:59:59 UTC");
        assert_eq!(time_stamp(at(1_735_646_400)), "2024-12-31 12:00:00 UTC");
        assert_eq!(time_stamp(at(1_794_428_103)), "2026-11-11 20:15:03 UTC");
        assert_eq!(file_stamp(at(1_794_428_103)), "2026-11-11_20-15-03");
    }

    #[test]
    fn the_last_log_lines_are_kept_whole() {
        let (mut recent, mut partial) = (VecDeque::new(), String::new());
        push_lines(&mut recent, &mut partial, "one\ntw", 3);
        assert_eq!(recent, ["one"]);
        push_lines(&mut recent, &mut partial, "o\r\nthree\nfour\nfi", 3);
        assert_eq!(recent, ["two", "three", "four"], "the oldest line left");
        assert_eq!(partial, "fi");
    }

    #[test]
    fn a_crash_report_states_the_error_where_and_the_log() {
        let dir = tempfile::tempdir().expect("dir");
        let crash = Crash {
            time: time_stamp(at(1_794_428_103)),
            thread: "main".into(),
            message: "index out of bounds: the len is 3 but the index is 7".into(),
            location: "crates/app/src/layers.rs:210:17".into(),
            backtrace: "   0: 0x7ff6 - cadmium::layers::rows".into(),
            notes: vec![(
                "Graphics".into(),
                "NVIDIA GeForce RTX 3060 Ti \u{b7} Vulkan".into(),
            )],
            log_file: Some(dir.path().join("cadmium-2026-11-11_20-00-00.log")),
            recent: vec!["[INFO] Opened demo \u{201c}cube\u{201d}".into()],
        };
        let path = write_report(dir.path(), &crash, at(1_794_428_103)).expect("report");
        assert_eq!(
            path.file_name().and_then(|n| n.to_str()),
            Some("crash-2026-11-11_20-15-03.txt")
        );
        let text = std::fs::read_to_string(&path).expect("read");
        let order = [
            "Cadmium crash report",
            "Program:  Cadmium ",
            "Time:     2026-11-11 20:15:03 UTC",
            "Graphics: NVIDIA GeForce RTX 3060 Ti",
            "Thread:   main",
            "Error:    index out of bounds",
            "Where:    crates",
            "Log:      ",
            "Backtrace (cadmium_core::diagnostics::init is at 0x",
            "cadmium::layers::rows",
            "Last 1 log lines:",
            "Opened demo \u{201c}cube\u{201d}",
        ];
        let mut from = 0;
        for part in order {
            let found = text[from..].find(part);
            assert!(
                found.is_some(),
                "\u{201c}{part}\u{201d} is missing or out of order in:\n{text}"
            );
            from += found.unwrap_or(0) + part.len();
        }
        // A second crash in the same second gets its own file.
        let again = write_report(dir.path(), &crash, at(1_794_428_103)).expect("report");
        assert_ne!(again, path);
    }

    #[test]
    fn crashes_are_told_from_ordinary_ends() {
        // An ordinary end, a start that failed (it says why itself), Task Manager's "End task".
        for code in [0, 1, 2] {
            assert_eq!(describe_exit(code), None, "{code}");
        }
        assert!(
            describe_exit(PANIC_EXIT_CODE)
                .expect("a crash")
                .contains("panic")
        );
        // Windows' status codes arrive as negative numbers.
        let access = describe_exit(0xC000_0005u32 as i32).expect("a crash");
        assert!(
            access.contains("access violation") && access.contains("0xC0000005"),
            "{access}"
        );
        let abort = describe_exit(0xC000_0409u32 as i32).expect("a crash");
        assert!(abort.contains("out of memory"), "{abort}");
        assert!(
            describe_exit(0xC000_00FDu32 as i32)
                .expect("crash")
                .contains("stack overflow")
        );
        assert!(
            describe_exit(0xC0DE_0001u32 as i32)
                .expect("crash")
                .contains("0xC0DE0001")
        );
    }

    #[test]
    fn a_run_the_system_ended_gets_a_report_from_its_log() {
        let dir = tempfile::tempdir().expect("dir");
        let log = dir.path().join("cadmium-2026-11-17_20-00-00.log");
        let lines: Vec<String> = (0..300).map(|k| format!("[INFO] line {k}")).collect();
        std::fs::write(&log, lines.join("\n")).expect("log");
        let run = Watched {
            log: Some(log.clone()),
            report: None,
            notes: vec![(
                "Graphics".into(),
                "NVIDIA GeForce RTX 3060 Ti \u{b7} Vulkan".into(),
            )],
        };
        let path = exit_report(dir.path(), 0xC000_0005u32 as i32, &run, at(1_794_428_103))
            .expect("report");
        let text = std::fs::read_to_string(&path).expect("read");
        let report = parse_report(&text);
        let error = report.fact("Error").expect("the error");
        assert!(error.contains("ended by the system") && error.contains("access violation"));
        assert_eq!(report.fact("Time"), Some("2026-11-11 20:15:03 UTC"));
        assert_eq!(report.fact("Log"), Some(log.display().to_string().as_str()));
        assert!(
            report
                .fact("Where")
                .is_some_and(|w| w.starts_with("not known"))
        );
        // What the run stated about itself: the graphics card above all, for a driver's crash.
        assert_eq!(
            report.fact("Graphics"),
            Some("NVIDIA GeForce RTX 3060 Ti \u{b7} Vulkan")
        );
        // The last lines of the log, the very last included.
        assert!(text.contains("Last 200 log lines:"));
        assert!(text.contains("[INFO] line 299") && !text.contains("[INFO] line 99\n"));
        // Without a log: still a report.
        let bare = exit_report(
            dir.path(),
            PANIC_EXIT_CODE,
            &Watched::default(),
            at(1_794_428_200),
        )
        .expect("report");
        let bare = parse_report(&std::fs::read_to_string(&bare).expect("read"));
        assert!(bare.fact("Log").is_none() && bare.fact("Error").is_some());
    }

    #[test]
    fn reports_are_read_back_and_watchers_told_where_things_are() {
        let dir = tempfile::tempdir().expect("dir");
        let crash = Crash {
            time: time_stamp(at(1_794_428_103)),
            thread: "main".into(),
            message: "attempt to divide by zero".into(),
            location: "crates/core/src/tools.rs:12:5".into(),
            backtrace: "   0: cadmium::tools".into(),
            notes: vec![(
                "Graphics".into(),
                "NVIDIA GeForce RTX 3060 Ti \u{b7} Vulkan".into(),
            )],
            log_file: None,
            recent: vec!["Program: not a fact (after the backtrace)".into()],
        };
        let path = write_report(dir.path(), &crash, at(1_794_428_103)).expect("report");
        let report = parse_report(&std::fs::read_to_string(&path).expect("read"));
        assert_eq!(report.fact("Error"), Some("attempt to divide by zero"));
        // The location keeps its own colons.
        assert_eq!(report.fact("Where"), Some("crates/core/src/tools.rs:12:5"));
        assert_eq!(
            report.fact("Graphics"),
            Some("NVIDIA GeForce RTX 3060 Ti \u{b7} Vulkan")
        );
        assert!(
            report
                .fact("Program")
                .is_some_and(|p| p.starts_with("Cadmium"))
        );
        assert_eq!(
            report.facts.iter().filter(|(n, _)| n == "Program").count(),
            1
        );
        assert!(report.text.contains("cadmium::tools"));
        // The watch file: the last of each kind of line counts; anything else is ignored.
        let run = read_watch_file(concat!(
            "log C:/logs/cadmium-1.log\n",
            "note Graphics=GPU \u{b7} Vulkan\n",
            "noise\n",
            "note Project=a = b\n",
            "report C:/logs/crash 2.txt\n",
            "note Graphics=Another GPU\n",
        ));
        assert_eq!(run.log, Some(PathBuf::from("C:/logs/cadmium-1.log")));
        assert_eq!(run.report, Some(PathBuf::from("C:/logs/crash 2.txt")));
        assert_eq!(
            run.notes,
            [
                ("Graphics".to_owned(), "Another GPU".to_owned()),
                ("Project".to_owned(), "a = b".to_owned())
            ]
        );
        assert_eq!(read_watch_file(""), Watched::default());
    }

    #[test]
    fn old_logs_are_deleted_and_nothing_else() {
        let dir = tempfile::tempdir().expect("dir");
        for day in 1..=14 {
            let name = format!("cadmium-2026-11-{day:02}_10-00-00.log");
            std::fs::write(dir.path().join(name), "log").expect("write");
        }
        std::fs::write(dir.path().join("notes.txt"), "mine").expect("write");
        std::fs::write(dir.path().join("crash-2026-11-01_10-00-00.txt"), "c").expect("write");
        let (_, path) = open_log(dir.path(), at(1_794_428_103)).expect("log");
        let mut logs: Vec<String> = std::fs::read_dir(dir.path())
            .expect("dir")
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter(|n| n.ends_with(".log"))
            .collect();
        logs.sort();
        assert_eq!(
            logs.len(),
            KEEP_LOGS,
            "this run's and the nine newest before it"
        );
        assert_eq!(logs[0], "cadmium-2026-11-06_10-00-00.log");
        assert_eq!(
            path.file_name().and_then(|n| n.to_str()),
            Some("cadmium-2026-11-11_20-15-03.log")
        );
        assert!(dir.path().join("notes.txt").exists());
        assert!(dir.path().join("crash-2026-11-01_10-00-00.txt").exists());
    }

    #[test]
    fn a_log_file_stops_at_its_limit_and_says_so() {
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("run.log");
        let mut tee = Tee {
            file: Some(std::fs::File::create(&path).expect("file")),
            room: 20,
        };
        tee.write_file(b"0123456789\n");
        tee.write_file(b"abcdefgh\n");
        tee.write_file(b"one line too many\n");
        tee.write_file(b"and another\n");
        drop(tee);
        assert_eq!(
            std::fs::read_to_string(&path).expect("read"),
            "0123456789\nabcdefgh\n(This log file is full: later messages are not in it.)\n"
        );
    }

    #[test]
    fn notes_replace_their_earlier_value() {
        note("Test note", "first");
        note("Test note", "second");
        let s = state();
        let values: Vec<&str> = s
            .notes
            .iter()
            .filter(|(n, _)| n == "Test note")
            .map(|(_, v)| v.as_str())
            .collect();
        assert_eq!(values, ["second"]);
    }
}
