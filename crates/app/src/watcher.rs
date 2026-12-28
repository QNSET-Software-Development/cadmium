//! The watcher: the desktop application starts itself again, as a child it waits for, and when
//! that child ends with a crash shows the crash report (`crash_window.rs`).
//!
//! A panic writes its own report (`cadmium_core::diagnostics`). Other crashes (an access
//! violation in a graphics driver, running out of memory, a stack overflow) end the process
//! before any of its code can run: only a process outside it can tell. The watcher writes
//! their report from the run's log, so every crash ends with the same window. An ordinary end,
//! a start that failed (it reports why itself) and an end from Task Manager show nothing.

use cadmium_core::diagnostics;
use std::path::PathBuf;
use std::time::SystemTime;

/// Arguments that are the watcher's, not the run's: alone, and with a value.
const OWN_FLAGS: [&str; 2] = ["--watch", "--no-watch"];
const OWN_VALUES: [&str; 1] = ["--crash-ui-script"];

/// The arguments the watched run (and a restart) gets: `args` without the watcher's own.
pub fn run_arguments(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if OWN_VALUES.contains(&a.as_str()) {
            it.next();
        } else if !OWN_FLAGS.contains(&a.as_str()) {
            out.push(a.clone());
        }
    }
    out
}

/// The value after `flag` in `args`, if it is there.
pub fn value_of(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

/// Runs the application watched: starts it (with `args`) and waits for it; after a crash,
/// shows its report. Returns the run's exit code, or `None` when the run could not be started
/// (the caller then runs the application itself, unwatched).
pub fn run(args: &[String], at: Option<[f32; 2]>) -> Option<i32> {
    let exe = std::env::current_exe().ok()?;
    let watch_file = std::env::temp_dir().join(format!(
        "cadmium-watch-{}-{}.txt",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let run_args = run_arguments(args);
    let mut child = std::process::Command::new(exe)
        .args(&run_args)
        .env(diagnostics::WATCHED_ENV, "1")
        .env(diagnostics::WATCH_FILE_ENV, &watch_file)
        .spawn()
        .map_err(|e| log::error!("could not start the watched run: {e}"))
        .ok()?;
    let status = match child.wait() {
        Ok(status) => status,
        Err(e) => {
            log::error!("lost the watched run: {e}");
            return Some(1);
        }
    };
    let code = status.code().unwrap_or(1);
    let told = std::fs::read_to_string(&watch_file).unwrap_or_default();
    let _ = std::fs::remove_file(&watch_file);
    let Some(what) = diagnostics::describe_exit(code) else {
        return Some(code);
    };
    log::error!("the run ended with {what}");
    let ran = diagnostics::read_watch_file(&told);
    let log_file = ran.log.clone();
    // A panic wrote its report; anything else gets one from the run's log.
    let report = ran.report.clone().filter(|p| p.is_file()).or_else(|| {
        let dir = diagnostics::dir()?;
        diagnostics::exit_report(&dir, code, &ran, SystemTime::now())
            .map_err(|e| log::error!("no crash report in {}: {e}", dir.display()))
            .ok()
    });
    let script = value_of(args, "--crash-ui-script");
    match report {
        Some(path) => crate::crash_window::show(
            &path,
            crate::crash_window::Options {
                restart: run_args,
                script,
                at,
            },
        ),
        // (Nowhere to write a report: a scripted run without a log folder says so in its log.)
        None if script.is_none() && !args.iter().any(|a| a == "--ui-script") => {
            diagnostics::error_box(
                "Cadmium crashed",
                &format!(
                    "Cause: {what}.\n\nNo crash report could be written.{}",
                    log_file.map_or(String::new(), |l| format!(" Log:\n{}", l.display()))
                ),
            );
        }
        None => {}
    }
    Some(code)
}

/// The log folder a desktop run uses: `CADMIUM_LOG_DIR`, or (not in a scripted run) the
/// storage folder's `logs`.
pub fn log_dir(scripted: bool) -> Option<PathBuf> {
    std::env::var_os("CADMIUM_LOG_DIR")
        .map(PathBuf::from)
        .or_else(|| (!scripted).then(diagnostics::default_dir).flatten())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_run_gets_its_arguments_without_the_watchers() {
        let args: Vec<String> = [
            "--watch",
            "--ui-script",
            "t.txt",
            "--crash-ui-script",
            "c.txt",
            "--window-rect",
            "1,2,3,4",
            "--no-watch",
            "crate.cdproj",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(
            run_arguments(&args),
            [
                "--ui-script",
                "t.txt",
                "--window-rect",
                "1,2,3,4",
                "crate.cdproj"
            ]
        );
        assert_eq!(
            value_of(&args, "--crash-ui-script").as_deref(),
            Some("c.txt")
        );
        assert_eq!(value_of(&args, "--window-rect").as_deref(), Some("1,2,3,4"));
        assert_eq!(value_of(&args, "--nothing"), None);
        // A flag at the end without its value.
        assert_eq!(
            value_of(&["--crash-report".to_owned()], "--crash-report"),
            None
        );
    }
}
