//! The headless command-line modes, shared by the desktop app (`cadmium`) and its console build
//! (`cadmium-cli`, which can print to the terminal it runs in; the release desktop app has no
//! console on Windows).
//!
//! * `--snapshot out.png [target] [--demo-stroke] [--mode lit|basecolor|roughness|normal|uv]`:
//!   renders the target headless to a PNG
//! * `--serve`: a headless session answering JSON commands on stdin (one per line, see
//!   [`crate::script`])
//! * `--plugin ...`: for the authors of plugins (see [`crate::plugins::authors`])

use cadmium_renderer::ViewMode;

/// How to run the headless modes.
pub const USAGE: &str = "usage:
  cadmium-cli --snapshot out.png [mesh | project.cdproj | fixture:<name>] [--demo-stroke]
              [--mode lit|basecolor|roughness|normal|uv]
  cadmium-cli --serve      (JSON commands on stdin, one per line)
  cadmium-cli --plugin new | check | test | pack | reference      (for authors of plugins)
  cadmium-cli --version";

/// Whether `args` (the arguments after the program name) ask for a headless mode.
pub fn is_headless(args: &[String]) -> bool {
    matches!(
        args.first().map(String::as_str),
        Some("--snapshot" | "--serve" | "--plugin" | "--version" | "--help" | "-h")
    )
}

/// How the headless modes report: the log on stderr only (whoever runs them has it), crash
/// reports in the logs folder (or `CADMIUM_LOG_DIR`), never a message box.
pub fn diagnostics() -> crate::diagnostics::Options {
    crate::diagnostics::Options {
        dir: std::env::var_os("CADMIUM_LOG_DIR")
            .map(std::path::PathBuf::from)
            .or_else(crate::diagnostics::default_dir),
        log_file: false,
        dialogs: false,
    }
}

/// Runs the headless mode `args` asks for (the arguments after the program name) and returns its
/// exit code, or `None` when `args` is not a headless mode (the desktop app then opens).
pub fn run(args: &[String]) -> Option<i32> {
    match args.first().map(String::as_str) {
        Some("--snapshot") => Some(snapshot(&args[1..])),
        Some("--serve") => Some(serve()),
        Some("--plugin") => Some(crate::plugins::authors::run(&args[1..])),
        Some("--version") => {
            println!("{}", crate::diagnostics::version());
            Some(0)
        }
        Some("--help" | "-h") => {
            println!("{USAGE}");
            Some(0)
        }
        _ => None,
    }
}

fn snapshot(args: &[String]) -> i32 {
    let Some(out) = args.first() else {
        eprintln!("{USAGE}");
        return 2;
    };
    let target = args
        .get(1)
        .filter(|a| !a.starts_with("--"))
        .map(String::as_str);
    let mode = match args
        .iter()
        .position(|a| a == "--mode")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
    {
        Some("basecolor") => ViewMode::BaseColor,
        Some("roughness") => ViewMode::Roughness,
        Some("normal") => ViewMode::Normal,
        Some("uv") => ViewMode::UvChecker,
        None | Some("lit") => ViewMode::Lit,
        Some(other) => {
            eprintln!("unknown --mode \u{201c}{other}\u{201d}\n{USAGE}");
            return 2;
        }
    };
    match crate::snapshot::run(
        std::path::Path::new(out),
        target,
        args.iter().any(|a| a == "--demo-stroke"),
        mode,
    ) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("snapshot failed: {e}");
            1
        }
    }
}

/// Answers script commands on stdin until it closes or `quit` arrives. Logging goes to stderr;
/// stdout carries only replies. `CADMIUM_NO_GPU` (set to anything but `0`) keeps the session on
/// the CPU even when a graphics card is present.
fn serve() -> i32 {
    let cpu_only = std::env::var_os("CADMIUM_NO_GPU").is_some_and(|v| v != "0" && !v.is_empty());
    let gpu = if cpu_only {
        None
    } else {
        cadmium_gpu::headless_device().map(|(_, device, queue)| (device, queue))
    };
    let mut server = crate::script::ScriptServer::new(gpu);
    let stdin = std::io::stdin();
    match server.serve(stdin.lock(), std::io::stdout().lock()) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("cadmium --serve: {e}");
            1
        }
    }
}

/// Shows a startup error where the user can see it: a message box (the release desktop app has
/// no console), the log and stderr.
pub fn report_startup_error(error: &str) {
    log::error!("could not start: {error}");
    if !cfg!(debug_assertions) {
        let log = match crate::diagnostics::log_file() {
            Some(path) => format!("\n\nThe log of this start is in:\n{}", path.display()),
            None => String::new(),
        };
        rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("Cadmium could not start")
            .set_description(format!("{error}{log}"))
            .set_buttons(rfd::MessageButtons::Ok)
            .show();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_headless_modes_are_taken() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(run(&args(&["model.glb"])), None);
        assert_eq!(run(&args(&[])), None);
        assert_eq!(run(&args(&["--version"])), Some(0));
        // Usage errors exit with 2 before touching the GPU.
        assert_eq!(run(&args(&["--snapshot"])), Some(2));
        assert_eq!(
            run(&args(&["--snapshot", "x.png", "--mode", "sepia"])),
            Some(2)
        );
    }
}
