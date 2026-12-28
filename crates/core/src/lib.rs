//! Cadmium without its user interface: the open workspace and its edits, painting tools,
//! background jobs, autosave and recovery, settings and keyboard shortcuts, and the viewport's
//! input handling. The desktop shells and scripting drive a [`Session`].

pub mod baking;
pub mod brush_library;
pub mod brushes;
pub mod by_hand;
pub mod cage_view;
pub mod cameras;
pub mod channels;
pub mod cli;
pub mod colors;
pub mod decals;
pub mod diagnostics;
pub mod dialog;
pub mod display;
pub mod enlarge;
pub mod export;
pub mod files;
pub mod flatten;
pub mod geometry;
pub mod gizmo;
pub mod graph_preview;
pub mod graphs;
pub mod keymap;
pub mod layer_ops;
pub(crate) mod layered;
#[cfg(test)]
mod layered_tests;
pub mod layers;
pub mod layout;
pub mod library;
pub mod lighting;
pub mod making;
pub mod material_preview;
pub mod materials;
pub mod memory;
pub mod mesh_maps;
pub mod names;
pub mod particles;
pub mod parts;
pub mod paths;
pub mod picture;
pub mod pictures;
pub mod plugins;
pub mod presets;
pub mod quick_mask;
pub mod recovery;
pub mod script;
pub mod session;
pub mod settings;
pub mod shape;
pub mod shelf;
pub mod skew;
pub mod smoothing;
pub mod snapshot;
pub mod tiles;
pub mod tools;
pub mod tracing;
pub mod units;
pub mod user_library;
pub mod uv_layout;
pub mod uv_view;
pub mod uvs;
pub mod viewport;
/// Numbers in messages.
pub use cadmium_mesh::words;
pub mod workspace;

pub use session::Session;

use std::path::PathBuf;

/// The application name, used for the storage folder.
pub const APP_NAME: &str = "Cadmium";

/// The application's former names, newest first: Firefly until 17 November 2026, Dragonfly
/// before 28 October 2026.
pub const FORMER_NAMES: [&str; 2] = ["Firefly", "Dragonfly"];

/// On the first run under the current name, copies the settings and the autosaves the
/// application kept under its former name into the current storage folder, so that nothing is
/// lost with the name. The old folder is left as it was. Returns what was copied, for the log;
/// `None` when there was nothing to do (the current folder exists, or no former one does).
pub fn carry_over_data() -> Option<String> {
    let now = storage_dir(APP_NAME)?;
    let before = FORMER_NAMES
        .iter()
        .filter_map(|name| storage_dir(name))
        .find(|d| d.join("settings.json").is_file() || d.join("recovery").is_dir())?;
    carry_over_from(&before, &now).ok().flatten()
}

/// [`carry_over_data`] between two folders: copies `settings.json` and the `recovery` folder's
/// files from `before` into `now`, when `now` does not exist yet.
pub fn carry_over_from(
    before: &std::path::Path,
    now: &std::path::Path,
) -> std::io::Result<Option<String>> {
    if now.exists() || !before.is_dir() {
        return Ok(None);
    }
    std::fs::create_dir_all(now)?;
    let mut copied = Vec::new();
    let settings = before.join("settings.json");
    if settings.is_file() {
        std::fs::copy(&settings, now.join("settings.json"))?;
        copied.push("the settings".to_owned());
    }
    let recovery = before.join("recovery");
    if recovery.is_dir() {
        std::fs::create_dir_all(now.join("recovery"))?;
        let mut files = 0;
        for entry in std::fs::read_dir(&recovery)? {
            let path = entry?.path();
            if let (true, Some(name)) = (path.is_file(), path.file_name()) {
                std::fs::copy(&path, now.join("recovery").join(name))?;
                files += 1;
            }
        }
        if files > 0 {
            copied.push(words::counted(files, "autosave file"));
        }
    }
    Ok(Some(if copied.is_empty() {
        format!("Started a new storage folder at {}.", now.display())
    } else {
        format!(
            "Carried {} over from {} to {}.",
            copied.join(" and "),
            before.display(),
            now.display()
        )
    }))
}

/// The folder Cadmium keeps its settings and recovery files in for application `app` (the
/// same folder earlier versions used): `%APPDATA%\<app>\data` on Windows,
/// `~/Library/Application Support/<app>` on macOS and `$XDG_DATA_HOME/<app>` (or
/// `~/.local/share/<app>`) elsewhere.
pub fn storage_dir(app: &str) -> Option<PathBuf> {
    let var = |name| std::env::var_os(name).map(PathBuf::from);
    if cfg!(windows) {
        var("APPDATA").map(|p| p.join(app).join("data"))
    } else if cfg!(target_os = "macos") {
        std::env::home_dir().map(|p| {
            p.join("Library")
                .join("Application Support")
                .join(app.replace(|c: char| c.is_ascii_whitespace(), "-"))
        })
    } else {
        var("XDG_DATA_HOME")
            .filter(|p| p.is_absolute())
            .or_else(|| std::env::home_dir().map(|p| p.join(".local").join("share")))
            .map(|p| {
                p.join(
                    app.to_lowercase()
                        .replace(|c: char| c.is_ascii_whitespace(), ""),
                )
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_run_under_a_new_name_copies_settings_and_autosaves() {
        let root = tempfile::tempdir().expect("dir");
        let before = root.path().join("Firefly").join("data");
        let now = root.path().join("Cadmium").join("data");
        std::fs::create_dir_all(before.join("recovery")).expect("dirs");
        std::fs::write(before.join("settings.json"), "{\"exposure\": 2.0}").expect("settings");
        std::fs::write(
            before.join("recovery").join("s1-crate-0.ffproj"),
            b"autosave",
        )
        .expect("a");
        std::fs::write(before.join("recovery").join("s1-crate-0.json"), b"{}").expect("note");
        std::fs::write(before.join("firefly-2026-11-11.log"), "old log").expect("log");
        let note = carry_over_from(&before, &now)
            .expect("copied")
            .expect("a note");
        assert!(
            note.contains("the settings") && note.contains("2 autosave"),
            "{note}"
        );
        let read = |p: &std::path::Path| std::fs::read(p).expect("read");
        assert_eq!(read(&now.join("settings.json")), b"{\"exposure\": 2.0}");
        assert_eq!(
            read(&now.join("recovery").join("s1-crate-0.ffproj")),
            b"autosave"
        );
        // Logs stay where they were; the old folder is left as it was.
        assert!(!now.join("firefly-2026-11-11.log").exists());
        assert!(before.join("settings.json").is_file());
        assert!(before.join("recovery").join("s1-crate-0.ffproj").is_file());
        // Once the new folder exists, nothing is copied again (its settings are its own).
        std::fs::write(now.join("settings.json"), "{}").expect("write");
        assert_eq!(carry_over_from(&before, &now).expect("ok"), None);
        assert_eq!(read(&now.join("settings.json")), b"{}");
        // Nothing to carry over: nothing done.
        let fresh = root.path().join("Fresh");
        assert_eq!(
            carry_over_from(&root.path().join("None"), &fresh).expect("ok"),
            None
        );
        assert!(!fresh.exists());
    }
}
