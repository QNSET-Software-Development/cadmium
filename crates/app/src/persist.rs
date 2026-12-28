//! Settings saved between sessions, as JSON in Cadmium's storage folder. Those saved under the
//! application's former name (Firefly) are copied over on the first run
//! (`cadmium_core::carry_over_data`); without them the first run carries over the settings of
//! the first, egui application (its `app.ron`, under the Firefly or the older Dragonfly name).
//! Those files are only read, never changed.

use cadmium_core::settings::Settings;
use std::collections::HashMap;
use std::path::PathBuf;

/// The settings file of this run, when it was given one of its own (`--settings-file`).
static OWN_FILE: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// This run reads its settings from `file` and saves them there, not in Cadmium's storage
/// folder (a scripted run that checks what is kept between sessions, without touching the
/// user's own settings).
pub fn use_file(file: PathBuf) {
    let _ = OWN_FILE.set(file);
}

fn path() -> Option<PathBuf> {
    OWN_FILE.get().cloned().or_else(|| {
        cadmium_core::storage_dir(cadmium_core::APP_NAME).map(|d| d.join("settings.json"))
    })
}

/// Where the images of the user's materials are kept: next to the settings.
pub fn library_images() -> cadmium_core::user_library::ImageStore {
    path()
        .and_then(|p| Some(p.parent()?.join("library")))
        .map(cadmium_core::user_library::ImageStore::in_folder)
        .unwrap_or_default()
}

/// Where the user's environments are kept: next to the settings.
pub fn environments() -> cadmium_core::lighting::EnvironmentStore {
    path()
        .and_then(|p| Some(p.parent()?.join("environments")))
        .map(cadmium_core::lighting::EnvironmentStore::in_folder)
        .unwrap_or_default()
}

/// Where plugins are kept: next to the settings.
pub fn plugins() -> Option<cadmium_core::plugins::Folders> {
    let path = path()?;
    Some(cadmium_core::plugins::Folders::in_storage(path.parent()?))
}

/// The saved settings; on the first run, the earlier application's; otherwise the defaults.
/// With them, something to tell the user when the saved settings could not be read.
pub fn load() -> (Settings, Option<String>) {
    let (mut settings, notice) = match path() {
        Some(path) if path.exists() => read(&path),
        // (A run with a settings file of its own starts from the defaults, not from an
        // earlier application's settings.)
        _ if OWN_FILE.get().is_some() => Default::default(),
        _ => (carried_over().unwrap_or_default(), None),
    };
    settings.layout.normalize();
    (settings, notice)
}

/// Reads the settings file at `path`. A file that cannot be read as settings is set aside
/// (copied next to itself as `settings.unreadable.json`) before the defaults take its place: it
/// holds the user's presets, smart materials and shortcuts, and the next save would otherwise
/// overwrite them for good.
fn read(path: &std::path::Path) -> (Settings, Option<String>) {
    let error = match std::fs::read_to_string(path) {
        Ok(text) => match serde_json::from_str(&text) {
            Ok(settings) => return (settings, None),
            Err(e) => e.to_string(),
        },
        Err(e) => e.to_string(),
    };
    log::warn!("unreadable settings in {}: {error}", path.display());
    let aside = path.with_file_name("settings.unreadable.json");
    let notice = match std::fs::copy(path, &aside) {
        Ok(_) => format!(
            "Could not read the settings ({error}). Using defaults; the old file is kept as {}.",
            aside.display()
        ),
        Err(_) => format!("Could not read the settings ({error}). Using defaults."),
    };
    (Settings::default(), Some(notice))
}

/// The settings the egui application saved, if any.
fn carried_over() -> Option<Settings> {
    ["Firefly", "Dragonfly"].iter().find_map(|app| {
        let file = cadmium_core::storage_dir(app)?.join("app.ron");
        let text = std::fs::read_to_string(&file).ok()?;
        let settings = from_eframe_storage(&text);
        match &settings {
            Some(_) => log::info!("carried settings over from {}", file.display()),
            None => log::warn!("could not read the settings in {}", file.display()),
        }
        settings
    })
}

/// Settings from an eframe storage file: a RON map from keys to RON-encoded values.
fn from_eframe_storage(text: &str) -> Option<Settings> {
    let map: HashMap<String, String> = ron::from_str(text).ok()?;
    ["firefly.settings", "dragonfly.settings"]
        .iter()
        .find_map(|key| map.get(*key))
        .and_then(|value| match ron::from_str::<Settings>(value) {
            Ok(s) => Some(s),
            Err(e) => {
                log::warn!("old settings: {e}");
                None
            }
        })
}

/// Saves the settings (written to a temporary file first, so a crash never leaves half a file).
pub fn save(settings: &Settings) {
    if let Some(path) = path() {
        save_to(settings, &path);
    }
}

fn save_to(settings: &Settings, path: &std::path::Path) {
    let write = || -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let text = serde_json::to_string_pretty(settings).map_err(std::io::Error::other)?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, path)
    };
    if let Err(e) = write() {
        log::warn!("could not save settings to {}: {e}", path.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadmium_core::keymap::{Action, Binding, Key};

    #[test]
    fn unreadable_settings_are_set_aside_not_overwritten() {
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("settings.json");
        // Saved settings come back as they were.
        let saved = Settings {
            exposure: 2.5,
            ..Default::default()
        };
        save_to(&saved, &path);
        assert_eq!(read(&path), (saved, None));
        // A damaged file: defaults, a notice, and the file kept beside the new one.
        std::fs::write(&path, "{ \"exposure\": 2.5, \"recent\": [").expect("write");
        let (settings, notice) = read(&path);
        assert_eq!(settings, Settings::default());
        let notice = notice.expect("the user is told");
        assert!(notice.contains("settings.unreadable.json"), "{notice}");
        save_to(&settings, &path);
        let kept = std::fs::read_to_string(dir.path().join("settings.unreadable.json"));
        assert_eq!(kept.expect("kept"), "{ \"exposure\": 2.5, \"recent\": [");
    }

    #[test]
    fn egui_settings_carry_over() {
        let mut old = Settings {
            exposure: 1.7,
            recent: vec!["C:/work/crate.cdproj".into()],
            ..Default::default()
        };
        old.keymap
            .assign(Action::Save, 0, Binding::new(true, false, true, Key::D));
        let value = ron::to_string(&old).expect("ron");
        // As eframe stores it, with an entry of another kind and a field from an older version.
        let value = value.replacen('(', "(pressure_size:true,", 1);
        let map = HashMap::from([
            ("window".to_owned(), "(maximized:true)".to_owned()),
            ("dragonfly.settings".to_owned(), value),
        ]);
        let text = ron::to_string(&map).expect("map");
        let back = from_eframe_storage(&text).expect("settings");
        assert_eq!(back.exposure, 1.7);
        assert_eq!(back.recent, old.recent);
        assert_eq!(back.keymap, old.keymap);
        assert!(from_eframe_storage("not ron").is_none());
    }

    /// Reads a real egui settings file when `CADMIUM_EGUI_SETTINGS` names one.
    #[test]
    fn real_egui_settings_parse() {
        let Some(file) = std::env::var_os("CADMIUM_EGUI_SETTINGS") else {
            return;
        };
        let text = std::fs::read_to_string(file).expect("read");
        let s = from_eframe_storage(&text).expect("settings");
        assert!(!s.keymap.bindings(Action::Save).is_empty());
    }
}
