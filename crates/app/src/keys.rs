//! Keyboard input: egui keys as Cadmium's toolkit-independent keys. Both name their keys the
//! same way (`ArrowDown`, `Num0`, `OpenBracket`, `F1`, ...), so they map by name.

use cadmium_core::keymap::{Key, Modifiers};
use std::sync::OnceLock;

fn table() -> &'static [(egui::Key, Key)] {
    static TABLE: OnceLock<Vec<(egui::Key, Key)>> = OnceLock::new();
    TABLE.get_or_init(|| {
        egui::Key::ALL
            .iter()
            .filter_map(|&e| {
                let name = format!("{e:?}");
                Key::ALL
                    .iter()
                    .find(|k| format!("{k:?}") == name)
                    .map(|&k| (e, k))
            })
            .collect()
    })
}

/// The Cadmium key of an egui key, if shortcuts can use it.
pub fn key_of(key: egui::Key) -> Option<Key> {
    table().iter().find(|(e, _)| *e == key).map(|(_, k)| *k)
}

/// The egui key of a Cadmium key (for injected events in UI scripts).
pub fn egui_key(key: Key) -> Option<egui::Key> {
    table().iter().find(|(_, k)| *k == key).map(|(e, _)| *e)
}

/// Cadmium's modifiers for egui's (`command` is Cmd on macOS, Ctrl elsewhere).
pub fn modifiers_of(m: egui::Modifiers) -> Modifiers {
    Modifiers {
        command: m.command,
        shift: m.shift,
        alt: m.alt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_shortcut_key_has_an_egui_key() {
        for &k in Key::ALL {
            let e = egui_key(k).unwrap_or_else(|| panic!("{k:?} has no egui key"));
            assert_eq!(key_of(e), Some(k));
        }
        assert_eq!(key_of(egui::Key::S), Some(Key::S));
        assert_eq!(key_of(egui::Key::Num0), Some(Key::Num0));
        assert_eq!(key_of(egui::Key::OpenBracket), Some(Key::OpenBracket));
        let m = modifiers_of(egui::Modifiers::COMMAND);
        assert!(m.command && !m.shift && !m.alt);
    }
}
