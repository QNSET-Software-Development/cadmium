//! The rows in which settings are kept by a name and chosen again: at the top of the windows for the
//! light and the effects, and of the baking panel.

use crate::form::Form;
use cadmium_core::presets::PresetKind;
use cadmium_core::session::Session;

pub fn build(f: &mut Form, s: &Session, kind: PresetKind) {
    let all = s.presets(kind);
    let mut names = all.names.clone();
    if all.current.is_none() {
        names.push("Custom".to_owned());
    }
    let last = names.len() - 1;
    f.dropdown("preset", "Preset", names, all.current.unwrap_or(last));
    match all.current {
        Some(k) if k >= all.built_in => {
            f.text("preset-name", "Name", &all.names[k]);
            f.buttons("preset-delete", &["Delete preset"], false);
        }
        Some(_) => {}
        None => {
            let update = all
                .changed
                .as_ref()
                .map(|n| format!("Update \u{201c}{n}\u{201d}"));
            let mut buttons = vec!["Save preset"];
            buttons.extend(update.as_deref());
            f.buttons("preset-save", &buttons, false);
        }
    }
}

/// Whether `id` was one of these rows (then it is done).
pub fn act(s: &mut Session, kind: PresetKind, id: &str, i: i32) -> bool {
    let all = s.presets(kind);
    match id {
        "preset" => {
            let k = usize::try_from(i).unwrap_or(usize::MAX);
            if k < all.names.len() {
                s.use_preset(kind, k);
            }
        }
        "preset-save" => {
            let into = all.changed.filter(|_| i == 1);
            s.save_preset(kind, into.as_deref());
        }
        "preset-delete" => {
            if let Some(k) = all.current {
                s.delete_preset(kind, k);
            }
        }
        _ => return false,
    }
    true
}

pub fn text(s: &mut Session, kind: PresetKind, id: &str, text: &str) -> bool {
    if id != "preset-name" {
        return false;
    }
    if let Some(k) = s.presets(kind).current {
        s.rename_preset(kind, k, text);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_preset_is_saved_named_chosen_and_deleted() {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        let kind = PresetKind::Effects;
        let form = |s: &Session| {
            let mut f = Form::default();
            build(&mut f, s, kind);
            f
        };
        let has = |s: &Session, id: &str| form(s).rows.iter().any(|r| r.id == id);
        assert!(!has(&s, "preset-save"), "it is as one that is there");
        s.settings.effects.on = !s.settings.effects.on;
        s.settings.effects.grain.strength = 0.77;
        assert!(has(&s, "preset-save") && !has(&s, "preset-name"));
        assert!(act(&mut s, kind, "preset-save", 0));
        assert!(has(&s, "preset-name"));
        assert!(text(&mut s, kind, "preset-name", "Dusty"));
        assert!(act(&mut s, kind, "preset", 0));
        assert!(s.settings.effects.grain.strength != 0.77);
        let k = form(&s).rows[0].options.iter().position(|n| n == "Dusty");
        assert!(act(&mut s, kind, "preset", k.expect("listed") as i32));
        assert_eq!(s.settings.effects.grain.strength, 0.77);
        // Changed, it can be kept in the same one.
        s.settings.effects.grain.strength = 0.5;
        let f = form(&s);
        let row = f
            .rows
            .iter()
            .find(|r| r.id == "preset-save")
            .expect("there");
        assert_eq!(row.options, ["Save preset", "Update \u{201c}Dusty\u{201d}"]);
        act(&mut s, kind, "preset-save", 1);
        assert_eq!(s.settings.effect_presets.own.len(), 1);
        act(&mut s, kind, "preset-delete", 0);
        assert!(s.settings.effect_presets.own.is_empty());
        assert!(!act(&mut s, kind, "bloom", 0));
    }
}
