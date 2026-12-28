//! Built-in things by the names they had. Until the end of 2026 some were spelled the British way
//! ("Aluminium"): scripts, plugins and settings may still call them that.

use serde::{Deserialize, Deserializer};

/// What they were called, and what they are called now.
const RENAMED: [(&str, &str); 15] = [
    // Materials, brushes and textures.
    ("Aluminium", "Aluminum"),
    ("Spun Aluminium", "Spun Aluminum"),
    ("Galvanised Steel", "Galvanized Steel"),
    ("Carbon Fibre", "Carbon Fiber"),
    ("Carbon fibre", "Carbon fiber"),
    ("Watercolour", "Watercolor"),
    // Graphs, and a value of one.
    ("Two Colours", "Two Colors"),
    ("Uneven Colour", "Uneven Color"),
    ("Gloss from Colour", "Gloss from Color"),
    ("Moss on Colour", "Moss on Color"),
    ("Fibre", "Fiber"),
    // Choices of a script.
    ("Colour", "Color"),
    ("Grey", "Gray"),
    ("Centre", "Center"),
    // A group of the shelves.
    ("Favourites", "Favorites"),
];

/// What the built-in thing once called `name` is called now (in any case, with spaces, `_` or `-`
/// between the words); any other name as it is.
pub fn current(name: &str) -> &str {
    let plain = |n: &str| n.trim().to_lowercase().replace(['_', '-'], " ");
    let wanted = plain(name);
    RENAMED
        .iter()
        .find(|(old, _)| plain(old) == wanted)
        .map_or(name, |(_, now)| now)
}

/// A name the settings keep, as the thing is called now. (What is the user's own has "mine/" or
/// "my mask/" before its name, and stays.)
fn kept(key: String) -> String {
    let (of, name) = match key.strip_prefix("graph/") {
        Some(name) => ("graph/", name),
        None => ("", key.as_str()),
    };
    match RENAMED.iter().find(|(old, _)| *old == name) {
        Some((_, now)) => format!("{of}{now}"),
        None => key,
    }
}

/// Reads the name of something built in from the settings.
pub(crate) fn read<'de, D: Deserializer<'de>>(from: D) -> Result<String, D::Error> {
    String::deserialize(from).map(kept)
}

/// Reads names from the settings.
pub(crate) fn read_all<'de, D: Deserializer<'de>>(from: D) -> Result<Vec<String>, D::Error> {
    let all = Vec::<String>::deserialize(from)?;
    Ok(all.into_iter().map(kept).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shelf::Shelf;

    #[test]
    fn old_names_find_what_they_found() {
        assert_eq!(current("aluminium"), "Aluminum");
        assert_eq!(current("carbon_fibre"), "Carbon Fiber");
        assert_eq!(current("Colour splash"), "Colour splash");
        let materials = crate::library::smart_materials();
        let graphs = crate::graphs::presets();
        for (old, now) in &RENAMED[..5] {
            let of = |n: &str| {
                let brush = crate::brush_library::find(n, &[]).map(|b| b.key(&[]));
                let now = current(n);
                let material = materials.iter().find(|m| m.name.eq_ignore_ascii_case(now));
                (brush, material.map(|m| m.name))
            };
            assert_eq!(of(old), of(now), "{old}");
            assert_ne!(of(old), (None, None), "{old}");
        }
        for (old, now) in &RENAMED[6..10] {
            let found = crate::graphs::preset(old).expect(old);
            assert_eq!(found.name, *now);
            assert!(graphs.iter().any(|p| p.graph.name == *now));
        }
        // None is left that has its old name.
        let named = |n: &str| RENAMED.iter().any(|(old, _)| *old == n);
        assert!(!materials.iter().any(|m| named(m.name)));
        assert!(!graphs.iter().any(|p| named(&p.graph.name)));
        let mut brushes = crate::brush_library::builtin_brush_presets().iter();
        assert!(!brushes.any(|b| named(&b.name)));
    }

    #[test]
    fn favorites_of_before_are_kept() {
        let shelf: Shelf = serde_json::from_str(
            r#"{"group": "Favourites",
                "favourites": ["Aluminium", "mine/Watercolour", "graph/Two Colours", "Oak"],
                "recent": ["Carbon fibre", "my mask/Grey"]}"#,
        )
        .expect("a shelf");
        assert_eq!(shelf.group, "Favorites");
        assert_eq!(
            shelf.favourites,
            ["Aluminum", "mine/Watercolour", "graph/Two Colors", "Oak"]
        );
        assert_eq!(shelf.recent, ["Carbon fiber", "my mask/Grey"]);
    }
}
