//! For authors: a new plugin to start from, the reference of the API, and the tests a plugin
//! brings.

use crate::api::{self, Answers, FUNCTIONS};
use crate::manifest::{FILE_NAME, Manifest, Permission, valid_id};
use std::path::Path;

/// The script a new plugin starts with.
const MAIN: &str = r##"import "cadmium"

// What the panel is set to. (Kept between sessions with get_setting and set_setting.)
let amount = 0.5

// An entry of the Plugins menu. Everything it changes is one undo step.
cadmium.action("Add a dark coat", &< info = "A dark fill layer that darkens what is below" >, fn()
    let layer = cadmium.add_layer(&< kind = "fill", name = "Dark coat" >)?
    cadmium.set_fill(layer, &< base_color = "#101010", roughness = 0.8 >)?
    cadmium.set_layer(layer, &< opacity = amount, blend = "multiply" >)?
    cadmium.select(&< layer = layer >)?
end)

// A section of the Plugins panel. The rows are made again after every change.
cadmium.panel("NAME", null, fn()
    return [
        cadmium.slider("Amount", amount, null, fn(value) amount = value end),
        cadmium.text(_"The next coat covers {math.round(amount * 100)} %."),
    ]
end)
"##;

/// The tests a new plugin starts with.
const TESTS: &str = r#"import "cadmium"

// Run with: cadmium-cli --plugin test <this folder>
// Every function whose name starts with test_ gets a new cube to work on.

export fn test_the_coat_is_a_fill_layer()
    let before = len(cadmium.info()?.texture_sets[0].layers)
    cadmium.run_action("Add a dark coat")?
    let layers = cadmium.info()?.texture_sets[0].layers
    assert(len(layers) == before + 1, "one layer more")
    assert(layers[0].name == "Dark coat", "it is the topmost")
end
"#;

/// Makes a new plugin called `name` in `folder`, which is new or empty. `about` says what a command
/// does, for the copy of the API that is for the author's editor.
pub fn new_plugin(
    folder: &Path,
    id: &str,
    name: &str,
    cadmium: &str,
    about: api::About,
) -> Result<(), String> {
    if !valid_id(id) {
        return Err(format!(
            "\u{201c}{id}\u{201d} cannot be an id: use small letters, digits and \u{201c}-\u{201d}, as in \u{201c}author.plugin-name\u{201d}"
        ));
    }
    let name = name.trim();
    if name.is_empty() || name.contains(['"', '\\', '\n', '\r', '{', '}']) {
        return Err("the plugin needs a name (without quotes, braces and \\)".into());
    }
    if std::fs::read_dir(folder).is_ok_and(|mut d| d.next().is_some()) {
        return Err(format!("{} is not empty", folder.display()));
    }
    let manifest = Manifest {
        id: id.into(),
        name: name.into(),
        version: semver::Version::new(0, 1, 0),
        author: String::new(),
        description: String::new(),
        license: String::new(),
        homepage: String::new(),
        api: api::VERSION,
        cadmium: Default::default(),
        main: Some("main.mg".into()),
        permissions: [Permission::Edit].into(),
        requires: Default::default(),
    };
    let manifest = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(folder.join("tests"))
        .map_err(|e| format!("{}: {e}", folder.display()))?;
    for (file, text) in [
        (FILE_NAME, manifest + "\n"),
        ("main.mg", MAIN.replace("NAME", name)),
        ("tests/coat.mg", TESTS.to_owned()),
        ("cadmium.mg", api::module(cadmium, Some(about))),
    ] {
        let path = folder.join(file);
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

/// The reference of the API, in Markdown. `about` says what a command does.
pub fn reference(about: api::About) -> String {
    let mut out = format!(
        "# Plugin API reference\n\nVersion {} of the API. This file is made from Cadmium's own list (`cadmium-cli --plugin reference`): do not edit it. The [guide](README.md) explains how plugins work.\n\nEvery function gives its result, and an error as a second result when it failed: put `?` after a call to pass the error on. Arguments are given in the order shown. `options` is a dict of settings, or `null`; settings in `[brackets]` may be left out. Layers are named by their id or their name; `set` is a Texture Set's name or number, and the selected one when it is left out.\n",
        api::VERSION
    );
    let mut group = "";
    for f in FUNCTIONS {
        if f.group != group {
            group = f.group;
            out.push_str(&format!("\n## {group}\n"));
        }
        let mut takes: Vec<&str> = f.takes.iter().map(|(n, _)| *n).collect();
        if f.options {
            takes.push("options");
        }
        out.push_str(&format!("\n### `{}({})`\n\n", f.name, takes.join(", ")));
        if let Some(p) = f.needs {
            out.push_str(&format!("Needs the permission `{}`.\n\n", p.key()));
        } else if api::writes(f.name) {
            out.push_str("The plugin must be allowed to write there.\n\n");
        }
        match f.about {
            "" => {
                let text = about(f.command()).unwrap_or_default();
                // (A command's description starts with what it takes.)
                if f.options || !f.takes.is_empty() {
                    out.push_str("Takes ");
                    out.push_str(&text);
                } else {
                    let mut chars = text.chars();
                    out.extend(chars.next().into_iter().flat_map(char::to_uppercase));
                    out.push_str(chars.as_str());
                }
            }
            text => out.push_str(text),
        }
        out.push('\n');
    }
    out.push_str("\n## Rows\n\nWhat a panel or a tool shows: each function gives one row for the list. They change nothing by themselves.\n");
    for (name, text) in api::ROW_FUNCTIONS {
        out.push_str(&format!("\n### `{name}`\n\n{text}\n"));
    }
    out.push_str("\n## In tests only\n\nThe modules in a plugin's `tests` folder have four functions more, which do what the user does.\n");
    for (name, text) in TEST_FUNCTIONS {
        out.push_str(&format!("\n### `{name}`\n\n{text}\n"));
    }
    out.push_str("\n## Commands of the scripting that plugins do not have\n\n");
    for (name, why) in api::NOT_GIVEN {
        out.push_str(&format!("- `{name}`: {why}\n"));
    }
    debug_assert!(FUNCTIONS.iter().any(|f| f.answers == Answers::Command));
    // (The program's own texts have typographic quotes; the file is ASCII.)
    out.replace(['\u{201c}', '\u{201d}'], "\"")
        .replace('\u{2026}', "...")
}

/// What a plugin's tests can call besides the API, with what the reference says of it.
pub const TEST_FUNCTIONS: [(&str, &str); 4] = [
    (
        "run_action(name)",
        "Chooses one of the plugin's entries of the menu, and waits for it.",
    ),
    (
        "set_row(panel, label, value)",
        "Changes the row called `label` of a panel (or of a tool), as the user would; of a button, `value` is `null`.",
    ),
    (
        "use_tool(name, rays)",
        "Presses the tool at the first ray, drags it over the others and lets go.",
    ),
    (
        "import_file(name, path)",
        "Has the plugin's importer `name` read a file.",
    ),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::package::Package;

    #[test]
    fn a_new_plugin_can_be_read() {
        let root = tempfile::tempdir().expect("dir");
        let folder = root.path().join("coat");
        new_plugin(&folder, "me.dark-coat", "Dark coat", "0.0.1", &|_| None).expect("made");
        let p = Package::read(&folder).expect("read");
        assert_eq!(p.manifest.name, "Dark coat");
        assert_eq!(crate::script::check(&p, &Default::default()), Ok(()));
        assert!(new_plugin(&folder, "me.dark-coat", "Dark coat", "0.0.1", &|_| None).is_err());
        assert!(new_plugin(&root.path().join("b"), "Coat", "Coat", "0.0.1", &|_| None).is_err());
    }

    #[test]
    fn the_reference_names_every_function() {
        let text = reference(&|name| Some(format!("about {name}")));
        for f in FUNCTIONS {
            assert!(text.contains(&format!("### `{}(", f.name)), "{}", f.name);
        }
    }
}
