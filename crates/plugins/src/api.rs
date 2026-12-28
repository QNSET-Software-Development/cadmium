//! The plugin API: every function a plugin can call, what it takes and what it needs to be allowed.
//! The `cadmium` module scripts import, the reference in `docs/plugins` and the check of what a
//! plugin may do are all made from this one list.
//!
//! The version goes up when something a plugin could rely on is taken away or changed; new
//! functions, new settings and new fields of a result do not change it (see [`VERSION`]).

use crate::manifest::Permission;

/// The version of the API this Cadmium has.
pub const VERSION: u32 = 1;

/// The oldest version it still runs plugins of.
pub const OLDEST: u32 = 1;

/// Who answers a function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answers {
    /// A command of Cadmium's scripting (`cadmium --serve`, the Python package), as it is there.
    Command,
    /// The application: what only makes sense for a plugin.
    Host,
    /// The plugin's own thread: files and texts.
    Here,
}

/// A function of the API.
#[derive(Debug, Clone, Copy)]
pub struct Function {
    pub name: &'static str,
    /// The heading of the reference it is under.
    pub group: &'static str,
    /// Its arguments, with their types.
    pub takes: &'static [(&'static str, &'static str)],
    /// It takes a dict of settings after them, which may be `null`.
    pub options: bool,
    /// What it gives.
    pub gives: &'static str,
    pub needs: Option<Permission>,
    pub answers: Answers,
    /// What it does. (Of a command: empty, its own description is used.)
    pub about: &'static str,
}

const LAYER: (&str, &str) = ("layer", "any");
const LAYERS: (&str, &str) = ("layers", "[any]");
const PATH: (&str, &str) = ("path", "string");

const fn command(
    group: &'static str,
    name: &'static str,
    takes: &'static [(&'static str, &'static str)],
    options: bool,
    needs: Option<Permission>,
) -> Function {
    Function {
        name,
        group,
        takes,
        options,
        gives: "any",
        needs,
        answers: Answers::Command,
        about: "",
    }
}

/// A command that only tells something.
const fn tells(
    group: &'static str,
    name: &'static str,
    takes: &'static [(&'static str, &'static str)],
    options: bool,
) -> Function {
    command(group, name, takes, options, None)
}

/// A command that changes the project.
const fn edits(
    group: &'static str,
    name: &'static str,
    takes: &'static [(&'static str, &'static str)],
    options: bool,
) -> Function {
    command(group, name, takes, options, Some(Permission::Edit))
}

const fn project(
    name: &'static str,
    takes: &'static [(&'static str, &'static str)],
    options: bool,
) -> Function {
    command("Projects", name, takes, options, Some(Permission::Projects))
}

const fn host(
    group: &'static str,
    name: &'static str,
    takes: &'static [(&'static str, &'static str)],
    options: bool,
    gives: &'static str,
    about: &'static str,
) -> Function {
    Function {
        name,
        group,
        takes,
        options,
        gives,
        needs: None,
        answers: Answers::Host,
        about,
    }
}

const fn here(
    name: &'static str,
    takes: &'static [(&'static str, &'static str)],
    options: bool,
    gives: &'static str,
    about: &'static str,
) -> Function {
    Function {
        name,
        group: "Files, texts and settings",
        takes,
        options,
        gives,
        needs: None,
        answers: Answers::Here,
        about,
    }
}

const fn needing(f: Function, needs: Permission) -> Function {
    Function {
        needs: Some(needs),
        ..f
    }
}

const ADDS: &str = "What a plugin adds";
const ASKS: &str = "Talking with the user";
const LOOKS: &str = "The project and the model";
const LAYING: &str = "Layers";
const PAINTING: &str = "Fills, decals and painting";
const MASKING: &str = "Masks";
const GRAPHS: &str = "Graphs";
const CHANNELS: &str = "Channels and surface";
const SETS: &str = "Texture Sets, UVs and baking";
const VIEW: &str = "The 3D view";
const OUT: &str = "Exports";
const IMAGES: &str = "The project's files";

/// Every function, in the order of the reference.
pub const FUNCTIONS: &[Function] = &[
    // What a plugin adds.
    host(
        ADDS,
        "action",
        &[("name", "string"), ("options", "any"), ("run", "any")],
        false,
        "null",
        "Adds an entry to the Plugins menu. `run()` is called when it is chosen; everything it changes is one undo step. A `/` in the name makes a submenu. Options: `shortcut` (such as `\"Ctrl+Alt+W\"`; the user can change it, and it is left out when another command has it), `info` (shown when the pointer rests on it), `project` (`false`: it can be chosen without a project).",
    ),
    host(
        ADDS,
        "panel",
        &[("name", "string"), ("options", "any"), ("rows", "any")],
        false,
        "null",
        "Adds a section to the Plugins panel. `rows()` gives a list of rows (see \u{201c}Rows\u{201d}); it is called again after anything the plugin does and when the project or what is selected changes, while the panel is shown. Options: `info`, `open` (`false`: it starts folded).",
    ),
    host(
        ADDS,
        "tool",
        &[("name", "string"), ("options", "any")],
        false,
        "null",
        "Adds a tool beside Cadmium's own. Options: `press(at)`, `drag(at)`, `release(stroke)` (each may be left out), `rows()` (its settings, shown in Properties), `info`, `symbol` (one or two characters for its button), `cursor` (`\"brush\"`: the brush's circle, `\"point\"`: a dot). `at` is a dict: `position`, `normal`, `uv`, `set`, `object`, `triangle` (all `null` beside the model), `ray` (six numbers, as `paint` takes them), `screen`, `shift`, `ctrl`, `alt`. `stroke` has the same of the last place and `rays`: those of all the places. From press to release is one undo step.",
    ),
    host(
        ADDS,
        "importer",
        &[
            ("name", "string"),
            ("extensions", "[string]"),
            ("run", "any"),
        ],
        false,
        "null",
        "Adds a kind of file to File, Import with a plugin; files of the kind can be dropped on the window too. `run(file)` gets a dict: `path`, `name`, `folder`. The plugin may read what is in that folder while it runs.",
    ),
    host(
        ADDS,
        "exporter",
        &[("name", "string"), ("options", "any"), ("run", "any")],
        false,
        "null",
        "Adds a tick to the Export window: something to be written with the textures. After an export `run(done)` gets a dict: `folder`, `name` (the project's), `preset`, `manifest`, `files` (a list of dicts: `path`, `texture_set`, `udim`, `width`, `height`, `bits`, `components`: what each component holds). The plugin may write into that folder while it runs. Options: `info`.",
    ),
    host(
        ADDS,
        "add_graph",
        &[("definition", "any")],
        true,
        "null",
        "Adds a pattern, a mask or a filter to the ready-made ones: it is offered wherever they are, and drawn on the graphics card like them. The definition is as `get_graph` gives it. A project that uses it keeps a copy, so it opens without the plugin. Options: `group`.",
    ),
    host(
        ADDS,
        "on",
        &[("event", "string"), ("run", "any")],
        false,
        "null",
        "Calls `run(event)` when something happened: `opened`, `changed`, `selected`, `baked`, `saved`, `exported`, `files_changed` (a file of the project changed on disk), `closed`. The event is a dict: `event`, and what there is to say of it (`name`, `path`, `texture_set`, `texture_sets`, `layer`, `folder`, `by`: the plugin that did it). A plugin is not told of what it did itself.",
    ),
    host(
        ADDS,
        "refresh",
        &[],
        false,
        "null",
        "Has the rows of the plugin's panels made again.",
    ),
    // Talking with the user.
    host(
        ASKS,
        "notify",
        &[("text", "string")],
        true,
        "null",
        "Shows a message in the corner of the view. Options: `level` (`info`, `success`, `warning`, `error`).",
    ),
    host(
        ASKS,
        "ask",
        &[("text", "string")],
        true,
        "number",
        "Asks a question and waits for the answer: the number of the button that was pressed, from 0, or `null` when the window was closed. Options: `buttons` (`[\"OK\"]`), `title`.",
    ),
    host(
        ASKS,
        "choose_file",
        &[],
        true,
        "string",
        "Lets the user choose a file; gives its path, or `null`. The plugin may use that file from then on. Options: `title`, `extensions`, `save` (`true`: a file to be written), `name` (of a file to be written).",
    ),
    host(
        ASKS,
        "choose_folder",
        &[],
        true,
        "string",
        "Lets the user choose a folder; gives its path, or `null`. The plugin may read and write in it until Cadmium is closed. Options: `title`.",
    ),
    // The project and the model.
    tells(LOOKS, "info", &[], false),
    host(
        LOOKS,
        "selection",
        &[],
        false,
        "any",
        "What is selected: a dict with `set` (the Texture Set's name), `layer` (its id, or `null`), `layers` (every selected layer's id), `effect`, `tool`.",
    ),
    host(
        LOOKS,
        "select",
        &[],
        true,
        "null",
        "Selects a Texture Set or a layer. Options: `set`, `layer`. (Commands leave the user's selection as it is, whatever layer they are given.)",
    ),
    host(
        LOOKS,
        "pick",
        &[("rays", "[any]")],
        false,
        "any",
        "Where rays (six numbers each: from where, and which way) meet the model: a list with a dict for each (`position`, `normal`, `uv` (v up from the bottom, as `paint` takes it), `set`, `object`, `triangle`), or `null`.",
    ),
    host(
        LOOKS,
        "mesh",
        &[],
        true,
        "any",
        "The model's triangles as lists of numbers: a dict with `positions`, `normals` (three to a corner), `uvs` (two) and `triangles` (three corners each). Options: `set`, `object`: only theirs.",
    ),
    project("open", &[PATH], true),
    project("save", &[], true),
    project("replace_mesh", &[PATH], false),
    needing(
        host(
            "Projects",
            "open_mesh",
            &[("mesh", "any")],
            true,
            "any",
            "Makes a new project of a model: a dict with `positions`, `triangles` (or `polygons`: lists of corners), and, if there are any, `normals`, `uvs`, `materials` (names) and `material_of` (a number to each triangle or polygon), `objects` and `object_of`. The project keeps the model. Options: `name`, `resolution`, `uvs` (as `open` has them). For importers.",
        ),
        Permission::Projects,
    ),
    // Layers.
    edits(LAYING, "add_layer", &[], true),
    edits(LAYING, "set_layer", &[LAYER], true),
    edits(LAYING, "delete_layer", &[LAYER], true),
    edits(LAYING, "move_layer", &[LAYER], true),
    edits(LAYING, "copy_layers", &[LAYERS], true),
    edits(LAYING, "unlink_layer", &[LAYER], true),
    edits(LAYING, "group_layers", &[LAYERS], true),
    edits(LAYING, "flatten", &[LAYERS], true),
    edits(LAYING, "limit_layer", &[LAYER], true),
    edits(LAYING, "set_filter", &[LAYER], true),
    tells(LAYING, "smart_materials", &[], false),
    edits(LAYING, "insert_smart_material", &[("name", "string")], true),
    tells(LAYING, "library", &[], false),
    edits(LAYING, "load_material", &[PATH], true),
    tells(LAYING, "save_material", &[LAYER, PATH], true),
    edits(LAYING, "import_material", &[("files", "[string]")], true),
    // Fills, decals and painting.
    edits(PAINTING, "set_fill", &[LAYER], true),
    edits(PAINTING, "tile_layer", &[LAYER], true),
    needing(
        host(
            PAINTING,
            "add_image",
            &[("name", "string"), ("image", "any")],
            true,
            "string",
            "Puts an image into the project, to be used by the name this gives: a dict with `width`, `height`, `channels` (1 to 4) and `data` (numbers from 0 to 1, row by row from the top), or `path`. Options: `space` (as `set_color_space` has them).",
        ),
        Permission::Edit,
    ),
    edits(PAINTING, "add_decal", &[], true),
    edits(PAINTING, "set_text", &[LAYER], true),
    tells(PAINTING, "fonts", &[], false),
    edits(PAINTING, "paint", &[LAYER], true),
    tells(PAINTING, "brushes", &[], false),
    edits(PAINTING, "quick_mask", &[("action", "string")], true),
    // Masks.
    tells(MASKING, "mask", &[LAYER], true),
    edits(MASKING, "add_mask", &[LAYER], true),
    edits(MASKING, "set_mask", &[LAYER], true),
    edits(MASKING, "remove_mask", &[LAYER], true),
    edits(MASKING, "add_effect", &[LAYER, ("kind", "string")], true),
    edits(MASKING, "set_effect", &[LAYER, ("effect", "any")], true),
    edits(MASKING, "remove_effect", &[LAYER, ("effect", "any")], true),
    edits(MASKING, "add_anchor", &[LAYER, ("target", "any")], true),
    tells(MASKING, "smart_masks", &[], false),
    edits(
        MASKING,
        "apply_smart_mask",
        &[LAYER, ("name", "string")],
        true,
    ),
    // Graphs.
    tells(GRAPHS, "graphs", &[], false),
    tells(GRAPHS, "node_kinds", &[], false),
    tells(GRAPHS, "get_graph", &[("graph", "any")], false),
    edits(GRAPHS, "set_graph", &[], true),
    edits(
        GRAPHS,
        "set_node",
        &[("graph", "any"), ("node", "number")],
        true,
    ),
    edits(GRAPHS, "remove_graph", &[("graph", "any")], false),
    // Channels and surface.
    edits(CHANNELS, "set_channels", &[("channels", "[string]")], true),
    edits(CHANNELS, "add_channel", &[], true),
    edits(
        CHANNELS,
        "name_channel",
        &[("channel", "string"), ("name", "string")],
        false,
    ),
    edits(CHANNELS, "remove_channel", &[("channel", "string")], false),
    edits(CHANNELS, "set_surface", &[], true),
    // Texture Sets, UVs and baking.
    edits(SETS, "set_resolution", &[("resolution", "any")], true),
    edits(
        SETS,
        "set_tile_resolution",
        &[("tile", "number"), ("resolution", "number")],
        true,
    ),
    tells(SETS, "uv_layout", &[], true),
    edits(SETS, "unwrap", &[], true),
    edits(SETS, "pack_uvs", &[], true),
    edits(SETS, "mark_seams", &[], true),
    edits(SETS, "import_mesh_maps", &[("files", "[string]")], true),
    edits(SETS, "move_islands", &[("moves", "[any]")], true),
    edits(SETS, "restore_uvs", &[], true),
    edits(SETS, "match_density", &[("texels_per_cm", "number")], true),
    edits(SETS, "set_model_size", &[], true),
    edits(SETS, "bake", &[], true),
    edits(SETS, "set_bake", &[], true),
    edits(SETS, "skew_map", &[("action", "string")], true),
    // The 3D view.
    edits(VIEW, "hide", &[], true),
    edits(VIEW, "show", &[], true),
    edits(
        VIEW,
        "add_camera",
        &[("eye", "[number]"), ("target", "[number]")],
        true,
    ),
    edits(VIEW, "delete_camera", &[("name", "string")], false),
    edits(VIEW, "set_view", &[], true),
    tells(VIEW, "render", &[PATH], true),
    // Exports.
    tells(OUT, "export_textures", &[("folder", "string")], true),
    tells(OUT, "export_presets", &[], false),
    tells(OUT, "export_model", &[PATH], true),
    tells(OUT, "export_layers", &[LAYERS, ("folder", "string")], true),
    // The project's files.
    tells(IMAGES, "files", &[], false),
    edits(IMAGES, "update_files", &[], true),
    edits(IMAGES, "find_files", &[("folder", "string")], false),
    edits(IMAGES, "set_file", &[("file", "string"), PATH], false),
    edits(IMAGES, "embed_mesh", &[("embed", "bool")], false),
    edits(
        IMAGES,
        "set_color_space",
        &[("image", "string"), ("space", "string")],
        false,
    ),
    // Files, texts and settings.
    here(
        "read_text",
        &[PATH],
        false,
        "string",
        "The text (UTF-8) in a file. A path without a drive or a `/` before it is in the plugin's own folder.",
    ),
    here(
        "write_text",
        &[PATH, ("text", "string")],
        true,
        "null",
        "Writes a text into a file, in the place of what it held. Options: `append`.",
    ),
    here(
        "read_data",
        &[PATH],
        true,
        "[number]",
        "Numbers from a binary file. Options: `type` (`u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `f32`, `f64`; `u8`), `offset` (bytes from the start), `count` (all there are), `big_endian`; of records: `group` (how many numbers are together) and `stride` (bytes from one group to the next).",
    ),
    here(
        "write_data",
        &[PATH, ("numbers", "[number]")],
        true,
        "null",
        "Writes numbers into a binary file. Options: `type`, `big_endian`, `append`.",
    ),
    here(
        "list_folder",
        &[PATH],
        false,
        "any",
        "What is in a folder: a list of dicts with `name`, `path`, `folder` (whether it is one) and `size`.",
    ),
    here(
        "file_size",
        &[PATH],
        false,
        "number",
        "How many bytes a file has.",
    ),
    here(
        "data_folder",
        &[],
        false,
        "string",
        "A folder of the plugin's own to write to. It stays when the plugin is updated.",
    ),
    here(
        "get_setting",
        &[("name", "string"), ("default", "any")],
        false,
        "any",
        "A setting the plugin kept, or `default`.",
    ),
    here(
        "set_setting",
        &[("name", "string"), ("value", "any")],
        false,
        "null",
        "Keeps a setting, also when Cadmium is closed. `null` takes it away.",
    ),
    here(
        "parse_json",
        &[("text", "string")],
        false,
        "any",
        "The value a JSON text stands for.",
    ),
    here(
        "to_json",
        &[("value", "any")],
        true,
        "string",
        "A value as JSON. Options: `pretty`.",
    ),
];

/// The commands of Cadmium's scripting that plugins are not given, and why.
pub const NOT_GIVEN: [(&str, &str); 7] = [
    (
        "version",
        "`versions()` gives the versions of the API and of Cadmium",
    ),
    ("help", "there is the reference"),
    ("quit", "only the user closes Cadmium"),
    ("presets", "the user's presets are the user's"),
    ("subscribe", "plugins have `on`"),
    (
        "undo",
        "what a plugin does is one undo step, and the user's",
    ),
    (
        "redo",
        "what a plugin does is one undo step, and the user's",
    ),
];

impl Function {
    /// The command of the scripting that answers it. (`export` is a word of the language.)
    pub fn command(&self) -> &'static str {
        match self.name {
            "export_textures" => "export",
            name => name,
        }
    }
}

/// Says what a command of the scripting does.
pub type About<'a> = &'a dyn Fn(&str) -> Option<String>;

/// The function called `name`.
pub fn function(name: &str) -> Option<&'static Function> {
    FUNCTIONS.iter().find(|f| f.name == name)
}

/// The commands that write the file or folder they are given; all others read it.
pub fn writes(name: &str) -> bool {
    matches!(
        name,
        "save" | "save_material" | "export_textures" | "export_model" | "export_layers" | "render"
    )
}

/// What of the module is written by hand: the rows of panels, which only put dicts together.
const ROWS: &str = r##"
// ----- Rows: what panels and tools show -----------------------------------------------------------

// A heading.
export fn section(text: string): any
    return &< row = "section", label = text >
end

// A paragraph.
export fn text(text: string): any
    return &< row = "text", text = text >
end

// A name and a text beside it.
export fn value(label: string, text: any): any
    return &< row = "value", label = label, text = tostring(text) >
end

// A number to slide. Options: min (0), max (1), whole, log, unit, info. change(number)
export fn slider(label: string, value: number, options: any, change: any): any
    return &< row = "slider", label = label, value = value, options = options, change = change >
end

// Something that is on or off. change(bool)
export fn toggle(label: string, on: bool, change: any): any
    return &< row = "toggle", label = label, value = on, change = change >
end

// One of a list of texts, by its number from 0. change(number)
export fn choice(label: string, choices: [string], chosen: number, change: any): any
    return &< row = "choice", label = label, choices = choices, value = chosen, change = change >
end

// A text to type. change(string)
export fn field(label: string, text: string, change: any): any
    return &< row = "field", label = label, value = text, change = change >
end

// A color, as "#rrggbb". change(string)
export fn color(label: string, color: string, change: any): any
    return &< row = "color", label = label, value = color, change = change >
end

// A button. run()
export fn button(label: string, run: any): any
    return &< row = "buttons", buttons = [&< label = label, run = run >] >
end

// Buttons side by side: a list of dicts with label and run.
export fn buttons(buttons: [any]): any
    return &< row = "buttons", buttons = buttons >
end
"##;

/// The functions of the module for a plugin's tests.
const TESTING: &str = r#"
// ----- In tests only ------------------------------------------------------------------------------

export fn run_action(name: string): any
    let gave, err = call("run_action", null, &< name = name >)
    return gave, err
end

export fn set_row(panel: string, label: string, value: any): any
    let gave, err = call("set_row", null, &< panel = panel, label = label, value = value >)
    return gave, err
end

export fn use_tool(name: string, rays: [any]): any
    let gave, err = call("use_tool", null, &< name = name, rays = rays >)
    return gave, err
end

export fn import_file(name: string, path: string): any
    let gave, err = call("import_file", null, &< name = name, path = path >)
    return gave, err
end
"#;

/// The names of [`ROWS`]' functions, with what the reference says of them.
pub const ROW_FUNCTIONS: [(&str, &str); 10] = [
    ("section(text)", "A heading."),
    ("text(text)", "A paragraph."),
    ("value(label, text)", "A name and a text beside it."),
    (
        "slider(label, value, options, change)",
        "A number to slide. Options: `min` (0), `max` (1), `whole`, `log`, `unit` (a text after the number), `info`. Calls `change(number)`.",
    ),
    (
        "toggle(label, on, change)",
        "Something that is on or off. Calls `change(bool)`.",
    ),
    (
        "choice(label, choices, chosen, change)",
        "One of a list of texts, by its number from 0. Calls `change(number)`.",
    ),
    (
        "field(label, text, change)",
        "A text to type. Calls `change(string)`.",
    ),
    (
        "color(label, color, change)",
        "A color, as `\"#rrggbb\"`. Calls `change(string)`.",
    ),
    ("button(label, run)", "A button. Calls `run()`."),
    (
        "buttons(buttons)",
        "Buttons side by side: a list of dicts with `label` and `run`.",
    ),
];

/// The module `cadmium` as scripts import it, in Magnesium. `about` says what a command does (in
/// the copy that comes with a new plugin, for its author and the editor; a running plugin gets it
/// without).
pub fn module(cadmium: &str, about: Option<About>) -> String {
    let mut out = format!(
        r#"// Cadmium's plugin API, version {VERSION}. Cadmium gives plugins this module itself: a copy in a
// plugin's folder is for the editor only, and is not read.

const api_version = {VERSION}
const version = "{cadmium}"

let pause = coroutine.yield
let mark = @__cadmium_mark

fn call(name, options, given)
    pause(mark, name, options, given)
    if @__cadmium_failed then
        return null, Err(@__cadmium_kind, @__cadmium_value)
    end
    return @__cadmium_value
end

// The version of the API, and of Cadmium.
export fn versions(): any
    return &< api = api_version, cadmium = version >
end
"#
    );
    let mut group = "";
    for f in FUNCTIONS {
        if f.group != group {
            group = f.group;
            out.push_str(&format!(
                "\n// ----- {group} {}\n",
                "-".repeat(90 - group.len())
            ));
        }
        if let Some(about) = about {
            let text = match f.about {
                "" => about(f.command()).unwrap_or_default(),
                text => text.to_owned(),
            };
            out.push('\n');
            for line in wrapped(&text.replace('`', ""), 94) {
                out.push_str(&format!("// {line}\n"));
            }
        }
        let mut takes: Vec<String> = f.takes.iter().map(|(n, t)| format!("{n}: {t}")).collect();
        if f.options {
            takes.push("options: any".into());
        }
        let given: Vec<String> = f.takes.iter().map(|(n, _)| format!("{n} = {n}")).collect();
        out.push_str(&format!(
            "export fn {}({}): any\n    let gave, err = call(\"{}\", {}, &< {} >)\n    return gave, err\nend\n",
            f.name,
            takes.join(", "),
            f.name,
            if f.options { "options" } else { "null" },
            given.join(", "),
        ));
    }
    out.push_str(ROWS);
    out.push_str(TESTING);
    out
}

/// `text` in lines of at most `width` characters, broken between words.
pub fn wrapped(text: &str, width: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        match out.last_mut() {
            Some(line) if line.chars().count() + 1 + word.chars().count() <= width => {
                line.push(' ');
                line.push_str(word);
            }
            _ => out.push(word.to_owned()),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_function_is_there_once() {
        let mut names: Vec<_> = FUNCTIONS.iter().map(|f| f.name).collect();
        names.extend(
            ROW_FUNCTIONS
                .iter()
                .map(|(n, _)| n.split('(').next().unwrap_or(n)),
        );
        let all = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), all);
        for f in FUNCTIONS {
            assert_eq!(
                f.about.is_empty(),
                f.answers == Answers::Command,
                "{}",
                f.name
            );
        }
        for (name, _) in ROW_FUNCTIONS {
            let name = name.split('(').next().unwrap_or(name);
            assert!(ROWS.contains(&format!("export fn {name}(")), "{name}");
        }
        for (name, _) in NOT_GIVEN {
            assert!(function(name).is_none(), "{name}");
        }
    }

    #[test]
    fn texts_are_broken_between_words() {
        assert_eq!(wrapped("one two three", 7), ["one two", "three"]);
        assert!(wrapped("", 7).is_empty());
    }
}
