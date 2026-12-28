# Plugins

Plugins add to Cadmium: entries in a menu, panels, tools, file formats, and patterns, masks and filters. They are written in [Magnesium](https://github.com/QNSET-Software-Development/magnesium) (v1.3.1 runs inside Cadmium; nothing has to be installed), and run in a sandbox: a plugin can only do what Cadmium gives it, and what you agreed to.

To drive Cadmium from outside, for example in a build, use the Python package (`python/`) instead.

- [Using plugins](#using-plugins)
- [Your first plugin](#your-first-plugin)
- [How a plugin works](#how-a-plugin-works)
- [Tests](#tests)
- [Sharing a plugin](#sharing-a-plugin)
- [What stays compatible](#what-stays-compatible)
- [Extensions in Rust](#extensions-in-rust)
- [API reference](api.md)

## Using plugins

**Plugins, Manage plugins** lists them. **Install** takes a package (`.cdplugin`); you can drop one on the window too. A plugin does nothing until you turn it on, and Cadmium first shows what it wants to do:

| Permission | What it allows |
|---|---|
| (none) | Look at the open project, show panels, and keep files of its own |
| `edit` | Change the open project. Each thing it does is one undo step |
| `projects` | Open and save projects. Cadmium asks before unsaved changes would be lost |
| `files` | Read and write files in the folders you allow it |
| `all-files` | Read and write any file your account can |

A file or folder you choose in a dialog a plugin opened may be used by it until you close Cadmium, whatever its permissions. An importer may read the folder of the file you gave it, and an exporter may write in the folder you export to, while they run.

A project or a model names other files that are read with it. When the plugin could have written it itself, what it names has to be allowed too.

No plugin has access to the internet, starts other programs, or reads what you type elsewhere. A file on another computer of your network (`\\server\share`) is only used where you chose or allowed a folder or a file there, `all-files` or not. When a new version wants more than you agreed to, it stays off until you agree again.

A plugin without code (`main` in its `plugin.json`) holds only data: materials, graphs and environments.

If a plugin takes long, a window shows what it does, with a button to stop it. What it prints and what goes wrong is in its details in the Plugins window.

## Your first plugin

1. **Plugins, Manage plugins, New plugin**, and choose an empty folder. (Or: `cadmium-cli --plugin new my-plugin anna.my-plugin "My plugin"`.)
2. Open the folder in an editor. Magnesium has an extension for VS Code; the file `cadmium.mg` in the folder is a copy of the API for it.
3. Change `main.mg` and save: the plugin starts anew at once, and Cadmium says so. With a mistake in it, the version before goes on, and the Plugins window says what is wrong and where.

```mg
import "cadmium"

cadmium.action("Add a dark coat", null, fn()
    let layer = cadmium.add_layer(&< kind = "fill", name = "Dark coat" >)?
    cadmium.set_fill(layer, &< base_color = "#101010", roughness = 0.8 >)?
    cadmium.set_layer(layer, &< opacity = 0.5, blend = "multiply" >)?
end)
```

Three plugins to learn from are in [`plugins/`](../../plugins):

- **weathering**: an entry of the menu, a panel whose sliders change layers, and a graph of its own.
- **rivets**: a tool with settings.
- **exchange**: opens STL files, and writes Godot materials with an export.

## How a plugin works

### The manifest

`plugin.json` says what the plugin is:

```json
{
  "id": "anna.my-plugin",
  "name": "My plugin",
  "version": "1.0.0",
  "author": "Anna",
  "description": "What it does, in a sentence.",
  "license": "MIT",
  "homepage": "",
  "api": 1,
  "cadmium": ">=0.0.1",
  "main": "main.mg",
  "permissions": ["edit"],
  "requires": { "anna.shapes": "1.2" }
}
```

- `id` is for good: small letters, digits, `-` and `_`, in two or more parts between dots.
- `api` is the version of the API it is written for (now 1). `cadmium` limits it to versions of Cadmium.
- `requires` names plugins whose modules it imports, with the versions that will do (`1.2` means 1.2 or later, before 2). They have to be installed; they need not be on. Their modules run as part of your plugin, with its permissions.

### The script

`main.mg` runs once when the plugin starts. It says what the plugin adds: `action`, `panel`, `tool`, `importer`, `exporter`, `add_graph`, and `on` for events. Everything else, such as `add_layer`, is called later, in the functions given to these.

- **Errors.** Every function of the API gives its result and, when it failed, an error as the second result. Put `?` after a call to pass the error on: Cadmium shows it to the user, with where it happened. To deal with it yourself: `let layer, err = cadmium.add_layer(null)`.
- **Arguments.** Magnesium wants every argument: give `null` for options you do not need.
- **Undo.** Whatever an action, a stroke of a tool or a change of a row does is one undo step, and so is a slider that is dragged.
- **Selection.** Commands leave what the user selected as it is. Use `select` when a new layer should be selected.
- **Waiting.** `bake`, `export_textures` and the like return when they are done. Cadmium stays usable meanwhile, except that nobody else changes the project.
- **Imports.** `import "lib/shapes" as shapes` reads `lib/shapes.mg` of the plugin; `import "anna.shapes/circle"` a module of a plugin it requires.
- **Numbers.** `math.sin` and its like, `math.random` included, give the same results on every computer. There are `math.exp` and `math.log` too.
- **Files.** The functions of Magnesium that read files are off; use `read_text`, `read_data` and so on, which know what the plugin may use. A path that does not start at a drive or at `/` is in the plugin's own folder, which it can read but not change; what it wants to keep goes into `data_folder()`.

Two things of the language that are easy to miss:

- In a dict, comparisons and `and`/`or` need brackets: `&< far = (x > 2) >`.
- `return f()` passes on only the first result of `f`. To pass its error on too, write `return f()?`, or name both results.

### Panels and tools

A panel is a function that gives a list of rows. Rows with a function change something:

```mg
let amount = 0.5

cadmium.panel("My plugin", null, fn()
    return [
        cadmium.slider("Amount", amount, null, fn(value) amount = value end),
        cadmium.button("Go", fn() cadmium.notify(_"Going at {amount}", null)? end),
    ]
end)
```

The function is called again after every change, so it always shows what is so. A row that is `null` or `false` is left out.

A tool gets the places the pointer went over: `press`, `drag` and `release`. The last has the rays of the whole stroke, ready for `paint`. In the 2D view tools work the same way.

### Texels are for the graphics card

A script is no place to compute every texel of a texture. Describe what to compute instead: build a graph (`add_graph`, `set_graph`), or stack mask effects and filters. They are drawn on the graphics card, like Cadmium's own, and the user can open them in the graph editor. This is also how a plugin makes shaders of its own.

### Data

Beside or instead of a script, a plugin's folder can hold:

- `materials/*.cdmat`: materials and masks, saved from the Library
- `graphs/*.json`: patterns, masks and filters, as `get_graph` gives them
- `environments/*.hdr`, `*.exr`

They are offered with Cadmium's own while the plugin is on. Projects keep what they use, so they open without the plugin.

### Limits

A plugin has 256 MB of memory. Rows and events may compute for 10 seconds without asking for anything; actions, tools and files take as long as they take, and the user can stop them.

## Tests

Functions whose names start with `test_`, in the files in `tests/`, are the plugin's tests:

```mg
import "cadmium"

export fn test_it_adds_a_layer()
    let before = len(cadmium.info()?.texture_sets[0].layers)
    cadmium.run_action("Add a dark coat")?
    assert(len(cadmium.info()?.texture_sets[0].layers) == before + 1, "one more")
end
```

```
cadmium-cli --plugin check my-plugin     looks for mistakes without running it
cadmium-cli --plugin test my-plugin      runs the tests, without a window or a graphics card
```

Each test gets a new project of a cube. `run_action`, `set_row`, `use_tool` and `import_file` do what the user does; the rest of the API is there too. The exit code is 1 when a test failed, for use in CI. Python scripts can load plugins as well: `Cadmium.load_plugin`.

## Sharing a plugin

`cadmium-cli --plugin pack my-plugin` makes `anna.my-plugin-1.0.0.cdplugin`: a ZIP file of the folder, without hidden files. Say in it under which license it is.

## What stays compatible

- The API has one number, now **1**. Functions, settings and fields may be added without changing it. When something is changed or taken away that a plugin could rely on, the number goes up.
- Cadmium says so when a plugin is written for a version of the API it does not have yet, or no longer.
- Plugins are shared as source. Magnesium's bytecode is not promised to work in another version, so Cadmium does not load it.
- What is not in the [reference](api.md) can change at any time.

## Extensions in Rust

Code that is built into Cadmium can use the same API: implement `cadmium_plugins::Extension` and hand it to `Session::add_extension`. It gets an `Api` whose `call` takes the names and settings of the reference, runs on a thread of its own, and sees nothing else of the application, so it does not depend on Cadmium's internals. (`crates/core/src/plugins/tests.rs` has a small one.) Cadmium does not load compiled libraries: they could not be kept in a sandbox.
