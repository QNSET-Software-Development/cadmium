//! Plugins in a session: real scripts, on real projects, on the processor.

use super::*;
use crate::script::ScriptServer;
use crate::session::Session;
use serde_json::{Value, json};
use std::time::Duration;

const ALL: [&str; 4] = ["edit", "projects", "files", "all-files"];

/// Writes a plugin `id` with `main` that asks for `permissions`.
fn write(folder: &Path, id: &str, permissions: &[&str], main: &str) {
    std::fs::create_dir_all(folder).expect("dir");
    let manifest = json!({
        "id": id, "name": id.split('.').next_back(), "version": "1.0.0", "api": 1,
        "main": "main.mg", "permissions": permissions,
    });
    std::fs::write(folder.join("plugin.json"), manifest.to_string()).expect("manifest");
    std::fs::write(
        folder.join("main.mg"),
        format!("import \"cadmium\"\n{main}"),
    )
    .expect("main");
}

struct Stage {
    root: tempfile::TempDir,
    server: ScriptServer,
}

impl Stage {
    fn new() -> Stage {
        let mut server = ScriptServer::new(None);
        let cube = json!({ "path": "fixture:cube", "resolution": 128 });
        server.call("open", &cube).expect("opened");
        Stage {
            root: tempfile::tempdir().expect("dir"),
            server,
        }
    }

    /// A session with the plugin `t.t` of `main`.
    fn with(permissions: &[&str], main: &str) -> Stage {
        let mut s = Stage::new();
        s.load("t.t", permissions, main).expect("loaded");
        s
    }

    fn load(&mut self, id: &str, permissions: &[&str], main: &str) -> Result<Value, String> {
        let folder = self.root.path().join(id);
        write(&folder, id, permissions, main);
        self.call("load_plugin", json!({ "path": folder, "allow": ALL }))
    }

    fn call(&mut self, method: &str, params: Value) -> Result<Value, String> {
        self.server.call(method, &params)
    }

    fn act(&mut self, action: &str) -> Result<Value, String> {
        self.call(
            "run_plugin_action",
            json!({ "plugin": "t.t", "action": action }),
        )
    }

    fn layers(&mut self) -> Vec<String> {
        let info = self.call("info", Value::Null).expect("info");
        let layers = info["texture_sets"][0]["layers"]
            .as_array()
            .expect("layers");
        layers
            .iter()
            .map(|l| l["name"].as_str().expect("name").to_owned())
            .collect()
    }

    fn steps(&self) -> usize {
        self.server
            .session
            .ws
            .as_ref()
            .expect("open")
            .history
            .undo_len()
    }

    /// The base colour as it is exported.
    fn picture(&mut self) -> Vec<u8> {
        let out = tempfile::tempdir().expect("dir");
        let report = self
            .call("export", json!({ "folder": out.path(), "bake": false }))
            .expect("exported");
        let files = report["files"].as_array().expect("files");
        let file = files
            .iter()
            .find(|f| f["path"].as_str().is_some_and(|p| p.contains("BaseColor")))
            .unwrap_or(&files[0]);
        std::fs::read(file["path"].as_str().expect("path")).expect("read")
    }
}

const WEAR: &str = r##"
cadmium.action("Wear", &< shortcut = "Ctrl+Alt+W", info = "Worn" >, fn()
    let fill = cadmium.add_layer(&< kind = "fill", name = "Metal" >)?
    cadmium.set_fill(fill, &< base_color = "#808890", metallic = 1 >)?
    let paint = cadmium.add_layer(&< kind = "paint", name = "Marks" >)?
    cadmium.paint("Marks", &< rays = [[0, 0, 5, 0, 0, -1], [0.3, 0.2, 5, 0, 0, -1]], size = 0.2, base_color = "#ff0000" >)?
    cadmium.add_mask(fill, null)?
    return [fill, paint]
end)
cadmium.action("Fail", null, fn()
    cadmium.add_layer(&< kind = "fill", name = "Half" >)?
    cadmium.set_layer("no such layer", &< opacity = 1 >)?
end)
"##;

#[test]
fn what_an_action_does_is_one_undo_step() {
    let mut s = Stage::with(&["edit"], WEAR);
    let (layers, picture, steps) = (s.layers(), s.picture(), s.steps());
    let selected = s.server.session.ws.as_ref().expect("open").active_layer;
    let made = s.act("Wear").expect("ran");
    assert_eq!(made.as_array().map(Vec::len), Some(2));
    assert_eq!(s.steps(), steps + 1);
    assert_eq!(s.layers().len(), layers.len() + 2);
    assert_ne!(s.picture(), picture);
    let ws = s.server.session.ws.as_ref().expect("open");
    assert_eq!(ws.history.undo_label(), Some("Wear"));
    assert_eq!(ws.active_layer, selected, "the user's selection stays");
    let after = s.picture();
    s.call("undo", Value::Null).expect("undone");
    assert_eq!((s.layers(), s.picture()), (layers.clone(), picture.clone()));
    s.call("redo", Value::Null).expect("redone");
    assert_eq!(s.picture(), after);
    s.call("undo", Value::Null).expect("undone");
    // One that fails says why, and what it did is one step too.
    let e = s.act("Fail").expect_err("failed");
    assert!(e.contains("no layer \"no such layer\""), "{e}");
    assert_eq!(s.steps(), steps + 1);
    s.call("undo", Value::Null).expect("undone");
    assert_eq!((s.layers(), s.picture()), (layers, picture));
}

#[test]
fn a_plugin_does_only_what_it_was_allowed() {
    let mut s = Stage::new();
    let folder = s.root.path().join("t.t");
    write(&folder, "t.t", &["edit", "files"], "");
    let e = s
        .call("load_plugin", json!({ "path": folder, "allow": ["edit"] }))
        .expect_err("refused");
    assert!(e.contains("add files"), "{e}");
    assert!(s.server.session.plugins.list.is_empty());
    // Without the permission, nothing of the project changes.
    let reads = r#"cadmium.action("Go", null, fn() cadmium.add_layer(null)? end)
cadmium.action("Look", null, fn() return len(cadmium.info()?.texture_sets) end)"#;
    s.load("t.t", &[], reads).expect("loaded");
    let steps = s.steps();
    assert!(
        s.act("Go")
            .expect_err("refused")
            .contains("needs the permission \u{201c}edit\u{201d}")
    );
    assert_eq!(s.steps(), steps);
    assert_eq!(s.act("Look"), Ok(json!(2)));
}

#[test]
fn files_outside_are_refused_whatever_names_them() {
    let secret = tempfile::tempdir().expect("dir");
    let picture = secret.path().join("secret.png");
    cadmium_image_io::write_rgba8_png(&picture, 1, 1, &[255; 4]).expect("png");
    let at = |p: &Path| p.display().to_string().replace('\\', "/");
    let main = r##"
let secret = "SECRET"
let folder = "FOLDER"
fn tries()
    return [
        fn() let v, e = cadmium.export_textures(folder, null) return v, e end,
        fn() let v, e = cadmium.export_model(folder + "/m.glb", null) return v, e end,
        fn() let v, e = cadmium.render(folder + "/r.png", null) return v, e end,
        fn() let v, e = cadmium.save_material(1, folder + "/m.cdmat", null) return v, e end,
        fn() let v, e = cadmium.load_material(secret, null) return v, e end,
        fn() let v, e = cadmium.import_material([secret], null) return v, e end,
        fn() let v, e = cadmium.find_files(folder) return v, e end,
        fn() let v, e = cadmium.open(secret, null) return v, e end,
        fn() let v, e = cadmium.replace_mesh(secret) return v, e end,
        fn() let v, e = cadmium.set_bake(&< high_poly = [secret] >) return v, e end,
        fn() let v, e = cadmium.add_image("x", &< path = secret >, null) return v, e end,
        fn() let v, e = cadmium.add_decal(&< image = secret, uv = [0.5, 0.5] >) return v, e end,
        fn() let v, e = cadmium.add_layer(&< kind = "fill", name = secret >) return v, e end,
        fn() let v, e = cadmium.set_fill(1, &< textures = &< base_color = secret > >) return v, e end,
        fn() let v, e = cadmium.paint(1, &< rays = [[0, 0, 5, 0, 0, -1]], alpha = &< image = secret > >) return v, e end,
        fn() let v, e = cadmium.set_graph(&< definition = &< name = "g", nodes = [&< id = 1, kind = "image", texture = secret >] > >) return v, e end,
        fn() let v, e = cadmium.read_text(secret) return v, e end,
        fn() let v, e = cadmium.write_text(folder + "/x.txt", "x", null) return v, e end,
        fn() let v, e = cadmium.list_folder(folder) return v, e end,
    ]
end
cadmium.action("Try", null, fn()
    let out = []
    for t in tries()
        let v, e = t()
        push(out, e == null and "done" or e.message)
    end
    return out
end)
"##
    .replace("SECRET", &at(&picture))
    .replace("FOLDER", &at(secret.path()));
    let mut s = Stage::with(&["edit", "projects", "files"], &main);
    let said = s.act("Try").expect("ran");
    for (i, said) in said.as_array().expect("list").iter().enumerate() {
        let said = said.as_str().expect("text");
        // (A layer can be called anything.)
        let wanted = if i == 12 {
            said == "done"
        } else {
            said.contains("may not")
        };
        assert!(wanted, "{i}: {said}");
    }
    let left: Vec<_> = std::fs::read_dir(secret.path()).expect("dir").collect();
    assert_eq!(left.len(), 1, "{left:?}");
    // With the folder allowed, they are done.
    s.server
        .session
        .allow_plugin_folder("t.t", secret.path().to_owned(), true);
    let said = s.act("Try").expect("ran");
    for (i, said) in said.as_array().expect("list").iter().enumerate() {
        let said = said.as_str().expect("text");
        assert!(!said.contains("may not"), "{i}: {said}");
    }
    for i in [0, 1, 6, 10, 15, 17, 18] {
        assert_eq!(said[i], "done", "{i}: {said}");
    }
    assert!(secret.path().join("x.txt").is_file() && secret.path().join("m.glb").is_file());
}

#[test]
fn rows_change_what_they_show_and_dragging_is_one_step() {
    let mut s = Stage::with(
        &["edit"],
        r#"
let amount = 0.5
let on = false
cadmium.panel("Wear", null, fn()
    return [
        cadmium.section("How much"),
        cadmium.slider("Amount", amount, &< max = 2 >, fn(v)
            amount = v
            cadmium.set_layer("Base", &< opacity = v / 2 >)?
        end),
        cadmium.toggle("On", on, fn(v) on = v end),
        on and cadmium.button("Reset", fn() amount = 0.5 end) or null,
    ]
end)
"#,
    );
    s.call("add_layer", json!({ "kind": "fill", "name": "Base" }))
        .expect("layer");
    let rows = |s: &mut Stage| {
        s.call("plugin_rows", json!({ "plugin": "t.t", "panel": "Wear" }))
            .expect("rows")
    };
    let first = rows(&mut s);
    assert_eq!(first.as_array().map(Vec::len), Some(3), "{first}");
    assert_eq!(
        (&first[1]["value"], &first[2]["value"]),
        (&json!(0.5), &json!(false))
    );
    let steps = s.steps();
    let place = Place {
        kind: PlaceKind::Panel,
        name: "Wear".into(),
    };
    let session = &mut s.server.session;
    for v in [0.6, 0.8, 1.0] {
        session
            .change_plugin_row("t.t", &place, 1, 0, Some(json!(v)))
            .expect("changed");
        // It is shown as it was put before the plugin has heard of it.
        let shown = session.shown_rows("t.t", &place).expect("rows");
        assert!(matches!(shown.rows[1], Row::Slider { value, .. } if value == v));
        session.wait_for_plugins();
        session.look_at_rows("t.t", &place);
        session.wait_for_plugins();
    }
    assert_eq!(s.steps(), steps + 1, "a drag is one step");
    s.server.session.plugin_row_released();
    let session = &mut s.server.session;
    session
        .change_plugin_row("t.t", &place, 1, 0, Some(json!(1.5)))
        .expect("changed");
    session.wait_for_plugins();
    assert_eq!(s.steps(), steps + 2, "the next is another");
    let opacity = |s: &mut Stage| {
        let info = s.call("info", Value::Null).expect("info");
        info["texture_sets"][0]["layers"][0]["opacity"]
            .as_f64()
            .expect("number")
    };
    assert!((opacity(&mut s) - 0.75).abs() < 1e-6);
    s.call("undo", Value::Null).expect("undone");
    assert!((opacity(&mut s) - 0.5).abs() < 1e-6);
    s.call("undo", Value::Null).expect("undone");
    assert!((opacity(&mut s) - 1.0).abs() < 1e-6);
    let set = |row: &str, value: Value| json!({ "plugin": "t.t", "panel": "Wear", "row": row, "value": value });
    s.call("set_plugin_row", set("On", json!(true)))
        .expect("on");
    assert_eq!(rows(&mut s).as_array().map(Vec::len), Some(4));
    s.call("set_plugin_row", set("Reset", Value::Null))
        .expect("reset");
    assert_eq!(rows(&mut s)[1]["value"], json!(0.5));
    assert!(s.call("set_plugin_row", set("Gone", Value::Null)).is_err());
}

#[test]
fn a_stroke_of_a_tool_is_one_step() {
    let mut s = Stage::with(
        &["edit"],
        r##"
let seen = []
cadmium.tool("Rivets", &<
    symbol = "R",
    press = fn(at)
        seen = [at.set]
        cadmium.add_layer(&< name = "Rivets" >)?
    end,
    drag = fn(at) push(seen, at.position[2]) end,
    release = fn(stroke)
        cadmium.paint("Rivets", &< rays = stroke.rays, size = 0.05, base_color = "#00ff00" >)?
        print(len(stroke.rays), stroke.uv != null, seen)
    end,
>)
"##,
    );
    let (steps, before) = (s.steps(), s.picture());
    let rays = json!([
        [0, 0, 5, 0, 0, -1],
        [0.1, 0, 5, 0, 0, -1],
        [0.2, 0.1, 5, 0, 0, -1]
    ]);
    s.call(
        "use_plugin_tool",
        json!({ "plugin": "t.t", "tool": "Rivets", "rays": rays }),
    )
    .expect("used");
    assert_eq!(s.steps(), steps + 1);
    assert_ne!(s.picture(), before);
    let plugin = s.server.session.plugins.get("t.t").expect("plugin");
    let said = &plugin.log.back().expect("said").text;
    assert!(
        said.starts_with("3  true") && said.contains("0.5, 0.5]"),
        "{said}"
    );
    let ws = s.server.session.ws.as_ref().expect("open");
    assert_eq!(ws.history.undo_label(), Some("Rivets"));
    s.call("undo", Value::Null).expect("undone");
    assert_eq!(s.picture(), before);
    // Choosing one of Cadmium's tools leaves it.
    let session = &mut s.server.session;
    assert!(session.plugins.tool().is_some());
    session.set_tool(crate::settings::ToolKind::Erase);
    assert!(session.plugins.tool().is_none());
}

#[test]
fn events_are_told_but_not_to_who_did_it() {
    let mut s = Stage::new();
    let listens = r#"
let all = []
for name in ["opened", "changed", "selected", "saved", "exported", "closed"]
    cadmium.on(name, fn(e) push(all, e.event + ":" + tostring(e.by)) end)
end
cadmium.action("Heard", null, fn() let was = all all = [] return was end)
cadmium.action("Edit", null, fn() cadmium.add_layer(null)? end)
"#;
    s.load("t.t", &["edit"], listens).expect("loaded");
    s.load(
        "t.other",
        &["edit"],
        r#"cadmium.action("Edit", null, fn() cadmium.add_layer(null)? end)"#,
    )
    .expect("loaded");
    let heard = |s: &mut Stage| s.act("Heard").expect("heard");
    assert_eq!(heard(&mut s), json!([]));
    s.call("add_layer", json!({})).expect("layer");
    assert_eq!(heard(&mut s), json!(["changed:null", "selected:null"]));
    s.act("Edit").expect("edited");
    assert_eq!(heard(&mut s), json!([]), "its own changes are no news");
    s.call(
        "run_plugin_action",
        json!({ "plugin": "t.other", "action": "Edit" }),
    )
    .expect("edited");
    assert_eq!(heard(&mut s), json!(["changed:t.other"]));
    let out = s.root.path().join("out");
    s.call("save", json!({ "path": out.join("a.cdproj") })).ok();
    std::fs::create_dir_all(&out).expect("dir");
    s.call("save", json!({ "path": out.join("a.cdproj") }))
        .expect("saved");
    s.call("export", json!({ "folder": out, "bake": false }))
        .expect("exported");
    let said = heard(&mut s);
    assert!(
        said.as_array().is_some_and(
            |a| a.contains(&json!("saved:null")) && a.contains(&json!("exported:null"))
        ),
        "{said}"
    );
    s.call("open", json!({ "path": "fixture:cube", "resolution": 128 }))
        .expect("opened");
    assert_eq!(heard(&mut s), json!(["closed:null", "opened:null"]));
}

#[test]
fn files_are_imported_and_written_with_an_export() {
    let mut s = Stage::with(
        &["projects"],
        r#"
cadmium.importer("Boxes", [".Box"], fn(file)
    let size = tonumber(string.trim(cadmium.read_text(file.path)?))
    let other = cadmium.read_text(file.folder + "/name.txt")?
    let n = size
    cadmium.open_mesh(&<
        positions = [0, 0, 0, n, 0, 0, n, n, 0, 0, n, 0],
        uvs = [0, 0, 1, 0, 1, 1, 0, 1],
        polygons = [[0, 1, 2, 3]],
        materials = ["Card"],
    >, &< name = other, resolution = 128 >)?
end)
cadmium.exporter("List", &< info = "A list" >, fn(done)
    let lines = done.preset
    for f in done.files lines += "\n" + f.texture_set + " " + tostring(f.width) end
    cadmium.write_text(done.folder + "/list.txt", lines, null)?
    let gone, err = cadmium.write_text(done.folder + "/../outside.txt", "x", null)
    assert(err != null, "only there")
end)
"#,
    );
    let folder = s.root.path().join("in");
    std::fs::create_dir_all(&folder).expect("dir");
    std::fs::write(folder.join("a.box"), "2").expect("file");
    std::fs::write(folder.join("name.txt"), "Playing card").expect("file");
    let import = json!({ "plugin": "t.t", "importer": "Boxes", "path": folder.join("a.box") });
    s.call("import_with_plugin", import).expect("imported");
    let info = s.call("info", Value::Null).expect("info");
    assert_eq!(info["texture_sets"][0]["name"], "Card", "{info}");
    assert_eq!(
        (&info["triangles"], &info["name"]),
        (&json!(2), &json!("Playing card"))
    );
    let file = s.call("files", Value::Null).expect("files");
    assert!(file.to_string().contains("\"mesh\""), "{file}");
    // Files of its kind are taken when they are dropped on the window.
    assert_eq!(
        s.server.session.importer_for(Path::new("x/y.BOX")),
        Some(("t.t".into(), "Boxes".into()))
    );
    // An exporter writes only when it is asked to.
    let out = s.root.path().join("out");
    let export = json!({ "folder": out, "bake": false });
    s.call("export", export.clone()).expect("exported");
    assert!(!out.join("list.txt").exists());
    let mut with = export;
    with["plugins"] = json!(["t/Nothing"]);
    let e = s.call("export", with.clone()).expect_err("refused");
    assert!(e.contains("no exporter \u{201c}t/Nothing\u{201d}"), "{e}");
    with["plugins"] = json!(["t/List"]);
    s.call("export", with).expect("exported");
    let list = std::fs::read_to_string(out.join("list.txt")).expect("list");
    assert!(list.contains("Card 128"), "{list}");
    assert!(!s.root.path().join("outside.txt").exists());
    let plugin = s.server.session.plugins.get("t.t").expect("plugin");
    assert!(plugin.log.iter().all(|l| !l.error), "{:?}", plugin.log);
}

#[test]
fn images_meshes_and_places_go_both_ways() {
    let mut s = Stage::with(
        &["edit"],
        r#"
cadmium.action("Go", null, fn()
    let data = []
    for y in 0..4 for x in 0..4 push(data, x / 3) push(data, 0) push(data, y / 3) end end
    let name = cadmium.add_image("Ramp", &< width = 4, height = 4, channels = 3, data = data >, null)?
    let fill = cadmium.add_layer(&< kind = "fill", name = "Ramp" >)?
    cadmium.set_fill(fill, &< textures = &< base_color = name > >)?
    cadmium.select(&< layer = fill >)?
    let mesh = cadmium.mesh(null)?
    let hits = cadmium.pick([[0, 0, 5, 0, 0, -1], [9, 9, 9, 0, 0, 1]])?
    // The place lies between the corners of its triangle in the texture too.
    let within = true
    for axis in 0..2
        let low, high = 9, -9
        for corner in 0..3
            let at = mesh.uvs[mesh.triangles[hits[0].triangle * 3 + corner] * 2 + axis]
            low = math.min(low, at)
            high = math.max(high, at)
        end
        if hits[0].uv[axis] < low - 0.0001 or hits[0].uv[axis] > high + 0.0001 then within = false end
    end
    return &<
        name = name, layer = (cadmium.selection()?.layer == fill),
        corners = len(mesh.positions) / 3, uvs = len(mesh.uvs) / 2, triangles = len(mesh.triangles) / 3,
        within = within, z = hits[0].position[2], up = hits[0].normal[2], miss = (hits[1] == null), uv = hits[0].uv,
    >
end)
"#,
    );
    let gave = s.act("Go").expect("ran");
    assert_eq!(
        (&gave["name"], &gave["layer"], &gave["miss"]),
        (&json!("Ramp"), &json!(true), &json!(true))
    );
    let surface = &s.server.session.ws.as_ref().expect("open").surface;
    let (corners, triangles) = (surface.positions.len(), surface.triangles.len());
    assert_eq!(gave["triangles"], json!(triangles));
    assert_eq!(
        (&gave["corners"], &gave["uvs"]),
        (&json!(corners), &json!(corners))
    );
    assert!(
        (gave["z"].as_f64().expect("z") - 0.5).abs() < 1e-5 && gave["up"] == json!(1),
        "{gave}"
    );
    assert_eq!(gave["within"], json!(true));
    // The place in the texture `pick` tells is the one `paint` takes.
    let uv = gave["uv"].clone();
    s.call("add_layer", json!({ "name": "Dot" }))
        .expect("layer");
    let ray = json!({ "layer": "Dot", "rays": [[0, 0, 5, 0, 0, -1]], "size": 0.1, "base_color": "#ffffff" });
    s.call("paint", ray).expect("painted");
    let by_ray = s.picture();
    s.call("undo", Value::Null).expect("undone");
    s.call(
        "paint",
        json!({ "layer": "Dot", "uvs": [uv], "size": 0.1, "base_color": "#ffffff" }),
    )
    .expect("painted");
    let by_uv = s.picture();
    // (A brush used in the texture is as large as it says there: the middles are the same.)
    let middle = |png: &[u8]| {
        let (w, _, rgba) = cadmium_image_io::decode_rgba8(png).expect("png");
        let white: Vec<usize> = (0..rgba.len() / 4)
            .filter(|i| rgba[i * 4 + 1] > 200)
            .collect();
        assert!(white.len() > 50, "{} texels", white.len());
        let of = |f: &dyn Fn(usize) -> usize| {
            white.iter().map(|&i| f(i) as f64).sum::<f64>() / white.len() as f64
        };
        (of(&|i| i % w as usize), of(&|i| i / w as usize))
    };
    let (a, b) = (middle(&by_ray), middle(&by_uv));
    assert!(
        (a.0 - b.0).abs() < 1.5 && (a.1 - b.1).abs() < 1.5,
        "{a:?} {b:?}"
    );
}

#[test]
fn jobs_are_waited_for() {
    let mut s = Stage::with(
        &["edit"],
        r#"
cadmium.action("Go", null, fn()
    cadmium.set_resolution(256, null)?
    let baked = cadmium.bake(null)?
    let size = cadmium.info()?.texture_sets[0].resolution
    return [size, cadmium.info()?.texture_sets[0].baked, baked.seconds >= 0]
end)
cadmium.action("Endless", null, fn() loop let x = 1 end end)
"#,
    );
    assert_eq!(s.act("Go"), Ok(json!([256, true, true])));
    // One that never ends is stopped by the user.
    let session = &mut s.server.session;
    let ticket = session
        .plugin_work("t.t", Work::Action("Endless".into()))
        .expect("begun");
    let from = Instant::now();
    while session.plugin_working().is_none() {
        session.poll_plugins();
        assert!(from.elapsed() < Duration::from_secs(5));
    }
    let working = session.plugin_working().expect("working");
    assert_eq!(
        (working.id.as_str(), working.label.as_str()),
        ("t.t", "Endless")
    );
    session.stop_plugin("t.t");
    session.wait_for_plugins();
    let result = session.plugin_result(ticket).expect("over");
    assert!(result.expect_err("stopped").is_stopped());
    assert!(session.plugin_working().is_none());
    assert_eq!(s.act("Go").map(|v| v[0].clone()), Ok(json!(256)));
}

/// A session that keeps plugins in `root`, as the application does.
fn keeping(root: &Path) -> Session {
    let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
    s.use_plugins(Folders::in_storage(root));
    s
}

fn settle(s: &mut Session) {
    s.wait_for_plugins();
}

#[test]
fn plugins_are_installed_agreed_to_and_remembered() {
    let root = tempfile::tempdir().expect("dir");
    let (storage, from) = (root.path().join("storage"), root.path().join("from"));
    write(
        &from,
        "a.wear",
        &["edit"],
        "cadmium.action(\"One\", null, fn() end)",
    );
    let mut s = keeping(&storage);
    let id = s.install_plugin(&from).expect("installed");
    assert_eq!(id, "a.wear");
    let status = |s: &Session| s.plugins.get("a.wear").expect("there").status.clone();
    assert_eq!(
        status(&s),
        Status::Off,
        "nothing runs before it was agreed to"
    );
    assert_eq!(s.plugins.not_agreed(&id).len(), 1);
    s.enable_plugin(&id, true);
    settle(&mut s);
    assert_eq!(status(&s), Status::On);
    assert_eq!(s.plugins.actions().count(), 1);
    // It is on the next time too.
    drop(s);
    let mut s = keeping(&storage);
    settle(&mut s);
    assert_eq!(status(&s), Status::On);
    // A new version that wants more is asked about again.
    write(&from, "a.wear", &["edit", "all-files"], "");
    s.install_plugin(&from).expect("installed");
    settle(&mut s);
    assert_eq!(status(&s), Status::Off);
    assert_eq!(s.plugins.not_agreed(&id).len(), 2);
    s.enable_plugin(&id, true);
    settle(&mut s);
    // So is one whose files were changed behind Cadmium's back to want more.
    let file = storage.join("plugins").join("a.wear").join("plugin.json");
    let text = std::fs::read_to_string(&file).expect("manifest");
    std::fs::write(
        &file,
        text.replace("\"all-files\"", "\"all-files\",\"projects\""),
    )
    .expect("changed");
    drop(s);
    let mut s = keeping(&storage);
    settle(&mut s);
    assert_eq!(status(&s), Status::Off);
    s.remove_plugin(&id).expect("removed");
    assert!(s.plugins.list.is_empty() && !file.exists());
    assert!(from.join("main.mg").is_file());
}

#[test]
fn a_changed_file_starts_the_plugin_anew() {
    let root = tempfile::tempdir().expect("dir");
    let folder = root.path().join("work");
    let action = |name: &str| format!("cadmium.action(\"{name}\", null, fn() end)");
    write(&folder, "a.work", &[], &action("One"));
    let mut s = keeping(&root.path().join("storage"));
    let id = s.link_plugin(&folder).expect("linked");
    s.enable_plugin(&id, true);
    settle(&mut s);
    let names =
        |s: &Session| -> Vec<String> { s.plugins.actions().map(|(_, a)| a.name.clone()).collect() };
    assert_eq!(names(&s), ["One"]);
    let changed = |s: &mut Session, text: &str| {
        write(&folder, "a.work", &[], text);
        // (Its time is told apart from the last one's.)
        let file = std::fs::File::options()
            .write(true)
            .open(folder.join("main.mg"))
            .expect("file");
        file.set_modified(SystemTime::now() + Duration::from_secs(s.plugins.next_ticket + 5))
            .expect("time");
        s.plugins.next_ticket += 1;
        s.plugins.looked = Instant::now() - Duration::from_secs(5);
        s.poll_plugins();
        settle(s);
    };
    changed(&mut s, &action("Two"));
    assert_eq!(names(&s), ["Two"]);
    let last = |s: &Session| s.plugins.get(&id).expect("there").log.back().cloned();
    assert_eq!(last(&s).expect("said").text, "Started anew.");
    // With a mistake in it the one before goes on.
    changed(&mut s, "fn (");
    assert_eq!(names(&s), ["Two"]);
    let p = s.plugins.get(&id).expect("there");
    assert!(
        p.trouble.as_ref().is_some_and(|t| &*t.file == "main.mg"),
        "{:?}",
        p.trouble
    );
    changed(&mut s, &action("Three"));
    assert_eq!(names(&s), ["Three"]);
    assert!(s.plugins.get(&id).expect("there").trouble.is_none());
    // The mistake is no longer the last thing said.
    assert_eq!(last(&s).expect("said").text, "Started anew.");
    // Taken out of the list, the author's files stay.
    s.remove_plugin(&id).expect("removed");
    assert!(folder.join("main.mg").is_file());
}

#[test]
fn plugins_use_the_modules_of_others() {
    let root = tempfile::tempdir().expect("dir");
    let plugins = root.path().join("plugins");
    let needs = |folder: &Path, id: &str, version: &str| {
        write(
            folder,
            id,
            &[],
            "import \"a.common/shapes\" as shapes\ncadmium.action(shapes.name, null, fn() end)",
        );
        let file = folder.join("plugin.json");
        let mut m: Value =
            serde_json::from_str(&std::fs::read_to_string(&file).expect("read")).expect("json");
        m["requires"] = json!({ "a.common": version });
        std::fs::write(file, m.to_string()).expect("write");
    };
    needs(&plugins.join("a.user"), "a.user", "1.0");
    needs(&plugins.join("a.newer"), "a.newer", ">=2");
    let mut s = keeping(root.path());
    s.enable_plugin("a.user", true);
    s.enable_plugin("a.newer", true);
    let why = |s: &Session, id: &str| match &s.plugins.get(id).expect("there").status {
        Status::Unfit(why) => why.clone(),
        other => format!("{other:?}"),
    };
    assert!(
        why(&s, "a.user").contains("needs the plugin \u{201c}a.common\u{201d}"),
        "{}",
        why(&s, "a.user")
    );
    write(&plugins.join("a.common"), "a.common", &[], "");
    std::fs::write(
        plugins.join("a.common/shapes.mg"),
        "export const name = \"Round\"",
    )
    .expect("module");
    s.find_plugins();
    settle(&mut s);
    assert_eq!(
        s.plugins
            .actions()
            .map(|(_, a)| a.name.as_str())
            .collect::<Vec<_>>(),
        ["Round"]
    );
    assert!(
        why(&s, "a.newer").contains("1.0.0 is installed"),
        "{}",
        why(&s, "a.newer")
    );
}

/// An extension in Rust, built into the program: the same API, and nothing else.
struct InRust {
    count: u32,
}

impl cadmium_plugins::Extension for InRust {
    fn load(&mut self, api: &mut cadmium_plugins::Api) -> Result<(), Failure> {
        let run = cadmium_plugins::Api::handler(1);
        api.call(
            "action",
            json!({ "name": "Count", "options": null, "run": run }),
        )?;
        Ok(())
    }

    fn call(
        &mut self,
        handler: u32,
        _: Vec<Value>,
        api: &mut cadmium_plugins::Api,
    ) -> Result<Value, Failure> {
        assert_eq!(handler, 1);
        self.count += 1;
        let layer = api.call(
            "add_layer",
            json!({ "name": format!("Layer of Rust {}", self.count) }),
        )?;
        api.call("set_layer", json!({ "layer": layer, "opacity": 0.5 }))?;
        Ok(json!(self.count))
    }
}

#[test]
fn an_extension_in_rust_has_the_same_api() {
    let mut s = Stage::new();
    let manifest = r#"{"id": "a.rust", "name": "Rust", "version": "1.0.0", "api": 1, "main": "-.mg", "permissions": ["edit"]}"#;
    let manifest = Manifest::parse(manifest).expect("manifest");
    s.server
        .session
        .add_extension(manifest, || InRust { count: 0 });
    s.server.session.wait_for_plugins();
    let steps = s.steps();
    for wanted in [1, 2] {
        let count = json!({ "plugin": "a.rust", "action": "Count" });
        assert_eq!(s.call("run_plugin_action", count), Ok(json!(wanted)));
    }
    assert_eq!(s.steps(), steps + 2);
    assert_eq!(s.layers()[0], "Layer of Rust 2");
}

#[test]
fn a_new_plugin_passes_its_own_tests() {
    let root = tempfile::tempdir().expect("dir");
    let folder = root.path().join("coat");
    cadmium_plugins::sdk::new_plugin(
        &folder,
        "me.dark-coat",
        "Dark coat",
        "0.0.1",
        &authors::command_about,
    )
    .expect("made");
    let more = r#"import "cadmium"
export fn test_the_amount_is_the_opacity()
    cadmium.set_row("Dark coat", "Amount", 0.25)?
    cadmium.run_action("Add a dark coat")?
    assert(cadmium.info()?.texture_sets[0].layers[0].opacity == 0.25, "as the slider says")
end
export fn test_that_fails()
    cadmium.run_action("Nothing")?
end
fn test_hidden() end
"#;
    std::fs::write(folder.join("tests").join("more.mg"), more).expect("tests");
    let tested = authors::test_plugin(&folder, &[]).expect("tested");
    let told: Vec<(&str, bool)> = tested
        .iter()
        .map(|t| (t.name.as_str(), t.result.is_ok()))
        .collect();
    assert_eq!(
        told,
        [
            ("coat.test_the_coat_is_a_fill_layer", true),
            ("more.test_that_fails", false),
            ("more.test_the_amount_is_the_opacity", true),
        ],
        "{tested:?}"
    );
    let why = tested[1].result.as_ref().expect_err("failed");
    assert!(why.contains("adds no \u{201c}Nothing\u{201d}"), "{why}");
}

#[test]
fn the_api_is_the_scripting_s_commands() {
    use cadmium_plugins::api::{Answers, FUNCTIONS, NOT_GIVEN};
    let commands = crate::script::COMMANDS;
    for f in FUNCTIONS.iter().filter(|f| f.answers == Answers::Command) {
        assert!(
            commands.iter().any(|(n, _)| *n == f.command()),
            "{}",
            f.name
        );
        let Some(known) = crate::script::parameters(f.command()) else {
            // (It takes any setting by name.)
            continue;
        };
        for (name, _) in f.takes {
            assert!(known.contains(name), "{}: {name}", f.name);
        }
        let more = known.iter().any(|k| !f.takes.iter().any(|(n, _)| n == k));
        assert_eq!(more, f.options, "{}: {known:?}", f.name);
    }
    for (name, _) in commands {
        let given = FUNCTIONS
            .iter()
            .any(|f| f.command() == *name && f.answers == Answers::Command);
        let kept = NOT_GIVEN.iter().any(|(n, _)| n == name) || name.contains("plugin");
        assert!(
            given != kept,
            "\u{201c}{name}\u{201d} is neither given to plugins nor kept from them"
        );
    }
}

/// A step a plugin's tool began is over when the user leaves the tool, or turns the plugin off, in the
/// middle of a stroke.
#[test]
fn a_stroke_that_is_broken_off_is_a_step_too() {
    let tool = r#"
cadmium.tool("Rivets", &<
    symbol = "R",
    press = fn(at) cadmium.add_layer(&< name = "Pressed" >)? end,
    release = fn(stroke) cadmium.add_layer(&< name = "Released" >)? end,
>)
"#;
    let mut s = Stage::with(&["edit"], tool);
    let press = |s: &mut Stage| {
        let session = &mut s.server.session;
        session.use_plugin_tool("t.t", "Rivets");
        session.plugins.stroke = Some(Default::default());
        session
            .plugin_work("t.t", Work::Press("Rivets".into(), json!({})))
            .expect("pressed");
        session.wait_for_plugins();
        assert!(session.plugins.holder.is_some(), "it goes on");
    };
    let open = |s: &Stage| {
        let ws = s.server.session.ws.as_ref().expect("open");
        ws.history.group_start().is_some() || s.server.session.plugins.holder.is_some()
    };
    let steps = s.steps();
    press(&mut s);
    s.server.session.set_tool(crate::settings::ToolKind::Erase);
    s.server.session.wait_for_plugins();
    assert!(!open(&s));
    assert_eq!(s.steps(), steps + 1);
    assert!(
        s.layers().contains(&"Released".to_owned()),
        "it hears of the end"
    );
    s.call("undo", Value::Null).expect("undone");
    press(&mut s);
    s.server.session.enable_plugin("t.t", false);
    s.server.session.poll_plugins();
    assert!(!open(&s));
    assert_eq!(s.steps(), steps + 1);
    assert!(s.layers().contains(&"Pressed".to_owned()));
}

/// What a plugin does after it opened another project is one step there.
#[test]
fn steps_in_a_project_a_plugin_opened_are_one() {
    let mut s = Stage::with(
        &["edit", "projects"],
        r#"
cadmium.action("Go", null, fn()
    cadmium.add_layer(&< name = "Before" >)?
    cadmium.open("fixture:cube", &< resolution = 64 >)?
    cadmium.add_layer(&< name = "One" >)?
    cadmium.add_layer(&< name = "Two" >)?
end)
"#,
    );
    s.act("Go").expect("ran");
    assert_eq!(s.steps(), 1);
    s.call("undo", Value::Null).expect("undone");
    assert!(!s.layers().contains(&"One".to_owned()));
}

/// Every function that waits for an event is called.
#[test]
fn all_functions_of_an_event_are_called() {
    let mut s = Stage::with(
        &[],
        r#"
let all = []
cadmium.on("changed", fn(e) push(all, "a") end)
cadmium.on("changed", fn(e) push(all, "b") end)
cadmium.action("Heard", null, fn() return all end)
"#,
    );
    let session = &mut s.server.session;
    for _ in 0..3 {
        let event = json!({ "event": "changed", "texture_set": null });
        session.tell_plugins(event, None);
    }
    assert_eq!(s.act("Heard"), Ok(json!(["a", "b"])));
}

/// A file that comes with a plugin names no more than the plugin may read.
#[test]
fn files_that_come_with_a_plugin_open_no_others() {
    let secret = tempfile::tempdir().expect("dir");
    let outside = secret.path().join("secret.mtl");
    std::fs::write(&outside, "newmtl Secret").expect("file");
    let mut s = Stage::new();
    let folder = s.root.path().join("t.t");
    std::fs::create_dir_all(&folder).expect("dir");
    let obj = |mtl: &str| {
        format!(
            "mtllib {mtl}\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl Secret\nf 1/1 2/2 3/3\n"
        )
    };
    let named = outside.display().to_string().replace('\\', "/");
    std::fs::write(folder.join("trap.obj"), obj(&named)).expect("file");
    std::fs::write(folder.join("fine.obj"), obj("own.mtl")).expect("file");
    std::fs::write(folder.join("own.mtl"), "newmtl Secret").expect("file");
    s.load(
        "t.t",
        &["projects"],
        r#"
cadmium.action("Trap", null, fn() cadmium.open("trap.obj", null)? end)
cadmium.action("Fine", null, fn() cadmium.open("fine.obj", null)? end)
"#,
    )
    .expect("loaded");
    let e = s.act("Trap").expect_err("refused");
    assert!(e.contains("may not"), "{e}");
    s.act("Fine").expect("opened");
}

/// Two plugins that ask at the same time are answered one after the other.
#[test]
fn questions_wait_for_each_other() {
    let ask = r#"
let said = null
cadmium.action("Ask", null, fn() said = cadmium.ask("Well?", null) return said end)
"#;
    let mut s = Stage::with(&[], ask);
    s.load("t.other", &[], ask).expect("loaded");
    let session = &mut s.server.session;
    session.plugins.headless = false;
    let one = session
        .plugin_work("t.t", Work::Action("Ask".into()))
        .expect("asked");
    let two = session
        .plugin_work("t.other", Work::Action("Ask".into()))
        .expect("asked");
    let mut asked = Vec::new();
    let until = Instant::now() + Duration::from_secs(10);
    while asked.len() < 2 && Instant::now() < until {
        session.poll_plugins();
        if let Some(q) = session.plugins.question.clone() {
            // (The other has had time to ask.)
            for _ in 0..5 {
                session.poll_plugins();
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(session.plugins.question.as_ref(), Some(&q));
            asked.push(q.id);
            session.answer_plugin(Some(0));
        }
    }
    asked.sort();
    assert_eq!(asked, ["t.other", "t.t"]);
    let (mut a, mut b) = (None, None);
    while (a.is_none() || b.is_none()) && Instant::now() < until {
        session.poll_plugins();
        a = a.or_else(|| session.plugin_result(one));
        b = b.or_else(|| session.plugin_result(two));
    }
    assert!(matches!((a, b), (Some(Ok(_)), Some(Ok(_)))));
}

/// A click on a row that is another one by the time the plugin hears of it does nothing.
#[test]
fn a_click_is_for_the_row_that_was_shown() {
    let mut s = Stage::with(
        &[],
        r#"
let done = []
let first = true
cadmium.panel("P", null, fn()
    let name = first and "Keep" or "Delete"
    first = false
    return [cadmium.button(name, fn() push(done, name) end)]
end)
cadmium.action("Done", null, fn() return done end)
"#,
    );
    let place = Place {
        kind: PlaceKind::Panel,
        name: "P".into(),
    };
    let session = &mut s.server.session;
    session.look_at_rows("t.t", &place);
    session.wait_for_plugins();
    session
        .plugin_work("t.t", Work::Rows(place.clone()))
        .expect("made anew");
    session
        .change_plugin_row("t.t", &place, 0, 0, None)
        .expect("clicked");
    session.wait_for_plugins();
    assert_eq!(s.act("Done"), Ok(json!([])));
    let session = &mut s.server.session;
    session
        .change_plugin_row("t.t", &place, 0, 0, None)
        .expect("clicked");
    session.wait_for_plugins();
    assert_eq!(s.act("Done"), Ok(json!(["Delete"])));
}
