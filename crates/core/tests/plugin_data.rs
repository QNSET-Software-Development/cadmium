//! What plugins bring without code, and graphs: offered with Cadmium's own while the plugin is on.
//! (A program of its own, and one test at a time: the ready-made graphs are the whole program's.)

use cadmium_core::plugins::{Folders, Status};
use cadmium_core::session::Session;
use cadmium_core::user_library::Entry;
use serde_json::json;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Held by a test whose plugins bring graphs.
fn alone() -> MutexGuard<'static, ()> {
    static ALONE: Mutex<()> = Mutex::new(());
    ALONE.lock().unwrap_or_else(PoisonError::into_inner)
}

fn write(folder: &Path, files: &[(&str, &[u8])]) {
    for (name, bytes) in files {
        let path = folder.join(name);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("dir");
        std::fs::write(path, bytes).expect("file");
    }
}

#[test]
fn graphs_materials_and_environments_come_and_go_with_their_plugin() {
    let _alone = alone();
    let root = tempfile::tempdir().expect("dir");
    // A material as the library writes it.
    let mut server = cadmium_core::script::ScriptServer::new(None);
    let mut call = |method: &str, params| server.call(method, &params).expect(method);
    call("open", json!({ "path": "fixture:cube", "resolution": 128 }));
    let layer = call("add_layer", json!({ "kind": "fill", "name": "Slime" }));
    call(
        "set_fill",
        json!({ "layer": layer, "base_color": "#30ff40" }),
    );
    let material = root.path().join("slime.cdmat");
    call(
        "save_material",
        json!({ "layer": layer, "path": material, "name": "Slime" }),
    );
    let mut graph = call("get_graph", json!({ "graph": "Brick Wall" }));
    graph["name"] = json!("Slimy Bricks");

    let plugins = root.path().join("plugins");
    let data = plugins.join("a.pack");
    let manifest = r#"{"id": "a.pack", "name": "Slime pack", "version": "1.0.0", "api": 1}"#;
    write(
        &data,
        &[
            ("plugin.json", manifest.as_bytes()),
            (
                "materials/slime.cdmat",
                &std::fs::read(&material).expect("material"),
            ),
            ("graphs/bricks.json", graph.to_string().as_bytes()),
            ("graphs/broken.json", b"{}"),
            ("environments/swamp.hdr", b"#?RADIANCE\n"),
        ],
    );
    let code =
        r#"{"id": "a.code", "name": "Code", "version": "1.0.0", "api": 1, "main": "main.mg"}"#;
    let main = r#"import "cadmium"
cadmium.add_graph(&< name = "Flat Grey", nodes = [
    &< id = 1, kind = "output", channel = "roughness", inputs = &< value = 0.5 > >,
] >, &< group = "Mine" >)
let gone, err = cadmium.add_graph(&< name = "Bad", nodes = [&< id = 1, kind = "nothing" >] >, null)
print(err != null and "refused" or "taken")
"#;
    write(
        &plugins.join("a.code"),
        &[
            ("plugin.json", code.as_bytes()),
            ("main.mg", main.as_bytes()),
        ],
    );

    let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
    // (One of the user's own has the name already.)
    let own = cadmium_core::library::UserMaterial {
        name: "Slime".into(),
        group: String::new(),
        tags: String::new(),
        images: Vec::new(),
        graphs: Vec::new(),
        channel_names: Default::default(),
        plugin: String::new(),
        layer: cadmium_document::Layer::fill(
            cadmium_document::LayerId(0),
            "Slime",
            Default::default(),
        ),
    };
    s.settings.library.add_material(own.clone());
    s.use_plugins(Folders::in_storage(root.path()));
    let graphs = || cadmium_core::graphs::presets().len();
    let before = graphs();
    s.enable_plugin("a.pack", true);
    s.enable_plugin("a.code", true);
    s.wait_for_plugins();
    let status = |s: &Session, id: &str| s.plugins.get(id).expect("there").status.clone();
    assert_eq!(
        (status(&s, "a.pack"), status(&s, "a.code")),
        (Status::On, Status::On)
    );
    assert_eq!(graphs(), before + 2);
    let named = |n: &str| cadmium_core::graphs::preset(n);
    assert!(named("Slimy Bricks").is_some());
    assert_eq!(named("flat grey").expect("offered").group, "Mine");
    let log = |s: &Session, id: &str| -> Vec<String> {
        let p = s.plugins.get(id).expect("there");
        p.log.iter().map(|l| l.text.clone()).collect()
    };
    assert!(
        log(&s, "a.pack")[0].contains("broken.json"),
        "{:?}",
        log(&s, "a.pack")
    );
    assert_eq!(log(&s, "a.code"), ["refused"]);
    // The user's own keeps its name, and the plugin's gets another.
    let names = |s: &Session| -> Vec<(String, String)> {
        let all = s.settings.library.materials.iter();
        all.map(|m| (m.name.clone(), m.group.clone())).collect()
    };
    let slime = ("Slime".to_owned(), String::new());
    assert_eq!(
        names(&s),
        [slime.clone(), ("Slime 2".into(), "Slime pack".into())]
    );
    assert_eq!(s.settings.library.materials[0], own);
    assert_eq!(
        s.delete_from_library(Entry::MyMaterial(1)),
        None,
        "it is the plugin's"
    );
    let swamp = |s: &Session| s.environments.entries().iter().any(|e| e.id == "swamp.hdr");
    assert!(swamp(&s));
    // Looked at again, nothing comes twice.
    s.find_plugins();
    s.wait_for_plugins();
    assert_eq!((names(&s).len(), graphs()), (2, before + 2));
    for id in ["a.pack", "a.code"] {
        s.enable_plugin(id, false);
    }
    assert_eq!(
        (names(&s), graphs(), swamp(&s)),
        (vec![slime], before, false)
    );
}

/// The examples in the repository, tested with their own tests.
#[test]
fn the_example_plugins_pass_their_tests() {
    let _alone = alone();
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins");
    let mut seen = 0;
    for entry in std::fs::read_dir(examples).expect("examples") {
        let folder = entry.expect("entry").path();
        if !folder.join("plugin.json").is_file() {
            continue;
        }
        seen += 1;
        let tested = cadmium_core::plugins::authors::test_plugin(&folder, &[]).expect("tested");
        assert!(!tested.is_empty(), "{}", folder.display());
        for t in tested {
            assert_eq!(t.result, Ok(()), "{}: {}", folder.display(), t.name);
        }
    }
    assert!(seen >= 3, "{seen}");
}

/// The reference in the documentation is made from the list of functions.
#[test]
fn the_reference_is_up_to_date() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/plugins/api.md");
    let there = std::fs::read_to_string(&file).expect("docs/plugins/api.md");
    let made = cadmium_plugins::sdk::reference(&cadmium_core::plugins::authors::command_about);
    assert!(
        there.replace("\r\n", "\n") == made,
        "write it again: cadmium-cli --plugin reference > docs/plugins/api.md"
    );
}
