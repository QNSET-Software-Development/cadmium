//! Scripts run as plugins, with a stand-in for Cadmium that answers what they ask.

use cadmium_plugins::{
    Failure, Here, Manifest, Message, Next, Package, Permission, Running, Script,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct Stage {
    running: Running,
    asked: Vec<(String, Value)>,
    printed: Vec<String>,
}

fn package(folder: &Path, id: &str, files: &[(&str, &str)]) -> Package {
    for (name, text) in files {
        let path = folder.join(name);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("dir");
        std::fs::write(path, text).expect("file");
    }
    let manifest = format!(
        r#"{{"id": "{id}", "name": "T", "version": "1.0.0", "api": 1, "main": "main.mg", "permissions": ["edit"]}}"#
    );
    Package {
        folder: folder.to_owned(),
        manifest: Manifest::parse(&manifest).expect("manifest"),
    }
}

impl Stage {
    fn start(
        package: Package,
        libraries: BTreeMap<String, Package>,
    ) -> (Stage, Result<(), Failure>) {
        let here = Here {
            permissions: package.manifest.permissions.clone(),
            ..Default::default()
        };
        let running = Running::start("test", here, Arc::new(|| {}), move |_| {
            Script::new(package, libraries, "0.0.1")
        })
        .expect("started");
        let mut stage = Stage {
            running,
            asked: Vec::new(),
            printed: Vec::new(),
        };
        let loaded = match stage.next() {
            Message::Loaded(r) => r,
            other => panic!("{other:?}"),
        };
        (stage, loaded)
    }

    fn of(main: &str) -> (tempfile::TempDir, Stage, Result<(), Failure>) {
        let root = tempfile::tempdir().expect("dir");
        let (stage, loaded) = Stage::start(
            package(root.path(), "a.t", &[("main.mg", main)]),
            Default::default(),
        );
        (root, stage, loaded)
    }

    /// The next message that is not answered here: every question gets itself as its answer, but
    /// `delete_layer`, which fails.
    fn next(&mut self) -> Message {
        loop {
            match self.running.next(Duration::from_secs(20)) {
                Next::Message(Message::Asked { name, params }) => {
                    self.running.answer(match name.as_str() {
                        "delete_layer" => Err("no such layer".to_owned().into()),
                        _ => Ok(json!({ "did": name, "with": params })),
                    });
                    self.asked.push((name, params));
                }
                Next::Message(Message::Printed(text)) => self.printed.push(text),
                Next::Message(other) => return other,
                other => panic!("{other:?}"),
            }
        }
    }

    fn call(&mut self, handler: u32, args: Vec<Value>) -> Result<Value, Failure> {
        self.running.call(handler, args);
        match self.next() {
            Message::Returned(r) => r,
            other => panic!("{other:?}"),
        }
    }

    /// The number of the function the `n`th thing the plugin added is run with.
    fn handler(&self, n: usize, key: &str) -> u32 {
        cadmium_plugins::handler_in(&self.asked[n].1[key]).expect("a function")
    }
}

#[test]
fn a_script_adds_actions_and_asks_for_what_it_needs() {
    let (_root, mut s, loaded) = Stage::of(
        r##"
import "cadmium"
cadmium.action("Go", &< shortcut = "Ctrl+G" >, fn()
    let made = cadmium.add_layer(&< kind = "fill", at = [1, 2.5, -3], deep = &< on = true, off = null > >)?
    print("made", made.did, made["with"].at)
    return made["with"]
end)
cadmium.action("Fail", null, fn()
    cadmium.delete_layer("Rust", null)?
    print("not reached")
end)
cadmium.action("Go on", null, fn()
    let gone, err = cadmium.delete_layer("Rust", null)
    return [gone, err.kind, err.message]
end)
"##,
    );
    assert_eq!(loaded, Ok(()));
    assert_eq!(s.asked.len(), 3);
    assert_eq!(s.asked[0].1["shortcut"], json!(null));
    assert_eq!(s.asked[0].1["options"]["shortcut"], json!("Ctrl+G"));
    let (go, fail, on) = (
        s.handler(0, "run"),
        s.handler(1, "run"),
        s.handler(2, "run"),
    );
    let made = s.call(go, vec![]).expect("ran");
    assert_eq!(
        made,
        json!({ "kind": "fill", "at": [1, 2.5, -3], "deep": { "on": true, "off": null } })
    );
    assert_eq!(s.printed, ["made  add_layer  [1, 2.5, -3]"]);
    let e = s.call(fail, vec![]).expect_err("failed");
    assert_eq!((e.message.as_str(), &*e.file), ("no such layer", ""));
    // It goes on after an error, and an error can be dealt with.
    let gone = s.call(on, vec![]).expect("ran");
    assert_eq!(gone, json!([null, "CadmiumError", "no such layer"]));
}

#[test]
fn errors_say_where_they_are() {
    let (_r, _s, loaded) = Stage::of("import \"cadmium\"\nlet x = \nfn (");
    let e = loaded.expect_err("refused");
    assert_eq!(
        (e.kind.as_str(), &*e.file),
        ("CompileError", "main.mg"),
        "{e:?}"
    );
    let (_r, _s, loaded) = Stage::of("fn f(x)\n    return x.a.b + 1\nend\nf(&< >)");
    let e = loaded.expect_err("refused");
    assert_eq!((&*e.file, e.line), ("main.mg", 2), "{e:?}");
    assert!(e.trace.iter().any(|t| t.contains("main.mg:4")), "{e:?}");
    assert!(e.to_string().starts_with("main.mg:2: "), "{e}");
    // A strict file has its types checked.
    let (_r, _s, loaded) = Stage::of("!strict\nlet x: number = \"a\"\n");
    let e = loaded.expect_err("refused");
    assert!(e.line == 2 && e.kind == "CompileError", "{e:?}");
}

#[test]
fn a_script_cannot_reach_outside() {
    let (_r, s, loaded) = Stage::of(
        r#"
fn says(what, gave, err) print(what, gave, err != null and err.kind) end
let a, b = fs.read("C:/Windows/win.ini")
says("read", a, b)
a, b = io.read_file("C:/Windows/win.ini")
says("read_file", a, b)
a, b = fs.write("x.txt", "x")
says("write", a, b)
a, b = os.getenv("PATH")
says("getenv", a, b)
a, b = vm.spawn("x.mg")
says("spawn", a, b)
a, b = input("?")
says("input", a, b)
a, b = io.read_line()
says("read_line", a, b)
"#,
    );
    assert_eq!(loaded, Ok(()));
    assert_eq!(s.printed.len(), 7);
    for line in &s.printed {
        assert!(line.ends_with("null  PermissionError"), "{line}");
    }
    let (_r, _s, loaded) = Stage::of("import \"stdio.h\"");
    assert!(loaded.expect_err("refused").message.contains("sandbox"));
    let (_r, _s, loaded) = Stage::of("import \"../other/main\"");
    assert!(loaded.is_err());
}

#[test]
fn a_permission_that_was_not_asked_for_is_missing() {
    let (_r, mut s, loaded) = Stage::of(
        "import \"cadmium\"\ncadmium.action(\"Go\", null, fn() cadmium.open(\"x\", null)? end)",
    );
    assert_eq!(loaded, Ok(()));
    let go = s.handler(0, "run");
    let e = s.call(go, vec![]).expect_err("refused");
    assert!(
        e.kind == "PermissionError" && e.message.contains("\u{201c}projects\u{201d}"),
        "{e:?}"
    );
    assert_eq!(s.asked.len(), 1);
    assert_eq!(Permission::Projects.key(), "projects");
}

#[test]
fn a_script_that_never_ends_is_stopped_and_goes_on() {
    let (_r, mut s, _) = Stage::of(
        r#"
import "cadmium"
cadmium.action("Loop", null, fn() loop let x = 1 end end)
cadmium.action("Hoard", null, fn() let a = [] loop push(a, "x" + tostring(len(a))) end end)
cadmium.action("Deep", null, fn() let d = &< > d.d = d return d end)
cadmium.action("Fine", null, fn() return 7 end)
"#,
    );
    let at = |s: &Stage, n| s.handler(n, "run");
    let (forever, hoard, deep, fine) = (at(&s, 0), at(&s, 1), at(&s, 2), at(&s, 3));
    s.running.call(forever, vec![]);
    assert_eq!(s.running.next(Duration::from_millis(100)), Next::Nothing);
    let from = Instant::now();
    s.running.stop();
    let Message::Returned(Err(e)) = s.next() else {
        panic!("it returned")
    };
    assert!(
        e.is_stopped() && from.elapsed() < Duration::from_secs(2),
        "{e:?}"
    );
    assert_eq!(s.call(fine, vec![]), Ok(json!(7)));
    assert_eq!(s.call(hoard, vec![]).expect_err("full").kind, "MemoryError");
    assert!(
        s.call(deep, vec![])
            .expect_err("deep")
            .message
            .contains("too deep")
    );
    assert_eq!(s.call(fine, vec![]), Ok(json!(7)));
}

#[test]
fn functions_in_rows_last_until_the_next_rows() {
    let (_r, mut s, _) = Stage::of(
        r#"
import "cadmium"
let amount = 1
cadmium.panel("P", null, fn()
    return [cadmium.slider("Amount", amount, &< max = 10 >, fn(v) amount = v end)]
end)
"#,
    );
    let rows = s.handler(0, "rows");
    let change = |v: &Value| cadmium_plugins::handler_in(&v[0]["change"]).expect("a function");
    let first = s.call(rows, vec![]).expect("rows");
    s.call(change(&first), vec![json!(4)]).expect("changed");
    let second = s.call(rows, vec![]).expect("rows");
    assert_eq!(second[0]["value"], json!(4));
    assert!(
        s.call(change(&first), vec![json!(5)]).is_err(),
        "the old one is gone"
    );
    s.call(change(&second), vec![json!(6)]).expect("changed");
}

#[test]
fn coroutines_and_modules_of_the_plugin_use_the_api() {
    let root = tempfile::tempdir().expect("dir");
    let library = package(
        &root.path().join("common"),
        "a.common",
        &[
            ("main.mg", ""),
            (
                "shapes.mg",
                "import \"sizes\"\nexport fn side() return sizes.one * 2 end",
            ),
            (
                "sizes.mg",
                "export fn unused() return 0 end\nexport const one = 21",
            ),
        ],
    );
    let plugin = package(
        &root.path().join("t"),
        "a.t",
        &[
            (
                "main.mg",
                r#"
import "cadmium"
import "lib/steps" as steps
import "a.common/shapes" as shapes
cadmium.action("Go", null, fn()
    let co = coroutine.create(fn()
        coroutine.yield("own")
        let info = cadmium.info()?
        coroutine.yield(info.did)
        return steps.last()
    end)
    let all = [coroutine.resume(co), coroutine.resume(co), coroutine.resume(co), shapes.side()]
    task.run(fn() print("later") end)
    print("now")
    return all
end)
"#,
            ),
            (
                "lib/steps.mg",
                "import \"more\"\nexport fn last() return more.word end",
            ),
            ("lib/more.mg", "export const word = \"last\""),
        ],
    );
    let (mut s, loaded) = Stage::start(plugin, [("a.common".to_owned(), library)].into());
    assert_eq!(loaded, Ok(()));
    let go = s.handler(0, "run");
    assert_eq!(s.call(go, vec![]), Ok(json!(["own", "info", "last", 42])));
    assert_eq!(s.printed, ["now", "later"]);
}

#[test]
fn mathematics_and_large_lists_are_as_they_should_be() {
    let (_r, mut s, _) = Stage::of(
        r#"
import "cadmium"
cadmium.action("Sum", null, fn(all)
    let sum = 0
    for v in all sum += v end
    return [len(all), sum]
end)
cadmium.action("Make", null, fn(n)
    let out = []
    for i in 0..n push(out, i * 0.5) end
    return out
end)
cadmium.action("Math", null, fn()
    return [math.sin(1), math.pow(2, 0.5), math.atan2(1, 2), math.exp(1), math.random()]
end)
"#,
    );
    let (sum, make, math) = (
        s.handler(0, "run"),
        s.handler(1, "run"),
        s.handler(2, "run"),
    );
    let n = 200_003;
    let all: Vec<Value> = (0..n).map(|i| json!(i)).collect();
    let from = Instant::now();
    let whole = i64::from(n) * i64::from(n - 1) / 2;
    assert_eq!(s.call(sum, vec![json!(all)]), Ok(json!([n, whole])));
    let made = s.call(make, vec![json!(n)]).expect("made");
    assert_eq!(made.as_array().map(Vec::len), Some(n as usize));
    assert_eq!(made[200_001], json!(100_000.5));
    assert!(
        from.elapsed() < Duration::from_secs(5),
        "{:?}",
        from.elapsed()
    );
    let values = s.call(math, vec![]).expect("values");
    // (To the last bit: the same on every computer.)
    for (i, wanted) in [
        libm::sin(1.0),
        libm::pow(2.0, 0.5),
        libm::atan2(1.0, 2.0),
        libm::exp(1.0),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(values[i].as_f64(), Some(wanted), "{i}");
    }
}
