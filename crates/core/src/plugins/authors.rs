//! For the authors of plugins, on the command line: `cadmium-cli --plugin new | check | test |
//! pack | reference`.

use super::runs::Work;
use super::{Plugin, Status};
use crate::script::{COMMANDS, ScriptServer};
use cadmium_plugins::{Package, package, sdk};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const USAGE: &str = "usage:
  cadmium-cli --plugin new <folder> <author.plugin-id> [name]    start a new plugin
  cadmium-cli --plugin check <folder>                            look for mistakes without running it
  cadmium-cli --plugin test <folder> [with other plugins ...]    run the tests in its folder tests
  cadmium-cli --plugin pack <folder> [file.cdplugin]             make a package to share
  cadmium-cli --plugin reference                                 print the API reference (Markdown)";

/// What a command of the scripting does, as `help` says it.
pub fn command_about(name: &str) -> Option<String> {
    let (_, about) = COMMANDS.iter().find(|(n, _)| *n == name)?;
    Some((*about).to_owned())
}

/// Runs `cadmium-cli --plugin` with `args`; its exit code.
pub fn run(args: &[String]) -> i32 {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let done = match args.as_slice() {
        ["new", folder, id] => new(folder, id, id.rsplit('.').next().unwrap_or(id)),
        ["new", folder, id, name] => new(folder, id, name),
        ["check", folder] => check(Path::new(folder)),
        ["test", folder, others @ ..] => return test(Path::new(folder), others),
        ["pack", folder] => pack(Path::new(folder), None),
        ["pack", folder, file] => pack(Path::new(folder), Some(PathBuf::from(file))),
        ["reference"] => {
            print!("{}", sdk::reference(&command_about));
            Ok(())
        }
        _ => {
            eprintln!("{USAGE}");
            return 2;
        }
    };
    match done {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

fn new(folder: &str, id: &str, name: &str) -> Result<(), String> {
    sdk::new_plugin(
        Path::new(folder),
        id,
        name,
        env!("CARGO_PKG_VERSION"),
        &command_about,
    )?;
    println!("Made {folder}: plugin.json, main.mg, tests/coat.mg.");
    println!("Use it in Cadmium: Plugins, Manage plugins, Add from folder.");
    Ok(())
}

fn check(folder: &Path) -> Result<(), String> {
    let p = Package::read(folder)?;
    let cadmium = super::Plugins::default().cadmium;
    if let Some(why) = p.manifest.unfit(&cadmium) {
        println!("Note: {why}");
    }
    for id in p.manifest.requires.keys() {
        println!("Note: what it imports of \u{201c}{id}\u{201d} is not looked at.");
    }
    // (Magnesium has shown them, with the lines they are in.)
    cadmium_plugins::script::check(&p, &BTreeMap::new())
        .map_err(|all| format!("{} found.", crate::words::counted(all.len(), "mistake")))?;
    for file in p.data_files("graphs", &["json"]) {
        let text = std::fs::read_to_string(&file).map_err(|e| e.to_string())?;
        serde_json::from_str(&text)
            .map_err(|e| e.to_string())
            .and_then(|v| super::asks::graph_of(&v, &Ok(p.clone())))
            .map_err(|e| format!("{}: {e}", file.display()))?;
    }
    println!(
        "{} {}: no mistakes found.",
        p.manifest.name, p.manifest.version
    );
    Ok(())
}

fn pack(folder: &Path, file: Option<PathBuf>) -> Result<(), String> {
    let m = Package::read(folder)?.manifest;
    let file = file
        .unwrap_or_else(|| PathBuf::from(format!("{}-{}.{}", m.id, m.version, package::EXTENSION)));
    package::pack(folder, &file)?;
    println!("Wrote {}.", file.display());
    Ok(())
}

/// What came of one test.
#[derive(Debug, Clone, PartialEq)]
pub struct Tested {
    /// `file.test_name`.
    pub name: String,
    pub result: Result<(), String>,
    pub seconds: f32,
}

/// Runs the tests of the plugin in `folder`, each on a new project of a cube, with the plugins in
/// `others` loaded before it.
pub fn test_plugin(folder: &Path, others: &[&str]) -> Result<Vec<Tested>, String> {
    let mut server = ScriptServer::new(None);
    for path in others {
        let allow = json!(["edit", "projects", "files", "all-files"]);
        server.call("load_plugin", &json!({ "path": path, "allow": allow }))?;
    }
    let s = &mut server.session;
    s.plugins.testing = true;
    let id = s.link_plugin(folder)?;
    s.enable_plugin(&id, true);
    s.wait_for_plugins();
    let started = s.plugins.get(&id).ok_or("the plugin is gone")?;
    match &started.status {
        Status::On => {}
        Status::Unfit(why) => return Err(why.clone()),
        Status::Failed(_) => {
            let said = started.log.back().map(|l| l.text.clone());
            return Err(said.unwrap_or_else(|| "it did not start".into()));
        }
        Status::Off | Status::Starting => return Err("it did not start".into()),
    }
    let tests = started.adds().map(|a| a.tests.clone()).unwrap_or_default();
    let mut out = Vec::new();
    for (file, name, run) in tests {
        server.call(
            "open",
            &json!({ "path": "fixture:cube", "resolution": 256 }),
        )?;
        let s = &mut server.session;
        let from = Instant::now();
        let ticket = s.plugin_work(&id, Work::Test(run))?;
        let result = loop {
            s.poll_job();
            s.poll_plugins();
            if let Some(r) = s.plugin_result(ticket) {
                break r.map(|_| ()).map_err(|_| {
                    let said = s.plugins.get(&id).and_then(last_error);
                    said.unwrap_or_else(|| "it failed".into())
                });
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        out.push(Tested {
            name: format!("{file}.{name}"),
            result,
            seconds: from.elapsed().as_secs_f32(),
        });
    }
    Ok(out)
}

fn last_error(p: &Plugin) -> Option<String> {
    p.log.iter().rev().find(|l| l.error).map(|l| l.text.clone())
}

fn test(folder: &Path, others: &[&str]) -> i32 {
    match test_plugin(folder, others) {
        Err(e) => {
            eprintln!("{e}");
            1
        }
        Ok(tests) if tests.is_empty() => {
            eprintln!("There are no tests: functions whose names start with test_, in tests/*.mg.");
            1
        }
        Ok(tests) => {
            for t in &tests {
                match &t.result {
                    Ok(()) => println!("ok      {} ({:.2} s)", t.name, t.seconds),
                    Err(e) => println!("FAILED  {}\n    {}", t.name, e.replace('\n', "\n    ")),
                }
            }
            let failed = tests.iter().filter(|t| t.result.is_err()).count();
            println!("{} passed, {failed} failed", tests.len() - failed);
            i32::from(failed > 0)
        }
    }
}
