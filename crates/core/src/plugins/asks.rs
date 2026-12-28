//! Doing what plugins ask for.

use super::runs::{Kept, Question, Waits};
use super::{Action, Adds, Exporter, Importer, Panel, Shown, Tool};
use crate::dialog::FileDialog;
use crate::files::ImageFile;
use crate::keymap::{Binding, Key};
use crate::script::{Commands, Step};
use crate::session::{Level, Session};
use crate::workspace::{FIXTURE_PREFIX, Hit, Workspace};
use cadmium_graph::{Graph, GraphId};
use cadmium_plugins::access::Access;
use cadmium_plugins::api::{self, Answers, Function};
use cadmium_plugins::{Failure, Package, Permission, handler_in};
use glam::Vec3;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

/// What a plugin is answered.
pub(super) enum Reply {
    Done(Result<Value, Failure>),
    /// Later: it waits for this.
    Waits(Waits),
}

/// The events plugins can be told of.
const EVENTS: [&str; 8] = [
    "opened",
    "changed",
    "selected",
    "baked",
    "saved",
    "exported",
    "files_changed",
    "closed",
];

/// The largest image a plugin makes.
const MAX_IMAGE: u64 = 8192;

/// After so many questions in one go the user is offered to stop the plugin with the next; and
/// after so many dialogs for files it gets no more.
const ENOUGH: u32 = 3;
const MANY: u32 = 20;

/// A project or a model names other files that are read with it. One the plugin could have written
/// itself, or that came with it, may only name what the plugin may read: or it could reach any file
/// through one.
fn names_only_allowed(access: &Access, file: &Path) -> Result<(), String> {
    let came_with_it = !access.own.as_os_str().is_empty()
        && access
            .own
            .canonicalize()
            .is_ok_and(|own| file.canonicalize().is_ok_and(|f| f.starts_with(own)));
    let may_write = || access.check(&file.display().to_string(), true).is_ok();
    if !file.is_file() || !(came_with_it || may_write()) {
        return Ok(());
    }
    let (named, models) = if cadmium_project_io::is_project_path(file) {
        // (One that cannot be read says so when it is opened.)
        match cadmium_project_io::load(file) {
            Ok(loaded) => {
                // The meshes it carries name files too: their own, or any other.
                let carried = loaded.mesh.iter();
                for mesh in carried.chain(loaded.bake_sources.values().map(|m| &**m)) {
                    let main = crate::workspace::extract_mesh(mesh)?;
                    let own = main.parent().unwrap_or(&main).canonicalize();
                    for path in cadmium_mesh::import::named_files(&main) {
                        let among = own
                            .as_ref()
                            .is_ok_and(|own| path.canonicalize().is_ok_and(|p| p.starts_with(own)));
                        if !among {
                            access
                                .check(&path.display().to_string(), false)
                                .map_err(|e| {
                                    format!("a mesh in {} names a file: {e}", file.display())
                                })?;
                        }
                    }
                }
                crate::files::files_named(&loaded.project, file)
            }
            Err(_) => return Ok(()),
        }
    } else {
        (cadmium_mesh::import::named_files(file), 0)
    };
    for (k, path) in named.iter().enumerate() {
        let path = access
            .check(&path.display().to_string(), false)
            .map_err(|e| format!("{} names a file: {e}", file.display()))?;
        // (A project's models name files too; what is no model is not looked through again.)
        if k < models && !cadmium_project_io::is_project_path(&path) {
            names_only_allowed(access, &path)?;
        }
    }
    Ok(())
}

/// Parameters that are texts for people, whatever is in them.
const TEXTS: [&str; 6] = ["text", "name", "info", "title", "group", "tags"];

/// Parameters that are always files or folders.
const FILES: [&str; 5] = ["path", "folder", "files", "high_poly", "cage"];

fn text(params: &Value, key: &str) -> String {
    params[key].as_str().unwrap_or_default().to_owned()
}

fn wanted_text(params: &Value, key: &str) -> Result<String, String> {
    match params[key].as_str().map(str::trim) {
        Some(t) if !t.is_empty() => Ok(t.to_owned()),
        _ => Err(format!("\u{201c}{key}\u{201d} is a text")),
    }
}

/// The name of something a plugin adds: one line, and not a long one.
fn name_in(params: &Value) -> Result<String, String> {
    let name = wanted_text(params, "name")?;
    if name.chars().any(char::is_control) || name.chars().count() > 80 {
        return Err("a name is one line of at most 80 characters".into());
    }
    Ok(name)
}

fn flag(params: &Value, key: &str) -> Option<bool> {
    params[key].as_bool()
}

fn function_in(params: &Value, key: &str) -> Result<u32, String> {
    handler_in(&params[key]).ok_or_else(|| format!("\u{201c}{key}\u{201d} is a function"))
}

/// `Ctrl+Alt+W` as a binding.
pub fn parse_binding(text: &str) -> Option<Binding> {
    let (mut ctrl, mut shift, mut alt, mut key) = (false, false, false, None);
    // (The `+` key itself: `Ctrl++`.)
    let text = text.trim().replace("++", "+Plus");
    for part in text.split('+').map(str::trim) {
        match part.to_lowercase().as_str() {
            "ctrl" | "cmd" | "command" => ctrl = true,
            "shift" => shift = true,
            "alt" => alt = true,
            _ => {
                let same = |k: &&Key| {
                    k.name().eq_ignore_ascii_case(part) || k.symbol().eq_ignore_ascii_case(part)
                };
                if key.is_some() {
                    return None;
                }
                key = Some(*Key::ALL.iter().find(same)?);
            }
        }
    }
    Some(Binding::new(ctrl, shift, alt, key?))
}

/// The graph a plugin defines, checked.
pub(super) fn graph_of(
    definition: &Value,
    package: &Result<Package, String>,
) -> Result<Graph, String> {
    let mut graph: Graph = serde_json::from_value(definition.clone())
        .map_err(|e| format!("it is no graph (see get_graph): {e}"))?;
    if graph.name.trim().is_empty() {
        return Err("a graph needs a name".into());
    }
    if graph.textures().next().is_some() || graph.uses().next().is_some() {
        return Err("a ready-made graph is one by itself, without images and other graphs".into());
    }
    graph.id = GraphId(0);
    if graph.group.trim().is_empty() {
        graph.group = match crate::graphs::is_mask(&graph) {
            true => crate::user_library::MASKS,
            false if graph.reads_below(&[]) => crate::user_library::FILTERS,
            false => crate::user_library::PATTERNS,
        }
        .into();
    }
    if graph.info.trim().is_empty()
        && let Ok(p) = package
    {
        graph.info = format!("From the plugin \u{201c}{}\u{201d}.", p.manifest.name);
    }
    graph.validate(&[]).map_err(|e| e.to_string())?;
    if graph.nodes.len() > 1 && graph.nodes.iter().all(|n| n.at == [0.0; 2]) {
        let size = graph.usual_size(&[]);
        graph.arrange(&size);
    }
    Ok(graph)
}

/// Puts what `name` adds into `adds`, in the place of what had its name.
fn add(
    adds: &mut Adds,
    name: &str,
    params: &Value,
    package: &Result<Package, String>,
) -> Result<(), String> {
    fn put<T>(list: &mut Vec<T>, new: T, same: impl Fn(&T, &T) -> bool) {
        match list.iter().position(|old| same(old, &new)) {
            Some(k) => list[k] = new,
            None => list.push(new),
        }
    }
    let options = &params["options"];
    if !(options.is_null() || options.is_object()) {
        return Err("the options are a dict, or null".into());
    }
    let info = text(options, "info");
    let made = |make: Option<u32>| Shown {
        make,
        stale: true,
        ..Default::default()
    };
    match name {
        "action" => {
            let shortcut = match options["shortcut"].as_str() {
                None => None,
                Some(t) => Some(
                    parse_binding(t)
                        .ok_or_else(|| format!("\u{201c}{t}\u{201d} is no shortcut"))?,
                ),
            };
            let new = Action {
                name: name_in(params)?,
                info,
                shortcut,
                needs_project: flag(options, "project").unwrap_or(true),
                run: function_in(params, "run")?,
            };
            put(&mut adds.actions, new, |a, b| a.name == b.name);
        }
        "panel" => {
            let new = Panel {
                name: name_in(params)?,
                info,
                open: flag(options, "open").unwrap_or(true),
                shown: made(Some(function_in(params, "rows")?)),
            };
            put(&mut adds.panels, new, |a, b| a.name == b.name);
        }
        "tool" => {
            let name = name_in(params)?;
            let symbol = match text(options, "symbol").trim() {
                "" => name.chars().take(1).collect::<String>().to_uppercase(),
                s => s.chars().take(2).collect(),
            };
            let run = |key: &str| handler_in(&options[key]);
            let new = Tool {
                name,
                info,
                symbol,
                brush_cursor: options["cursor"].as_str() == Some("brush"),
                shown: made(run("rows")),
                press: run("press"),
                drag: run("drag"),
                release: run("release"),
            };
            if new.press.or(new.drag).or(new.release).is_none() {
                return Err("a tool needs a function: press, drag or release".into());
            }
            put(&mut adds.tools, new, |a, b| a.name == b.name);
        }
        "importer" => {
            let extensions: Vec<String> = params["extensions"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(|e| e.trim_start_matches(['.', '*']).to_lowercase())
                .filter(|e| !e.is_empty())
                .collect();
            if extensions.is_empty() {
                return Err(
                    "\u{201c}extensions\u{201d} is a list of file extensions, such as [\"stl\"]"
                        .into(),
                );
            }
            let new = Importer {
                name: name_in(params)?,
                extensions,
                run: function_in(params, "run")?,
            };
            put(&mut adds.importers, new, |a, b| a.name == b.name);
        }
        "exporter" => {
            let new = Exporter {
                name: name_in(params)?,
                info,
                run: function_in(params, "run")?,
            };
            put(&mut adds.exporters, new, |a, b| a.name == b.name);
        }
        "on" => {
            let event = wanted_text(params, "event")?;
            if !EVENTS.contains(&event.as_str()) {
                return Err(format!(
                    "there is no event \u{201c}{event}\u{201d} (there are: {})",
                    EVENTS.join(", ")
                ));
            }
            let run = function_in(params, "run")?;
            adds.events.entry(event).or_default().push(run);
        }
        "add_graph" => {
            let mut graph = graph_of(&params["definition"], package)?;
            if let Some(group) = params["group"].as_str() {
                graph.group = group.to_owned();
            }
            put(&mut adds.graphs, graph, |a, b| a.name == b.name);
        }
        _ => return Err(format!("there is no function \u{201c}{name}\u{201d}")),
    }
    Ok(())
}

fn adds_something(name: &str) -> bool {
    matches!(
        name,
        "action" | "panel" | "tool" | "importer" | "exporter" | "on" | "add_graph"
    )
}

/// The UVs of corner `v` of the model as scripts have them: v up from the bottom, UDIM tiles beside
/// each other.
fn uv_of(ws: &Workspace, v: usize) -> glam::Vec2 {
    let s = &ws.surface;
    let uvs = match s.authored_uvs.is_empty() {
        true => &s.uvs,
        false => &s.authored_uvs,
    };
    uvs.get(v)
        .map_or(glam::Vec2::ZERO, |uv| glam::Vec2::new(uv.x, 1.0 - uv.y))
}

/// A place on the model as plugins get it.
fn place_of(ws: &Workspace, hit: &Hit) -> Value {
    let w = hit.barycentric.to_array();
    let corners = ws.surface.triangles.get(hit.triangle as usize);
    let uv: glam::Vec2 = corners
        .into_iter()
        .flatten()
        .zip(w)
        .map(|(&v, w)| uv_of(ws, v as usize) * w)
        .sum();
    let object = ws.surface.triangle_object.get(hit.triangle as usize);
    json!({
        "position": hit.position.to_array(),
        "normal": hit.normal.to_array(),
        "uv": uv.to_array(),
        "set": hit.set.and_then(|s| ws.project.texture_sets.get(s)).map(|s| &s.material),
        "object": object.and_then(|&o| ws.surface.object_names.get(o as usize)),
        "triangle": hit.triangle,
    })
}

/// The lists of the model's triangles, but only those `wanted`.
fn mesh_of(ws: &Workspace, wanted: impl Fn(usize) -> bool) -> Value {
    let s = &ws.surface;
    let mut new = vec![u32::MAX; s.positions.len()];
    let mut from = Vec::new();
    let mut triangles: Vec<u32> = Vec::new();
    for (t, corners) in s.triangles.iter().enumerate().filter(|(t, _)| wanted(*t)) {
        let _ = t;
        for &v in corners {
            let slot = &mut new[v as usize];
            if *slot == u32::MAX {
                *slot = from.len() as u32;
                from.push(v as usize);
            }
            triangles.push(*slot);
        }
    }
    let flat = |all: &[Vec3]| -> Vec<f32> {
        from.iter()
            .flat_map(|&v| all.get(v).copied().unwrap_or(Vec3::ZERO).to_array())
            .collect()
    };
    json!({
        "positions": flat(&s.positions),
        "normals": flat(&s.normals),
        "uvs": from.iter().flat_map(|&v| uv_of(ws, v).to_array()).collect::<Vec<f32>>(),
        "triangles": triangles,
    })
}

/// The model a plugin made, as an OBJ file.
fn obj_of(mesh: &Value) -> Result<String, String> {
    fn numbers(mesh: &Value, key: &str) -> Result<Vec<f64>, String> {
        match &mesh[key] {
            Value::Null => Ok(Vec::new()),
            Value::Array(all) => all
                .iter()
                .map(|v| {
                    v.as_f64()
                        .ok_or_else(|| format!("\u{201c}{key}\u{201d} is a list of numbers"))
                })
                .collect(),
            _ => Err(format!("\u{201c}{key}\u{201d} is a list of numbers")),
        }
    }
    fn names(mesh: &Value, key: &str) -> Vec<String> {
        let all = mesh[key].as_array().into_iter().flatten();
        all.map(|n| {
            // (A name is one word, on one line.)
            let name = n.as_str().unwrap_or_default();
            name.split_whitespace().collect::<Vec<_>>().join("_")
        })
        .collect()
    }
    let positions = numbers(mesh, "positions")?;
    let (normals, uvs) = (numbers(mesh, "normals")?, numbers(mesh, "uvs")?);
    let count = positions.len() / 3;
    if count == 0 || positions.len() % 3 != 0 {
        return Err("\u{201c}positions\u{201d} has three numbers to each corner".into());
    }
    if !normals.is_empty() && normals.len() != count * 3 {
        return Err("\u{201c}normals\u{201d} has three numbers to each corner".into());
    }
    if !uvs.is_empty() && uvs.len() != count * 2 {
        return Err("\u{201c}uvs\u{201d} has two numbers to each corner".into());
    }
    let corner = |v: f64| match v >= 0.0 && v < count as f64 && v.fract() == 0.0 {
        true => Ok(v as usize + 1),
        false => Err(format!(
            "a triangle names corner {v}, and there are {count}"
        )),
    };
    let faces: Vec<Vec<usize>> = match mesh["polygons"].as_array() {
        Some(all) => all
            .iter()
            .map(|face| {
                let face = json!({ "polygons": face });
                numbers(&face, "polygons")?
                    .into_iter()
                    .map(corner)
                    .collect()
            })
            .collect::<Result<_, String>>()?,
        None => {
            let all = numbers(mesh, "triangles")?;
            if all.is_empty() || all.len() % 3 != 0 {
                return Err("\u{201c}triangles\u{201d} has three corners to each".into());
            }
            all.chunks_exact(3)
                .map(|t| t.iter().map(|&v| corner(v)).collect())
                .collect::<Result<_, String>>()?
        }
    };
    if faces.is_empty() || faces.iter().any(|f| f.len() < 3) {
        return Err("a polygon has three corners or more".into());
    }
    let (materials, objects) = (names(mesh, "materials"), names(mesh, "objects"));
    let (material_of, object_of) = (numbers(mesh, "material_of")?, numbers(mesh, "object_of")?);
    let named = |names: &[String], of: &[f64], face: usize, usual: &str| -> String {
        let k = of.get(face).map_or(0, |&k| k.max(0.0) as usize);
        match names.get(k) {
            Some(n) if !n.is_empty() => n.clone(),
            _ if k == 0 => usual.to_owned(),
            _ => format!("{usual}_{k}"),
        }
    };
    let mut out = String::with_capacity(count * 40);
    let mut line = |args: std::fmt::Arguments| {
        // (Writing into a text does not fail.)
        let _ = writeln!(out, "{args}");
    };
    for p in positions.chunks_exact(3) {
        line(format_args!("v {} {} {}", p[0], p[1], p[2]));
    }
    for t in uvs.chunks_exact(2) {
        line(format_args!("vt {} {}", t[0], t[1]));
    }
    for n in normals.chunks_exact(3) {
        line(format_args!("vn {} {} {}", n[0], n[1], n[2]));
    }
    // By object and material, each once: files repeat neither.
    let mut order: Vec<usize> = (0..faces.len()).collect();
    let group = |f: usize| {
        (
            named(&objects, &object_of, f, "Model"),
            named(&materials, &material_of, f, "Material"),
        )
    };
    order.sort_by_cached_key(|&f| (object_of.get(f).map_or(0, |v| *v as i64), group(f), f));
    let mut last = (String::new(), String::new());
    for f in order {
        let now = group(f);
        if now.0 != last.0 {
            line(format_args!("o {}", now.0));
        }
        if now != last {
            line(format_args!("usemtl {}", now.1));
        }
        let corners: Vec<String> = faces[f]
            .iter()
            .map(|v| match (uvs.is_empty(), normals.is_empty()) {
                (true, true) => format!("{v}"),
                (false, true) => format!("{v}/{v}"),
                (true, false) => format!("{v}//{v}"),
                (false, false) => format!("{v}/{v}/{v}"),
            })
            .collect();
        line(format_args!("f {}", corners.join(" ")));
        last = now;
    }
    Ok(out)
}

/// The image a plugin made, as a PNG file.
fn png_of(image: &Value) -> Result<Vec<u8>, String> {
    let whole = |key: &str| {
        image[key]
            .as_u64()
            .ok_or_else(|| format!("\u{201c}{key}\u{201d} is a whole number"))
    };
    let (w, h) = (whole("width")?, whole("height")?);
    let channels = image["channels"].as_u64().unwrap_or(4);
    if w == 0 || h == 0 || w > MAX_IMAGE || h > MAX_IMAGE {
        return Err(format!("an image is 1 to {MAX_IMAGE} texels wide and high"));
    }
    if !(1..=4).contains(&channels) {
        return Err("\u{201c}channels\u{201d} is 1 to 4".into());
    }
    let data = image["data"]
        .as_array()
        .ok_or("\u{201c}data\u{201d} is a list of numbers from 0 to 1")?;
    if data.len() as u64 != w * h * channels {
        return Err(format!(
            "\u{201c}data\u{201d} has {} numbers, and {w} \u{d7} {h} texels of {channels} are {}",
            data.len(),
            w * h * channels
        ));
    }
    let samples: Vec<u16> = data
        .iter()
        .map(|v| {
            let v = v
                .as_f64()
                .ok_or("\u{201c}data\u{201d} is a list of numbers from 0 to 1")?;
            Ok((v.clamp(0.0, 1.0) * 65535.0).round() as u16)
        })
        .collect::<Result<_, String>>()?;
    cadmium_image_io::encode_png_raw(&cadmium_image_io::RawImage {
        width: w as u32,
        height: h as u32,
        components: channels as u8,
        pixels: cadmium_image_io::RawPixels::U16(samples),
    })
    .map_err(|e| e.to_string())
}

impl Session {
    /// What a plugin asks before it has started: only to add what it adds, and what tells of
    /// Cadmium but not of a project.
    pub(super) fn asked_while_starting(&mut self, k: usize, name: &str, params: Value) {
        let p = &mut self.plugins.list[k];
        let package = p.package.clone();
        let Some(side) = &mut p.coming else { return };
        let answer = if adds_something(name) {
            add(&mut side.adds, name, &params, &package).map(|()| Value::Null)
        } else if name == "tests" {
            for (file, functions) in params.as_object().into_iter().flatten() {
                for (test, f) in functions.as_object().into_iter().flatten() {
                    if let Some(f) = handler_in(f) {
                        side.adds.tests.push((file.clone(), test.clone(), f));
                    }
                }
            }
            Ok(Value::Null)
        } else if matches!(
            name,
            "smart_materials" | "smart_masks" | "brushes" | "export_presets" | "node_kinds"
        ) {
            let step = Commands { session: self }.start(name, &params);
            step.and_then(|s| match s {
                Step::Done(v) => Ok(v),
                _ => Err("it takes too long here".into()),
            })
        } else if name == "refresh" {
            Ok(Value::Null)
        } else if name == "notify" {
            self.notify_for(k, &params);
            Ok(Value::Null)
        } else {
            Err(format!(
                "{name} cannot be called while the plugin starts: call it in an action, a panel or an event"
            ))
        };
        if let Some(side) = &self.plugins.list[k].coming {
            side.running.answer(answer.map_err(Failure::from));
        }
    }

    /// Counts a question of what plugin `k` is doing.
    fn count_questions(&mut self, k: usize) -> u32 {
        self.plugins.list[k].now.as_mut().map_or(0, |now| {
            now.questions += 1;
            now.questions
        })
    }

    fn notify_for(&mut self, k: usize, params: &Value) {
        let level = match params["level"].as_str() {
            Some("success") => Level::Success,
            Some("warning") => Level::Warn,
            // (An error of the session's would be the error of a command that runs.)
            Some("error") => Level::Error,
            _ => Level::Info,
        };
        let text = text(params, "text");
        self.plugins.list[k].say(false, text.clone());
        self.notify(level, text);
    }

    /// Does `name` for plugin `k`, or says what has to come first. `agreed`: the user was asked
    /// whether the open project may go.
    pub(super) fn answer_for(
        &mut self,
        k: usize,
        name: &str,
        mut params: Value,
        agreed: bool,
    ) -> Reply {
        let done = |r: Result<Value, String>| Reply::Done(r.map_err(Failure::from));
        if adds_something(name) {
            let p = &mut self.plugins.list[k];
            let package = p.package.clone();
            let Some(side) = &mut p.side else {
                return Reply::Done(Err(Failure::stopped()));
            };
            let added = add(&mut side.adds, name, &params, &package).map(|()| Value::Null);
            self.plugins_changed();
            return done(added);
        }
        let Some(f) = api::function(name) else {
            return done(Err(format!("there is no function \u{201c}{name}\u{201d}")));
        };
        // The permission is looked at here too: this side is what the project is on.
        let p = &self.plugins.list[k];
        let allowed = p.side.as_ref().is_some_and(|s| {
            f.needs
                .is_none_or(|need| s.manifest.permissions.contains(&need))
        });
        if !allowed {
            return Reply::Done(Err(Failure::new(
                "PermissionError",
                format!("{name} is not allowed"),
            )));
        }
        let edits = f.needs.is_some();
        let turn = |params| {
            Reply::Waits(Waits::Turn {
                name: name.to_owned(),
                params,
            })
        };
        if edits || f.answers == Answers::Command {
            // Not in the middle of anything: a job that has the project, a stroke of the user's,
            // or what another plugin does.
            let other = self
                .plugins
                .holder
                .as_ref()
                .is_some_and(|h| *h != self.plugins.list[k].id);
            let painting = self.ws.as_ref().is_some_and(Workspace::is_painting);
            let job = self
                .job
                .as_ref()
                .is_some_and(|j| j.kind != crate::session::JobKind::Bake);
            if self.busy() || (edits && (job || other || painting)) {
                return turn(params);
            }
        }
        if let Err(e) = self.checked_paths(k, f, &mut params) {
            return done(Err(e));
        }
        if f.needs == Some(Permission::Projects) && name != "save" && !agreed {
            let ws = self
                .ws
                .as_ref()
                .filter(|w| w.modified && !self.plugins.headless);
            if ws.is_some() && self.plugins.question.is_some() {
                return turn(params);
            }
            if let Some(ws) = ws {
                let mut buttons = vec!["Go on without saving".to_owned(), "Cancel".to_owned()];
                buttons.insert(0, "Save and go on".into());
                let p = &self.plugins.list[k];
                self.plugins.question = Some(Question {
                    id: p.id.clone(),
                    title: "Unsaved changes".into(),
                    text: format!(
                        "The plugin \u{201c}{}\u{201d} wants to {} instead of {}, which has unsaved changes.",
                        p.name(),
                        if name == "replace_mesh" {
                            "use another mesh"
                        } else {
                            "open another project"
                        },
                        ws.display_name()
                    ),
                    buttons,
                    again: false,
                });
                return Reply::Waits(Waits::MayGo {
                    name: name.to_owned(),
                    params,
                });
            }
        }
        if f.needs == Some(Permission::Edit) && self.ws.is_some() {
            self.begin_group(k);
        }
        let kept = Kept::of(self);
        if f.answers == Answers::Command {
            let render = (name == "render").then(|| (self.camera, self.settings.render.clone()));
            let step = Commands { session: self }.start(f.command(), &params);
            let reply = match step {
                Ok(Step::Done(v)) => done(self.settled(Ok(v), kept)),
                Ok(Step::Job(finish)) => Reply::Waits(Waits::Job(finish, kept)),
                Ok(Step::Poll(poll)) => Reply::Waits(Waits::Poll(poll, kept)),
                Err(e) => done(self.settled(Err(e), kept)),
            };
            // (The user's view stays as it is.)
            if let Some((camera, render)) = render {
                (self.camera, self.settings.render) = (camera, render);
            }
            return reply;
        }
        match self.host_answer(k, name, &params) {
            Ok(Reply::Done(answer)) => match answer {
                Ok(v) => done(self.settled(
                    Ok(v),
                    if name == "select" {
                        Kept::of(self)
                    } else {
                        kept
                    },
                )),
                Err(e) => Reply::Done(Err(e)),
            },
            Ok(waits) => waits,
            Err(e) => done(Err(e)),
        }
    }

    /// Looks at every file and folder in `params`: what the plugin may not use is refused, and what
    /// it may gets its full path.
    fn checked_paths(&self, k: usize, f: &Function, params: &mut Value) -> Result<(), String> {
        let p = &self.plugins.list[k];
        let Some(side) = &p.side else {
            return Err("the plugin is off".into());
        };
        let access = side.access.lock().map_err(|_| "the plugin crashed")?;
        let write = api::writes(f.name);
        let look = |key: &str, s: &mut String| -> Result<(), String> {
            if TEXTS.contains(&key) || (key == "path" && s.starts_with(FIXTURE_PREFIX)) {
                return Ok(());
            }
            let path = Path::new(s.as_str());
            let rooted = matches!(
                path.components().next(),
                Some(Component::Prefix(_) | Component::RootDir)
            );
            if rooted || FILES.contains(&key) {
                let file = access.check(s, write)?;
                if !write {
                    names_only_allowed(&access, &file)?;
                }
                *s = file.display().to_string();
                return Ok(());
            }
            // A name: of a layer, an image, a preset, or of a file of the plugin's.
            let own = cadmium_plugins::package::inner_path(s)
                .ok()
                .map(|inner| p.folder.join(inner))
                .filter(|_| p.folder.is_absolute() && s.contains('.'));
            if let Some(file) = own.filter(|f| f.is_file()) {
                let file = access.check(&file.display().to_string(), false)?;
                names_only_allowed(&access, &file)?;
                *s = file.display().to_string();
                return Ok(());
            }
            // (What Cadmium was started beside is no plugin's business.)
            if path.is_file() {
                return Err(format!("say where the file \u{201c}{s}\u{201d} is"));
            }
            Ok(())
        };
        fn walk(
            key: &str,
            v: &mut Value,
            look: &dyn Fn(&str, &mut String) -> Result<(), String>,
        ) -> Result<(), String> {
            match v {
                Value::String(s) => look(key, s),
                Value::Array(all) => all.iter_mut().try_for_each(|v| walk(key, v, look)),
                Value::Object(all) => all.iter_mut().try_for_each(|(key, v)| walk(key, v, look)),
                _ => Ok(()),
            }
        }
        walk("", params, &look)
    }

    fn host_answer(&mut self, k: usize, name: &str, params: &Value) -> Result<Reply, String> {
        let done = |v: Value| Ok(Reply::Done(Ok(v)));
        let none = || "no project is open".to_owned();
        match name {
            "refresh" => {
                if let Some(side) = &mut self.plugins.list[k].side {
                    side.adds
                        .panels
                        .iter_mut()
                        .for_each(|p| p.shown.stale = true);
                    side.adds
                        .tools
                        .iter_mut()
                        .for_each(|t| t.shown.stale = true);
                }
                done(Value::Null)
            }
            "notify" => {
                self.notify_for(k, params);
                // (Said by the plugin, an error is not that of what it does.)
                Ok(Reply::Done(Ok(Value::Null)))
            }
            "ask" => {
                // (One question at a time: another plugin's is answered first.)
                if self.plugins.question.is_some() {
                    return Ok(Reply::Waits(Waits::Turn {
                        name: name.to_owned(),
                        params: params.clone(),
                    }));
                }
                let buttons: Vec<String> = match params["buttons"].as_array() {
                    Some(all) if !all.is_empty() => all
                        .iter()
                        .take(6)
                        .map(|b| {
                            b.as_str()
                                .map(str::to_owned)
                                .ok_or("\u{201c}buttons\u{201d} is a list of texts")
                        })
                        .collect::<Result<_, _>>()?,
                    _ => vec!["OK".into()],
                };
                let asked = self.count_questions(k);
                let p = &self.plugins.list[k];
                let title = match text(params, "title") {
                    t if t.is_empty() => p.name().to_owned(),
                    t => t,
                };
                self.plugins.question = Some(Question {
                    id: p.id.clone(),
                    title,
                    text: wanted_text(params, "text")?,
                    buttons,
                    again: asked > ENOUGH,
                });
                Ok(Reply::Waits(Waits::Answer))
            }
            "choose_file" | "choose_folder" => {
                // (One that opens dialogs again and again is ended with them.)
                if self.count_questions(k) > MANY {
                    return Ok(Reply::Done(Err(Failure::new(
                        "StateError",
                        "it asked for files too many times in one go",
                    ))));
                }
                let folder = name == "choose_folder";
                let save = flag(params, "save").unwrap_or(false);
                let mut dialog = FileDialog::new();
                let title = text(params, "title");
                let plugin = self.plugins.list[k].name().to_owned();
                dialog = dialog.set_title(&match title.is_empty() {
                    true => plugin,
                    false => format!("{plugin}: {title}"),
                });
                let extensions: Vec<&str> = params["extensions"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(|e| e.trim_start_matches(['.', '*']))
                    .collect();
                if !extensions.is_empty() {
                    dialog = dialog.add_filter(&extensions.join(", "), &extensions);
                }
                if save && let Some(n) = params["name"].as_str() {
                    dialog = dialog.set_file_name(n);
                }
                // (Nobody is there to choose, but a test may have said what they would.)
                if self.plugins.headless && !crate::dialog::is_scripted() {
                    return done(Value::Null);
                }
                let path = match (folder, save) {
                    (true, _) => dialog.pick_folder(),
                    (_, true) => dialog.save_file(),
                    _ => dialog.pick_file(),
                };
                if let Some(path) = &path
                    && let Some(side) = &self.plugins.list[k].side
                    && let Ok(mut access) = side.access.lock()
                {
                    access.choose(path.clone(), folder || save);
                }
                done(json!(path.map(|p| p.display().to_string())))
            }
            "selection" => {
                let ws = self.ws.as_ref().ok_or_else(none)?;
                let tool = match self.plugins.tool() {
                    Some((_, t)) => t.name.clone(),
                    None => self.settings.paint.tool.label().to_owned(),
                };
                done(json!({
                    "set": ws.project.texture_sets[ws.active_set].material,
                    "layer": ws.active_layer.map(|l| l.0),
                    "layers": ws.all_selected().iter().map(|l| l.0).collect::<Vec<_>>(),
                    "effect": ws.active_effect.map(|e| e.0),
                    "tool": tool,
                }))
            }
            "select" => {
                let mut c = Commands { session: self };
                let set = c.set_index(params)?;
                let layer = match params["layer"].is_null() {
                    true => None,
                    false => Some(c.layer(params)?),
                };
                let ws = self.ws.as_mut().ok_or_else(none)?;
                if ws.active_set != set {
                    ws.select_set(set);
                }
                if let Some(layer) = layer {
                    ws.select_again(set, Some(layer), None, &[layer]);
                }
                done(Value::Null)
            }
            "pick" => {
                let rays = params["rays"]
                    .as_array()
                    .ok_or("\u{201c}rays\u{201d} is a list of rays")?;
                let found: Result<Vec<Value>, String> = rays
                    .iter()
                    .map(|r| {
                        let mut at = self.at_ray(r)?;
                        Ok(match at["position"].is_null() {
                            true => Value::Null,
                            false => {
                                at["ray"] = r.clone();
                                at
                            }
                        })
                    })
                    .collect();
                done(json!(found?))
            }
            "mesh" => {
                let set = match params["set"].is_null() {
                    true => None,
                    false => Some(Commands { session: self }.set_index(params)?),
                };
                let ws = self.ws.as_ref().ok_or_else(none)?;
                let object = params["object"].as_str();
                let s = &ws.surface;
                if let Some(o) = object
                    && !s.object_names.iter().any(|n| n == o)
                {
                    return Err(format!("the model has no object \u{201c}{o}\u{201d}"));
                }
                done(mesh_of(ws, |t| {
                    let of_set = set.is_none_or(|set| {
                        s.triangle_material
                            .get(t)
                            .is_some_and(|&m| ws.evaluators[set].material() == m)
                    });
                    let named = |o: &str| {
                        let of = s.triangle_object.get(t).map(|&i| i as usize);
                        of.and_then(|i| s.object_names.get(i))
                            .is_some_and(|n| n == o)
                    };
                    of_set && object.is_none_or(named)
                }))
            }
            "add_image" => {
                let image = &params["image"];
                let name = wanted_text(params, "name")?;
                let mut file = match image["path"].as_str() {
                    Some(path) => ImageFile::read(Path::new(path))?,
                    None => ImageFile {
                        name: name.clone(),
                        bytes: png_of(image)?,
                        path: None,
                    },
                };
                file.name.clone_from(&name);
                let ws = self.ws.as_mut().ok_or_else(none)?;
                let id = ws.import_image(file, cadmium_document::ReadAs::Color)?;
                let named = ws
                    .project
                    .resources
                    .iter()
                    .find(|r| r.id == id)
                    .map(|r| r.name.clone());
                if let Some(space) = params["space"].as_str() {
                    let space = crate::script::space_named(space)?;
                    let ws = self.ws.as_mut().ok_or_else(none)?;
                    let new = ws.set_image_space(id, space)?;
                    self.use_updated(&[(id, new)].into());
                }
                done(json!(named))
            }
            "open_mesh" => {
                let text = obj_of(&params["mesh"])?;
                let folder = {
                    let side = self.plugins.list[k]
                        .side
                        .as_ref()
                        .ok_or("the plugin is off")?;
                    let access = side.access.lock().map_err(|_| "the plugin crashed")?;
                    access.data.clone().unwrap_or_else(|| {
                        std::env::temp_dir()
                            .join("cadmium-plugins")
                            .join(&self.plugins.list[k].id)
                    })
                }
                .join("models");
                let named: String = params["name"]
                    .as_str()
                    .unwrap_or("Model")
                    .chars()
                    .map(|c| {
                        if c.is_alphanumeric() || " -_()".contains(c) {
                            c
                        } else {
                            '_'
                        }
                    })
                    .collect();
                let named = match named.trim() {
                    "" => "Model",
                    n if cadmium_plugins::access::is_device_name(n) => "Model",
                    n => n,
                };
                let file: PathBuf = folder.join(format!("{named}.obj"));
                std::fs::create_dir_all(&folder)
                    .and_then(|()| std::fs::write(&file, text))
                    .map_err(|e| format!("{}: {e}", file.display()))?;
                let mut open = json!({ "path": file.display().to_string() });
                for key in ["resolution", "uvs"] {
                    if !params[key].is_null() {
                        open[key] = params[key].clone();
                    }
                }
                let kept = Kept::of(self);
                let step = Commands { session: self }.start("open", &open)?;
                let Step::Job(finish) = step else {
                    return Err("the model was not opened".into());
                };
                let finish: crate::script::Finish = Box::new(move |c| {
                    let info = finish(c)?;
                    // (The file is only on its way here: the project keeps the model.)
                    if let Some(ws) = &mut c.session.ws {
                        ws.embed_mesh(true)?;
                        ws.history.clear();
                    }
                    Ok(info)
                });
                Ok(Reply::Waits(Waits::Job(finish, kept)))
            }
            other => Err(format!("there is no function \u{201c}{other}\u{201d}")),
        }
    }

    /// What `ray` (six numbers) meets, as tools and `pick` say it.
    pub(super) fn at_ray(&self, ray: &Value) -> Result<Value, String> {
        let ws = self.ws.as_ref().ok_or("no project is open")?;
        let (origin, dir) = crate::script::ray_of(ray)?;
        let mut at = match ws.pick(origin, dir) {
            Some(hit) => place_of(ws, &hit),
            None => json!({
                "position": null, "normal": null, "uv": null, "set": null, "object": null, "triangle": null,
            }),
        };
        at["ray"] = ray.clone();
        Ok(at)
    }

    /// What is under the pointer of a view, for a plugin's tool.
    pub(crate) fn at_pointer(
        &self,
        ray: Option<(Vec3, Vec3)>,
        hit: Option<&Hit>,
        screen: glam::Vec2,
        modifiers: crate::keymap::Modifiers,
    ) -> Option<Value> {
        let ws = self.ws.as_ref()?;
        let mut at = match hit {
            Some(hit) => place_of(ws, hit),
            None => json!({
                "position": null, "normal": null, "uv": null, "set": null, "object": null, "triangle": null,
            }),
        };
        at["ray"] = match ray {
            Some((o, d)) => json!([o.x, o.y, o.z, d.x, d.y, d.z]),
            None => Value::Null,
        };
        at["screen"] = json!(screen.to_array());
        at["shift"] = json!(modifiers.shift);
        at["ctrl"] = json!(modifiers.command);
        at["alt"] = json!(modifiers.alt);
        Some(at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortcuts_are_read() {
        let b = parse_binding("Ctrl+Alt+W").expect("binding");
        assert_eq!(b, Binding::new(true, false, true, Key::W));
        assert_eq!(parse_binding(&b.text()), Some(b));
        assert_eq!(
            parse_binding("shift+f5"),
            Some(Binding::new(false, true, false, Key::F5))
        );
        assert_eq!(
            parse_binding("Ctrl++"),
            Some(Binding::new(true, false, false, Key::Plus))
        );
        for bad in ["", "Ctrl", "Ctrl+Foo", "A+B"] {
            assert_eq!(parse_binding(bad), None, "{bad}");
        }
    }

    /// Through a file it wrote itself a plugin gets at no other than it may read.
    #[test]
    fn files_of_plugins_name_only_what_they_may_read() {
        let root = tempfile::tempdir().expect("dir");
        let root = root.path().canonicalize().expect("there");
        let root = PathBuf::from(root.display().to_string().replace(r"\\?\", ""));
        let (data, theirs) = (root.join("data"), root.join("theirs"));
        for d in [&data, &theirs, &root.join("own")] {
            std::fs::create_dir(d).expect("dir");
        }
        let mut access = Access {
            own: root.join("own"),
            data: Some(data.clone()),
            ..Default::default()
        };
        let gltf = |file: &Path, uri: &str| {
            let text = json!({ "asset": { "version": "2.0" },
                "buffers": [{ "byteLength": 4, "uri": uri }] });
            std::fs::write(file, text.to_string()).expect("written");
        };
        let project = |file: &Path, mesh: &Path, source: Option<&Path>| {
            let mesh = cadmium_document::MeshSource {
                path: mesh.to_owned(),
                sha256: String::new(),
                uv_set: 0,
                embed: false,
                fold_uvs: false,
                cut_uvs: false,
            };
            let mut p = cadmium_document::Project::new(mesh, [], ["M".to_owned()], [128; 2]);
            if let Some(path) = source {
                let mut r = cadmium_document::Resource::new(
                    "Secret",
                    cadmium_document::ResourceKind::Image,
                    vec![1, 2, 3],
                );
                r.source = Some(cadmium_document::FileSource {
                    path: path.to_owned(),
                    hash: r.id,
                    read_as: Default::default(),
                    space: Default::default(),
                });
                p.resources.push(r);
            }
            cadmium_project_io::save(&p, None, file).expect("saved");
        };
        let (secret, inside) = (theirs.join("secret.png"), data.join("a.png"));
        std::fs::write(&secret, "x").expect("written");
        let (model, opened) = (data.join("m.gltf"), data.join("p.cdproj"));
        gltf(&model, "a.bin");
        assert_eq!(names_only_allowed(&access, &model), Ok(()));
        for uri in ["../theirs/secret.png", "%2e%2e/theirs/secret.png"] {
            gltf(&model, uri);
            let e = names_only_allowed(&access, &model).expect_err("refused");
            assert!(e.contains("names a file"), "{e}");
        }
        // A project: its model, its pictures, and what its model names.
        let plain = data.join("plain.gltf");
        gltf(&plain, "a.bin");
        project(&opened, &plain, Some(&inside));
        assert_eq!(names_only_allowed(&access, &opened), Ok(()));
        for (mesh, source) in [(&plain, Some(&secret)), (&secret, None), (&model, None)] {
            project(&opened, mesh, source.map(PathBuf::as_path));
            assert!(names_only_allowed(&access, &opened).is_err(), "{mesh:?}");
        }
        // One that names itself has an end.
        project(&opened, &opened, None);
        assert_eq!(names_only_allowed(&access, &opened), Ok(()));
        // What the user made, and only lets it read, is the user's business.
        let users = theirs.join("users.cdproj");
        project(&users, &secret, Some(&secret));
        access.choose(users.clone(), false);
        assert_eq!(names_only_allowed(&access, &users), Ok(()));
        // With the folder allowed, all of it is.
        access.folders.push(theirs);
        project(&opened, &secret, Some(&secret));
        assert_eq!(names_only_allowed(&access, &opened), Ok(()));
    }

    #[test]
    fn models_are_written_with_their_parts() {
        let text = obj_of(&json!({
            "positions": [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0],
            "uvs": [0, 0, 1, 0, 1, 1, 0, 1],
            "triangles": [0, 1, 2, 0, 2, 3],
            "materials": ["Old metal", "Wood"],
            "material_of": [1, 0],
        }))
        .expect("obj");
        assert!(text.contains("usemtl Old_metal\nf 1/1 3/3 4/4"), "{text}");
        assert!(text.contains("usemtl Wood\nf 1/1 2/2 3/3"), "{text}");
        let said = |v: Value| obj_of(&v).expect_err("refused");
        assert!(
            said(json!({ "positions": [0, 0, 0], "triangles": [0, 1, 2] }))
                .contains("names corner 1")
        );
        assert!(said(json!({ "positions": [0, 0] })).contains("three numbers"));
    }
}
