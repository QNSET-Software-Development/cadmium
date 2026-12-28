//! Plugins written in Magnesium: a sandboxed VM without files, environment, input or a way out but
//! the API.
//!
//! What a plugin calls runs as a coroutine. A function of the API pauses it with what it wants
//! ([`crate::api::module`]); the answer is put into the VM and the coroutine goes on. So the VM is
//! never entered twice, a script may call the API from anywhere (also from coroutines of its own),
//! and none of this needs `unsafe`.

use crate::api;
use crate::here::number;
use crate::package::Package;
use crate::runtime::{Api, Extension, Failure, HANDLER, handler_in, together};
use magnesium::{InterpretError, Resumed, Value, Vm};
use serde_json::{Map, Value as Json};
use std::collections::{BTreeMap, HashMap};

/// The memory a plugin may use.
const MEMORY: usize = 256 << 20;

/// How deep lists and dicts may be in each other on their way to Cadmium. (One that holds itself
/// would never end.)
const DEEPEST: usize = 64;

/// How many elements of a list are handed over at once.
const AT_ONCE: usize = 16;

/// Set up in the VM before the plugin is read.
const SETUP: &str = r#"
@__cadmium_mark = &< >
@__cadmium_failed = false
@__cadmium_kind = ""
@__cadmium_value = null
let mark = @__cadmium_mark
let tasks = []

// A pause of the API goes through the coroutines of the plugin's own.
let resume = coroutine.resume
let pause = coroutine.yield
coroutine.resume = fn(co)
    loop
        let a, b, c, d, e, f, g, h = resume(co)
        if a == mark then
            pause(a, b, c, d)
        else
            return a, b, c, d, e, f, g, h
        end
    end
end

task.run = fn(f) push(tasks, f) end
io.read_line = input
io.write = print
math.sin = @__cadmium_sin
math.cos = @__cadmium_cos
math.tan = @__cadmium_tan
math.asin = @__cadmium_asin
math.acos = @__cadmium_acos
math.atan = @__cadmium_atan
math.atan2 = @__cadmium_atan2
math.pow = @__cadmium_pow
math.exp = @__cadmium_exp
math.log = @__cadmium_log
math.randomseed(0)

@__cadmium_start = fn(f, count, a, b, c)
    return coroutine.create(fn()
        let value, err = null, null
        if count == 0 then
            value, err = f()
        elseif count == 1 then
            value, err = f(a)
        elseif count == 2 then
            value, err = f(a, b)
        else
            value, err = f(a, b, c)
        end
        while err == null and len(tasks) > 0
            let next = array.remove(tasks, 1)
            next()
        end
        array.clear(tasks)
        return value, err
    end)
end
@__cadmium_get = fn(a, i)
    return a[i], a[i+1], a[i+2], a[i+3], a[i+4], a[i+5], a[i+6], a[i+7], a[i+8], a[i+9], a[i+10], a[i+11], a[i+12], a[i+13], a[i+14], a[i+15]
end
@__cadmium_put = fn(x, a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p)
    push(x, a) push(x, b) push(x, c) push(x, d) push(x, e) push(x, f) push(x, g) push(x, h)
    push(x, i) push(x, j) push(x, k) push(x, l) push(x, m) push(x, n) push(x, o) push(x, p)
end
@__cadmium_told = fn(e)
    return e.kind, e.message, e.hint, e.file, e.line
end
@__cadmium_keys = dict.keys
@__cadmium_values = dict.values
@__cadmium_set = dict.set
"#;

/// Functions of mathematics.
type OfOne = fn(f64) -> f64;
type OfTwo = fn(f64, f64) -> f64;

/// The functions of [`SETUP`] the host calls.
struct Functions {
    start: Value,
    get: Value,
    put: Value,
    told: Value,
    keys: Value,
    values: Value,
    set: Value,
    push: Value,
    len: Value,
    tostring: Value,
    mark: Value,
}

/// A plugin written in Magnesium.
pub struct Script {
    package: Package,
    /// The plugins it requires, by id.
    libraries: BTreeMap<String, Package>,
    cadmium: String,
    vm: Option<Vm>,
    functions: Option<Functions>,
    /// The plugin's functions Cadmium knows by number.
    handlers: HashMap<u32, Value>,
    next: u32,
    /// The functions in what a function gave last: they last until it is called again.
    given: HashMap<u32, Vec<u32>>,
    /// The files of its tests, when it is being tested.
    tests: Option<Vec<String>>,
    /// What it added, by kind, for its tests.
    added: Vec<(String, Json)>,
}

impl std::fmt::Debug for Script {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Script")
            .field("package", &self.package)
            .field("handlers", &self.handlers.len())
            .finish_non_exhaustive()
    }
}

/// The functions whose settings hold functions of the plugin that stay.
fn keeps_functions(name: &str) -> bool {
    matches!(
        name,
        "action" | "panel" | "tool" | "importer" | "exporter" | "on"
    )
}

/// `path`, imported by the module `importer`, as (plugin, file): of a plugin that is required when
/// the path starts with its id, otherwise beside the importer.
fn module_at(
    importer: &str,
    path: &str,
    libraries: &BTreeMap<String, Package>,
) -> (Option<String>, Vec<String>) {
    let library = |p: &str| {
        let (id, rest) = p.split_once('/')?;
        libraries
            .contains_key(id)
            .then(|| (id.to_owned(), rest.to_owned()))
    };
    if let Some((id, rest)) = library(path) {
        return (Some(id), vec![rest]);
    }
    let (of, inside) = match library(importer) {
        Some((id, rest)) => (Some(id), rest),
        None => (None, importer.to_owned()),
    };
    // Beside the file that imports it, or from the top of the plugin.
    let mut files = Vec::new();
    if let Some((dir, _)) = inside.rsplit_once('/') {
        files.push(format!("{dir}/{path}"));
    }
    files.push(path.to_owned());
    (of, files)
}

/// The first and the second result of a call, `null` where there is none.
fn two(all: Vec<Value>) -> (Value, Value) {
    let mut all = all.into_iter();
    let mut next = || all.next().unwrap_or_else(Value::null);
    (next(), next())
}

impl Script {
    /// The plugin in `package`, which imports modules of `libraries`, in Cadmium `cadmium`.
    pub fn new(
        package: Package,
        libraries: BTreeMap<String, Package>,
        cadmium: impl Into<String>,
    ) -> Script {
        Script {
            package,
            libraries,
            cadmium: cadmium.into(),
            vm: None,
            functions: None,
            handlers: HashMap::new(),
            next: 1,
            given: HashMap::new(),
            tests: None,
            added: Vec::new(),
        }
    }

    /// The plugin with its tests: the `.mg` files in its folder `tests`.
    pub fn with_tests(mut self) -> Script {
        let files = self.package.data_files("tests", &["mg"]);
        self.tests = Some(
            files
                .iter()
                .filter_map(|f| Some(f.file_stem()?.to_str()?.to_owned()))
                .collect(),
        );
        self
    }

    fn vm(&mut self) -> Result<&mut Vm, Failure> {
        self.vm.as_mut().ok_or_else(Failure::stopped)
    }

    fn functions(&self) -> Result<&Functions, Failure> {
        self.functions.as_ref().ok_or_else(Failure::stopped)
    }

    /// Makes the VM, with the plugin's modules within its reach.
    fn make(&mut self, api: &Api, main: &str) -> Result<(), Failure> {
        // (When the computer itself has no memory left the language ends the program: the log then
        // says who did.)
        static TOLD: std::sync::Once = std::sync::Once::new();
        TOLD.call_once(|| {
            magnesium::set_fatal_error_handler(Some(|message| {
                log::error!("a plugin ended the program: {message}");
            }));
        });
        let mut vm = Vm::new();
        vm.set_sandbox(true);
        vm.set_memory_limit(MEMORY);
        let handle = vm.cancel_handle();
        api.on_stop(move || {
            handle.cancel();
        });
        let host = |e: magnesium::HostError| Failure::new("CadmiumError", e.to_string());
        self.outside(&mut vm, api).map_err(host)?;
        let (package, libraries) = (self.package.clone(), self.libraries.clone());
        let ours = api::module(&self.cadmium, None);
        vm.set_module_resolver(move |importer, path| {
            if path == "cadmium" {
                return Some(("cadmium".into(), ours.clone()));
            }
            let (library, files) = module_at(importer, path, &libraries);
            let from = match &library {
                Some(id) => libraries.get(id)?,
                None => &package,
            };
            files.iter().find_map(|f| {
                let (name, source) = from.source(f)?;
                Some(match &library {
                    Some(id) => (format!("{id}/{name}"), source),
                    None => (name, source),
                })
            })
        });
        let named = main.strip_suffix(".mg").unwrap_or(main);
        let setup = format!(
            "{SETUP}\n@__cadmium_load = fn()\n    import \"{named}\" as plugin\n    return null\nend\n"
        );
        let read = vm
            .try_interpret_named(&setup, "cadmium start")
            .map_err(host)?;
        if read.is_err() {
            let failure = compile_failure(&vm)
                .unwrap_or_else(|| Failure::new("RuntimeError", vm.last_error_message()));
            return Err(failure);
        }
        let mut find = |name: &str| {
            vm.get_global(name)
                .ok_or_else(|| Failure::new("CadmiumError", format!("{name} is missing")))
        };
        self.functions = Some(Functions {
            start: find("__cadmium_start")?,
            get: find("__cadmium_get")?,
            put: find("__cadmium_put")?,
            told: find("__cadmium_told")?,
            keys: find("__cadmium_keys")?,
            values: find("__cadmium_values")?,
            set: find("__cadmium_set")?,
            push: find("push")?,
            len: find("len")?,
            tostring: find("tostring")?,
            mark: find("__cadmium_mark")?,
        });
        self.vm = Some(vm);
        Ok(())
    }

    /// What a script would reach outside with, replaced: printing goes to Cadmium's log, there is
    /// nobody to type, and the functions of mathematics that differ between computers are ours.
    fn outside(&self, vm: &mut Vm, api: &Api) -> Result<(), magnesium::HostError> {
        let printer = api.printer();
        let show = vm.get_global("tostring").unwrap_or_else(Value::null);
        vm.register_native_fn("print", -1, move |mut ctx| {
            let words: Vec<String> = (0..ctx.arg_count())
                .map(|i| {
                    if let Some(text) = ctx.arg_string(i) {
                        return text.to_owned();
                    }
                    ctx.arg(i)
                        .and_then(|v| ctx.call(&show, &[v]).ok()?.first()?.to_owned_string())
                        .unwrap_or_else(|| "?".into())
                })
                .collect();
            printer.print(&words.join("  "));
            Value::null()
        })?;
        vm.register_native_fn("input", -1, |mut ctx| {
            ctx.error(
                "PermissionError",
                "A plugin has no terminal to read from.",
                Some("Show a field in a panel instead."),
            )
        })?;
        let one: [(&str, OfOne); 8] = [
            ("sin", libm::sin),
            ("cos", libm::cos),
            ("tan", libm::tan),
            ("asin", libm::asin),
            ("acos", libm::acos),
            ("atan", libm::atan),
            ("exp", libm::exp),
            ("log", libm::log),
        ];
        for (name, f) in one {
            vm.register_native_fn(&format!("__cadmium_{name}"), 1, move |mut ctx| {
                match ctx.arg_numeric(0) {
                    Some(x) => Value::auto_val(f(x)),
                    None => ctx.error("TypeError", &format!("math.{name} takes a number"), None),
                }
            })?;
        }
        let two: [(&str, OfTwo); 2] = [("atan2", libm::atan2), ("pow", libm::pow)];
        for (name, f) in two {
            vm.register_native_fn(&format!("__cadmium_{name}"), 2, move |mut ctx| {
                match (ctx.arg_numeric(0), ctx.arg_numeric(1)) {
                    (Some(a), Some(b)) => Value::auto_val(f(a, b)),
                    _ => ctx.error("TypeError", &format!("math.{name} takes two numbers"), None),
                }
            })?;
        }
        Ok(())
    }

    /// Calls one of the host's own helpers.
    fn helper(
        &mut self,
        f: fn(&Functions) -> &Value,
        args: &[Value],
    ) -> Result<Vec<Value>, Failure> {
        let f = f(self.functions()?).clone();
        let vm = self.vm()?;
        match vm.call(&f, args) {
            Ok(all) => Ok(all),
            Err(e) => Err(failure(vm, e)),
        }
    }

    /// `v` for Cadmium. The functions in it get numbers, which are added to `new`.
    fn read(&mut self, v: &Value, depth: usize, new: &mut Vec<u32>) -> Result<Json, Failure> {
        let refuse = |what: &str| Err(Failure::new("TypeError", what));
        if v.is_null() {
            return Ok(Json::Null);
        }
        if let Some(on) = v.try_as_bool() {
            return Ok(Json::Bool(on));
        }
        if let Some(n) = v.try_as_numeric() {
            return match n.is_finite() {
                true => Ok(number(n)),
                false => refuse(&format!("{n} is not a number Cadmium can use")),
            };
        }
        if v.is_string() {
            return match v.to_owned_string() {
                Some(text) => Ok(Json::String(text)),
                None => refuse("a text that is not UTF-8 (use write_data for bytes)"),
            };
        }
        if depth >= DEEPEST {
            return refuse("the lists and dicts are too deep in each other");
        }
        if v.is_array() {
            return Ok(Json::Array(self.list(v, depth, new)?));
        }
        if v.is_dict() {
            let (keys, _) = two(self.helper(|f| &f.keys, std::slice::from_ref(v))?);
            let (values, _) = two(self.helper(|f| &f.values, std::slice::from_ref(v))?);
            let keys = self.list(&keys, depth, new)?;
            let values = self.list(&values, depth, new)?;
            let mut out = Map::with_capacity(keys.len());
            for (key, value) in keys.into_iter().zip(values) {
                let key = match key {
                    Json::String(s) => s,
                    Json::Number(n) => n.to_string(),
                    Json::Bool(b) => b.to_string(),
                    _ => return refuse("the names in a dict are texts or numbers"),
                };
                out.insert(key, value);
            }
            return Ok(Json::Object(out));
        }
        if v.is_callable() && !v.is_struct() {
            let id = self.next;
            self.next += 1;
            self.handlers.insert(id, v.clone());
            new.push(id);
            return Ok(serde_json::json!({ HANDLER: id }));
        }
        if v.is_error() {
            let (text, _) = two(self.helper(|f| &f.tostring, std::slice::from_ref(v))?);
            return Ok(Json::String(text.to_owned_string().unwrap_or_default()));
        }
        refuse(
            "Cadmium takes numbers, texts, true and false, null, lists and dicts (of a struct, make a dict)",
        )
    }

    fn list(&mut self, v: &Value, depth: usize, new: &mut Vec<u32>) -> Result<Vec<Json>, Failure> {
        let (count, _) = two(self.helper(|f| &f.len, std::slice::from_ref(v))?);
        let count = count.try_as_numeric().unwrap_or(0.0) as usize;
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let at = Value::auto_val(out.len() as f64);
            let some = self.helper(|f| &f.get, &[v.clone(), at])?;
            let left = count - out.len();
            for item in some.iter().take(left) {
                out.push(self.read(item, depth + 1, new)?);
            }
        }
        Ok(out)
    }

    /// `v` for the plugin.
    fn write(&mut self, v: &Json) -> Result<Value, Failure> {
        let made = |e: magnesium::HostError| Failure::new("MemoryError", e.to_string());
        Ok(match v {
            Json::Null => Value::null(),
            Json::Bool(on) => Value::bool_val(*on),
            Json::Number(n) => Value::auto_val(n.as_f64().unwrap_or(0.0)),
            Json::String(text) => {
                // (The safe way to a text of the VM's.)
                let vm = self.vm()?;
                vm.try_set_global_string("__cadmium_text", text)
                    .map_err(made)?;
                vm.try_get_global("__cadmium_text")
                    .map_err(made)?
                    .unwrap_or_else(Value::null)
            }
            Json::Array(all) => {
                let list = self.vm()?.new_array_value().map_err(made)?;
                let mut args = Vec::with_capacity(AT_ONCE + 1);
                for some in all.chunks(AT_ONCE) {
                    args.clear();
                    args.push(list.clone());
                    for item in some {
                        args.push(self.write(item)?);
                    }
                    if some.len() == AT_ONCE {
                        self.helper(|f| &f.put, &args)?;
                    } else {
                        for item in &args[1..] {
                            self.helper(|f| &f.push, &[list.clone(), item.clone()])?;
                        }
                    }
                }
                list
            }
            Json::Object(all) => {
                let dict = self.vm()?.new_dict_value().map_err(made)?;
                for (key, item) in all {
                    let key = self.write(&Json::String(key.clone()))?;
                    let item = self.write(item)?;
                    self.helper(|f| &f.set, &[dict.clone(), key, item])?;
                }
                dict
            }
        })
    }

    /// Runs a function of the plugin, answering what it asks. Gives what it gave, with the
    /// numbers of the functions in that.
    fn run(
        &mut self,
        f: &Value,
        args: &[Json],
        api: &mut Api,
    ) -> Result<(Json, Vec<u32>), Failure> {
        self.vm()?.clear_cancel();
        if api.is_stopped() {
            return Err(Failure::stopped());
        }
        let mut all = vec![f.clone(), Value::auto_val(args.len() as f64)];
        for i in 0..3 {
            all.push(match args.get(i) {
                Some(v) => self.write(v)?,
                None => Value::null(),
            });
        }
        let (co, _) = two(self.helper(|f| &f.start, &all)?);
        let mark = self.functions()?.mark.clone();
        loop {
            let vm = self.vm()?;
            match vm.resume(&co) {
                Ok(Resumed::Yielded(asked)) if asked.first() == Some(&mark) => {
                    let answer = self.asked(&asked, api);
                    if api.is_stopped() {
                        return Err(Failure::stopped());
                    }
                    let (failed, kind, value) = match answer {
                        Ok(v) => (false, String::new(), self.write(&v)?),
                        Err(e) if e.is_stopped() => return Err(e),
                        Err(e) => {
                            let text = Json::String(match e.hint.is_empty() {
                                true => e.message,
                                false => format!("{} ({})", e.message, e.hint),
                            });
                            (true, e.kind, self.write(&text)?)
                        }
                    };
                    let vm = self.vm()?;
                    vm.set_global_bool("__cadmium_failed", failed);
                    vm.set_global_string("__cadmium_kind", &kind);
                    vm.set_global("__cadmium_value", value);
                }
                Ok(Resumed::Yielded(_)) => {
                    return Err(Failure::new(
                        "StateError",
                        "coroutine.yield is for coroutines the plugin made itself",
                    ));
                }
                Ok(Resumed::Returned(gave)) => {
                    let (value, err) = two(gave);
                    if !err.is_null() {
                        return Err(self.told(&err));
                    }
                    let mut new = Vec::new();
                    let value = self.read(&value, 0, &mut new)?;
                    return Ok((value, new));
                }
                Err(e) => {
                    let failure = failure(vm, e);
                    vm.clear_error();
                    return Err(match api.is_stopped() {
                        true => Failure::stopped(),
                        false => failure,
                    });
                }
            }
        }
    }

    /// Has Cadmium do what a function of the API paused with.
    fn asked(&mut self, asked: &[Value], api: &mut Api) -> Result<Json, Failure> {
        let part = |i: usize| asked.get(i).cloned().unwrap_or_else(Value::null);
        let name = part(1).to_owned_string().unwrap_or_default();
        let mut new = Vec::new();
        let params = self
            .read(&part(2), 0, &mut new)
            .and_then(|options| together(options, self.read(&part(3), 0, &mut new)?));
        let answer = params.and_then(|params| {
            if crate::sdk::TEST_FUNCTIONS
                .iter()
                .any(|(n, _)| n.split('(').next() == Some(&name))
            {
                return self.as_the_user(&name, &params, api);
            }
            if self.tests.is_some() && keeps_functions(&name) {
                self.added.push((name.clone(), params.clone()));
            }
            api.call(&name, params)
        });
        if answer.is_err() || !keeps_functions(&name) {
            for id in new {
                self.handlers.remove(&id);
            }
        }
        answer
    }

    /// Does what the user does, for a test: calls the plugin's own functions while the test waits.
    fn as_the_user(&mut self, name: &str, params: &Json, api: &mut Api) -> Result<Json, Failure> {
        let wrong = |what: String| Err(Failure::new("TestError", what));
        if self.tests.is_none() {
            return wrong(format!("{name} is for the plugin's tests only"));
        }
        let text = |key: &str| params[key].as_str().unwrap_or_default().to_owned();
        let find = |s: &Script, kinds: &[&str], called: &str| {
            let found = s.added.iter().rev().find(|(kind, p)| {
                kinds.contains(&kind.as_str()) && p["name"].as_str() == Some(called)
            });
            found
                .map(|(kind, p)| (kind.clone(), p.clone()))
                .ok_or_else(|| {
                    let there: Vec<&str> = s
                        .added
                        .iter()
                        .filter(|(kind, _)| kinds.contains(&kind.as_str()))
                        .filter_map(|(_, p)| p["name"].as_str())
                        .collect();
                    Failure::new(
                        "TestError",
                        format!(
                            "the plugin adds no \u{201c}{called}\u{201d} (it adds: {})",
                            there.join(", ")
                        ),
                    )
                })
        };
        match name {
            "run_action" => {
                let (_, p) = find(self, &["action"], &text("name"))?;
                self.call_again(&p["run"], vec![], api)
            }
            "import_file" => {
                let (_, p) = find(self, &["importer"], &text("name"))?;
                let path = std::path::PathBuf::from(text("path"));
                let path = match path.is_absolute() {
                    true => path,
                    false => self.package.folder.join(path),
                };
                let shown =
                    |p: Option<&std::ffi::OsStr>| p.map(|s| s.to_string_lossy().into_owned());
                let file = serde_json::json!({
                    "path": path.display().to_string(),
                    "name": shown(path.file_stem()),
                    "folder": path.parent().map(|p| p.display().to_string()),
                });
                self.call_again(&p["run"], vec![file], api)
            }
            "set_row" => {
                let (kind, p) = find(self, &["panel", "tool"], &text("panel"))?;
                let rows = match kind.as_str() {
                    "panel" => &p["rows"],
                    _ => &p["options"]["rows"],
                };
                let gave = self.call_again(rows, vec![], api)?;
                let label = text("label");
                let row = gave.as_array().into_iter().flatten().find_map(|r| {
                    if r["label"].as_str() == Some(&label) {
                        return Some(r["change"].clone());
                    }
                    let buttons = r["buttons"].as_array()?;
                    let b = buttons
                        .iter()
                        .find(|b| b["label"].as_str() == Some(&label))?;
                    Some(b["run"].clone())
                });
                // (What cannot be a row is found here, as it would be in the panel.)
                crate::rows::read(&gave).map_err(|e| Failure::new("TestError", e))?;
                let Some(change) = row else {
                    return wrong(format!(
                        "\u{201c}{}\u{201d} has no row \u{201c}{label}\u{201d}",
                        text("panel")
                    ));
                };
                let value = params["value"].clone();
                let args = if value.is_null() { vec![] } else { vec![value] };
                self.call_again(&change, args, api)
            }
            "use_tool" => {
                let (_, p) = find(self, &["tool"], &text("name"))?;
                let rays = params["rays"].clone();
                let picked = api.call("pick", serde_json::json!({ "rays": rays }))?;
                let mut ats = Vec::new();
                for (i, at) in picked.as_array().into_iter().flatten().enumerate() {
                    let mut at = match at {
                        Json::Object(_) => at.clone(),
                        _ => serde_json::json!({
                            "position": null, "normal": null, "uv": null,
                            "set": null, "object": null, "triangle": null,
                        }),
                    };
                    at["ray"] = rays[i].clone();
                    for key in ["shift", "ctrl", "alt"] {
                        at[key] = Json::Bool(false);
                    }
                    ats.push(at);
                }
                let Some(mut last) = ats.last().cloned() else {
                    return wrong("\u{201c}rays\u{201d} is empty".into());
                };
                last["rays"] = rays;
                let options = &p["options"];
                for (i, at) in ats.into_iter().enumerate() {
                    let run = &options[if i == 0 { "press" } else { "drag" }];
                    if handler_in(run).is_some() {
                        self.call_again(run, vec![at], api)?;
                    }
                }
                match handler_in(&options["release"]) {
                    Some(_) => self.call_again(&options["release"], vec![last], api),
                    None => Ok(Json::Null),
                }
            }
            other => wrong(format!("there is no function \u{201c}{other}\u{201d}")),
        }
    }

    /// Calls function `f` of the plugin while another waits.
    fn call_again(&mut self, f: &Json, args: Vec<Json>, api: &mut Api) -> Result<Json, Failure> {
        let handler = handler_in(f)
            .ok_or_else(|| Failure::new("TestError", "there is no function for that"))?;
        self.call(handler, args, api)
    }

    /// The error a function gave as its second result.
    fn told(&mut self, err: &Value) -> Failure {
        if !err.is_error() {
            let text = self
                .helper(|f| &f.tostring, std::slice::from_ref(err))
                .ok()
                .and_then(|all| all.first()?.to_owned_string());
            return Failure::new("Error", text.unwrap_or_default());
        }
        let all = match self.helper(|f| &f.told, std::slice::from_ref(err)) {
            Ok(all) => all,
            Err(e) => return e,
        };
        let text = |i: usize| {
            all.get(i)
                .and_then(|v: &Value| v.to_owned_string())
                .unwrap_or_default()
        };
        let line = all.get(4).and_then(Value::try_as_numeric).unwrap_or(0.0) as u32;
        let mut out = Failure {
            kind: text(0),
            message: text(1),
            hint: text(2),
            file: text(3).into(),
            line,
            trace: Default::default(),
        };
        // (Of an error of the API, the place would be in the API.)
        if &*out.file == "cadmium" {
            (out.file, out.line) = (Default::default(), 0);
        }
        out
    }
}

/// The first error of the last compile, with the others after it.
fn compile_failure(vm: &Vm) -> Option<Failure> {
    let all = vm.compile_errors();
    let first = all.first()?;
    Some(Failure {
        kind: "CompileError".into(),
        message: first.message.clone(),
        hint: first.hint.clone(),
        file: first.file.as_str().into(),
        line: first.line.max(0) as u32,
        trace: all
            .iter()
            .skip(1)
            // (That a file with errors cannot be imported follows from them.)
            .filter(|e| !e.message.starts_with("Cannot import"))
            .take(10)
            .map(ToString::to_string)
            .collect(),
    })
}

fn failure(vm: &Vm, e: InterpretError) -> Failure {
    match e {
        InterpretError::RuntimeError(e) => Failure {
            kind: e.kind().to_owned(),
            message: e.message().to_owned(),
            hint: e.hint().to_owned(),
            file: e.file().into(),
            line: e.line().max(0) as u32,
            trace: vm
                .last_error_trace()
                .lines()
                .map(|l| l.trim().to_owned())
                .filter(|l| !l.contains("(cadmium start:"))
                .take(30)
                .collect(),
        },
        InterpretError::HostError(e) => Failure::new("CadmiumError", e.to_string()),
        InterpretError::CompileError => {
            compile_failure(vm).unwrap_or_else(|| Failure::new("CompileError", "it cannot be read"))
        }
        InterpretError::Yield => Failure::new("StateError", "it paused where it cannot"),
    }
}

impl Extension for Script {
    fn load(&mut self, api: &mut Api) -> Result<(), Failure> {
        let main = self
            .package
            .manifest
            .main
            .clone()
            .ok_or_else(|| Failure::new("CadmiumError", "the plugin holds no code"))?;
        if self.package.source(&main).is_none() {
            return Err(Failure::new(
                "CadmiumError",
                format!("the plugin has no file \u{201c}{main}\u{201d}"),
            ));
        }
        self.make(api, &main)?;
        let load = self
            .vm()?
            .get_global("__cadmium_load")
            .ok_or_else(Failure::stopped)?;
        self.run(&load, &[], api)?;
        let Some(files) = self.tests.clone() else {
            return Ok(());
        };
        // The tests, after the plugin: a list of what each file gives.
        let mut source = String::from("@__cadmium_tests = fn()\n");
        for (i, file) in files.iter().enumerate() {
            source.push_str(&format!("    import \"tests/{file}\" as t{i}\n"));
        }
        let all: Vec<_> = (0..files.len()).map(|i| format!("t{i}")).collect();
        source.push_str(&format!("    return [{}]\nend\n", all.join(", ")));
        let vm = self.vm()?;
        let read = vm
            .try_interpret_named(&source, "cadmium start")
            .map_err(|e| Failure::new("CadmiumError", e.to_string()))?;
        if read.is_err() {
            return Err(compile_failure(vm).unwrap_or_else(Failure::stopped));
        }
        let load = vm
            .get_global("__cadmium_tests")
            .ok_or_else(Failure::stopped)?;
        let (gave, _) = self.run(&load, &[], api)?;
        let mut tests = Map::new();
        for (file, functions) in files.iter().zip(gave.as_array().into_iter().flatten()) {
            let functions: Map<String, Json> = functions
                .as_object()
                .into_iter()
                .flatten()
                .filter(|(name, f)| name.starts_with("test_") && handler_in(f).is_some())
                .map(|(name, f)| (name.clone(), f.clone()))
                .collect();
            tests.insert(file.clone(), Json::Object(functions));
        }
        api.tell_tests(Json::Object(tests))
    }

    fn call(&mut self, handler: u32, args: Vec<Json>, api: &mut Api) -> Result<Json, Failure> {
        let f = self.handlers.get(&handler).cloned().ok_or_else(|| {
            Failure::new(
                "StateError",
                "the function that was to be called is no longer there",
            )
        })?;
        let (value, new) = self.run(&f, &args, api)?;
        for old in self.given.insert(handler, new).unwrap_or_default() {
            self.handlers.remove(&old);
            // (Nothing was kept of what they gave either.)
            for inner in self.given.remove(&old).unwrap_or_default() {
                self.handlers.remove(&inner);
            }
        }
        Ok(value)
    }
}

/// Whether `v` is a function of the plugin.
pub fn is_function(v: &Json) -> bool {
    handler_in(v).is_some()
}

/// Reads and checks the plugin in `package` without running it: what its author is told of
/// errors in its files, types included.
pub fn check(package: &Package, libraries: &BTreeMap<String, Package>) -> Result<(), Vec<String>> {
    let Some(main) = &package.manifest.main else {
        return Ok(());
    };
    let Some((name, source)) = package.source(main) else {
        return Err(vec![format!(
            "the plugin has no file \u{201c}{main}\u{201d}"
        )]);
    };
    let mut vm = Vm::new();
    vm.set_sandbox(true);
    let (own, libs) = (package.clone(), libraries.clone());
    let ours = api::module("0.0.0", None);
    vm.set_module_resolver(move |importer, path| {
        if path == "cadmium" {
            return Some(("cadmium".into(), ours.clone()));
        }
        let (library, files) = module_at(importer, path, &libs);
        let from = match &library {
            Some(id) => libs.get(id)?,
            None => &own,
        };
        files.iter().find_map(|f| {
            let (name, source) = from.source(f)?;
            Some((
                library
                    .as_ref()
                    .map_or(name.clone(), |id| format!("{id}/{name}")),
                source,
            ))
        })
    });
    match vm.try_compile_named(&source, &name) {
        Ok(Some(_)) => Ok(()),
        Ok(None) => Err(vm
            .compile_errors()
            .iter()
            .map(ToString::to_string)
            .collect()),
        Err(e) => Err(vec![e.to_string()]),
    }
}
