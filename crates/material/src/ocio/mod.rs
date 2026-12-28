//! Reads configurations of OpenColorIO (<https://opencolorio.org>), the way studios share how
//! their colours are to be shown, and turns their views into tables ([`DisplayTable`]).
//!
//! It is a reader of its own, for as much as views are made of; what it does not know it says, and
//! the views that need it are not offered.

pub mod aces1;
pub mod aces2;
pub mod lut;
pub mod ops;
pub mod yaml;

use crate::display::DisplayTable;
use crate::space::Primaries;
use glam::{DMat3, DVec3, Vec3};
use lut::LutFile;
use ops::{Log, Negative, Op};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use yaml::Node;

/// How often transforms may lead to others.
const MAX_DEPTH: usize = 40;
/// Files larger than this are not read.
const MAX_BYTES: u64 = 256 << 20;

/// What space the numbers of a colour space lead to: the light of the scene or of the screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Scene,
    Display,
}

#[derive(Debug, Clone)]
struct Space {
    names: Vec<String>,
    side: Side,
    data: bool,
    to: Option<Node>,
    from: Option<Node>,
}

#[derive(Debug, Clone)]
struct ViewTransform {
    name: String,
    side: Side,
    from: Option<Node>,
    to: Option<Node>,
}

/// One way a display shows pictures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct View {
    pub name: String,
    space: String,
    transform: String,
    looks: String,
}

/// A configuration.
#[derive(Debug)]
pub struct Config {
    folder: PathBuf,
    search: Vec<PathBuf>,
    roles: Vec<(String, String)>,
    spaces: Vec<Space>,
    transforms: Vec<ViewTransform>,
    default_transform: String,
    looks: Vec<Node>,
    pub displays: Vec<(String, Vec<View>)>,
    /// Tables that were read.
    files: Mutex<HashMap<PathBuf, LutFile>>,
}

fn same(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

fn vector(node: &Node, key: &str, usual: f64) -> Result<DVec3, String> {
    let Some(n) = node.get(key) else {
        return Ok(DVec3::splat(usual));
    };
    match n.numbers().as_deref() {
        Some([x]) => Ok(DVec3::splat(*x)),
        Some([x, y, z, ..]) => Ok(DVec3::new(*x, *y, *z)),
        _ => Err(format!(
            "\u{201c}{key}\u{201d} is not one, three or four numbers"
        )),
    }
}

impl Config {
    /// Reads the file at `path`.
    pub fn read(path: &Path) -> Result<Config, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let folder = path.parent().map(Path::to_owned).unwrap_or_default();
        Config::parse(&text, folder)
    }

    /// A configuration's text, its tables being looked for from `folder`.
    pub fn parse(text: &str, folder: PathBuf) -> Result<Config, String> {
        let root = yaml::read(text)?;
        if root.get("ocio_profile_version").is_none() {
            return Err("it is not a configuration of OpenColorIO".into());
        }
        let search = root.get("search_path").map(Node::texts).unwrap_or_default();
        let mut spaces = Vec::new();
        for (key, side) in [
            ("colorspaces", Side::Scene),
            ("display_colorspaces", Side::Display),
        ] {
            for n in root.get(key).map(Node::list).unwrap_or_default() {
                let mut names = vec![n.text_of("name").to_owned()];
                names.extend(n.get("aliases").map(Node::texts).unwrap_or_default());
                let either = |a: &str, b: &str| n.get(a).or_else(|| n.get(b)).cloned();
                let (to, from) = match side {
                    Side::Scene => (
                        either("to_scene_reference", "to_reference"),
                        either("from_scene_reference", "from_reference"),
                    ),
                    Side::Display => (
                        either("to_display_reference", "to_reference"),
                        either("from_display_reference", "from_reference"),
                    ),
                };
                spaces.push(Space {
                    names,
                    side,
                    data: same(n.text_of("isdata"), "true"),
                    to,
                    from,
                });
            }
        }
        let transforms = root
            .get("view_transforms")
            .map(Node::list)
            .unwrap_or_default()
            .iter()
            .map(|n| {
                let scene = n
                    .get("from_scene_reference")
                    .or(n.get("to_scene_reference"));
                let side = match scene {
                    Some(_) => Side::Scene,
                    None => Side::Display,
                };
                let get =
                    |a: &str, b: &str| n.get(if side == Side::Scene { a } else { b }).cloned();
                ViewTransform {
                    name: n.text_of("name").to_owned(),
                    side,
                    from: get("from_scene_reference", "from_display_reference"),
                    to: get("to_scene_reference", "to_display_reference"),
                }
            })
            .collect();
        let view = |n: &Node| View {
            name: n.text_of("name").to_owned(),
            space: match n.text_of("display_colorspace") {
                "" => n.text_of("colorspace").to_owned(),
                s => s.to_owned(),
            },
            transform: n.text_of("view_transform").to_owned(),
            looks: n.text_of("looks").to_owned(),
        };
        let shared: Vec<View> = root
            .get("shared_views")
            .map(Node::list)
            .unwrap_or_default()
            .iter()
            .map(view)
            .collect();
        let hidden = |key: &str| root.get(key).map(Node::texts).unwrap_or_default();
        let (active_displays, active_views) = (hidden("active_displays"), hidden("active_views"));
        let mut displays: Vec<(String, Vec<View>)> = Vec::new();
        for (display, list) in root.get("displays").map(Node::map).unwrap_or_default() {
            let mut views = Vec::new();
            for n in list.list() {
                if n.tag == "Views" {
                    let names = n.list().iter().filter_map(Node::text);
                    let found = names.filter_map(|name| shared.iter().find(|v| v.name == name));
                    views.extend(found.cloned());
                } else {
                    views.push(view(n));
                }
            }
            for v in &mut views {
                if v.space == "<USE_DISPLAY_NAME>" {
                    v.space = display.clone();
                }
            }
            // (Those the configuration leaves in, in the order it wants them.)
            if !active_views.is_empty() {
                views.retain(|v| active_views.contains(&v.name));
                views.sort_by_key(|v| active_views.iter().position(|a| *a == v.name));
            }
            if !views.is_empty()
                && (active_displays.is_empty() || active_displays.contains(display))
            {
                displays.push((display.clone(), views));
            }
        }
        if !active_displays.is_empty() {
            displays.sort_by_key(|(d, _)| active_displays.iter().position(|a| a == d));
        }
        if displays.is_empty() {
            return Err("it has no displays".into());
        }
        Ok(Config {
            search: search.iter().map(|s| folder.join(s)).collect(),
            folder,
            roles: root
                .get("roles")
                .map(Node::map)
                .unwrap_or_default()
                .iter()
                .filter_map(|(k, v)| Some((k.clone(), v.text()?.to_owned())))
                .collect(),
            spaces,
            transforms,
            default_transform: root.text_of("default_view_transform").to_owned(),
            looks: root
                .get("looks")
                .map(Node::list)
                .unwrap_or_default()
                .to_vec(),
            displays,
            files: Mutex::default(),
        })
    }

    fn space(&self, name: &str) -> Result<&Space, String> {
        let name = name.trim();
        let role = self.roles.iter().find(|(r, _)| same(r, name));
        let name = role.map_or(name, |(_, s)| s);
        self.spaces
            .iter()
            .find(|s| s.names.iter().any(|n| same(n, name)))
            .ok_or_else(|| format!("it has no color space \u{201c}{name}\u{201d}"))
    }

    fn file(&self, name: &str) -> Result<LutFile, String> {
        if name.contains('$') || name.contains('%') {
            return Err(format!("\u{201c}{name}\u{201d} depends on the shot"));
        }
        let folders = self.search.iter().chain(std::iter::once(&self.folder));
        let found = folders
            .map(|f| f.join(name))
            // (Not on another computer than the configuration: that would only be looked for there.)
            .find(|p| !cadmium_paths::leads_elsewhere(p, &self.folder) && p.is_file())
            .ok_or_else(|| format!("its file \u{201c}{name}\u{201d} is missing"))?;
        let mut files = self.files.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(f) = files.get(&found) {
            return Ok(f.clone());
        }
        let say = |e: String| format!("\u{201c}{name}\u{201d}: {e}");
        let size = std::fs::metadata(&found).map_or(0, |m| m.len());
        if size > MAX_BYTES {
            return Err(say("it is too large".into()));
        }
        let text = std::fs::read_to_string(&found).map_err(|e| say(e.to_string()))?;
        let lut = lut::read(name, &text).map_err(say)?;
        files.insert(found, lut.clone());
        Ok(lut)
    }

    /// The steps of the transform `node`; `back`: the other way round.
    fn steps(&self, node: &Node, back: bool, depth: usize) -> Result<Vec<Op>, String> {
        if depth > MAX_DEPTH {
            return Err("its transforms lead to each other without an end".into());
        }
        let back = back != same(node.text_of("direction"), "inverse");
        let negative = match node.text_of("style").to_ascii_lowercase().as_str() {
            "mirror" => Negative::Mirror,
            "pass_thru" => Negative::Pass,
            _ => Negative::Clamp,
        };
        let forward = match node.tag.as_str() {
            "GroupTransform" => {
                let children = node.get("children").map(Node::list).unwrap_or_default();
                let mut all = Vec::new();
                let mut add = |c: &Node| -> Result<(), String> {
                    all.extend(self.steps(c, back, depth + 1)?);
                    Ok(())
                };
                if back {
                    children.iter().rev().try_for_each(&mut add)?;
                } else {
                    children.iter().try_for_each(&mut add)?;
                }
                return Ok(all);
            }
            "ColorSpaceTransform" => {
                let (a, b) = (node.text_of("src"), node.text_of("dst"));
                let (a, b) = if back { (b, a) } else { (a, b) };
                return self.convert(a, b, depth + 1);
            }
            "MatrixTransform" => {
                let m = match node.get("matrix").and_then(Node::numbers) {
                    None => DMat3::IDENTITY,
                    Some(m) if m.len() == 16 => DMat3::from_cols_array(&[
                        m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10],
                    ]),
                    Some(_) => return Err("a matrix does not have 16 numbers".into()),
                };
                vec![Op::Matrix(m, vector(node, "offset", 0.0)?)]
            }
            "FileTransform" => {
                let tetrahedral = matches!(node.text_of("interpolation"), "tetrahedral" | "best");
                vec![match self.file(node.text_of("src"))? {
                    LutFile::Curves(l) => Op::Curves(Arc::new(l), false),
                    LutFile::Grid(l) => Op::Grid(Arc::new(lut::Lut3 { tetrahedral, ..l })),
                    LutFile::Matrix(m, offset) => Op::Matrix(m, offset),
                }]
            }
            "ExponentTransform" => vec![Op::Power(vector(node, "value", 1.0)?, negative)],
            "ExponentWithLinearTransform" => {
                let (gamma, offset) = (vector(node, "gamma", 1.0)?, vector(node, "offset", 0.0)?);
                if gamma.min_element() <= 1.0 || offset.min_element() <= 0.0 {
                    vec![Op::Power(gamma, negative)]
                } else {
                    vec![Op::PowerLine(gamma, offset, true, negative)]
                }
            }
            "LogTransform" | "LogAffineTransform" | "LogCameraTransform" => {
                let base = node.get("base").and_then(Node::number).unwrap_or(2.0);
                let line = match node.get("lin_side_break") {
                    Some(_) => {
                        let slope = node.get("linear_slope").map(|_| ());
                        let slope = slope.map(|()| vector(node, "linear_slope", 1.0));
                        Some((vector(node, "lin_side_break", 0.0)?, slope.transpose()?))
                    }
                    None => None,
                };
                let log = Log {
                    base,
                    log_slope: vector(node, "log_side_slope", 1.0)?,
                    log_offset: vector(node, "log_side_offset", 0.0)?,
                    lin_slope: vector(node, "lin_side_slope", 1.0)?,
                    lin_offset: vector(node, "lin_side_offset", 0.0)?,
                    line,
                };
                if base <= 0.0 || base == 1.0 {
                    return Err("a logarithm has no such base".into());
                }
                vec![Op::Log(log, false)]
            }
            "AllocationTransform" => {
                let vars = node.get("vars").and_then(Node::numbers).unwrap_or_default();
                let (low, high) = match vars.as_slice() {
                    [low, high, ..] if low != high => (*low, *high),
                    _ => (0.0, 1.0),
                };
                let scale = 1.0 / (high - low);
                let fit = Op::Matrix(
                    DMat3::from_diagonal(DVec3::splat(scale)),
                    DVec3::splat(-low * scale),
                );
                match node.text_of("allocation") {
                    "lg2" => {
                        let log = Log {
                            base: 2.0,
                            log_slope: DVec3::ONE,
                            log_offset: DVec3::ZERO,
                            lin_slope: DVec3::ONE,
                            lin_offset: DVec3::splat(vars.get(2).copied().unwrap_or(0.0)),
                            line: None,
                        };
                        vec![Op::Log(log, false), fit]
                    }
                    _ => vec![fit],
                }
            }
            "CDLTransform" => {
                let clamp = same(node.text_of("style"), "asc");
                let cut = Op::Range {
                    low: Some(0.0),
                    high: Some(1.0),
                };
                let mut all = vec![Op::Matrix(
                    DMat3::from_diagonal(vector(node, "slope", 1.0)?),
                    vector(node, "offset", 0.0)?,
                )];
                if clamp {
                    all.push(cut.clone());
                }
                let power = vector(node, "power", 1.0)?;
                if power != DVec3::ONE {
                    all.push(Op::Power(power, Negative::Pass));
                }
                let sat = node.get("sat").or(node.get("saturation"));
                if let Some(s) = sat.and_then(Node::number).filter(|s| *s != 1.0) {
                    all.push(Op::Saturation(s));
                }
                if clamp {
                    all.push(cut);
                }
                all
            }
            "RangeTransform" => {
                let get = |k: &str| node.get(k).and_then(Node::number);
                let (a, b) = (get("min_in_value"), get("max_in_value"));
                let (c, d) = (get("min_out_value"), get("max_out_value"));
                let (scale, offset) = match (a, b, c, d) {
                    (Some(a), Some(b), Some(c), Some(d)) if a != b => {
                        let s = (d - c) / (b - a);
                        (s, c - a * s)
                    }
                    (Some(a), _, Some(c), _) => (1.0, c - a),
                    (_, Some(b), _, Some(d)) => (1.0, d - b),
                    _ => (1.0, 0.0),
                };
                let m = DMat3::from_diagonal(DVec3::splat(scale));
                let mut all = vec![Op::Matrix(m, DVec3::splat(offset))];
                if !same(node.text_of("style"), "noClamp") {
                    all.push(Op::Range { low: c, high: d });
                }
                all
            }
            "LookTransform" => {
                let looks = node.text_of("looks");
                let (a, b) = (node.text_of("src"), node.text_of("dst"));
                if back {
                    return Err("a look cannot be taken off again".into());
                }
                let (mut all, space) = self.with_looks(a, looks, depth + 1)?;
                all.extend(self.convert(&space, b, depth + 1)?);
                return Ok(all);
            }
            "DisplayViewTransform" if !back => {
                let (display, view) = (node.text_of("display"), node.text_of("view"));
                return self.view_steps(node.text_of("src"), display, view, depth + 1);
            }
            "BuiltinTransform" => ops::builtin(node.text_of("style"))?,
            "" => Vec::new(),
            other => {
                return Err(format!(
                    "steps of the kind \u{201c}{other}\u{201d} are not known here"
                ));
            }
        };
        if back {
            forward.iter().rev().map(Op::inverse).collect()
        } else {
            Ok(forward)
        }
    }

    /// From a space to the light its side counts from, or (`back`) the other way.
    fn reference(&self, s: &Space, back: bool, depth: usize) -> Result<Vec<Op>, String> {
        let (first, second) = if back {
            (&s.from, &s.to)
        } else {
            (&s.to, &s.from)
        };
        match (first, second) {
            (Some(n), _) => self.steps(n, false, depth),
            (None, Some(n)) => self.steps(n, true, depth),
            (None, None) => Ok(Vec::new()),
        }
    }

    /// From the light of the scene to that of the screen (or back), as the view transform `t` does.
    fn cross(&self, t: &ViewTransform, back: bool, depth: usize) -> Result<Vec<Op>, String> {
        let (first, second) = if back {
            (&t.to, &t.from)
        } else {
            (&t.from, &t.to)
        };
        match (first, second) {
            (Some(n), _) => self.steps(n, false, depth),
            (None, Some(n)) => self.steps(n, true, depth),
            (None, None) => Ok(Vec::new()),
        }
    }

    /// The view transform by which the scene's light is the screen's where none is named.
    fn usual_transform(&self) -> Result<&ViewTransform, String> {
        let named = self
            .transforms
            .iter()
            .find(|t| same(&t.name, &self.default_transform));
        named
            .or_else(|| self.transforms.iter().find(|t| t.side == Side::Scene))
            .ok_or_else(|| "it does not say how the scene is shown on a screen".into())
    }

    /// The steps from the colour space `a` to `b`.
    fn convert(&self, a: &str, b: &str, depth: usize) -> Result<Vec<Op>, String> {
        let (a, b) = (self.space(a)?, self.space(b)?);
        if a.data || b.data || a.names[0] == b.names[0] {
            return Ok(Vec::new());
        }
        let mut all = self.reference(a, false, depth)?;
        if a.side != b.side {
            let back = a.side == Side::Display;
            all.extend(self.cross(self.usual_transform()?, back, depth)?);
        }
        all.extend(self.reference(b, true, depth)?);
        Ok(all)
    }

    /// The steps of the looks `looks` on a colour of space `from`, and the space it is in then.
    fn with_looks(
        &self,
        from: &str,
        looks: &str,
        depth: usize,
    ) -> Result<(Vec<Op>, String), String> {
        let mut all = Vec::new();
        let mut space = from.to_owned();
        for name in looks
            .split([',', ':'])
            .map(str::trim)
            .filter(|l| !l.is_empty())
        {
            let (back, name) = match name.strip_prefix('-') {
                Some(n) => (true, n.trim()),
                None => (false, name.trim_start_matches('+').trim()),
            };
            let look = self
                .looks
                .iter()
                .find(|l| same(l.text_of("name"), name))
                .ok_or_else(|| format!("it has no look \u{201c}{name}\u{201d}"))?;
            let within = look.text_of("process_space").to_owned();
            all.extend(self.convert(&space, &within, depth)?);
            let (first, second) = ("transform", "inverse_transform");
            let (first, second) = if back {
                (second, first)
            } else {
                (first, second)
            };
            match (look.get(first), look.get(second)) {
                (Some(n), _) => all.extend(self.steps(n, false, depth)?),
                (None, Some(n)) => all.extend(self.steps(n, true, depth)?),
                (None, None) => {}
            }
            space = within;
        }
        Ok((all, space))
    }

    /// The steps from the colour space `from` to what `view` shows on `display`.
    fn view_steps(
        &self,
        from: &str,
        display: &str,
        view: &str,
        depth: usize,
    ) -> Result<Vec<Op>, String> {
        let v = self
            .displays
            .iter()
            .find(|(d, _)| d == display)
            .and_then(|(_, views)| views.iter().find(|v| v.name == view))
            .ok_or_else(|| {
                format!("it has no view \u{201c}{view}\u{201d} of \u{201c}{display}\u{201d}")
            })?;
        let to = self.space(&v.space)?;
        if to.data {
            return Ok(Vec::new());
        }
        let (mut all, from) = self.with_looks(from, &v.looks, depth)?;
        if v.transform.is_empty() {
            all.extend(self.convert(&from, &v.space, depth)?);
            return Ok(all);
        }
        let t = self
            .transforms
            .iter()
            .find(|t| same(&t.name, &v.transform))
            .ok_or_else(|| format!("it has no view transform \u{201c}{}\u{201d}", v.transform))?;
        let from = self.space(&from)?;
        all.extend(self.reference(from, false, depth)?);
        if from.side != t.side {
            let back = from.side == Side::Display;
            all.extend(self.cross(self.usual_transform()?, back, depth)?);
        }
        all.extend(self.cross(t, false, depth)?);
        all.extend(self.reference(to, true, depth)?);
        Ok(all)
    }

    /// The steps from the light everything is painted in to one of its colour spaces, and its name.
    fn working(&self) -> Result<(Vec<Op>, String), String> {
        // Its own name for linear light of Rec. 709's primaries, if it has one.
        for name in [
            "lin_rec709_scene",
            "lin_rec709",
            "lin_srgb",
            "Linear Rec.709 (sRGB)",
            "Linear Rec.709",
            "Utility - Linear - sRGB",
            "Utility - Linear - Rec.709",
            "Linear BT.709",
        ] {
            if let Ok(s) = self.space(name) {
                return Ok((Vec::new(), s.names[0].clone()));
            }
        }
        for (name, to) in [
            ("aces_interchange", Primaries::REC709.to(&Primaries::AP0)),
            ("ACES2065-1", Primaries::REC709.to(&Primaries::AP0)),
            ("ACES - ACES2065-1", Primaries::REC709.to(&Primaries::AP0)),
            ("ACEScg", Primaries::REC709.to(&Primaries::AP1)),
            ("cie_xyz_d65_interchange", Primaries::REC709.to_xyz()),
        ] {
            if let Ok(s) = self.space(name) {
                return Ok((vec![Op::Matrix(to, DVec3::ZERO)], s.names[0].clone()));
            }
        }
        // (Small ones of games and renderers work in it without saying so.)
        let s = self
            .space("scene_linear")
            .map_err(|_| "it does not say what its light is")?;
        Ok((Vec::new(), s.names[0].clone()))
    }

    /// What `view` shows on `display`, as a function of light.
    pub fn view(&self, display: &str, view: &str) -> Result<impl Fn(Vec3) -> Vec3 + use<>, String> {
        let (mut all, from) = self.working()?;
        let steps = self.view_steps(&from, display, view, 0)?;
        if steps.is_empty() {
            // (Numbers as they are.)
            all.clear();
        }
        all.extend(steps);
        Ok(move |light: Vec3| {
            let c = all.iter().fold(light.as_dvec3(), |c, op| op.apply(c));
            c.as_vec3()
        })
    }

    /// The table of `view` on `display`.
    pub fn table(&self, display: &str, view: &str) -> Result<DisplayTable, String> {
        let show = self.view(display, view)?;
        Ok(DisplayTable::of(DisplayTable::SIDE, |c| {
            let shown = show(c);
            // (What is not a number is black.)
            Vec3::from(
                shown
                    .to_array()
                    .map(|v| if v > 0.0 { v.min(1.0) } else { 0.0 }),
            )
        }))
    }
}

/// The table of a file that is one: a `.cube` or `.spi3d` that takes light as it is.
pub fn table_of_lut(path: &Path) -> Result<DisplayTable, String> {
    let size = std::fs::metadata(path).map_or(0, |m| m.len());
    if size > MAX_BYTES {
        return Err("it is too large".into());
    }
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let name = path.to_string_lossy();
    let op = match lut::read(&name, &text)? {
        LutFile::Curves(l) => Op::Curves(Arc::new(l), false),
        LutFile::Grid(l) => Op::Grid(Arc::new(lut::Lut3 {
            tetrahedral: true,
            ..l
        })),
        LutFile::Matrix(..) => return Err("it is a matrix, not a table".into()),
    };
    // (Such files are made for colours as screens have them.)
    Ok(DisplayTable::of(DisplayTable::SIDE, |c| {
        let coded = c.map(|v| crate::color::linear_to_srgb(v.min(1.0)));
        op.apply(coded.as_dvec3())
            .as_vec3()
            .clamp(Vec3::ZERO, Vec3::ONE)
    }))
}

#[cfg(test)]
mod tests;
