//! The graph editor: the nodes of a procedural graph on a canvas under the 3D and 2D views, with
//! their wires, a picture of what each gives, and the settings of the selected one beside it.
//!
//! Everything it changes is an edit of the project's graph ([`Workspace::edit_graph`]), so all of
//! it can be undone, and whatever uses the graph follows at once. While something is dragged
//! (nodes, a wire), only this view knows of it.

use crate::app::Shell;
use crate::form::{Form, FormEvent};
use crate::graph_rows;
use crate::picture_rows;
use crate::theme::{self, icons};
use cadmium_core::graph_preview::{Painter, Request, SIDE};
use cadmium_core::graphs;
use cadmium_core::session::{Level, Session};
use cadmium_core::workspace::Workspace;
use cadmium_document::LayerId;
use cadmium_graph::{
    Between, Graph, GraphId, Input, InputSpec, MathOp, Mix, Node, NodeId, NodeKind, RampShape,
    Shape, SocketKind, Wave,
};
use cadmium_material::Channel;
use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2, pos2, vec2};
use std::collections::{BTreeSet, HashMap};

/// A node's size and parts, in points at a zoom of 1.
const WIDTH: f32 = 164.0;
const HEAD: f32 = 24.0;
const ROW: f32 = 18.0;
const PICTURE: f32 = 84.0;
const FOOT: f32 = 6.0;
/// How near a socket the pointer has to be.
const NEAR: f32 = 11.0;
/// Width of the settings beside the canvas.
const SIDE_WIDTH: f32 = 290.0;
const BAR: f32 = 32.0;
const ZOOM: (f32, f32) = (0.25, 2.0);

/// What is being dragged on the canvas.
#[derive(Debug, Clone, PartialEq)]
enum Drag {
    /// The selected nodes, by this far.
    Nodes(Vec2),
    /// A wire from an output, or (its end taken off) to be put on another input.
    From(NodeId, String),
    /// A wire from an input, looking for an output.
    To(NodeId, String),
    /// A frame around nodes, from this place.
    Frame(Pos2),
}

/// How many steps can be undone.
fn steps(s: &Session) -> Option<usize> {
    s.ws.as_ref().map(|ws| ws.history.undo_len())
}

/// What `edit` does is one step called `label`; if it `joins`, with the one before it.
fn as_one_step(s: &mut Session, label: &str, joins: bool, edit: impl FnOnce(&mut Session)) {
    // (A plugin may be making one, which this goes into.)
    let own = s.ws.as_mut().is_some_and(|ws| {
        let own = ws.history.group_start().is_none();
        if own {
            ws.history.begin_group();
        }
        own
    });
    edit(s);
    if own && let Some(ws) = &mut s.ws {
        ws.history.end_group(label, joins);
    }
}

/// The menu for adding a node.
#[derive(Debug, Clone)]
struct AddMenu {
    /// Where on the screen it is, and where the node goes.
    at: Pos2,
    place: Pos2,
    search: String,
    /// The wire that led here: the new node is wired to it.
    wire: Option<Drag>,
    fresh: bool,
}

/// Something the menu offers.
#[derive(Debug, Clone)]
enum Offer {
    Node(NodeKind),
    /// A new parameter, with its node.
    Param(SocketKind),
    /// A ready-made graph as a node.
    Ready(usize),
}

#[derive(Default)]
pub struct GraphEditor {
    /// The editor is shown.
    pub open: bool,
    /// It fills the middle of the window.
    pub whole: bool,
    /// The share of the middle's height it has otherwise.
    pub share: Option<f32>,
    graph: Option<GraphId>,
    /// The graphs that led to this one, by opening graphs inside them.
    trail: Vec<GraphId>,
    /// Where the canvas is looked at: the graph's place at its upper left corner, and the zoom.
    origin: Pos2,
    zoom: f32,
    /// The view is to show the whole graph; and it has, for a canvas of this size, since it was
    /// last moved by hand.
    fit: bool,
    fitted: Option<Vec2>,
    /// The layer and effect that were selected last: the editor shows the graph of the next.
    followed: Option<(Option<LayerId>, Option<LayerId>)>,
    selected: BTreeSet<NodeId>,
    /// The parameter whose settings are shown while no node is selected.
    param: Option<String>,
    drag: Option<Drag>,
    /// How many steps could be undone when the dragged wire's end was taken off.
    cut: Option<usize>,
    menu: Option<AddMenu>,
    /// Nodes that were copied, and the wires among them.
    copied: Vec<Node>,
    /// The last press was on the canvas: its keys are the editor's.
    keys: bool,
    canvas: Option<Rect>,
    /// Pictures of the nodes, what they are of, and who makes them.
    pictures: HashMap<NodeId, egui::TextureHandle>,
    pictured: Option<Asked>,
    painter: Option<Painter>,
    no_pictures: bool,
}

/// What the pictures were asked for.
#[derive(Debug, Clone, PartialEq)]
struct Asked {
    graph: Graph,
    others: Vec<Graph>,
    values: std::collections::BTreeMap<String, [f32; 3]>,
    seed: u32,
    images: u64,
}

impl std::fmt::Debug for GraphEditor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphEditor")
            .field("open", &self.open)
            .field("graph", &self.graph)
            .field("selected", &self.selected)
            .finish_non_exhaustive()
    }
}

fn socket_color(kind: SocketKind) -> Color32 {
    match kind {
        SocketKind::Value => Color32::from_rgb(176, 176, 176),
        SocketKind::Color => Color32::from_rgb(222, 188, 84),
        SocketKind::Position => Color32::from_rgb(112, 146, 228),
    }
}

/// The colour of a node's head, by what it is for.
fn head_color(kind: &NodeKind) -> Color32 {
    match kind {
        NodeKind::MeshMaps
        | NodeKind::Facing { .. }
        | NodeKind::Extent { .. }
        | NodeKind::IdColor
        | NodeKind::Below { .. } => Color32::from_rgb(0x2f, 0x4a, 0x3c),
        NodeKind::Noise { .. }
        | NodeKind::Cells { .. }
        | NodeKind::Bricks { .. }
        | NodeKind::Shapes { .. }
        | NodeKind::Hexagons { .. }
        | NodeKind::Weave { .. }
        | NodeKind::Waves { .. }
        | NodeKind::Checker
        | NodeKind::Ramp { .. }
        | NodeKind::Scratches { .. }
        | NodeKind::Image { .. } => Color32::from_rgb(0x55, 0x3f, 0x2c),
        NodeKind::Position | NodeKind::Warp { .. } | NodeKind::Push | NodeKind::Transform => {
            Color32::from_rgb(0x31, 0x3f, 0x66)
        }
        NodeKind::Color
        | NodeKind::Gradient { .. }
        | NodeKind::Blend { .. }
        | NodeKind::Adjust
        | NodeKind::Split
        | NodeKind::Combine => Color32::from_rgb(0x5a, 0x4c, 0x1f),
        NodeKind::Output { .. } => Color32::from_rgb(0x5e, 0x2f, 0x33),
        NodeKind::Parameter { .. } | NodeKind::Graph { .. } => Color32::from_rgb(0x4b, 0x35, 0x5c),
        _ => Color32::from_rgb(0x3b, 0x3f, 0x45),
    }
}

/// What a node is called on the canvas.
fn title(project: &cadmium_document::Project, g: &Graph, n: &Node) -> String {
    if let Some(name) = &n.name {
        return name.clone();
    }
    match &n.kind {
        NodeKind::Parameter { key } => g
            .param(key)
            .map_or_else(|| "(gone)".to_owned(), |p| p.name.clone()),
        NodeKind::Graph { graph } => project
            .graph(*graph)
            .map_or_else(|| "(gone)".to_owned(), |g| g.name.clone()),
        NodeKind::Below { channel, .. }
        | NodeKind::Output {
            channel: Some(channel),
        } => format!(
            "{} \u{b7} {}",
            n.kind.label(),
            project.channel_name(*channel)
        ),
        kind => match kind.detail() {
            Some(d) => format!("{} \u{b7} {d}", kind.label()),
            None => kind.label().to_owned(),
        },
    }
}

/// A node as it is laid out, at a zoom of 1 from its upper left corner.
struct Laid {
    height: f32,
    outputs: Vec<(String, String, SocketKind)>,
    inputs: Vec<InputSpec>,
    picture: bool,
}

impl Laid {
    fn of(
        g: &Graph,
        n: &Node,
        graphs: &[Graph],
        kinds: &HashMap<(NodeId, String), SocketKind>,
        pictures: bool,
    ) -> Laid {
        let outputs: Vec<_> = n
            .kind
            .outputs(g, graphs)
            .into_iter()
            .map(|o| {
                let name = o.name.into_owned();
                let kind = kinds.get(&(n.id, name.clone())).copied();
                (
                    name,
                    o.label.into_owned(),
                    kind.or(o.kind).unwrap_or_default(),
                )
            })
            .collect();
        let inputs = n.kind.inputs(graphs);
        // (A value or colour by itself needs no picture of it.)
        let picture = pictures
            && !matches!(
                n.kind,
                NodeKind::Parameter { .. } | NodeKind::Value | NodeKind::Color
            );
        let rows = (outputs.len() + inputs.len()) as f32 * ROW;
        let height = HEAD + rows + if picture { PICTURE + 6.0 } else { 0.0 } + FOOT;
        Laid {
            height,
            outputs,
            inputs,
            picture,
        }
    }

    fn output(&self, k: usize) -> Vec2 {
        vec2(WIDTH, HEAD + (k as f32 + 0.5) * ROW)
    }

    fn picture_top(&self) -> f32 {
        HEAD + self.outputs.len() as f32 * ROW
    }

    fn input(&self, k: usize) -> Vec2 {
        let under = self.picture_top() + if self.picture { PICTURE + 6.0 } else { 0.0 };
        vec2(0.0, under + (k as f32 + 0.5) * ROW)
    }
}

/// A socket of a node, by whether it is an output and its place in the list.
type Socket = (NodeId, bool, usize);

impl GraphEditor {
    /// Shows graph `id`.
    pub fn show(&mut self, id: GraphId) {
        if self.graph != Some(id) {
            self.graph = Some(id);
            self.trail.clear();
            self.look_at_all();
        }
        self.open = true;
    }

    /// Shows or hides the editor: with the graph of the selected layer, if it has one.
    pub fn toggle(&mut self, s: &Session) {
        if self.open {
            self.open = false;
            return;
        }
        self.open = true;
        self.followed = None;
        self.follow(s);
        if let Some(ws) = &s.ws
            && self.current(ws).is_none()
            && let Some(g) = ws.project.graphs.first()
        {
            self.show(g.id);
        }
    }

    /// Shows the graph of the layer, or the mask effect, that has been selected since.
    fn follow(&mut self, s: &Session) {
        let Some(ws) = &s.ws else { return };
        let now = Some((ws.active_layer, ws.active_effect));
        if self.followed == now {
            return;
        }
        self.followed = now;
        let set = &ws.project.texture_sets[ws.active_set];
        let layer = ws.active_layer.and_then(|l| set.layer(l));
        let used = layer.and_then(|l| {
            let of = |e| graph_rows::used(l, e).map(|u| u.graph);
            ws.active_effect
                .and_then(|e| of(Some(e)))
                .or_else(|| of(None))
        });
        // (Not while a graph inside it is looked at.)
        if let Some(id) = used
            && self.trail.first() != Some(&id)
        {
            self.show(id);
        }
    }

    fn look_at_all(&mut self) {
        self.selected.clear();
        self.param = None;
        self.drag = None;
        self.menu = None;
        self.fit = true;
    }

    /// Opens the graph a node stands for; [`GraphEditor::back`] returns.
    fn enter(&mut self, id: GraphId) {
        if let Some(from) = self.graph {
            self.trail.push(from);
        }
        self.graph = Some(id);
        self.look_at_all();
    }

    fn back(&mut self) {
        if let Some(id) = self.trail.pop() {
            self.graph = Some(id);
            self.look_at_all();
        }
    }

    /// The graph that is shown, if the project (still) has it.
    fn current<'a>(&self, ws: &'a Workspace) -> Option<&'a Graph> {
        ws.project.graph(self.graph?)
    }

    /// Whether key presses go to the canvas.
    pub fn has_keys(&self) -> bool {
        self.open && self.keys && self.canvas.is_some()
    }

    fn change(
        &self,
        s: &mut Session,
        label: &str,
        merging: bool,
        edit: impl FnOnce(&mut Graph),
    ) -> bool {
        let (Some(id), Some(ws)) = (self.graph, &mut s.ws) else {
            return false;
        };
        match ws.edit_graph(id, label, merging, edit) {
            Ok(()) => true,
            Err(e) => {
                s.notify(Level::Error, e);
                false
            }
        }
    }

    fn change_node(
        &self,
        s: &mut Session,
        id: NodeId,
        merging: bool,
        edit: impl FnOnce(&mut Node),
    ) {
        self.change(s, "Change node", merging, |g| {
            if let Some(n) = g.node_mut(id) {
                edit(n);
            }
        });
    }

    // ----- Keys and commands --------------------------------------------------------------------

    fn delete(&mut self, s: &mut Session) {
        let gone = std::mem::take(&mut self.selected);
        if gone.is_empty() {
            return;
        }
        self.change(s, "Delete nodes", false, |g| {
            gone.iter().for_each(|id| g.remove(*id));
        });
    }

    fn copy(&mut self, s: &Session) {
        let Some(g) = s.ws.as_ref().and_then(|ws| self.current(ws)) else {
            return;
        };
        let all = &self.selected;
        self.copied = g
            .nodes
            .iter()
            .filter(|n| all.contains(&n.id))
            .cloned()
            .map(|mut n| {
                n.inputs
                    .retain(|_, i| !matches!(i, Input::Link { node, .. } if !all.contains(node)));
                n
            })
            .collect();
    }

    fn paste(&mut self, s: &mut Session) {
        if self.copied.is_empty() {
            return;
        }
        let copied = self.copied.clone();
        let mut new = BTreeSet::new();
        let done = self.change(s, "Paste nodes", false, |g| {
            let mut became = HashMap::new();
            for n in &copied {
                // (A graph has one output for a channel, and only its own parameters.)
                let twice = matches!(&n.kind, NodeKind::Output { channel }
                    if g.outputs().any(|o| o == *channel));
                let foreign =
                    matches!(&n.kind, NodeKind::Parameter { key } if g.param(key).is_none());
                if twice || foreign {
                    continue;
                }
                let id = g.add(n.kind.clone(), [n.at[0] + 30.0, n.at[1] + 30.0]);
                became.insert(n.id, id);
                new.insert(id);
            }
            for n in &copied {
                let Some(at) = became.get(&n.id).and_then(|id| g.node_mut(*id)) else {
                    continue;
                };
                at.name.clone_from(&n.name);
                for (name, i) in &n.inputs {
                    let input = match i {
                        Input::Link { node, output } => match became.get(node) {
                            Some(id) => Input::link(*id, output),
                            None => continue,
                        },
                        other => other.clone(),
                    };
                    at.inputs.insert(name.clone(), input);
                }
            }
        });
        if done {
            self.selected = new;
        }
    }

    /// Takes a key press while the canvas has the keys; returns whether it did something with it.
    pub fn key(
        &mut self,
        s: &mut Session,
        key: cadmium_core::keymap::Key,
        modifiers: cadmium_core::keymap::Modifiers,
    ) -> bool {
        use cadmium_core::keymap::Key;
        let ctrl = modifiers.command && !modifiers.shift && !modifiers.alt;
        let plain = modifiers == cadmium_core::keymap::Modifiers::NONE;
        match key {
            Key::Delete | Key::Backspace if plain => self.delete(s),
            Key::C if ctrl => self.copy(s),
            Key::X if ctrl => {
                self.copy(s);
                self.delete(s);
            }
            Key::V if ctrl => self.paste(s),
            Key::D if ctrl => {
                let before = std::mem::take(&mut self.copied);
                self.copy(s);
                self.paste(s);
                self.copied = before;
            }
            Key::A if ctrl => {
                if let Some(g) = s.ws.as_ref().and_then(|ws| self.current(ws)) {
                    self.selected = g.nodes.iter().map(|n| n.id).collect();
                }
            }
            Key::F if plain => self.fit = true,
            Key::Escape if plain && (self.menu.is_some() || self.drag.is_some()) => {
                self.menu = None;
                self.drag = None;
            }
            Key::Escape if plain && !self.selected.is_empty() => self.selected.clear(),
            _ => return false,
        }
        true
    }

    fn tidy(&self, s: &mut Session) {
        let Some(ws) = &s.ws else { return };
        let Some(g) = self.current(ws) else { return };
        let kinds = HashMap::new();
        let sizes: HashMap<NodeId, f32> = g
            .nodes
            .iter()
            .map(|n| {
                let laid = Laid::of(g, n, &ws.project.graphs, &kinds, !self.no_pictures);
                (n.id, laid.height)
            })
            .collect();
        self.change(s, "Tidy the graph", false, |g| {
            g.arrange(&|n| [WIDTH, sizes.get(&n.id).copied().unwrap_or(100.0)]);
        });
    }

    /// Adds what the menu offered at its place, wired to the wire that opened it: one step, also
    /// when a ready-made graph comes into the project for it.
    fn add(&mut self, s: &mut Session, offer: Offer) {
        as_one_step(s, "Add node", false, |s| self.add_offered(s, offer));
    }

    fn add_offered(&mut self, s: &mut Session, offer: Offer) {
        let Some(menu) = self.menu.take() else { return };
        let at = [menu.place.x.round(), menu.place.y.round()];
        // (A ready-made graph comes into the project first.)
        let kind = match &offer {
            Offer::Node(kind) => Some(kind.clone()),
            Offer::Param(_) => None,
            Offer::Ready(k) => {
                let Some(p) = graphs::presets().get(*k) else {
                    return;
                };
                let Some(ws) = &mut s.ws else { return };
                let there = ws.project.graphs.iter().find(|g| g.name == p.graph.name);
                let id = match there.map(|g| g.id) {
                    Some(id) => Ok(id),
                    None => ws.add_graph(p.graph.clone()),
                };
                match id {
                    Ok(graph) => Some(NodeKind::Graph { graph }),
                    Err(e) => {
                        s.notify(Level::Error, e);
                        return;
                    }
                }
            }
        };
        let graphs =
            s.ws.as_ref()
                .map(|ws| ws.project.graphs.clone())
                .unwrap_or_default();
        let mut new = None;
        let mut offered = None;
        self.change(s, "Add node", false, |g| {
            let kind = match (kind, &offer) {
                (Some(kind), _) => kind,
                (None, Offer::Param(kind)) => {
                    let name = match kind {
                        SocketKind::Value => "Value",
                        SocketKind::Color => "Color",
                        SocketKind::Position => "Position",
                    };
                    let key = g.offer(name, *kind, [0.5; 3]);
                    offered = Some(key.clone());
                    NodeKind::Parameter { key }
                }
                _ => return,
            };
            // Another of its kind has another seed.
            let mut kind = kind;
            let seeds: Vec<u32> = g.nodes.iter().filter_map(|n| n.kind.seed()).collect();
            if let Some(seed) = kind.seed_mut() {
                *seed = seeds.iter().max().map_or(1, |m| m.wrapping_add(1));
            }
            let id = g.add(kind.clone(), at);
            new = Some(id);
            match &menu.wire {
                Some(Drag::From(from, output)) => {
                    // To the input that suits it best.
                    let outputs = g.kinds(&graphs);
                    let name = |n: &Node| {
                        let first = n.kind.outputs(g, &graphs).into_iter().next();
                        first.map(|o| o.name.into_owned())
                    };
                    let output = Some(output.clone())
                        .filter(|o| !o.is_empty())
                        .or_else(|| g.node(*from).and_then(name))
                        .unwrap_or_default();
                    let from_kind = outputs
                        .get(&(*from, output.clone()))
                        .copied()
                        .unwrap_or_default();
                    let inputs = kind.inputs(&graphs);
                    let to = inputs
                        .iter()
                        .find(|i| i.kind == from_kind)
                        .or_else(|| inputs.iter().find(|i| i.kind != SocketKind::Position))
                        .or(inputs.first());
                    if let (Some(to), Some(n)) = (to, g.node_mut(id)) {
                        n.inputs
                            .insert(to.name.to_string(), Input::link(*from, &output));
                    }
                }
                Some(Drag::To(to, input)) => {
                    let first = kind.outputs(g, &graphs).into_iter().next();
                    if let (Some(first), Some(n)) = (first, g.node_mut(*to)) {
                        n.inputs.insert(input.clone(), Input::link(id, &first.name));
                    }
                }
                _ => {}
            }
        });
        if let Some(id) = new {
            self.selected = [id].into();
        }
        self.param = offered;
    }

    /// Puts a wire from output `from` to input `to`.
    fn connect(&mut self, s: &mut Session, from: (NodeId, &str), to: (NodeId, &str)) {
        // (Taking a wire's end off and putting it elsewhere is one step.)
        let moved = self.cut.take().is_some_and(|cut| steps(s) == Some(cut));
        let label = if moved { "Move wire" } else { "Connect" };
        as_one_step(s, label, moved, |s| {
            self.change(s, label, false, |g| {
                if let Some(n) = g.node_mut(to.0) {
                    n.inputs
                        .insert(to.1.to_owned(), Input::link(from.0, from.1));
                }
            });
        });
    }

    // ----- Pictures -----------------------------------------------------------------------------

    /// Asks for pictures when what they are of has changed, and takes those that are ready.
    fn keep_pictures(&mut self, ctx: &egui::Context, s: &Session) {
        let Some(ws) = &s.ws else { return };
        let Some(g) = self.current(ws) else { return };
        // With the values the layer that is selected has, if it uses the graph.
        let set = &ws.project.texture_sets[ws.active_set];
        let layer = ws.active_layer.and_then(|l| set.layer(l));
        let with = layer.and_then(|l| {
            let of = |e: Option<LayerId>| graph_rows::used(l, e).filter(|u| u.graph == g.id);
            ws.active_effect
                .and_then(|e| of(Some(e)))
                .or_else(|| of(None))
        });
        let mut graph = g.clone();
        // (Where nodes lie makes no difference to them.)
        graph.nodes.iter_mut().for_each(|n| n.at = [0.0; 2]);
        let asked = Asked {
            others: graphs::with_inner(&ws.project.graphs, &g.uses().collect::<Vec<_>>()),
            graph,
            values: with.map(|u| u.values.clone()).unwrap_or_default(),
            seed: with.map_or(0, |u| u.seed),
            images: std::sync::Arc::as_ptr(ws.images()) as u64,
        };
        if self.pictured.as_ref() != Some(&asked) {
            let waker = s.waker.clone();
            let painter = self
                .painter
                .get_or_insert_with(|| Painter::new(Some(waker)));
            painter.ask(Request {
                graph: asked.graph.clone(),
                graphs: asked.others.clone(),
                values: asked.values.clone(),
                seed: asked.seed,
                images: ws.images().clone(),
            });
            if self.pictured.as_ref().map(|a| a.graph.id) != Some(asked.graph.id) {
                self.pictures.clear();
            }
            self.pictured = Some(asked);
        }
        if let Some((_, made)) = self.painter.as_mut().and_then(Painter::take) {
            self.pictures.retain(|id, _| made.contains_key(id));
            for (id, rgb) in made {
                let image = egui::ColorImage::from_rgb([SIDE as usize; 2], &rgb);
                match self.pictures.get_mut(&id) {
                    Some(t) => t.set(image, Default::default()),
                    None => {
                        let t = ctx.load_texture("graph node", image, Default::default());
                        self.pictures.insert(id, t);
                    }
                }
            }
        }
    }

    // ----- The settings beside the canvas -------------------------------------------------------

    fn form(&self, s: &Session) -> Form {
        let mut f = Form::default();
        let Some(ws) = &s.ws else { return f };
        let Some(g) = self.current(ws) else { return f };
        let one = (self.selected.len() == 1)
            .then(|| self.selected.first())
            .flatten();
        if let Some(n) = one.and_then(|id| g.node(*id)) {
            node_rows(&mut f, ws, g, n);
            return f;
        }
        if self.selected.len() > 1 {
            f.section(&format!("{} nodes", self.selected.len()));
            f.buttons("g.nodes", &["Duplicate", "Delete"], false);
            return f;
        }
        f.section("Graph");
        f.text("g.name", "Name", &g.name);
        f.text("g.info", "About", &g.info);
        let users = ws.graph_users(g.id);
        if users.is_empty() {
            f.hint("Not used yet.");
        } else {
            let names: Vec<String> = users
                .iter()
                .map(|u| format!("\u{201c}{}\u{201d}", u.name))
                .collect();
            f.hint(&format!("Used by {}.", names.join(", ")));
        }
        let lay = if graphs::is_mask(g) {
            "Add to mask"
        } else {
            "Add as layer"
        };
        f.buttons("g.graph", &[lay, "Duplicate", "Delete"], false);
        f.section("Parameters");
        if g.params.is_empty() {
            f.hint(
                "Settings for layers that use the graph. Add one here, or expose a node's input.",
            );
        }
        for (k, p) in g.params.iter().enumerate() {
            let shown = self.param.as_deref() == Some(p.key.as_str());
            let detail = match p.kind {
                SocketKind::Value => format!("Value, {} to {}", p.min, p.max),
                SocketKind::Color => "Color".to_owned(),
                SocketKind::Position => "Position".to_owned(),
            };
            f.item(
                &format!("g.param.{k}"),
                &p.name,
                &detail,
                crate::form::color_of(match p.kind {
                    SocketKind::Color => p.default,
                    _ => [0.45; 3],
                }),
                &["\u{25b2}", "\u{25bc}", "\u{d7}"],
            )
            .selected(shown);
        }
        f.buttons("g.add-param", &["Add value", "Add color"], false);
        if let Some(p) = self.param.as_deref().and_then(|k| g.param(k)) {
            f.section(&p.name);
            f.text("g.p.name", "Name", &p.name);
            match p.kind {
                SocketKind::Value => {
                    let range = (p.min, p.max.max(p.min + 1e-3));
                    let v = p.default[0];
                    f.slider("g.p.default", "Default", v, range, format!("{v:.2}"));
                    f.text("g.p.min", "Min", &p.min.to_string());
                    f.text("g.p.max", "Max", &p.max.to_string());
                    f.check("g.p.whole", "", "Whole numbers", p.whole);
                }
                SocketKind::Color => {
                    f.color("g.p.default", "Default", p.default);
                }
                SocketKind::Position => {}
            }
            f.text("g.p.group", "Group", &p.group);
        }
        f
    }

    fn apply(&mut self, s: &mut Session, events: Vec<FormEvent>) {
        for e in events {
            match e {
                FormEvent::Released => s.seal_edit(),
                FormEvent::Edit(id, v) => self.edit(s, &id, v),
                FormEvent::Act(id, i) => self.act(s, &id, i),
                FormEvent::Text(id, t) => self.text(s, &id, &t),
                FormEvent::Color(id, c) => self.color(s, &id, c),
            }
        }
    }

    fn one(&self) -> Option<NodeId> {
        (self.selected.len() == 1)
            .then(|| self.selected.first().copied())
            .flatten()
    }

    fn change_param(
        &self,
        s: &mut Session,
        merging: bool,
        edit: impl FnOnce(&mut cadmium_graph::Param),
    ) {
        let Some(key) = self.param.clone() else {
            return;
        };
        self.change(s, "Change parameter", merging, |g| {
            if let Some(p) = g.params.iter_mut().find(|p| p.key == key) {
                edit(p);
            }
        });
    }

    fn edit(&mut self, s: &mut Session, id: &str, v: f32) {
        if id == "g.p.default" {
            self.change_param(s, true, |p| {
                p.default = [if p.whole { v.round() } else { v }; 3];
            });
            return;
        }
        let Some(node) = self.one() else { return };
        if let Some(name) = id.strip_prefix("n.in.") {
            let whole = s.ws.as_ref().is_some_and(|ws| {
                let n = self.current(ws).and_then(|g| g.node(node));
                let inputs = n.map(|n| n.kind.inputs(&ws.project.graphs));
                inputs
                    .into_iter()
                    .flatten()
                    .any(|i| i.name == name && i.whole)
            });
            let v = if whole { v.round() } else { v };
            self.change_node(s, node, true, |n| {
                n.inputs.insert(name.to_owned(), Input::Value(v));
            });
            return;
        }
        let id = id.to_owned();
        self.change_node(s, node, true, |n| match &mut n.kind {
            NodeKind::Curve { points } => {
                if let Some(p) = id
                    .strip_prefix("n.point.")
                    .and_then(|k| k.parse::<usize>().ok())
                    .and_then(|k| points.get_mut(k))
                {
                    *p = v.clamp(0.0, 1.0);
                }
            }
            NodeKind::Gradient { stops, .. } => {
                if let Some(k) = id
                    .strip_prefix("n.stop-at.")
                    .and_then(|k| k.parse::<usize>().ok())
                    .filter(|k| *k < stops.len())
                {
                    // (Between its neighbours: the stops stay in order.)
                    let low = if k == 0 { 0.0 } else { stops[k - 1][0] };
                    let high = stops.get(k + 1).map_or(1.0, |s| s[0]);
                    stops[k][0] = v.clamp(low, high);
                }
            }
            NodeKind::Below { blur, .. } => *blur = v.clamp(0.0, cadmium_graph::MAX_BLUR),
            NodeKind::Image {
                texture, repeats, ..
            } => {
                if id == "n.repeats" {
                    *repeats = 10f32.powf(v).clamp(0.01, 1000.0);
                } else if let Some(id) = id.strip_prefix("n.px.") {
                    picture_rows::value_edit(texture, id, v);
                }
            }
            _ => {}
        });
    }

    fn color(&mut self, s: &mut Session, id: &str, c: [f32; 3]) {
        if id == "g.p.default" {
            self.change_param(s, true, |p| p.default = c);
            return;
        }
        let Some(node) = self.one() else { return };
        let id = id.to_owned();
        self.change_node(s, node, true, |n| {
            if let Some(name) = id.strip_prefix("n.in.") {
                n.inputs.insert(name.to_owned(), Input::Color(c));
            } else if let Some(k) = id.strip_prefix("n.stop.")
                && let NodeKind::Gradient { stops, .. } = &mut n.kind
                && let Some(stop) = k.parse::<usize>().ok().and_then(|k| stops.get_mut(k))
            {
                stop[1..].copy_from_slice(&c);
            } else if let Some(id) = id.strip_prefix("n.px.")
                && let NodeKind::Image { texture, .. } = &mut n.kind
            {
                picture_rows::value_color(texture, id, c);
            }
        });
    }

    fn text(&mut self, s: &mut Session, id: &str, t: &str) {
        let t = t.trim();
        let number = || {
            t.replace(',', ".")
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
        };
        match id {
            "g.name" if t.is_empty() => {}
            "g.name" => {
                self.change(s, "Rename graph", false, |g| t.clone_into(&mut g.name));
            }
            "g.info" => {
                self.change(s, "Describe graph", false, |g| t.clone_into(&mut g.info));
            }
            "g.p.name" if !t.is_empty() => {
                self.change_param(s, false, |p| t.clone_into(&mut p.name));
            }
            "g.p.group" => self.change_param(s, false, |p| t.clone_into(&mut p.group)),
            "g.p.min" | "g.p.max" => match number() {
                Some(v) => self.change_param(s, false, |p| {
                    if id == "g.p.min" {
                        p.min = v;
                        p.max = p.max.max(v);
                    } else {
                        p.max = v;
                        p.min = p.min.min(v);
                    }
                    p.default = p.default.map(|d| d.clamp(p.min, p.max));
                }),
                None => s.notify(Level::Error, format!("\u{201c}{t}\u{201d} is no number.")),
            },
            "n.name" => {
                if let Some(node) = self.one() {
                    let name = Some(t.to_owned()).filter(|t| !t.is_empty());
                    self.change_node(s, node, false, |n| n.name = name);
                }
            }
            "n.seed" => match (t.parse::<u32>(), self.one()) {
                (Ok(v), Some(node)) => self.change_node(s, node, false, |n| {
                    if let Some(seed) = n.kind.seed_mut() {
                        *seed = v;
                    }
                }),
                _ => s.notify(
                    Level::Error,
                    format!("\u{201c}{t}\u{201d} is no whole number."),
                ),
            },
            "n.direction" => match (crate::panels::parse_position(t), self.one()) {
                (Some(d), Some(node)) => self.change_node(s, node, false, |n| {
                    set_direction(&mut n.kind, d);
                }),
                _ => s.notify(
                    Level::Error,
                    format!("\u{201c}{t}\u{201d} is not three numbers, like 0, 1, 0."),
                ),
            },
            _ => {}
        }
    }

    fn act(&mut self, s: &mut Session, id: &str, i: i32) {
        let k = usize::try_from(i).unwrap_or(0);
        match id {
            "g.nodes" if i == 0 => {
                let before = std::mem::take(&mut self.copied);
                self.copy(s);
                self.paste(s);
                self.copied = before;
                return;
            }
            "g.nodes" | "n.delete" => return self.delete(s),
            "g.graph" => return self.graph_act(s, i),
            "g.add-param" => {
                let kind = if i == 0 {
                    SocketKind::Value
                } else {
                    SocketKind::Color
                };
                let mut key = None;
                self.change(s, "Add parameter", false, |g| {
                    let name = if i == 0 { "Value" } else { "Color" };
                    key = Some(g.offer(name, kind, [0.5; 3]));
                });
                self.param = key;
                return;
            }
            "g.p.whole" => {
                return self.change_param(s, false, |p| {
                    p.whole = !p.whole;
                    if p.whole {
                        p.default = p.default.map(f32::round);
                    }
                });
            }
            _ => {}
        }
        if let Some(n) = id
            .strip_prefix("g.param.")
            .and_then(|n| n.parse::<usize>().ok())
        {
            let key =
                s.ws.as_ref()
                    .and_then(|ws| self.current(ws)?.params.get(n).map(|p| p.key.clone()));
            match i {
                0 if n > 0 => {
                    self.change(s, "Order parameters", false, |g| g.params.swap(n, n - 1));
                }
                1 => {
                    self.change(s, "Order parameters", false, |g| {
                        if n + 1 < g.params.len() {
                            g.params.swap(n, n + 1);
                        }
                    });
                }
                2 => {
                    // With its nodes: what they fed takes its usual values.
                    self.change(s, "Remove parameter", false, |g| {
                        let p = g.params.remove(n);
                        let nodes: Vec<NodeId> = g
                            .nodes
                            .iter()
                            .filter(
                                |n| matches!(&n.kind, NodeKind::Parameter { key } if *key == p.key),
                            )
                            .map(|n| n.id)
                            .collect();
                        nodes.into_iter().for_each(|id| g.remove(id));
                    });
                    self.param = None;
                }
                _ => self.param = key.filter(|k| self.param.as_ref() != Some(k)),
            }
            return;
        }
        let Some(node) = self.one() else { return };
        if let Some(name) = id.strip_prefix("n.cut.") {
            self.change_node(s, node, false, |n| {
                n.inputs.remove(name);
            });
            return;
        }
        match id {
            "n.offer" if i > 0 => return self.offer_input(s, node, k - 1),
            "n.open" => {
                let ws = s.ws.as_ref();
                if let Some(NodeKind::Graph { graph }) = ws
                    .and_then(|ws| self.current(ws)?.node(node))
                    .map(|n| n.kind.clone())
                {
                    self.enter(graph);
                }
                return;
            }
            "n.picture" => {
                let value = cadmium_document::ReadAs::Color;
                let chosen =
                    s.ws.as_ref()
                        .and_then(|ws| picture_rows::chosen(ws, i, true));
                let source = match chosen {
                    Some(picture_rows::Chosen::Source(source)) => Some(source),
                    Some(picture_rows::Chosen::Import) => s
                        .import_image_dialog(value)
                        .map(cadmium_painting::TextureSource::Image),
                    _ => None,
                };
                if let Some(source) = source {
                    self.change_node(s, node, false, |n| {
                        if let NodeKind::Image {
                            texture, normal, ..
                        } = &mut n.kind
                        {
                            let channel = if *normal {
                                Channel::Normal
                            } else {
                                Channel::BaseColor
                            };
                            *texture = cadmium_core::pictures::texture_for(channel, source);
                        }
                    });
                }
                return;
            }
            _ => {}
        }
        let channels = s.ws.as_ref().map(channels_for).unwrap_or_default();
        let id = id.to_owned();
        self.change(s, "Change node", false, |g| {
            let gave = |g: &Graph| match g.node(node).map(|n| &n.kind) {
                Some(NodeKind::Output { channel }) => Some(*channel),
                _ => None,
            };
            let before = gave(g);
            if let Some(n) = g.node_mut(node) {
                choose(&mut n.kind, &id, i, &channels);
            }
            // The output that gave the channel chosen gives this one's instead.
            if let (Some(before), Some(now)) = (before, gave(g)) {
                for n in g.nodes.iter_mut().filter(|n| n.id != node) {
                    if n.kind == (NodeKind::Output { channel: now }) {
                        n.kind = NodeKind::Output { channel: before };
                    }
                }
            }
        });
    }

    /// Makes input `k` of the node a parameter of the graph, with a node of its own beside it.
    fn offer_input(&mut self, s: &mut Session, node: NodeId, k: usize) {
        let Some(ws) = &s.ws else { return };
        let Some(n) = self.current(ws).and_then(|g| g.node(node)) else {
            return;
        };
        let open = open_inputs(n, &ws.project.graphs);
        let Some(spec) = open.into_iter().nth(k) else {
            return;
        };
        let default = match n.inputs.get(spec.name.as_ref()) {
            Some(Input::Value(v)) => [*v; 3],
            Some(Input::Color(c)) => *c,
            _ => spec.default,
        };
        let at = [n.at[0] - WIDTH - 50.0, n.at[1] + 20.0];
        let mut key = None;
        self.change(s, "Expose as parameter", false, |g| {
            let new = g.offer(&spec.label, spec.kind, default);
            if let Some(p) = g.params.last_mut() {
                (p.min, p.max, p.whole) = (spec.min, spec.max, spec.whole);
                if spec.kind == SocketKind::Value {
                    p.min = p.min.min(default[0]);
                    p.max = p.max.max(default[0]);
                }
            }
            let from = g.add(NodeKind::Parameter { key: new.clone() }, at);
            if let Some(n) = g.node_mut(node) {
                n.inputs
                    .insert(spec.name.to_string(), Input::link(from, ""));
            }
            key = Some(new);
        });
        self.param = key;
    }

    /// A button for the whole graph: using it, a copy of it, or its end.
    fn graph_act(&mut self, s: &mut Session, i: i32) {
        let Some(ws) = &mut s.ws else { return };
        let Some(g) = self.graph.and_then(|id| ws.project.graph(id)).cloned() else {
            return;
        };
        let done = match i {
            0 if graphs::is_mask(&g) => match ws.active_layer {
                Some(layer) => ws.add_graph_effect(layer, &g).map(|e| {
                    ws.active_effect = Some(e);
                }),
                None => Err("Select a layer to put it on its mask.".to_owned()),
            },
            0 => ws.add_graph_layer(&g, None).map(|_| ()),
            1 => ws.add_graph(g).map(|id| {
                self.graph = Some(id);
                self.trail.clear();
            }),
            _ => ws.remove_graph(g.id).map(|()| {
                self.graph = self.trail.pop();
                self.look_at_all();
            }),
        };
        if let Err(e) = done {
            s.notify(Level::Error, e);
        }
    }
}

/// The inputs of a node that have no wire.
fn open_inputs(n: &Node, graphs: &[Graph]) -> Vec<InputSpec> {
    n.kind
        .inputs(graphs)
        .into_iter()
        .filter(|i| {
            i.kind != SocketKind::Position
                && !matches!(n.inputs.get(i.name.as_ref()), Some(Input::Link { .. }))
        })
        .collect()
}

/// The channels a graph can read and give here: those of the Texture Set, then the others.
fn channels_for(ws: &Workspace) -> Vec<Channel> {
    let mut all = ws.project.texture_sets[ws.active_set].channels.clone();
    let others = ws.known_channels().into_iter();
    all.extend(others.filter(|c| !all.contains(c)).collect::<Vec<_>>());
    all
}

fn set_direction(kind: &mut NodeKind, d: [f32; 3]) {
    if let NodeKind::Facing { direction } | NodeKind::Extent { direction } = kind {
        *direction = d;
    }
}

const DIRECTIONS: [(&str, [f32; 3]); 6] = [
    ("Up", [0.0, 1.0, 0.0]),
    ("Down", [0.0, -1.0, 0.0]),
    ("+X", [1.0, 0.0, 0.0]),
    ("\u{2212}X", [-1.0, 0.0, 0.0]),
    ("+Z", [0.0, 0.0, 1.0]),
    ("\u{2212}Z", [0.0, 0.0, -1.0]),
];

const STYLES: [cadmium_procedural::NoiseStyle; 3] = cadmium_procedural::NoiseStyle::ALL;

/// Applies a choice among a node's settings.
fn choose(kind: &mut NodeKind, id: &str, i: i32, channels: &[Channel]) {
    let k = usize::try_from(i).unwrap_or(0);
    match (kind, id) {
        (kind, "n.reseed") => {
            if let Some(seed) = kind.seed_mut() {
                *seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345) % 10_000;
            }
        }
        (NodeKind::Noise { style, .. }, "n.choice") => *style = STYLES[k.min(2)],
        (NodeKind::Shapes { shape, .. }, "n.choice") => set(shape, Shape::ALL, k),
        (NodeKind::Waves { wave, .. }, "n.choice") => set(wave, Wave::ALL, k),
        (NodeKind::Ramp { shape }, "n.choice") => set(shape, RampShape::ALL, k),
        (NodeKind::Blend { mode }, "n.choice") => set(mode, Mix::ALL, k),
        (NodeKind::Math { op }, "n.choice") => set(op, MathOp::ALL, k),
        (NodeKind::Gradient { between, .. }, "n.choice") => set(between, Between::ALL, k),
        (NodeKind::Gradient { stops, .. }, "n.stops") => {
            if i == 0 && stops.len() < cadmium_graph::MAX_STOPS {
                // Between the last two.
                let (a, b) = (stops[stops.len() - 2], stops[stops.len() - 1]);
                let mid = std::array::from_fn(|k| (a[k] + b[k]) * 0.5);
                let at = stops.len() - 1;
                stops.insert(at, mid);
            } else if i == 1 && stops.len() > 2 {
                let at = stops.len() - 2;
                stops.remove(at);
            }
        }
        (NodeKind::Curve { points }, "n.curve") => {
            *points = match i {
                0 => [0.0, 0.25, 0.5, 0.75, 1.0],
                1 => [1.0, 0.75, 0.5, 0.25, 0.0],
                _ => [0.0, 1.0, 0.0, 1.0, 0.0],
            };
        }
        (kind @ (NodeKind::Facing { .. } | NodeKind::Extent { .. }), "n.toward") => {
            if let Some((_, d)) = DIRECTIONS.get(k) {
                set_direction(kind, *d);
            }
        }
        (NodeKind::Below { channel, .. }, "n.channel") => {
            if let Some(c) = channels.get(k) {
                *channel = *c;
            }
        }
        (NodeKind::Output { channel }, "n.channel") => {
            *channel = match i {
                0 => None,
                _ => channels.get(k - 1).copied().or(*channel),
            };
        }
        (
            NodeKind::Image {
                texture, normal, ..
            },
            _,
        ) => {
            if id == "n.normal" {
                *normal = !*normal;
                let channel = if *normal {
                    Channel::Normal
                } else {
                    Channel::BaseColor
                };
                *texture = cadmium_core::pictures::texture_for(channel, texture.source);
            } else if let Some(id) = id.strip_prefix("n.px.") {
                picture_rows::value_act(texture, id, i);
            }
        }
        _ => {}
    }
}

fn set<T: Copy>(to: &mut T, all: &[T], k: usize) {
    if let Some(v) = all.get(k) {
        *to = *v;
    }
}

/// The settings and inputs of a node.
fn node_rows(f: &mut Form, ws: &Workspace, g: &Graph, n: &Node) {
    let graphs = &ws.project.graphs;
    f.section(n.kind.label());
    f.hint(n.kind.info());
    f.text("n.name", "Name", n.name.as_deref().unwrap_or(""));
    let pick = |f: &mut Form, label: &str, names: Vec<&str>, at: usize| {
        f.dropdown(
            "n.choice",
            label,
            names.into_iter().map(str::to_owned).collect(),
            at,
        );
    };
    match &n.kind {
        NodeKind::Noise { style, .. } => {
            f.segmented(
                "n.choice",
                "Style",
                &STYLES.map(cadmium_procedural::NoiseStyle::label),
                style.index() as usize,
            );
        }
        NodeKind::Shapes { shape, .. } => {
            let names = Shape::ALL.iter().map(|s| s.label()).collect();
            pick(f, "Shape", names, shape.index() as usize);
        }
        NodeKind::Waves { wave, .. } => {
            let names = Wave::ALL.iter().map(|s| s.label()).collect();
            pick(f, "Profile", names, wave.index() as usize);
        }
        NodeKind::Ramp { shape } => {
            let names = RampShape::ALL.iter().map(|s| s.label()).collect();
            pick(f, "Shape", names, shape.index() as usize);
        }
        NodeKind::Blend { mode } => {
            let names = Mix::ALL.iter().map(|s| s.label()).collect();
            pick(f, "Blend", names, mode.index() as usize);
        }
        NodeKind::Math { op } => {
            let names = MathOp::ALL.iter().map(|s| s.label()).collect();
            pick(f, "Compute", names, op.index() as usize);
        }
        NodeKind::Facing { direction } | NodeKind::Extent { direction } => {
            let mut names: Vec<String> = DIRECTIONS.iter().map(|(n, _)| (*n).to_owned()).collect();
            let at = DIRECTIONS.iter().position(|(_, d)| d == direction);
            if at.is_none() {
                names.push("Custom".into());
            }
            f.dropdown(
                "n.toward",
                "Direction",
                names,
                at.unwrap_or(DIRECTIONS.len()),
            );
            let [x, y, z] = direction;
            f.text("n.direction", "X, Y, Z", &format!("{x}, {y}, {z}"));
        }
        NodeKind::Below { channel, blur } => {
            let all = channels_for(ws);
            let at = all.iter().position(|c| c == channel).unwrap_or(0);
            let names = all.iter().map(|&c| ws.project.channel_name(c).to_owned());
            f.dropdown("n.channel", "Channel", names.collect(), at);
            let shown = format!("{:.1}%", blur * 100.0);
            f.slider(
                "n.blur",
                "Blur",
                *blur,
                (0.0, cadmium_graph::MAX_BLUR),
                shown,
            );
        }
        NodeKind::Image {
            texture,
            repeats,
            normal,
        } => {
            picture_rows::choice(f, ws, "n.picture", "Image", Some(texture.source), true);
            f.log_slider(
                "n.repeats",
                "Repeats",
                *repeats,
                (0.1, 100.0),
                format!("{repeats:.2}"),
            );
            f.check("n.normal", "", "Normal map", *normal);
            let channel = if *normal {
                Channel::Normal
            } else {
                Channel::BaseColor
            };
            picture_rows::value_rows(f, "n.px.", Some(channel), texture);
        }
        NodeKind::Curve { points } => {
            for (k, p) in points.iter().enumerate() {
                let label = ["At 0%", "At 25%", "At 50%", "At 75%", "At 100%"][k];
                f.unit(&format!("n.point.{k}"), label, *p);
            }
            f.buttons("n.curve", &["Straight", "Invert", "Zigzag"], false);
        }
        NodeKind::Gradient { stops, between } => {
            for (k, s) in stops.iter().enumerate() {
                f.color(
                    &format!("n.stop.{k}"),
                    &format!("Stop {}", k + 1),
                    [s[1], s[2], s[3]],
                );
                f.unit(&format!("n.stop-at.{k}"), "  at", s[0]);
            }
            f.buttons("n.stops", &["Add stop", "Remove stop"], false);
            let names: Vec<&str> = Between::ALL.iter().map(|b| b.label()).collect();
            f.segmented(
                "n.choice",
                "Interpolation",
                &names,
                between.index() as usize,
            );
        }
        NodeKind::Output { channel } => {
            let all = channels_for(ws);
            let at = channel.and_then(|c| all.iter().position(|o| *o == c));
            let mut names = vec!["Mask".to_owned()];
            names.extend(all.iter().map(|&c| ws.project.channel_name(c).to_owned()));
            f.dropdown("n.channel", "Output", names, at.map_or(0, |k| k + 1));
            let has = &ws.project.texture_sets[ws.active_set].channels;
            if channel.is_some_and(|c| !has.contains(&c)) {
                f.hint("The Texture Set lacks this channel. Add it in the Texture Sets panel.");
            }
        }
        NodeKind::Graph { .. } => {
            f.buttons("n.open", &["Open graph"], false);
        }
        NodeKind::Parameter { key } => {
            if let Some(p) = g.param(key) {
                f.info("Key", &p.key);
            }
            f.hint("To edit its name and range, click the empty canvas.");
        }
        _ => {}
    }
    if let Some(seed) = n.kind.seed() {
        f.text("n.seed", "Seed", &seed.to_string());
        f.buttons("n.reseed", &["New seed"], false);
    }
    let inputs = n.kind.inputs(graphs);
    if !inputs.is_empty() {
        f.section("Inputs");
    }
    for i in &inputs {
        let id = format!("n.in.{}", i.name);
        match n.inputs.get(i.name.as_ref()) {
            Some(Input::Link { node, .. }) => {
                let from = g
                    .node(*node)
                    .map_or_else(|| "(gone)".to_owned(), |n| title(&ws.project, g, n));
                f.info(&i.label, &format!("from \u{201c}{from}\u{201d}"));
                f.buttons(&format!("n.cut.{}", i.name), &["Disconnect"], true);
            }
            given => {
                let v = match given {
                    Some(Input::Value(v)) => [*v; 3],
                    Some(Input::Color(c)) => *c,
                    _ => i.default,
                };
                match i.kind {
                    SocketKind::Position => {
                        f.info(&i.label, "surface position");
                    }
                    SocketKind::Color => {
                        f.color(&id, &i.label, v);
                    }
                    SocketKind::Value => {
                        let shown = if i.whole {
                            format!("{:.0}", v[0])
                        } else {
                            format!("{:.2}", v[0])
                        };
                        // (A value from a file may be beyond what the slider offers.)
                        let range = (i.min.min(v[0]), i.max.max(v[0]));
                        f.slider(&id, &i.label, v[0], range, shown);
                    }
                }
            }
        }
    }
    let open = open_inputs(n, graphs);
    if !open.is_empty() && !matches!(n.kind, NodeKind::Output { .. }) {
        let mut names = vec!["Input\u{2026}".to_owned()];
        names.extend(open.iter().map(|i| i.label.to_string()));
        f.dropdown("n.offer", "Expose", names, 0);
    }
    f.buttons("n.delete", &["Delete node"], false);
}

// ----- Drawing ----------------------------------------------------------------------------------

impl Shell {
    /// Draws the graph editor in the lower part of `whole`, if it is open; returns what is left
    /// for the views (nothing when it fills the middle).
    pub fn graph_below(&mut self, ui: &mut egui::Ui, whole: Rect) -> Rect {
        if !self.graph.open {
            self.graph.canvas = None;
            return whole;
        }
        if self.graph.whole {
            self.view_graph(ui, whole);
            return Rect::NOTHING;
        }
        let share = self.graph.share.unwrap_or(0.5).clamp(0.2, 0.85);
        let at = whole.max.y - whole.height() * share;
        let line = Rect::from_min_max(pos2(whole.min.x, at - 3.0), pos2(whole.max.x, at + 3.0));
        let views = Rect::from_min_max(whole.min, pos2(whole.max.x, line.min.y));
        self.view_graph(
            ui,
            Rect::from_min_max(pos2(whole.min.x, line.max.y), whole.max),
        );
        let grip = ui.interact(line, ui.id().with("graph-split"), Sense::drag());
        ui.painter().rect_filled(
            line,
            0.0,
            if grip.hovered() || grip.dragged() {
                theme::BG_ACTIVE
            } else {
                theme::BORDER
            },
        );
        if let Some(p) = grip.interact_pointer_pos().filter(|_| grip.dragged()) {
            self.graph.share = Some((whole.max.y - p.y) / whole.height().max(1.0));
        }
        grip.on_hover_and_drag_cursor(egui::CursorIcon::ResizeVertical);
        views
    }

    /// The graph editor in `rect`.
    pub fn view_graph(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, theme::BG_DEEP);
        self.graph.follow(&self.session);
        let bar = Rect::from_min_size(rect.min, vec2(rect.width(), BAR));
        self.graph_bar(ui, bar);
        let body = Rect::from_min_max(pos2(rect.min.x, bar.max.y), rect.max);
        let there = self
            .session
            .ws
            .as_ref()
            .is_some_and(|ws| self.graph.current(ws).is_some());
        if !there {
            self.graph.canvas = None;
            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(body));
            let text = if self.session.ws.is_some() {
                "Pick or make one above. To edit a Library pattern, add it and choose \u{201c}Edit graph\u{2026}\u{201d}."
            } else {
                "Open a project first."
            };
            crate::dock::empty_state(&mut child, icons::TREE, "No graph", text);
            return;
        }
        let wide = body.width() > SIDE_WIDTH + 240.0;
        let split = if wide {
            body.max.x - SIDE_WIDTH
        } else {
            body.max.x
        };
        let canvas = Rect::from_min_max(body.min, pos2(split, body.max.y));
        self.graph_canvas(ui, canvas);
        if !wide {
            return;
        }
        let side = Rect::from_min_max(pos2(split, body.min.y), body.max);
        ui.painter().rect_filled(side, 0.0, theme::BG_PANEL);
        ui.painter()
            .vline(split, side.y_range(), Stroke::new(1.0, theme::BORDER));
        let form = self.graph.form(&self.session);
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("graph-side")
                .max_rect(side.shrink2(vec2(10.0, 4.0))),
        );
        let events = egui::ScrollArea::vertical()
            .id_salt("graph-settings")
            .auto_shrink([false, false])
            .show(&mut child, |ui| self.forms.show(ui, "graph", &form.rows))
            .inner;
        self.graph.apply(&mut self.session, events);
    }

    fn graph_bar(&mut self, ui: &mut egui::Ui, bar: Rect) {
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("graph-bar")
                .max_rect(bar.shrink2(vec2(8.0, 4.0)))
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        let ui = &mut child;
        let e = &mut self.graph;
        let s = &mut self.session;
        let names: Vec<(GraphId, String)> =
            s.ws.as_ref()
                .map(|ws| {
                    let all = ws.project.graphs.iter();
                    all.map(|g| (g.id, g.name.clone())).collect()
                })
                .unwrap_or_default();
        if !e.trail.is_empty() && ui.button("Back").clicked() {
            e.back();
        }
        let shown = e
            .graph
            .and_then(|id| names.iter().find(|(g, _)| *g == id))
            .map_or("No graph", |(_, n)| n.as_str())
            .to_owned();
        let mut wanted = None;
        let mut new = false;
        ui.add_enabled_ui(s.ws.is_some(), |ui| {
            egui::ComboBox::from_id_salt("graph-choice")
                .selected_text(shown)
                .width(180.0)
                .height(360.0)
                .show_ui(ui, |ui| {
                    for (id, name) in &names {
                        let on = e.graph == Some(*id);
                        if ui.selectable_label(on, name).clicked() {
                            wanted = Some(*id);
                        }
                    }
                    if !names.is_empty() {
                        ui.separator();
                    }
                    new = ui.button(format!("{}  New graph", icons::PLUS)).clicked();
                });
        });
        if let Some(id) = wanted {
            e.show(id);
        }
        if new && let Some(ws) = &mut s.ws {
            let graph = graph_rows::first(false, "Graph");
            match ws.add_graph(graph) {
                Ok(id) => e.show(id),
                Err(err) => s.notify(Level::Error, err),
            }
        }
        let there = s.ws.as_ref().is_some_and(|ws| e.current(ws).is_some());
        ui.add_enabled_ui(there, |ui| {
            let add = ui
                .button(format!("{}  Add node", icons::PLUS))
                .on_hover_text("Or right-click the canvas");
            if add.clicked()
                && let Some(c) = e.canvas
            {
                let at = add.rect.left_bottom() + vec2(0.0, 4.0);
                let place = e.origin + c.size() * 0.4 / e.zoom.max(0.01);
                e.menu = Some(AddMenu {
                    at,
                    place,
                    search: String::new(),
                    wire: None,
                    fresh: true,
                });
            }
            if ui
                .button("Tidy")
                .on_hover_text("Arrange the nodes")
                .clicked()
            {
                e.tidy(s);
                e.fit = true;
            }
            if ui.button("Fit").on_hover_text("Show all (F)").clicked() {
                e.fit = true;
            }
            if ui
                .add(egui::Button::selectable(!e.no_pictures, "Previews"))
                .on_hover_text("Show node previews")
                .clicked()
            {
                e.no_pictures = !e.no_pictures;
            }
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("Close").clicked() {
                e.open = false;
            }
            let label = if e.whole { "Split view" } else { "Full area" };
            if ui.button(label).clicked() {
                e.whole = !e.whole;
                e.fit = true;
            }
        });
    }

    fn graph_canvas(&mut self, ui: &mut egui::Ui, canvas: Rect) {
        let ctx = ui.ctx().clone();
        self.graph.canvas = Some(canvas);
        if !self.graph.no_pictures {
            self.graph.keep_pictures(&ctx, &self.session);
        }
        let Some(ws) = &self.session.ws else { return };
        let Some(g) = self.graph.current(ws).cloned() else {
            return;
        };
        let graphs = ws.project.graphs.clone();
        let e = &mut self.graph;
        e.selected.retain(|id| g.node(*id).is_some());
        let kinds = g.kinds(&graphs);
        let laid: HashMap<NodeId, Laid> = g
            .nodes
            .iter()
            .map(|n| (n.id, Laid::of(&g, n, &graphs, &kinds, !e.no_pictures)))
            .collect();
        let titles: HashMap<NodeId, String> = g
            .nodes
            .iter()
            .map(|n| (n.id, title(&ws.project, &g, n)))
            .collect();
        if e.zoom <= 0.0 {
            e.zoom = 1.0;
        }
        let size = canvas.size();
        if std::mem::take(&mut e.fit) || e.fitted.is_some_and(|s| s != size) {
            e.look_at(&g, &laid, canvas);
            e.fitted = Some(size);
        }

        let response = ui.interact(
            canvas,
            ui.id().with("graph-canvas"),
            Sense::click_and_drag(),
        );
        if response.is_pointer_button_down_on() {
            crate::viewport::release_keyboard(&ctx);
        }
        // Whose keys they are: the canvas's from a press on it to a press elsewhere.
        let menu_open = e.menu.is_some();
        ctx.input(|i| {
            if i.pointer.any_pressed()
                && let Some(p) = i.pointer.interact_pos()
            {
                e.keys = canvas.contains(p) && !menu_open;
            }
        });
        let pointer = ctx.input(|i| i.pointer.latest_pos());
        let over = pointer.filter(|p| canvas.contains(*p) && response.contains_pointer());

        // Looking about: the wheel zooms where the pointer is, the middle button moves.
        if over.is_some() {
            let (scroll, pinch) = ctx.input(|i| (i.smooth_scroll_delta().y, i.zoom_delta()));
            let factor = (scroll * 0.003).exp() * pinch;
            if (factor - 1.0).abs() > 1e-4
                && let Some(p) = over
            {
                let before = e.at(canvas, p);
                e.zoom = (e.zoom * factor).clamp(ZOOM.0, ZOOM.1);
                let after = e.at(canvas, p);
                e.origin += before - after;
                e.fitted = None;
            }
        }
        let alt = ctx.input(|i| i.modifiers.alt);
        if response.dragged_by(egui::PointerButton::Middle)
            || (alt && response.dragged_by(egui::PointerButton::Primary))
        {
            e.origin -= response.drag_delta() / e.zoom;
            e.fitted = None;
        }

        // (Undone or deleted meanwhile, a node has no wire to pull.)
        if let Some(Drag::From(node, _) | Drag::To(node, _)) = &e.drag
            && !laid.contains_key(node)
        {
            e.drag = None;
        }

        // What the pointer is on: a socket, or a node.
        let place = |e: &GraphEditor, n: &Node| -> Pos2 {
            let mut p = pos2(n.at[0], n.at[1]);
            if let Some(Drag::Nodes(by)) = &e.drag
                && e.selected.contains(&n.id)
            {
                p += *by;
            }
            e.to_screen(canvas, p)
        };
        let zoom = e.zoom;
        let socket_at = |e: &GraphEditor, (id, out, k): Socket| -> Option<Pos2> {
            let n = g.node(id)?;
            let l = laid.get(&id)?;
            let o = if out { l.output(k) } else { l.input(k) };
            Some(place(e, n) + o * zoom)
        };
        let find_socket = |e: &GraphEditor, p: Pos2, want: Option<bool>| -> Option<Socket> {
            let mut best: Option<(f32, Socket)> = None;
            for n in &g.nodes {
                let l = &laid[&n.id];
                let outs = (0..l.outputs.len()).map(|k| (n.id, true, k));
                let ins = (0..l.inputs.len()).map(|k| (n.id, false, k));
                for s in outs.chain(ins) {
                    if want.is_some_and(|w| w != s.1) {
                        continue;
                    }
                    let Some(at) = socket_at(e, s) else { continue };
                    let d = at.distance(p);
                    if d < NEAR.max(NEAR * zoom) && best.is_none_or(|(b, _)| d < b) {
                        best = Some((d, s));
                    }
                }
            }
            best.map(|(_, s)| s)
        };
        let rect_of = |e: &GraphEditor, n: &Node| {
            Rect::from_min_size(place(e, n), vec2(WIDTH, laid[&n.id].height) * zoom)
        };
        // (Those drawn last lie on top: the selected ones.)
        let mut order: Vec<&Node> = g.nodes.iter().collect();
        order.sort_by_key(|n| e.selected.contains(&n.id));
        let find_node = |e: &GraphEditor, p: Pos2| {
            order
                .iter()
                .rev()
                .find(|n| rect_of(e, n).contains(p))
                .map(|n| n.id)
        };

        // Presses begin a drag, or select.
        let origin = ctx.input(|i| i.pointer.press_origin());
        let more = ctx.input(|i| i.modifiers.shift || i.modifiers.command);
        if response.drag_started_by(egui::PointerButton::Primary)
            && !alt
            && let Some(p) = origin
        {
            e.menu = None;
            if let Some((id, out, k)) = find_socket(e, p, None) {
                let l = &laid[&id];
                e.drag = Some(if out {
                    Drag::From(id, l.outputs[k].0.clone())
                } else {
                    let name = l.inputs[k].name.to_string();
                    match g.node(id).and_then(|n| n.inputs.get(&name)) {
                        // The end of a wire that is there comes off, to be put elsewhere.
                        Some(Input::Link { node, output }) => {
                            let from = Drag::From(*node, output.clone());
                            let (node, cut) = (id, name);
                            self.graph.change_node(&mut self.session, node, false, |n| {
                                n.inputs.remove(&cut);
                            });
                            self.graph.drag = Some(from);
                            self.graph.cut = steps(&self.session);
                            ctx.request_repaint();
                            return;
                        }
                        _ => Drag::To(id, name),
                    }
                });
            } else if let Some(id) = find_node(e, p) {
                if !e.selected.contains(&id) {
                    if !more {
                        e.selected.clear();
                    }
                    e.selected.insert(id);
                }
                e.drag = Some(Drag::Nodes(Vec2::ZERO));
            } else {
                e.drag = Some(Drag::Frame(e.at(canvas, p)));
            }
        }
        if response.dragged_by(egui::PointerButton::Primary)
            && let Some(Drag::Nodes(by)) = &mut e.drag
        {
            *by += response.drag_delta() / zoom;
        }
        let clicked = response.clicked_by(egui::PointerButton::Primary);
        let click_at = response.interact_pointer_pos();
        if clicked && let Some(p) = click_at {
            e.menu = None;
            e.param = None;
            match find_node(e, p) {
                Some(id) if more => {
                    if !e.selected.remove(&id) {
                        e.selected.insert(id);
                    }
                }
                Some(id) => e.selected = [id].into(),
                None if !more => e.selected.clear(),
                None => {}
            }
        }
        if response.double_clicked()
            && let Some(p) = click_at
            && let Some(NodeKind::Graph { graph }) = find_node(e, p)
                .and_then(|id| g.node(id))
                .map(|n| n.kind.clone())
        {
            e.enter(graph);
            return;
        }
        if response.secondary_clicked()
            && let Some(p) = click_at
        {
            e.menu = Some(AddMenu {
                at: p,
                place: e.at(canvas, p),
                search: String::new(),
                wire: None,
                fresh: true,
            });
        }

        // The canvas, the wires, the nodes.
        let painter = ui.painter_at(canvas);
        e.dots(&painter, canvas);
        let wire = |a: Pos2, b: Pos2, color: Color32, wide: f32| {
            let reach = ((b.x - a.x).abs() * 0.5).clamp(24.0 * zoom, 140.0 * zoom);
            painter.add(egui::epaint::CubicBezierShape::from_points_stroke(
                [a, a + vec2(reach, 0.0), b - vec2(reach, 0.0), b],
                false,
                Color32::TRANSPARENT,
                Stroke::new(wide, color),
            ));
        };
        let from_of = |node: NodeId, output: &str| -> Option<(Socket, SocketKind)> {
            let l = laid.get(&node)?;
            let k = match output {
                "" => 0,
                name => l.outputs.iter().position(|o| o.0 == name)?,
            };
            Some(((node, true, k), l.outputs.get(k)?.2))
        };
        for n in &g.nodes {
            for (k, i) in laid[&n.id].inputs.iter().enumerate() {
                if let Some(Input::Link { node, output }) = n.inputs.get(i.name.as_ref())
                    && let Some((from, kind)) = from_of(*node, output)
                    && let (Some(a), Some(b)) = (socket_at(e, from), socket_at(e, (n.id, false, k)))
                {
                    let on = e.selected.contains(&n.id) || e.selected.contains(node);
                    let color = socket_color(kind).gamma_multiply(if on { 1.0 } else { 0.6 });
                    wire(a, b, color, if on { 2.5 } else { 1.8 } * zoom.max(0.6));
                }
            }
        }
        for n in &order {
            let r = rect_of(e, n);
            if r.intersects(canvas) {
                let l = &laid[&n.id];
                draw_node(
                    &painter,
                    r,
                    zoom,
                    n,
                    l,
                    &titles[&n.id],
                    e.selected.contains(&n.id),
                    e.pictures.get(&n.id),
                );
            }
        }

        // The wire or frame being drawn, and what it does when it is let go.
        let released = ctx.input(|i| i.pointer.primary_released());
        let drag = e.drag.clone();
        if let (Some(drag), Some(p)) = (&drag, pointer) {
            match drag {
                Drag::From(node, output) => {
                    let onto = find_socket(e, p, Some(false));
                    if let Some((from, kind)) = from_of(*node, output)
                        && let Some(a) = socket_at(e, from)
                    {
                        let end = onto.and_then(|s| socket_at(e, s)).unwrap_or(p);
                        wire(a, end, socket_color(kind), 2.5 * zoom.max(0.6));
                    }
                }
                Drag::To(node, input) => {
                    let onto = find_socket(e, p, Some(true));
                    if let Some(l) = laid.get(node)
                        && let Some(k) = l.inputs.iter().position(|i| i.name == input.as_str())
                        && let Some(b) = socket_at(e, (*node, false, k))
                    {
                        let end = onto.and_then(|s| socket_at(e, s)).unwrap_or(p);
                        wire(end, b, socket_color(l.inputs[k].kind), 2.5 * zoom.max(0.6));
                    }
                }
                Drag::Frame(from) => {
                    let r = Rect::from_two_pos(e.to_screen(canvas, *from), p);
                    painter.rect(
                        r,
                        0.0,
                        Color32::from_white_alpha(12),
                        Stroke::new(1.0, theme::ACCENT),
                        egui::StrokeKind::Inside,
                    );
                }
                Drag::Nodes(_) => {}
            }
        }
        if released && let Some(drag) = drag {
            e.drag = None;
            let p = pointer.unwrap_or(canvas.center());
            match drag {
                Drag::Nodes(by) => {
                    if by.length() > 0.5 {
                        let moved = e.selected.clone();
                        self.graph
                            .change(&mut self.session, "Move nodes", false, |g| {
                                for n in g.nodes.iter_mut().filter(|n| moved.contains(&n.id)) {
                                    n.at = [(n.at[0] + by.x).round(), (n.at[1] + by.y).round()];
                                }
                            });
                    }
                }
                Drag::Frame(from) => {
                    let r = Rect::from_two_pos(e.to_screen(canvas, from), p);
                    if !more {
                        e.selected.clear();
                    }
                    let inside: Vec<NodeId> = g
                        .nodes
                        .iter()
                        .filter(|n| rect_of(e, n).intersects(r))
                        .map(|n| n.id)
                        .collect();
                    e.selected.extend(inside);
                }
                Drag::From(node, output) => match find_socket(e, p, Some(false)) {
                    Some((to, _, k)) => {
                        let name = laid[&to].inputs[k].name.to_string();
                        self.graph
                            .connect(&mut self.session, (node, &output), (to, &name));
                    }
                    None if canvas.contains(p) && find_node(e, p).is_none() => {
                        e.menu = Some(AddMenu {
                            at: p,
                            place: e.at(canvas, p),
                            search: String::new(),
                            wire: Some(Drag::From(node, output)),
                            fresh: true,
                        });
                    }
                    None => {}
                },
                Drag::To(node, input) => match find_socket(e, p, Some(true)) {
                    Some((from, _, k)) => {
                        let output = laid[&from].outputs[k].0.clone();
                        self.graph
                            .connect(&mut self.session, (from, &output), (node, &input));
                    }
                    None if canvas.contains(p) && find_node(e, p).is_none() => {
                        e.menu = Some(AddMenu {
                            at: p,
                            place: e.at(canvas, p) - vec2(WIDTH, 0.0),
                            search: String::new(),
                            wire: Some(Drag::To(node, input)),
                            fresh: true,
                        });
                    }
                    None => {}
                },
            }
        }
        // Names of what is under the pointer.
        if self.graph.drag.is_none()
            && self.graph.menu.is_none()
            && let Some(p) = over
        {
            let e = &self.graph;
            if let Some((id, out, k)) = find_socket(e, p, None) {
                let l = &laid[&id];
                let text = if out {
                    let (_, label, kind) = &l.outputs[k];
                    format!("{label} ({})", kind.label().to_lowercase())
                } else {
                    let i = &l.inputs[k];
                    format!("{} ({})", i.label, i.kind.label().to_lowercase())
                };
                response.on_hover_text_at_pointer(text);
            }
        }
        self.graph_menu(&ctx, &g, &graphs);
    }

    /// The menu for adding a node, while it is open.
    fn graph_menu(&mut self, ctx: &egui::Context, g: &Graph, graphs: &[Graph]) {
        let Some(menu) = &mut self.graph.menu else {
            return;
        };
        let channels = self
            .session
            .ws
            .as_ref()
            .map(channels_for)
            .unwrap_or_default();
        let mut offers: Vec<(&str, String, &str, Offer)> = Vec::new();
        for (group, kinds) in cadmium_graph::catalogue() {
            for k in kinds {
                offers.push((group, k.label().to_owned(), k.info(), Offer::Node(k)));
            }
        }
        let given: Vec<Option<Channel>> = g.outputs().collect();
        for c in std::iter::once(None).chain(channels.into_iter().map(Some)) {
            if !given.contains(&c) {
                let name = c.map_or("Mask", |c| self.session.channel_name(c));
                let kind = NodeKind::Output { channel: c };
                let info = kind.info();
                offers.push((
                    "Output",
                    format!("Output \u{b7} {name}"),
                    info,
                    Offer::Node(kind),
                ));
            }
        }
        for p in &g.params {
            let kind = NodeKind::Parameter { key: p.key.clone() };
            let info = kind.info();
            offers.push(("Parameter", p.name.clone(), info, Offer::Node(kind)));
        }
        for (name, kind) in [
            ("New value", SocketKind::Value),
            ("New color", SocketKind::Color),
        ] {
            let info = "A setting for layers that use the graph.";
            offers.push(("Parameter", name.to_owned(), info, Offer::Param(kind)));
        }
        for other in graphs.iter().filter(|o| o.id != g.id) {
            let kind = NodeKind::Graph { graph: other.id };
            let info = kind.info();
            offers.push(("Graph", other.name.clone(), info, Offer::Node(kind)));
        }
        for (k, p) in cadmium_core::graphs::presets().iter().enumerate() {
            if !graphs.iter().any(|g| g.name == p.graph.name) {
                offers.push((
                    "Graph",
                    p.graph.name.clone(),
                    "A ready-made graph.",
                    Offer::Ready(k),
                ));
            }
        }
        let words: Vec<String> = menu
            .search
            .to_lowercase()
            .split_whitespace()
            .map(str::to_owned)
            .collect();
        offers.retain(|(group, name, _, _)| {
            let text = format!("{group} {name}").to_lowercase();
            words.iter().all(|w| text.contains(w.as_str()))
        });
        let screen = ctx.content_rect();
        let size = vec2(230.0, 380.0);
        let at = pos2(
            menu.at.x.min(screen.max.x - size.x - 8.0),
            menu.at.y.min(screen.max.y - size.y - 8.0).max(8.0),
        );
        let mut chosen = None;
        let area = egui::Area::new(egui::Id::new("graph-add"))
            .order(egui::Order::Foreground)
            .fixed_pos(at)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.set_width(size.x);
                    let field = ui.add(
                        egui::TextEdit::singleline(&mut menu.search)
                            .hint_text("Search nodes")
                            .desired_width(f32::INFINITY),
                    );
                    if std::mem::take(&mut menu.fresh) {
                        field.request_focus();
                    }
                    let enter = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    egui::ScrollArea::vertical()
                        .max_height(size.y - 40.0)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            let mut last = "";
                            for (k, (group, name, info, offer)) in offers.iter().enumerate() {
                                if *group != last {
                                    last = group;
                                    ui.add_space(4.0);
                                    ui.label(
                                        egui::RichText::new(*group)
                                            .size(theme::SMALL_FONT_SIZE)
                                            .strong()
                                            .color(theme::TEXT_WEAK),
                                    );
                                }
                                let first = k == 0 && !menu.search.trim().is_empty();
                                let b = ui
                                    .add_sized(
                                        [ui.available_width(), 20.0],
                                        egui::Button::selectable(first, name.as_str())
                                            .right_text(""),
                                    )
                                    .on_hover_text(*info);
                                if b.clicked() || (enter && first) {
                                    chosen = Some(offer.clone());
                                }
                            }
                            if offers.is_empty() {
                                ui.label(egui::RichText::new("No matches.").weak());
                            }
                        });
                });
            });
        if let Some(offer) = chosen {
            self.graph.add(&mut self.session, offer);
            return;
        }
        // A press elsewhere, or Escape, closes it.
        let outside = ctx.input(|i| {
            i.pointer.any_pressed()
                && i.pointer
                    .interact_pos()
                    .is_some_and(|p| !area.response.rect.contains(p))
        });
        if outside || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.graph.menu = None;
        }
    }
}

impl GraphEditor {
    fn at(&self, canvas: Rect, p: Pos2) -> Pos2 {
        self.origin + (p - canvas.min) / self.zoom
    }

    fn to_screen(&self, canvas: Rect, p: Pos2) -> Pos2 {
        canvas.min + (p - self.origin) * self.zoom
    }

    /// Shows all of the graph.
    fn look_at(&mut self, g: &Graph, laid: &HashMap<NodeId, Laid>, canvas: Rect) {
        let mut all = Rect::NOTHING;
        for n in &g.nodes {
            let at = pos2(n.at[0], n.at[1]);
            all = all.union(Rect::from_min_size(at, vec2(WIDTH, laid[&n.id].height)));
        }
        if !all.is_finite() || all.is_negative() {
            (self.origin, self.zoom) = (Pos2::ZERO, 1.0);
            return;
        }
        let all = all.expand(24.0);
        let zoom = (canvas.width() / all.width()).min(canvas.height() / all.height());
        self.zoom = zoom.clamp(ZOOM.0, 1.0);
        self.origin = all.center() - canvas.size() * 0.5 / self.zoom;
    }

    fn dots(&self, painter: &egui::Painter, canvas: Rect) {
        let step = if self.zoom < 0.6 { 80.0 } else { 40.0 };
        let from = self.at(canvas, canvas.min);
        let to = self.at(canvas, canvas.max);
        let mut y = (from.y / step).ceil() * step;
        while y < to.y {
            let mut x = (from.x / step).ceil() * step;
            while x < to.x {
                painter.circle_filled(
                    self.to_screen(canvas, pos2(x, y)),
                    1.0,
                    Color32::from_gray(44),
                );
                x += step;
            }
            y += step;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_node(
    painter: &egui::Painter,
    r: Rect,
    zoom: f32,
    n: &Node,
    l: &Laid,
    title: &str,
    selected: bool,
    picture: Option<&egui::TextureHandle>,
) {
    let round = 5.0 * zoom;
    painter.rect_filled(r, round, theme::BG_WIDGET);
    let head = Rect::from_min_size(r.min, vec2(r.width(), HEAD * zoom));
    painter.rect_filled(
        head,
        egui::CornerRadius {
            nw: round as u8,
            ne: round as u8,
            sw: 0,
            se: 0,
        },
        head_color(&n.kind),
    );
    let outline = if selected {
        Stroke::new(1.5, theme::ACCENT)
    } else {
        Stroke::new(1.0, theme::BORDER)
    };
    // Letters too small to be read are left out; the title stays the longest.
    let legible = zoom > 0.55;
    if zoom > 0.3 {
        let font = egui::FontId::proportional((theme::FONT_SIZE * zoom).max(8.0));
        let text = theme::one_line(
            painter,
            title,
            font,
            theme::TEXT,
            head.width() - 14.0 * zoom,
        );
        painter.galley(
            pos2(
                head.min.x + 7.0 * zoom,
                head.center().y - text.size().y * 0.5,
            ),
            text,
            theme::TEXT,
        );
    }
    let small = egui::FontId::proportional(theme::SMALL_FONT_SIZE * zoom);
    let dot = |at: Pos2, kind: SocketKind, wired: bool| {
        let c = socket_color(kind);
        painter.circle(
            at,
            4.5 * zoom,
            if wired { c } else { theme::BG_DEEP },
            Stroke::new(1.5 * zoom.max(0.6), c),
        );
    };
    for (k, (_, label, kind)) in l.outputs.iter().enumerate() {
        let at = r.min + l.output(k) * zoom;
        if legible {
            painter.text(
                at - vec2(10.0 * zoom, 0.0),
                egui::Align2::RIGHT_CENTER,
                label,
                small.clone(),
                theme::TEXT_WEAK,
            );
        }
        dot(at, *kind, true);
    }
    if l.picture {
        let side = PICTURE * zoom;
        let p = Rect::from_min_size(
            pos2(r.center().x - side * 0.5, r.min.y + l.picture_top() * zoom),
            vec2(side, side),
        );
        painter.rect_filled(p, 2.0 * zoom, Color32::from_gray(16));
        if let Some(t) = picture {
            painter.image(
                t.id(),
                p,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
    }
    for (k, i) in l.inputs.iter().enumerate() {
        let at = r.min + l.input(k) * zoom;
        let given = n.inputs.get(i.name.as_ref());
        let wired = matches!(given, Some(Input::Link { .. }));
        if legible {
            let color = if wired { theme::TEXT } else { theme::TEXT_WEAK };
            // What it is set to stands at the other end.
            let value = match (given, i.kind) {
                (Some(Input::Link { .. }), _) | (_, SocketKind::Position) => None,
                (Some(Input::Value(v)), _) => Some([*v; 3]),
                (Some(Input::Color(c)), _) => Some(*c),
                _ => Some(i.default),
            };
            let mut room = r.width() - 20.0 * zoom;
            if let Some(v) = value {
                let end = pos2(r.max.x - 8.0 * zoom, at.y);
                if i.kind == SocketKind::Color {
                    let [cr, cg, cb] = crate::form::color_of(v.map(|c| c.clamp(0.0, 1.0)));
                    let swatch =
                        Rect::from_min_size(end - vec2(18.0, 5.0) * zoom, vec2(18.0, 10.0) * zoom);
                    painter.rect_filled(swatch, 2.0 * zoom, Color32::from_rgb(cr, cg, cb));
                    room -= 24.0 * zoom;
                } else {
                    let text = if i.whole {
                        format!("{:.0}", v[0])
                    } else {
                        format!("{:.2}", v[0])
                    };
                    let shown = painter.text(
                        end,
                        egui::Align2::RIGHT_CENTER,
                        text,
                        small.clone(),
                        theme::TEXT_FAINT,
                    );
                    room -= shown.width() + 6.0 * zoom;
                }
            }
            let text = theme::one_line(painter, &i.label, small.clone(), color, room);
            painter.galley(
                pos2(at.x + 10.0 * zoom, at.y - text.size().y * 0.5),
                text,
                color,
            );
        }
        dot(at, i.kind, wired);
    }
    painter.rect_stroke(r, round, outline, egui::StrokeKind::Outside);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::form::RowKind;
    use crate::panels::Panels;

    fn session() -> Session {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws = Some(Workspace::new_project("fixture:cube", 64).expect("opens"));
        s
    }

    fn graph(e: &GraphEditor, s: &Session) -> Graph {
        let ws = s.ws.as_ref().expect("open");
        e.current(ws).expect("a graph").clone()
    }

    fn offer(e: &mut GraphEditor, s: &mut Session, offer: Offer, wire: Option<Drag>) -> NodeId {
        e.menu = Some(AddMenu {
            at: Pos2::ZERO,
            place: pos2(40.0, 60.0),
            search: String::new(),
            wire,
            fresh: true,
        });
        e.add(s, offer);
        assert!(e.menu.is_none());
        e.one().expect("the new node is selected")
    }

    fn quiet(s: &Session, what: &str) {
        let said: Vec<&String> = s.toasts.iter().map(|t| &t.text).collect();
        assert!(said.is_empty(), "{what}: {said:?}");
    }

    /// A graph as it is made by hand: opened, a node hung on a wire, one of its inputs offered as
    /// a parameter, nodes copied and deleted, and all of it undone.
    #[test]
    fn a_graph_is_made_by_hand() {
        let mut s = session();
        let mut e = GraphEditor::default();
        e.toggle(&s);
        assert!(e.open && e.graph.is_none(), "there is none yet");
        let id =
            s.ws.as_mut()
                .expect("open")
                .add_graph(graph_rows::first(false, "Mine"))
                .expect("adds");
        e.show(id);
        let g = graph(&e, &s);
        let (noise, out) = (g.nodes[0].id, g.nodes[1].id);

        // Between the noise and the output: the new node takes the wire, and its own is put on.
        let cut = offer(
            &mut e,
            &mut s,
            Offer::Node(NodeKind::Threshold),
            Some(Drag::From(noise, String::new())),
        );
        let g = graph(&e, &s);
        let spec = g.node(cut).expect("there").kind.inputs(&[])[0].clone();
        assert!(matches!(
            g.node(cut).expect("there").inputs.get(spec.name.as_ref()),
            Some(Input::Link { node, .. }) if *node == noise
        ));
        e.connect(&mut s, (cut, ""), (out, "value"));
        // The end of a wire that is taken off and put elsewhere is moved in one step.
        let undoable = |s: &Session| steps(s).expect("open");
        let (before, was) = (undoable(&s), graph(&e, &s));
        e.change_node(&mut s, out, false, |n| {
            n.inputs.remove("value");
        });
        e.cut = steps(&s);
        e.connect(&mut s, (noise, ""), (out, "value"));
        assert_eq!(undoable(&s), before + 1);
        s.ws.as_mut().expect("open").undo().expect("undone");
        assert_eq!(graph(&e, &s), was);
        // So is a ready-made graph that comes into the project as a node.
        let graphs = |s: &Session| s.ws.as_ref().expect("open").project.graphs.len();
        let (before, had) = (undoable(&s), graphs(&s));
        offer(&mut e, &mut s, Offer::Ready(0), None);
        assert_eq!((undoable(&s), graphs(&s)), (before + 1, had + 1));
        s.ws.as_mut().expect("open").undo().expect("undone");
        assert_eq!((graph(&e, &s), graphs(&s)), (was, had));
        // From an input, a node that feeds it: a position for a place, by its first output.
        let warp = offer(
            &mut e,
            &mut s,
            Offer::Node(NodeKind::Warp { seed: 0 }),
            Some(Drag::To(noise, "position".into())),
        );
        let g = graph(&e, &s);
        let fed = g
            .node(noise)
            .expect("there")
            .inputs
            .get("position")
            .cloned();
        assert!(matches!(fed, Some(Input::Link { node, .. }) if node == warp));
        assert!(
            g.node(warp).expect("there").kind.seed() > g.node(noise).expect("there").kind.seed(),
            "another node of chance has another seed"
        );

        // An input offered as a parameter keeps its value and range.
        e.selected = [cut].into();
        let form = e.form(&s);
        let row = form.rows.iter().find(|r| r.id == "n.offer").expect("row");
        assert!(row.options.len() > 1);
        e.act(&mut s, "n.offer", 1);
        let g = graph(&e, &s);
        assert_eq!(g.params.len(), 1);
        assert_eq!(e.param.as_deref(), Some(g.params[0].key.as_str()));
        e.selected.clear();
        e.text(&mut s, "g.p.name", "Cut at");
        e.text(&mut s, "g.p.max", "2");
        e.edit(&mut s, "g.p.default", 1.5);
        let p = graph(&e, &s).params[0].clone();
        assert_eq!((p.name.as_str(), p.max, p.default[0]), ("Cut at", 2.0, 1.5));

        // Copies keep the wires among them; another output for the channel is not made.
        e.selected = graph(&e, &s).nodes.iter().map(|n| n.id).collect();
        let before = graph(&e, &s).nodes.len();
        use cadmium_core::keymap::{Key, Modifiers};
        let ctrl = Modifiers {
            command: true,
            ..Modifiers::NONE
        };
        assert!(e.key(&mut s, Key::D, ctrl));
        let g = graph(&e, &s);
        assert_eq!(g.nodes.len(), 2 * before - 1);
        assert_eq!(e.selected.len(), before - 1);
        let copy = g
            .nodes
            .iter()
            .find(|n| e.selected.contains(&n.id) && n.kind == NodeKind::Threshold)
            .expect("copied");
        assert!(matches!(
            copy.inputs.get(spec.name.as_ref()),
            Some(Input::Link { node, .. }) if e.selected.contains(node)
        ));
        assert!(e.key(&mut s, Key::Delete, Modifiers::NONE));
        assert_eq!(graph(&e, &s).nodes.len(), before);
        assert!(e.selected.is_empty());
        e.tidy(&mut s);
        quiet(&s, "all of that is allowed");

        // A wire back into what feeds it is refused, and nothing changes.
        let g = graph(&e, &s);
        e.connect(&mut s, (cut, ""), (warp, "strength"));
        assert_eq!(graph(&e, &s), g);
        assert_eq!(s.toasts.len(), 1);

        // The parameter goes with its node; every step can be undone.
        e.act(&mut s, "g.param.0", 2);
        let g = graph(&e, &s);
        assert!(g.params.is_empty() && g.nodes.len() == before - 1);
        let ws = s.ws.as_mut().expect("open");
        while ws.undo().is_some() {}
        assert!(ws.project.graphs.is_empty());
    }

    /// Every setting of every node, as its rows offer it, gives a graph that is allowed.
    #[test]
    fn every_setting_of_every_node_can_be_used() {
        let mut s = session();
        let id =
            s.ws.as_mut()
                .expect("open")
                .add_graph(graph_rows::first(false, "Mine"))
                .expect("adds");
        let mut e = GraphEditor::default();
        e.show(id);
        let mut kinds: Vec<NodeKind> = cadmium_graph::catalogue()
            .into_iter()
            .flat_map(|(_, k)| k)
            .collect();
        kinds.push(NodeKind::Output { channel: None });
        for kind in kinds {
            let node = offer(&mut e, &mut s, Offer::Node(kind.clone()), None);
            let mut changes = 0;
            for row in e.form(&s).rows {
                let before = graph(&e, &s);
                let id = row.id.as_str();
                // (A choice above may have taken the row away.)
                if !e.form(&s).rows.iter().any(|r| r.id == id) {
                    continue;
                }
                match row.kind {
                    RowKind::Slider => {
                        // (A logarithmic one reports the exponent, as it is drawn.)
                        for v in [row.minimum, row.maximum, (row.minimum + row.maximum) / 2.0] {
                            e.edit(&mut s, id, v);
                        }
                    }
                    RowKind::Color => e.color(&mut s, id, [0.2, 0.4, 0.6]),
                    RowKind::Dropdown | RowKind::Segmented => {
                        for (k, name) in row.options.iter().enumerate() {
                            // (Asks for a file.)
                            if !name.starts_with("Import") && id != "n.offer" {
                                e.act(&mut s, id, k as i32);
                            }
                        }
                    }
                    RowKind::Check => e.act(&mut s, id, -1),
                    RowKind::Buttons if id != "n.delete" => {
                        for k in 0..row.options.len() {
                            e.act(&mut s, id, k as i32);
                        }
                    }
                    RowKind::Text => {
                        let typed = match id {
                            "n.seed" => "7",
                            "n.direction" => "0.5, 1, 0",
                            _ => "Name",
                        };
                        e.text(&mut s, id, typed);
                    }
                    _ => {}
                }
                quiet(&s, &format!("{} {id}", kind.label()));
                changes += usize::from(graph(&e, &s) != before);
            }
            assert!(changes > 0, "{} has settings", kind.label());
            e.selected = [node].into();
            e.delete(&mut s);
        }
        assert_eq!(graph(&e, &s).nodes.len(), 2);
    }

    /// Graphs as the layer panel offers them: a fill takes one, its parameters and seed are set, it
    /// gets a copy of its own; a mask takes one; and the editor follows what is selected.
    #[test]
    fn fills_and_masks_take_graphs_in_the_layer_panel() {
        let mut s = session();
        let mut p = Panels::default();
        let mut e = GraphEditor::default();
        let act = |p: &mut Panels, s: &mut Session, id: &str, name: &str| {
            let f = p.build_layer(s);
            let row = f.rows.iter().find(|r| r.id == id).expect("the row");
            let k = row.options.iter().position(|o| o == name);
            p.act(s, "layer", id, k.expect("offered") as i32);
        };
        let ws = s.ws.as_mut().expect("open");
        ws.add_layer(true).expect("adds");
        let fill = ws.active_layer.expect("selected");
        act(&mut p, &mut s, "fill.g.graph", "Brick Wall");
        let uses = |s: &Session| -> Vec<cadmium_graph::GraphUse> {
            let ws = s.ws.as_ref().expect("open");
            let set = &ws.project.texture_sets[ws.active_set];
            let l = set.layer(fill).expect("there");
            l.graph_uses().cloned().collect()
        };
        let brick = uses(&s)[0].graph;
        // Channels it gives have no rows of their own; its parameters do.
        let f = p.build_layer(&s);
        assert!(!f.rows.iter().any(|r| r.id == "fill.base-color"));
        let sliders: Vec<String> = f
            .rows
            .iter()
            .filter(|r| r.id.starts_with("fill.g.par.") && r.kind == RowKind::Slider)
            .map(|r| r.id.clone())
            .collect();
        assert!(sliders.len() > 2, "{sliders:?}");
        p.edit(&mut s, "layer", &sliders[0], 5.0);
        p.text(&mut s, "layer", "fill.g.seed", "12");
        let key = sliders[0].trim_start_matches("fill.g.par.");
        assert_eq!((uses(&s)[0].values[key], uses(&s)[0].seed), ([5.0; 3], 12));
        act(&mut p, &mut s, "fill.g.do", "Reset");
        assert_eq!((uses(&s)[0].values.len(), uses(&s)[0].seed), (0, 0));
        act(&mut p, &mut s, "fill.g.do", "Edit graph\u{2026}");
        assert_eq!(p.open_graph.take(), Some(brick));

        // A mask takes one of the ready-made ones, or a new one, which is to be edited.
        p.act(&mut s, "layer", "add-mask", 1);
        act(&mut p, &mut s, "add-effect", "Graph: Grunge");
        act(&mut p, &mut s, "add-effect", "Graph: New graph");
        let made = p.open_graph.take().expect("opens");
        assert_eq!(uses(&s).len(), 3);
        assert!(p.build_layer(&s).rows.iter().any(|r| r.id == "e.pl.size"));
        p.edit(&mut s, "layer", "e.pl.size", 0.3);
        // The editor shows the graph of what is selected, and of what is selected next.
        e.toggle(&s);
        assert_eq!(e.graph, Some(made));
        s.ws.as_mut().expect("open").active_effect = None;
        e.follow(&s);
        assert_eq!(e.graph, Some(brick));

        // Used twice, one use can have a copy of its own.
        let ws = s.ws.as_mut().expect("open");
        let g = ws.project.graph(brick).expect("there").clone();
        ws.add_graph_layer(&g, None).expect("adds");
        assert_eq!(ws.graph_users(brick).len(), 2);
        ws.active_layer = Some(fill);
        p.act(&mut s, "layer", "fill.g.own", 0);
        assert_ne!(uses(&s)[0].graph, brick);
        quiet(&s, "all of that is allowed");
        act(&mut p, &mut s, "fill.g.graph", "None");
        assert_eq!(uses(&s).len(), 2, "those of the mask");
    }
}
