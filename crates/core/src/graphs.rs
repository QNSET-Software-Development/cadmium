//! The project's procedural graphs: putting the ready-made ones on layers and masks, changing
//! them, and taking them along when a layer goes to another project.

use crate::workspace::Workspace;
use cadmium_document::{
    Command, FillTextures, Layer, LayerContent, LayerId, Mask, MaskBase, MaskEffect,
    MaskEffectKind, Project, Resource, ResourceId,
};
use cadmium_graph::{Graph, GraphId, GraphUse, Preset};
use cadmium_painting::{ChannelValues, TexturePlacement};
use std::collections::{HashMap, HashSet};
use std::sync::{OnceLock, RwLock};

/// The graphs Cadmium brings.
fn built_in() -> &'static [Preset] {
    static ALL: OnceLock<Vec<Preset>> = OnceLock::new();
    ALL.get_or_init(cadmium_graph::presets)
}

/// The ready-made graphs: those Cadmium brings, then those of plugins.
pub fn presets() -> &'static [Preset] {
    OFFERED
        .read()
        .ok()
        .and_then(|offered| *offered)
        .unwrap_or_else(built_in)
}

/// The built-in graphs with those of the plugins, once there were any.
static OFFERED: RwLock<Option<&'static [Preset]>> = RwLock::new(None);

/// Whether Cadmium brings no graph called `name`.
pub(crate) fn is_free(name: &str) -> bool {
    !built_in()
        .iter()
        .any(|p| p.graph.name.eq_ignore_ascii_case(name.trim()))
}

/// Offers `graphs` (of plugins) with the ready-made ones, in the place of those offered before.
///
/// Whoever holds one keeps it: a list that was offered is never freed. (It is a few kilobytes, and
/// there is a new one only when a plugin's graphs change.)
pub(crate) fn offer(graphs: Vec<Graph>) {
    let now = &presets()[built_in().len()..];
    if now.len() == graphs.len() && now.iter().zip(&graphs).all(|(p, g)| p.graph == *g) {
        return;
    }
    let own = graphs.into_iter().map(|graph| Preset { graph, tags: "" });
    let all: Vec<Preset> = built_in().iter().cloned().chain(own).collect();
    if let Ok(mut offered) = OFFERED.write() {
        *offered = Some(Box::leak(all.into_boxed_slice()));
    }
}

/// The ready-made graph called `name` (in any case).
pub fn preset(name: &str) -> Option<&'static Graph> {
    let called = |name: &str| {
        let same = |p: &&Preset| p.graph.name.eq_ignore_ascii_case(name.trim());
        presets().iter().find(same).map(|p| &p.graph)
    };
    called(name).or_else(|| called(crate::names::current(name)))
}

/// Whether a graph is for masks: it gives a value and no channel.
pub fn is_mask(graph: &Graph) -> bool {
    let mut outputs = graph.outputs().peekable();
    outputs.peek().is_some() && outputs.all(|o| o.is_none())
}

/// How a graph is laid when it is first used: once around the model, by three axes. What runs
/// through the model has no seams there, and what lies flat is square on every side.
pub fn first_placement(mask: bool) -> TexturePlacement {
    TexturePlacement::triplanar(if mask { 1.0 } else { 0.5 })
}

/// The graphs `layer` and the layers in it use, and those these use, each after those in it.
pub fn used_by(project: &Project, layer: &Layer) -> Vec<Graph> {
    fn uses(layer: &Layer, out: &mut Vec<GraphId>) {
        out.extend(layer.graph_uses().map(|u| u.graph));
        if let LayerContent::Group { children } = &layer.content {
            children.iter().for_each(|c| uses(c, out));
        }
    }
    let mut wanted = Vec::new();
    uses(layer, &mut wanted);
    with_inner(&project.graphs, &wanted)
}

/// Graphs `wanted` of `all` and those they use, each after those in it.
pub fn with_inner(all: &[Graph], wanted: &[GraphId]) -> Vec<Graph> {
    fn take(all: &[Graph], id: GraphId, out: &mut Vec<Graph>) {
        if out.iter().any(|g| g.id == id) {
            return;
        }
        // (The project has no graph inside itself.)
        if let Some(g) = all.iter().find(|g| g.id == id) {
            g.uses().for_each(|inner| take(all, inner, out));
            if !out.iter().any(|g| g.id == id) {
                out.push(g.clone());
            }
        }
    }
    let mut out = Vec::new();
    for id in wanted {
        take(all, *id, &mut out);
    }
    out
}

/// The images `graphs` show.
pub fn images_of(graphs: &[Graph]) -> impl Iterator<Item = ResourceId> {
    graphs
        .iter()
        .flat_map(|g| g.textures().filter_map(|t| t.image()))
}

/// Whether two graphs are the same but for their identifiers.
fn same(a: &Graph, b: &Graph) -> bool {
    a.name == b.name && a.params == b.params && a.nodes == b.nodes
}

/// Brings `graphs` (each after those in it) into `project`: what each is there, and those that are
/// to be added first, with identifiers of their own. One the project has already is used again.
pub(crate) fn bring(
    project: &mut Project,
    graphs: &[Graph],
) -> (HashMap<GraphId, GraphId>, Vec<Graph>) {
    let mut became = HashMap::new();
    let mut new: Vec<Graph> = Vec::new();
    for g in graphs {
        let mut g = g.clone();
        for n in &mut g.nodes {
            if let cadmium_graph::NodeKind::Graph { graph } = &mut n.kind
                && let Some(id) = became.get(graph)
            {
                *graph = *id;
            }
        }
        let id = match project.graphs.iter().chain(&new).find(|h| same(h, &g)) {
            Some(there) => there.id,
            None => {
                let before = g.id;
                g.id = GraphId(project.allocate_id());
                let id = g.id;
                new.push(g);
                became.insert(before, id);
                continue;
            }
        };
        became.insert(g.id, id);
    }
    (became, new)
}

/// [`bring`] for `layer`, whose uses then are of the project's graphs.
pub(crate) fn bring_with(
    project: &mut Project,
    graphs: &[Graph],
    layers: &mut [Layer],
) -> Vec<Graph> {
    let (became, new) = bring(project, graphs);
    for l in layers {
        l.for_each_graph_mut(&mut |u| {
            u.flat = None;
            if let Some(id) = became.get(&u.graph) {
                u.graph = *id;
            }
        });
    }
    new
}

/// What puts images, and graphs that may show them, into the project.
pub(crate) fn adding(images: Vec<Resource>, graphs: Vec<Graph>) -> Vec<Command> {
    let images = images
        .into_iter()
        .map(|resource| Command::AddResource { resource });
    let graphs = graphs.into_iter().map(|g| Command::SetGraph(Box::new(g)));
    images.chain(graphs).collect()
}

/// A fill layer that shows graph `id`.
pub(crate) fn fill_of(layer: LayerId, id: GraphId, name: &str) -> Layer {
    let mut l = Layer::fill(layer, name, ChannelValues::new());
    l.content = LayerContent::Fill {
        values: ChannelValues::new(),
        textures: Some(Box::new(FillTextures {
            placement: first_placement(false),
            graph: Some(Box::new(GraphUse::new(id))),
            ..Default::default()
        })),
    };
    l
}

/// Where a graph is used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphUser {
    /// The Texture Set's slot.
    pub set: usize,
    pub layer: LayerId,
    /// The effect of the layer's mask, if it is used there.
    pub effect: Option<LayerId>,
    /// The layer's name.
    pub name: String,
}

impl Workspace {
    /// Where graph `id` is used directly.
    pub fn graph_users(&self, id: GraphId) -> Vec<GraphUser> {
        let mut out = Vec::new();
        for (set, ts) in self.project.texture_sets.iter().enumerate() {
            ts.walk(&mut |l, _| {
                let mut add = |effect| {
                    out.push(GraphUser {
                        set,
                        layer: l.id,
                        effect,
                        name: l.props.name.clone(),
                    });
                };
                if let LayerContent::Fill {
                    textures: Some(t), ..
                } = &l.content
                    && t.graph.as_ref().is_some_and(|g| g.graph == id)
                {
                    add(None);
                }
                for e in l.mask.iter().flat_map(|m| &m.effects) {
                    if let MaskEffectKind::Graph { graph, .. } = &e.kind
                        && graph.graph == id
                    {
                        add(Some(e.id));
                    }
                }
            });
        }
        out
    }

    /// A name no graph of the project has: `name`, or with a number.
    pub fn free_graph_name(&self, name: &str) -> String {
        let taken = |n: &str| self.project.graphs.iter().any(|g| g.name == n);
        let name = match name.trim() {
            "" => "Graph",
            n => n,
        };
        if !taken(name) {
            return name.to_owned();
        }
        (2..)
            .map(|k| format!("{name} {k}"))
            .find(|n| !taken(n))
            .unwrap_or_default()
    }

    /// Adds `graph` to the project under an identifier of its own, which is returned.
    pub fn add_graph(&mut self, mut graph: Graph) -> Result<GraphId, String> {
        graph.id = GraphId(self.project.allocate_id());
        graph.name = self.free_graph_name(&graph.name);
        let id = graph.id;
        self.execute("Add graph", Command::SetGraph(Box::new(graph)))?;
        Ok(id)
    }

    /// Changes graph `id` as the undo step `label` (with `merging`, part of the one before it when
    /// that was the same kind of edit). Everything that uses it follows; what nodes, here or where
    /// the graph is one, held for an input or output that is gone goes with it.
    pub fn edit_graph(
        &mut self,
        id: GraphId,
        label: &str,
        merging: bool,
        edit: impl FnOnce(&mut Graph),
    ) -> Result<(), String> {
        let before = self.project.graph(id).ok_or("The graph is gone.")?;
        let mut graph = before.clone();
        edit(&mut graph);
        graph.id = id;
        if graph == *before {
            return Ok(());
        }
        let were = &self.project.graphs;
        let mut graphs = were.clone();
        if let Some(g) = graphs.iter_mut().find(|g| g.id == id) {
            g.clone_from(&graph);
        }
        graph.settle(before, were, &graphs);
        // (The others first: what they let go of is still there then.)
        let mut commands: Vec<Command> = Vec::new();
        for g in were.iter().filter(|g| g.uses().any(|u| u == id)) {
            let mut settled = g.clone();
            settled.settle(g, were, &graphs);
            if settled != *g {
                commands.push(Command::SetGraph(Box::new(settled)));
            }
        }
        commands.push(Command::SetGraph(Box::new(graph)));
        let command = if commands.len() == 1 {
            commands.remove(0)
        } else {
            Command::Batch(commands)
        };
        if merging {
            self.execute_merging(label, command)
        } else {
            self.execute(label, command)
        }
    }

    /// Removes graph `id` if nothing uses it.
    pub fn remove_graph(&mut self, id: GraphId) -> Result<(), String> {
        if self.project.graph_in_use(id) {
            let mut who: Vec<String> = self
                .graph_users(id)
                .into_iter()
                .map(|u| format!("\u{201c}{}\u{201d}", u.name))
                .collect();
            let inside = self.project.graphs.iter();
            who.extend(
                inside
                    .filter(|g| g.uses().any(|u| u == id))
                    .map(|g| format!("the graph \u{201c}{}\u{201d}", g.name)),
            );
            return Err(format!("The graph is used by {}.", some(&who, 3)));
        }
        self.execute("Remove graph", Command::RemoveGraph(id))
    }

    /// Adds a fill layer above the selected one that shows `graph`, with the channels it gives.
    /// `graph` is one of the project (by its identifier) or comes into it.
    pub fn add_graph_layer(
        &mut self,
        graph: &Graph,
        name: Option<&str>,
    ) -> Result<LayerId, String> {
        let layer = self.new_id();
        let name = match name.map(str::trim) {
            Some(n) if !n.is_empty() => n.to_owned(),
            _ => graph.name.clone(),
        };
        let (id, new) = self.settled(graph);
        let l = fill_of(layer, id, &name);
        self.insert_layer_with(&format!("Add {}", graph.name), adding(Vec::new(), new), l)?;
        Ok(layer)
    }

    /// Adds `graph` as an effect on the mask of `layer`, which gets a black one if it has none (a
    /// white one for a graph that reads the mask below it). Returns the effect.
    pub fn add_graph_effect(&mut self, layer: LayerId, graph: &Graph) -> Result<LayerId, String> {
        let set = &self.project.texture_sets[self.active_set];
        let l = set.layer(layer).ok_or("layer not found")?;
        let reads = graph.reads_below(&self.project.graphs);
        let base = if reads {
            MaskBase::White
        } else {
            MaskBase::Black
        };
        let mut mask = l.mask.clone().unwrap_or_else(|| Mask::new(base));
        let effect = self.new_id();
        let (id, new) = self.settled(graph);
        let mut e = MaskEffect::graph(effect, GraphUse::new(id), &graph.name);
        if let MaskEffectKind::Graph { placement, .. } = &mut e.kind {
            *placement = first_placement(true);
        }
        mask.effects.push(e);
        self.set_mask_with(
            &format!("Add {}", graph.name),
            adding(Vec::new(), new),
            layer,
            mask,
        )?;
        Ok(effect)
    }

    /// The identifier `graph` has in the project, and what is to be added for it to be there.
    fn settled(&mut self, graph: &Graph) -> (GraphId, Vec<Graph>) {
        if self.project.graph(graph.id) == Some(graph) {
            return (graph.id, Vec::new());
        }
        let (became, new) = bring(&mut self.project, std::slice::from_ref(graph));
        (became[&graph.id], new)
    }

    /// Changes the use of a graph by `layer` (its fill, or `effect` of its mask), as
    /// [`Workspace::edit_graph`] changes graphs.
    pub fn edit_graph_use(
        &mut self,
        layer: LayerId,
        effect: Option<LayerId>,
        label: &str,
        merging: bool,
        edit: impl FnOnce(&mut GraphUse),
    ) -> Result<(), String> {
        let Some(effect) = effect else {
            return self.edit_fill_textures(layer, label, merging, |t| {
                if let Some(g) = &mut t.graph {
                    edit(g);
                }
            });
        };
        let set = &self.project.texture_sets[self.active_set];
        let l = set.layer(layer).ok_or("layer not found")?;
        let mut mask = l.mask.clone().ok_or("The layer has no mask.")?;
        let before = mask.clone();
        let e = mask.effect_mut(effect).ok_or("no such mask effect")?;
        let MaskEffectKind::Graph { graph, .. } = &mut e.kind else {
            return Err("That effect is not a graph.".into());
        };
        edit(graph);
        if mask == before {
            return Ok(());
        }
        self.set_mask(layer, Some(mask), label, merging)
    }

    /// Gives one use of a graph a copy of the graph for itself, so that changing it changes nothing
    /// else. Returns the copy.
    pub fn own_graph(
        &mut self,
        layer: LayerId,
        effect: Option<LayerId>,
    ) -> Result<GraphId, String> {
        let set = &self.project.texture_sets[self.active_set];
        let l = set.layer(layer).ok_or("layer not found")?;
        let with = match effect {
            None => match &l.content {
                LayerContent::Fill {
                    textures: Some(t), ..
                } => t.graph.as_deref(),
                _ => None,
            },
            Some(e) => match l.mask.as_ref().and_then(|m| m.effect(e)).map(|e| &e.kind) {
                Some(MaskEffectKind::Graph { graph, .. }) => Some(&**graph),
                _ => None,
            },
        };
        let of = with.ok_or("The layer shows no graph.")?.graph;
        let mut copy = self.project.graph(of).ok_or("The graph is gone.")?.clone();
        copy.id = GraphId(self.project.allocate_id());
        copy.name = self.free_graph_name(&copy.name);
        let id = copy.id;
        let set_id = self.project.texture_sets[self.active_set].id;
        let mut l = self.project.texture_sets[self.active_set]
            .layer(layer)
            .cloned()
            .ok_or("layer not found")?;
        let change = match effect {
            None => {
                if let LayerContent::Fill {
                    textures: Some(t), ..
                } = &mut l.content
                    && let Some(g) = &mut t.graph
                {
                    g.graph = id;
                }
                Command::SetLayerContent {
                    set: set_id,
                    layer,
                    content: l.content,
                }
            }
            Some(e) => {
                if let Some(MaskEffectKind::Graph { graph, .. }) = l
                    .mask
                    .as_mut()
                    .and_then(|m| m.effect_mut(e))
                    .map(|e| &mut e.kind)
                {
                    graph.graph = id;
                }
                Command::SetLayerMask {
                    set: set_id,
                    layer,
                    mask: l.mask,
                }
            }
        };
        self.execute(
            "Own copy of the graph",
            Command::Batch(vec![Command::SetGraph(Box::new(copy)), change]),
        )?;
        Ok(id)
    }

    /// Gives graph effect `effect` of the mask of `layer` another graph.
    pub fn set_effect_graph(
        &mut self,
        layer: LayerId,
        effect: LayerId,
        graph: &Graph,
    ) -> Result<(), String> {
        let set = &self.project.texture_sets[self.active_set];
        let l = set.layer(layer).ok_or("layer not found")?;
        let mut mask = l.mask.clone().ok_or("The layer has no mask.")?;
        let (id, new) = self.settled(graph);
        let e = mask.effect_mut(effect).ok_or("no such mask effect")?;
        let MaskEffectKind::Graph { graph: with, .. } = &mut e.kind else {
            return Err("That effect is not a graph.".into());
        };
        **with = GraphUse::new(id);
        e.name.clone_from(&graph.name);
        let label = format!("Mask by {}", graph.name);
        self.set_mask_with(&label, adding(Vec::new(), new), layer, mask)
    }

    /// Gives fill layer `layer` a graph in place of what it shows of one (`None`: none), and the
    /// Texture Set the channels it gives.
    pub fn set_fill_graph(&mut self, layer: LayerId, graph: Option<&Graph>) -> Result<(), String> {
        let set = &self.project.texture_sets[self.active_set];
        let l = set.layer(layer).ok_or("layer not found")?;
        let LayerContent::Fill { values, textures } = &l.content else {
            return Err("That is not a fill layer.".into());
        };
        let (values, before) = (values.clone(), textures.clone());
        let mut commands = Vec::new();
        let mut textures = before.unwrap_or_else(|| {
            Box::new(FillTextures {
                placement: first_placement(false),
                ..Default::default()
            })
        });
        let label = match graph {
            Some(g) => {
                let (id, new) = self.settled(g);
                commands.extend(self.channels_with(g.outputs().flatten()));
                commands.extend(adding(Vec::new(), new));
                textures.graph = Some(Box::new(GraphUse::new(id)));
                format!("Fill with {}", g.name)
            }
            None => {
                textures.graph = None;
                "Remove graph from fill".to_owned()
            }
        };
        let set = self.project.texture_sets[self.active_set].id;
        commands.push(Command::SetLayerContent {
            set,
            layer,
            content: LayerContent::Fill {
                values,
                textures: (!textures.is_empty()).then_some(textures),
            },
        });
        self.execute(&label, Command::Batch(commands))
    }
}

/// The first `n` of `names`, and how many more there are.
fn some(names: &[String], n: usize) -> String {
    let mut out = names[..names.len().min(n)].join(", ");
    if names.len() > n {
        out.push_str(&format!(" and {} more", names.len() - n));
    }
    out
}

/// The images `layer`, the layers in it, and `graphs` use.
pub(crate) fn images_with(layer: &Layer, graphs: &[Graph], out: &mut HashSet<ResourceId>) {
    out.extend(layer.images());
    out.extend(images_of(graphs));
    if let LayerContent::Group { children } = &layer.content {
        children.iter().for_each(|c| images_with(c, &[], out));
    }
}

/// [`bring_with`] for a mask by itself.
pub(crate) fn mask_with(project: &mut Project, graphs: &[Graph], mask: Mask) -> (Mask, Vec<Graph>) {
    let mut holder = Layer::fill(LayerId(0), "", ChannelValues::new());
    holder.mask = Some(mask);
    let new = bring_with(project, graphs, std::slice::from_mut(&mut holder));
    let mask = holder.mask.expect("put there above");
    (mask, new)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadmium_document::MaskEffectKind;
    use cadmium_graph::{Input, NodeKind};
    use cadmium_material::Channel;

    fn ws() -> Workspace {
        Workspace::new_project("fixture:cube", 64).expect("workspace")
    }

    fn color(w: &Workspace) -> Vec<glam::Vec4> {
        let set = w.active_set;
        w.evaluators[set].composite(w.stack(set), Channel::BaseColor)
    }

    #[test]
    fn a_ready_made_graph_comes_with_what_it_needs_in_one_step() {
        let mut w = ws();
        let before = w.project.clone();
        let sheet = preset("Perforated Metal").expect("there");
        let layer = w.add_graph_layer(sheet, None).expect("added");
        assert_eq!(w.project.graphs.len(), 1);
        let set = &w.project.texture_sets[w.active_set];
        assert!(set.channels.contains(&Channel::Opacity), "it has holes");
        assert_eq!(set.layer(layer).expect("there").props.name, sheet.name);
        let colors = color(&w);
        w.project.validate().expect("valid");
        // The same again is the same graph.
        w.add_graph_layer(sheet, Some("More")).expect("added");
        assert_eq!(w.project.graphs.len(), 1);
        w.undo();
        w.undo();
        assert_eq!(w.project.texture_sets, before.texture_sets);
        assert!(w.project.graphs.is_empty());
        w.redo();
        assert_eq!(color(&w), colors);
    }

    #[test]
    fn what_no_longer_fits_goes_with_what_it_was_for() {
        let mut w = ws();
        let mut inner = Graph::new(GraphId(0), "Inner");
        let key = inner.offer("Amount", cadmium_graph::SocketKind::Value, [0.5; 3]);
        let p = inner.add(NodeKind::Parameter { key: key.clone() }, [0.0; 2]);
        let op = cadmium_graph::MathOp::Add;
        let sum = inner.add(NodeKind::Math { op }, [100.0, 0.0]);
        let out = inner.add(NodeKind::Output { channel: None }, [200.0, 0.0]);
        let set = |g: &mut Graph, id, name: &str, input: Input| {
            let n = g.node_mut(id).expect("there");
            n.inputs.insert(name.into(), input);
        };
        set(&mut inner, sum, "a", Input::link(p, ""));
        set(&mut inner, sum, "b", Input::Value(0.1));
        set(&mut inner, out, "value", Input::link(sum, ""));
        let inner = w.add_graph(inner).expect("adds");
        let mut outer = Graph::new(GraphId(0), "Outer");
        let one = outer.add(NodeKind::Graph { graph: inner }, [0.0; 2]);
        let end = outer.add(NodeKind::Output { channel: None }, [200.0, 0.0]);
        set(&mut outer, one, &key, Input::Value(0.9));
        set(&mut outer, end, "value", Input::link(one, "mask"));
        let outer = w.add_graph(outer).expect("adds");
        let before = w.project.graphs.clone();
        let holds = |w: &Workspace, g: GraphId, n, name: &str| {
            let n = w.project.graph(g).and_then(|g| g.node(n)).expect("there");
            n.inputs.contains_key(name)
        };

        // A sum turned into something of one value: the second goes.
        w.edit_graph(inner, "Invert", false, |g| {
            g.node_mut(sum).expect("there").kind = NodeKind::Math {
                op: cadmium_graph::MathOp::Invert,
            };
        })
        .expect("fits");
        assert!(holds(&w, inner, sum, "a") && !holds(&w, inner, sum, "b"));
        // A parameter that goes, and an output that is another: the graph around lets go of them.
        w.edit_graph(inner, "Remove parameter", false, |g| {
            g.params.clear();
            g.remove(p);
            let channel = Some(Channel::Roughness);
            g.node_mut(out).expect("there").kind = NodeKind::Output { channel };
        })
        .expect("fits");
        assert!(!holds(&w, outer, one, &key) && !holds(&w, outer, end, "value"));
        w.project.validate().expect("valid");
        w.undo();
        w.undo();
        assert_eq!(w.project.graphs, before, "and all of it comes back");
        // What never fitted is said, not dropped.
        let wrong = w.edit_graph(inner, "Wrong", false, |g| {
            set(g, sum, "nothing", Input::Value(1.0));
        });
        assert!(wrong.expect_err("refused").contains("nothing"));
    }

    #[test]
    fn what_uses_a_graph_follows_it_until_it_has_its_own() {
        let mut w = ws();
        let dots = preset("polka dots").expect("there");
        let a = w.add_graph_layer(dots, Some("A")).expect("added");
        let b = w.add_graph_layer(dots, Some("B")).expect("added");
        let id = w.project.graphs[0].id;
        assert_eq!(w.graph_users(id).len(), 2);
        let first = color(&w);
        // An edit of the graph shows at once, and is one step however long it is dragged.
        let ground = |g: &mut Graph, v: f32| {
            let p = g.params.iter_mut().find(|p| p.key == "ground");
            p.expect("offered").default = [v, 0.0, 0.0];
        };
        w.edit_graph(id, "Ground", true, |g| ground(g, 0.2))
            .expect("edited");
        w.edit_graph(id, "Ground", true, |g| ground(g, 0.9))
            .expect("edited");
        assert_ne!(color(&w), first);
        assert!(
            color(&w)
                .iter()
                .any(|c| (c.x - 0.9).abs() < 1e-3 && c.y < 0.01)
        );
        w.undo();
        assert_eq!(color(&w), first);
        w.redo();
        // Its own copy: the other no longer follows.
        let own = w.own_graph(b, None).expect("copied");
        assert_ne!(own, id);
        assert_eq!((w.graph_users(id).len(), w.graph_users(own).len()), (1, 1));
        assert_ne!(w.project.graph(own).expect("there").name, dots.name);
        let e = w.remove_graph(id).expect_err("in use");
        assert!(e.contains("\u{201c}A\u{201d}"), "{e}");
        w.delete_layers(&[a]).expect("deleted");
        w.remove_graph(id).expect("nobody uses it");
        // One that would not be sound is refused, and nothing is changed.
        let before = w.project.clone();
        let bad = w.edit_graph(own, "Bad", false, |g| {
            let n = g.nodes[0].id;
            let end = g.nodes.last_mut().expect("some");
            end.inputs.insert("nothing".into(), Input::link(n, ""));
        });
        assert!(bad.is_err());
        assert_eq!(w.project, before);
    }

    #[test]
    fn graphs_go_on_masks_and_travel_with_what_uses_them() {
        let mut w = ws();
        // One graph inside another.
        let marble = w
            .add_graph(preset("Marble").expect("there").clone())
            .expect("added");
        let mut outer = Graph::new(GraphId(0), "Outer");
        let inner = outer.add(NodeKind::Graph { graph: marble }, [0.0; 2]);
        let end = outer.add(
            NodeKind::Output {
                channel: Some(Channel::BaseColor),
            },
            [200.0, 0.0],
        );
        let end = outer.node_mut(end).expect("added");
        end.inputs
            .insert("value".into(), Input::link(inner, "base_color"));
        let outer = w.add_graph(outer).expect("added");
        let e = w.remove_graph(marble).expect_err("used by the other");
        assert!(e.contains("Outer"), "{e}");
        let outer = w.project.graph(outer).expect("there").clone();
        let layer = w.add_graph_layer(&outer, None).expect("added");
        let effect = w
            .add_graph_effect(layer, preset("Splatter").expect("there"))
            .expect("added");
        w.edit_graph_use(layer, Some(effect), "Amount", false, |u| {
            u.values.insert("amount".into(), [0.9; 3]);
        })
        .expect("set");
        assert_eq!(w.project.graphs.len(), 3);
        let looks = color(&w);

        let clip = w.copy_layers(&[layer]).expect("copied");
        let mask = w.copy_mask(layer).expect("copied");
        // Here they are the same graphs...
        w.paste_layers(&clip).expect("pasted");
        assert_eq!(w.project.graphs.len(), 3);
        // ...and in another project they come along, once.
        let mut other = ws();
        let base = other.project.graphs.len();
        let (ids, _) = other.paste_layers(&clip).expect("pasted");
        assert_eq!(other.project.graphs.len(), base + 3);
        assert_eq!(color(&other), looks);
        other.paste_layers(&clip).expect("pasted");
        assert_eq!(other.project.graphs.len(), base + 3);
        other.project.validate().expect("valid");
        let mut third = ws();
        let to = third.project.texture_sets[third.active_set].layers[0].id;
        third.paste_mask(&mask, &[to]).expect("pasted");
        assert_eq!(third.project.graphs.len(), 1);
        third.project.validate().expect("valid");
        // The document holds nothing the evaluators made of it.
        for w in [&other, &third] {
            for set in &w.project.texture_sets {
                set.walk(&mut |l, _| assert!(l.graph_uses().all(|u| u.flat.is_none())));
            }
        }
        let l = other.project.texture_sets[other.active_set].layer(ids[0]);
        let mask = l.and_then(|l| l.mask.as_ref()).expect("its mask");
        assert!(
            matches!(&mask.effects[0].kind, MaskEffectKind::Graph { graph, .. }
            if graph.values["amount"] == [0.9; 3])
        );
    }

    #[test]
    fn a_fill_takes_a_graph_and_gives_it_back() {
        let mut w = ws();
        w.add_layer(true).expect("a fill");
        let layer = w.active_layer.expect("selected");
        let plain = color(&w);
        let checks = preset("Stripes").expect("there");
        w.set_fill_graph(layer, Some(checks)).expect("set");
        assert_ne!(color(&w), plain);
        w.edit_graph_use(layer, None, "Seed", false, |u| u.seed = 4)
            .expect("set");
        w.set_fill_graph(layer, None).expect("taken away");
        assert_eq!(color(&w), plain);
        let set = &w.project.texture_sets[w.active_set];
        assert!(matches!(
            &set.layer(layer).expect("there").content,
            LayerContent::Fill { textures: None, .. }
        ));
    }
}
