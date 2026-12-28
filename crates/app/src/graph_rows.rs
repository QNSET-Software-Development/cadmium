//! The rows for a use of a procedural graph, by a fill layer or a mask: which graph, what its
//! parameters are, and its seed. The same rows serve both; `layer_*` in `panels.rs` route their
//! changes here.

use crate::form::Form;
use cadmium_core::graphs;
use cadmium_core::session::{Level, Session};
use cadmium_core::workspace::Workspace;
use cadmium_document::{FillTextures, Layer, LayerContent, LayerId, MaskEffectKind};
use cadmium_graph::{Graph, GraphId, GraphUse, Param, SocketKind};
use cadmium_material::Channel;

/// A graph that can be chosen.
#[derive(Debug, Clone, PartialEq)]
pub enum Choice {
    None,
    /// One of the project.
    Own(GraphId),
    /// A new, empty one.
    New,
    /// The ready-made one at this place.
    Ready(usize),
}

/// Those a mask, or a fill, can use, with their names in the dropdown.
pub fn choices(ws: &Workspace, mask: bool) -> Vec<(Choice, String)> {
    let mut out = Vec::new();
    if !mask {
        out.push((Choice::None, "None".to_owned()));
    }
    // (A graph of channels gives a mask its first one: allowed, but listed last.)
    let mut own: Vec<&Graph> = ws.project.graphs.iter().collect();
    own.sort_by_key(|g| graphs::is_mask(g) != mask);
    out.extend(own.into_iter().map(|g| (Choice::Own(g.id), g.name.clone())));
    out.push((Choice::New, "New graph".to_owned()));
    for (k, p) in graphs::presets().iter().enumerate() {
        if graphs::is_mask(&p.graph) == mask {
            out.push((Choice::Ready(k), p.graph.name.clone()));
        }
    }
    out
}

/// The graph a layer's fill, or the selected effect of its mask, uses.
pub fn used(layer: &Layer, effect: Option<LayerId>) -> Option<&GraphUse> {
    match effect {
        None => match &layer.content {
            LayerContent::Fill {
                textures: Some(t), ..
            } => t.graph.as_deref(),
            _ => None,
        },
        Some(e) => match &layer.mask.as_ref()?.effect(e)?.kind {
            MaskEffectKind::Graph { graph, .. } => Some(graph),
            _ => None,
        },
    }
}

/// The channels the graph of a fill gives (they are not the fill's to give any other way).
pub fn gives(ws: &Workspace, textures: Option<&FillTextures>) -> Vec<Channel> {
    let id = textures.and_then(|t| t.graph.as_ref()).map(|u| u.graph);
    let g = id.and_then(|id| ws.project.graph(id));
    g.map(|g| g.outputs().flatten().collect())
        .unwrap_or_default()
}

/// "a, b and c".
pub fn list(names: &[String]) -> String {
    match names {
        [] => "nothing".to_owned(),
        [one] => one.clone(),
        [all @ .., last] => format!("{} and {last}", all.join(", ")),
    }
}

fn digits(p: &Param, v: f32) -> String {
    if p.whole {
        format!("{v:.0}")
    } else {
        format!("{v:.2}")
    }
}

/// The parameters of `g`, set to what `value` says. `p` starts the rows' ids.
pub fn param_rows(f: &mut Form, p: &str, g: &Graph, value: &dyn Fn(&Param) -> [f32; 3]) {
    let mut group = "";
    for param in &g.params {
        if param.group != group {
            group = &param.group;
            f.hint(group);
        }
        let id = format!("{p}par.{}", param.key);
        let v = value(param);
        match param.kind {
            SocketKind::Value => {
                let range = (param.min, param.max.max(param.min + 1e-3));
                f.slider(&id, &param.name, v[0], range, digits(param, v[0]));
            }
            SocketKind::Color => {
                f.color(&id, &param.name, v);
            }
            SocketKind::Position => {}
        }
    }
}

/// The rows of a use. `p` starts their ids.
pub fn rows(f: &mut Form, p: &str, ws: &Workspace, with: Option<&GraphUse>, mask: bool) {
    let all = choices(ws, mask);
    let at = match with {
        None => 0,
        Some(u) => all
            .iter()
            .position(|(c, _)| *c == Choice::Own(u.graph))
            .unwrap_or(0),
    };
    let names = all.into_iter().map(|(_, n)| n).collect();
    f.dropdown(&format!("{p}graph"), "Graph", names, at);
    let Some(with) = with else { return };
    let Some(g) = ws.project.graph(with.graph) else {
        f.hint("The graph is gone.");
        return;
    };
    if !g.info.is_empty() {
        f.hint(&g.info);
    }
    if g.needs_bake(&ws.project.graphs) && ws.bake_state(ws.active_set).is_none() {
        f.hint("Needs baked mesh maps.");
    }
    param_rows(f, p, g, &|param| with.value(param));
    f.text(&format!("{p}seed"), "Seed", &with.seed.to_string());
    f.buttons(
        &format!("{p}do"),
        &["Edit graph\u{2026}", "New seed", "Reset"],
        false,
    );
    let users = ws.graph_users(g.id).len();
    if users > 1 {
        f.buttons(&format!("{p}own"), &["Make unique"], false);
        f.hint(&format!(
            "{users} layers and masks use this graph. Editing it changes all of them."
        ));
    }
}

/// Which use a row is about: the fill's (`fill.g.`) or the selected effect's (`e.g.`), and the
/// rest of its id.
fn row<'a>(s: &Session, id: &'a str) -> Option<(LayerId, Option<LayerId>, &'a str)> {
    let ws = s.ws.as_ref()?;
    let layer = ws.active_layer?;
    if let Some(id) = id.strip_prefix("fill.g.") {
        return Some((layer, None, id));
    }
    let id = id.strip_prefix("e.g.")?;
    Some((layer, Some(ws.active_effect?), id))
}

fn change(
    s: &mut Session,
    (layer, effect): (LayerId, Option<LayerId>),
    label: &str,
    merging: bool,
    edit: impl FnOnce(&mut GraphUse),
) {
    if let Some(ws) = &mut s.ws
        && let Err(e) = ws.edit_graph_use(layer, effect, label, merging, edit)
    {
        s.notify(Level::Error, e);
    }
}

/// Applies a slider; returns whether the row is one of these.
pub fn edit(s: &mut Session, id: &str, v: f32) -> bool {
    let Some((layer, effect, id)) = row(s, id) else {
        return false;
    };
    if let Some(key) = id.strip_prefix("par.") {
        let whole = s.ws.as_ref().is_some_and(|ws| {
            let set = &ws.project.texture_sets[ws.active_set];
            let with = set.layer(layer).and_then(|l| used(l, effect));
            with.and_then(|u| ws.project.graph(u.graph)?.param(key))
                .is_some_and(|p| p.whole)
        });
        let v = if whole { v.round() } else { v };
        change(s, (layer, effect), "Graph setting", true, |u| {
            u.values.insert(key.to_owned(), [v; 3]);
        });
    }
    true
}

pub fn color(s: &mut Session, id: &str, c: [f32; 3]) -> bool {
    let Some((layer, effect, id)) = row(s, id) else {
        return false;
    };
    if let Some(key) = id.strip_prefix("par.") {
        change(s, (layer, effect), "Graph color", true, |u| {
            u.values.insert(key.to_owned(), c);
        });
    }
    true
}

pub fn text(s: &mut Session, id: &str, text: &str) -> bool {
    let Some((layer, effect, id)) = row(s, id) else {
        return false;
    };
    if id == "seed" {
        match text.trim().parse::<u32>() {
            Ok(seed) => change(s, (layer, effect), "Seed", false, |u| u.seed = seed),
            Err(_) => s.notify(
                Level::Error,
                format!("\u{201c}{text}\u{201d} is not a whole number."),
            ),
        }
    }
    true
}

/// Applies a button or a choice; returns whether the row is one of these, and the graph that is to
/// be opened in the editor.
pub fn act(s: &mut Session, id: &str, i: i32) -> Option<Option<GraphId>> {
    let (layer, effect, id) = row(s, id)?;
    let ws = s.ws.as_mut()?;
    let set = &ws.project.texture_sets[ws.active_set];
    let with = set.layer(layer).and_then(|l| used(l, effect)).cloned();
    let mut open = None;
    let done: Result<(), String> = match id {
        "graph" => {
            let all = choices(ws, effect.is_some());
            let Some((choice, _)) = usize::try_from(i).ok().and_then(|i| all.get(i)) else {
                return Some(None);
            };
            choose(ws, layer, effect, choice).map(|new| open = new)
        }
        "do" => {
            match i {
                0 => open = with.map(|u| u.graph),
                1 => {
                    // (Any number does, as long as it is another.)
                    let next = |v: u32| v.wrapping_mul(1_103_515_245).wrapping_add(12_345) % 10_000;
                    change(s, (layer, effect), "New seed", false, |u| {
                        u.seed = next(u.seed + 1);
                    });
                }
                _ => change(s, (layer, effect), "Reset graph settings", false, |u| {
                    u.values.clear();
                    u.seed = 0;
                }),
            }
            Ok(())
        }
        "own" => ws.own_graph(layer, effect).map(|id| open = Some(id)),
        _ => Ok(()),
    };
    if let Err(e) = done {
        s.notify(Level::Error, e);
    }
    Some(open)
}

/// The graph that was chosen.
fn chosen(ws: &Workspace, choice: &Choice, mask: bool) -> Result<Option<Graph>, String> {
    Ok(match choice {
        Choice::None => None,
        Choice::Own(id) => Some(ws.project.graph(*id).ok_or("The graph is gone.")?.clone()),
        Choice::New => Some(first(mask, &ws.free_graph_name("Graph"))),
        Choice::Ready(k) => graphs::presets().get(*k).map(|p| p.graph.clone()),
    })
}

/// Adds the chosen graph to the mask of `layer` and selects it; returns a new one, which is to be
/// edited.
pub fn put_on_mask(
    ws: &mut Workspace,
    layer: LayerId,
    choice: &Choice,
) -> Result<Option<GraphId>, String> {
    let graph = chosen(ws, choice, true)?.ok_or("A graph effect needs a graph.")?;
    let effect = ws.add_graph_effect(layer, &graph)?;
    ws.active_effect = Some(effect);
    if *choice != Choice::New {
        return Ok(None);
    }
    let set = &ws.project.texture_sets[ws.active_set];
    let with = set.layer(layer).and_then(|l| used(l, Some(effect)));
    Ok(with.map(|u| u.graph))
}

/// Gives a fill, or an effect, the chosen graph; returns a new one, which is to be edited.
fn choose(
    ws: &mut Workspace,
    layer: LayerId,
    effect: Option<LayerId>,
    choice: &Choice,
) -> Result<Option<GraphId>, String> {
    let graph = chosen(ws, choice, effect.is_some())?;
    match effect {
        None => ws.set_fill_graph(layer, graph.as_ref())?,
        Some(effect) => {
            let graph = graph.ok_or("A graph effect needs a graph.")?;
            ws.set_effect_graph(layer, effect, &graph)?;
        }
    }
    if *choice != Choice::New {
        return Ok(None);
    }
    let set = &ws.project.texture_sets[ws.active_set];
    let with = set.layer(layer).and_then(|l| used(l, effect));
    Ok(with.map(|u| u.graph))
}

/// What a new graph starts as: something to see, and to take apart.
pub fn first(mask: bool, name: &str) -> Graph {
    use cadmium_graph::{Input, NodeKind};
    let mut g = Graph::new(GraphId(0), name);
    let noise = g.add(
        NodeKind::Noise {
            style: Default::default(),
            seed: 1,
        },
        [0.0, 0.0],
    );
    let channel = (!mask).then_some(cadmium_material::Channel::BaseColor);
    let end = g.add(NodeKind::Output { channel }, [260.0, 0.0]);
    if let Some(end) = g.node_mut(end) {
        end.inputs.insert("value".into(), Input::link(noise, ""));
    }
    g
}
