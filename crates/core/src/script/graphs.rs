//! The script commands for procedural graphs.

use super::{param, placement_with, surface_texture, text, whole};
use crate::graphs::{first_placement, is_mask, preset, presets};
use crate::workspace::Workspace;
use cadmium_document::MaskEffectKind;
use cadmium_graph::{Graph, GraphId, GraphUse, Input, InputSpec, NodeId, NodeKind, SocketKind};
use cadmium_material::Channel;
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// The graph of the project that `which` (its number, or its name) names.
fn in_project(ws: &Workspace, which: &Value) -> Result<GraphId, String> {
    let graphs = &ws.project.graphs;
    let found = match which {
        Value::String(name) => graphs
            .iter()
            .find(|g| g.name == *name)
            .or_else(|| graphs.iter().find(|g| g.name.eq_ignore_ascii_case(name)))
            .or_else(|| {
                let now = crate::names::current(name);
                graphs.iter().find(|g| g.name.eq_ignore_ascii_case(now))
            }),
        other => {
            let id = other
                .as_u64()
                .ok_or_else(|| format!("a graph is a name or a number, not {other}"))?;
            ws.project.graph(GraphId(id))
        }
    };
    found.map(|g| g.id).ok_or_else(|| {
        format!(
            "the project has no graph {which} (it has: {})",
            match graphs.len() {
                0 => "none".to_owned(),
                _ => graphs
                    .iter()
                    .map(|g| g.name.clone())
                    .collect::<Vec<_>>()
                    .join(", "),
            }
        )
    })
}

/// The graph `which` names: one of the project, or a ready-made one, which comes into the project
/// (an undo step of its own).
pub(super) fn wanted(ws: &mut Workspace, which: &Value) -> Result<GraphId, String> {
    let missing = match in_project(ws, which) {
        Ok(id) => return Ok(id),
        Err(e) => e,
    };
    match which.as_str().and_then(preset) {
        Some(g) => ws.add_graph(g.clone()),
        None => Err(format!("{missing}, and there is no ready-made one")),
    }
}

fn output_key(channel: Option<Channel>) -> &'static str {
    channel.map_or("mask", Channel::key)
}

/// A value as scripts read it: a number, or a colour.
fn value_of(kind: SocketKind, v: [f32; 3]) -> Value {
    match kind {
        SocketKind::Value => json!(v[0]),
        SocketKind::Color => json!(crate::colors::hex_of(v)),
        SocketKind::Position => Value::Null,
    }
}

/// A value as scripts give it: a number, `#rrggbb`, or three (linear) numbers.
fn value_from(v: &Value, what: &str) -> Result<[f32; 3], String> {
    let bad = || format!("{what} is a number, #rrggbb or a list of three numbers, not {v}");
    match v {
        Value::Number(n) => Ok([n.as_f64().ok_or_else(bad)? as f32; 3]),
        Value::String(hex) => crate::colors::parse_hex(hex).ok_or_else(bad),
        Value::Bool(on) => Ok([f32::from(u8::from(*on)); 3]),
        Value::Array(_) => {
            let v = super::numbers(v, 3, what)?;
            Ok([v[0], v[1], v[2]])
        }
        _ => Err(bad()),
    }
}

fn summary(ws: &Workspace, g: &Graph) -> Value {
    let users: Vec<Value> = ws
        .graph_users(g.id)
        .into_iter()
        .map(|u| {
            let mut v = json!({
                "set": ws.project.texture_sets[u.set].material,
                "layer": u.layer.0,
            });
            if let Some(e) = u.effect {
                v["effect"] = json!(e.0);
            }
            v
        })
        .collect();
    let mut v = about(g, &ws.project.graphs);
    v["id"] = json!(g.id.0);
    v["nodes"] = json!(g.nodes.len());
    v["used_by"] = json!(users);
    v
}

/// What a graph is, gives and takes.
fn about(g: &Graph, graphs: &[Graph]) -> Value {
    json!({
        "name": g.name,
        "info": g.info,
        "gives": g.outputs().map(output_key).collect::<Vec<_>>(),
        "reads_below": g.reads_below(graphs),
        "needs_bake": g.needs_bake(graphs),
        "parameters": g.params.iter().map(|p| {
            let mut v = json!({
                "key": p.key,
                "name": p.name,
                "kind": p.kind,
                "default": value_of(p.kind, p.default),
            });
            if p.kind == SocketKind::Value {
                v["min"] = json!(p.min);
                v["max"] = json!(p.max);
                v["whole"] = json!(p.whole);
            }
            v
        }).collect::<Vec<_>>(),
    })
}

fn input_value(s: &InputSpec) -> Value {
    let mut v = json!({"name": s.name, "kind": s.kind});
    if s.kind != SocketKind::Position {
        v["default"] = value_of(s.kind, s.default);
    }
    if s.kind == SocketKind::Value {
        v["min"] = json!(s.min);
        v["max"] = json!(s.max);
    }
    v
}

/// `graphs`: those of the project, and the ready-made ones.
pub(super) fn graphs(ws: &Workspace) -> Value {
    json!({
        "project": ws.project.graphs.iter().map(|g| summary(ws, g)).collect::<Vec<_>>(),
        "built_in": presets().iter().map(|p| {
            let mut v = about(&p.graph, &[]);
            v["group"] = json!(p.graph.group);
            v
        }).collect::<Vec<_>>(),
    })
}

/// `node_kinds`: what graphs can be built of.
pub(super) fn node_kinds() -> Value {
    let probe = Graph::new(GraphId(0), "");
    let mut all = cadmium_graph::catalogue();
    all.push((
        "Graph",
        vec![
            NodeKind::Parameter { key: String::new() },
            NodeKind::Output { channel: None },
            NodeKind::Graph { graph: GraphId(0) },
        ],
    ));
    all.into_iter()
        .flat_map(|(group, kinds)| {
            let probe = &probe;
            kinds.into_iter().map(move |k| {
                let inputs: Vec<Value> = k.inputs(&[]).iter().map(input_value).collect();
                let outputs: Vec<Value> = k
                    .outputs(probe, &[])
                    .iter()
                    .map(|o| json!({"name": o.name, "kind": o.kind}))
                    .collect();
                let mut settings = serde_json::to_value(&k).unwrap_or_default();
                let kind = settings
                    .as_object_mut()
                    .and_then(|o| o.remove("kind"))
                    .unwrap_or_default();
                json!({
                    "kind": kind,
                    "group": group,
                    "info": k.info(),
                    "settings": settings,
                    "inputs": inputs,
                    "outputs": outputs,
                })
            })
        })
        .collect()
}

/// `get_graph`: one of the project, or a ready-made one, as `set_graph` takes it.
pub(super) fn get_graph(ws: &Workspace, params: &Value) -> Result<Value, String> {
    let which = param(params, "graph").ok_or("missing parameter \u{201c}graph\u{201d}")?;
    let graph = match in_project(ws, which) {
        Ok(id) => ws.project.graph(id).ok_or("the graph is gone")?,
        Err(e) => which.as_str().and_then(preset).ok_or(e)?,
    };
    serde_json::to_value(graph).map_err(|e| e.to_string())
}

/// The picture an image node is given by name (or file, or with settings, as `set_fill` takes them)
/// written out as graphs hold it.
fn named_picture(ws: &mut Workspace, settings: &mut Value) -> Result<(), String> {
    let Some(given) = param(settings, "texture") else {
        return Ok(());
    };
    if given.get("source").is_some() {
        return Ok(());
    }
    let normal = settings.get("normal") == Some(&json!(true));
    let channel = if normal {
        Channel::Normal
    } else {
        Channel::BaseColor
    };
    let given = given.clone();
    let t = surface_texture(ws, Some(channel), &given)?;
    settings["texture"] = serde_json::to_value(t).map_err(|e| e.to_string())?;
    Ok(())
}

/// `set_graph`: puts a graph in the project, or changes one.
pub(super) fn set_graph(ws: &mut Workspace, params: &Value) -> Result<Value, String> {
    let given = match (param(params, "definition"), text(params, "from")?) {
        (Some(d), None) => {
            let mut d = d.clone();
            for n in d
                .get_mut("nodes")
                .and_then(Value::as_array_mut)
                .into_iter()
                .flatten()
            {
                named_picture(ws, n)?;
            }
            let mut graph: Graph = serde_json::from_value(d)
                .map_err(|e| format!("\u{201c}definition\u{201d} is no graph: {e}"))?;
            // (Written by hand, nodes have no places.)
            if graph.nodes.len() > 1 && graph.nodes.iter().all(|n| n.at == [0.0; 2]) {
                let size = graph.usual_size(&ws.project.graphs);
                graph.arrange(&size);
            }
            Some(graph)
        }
        (None, Some(name)) => {
            let g = preset(name)
                .ok_or_else(|| format!("there is no ready-made graph \u{201c}{name}\u{201d}"))?;
            Some(g.clone())
        }
        (None, None) => None,
        _ => {
            return Err("give \u{201c}definition\u{201d} or \u{201c}from\u{201d}, not both".into());
        }
    };
    let name = text(params, "name")?.map(|n| n.trim().to_owned());
    if name.as_ref().is_some_and(String::is_empty) {
        return Err("\u{201c}name\u{201d} is empty".into());
    }
    let id = match param(params, "graph") {
        None => {
            let mut graph = given.ok_or(
                "give a \u{201c}definition\u{201d} or \u{201c}from\u{201d} for a new graph",
            )?;
            if let Some(name) = name {
                graph.name = name;
            }
            ws.add_graph(graph)?
        }
        Some(which) => {
            let id = in_project(ws, which)?;
            ws.edit_graph(id, "Change graph", false, |g| {
                if let Some(new) = given {
                    let before = std::mem::replace(g, new);
                    if g.name.trim().is_empty() {
                        g.name = before.name;
                    }
                }
                if let Some(name) = name {
                    g.name = name;
                }
            })?;
            id
        }
    };
    Ok(json!(id.0))
}

/// `set_node`: changes one node of a graph.
pub(super) fn set_node(ws: &mut Workspace, params: &Value) -> Result<Value, String> {
    let which = param(params, "graph").ok_or("missing parameter \u{201c}graph\u{201d}")?;
    let id = in_project(ws, which)?;
    let node = whole(params, "node")?.ok_or("missing parameter \u{201c}node\u{201d}")?;
    let graph = ws.project.graph(id).ok_or("the graph is gone")?;
    let mut n = graph
        .node(NodeId(node))
        .ok_or_else(|| format!("\u{201c}{}\u{201d} has no node {node}", graph.name))?
        .clone();
    if let Some(settings) = param(params, "settings") {
        let mut settings = settings.clone();
        if let NodeKind::Image { normal, .. } = &n.kind {
            if settings.get("normal").is_none() {
                settings["normal"] = json!(normal);
            }
            named_picture(ws, &mut settings)?;
        }
        let given = settings
            .as_object()
            .ok_or("\u{201c}settings\u{201d} is an object of the node\u{2019}s settings")?;
        let mut value = serde_json::to_value(&n.kind).map_err(|e| e.to_string())?;
        for (key, v) in given {
            let fields = value.as_object_mut().ok_or("the node has no settings")?;
            if key == "kind" {
                return Err("a node stays of its kind; add another".into());
            }
            fields.insert(key.clone(), v.clone());
            n.kind = serde_json::from_value(value.clone())
                .map_err(|e| format!("\u{201c}{key}\u{201d} cannot be {v}: {e}"))?;
            // (What the kind does not know is dropped by reading it: say so.)
            let kept = serde_json::to_value(&n.kind).map_err(|e| e.to_string())?;
            let usual = v.is_null() || *v == json!(false) || *v == json!(0) || *v == json!(0.0);
            if kept.get(key).is_none() && !usual {
                return Err(format!(
                    "a {} node has no setting \u{201c}{key}\u{201d}",
                    n.kind.label().to_lowercase()
                ));
            }
        }
    }
    if let Some(inputs) = param(params, "inputs") {
        let given = inputs
            .as_object()
            .ok_or("\u{201c}inputs\u{201d} is an object: a value, or {node, output}, by input")?;
        let specs = n.kind.inputs(&ws.project.graphs);
        for (key, v) in given {
            if !specs.iter().any(|s| s.name == key.as_str()) {
                let known: Vec<&str> = specs.iter().map(|s| s.name.as_ref()).collect();
                return Err(format!(
                    "a {} node has no input \u{201c}{key}\u{201d} (it has: {})",
                    n.kind.label().to_lowercase(),
                    known.join(", ")
                ));
            }
            let input = match v {
                Value::Null => {
                    n.inputs.remove(key);
                    continue;
                }
                Value::Object(_) => serde_json::from_value::<Input>(v.clone())
                    .map_err(|_| format!("a wire is {{node, output}}, not {v}"))?,
                Value::Number(_) => Input::Value(value_from(v, key)?[0]),
                _ => Input::Color(value_from(v, key)?),
            };
            n.inputs.insert(key.clone(), input);
        }
    }
    if let Some(name) = text(params, "name")? {
        n.name = Some(name.trim().to_owned()).filter(|n| !n.is_empty());
    }
    ws.edit_graph(id, "Change node", false, |g| {
        if let Some(old) = g.node_mut(NodeId(node)) {
            *old = n;
        }
    })?;
    Ok(Value::Null)
}

pub(super) fn remove_graph(ws: &mut Workspace, params: &Value) -> Result<Value, String> {
    let which = param(params, "graph").ok_or("missing parameter \u{201c}graph\u{201d}")?;
    let id = in_project(ws, which)?;
    ws.remove_graph(id)?;
    Ok(Value::Null)
}

/// Writes "values" and "seed" (named by `values_key` and `seed_key`) over those of a use.
pub(super) fn set_use(
    ws: &Workspace,
    with: &mut GraphUse,
    params: &Value,
    [values_key, seed_key]: [&str; 2],
) -> Result<(), String> {
    let graph = ws.project.graph(with.graph).ok_or("the graph is gone")?;
    if let Some(values) = param(params, values_key) {
        let given = values.as_object().ok_or_else(|| {
            format!("\u{201c}{values_key}\u{201d} is an object: values by parameter")
        })?;
        for (key, v) in given {
            let called = |key: &str| {
                let mut params = graph.params.iter();
                params.find(|p| p.key == key || p.name.eq_ignore_ascii_case(key))
            };
            let named = called(key).or_else(|| called(crate::names::current(key)));
            let Some(p) = named else {
                let known: Vec<&str> = graph.params.iter().map(|p| p.key.as_str()).collect();
                return Err(format!(
                    "\u{201c}{}\u{201d} has no parameter \u{201c}{key}\u{201d} (it has: {})",
                    graph.name,
                    known.join(", ")
                ));
            };
            if v.is_null() {
                with.values.remove(&p.key);
                continue;
            }
            let value = value_from(v, &format!("\u{201c}{key}\u{201d}"))?;
            let value = if p.kind == SocketKind::Value {
                [value[0]; 3]
            } else {
                value
            };
            with.values.insert(p.key.clone(), value);
        }
    }
    if let Some(seed) = whole(params, seed_key)? {
        with.seed = seed;
    }
    Ok(())
}

/// A mask's graph effect with the settings "graph", "values", "seed" and "placement" of `params`,
/// which are taken out of them.
pub(super) fn effect_settings(
    ws: &mut Workspace,
    kind: &mut MaskEffectKind,
    params: &mut Value,
) -> Result<(), String> {
    let MaskEffectKind::Graph { graph, placement } = kind else {
        return Ok(());
    };
    if let Some(which) = param(params, "graph").cloned() {
        let id = wanted(ws, &which)?;
        if graph.graph != id {
            **graph = GraphUse::new(id);
        }
    } else if ws.project.graph(graph.graph).is_none() {
        return Err(
            "missing parameter \u{201c}graph\u{201d}: a graph of the project or a ready-made one"
                .into(),
        );
    }
    set_use(ws, graph, params, ["values", "seed"])?;
    if let Some(given) = param(params, "placement") {
        *placement = placement_with(*placement, given)?;
    }
    for key in ["graph", "values", "seed", "placement"] {
        if params.get(key).is_some() {
            params[key] = Value::Null;
        }
    }
    Ok(())
}

/// Lays a graph as a new layer: what `add_layer` does for the kind "graph".
pub(super) fn add_layer(ws: &mut Workspace, params: &Value) -> Result<Value, String> {
    let which = param(params, "graph").cloned().ok_or(
        "missing parameter \u{201c}graph\u{201d}: a graph of the project or a ready-made one",
    )?;
    let id = wanted(ws, &which)?;
    let graph = ws.project.graph(id).ok_or("the graph is gone")?.clone();
    if is_mask(&graph) {
        return Err(format!(
            "\u{201c}{}\u{201d} gives a mask and no channel: add it to a mask with add_effect",
            graph.name
        ));
    }
    let layer = ws.add_graph_layer(&graph, text(params, "name")?)?;
    Ok(json!(layer.0))
}

/// The use of a graph in a fill, as `set_fill` changes it by "graph", "graph_values" and
/// "graph_seed".
pub(super) fn fill_settings(
    ws: &mut Workspace,
    textures: &mut cadmium_document::FillTextures,
    params: &Value,
) -> Result<(), String> {
    if let Some(which) = params.get("graph") {
        if which.is_null() {
            textures.graph = None;
        } else {
            let id = wanted(ws, which)?;
            if textures.graph.as_ref().is_none_or(|g| g.graph != id) {
                if textures.is_empty() {
                    textures.placement = first_placement(false);
                }
                textures.graph = Some(Box::new(GraphUse::new(id)));
            }
        }
    }
    let changes = ["graph_values", "graph_seed"];
    match &mut textures.graph {
        Some(with) => set_use(ws, with, params, changes),
        None if changes.iter().any(|k| param(params, k).is_some()) => {
            Err("the fill shows no graph: give \u{201c}graph\u{201d}".into())
        }
        None => Ok(()),
    }
}

/// What a use of a graph is set to, for `info`.
pub(super) fn use_value(ws: &Workspace, with: &GraphUse) -> Value {
    let Some(g) = ws.project.graph(with.graph) else {
        return Value::Null;
    };
    let values: BTreeMap<&str, Value> = g
        .params
        .iter()
        .filter(|p| p.kind != SocketKind::Position)
        .map(|p| (p.key.as_str(), value_of(p.kind, with.value(p))))
        .collect();
    json!({"graph": g.name, "values": values, "seed": with.seed})
}
