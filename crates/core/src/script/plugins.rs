//! The script commands for plugins: loading them, and doing with them what the user does.

use super::{Step, list, param, string};
use crate::plugins::{Place, PlaceKind, Plugin, Status, Ticket, Work};
use crate::session::Session;
use cadmium_plugins::rows::Row;
use cadmium_plugins::{Package, Permission};
use serde_json::{Value, json};
use std::path::PathBuf;

/// What a plugin is and adds.
fn about(p: &Plugin) -> Value {
    fn names<'a>(all: impl Iterator<Item = &'a String>) -> Value {
        json!(all.collect::<Vec<_>>())
    }
    let mut v = json!({
        "id": p.id,
        "name": p.name(),
        "version": p.manifest().map(|m| m.version.to_string()),
        "on": p.status == Status::On,
        "log": p.log.iter().rev().take(50).rev().map(|l| &l.text).collect::<Vec<_>>(),
    });
    if let Some(a) = p.adds() {
        v["actions"] = names(a.actions.iter().map(|x| &x.name));
        v["panels"] = names(a.panels.iter().map(|x| &x.name));
        v["tools"] = names(a.tools.iter().map(|x| &x.name));
        v["importers"] = names(a.importers.iter().map(|x| &x.name));
        v["exporters"] = names(a.exporters.iter().map(|x| &x.name));
    }
    v
}

/// The exporters of plugins "plugins" names (`plugin/name`, the plugin by its id or name), by their
/// keys.
pub(super) fn exporters(s: &Session, params: &Value) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for named in list(params, "plugins")?.into_iter().flatten() {
        let named = named
            .as_str()
            .ok_or("\u{201c}plugins\u{201d} is a list of names")?;
        let (plugin, exporter) = named.split_once('/').unwrap_or((named, ""));
        let found = s
            .plugins
            .exporters()
            .find(|(p, e)| (p.id == plugin || p.name() == plugin) && e.name == exporter);
        let (p, e) =
            found.ok_or_else(|| format!("there is no exporter \u{201c}{named}\u{201d}"))?;
        out.push(crate::plugins::entry_key(&p.id, &e.name));
    }
    Ok(out)
}

/// A row as scripts read it.
fn row_value(r: &Row) -> Value {
    match r {
        Row::Section(label) => json!({ "row": "section", "label": label }),
        Row::Text(text) => json!({ "row": "text", "text": text }),
        Row::Value { label, text } => json!({ "row": "value", "label": label, "text": text }),
        Row::Slider {
            label,
            value,
            min,
            max,
            ..
        } => json!({ "row": "slider", "label": label, "value": value, "min": min, "max": max }),
        Row::Toggle { label, on, .. } => json!({ "row": "toggle", "label": label, "value": on }),
        Row::Choice {
            label,
            choices,
            chosen,
            ..
        } => json!({ "row": "choice", "label": label, "choices": choices, "value": chosen }),
        Row::Field { label, text, .. } => json!({ "row": "field", "label": label, "value": text }),
        Row::Color { label, color, .. } => {
            json!({ "row": "color", "label": label, "value": color })
        }
        Row::Buttons(all) => json!({
            "row": "buttons", "buttons": all.iter().map(|(l, _)| l).collect::<Vec<_>>(),
        }),
    }
}

/// The answer when the work with `ticket` is over.
fn after(ticket: Ticket) -> Step {
    Step::Poll(Box::new(move |c| {
        let result = c.session.plugin_result(ticket)?;
        Some(result.map_err(|e| e.to_string()))
    }))
}

fn place(params: &Value) -> Result<Place, String> {
    let (kind, name) = match (param(params, "panel"), param(params, "tool")) {
        (Some(p), None) => (PlaceKind::Panel, p),
        (None, Some(t)) => (PlaceKind::Tool, t),
        _ => return Err("give \u{201c}panel\u{201d} or \u{201c}tool\u{201d}".into()),
    };
    let name = name
        .as_str()
        .ok_or("\u{201c}panel\u{201d} and \u{201c}tool\u{201d} are names")?;
    Ok(Place {
        kind,
        name: name.into(),
    })
}

/// The plugin "plugin" names: its id, or its name.
fn plugin(s: &Session, params: &Value) -> Result<String, String> {
    let named = string(params, "plugin")?;
    s.plugins
        .list
        .iter()
        .find(|p| p.id == named || p.name() == named)
        .map(|p| p.id.clone())
        .ok_or_else(|| format!("there is no plugin \u{201c}{named}\u{201d}"))
}

pub(super) fn begin(s: &mut Session, method: &str, params: &Value) -> Result<Step, String> {
    match method {
        "plugins" => Ok(Step::Done(s.plugins.list.iter().map(about).collect())),
        "load_plugin" => {
            let path = PathBuf::from(string(params, "path")?);
            if path.is_file() {
                return Err(format!("{} is a package: unpack it first", path.display()));
            }
            let package = Package::read(&path)?;
            let mut allowed = Vec::new();
            for p in list(params, "allow")?.into_iter().flatten() {
                let known = p.as_str().and_then(Permission::from_key);
                allowed.push(known.ok_or_else(|| format!("there is no permission {p}"))?);
            }
            let wanted = &package.manifest.permissions;
            let missing: Vec<&str> = wanted
                .iter()
                .filter(|p| !allowed.contains(p))
                .map(|p| p.key())
                .collect();
            if !missing.is_empty() {
                return Err(format!(
                    "\u{201c}{}\u{201d} wants to do more than it is allowed: add {} to \u{201c}allow\u{201d}",
                    package.manifest.name,
                    missing.join(", ")
                ));
            }
            let id = s.link_plugin(&path)?;
            s.enable_plugin(&id, true);
            Ok(Step::Poll(Box::new(move |c| {
                let p = c.session.plugins.get(&id)?;
                let answer = match &p.status {
                    Status::On => Ok(about(p)),
                    Status::Starting => return None,
                    Status::Off => Err("it was not turned on".to_owned()),
                    Status::Unfit(why) => Err(why.clone()),
                    Status::Failed(e) => Err(e.to_string()),
                };
                if answer.is_err() {
                    // (One that does not run is not kept.)
                    let _ = c.session.remove_plugin(&id);
                }
                Some(answer)
            })))
        }
        "unload_plugin" => {
            let id = plugin(s, params)?;
            s.remove_plugin(&id)?;
            Ok(Step::Done(Value::Null))
        }
        "run_plugin_action" => {
            let id = plugin(s, params)?;
            let work = Work::Action(string(params, "action")?);
            Ok(after(s.plugin_work(&id, work)?))
        }
        "import_with_plugin" => {
            let id = plugin(s, params)?;
            let work = Work::Import {
                name: string(params, "importer")?,
                path: PathBuf::from(string(params, "path")?),
            };
            Ok(after(s.plugin_work(&id, work)?))
        }
        "use_plugin_tool" => {
            let id = plugin(s, params)?;
            let rays = list(params, "rays")?.ok_or("missing parameter \u{201c}rays\u{201d}")?;
            let ticket = s.stroke_with_plugin(&id, &string(params, "tool")?, rays)?;
            Ok(after(ticket))
        }
        "plugin_rows" => {
            let (id, place) = (plugin(s, params)?, place(params)?);
            let ticket = s.plugin_work(&id, Work::Rows(place.clone()))?;
            Ok(Step::Poll(Box::new(move |c| {
                let result = c.session.plugin_result(ticket)?;
                let rows = result.map_err(|e| e.to_string()).and_then(|_| {
                    let shown = c.session.shown_rows(&id, &place);
                    let shown = shown.ok_or("the plugin is gone")?;
                    match &shown.failure {
                        Some(e) => Err(e.clone()),
                        None => Ok(shown.rows.iter().map(row_value).collect()),
                    }
                });
                Some(rows)
            })))
        }
        "set_plugin_row" => {
            let (id, place) = (plugin(s, params)?, place(params)?);
            let label = string(params, "row")?;
            let value = params.get("value").cloned().filter(|v| !v.is_null());
            let rows = s.plugin_work(&id, Work::Rows(place.clone()))?;
            let mut changing: Option<Ticket> = None;
            // First its rows as they are, then the change.
            Ok(Step::Poll(Box::new(move |c| {
                let s = &mut *c.session;
                if let Some(ticket) = changing {
                    let result = s.plugin_result(ticket)?;
                    return Some(result.map_err(|e| e.to_string()));
                }
                if let Err(e) = s.plugin_result(rows)? {
                    return Some(Err(e.to_string()));
                }
                let found = s.shown_rows(&id, &place).and_then(|shown| {
                    shown.rows.iter().enumerate().find_map(|(i, r)| match r {
                        Row::Buttons(all) => Some((i, all.iter().position(|(l, _)| *l == label)?)),
                        r => (r.label() == label).then_some((i, 0)),
                    })
                });
                let Some((row, button)) = found else {
                    return Some(Err(format!(
                        "\u{201c}{}\u{201d} has no row \u{201c}{label}\u{201d}",
                        place.name
                    )));
                };
                match s.change_plugin_row(&id, &place, row, button, value.clone()) {
                    Ok(ticket) => {
                        changing = Some(ticket);
                        None
                    }
                    Err(e) => Some(Err(e)),
                }
            })))
        }
        other => Err(format!("unknown command \u{201c}{other}\u{201d}")),
    }
}
