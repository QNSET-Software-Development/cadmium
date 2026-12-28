//! The rows of a plugin's panel, as its function gave them.

use crate::runtime::handler_in;
use serde_json::Value;

/// The most rows a panel shows, and the most choices or buttons a row has.
const MAX_ROWS: usize = 500;

/// A row of a panel. `change` and `run` are the numbers of the plugin's functions to call.
#[derive(Debug, Clone, PartialEq)]
pub enum Row {
    Section(String),
    Text(String),
    Value {
        label: String,
        text: String,
    },
    Slider {
        label: String,
        value: f64,
        min: f64,
        max: f64,
        whole: bool,
        log: bool,
        unit: String,
        info: String,
        change: Option<u32>,
    },
    Toggle {
        label: String,
        on: bool,
        change: Option<u32>,
    },
    Choice {
        label: String,
        choices: Vec<String>,
        chosen: usize,
        change: Option<u32>,
    },
    Field {
        label: String,
        text: String,
        change: Option<u32>,
    },
    Color {
        label: String,
        /// `#rrggbb`.
        color: String,
        change: Option<u32>,
    },
    Buttons(Vec<(String, Option<u32>)>),
}

impl Row {
    /// The row's name, which it is found by when a script or a test wants it.
    pub fn label(&self) -> &str {
        match self {
            Row::Section(t) | Row::Text(t) => t,
            Row::Value { label, .. }
            | Row::Slider { label, .. }
            | Row::Toggle { label, .. }
            | Row::Choice { label, .. }
            | Row::Field { label, .. }
            | Row::Color { label, .. } => label,
            Row::Buttons(b) => b.first().map_or("", |(label, _)| label),
        }
    }
}

fn text(v: &Value, key: &str) -> String {
    match v.get(key) {
        Some(Value::String(s)) => s.clone(),
        None | Some(Value::Null) => String::new(),
        Some(other) => other.to_string(),
    }
}

/// Reads the rows a function gave: a list, of which those that are `null` or `false` are left out.
pub fn read(v: &Value) -> Result<Vec<Row>, String> {
    let list = match v {
        Value::Null => return Ok(Vec::new()),
        Value::Array(list) => list,
        _ => return Err("the rows of a panel are a list".into()),
    };
    if list.len() > MAX_ROWS {
        return Err(format!("a panel has at most {MAX_ROWS} rows"));
    }
    list.iter()
        .filter(|r| !r.is_null() && **r != Value::Bool(false))
        .enumerate()
        .map(|(i, r)| row(r).map_err(|e| format!("row {}: {e}", i + 1)))
        .collect()
}

fn row(r: &Value) -> Result<Row, String> {
    let label = text(r, "label");
    let change = r.get("change").and_then(handler_in);
    let options = r.get("options").unwrap_or(&Value::Null);
    let flag = |key: &str| options.get(key).and_then(Value::as_bool).unwrap_or(false);
    let number = |key: &str, usual: f64| match options.get(key) {
        None | Some(Value::Null) => Ok(usual),
        Some(v) => v
            .as_f64()
            .ok_or_else(|| format!("\u{201c}{key}\u{201d} is a number")),
    };
    Ok(match r.get("row").and_then(Value::as_str) {
        Some("section") => Row::Section(label),
        Some("text") => Row::Text(text(r, "text")),
        Some("value") => Row::Value {
            label,
            text: text(r, "text"),
        },
        Some("slider") => {
            let (min, max) = (number("min", 0.0)?, number("max", 1.0)?);
            let log = flag("log");
            if min >= max || (log && min <= 0.0) {
                return Err(format!(
                    "\u{201c}{label}\u{201d} cannot go from {min} to {max}"
                ));
            }
            let value = r
                .get("value")
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("the value of \u{201c}{label}\u{201d} is a number"))?;
            Row::Slider {
                label,
                value: value.clamp(min, max),
                min,
                max,
                whole: flag("whole"),
                log,
                unit: text(options, "unit"),
                info: text(options, "info"),
                change,
            }
        }
        Some("toggle") => Row::Toggle {
            label,
            on: r.get("value").and_then(Value::as_bool).unwrap_or(false),
            change,
        },
        Some("choice") => {
            let choices = r
                .get("choices")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("the choices of \u{201c}{label}\u{201d} are a list"))?;
            if choices.len() > MAX_ROWS {
                return Err(format!("\u{201c}{label}\u{201d} has too many choices"));
            }
            Row::Choice {
                label,
                choices: choices
                    .iter()
                    .map(|c| c.as_str().map_or_else(|| c.to_string(), str::to_owned))
                    .collect(),
                chosen: r.get("value").and_then(Value::as_u64).unwrap_or(0) as usize,
                change,
            }
        }
        Some("field") => Row::Field {
            label,
            text: text(r, "value"),
            change,
        },
        Some("color") => Row::Color {
            label,
            color: text(r, "value"),
            change,
        },
        Some("buttons") => {
            let buttons = r
                .get("buttons")
                .and_then(Value::as_array)
                .ok_or("the buttons are a list")?;
            Row::Buttons(
                buttons
                    .iter()
                    .take(12)
                    .map(|b| (text(b, "label"), b.get("run").and_then(handler_in)))
                    .collect(),
            )
        }
        _ => {
            return Err(format!(
                "{r} is no row (make rows with cadmium.slider and the like)"
            ));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rows_are_read_and_checked() {
        let rows = read(&json!([
            { "row": "section", "label": "Wear" },
            null,
            false,
            { "row": "slider", "label": "Amount", "value": 3, "options": { "max": 2 }, "change": { "$handler": 4 } },
            { "row": "choice", "label": "Kind", "choices": ["a", 2], "value": 1 },
            { "row": "buttons", "buttons": [{ "label": "Go", "run": { "$handler": 5 } }] },
        ]))
        .expect("rows");
        assert_eq!(rows.len(), 4);
        assert!(
            matches!(&rows[1], Row::Slider { value, change: Some(4), .. } if *value == 2.0),
            "{rows:?}"
        );
        assert!(matches!(&rows[2], Row::Choice { choices, chosen: 1, .. } if choices[1] == "2"));
        assert_eq!(rows[3], Row::Buttons(vec![("Go".into(), Some(5))]));
        let said = |v: Value| read(&v).expect_err("refused");
        assert!(said(json!([{ "row": "dial" }])).starts_with("row 1:"));
        assert!(
            said(json!([{ "row": "slider", "label": "A", "value": 1, "options": { "min": 1 } }]))
                .contains("cannot go from 1 to 1")
        );
        assert!(
            said(
                json!([{ "row": "slider", "label": "A", "value": 1, "options": { "log": true } }])
            )
            .contains("cannot go")
        );
        assert!(read(&Value::Null).expect("none").is_empty());
    }
}
