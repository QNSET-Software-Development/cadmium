//! What a plugin's own thread answers: files it may use, its settings, and JSON.

use crate::access::Access;
use crate::manifest::Permission;
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

/// The largest text file that is read, and the most numbers at once.
const MAX_TEXT: u64 = 64 << 20;
const MAX_NUMBERS: usize = 4_000_000;

/// The settings a plugin keeps, in its folder for data.
const SETTINGS: &str = "settings.json";

/// What a plugin's thread knows of the plugin.
#[derive(Debug, Clone, Default)]
pub struct Here {
    pub permissions: BTreeSet<Permission>,
    /// (Shared with the application, which adds to it what the user chooses.)
    pub access: Arc<Mutex<Access>>,
    /// Its settings, where no files are kept for plugins (a script, a test).
    pub memory: Arc<Mutex<Map<String, Value>>>,
}

/// How numbers are written in a binary file.
#[derive(Debug, Clone, Copy)]
struct Packing {
    kind: &'static str,
    size: usize,
    big_endian: bool,
}

impl Packing {
    fn of(params: &Value) -> Result<Packing, String> {
        const KINDS: [(&str, usize); 8] = [
            ("u8", 1),
            ("i8", 1),
            ("u16", 2),
            ("i16", 2),
            ("u32", 4),
            ("i32", 4),
            ("f32", 4),
            ("f64", 8),
        ];
        let kind = match params.get("type") {
            None | Some(Value::Null) => "u8",
            Some(v) => v.as_str().unwrap_or_default(),
        };
        let &(kind, size) = KINDS.iter().find(|(k, _)| *k == kind).ok_or_else(|| {
            let known: Vec<_> = KINDS.iter().map(|(k, _)| *k).collect();
            format!("\u{201c}type\u{201d} is one of {}", known.join(", "))
        })?;
        let big_endian = params.get("big_endian").and_then(Value::as_bool);
        Ok(Packing {
            kind,
            size,
            big_endian: big_endian.unwrap_or(false),
        })
    }

    fn unpack(self, bytes: &[u8]) -> f64 {
        let mut b = [0u8; 8];
        b[..bytes.len()].copy_from_slice(bytes);
        if self.big_endian {
            b[..bytes.len()].reverse();
        }
        let whole = u64::from_le_bytes(b);
        match self.kind {
            "i8" => f64::from(whole as u8 as i8),
            "i16" => f64::from(whole as u16 as i16),
            "i32" => f64::from(whole as u32 as i32),
            "f32" => f64::from(f32::from_bits(whole as u32)),
            "f64" => f64::from_bits(whole),
            _ => whole as f64,
        }
    }

    fn pack(self, v: f64, out: &mut Vec<u8>) {
        // (Whole numbers are rounded, and kept to what the type holds.)
        let r = v.round();
        let all = match self.kind {
            "u8" => u64::from(r as u8),
            "i8" => u64::from(r as i8 as u8),
            "u16" => u64::from(r as u16),
            "i16" => u64::from(r as i16 as u16),
            "u32" => u64::from(r as u32),
            "i32" => u64::from(r as i32 as u32),
            "f32" => u64::from((v as f32).to_bits()),
            _ => v.to_bits(),
        }
        .to_le_bytes();
        let from = out.len();
        out.extend_from_slice(&all[..self.size]);
        if self.big_endian {
            out[from..].reverse();
        }
    }
}

fn text<'a>(params: &'a Value, key: &str) -> Result<&'a str, String> {
    params
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("\u{201c}{key}\u{201d} is a text"))
}

impl Here {
    fn path(&self, params: &Value, write: bool) -> Result<PathBuf, String> {
        let path = text(params, "path")?;
        let access = self.access.lock().unwrap_or_else(PoisonError::into_inner);
        access.check(path, write)
    }

    fn data(&self) -> Result<PathBuf, String> {
        let access = self.access.lock().unwrap_or_else(PoisonError::into_inner);
        let folder = access
            .data
            .clone()
            .ok_or("this session keeps no files for plugins")?;
        std::fs::create_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        Ok(folder)
    }

    fn settings(&self) -> Map<String, Value> {
        let Ok(folder) = self.data() else {
            let memory = self.memory.lock().unwrap_or_else(PoisonError::into_inner);
            return memory.clone();
        };
        std::fs::read_to_string(folder.join(SETTINGS))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    }

    /// Answers function `name` of the API.
    pub fn answer(&self, name: &str, params: &Value) -> Result<Value, String> {
        let flag = |key: &str| params.get(key).and_then(Value::as_bool).unwrap_or(false);
        let writer = |path: &PathBuf| {
            std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .append(flag("append"))
                .truncate(!flag("append"))
                .open(path)
        };
        match name {
            "read_text" => {
                let path = self.path(params, false)?;
                let said = |e: std::io::Error| format!("{}: {e}", path.display());
                let size = std::fs::metadata(&path).map_err(said)?.len();
                if size > MAX_TEXT {
                    return Err(format!("{} is too large for a text", path.display()));
                }
                let text = std::fs::read_to_string(&path).map_err(said)?;
                Ok(json!(text.trim_start_matches('\u{feff}')))
            }
            "write_text" => {
                let (path, text) = (self.path(params, true)?, text(params, "text")?);
                writer(&path)
                    .and_then(|mut f| f.write_all(text.as_bytes()))
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                Ok(Value::Null)
            }
            "read_data" => {
                let (path, how) = (self.path(params, false)?, Packing::of(params)?);
                let said = |e: std::io::Error| format!("{}: {e}", path.display());
                let whole = |key: &str| match params.get(key) {
                    None | Some(Value::Null) => Ok(None),
                    Some(v) => v
                        .as_u64()
                        .map(Some)
                        .ok_or_else(|| format!("\u{201c}{key}\u{201d} is a whole number from 0")),
                };
                let mut file = std::fs::File::open(&path).map_err(said)?;
                let size = file.metadata().map_err(said)?.len();
                let offset = whole("offset")?.unwrap_or(0).min(size);
                let left = (size - offset) as usize;
                let group = (whole("group")?.unwrap_or(1) as usize).max(1);
                let one = group.saturating_mul(how.size);
                let stride = whole("stride")?.map_or(one, |s| s as usize);
                if stride < one {
                    return Err(
                        "\u{201c}stride\u{201d} is at least as long as a group of numbers".into(),
                    );
                }
                if group > MAX_NUMBERS || stride > 1 << 28 {
                    return Err(
                        "\u{201c}group\u{201d} or \u{201c}stride\u{201d} is too large".into(),
                    );
                }
                // (The last group need not have what comes after it.)
                let groups = if left < one {
                    0
                } else {
                    (left - one) / stride + 1
                };
                let there = match stride == one {
                    true => left / how.size,
                    false => groups * group,
                };
                let count = whole("count")?.map_or(there, |n| there.min(n as usize));
                if count > MAX_NUMBERS {
                    return Err(format!(
                        "{count} numbers are too many at once: read them in parts, with \u{201c}offset\u{201d} and \u{201c}count\u{201d} ({MAX_NUMBERS} at most)"
                    ));
                }
                file.seek(SeekFrom::Start(offset)).map_err(said)?;
                let mut file = std::io::BufReader::with_capacity(1 << 20, file);
                let mut out = Vec::with_capacity(count);
                let mut bytes = vec![0; one];
                let mut between = vec![0; stride - one];
                while out.len() < count {
                    let some = group.min(count - out.len()) * how.size;
                    file.read_exact(&mut bytes[..some]).map_err(said)?;
                    out.extend(
                        bytes[..some]
                            .chunks_exact(how.size)
                            .map(|b| number(how.unpack(b))),
                    );
                    if out.len() < count {
                        file.read_exact(&mut between).map_err(said)?;
                    }
                }
                Ok(Value::Array(out))
            }
            "write_data" => {
                let (path, how) = (self.path(params, true)?, Packing::of(params)?);
                let numbers = params.get("numbers").and_then(Value::as_array);
                let mut bytes = Vec::new();
                for v in numbers.ok_or("\u{201c}numbers\u{201d} is a list of numbers")? {
                    how.pack(
                        v.as_f64()
                            .ok_or("\u{201c}numbers\u{201d} is a list of numbers")?,
                        &mut bytes,
                    );
                }
                writer(&path)
                    .and_then(|mut f| f.write_all(&bytes))
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                Ok(Value::Null)
            }
            "list_folder" => {
                let path = self.path(params, false)?;
                let entries =
                    std::fs::read_dir(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                let mut out: Vec<(String, Value)> = entries
                    .flatten()
                    .map(|e| {
                        let name = e.file_name().to_string_lossy().into_owned();
                        let about = e.metadata().ok();
                        let what = json!({
                            "name": name,
                            "path": e.path().display().to_string(),
                            "folder": about.as_ref().is_some_and(|m| m.is_dir()),
                            "size": about.as_ref().map_or(0, |m| m.len()),
                        });
                        (name, what)
                    })
                    .collect();
                out.sort_by(|a, b| a.0.cmp(&b.0));
                Ok(out.into_iter().map(|(_, v)| v).collect())
            }
            "file_size" => {
                let path = self.path(params, false)?;
                let about = std::fs::metadata(&path);
                let about = about.map_err(|e| format!("{}: {e}", path.display()))?;
                Ok(json!(about.len()))
            }
            "data_folder" => Ok(json!(self.data()?.display().to_string())),
            "get_setting" => {
                let kept = self.settings().remove(text(params, "name")?);
                Ok(kept.unwrap_or_else(|| params.get("default").cloned().unwrap_or(Value::Null)))
            }
            "set_setting" => {
                let mut all = self.settings();
                let name = text(params, "name")?.to_owned();
                match params.get("value") {
                    None | Some(Value::Null) => all.remove(&name),
                    Some(v) => all.insert(name, v.clone()),
                };
                let Ok(folder) = self.data() else {
                    *self.memory.lock().unwrap_or_else(PoisonError::into_inner) = all;
                    return Ok(Value::Null);
                };
                let file = folder.join(SETTINGS);
                let part = file.with_extension("part");
                let text = serde_json::to_string_pretty(&all).map_err(|e| e.to_string())?;
                std::fs::write(&part, text)
                    .and_then(|()| std::fs::rename(&part, &file))
                    .map_err(|e| format!("{}: {e}", file.display()))?;
                Ok(Value::Null)
            }
            "parse_json" => {
                serde_json::from_str(text(params, "text")?).map_err(|e| format!("not JSON: {e}"))
            }
            "to_json" => {
                let value = params.get("value").unwrap_or(&Value::Null);
                match flag("pretty") {
                    true => serde_json::to_string_pretty(value),
                    false => serde_json::to_string(value),
                }
                .map(Value::String)
                .map_err(|e| e.to_string())
            }
            other => Err(format!("there is no function \u{201c}{other}\u{201d}")),
        }
    }
}

/// `v` as JSON: a whole number as one (commands tell 3 from 3.0). What is no number is nothing.
pub fn number(v: f64) -> Value {
    if v.fract() == 0.0 && v.abs() < 9e15 {
        json!(v as i64)
    } else {
        json!(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn here(root: &std::path::Path) -> Here {
        let access = Access {
            own: root.join("own"),
            data: Some(root.join("data")),
            ..Default::default()
        };
        std::fs::create_dir_all(root.join("own")).expect("dir");
        Here {
            permissions: BTreeSet::new(),
            access: Arc::new(Mutex::new(access)),
            memory: Default::default(),
        }
    }

    #[test]
    fn texts_numbers_and_settings_are_kept() {
        let root = tempfile::tempdir().expect("dir");
        let h = here(root.path());
        let folder = h.answer("data_folder", &Value::Null).expect("folder");
        let at = |name: &str| format!("{}/{name}", folder.as_str().expect("text"));
        for (append, wanted) in [(false, "one"), (true, "oneone")] {
            let p = json!({ "path": at("a.txt"), "text": "one", "append": append });
            h.answer("write_text", &p).expect("written");
            assert_eq!(h.answer("read_text", &p).expect("read"), json!(wanted));
        }
        for kind in ["i8", "i16", "i32", "f32", "f64"] {
            for big_endian in [false, true] {
                let mut p = json!({
                    "path": at("a.bin"), "type": kind, "big_endian": big_endian,
                    "numbers": [1, -2, 100],
                });
                h.answer("write_data", &p).expect("written");
                assert_eq!(
                    h.answer("read_data", &p).expect("read"),
                    json!([1, -2, 100])
                );
                p["offset"] = json!(Packing::of(&p).expect("how").size);
                p["count"] = json!(1);
                assert_eq!(h.answer("read_data", &p).expect("read"), json!([-2]));
            }
        }
        // (Kept to what the type holds.)
        let p = json!({ "path": at("b.bin"), "numbers": [-4, 300, 1.6] });
        h.answer("write_data", &p).expect("written");
        assert_eq!(h.answer("read_data", &p).expect("read"), json!([0, 255, 2]));
        // Records: two numbers, and two bytes that are left out.
        let bytes: Vec<u8> = (0..14).collect();
        std::fs::write(at("c.bin"), &bytes).expect("written");
        let records = |more: Value| {
            let mut p = json!({ "path": at("c.bin"), "offset": 1, "group": 2, "stride": 4 });
            p.as_object_mut()
                .expect("dict")
                .extend(more.as_object().expect("dict").clone());
            h.answer("read_data", &p).expect("read")
        };
        assert_eq!(records(json!({})), json!([1, 2, 5, 6, 9, 10]));
        assert_eq!(records(json!({ "count": 3 })), json!([1, 2, 5]));
        assert_eq!(records(json!({ "offset": 14 })), json!([]));
        let size = h.answer("file_size", &json!({ "path": at("c.bin") }));
        assert_eq!(size, Ok(json!(14)));
        std::fs::remove_file(at("c.bin")).expect("gone");
        let names: Vec<_> = h
            .answer("list_folder", &json!({ "path": folder }))
            .expect("list")
            .as_array()
            .expect("list")
            .iter()
            .map(|e| e["name"].clone())
            .collect();
        assert_eq!(names, ["a.bin", "a.txt", "b.bin"]);
        let kept = json!({ "name": "size", "value": [1, 2], "default": 7 });
        assert_eq!(h.answer("get_setting", &kept).expect("default"), json!(7));
        h.answer("set_setting", &kept).expect("kept");
        assert_eq!(h.answer("get_setting", &kept).expect("kept"), json!([1, 2]));
        h.answer("set_setting", &json!({ "name": "size" }))
            .expect("gone");
        assert_eq!(h.answer("get_setting", &kept).expect("default"), json!(7));
    }

    #[test]
    fn what_is_not_allowed_is_refused() {
        let root = tempfile::tempdir().expect("dir");
        let h = here(root.path());
        std::fs::write(root.path().join("secret.txt"), "x").expect("file");
        let path = root.path().join("secret.txt").display().to_string();
        for (name, p) in [
            ("read_text", json!({ "path": path })),
            ("read_data", json!({ "path": path })),
            ("write_text", json!({ "path": path, "text": "" })),
            (
                "list_folder",
                json!({ "path": root.path().display().to_string() }),
            ),
        ] {
            assert!(
                h.answer(name, &p).expect_err("refused").contains("may not"),
                "{name}"
            );
        }
        assert_eq!(std::fs::read_to_string(path).expect("there"), "x");
    }
}
