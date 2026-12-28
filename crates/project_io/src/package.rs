//! The project package: a ZIP archive.
//!
//! ```text
//! mimetype            "application/x-cadmium-project", stored uncompressed, first entry
//! project.json        the document; large data replaced by blob references
//! blobs/<sha256>      content-addressed data: strokes (CBOR), images, bakes, the mesh
//! ```
//!
//! A blob reference is `{ "$blob": "<sha256>", "codec": "cbor" | "bytes" }`:
//! * `cbor`: a JSON value encoded as CBOR (RFC 8949): every `strokes` array.
//! * `bytes`: raw bytes of a field the document stores as base64 (resource files, made UVs and baked map
//!   PNGs).
//!
//! The embedded mesh is listed under `"$package": { "mesh": { "main", "files": [{ "name",
//! "blob" }] } }`, and embedded bake sources (high polys, cages) under `"$package":
//! { "bake_sources": [{ "path", "main", "files" }] }`, keyed by the path the bake settings
//! store. Blob names are verified against their contents on load.

use crate::ProjectIoError;
use cadmium_document::base64_bytes;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Cursor, Read, Write};
use std::path::Path;

pub const MIMETYPE: &str = "application/x-cadmium-project";
/// The mimetypes of packages saved under the application's former name (Firefly).
const LEGACY_MIMETYPES: [&str; 1] = ["application/x-firefly-project"];
const DOCUMENT: &str = "project.json";
const BLOBS: &str = "blobs/";
/// Largest blob or document accepted when reading (guards against hostile archives).
const MAX_ENTRY: u64 = 8 << 30;
/// Of the document alone (what is large is in blobs). It takes many times its size once it is read.
const MAX_DOCUMENT: u64 = 256 << 20;

/// The source files of a mesh, carried inside the project.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshFiles {
    /// The file to import (one of `files`).
    pub main: String,
    /// Relative file names (the main file and what it references, such as an OBJ's material
    /// library or a glTF's buffers) with their bytes.
    pub files: Vec<(String, Vec<u8>)>,
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Whether bytes are already compressed (stored rather than deflated).
fn is_compressed(bytes: &[u8]) -> bool {
    const SIGNATURES: [&[u8]; 5] = [
        b"\x89PNG",
        b"\xff\xd8\xff",
        b"PK\x03\x04",
        b"\x1f\x8b",
        b"RIFF",
    ];
    SIGNATURES.iter().any(|s| bytes.starts_with(s))
}

#[derive(Default)]
struct Blobs(BTreeMap<String, Vec<u8>>);

impl Blobs {
    fn put(&mut self, bytes: Vec<u8>) -> String {
        let id = sha256(&bytes);
        self.0.entry(id.clone()).or_insert(bytes);
        id
    }
}

fn blob_ref(id: String, codec: &str) -> Value {
    json!({ "$blob": id, "codec": codec })
}

/// Replaces large values in `doc` with blob references.
fn extract(doc: &mut Value, blobs: &mut Blobs) -> Result<(), String> {
    fn strokes(v: &mut Value, blobs: &mut Blobs) -> Result<(), String> {
        match v {
            Value::Object(map) => {
                for (k, child) in map.iter_mut() {
                    if k == "strokes" && child.as_array().is_some_and(|a| !a.is_empty()) {
                        let mut bytes = Vec::new();
                        ciborium::into_writer(&*child, &mut bytes).map_err(|e| e.to_string())?;
                        *child = blob_ref(blobs.put(bytes), "cbor");
                    } else {
                        strokes(child, blobs)?;
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    strokes(item, blobs)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    let mut bytes_field = |v: &mut Value| -> Result<(), String> {
        if let Some(text) = v.as_str() {
            let bytes = base64_bytes::decode(text)?;
            *v = blob_ref(blobs.put(bytes), "bytes");
        }
        Ok(())
    };
    if let Some(resources) = doc.get_mut("resources").and_then(Value::as_array_mut) {
        for r in resources {
            if let Some(data) = r.get_mut("data") {
                bytes_field(data)?;
            }
        }
    }
    if let Some(sets) = doc.get_mut("texture_sets").and_then(Value::as_array_mut) {
        for set in sets {
            let turned = set.get_mut("baked").and_then(|b| b.get_mut("turned"));
            if let Some(png) = turned.and_then(|t| t.get_mut("png")) {
                bytes_field(png)?;
            }
            if let Some(maps) = set
                .get_mut("baked")
                .and_then(|b| b.get_mut("maps"))
                .and_then(Value::as_array_mut)
            {
                for m in maps {
                    if let Some(png) = m.get_mut("png") {
                        bytes_field(png)?;
                    }
                }
            }
        }
    }
    if let Some(objects) = doc
        .get_mut("uvs")
        .and_then(|u| u.get_mut("objects"))
        .and_then(Value::as_array_mut)
    {
        for o in objects {
            if let Some(corners) = o.get_mut("corners") {
                bytes_field(corners)?;
            }
        }
    }
    strokes(doc, blobs)
}

/// Replaces blob references in `doc` with their values.
fn restore(
    doc: &mut Value,
    read: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<(), String> {
    match doc {
        Value::Object(map) if map.contains_key("$blob") => {
            let id = map
                .get("$blob")
                .and_then(Value::as_str)
                .ok_or("a blob reference without a name")?
                .to_owned();
            let codec = map.get("codec").and_then(Value::as_str).unwrap_or("bytes");
            let bytes = read(&id)?;
            *doc = match codec {
                "cbor" => ciborium::from_reader(bytes.as_slice()).map_err(|e| e.to_string())?,
                "bytes" => Value::String(base64_bytes::encode(&bytes)),
                other => return Err(format!("unknown blob codec {other:?}")),
            };
            Ok(())
        }
        Value::Object(map) => {
            for child in map.values_mut() {
                restore(child, read)?;
            }
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                restore(item, read)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Writes a package: `doc` is the serialized project (with its `format` marker).
pub(crate) fn write(
    mut doc: Value,
    mesh: Option<&MeshFiles>,
    bake_sources: &BTreeMap<String, std::sync::Arc<MeshFiles>>,
) -> Result<Vec<u8>, String> {
    use zip::write::SimpleFileOptions;
    use zip::{CompressionMethod, DateTime, ZipWriter};

    let mut blobs = Blobs::default();
    extract(&mut doc, &mut blobs)?;
    let mut put_files = |m: &MeshFiles| -> Vec<Value> {
        m.files
            .iter()
            .map(|(name, bytes)| json!({ "name": name, "blob": blobs.put(bytes.clone()) }))
            .collect()
    };
    let mut package = serde_json::Map::new();
    if let Some(mesh) = mesh {
        let files = put_files(mesh);
        package.insert("mesh".into(), json!({ "main": mesh.main, "files": files }));
    }
    if !bake_sources.is_empty() {
        let sources: Vec<Value> = bake_sources
            .iter()
            .map(|(path, m)| json!({ "path": path, "main": m.main, "files": put_files(m) }))
            .collect();
        package.insert("bake_sources".into(), Value::Array(sources));
    }
    if !package.is_empty() {
        doc.as_object_mut()
            .ok_or("the document is not an object")?
            .insert("$package".into(), Value::Object(package));
    }

    // Fixed timestamps make identical projects produce identical files.
    let stored = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Stored)
        .last_modified_time(DateTime::default())
        .large_file(false);
    let deflated = stored
        .compression_method(CompressionMethod::Deflated)
        .compression_level(Some(6));
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    let e = |e: zip::result::ZipError| e.to_string();
    zip.start_file("mimetype", stored).map_err(e)?;
    zip.write_all(MIMETYPE.as_bytes())
        .map_err(|e| e.to_string())?;
    zip.start_file(DOCUMENT, deflated).map_err(e)?;
    serde_json::to_writer(&mut zip, &doc).map_err(|e| e.to_string())?;
    for (id, bytes) in &blobs.0 {
        let big = bytes.len() as u64 >= u32::MAX as u64;
        let options = if is_compressed(bytes) {
            stored
        } else {
            deflated
        }
        .large_file(big);
        zip.start_file(format!("{BLOBS}{id}"), options).map_err(e)?;
        zip.write_all(bytes).map_err(|e| e.to_string())?;
    }
    Ok(zip.finish().map_err(e)?.into_inner())
}

/// Whether `bytes` look like a package (a ZIP archive).
pub(crate) fn is_package(bytes: &[u8]) -> bool {
    bytes.starts_with(b"PK\x03\x04")
}

/// What a package carries besides the document.
pub(crate) type Carried = (
    Option<MeshFiles>,
    BTreeMap<String, std::sync::Arc<MeshFiles>>,
);

/// Reads a package: the document (blob references resolved, `format` marker kept), the
/// embedded mesh and the embedded bake sources.
pub(crate) fn read(bytes: &[u8], path: &Path) -> Result<(Value, Carried), ProjectIoError> {
    let corrupt = |detail: String| ProjectIoError::Corrupt {
        path: path.to_owned(),
        detail,
    };
    let mut zip = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| corrupt(e.to_string()))?;
    let entry = |zip: &mut zip::ZipArchive<Cursor<&[u8]>>, name: &str| -> Result<Vec<u8>, String> {
        let file = zip
            .by_name(name)
            .map_err(|_| format!("{name} is missing"))?;
        let most = if name == DOCUMENT {
            MAX_DOCUMENT
        } else {
            MAX_ENTRY
        };
        if file.size() > most {
            return Err(format!("{name} is implausibly large"));
        }
        // (The size is what the archive says: room is made for more as it is read.)
        let mut out = Vec::with_capacity(file.size().min(16 << 20) as usize);
        file.take(most + 1)
            .read_to_end(&mut out)
            .map_err(|e| format!("{name}: {e}"))?;
        if out.len() as u64 > most {
            return Err(format!("{name} is implausibly large"));
        }
        Ok(out)
    };
    let mimetype =
        entry(&mut zip, "mimetype").map_err(|_| ProjectIoError::NotAProject(path.to_owned()))?;
    let known = std::iter::once(MIMETYPE)
        .chain(LEGACY_MIMETYPES)
        .any(|m| m.as_bytes() == mimetype.as_slice());
    if !known {
        return Err(ProjectIoError::NotAProject(path.to_owned()));
    }
    let doc_bytes = entry(&mut zip, DOCUMENT).map_err(corrupt)?;
    let mut doc: Value = serde_json::from_slice(&doc_bytes).map_err(|e| corrupt(e.to_string()))?;
    let mut read_blob = |id: &str| -> Result<Vec<u8>, String> {
        let bytes = entry(&mut zip, &format!("{BLOBS}{id}"))?;
        if sha256(&bytes) != id {
            return Err(format!("blob {id} does not match its contents"));
        }
        Ok(bytes)
    };
    let package = doc
        .as_object_mut()
        .ok_or_else(|| ProjectIoError::NotAProject(path.to_owned()))?
        .remove("$package");
    let mut mesh_files = |m: &Value| -> Result<MeshFiles, ProjectIoError> {
        let main = m
            .get("main")
            .and_then(Value::as_str)
            .ok_or_else(|| corrupt("an embedded mesh has no main file".into()))?
            .to_owned();
        let mut files = Vec::new();
        for f in m
            .get("files")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let (Some(name), Some(id)) = (
                f.get("name").and_then(Value::as_str),
                f.get("blob").and_then(Value::as_str),
            ) else {
                return Err(corrupt("an embedded mesh file is incomplete".into()));
            };
            files.push((name.to_owned(), read_blob(id).map_err(corrupt)?));
        }
        Ok(MeshFiles { main, files })
    };
    let mesh = match package.as_ref().and_then(|p| p.get("mesh")) {
        Some(m) => Some(mesh_files(m)?),
        None => None,
    };
    let mut bake_sources = BTreeMap::new();
    for source in package
        .as_ref()
        .and_then(|p| p.get("bake_sources"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let key = source
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| corrupt("an embedded bake source has no path".into()))?;
        bake_sources.insert(key.to_owned(), std::sync::Arc::new(mesh_files(source)?));
    }
    restore(&mut doc, &mut read_blob).map_err(corrupt)?;
    Ok((doc, (mesh, bake_sources)))
}
