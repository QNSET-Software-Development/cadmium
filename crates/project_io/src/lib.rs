//! Project files on disk.
//!
//! A project is a ZIP package (see [`package`]): the
//! document as JSON plus content-addressed blobs for strokes, images, bakes and the embedded
//! mesh. Single-JSON projects written by earlier versions (schemas 1 to 5) still load, and are
//! written as packages from then on. Saves are atomic, and every write is read back and compared
//! before it replaces the previous file.

pub mod package;

pub use package::{MIMETYPE, MeshFiles};

use cadmium_document::{DocError, Project, SCHEMA_VERSION};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

pub const FORMAT_MARKER: &str = "cadmium-project";
pub const FILE_EXTENSION: &str = "cdproj";
/// Projects saved under the application's former names (Firefly, and before it Dragonfly)
/// open as usual; they are saved with the current marker.
pub const LEGACY_FILE_EXTENSIONS: [&str; 2] = ["ffproj", "dfproj"];
const LEGACY_FORMAT_MARKERS: [&str; 2] = ["firefly-project", "dragonfly-project"];

/// Whether `path` names a project file (by extension, current or legacy).
pub fn is_project_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        e.eq_ignore_ascii_case(FILE_EXTENSION)
            || LEGACY_FILE_EXTENSIONS
                .iter()
                .any(|l| e.eq_ignore_ascii_case(l))
    })
}

#[derive(Debug, Error)]
pub enum ProjectIoError {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{0}: not a project file")]
    NotAProject(PathBuf),
    #[error(
        "{path}: written by a newer version (schema {found}, this build supports up to {SCHEMA_VERSION}); update the application to open it"
    )]
    FutureVersion { path: PathBuf, found: u32 },
    #[error("{path}: the file is damaged or incomplete ({detail})")]
    Corrupt { path: PathBuf, detail: String },
    #[error("project is invalid: {0}")]
    Invalid(#[from] DocError),
    #[error("internal error: serialized project did not round-trip; nothing was written")]
    RoundTrip,
}

#[derive(Serialize)]
struct Envelope<'a> {
    format: &'static str,
    #[serde(flatten)]
    project: &'a Project,
}

fn io_err(path: &Path) -> impl FnOnce(std::io::Error) -> ProjectIoError + '_ {
    move |source| ProjectIoError::Io {
        path: path.to_owned(),
        source,
    }
}

/// How a loaded project was stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoredAs {
    Package,
    /// A single-JSON file from an earlier version (saved as a package next time).
    LegacyJson,
}

/// A project read from disk, with its embedded mesh and bake sources (if any).
#[derive(Debug, Clone, PartialEq)]
pub struct Loaded {
    pub project: Project,
    pub mesh: Option<MeshFiles>,
    /// High-poly and cage meshes carried in the project, by the path the bake settings store.
    pub bake_sources: BTreeMap<String, std::sync::Arc<MeshFiles>>,
    pub stored_as: StoredAs,
    /// The version of the format it was stored in (the project itself is of the latest).
    pub schema: u32,
}

/// The package bytes for `project` (with `mesh` embedded), verified to read back identically.
pub fn to_bytes(project: &Project, mesh: Option<&MeshFiles>) -> Result<Vec<u8>, ProjectIoError> {
    to_bytes_with(project, mesh, &BTreeMap::new())
}

/// [`to_bytes`] that also carries bake sources (high polys and cages, by the path the bake
/// settings store).
pub fn to_bytes_with(
    project: &Project,
    mesh: Option<&MeshFiles>,
    bake_sources: &BTreeMap<String, std::sync::Arc<MeshFiles>>,
) -> Result<Vec<u8>, ProjectIoError> {
    project.validate()?;
    let doc = serde_json::to_value(Envelope {
        format: FORMAT_MARKER,
        project,
    })
    .map_err(|e| ProjectIoError::Corrupt {
        path: PathBuf::new(),
        detail: e.to_string(),
    })?;
    let bytes =
        package::write(doc, mesh, bake_sources).map_err(|detail| ProjectIoError::Corrupt {
            path: PathBuf::new(),
            detail,
        })?;
    // Never write something we could not read back identically.
    match from_bytes(&bytes, Path::new("<new project>")) {
        Ok(back)
            if &back.project == project
                && back.mesh.as_ref() == mesh
                && &back.bake_sources == bake_sources =>
        {
            Ok(bytes)
        }
        _ => Err(ProjectIoError::RoundTrip),
    }
}

/// Saves atomically: the previous file at `path` stays intact unless the new one was completely
/// written and flushed.
pub fn save(
    project: &Project,
    mesh: Option<&MeshFiles>,
    path: &Path,
) -> Result<(), ProjectIoError> {
    save_with(project, mesh, &BTreeMap::new(), path)
}

/// [`save`] that also carries bake sources (see [`to_bytes_with`]).
pub fn save_with(
    project: &Project,
    mesh: Option<&MeshFiles>,
    bake_sources: &BTreeMap<String, std::sync::Arc<MeshFiles>>,
    path: &Path,
) -> Result<(), ProjectIoError> {
    let bytes = to_bytes_with(project, mesh, bake_sources)?;
    write_atomic(&bytes, path)
}

/// Writes `bytes` to `path` through a temporary file that replaces it only once complete.
pub fn write_atomic(bytes: &[u8], path: &Path) -> Result<(), ProjectIoError> {
    let mut tmp_name = path.file_name().unwrap_or_default().to_os_string();
    tmp_name.push(".tmp");
    let tmp = path.with_file_name(tmp_name);
    let write = || -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()
    };
    if let Err(e) = write() {
        // Only our own temporary file is removed; the existing project is untouched.
        let _ = std::fs::remove_file(&tmp);
        return Err(io_err(path)(e));
    }
    std::fs::rename(&tmp, path).map_err(io_err(path))
}

pub fn load(path: &Path) -> Result<Loaded, ProjectIoError> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|mut f| f.read_to_end(&mut bytes))
        .map_err(io_err(path))?;
    from_bytes(&bytes, path)
}

/// Reads a project from memory (a package, or a legacy single-JSON file). `path` names it in
/// errors.
pub fn from_bytes(bytes: &[u8], path: &Path) -> Result<Loaded, ProjectIoError> {
    if package::is_package(bytes) {
        let (doc, (mesh, bake_sources)) = package::read(bytes, path)?;
        let (project, schema) = parse_value(doc, path)?;
        return Ok(Loaded {
            project,
            schema,
            mesh,
            bake_sources,
            stored_as: StoredAs::Package,
        });
    }
    let doc: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| ProjectIoError::Corrupt {
            path: path.to_owned(),
            detail: e.to_string(),
        })?;
    let (project, schema) = parse_value(doc, path)?;
    Ok(Loaded {
        project,
        schema,
        mesh: None,
        bake_sources: BTreeMap::new(),
        stored_as: StoredAs::LegacyJson,
    })
}

/// The project in `value`, and the version of the format it was in.
fn parse_value(
    mut value: serde_json::Value,
    path: &Path,
) -> Result<(Project, u32), ProjectIoError> {
    let corrupt = |e: serde_json::Error| ProjectIoError::Corrupt {
        path: path.to_owned(),
        detail: e.to_string(),
    };
    let obj = value
        .as_object_mut()
        .ok_or_else(|| ProjectIoError::NotAProject(path.to_owned()))?;
    let marker = obj
        .remove("format")
        .and_then(|f| f.as_str().map(str::to_owned));
    if !marker
        .as_deref()
        .is_some_and(|m| m == FORMAT_MARKER || LEGACY_FORMAT_MARKERS.contains(&m))
    {
        return Err(ProjectIoError::NotAProject(path.to_owned()));
    }
    let version = obj
        .get("schema_version")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| ProjectIoError::Corrupt {
            path: path.to_owned(),
            detail: "missing schema_version".into(),
        })?;
    let version = u32::try_from(version).unwrap_or(u32::MAX);
    if version > SCHEMA_VERSION {
        return Err(ProjectIoError::FutureVersion {
            path: path.to_owned(),
            found: version,
        });
    }
    migrate(&mut value, version);
    let project: Project = serde_json::from_value(value).map_err(corrupt)?;
    project.validate()?;
    Ok((project, version))
}

/// Upgrades an older document in place to [`SCHEMA_VERSION`]. Each schema bump adds a step here
/// and a frozen example of the old format under `crates/project_io/tests/fixtures/`.
fn migrate(value: &mut serde_json::Value, from: u32) {
    debug_assert!(from <= SCHEMA_VERSION);
    let mut version = from;
    if version == 1 {
        // v1 -> v2 added groups, masks, more blend modes and bake settings. All new fields have
        // defaults and v1 data is a valid subset, so only the version number changes.
        version = 2;
    }
    if version == 2 {
        // v2 -> v3 added embedded resources and brush shape/dynamics/symmetry settings, all
        // defaulted, so v2 data is a valid subset.
        version = 3;
    }
    if version == 3 {
        // v3 -> v4 added painting tools (smudge, clone, blur), stroke cameras, projection,
        // stencils, polygon fill, image resources and the height-to-normal settings, all
        // defaulted, so v3 data is a valid subset.
        version = 4;
    }
    if version == 4 {
        // v4 -> v5 added high-poly bake settings and stored bakes, all defaulted, so v4 data is
        // a valid subset.
        version = 5;
    }
    if version == 5 {
        // v5 -> v6 added the mesh embedding choice (default: embed). The package container is
        // independent of the schema version.
        version = 6;
    }
    if version == 6 {
        // v6 -> v7 added filter layers and anchors to the stack's result (anchors default to
        // reading paint), so v6 data is a valid subset.
        version = 7;
    }
    if version == 7 {
        // v7 -> v8 added the opacity and bent-normal mesh maps; bake settings default to baking
        // them and stored bakes without them read as neutral, so v7 data is a valid subset.
        version = 8;
    }
    if version == 8 {
        // v8 -> v9 added the choice to fold a mesh's UVs into the 0-1 square (default: not
        // folded, as every earlier project's mesh was read), so v8 data is a valid subset.
        version = 9;
    }
    if version == 9 {
        // v9 -> v10 added paths and quick masks: a stroke may carry the path it follows and the
        // mask it was painted through, and a layer may be a guide (none of them by default), so
        // v9 data is a valid subset.
        version = 10;
    }
    if version == 10 {
        // v10 -> v11 added the bake's skew map: a guide layer of its own kind (none by
        // default), its settings (with defaults) and what identifies the map a stored bake
        // was made with (none), so v10 data is a valid subset.
        version = 11;
    }
    if version == 11 {
        // v11 -> v12 added richer brushes (several shapes, grain, variation, tapered ends, more
        // built-in alphas) and sizes, opacities and handles of path points. All are off unless
        // named, so v11 data is a valid subset, and its strokes paint as they did (the
        // painting crate's `frozen` test).
        version = 12;
    }
    if version == 12 {
        // v12 -> v13 added pictures to fill layers and masks (none unless named), so v12 data is
        // a valid subset.
        version = 13;
    }
    if version == 13 {
        // v13 -> v14 added saved cameras, hidden parts, and what was hidden when a stroke was
        // painted (nothing unless named), so v13 data is a valid subset.
        version = 14;
    }
    if version == 14 {
        // v14 -> v15 added linked copies of layers, layers limited to parts of the model, opacity
        // and blending per channel, locks and colour labels (none of them unless named), so v14
        // data is a valid subset.
        version = 15;
    }
    if version == 15 {
        // v15 -> v16 added fills cut out by a picture, warped pictures, and paths filled or painted
        // as ribbons (none of them unless named), so v15 data is a valid subset.
        version = 16;
    }
    if version == 16 {
        // v16 -> v17 added UVs made for the mesh (none unless named: the file's are used) and the
        // length of its unit (a metre unless named), so v16 data is a valid subset.
        version = 17;
    }
    if version == 17 {
        // v17 -> v18 added the files images are from (none known) and lets textures be other than
        // square, which v17 data never is. Relief from height counts per tile since then: who
        // knows the UDIM tiles brings its strength over (`Loaded::schema` tells).
        version = 18;
    }
    if version == 18 {
        // v18 -> v19 added OpenPBR's channels and the settings of a Texture Set's surface (none and
        // the usual ones unless named), so v18 data is a valid subset.
        version = 19;
    }
    if version == 19 {
        // v19 -> v20 added procedural graphs, custom channels and tiled materials (none unless
        // named), so v19 data is a valid subset.
        version = 20;
    }
    if version == 20 {
        // v20 -> v21 added blend modes of colours, and groups that are blended. A group could be
        // given a mode before, which did nothing: it goes on doing nothing.
        let sets = value.get_mut("texture_sets").and_then(|s| s.as_array_mut());
        for set in sets.into_iter().flatten() {
            if let Some(layers) = set.get_mut("layers") {
                pass_groups_through(layers);
            }
        }
        version = 21;
    }
    if let Some(obj) = value.as_object_mut() {
        obj.insert("schema_version".into(), version.into());
    }
}

/// Takes the blend modes of the groups in `layers` away.
fn pass_groups_through(layers: &mut serde_json::Value) {
    for layer in layers.as_array_mut().into_iter().flatten() {
        let content = layer.get_mut("content");
        let Some(children) = content.and_then(|c| c.get_mut("children")) else {
            continue;
        };
        pass_groups_through(children);
        let Some(layer) = layer.as_object_mut() else {
            continue;
        };
        layer.insert("blend".into(), "normal".into());
        if let Some(channels) = layer.get_mut("channels").and_then(|c| c.as_object_mut()) {
            for mix in channels.values_mut().filter_map(|m| m.as_object_mut()) {
                mix.remove("blend");
            }
        }
    }
}

/// Hex SHA-256 of a file's contents.
pub fn hash_file(path: &Path) -> Result<String, ProjectIoError> {
    let mut f = std::fs::File::open(path).map_err(io_err(path))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = f.read(&mut buf).map_err(io_err(path))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Resolves a mesh path stored in a project relative to the project file's directory.
pub fn resolve_relative(project_path: &Path, stored: &Path) -> PathBuf {
    if stored.is_absolute() {
        stored.to_owned()
    } else {
        project_path.parent().unwrap_or(Path::new(".")).join(stored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadmium_document::{LayerContent, MeshSource};

    fn project() -> Project {
        Project::new(
            MeshSource {
                path: "mesh.glb".into(),
                sha256: String::new(),
                uv_set: 0,
                embed: true,
                fold_uvs: false,
                cut_uvs: false,
            },
            ["a".to_owned()],
            ["M".to_owned()],
            [256, 256],
        )
    }

    #[test]
    fn save_load_round_trip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("p.cdproj");
        let p = project();
        save(&p, None, &path).expect("save");
        let back = load(&path).expect("load");
        assert_eq!(back.project, p);
        assert_eq!(back.stored_as, StoredAs::Package);
        assert!(!dir.path().join("p.cdproj.tmp").exists());
    }

    /// What is switched off in a brush can have settings of its own: a project with such a stroke
    /// was refused, as it did not read back as it was.
    #[test]
    fn strokes_with_a_grain_that_is_off_are_saved() {
        use cadmium_painting::{BrushAlpha, BrushParams, BuiltinAlpha, Grain, Stroke, Tool};
        let mut p = project();
        for (texture, scale, depth) in [
            (BrushAlpha::Round, 12.5, 0.8),
            (BrushAlpha::Round, 4.0, 0.1),
            (BrushAlpha::Builtin(BuiltinAlpha::Star), 4.0, 0.0),
        ] {
            let brush = BrushParams {
                grain: Grain {
                    texture,
                    scale,
                    depth,
                },
                ..Default::default()
            };
            assert!(brush.grain.is_off());
            let stroke = Stroke {
                tool: Tool::Paint,
                brush,
                values: Default::default(),
                seed: 1,
                samples: Vec::new(),
                view: None,
                options: Default::default(),
            };
            let LayerContent::Paint { strokes } = &mut p.texture_sets[0].layers[0].content else {
                panic!("a paint layer");
            };
            strokes.push(stroke);
        }
        let bytes = to_bytes(&p, None).expect("saved");
        let back = from_bytes(&bytes, Path::new("p")).expect("read");
        assert_eq!(back.project, p);
    }

    #[test]
    fn current_and_legacy_extensions_are_projects() {
        assert!(is_project_path(Path::new("a/b.cdproj")));
        assert!(is_project_path(Path::new("firefly.ffproj")));
        assert!(is_project_path(Path::new("old.DFPROJ")));
        assert!(!is_project_path(Path::new("mesh.glb")));
        assert!(!is_project_path(Path::new("cdproj")));
    }

    #[test]
    fn future_versions_are_rejected_with_a_clear_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("future.cdproj");
        std::fs::write(
            &path,
            format!(
                r#"{{"format":"{FORMAT_MARKER}","schema_version":{}}}"#,
                SCHEMA_VERSION + 1
            ),
        )
        .expect("write");
        assert!(matches!(
            load(&path),
            Err(ProjectIoError::FutureVersion { .. })
        ));
    }

    #[test]
    fn truncated_and_foreign_files_are_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("p.cdproj");
        save(&project(), None, &path).expect("save");
        let full = std::fs::read(&path).expect("read");
        std::fs::write(&path, &full[..full.len() / 2]).expect("truncate");
        assert!(matches!(load(&path), Err(ProjectIoError::Corrupt { .. })));
        std::fs::write(&path, br#"{"hello":"world"}"#).expect("write");
        assert!(matches!(load(&path), Err(ProjectIoError::NotAProject(_))));
    }

    #[test]
    fn failed_save_preserves_previous_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("p.cdproj");
        let good = project();
        save(&good, None, &path).expect("save");
        // An invalid project must be refused before anything touches the disk.
        let mut bad = good.clone();
        bad.texture_sets[0].resolution = [0, 0];
        assert!(save(&bad, None, &path).is_err());
        assert_eq!(load(&path).expect("load").project, good);
    }

    #[test]
    fn hash_is_stable() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("f.bin");
        std::fs::write(&path, b"abc").expect("write");
        assert_eq!(
            hash_file(&path).expect("hash"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
