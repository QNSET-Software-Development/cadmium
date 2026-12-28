//! Scene importers. Each importer produces a [`Scene`] in the crate's canonical conventions
//! (glTF-style UV origin, right-handed, +Y up).

use crate::scene::{MeshObject, Scene, SceneCamera, SourceFormat, SourceInfo};
use glam::{Mat4, Vec2, Vec3};
use std::collections::HashSet;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ImportError {
    #[error(
        "unsupported file type `{0}`; supported: .gltf, .glb, .fbx, .obj, .usd, .usda, .usdc, .usdz, .abc"
    )]
    UnsupportedFormat(String),
    #[error("could not read the Alembic file: {0}")]
    Alembic(String),
    #[error("could not read FBX: {0}")]
    Fbx(String),
    #[error("could not read USD: {0}")]
    Usd(String),
    #[error("could not read glTF: {0}")]
    Gltf(#[from] gltf::Error),
    #[error("could not read OBJ: {0}")]
    Obj(#[from] tobj::LoadError),
    #[error("the file is damaged: {0}")]
    Damaged(String),
    #[error("the file contains no triangle geometry")]
    NoGeometry,
    #[error("it needs \u{201c}{0}\u{201d}, which is on another computer: copy that file beside it")]
    Elsewhere(String),
}

/// Imports a scene, choosing the importer from the file extension.
pub fn import(path: &Path) -> Result<Scene, ImportError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mut scene = match ext.as_str() {
        "gltf" | "glb" => import_gltf(path)?,
        "obj" => import_obj(path)?,
        "fbx" => import_fbx(path)?,
        "usd" | "usda" | "usdc" | "usdz" => crate::usd::import_usd(path)?,
        "abc" => crate::alembic::import_alembic(path)?,
        _ => return Err(ImportError::UnsupportedFormat(ext)),
    };
    if scene.triangle_count() == 0 {
        return Err(ImportError::NoGeometry);
    }
    scene.objects.iter_mut().try_for_each(make_sound)?;
    // Materials a file lists but no face uses would each be an empty Texture Set.
    let unused = scene.drop_unused_materials();
    if !unused.is_empty() {
        log::info!(
            "{}: left out {} no face uses: {}",
            path.display(),
            crate::words::counted(unused.len(), "material"),
            unused.join(", ")
        );
    }
    Ok(scene)
}

/// Everything after the import counts on there being as much of everything as there are vertices.
fn make_sound(o: &mut MeshObject) -> Result<(), ImportError> {
    let count = o.positions.len();
    if o.triangles.iter().flatten().any(|&i| i as usize >= count) {
        let what = format!(
            "\u{201c}{}\u{201d} has faces with corners that are not there",
            o.name
        );
        return Err(ImportError::Damaged(what));
    }
    if o.normals.len() != count {
        log::warn!(
            "{}: its normals do not fit its points and are made anew",
            o.path
        );
        o.normals = vec![Vec3::ZERO; count];
        o.generate_smooth_normals();
    }
    let whole = o.uv_sets.iter().take_while(|set| set.len() == count);
    let whole = whole.count();
    if whole < o.uv_sets.len() {
        log::warn!("{}: UVs that do not fit its points are left out", o.path);
        o.uv_sets.truncate(whole);
    }
    if !o.colors.is_empty() && o.colors.len() != count {
        o.colors.clear();
    }
    Ok(())
}

/// The files an import of `path` reads: the file itself, then (relative to its folder) a glTF's
/// external buffers, an OBJ's material libraries or the layers a USD stage composes. Projects embed these so the mesh travels
/// with them. Referenced files that do not exist are left out (the import reports them).
pub fn source_files(path: &Path) -> Vec<std::path::PathBuf> {
    let mut out = vec![path.to_owned()];
    let dir = path.parent().unwrap_or(Path::new("."));
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mut push = |name: &str| {
        let name = name.trim();
        // Only plain relative names inside the mesh's folder tree.
        let rel = Path::new(name);
        if name.is_empty()
            || name.contains(':')
            || rel.is_absolute()
            || rel
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return;
        }
        let p = dir.join(rel);
        if p.is_file() && !out.contains(&p) {
            out.push(p);
        }
    };
    match ext.as_str() {
        "gltf" => {
            if let Ok(gltf) = gltf::Gltf::open(path) {
                for buffer in gltf.buffers() {
                    if let gltf::buffer::Source::Uri(uri) = buffer.source()
                        && !uri.starts_with("data:")
                    {
                        push(&percent_decode(uri));
                    }
                }
            }
        }
        "obj" => {
            if let Ok(text) = std::fs::read_to_string(path) {
                for line in text.lines() {
                    if let Some(rest) = line.trim_start().strip_prefix("mtllib") {
                        push(rest);
                    }
                }
            }
        }
        "usd" | "usda" | "usdc" => {
            let base = dir.canonicalize().unwrap_or_else(|_| dir.to_owned());
            for layer in crate::usd::layer_files(path) {
                let layer = layer.canonicalize().unwrap_or(layer);
                if let Ok(rel) = layer.strip_prefix(&base) {
                    push(&rel.to_string_lossy());
                }
            }
        }
        _ => {}
    }
    out
}

/// The files the model at `path` names that are read with it, as their names are taken: a glTF's
/// buffers, an OBJ's material libraries. (Nothing is looked for: they may not be there. Of a USD stage
/// they are the layers there are.)
pub fn named_files(path: &Path) -> Vec<std::path::PathBuf> {
    let dir = path.parent().unwrap_or(Path::new("."));
    let ext = path.extension().and_then(|e| e.to_str());
    match ext.unwrap_or_default().to_ascii_lowercase().as_str() {
        "gltf" | "glb" => gltf::Gltf::open(path)
            .map(|g| buffer_files(&g.document, dir))
            .unwrap_or_default(),
        "obj" => std::fs::read(path)
            .map(|bytes| {
                String::from_utf8_lossy(&bytes)
                    .lines()
                    .filter_map(|l| l.trim_start().strip_prefix("mtllib"))
                    .map(|name| dir.join(name.trim()))
                    .collect()
            })
            .unwrap_or_default(),
        "usd" | "usda" | "usdc" | "usdz" => crate::usd::layer_files(path),
        _ => Vec::new(),
    }
}

/// The files of a glTF's buffers, their names taken as its reader takes them.
fn buffer_files(document: &gltf::Document, dir: &Path) -> Vec<std::path::PathBuf> {
    let uris = document.buffers().filter_map(|b| match b.source() {
        gltf::buffer::Source::Uri(uri) if !uri.starts_with("data:") => Some(uri),
        _ => None,
    });
    uris.map(|uri| {
        let file = uri
            .strip_prefix("file://")
            .or_else(|| uri.strip_prefix("file:"));
        match file {
            Some(file) => file.into(),
            None => dir.join(percent_decode(uri)),
        }
    })
    .collect()
}

/// Decodes `%XX` escapes in a URI path.
fn percent_decode(uri: &str) -> String {
    String::from_utf8_lossy(&percent_bytes(uri)).into_owned()
}

fn percent_bytes(uri: &str) -> Vec<u8> {
    let bytes = uri.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && bytes[i + 1].is_ascii_hexdigit()
            && bytes[i + 2].is_ascii_hexdigit()
            && let Ok(v) = u8::from_str_radix(&uri[i + 1..i + 3], 16)
        {
            out.push(v);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    out
}

/// What the glTF reader does not check, and stops the program over: file names that are no text,
/// indices that are no whole numbers, nodes that hold themselves, and counts nothing stands behind.
fn check_gltf(document: &gltf::Document) -> Result<(), ImportError> {
    let damaged = |what: &str| Err(ImportError::Damaged(what.into()));
    for b in document.buffers() {
        if let gltf::buffer::Source::Uri(uri) = b.source()
            && !uri.starts_with("data:")
            && String::from_utf8(percent_bytes(uri)).is_err()
        {
            return damaged("the name of a file it needs cannot be read");
        }
    }
    // (Without data of its own an accessor is zeros, as many as it says.)
    const MOST: usize = 100_000_000;
    if document
        .accessors()
        .any(|a| a.view().is_none() && a.count() > MOST)
    {
        return damaged("it says to have more points than there can be");
    }
    use gltf::accessor::{DataType, Dimensions};
    for i in document
        .meshes()
        .flat_map(|m| m.primitives())
        .filter_map(|p| p.indices())
    {
        let whole = matches!(i.data_type(), DataType::U8 | DataType::U16 | DataType::U32);
        if !whole || i.dimensions() != Dimensions::Scalar {
            return damaged("the corners of its faces are not numbered");
        }
    }
    // The nodes are trees: each has one parent at most.
    let mut held = HashSet::new();
    let mut children = document.nodes().flat_map(|n| n.children());
    if children.any(|c| !held.insert(c.index())) {
        return damaged("a part of the model belongs to two others");
    }
    Ok(())
}

/// Makes identity paths unique by appending `~N` to repeats.
pub(crate) fn unique_path(used: &mut HashSet<String>, base: String) -> String {
    if used.insert(base.clone()) {
        return base;
    }
    (2..)
        .map(|n| format!("{base}~{n}"))
        .find(|p| used.insert(p.clone()))
        .unwrap_or(base)
}

pub fn import_gltf(path: &Path) -> Result<Scene, ImportError> {
    let gltf::Gltf { document, blob } = gltf::Gltf::open(path)?;
    let dir = path.parent().unwrap_or(Path::new("."));
    if let Some(file) = buffer_files(&document, dir)
        .into_iter()
        .find(|f| cadmium_paths::leads_elsewhere(f, dir))
    {
        return Err(ImportError::Elsewhere(file.display().to_string()));
    }
    check_gltf(&document)?;
    // Only buffers are loaded; embedded images are resources handled elsewhere.
    let buffers = gltf::import_buffers(&document, path.parent(), blob)?;

    let mut scene = Scene {
        source: Some(SourceInfo {
            path: path.to_owned(),
            format: SourceFormat::Gltf,
        }),
        // (The format's own rule.)
        unit: Some(1.0),
        ..Default::default()
    };
    let mut used_paths = HashSet::new();

    let Some(root) = document
        .default_scene()
        .or_else(|| document.scenes().next())
    else {
        return Ok(scene);
    };
    let mut stack: Vec<(gltf::Node, Mat4, String)> = root
        .nodes()
        .map(|n| (n, Mat4::IDENTITY, String::new()))
        .collect();
    let mut met = HashSet::new();
    while let Some((node, parent, parent_path)) = stack.pop() {
        // (With one parent each, only a ring of nodes that the scene starts in comes round.)
        if !met.insert(node.index()) {
            return Err(ImportError::Damaged(
                "a part of the model holds itself".into(),
            ));
        }
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        let name = node
            .name()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("node{}", node.index()));
        let node_path = if parent_path.is_empty() {
            name.clone()
        } else {
            format!("{parent_path}/{name}")
        };

        if let Some(camera) = node.camera() {
            let (fov_y, ortho_height) = match camera.projection() {
                gltf::camera::Projection::Perspective(p) => (p.yfov(), None),
                gltf::camera::Projection::Orthographic(o) => (0.0, Some(2.0 * o.ymag())),
            };
            scene.cameras.push(SceneCamera {
                name: name.clone(),
                world_from_camera: world,
                fov_y,
                ortho_height,
            });
        }
        if let Some(mesh) = node.mesh() {
            let mut object = MeshObject {
                name: mesh
                    .name()
                    .map(str::to_owned)
                    .unwrap_or_else(|| name.clone()),
                path: unique_path(&mut used_paths, format!("{node_path}#mesh")),
                world_from_object: world,
                positions: Vec::new(),
                normals: Vec::new(),
                uv_sets: Vec::new(),
                triangles: Vec::new(),
                triangle_material: Vec::new(),
                triangle_face: Vec::new(),
                colors: Vec::new(),
            };
            let mut missing_normals = false;
            let mut uv_set_count = usize::MAX;
            let mut uv_sets: Vec<Vec<Vec2>> = Vec::new();
            let mut colors: Vec<glam::Vec4> = Vec::new();
            let mut has_colors = false;

            for prim in mesh.primitives() {
                if prim.mode() != gltf::mesh::Mode::Triangles {
                    log::warn!(
                        "{}: skipping non-triangle primitive ({:?})",
                        object.path,
                        prim.mode()
                    );
                    continue;
                }
                let reader = prim.reader(|b| buffers.get(b.index()).map(|d| &d.0[..]));
                let Some(positions) = reader.read_positions() else {
                    continue;
                };
                let base = object.positions.len() as u32;
                object.positions.extend(positions.map(Vec3::from));
                let count = object.positions.len() - base as usize;

                match reader.read_normals() {
                    Some(n) => object.normals.extend(n.map(Vec3::from)),
                    None => {
                        missing_normals = true;
                        object
                            .normals
                            .extend(std::iter::repeat_n(Vec3::ZERO, count));
                    }
                }

                match reader.read_colors(0) {
                    Some(c) => {
                        if !has_colors {
                            // Earlier primitives had none: pad them white.
                            colors.resize(base as usize, glam::Vec4::ONE);
                            has_colors = true;
                        }
                        colors.extend(c.into_rgba_f32().map(glam::Vec4::from));
                    }
                    None if has_colors => {
                        colors.extend(std::iter::repeat_n(glam::Vec4::ONE, count));
                    }
                    None => {}
                }

                let mut prim_sets = 0;
                while let Some(tc) = reader.read_tex_coords(prim_sets as u32) {
                    if uv_sets.len() <= prim_sets {
                        // Pad a newly discovered set for vertices of earlier primitives.
                        uv_sets.push(vec![Vec2::ZERO; base as usize]);
                    }
                    uv_sets[prim_sets].extend(tc.into_f32().map(Vec2::from));
                    prim_sets += 1;
                }
                uv_set_count = uv_set_count.min(prim_sets);
                for set in uv_sets.iter_mut().skip(prim_sets) {
                    set.resize(object.positions.len(), Vec2::ZERO);
                }

                let material = prim.material();
                let material_name = match (material.name(), material.index()) {
                    (Some(n), _) => n.to_owned(),
                    (None, Some(i)) => format!("material{i}"),
                    (None, None) => "default".to_owned(),
                };
                let slot = scene.material_slot(&material_name);

                let indices: Vec<u32> = match reader.read_indices() {
                    Some(i) => i.into_u32().collect(),
                    None => (0..count as u32).collect(),
                };
                for tri in indices.chunks_exact(3) {
                    object
                        .triangles
                        .push([tri[0] + base, tri[1] + base, tri[2] + base]);
                    object.triangle_material.push(slot);
                }
            }

            if !object.triangles.is_empty() {
                uv_sets.truncate(if uv_set_count == usize::MAX {
                    0
                } else {
                    uv_set_count
                });
                object.uv_sets = uv_sets;
                object.colors = colors;
                if missing_normals {
                    object.generate_smooth_normals();
                }
                scene.objects.push(object);
            }
        }
        for child in node.children() {
            stack.push((child, world, node_path.clone()));
        }
    }
    // Traversal order is a stack; sort for deterministic, readable ordering.
    scene.objects.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(scene)
}

/// The name `mtllib` gives the library of every material name an OBJ file uses (no file can
/// have it).
const USEMTL_LIBRARY: &str = "<usemtl names>";

/// The material names an OBJ file's `usemtl` lines use, in order of first use.
fn usemtl_names(obj: &str) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for line in obj.lines() {
        if line.split_whitespace().next() != Some("usemtl") {
            continue;
        }
        // (As tobj reads the name: everything after the first space.)
        let name = line.split_once(' ').unwrap_or_default().1.trim();
        if !name.is_empty() && !names.iter().any(|n| n == name) {
            names.push(name.to_owned());
        }
    }
    names
}

/// Imports an OBJ file. Every `usemtl` name is a material (a Texture Set), whether or not a
/// material library defines it: a model whose `.mtl` file was not sent along keeps its
/// materials apart instead of having them merged into one.
pub fn import_obj(path: &Path) -> Result<Scene, ImportError> {
    import_obj_with(path, true)
}

/// [`import_obj`] as it was before `usemtl` names counted without their library: faces whose
/// material no loaded library defines are all in one material, "default". Projects saved from
/// such an import name their Texture Sets that way, and are opened with it.
pub fn import_obj_library_materials(path: &Path) -> Result<Scene, ImportError> {
    import_obj_with(path, false)
}

fn import_obj_with(path: &Path, usemtl: bool) -> Result<Scene, ImportError> {
    // Polygons are triangulated here so each triangle remembers its face (and concave ones are
    // not cut into a fan, which lies across what is not theirs).
    let options = tobj::LoadOptions {
        triangulate: false,
        single_index: true,
        ..Default::default()
    };
    let bytes = std::fs::read(path).map_err(|_| tobj::LoadError::OpenFileFailed)?;
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes);
    let dir = path.parent().unwrap_or(Path::new(".")).to_owned();
    let names = if usemtl {
        usemtl_names(&String::from_utf8_lossy(bytes))
    } else {
        Vec::new()
    };
    // The names the file uses come first, as a library of their own; the file's libraries
    // then define them (or do not, when they are missing).
    let mut text = Vec::with_capacity(bytes.len() + 32);
    if !names.is_empty() {
        text.extend_from_slice(format!("mtllib {USEMTL_LIBRARY}\n").as_bytes());
    }
    text.extend_from_slice(bytes);
    let library = |file: &Path| -> tobj::MTLLoadResult {
        if file == Path::new(USEMTL_LIBRARY) {
            let materials = names
                .iter()
                .map(|n| tobj::Material {
                    name: n.clone(),
                    ..Default::default()
                })
                .collect();
            let mut by_name: std::collections::HashMap<String, usize, _> = Default::default();
            for (i, n) in names.iter().enumerate() {
                by_name.insert(n.clone(), i);
            }
            return Ok((materials, by_name));
        }
        let library = dir.join(file);
        // (One on another computer is as good as missing: it is not looked for.)
        let loaded = if cadmium_paths::leads_elsewhere(&library, &dir) {
            Err(tobj::LoadError::OpenFileFailed)
        } else {
            tobj::load_mtl(library)
        };
        match loaded {
            // The names are known without it.
            Err(e) if usemtl => {
                log::warn!(
                    "{}: material library {} not loaded ({e})",
                    path.display(),
                    file.display()
                );
                Ok(Default::default())
            }
            other => other,
        }
    };
    let (models, materials) = tobj::load_obj_buf(&mut text.as_slice(), &options, library)?;
    let materials = materials.unwrap_or_else(|e| {
        log::warn!(
            "{}: material library not loaded ({e}); materials are named by index",
            path.display()
        );
        Vec::new()
    });

    let mut scene = Scene {
        source: Some(SourceInfo {
            path: path.to_owned(),
            format: SourceFormat::Obj,
        }),
        ..Default::default()
    };
    let mut used_paths = HashSet::new();
    for model in models {
        let m = &model.mesh;
        if m.indices.is_empty() {
            continue;
        }
        let material_name = match m.material_id {
            Some(id) => materials
                .get(id)
                .map(|mat| mat.name.clone())
                .unwrap_or_else(|| format!("material{id}")),
            None => "default".to_owned(),
        };
        let slot = scene.material_slot(&material_name);
        let positions: Vec<Vec3> = m
            .positions
            .chunks_exact(3)
            .map(|p| Vec3::new(p[0], p[1], p[2]))
            .collect();
        let normals: Vec<Vec3> = m
            .normals
            .chunks_exact(3)
            .map(|n| Vec3::new(n[0], n[1], n[2]))
            .collect();
        // OBJ uses a bottom-left UV origin; flip to the canonical top-left origin.
        let uvs: Vec<Vec2> = m
            .texcoords
            .chunks_exact(2)
            .map(|t| Vec2::new(t[0], 1.0 - t[1]))
            .collect();
        let mut triangles: Vec<[u32; 3]> = Vec::new();
        let mut triangle_face = Vec::new();
        if m.face_arities.is_empty() {
            for (face, t) in m.indices.chunks_exact(3).enumerate() {
                triangles.push([t[0], t[1], t[2]]);
                triangle_face.push(face as u32);
            }
        } else {
            let mut start = 0usize;
            for (face, &n) in m.face_arities.iter().enumerate() {
                let f = &m.indices[start..start + n as usize];
                let corners: Vec<Vec3> = f
                    .iter()
                    .map(|&i| positions.get(i as usize).copied().unwrap_or_default())
                    .collect();
                for t in crate::polygon::triangulate(&corners) {
                    triangles.push(t.map(|k| f[k as usize]));
                    triangle_face.push(face as u32);
                }
                start += n as usize;
            }
        }
        let name = if model.name.is_empty() {
            "object".to_owned()
        } else {
            model.name.clone()
        };
        let mut object = MeshObject {
            name: name.clone(),
            path: unique_path(&mut used_paths, name),
            world_from_object: Mat4::IDENTITY,
            uv_sets: if uvs.len() == positions.len() {
                vec![uvs]
            } else {
                Vec::new()
            },
            triangle_material: vec![slot; triangles.len()],
            triangle_face,
            colors: if m.vertex_color.len() == m.positions.len() {
                m.vertex_color
                    .chunks_exact(3)
                    .map(|c| glam::Vec4::new(c[0], c[1], c[2], 1.0))
                    .collect()
            } else {
                Vec::new()
            },
            normals: Vec::new(),
            positions,
            triangles,
        };
        if normals.len() == object.positions.len() {
            object.normals = normals;
        } else {
            object.generate_smooth_normals();
        }
        scene.objects.push(object);
    }
    Ok(scene)
}

/// Imports an FBX file (binary or ASCII, any version ufbx reads) as a right-handed, +Y-up
/// scene in the file's units. Each mesh instance becomes an object; polygons are triangulated
/// (each triangle remembers its polygon) and materials become slots by name.
pub fn import_fbx(path: &Path) -> Result<Scene, ImportError> {
    let opts = ufbx::LoadOpts {
        target_axes: ufbx::CoordinateAxes::right_handed_y_up(),
        // (Cameras look along their -Z, as in the other formats.)
        target_camera_axes: ufbx::CoordinateAxes::right_handed_y_up(),
        generate_missing_normals: true,
        ..Default::default()
    };
    let fbx = ufbx::load_file(&path.to_string_lossy(), opts)
        .map_err(|e| ImportError::Fbx(e.description.to_string()))?;
    let mut scene = Scene {
        source: Some(SourceInfo {
            path: path.to_owned(),
            format: SourceFormat::Fbx,
        }),
        unit: Some(fbx.settings.unit_meters).filter(|u| *u > 0.0 && u.is_finite()),
        ..Default::default()
    };
    let mut used_paths = HashSet::new();
    for node in fbx.nodes.iter() {
        if let Some(camera) = node.camera.as_ref() {
            let flat = camera.projection_mode == ufbx::ProjectionMode::Orthographic;
            scene.cameras.push(SceneCamera {
                name: node.element.name.to_string(),
                world_from_camera: fbx_matrix(&node.node_to_world),
                fov_y: (camera.field_of_view_deg.y as f32).to_radians(),
                ortho_height: flat.then_some(camera.orthographic_size.y as f32),
            });
        }
        let Some(mesh) = node.mesh.as_ref() else {
            continue;
        };
        // Material slots of the node's materials (by name), and of faces without one. (Not the
        // mesh's: they are those of the first of the nodes that share it.)
        let slots: Vec<u32> = node
            .materials
            .iter()
            .map(|m| scene.material_slot(&m.element.name))
            .collect();
        let default_slot = || "default".to_owned();
        let mut object = MeshObject {
            name: node.element.name.to_string(),
            path: String::new(),
            world_from_object: fbx_matrix(&node.geometry_to_world),
            positions: Vec::new(),
            normals: Vec::new(),
            uv_sets: Vec::new(),
            triangles: Vec::new(),
            triangle_material: Vec::new(),
            triangle_face: Vec::new(),
            colors: Vec::new(),
        };
        if object.name.is_empty() {
            object.name = "object".into();
        }
        object.path = unique_path(&mut used_paths, object.name.clone());
        // One vertex per distinct (position, normal, UV, colour) corner.
        let mut corners: std::collections::HashMap<[u32; 4], u32> = Default::default();
        let mut uvs = Vec::new();
        let (has_uv, has_color) = (mesh.vertex_uv.exists, mesh.vertex_color.exists);
        let mut vertex_of = |object: &mut MeshObject, i: usize| -> u32 {
            let key = [
                mesh.vertex_position.indices[i],
                mesh.vertex_normal.indices[i],
                if has_uv { mesh.vertex_uv.indices[i] } else { 0 },
                if has_color {
                    mesh.vertex_color.indices[i]
                } else {
                    0
                },
            ];
            *corners.entry(key).or_insert_with(|| {
                let p = mesh.vertex_position.values[key[0] as usize];
                let n = mesh.vertex_normal.values[key[1] as usize];
                object
                    .positions
                    .push(Vec3::new(p.x as f32, p.y as f32, p.z as f32));
                object
                    .normals
                    .push(Vec3::new(n.x as f32, n.y as f32, n.z as f32));
                if has_uv {
                    let t = mesh.vertex_uv.values[key[2] as usize];
                    // FBX uses a bottom-left UV origin; flip to the canonical top-left one.
                    uvs.push(Vec2::new(t.x as f32, 1.0 - t.y as f32));
                }
                if has_color {
                    let c = mesh.vertex_color.values[key[3] as usize];
                    object.colors.push(glam::Vec4::new(
                        c.x as f32, c.y as f32, c.z as f32, c.w as f32,
                    ));
                }
                (object.positions.len() - 1) as u32
            })
        };
        let mut tri_indices = Vec::new();
        for (f, face) in mesh.faces.iter().enumerate() {
            let n = ufbx::triangulate_face_vec(&mut tri_indices, mesh, *face);
            let slot = match mesh
                .face_material
                .get(f)
                .and_then(|&m| slots.get(m as usize))
            {
                Some(&s) => s,
                None => scene.material_slot(&default_slot()),
            };
            for t in tri_indices.chunks_exact(3).take(n as usize) {
                let tri = [t[0], t[1], t[2]].map(|i| vertex_of(&mut object, i as usize));
                object.triangles.push(tri);
                object.triangle_material.push(slot);
                object.triangle_face.push(f as u32);
            }
        }
        if object.triangles.is_empty() {
            continue;
        }
        if has_uv {
            object.uv_sets.push(uvs);
        }
        if object.normals.iter().any(|n| n.length_squared() < 1e-12) {
            object.generate_smooth_normals();
        }
        scene.objects.push(object);
    }
    Ok(scene)
}

/// An FBX (ufbx) affine matrix as a glam one.
fn fbx_matrix(m: &ufbx::Matrix) -> Mat4 {
    let c = |x: f64, y: f64, z: f64, w: f32| glam::Vec4::new(x as f32, y as f32, z as f32, w);
    Mat4::from_cols(
        c(m.m00, m.m10, m.m20, 0.0),
        c(m.m01, m.m11, m.m21, 0.0),
        c(m.m02, m.m12, m.m22, 0.0),
        c(m.m03, m.m13, m.m23, 1.0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn obj_import_flips_v_and_splits_materials() {
        let dir = tempfile::tempdir().expect("tempdir");
        let obj = dir.path().join("quad.obj");
        let mtl = dir.path().join("quad.mtl");
        std::fs::write(&mtl, "newmtl Red\nKd 1 0 0\nnewmtl Blue\nKd 0 0 1\n").expect("write mtl");
        let mut f = std::fs::File::create(&obj).expect("create obj");
        writeln!(
            f,
            "mtllib quad.mtl\no Quad\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl Red\nf 1/1 2/2 3/3\nusemtl Blue\nf 1/1 3/3 4/4"
        )
        .expect("write obj");
        drop(f);

        let scene = import(&obj).expect("import");
        let names: Vec<&str> = scene.materials.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["Red", "Blue"]);
        let first = &scene.objects[0];
        // Vertex at OBJ v = 0 ends up at canonical v = 1.
        let idx = first
            .positions
            .iter()
            .position(|p| *p == Vec3::ZERO)
            .expect("origin vertex");
        assert_eq!(first.uv_sets[0][idx], Vec2::new(0.0, 1.0));
        assert!(first.normals.iter().all(|n| (n.z - 1.0).abs() < 1e-5));
    }

    /// Files the glTF reader would stop the program over, or never finish.
    #[test]
    fn damaged_gltf_files_are_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("a.gltf");
        // Three points and three indices (0, 1 and `last`), and what else is asked for.
        let written = |last: u16,
                       index_type: u32,
                       normals: usize,
                       nodes: &str,
                       uri: Option<&str>| {
            let mut bytes = Vec::new();
            for v in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
                bytes.extend(v.to_le_bytes());
            }
            for i in [0u16, 1, last, 0, 0, 0] {
                bytes.extend(i.to_le_bytes());
            }
            let uri = uri.map(str::to_owned).unwrap_or_else(|| {
                format!("data:application/octet-stream;base64,{}", base64(&bytes))
            });
            let text = format!(
                r#"{{"asset": {{"version": "2.0"}}, "scene": 0, "scenes": [{{"nodes": [0]}}],
  "nodes": {nodes},
  "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0, "NORMAL": 1}}, "indices": 2}}]}}],
  "buffers": [{{"byteLength": 48, "uri": "{uri}"}}],
  "bufferViews": [{{"buffer": 0, "byteLength": 36}}, {{"buffer": 0, "byteOffset": 36, "byteLength": 12}}],
  "accessors": [
    {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]}},
    {{"bufferView": 0, "componentType": 5126, "count": {normals}, "type": "VEC3"}},
    {{"bufferView": 1, "componentType": {index_type}, "count": 3, "type": "SCALAR"}}
  ]}}"#
            );
            std::fs::write(&path, text).expect("written");
            import(&path)
        };
        let one = r#"[{"mesh": 0}]"#;
        assert_eq!(
            written(2, 5123, 3, one, None)
                .expect("sound")
                .triangle_count(),
            1
        );
        // Normals that are too few are made anew.
        let scene = written(2, 5123, 1, one, None).expect("mended");
        assert_eq!(scene.objects[0].normals.len(), 3);
        assert!(scene.objects[0].normals.iter().all(|n| n.z > 0.99));
        for (what, scene) in [
            (
                "a corner past the last point",
                written(7, 5123, 3, one, None),
            ),
            ("indices with fractions", written(2, 5126, 3, one, None)),
            (
                "a node in itself",
                written(2, 5123, 3, r#"[{"mesh": 0, "children": [0]}]"#, None),
            ),
            (
                "a node of two parents",
                written(
                    2,
                    5123,
                    3,
                    r#"[{"children": [1, 2]}, {"children": [2]}, {"mesh": 0}]"#,
                    None,
                ),
            ),
            (
                "a name that is no text",
                written(2, 5123, 3, one, Some("caf%E9.bin")),
            ),
        ] {
            assert!(
                matches!(scene, Err(ImportError::Damaged(_))),
                "{what}: {scene:?}"
            );
        }
    }

    /// A model from somewhere does not have another computer asked for its files.
    #[cfg(windows)]
    #[test]
    fn files_on_other_computers_are_not_looked_for() {
        let dir = tempfile::tempdir().expect("tempdir");
        let far = "//127.0.0.1/none/x";
        let obj = dir.path().join("a.obj");
        let text = format!("mtllib {far}.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nusemtl Red\nf 1 2 3\n");
        std::fs::write(&obj, text).expect("written");
        assert_eq!(import(&obj).expect("import").materials[0].name, "Red");
        assert_eq!(named_files(&obj), [Path::new("//127.0.0.1/none/x.mtl")]);
        assert_eq!(source_files(&obj), [obj]);
        let gltf = dir.path().join("a.gltf");
        for uri in [far, "%2F%2F127.0.0.1/none/x", "file:////127.0.0.1/none/x"] {
            let text = format!(
                r#"{{"asset": {{"version": "2.0"}}, "buffers": [{{"byteLength": 4, "uri": "{uri}"}}]}}"#
            );
            std::fs::write(&gltf, text).expect("written");
            let e = import(&gltf).expect_err("refused");
            assert!(matches!(e, ImportError::Elsewhere(_)), "{uri}: {e}");
        }
    }

    /// A model sent without its `.mtl` file keeps its materials apart by their `usemtl` names.
    #[test]
    fn obj_materials_are_named_without_their_library() {
        let dir = tempfile::tempdir().expect("tempdir");
        let faces = "o Quad\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl Body Paint\nf 1/1 2/2 3/3\nusemtl Glass\nf 1/1 3/3 4/4\n";
        let material_names = |scene: &Scene| -> Vec<String> {
            scene.materials.iter().map(|m| m.name.clone()).collect()
        };
        // No library named, and a library that is not there.
        for (file, head) in [("bare.obj", ""), ("lost.obj", "mtllib lost.mtl\n")] {
            let obj = dir.path().join(file);
            std::fs::write(&obj, format!("{head}{faces}")).expect("write obj");
            let scene = import(&obj).expect("import");
            assert_eq!(material_names(&scene), ["Body Paint", "Glass"], "{file}");
            let slots: Vec<u32> = scene
                .objects
                .iter()
                .flat_map(|o| o.triangle_material.iter().copied())
                .collect();
            assert_eq!(slots, [0, 1], "{file}: one triangle of each");
            // As it used to be read: one material for everything.
            let old = import_obj_library_materials(&obj).expect("import");
            assert_eq!(material_names(&old), ["default"], "{file}");
        }
        // A library that defines only some of the names, and one more that is unused.
        let obj = dir.path().join("partial.obj");
        std::fs::write(
            dir.path().join("partial.mtl"),
            "newmtl Glass\nKd 0 0 1\nnewmtl Spare\nKd 1 1 1\n",
        )
        .expect("write mtl");
        std::fs::write(&obj, format!("mtllib partial.mtl\n{faces}")).expect("write obj");
        let scene = import(&obj).expect("import");
        assert_eq!(material_names(&scene), ["Body Paint", "Glass"]);
        let old = import_obj_library_materials(&obj).expect("import");
        assert_eq!(material_names(&old), ["default", "Glass"]);
        assert_eq!(
            usemtl_names("  usemtl A\nusemtl\nusemtl B \nusemtl A"),
            ["usemtl A", "B", "A"]
        );
    }

    /// UDIM tiles count from the bottom-left in the file's own (v up) convention: a quad at
    /// u 1-2, v 1-2 in an OBJ is tile 1012, and lands in its atlas cell.
    #[test]
    fn obj_udim_tiles_follow_the_files_convention() {
        let dir = tempfile::tempdir().expect("tempdir");
        let obj = dir.path().join("udim.obj");
        std::fs::write(
            &obj,
            "o Two
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 2 0 0
v 2 1 0
vt 0.1 0.1
vt 0.9 0.1
vt 0.9 0.9
vt 0.1 0.9
vt 1.1 1.1
vt 1.9 1.1
vt 1.9 1.9
vt 1.1 1.9
f 1/1 2/2 3/3
f 1/1 3/3 4/4
f 2/5 5/6 6/7
f 2/5 6/7 3/8
",
        )
        .expect("write obj");
        let scene = import(&obj).expect("import");
        let surface = crate::SurfaceMesh::from_scene(&scene, 0).expect("uv");
        assert_eq!(surface.triangle_tile, [1001, 1001, 1012, 1012]);
        let layout = surface.udim_layout(0).expect("udim");
        assert_eq!(layout.tiles, [1001, 1012]);
        // The 1012 quad's lower-left UV corner (file u 1.1, v 1.1) maps near the bottom-left of
        // the second cell.
        let uv = surface.triangle_uvs(2)[0];
        assert!(
            (uv.x - 0.55).abs() < 1e-5 && (uv.y - 0.9).abs() < 1e-5,
            "{uv}"
        );
    }

    #[test]
    fn obj_vertex_colours_are_imported() {
        let dir = tempfile::tempdir().expect("tempdir");
        let obj = dir.path().join("coloured.obj");
        std::fs::write(
            &obj,
            "o Tri
v 0 0 0 1 0 0
v 1 0 0 0 1 0
v 0 1 0 0 0 1
f 1 2 3
",
        )
        .expect("write obj");
        let scene = import(&obj).expect("import");
        let o = &scene.objects[0];
        assert_eq!(o.colors.len(), 3);
        let red = o
            .positions
            .iter()
            .position(|p| *p == Vec3::ZERO)
            .expect("origin");
        assert_eq!(o.colors[red], glam::Vec4::new(1.0, 0.0, 0.0, 1.0));
    }

    #[test]
    fn source_files_include_material_libraries() {
        let dir = tempfile::tempdir().expect("tempdir");
        let obj = dir.path().join("part.obj");
        std::fs::write(
            dir.path().join("part.mtl"),
            "newmtl A
",
        )
        .expect("mtl");
        std::fs::write(
            &obj,
            "mtllib part.mtl
mtllib ../outside.mtl
mtllib missing.mtl
v 0 0 0
",
        )
        .expect("obj");
        let files = source_files(&obj);
        assert_eq!(files, vec![obj.clone(), dir.path().join("part.mtl")]);
        assert_eq!(percent_decode("a%20b.bin"), "a b.bin");
    }

    fn base64(data: &[u8]) -> String {
        const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut s = String::new();
        for c in data.chunks(3) {
            let n = (c[0] as u32) << 16
                | (*c.get(1).unwrap_or(&0) as u32) << 8
                | *c.get(2).unwrap_or(&0) as u32;
            for k in 0..4 {
                s.push(if k <= c.len() {
                    T[(n >> (18 - 6 * k) & 63) as usize] as char
                } else {
                    '='
                });
            }
        }
        s
    }

    #[test]
    fn gltf_import_applies_hierarchy_and_splits_primitives_by_material() {
        // One mesh, two primitives sharing one vertex buffer, under a translated parent node.
        let positions: [[f32; 3]; 4] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let uvs: [[f32; 2]; 4] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let mut bytes = Vec::new();
        positions
            .iter()
            .flatten()
            .for_each(|f| bytes.extend(f.to_le_bytes()));
        uvs.iter()
            .flatten()
            .for_each(|f| bytes.extend(f.to_le_bytes()));
        for i in [0u16, 1, 2, 0, 2, 3] {
            bytes.extend(i.to_le_bytes());
        }
        let json = format!(
            r#"{{
  "asset": {{"version": "2.0"}},
  "scene": 0,
  "scenes": [{{"nodes": [0]}}],
  "nodes": [{{"name": "Root", "translation": [10, 0, 0], "children": [1]}}, {{"name": "Panel", "mesh": 0}}],
  "materials": [{{"name": "Metal"}}, {{"name": "Paint"}}],
  "meshes": [{{"name": "PanelMesh", "primitives": [
    {{"attributes": {{"POSITION": 0, "TEXCOORD_0": 1}}, "indices": 2, "material": 0}},
    {{"attributes": {{"POSITION": 0, "TEXCOORD_0": 1}}, "indices": 3, "material": 1}}
  ]}}],
  "buffers": [{{"byteLength": {len}, "uri": "data:application/octet-stream;base64,{b64}"}}],
  "bufferViews": [
    {{"buffer": 0, "byteOffset": 0, "byteLength": 48}},
    {{"buffer": 0, "byteOffset": 48, "byteLength": 32}},
    {{"buffer": 0, "byteOffset": 80, "byteLength": 12}}
  ],
  "accessors": [
    {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]}},
    {{"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"}},
    {{"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"}},
    {{"bufferView": 2, "byteOffset": 6, "componentType": 5123, "count": 3, "type": "SCALAR"}}
  ]
}}"#,
            len = bytes.len(),
            b64 = base64(&bytes)
        );
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("panel.gltf");
        std::fs::write(&path, json).expect("write gltf");

        let scene = import(&path).expect("import");
        assert_eq!(scene.objects.len(), 1);
        let object = &scene.objects[0];
        assert_eq!(object.path, "Root/Panel#mesh");
        assert_eq!(object.triangle_material, [0, 1]);
        assert_eq!(
            scene
                .materials
                .iter()
                .map(|m| m.name.as_str())
                .collect::<Vec<_>>(),
            ["Metal", "Paint"]
        );
        assert_eq!(
            object.world_from_object.transform_point3(Vec3::ZERO),
            Vec3::new(10.0, 0.0, 0.0)
        );
        // Normals were absent and must have been generated facing +Z.
        assert!(object.normals.iter().all(|n| (n.z - 1.0).abs() < 1e-5));
        assert_eq!(object.uv_sets.len(), 1);
    }

    /// A minimal ASCII FBX 7.4 file: one quad with normals, UVs and a material, under a node
    /// translated 2 up.
    const QUAD_FBX: &str = r#"; FBX 7.4.0 project file
FBXHeaderExtension:  {
	FBXHeaderVersion: 1003
	FBXVersion: 7400
}
GlobalSettings:  {
	Version: 1000
	Properties70:  {
		P: "UpAxis", "int", "Integer", "",1
		P: "UpAxisSign", "int", "Integer", "",1
		P: "FrontAxis", "int", "Integer", "",2
		P: "FrontAxisSign", "int", "Integer", "",1
		P: "CoordAxis", "int", "Integer", "",0
		P: "CoordAxisSign", "int", "Integer", "",1
		P: "UnitScaleFactor", "double", "Number", "",1
	}
}
Objects:  {
	Geometry: 1000, "Geometry::Quad", "Mesh" {
		Vertices: *12 {
			a: -1,0,1,1,0,1,1,0,-1,-1,0,-1
		}
		PolygonVertexIndex: *4 {
			a: 0,1,2,-4
		}
		GeometryVersion: 124
		LayerElementNormal: 0 {
			Version: 101
			Name: ""
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "Direct"
			Normals: *12 {
				a: 0,1,0,0,1,0,0,1,0,0,1,0
			}
		}
		LayerElementUV: 0 {
			Version: 101
			Name: "UVMap"
			MappingInformationType: "ByPolygonVertex"
			ReferenceInformationType: "IndexToDirect"
			UV: *8 {
				a: 0,0,1,0,1,1,0,1
			}
			UVIndex: *4 {
				a: 0,1,2,3
			}
		}
		LayerElementMaterial: 0 {
			Version: 101
			Name: ""
			MappingInformationType: "AllSame"
			ReferenceInformationType: "IndexToDirect"
			Materials: *1 {
				a: 0
			}
		}
		Layer: 0 {
			Version: 100
			LayerElement:  {
				Type: "LayerElementNormal"
				TypedIndex: 0
			}
			LayerElement:  {
				Type: "LayerElementUV"
				TypedIndex: 0
			}
			LayerElement:  {
				Type: "LayerElementMaterial"
				TypedIndex: 0
			}
		}
	}
	Model: 2000, "Model::Panel", "Mesh" {
		Version: 232
		Properties70:  {
			P: "Lcl Translation", "Lcl Translation", "", "A",0,2,0
		}
	}
	NodeAttribute: 4000, "NodeAttribute::Lens", "Camera" {
		Properties70:  {
			P: "ApertureMode", "enum", "", "",2
			P: "FieldOfView", "FieldOfView", "", "A",40
			P: "AspectWidth", "double", "Number", "",1
			P: "AspectHeight", "double", "Number", "",1
		}
		TypeFlags: "Camera"
		GeometryVersion: 124
	}
	Model: 4001, "Model::Shot", "Camera" {
		Version: 232
		Properties70:  {
			P: "Lcl Translation", "Lcl Translation", "", "A",0,2,5
		}
	}
	Material: 3000, "Material::Painted", "" {
		Version: 102
		ShadingModel: "phong"
	}
}
Connections:  {
	C: "OO",2000,0
	C: "OO",1000,2000
	C: "OO",3000,2000
	C: "OO",4001,0
	C: "OO",4000,4001
}
"#;

    #[test]
    fn fbx_import_triangulates_flips_v_and_keeps_names_and_transforms() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("panel.fbx");
        std::fs::write(&path, QUAD_FBX).expect("fbx");
        let scene = import(&path).expect("import");
        assert_eq!(
            scene.source.as_ref().map(|s| s.format),
            Some(SourceFormat::Fbx)
        );
        assert_eq!(scene.objects.len(), 1);
        assert_eq!(scene.materials.len(), 1);
        assert_eq!(scene.materials[0].name, "Painted");
        let o = &scene.objects[0];
        assert_eq!(o.name, "Panel");
        // One quad: two triangles of polygon 0, four shared corners.
        assert_eq!(o.triangles.len(), 2);
        assert_eq!(o.triangle_face, vec![0, 0]);
        assert_eq!(o.positions.len(), 4);
        assert!(o.normals.iter().all(|n| (*n - Vec3::Y).length() < 1e-5));
        // The camera: with FBX's axes one that is not turned looks along +X.
        assert_eq!(scene.cameras.len(), 1);
        let camera = &scene.cameras[0];
        assert_eq!(camera.name, "Shot");
        let m = camera.world_from_camera;
        assert!((m.transform_point3(Vec3::ZERO) - Vec3::new(0.0, 2.0, 5.0)).length() < 1e-4);
        let (forward, up) = (m.transform_vector3(-Vec3::Z), m.transform_vector3(Vec3::Y));
        assert!((forward - Vec3::X).length() < 1e-4, "{forward}");
        assert!((up - Vec3::Y).length() < 1e-4, "{up}");
        assert!(
            (camera.fov_y.to_degrees() - 40.0).abs() < 0.1,
            "{}",
            camera.fov_y
        );
        assert!(camera.ortho_height.is_none());
        // The node's translation is the object's transform.
        let world = o.world_from_object.transform_point3(o.positions[0]);
        assert!((world.y - 2.0).abs() < 1e-5, "{world}");
        // V is flipped to the top-left origin: the corner at UV (0, 0) is now (0, 1).
        let uv = &o.uv_sets[0];
        let corner = o
            .positions
            .iter()
            .position(|p| (*p - Vec3::new(-1.0, 0.0, 1.0)).length() < 1e-5)
            .expect("corner");
        assert!(
            (uv[corner] - Vec2::new(0.0, 1.0)).length() < 1e-5,
            "{}",
            uv[corner]
        );
        // Faces up (+Y), counter-clockwise from above.
        let [a, b, c] = o.triangles[0].map(|i| o.positions[i as usize]);
        assert!((b - a).cross(c - a).y > 0.0);
        // Damaged files are errors, not panics.
        std::fs::write(&path, "; FBX 7.4.0 project file\nObjects: {").expect("fbx");
        assert!(import(&path).is_err());
        std::fs::write(&path, b"Kaydara FBX Binary  \x00\x1a\x00").expect("fbx");
        assert!(matches!(import(&path), Err(ImportError::Fbx(_))));
    }

    #[test]
    fn unsupported_extension_is_rejected() {
        assert!(matches!(
            import(Path::new("scene.blend")),
            Err(ImportError::UnsupportedFormat(_))
        ));
    }

    /// Nodes that share a mesh have materials of their own.
    #[test]
    fn instances_of_an_fbx_mesh_keep_their_own_materials() {
        let second = r#"
	Model: 2001, "Model::Other", "Mesh" {
		Version: 232
		Properties70:  {
			P: "Lcl Translation", "Lcl Translation", "", "A",5,0,0
		}
	}
	Material: 3001, "Material::Chrome", "" {
		Version: 102
		ShadingModel: "phong"
	}
	Material: 3000,"#;
        let text = QUAD_FBX
            .replacen("\n\tMaterial: 3000,", second, 1)
            .replacen(
                "\tC: \"OO\",3000,2000\n",
                "\tC: \"OO\",3000,2000\n\tC: \"OO\",2001,0\n\tC: \"OO\",1000,2001\n\tC: \"OO\",3001,2001\n",
                1,
            );
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("two.fbx");
        std::fs::write(&path, text).expect("fbx");
        let scene = import(&path).expect("import");
        let material = |name: &str| {
            let o = scene.objects.iter().find(|o| o.name == name).expect(name);
            assert_eq!(o.triangles.len(), 2);
            assert!(
                o.triangle_material
                    .iter()
                    .all(|m| *m == o.triangle_material[0])
            );
            scene.materials[o.triangle_material[0] as usize]
                .name
                .as_str()
        };
        assert_eq!(
            (material("Panel"), material("Other")),
            ("Painted", "Chrome")
        );
    }
}
