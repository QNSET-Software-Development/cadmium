//! USD import (`.usd`, `.usda`, `.usdc`, `.usdz`) through the pure-Rust `openusd` crate. The
//! composed stage is read as it appears by default (sublayers, references, payloads, variant
//! selections and instances resolved), at its default time (or the first time sample of
//! attributes that only have samples).

use crate::import::{ImportError, unique_path};
use crate::polygon;
use crate::scene::{MeshObject, Scene, SceneCamera, SourceFormat, SourceInfo};
use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use openusd::{ar, sdf, tf::Token, usd};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

fn usd_error(e: impl std::fmt::Display) -> ImportError {
    ImportError::Usd(e.to_string())
}

/// Opens the stage at `path`. Layers it names on another computer are left out.
fn open_stage(path: &Path) -> Result<usd::Stage, String> {
    let near = Near {
        home: path.to_owned(),
        usual: ar::DefaultResolver::new(),
    };
    usd::Stage::builder()
        .resolver(near)
        .open(&path.to_string_lossy())
        .map_err(|e| e.to_string())
}

/// Finds the files a stage names as usual, but none on another computer than its own: only looking
/// for one would reach that computer.
struct Near {
    home: PathBuf,
    usual: ar::DefaultResolver,
}

impl Near {
    fn is_far(&self, asset: &str) -> bool {
        cadmium_paths::leads_elsewhere(Path::new(asset.trim_start()), &self.home)
    }
}

impl ar::Resolver for Near {
    fn create_identifier(&self, asset: &str, anchor: Option<&ar::ResolvedPath>) -> String {
        if self.is_far(asset) {
            return asset.to_owned();
        }
        self.usual.create_identifier(asset, anchor)
    }

    fn resolve(&self, asset: &str) -> Option<ar::ResolvedPath> {
        (!self.is_far(asset)).then(|| self.usual.resolve(asset))?
    }

    fn resolve_for_new_asset(&self, asset: &str) -> Option<ar::ResolvedPath> {
        (!self.is_far(asset)).then(|| self.usual.resolve_for_new_asset(asset))?
    }

    fn open_asset(&self, path: &ar::ResolvedPath) -> std::io::Result<Box<dyn ar::Asset>> {
        if self.is_far(&path.to_string_lossy()) {
            return Err(std::io::ErrorKind::PermissionDenied.into());
        }
        self.usual.open_asset(path)
    }

    fn get_extension<'a>(&self, asset: &'a str) -> &'a str {
        self.usual.get_extension(asset)
    }

    fn is_context_dependent_path(&self, asset: &str) -> bool {
        self.usual.is_context_dependent_path(asset)
    }

    fn in_memory_identifier<'a>(&self, asset: &'a str) -> std::borrow::Cow<'a, str> {
        self.usual.in_memory_identifier(asset)
    }

    fn get_asset_info(&self, asset: &str, path: &ar::ResolvedPath) -> ar::AssetInfo {
        self.usual.get_asset_info(asset, path)
    }

    fn get_modification_timestamp(
        &self,
        asset: &str,
        path: &ar::ResolvedPath,
    ) -> Option<std::time::SystemTime> {
        self.usual.get_modification_timestamp(asset, path)
    }

    fn identity(&self) -> String {
        format!("near {}", self.home.display())
    }

    fn cache_id(&self) -> Option<u64> {
        self.usual.cache_id()
    }
}

/// Imports a USD stage as a right-handed, +Y-up scene in the stage's units (as every format is
/// read in its file's units: `metersPerUnit` is logged, not applied). Each visible `Mesh` prim
/// becomes an object named by its prim path; guides are left out, and so are proxies unless the
/// stage has nothing else to paint. Polygons are triangulated (each triangle remembers its
/// polygon), holes left out, and materials become slots by the bound material's name: bound
/// directly or through a collection, per face where `GeomSubset`s bind them. A subdivision
/// surface is read as its control cage, the mesh its UVs are of.
pub fn import_usd(path: &Path) -> Result<Scene, ImportError> {
    let stage = open_stage(path).map_err(usd_error)?;
    let z_up = matches!(
        stage.stage_metadata("upAxis").ok().flatten(),
        Some(sdf::Value::Token(t)) if t.as_str() == "Z"
    );
    // +Z up to +Y up: (x, y, z) -> (x, z, -y).
    let root = if z_up {
        Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2)
    } else {
        Mat4::IDENTITY
    };
    let mut paths = Vec::new();
    stage
        .traverse(usd::PrimPredicate::DEFAULT_PROXIES, |p| {
            paths.push(p.clone())
        })
        .map_err(usd_error)?;
    let mut scene = Scene {
        source: Some(SourceInfo {
            path: path.to_owned(),
            format: SourceFormat::Usd,
        }),
        ..Default::default()
    };
    // (A centimetre where the stage does not say: the format's own rule.)
    scene.unit = stage
        .stage_metadata("metersPerUnit")
        .ok()
        .flatten()
        .as_ref()
        .and_then(|v| match v {
            sdf::Value::Double(x) => Some(*x),
            v => scalar(v).map(f64::from),
        })
        .filter(|u| *u > 0.0 && u.is_finite())
        .or(Some(0.01));
    for p in &paths {
        let prim = stage.prim(p.clone()).map_err(usd_error)?;
        if is_a(&prim, "Camera") {
            let name = p.as_str().rsplit('/').next().unwrap_or("Camera");
            let world = root * world_from(&prim);
            scene.cameras.push(camera(&prim, name.to_owned(), world));
        }
    }
    let mut used_paths = HashSet::new();
    let mut bindings = Bindings::default();
    // Render meshes first; a stage that has only proxies (stand-ins for heavier geometry that
    // is not in the file) is painted on those rather than refused as empty.
    for proxies in [false, true] {
        for p in &paths {
            let prim = stage.prim(p.clone()).map_err(usd_error)?;
            if !is_a(&prim, "Mesh") || shown(&prim) != Some(proxies) {
                continue;
            }
            match read_mesh(&mut scene, &prim, root * world_from(&prim), &mut bindings) {
                Ok(Some(mut object)) => {
                    let identity = p.as_str().trim_start_matches('/').to_owned();
                    object.path = unique_path(&mut used_paths, identity);
                    scene.objects.push(object);
                }
                Ok(None) => {}
                Err(reason) => log::warn!("USD mesh {p} left out: {reason}"),
            }
        }
        if scene.triangle_count() > 0 {
            break;
        }
        // (Slots made for meshes that came to nothing are not kept.)
        scene.objects.clear();
        scene.materials.clear();
    }
    Ok(scene)
}

/// A camera of a stage. (Its lens is in tenths of a unit, with the schema's values where the
/// stage gives none.)
fn camera(prim: &usd::Prim, name: String, world: Mat4) -> SceneCamera {
    let number = |name: &str, usual: f32| {
        value(prim, name)
            .as_ref()
            .and_then(scalar)
            .filter(|v| *v > 0.0)
            .unwrap_or(usual)
    };
    let aperture = number("verticalAperture", 15.2908);
    let flat = matches!(
        value(prim, "projection"),
        Some(sdf::Value::Token(t)) if t.as_str() == "orthographic"
    );
    SceneCamera {
        name,
        world_from_camera: world,
        fov_y: 2.0 * (aperture / 2.0 / number("focalLength", 50.0)).atan(),
        ortho_height: flat.then_some(aperture / 10.0),
    }
}

/// The layer files a stage of `path` reads besides `path` (sublayers, references, payloads),
/// for embedding with the mesh.
pub(crate) fn layer_files(path: &Path) -> Vec<PathBuf> {
    let Ok(stage) = open_stage(path) else {
        return Vec::new();
    };
    // Prims compose lazily: reaching every prim loads the layers their arcs name.
    let _ = stage.traverse(usd::PrimPredicate::ALL, |_| {});
    stage
        .layer_identifiers()
        .into_iter()
        .map(PathBuf::from)
        .filter(|p| !cadmium_paths::leads_elsewhere(p, path) && p.is_file())
        .collect()
}

fn is_a(prim: &usd::Prim, type_name: &str) -> bool {
    matches!(prim.type_name(), Ok(Some(t)) if t.as_str() == type_name)
}

/// The prim and every ancestor up to the root.
fn lineage(prim: &usd::Prim) -> impl Iterator<Item = usd::Prim> {
    std::iter::successors(Some(prim.clone()), usd::Prim::parent)
}

/// Whether the prim is geometry to paint: `None` when it is invisible (on itself or through an
/// ancestor) or a guide, otherwise whether it is a proxy (`Some(false)`: of the default or
/// render purpose).
fn shown(prim: &usd::Prim) -> Option<bool> {
    let token = |p: &usd::Prim, name: &str| {
        value(p, name).and_then(|v| match v {
            sdf::Value::Token(t) => Some(t.as_str().to_owned()),
            _ => None,
        })
    };
    if lineage(prim).any(|p| token(&p, "visibility").as_deref() == Some("invisible")) {
        return None;
    }
    let purpose = lineage(prim).find_map(|p| token(&p, "purpose").filter(|t| t != "default"));
    match purpose.as_deref() {
        Some("guide") => None,
        Some("proxy") => Some(true),
        _ => Some(false),
    }
}

/// An attribute's value at the default time, or at its first time sample when it only has
/// samples.
fn value(prim: &usd::Prim, name: &str) -> Option<sdf::Value> {
    let attr = prim.attribute(name);
    if let Ok(Some(v)) = attr.get::<sdf::Value>() {
        return Some(v);
    }
    let first = *attr.time_sample_times().ok()?.first()?;
    attr.get_at::<sdf::Value>(usd::TimeCode::new(first))
        .ok()
        .flatten()
}

fn scalar(v: &sdf::Value) -> Option<f32> {
    Some(match v {
        sdf::Value::Float(x) => *x,
        sdf::Value::Double(x) => *x as f32,
        sdf::Value::Half(x) => f32::from(*x),
        _ => return None,
    })
}

fn vec3(v: &sdf::Value) -> Option<Vec3> {
    Some(match v {
        sdf::Value::Vec3f(p) => Vec3::new(p.x, p.y, p.z),
        sdf::Value::Vec3d(p) => Vec3::new(p.x as f32, p.y as f32, p.z as f32),
        sdf::Value::Vec3h(p) => Vec3::new(p.x.into(), p.y.into(), p.z.into()),
        _ => return None,
    })
}

fn vec3s(v: sdf::Value) -> Option<Vec<Vec3>> {
    Some(match v {
        sdf::Value::Vec3fVec(a) => a.iter().map(|p| Vec3::new(p.x, p.y, p.z)).collect(),
        sdf::Value::Vec3dVec(a) => a
            .iter()
            .map(|p| Vec3::new(p.x as f32, p.y as f32, p.z as f32))
            .collect(),
        sdf::Value::Vec3hVec(a) => a
            .iter()
            .map(|p| Vec3::new(p.x.into(), p.y.into(), p.z.into()))
            .collect(),
        _ => return None,
    })
}

fn vec2s(v: sdf::Value) -> Option<Vec<Vec2>> {
    Some(match v {
        sdf::Value::Vec2fVec(a) => a.iter().map(|p| Vec2::new(p.x, p.y)).collect(),
        sdf::Value::Vec2dVec(a) => a
            .iter()
            .map(|p| Vec2::new(p.x as f32, p.y as f32))
            .collect(),
        sdf::Value::Vec2hVec(a) => a
            .iter()
            .map(|p| Vec2::new(p.x.into(), p.y.into()))
            .collect(),
        _ => return None,
    })
}

fn ints(v: sdf::Value) -> Option<Vec<i64>> {
    Some(match v {
        sdf::Value::IntVec(a) => a.into_iter().map(i64::from).collect(),
        sdf::Value::UintVec(a) => a.into_iter().map(i64::from).collect(),
        sdf::Value::Int64Vec(a) => a,
        _ => return None,
    })
}

// ----- Transforms ----------------------------------------------------------------------------

/// The prim's local-to-world transform: each ancestor's ops, up to one that resets the stack.
fn world_from(prim: &usd::Prim) -> Mat4 {
    let mut m = Mat4::IDENTITY;
    for p in lineage(prim) {
        let (local, reset) = local_transform(&p);
        m = local * m;
        if reset {
            break;
        }
    }
    m
}

/// The prim's own transform from its `xformOpOrder` (column vectors: the first op is
/// outermost), and whether it resets its parents' transforms.
fn local_transform(prim: &usd::Prim) -> (Mat4, bool) {
    let order: Vec<Token> = match value(prim, "xformOpOrder") {
        Some(sdf::Value::TokenVec(t)) => t,
        _ => return (Mat4::IDENTITY, false),
    };
    let mut m = Mat4::IDENTITY;
    let mut reset = false;
    for op in &order {
        let op = op.as_str();
        if op == "!resetXformStack!" {
            (m, reset) = (Mat4::IDENTITY, true);
            continue;
        }
        let (name, invert) = match op.strip_prefix("!invert!") {
            Some(name) => (name, true),
            None => (op, false),
        };
        let Some(kind) = name
            .strip_prefix("xformOp:")
            .map(|k| k.split(':').next().unwrap_or(k))
        else {
            continue;
        };
        let Some(v) = value(prim, name) else { continue };
        let Some(op_m) = op_matrix(kind, &v) else {
            log::warn!("USD prim {}: unsupported transform op {name}", prim.path());
            continue;
        };
        m *= if invert { op_m.inverse() } else { op_m };
    }
    (m, reset)
}

fn op_matrix(kind: &str, v: &sdf::Value) -> Option<Mat4> {
    let axis = |c: char| -> Option<fn(f32) -> Mat4> {
        match c {
            'X' => Some(Mat4::from_rotation_x),
            'Y' => Some(Mat4::from_rotation_y),
            'Z' => Some(Mat4::from_rotation_z),
            _ => None,
        }
    };
    Some(match kind {
        "translate" => Mat4::from_translation(vec3(v)?),
        "scale" => Mat4::from_scale(vec3(v)?),
        "orient" => {
            let (x, y, z, w) = match v {
                sdf::Value::Quatf(q) => (q.x, q.y, q.z, q.w),
                sdf::Value::Quatd(q) => (q.x as f32, q.y as f32, q.z as f32, q.w as f32),
                sdf::Value::Quath(q) => (q.x.into(), q.y.into(), q.z.into(), q.w.into()),
                _ => return None,
            };
            Mat4::from_quat(Quat::from_xyzw(x, y, z, w).normalize())
        }
        "transform" => match v {
            // Row-major with row vectors: read column-major, that is the column-vector matrix.
            sdf::Value::Matrix4d(t) => Mat4::from_cols_array(&t.0.map(|x| x as f32)),
            _ => return None,
        },
        "rotateX" | "rotateY" | "rotateZ" => axis(kind.chars().last()?)?(scalar(v)?.to_radians()),
        _ => {
            // rotateXYZ and the other orders: the first axis is applied first.
            let axes = kind.strip_prefix("rotate").filter(|a| a.len() == 3)?;
            let angles = vec3(v)?;
            let mut m = Mat4::IDENTITY;
            for c in axes.chars() {
                let k = "XYZ".find(c)?;
                m = axis(c)?(angles[k].to_radians()) * m;
            }
            m
        }
    })
}

// ----- Meshes --------------------------------------------------------------------------------

/// How a primvar's values map onto the mesh.
#[derive(Clone, Copy, PartialEq)]
enum Interpolation {
    Constant,
    /// One per face.
    Uniform,
    /// One per point (`vertex` and `varying`).
    Vertex,
    /// One per face corner.
    FaceVarying,
}

struct Primvar<T> {
    values: Vec<T>,
    indices: Option<Vec<i64>>,
    interpolation: Interpolation,
}

impl<T: Copy> Primvar<T> {
    /// Reads `name` (and `name:indices`). Without an authored interpolation it is inferred from
    /// the number of elements.
    fn read(
        prim: &usd::Prim,
        name: &str,
        convert: impl Fn(sdf::Value) -> Option<Vec<T>>,
        counts: (usize, usize, usize),
    ) -> Option<Self> {
        let values = convert(value(prim, name)?)?;
        let indices = value(prim, &format!("{name}:indices")).and_then(ints);
        let authored = prim
            .attribute(name)
            .get_metadata::<Token>("interpolation")
            .ok()
            .flatten();
        let n = indices.as_ref().map_or(values.len(), Vec::len);
        let (faces, points, corners) = counts;
        let interpolation = match authored.as_ref().map(|t| t.as_str()) {
            Some("constant") => Interpolation::Constant,
            Some("uniform") => Interpolation::Uniform,
            Some("vertex" | "varying") => Interpolation::Vertex,
            Some("faceVarying") => Interpolation::FaceVarying,
            _ if n == corners => Interpolation::FaceVarying,
            _ if n == points => Interpolation::Vertex,
            _ if n == faces => Interpolation::Uniform,
            _ => Interpolation::Constant,
        };
        Some(Primvar {
            values,
            indices,
            interpolation,
        })
    }

    /// The value index for a corner (`face`, face-vertex `corner`, `point`), if in range.
    fn element(&self, face: usize, corner: usize, point: usize) -> Option<u32> {
        let i = match self.interpolation {
            Interpolation::Constant => 0,
            Interpolation::Uniform => face,
            Interpolation::Vertex => point,
            Interpolation::FaceVarying => corner,
        };
        let i = match &self.indices {
            Some(ix) => usize::try_from(*ix.get(i)?).ok()?,
            None => i,
        };
        (i < self.values.len()).then_some(i as u32)
    }
}

/// A material bound at a prim: to everything below it, or to the members of a collection.
struct Binding {
    /// `None`: the prim's direct binding.
    members: Option<usd::MembershipQuery>,
    material: String,
    /// `bindMaterialAs = "strongerThanDescendants"`: it overrides bindings nearer the prim.
    stronger: bool,
}

/// The material bindings of the prims looked at so far, by prim path: every mesh asks its
/// ancestors, and they share most of them.
#[derive(Default)]
struct Bindings {
    at: HashMap<String, std::rc::Rc<Vec<Binding>>>,
}

impl Bindings {
    /// The bindings authored on `prim`: its collection bindings
    /// (`material:binding:collection:<name>`, whose targets are a collection and a material)
    /// in the order of their names, then its direct `material:binding`. At one prim a
    /// collection's binding comes before the direct one.
    fn of(&mut self, prim: &usd::Prim) -> std::rc::Rc<Vec<Binding>> {
        let key = prim.path().as_str().to_owned();
        if let Some(found) = self.at.get(&key) {
            return found.clone();
        }
        let stronger = |rel: &usd::Relationship| {
            matches!(
                rel.get_metadata::<Token>("bindMaterialAs"),
                Ok(Some(t)) if t.as_str() == "strongerThanDescendants"
            )
        };
        let mut out = Vec::new();
        let mut collections: Vec<usd::Relationship> = prim
            .relationships()
            .unwrap_or_default()
            .into_iter()
            .filter(|r| {
                // (`...:collection:full:<name>` and `...:preview:<name>` are for one render
                // purpose only.)
                r.name()
                    .strip_prefix("material:binding:collection:")
                    .is_some_and(|rest| !rest.contains(':'))
            })
            .collect();
        collections.sort_by(|a, b| a.name().cmp(b.name()));
        for rel in collections {
            let targets = rel.targets().unwrap_or_default();
            let collection = targets.iter().find(|t| t.is_property_path());
            let material = targets.iter().find(|t| !t.is_property_path());
            let (Some(collection), Some(material)) = (collection, material) else {
                continue;
            };
            let Some(name) = collection
                .as_str()
                .rsplit_once(".collection:")
                .map(|(_, name)| name.to_owned())
            else {
                continue;
            };
            let Ok(owner) = prim.stage().prim(collection.prim_path()) else {
                continue;
            };
            let Ok(members) =
                usd::CollectionAPI::from_prim_unchecked(owner, name).compute_membership_query()
            else {
                continue;
            };
            if let Some(material) = material.name() {
                out.push(Binding {
                    members: Some(members),
                    material: material.to_owned(),
                    stronger: stronger(&rel),
                });
            }
        }
        let direct = prim.relationship("material:binding");
        if let Some(material) = direct
            .targets()
            .ok()
            .and_then(|t| t.first().and_then(|p| p.name().map(str::to_owned)))
        {
            out.push(Binding {
                members: None,
                material,
                stronger: stronger(&direct),
            });
        }
        let out = std::rc::Rc::new(out);
        self.at.insert(key, out.clone());
        out
    }

    /// The name of the material bound to `prim`: at each prim from it up to the root, the
    /// first binding there that applies to it (a collection it is a member of, else the direct
    /// binding). The nearest wins, unless one further up is stronger than its descendants.
    fn material(&mut self, prim: &usd::Prim) -> Option<String> {
        let path = prim.path().clone();
        let mut found: Option<String> = None;
        for p in lineage(prim) {
            let here = self.of(&p);
            let applies = here
                .iter()
                .find(|b| b.members.as_ref().is_none_or(|m| m.is_path_included(&path)));
            if let Some(b) = applies
                && (found.is_none() || b.stronger)
            {
                found = Some(b.material.clone());
            }
        }
        found
    }
}

fn own_material(prim: &usd::Prim) -> Option<String> {
    let targets = prim.relationship("material:binding").targets().ok()?;
    Some(targets.first()?.name()?.to_owned())
}

fn read_mesh(
    scene: &mut Scene,
    prim: &usd::Prim,
    world: Mat4,
    bindings: &mut Bindings,
) -> Result<Option<MeshObject>, String> {
    let points = value(prim, "points").and_then(vec3s).ok_or("no points")?;
    let counts = value(prim, "faceVertexCounts")
        .and_then(ints)
        .ok_or("no faceVertexCounts")?;
    let indices = value(prim, "faceVertexIndices")
        .and_then(ints)
        .ok_or("no faceVertexIndices")?;
    if counts.iter().any(|&c| c < 0) || counts.iter().sum::<i64>() != indices.len() as i64 {
        return Err("faceVertexCounts do not add up to faceVertexIndices".into());
    }
    if indices
        .iter()
        .any(|&i| usize::try_from(i).map_or(true, |i| i >= points.len()))
    {
        return Err("a face vertex index is out of range".into());
    }
    let left_handed = matches!(
        value(prim, "orientation"),
        Some(sdf::Value::Token(t)) if t.as_str() == "leftHanded"
    );
    let holes: HashSet<i64> = value(prim, "holeIndices")
        .and_then(ints)
        .unwrap_or_default()
        .into_iter()
        .collect();
    let shape = (counts.len(), points.len(), indices.len());
    let normals = Primvar::read(prim, "primvars:normals", vec3s, shape)
        .or_else(|| Primvar::read(prim, "normals", vec3s, shape));
    // Texture coordinates: `st` first, then the other two-component primvars by name.
    let mut uv_names: Vec<String> = prim
        .attributes_in_namespace("primvars")
        .unwrap_or_default()
        .iter()
        .map(|a| a.name().to_owned())
        .filter(|n| !n.ends_with(":indices"))
        .collect();
    uv_names.sort_by_key(|n| (n != "primvars:st", n.clone()));
    let uv_sets: Vec<Primvar<Vec2>> = uv_names
        .iter()
        .filter_map(|n| Primvar::read(prim, n, vec2s, shape))
        .collect();
    let colors = Primvar::read(prim, "primvars:displayColor", vec3s, shape);

    // Material slots per face: the mesh's binding, then `materialBind` subsets.
    let default_slot =
        scene.material_slot(&bindings.material(prim).unwrap_or_else(|| "default".into()));
    let mut face_slot = vec![default_slot; counts.len()];
    for subset in prim.children().unwrap_or_default() {
        let family = value(&subset, "familyName");
        if !is_a(&subset, "GeomSubset")
            || !matches!(&family, Some(sdf::Value::Token(t)) if t.as_str() == "materialBind")
        {
            continue;
        }
        // (A subset's own binding, or a collection that has the subset as a member.)
        let Some(name) = own_material(&subset).or_else(|| bindings.material(&subset)) else {
            continue;
        };
        let slot = scene.material_slot(&name);
        for f in value(&subset, "indices").and_then(ints).unwrap_or_default() {
            if let Some(s) = usize::try_from(f).ok().and_then(|f| face_slot.get_mut(f)) {
                *s = slot;
            }
        }
    }

    let name = prim.path().name().unwrap_or("object").to_owned();
    let mut object = MeshObject {
        name,
        path: String::new(),
        world_from_object: world,
        positions: Vec::new(),
        normals: Vec::new(),
        uv_sets: vec![Vec::new(); uv_sets.len()],
        triangles: Vec::new(),
        triangle_material: Vec::new(),
        triangle_face: Vec::new(),
        colors: Vec::new(),
    };
    // One vertex per distinct (point, normal, UVs, colour) corner.
    let mut corners: HashMap<Vec<u32>, u32> = HashMap::new();
    let none = u32::MAX;
    let mut start = 0usize;
    for (f, &count) in counts.iter().enumerate() {
        let count = count as usize;
        let face: Vec<usize> = (start..start + count).collect();
        start += count;
        if count < 3 || holes.contains(&(f as i64)) {
            continue;
        }
        let mut vertex_of = |c: usize| -> u32 {
            let point = indices[c] as usize;
            let key: Vec<u32> = std::iter::once(point as u32)
                .chain(std::iter::once(
                    normals
                        .as_ref()
                        .and_then(|n| n.element(f, c, point))
                        .unwrap_or(none),
                ))
                .chain(
                    uv_sets
                        .iter()
                        .map(|u| u.element(f, c, point).unwrap_or(none)),
                )
                .chain(std::iter::once(
                    colors
                        .as_ref()
                        .and_then(|n| n.element(f, c, point))
                        .unwrap_or(none),
                ))
                .collect();
            *corners.entry(key.clone()).or_insert_with(|| {
                object.positions.push(points[point]);
                let n = normals
                    .as_ref()
                    .zip((key[1] != none).then_some(key[1]))
                    .map_or(Vec3::ZERO, |(n, i)| n.values[i as usize]);
                object.normals.push(n);
                for (k, uv) in uv_sets.iter().enumerate() {
                    let t = match key[2 + k] {
                        i if i == none => Vec2::ZERO,
                        i => uv.values[i as usize],
                    };
                    // USD's st origin is bottom-left; flip to the canonical top-left one.
                    object.uv_sets[k].push(Vec2::new(t.x, 1.0 - t.y));
                }
                if let Some(cs) = &colors {
                    let i = key[key.len() - 1];
                    let c = if i == none {
                        Vec3::ONE
                    } else {
                        cs.values[i as usize]
                    };
                    object.colors.push(Vec4::new(c.x, c.y, c.z, 1.0));
                }
                (object.positions.len() - 1) as u32
            })
        };
        let mut ring = face;
        if left_handed {
            ring.reverse();
        }
        let corner_points: Vec<Vec3> = ring.iter().map(|&c| points[indices[c] as usize]).collect();
        for t in polygon::triangulate(&corner_points) {
            let tri = t.map(|i| vertex_of(ring[i as usize]));
            object.triangles.push(tri);
            object.triangle_material.push(face_slot[f]);
            object.triangle_face.push(f as u32);
        }
    }
    if object.triangles.is_empty() {
        return Ok(None);
    }
    if normals.is_none() || object.normals.iter().any(|n| n.length_squared() < 1e-12) {
        object.generate_smooth_normals();
    }
    Ok(Some(object))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::{import, source_files};
    use openusd::usdz::ArchiveWriter;

    const STAGE: &str = r#"#usda 1.0
(
    upAxis = "Z"
    defaultPrim = "World"
)

def Xform "World"
{
    double3 xformOp:translate = (1, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    rel material:binding = </World/Looks/Paint>

    def Mesh "Body"
    {
        float3 xformOp:rotateXYZ = (0, 0, 90)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
        point3f[] points = [(0, 0, 0), (3, 0, 0), (3, 1, 0), (1, 1, 0), (1, 3, 0), (0, 3, 0), (4, 0, 0), (5, 0, 0), (5, 1, 0), (4, 1, 0)]
        int[] faceVertexCounts = [6, 4, 3]
        int[] faceVertexIndices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 6, 7, 8]
        int[] holeIndices = [2]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (
            interpolation = "faceVarying"
        )
        int[] primvars:st:indices = [0, 1, 1, 2, 3, 3, 0, 1, 2, 3, 0, 1, 2]
        normal3f[] normals = [(0, 0, 1)] (
            interpolation = "constant"
        )

        def GeomSubset "metal"
        {
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices = [1]
            rel material:binding = </World/Looks/Metal>
        }
    }

    def Camera "Shot"
    {
        float focalLength = 20
        float verticalAperture = 20
        double3 xformOp:translate = (0, -5, 2)
        float xformOp:rotateX = 90
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    }

    def Camera "Plan"
    {
        token projection = "orthographic"
        float verticalAperture = 40
    }

    def Mesh "Hidden"
    {
        token visibility = "invisible"
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }

    def Mesh "Guide"
    {
        uniform token purpose = "guide"
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }

    def Mesh "Broken"
    {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 7]
    }

    def "Part" (
        prepend references = @./part.usda@
    )
    {
    }

    def Mesh "Animated"
    {
        point3f[] points.timeSamples = {
            1: [(0, 0, 0), (2, 0, 0), (0, 2, 0)],
            2: [(0, 0, 0), (4, 0, 0), (0, 4, 0)],
        }
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        color3f[] primvars:displayColor = [(1, 0, 0)] (
            interpolation = "constant"
        )
    }

    def Scope "Looks"
    {
        def Material "Paint"
        {
        }

        def Material "Metal"
        {
        }
    }
}
"#;

    const PART: &str = r#"#usda 1.0
(
    defaultPrim = "Root"
)

def Xform "Root"
{
    def Mesh "Tri"
    {
        uniform token orientation = "leftHanded"
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }
}
"#;

    fn write_stage(dir: &Path) -> PathBuf {
        let main = dir.join("scene.usda");
        std::fs::write(&main, STAGE).expect("stage");
        std::fs::write(dir.join("part.usda"), PART).expect("part");
        main
    }

    /// The layer at `from` written in `format` (a file extension).
    fn convert(from: &Path, format: &str) -> Vec<u8> {
        let layer = sdf::Layer::open(from.to_string_lossy()).expect("layer");
        let mut out = std::io::Cursor::new(Vec::new());
        sdf::LayerRegistry::find_by_extension(format)
            .expect("format")
            .write(layer.data(), &mut out)
            .expect("write");
        out.into_inner()
    }

    fn check(scene: &Scene) {
        let names: Vec<&str> = scene.objects.iter().map(|o| o.path.as_str()).collect();
        assert_eq!(names, ["World/Body", "World/Part/Tri", "World/Animated"]);
        let materials: Vec<&str> = scene.materials.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(materials, ["Paint", "Metal"]);

        // The cameras: one looking along the stage's +Y (away, with Z up), one straight down.
        let names: Vec<&str> = scene.cameras.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["Shot", "Plan"]);
        let shot = &scene.cameras[0];
        let forward = shot.world_from_camera.transform_vector3(-Vec3::Z);
        assert!(forward.abs_diff_eq(-Vec3::Z, 1e-5), "{forward}");
        assert!((shot.fov_y - 2.0 * 0.5f32.atan()).abs() < 1e-5);
        let plan = &scene.cameras[1];
        let forward = plan.world_from_camera.transform_vector3(-Vec3::Z);
        assert!(forward.abs_diff_eq(-Vec3::Y, 1e-5), "{forward}");
        assert_eq!(plan.ortho_height, Some(4.0));

        let body = &scene.objects[0];
        assert_eq!(body.name, "Body");
        // The L (a concave hexagon) becomes 4 triangles, the quad 2; the hole is left out.
        assert_eq!(body.triangle_face, [0, 0, 0, 0, 1, 1]);
        assert_eq!(body.triangle_material, [0, 0, 0, 0, 1, 1]);
        // Corners sharing a point but not a UV are separate vertices.
        assert_eq!(body.positions.len(), 10);
        assert!(body.normals.iter().all(|&n| n == Vec3::Z));
        // st is flipped to the top-left origin: point 0 had st (0, 0).
        assert_eq!(body.positions[0], Vec3::ZERO);
        assert_eq!(body.uv_sets.len(), 1);
        assert_eq!(body.uv_sets[0][0], Vec2::new(0.0, 1.0));
        // Z up -> Y up, after the parent's translate and the mesh's rotation: local (1, 0, 0)
        // turns to (0, 1, 0), moves to (1, 1, 0), and stands at (1, 0, -1).
        let p = body.world_from_object.transform_point3(Vec3::X);
        assert!(p.abs_diff_eq(Vec3::new(1.0, 0.0, -1.0), 1e-5), "{p}");
        // Every triangle faces +Z in object space, as the authored normal does.
        for t in &body.triangles {
            let [a, b, c] = t.map(|i| body.positions[i as usize]);
            assert!((b - a).cross(c - a).z > 0.0);
        }

        // The referenced part (bound through World): its left-handed triangle is rewound to
        // face -Z.
        let tri = &scene.objects[1];
        assert_eq!(tri.triangle_material, [0]);
        let [a, b, c] = tri.triangles[0].map(|i| tri.positions[i as usize]);
        assert!((b - a).cross(c - a).z < 0.0);
        assert!(
            tri.normals.iter().all(|n| n.z < -0.99),
            "generated to match"
        );

        // Only time samples: the first one. The colour is constant.
        let animated = &scene.objects[2];
        assert_eq!(animated.positions[1], Vec3::new(2.0, 0.0, 0.0));
        assert_eq!(animated.colors, [Vec4::new(1.0, 0.0, 0.0, 1.0); 3]);
        assert_eq!(animated.triangle_material, [0]);
    }

    /// Layers named on another computer are left out without being looked for.
    #[cfg(windows)]
    #[test]
    fn layers_on_other_computers_are_left_out() {
        use openusd::ar::Resolver;
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("a.usda");
        let text = r#"#usda 1.0
(
    subLayers = [@//127.0.0.1/none/more.usda@]
)

def Mesh "Tri" (
    prepend references = @//127.0.0.1/none/part.usda@
)
{
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
}
"#;
        std::fs::write(&path, text).expect("written");
        assert_eq!(import_usd(&path).expect("import").triangle_count(), 1);
        assert_eq!(layer_files(&path).len(), 1);
        let near = Near {
            home: path,
            usual: ar::DefaultResolver::new(),
        };
        for far in [
            r"\\127.0.0.1\none\x.usda",
            "//127.0.0.1/none/x.usdz[a.usda]",
        ] {
            assert_eq!(near.create_identifier(far, None), far);
            assert!(near.resolve(far).is_none() && near.resolve_for_new_asset(far).is_none());
        }
    }

    #[test]
    fn usda_stages_import_with_their_references_transforms_and_bindings() {
        let dir = tempfile::tempdir().expect("dir");
        let main = write_stage(dir.path());
        let scene = import(&main).expect("import");
        assert_eq!(
            scene.source.as_ref().map(|s| s.format),
            Some(SourceFormat::Usd)
        );
        check(&scene);
        // The referenced layer travels with the project.
        let files = source_files(&main);
        assert_eq!(files.len(), 2, "{files:?}");
        assert!(files[1].ends_with("part.usda"));
    }

    #[test]
    fn usdc_and_usdz_import_the_same_scene() {
        let dir = tempfile::tempdir().expect("dir");
        let main = write_stage(dir.path());
        let crate_bytes = convert(&main, "usdc");
        let usdc = dir.path().join("scene.usdc");
        std::fs::write(&usdc, &crate_bytes).expect("usdc");
        check(&import(&usdc).expect("usdc import"));
        // `.usd` is either kind, told apart by its content.
        let usd = dir.path().join("scene.usd");
        std::fs::write(&usd, &crate_bytes).expect("usd");
        check(&import(&usd).expect("usd import"));

        let usdz = dir.path().join("scene.usdz");
        let mut w = ArchiveWriter::create(&usdz).expect("archive");
        w.add_layer("scene.usdc", &crate_bytes).expect("root");
        w.add_layer("part.usda", PART.as_bytes()).expect("part");
        w.finish().expect("finish");
        check(&import(&usdz).expect("usdz import"));
    }

    /// Materials bound through collections: a collection on an ancestor names the meshes (and
    /// subsets) a material goes to. The nearest binding wins, a collection's before the direct
    /// one at the same prim, unless a binding further up is stronger than its descendants.
    #[test]
    fn collection_bindings_are_read() {
        const COLLECTIONS: &str = r#"#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 0.01
)

def Xform "World" (
    prepend apiSchemas = ["CollectionAPI:metal", "CollectionAPI:glass", "CollectionAPI:strong"]
)
{
    rel collection:metal:includes = [</World/A>, </World/Group>]
    rel collection:metal:excludes = [</World/Group/C>]
    rel collection:glass:includes = [</World/D/Window>]
    rel collection:strong:includes = [</World/E>]
    rel material:binding = </World/Looks/Paint>
    rel material:binding:collection:metal = [</World.collection:metal>, </World/Looks/Metal>]
    rel material:binding:collection:glass = [</World.collection:glass>, </World/Looks/Glass>]
    rel material:binding:collection:strong = [</World.collection:strong>, </World/Looks/Rubber>] (
        bindMaterialAs = "strongerThanDescendants"
    )

    def Mesh "A"
    {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }

    def Xform "Group"
    {
        def Mesh "B"
        {
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
        }

        def Mesh "C"
        {
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
        }
    }

    def Mesh "D"
    {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
        int[] faceVertexCounts = [3, 3]
        int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]

        def GeomSubset "Window"
        {
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices = [1]
        }
    }

    def Mesh "E"
    {
        rel material:binding = </World/Looks/Plastic>
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }

    def Mesh "F"
    {
        rel material:binding = </World/Looks/Plastic>
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }

    def Scope "Looks"
    {
        def Material "Paint" {}
        def Material "Metal" {}
        def Material "Glass" {}
        def Material "Rubber" {}
        def Material "Plastic" {}
    }
}
"#;
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("collections.usda");
        std::fs::write(&path, COLLECTIONS).expect("stage");
        let scene = import_usd(&path).expect("import");
        let material = |object: &str| -> Vec<&str> {
            let o = scene
                .objects
                .iter()
                .find(|o| o.name == object)
                .unwrap_or_else(|| panic!("{object}"));
            o.triangle_material
                .iter()
                .map(|&m| scene.materials[m as usize].name.as_str())
                .collect()
        };
        // In the collection, directly and through its group; excluded from it (the direct
        // binding of World then); a subset the glass collection names; a direct binding nearer
        // than the collections, overridden by the stronger one for E only.
        assert_eq!(material("A"), ["Metal"]);
        assert_eq!(material("B"), ["Metal"]);
        assert_eq!(material("C"), ["Paint"]);
        assert_eq!(material("D"), ["Paint", "Glass"]);
        assert_eq!(material("E"), ["Rubber"]);
        assert_eq!(material("F"), ["Plastic"]);
    }

    /// A stage with nothing but proxy geometry is painted on its proxies (it used to be
    /// refused as having no geometry); with render geometry too, the proxies are left out.
    #[test]
    fn proxies_are_used_when_there_is_nothing_else() {
        let mesh = |name: &str, purpose: &str| {
            format!(
                "def Mesh \"{name}\"\n{{\n    uniform token purpose = \"{purpose}\"\n    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n    int[] faceVertexCounts = [3]\n    int[] faceVertexIndices = [0, 1, 2]\n}}\n"
            )
        };
        let dir = tempfile::tempdir().expect("dir");
        let names = |text: String| -> Vec<String> {
            let path = dir.path().join("p.usda");
            std::fs::write(&path, format!("#usda 1.0\n{text}")).expect("stage");
            import_usd(&path)
                .expect("import")
                .objects
                .iter()
                .map(|o| o.name.clone())
                .collect()
        };
        assert_eq!(
            names(mesh("Stand", "proxy") + &mesh("Helper", "guide")),
            ["Stand"]
        );
        assert_eq!(
            names(mesh("Stand", "proxy") + &mesh("Real", "render") + &mesh("Plain", "default")),
            ["Real", "Plain"]
        );
        assert!(names(mesh("Helper", "guide")).is_empty());
    }

    #[test]
    fn damaged_usd_files_are_reported() {
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("bad.usda");
        std::fs::write(
            &path,
            "#usda 1.0\ndef Mesh \"M\" {\n  point3f[] points = [(0, 0",
        )
        .expect("bad");
        assert!(matches!(import(&path), Err(ImportError::Usd(_))));
        let path = dir.path().join("bad.usdc");
        std::fs::write(&path, b"PXR-USDC garbage").expect("bad");
        assert!(matches!(import(&path), Err(ImportError::Usd(_))));
        // A stage without meshes has nothing to paint.
        let path = dir.path().join("empty.usda");
        std::fs::write(&path, "#usda 1.0\ndef Xform \"World\" {}\n").expect("empty");
        assert!(matches!(import(&path), Err(ImportError::NoGeometry)));
    }
}
