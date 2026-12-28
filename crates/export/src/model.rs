//! The model itself as a file for other programs, with its textures on it: glTF, FBX, OBJ or USD.
//!
//! The mesh is written as it was read (its polygons whole, where the format has them), with the
//! UVs it is painted by. It can be made finer and pushed out by what is painted in height.

mod fbx;

use cadmium_mesh::{Scene, udim};
use glam::{Mat3, Mat4, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};

/// What a model is written as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelFormat {
    /// glTF in one file, textures and all.
    #[default]
    Glb,
    /// glTF as text, with a `.bin` and the textures beside it.
    Gltf,
    /// FBX, with the textures beside it.
    Fbx,
    Obj,
    /// USD as text, with the textures beside it.
    Usda,
    /// USD in one file, textures and all.
    Usdz,
}

impl ModelFormat {
    pub const ALL: [ModelFormat; 6] = [
        ModelFormat::Glb,
        ModelFormat::Gltf,
        ModelFormat::Fbx,
        ModelFormat::Obj,
        ModelFormat::Usda,
        ModelFormat::Usdz,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ModelFormat::Glb => "glTF, one file (.glb)",
            ModelFormat::Gltf => "glTF, with files beside it (.gltf)",
            ModelFormat::Fbx => "FBX (.fbx)",
            ModelFormat::Obj => "OBJ (.obj, .mtl)",
            ModelFormat::Usda => "USD, with files beside it (.usda)",
            ModelFormat::Usdz => "USD, one file (.usdz)",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            ModelFormat::Glb => "glb",
            ModelFormat::Gltf => "gltf",
            ModelFormat::Fbx => "fbx",
            ModelFormat::Obj => "obj",
            ModelFormat::Usda => "usda",
            ModelFormat::Usdz => "usdz",
        }
    }

    pub fn from_extension(extension: &str) -> Option<ModelFormat> {
        ModelFormat::ALL
            .into_iter()
            .find(|f| f.extension().eq_ignore_ascii_case(extension))
    }

    /// Whether the textures are inside the file.
    pub fn holds_textures(self) -> bool {
        matches!(self, ModelFormat::Glb | ModelFormat::Usdz)
    }

    /// Whether faces with more than three corners can be written.
    pub fn has_polygons(self) -> bool {
        !matches!(self, ModelFormat::Glb | ModelFormat::Gltf)
    }
}

/// How the geometry is written.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelOptions {
    /// Faces keep all their corners, where the format can.
    pub polygons: bool,
    /// Every triangle is cut into four, this many times.
    pub subdivide: u32,
    /// The surface is pushed out by the painted height: this far (in the mesh's own lengths) for
    /// the whole range of an exported height map.
    pub displace: Option<f32>,
    /// How many metres a length of one in the mesh is.
    pub unit: f64,
}

/// Most times triangles are cut, and most triangles that may come to.
pub const MAX_SUBDIVISIONS: u32 = 6;
pub const MAX_TRIANGLES: u64 = 24_000_000;

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("the model would have {0} triangles, more than the {MAX_TRIANGLES} there can be")]
    TooFine(u64),
    #[error("{0}")]
    Format(String),
}

/// What a texture is on a material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    /// Its alpha is the opacity where the material lets light through.
    BaseColor,
    /// Occlusion, roughness and metallic in red, green and blue.
    Orm,
    Roughness,
    Metallic,
    Normal,
    Emissive,
    Opacity,
    /// Specular colour, with the specular level in its alpha.
    Specular,
    /// Weight and roughness in red and green.
    Coat,
    CoatColor,
    /// For glTF: the fuzz colour times its weight, with its roughness in the alpha.
    Sheen,
    /// For OpenPBR: the colour, with the weight in its alpha.
    Fuzz,
    FuzzRoughness,
    Subsurface,
    /// For glTF one value, for OpenPBR the colour with the weight in its alpha.
    Transmission,
    /// Weight, and thickness in thousandths of a millimetre, in red and green.
    ThinFilm,
    /// Direction (cosine and sine) and strength.
    Anisotropy,
}

/// How solid a material is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Solid {
    #[default]
    All,
    /// Holes with hard edges.
    CutOut,
    Blended,
}

/// The textures of one material, by UDIM tile (`None`: it has no tiles).
#[derive(Debug, Clone, Default)]
pub struct MaterialFiles {
    pub solid: Solid,
    pub files: BTreeMap<(Role, Option<u32>), PathBuf>,
    /// What the surface is like all over.
    pub surface: cadmium_material::SurfaceSettings,
}

/// Height painted on one material: values of a height map (0 to 65535, the middle being level).
#[derive(Debug, Clone, Default)]
pub struct HeightField {
    pub width: u32,
    pub height: u32,
    pub values: Vec<u16>,
    /// Each UDIM tile's rectangle in it (empty without tiles).
    pub tiles: Vec<(u32, [u32; 4])>,
}

impl HeightField {
    /// The height at `uv` (-0.5 to 0.5).
    fn at(&self, uv: Vec2) -> f32 {
        let (origin, [x, y, w, h]) = if self.tiles.is_empty() {
            // (Beyond the square a texture repeats.)
            (uv.floor(), [0, 0, self.width, self.height])
        } else {
            let (tile, _) = udim::tile_of(uv);
            match self.tiles.iter().find(|(t, _)| *t == tile) {
                Some((_, r)) => (udim::tile_origin(tile), *r),
                None => return 0.0,
            }
        };
        if w == 0 || h == 0 {
            return 0.0;
        }
        let p = (uv - origin) * Vec2::new(w as f32, h as f32) - Vec2::splat(0.5);
        let f = p - p.floor();
        let read = |dx: i64, dy: i64| {
            let sx = (p.x.floor() as i64 + dx).clamp(0, i64::from(w) - 1) as u32;
            let sy = (p.y.floor() as i64 + dy).clamp(0, i64::from(h) - 1) as u32;
            let i = ((y + sy) * self.width + x + sx) as usize;
            f32::from(self.values.get(i).copied().unwrap_or(32768)) / 65535.0 - 0.5
        };
        let row = |dy| read(0, dy) + (read(1, dy) - read(0, dy)) * f.x;
        row(0) + (row(1) - row(0)) * f.y
    }
}

/// One corner of a face: which point, and its own normal and UV.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Corner {
    point: u32,
    normal: Vec3,
    uv: Vec2,
}

/// An object to be written.
#[derive(Debug, Clone, Default)]
struct Part {
    name: String,
    matrix: Mat4,
    /// Every place once, whatever meets there.
    points: Vec<Vec3>,
    corners: Vec<Corner>,
    /// How many corners each face has, and its material.
    faces: Vec<(u32, u32)>,
}

impl Part {
    fn face_corners(&self) -> impl Iterator<Item = (u32, &[Corner])> {
        let mut from = 0;
        self.faces.iter().map(move |&(n, m)| {
            let c = &self.corners[from..from + n as usize];
            from += n as usize;
            (m, c)
        })
    }
}

fn bits3(v: Vec3) -> [u32; 3] {
    v.to_array().map(|x| (x + 0.0).to_bits())
}

fn bits2(v: Vec2) -> [u32; 2] {
    v.to_array().map(|x| (x + 0.0).to_bits())
}

/// The corners (vertex numbers) around the polygon the triangles `some` make, if they make one.
fn around(some: &[[u32; 3]]) -> Option<Vec<u32>> {
    let mut sides: Vec<(u32, u32)> = some
        .iter()
        .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
        .collect();
    let all = sides.clone();
    sides.retain(|&(a, b)| !all.contains(&(b, a)));
    if sides.len() != some.len() + 2 {
        return None;
    }
    let mut out = vec![sides[0].0];
    let mut at = sides[0].1;
    while at != out[0] {
        let mut next = sides.iter().filter(|s| s.0 == at);
        let (Some(&(_, to)), None) = (next.next(), next.next()) else {
            return None;
        };
        out.push(at);
        if out.len() > sides.len() {
            return None;
        }
        at = to;
    }
    (out.len() == sides.len()).then_some(out)
}

/// The objects of `scene` with UV set `uv_set`, as they are to be written.
fn parts(scene: &Scene, uv_set: usize, options: &ModelOptions) -> Vec<Part> {
    let polygons = options.polygons && options.subdivide == 0;
    scene
        .objects
        .iter()
        .map(|o| {
            let mut index: HashMap<[u32; 3], u32> = HashMap::new();
            let mut points = Vec::new();
            let place: Vec<u32> = o
                .positions
                .iter()
                .map(|p| {
                    *index.entry(bits3(*p)).or_insert_with(|| {
                        points.push(*p);
                        (points.len() - 1) as u32
                    })
                })
                .collect();
            let uvs = o.uv_sets.get(uv_set);
            let corner = |i: u32| Corner {
                point: place[i as usize],
                normal: o
                    .normals
                    .get(i as usize)
                    .copied()
                    .unwrap_or(Vec3::Y)
                    .normalize_or(Vec3::Y),
                uv: uvs
                    .and_then(|u| u.get(i as usize).copied())
                    .unwrap_or_default(),
            };
            let mut part = Part {
                name: o.name.clone(),
                matrix: o.world_from_object,
                ..Default::default()
            };
            let n = o.triangles.len();
            let known = polygons && o.triangle_face.len() == n;
            let mut from = 0;
            while from < n {
                let material = o.triangle_material[from];
                let mut to = from + 1;
                while known
                    && to < n
                    && o.triangle_face[to] == o.triangle_face[from]
                    && o.triangle_material[to] == material
                {
                    to += 1;
                }
                let some = &o.triangles[from..to];
                match around(some).filter(|_| to > from + 1) {
                    Some(polygon) => {
                        part.faces.push((polygon.len() as u32, material));
                        part.corners.extend(polygon.into_iter().map(corner));
                    }
                    None => {
                        for t in some {
                            part.faces.push((3, material));
                            part.corners.extend(t.map(corner));
                        }
                    }
                }
                from = to;
            }
            part.points = points;
            part
        })
        .collect()
}

/// Cuts every triangle of `part` into four.
fn cut(part: &mut Part) {
    let mut middles: HashMap<(u32, u32), u32> = HashMap::new();
    let mut corners = Vec::with_capacity(part.corners.len() * 4);
    let mut faces = Vec::with_capacity(part.faces.len() * 4);
    let points = &mut part.points;
    for (t, &(_, material)) in part.corners.chunks_exact(3).zip(&part.faces) {
        let mut half = |a: Corner, b: Corner| {
            let key = (a.point.min(b.point), a.point.max(b.point));
            let point = *middles.entry(key).or_insert_with(|| {
                points.push((points[key.0 as usize] + points[key.1 as usize]) * 0.5);
                (points.len() - 1) as u32
            });
            Corner {
                point,
                normal: (a.normal + b.normal).normalize_or(a.normal),
                uv: (a.uv + b.uv) * 0.5,
            }
        };
        let [a, b, c] = [t[0], t[1], t[2]];
        let (ab, bc, ca) = (half(a, b), half(b, c), half(c, a));
        corners.extend([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca]);
        faces.extend([(3, material); 4]);
    }
    part.corners = corners;
    part.faces = faces;
}

/// Pushes the points of `part` along the surface's normals by the height painted there. Points
/// that several corners share (at a seam, at an edge) stay one point.
fn push_out(part: &mut Part, heights: &HashMap<u32, HeightField>, by: f32) {
    let normals = Mat3::from_mat4(part.matrix).inverse().transpose();
    let back = part.matrix.inverse();
    if !normals.is_finite() || !back.is_finite() {
        return;
    }
    let mut sums = vec![(Vec3::ZERO, 0.0f32, 0u32); part.points.len()];
    for (material, corners) in part.face_corners() {
        let field = heights.get(&material);
        for c in corners {
            let s = &mut sums[c.point as usize];
            s.0 += (normals * c.normal).normalize_or_zero();
            s.1 += field.map_or(0.0, |f| f.at(c.uv));
            s.2 += 1;
        }
    }
    for (p, (n, h, count)) in part.points.iter_mut().zip(sums) {
        if count > 0 {
            let world =
                part.matrix.transform_point3(*p) + n.normalize_or_zero() * (h / count as f32) * by;
            *p = back.transform_point3(world);
        }
    }
}

/// Writes `scene` to `path`, with the textures in `files` (by the material's number in the scene)
/// on it. Returns the files written, the textures not among them.
pub fn write_model(
    path: &Path,
    format: ModelFormat,
    scene: &Scene,
    uv_set: usize,
    options: &ModelOptions,
    files: &BTreeMap<u32, MaterialFiles>,
    heights: &HashMap<u32, HeightField>,
) -> Result<Vec<PathBuf>, ModelError> {
    let subdivide = options.subdivide.min(MAX_SUBDIVISIONS);
    let triangles: u64 = scene.objects.iter().map(|o| o.triangles.len() as u64).sum();
    let count = triangles << (2 * subdivide);
    if subdivide > 0 && count > MAX_TRIANGLES {
        return Err(ModelError::TooFine(count));
    }
    let options = ModelOptions {
        polygons: options.polygons && format.has_polygons(),
        subdivide,
        ..*options
    };
    let mut parts = parts(scene, uv_set, &options);
    for part in &mut parts {
        (0..subdivide).for_each(|_| cut(part));
        if let Some(by) = options.displace {
            push_out(part, heights, by);
        }
    }
    let model = Model {
        parts,
        materials: scene.materials.iter().map(|m| m.name.clone()).collect(),
        files,
        unit: options.unit,
        dir: path.parent().unwrap_or(Path::new("")).to_owned(),
    };
    match format {
        ModelFormat::Glb | ModelFormat::Gltf => model.gltf(path, format == ModelFormat::Glb),
        ModelFormat::Fbx => model.fbx(path),
        ModelFormat::Obj => model.obj(path),
        ModelFormat::Usda => {
            let text = model.usd(&|file| model.beside(file));
            write_file(path, text.as_bytes())?;
            Ok(vec![path.to_owned()])
        }
        ModelFormat::Usdz => model.usdz(path),
    }
}

fn write_file(path: &Path, data: &[u8]) -> Result<(), ModelError> {
    std::fs::write(path, data).map_err(|source| ModelError::Io {
        path: path.to_owned(),
        source,
    })
}

fn read_file(path: &Path) -> Result<Vec<u8>, ModelError> {
    std::fs::read(path).map_err(|source| ModelError::Io {
        path: path.to_owned(),
        source,
    })
}

struct Model<'a> {
    parts: Vec<Part>,
    materials: Vec<String>,
    files: &'a BTreeMap<u32, MaterialFiles>,
    unit: f64,
    dir: PathBuf,
}

/// Faces of one material (and one UDIM tile, where the format has none).
type Slot = (u32, Option<u32>);

impl Model<'_> {
    /// A texture's name as the model's file has it: its place beside it, with `/`.
    fn beside(&self, file: &Path) -> String {
        let near = file.strip_prefix(&self.dir).unwrap_or(file);
        near.components()
            .map(|c| c.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/")
    }

    /// Whether the textures of `material` are one for each UDIM tile.
    fn tiled(&self, material: u32) -> bool {
        self.files
            .get(&material)
            .is_some_and(|f| f.files.keys().any(|(_, t)| t.is_some()))
    }

    /// Where a face belongs in a format without UDIM tiles, and what its UVs are moved by.
    fn slot(&self, material: u32, corners: &[Corner]) -> (Slot, Vec2) {
        if !self.tiled(material) {
            return ((material, None), Vec2::ZERO);
        }
        let middle = corners.iter().map(|c| c.uv).sum::<Vec2>() / corners.len() as f32;
        let (tile, _) = udim::tile_of(middle);
        ((material, Some(tile)), udim::tile_origin(tile))
    }

    /// What a slot's material is called.
    fn slot_name(&self, (material, tile): Slot) -> String {
        let name = self.materials.get(material as usize);
        let name = name.map_or("material", String::as_str);
        match tile {
            Some(t) => format!("{name}.{t}"),
            None => name.to_owned(),
        }
    }

    fn texture(&self, (material, tile): Slot, role: Role) -> Option<&PathBuf> {
        self.files.get(&material)?.files.get(&(role, tile))
    }

    fn solid(&self, material: u32) -> Solid {
        self.files.get(&material).map_or(Solid::All, |f| f.solid)
    }

    fn surface(&self, material: u32) -> cadmium_material::SurfaceSettings {
        self.files
            .get(&material)
            .map_or_else(Default::default, |f| f.surface)
    }

    /// Every slot the model has, in order.
    fn slots(&self) -> Vec<Slot> {
        let mut out: Vec<Slot> = self
            .parts
            .iter()
            .flat_map(|p| p.face_corners().map(|(m, c)| self.slot(m, c).0))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        out.dedup();
        out
    }

    fn gltf(&self, path: &Path, one_file: bool) -> Result<Vec<PathBuf>, ModelError> {
        let slots = self.slots();
        let mut bin: Vec<u8> = Vec::new();
        let (mut views, mut accessors) = (Vec::new(), Vec::new());
        let mut view = |bin: &mut Vec<u8>, data: &[u8], target: Option<u32>| {
            while !bin.len().is_multiple_of(4) {
                bin.push(0);
            }
            let mut v = json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": data.len()});
            if let Some(t) = target {
                v["target"] = json!(t);
            }
            bin.extend_from_slice(data);
            views.push(v);
            views.len() - 1
        };
        let (mut meshes, mut nodes) = (Vec::new(), Vec::new());
        for part in &self.parts {
            let mut by_slot: BTreeMap<Slot, Vec<u32>> = BTreeMap::new();
            // Vertices: every corner that differs, once.
            let mut index: HashMap<(u32, [u32; 3], [u32; 2]), u32> = HashMap::new();
            let (mut positions, mut normals, mut uvs) = (Vec::new(), Vec::new(), Vec::new());
            for (material, corners) in part.face_corners() {
                let (slot, origin) = self.slot(material, corners);
                let list = by_slot.entry(slot).or_default();
                let numbers: Vec<u32> = corners
                    .iter()
                    .map(|c| {
                        let uv = c.uv - origin;
                        let key = (c.point, bits3(c.normal), bits2(uv));
                        *index.entry(key).or_insert_with(|| {
                            positions.push(part.points[c.point as usize]);
                            normals.push(c.normal);
                            uvs.push(uv);
                            (positions.len() - 1) as u32
                        })
                    })
                    .collect();
                for k in 1..numbers.len() - 1 {
                    list.extend([numbers[0], numbers[k], numbers[k + 1]]);
                }
            }
            if positions.is_empty() {
                continue;
            }
            let (lo, hi) = positions.iter().fold(
                (Vec3::INFINITY, Vec3::NEG_INFINITY),
                |(lo, hi), p: &Vec3| (lo.min(*p), hi.max(*p)),
            );
            let mut attribute = |bin: &mut Vec<u8>, floats: Vec<f32>, kind: &str| {
                let size = if kind == "VEC3" { 3 } else { 2 };
                let data: Vec<u8> = floats.iter().flat_map(|v| v.to_le_bytes()).collect();
                let v = view(bin, &data, Some(34962));
                accessors.push(json!({
                    "bufferView": v, "componentType": 5126, "count": floats.len() / size,
                    "type": kind
                }));
                accessors.len() - 1
            };
            let flat = |v: &[Vec3]| v.iter().flat_map(|p| p.to_array()).collect::<Vec<f32>>();
            let p = attribute(&mut bin, flat(&positions), "VEC3");
            let n = attribute(&mut bin, flat(&normals), "VEC3");
            let t = attribute(
                &mut bin,
                uvs.iter().flat_map(|p| p.to_array()).collect(),
                "VEC2",
            );
            accessors[p]["min"] = json!(lo.to_array());
            accessors[p]["max"] = json!(hi.to_array());
            let mut primitives = Vec::new();
            for (slot, list) in by_slot {
                let data: Vec<u8> = list.iter().flat_map(|v| v.to_le_bytes()).collect();
                let v = view(&mut bin, &data, Some(34963));
                accessors.push(json!({
                    "bufferView": v, "componentType": 5125, "count": list.len(), "type": "SCALAR"
                }));
                primitives.push(json!({
                    "attributes": {"POSITION": p, "NORMAL": n, "TEXCOORD_0": t},
                    "indices": accessors.len() - 1,
                    "material": slots.iter().position(|s| *s == slot)
                }));
            }
            // (glTF is in metres.)
            let matrix = Mat4::from_scale(Vec3::splat(self.unit as f32)) * part.matrix;
            let mut node = json!({"name": part.name, "mesh": meshes.len()});
            if matrix != Mat4::IDENTITY {
                node["matrix"] = json!(matrix.to_cols_array());
            }
            nodes.push(node);
            meshes.push(json!({"name": part.name, "primitives": primitives}));
        }
        let mut images: Vec<Value> = Vec::new();
        let mut numbers: HashMap<PathBuf, usize> = HashMap::new();
        let mut materials = Vec::new();
        let mut extensions: Vec<String> = Vec::new();
        for &slot in &slots {
            let mut texture = |role: Role| -> Result<Option<Value>, ModelError> {
                let Some(file) = self.texture(slot, role) else {
                    return Ok(None);
                };
                let k = match numbers.get(file) {
                    Some(k) => *k,
                    None => {
                        let mut image = json!({"mimeType": "image/png"});
                        let stem = file.file_stem().unwrap_or_default().to_string_lossy();
                        image["name"] = json!(stem);
                        if one_file {
                            let data = read_file(file)?;
                            image["bufferView"] = json!(view(&mut bin, &data, None));
                        } else {
                            image["uri"] = json!(percent(&self.beside(file)));
                        }
                        images.push(image);
                        numbers.insert(file.clone(), images.len() - 1);
                        images.len() - 1
                    }
                };
                Ok(Some(json!({"index": k})))
            };
            let mut surface = json!({"metallicFactor": 0.0, "roughnessFactor": 0.5});
            let mut material = json!({"name": self.slot_name(slot), "doubleSided": true});
            if let Some(t) = texture(Role::BaseColor)? {
                surface["baseColorTexture"] = t;
            }
            if let Some(t) = texture(Role::Orm)? {
                (surface["metallicFactor"], surface["roughnessFactor"]) = (json!(1.0), json!(1.0));
                surface["metallicRoughnessTexture"] = t.clone();
                material["occlusionTexture"] = t;
            }
            if let Some(t) = texture(Role::Normal)? {
                material["normalTexture"] = t;
            }
            if let Some(t) = texture(Role::Emissive)? {
                material["emissiveTexture"] = t;
                material["emissiveFactor"] = json!([1.0, 1.0, 1.0]);
            }
            material["pbrMetallicRoughness"] = surface;
            let s = self.surface(slot.0);
            let mut more = serde_json::Map::new();
            if s.emission != 1.0 && material.get("emissiveTexture").is_some() {
                more.insert(
                    "KHR_materials_emissive_strength".into(),
                    json!({"emissiveStrength": s.emission}),
                );
            }
            if (s.ior - 1.5).abs() > 1e-4 {
                more.insert("KHR_materials_ior".into(), json!({"ior": s.ior}));
            }
            if let Some(t) = texture(Role::Specular)? {
                more.insert(
                    "KHR_materials_specular".into(),
                    json!({"specularFactor": 1.0, "specularTexture": t, "specularColorTexture": t}),
                );
            }
            if let Some(t) = texture(Role::Coat)? {
                let mut coat = json!({
                    "clearcoatFactor": 1.0, "clearcoatTexture": t,
                    "clearcoatRoughnessFactor": 1.0, "clearcoatRoughnessTexture": t
                });
                if s.coat_relief > 0.5
                    && let Some(n) = material.get("normalTexture")
                {
                    coat["clearcoatNormalTexture"] = n.clone();
                }
                more.insert("KHR_materials_clearcoat".into(), coat);
            }
            if let Some(t) = texture(Role::Sheen)? {
                more.insert(
                    "KHR_materials_sheen".into(),
                    json!({
                        "sheenColorFactor": [1.0, 1.0, 1.0], "sheenColorTexture": t,
                        "sheenRoughnessFactor": 1.0, "sheenRoughnessTexture": t
                    }),
                );
            }
            if let Some(t) = texture(Role::Transmission)? {
                more.insert(
                    "KHR_materials_transmission".into(),
                    json!({"transmissionFactor": 1.0, "transmissionTexture": t}),
                );
                if !s.thin_walled {
                    // (A thickness of anything but 0 says that it is not a sheet; who follows light
                    // through it finds how thick it is.)
                    more.insert(
                        "KHR_materials_volume".into(),
                        json!({"thicknessFactor": 0.01}),
                    );
                }
                if s.dispersion > 0.0 {
                    let spread = 20.0 * s.dispersion / s.abbe_number;
                    more.insert(
                        "KHR_materials_dispersion".into(),
                        json!({"dispersion": spread}),
                    );
                }
            }
            if let Some(t) = texture(Role::ThinFilm)? {
                more.insert(
                    "KHR_materials_iridescence".into(),
                    json!({
                        "iridescenceFactor": 1.0, "iridescenceTexture": t,
                        "iridescenceIor": s.thin_film_ior,
                        "iridescenceThicknessMinimum": 0.0, "iridescenceThicknessMaximum": 1000.0,
                        "iridescenceThicknessTexture": t
                    }),
                );
            }
            if let Some(t) = texture(Role::Anisotropy)? {
                more.insert(
                    "KHR_materials_anisotropy".into(),
                    json!({"anisotropyStrength": 1.0, "anisotropyTexture": t}),
                );
            }
            for name in more.keys() {
                if !extensions.contains(name) {
                    extensions.push(name.clone());
                }
            }
            if !more.is_empty() {
                material["extensions"] = Value::Object(more);
            }
            match self.solid(slot.0) {
                Solid::All => {}
                Solid::CutOut => material["alphaMode"] = json!("MASK"),
                Solid::Blended => material["alphaMode"] = json!("BLEND"),
            }
            materials.push(material);
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let mut buffer = json!({"byteLength": bin.len()});
        let bin_path = path.with_extension("bin");
        if !one_file {
            let name = bin_path.file_name().unwrap_or_default().to_string_lossy();
            buffer["uri"] = json!(percent(&name));
        }
        let mut doc = json!({
            "asset": {"version": "2.0", "generator": concat!("Cadmium ", env!("CARGO_PKG_VERSION"))},
            "scene": 0,
            "scenes": [{"nodes": (0..nodes.len()).collect::<Vec<_>>()}],
            "nodes": nodes,
            "meshes": meshes,
            "materials": materials,
            "accessors": accessors,
            "bufferViews": views,
            "buffers": [buffer],
        });
        if !extensions.is_empty() {
            doc["extensionsUsed"] = json!(extensions);
        }
        if !images.is_empty() {
            let textures: Vec<Value> = (0..images.len())
                .map(|k| json!({"source": k, "sampler": 0}))
                .collect();
            doc["textures"] = json!(textures);
            doc["images"] = json!(images);
            doc["samplers"] = json!([{
                "magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497
            }]);
        }
        if !one_file {
            let text = serde_json::to_string_pretty(&doc)
                .map_err(|e| ModelError::Format(e.to_string()))?;
            write_file(path, text.as_bytes())?;
            write_file(&bin_path, &bin)?;
            return Ok(vec![path.to_owned(), bin_path]);
        }
        let mut text = serde_json::to_vec(&doc).map_err(|e| ModelError::Format(e.to_string()))?;
        while text.len() % 4 != 0 {
            text.push(b' ');
        }
        let total = 12 + 8 + text.len() + 8 + bin.len();
        let Ok(total) = u32::try_from(total) else {
            return Err(ModelError::Format(
                "a .glb file can hold 4 GB at most: export glTF with files beside it, or smaller textures".into(),
            ));
        };
        let mut out = Vec::with_capacity(total as usize);
        out.extend(b"glTF");
        for v in [2, total, text.len() as u32] {
            out.extend(v.to_le_bytes());
        }
        out.extend(b"JSON");
        out.extend(text);
        out.extend((bin.len() as u32).to_le_bytes());
        out.extend(b"BIN\0");
        out.extend(bin);
        write_file(path, &out)?;
        Ok(vec![path.to_owned()])
    }

    fn obj(&self, path: &Path) -> Result<Vec<PathBuf>, ModelError> {
        let library = path.with_extension("mtl");
        let library_name = library.file_name().unwrap_or_default().to_string_lossy();
        let mut o = format!(
            "# Cadmium {}\nmtllib {library_name}\n",
            env!("CARGO_PKG_VERSION")
        );
        let (mut v0, mut vt0, mut vn0) = (1usize, 1usize, 1usize);
        for part in &self.parts {
            let _ = writeln!(o, "o {}", one_word(&part.name));
            let normals = Mat3::from_mat4(part.matrix).inverse().transpose();
            // (Written where it stands: a mirrored object's faces go round the other way.)
            let mirrored = part.matrix.determinant() < 0.0;
            for p in &part.points {
                let p = part.matrix.transform_point3(*p);
                let _ = writeln!(o, "v {} {} {}", p.x, p.y, p.z);
            }
            let (mut vt, mut vn) = (HashMap::new(), HashMap::new());
            let (mut uv_lines, mut normal_lines) = (String::new(), String::new());
            let mut faces = String::new();
            let mut shown: Option<Slot> = None;
            for (material, corners) in part.face_corners() {
                let (slot, origin) = self.slot(material, corners);
                if shown != Some(slot) {
                    let _ = writeln!(faces, "usemtl {}", one_word(&self.slot_name(slot)));
                    shown = Some(slot);
                }
                faces.push('f');
                let mut write = |c: &Corner| {
                    let uv = c.uv - origin;
                    let count = vt.len();
                    let t = *vt.entry(bits2(uv)).or_insert_with(|| {
                        // OBJ has the origin at the bottom left.
                        let _ = writeln!(uv_lines, "vt {} {}", uv.x, 1.0 - uv.y);
                        count
                    });
                    let count = vn.len();
                    let n = *vn.entry(bits3(c.normal)).or_insert_with(|| {
                        let n = (normals * c.normal).normalize_or(c.normal);
                        let _ = writeln!(normal_lines, "vn {} {} {}", n.x, n.y, n.z);
                        count
                    });
                    let p = c.point as usize;
                    let _ = write!(faces, " {}/{}/{}", v0 + p, vt0 + t, vn0 + n);
                };
                if mirrored {
                    // (From the same corner on, so that it is cut into the same triangles.)
                    corners[..1]
                        .iter()
                        .chain(corners[1..].iter().rev())
                        .for_each(&mut write);
                } else {
                    corners.iter().for_each(&mut write);
                }
                faces.push('\n');
            }
            v0 += part.points.len();
            vt0 += vt.len();
            vn0 += vn.len();
            o.push_str(&uv_lines);
            o.push_str(&normal_lines);
            o.push_str(&faces);
        }
        let mut m = String::new();
        for slot in self.slots() {
            let _ = writeln!(m, "newmtl {}", one_word(&self.slot_name(slot)));
            m.push_str("Kd 1 1 1\nKs 0.5 0.5 0.5\n");
            // (Roughness and metallic by the usual extension for physically based materials.)
            for (role, names) in [
                (Role::BaseColor, &["map_Kd"][..]),
                (Role::Roughness, &["map_Pr"]),
                (Role::Metallic, &["map_Pm"]),
                (Role::Emissive, &["map_Ke"]),
                (Role::Normal, &["map_Bump -bm 1", "norm"]),
                (Role::Opacity, &["map_d"]),
            ] {
                let Some(file) = self.texture(slot, role) else {
                    continue;
                };
                if role == Role::Opacity && self.solid(slot.0) == Solid::All {
                    continue;
                }
                match role {
                    Role::Emissive => m.push_str("Ke 1 1 1\n"),
                    Role::Roughness => m.push_str("Pr 1\n"),
                    Role::Metallic => m.push_str("Pm 1\n"),
                    _ => {}
                }
                for name in names {
                    let _ = writeln!(m, "{name} {}", self.beside(file));
                }
            }
            m.push('\n');
        }
        write_file(path, o.as_bytes())?;
        write_file(&library, m.as_bytes())?;
        Ok(vec![path.to_owned(), library.clone()])
    }

    /// The model as USD text; `place` says what a texture is called in it.
    fn usd(&self, place: &dyn Fn(&Path) -> String) -> String {
        let mut o = format!(
            "#usda 1.0\n(\n    defaultPrim = \"Model\"\n    doc = \"Cadmium {}\"\n    metersPerUnit = {}\n    upAxis = \"Y\"\n)\n\ndef Xform \"Model\" (\n    kind = \"component\"\n)\n{{\n",
            env!("CARGO_PKG_VERSION"),
            self.unit
        );
        let mut used = std::collections::HashSet::from(["Materials".to_owned()]);
        let mut taken = std::collections::HashSet::new();
        let materials: Vec<String> = self
            .materials
            .iter()
            .map(|m| unique(&mut taken, prim(m)))
            .collect();
        for part in &self.parts {
            let name = unique(&mut used, prim(&part.name));
            self.usd_mesh(&mut o, part, &name, &materials);
        }
        o.push_str("    def Scope \"Materials\"\n    {\n");
        let there: std::collections::BTreeSet<u32> = self.slots().iter().map(|s| s.0).collect();
        for m in there {
            if let Some(name) = materials.get(m as usize) {
                self.usd_material(&mut o, m, name, place);
            }
        }
        o.push_str("    }\n}\n");
        o
    }

    fn usd_mesh(&self, o: &mut String, part: &Part, name: &str, materials: &[String]) {
        fn list(o: &mut String, items: impl Iterator<Item = String>) {
            o.push('[');
            for (k, item) in items.enumerate() {
                if k > 0 {
                    o.push_str(", ");
                }
                o.push_str(&item);
            }
            o.push_str("]\n");
        }
        // The material most faces have is the mesh's; others are subsets of its faces.
        let mut of: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (f, (_, m)) in part.faces.iter().enumerate() {
            of.entry(*m).or_default().push(f);
        }
        let _ = writeln!(
            o,
            "    def Mesh \"{name}\" (\n        prepend apiSchemas = [\"MaterialBindingAPI\"]\n    )\n    {{"
        );
        let (lo, hi) = part
            .points
            .iter()
            .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(*p), hi.max(*p))
            });
        let triple = |v: Vec3| format!("({}, {}, {})", v.x, v.y, v.z);
        if !part.points.is_empty() {
            let _ = writeln!(
                o,
                "        float3[] extent = [{}, {}]",
                triple(lo),
                triple(hi)
            );
        }
        o.push_str("        uniform bool doubleSided = 1\n        int[] faceVertexCounts = ");
        list(o, part.faces.iter().map(|f| f.0.to_string()));
        o.push_str("        int[] faceVertexIndices = ");
        list(o, part.corners.iter().map(|c| c.point.to_string()));
        o.push_str("        point3f[] points = ");
        list(o, part.points.iter().map(|p| triple(*p)));
        o.push_str("        normal3f[] normals = ");
        list(o, part.corners.iter().map(|c| triple(c.normal)));
        o.truncate(o.trim_end().len());
        o.push_str(" (\n            interpolation = \"faceVarying\"\n        )\n");
        // Each UV once, and which one a corner has.
        let mut index: HashMap<[u32; 2], usize> = HashMap::new();
        let mut uvs = Vec::new();
        let which: Vec<usize> = part
            .corners
            .iter()
            .map(|c| {
                *index.entry(bits2(c.uv)).or_insert_with(|| {
                    uvs.push(c.uv);
                    uvs.len() - 1
                })
            })
            .collect();
        o.push_str("        texCoord2f[] primvars:st = ");
        list(o, uvs.iter().map(|p| format!("({}, {})", p.x, 1.0 - p.y)));
        o.truncate(o.trim_end().len());
        o.push_str(" (\n            interpolation = \"faceVarying\"\n        )\n        int[] primvars:st:indices = ");
        list(o, which.iter().map(usize::to_string));
        o.push_str("        uniform token subdivisionScheme = \"none\"\n");
        if part.matrix != Mat4::IDENTITY {
            // (Rows of the transposed matrix: USD's vectors are rows.)
            let rows = part.matrix.to_cols_array_2d().map(|c| {
                let [a, b, c, d] = c;
                format!("({a}, {b}, {c}, {d})")
            });
            let _ = writeln!(
                o,
                "        matrix4d xformOp:transform = ( {} )\n        uniform token[] xformOpOrder = [\"xformOp:transform\"]",
                rows.join(", ")
            );
        }
        let bind = |o: &mut String, m: u32, indent: &str| {
            if let Some(name) = materials.get(m as usize) {
                let _ = writeln!(
                    o,
                    "{indent}rel material:binding = </Model/Materials/{name}>"
                );
            }
        };
        if let [(m, _)] = of.iter().collect::<Vec<_>>()[..] {
            bind(o, *m, "        ");
        } else {
            o.push_str(
                "        uniform token subsetFamily:materialBind:familyType = \"partition\"\n",
            );
            for (m, faces) in &of {
                let name = materials
                    .get(*m as usize)
                    .map_or("material", String::as_str);
                let _ = write!(
                    o,
                    "\n        def GeomSubset \"{name}\" (\n            prepend apiSchemas = [\"MaterialBindingAPI\"]\n        )\n        {{\n            uniform token elementType = \"face\"\n            uniform token familyName = \"materialBind\"\n            int[] indices = "
                );
                list(o, faces.iter().map(usize::to_string));
                bind(o, *m, "            ");
                o.push_str("        }\n");
            }
        }
        o.push_str("    }\n\n");
    }

    fn usd_material(&self, o: &mut String, m: u32, name: &str, place: &dyn Fn(&Path) -> String) {
        let at = format!("/Model/Materials/{name}");
        // One file for a role, UDIM tiles as one with a mark for the tile's number.
        let file = |role: Role| -> Option<String> {
            let files = &self.files.get(&m)?.files;
            let ((_, tile), path) = files.iter().find(|((r, _), _)| *r == role)?;
            let name = place(path);
            Some(match tile {
                Some(t) => {
                    let (dir, base) = name.rsplit_once('/').unwrap_or(("", &name));
                    // (The last: a material may have the number in its name.)
                    let number = t.to_string();
                    let base = match base.rfind(&number) {
                        Some(at) => {
                            format!("{}<UDIM>{}", &base[..at], &base[at + number.len()..])
                        }
                        None => base.to_owned(),
                    };
                    if dir.is_empty() {
                        base
                    } else {
                        format!("{dir}/{base}")
                    }
                }
                None => name,
            })
        };
        let solid = self.solid(m);
        let _ = writeln!(
            o,
            "        def Material \"{name}\"\n        {{\n            token outputs:surface.connect = <{at}/Surface.outputs:surface>\n            token outputs:mtlx:surface.connect = <{at}/OpenPBR.outputs:out>\n\n            def Shader \"Surface\"\n            {{\n                uniform token info:id = \"UsdPreviewSurface\""
        );
        let mut nodes: Vec<(&str, String, &str, &str)> = Vec::new();
        let input = |o: &mut String, line: String| {
            let _ = writeln!(o, "                {line}");
        };
        if let Some(f) = file(Role::BaseColor) {
            input(
                o,
                format!("color3f inputs:diffuseColor.connect = <{at}/BaseColor.outputs:rgb>"),
            );
            if solid != Solid::All {
                input(
                    o,
                    format!("float inputs:opacity.connect = <{at}/BaseColor.outputs:a>"),
                );
            }
            if solid == Solid::CutOut {
                input(o, "float inputs:opacityThreshold = 0.5".into());
            }
            nodes.push((
                "BaseColor",
                f,
                "sRGB",
                "float3 outputs:rgb\n                float outputs:a",
            ));
        }
        if let Some(f) = file(Role::Orm) {
            for (what, part) in [("occlusion", "r"), ("roughness", "g"), ("metallic", "b")] {
                input(
                    o,
                    format!(
                        "float inputs:{what}.connect = <{at}/OcclusionRoughnessMetallic.outputs:{part}>"
                    ),
                );
            }
            nodes.push((
                "OcclusionRoughnessMetallic",
                f,
                "raw",
                "float outputs:r\n                float outputs:g\n                float outputs:b",
            ));
        }
        if let Some(f) = file(Role::Normal) {
            input(
                o,
                format!("normal3f inputs:normal.connect = <{at}/Normal.outputs:rgb>"),
            );
            nodes.push((
                "Normal",
                f,
                "raw",
                "float4 inputs:scale = (2, 2, 2, 1)\n                float4 inputs:bias = (-1, -1, -1, 0)\n                float3 outputs:rgb",
            ));
        }
        if let Some(f) = file(Role::Emissive) {
            input(
                o,
                format!("color3f inputs:emissiveColor.connect = <{at}/Emissive.outputs:rgb>"),
            );
            nodes.push(("Emissive", f, "sRGB", "float3 outputs:rgb"));
        }
        if let Some(f) = file(Role::Coat) {
            for (what, part) in [("clearcoat", "r"), ("clearcoatRoughness", "g")] {
                input(
                    o,
                    format!("float inputs:{what}.connect = <{at}/Coat.outputs:{part}>"),
                );
            }
            nodes.push((
                "Coat",
                f,
                "raw",
                "float outputs:r\n                float outputs:g",
            ));
        }
        let s = self.surface(m);
        if (s.ior - 1.5).abs() > 1e-4 {
            input(o, format!("float inputs:ior = {}", s.ior));
        }
        o.push_str("                token outputs:surface\n            }\n");
        if !nodes.is_empty() {
            o.push_str("\n            def Shader \"UVs\"\n            {\n                uniform token info:id = \"UsdPrimvarReader_float2\"\n                string inputs:varname = \"st\"\n                float2 outputs:result\n            }\n");
        }
        for (node, file, space, rest) in nodes {
            let _ = writeln!(
                o,
                "\n            def Shader \"{node}\"\n            {{\n                uniform token info:id = \"UsdUVTexture\"\n                asset inputs:file = @{file}@\n                token inputs:sourceColorSpace = \"{space}\"\n                float2 inputs:st.connect = <{at}/UVs.outputs:result>\n                token inputs:wrapS = \"repeat\"\n                token inputs:wrapT = \"repeat\"\n                {rest}\n            }}"
            );
        }
        self.usd_openpbr(o, m, &at, &file);
        o.push_str("        }\n\n");
    }

    /// The material as OpenPBR in MaterialX's nodes, for programs that know those.
    fn usd_openpbr(&self, o: &mut String, m: u32, at: &str, file: &dyn Fn(Role) -> Option<String>) {
        let s = self.surface(m);
        let mut inputs: Vec<String> = Vec::new();
        let mut nodes: Vec<String> = Vec::new();
        let shader = |name: &str, id: &str, body: &str| {
            format!(
                "\n            def Shader \"{name}\"\n            {{\n                uniform token info:id = \"{id}\"\n{body}            }}\n"
            )
        };
        let line = |text: String| format!("                {text}\n");
        // A texture read as four numbers, and the numbers one by one.
        let mut image = |name: &str, path: &str, color: bool| {
            let kind = if color { "color4" } else { "vector4" };
            let space = if color {
                " (\n                    colorSpace = \"srgb_texture\"\n                )"
            } else {
                ""
            };
            nodes.push(shader(
                &format!("Read{name}"),
                &format!("ND_image_{kind}"),
                &(line(format!("asset inputs:file = @{path}@{space}"))
                    + &line(format!(
                        "float2 inputs:texcoord.connect = <{at}/Place.outputs:out>"
                    ))
                    + &line(format!("{kind}f outputs:out").replace("vector4f", "float4"))),
            ));
            let parts = if color {
                ["r", "g", "b", "a"]
            } else {
                ["x", "y", "z", "w"]
            };
            let input = if color { "color4f" } else { "float4" };
            nodes.push(shader(
                &format!("Split{name}"),
                &format!("ND_separate4_{kind}"),
                &(line(format!(
                    "{input} inputs:in.connect = <{at}/Read{name}.outputs:out>"
                )) + &parts
                    .iter()
                    .map(|p| line(format!("float outputs:out{p}")))
                    .collect::<String>()),
            ));
            if color {
                nodes.push(shader(
                    &format!("Color{name}"),
                    "ND_convert_color4_color3",
                    &(line(format!(
                        "color4f inputs:in.connect = <{at}/Read{name}.outputs:out>"
                    )) + &line("color3f outputs:out".into())),
                ));
            }
        };
        let color = |what: &str, name: &str| {
            format!("color3f inputs:{what}.connect = <{at}/Color{name}.outputs:out>")
        };
        let value = |what: &str, name: &str, part: &str| {
            format!("float inputs:{what}.connect = <{at}/Split{name}.outputs:out{part}>")
        };
        if let Some(f) = file(Role::BaseColor) {
            image("Base", &f, true);
            inputs.push(color("base_color", "Base"));
            if self.solid(m) != Solid::All {
                inputs.push(value("geometry_opacity", "Base", "a"));
            }
        }
        if let Some(f) = file(Role::Orm) {
            image("Orm", &f, false);
            inputs.push(value("specular_roughness", "Orm", "y"));
            inputs.push(value("base_metalness", "Orm", "z"));
        }
        for (role, name, what, weight) in [
            (
                Role::Specular,
                "Specular",
                "specular_color",
                "specular_weight",
            ),
            (Role::Fuzz, "Fuzz", "fuzz_color", "fuzz_weight"),
            (
                Role::Subsurface,
                "Subsurface",
                "subsurface_color",
                "subsurface_weight",
            ),
            (
                Role::Transmission,
                "Transmission",
                "transmission_color",
                "transmission_weight",
            ),
        ] {
            if let Some(f) = file(role) {
                image(name, &f, true);
                inputs.push(color(what, name));
                inputs.push(value(weight, name, "a"));
            }
        }
        if let Some(f) = file(Role::CoatColor) {
            image("CoatTint", &f, true);
            inputs.push(color("coat_color", "CoatTint"));
        }
        for (role, name, parts) in [
            (
                Role::Coat,
                "CoatValues",
                [("coat_weight", "x"), ("coat_roughness", "y")].as_slice(),
            ),
            (
                Role::FuzzRoughness,
                "FuzzValues",
                &[("fuzz_roughness", "x")],
            ),
            (
                Role::Anisotropy,
                "Stretch",
                &[("specular_roughness_anisotropy", "z")],
            ),
            (
                Role::ThinFilm,
                "Film",
                &[("thin_film_weight", "x"), ("thin_film_thickness", "y")],
            ),
        ] {
            if let Some(f) = file(role) {
                image(name, &f, false);
                inputs.extend(parts.iter().map(|(what, part)| value(what, name, part)));
            }
        }
        if let Some(f) = file(Role::Emissive) {
            image("Emission", &f, true);
            inputs.push(color("emission_color", "Emission"));
            // (In nits: white paper on a bright day is about as bright as this.)
            inputs.push(format!(
                "float inputs:emission_luminance = {}",
                1000.0 * s.emission
            ));
        }
        if let Some(f) = file(Role::Normal) {
            nodes.push(shader(
                "ReadNormal",
                "ND_image_vector3",
                &(line(format!("asset inputs:file = @{f}@"))
                    + &line(format!(
                        "float2 inputs:texcoord.connect = <{at}/Place.outputs:out>"
                    ))
                    + &line("float3 outputs:out".into())),
            ));
            nodes.push(shader(
                "Relief",
                "ND_normalmap_float",
                &(line(format!(
                    "float3 inputs:in.connect = <{at}/ReadNormal.outputs:out>"
                )) + &line("float3 outputs:out".into())),
            ));
            inputs.push(format!(
                "float3 inputs:geometry_normal.connect = <{at}/Relief.outputs:out>"
            ));
            if s.coat_relief > 0.5 {
                inputs.push(format!(
                    "float3 inputs:geometry_coat_normal.connect = <{at}/Relief.outputs:out>"
                ));
            }
        }
        if !nodes.is_empty() {
            nodes.push(shader(
                "Place",
                "ND_geompropvalue_vector2",
                &(line("string inputs:geomprop = \"st\"".into())
                    + &line("float2 outputs:out".into())),
            ));
        }
        for (what, v) in [
            ("specular_ior", s.ior),
            ("base_diffuse_roughness", s.diffuse_roughness),
            ("coat_ior", s.coat_ior),
            ("coat_darkening", s.coat_darkening),
            ("transmission_depth", s.transmission_depth),
            (
                "transmission_scatter_anisotropy",
                s.transmission_scatter_anisotropy,
            ),
            ("transmission_dispersion_scale", s.dispersion),
            ("transmission_dispersion_abbe_number", s.abbe_number),
            ("subsurface_radius", s.subsurface_radius),
            ("subsurface_scatter_anisotropy", s.subsurface_anisotropy),
            ("thin_film_ior", s.thin_film_ior),
        ] {
            inputs.push(format!("float inputs:{what} = {v}"));
        }
        for (what, [r, g, b]) in [
            ("transmission_scatter", s.transmission_scatter),
            ("subsurface_radius_scale", s.subsurface_radius_scale),
        ] {
            inputs.push(format!("color3f inputs:{what} = ({r}, {g}, {b})"));
        }
        inputs.push(format!(
            "bool inputs:geometry_thin_walled = {}",
            u8::from(s.thin_walled)
        ));
        let body: String = inputs.into_iter().map(line).collect();
        let _ = write!(
            o,
            "{}{}",
            shader(
                "OpenPBR",
                "ND_open_pbr_surface_surfaceshader",
                &(body + &line("token outputs:out".into())),
            ),
            nodes.concat()
        );
    }

    /// The USD text and its textures in one archive: uncompressed, each file starting at a
    /// multiple of 64 bytes, the text first.
    fn usdz(&self, path: &Path) -> Result<Vec<PathBuf>, ModelError> {
        let name = |file: &Path| {
            let name = file.file_name().unwrap_or_default().to_string_lossy();
            format!("textures/{name}")
        };
        let text = self.usd(&name);
        let io = |source| ModelError::Io {
            path: path.to_owned(),
            source,
        };
        let out = std::fs::File::create(path).map_err(io)?;
        let mut zip = Archive::new(std::io::BufWriter::new(out));
        zip.add("model.usda", text.as_bytes()).map_err(io)?;
        let mut done = std::collections::HashSet::new();
        for file in self.files.values().flat_map(|f| f.files.values()) {
            if done.insert(name(file)) {
                zip.add(&name(file), &read_file(file)?).map_err(io)?;
            }
        }
        zip.finish().map_err(io)?;
        Ok(vec![path.to_owned()])
    }
}

/// A ZIP archive as USDZ wants it: nothing compressed, and every file's data at a multiple of 64
/// bytes.
struct Archive<W: Write + Seek> {
    out: W,
    directory: Vec<u8>,
    count: u16,
}

impl<W: Write + Seek> Archive<W> {
    fn new(out: W) -> Self {
        Archive {
            out,
            directory: Vec::new(),
            count: 0,
        }
    }

    fn add(&mut self, name: &str, data: &[u8]) -> std::io::Result<()> {
        let too_large = || std::io::Error::other("a .usdz file can hold 4 GB at most");
        let at = self.out.stream_position()?;
        let size = u32::try_from(data.len()).map_err(|_| too_large())?;
        let at32 = u32::try_from(at + data.len() as u64 + 1024)
            .map(|_| at as u32)
            .map_err(|_| too_large())?;
        // The extra field fills up to where the data may start.
        let start = at + 30 + name.len() as u64;
        let mut extra = (64 - start % 64) % 64;
        if extra > 0 && extra < 4 {
            extra += 64;
        }
        let crc = crc32(data);
        let mut head = Vec::new();
        for v in [20u16, 0x800, 0, 0, 0x21] {
            head.extend(v.to_le_bytes());
        }
        for v in [crc, size, size] {
            head.extend(v.to_le_bytes());
        }
        head.extend((name.len() as u16).to_le_bytes());
        self.out.write_all(b"PK\x03\x04")?;
        self.out.write_all(&head)?;
        self.out.write_all(&(extra as u16).to_le_bytes())?;
        self.out.write_all(name.as_bytes())?;
        if extra >= 4 {
            // (A field of our own that says nothing.)
            self.out.write_all(&0x1986u16.to_le_bytes())?;
            self.out.write_all(&(extra as u16 - 4).to_le_bytes())?;
            self.out.write_all(&vec![0; extra as usize - 4])?;
        }
        self.out.write_all(data)?;
        self.directory.extend(b"PK\x01\x02");
        self.directory.extend(20u16.to_le_bytes());
        self.directory.extend(&head);
        // No extra field, comment, disk or attributes.
        self.directory.extend([0; 12]);
        self.directory.extend(at32.to_le_bytes());
        self.directory.extend(name.as_bytes());
        self.count += 1;
        Ok(())
    }

    fn finish(mut self) -> std::io::Result<()> {
        let at = self.out.stream_position()? as u32;
        self.out.write_all(&self.directory)?;
        self.out.write_all(b"PK\x05\x06\0\0\0\0")?;
        self.out.write_all(&self.count.to_le_bytes())?;
        self.out.write_all(&self.count.to_le_bytes())?;
        self.out
            .write_all(&(self.directory.len() as u32).to_le_bytes())?;
        self.out.write_all(&at.to_le_bytes())?;
        self.out.write_all(&[0, 0])?;
        self.out.flush()
    }
}

fn crc32(data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    !data.iter().fold(!0, |c, b| {
        TABLE[((c ^ u32::from(*b)) & 0xFF) as usize] ^ (c >> 8)
    })
}

/// A name without spaces, for formats that end it at one.
fn one_word(name: &str) -> String {
    let name = name.trim();
    if name.is_empty() {
        return "unnamed".into();
    }
    name.replace(char::is_whitespace, "_")
}

/// A name a USD prim can have.
fn prim(name: &str) -> String {
    let mut out: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    if out.is_empty() || out.starts_with(|c: char| c.is_ascii_digit()) {
        out.insert(0, '_');
    }
    out
}

fn unique(used: &mut std::collections::HashSet<String>, name: String) -> String {
    let mut out = name.clone();
    let mut n = 1;
    while !used.insert(out.clone()) {
        out = format!("{name}_{n}");
        n += 1;
    }
    out
}

/// A file name as part of an address.
fn percent(name: &str) -> String {
    let mut out = String::new();
    for b in name.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~/".contains(&b) {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

/// How solid what `opacity` (0 to 65535) says is, where `valid`.
pub fn solidity(opacity: &[u16], valid: &[bool]) -> Solid {
    let (mut holes, mut between) = (0usize, 0usize);
    for (o, _) in opacity.iter().zip(valid).filter(|(_, v)| **v) {
        match *o {
            0..=1000 => holes += 1,
            64_500.. => {}
            _ => between += 1,
        }
    }
    // (The soft rim of a hard-edged hole is a small part of it.)
    if holes + between == 0 {
        Solid::All
    } else if between * 5 < holes {
        Solid::CutOut
    } else {
        Solid::Blended
    }
}

/// The area of UV space `scene`'s faces cover, for telling models apart in tests.
#[cfg(test)]
fn uv_area(scene: &Scene) -> f32 {
    scene
        .objects
        .iter()
        .flat_map(|o| {
            o.triangles.iter().map(|t| {
                cadmium_mesh::uv_raster::signed_area2(t.map(|i| o.uv_sets[0][i as usize])).abs()
            })
        })
        .sum()
}

#[cfg(test)]
mod tests;
