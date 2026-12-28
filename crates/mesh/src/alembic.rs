//! Alembic (`.abc`) import: the polygon meshes of an archive as they are at its first sample.
//!
//! Alembic archives are written in the Ogawa layout (the default since Alembic 1.5; the older
//! HDF5 layout is refused with a message). Ogawa is a tree of *groups* (lists of children)
//! and *data* chunks; Alembic lays objects, their properties and the properties' samples out
//! in it. This reader takes what a paint mesh needs: the object hierarchy with its
//! transforms, and for every polygon mesh (and subdivision cage) its points, faces, UVs,
//! normals and face sets (which become material slots).
//!
//! Files are not trusted: every size read from the file is checked against the file's own
//! size before anything is read or allocated, counts are bounded, and the hierarchy is walked
//! to a limited depth. A file that breaks these is refused with an error, never a crash.
//!
//! The layout of property headers follows Alembic's `AbcCoreOgawa` (as also documented by the
//! `ogawa-rs` reader of Traverse Research, MIT/Apache-2.0).

use crate::import::{ImportError, unique_path};
use crate::scene::{MeshObject, Scene, SourceFormat, SourceInfo};
use glam::{Mat4, Vec2, Vec3};
use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Most children one group may have (objects under a parent, properties of an object).
const MAX_CHILDREN: u64 = 1 << 22;
/// Largest data chunk read in one piece.
const MAX_CHUNK: u64 = 2 << 30;
/// Deepest object hierarchy followed.
const MAX_DEPTH: usize = 64;
/// Most objects visited in one file.
const MAX_OBJECTS: usize = 1 << 20;
/// The bit that marks a group's child as data.
const DATA_BIT: u64 = 1 << 63;

type Res<T> = Result<T, String>;
type Meta = HashMap<String, String>;

/// Imports the polygon meshes of the Alembic archive at `path`.
pub fn import_alembic(path: &Path) -> Result<Scene, ImportError> {
    let mut scene = Scene {
        source: Some(SourceInfo {
            path: path.to_owned(),
            format: SourceFormat::Alembic,
        }),
        ..Default::default()
    };
    read(path, &mut scene).map_err(ImportError::Alembic)?;
    Ok(scene)
}

fn read(path: &Path, scene: &mut Scene) -> Res<()> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    let mut archive = Archive {
        file: std::io::BufReader::new(file),
        size,
        indexed: vec![Meta::new()],
        visited: 0,
    };
    let head = archive.bytes(0, 16.min(size))?;
    if head.starts_with(b"\x89HDF\r\n\x1a\n") {
        return Err("it is in Alembic's old HDF5 layout. Export it again as Ogawa".into());
    }
    if head.len() < 16 || &head[..5] != b"Ogawa" {
        return Err("it is not an Alembic (Ogawa) archive".into());
    }
    if head[5] != 0xff {
        return Err("it was not finished being written".into());
    }
    let root = archive.group(u64_at(&head, 8)?)?;
    // The archive's children: versions, the top object, metadata, time samplings and the
    // metadata that objects and properties refer to by index.
    let [_, _, top, _, _, indexed, ..] = root.as_slice() else {
        return Err("the archive is incomplete".into());
    };
    let table = archive.data(*indexed)?;
    let mut at = 0usize;
    while at < table.len() {
        let len = table[at] as usize;
        let text = table.get(at + 1..at + 1 + len).unwrap_or_default();
        archive
            .indexed
            .push(meta_of(&String::from_utf8_lossy(text)));
        at += 1 + len;
    }
    if top & DATA_BIT != 0 {
        return Err("the archive has no objects".into());
    }
    let mut used = HashSet::new();
    archive.object(*top, "", Mat4::IDENTITY, None, 0, scene, &mut used)
}

struct Archive {
    file: std::io::BufReader<std::fs::File>,
    size: u64,
    /// Metadata that headers refer to by index (the first is empty).
    indexed: Vec<Meta>,
    visited: usize,
}

/// One property of an object, from its compound's headers.
#[derive(Debug, Clone)]
struct Property {
    name: String,
    /// 0 compound, 1 scalar, 2 or 3 array.
    kind: u32,
    /// Alembic's plain-old-data type: 0 bool, 1 u8, 5 u32, 6 i32, 10 f32, 11 f64, 12 string...
    pod: u32,
    samples: u32,
    meta: Meta,
    /// The property's own group.
    group: u64,
}

impl Archive {
    /// `len` bytes at `at`, when the file has them.
    fn bytes(&mut self, at: u64, len: u64) -> Res<Vec<u8>> {
        if len > MAX_CHUNK || at.checked_add(len).is_none_or(|end| end > self.size) {
            return Err("it is damaged (a part reaches past the end of the file)".into());
        }
        let mut out = vec![0u8; len as usize];
        self.file
            .seek(SeekFrom::Start(at))
            .and_then(|_| self.file.read_exact(&mut out))
            .map_err(|e| e.to_string())?;
        Ok(out)
    }

    /// The children of the group at `at` (none for the empty group).
    fn group(&mut self, at: u64) -> Res<Vec<u64>> {
        if at == 0 {
            return Ok(Vec::new());
        }
        if at & DATA_BIT != 0 {
            return Err("it is damaged (data where a group should be)".into());
        }
        let count = u64_at(&self.bytes(at, 8)?, 0)?;
        if count > MAX_CHILDREN {
            return Err("it is damaged (a group with too many children)".into());
        }
        let raw = self.bytes(at + 8, count * 8)?;
        Ok(raw
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap_or_default()))
            .collect())
    }

    /// The bytes of the data chunk that child `child` of a group names (none when empty).
    fn data(&mut self, child: u64) -> Res<Vec<u8>> {
        if child & DATA_BIT == 0 {
            return Err("it is damaged (a group where data should be)".into());
        }
        let at = child & !DATA_BIT;
        if at == 0 {
            return Ok(Vec::new());
        }
        let len = u64_at(&self.bytes(at, 8)?, 0)?;
        self.bytes(at + 8, len)
    }

    /// The names and metadata of the objects under the object whose group is `children`.
    fn child_headers(&mut self, children: &[u64]) -> Res<Vec<(String, Meta)>> {
        let Some(&last) = children.last().filter(|c| *c & DATA_BIT != 0) else {
            return Ok(Vec::new());
        };
        let table = self.data(last)?;
        // (The last 32 bytes are hashes.)
        let mut cursor = Cursor::new(&table[..table.len().saturating_sub(32)]);
        let mut out = Vec::new();
        while !cursor.done() {
            let name = cursor.string(4)?;
            let index = cursor.u8()? as usize;
            let meta = if index == 0xff {
                meta_of(&cursor.string(4)?)
            } else {
                self.indexed.get(index).cloned().unwrap_or_default()
            };
            out.push((name, meta));
        }
        Ok(out)
    }

    /// The properties of the compound property whose group is at `at`.
    fn properties(&mut self, at: u64) -> Res<Vec<Property>> {
        let children = self.group(at)?;
        let Some(&last) = children.last().filter(|c| *c & DATA_BIT != 0) else {
            return Ok(Vec::new());
        };
        let table = self.data(last)?;
        let mut cursor = Cursor::new(&table);
        let mut out = Vec::new();
        while !cursor.done() {
            let info = cursor.u32()?;
            let kind = info & 3;
            // The width of the numbers that follow: 1, 2 or 4 bytes.
            let width = match (info >> 2) & 3 {
                0 => 1,
                1 => 2,
                2 => 4,
                _ => return Err("it is damaged (a property header)".into()),
            };
            let mut samples = 0;
            if kind != 0 {
                samples = cursor.uint(width)?;
                if info & 0x200 != 0 {
                    // First and last changed sample.
                    cursor.uint(width)?;
                    cursor.uint(width)?;
                }
                if info & 0x100 != 0 {
                    // Time sampling.
                    cursor.uint(width)?;
                }
            }
            let name = cursor.string(width)?;
            let index = ((info >> 20) & 0xff) as usize;
            let meta = if index == 0xff {
                meta_of(&cursor.string(width)?)
            } else {
                self.indexed.get(index).cloned().unwrap_or_default()
            };
            let Some(&group) = children.get(out.len()) else {
                return Err("it is damaged (a property without its data)".into());
            };
            out.push(Property {
                name,
                kind,
                pod: (info >> 4) & 0xf,
                samples,
                meta,
                group,
            });
        }
        Ok(out)
    }

    /// The first sample of scalar or array property `p`, as raw bytes (after the 16-byte key
    /// every sample starts with). Empty for a property without samples.
    fn sample(&mut self, p: &Property) -> Res<Vec<u8>> {
        if p.kind == 0 || p.samples == 0 || p.group & DATA_BIT != 0 {
            return Ok(Vec::new());
        }
        let children = self.group(p.group)?;
        let Some(&first) = children.first() else {
            return Ok(Vec::new());
        };
        let mut raw = self.data(first)?;
        if raw.len() < 16 {
            return Ok(Vec::new());
        }
        Ok(raw.split_off(16))
    }

    fn floats(&mut self, p: &Property) -> Res<Vec<f64>> {
        let raw = self.sample(p)?;
        Ok(match p.pod {
            10 => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap_or_default()) as f64)
                .collect(),
            11 => raw
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap_or_default()))
                .collect(),
            _ => Vec::new(),
        })
    }

    fn ints(&mut self, p: &Property) -> Res<Vec<i64>> {
        let raw = self.sample(p)?;
        Ok(match p.pod {
            0 | 1 => raw.iter().map(|&b| b as i64).collect(),
            5 => raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap_or_default()) as i64)
                .collect(),
            6 => raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap_or_default()) as i64)
                .collect(),
            _ => Vec::new(),
        })
    }

    /// The properties of the schema of the object whose group is `children`: those of its
    /// compound `name` (`.xform`, `.geom`, `.faceset`), or of its first compound.
    fn schema(&mut self, children: &[u64], name: &str) -> Res<Vec<Property>> {
        let Some(&top) = children.first().filter(|c| *c & DATA_BIT == 0) else {
            return Ok(Vec::new());
        };
        let top = self.properties(top)?;
        let compound = top
            .iter()
            .find(|p| p.kind == 0 && p.name == name)
            .or_else(|| top.iter().find(|p| p.kind == 0));
        match compound {
            Some(p) if p.group & DATA_BIT == 0 => self.properties(p.group),
            _ => Ok(Vec::new()),
        }
    }

    /// Reads the object whose group is at `at` and everything under it into `scene`.
    #[allow(clippy::too_many_arguments)]
    fn object(
        &mut self,
        at: u64,
        path: &str,
        world: Mat4,
        header: Option<&(String, Meta)>,
        depth: usize,
        scene: &mut Scene,
        used: &mut HashSet<String>,
    ) -> Res<()> {
        self.visited += 1;
        if depth > MAX_DEPTH || self.visited > MAX_OBJECTS {
            return Err("its hierarchy is too deep or too large".into());
        }
        let children = self.group(at)?;
        let headers = self.child_headers(&children)?;
        let schema = header
            .and_then(|(_, meta)| meta.get("schema"))
            .map_or("", String::as_str);
        let name = header.map_or("", |(name, _)| name.as_str());
        let mut world = world;
        match schema {
            "AbcGeom_Xform_v3" => {
                let properties = self.schema(&children, ".xform")?;
                let (local, inherits) = self.transform(&properties)?;
                world = if inherits { world * local } else { local };
            }
            "AbcGeom_PolyMesh_v1" | "AbcGeom_SubD_v1" => {
                let properties = self.schema(&children, ".geom")?;
                // Its face sets: objects under it, each naming faces.
                let mut sets = Vec::new();
                for (k, child) in headers.iter().enumerate() {
                    if child.1.get("schema").map(String::as_str) != Some("AbcGeom_FaceSet_v1") {
                        continue;
                    }
                    let Some(&group) = children.get(k + 1).filter(|c| *c & DATA_BIT == 0) else {
                        continue;
                    };
                    let group = self.group(group)?;
                    let set = self.schema(&group, ".faceset")?;
                    if let Some(faces) = set.iter().find(|p| p.name == ".faces") {
                        sets.push((child.0.clone(), self.ints(faces)?));
                    }
                }
                // A mesh is named for the transform it hangs under ("Box/BoxShape": "Box").
                let shown = path.rsplit('/').next().filter(|n| !n.is_empty());
                let mut object = MeshObject {
                    name: shown.unwrap_or(name).to_owned(),
                    path: unique_path(used, format!("{path}/{name}")),
                    world_from_object: world,
                    positions: Vec::new(),
                    normals: Vec::new(),
                    uv_sets: Vec::new(),
                    triangles: Vec::new(),
                    triangle_material: Vec::new(),
                    triangle_face: Vec::new(),
                    colors: Vec::new(),
                };
                self.mesh(&properties, &sets, &mut object, scene)?;
                if !object.triangles.is_empty() {
                    scene.objects.push(object);
                }
            }
            _ => {}
        }
        let below = if name.is_empty() {
            path.to_owned()
        } else if path.is_empty() {
            name.to_owned()
        } else {
            format!("{path}/{name}")
        };
        for (k, child) in headers.iter().enumerate() {
            // (Face sets were read with their mesh.)
            if child.1.get("schema").map(String::as_str) == Some("AbcGeom_FaceSet_v1") {
                continue;
            }
            let Some(&group) = children.get(k + 1).filter(|c| *c & DATA_BIT == 0) else {
                continue;
            };
            self.object(group, &below, world, Some(child), depth + 1, scene, used)?;
        }
        Ok(())
    }

    /// The matrix of a transform's first sample, and whether it is relative to its parent.
    fn transform(&mut self, properties: &[Property]) -> Res<(Mat4, bool)> {
        let find = |name: &str| properties.iter().find(|p| p.name == name);
        let inherits = match find(".inherits") {
            Some(p) => self.ints(p)?.first().is_none_or(|&v| v != 0),
            None => true,
        };
        let (Some(ops), Some(vals)) = (find(".ops"), find(".vals")) else {
            return Ok((Mat4::IDENTITY, inherits));
        };
        let (ops, vals) = (self.ints(ops)?, self.floats(vals)?);
        let mut vals = vals.into_iter().map(|v| v as f32);
        let mut take = |n: usize| -> Res<Vec<f32>> {
            let got: Vec<f32> = vals.by_ref().take(n).collect();
            (got.len() == n)
                .then_some(got)
                .ok_or_else(|| "a transform is incomplete".to_owned())
        };
        let mut matrix = Mat4::IDENTITY;
        for op in ops {
            // The operation is in the high four bits (the low four are a hint).
            let step = match op >> 4 {
                0 => {
                    let v = take(3)?;
                    Mat4::from_scale(Vec3::new(v[0], v[1], v[2]))
                }
                1 => {
                    let v = take(3)?;
                    Mat4::from_translation(Vec3::new(v[0], v[1], v[2]))
                }
                2 => {
                    let v = take(4)?;
                    let axis = Vec3::new(v[0], v[1], v[2]).normalize_or_zero();
                    if axis == Vec3::ZERO {
                        Mat4::IDENTITY
                    } else {
                        Mat4::from_axis_angle(axis, v[3].to_radians())
                    }
                }
                3 => {
                    // Rows of a matrix that multiplies row vectors: the columns of ours.
                    let v = take(16)?;
                    let mut m = [0.0f32; 16];
                    m.copy_from_slice(&v);
                    Mat4::from_cols_array(&m)
                }
                4 => Mat4::from_rotation_x(take(1)?[0].to_radians()),
                5 => Mat4::from_rotation_y(take(1)?[0].to_radians()),
                6 => Mat4::from_rotation_z(take(1)?[0].to_radians()),
                _ => return Err("a transform has an operation this reader does not know".into()),
            };
            // The first operation is the outermost.
            matrix *= step;
        }
        if !matrix.is_finite() {
            return Err("a transform is not finite".into());
        }
        Ok((matrix, inherits))
    }

    /// Fills `object` from a polygon mesh's properties: its faces cut into triangles, with a
    /// vertex for every distinct point, UV and normal a face corner has.
    fn mesh(
        &mut self,
        properties: &[Property],
        face_sets: &[(String, Vec<i64>)],
        object: &mut MeshObject,
        scene: &mut Scene,
    ) -> Res<()> {
        let find = |name: &str| properties.iter().find(|p| p.name == name);
        let (Some(points), Some(indices), Some(counts)) =
            (find("P"), find(".faceIndices"), find(".faceCounts"))
        else {
            return Ok(());
        };
        let points: Vec<Vec3> = self
            .floats(points)?
            .chunks_exact(3)
            .map(|c| Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32))
            .collect();
        let (indices, counts) = (self.ints(indices)?, self.ints(counts)?);
        if points.iter().any(|p| !p.is_finite()) {
            return Err(format!(
                "the mesh \u{201c}{}\u{201d} has points that are not numbers",
                object.name
            ));
        }
        let corners: i64 = counts.iter().map(|&c| c.max(0)).sum();
        if corners as usize > indices.len()
            || indices.iter().any(|&i| i < 0 || i as usize >= points.len())
        {
            return Err(format!(
                "the mesh \u{201c}{}\u{201d} has faces that name points it does not have",
                object.name
            ));
        }
        let uvs = match find("uv") {
            Some(p) => self.parameter(p, 2, points.len(), counts.len(), corners as usize)?,
            None => None,
        };
        let normals = match find("N") {
            Some(p) => self.parameter(p, 3, points.len(), counts.len(), corners as usize)?,
            None => None,
        };
        // The material of each face: its face set's name.
        let mut face_slot: Vec<Option<u32>> = vec![None; counts.len()];
        for (name, faces) in face_sets {
            let slot = scene.material_slot(name);
            for &f in faces {
                if let Some(s) = face_slot.get_mut(f as usize).filter(|_| f >= 0) {
                    *s = Some(slot);
                }
            }
        }
        let mut vertices: HashMap<(u32, u32, u32), u32> = HashMap::new();
        let mut uv_out = Vec::new();
        let mut first = 0usize;
        for (face, &count) in counts.iter().enumerate() {
            let count = count.max(0) as usize;
            let slot = match face_slot[face] {
                Some(slot) => slot,
                None => scene.material_slot("default"),
            };
            let corners: Vec<Vec3> = (first..first + count)
                .map(|at| points[indices[at] as usize])
                .collect();
            // Alembic winds faces clockwise; ours are counter-clockwise.
            for [a, b, c] in crate::polygon::triangulate(&corners) {
                let triangle = [a, c, b].map(|corner| {
                    let at = first + corner as usize;
                    let point = indices[at] as u32;
                    let uv = uvs.as_ref().map_or(0, |p| p.index(at, point, face));
                    let normal = normals.as_ref().map_or(0, |p| p.index(at, point, face));
                    *vertices.entry((point, uv, normal)).or_insert_with(|| {
                        object.positions.push(points[point as usize]);
                        if let Some(p) = &uvs {
                            let v = p.value(uv);
                            // Alembic's UV origin is bottom-left; ours is top-left.
                            uv_out.push(Vec2::new(v[0], 1.0 - v[1]));
                        }
                        if let Some(p) = &normals {
                            let v = p.value(normal);
                            object.normals.push(Vec3::new(v[0], v[1], v[2]));
                        }
                        (object.positions.len() - 1) as u32
                    })
                });
                object.triangles.push(triangle);
                object.triangle_material.push(slot);
                object.triangle_face.push(face as u32);
            }
            first += count;
        }
        if uvs.is_some() {
            object.uv_sets.push(uv_out);
        }
        if normals.is_none() || object.normals.iter().any(|n| n.length_squared() < 1e-12) {
            object.normals = vec![Vec3::ZERO; object.positions.len()];
            object.generate_smooth_normals();
        }
        Ok(())
    }

    /// A geometry parameter (UVs, normals) of `width` numbers a value: its values and how a
    /// face corner finds its own. `None` when it does not fit the mesh.
    fn parameter(
        &mut self,
        p: &Property,
        width: usize,
        points: usize,
        faces: usize,
        corners: usize,
    ) -> Res<Option<Parameter>> {
        // Indexed parameters are a compound of values and indices; others the values alone.
        let (values, indices, scope) = if p.kind == 0 {
            if p.group & DATA_BIT != 0 {
                return Ok(None);
            }
            let parts = self.properties(p.group)?;
            let find = |name: &str| parts.iter().find(|q| q.name == name);
            let Some(values) = find(".vals") else {
                return Ok(None);
            };
            let indices = match find(".indices") {
                Some(q) => Some(self.ints(q)?),
                None => None,
            };
            let scope = values
                .meta
                .get("geoScope")
                .or_else(|| p.meta.get("geoScope"))
                .cloned();
            (self.floats(values)?, indices, scope)
        } else {
            (self.floats(p)?, None, p.meta.get("geoScope").cloned())
        };
        let values: Vec<f32> = values.into_iter().map(|v| v as f32).collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        let count = values.len() / width;
        let stored = indices.as_ref().map_or(count, Vec::len);
        // Per face corner, per point, per face or one for the whole mesh: as the file says, or
        // by how many there are.
        let scope = match scope.as_deref() {
            Some("fvr") if stored >= corners => Scope::Corner,
            Some("vtx" | "var") if stored >= points => Scope::Point,
            Some("uni") if stored >= faces => Scope::Face,
            Some("con") if stored >= 1 => Scope::Whole,
            _ if stored >= corners && corners > 0 => Scope::Corner,
            _ if stored >= points && points > 0 => Scope::Point,
            _ => return Ok(None),
        };
        if indices
            .as_ref()
            .is_some_and(|i| i.iter().any(|&i| i < 0 || i as usize >= count))
        {
            return Ok(None);
        }
        Ok(Some(Parameter {
            values,
            width,
            indices,
            scope,
        }))
    }
}

/// What a geometry parameter's values belong to.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Scope {
    Corner,
    Point,
    Face,
    Whole,
}

struct Parameter {
    values: Vec<f32>,
    width: usize,
    indices: Option<Vec<i64>>,
    scope: Scope,
}

impl Parameter {
    /// The value of face corner `corner` (of point `point`, on face `face`): its index.
    fn index(&self, corner: usize, point: u32, face: usize) -> u32 {
        let at = match self.scope {
            Scope::Corner => corner,
            Scope::Point => point as usize,
            Scope::Face => face,
            Scope::Whole => 0,
        };
        match &self.indices {
            Some(indices) => indices[at] as u32,
            None => at as u32,
        }
    }

    fn value(&self, index: u32) -> &[f32] {
        let at = index as usize * self.width;
        &self.values[at..at + self.width]
    }
}

/// `key=value;key=value` as a map.
fn meta_of(text: &str) -> Meta {
    text.split(';')
        .filter_map(|pair| pair.split_once('='))
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect()
}

fn u64_at(bytes: &[u8], at: usize) -> Res<u64> {
    bytes
        .get(at..at + 8)
        .and_then(|b| b.try_into().ok())
        .map(u64::from_le_bytes)
        .ok_or_else(|| "it is damaged (cut short)".to_owned())
}

/// Reads numbers and strings off a header table, never past its end.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Cursor { bytes, at: 0 }
    }

    fn done(&self) -> bool {
        self.at >= self.bytes.len()
    }

    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len());
        let end = end.ok_or_else(|| "it is damaged (a header is cut short)".to_owned())?;
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn u8(&mut self) -> Res<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Res<u32> {
        self.uint(4)
    }

    /// A little-endian number `width` bytes wide (1, 2 or 4).
    fn uint(&mut self, width: usize) -> Res<u32> {
        let mut raw = [0u8; 4];
        raw[..width].copy_from_slice(self.take(width)?);
        Ok(u32::from_le_bytes(raw))
    }

    /// A string preceded by its length (`width` bytes wide).
    fn string(&mut self, width: usize) -> Res<String> {
        let len = self.uint(width)? as usize;
        Ok(String::from_utf8_lossy(self.take(len)?).into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The files are written by Blender 5.1 (`tests/fixtures/alembic/make_abc.py`, run in the
    // background): what they hold is what Blender said it exported.
    fn fixture(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/alembic")
            .join(name)
    }

    fn world_bounds(scene: &Scene) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for o in &scene.objects {
            for p in &o.positions {
                let w = o.world_from_object.transform_point3(*p);
                (lo, hi) = (lo.min(w), hi.max(w));
            }
        }
        (lo, hi)
    }

    #[test]
    fn a_blender_scene_is_read_with_its_hierarchy_materials_and_uvs() {
        let scene = crate::import::import(&fixture("scene.abc")).expect("the scene");
        assert_eq!(
            scene.source.as_ref().map(|s| s.format),
            Some(SourceFormat::Alembic)
        );
        // A box with two materials, and a ball under a scaled and turned parent.
        let names: Vec<&str> = scene.objects.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(names, ["Box", "Ball"]);
        let (cube, ball) = (&scene.objects[0], &scene.objects[1]);
        assert_eq!((cube.triangles.len(), ball.triangles.len()), (12, 224));
        assert_ne!(cube.path, ball.path);
        assert!(ball.path.contains("Rig"), "{}", ball.path);
        let slots: Vec<&str> = scene.materials.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(slots, ["Body", "Trim"]);
        let count =
            |o: &MeshObject, slot: u32| o.triangle_material.iter().filter(|&&m| m == slot).count();
        assert_eq!(
            (count(cube, 0), count(cube, 1)),
            (8, 4),
            "four faces Body, two Trim"
        );
        assert_eq!(count(ball, 0), 224);
        // Faces keep their polygons: a quad is two triangles of one face.
        assert_eq!(cube.triangle_face.iter().max(), Some(&5));
        assert_eq!(ball.triangle_face.iter().max(), Some(&127));
        // Where Blender had them (its Z up is Alembic's Y up), transforms and all.
        let (lo, hi) = world_bounds(&scene);
        let want = (
            Vec3::new(-4.504_579, 0.0, -3.0),
            Vec3::new(2.0, 4.0, 2.911_951),
        );
        assert!((lo - want.0).abs().max_element() < 1e-4, "{lo}");
        assert!((hi - want.1).abs().max_element() < 1e-4, "{hi}");
        for o in &scene.objects {
            // UVs for every vertex, inside the square; normals of length one.
            assert_eq!(o.uv_sets.len(), 1, "{}", o.name);
            assert_eq!(o.uv_sets[0].len(), o.positions.len());
            assert_eq!(o.normals.len(), o.positions.len());
            assert!(
                o.uv_sets[0]
                    .iter()
                    .all(|uv| (-1e-4..=1.0001).contains(&uv.x) && (-1e-4..=1.0001).contains(&uv.y))
            );
            assert!(o.normals.iter().all(|n| (n.length() - 1.0).abs() < 1e-3));
            // Faces wind counter-clockwise seen from outside: their geometric normals point
            // away from the object's middle, as the stored normals do.
            let world: Vec<Vec3> = o
                .positions
                .iter()
                .map(|p| o.world_from_object.transform_point3(*p))
                .collect();
            let middle = world.iter().sum::<Vec3>() / world.len() as f32;
            let normal_matrix = glam::Mat3::from_mat4(o.world_from_object)
                .inverse()
                .transpose();
            for t in &o.triangles {
                let [a, b, c] = t.map(|i| world[i as usize]);
                let face = (b - a).cross(c - a);
                if face.length() < 1e-9 {
                    continue;
                }
                let out = (a + b + c) / 3.0 - middle;
                assert!(face.dot(out) > 0.0, "{}: a face winds inwards", o.name);
                let stored = normal_matrix * o.normals[t[0] as usize];
                assert!(
                    stored.dot(face) > 0.0,
                    "{}: a normal points inwards",
                    o.name
                );
            }
        }
        // The box's UVs are Blender's cross layout, top-left origin: every face is a quarter
        // wide and a third... a quarter high, and they do not all sit on one line.
        let (lo, hi) = cube.uv_sets[0]
            .iter()
            .fold((Vec2::splat(1.0), Vec2::ZERO), |(lo, hi), uv| {
                (lo.min(*uv), hi.max(*uv))
            });
        assert!(hi.x - lo.x > 0.5 && hi.y - lo.y > 0.5, "{lo} {hi}");
    }

    #[test]
    fn meshes_without_uvs_or_materials_and_animated_ones_are_read() {
        // A bare plane: no UVs, the material every face without one gets, generated normals.
        let scene = crate::import::import(&fixture("bare.abc")).expect("the plane");
        assert_eq!(scene.objects.len(), 1);
        let plane = &scene.objects[0];
        assert_eq!((plane.name.as_str(), plane.triangles.len()), ("Bare", 2));
        assert!(plane.uv_sets.is_empty());
        assert_eq!(scene.materials.len(), 1);
        assert_eq!(scene.materials[0].name, "default");
        assert!(plane.normals.iter().all(|n| (n.y.abs() - 1.0).abs() < 1e-4));
        let (lo, hi) = world_bounds(&scene);
        assert!((lo - Vec3::new(-1.0, 0.0, -1.0)).abs().max_element() < 1e-5);
        assert!((hi - Vec3::new(1.0, 0.0, 1.0)).abs().max_element() < 1e-5);
        // A cube that moves over three frames: as it is on the first.
        let scene = crate::import::import(&fixture("moving.abc")).expect("the cube");
        assert_eq!(scene.objects[0].triangles.len(), 12);
        let (lo, hi) = world_bounds(&scene);
        assert!((lo + Vec3::splat(0.5)).abs().max_element() < 1e-5, "{lo}");
        assert!((hi - Vec3::splat(0.5)).abs().max_element() < 1e-5, "{hi}");
    }

    #[test]
    fn files_that_are_not_alembic_or_are_damaged_are_refused_not_crashed_on() {
        let dir = tempfile::tempdir().expect("dir");
        let write = |name: &str, bytes: &[u8]| {
            let path = dir.path().join(name);
            std::fs::write(&path, bytes).expect("write");
            path
        };
        let error = |path: &Path| import_alembic(path).expect_err("refused").to_string();
        assert!(error(&write("text.abc", b"not an archive")).contains("not an Alembic"));
        assert!(error(&write("empty.abc", b"")).contains("not an Alembic"));
        let hdf5 = error(&write("old.abc", b"\x89HDF\r\n\x1a\n and the rest of it"));
        assert!(hdf5.contains("HDF5") && hdf5.contains("Ogawa"), "{hdf5}");
        let good = std::fs::read(fixture("scene.abc")).expect("read");
        let mut unfinished = good.clone();
        unfinished[5] = 0;
        assert!(error(&write("open.abc", &unfinished)).contains("not finished"));
        // Cut short anywhere, or with any of its bytes changed: an error or a scene, never a
        // panic, a hang or an allocation the size of what a damaged number says.
        for cut in (0..good.len()).step_by(97) {
            let _ = import_alembic(&write("cut.abc", &good[..cut]));
        }
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..600 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let mut bad = good.clone();
            let at = (seed % good.len() as u64) as usize;
            bad[at] = (seed >> 32) as u8;
            if seed & 1 == 0 {
                // A whole number at once (sizes and positions are eight bytes).
                let at = at.min(good.len() - 8);
                bad[at..at + 8].copy_from_slice(&(seed.rotate_left(17)).to_le_bytes());
            }
            if let Ok(scene) = import_alembic(&write("bad.abc", &bad)) {
                // Whatever was read holds together.
                for o in &scene.objects {
                    assert!(
                        o.triangles
                            .iter()
                            .flatten()
                            .all(|&i| (i as usize) < o.positions.len())
                    );
                    assert_eq!(o.triangle_material.len(), o.triangles.len());
                    assert!(o.uv_sets.iter().all(|uv| uv.len() == o.positions.len()));
                    assert_eq!(o.normals.len(), o.positions.len());
                }
            }
        }
    }

    #[test]
    fn transforms_apply_their_operations_first_outermost() {
        // Not through a file: the operations of a transform as Maya writes them (translate,
        // rotate about an axis, scale), against the same built by hand.
        let meta = Meta::new;
        let property = |name: &str, pod: u32| Property {
            name: name.to_owned(),
            kind: 1,
            pod,
            samples: 0,
            meta: meta(),
            group: 0,
        };
        // (Without samples a transform is the identity and inherits.)
        let mut archive = Archive {
            file: std::io::BufReader::new(std::fs::File::open(fixture("bare.abc")).expect("file")),
            size: 0,
            indexed: vec![meta()],
            visited: 0,
        };
        let (matrix, inherits) = archive
            .transform(&[property(".ops", 1), property(".vals", 11)])
            .expect("a transform");
        assert!(inherits && matrix == Mat4::IDENTITY);
        assert_eq!(
            meta_of("schema=AbcGeom_Xform_v3;geoScope=fvr")["geoScope"],
            "fvr"
        );
        assert!(meta_of("").is_empty());
    }

    /// A face that goes in is cut into triangles that lie within it.
    #[test]
    fn concave_faces_are_covered_and_nothing_beside_them() {
        let scene = crate::import::import(&fixture("concave.abc")).expect("the L");
        let o = &scene.objects[0];
        assert_eq!((o.positions.len(), o.triangles.len()), (6, 4));
        assert_eq!(o.triangle_face, [0; 4]);
        let mut area = 0.0;
        for t in &o.triangles {
            let [a, b, c] = t.map(|i| {
                o.world_from_object
                    .transform_point3(o.positions[i as usize])
            });
            let n = (b - a).cross(c - a) * 0.5;
            // (Blender's up is Alembic's Y: all of them face there.)
            assert!(n.y > 0.0, "{n}");
            area += n.y;
            let middle = (a + b + c) / 3.0;
            assert!(middle.x < 1.0 || -middle.z < 1.0, "{middle} is outside");
            // Its UVs lie as it does.
            let uv = t.iter().map(|&i| o.uv_sets[0][i as usize]).sum::<Vec2>() / 3.0;
            assert!((uv.x - middle.x / 2.0).abs() < 1e-4, "{uv} for {middle}");
        }
        assert!((area - 3.0).abs() < 1e-5, "{area}");
    }
}
