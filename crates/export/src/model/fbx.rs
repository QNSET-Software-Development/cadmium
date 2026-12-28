//! Models as binary FBX files (version 7.4, or 7.5 for very large ones), with their materials and the
//! names of the texture files beside them.
//!
//! A file is a tree of records: a name, some properties and other records. What programs expect in it
//! is what Blender's exporter writes and `ufbx` reads; the constants at the end are the same in every
//! file.

use super::{Mat3, Mat4, Model, ModelError, Part, Path, PathBuf, Role, Slot, Solid, Vec3, bits2};
use flate2::{Compression, write::ZlibEncoder};
use std::collections::{BTreeSet, HashMap};
use std::io::Write;

/// Lists longer than this many bytes are packed.
const PACKED_FROM: usize = 256;

enum Value<'a> {
    Bool(bool),
    Int(i32),
    Double(f64),
    Long(i64),
    Text(String),
    Bytes(&'a [u8]),
    Doubles(Vec<f64>),
    Ints(Vec<i32>),
}

impl From<&str> for Value<'_> {
    fn from(v: &str) -> Self {
        Value::Text(v.to_owned())
    }
}

/// Writes records into `out`.
struct Tree {
    out: Vec<u8>,
    /// Offsets are 64 bits wide.
    wide: bool,
}

impl Tree {
    fn new(wide: bool) -> Tree {
        let mut out = b"Kaydara FBX Binary  \0\x1a\0".to_vec();
        out.extend(if wide { 7500u32 } else { 7400 }.to_le_bytes());
        Tree { out, wide }
    }

    fn number(&mut self, at: usize, v: usize) {
        if self.wide {
            self.out[at..at + 8].copy_from_slice(&(v as u64).to_le_bytes());
        } else {
            self.out[at..at + 4].copy_from_slice(&(v as u32).to_le_bytes());
        }
    }

    /// The record `name` with `values`, and in it what `inside` writes.
    fn record(&mut self, name: &str, values: &[Value], inside: impl FnOnce(&mut Tree)) {
        let width = if self.wide { 8 } else { 4 };
        let start = self.out.len();
        self.out.extend(std::iter::repeat_n(0, 3 * width));
        self.out.push(name.len() as u8);
        self.out.extend(name.as_bytes());
        let first = self.out.len();
        values.iter().for_each(|v| self.value(v));
        let there = self.out.len();
        inside(self);
        // (An empty record ends a list of them, also that of one without properties.)
        if self.out.len() > there || values.is_empty() {
            self.out.extend(std::iter::repeat_n(0, 3 * width + 1));
        }
        let end = self.out.len();
        self.number(start, end);
        self.number(start + width, values.len());
        self.number(start + 2 * width, there - first);
    }

    fn leaf(&mut self, name: &str, values: &[Value]) {
        self.record(name, values, |_| {});
    }

    fn value(&mut self, v: &Value) {
        let out = &mut self.out;
        match v {
            Value::Bool(v) => out.extend([b'C', u8::from(*v)]),
            Value::Int(v) => {
                out.push(b'I');
                out.extend(v.to_le_bytes());
            }
            Value::Double(v) => {
                out.push(b'D');
                out.extend(v.to_le_bytes());
            }
            Value::Long(v) => {
                out.push(b'L');
                out.extend(v.to_le_bytes());
            }
            Value::Text(v) => {
                out.push(b'S');
                out.extend((v.len() as u32).to_le_bytes());
                out.extend(v.as_bytes());
            }
            Value::Bytes(v) => {
                out.push(b'R');
                out.extend((v.len() as u32).to_le_bytes());
                out.extend(*v);
            }
            Value::Doubles(v) => {
                let bytes: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.list(b'd', v.len(), &bytes);
            }
            Value::Ints(v) => {
                let bytes: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.list(b'i', v.len(), &bytes);
            }
        }
    }

    fn list(&mut self, kind: u8, count: usize, bytes: &[u8]) {
        let packed = (bytes.len() > PACKED_FROM).then(|| {
            let mut z = ZlibEncoder::new(Vec::new(), Compression::fast());
            z.write_all(bytes).and_then(|()| z.finish()).ok()
        });
        let packed = packed.flatten();
        let data = packed.as_deref().unwrap_or(bytes);
        self.out.push(kind);
        self.out.extend((count as u32).to_le_bytes());
        self.out.extend(u32::from(packed.is_some()).to_le_bytes());
        self.out.extend((data.len() as u32).to_le_bytes());
        self.out.extend(data);
    }

    /// A property of an object: `P` with its name, two words for its type, flags and values.
    fn property(&mut self, name: &str, kind: [&str; 3], values: &[f64]) {
        let mut all: Vec<Value> = vec![name.into(), kind[0].into(), kind[1].into(), kind[2].into()];
        all.extend(values.iter().map(|v| match kind[0] {
            "int" | "enum" | "bool" => Value::Int(*v as i32),
            _ => Value::Double(*v),
        }));
        self.leaf("P", &all);
    }

    fn finish(mut self) -> Vec<u8> {
        let width = if self.wide { 8 } else { 4 };
        self.out.extend(std::iter::repeat_n(0, 3 * width + 1));
        self.out.extend([
            0xfa, 0xbc, 0xab, 0x09, 0xd0, 0xc8, 0xd4, 0x66, 0xb1, 0x76, 0xfb, 0x83, 0x1c, 0xf7,
            0x26, 0x7e,
        ]);
        self.out.extend([0; 4]);
        let pad = 16 - self.out.len() % 16;
        self.out.extend(std::iter::repeat_n(0, pad));
        self.out
            .extend(if self.wide { 7500u32 } else { 7400 }.to_le_bytes());
        self.out.extend([0; 120]);
        self.out.extend([
            0xf8, 0x5a, 0x8c, 0x6a, 0xde, 0xf5, 0xd9, 0x7e, 0xec, 0xe9, 0x0c, 0xe3, 0x75, 0x8f,
            0x29, 0x0b,
        ]);
        self.out
    }
}

/// An object's name as files have it: with what it is of.
fn named(name: &str, class: &str) -> Value<'static> {
    // (These two characters part the two.)
    let name: String = name
        .chars()
        .filter(|c| !matches!(c, '\0' | '\x01'))
        .collect();
    Value::Text(format!("{name}\0\x01{class}"))
}

const NUMBER: [&str; 3] = ["Number", "", "A"];
const COLOR: [&str; 3] = ["Color", "", "A"];

/// What a texture is connected to. (Roughness and metallic as Blender writes and reads them: FBX
/// materials have neither.)
const ROLES: [(Role, &str); 6] = [
    (Role::BaseColor, "DiffuseColor"),
    (Role::Normal, "NormalMap"),
    (Role::Roughness, "ShininessExponent"),
    (Role::Metallic, "ReflectionFactor"),
    (Role::Emissive, "EmissiveColor"),
    (Role::Opacity, "TransparencyFactor"),
];

/// How `part` is placed: moved, turned (degrees round x, y and z, one after another) and stretched;
/// `None` where that is not all its matrix does (it is written where it stands).
fn placed(part: &Part) -> Option<[Vec3; 3]> {
    let (scale, turned, moved) = part.matrix.to_scale_rotation_translation();
    let again = Mat4::from_scale_rotation_translation(scale, turned, moved);
    let most = part.matrix.to_cols_array().map(f32::abs);
    let most = most.into_iter().fold(0.0, f32::max);
    let same = part.matrix.abs_diff_eq(again, 1e-5 * most);
    if !(scale.is_finite() && turned.is_finite() && same) {
        return None;
    }
    let (z, y, x) = turned.to_euler(glam::EulerRot::ZYX);
    Some([moved, Vec3::new(x, y, z).map(f32::to_degrees), scale])
}

impl Model<'_> {
    pub(super) fn fbx(&self, path: &Path) -> Result<Vec<PathBuf>, ModelError> {
        // (Offsets of 32 bits are enough for most; packed lists are smaller than this says.)
        let corners: u64 = self.parts.iter().map(|p| p.corners.len() as u64).sum();
        let data = self.fbx_data(corners * 60 > 3 << 30);
        if data.len() as u64 > u64::from(u32::MAX) && corners * 60 <= 3 << 30 {
            return Err(ModelError::Format("the file would be too large".into()));
        }
        super::write_file(path, &data)?;
        Ok(vec![path.to_owned()])
    }

    fn fbx_data(&self, wide: bool) -> Vec<u8> {
        let slots = self.slots();
        let creator = format!("Cadmium {}", env!("CARGO_PKG_VERSION"));
        let version = if wide { 7500 } else { 7400 };
        let mut t = Tree::new(wide);
        t.record("FBXHeaderExtension", &[], |t| {
            t.leaf("FBXHeaderVersion", &[Value::Int(1003)]);
            t.leaf("FBXVersion", &[Value::Int(version)]);
            t.leaf("EncryptionType", &[Value::Int(0)]);
            t.record("CreationTimeStamp", &[], |t| {
                // (No time: the same model gives the same file.)
                let parts = [
                    "Year",
                    "Month",
                    "Day",
                    "Hour",
                    "Minute",
                    "Second",
                    "Millisecond",
                ];
                t.leaf("Version", &[Value::Int(1000)]);
                for (name, v) in parts.into_iter().zip([1970, 1, 1, 10, 0, 0, 0]) {
                    t.leaf(name, &[Value::Int(v)]);
                }
            });
            t.leaf("Creator", &[creator.as_str().into()]);
        });
        // (These two and the last bytes of the file belong together.)
        t.leaf(
            "FileId",
            &[Value::Bytes(&[
                0x28, 0xb3, 0x2a, 0xeb, 0xb6, 0x24, 0xcc, 0xc2, 0xbf, 0xc8, 0xb0, 0x2a, 0xa9, 0x2b,
                0xfc, 0xf1,
            ])],
        );
        t.leaf("CreationTime", &["1970-01-01 10:00:00:000".into()]);
        t.leaf("Creator", &[creator.as_str().into()]);
        t.record("GlobalSettings", &[], |t| {
            t.leaf("Version", &[Value::Int(1000)]);
            t.record("Properties70", &[], |t| {
                let int = ["int", "Integer", ""];
                for (name, v) in [
                    ("UpAxis", 1.0),
                    ("UpAxisSign", 1.0),
                    ("FrontAxis", 2.0),
                    ("FrontAxisSign", 1.0),
                    ("CoordAxis", 0.0),
                    ("CoordAxisSign", 1.0),
                    ("OriginalUpAxis", -1.0),
                    ("OriginalUpAxisSign", 1.0),
                ] {
                    t.property(name, int, &[v]);
                }
                // (In centimetres.)
                for name in ["UnitScaleFactor", "OriginalUnitScaleFactor"] {
                    t.property(name, ["double", "Number", ""], &[self.unit * 100.0]);
                }
            });
        });
        t.record("Documents", &[], |t| {
            t.leaf("Count", &[Value::Int(1)]);
            t.record(
                "Document",
                &[Value::Long(1), "Scene".into(), "Scene".into()],
                |t| t.leaf("RootNode", &[Value::Long(0)]),
            );
        });
        t.record("References", &[], |_| {});

        // Every texture file once, whatever it is used for.
        let mut files: Vec<&PathBuf> = Vec::new();
        let mut uses: Vec<(usize, usize, &str)> = Vec::new();
        for (m, slot) in slots.iter().enumerate() {
            for (role, input) in ROLES {
                if role == Role::Opacity && self.solid(slot.0) == Solid::All {
                    continue;
                }
                let Some(file) = self.texture(*slot, role) else {
                    continue;
                };
                files.push(file);
                uses.push((files.len() - 1, m, input));
            }
        }
        let videos: Vec<&PathBuf> = files
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let count = |n: usize| Value::Int(n as i32);
        t.record("Definitions", &[], |t| {
            let kinds = [
                ("GlobalSettings", 1),
                ("Model", self.parts.len()),
                ("Geometry", self.parts.len()),
                ("Material", slots.len()),
                ("Texture", files.len()),
                ("Video", videos.len()),
            ];
            t.leaf("Version", &[Value::Int(100)]);
            t.leaf("Count", &[count(kinds.iter().map(|k| k.1).sum())]);
            for (kind, n) in kinds.into_iter().filter(|k| k.1 > 0) {
                t.record("ObjectType", &[kind.into()], |t| {
                    t.leaf("Count", &[count(n)]);
                });
            }
        });

        // (Numbers of their own for every object.)
        let id = |kind: i64, k: usize| kind * 100_000_000 + k as i64;
        let (model, geometry, material) = (|k| id(1, k), |k| id(2, k), |k| id(3, k));
        let (texture, video) = (|k| id(4, k), |k| id(5, k));
        let mut joined: Vec<(i64, i64, Option<&str>)> = Vec::new();
        t.record("Objects", &[], |t| {
            for (k, part) in self.parts.iter().enumerate() {
                let used = self.fbx_geometry(t, geometry(k), part);
                self.fbx_node(t, model(k), part);
                joined.push((model(k), 0, None));
                joined.push((geometry(k), model(k), None));
                // (In the order the faces number them.)
                for slot in used {
                    if let Some(m) = slots.iter().position(|s| *s == slot) {
                        joined.push((material(m), model(k), None));
                    }
                }
            }
            for (k, slot) in slots.iter().enumerate() {
                self.fbx_material(t, material(k), *slot);
            }
            for (k, file) in files.iter().enumerate() {
                let (name, place) = (stem(file), self.beside(file));
                t.record(
                    "Texture",
                    &[Value::Long(texture(k)), named(&name, "Texture"), "".into()],
                    |t| {
                        t.leaf("Type", &["TextureVideoClip".into()]);
                        t.leaf("Version", &[Value::Int(202)]);
                        t.leaf("TextureName", &[named(&name, "Texture")]);
                        t.leaf("Media", &[named(&name, "Video")]);
                        t.leaf("FileName", &[place.as_str().into()]);
                        t.leaf("RelativeFilename", &[place.as_str().into()]);
                        t.record("Properties70", &[], |t| {
                            t.property("UseMaterial", ["bool", "", ""], &[1.0]);
                        });
                    },
                );
                if let Some(v) = videos.iter().position(|v| v == file) {
                    joined.push((video(v), texture(k), None));
                }
            }
            for (k, file) in videos.iter().enumerate() {
                let (name, place) = (stem(file), self.beside(file));
                t.record(
                    "Video",
                    &[Value::Long(video(k)), named(&name, "Video"), "Clip".into()],
                    |t| {
                        t.leaf("Type", &["Clip".into()]);
                        t.leaf("UseMipMap", &[Value::Int(0)]);
                        t.leaf("Filename", &[place.as_str().into()]);
                        t.leaf("RelativeFilename", &[place.as_str().into()]);
                    },
                );
            }
        });
        for (file, m, input) in uses {
            joined.push((texture(file), material(m), Some(input)));
        }
        t.record("Connections", &[], |t| {
            for (child, parent, input) in joined {
                let both = [Value::Long(child), Value::Long(parent)];
                let [child, parent] = both;
                match input {
                    None => t.leaf("C", &["OO".into(), child, parent]),
                    Some(input) => t.leaf("C", &["OP".into(), child, parent, input.into()]),
                }
            }
        });
        t.finish()
    }

    /// Writes the faces of `part`; returns the slots its faces number.
    fn fbx_geometry(&self, t: &mut Tree, id: i64, part: &Part) -> Vec<Slot> {
        // (Where it stands, when its matrix is more than FBX can say: then a mirrored object's faces
        // go round the other way.)
        let matrix = match placed(part) {
            Some(_) => Mat4::IDENTITY,
            None => part.matrix,
        };
        let (normal_matrix, turned) = (
            Mat3::from_mat4(matrix).inverse().transpose(),
            matrix.determinant() < 0.0,
        );
        let points: Vec<f64> = part
            .points
            .iter()
            .flat_map(|p| matrix.transform_point3(*p).to_array())
            .map(f64::from)
            .collect();
        let count = part.corners.len();
        let (mut around, mut normals) = (Vec::with_capacity(count), Vec::with_capacity(3 * count));
        let (mut uvs, mut which) = (Vec::new(), Vec::with_capacity(count));
        let mut index = HashMap::new();
        let (mut used, mut faces): (Vec<Slot>, Vec<i32>) = (Vec::new(), Vec::new());
        for (material, corners) in part.face_corners() {
            let (slot, origin) = self.slot(material, corners);
            let number = used.iter().position(|s| *s == slot).unwrap_or_else(|| {
                used.push(slot);
                used.len() - 1
            });
            faces.push(number as i32);
            let n = corners.len();
            for k in 0..n {
                // (From the same corner on, so that it is cut into the same triangles.)
                let c = &corners[if turned { (n - k) % n } else { k }];
                // The last one of a face is given as what is left when it is taken from -1.
                let point = c.point as i32;
                around.push(if k + 1 == n { -1 - point } else { point });
                let normal = (normal_matrix * c.normal).normalize_or(c.normal);
                normals.extend(normal.to_array().map(f64::from));
                let uv = c.uv - origin;
                which.push(*index.entry(bits2(uv)).or_insert_with(|| {
                    uvs.extend([f64::from(uv.x), 1.0 - f64::from(uv.y)]);
                    (uvs.len() / 2 - 1) as i32
                }));
            }
        }
        let one = used.len() <= 1;
        t.record(
            "Geometry",
            &[
                Value::Long(id),
                named(&part.name, "Geometry"),
                "Mesh".into(),
            ],
            |t| {
                t.leaf("GeometryVersion", &[Value::Int(124)]);
                t.leaf("Vertices", &[Value::Doubles(points)]);
                t.leaf("PolygonVertexIndex", &[Value::Ints(around)]);
                let layer = |t: &mut Tree,
                             name: &str,
                             version,
                             [mapped, by]: [&str; 2],
                             rest: Vec<(&str, Value)>| {
                    t.record(name, &[Value::Int(0)], |t| {
                        t.leaf("Version", &[Value::Int(version)]);
                        let called = if name == "LayerElementUV" {
                            "UVMap"
                        } else {
                            ""
                        };
                        t.leaf("Name", &[called.into()]);
                        t.leaf("MappingInformationType", &[mapped.into()]);
                        t.leaf("ReferenceInformationType", &[by.into()]);
                        for (name, list) in rest {
                            t.leaf(name, &[list]);
                        }
                    });
                };
                layer(
                    t,
                    "LayerElementNormal",
                    101,
                    ["ByPolygonVertex", "Direct"],
                    vec![("Normals", Value::Doubles(normals))],
                );
                layer(
                    t,
                    "LayerElementUV",
                    101,
                    ["ByPolygonVertex", "IndexToDirect"],
                    vec![("UV", Value::Doubles(uvs)), ("UVIndex", Value::Ints(which))],
                );
                layer(
                    t,
                    "LayerElementMaterial",
                    101,
                    [if one { "AllSame" } else { "ByPolygon" }, "IndexToDirect"],
                    vec![("Materials", Value::Ints(if one { vec![0] } else { faces }))],
                );
                t.record("Layer", &[Value::Int(0)], |t| {
                    t.leaf("Version", &[Value::Int(100)]);
                    for kind in [
                        "LayerElementNormal",
                        "LayerElementUV",
                        "LayerElementMaterial",
                    ] {
                        t.record("LayerElement", &[], |t| {
                            t.leaf("Type", &[kind.into()]);
                            t.leaf("TypedIndex", &[Value::Int(0)]);
                        });
                    }
                });
            },
        );
        used
    }

    fn fbx_node(&self, t: &mut Tree, id: i64, part: &Part) {
        let values = [Value::Long(id), named(&part.name, "Model"), "Mesh".into()];
        t.record("Model", &values, |t| {
            t.leaf("Version", &[Value::Int(232)]);
            t.record("Properties70", &[], |t| {
                if let Some(all) = placed(part) {
                    for (name, v) in ["Lcl Translation", "Lcl Rotation", "Lcl Scaling"]
                        .into_iter()
                        .zip(all)
                    {
                        let v = v.to_array().map(f64::from);
                        t.property(name, [name, "", "A"], &v);
                    }
                }
                // (Its first attribute is its geometry. Scale goes on to what is under it.)
                t.property("DefaultAttributeIndex", ["int", "Integer", ""], &[0.0]);
                t.property("InheritType", ["enum", "", ""], &[1.0]);
            });
            t.leaf("MultiLayer", &[Value::Int(0)]);
            t.leaf("MultiTake", &[Value::Int(0)]);
            t.leaf("Shading", &[Value::Bool(true)]);
            t.leaf("Culling", &["CullingOff".into()]);
        });
    }

    fn fbx_material(&self, t: &mut Tree, id: i64, slot: Slot) {
        let name = self.slot_name(slot);
        let shines = self.texture(slot, Role::Emissive).is_some();
        let has = |role| self.texture(slot, role).is_some();
        t.record(
            "Material",
            &[Value::Long(id), named(&name, "Material"), "".into()],
            |t| {
                t.leaf("Version", &[Value::Int(102)]);
                t.leaf("ShadingModel", &["Phong".into()]);
                t.leaf("MultiLayer", &[Value::Int(0)]);
                t.record("Properties70", &[], |t| {
                    t.property("DiffuseColor", COLOR, &[1.0; 3]);
                    t.property("DiffuseFactor", NUMBER, &[1.0]);
                    t.property("EmissiveColor", COLOR, &[f64::from(u8::from(shines)); 3]);
                    t.property("EmissiveFactor", NUMBER, &[f64::from(u8::from(shines))]);
                    t.property("SpecularColor", COLOR, &[1.0; 3]);
                    // (Blender's way with it: a quarter of this is the specular level. Half is what
                    // surfaces without one have.)
                    t.property("SpecularFactor", NUMBER, &[0.25]);
                    let rough = if has(Role::Roughness) { 0.0 } else { 0.5f64 };
                    let shine = ((1.0 - rough) * 10.0).powi(2);
                    t.property("Shininess", NUMBER, &[shine]);
                    t.property("ShininessExponent", NUMBER, &[shine]);
                    let metal = f64::from(u8::from(has(Role::Metallic)));
                    t.property("ReflectionFactor", NUMBER, &[metal]);
                    t.property("TransparentColor", COLOR, &[1.0; 3]);
                    t.property("TransparencyFactor", NUMBER, &[0.0]);
                    t.property("Opacity", NUMBER, &[1.0]);
                });
            },
        );
    }
}

fn stem(file: &Path) -> String {
    let name = file.file_stem().unwrap_or_default();
    name.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_say_where_they_end_in_both_widths() {
        for wide in [false, true] {
            let mut t = Tree::new(wide);
            t.record("A", &[Value::Int(3), Value::Bool(true)], |t| {
                t.leaf("B", &[Value::Ints(vec![7; 500])]);
            });
            let data = t.finish();
            let width = if wide { 8 } else { 4 };
            let read = |at: usize| {
                let mut v = [0; 8];
                v[..width].copy_from_slice(&data[at..at + width]);
                u64::from_le_bytes(v) as usize
            };
            let (end, count, length) = (read(27), read(27 + width), read(27 + 2 * width));
            assert_eq!((count, length), (2, 7));
            // After it the list of records ends, and then comes what all files end with.
            assert!(data[end..end + 3 * width + 1].iter().all(|b| *b == 0));
            assert_eq!(data[end + 3 * width + 1], 0xfa);
            assert_eq!(data[data.len() - 16], 0xf8);
            // (Half a thousand numbers are packed.)
            assert!(data.len() < 500);
        }
    }
}
