//! The ZIP package: round trips of every kind of data, integrity checks, determinism, size.

use cadmium_document::{
    Layer, LayerContent, LayerId, MeshMapKind, MeshSource, Project, Resource, ResourceKind,
    StoredBake, StoredMap,
};
use cadmium_material::Channel;
use cadmium_painting::{BrushParams, ChannelValues, Stroke, StrokeSample, Tool};
use cadmium_project_io::{MIMETYPE, MeshFiles, ProjectIoError, StoredAs, from_bytes, to_bytes};
use glam::Vec3;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

fn stroke(n: usize, offset: f32) -> Stroke {
    let mut values = ChannelValues::new();
    values.insert(Channel::BaseColor, [0.8, 0.2, 0.1, 1.0]);
    Stroke {
        view: None,
        options: Default::default(),
        tool: Tool::Paint,
        brush: BrushParams::default(),
        values,
        seed: 7,
        samples: (0..n)
            .map(|i| {
                let t = i as f32 / n as f32;
                StrokeSample {
                    tangent: Some([1.0, 0.0, 0.0]),
                    radius: None,
                    uv: Some([t, 0.3]),
                    position: Vec3::new(t * 1.7 - 0.85, (t * 9.0).sin() * 0.3, offset),
                    normal: Vec3::new(0.1, 0.2, 0.97).normalize(),
                    view_dir: -Vec3::Z,
                    pressure: 1.0,
                    time: t * 2.5,
                    surface: None,
                    opacity: None,
                    segment_start: i == 0,
                }
            })
            .collect(),
    }
}

/// A PNG-signed blob, stored rather than deflated.
fn png() -> Vec<u8> {
    let mut b = b"\x89PNG\r\n\x1a\n".to_vec();
    b.extend((0..2000u32).map(|i| (i * 31 % 251) as u8));
    b
}

/// A project with strokes, an embedded image, a stored bake and a mesh.
fn rich() -> (Project, MeshFiles) {
    let mut p = Project::new(
        MeshSource {
            path: "meshes/body.obj".into(),
            sha256: "ab".repeat(32),
            uv_set: 0,
            embed: true,
            fold_uvs: false,
            cut_uvs: false,
        },
        ["Body".to_owned()],
        ["Skin".to_owned()],
        [256, 256],
    );
    p.resources
        .push(Resource::new("decal", ResourceKind::Image, png()));
    let layer_id = LayerId(p.allocate_id());
    let mut layer = Layer::paint(layer_id, "Painted");
    layer.content = LayerContent::Paint {
        strokes: (0..40).map(|k| stroke(200, k as f32 * 0.01)).collect(),
    };
    p.texture_sets[0].layers.push(layer);
    p.texture_sets[0].baked = Some(Arc::new(StoredBake {
        settings: Default::default(),
        resolution: [256, 256],
        bounds: [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0],
        maps: vec![StoredMap {
            kind: MeshMapKind::AmbientOcclusion,
            png: png(),
        }],
        tile_scales: Default::default(),
        skew: 5,
        made: [(MeshMapKind::AmbientOcclusion, Default::default())].into(),
        turned: Some(cadmium_document::StoredImage { png: png() }),
    }));
    p.uvs = Some(Arc::new(cadmium_document::MadeUvs {
        materials: [("Skin".to_owned(), Default::default())].into(),
        objects: vec![cadmium_document::ObjectUvs {
            object: "Body".into(),
            corners: (0..50)
                .map(|k| [0.0, 0.1, 0.2].map(|v| glam::Vec2::new(k as f32 / 50.0, v)))
                .collect(),
        }],
    }));
    // (A number that is read back as another one by a parser that is not exact.)
    p.unit = 0.410_000_000_000_000_03;
    let mesh = MeshFiles {
        main: "body.obj".into(),
        files: vec![
            ("body.obj".into(), b"mtllib body.mtl\nv 0 0 0\n".repeat(50)),
            ("body.mtl".into(), b"newmtl Skin\nKd 1 1 1\n".to_vec()),
        ],
    };
    (p, mesh)
}

#[test]
fn packages_round_trip_strokes_images_bakes_and_meshes() {
    let (p, mesh) = rich();
    let bytes = to_bytes(&p, Some(&mesh)).expect("package");
    let back = from_bytes(&bytes, Path::new("rich.cdproj")).expect("load");
    assert_eq!(back.stored_as, StoredAs::Package);
    assert_eq!(back.project, p);
    assert_eq!(back.mesh.as_ref(), Some(&mesh));

    // The layout: mimetype first and uncompressed, then the document and blobs.
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(&bytes)).expect("zip");
    {
        let first = zip.by_index(0).expect("entry");
        assert_eq!(first.name().expect("name"), "mimetype");
        assert_eq!(first.compression(), zip::CompressionMethod::Stored);
    }
    let mut doc = String::new();
    zip.by_name("project.json")
        .expect("doc")
        .read_to_string(&mut doc)
        .expect("read");
    assert!(doc.contains("\"$blob\""));
    assert!(!doc.contains("\"samples\""), "strokes live in blobs");
    assert!(!doc.contains("iVBOR"), "no base64 PNGs in the document");
    let doc: serde_json::Value = serde_json::from_str(&doc).expect("json");
    let corners = &doc["uvs"]["objects"][0]["corners"];
    assert!(corners["$blob"].is_string(), "made UVs live in blobs");
    // The image and the bake have the same bytes: one stored blob.
    let names: Vec<String> = zip
        .file_names()
        .filter_map(|n| n.ok().map(|n| n.into_owned()))
        .collect();
    let stored = names
        .iter()
        .filter(|n| n.starts_with("blobs/"))
        .filter(|n| {
            zip.by_name(n)
                .is_ok_and(|f| f.compression() == zip::CompressionMethod::Stored)
        })
        .count();
    assert_eq!(stored, 1);
    assert!(
        bytes
            .windows(MIMETYPE.len())
            .any(|w| w == MIMETYPE.as_bytes())
    );
}

#[test]
fn bake_sources_ride_along_by_their_stored_paths() {
    let (p, mesh) = rich();
    let high = MeshFiles {
        main: "high.obj".into(),
        files: vec![(
            "high.obj".into(),
            b"v 0 0 1
"
            .repeat(20),
        )],
    };
    let mut sources = std::collections::BTreeMap::new();
    sources.insert(
        "../meshes/high.obj".to_owned(),
        std::sync::Arc::new(high.clone()),
    );
    let bytes = cadmium_project_io::to_bytes_with(&p, Some(&mesh), &sources).expect("package");
    let back = from_bytes(&bytes, Path::new("rich.cdproj")).expect("load");
    assert_eq!(back.bake_sources, sources);
    assert_eq!(back.mesh.as_ref(), Some(&mesh));
    // Without sources, none come back.
    let plain =
        from_bytes(&to_bytes(&p, Some(&mesh)).expect("package"), Path::new("p")).expect("load");
    assert!(plain.bake_sources.is_empty());
}

#[test]
fn identical_projects_produce_identical_files() {
    let (p, mesh) = rich();
    assert_eq!(
        to_bytes(&p, Some(&mesh)).expect("first"),
        to_bytes(&p, Some(&mesh)).expect("second")
    );
}

#[test]
fn packages_are_much_smaller_than_json_for_strokes() {
    let (p, _) = rich();
    let package = to_bytes(&p, None).expect("package").len();
    let json = serde_json::to_vec(&p).expect("json").len();
    println!("package {package} bytes, JSON {json} bytes");
    assert!(package * 3 < json, "package {package} vs JSON {json}");
}

#[test]
fn damaged_blobs_and_foreign_archives_are_rejected() {
    let (p, mesh) = rich();
    let bytes = to_bytes(&p, Some(&mesh)).expect("package");
    // Flip a byte inside the stored PNG blob: its name no longer matches its contents.
    let at = bytes
        .windows(8)
        .position(|w| w == b"\x89PNG\r\n\x1a\n")
        .expect("stored png");
    let mut damaged = bytes.clone();
    damaged[at + 100] ^= 0x55;
    assert!(matches!(
        from_bytes(&damaged, Path::new("d.cdproj")),
        Err(ProjectIoError::Corrupt { .. })
    ));
    // Truncation.
    assert!(matches!(
        from_bytes(&bytes[..bytes.len() * 2 / 3], Path::new("t.cdproj")),
        Err(ProjectIoError::Corrupt { .. })
    ));
    // A ZIP that is not a project.
    let mut other = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    other
        .start_file("readme.txt", zip::write::SimpleFileOptions::default())
        .expect("entry");
    other.write_all(b"hello").expect("write");
    let other = other.finish().expect("finish").into_inner();
    assert!(matches!(
        from_bytes(&other, Path::new("o.cdproj")),
        Err(ProjectIoError::NotAProject(_))
    ));
}

/// A package saved under the former name (Firefly): its mimetype and format marker were
/// Firefly's. It opens like any other.
#[test]
fn packages_saved_as_firefly_projects_load() {
    let (p, mesh) = rich();
    let now = to_bytes(&p, Some(&mesh)).expect("package");
    // The same package with Firefly's names in it.
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(now)).expect("zip");
    let mut out = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).expect("entry");
        let name = entry.name().expect("name").to_string();
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes).expect("read");
        let bytes = match name.as_str() {
            "mimetype" => b"application/x-firefly-project".to_vec(),
            "project.json" => String::from_utf8(bytes)
                .expect("text")
                .replace("\"cadmium-project\"", "\"firefly-project\"")
                .into_bytes(),
            _ => bytes,
        };
        out.start_file(name, stored).expect("start");
        out.write_all(&bytes).expect("write");
    }
    let old = out.finish().expect("finish").into_inner();
    let text = String::from_utf8_lossy(&old).into_owned();
    assert!(text.contains("x-firefly-project") && text.contains("\"firefly-project\""));
    let back = from_bytes(&old, Path::new("old.ffproj")).expect("a Firefly package");
    assert_eq!(back.stored_as, StoredAs::Package);
    assert_eq!(back.project, p);
    // Another mimetype is not a project.
    let mut other = old.clone();
    let at = other
        .windows(13)
        .position(|w| w == b"x-firefly-pro")
        .expect("the mimetype");
    other[at + 2..at + 9].copy_from_slice(b"rabbits");
    assert!(from_bytes(&other, Path::new("other.cdproj")).is_err());
}

#[test]
fn legacy_json_projects_load() {
    let (p, _) = rich();
    let mut doc = serde_json::to_value(&p).expect("json");
    doc.as_object_mut()
        .expect("object")
        .insert("format".into(), "dragonfly-project".into());
    let back = from_bytes(
        &serde_json::to_vec(&doc).expect("bytes"),
        Path::new("old.dfproj"),
    )
    .expect("legacy load");
    assert_eq!(back.stored_as, StoredAs::LegacyJson);
    assert_eq!(back.project, p);
}
