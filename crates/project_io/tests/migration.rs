//! Every older schema version must keep loading.

use cadmium_document::{BlendMode, LayerContent, SCHEMA_VERSION};
use cadmium_material::Channel;
use std::path::Path;

#[test]
fn v1_project_loads_and_upgrades() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1_project.dfproj");
    let loaded = cadmium_project_io::load(&path).expect("v1 file loads");
    assert_eq!(loaded.stored_as, cadmium_project_io::StoredAs::LegacyJson);
    assert!(loaded.mesh.is_none());
    let project = loaded.project;
    // Projects from before the embedding choice embed their mesh from now on.
    assert!(project.mesh.embed);
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    let set = &project.texture_sets[0];
    assert_eq!(set.layers.len(), 2);
    assert!(
        matches!(&set.layers[0].content, LayerContent::Paint { strokes } if strokes.len() == 1)
    );
    assert!(set.layers.iter().all(|l| l.mask.is_none()));
    assert_eq!(set.bake, Default::default());
    assert_eq!(set.layers[1].props.opacity, 0.5);
    // Fields added later take their defaults.
    assert_eq!(set.height_scale, 1.0);
    let stroke = match &set.layers[0].content {
        LayerContent::Paint { strokes } => &strokes[0],
        _ => unreachable!(),
    };
    assert_eq!(stroke.view, None);
    assert!(stroke.options.is_default());
}

#[test]
fn v6_projects_with_anchors_load_as_paint_anchors() {
    // A v6 file: anchors had no `stack` field and read paint.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1_project.dfproj");
    let mut value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("json");
    value["schema_version"] = 6.into();
    let layer = value["texture_sets"][0]["layers"][1].clone();
    let target = value["texture_sets"][0]["layers"][0]["id"].clone();
    let next = value["next_id"].as_u64().expect("next id");
    let mut masked = layer;
    masked["mask"] = serde_json::json!({
        "enabled": true,
        "invert": false,
        "base": "black",
        "effects": [{
            "id": next,
            "name": "Anchor",
            "enabled": true,
            "opacity": 1.0,
            "blend": "normal",
            "kind": {"kind": "anchor", "layer": target, "channel": "height"}
        }]
    });
    value["texture_sets"][0]["layers"][1] = masked;
    value["next_id"] = (next + 1).into();
    let dir = tempfile::tempdir().expect("dir");
    let file = dir.path().join("v6.dfproj");
    std::fs::write(&file, serde_json::to_string(&value).expect("json")).expect("write");
    let project = cadmium_project_io::load(&file)
        .expect("v6 file loads")
        .project;
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    let mask = project.texture_sets[0].layers[1]
        .mask
        .as_ref()
        .expect("mask");
    assert!(matches!(
        mask.effects[0].kind,
        cadmium_document::MaskEffectKind::Anchor { stack: false, .. }
    ));
}

#[test]
fn v7_projects_load_and_bake_the_new_mesh_maps_next_time() {
    // A v7 file: bake settings had no opacity or bent-normal switches.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1_project.dfproj");
    let mut value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("json");
    value["schema_version"] = 7.into();
    value["texture_sets"][0]["bake"] = serde_json::json!({
        "ao_rays": 32,
        "maps": {"normal": true, "ao": false}
    });
    let dir = tempfile::tempdir().expect("dir");
    let file = dir.path().join("v7.dfproj");
    std::fs::write(&file, serde_json::to_string(&value).expect("json")).expect("write");
    let project = cadmium_project_io::load(&file)
        .expect("v7 file loads")
        .project;
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    let bake = &project.texture_sets[0].bake;
    assert_eq!(bake.ao_rays, 32);
    assert!(!bake.maps.ao, "saved switches are kept");
    assert!(
        bake.maps.opacity && bake.maps.bent_normal,
        "new maps default to on"
    );
}

#[test]
fn v8_projects_keep_their_uvs_as_they_were_read() {
    // A v8 file: no choice of how UVs outside the 0-1 square are read.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1_project.dfproj");
    let mut value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("json");
    value["schema_version"] = 8.into();
    let dir = tempfile::tempdir().expect("dir");
    let file = dir.path().join("v8.dfproj");
    std::fs::write(&file, serde_json::to_string(&value).expect("json")).expect("write");
    let project = cadmium_project_io::load(&file)
        .expect("v8 file loads")
        .project;
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    assert!(!project.mesh.fold_uvs, "read as UDIM tiles, as it was");
}

#[test]
fn v14_projects_have_layers_that_are_everywhere_and_alike_in_every_channel() {
    // Saved by the last version with schema 14, as it was.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v14_project.cdproj");
    let loaded = cadmium_project_io::load(&path).expect("v14 file loads");
    assert_eq!(loaded.stored_as, cadmium_project_io::StoredAs::Package);
    let project = loaded.project;
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    assert!(!project.has_links());
    let (mut names, mut strokes) = (Vec::new(), 0);
    for set in &project.texture_sets {
        set.walk(&mut |l, _| {
            names.push(l.props.name.clone());
            if let LayerContent::Paint { strokes: s } = &l.content {
                strokes += s.len();
            }
            assert!(l.parts.is_none() && l.props.channels.is_empty());
            assert!(!l.props.locked && l.props.color.is_none());
        });
    }
    for name in ["Base", "Tint", "Rusty Iron", "Paint", "Soft"] {
        assert_eq!(names.iter().filter(|n| *n == name).count(), 2, "{name}");
    }
    assert_eq!(strokes, 3);
}

#[test]
fn v15_projects_have_fills_that_are_everywhere_and_paths_that_are_lines() {
    // Saved by the last version with schema 15, as it was.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v15_project.cdproj");
    let loaded = cadmium_project_io::load(&path).expect("v15 file loads");
    assert_eq!(loaded.stored_as, cadmium_project_io::StoredAs::Package);
    let project = loaded.project;
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    assert!(project.has_links() && !project.texture_sets.is_empty());
    let (mut fills, mut masks, mut paths) = (0, 0, 0);
    for set in &project.texture_sets {
        set.walk(&mut |l, _| {
            assert!(!l.has_decals());
            match &l.content {
                LayerContent::Fill {
                    textures: Some(t), ..
                } => {
                    fills += 1;
                    assert!(t.shape.is_none() && t.warp.is_none());
                }
                LayerContent::Paint { strokes } => {
                    for path in strokes.iter().filter_map(|s| s.options.path.as_ref()) {
                        paths += 1;
                        assert_eq!(path.shape, cadmium_painting::PathShape::Line);
                    }
                }
                _ => {}
            }
            for e in l.mask.iter().flat_map(|m| &m.effects) {
                if let cadmium_document::MaskEffectKind::Texture { warp, .. } = &e.kind {
                    masks += 1;
                    assert!(warp.is_none());
                }
            }
        });
    }
    assert_eq!((fills, masks), (4, 2));
    assert!(paths >= 3, "{paths}");
}

#[test]
fn v16_projects_have_the_uvs_of_their_mesh_and_a_metre_for_its_unit() {
    // Saved by the last version with schema 16, as it was.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v16_project.cdproj");
    let loaded = cadmium_project_io::load(&path).expect("v16 file loads");
    let project = loaded.project;
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    assert!(project.uvs.is_none());
    assert_eq!(project.unit, 1.0);
    let (mut decals, mut shapes) = (0, Vec::new());
    for set in &project.texture_sets {
        set.walk(&mut |l, _| {
            decals += u32::from(l.has_decals());
            if let LayerContent::Paint { strokes } = &l.content {
                let paths = strokes.iter().filter_map(|s| s.options.path.as_ref());
                shapes.extend(paths.map(|p| p.shape));
            }
        });
    }
    assert_eq!(decals, 1);
    assert!(matches!(
        shapes[..],
        [
            cadmium_painting::PathShape::Line,
            cadmium_painting::PathShape::Fill,
            cadmium_painting::PathShape::Ribbon { .. }
        ]
    ));
}

#[test]
fn v17_projects_know_no_files_of_their_images() {
    // Saved by the last version with schema 17, as it was. (What becomes of its
    // relief, `cadmium-core` tests: it takes the model's tiles.)
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v17_project.cdproj");
    let loaded = cadmium_project_io::load(&path).expect("v17 file loads");
    assert_eq!(loaded.schema, 17);
    let project = loaded.project;
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    assert!(project.resources.iter().all(|r| r.source.is_none()));
    assert!((project.unit - 1.5).abs() < 1e-6);
    let [w, h] = project.texture_sets[0].resolution;
    assert!(w == h && project.texture_sets[0].height_scale == 1.0);
}

#[test]
fn v18_projects_have_plain_surfaces() {
    // Saved by the last version with schema 18, as it was.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v18_project.cdproj");
    let loaded = cadmium_project_io::load(&path).expect("v18 file loads");
    assert_eq!(loaded.schema, 18);
    let project = loaded.project;
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    for set in &project.texture_sets {
        assert_eq!(set.surface, Default::default());
        assert!(set.channels.iter().all(|c| c.is_standard()));
    }
    assert_eq!(project.texture_sets[0].channels.len(), 7);
}

#[test]
fn v20_projects_have_groups_that_are_not_blended() {
    // Saved by the last version with schema 20, as it was: with modes on a group,
    // which did nothing, and on a layer in it, which did.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v20_project.cdproj");
    let loaded = cadmium_project_io::load(&path).expect("v20 file loads");
    assert_eq!(loaded.schema, 20);
    let project = loaded.project;
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    project.validate().expect("valid");
    let set = &project.texture_sets[0];
    let group = set.layers.iter().find(|l| l.is_group()).expect("a group");
    assert_eq!(group.props.blend, BlendMode::Normal);
    let mix = group.props.channels[&Channel::Roughness];
    assert_eq!((mix.opacity, mix.blend), (0.5, None));
    let LayerContent::Group { children } = &group.content else {
        panic!("a group");
    };
    assert_eq!(children[0].props.blend, BlendMode::Screen);
}

#[test]
fn v19_projects_have_no_graphs() {
    // Saved by the last version with schema 19, as it was: with OpenPBR's
    // channels, pictures in a fill and a mask, and a surface of its own.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v19_project.cdproj");
    let loaded = cadmium_project_io::load(&path).expect("v19 file loads");
    assert_eq!(loaded.schema, 19);
    let project = loaded.project;
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    project.validate().expect("valid");
    assert!(project.graphs.is_empty());
    let set = &project.texture_sets[0];
    assert!(set.channels.contains(&Channel::Coat));
    assert_ne!(set.surface, Default::default());
    let (mut fills, mut masks) = (0, 0);
    set.walk(&mut |l, _| {
        assert!(!l.has_graphs());
        if let cadmium_document::LayerContent::Fill {
            textures: Some(t), ..
        } = &l.content
        {
            assert!(t.graph.is_none() && !t.channels.is_empty());
            fills += 1;
        }
        masks += l.mask.iter().map(|m| m.effects.len()).sum::<usize>();
    });
    assert!(fills == 1 && masks == 2, "{fills} {masks}");
}

#[test]
fn v13_projects_show_everything_and_have_no_cameras() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1_project.dfproj");
    let mut value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("json");
    value["schema_version"] = 13.into();
    let dir = tempfile::tempdir().expect("dir");
    let file = dir.path().join("v13.cdproj");
    std::fs::write(&file, serde_json::to_string(&value).expect("json")).expect("write");
    let project = cadmium_project_io::load(&file)
        .expect("v13 file loads")
        .project;
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    assert!(project.view.is_default());
    project.texture_sets[0].walk(&mut |l, _| {
        if let cadmium_document::LayerContent::Paint { strokes } = &l.content {
            assert!(strokes.iter().all(|s| s.options.hidden.is_none()));
        }
    });
}

#[test]
fn v9_projects_load_with_strokes_that_follow_no_path() {
    // A v9 file: strokes are samples only.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1_project.dfproj");
    let mut value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("json");
    value["schema_version"] = 9.into();
    let dir = tempfile::tempdir().expect("dir");
    let file = dir.path().join("v9.dfproj");
    std::fs::write(&file, serde_json::to_string(&value).expect("json")).expect("write");
    let project = cadmium_project_io::load(&file)
        .expect("v9 file loads")
        .project;
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    let mut strokes = 0;
    for set in &project.texture_sets {
        let mut set = set.clone();
        set.for_each_stroke_mut(&mut |s| {
            strokes += 1;
            assert!(s.options.path.is_none());
        });
    }
    assert!(strokes > 0, "the fixture has strokes");
}

#[test]
fn v11_projects_load_with_the_brushes_they_were_painted_with() {
    // A v11 file: brushes had one shape, no grain, no variation and no taper at the end, and a
    // path's points only a place.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1_project.dfproj");
    let mut value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("json");
    value["schema_version"] = 11.into();
    let stroke = &mut value["texture_sets"][0]["layers"][0]["content"]["strokes"][0];
    stroke["brush"]["size_fade_in"] = 2.0.into();
    stroke["options"] = serde_json::json!({"path": {"points": [
        {"position": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]}
    ]}});
    let dir = tempfile::tempdir().expect("dir");
    let file = dir.path().join("v11.dfproj");
    std::fs::write(&file, serde_json::to_string(&value).expect("json")).expect("write");
    let project = cadmium_project_io::load(&file)
        .expect("v11 file loads")
        .project;
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    let LayerContent::Paint { strokes } = &project.texture_sets[0].layers[0].content else {
        panic!("a paint layer");
    };
    let b = &strokes[0].brush;
    assert!(b.grain.is_off() && b.variation.is_off() && !b.tapers_out());
    assert!(!b.measured_fades, "its fade-in is as long as it was");
    assert_eq!(b.shapes().1, 1);
    let point = strokes[0].options.path.as_ref().expect("a path").points[0];
    assert_eq!((point.size, point.opacity, point.handle), (1.0, 1.0, None));
}

#[test]
fn v12_projects_load_with_plain_fills() {
    // A v12 file: a fill layer had one value for each channel, and no pictures.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1_project.dfproj");
    let mut value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("json");
    value["schema_version"] = 12.into();
    value["next_id"] = 1000.into();
    let mut fill = value["texture_sets"][0]["layers"][0].clone();
    fill["id"] = 900.into();
    fill["mask"] = serde_json::Value::Null;
    fill["content"] = serde_json::json!({
        "kind": "fill", "values": {"roughness": [0.5, 0.5, 0.5, 0.5]}
    });
    value["texture_sets"][0]["layers"]
        .as_array_mut()
        .expect("layers")
        .push(fill);
    let dir = tempfile::tempdir().expect("dir");
    let file = dir.path().join("v12.cdproj");
    std::fs::write(&file, serde_json::to_string(&value).expect("json")).expect("write");
    let project = cadmium_project_io::load(&file)
        .expect("v12 file loads")
        .project;
    assert_eq!(project.schema_version, SCHEMA_VERSION);
    let layer = project.texture_sets[0].layers.last().expect("a layer");
    let LayerContent::Fill { values, textures } = &layer.content else {
        panic!("a fill layer");
    };
    assert_eq!(values.len(), 1);
    assert!(textures.is_none());
}
