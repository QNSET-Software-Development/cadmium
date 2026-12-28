use super::*;
use cadmium_mesh::{fixtures, import};

fn plain() -> ModelOptions {
    ModelOptions {
        polygons: true,
        subdivide: 0,
        displace: None,
        unit: 1.0,
    }
}

/// A picture file for every role of every material of `scene`.
fn textures(dir: &Path, scene: &Scene, tiles: &[Option<u32>]) -> BTreeMap<u32, MaterialFiles> {
    let folder = dir.join("my textures");
    std::fs::create_dir_all(&folder).expect("folder");
    let image = cadmium_image_io::RawImage {
        width: 2,
        height: 2,
        components: 4,
        pixels: cadmium_image_io::RawPixels::U8([200, 100, 50, 255].repeat(4)),
    };
    let data = cadmium_image_io::encode_png_raw(&image).expect("png");
    (0..scene.materials.len() as u32)
        .map(|m| {
            let mut files = BTreeMap::new();
            for role in [
                Role::BaseColor,
                Role::Orm,
                Role::Roughness,
                Role::Metallic,
                Role::Normal,
                Role::Emissive,
                Role::Opacity,
            ] {
                for tile in tiles {
                    let t = tile.map(|t| format!(".{t}")).unwrap_or_default();
                    let path = folder.join(format!("M{m}_{role:?}{t}.png"));
                    std::fs::write(&path, &data).expect("written");
                    files.insert((role, *tile), path);
                }
            }
            let solid = Solid::Blended;
            let surface = Default::default();
            (
                m,
                MaterialFiles {
                    solid,
                    files,
                    surface,
                },
            )
        })
        .collect()
}

fn triangles(scene: &Scene) -> usize {
    scene.objects.iter().map(|o| o.triangles.len()).sum()
}

/// Where the triangles' middles are, with their normals' directions and UVs, in any order.
fn shape(scene: &Scene) -> Vec<[i32; 5]> {
    let s = cadmium_mesh::SurfaceMesh::from_scene(scene, 0).expect("uv");
    let mut out: Vec<[i32; 5]> = (0..s.triangles.len() as u32)
        .map(|t| {
            let [a, b, c] = s.triangle_positions(t);
            let m = (a + b + c) / 3.0;
            let uv = s.authored_triangle_uvs(t).iter().sum::<Vec2>() / 3.0;
            [m.x, m.y, m.z, uv.x, uv.y].map(|v| (v * 1000.0).round() as i32)
        })
        .collect();
    out.sort_unstable();
    out
}

fn near(a: &[[i32; 5]], b: &[[i32; 5]]) -> bool {
    // (Rounding may put neighbours in another order: each has one within a thousandth or two.)
    let close = |x: &[i32; 5], y: &[i32; 5]| x.iter().zip(y).all(|(p, q)| (p - q).abs() <= 2);
    a.len() == b.len() && a.iter().all(|x| b.iter().any(|y| close(x, y)))
}

#[test]
fn every_format_comes_back_as_the_model_it_was() {
    let dir = tempfile::tempdir().expect("dir");
    let mut scene = fixtures::cube(3);
    // Standing somewhere, turned, stretched and mirrored.
    scene.objects[0].world_from_object = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0))
        * Mat4::from_rotation_y(0.6)
        * Mat4::from_scale(Vec3::new(-1.0, 1.5, 0.5));
    // Its triangles are the halves of squares.
    let n = scene.objects[0].triangles.len() as u32;
    scene.objects[0].triangle_face = (0..n).map(|t| t / 2).collect();
    let files = textures(dir.path(), &scene, &[None]);
    for format in ModelFormat::ALL {
        let path = dir.path().join(format!("a model.{}", format.extension()));
        let written = write_model(&path, format, &scene, 0, &plain(), &files, &HashMap::new())
            .expect("written");
        assert!(written.iter().all(|f| f.is_file()) && written[0] == path);
        let back = import::import(&path).expect("read back");
        assert_eq!(triangles(&back), triangles(&scene), "{format:?}");
        assert!(near(&shape(&back), &shape(&scene)), "{format:?}");
        let names: Vec<&str> = back.materials.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["Side", "Cap"], "{format:?}");
        // The surface faces the way it did.
        let normals = |s: &Scene| {
            let s = cadmium_mesh::SurfaceMesh::from_scene(s, 0).expect("uv");
            (0..s.triangles.len() as u32)
                .filter(|&t| {
                    let n = s.normals[s.triangles[t as usize][0] as usize];
                    s.face_normal(t).dot(n) > 0.5
                })
                .count()
        };
        assert_eq!(normals(&back), triangles(&back), "{format:?}");
        assert_eq!(normals(&scene), triangles(&scene));
        // Polygons where the format has them.
        let faces: usize = back
            .objects
            .iter()
            .map(|o| {
                let mut f = o.triangle_face.clone();
                f.dedup();
                f.len()
            })
            .sum();
        if format.has_polygons() {
            assert_eq!(2 * faces, triangles(&scene), "{format:?}");
        }
    }
}

#[test]
fn textures_are_found_from_the_file() {
    let dir = tempfile::tempdir().expect("dir");
    let scene = fixtures::cube(1);
    let files = textures(dir.path(), &scene, &[None]);
    let write = |format: ModelFormat| {
        let path = dir.path().join(format!("m.{}", format.extension()));
        let options = ModelOptions {
            unit: 0.01,
            ..plain()
        };
        write_model(&path, format, &scene, 0, &options, &files, &HashMap::new()).expect("written");
        std::fs::read(&path).expect("read")
    };
    let gltf: Value = serde_json::from_slice(&write(ModelFormat::Gltf)).expect("json");
    let images = gltf["images"].as_array().expect("images");
    assert_eq!(images.len(), 8, "four for each material");
    assert_eq!(images[0]["uri"], "my%20textures/M0_BaseColor.png");
    let m = &gltf["materials"][0];
    assert_eq!(m["alphaMode"], "BLEND");
    assert_eq!(
        m["occlusionTexture"],
        m["pbrMetallicRoughness"]["metallicRoughnessTexture"]
    );
    // (In metres.)
    assert!((gltf["nodes"][0]["matrix"][0].as_f64().expect("scaled") - 0.01).abs() < 1e-7);
    let glb = write(ModelFormat::Glb);
    assert_eq!(&glb[..4], b"glTF");
    assert_eq!(
        glb.len(),
        u32::from_le_bytes(glb[8..12].try_into().expect("four")) as usize
    );
    let parsed = gltf::Gltf::from_slice(&glb).expect("sound");
    assert!(
        parsed
            .images()
            .all(|i| matches!(i.source(), gltf::image::Source::View { .. }))
    );

    write(ModelFormat::Obj);
    let library = std::fs::read_to_string(dir.path().join("m.mtl")).expect("read");
    for line in [
        "newmtl Side",
        "map_Kd my textures/M0_BaseColor.png",
        "map_Pr my textures/M0_Roughness.png",
        "map_Bump -bm 1 my textures/M0_Normal.png",
    ] {
        assert!(library.lines().any(|l| l == line), "{line} in {library}");
    }
    let usd = String::from_utf8(write(ModelFormat::Usda)).expect("text");
    assert!(usd.contains("metersPerUnit = 0.01"));
    assert!(usd.contains("@my textures/M1_Orm.png@"));

    // The archive's files start at multiples of 64 bytes, uncompressed, the text first.
    let zip = write(ModelFormat::Usdz);
    let mut at = 0;
    let mut names = Vec::new();
    while zip[at..].starts_with(b"PK\x03\x04") {
        let u16_at = |k: usize| u16::from_le_bytes([zip[at + k], zip[at + k + 1]]) as usize;
        let size = u32::from_le_bytes(zip[at + 18..at + 22].try_into().expect("four")) as usize;
        assert_eq!(u16_at(8), 0, "stored");
        let start = at + 30 + u16_at(26) + u16_at(28);
        assert_eq!(start % 64, 0);
        names.push(String::from_utf8_lossy(&zip[at + 30..at + 30 + u16_at(26)]).into_owned());
        let crc = u32::from_le_bytes(zip[at + 14..at + 18].try_into().expect("four"));
        assert_eq!(crc, crc32(&zip[start..start + size]));
        at = start + size;
    }
    assert_eq!(names[0], "model.usda");
    assert!(names.contains(&"textures/M0_BaseColor.png".to_owned()));
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
}

#[test]
fn udim_tiles_are_materials_of_their_own_or_one_with_many_files() {
    let dir = tempfile::tempdir().expect("dir");
    let scene = fixtures::udim_plane(4);
    let tiles = [Some(1001), Some(1002), Some(1011)];
    let files = textures(dir.path(), &scene, &tiles);
    let write = |format: ModelFormat| {
        let path = dir.path().join(format!("u.{}", format.extension()));
        write_model(&path, format, &scene, 0, &plain(), &files, &HashMap::new()).expect("written");
        path
    };
    for format in [ModelFormat::Glb, ModelFormat::Obj] {
        let back = import::import(&write(format)).expect("read back");
        let mut names: Vec<&str> = back.materials.iter().map(|m| m.name.as_str()).collect();
        names.sort_unstable();
        let name = &scene.materials[0].name;
        let wanted: Vec<String> = tiles
            .iter()
            .flatten()
            .map(|t| format!("{name}.{t}"))
            .collect();
        assert_eq!(names, wanted);
        let inside = |p: &Vec2| (-1e-4..1.0001).contains(&p.x) && (-1e-4..1.0001).contains(&p.y);
        assert!(back.objects.iter().all(|o| o.uv_sets[0].iter().all(inside)));
        assert!((uv_area(&back) - uv_area(&scene)).abs() < 1e-3);
    }
    let usd = write(ModelFormat::Usda);
    let text = std::fs::read_to_string(&usd).expect("text");
    assert!(
        text.contains("@my textures/M0_BaseColor.<UDIM>.png@"),
        "{text}"
    );
    let back = import::import(&usd).expect("read back");
    assert_eq!(back.materials.len(), 1);
    assert!(near(&shape(&back), &shape(&scene)));
}

#[test]
fn painted_height_becomes_the_shape_without_cracks() {
    let dir = tempfile::tempdir().expect("dir");
    let scene = fixtures::cube(1);
    // As high as can be everywhere.
    let field = HeightField {
        width: 1,
        height: 1,
        values: vec![65535],
        tiles: Vec::new(),
    };
    let heights = HashMap::from([(0, field.clone()), (1, field)]);
    let options = ModelOptions {
        subdivide: 2,
        displace: Some(0.2),
        ..plain()
    };
    let path = dir.path().join("high.obj");
    write_model(
        &path,
        ModelFormat::Obj,
        &scene,
        0,
        &options,
        &BTreeMap::new(),
        &heights,
    )
    .expect("written");
    let back = import::import(&path).expect("read back");
    assert_eq!(triangles(&back), 16 * triangles(&scene));
    let s = cadmium_mesh::SurfaceMesh::from_scene(&back, 0).expect("uv");
    let (lo, hi) = s.bounds();
    assert!((hi - Vec3::splat(0.6)).abs().max_element() < 0.05, "{hi}");
    assert!((lo + hi).abs().max_element() < 1e-4);
    // Every side of a triangle is another's as well, across edges and seams.
    let mut sides: HashMap<([u32; 3], [u32; 3]), i32> = HashMap::new();
    for t in 0..s.triangles.len() as u32 {
        let p = s.triangle_positions(t).map(bits3);
        for k in 0..3 {
            let (a, b) = (p[k], p[(k + 1) % 3]);
            let (key, by) = if a < b { ((a, b), 1) } else { ((b, a), -1) };
            *sides.entry(key).or_default() += by;
        }
    }
    assert!(sides.values().all(|n| *n == 0), "closed");
    // Too fine is refused before anything is made.
    let huge = Scene {
        objects: vec![fixtures::cube(40).objects.remove(0); 40],
        ..fixtures::cube(1)
    };
    let options = ModelOptions {
        subdivide: 6,
        ..options
    };
    let e = write_model(
        &path,
        ModelFormat::Obj,
        &huge,
        0,
        &options,
        &BTreeMap::new(),
        &heights,
    );
    assert!(matches!(e, Err(ModelError::TooFine(_))));
}

#[test]
fn solidity_is_told_by_what_is_there() {
    let valid = vec![true; 100];
    assert_eq!(solidity(&[65535; 100], &valid), Solid::All);
    let mut holes = vec![65535u16; 100];
    holes[..40].fill(0);
    holes[40..44].fill(30000);
    assert_eq!(solidity(&holes, &valid), Solid::CutOut);
    holes[..60].fill(30000);
    assert_eq!(solidity(&holes, &valid), Solid::Blended);
    assert_eq!(solidity(&[0; 100], &[false; 100]), Solid::All);
}

/// Coats, fuzz, glass and the rest are in the files that can say them, each with its texture.
#[test]
fn layered_surfaces_are_written_for_who_can_show_them() {
    let dir = tempfile::tempdir().expect("dir");
    let scene = fixtures::material_ball(16);
    let mut files = textures(dir.path(), &scene, &[None]);
    let plain_files = files.clone();
    let m = files.get_mut(&0).expect("a material");
    let any = m.files[&(Role::BaseColor, None)].clone();
    for role in [
        Role::Specular,
        Role::Coat,
        Role::CoatColor,
        Role::Sheen,
        Role::Fuzz,
        Role::FuzzRoughness,
        Role::Subsurface,
        Role::Transmission,
        Role::ThinFilm,
        Role::Anisotropy,
    ] {
        let path = any.with_file_name(format!("{role:?}.png"));
        std::fs::copy(&any, &path).expect("copied");
        m.files.insert((role, None), path);
    }
    m.surface.ior = 1.4;
    let write = |name: &str, format, files: &BTreeMap<u32, MaterialFiles>| {
        let path = dir.path().join(name);
        write_model(&path, format, &scene, 0, &plain(), files, &HashMap::new()).expect("written");
        std::fs::read_to_string(&path).expect("text")
    };
    let gltf = write("ball.gltf", ModelFormat::Gltf, &files);
    let gltf: serde_json::Value = serde_json::from_str(&gltf).expect("json");
    let extensions = &gltf["materials"][0]["extensions"];
    for (name, texture) in [
        ("clearcoat", Some("clearcoatTexture")),
        ("sheen", Some("sheenColorTexture")),
        ("transmission", Some("transmissionTexture")),
        ("specular", Some("specularColorTexture")),
        ("iridescence", Some("iridescenceTexture")),
        ("anisotropy", Some("anisotropyTexture")),
        ("ior", None),
    ] {
        let name = format!("KHR_materials_{name}");
        let used = gltf["extensionsUsed"].as_array().expect("listed");
        assert!(
            used.iter().any(|u| u == name.as_str()),
            "{name} is not listed"
        );
        assert!(extensions[&name].is_object(), "{name}");
        if let Some(t) = texture {
            let index = extensions[&name][t]["index"].as_u64().expect("a texture") as usize;
            assert!(gltf["textures"][index].is_object(), "{name}: {t}");
        }
    }
    let usd = write("ball.usda", ModelFormat::Usda, &files);
    for input in [
        "coat_weight",
        "coat_color",
        "coat_roughness",
        "fuzz_weight",
        "fuzz_color",
        "fuzz_roughness",
        "subsurface_weight",
        "subsurface_color",
        "transmission_weight",
        "thin_film_weight",
        "thin_film_thickness",
        "specular_roughness_anisotropy",
        "specular_weight",
    ] {
        assert!(usd.contains(&format!("inputs:{input}.connect")), "{input}");
    }
    assert!(usd.contains("ND_open_pbr_surface_surfaceshader") && usd.contains("UsdPreviewSurface"));
    // A plain surface is written as plainly as ever.
    let gltf = write("plain.gltf", ModelFormat::Gltf, &plain_files);
    assert!(!gltf.contains("clearcoat") && !gltf.contains("KHR_materials_ior"));
}

/// A material that has a number like a tile's in its name: only the tile's becomes the mark.
#[test]
fn a_materials_own_number_is_not_taken_for_a_tiles() {
    let dir = tempfile::tempdir().expect("dir");
    let scene = fixtures::udim_plane(2);
    let tiles: Vec<u32> = vec![1001, 1002];
    let mut files = MaterialFiles::default();
    for t in &tiles {
        let path = dir.path().join(format!("Wall_1001_Color.{t}.png"));
        std::fs::write(&path, b"png").expect("written");
        files.files.insert((Role::BaseColor, Some(*t)), path);
    }
    let path = dir.path().join("wall.usda");
    let files = BTreeMap::from([(0, files)]);
    write_model(
        &path,
        ModelFormat::Usda,
        &scene,
        0,
        &plain(),
        &files,
        &HashMap::new(),
    )
    .expect("written");
    let text = std::fs::read_to_string(&path).expect("text");
    assert!(text.contains("@Wall_1001_Color.<UDIM>.png@"), "{text}");
}
