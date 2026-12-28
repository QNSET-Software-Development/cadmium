//! Exports with tiled materials apart, put together again as their manifest says.

use crate::script::ScriptServer;
use cadmium_export::layered::LayeredSet;
use cadmium_export::preset::Manifest;
use cadmium_image_io::{Image, read_png};
use glam::{Vec2, Vec3};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn call(s: &mut ScriptServer, method: &str, params: Value) -> Value {
    s.call(method, &params)
        .unwrap_or_else(|e| panic!("{method}: {e}"))
}

/// Two tiled materials (one half covering, one where cells are) on a fill of its own colour, under a
/// third that is not one, with occlusion and relief, on a baked model.
fn project(target: &str) -> ScriptServer {
    let mut server = ScriptServer::new(None);
    let s = &mut server;
    call(s, "open", json!({"path": target, "resolution": 256}));
    let channels = [
        "base_color",
        "roughness",
        "metallic",
        "normal",
        "height",
        "ambient_occlusion",
    ];
    let sets = call(s, "info", json!({}))["texture_sets"].clone();
    for set in sets.as_array().expect("sets") {
        call(
            s,
            "set_channels",
            json!({"channels": channels, "set": set["name"]}),
        );
    }
    call(s, "bake", json!({}));
    let fill = |s: &mut ScriptServer, name: &str, p: Value| {
        let layer = call(s, "add_layer", json!({"kind": "fill", "name": name}));
        let mut p = p;
        p["layer"] = layer.clone();
        call(s, "set_fill", p);
        layer
    };
    let plain =
        json!({"base_color": "#3060a0", "roughness": 0.4, "values": {"ambient_occlusion": 0.7}});
    fill(s, "Below", plain);
    let at = |turn: f32, x: f32| json!({"projection": "uv", "size": 0.5, "rotation_deg": turn, "offset": [x, 0.25]});
    let bricks = fill(
        s,
        "Old bricks",
        json!({"graph": "Brick Wall", "placement": at(0.0, 0.0)}),
    );
    let leather = json!({"base_color": "leather", "normal": "leather", "roughness": "paper"});
    let hide = fill(
        s,
        "Hide",
        json!({"textures": leather, "placement": at(90.0, 0.5)}),
    );
    for layer in [&bricks, &hide] {
        call(s, "tile_layer", json!({"layer": layer, "size": 128}));
    }
    call(s, "set_layer", json!({"layer": bricks, "opacity": 0.8}));
    call(s, "add_mask", json!({"layer": hide, "base": "black"}));
    call(s, "add_effect", json!({"layer": hide, "kind": "cellular"}));
    let over = fill(s, "Over", json!({"base_color": "#a08010"}));
    call(s, "add_mask", json!({"layer": over, "base": "black"}));
    call(s, "add_effect", json!({"layer": over, "kind": "noise"}));
    server
}

struct Files(Vec<PathBuf>);

impl Files {
    /// The picture of `map` (for UDIM tile `tile`).
    fn get(&self, map: &str, tile: Option<u32>) -> Option<Image> {
        let named = |p: &&PathBuf| {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned());
            let name = name.unwrap_or_default();
            name.contains(&format!("_{map}."))
                && tile.is_none_or(|t| name.contains(&format!(".{t}.")))
        };
        let path = self.0.iter().find(named)?;
        Some(read_png(path).unwrap_or_else(|e| panic!("{e}")))
    }
}

fn texel(i: &Image, k: usize) -> Vec3 {
    let n = i.data.len() / (i.width * i.height) as usize;
    let v = &i.data[k * n..];
    match n {
        1 | 2 => Vec3::splat(v[0]),
        _ => Vec3::new(v[0], v[1], v[2]),
    }
}

/// Puts `map` of UDIM tile `tile` of `set` together, and says how far it is from `whole`: at most
/// (of normals: but for one in a hundred), and on average.
fn compare(set: &LayeredSet, whole: &Files, map: &str, tile: Option<u32>) -> (f32, f32) {
    let light = |v: Vec3| match map {
        "BaseColor" => v.map(cadmium_material::color::srgb_to_linear),
        "Normal" => v * 2.0 - Vec3::ONE,
        _ => v,
    };
    let channel = match map {
        "BaseColor" => "Base Color",
        "AmbientOcclusion" => "Ambient Occlusion",
        other => other,
    };
    let unique = Files(set.unique.clone()).get(map, tile).expect("unique");
    let expected = whole.get(map, tile).expect("whole");
    let side = unique.width;
    let weights: Vec<Image> = (set.weights.iter())
        .map(|w| Files(w.clone()).get("Weights1", tile).expect("weights"))
        .collect();
    let tiles: Vec<_> = (set.materials.iter())
        .map(|m| {
            // (Relief counts for normals.)
            let gives = |c: &str| m.channels.iter().any(|x| x.eq_ignore_ascii_case(c));
            let gives = gives(channel) || (map == "Normal" && gives("Height"));
            (m, Files(m.files.clone()).get(map, None).filter(|_| gives))
        })
        .collect();
    let mut all = Vec::new();
    let corner = tile.map_or(Vec2::ZERO, |t| {
        Vec2::new(((t - 1001) % 10) as f32, ((t - 1001) / 10) as f32)
    });
    for k in 0..(side * side) as usize {
        let (x, y) = (k as u32 % side, k as u32 / side);
        // (At the edge of a texture relief is seen from one side; a tile goes on there.)
        if map == "Normal" && [x, y].iter().any(|v| *v == 0 || *v + 1 == side) {
            continue;
        }
        let uv = Vec2::new(x as f32 + 0.5, (side - y) as f32 - 0.5) / side as f32 + corner;
        let (mut share, mut of) = (0.0, Vec3::ZERO);
        for (m, picture) in &tiles {
            let Some(picture) = picture else { continue };
            let k4 = "rgba".find(m.component).expect("one of them");
            let w = weights[m.weights].data[4 * k + k4];
            let at = m.uv.map(|r| r[0] * uv.x + r[1] * uv.y + r[2]);
            // (It lies texel on texel here.)
            let n = m.size as f32;
            let of_texel = |v: f32| ((v - v.floor()) * n) as u32 % m.size;
            let (tx, ty) = (of_texel(at[0]), m.size - 1 - of_texel(at[1]));
            let mut v = light(texel(picture, (ty * m.size + tx) as usize));
            if map == "Normal" {
                let ([rx, ry], [ux, uy]) = (m.right, m.up);
                v = Vec3::new(rx * v.x + ux * v.y, ry * v.x + uy * v.y, v.z);
            }
            share += w;
            of += w * v;
        }
        let own = light(texel(&unique, k));
        let made = match map {
            "Normal" => {
                let d = (of + (1.0 - share) * Vec3::Z).normalize();
                let (t, u) = (own + Vec3::Z, d * Vec3::new(-1.0, -1.0, 1.0));
                t * t.dot(u) / t.z - u
            }
            "AmbientOcclusion" => own * (1.0 - share + of.x),
            _ => own * (1.0 - share) + of,
        };
        let shown = match map {
            "BaseColor" => made.map(|v| cadmium_material::color::linear_to_srgb(v.clamp(0.0, 1.0))),
            "Normal" => made.normalize() * 0.5 + Vec3::splat(0.5),
            _ => made,
        };
        let off = (shown - texel(&expected, k)).abs().max_element();
        all.push(off);
    }
    all.sort_by(f32::total_cmp);
    // (Where a tile's relief is all but upright, no normal under it gives what is wanted.)
    let share = if map == "Normal" { 0.99 } else { 1.0 };
    let most = all[((all.len() - 1) as f32 * share) as usize];
    (most, all.iter().sum::<f32>() / all.len() as f32)
}

fn exported(s: &mut ScriptServer, dir: &Path, more: Value) -> (Files, Manifest) {
    let mut p = json!({"folder": dir.display().to_string(), "padding": 0});
    for (k, v) in more.as_object().expect("options") {
        p[k] = v.clone();
    }
    let report = call(s, "export", p);
    let files = report["files"].as_array().expect("files").iter();
    let files = files
        .map(|f| f["path"].as_str().expect("path").into())
        .collect();
    let manifest = report["manifest"].as_str().expect("a manifest");
    let text = std::fs::read_to_string(manifest).expect("written");
    (
        Files(files),
        serde_json::from_str(&text).expect("as it was"),
    )
}

#[test]
fn layered_exports_give_the_texture_set_when_put_together() {
    for (target, tiles) in [
        ("fixture:cube", vec![None]),
        (
            "fixture:udim_plane",
            vec![Some(1001), Some(1002), Some(1011)],
        ),
    ] {
        let mut s = project(target);
        let dir = tempfile::tempdir().expect("dir");
        let (whole, plain) = exported(&mut s, &dir.path().join("whole"), json!({}));
        assert!(plain.layered.is_empty());
        let (files, manifest) =
            exported(&mut s, &dir.path().join("apart"), json!({"layered": true}));
        assert_eq!(manifest.layered.len(), 1, "one Texture Set has them");
        let set = &manifest.layered[0];
        let names: Vec<_> = set.materials.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["Old bricks", "Hide"]);
        assert_eq!((set.weights.len(), set.weights[0].len()), (1, tiles.len()));
        // What was planned is what was written, and each file is there once.
        let req = {
            let mut req = s.session.export_request(dir.path().into());
            req.layered = true;
            req
        };
        let planned = crate::export::planned_files(&s.session, &req);
        let mut planned: Vec<String> = planned.into_iter().map(|(_, f)| f).collect();
        let name = |p: &PathBuf| {
            p.file_name()
                .expect("a name")
                .to_string_lossy()
                .into_owned()
        };
        let mut written: Vec<String> = files.0.iter().map(name).collect();
        planned.sort();
        written.sort();
        assert_eq!(planned, written);
        for &tile in &tiles {
            for map in [
                "BaseColor",
                "Roughness",
                "Height",
                "Normal",
                "AmbientOcclusion",
            ] {
                let (most, mean) = compare(set, &whole, map, tile);
                eprintln!("{target} {tile:?} {map}: {most:.4} {mean:.5}");
                assert!(
                    most < 0.015 && mean < 0.004,
                    "{map} {tile:?}: {most} {mean}"
                );
            }
        }
    }
}
