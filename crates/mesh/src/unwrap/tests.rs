use super::*;
use crate::{SurfaceMesh, fixtures, uv_raster};

/// Everything a layout should be: every triangle has UVs in its tile, turned the right way, and
/// nothing lies on anything else.
fn sound(scene: &Scene, material: u32, out: &Unwrapped, tiles: u32) -> f32 {
    let surface = Topology::new(scene, material, 0);
    assert_eq!(out.corners.len(), surface.len());
    const N: u32 = 1024;
    let mut cover = vec![0u16; (N * N * tiles) as usize];
    for (object, triangle, uv) in &out.corners {
        let [a, b, c] = *uv;
        let middle = (a + b + c) / 3.0;
        let (tile, valid) = crate::udim::tile_of(middle);
        assert!(valid && tile - 1001 < tiles, "tile {tile}");
        let o = crate::udim::tile_origin(tile);
        for p in uv {
            let l = *p - o;
            assert!((-1e-4..1.0001).contains(&l.x) && (-1e-4..1.0001).contains(&l.y));
        }
        // (v points down, so what is counter-clockwise on the surface has a negative area.)
        let mirrored = scene.objects[*object as usize]
            .world_from_object
            .determinant()
            < 0.0;
        let area = uv_raster::signed_area2(*uv) * if mirrored { -1.0 } else { 1.0 };
        let source = surface
            .source
            .iter()
            .position(|s| s == &(*object, *triangle))
            .expect("there");
        if surface.areas[source] > 0.0 {
            assert!(area < 0.0, "triangle {triangle} of {object} is turned over");
        }
        let t = uv.map(|p| (p - o) * N as f32);
        uv_raster::rasterize(t, N, N, |x, y, _| {
            cover[((tile - 1001) * N * N + y * N + x) as usize] += 1;
        });
    }
    let twice = cover.iter().filter(|c| **c > 1).count();
    assert!(twice < 4, "{twice} texels are covered twice");
    cover.iter().filter(|c| **c > 0).count() as f32 / cover.len() as f32
}

fn go(scene: &Scene, material: u32, settings: UnwrapSettings) -> Unwrapped {
    unwrap(scene, material, 0, &settings, &|_| true).expect("unwrapped")
}

/// A closed cylinder without UVs or hard normals.
fn plain(mut scene: Scene) -> Scene {
    for o in &mut scene.objects {
        o.uv_sets.clear();
        o.generate_smooth_normals();
    }
    scene
}

#[test]
fn a_cube_becomes_six_squares() {
    let scene = plain(fixtures::cube(4));
    let side = scene
        .materials
        .iter()
        .position(|m| m.name == "Side")
        .expect("there") as u32;
    let out = go(&scene, side, Default::default());
    assert_eq!(out.islands, 4);
    assert!(out.stretch < 0.01, "{}", out.stretch);
    let filled = sound(&scene, side, &out, 1);
    assert!(filled > 0.85, "{filled}");
    // Their edges lie along the picture's.
    for (_, _, uv) in &out.corners {
        let straight = (0..3)
            .filter(|&k| {
                let d = uv[(k + 1) % 3] - uv[k];
                d.x.abs().min(d.y.abs()) < 1e-3
            })
            .count();
        assert!(straight >= 2, "{uv:?}");
    }
}

#[test]
fn a_cylinder_is_slit_and_unrolled() {
    let scene = plain(fixtures::cylinder(48, 6));
    let out = go(&scene, 0, Default::default());
    sound(&scene, 0, &out, 1);
    assert!(out.islands <= 3, "{} islands", out.islands);
    assert!(out.stretch < 0.02, "{}", out.stretch);
}

#[test]
fn a_ball_is_cut_until_it_is_hardly_stretched() {
    let scene = plain(fixtures::uv_sphere(48, 24, 1.0));
    let mut before = 0;
    for stretch in [0.6, 0.25, 0.1] {
        let out = go(
            &scene,
            0,
            UnwrapSettings {
                stretch,
                ..Default::default()
            },
        );
        let filled = sound(&scene, 0, &out, 1);
        assert!(out.stretch <= stretch, "{} for {stretch}", out.stretch);
        assert!(out.islands >= before.max(2), "{} islands", out.islands);
        // (Two discs fill half a square and no more.)
        assert!(filled > 0.48, "{filled}");
        before = out.islands;
    }
    assert!((5..40).contains(&before), "{before} islands");
}

#[test]
fn layouts_are_the_same_every_time_and_can_be_stopped() {
    let scene = plain(fixtures::uv_sphere(32, 16, 1.0));
    let a = go(&scene, 0, Default::default());
    let b = go(&scene, 0, Default::default());
    assert_eq!(a.corners, b.corners);
    let stopped = unwrap(&scene, 0, 0, &Default::default(), &|_| false);
    assert_eq!(stopped.expect_err("stopped"), UnwrapError::Stopped);
    let nothing = unwrap(&scene, 9, 0, &Default::default(), &|_| true);
    assert_eq!(nothing.expect_err("nothing"), UnwrapError::Nothing);
}

/// How large each island is for its surface.
fn densities(scene: &Scene, out: &Unwrapped) -> Vec<f32> {
    let surface = Topology::new(scene, 0, 0);
    out.corners
        .iter()
        .zip(&surface.areas)
        .filter(|(_, a)| **a > 0.0)
        .map(|((_, _, uv), a)| (0.5 * uv_raster::signed_area2(*uv).abs() / *a as f32).sqrt())
        .collect()
}

#[test]
fn islands_that_are_there_are_packed_again() {
    // Four squares with UVs of all sizes, two of them on each other.
    let mut scene = Scene::default();
    let slot = scene.material_slot("M");
    let quad = |i: usize, uv: [f32; 4]| {
        let x = i as f32 * 2.0;
        let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        crate::MeshObject {
            name: format!("q{i}"),
            path: format!("q{i}"),
            world_from_object: glam::Mat4::IDENTITY,
            positions: corners
                .iter()
                .map(|(a, b)| glam::Vec3::new(x + a, *b, 0.0))
                .collect(),
            normals: vec![glam::Vec3::Z; 4],
            uv_sets: vec![
                corners
                    .iter()
                    .map(|(a, b)| Vec2::new(uv[0] + a * uv[2], uv[1] - b * uv[3]))
                    .collect(),
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            triangle_material: vec![slot; 2],
            triangle_face: vec![0, 0],
            colors: Vec::new(),
        }
    };
    scene.objects = vec![
        quad(0, [0.1, 0.9, 0.1, 0.1]),
        quad(1, [0.1, 0.9, 0.1, 0.1]),
        quad(2, [0.5, 0.5, 0.2, 0.2]),
        quad(3, [0.5, 0.9, 0.05, 0.05]),
    ];
    let keep = UnwrapSettings {
        seams: Seams::Keep,
        flatten: false,
        ..Default::default()
    };
    let out = go(&scene, 0, keep);
    assert_eq!(out.islands, 4);
    let d = densities(&scene, &out);
    assert!(d.iter().all(|x| (x / d[0] - 1.0).abs() < 1e-3), "{d:?}");
    // The two that lay on each other still do; apart, all are smaller.
    assert_eq!(out.corners[0].2, out.corners[2].2);
    let apart = go(
        &scene,
        0,
        UnwrapSettings {
            stacked: false,
            ..keep
        },
    );
    assert_ne!(apart.corners[0].2, apart.corners[2].2);
    sound(&scene, 0, &apart, 1);
    assert!(densities(&scene, &apart)[0] < d[0]);
    // Their sizes can stay what they were to each other.
    let uneven = go(
        &scene,
        0,
        UnwrapSettings {
            even: false,
            ..keep
        },
    );
    let d = densities(&scene, &uneven);
    assert!((d[4] / d[0] - 2.0).abs() < 1e-3 && (d[6] / d[0] - 0.5).abs() < 1e-3);
    // One without UVs among them gets an island.
    scene.objects[2].uv_sets.clear();
    let out = go(&scene, 0, keep);
    assert_eq!(out.islands, 4);
}

#[test]
fn upright_islands_have_the_models_up_at_the_top() {
    let scene = plain(fixtures::cube(2));
    let side = scene
        .materials
        .iter()
        .position(|m| m.name == "Side")
        .expect("there") as u32;
    let out = go(
        &scene,
        side,
        UnwrapSettings {
            facing: Facing::Up,
            ..Default::default()
        },
    );
    let surface = Topology::new(&scene, side, 0);
    for ((_, _, uv), t) in out.corners.iter().zip(0..) {
        let p = surface.corners(t);
        for k in 0..3 {
            let (d, e) = (p[(k + 1) % 3] - p[k], uv[(k + 1) % 3] - uv[k]);
            if d.y.abs() > 1e-6 && d.x.abs() + d.z.abs() < 1e-6 {
                assert!(e.x.abs() < 1e-4 && f64::from(e.y) * d.y < 0.0, "{d} {e}");
            }
        }
    }
}

#[test]
fn specks_too_small_to_paint_take_no_room() {
    // A cube, and a thousand loose slivers of a millionth of its size.
    let mut scene = plain(fixtures::cube(2));
    let slot = scene.objects[0].triangle_material[0];
    let before = densities(&scene, &go(&scene, slot, Default::default()))[0];
    let o = &mut scene.objects[0];
    for i in 0..1000 {
        let at = glam::Vec3::new(i as f32 * 0.01, 3.0, 0.0);
        let first = o.positions.len() as u32;
        let corners = [glam::Vec3::ZERO, glam::Vec3::X, glam::Vec3::Y];
        o.positions.extend(corners.map(|p| at + p * 2e-6));
        o.normals.extend([glam::Vec3::Z; 3]);
        o.triangles.push([first, first + 1, first + 2]);
        o.triangle_material.push(slot);
        if !o.triangle_face.is_empty() {
            o.triangle_face.push(1_000_000 + i);
        }
    }
    let out = go(&scene, slot, Default::default());
    let after = densities(&scene, &out)[0];
    assert!(after > 0.95 * before, "{before} to {after}");
    // They lie in the picture all the same, in one place.
    let specks = &out.corners[out.corners.len() - 1000..];
    let (a, b) = (specks[0].2[0], specks[999].2[0]);
    assert!(a.distance(b) < 1e-3 && (0.0..=1.0).contains(&a.x) && (0.0..=1.0).contains(&a.y));
}

#[test]
fn collapsed_triangles_do_not_cut_the_surface() {
    // A strip of two squares with a triangle of no width on the side between them.
    let mut scene = plain(fixtures::cube(1));
    let o = &mut scene.objects[0];
    let at = |x: f32, y: f32| glam::Vec3::new(x, y, 0.0);
    o.positions = [
        (0., 0.),
        (1., 0.),
        (2., 0.),
        (0., 1.),
        (1., 1.),
        (2., 1.),
        (1., 0.),
    ]
    .map(|(x, y)| at(x, y))
    .to_vec();
    o.normals = vec![glam::Vec3::Z; 7];
    o.triangles = vec![[0, 1, 4], [0, 4, 3], [1, 6, 4], [6, 2, 5], [6, 5, 4]];
    o.triangle_material = vec![0; 5];
    o.triangle_face.clear();
    let out = go(&scene, 0, Default::default());
    let at = |t: usize, k: usize| out.corners[t].2[k];
    assert_eq!(at(0, 1), at(3, 0), "the squares still meet");
    assert_eq!(at(0, 2), at(4, 2));
}

#[test]
fn islands_keep_their_proportions_on_tiles_that_are_not_square() {
    let scene = plain(fixtures::cube(1));
    for shape in [0.5, 2.0] {
        let settings = UnwrapSettings {
            seams: Seams::HardSurface,
            shape,
            ..Default::default()
        };
        let out = go(&scene, 0, settings);
        assert_eq!(out.islands, 4);
        for (_, _, uv) in &out.corners {
            // (Half a square: two sides alike in texels.)
            let sides =
                [uv[1] - uv[0], uv[2] - uv[1], uv[0] - uv[2]].map(|d| (d.x).hypot(d.y * shape));
            let (lo, hi) = (
                sides[0].min(sides[1]).min(sides[2]),
                sides[0].max(sides[1]).max(sides[2]),
            );
            assert!((hi / lo - 2f32.sqrt()).abs() < 0.01, "{sides:?}");
        }
        // And packing them again leaves them so.
        let mut again = scene.clone();
        for (o, object) in scene.objects.iter().enumerate() {
            let mut uvs = vec![[Vec2::ZERO; 3]; object.triangles.len()];
            for (_, t, uv) in out.corners.iter().filter(|c| c.0 as usize == o) {
                uvs[*t as usize] = *uv;
            }
            assert!(again.set_corner_uvs(&object.path, 0, &uvs));
        }
        let packed = go(
            &again,
            0,
            UnwrapSettings {
                seams: Seams::Keep,
                flatten: false,
                shape,
                ..Default::default()
            },
        );
        assert_eq!(packed.islands, 4);
        assert!(packed.stretch < 0.01, "{}", packed.stretch);
    }
}

#[test]
fn many_tiles_are_filled_evenly() {
    let scene = plain(fixtures::cube(2));
    let out = go(
        &scene,
        0,
        UnwrapSettings {
            tiles: 3,
            ..Default::default()
        },
    );
    sound(&scene, 0, &out, 3);
}

#[test]
fn mirrored_objects_are_unwrapped_as_they_are_painted() {
    let mut scene = plain(fixtures::uv_sphere(24, 12, 1.0));
    scene.objects[0].world_from_object = glam::Mat4::from_scale(glam::Vec3::new(-2.0, 1.0, 1.0));
    let out = go(&scene, 0, Default::default());
    sound(&scene, 0, &out, 1);
    let _ = SurfaceMesh::default();
}

/// Draws layouts of the models named in `CADMIUM_UNWRAP` (files, separated by `;`) into the folder
/// `CADMIUM_UNWRAP_OUT`, to look at, and says how long they took.
#[test]
#[ignore = "draws layouts of given models, to look at"]
fn pictures_of_layouts() {
    let list = std::env::var("CADMIUM_UNWRAP").expect("CADMIUM_UNWRAP");
    let folder = std::path::PathBuf::from(std::env::var("CADMIUM_UNWRAP_OUT").expect("a folder"));
    for file in list.split(';').filter(|f| !f.is_empty()) {
        let path = std::path::Path::new(file);
        let scene = crate::import::import(path).expect("imported");
        let name = path.file_stem().expect("a name").to_string_lossy();
        // (One of the ways is enough for a large model.)
        let ways = std::env::var("CADMIUM_UNWRAP_MODES").map_or(3, |n| n.parse().unwrap_or(3));
        for seams in [Seams::Automatic, Seams::HardSurface, Seams::Organic]
            .into_iter()
            .take(ways)
        {
            let settings = UnwrapSettings {
                seams,
                ..Default::default()
            };
            let started = std::time::Instant::now();
            let out = go(&scene, 0, settings);
            let took = started.elapsed();
            const N: usize = 900;
            let mut picture = vec![24u8; N * N * 3];
            // Islands: triangles that share a side in the layout.
            let mut colors: std::collections::HashMap<[u32; 2], usize> = Default::default();
            let mut same: Vec<usize> = (0..out.corners.len()).collect();
            fn root(same: &mut [usize], mut i: usize) -> usize {
                while same[i] != i {
                    same[i] = same[same[i]];
                    i = same[i];
                }
                i
            }
            for (i, (_, _, uv)) in out.corners.iter().enumerate() {
                for p in uv {
                    let key = [p.x.to_bits(), p.y.to_bits()];
                    let j = *colors.entry(key).or_insert(i);
                    let (a, b) = (root(&mut same, i), root(&mut same, j));
                    same[a.max(b)] = a.min(b);
                }
            }
            for (i, (_, _, uv)) in out.corners.iter().enumerate() {
                let r = root(&mut same, i).wrapping_mul(2_654_435_761);
                let c = [r >> 8, r >> 13, r >> 19].map(|v| 90 + (v % 140) as u8);
                let shade = 1.0 - 0.12 * (i % 3) as f32;
                let t = uv.map(|p| p * N as f32);
                uv_raster::rasterize(t, N as u32, N as u32, |x, y, _| {
                    let at = 3 * (y as usize * N + x as usize);
                    for k in 0..3 {
                        picture[at + k] = (f32::from(c[k]) * shade) as u8;
                    }
                });
            }
            let filled = picture.chunks(3).filter(|p| p[0] != 24).count() as f32 / (N * N) as f32;
            let mut data = format!("P6\n{N} {N}\n255\n").into_bytes();
            data.extend(picture);
            std::fs::write(folder.join(format!("{name}_{seams:?}.ppm")), data).expect("written");
            let mut laid = scene.clone();
            for (k, o) in scene.objects.iter().enumerate() {
                let mut corners = vec![[Vec2::ZERO; 3]; o.triangles.len()];
                for (_, t, uv) in out.corners.iter().filter(|c| c.0 as usize == k) {
                    corners[*t as usize] = *uv;
                }
                assert!(laid.set_corner_uvs(&o.path, 0, &corners));
            }
            let s = SurfaceMesh::from_scene(&laid, 0).expect("uv");
            let found = crate::UvIslands::find(&s);
            println!("{:?}", found.stats(&s, 0, 1.0));
            let mut sizes: Vec<u32> = found.islands.iter().map(|i| i.triangles).collect();
            sizes.sort_unstable_by(|a, b| b.cmp(a));
            let some = |k: usize| sizes.get(k * sizes.len() / 8).copied().unwrap_or(0);
            println!(
                "triangles in an island: {:?}",
                (0..8).map(some).collect::<Vec<_>>()
            );
            println!(
                "{name} {seams:?}: {} triangles, {} islands, filled {:.0}%, stretch {:.3} mean {:.3}, {:.2} s",
                out.corners.len(),
                out.islands,
                filled * 100.0,
                out.stretch,
                out.mean,
                took.as_secs_f32()
            );
        }
    }
}

/// Seams marked by hand are where islands end, and with them alone nowhere else.
#[test]
fn marked_seams_are_where_it_is_cut() {
    let mut scene = plain(fixtures::cube(4));
    // (The sides are one material: a band round the cube, without its lids.)
    let settings = UnwrapSettings {
        seams: Seams::Marked,
        stretch: 2.0,
        ..Default::default()
    };
    let graph = EdgeGraph::new(&scene, 0);
    // One edge up the band, from end to end: it is slit there and lies flat in one piece.
    let upright = graph.sharp(60.0).into_iter().find(|e| {
        let [a, b] = graph.ends(*e);
        (a - b).normalize().y.abs() > 0.99
    });
    let mark = |scene: &mut Scene, edges: Vec<Edge>| {
        for e in edges {
            let (object, side) = graph.mark(e);
            scene.seams.entry(object).or_default().insert(side);
        }
    };
    let seam = graph.loop_of(upright.expect("an upright edge"));
    assert_eq!(seam.len(), 4);
    mark(&mut scene, seam.clone());
    let out = go(&scene, 0, settings);
    assert_eq!(out.islands, 1);
    sound(&scene, 0, &out, 1);
    let ends = |side: u32, k: usize| {
        let uv = out.corners[(side / 3) as usize].2;
        uv[((side % 3) as usize + k) % 3]
    };
    // Along the seam its two sides lie apart.
    let e = seam[0];
    let sides: Vec<u32> = graph.sides(e).map(|(t, k)| 3 * t + k as u32).collect();
    assert_eq!(sides.len(), 2);
    let cap = scene.objects[0]
        .triangle_material
        .iter()
        .position(|m| *m != 0);
    if cap.is_none_or(|c| sides.iter().all(|s| (s / 3) < c as u32)) {
        assert!((ends(sides[0], 0) - ends(sides[1], 1)).length() > 0.1);
    }
    // All sharp edges: four sides. Marks count beside other ways to find seams, too.
    mark(&mut scene, graph.sharp(60.0));
    assert_eq!(go(&scene, 0, settings).islands, 4);
    let organic = UnwrapSettings {
        seams: Seams::Organic,
        ..settings
    };
    assert_eq!(go(&scene, 0, organic).islands, 4);
}
