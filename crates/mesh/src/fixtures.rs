//! Procedurally generated, freely redistributable test geometry.
//!
//! These fixtures exist to exercise the hard cases: split UV seams,
//! islands with different orientations, wrap-around cylinders, mirrored (overlapping) UVs and
//! multi-material meshes. Because they are generated from code they carry no licensing burden.

use crate::scene::{MeshObject, Scene, SourceFormat, SourceInfo};
use glam::{Mat4, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

fn single(
    name: &str,
    material: &str,
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    triangles: Vec<[u32; 3]>,
) -> Scene {
    let mut scene = Scene {
        source: Some(SourceInfo {
            path: format!("fixture:{name}").into(),
            format: SourceFormat::Fixture,
        }),
        ..Default::default()
    };
    let slot = scene.material_slot(material);
    let triangle_material = vec![slot; triangles.len()];
    scene.objects.push(MeshObject {
        name: name.to_owned(),
        path: name.to_owned(),
        world_from_object: Mat4::IDENTITY,
        positions,
        normals,
        uv_sets: vec![uvs],
        triangles,
        triangle_material,
        triangle_face: Vec::new(),
        colors: Vec::new(),
    });
    scene
}

/// A ball to look at materials on: a sphere with a groove around it, on a foot, so that it has
/// round, flat, sharp and hollow parts. One island, its seam at the back (-z).
pub fn material_ball(segments: u32) -> Scene {
    let n = segments.max(8);
    // The outline from the top down, in pieces with an edge between them: (r, y, normal).
    let arc = |from: f32, to: f32, steps: u32| -> Vec<(f32, f32, Vec2)> {
        (0..=steps)
            .map(|k| {
                let t = from + (to - from) * k as f32 / steps as f32;
                (t.sin(), t.cos(), Vec2::new(t.sin(), t.cos()))
            })
            .collect()
    };
    let line =
        |a: (f32, f32), b: (f32, f32), normal: Vec2| vec![(a.0, a.1, normal), (b.0, b.1, normal)];
    let (above, below) = (0.10f32.acos(), (-0.10f32).acos());
    let rim = above.sin();
    let floor = rim - 0.10;
    let foot = (-0.80f32).acos();
    let pieces = [
        arc(0.0, above, n / 4),
        line((rim, 0.10), (floor, 0.10), -Vec2::Y),
        line((floor, 0.10), (floor, -0.10), Vec2::X),
        line((floor, -0.10), (rim, -0.10), Vec2::Y),
        arc(below, foot, n / 5),
        line((foot.sin(), -0.80), (0.84, -0.80), Vec2::Y),
        line((0.84, -0.80), (0.84, -1.0), Vec2::X),
        line((0.84, -1.0), (0.0, -1.0), -Vec2::Y),
    ];
    let length = |a: (f32, f32, Vec2), b: (f32, f32, Vec2)| (a.0 - b.0).hypot(a.1 - b.1);
    let total: f32 = pieces
        .iter()
        .flat_map(|p| p.windows(2).map(|w| length(w[0], w[1])))
        .sum();
    let (mut positions, mut normals, mut uvs) = (Vec::new(), Vec::new(), Vec::new());
    let mut triangles = Vec::new();
    let mut down = 0.0;
    for piece in &pieces {
        let base = positions.len() as u32;
        for (k, &(r, y, normal)) in piece.iter().enumerate() {
            if k > 0 {
                down += length(piece[k - 1], piece[k]);
            }
            for i in 0..=n {
                // From the back, so that u grows to the right seen from the front.
                let t = TAU * i as f32 / n as f32;
                let out = Vec3::new(-t.sin(), 0.0, -t.cos());
                positions.push(out * r + Vec3::Y * y);
                normals.push((out * normal.x + Vec3::Y * normal.y).normalize());
                uvs.push(Vec2::new(
                    remap(i as f32 / n as f32, 0.02, 0.98),
                    remap(down / total, 0.02, 0.98),
                ));
            }
        }
        for j in 0..piece.len() as u32 - 1 {
            for i in 0..n {
                let at = |i: u32, j: u32| base + j * (n + 1) + i;
                let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                // (At the axis a side of the quad is a point.)
                if piece[j as usize + 1].0 > 1e-6 {
                    triangles.push([a, d, c]);
                }
                if piece[j as usize].0 > 1e-6 {
                    triangles.push([a, c, b]);
                }
            }
        }
    }
    single("material_ball", "Ball", positions, normals, uvs, triangles)
}

/// Maps `[0,1]` into `[lo, hi]`.
fn remap(t: f32, lo: f32, hi: f32) -> f32 {
    lo + t * (hi - lo)
}

/// A UV sphere whose single island is inset to `[0.05, 0.95]^2`, with a vertical split seam at
/// longitude 0 (left and right island edges are the same 3D curve).
pub fn uv_sphere(longitude: u32, latitude: u32, radius: f32) -> Scene {
    let (nl, nt) = (longitude.max(3), latitude.max(2));
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    for j in 0..=nt {
        let theta = PI * j as f32 / nt as f32; // 0 at north pole.
        for i in 0..=nl {
            let phi = TAU * i as f32 / nl as f32;
            let n = Vec3::new(
                theta.sin() * phi.cos(),
                theta.cos(),
                -theta.sin() * phi.sin(),
            );
            positions.push(n * radius);
            normals.push(n);
            uvs.push(Vec2::new(
                remap(i as f32 / nl as f32, 0.05, 0.95),
                remap(j as f32 / nt as f32, 0.05, 0.95),
            ));
        }
    }
    let idx = |i: u32, j: u32| j * (nl + 1) + i;
    let mut triangles = Vec::new();
    for j in 0..nt {
        for i in 0..nl {
            let (a, b, c, d) = (idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1));
            // Counter-clockwise seen from outside.
            if j != 0 {
                triangles.push([a, d, b]);
            }
            if j != nt - 1 {
                triangles.push([b, d, c]);
            }
        }
    }
    single("uv_sphere", "Sphere", positions, normals, uvs, triangles)
}

/// Builds a planar grid of `n * n` quads spanning `origin + s*du + t*dv` for `s, t in [0, 1]`,
/// with UVs produced by `uv(s, t)`. Appends to the given buffers.
#[allow(clippy::too_many_arguments)]
fn grid(
    n: u32,
    origin: Vec3,
    du: Vec3,
    dv: Vec3,
    uv: impl Fn(f32, f32) -> Vec2,
    positions: &mut Vec<Vec3>,
    normals: &mut Vec<Vec3>,
    uvs: &mut Vec<Vec2>,
    triangles: &mut Vec<[u32; 3]>,
) {
    let base = positions.len() as u32;
    let normal = du.cross(dv).normalize();
    for j in 0..=n {
        for i in 0..=n {
            let (s, t) = (i as f32 / n as f32, j as f32 / n as f32);
            positions.push(origin + du * s + dv * t);
            normals.push(normal);
            uvs.push(uv(s, t));
        }
    }
    let idx = |i: u32, j: u32| base + j * (n + 1) + i;
    for j in 0..n {
        for i in 0..n {
            let (a, b, c, d) = (idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1));
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
}

/// A flat 2x1 plane (z = 0, facing +Z) made of two unit squares that share the edge `x = 0`.
/// In UV space they are two separate islands: the left square is placed upright on the left,
/// the right square is rotated 90 degrees on the right. A stroke crossing `x = 0` in 3D must appear
/// continuous in both islands.
pub fn split_seam_plane(subdivisions: u32) -> Scene {
    let (mut p, mut n, mut uv, mut t) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // Left square: x in [-1, 0]. UV v grows downward while 3D y grows upward.
    grid(
        subdivisions,
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::X,
        Vec3::Y,
        |s, t| Vec2::new(remap(s, 0.05, 0.45), remap(1.0 - t, 0.3, 0.7)),
        &mut p,
        &mut n,
        &mut uv,
        &mut t,
    );
    // Right square: x in [0, 1], rotated a quarter turn in UV.
    grid(
        subdivisions,
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        |s, t| Vec2::new(remap(t, 0.55, 0.95), remap(s, 0.3, 0.7)),
        &mut p,
        &mut n,
        &mut uv,
        &mut t,
    );
    single("split_seam_plane", "Plane", p, n, uv, t)
}

/// An L-shaped plane (z = 0, facing +Z) of three unit squares whose UVs sit in three UDIM tiles:
/// `x in [0, 1], y in [0, 1]` in 1001, `x in [1, 2]` beside it in 1002, and `y in [1, 2]` above the
/// first in 1011. Each square fills `[0.05, 0.95]` of its tile. A stroke along `y = 0.5` crosses
/// from tile 1001 into 1002, one along `x = 0.5` from 1001 into 1011.
pub fn udim_plane(subdivisions: u32) -> Scene {
    let (mut p, mut n, mut uv, mut t) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // Canonical UVs (v down): tile 1001 is v in (0, 1], 1011 (one row up) is v in (-1, 0].
    let inset = |s: f32| remap(s, 0.05, 0.95);
    for (origin, tile) in [
        (Vec3::ZERO, Vec2::new(0.0, 0.0)),
        (Vec3::X, Vec2::new(1.0, 0.0)),
        (Vec3::Y, Vec2::new(0.0, -1.0)),
    ] {
        grid(
            subdivisions,
            origin,
            Vec3::X,
            Vec3::Y,
            |s, t| tile + Vec2::new(inset(s), 1.0 - inset(t)),
            &mut p,
            &mut n,
            &mut uv,
            &mut t,
        );
    }
    single("udim_plane", "Tiles", p, n, uv, t)
}

/// An open cylinder (radius 1, height 2, axis +Y) with a wrap-around seam at angle 0.
pub fn cylinder(segments: u32, rings: u32) -> Scene {
    let (ns, nr) = (segments.max(3), rings.max(1));
    let (mut positions, mut normals, mut uvs, mut triangles) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for j in 0..=nr {
        let y = 1.0 - 2.0 * j as f32 / nr as f32;
        for i in 0..=ns {
            let a = TAU * i as f32 / ns as f32;
            let n = Vec3::new(a.cos(), 0.0, -a.sin());
            positions.push(n + Vec3::Y * y);
            normals.push(n);
            uvs.push(Vec2::new(
                remap(i as f32 / ns as f32, 0.05, 0.95),
                remap(j as f32 / nr as f32, 0.25, 0.75),
            ));
        }
    }
    let idx = |i: u32, j: u32| j * (ns + 1) + i;
    for j in 0..nr {
        for i in 0..ns {
            let (a, b, c, d) = (idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1));
            triangles.push([a, d, b]);
            triangles.push([b, d, c]);
        }
    }
    single("cylinder", "Cylinder", positions, normals, uvs, triangles)
}

/// A 2x1 plane whose halves share (mirror) one UV region, as is common for symmetric assets.
pub fn mirrored_plane(subdivisions: u32) -> Scene {
    let (mut p, mut n, mut uv, mut t) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let island = |s: f32, t: f32| Vec2::new(remap(s, 0.1, 0.9), remap(1.0 - t, 0.1, 0.9));
    grid(
        subdivisions,
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        island,
        &mut p,
        &mut n,
        &mut uv,
        &mut t,
    );
    // Left half mirrors the right across x = 0.
    grid(
        subdivisions,
        Vec3::ZERO,
        -Vec3::X,
        Vec3::Y,
        island,
        &mut p,
        &mut n,
        &mut uv,
        &mut t,
    );
    // The mirrored grid is wound clockwise from +Z; flip it so both halves face +Z.
    let half = t.len() / 2;
    for tri in &mut t[half..] {
        tri.swap(1, 2);
    }
    for normal in &mut n[p.len() / 2..] {
        *normal = Vec3::Z;
    }
    single("mirrored_plane", "Plane", p, n, uv, t)
}

/// A unit cube centered at the origin with each face as a separate UV island in a 3x2 layout.
/// The top and bottom faces use material `Cap`, the sides use `Side`, producing two Texture
/// Sets.
pub fn cube(subdivisions: u32) -> Scene {
    let mut scene = Scene {
        source: Some(SourceInfo {
            path: "fixture:cube".into(),
            format: SourceFormat::Fixture,
        }),
        ..Default::default()
    };
    let side = scene.material_slot("Side");
    let cap = scene.material_slot("Cap");
    let (mut p, mut n, mut uv, mut t, mut mat) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // (origin, du, dv, material) per face, all counter-clockwise seen from outside.
    let faces = [
        (Vec3::new(-0.5, -0.5, 0.5), Vec3::X, Vec3::Y, side), // +Z
        (Vec3::new(0.5, -0.5, 0.5), -Vec3::Z, Vec3::Y, side), // +X
        (Vec3::new(0.5, -0.5, -0.5), -Vec3::X, Vec3::Y, side), // -Z
        (Vec3::new(-0.5, -0.5, -0.5), Vec3::Z, Vec3::Y, side), // -X
        (Vec3::new(-0.5, 0.5, 0.5), Vec3::X, -Vec3::Z, cap),  // +Y
        (Vec3::new(-0.5, -0.5, -0.5), Vec3::X, Vec3::Z, cap), // -Y
    ];
    for (k, (origin, du, dv, m)) in faces.into_iter().enumerate() {
        let (cx, cy) = ((k % 3) as f32, (k / 3) as f32);
        let before = t.len();
        grid(
            subdivisions,
            origin,
            du,
            dv,
            |s, tt| {
                Vec2::new(
                    (cx + remap(s, 0.05, 0.95)) / 3.0,
                    (cy + remap(1.0 - tt, 0.05, 0.95)) / 2.0,
                )
            },
            &mut p,
            &mut n,
            &mut uv,
            &mut t,
        );
        mat.extend(std::iter::repeat_n(m, t.len() - before));
    }
    scene.objects.push(MeshObject {
        name: "cube".into(),
        path: "cube".into(),
        world_from_object: Mat4::IDENTITY,
        positions: p,
        normals: n,
        uv_sets: vec![uv],
        triangles: t,
        triangle_material: mat,
        triangle_face: Vec::new(),
        colors: Vec::new(),
    });
    scene
}

/// An L-shaped block (2x2x1 profile extruded), with hard edges: convex outer edges and one
/// concave inner corner. Every planar face is its own UV island. Exercises edge wear (convex)
/// and dirt (concave) generators.
pub fn step_block(subdivisions: u32) -> Scene {
    let mut scene = Scene {
        source: Some(SourceInfo {
            path: "fixture:step_block".into(),
            format: SourceFormat::Fixture,
        }),
        ..Default::default()
    };
    let slot = scene.material_slot("Block");
    let center = Vec3::new(1.0, 1.0, 0.5);
    let profile = [
        Vec2::new(0.0, 0.0),
        Vec2::new(2.0, 0.0),
        Vec2::new(2.0, 1.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(1.0, 2.0),
        Vec2::new(0.0, 2.0),
    ];
    let mut quads: Vec<(Vec3, Vec3, Vec3)> = Vec::new();
    for i in 0..profile.len() {
        let (a, b) = (profile[i], profile[(i + 1) % profile.len()]);
        let e = b - a;
        // Counter-clockwise profile: cross((e.x, e.y, 0), Z) points outward.
        quads.push((a.extend(0.0) - center, e.extend(0.0), Vec3::Z));
    }
    for (x0, y0, w, h) in [(0.0, 0.0, 2.0, 1.0), (0.0, 1.0, 1.0, 1.0)] {
        quads.push((Vec3::new(x0, y0, 1.0) - center, Vec3::X * w, Vec3::Y * h)); // front, +Z
        quads.push((Vec3::new(x0, y0, 0.0) - center, Vec3::Y * h, Vec3::X * w)); // back, -Z
    }
    let (mut p, mut n, mut uv, mut t) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (cols, rows) = (4.0, 3.0);
    for (k, (origin, du, dv)) in quads.into_iter().enumerate() {
        let (cx, cy) = ((k % 4) as f32, (k / 4) as f32);
        grid(
            subdivisions,
            origin,
            du,
            dv,
            |s, tt| {
                Vec2::new(
                    (cx + remap(s, 0.05, 0.95)) / cols,
                    (cy + remap(1.0 - tt, 0.05, 0.95)) / rows,
                )
            },
            &mut p,
            &mut n,
            &mut uv,
            &mut t,
        );
    }
    let triangle_material = vec![slot; t.len()];
    scene.objects.push(MeshObject {
        name: "step_block".into(),
        path: "step_block".into(),
        world_from_object: Mat4::IDENTITY,
        positions: p,
        normals: n,
        uv_sets: vec![uv],
        triangles: t,
        triangle_material,
        triangle_face: Vec::new(),
        colors: Vec::new(),
    });
    scene
}

/// Names accepted by [`by_name`], with the parameters used for interactive demos.
pub const NAMES: [&str; 8] = [
    "cube",
    "step_block",
    "uv_sphere",
    "cylinder",
    "split_seam_plane",
    "mirrored_plane",
    "udim_plane",
    "material_ball",
];

/// Builds a fixture by name. Projects reference fixtures as `fixture:<name>`.
pub fn by_name(name: &str) -> Option<Scene> {
    Some(match name {
        "cube" => cube(8),
        "step_block" => step_block(8),
        "uv_sphere" => uv_sphere(96, 48, 1.0),
        "cylinder" => cylinder(96, 8),
        "split_seam_plane" => split_seam_plane(16),
        "mirrored_plane" => mirrored_plane(16),
        "udim_plane" => udim_plane(8),
        "material_ball" => material_ball(96),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SurfaceMesh;

    #[test]
    fn every_named_fixture_builds() {
        for name in NAMES {
            let scene = by_name(name).expect(name);
            assert!(scene.triangle_count() > 0);
        }
        assert!(by_name("teapot").is_none());
    }

    #[test]
    fn the_material_balls_faces_look_outwards() {
        let s = SurfaceMesh::from_scene(&material_ball(48), 0).expect("uv");
        for t in 0..s.triangles.len() as u32 {
            let [a, b, c] = s.triangle_positions(t);
            let face = (b - a).cross(c - a);
            assert!(face.length() > 0.0, "triangle {t} is a line");
            let normal: Vec3 = s.triangle_normals(t).iter().sum();
            assert!(face.dot(normal) > 0.0, "triangle {t} is inside out");
            for uv in s.triangle_uvs(t) {
                assert!((0.0..=1.0).contains(&uv.x) && (0.0..=1.0).contains(&uv.y));
            }
        }
    }

    /// The UDIM plane's tiles are found, laid out in an atlas, and its UVs remapped into the
    /// right cells; other meshes keep their UVs.
    #[test]
    fn udim_uvs_are_remapped_into_an_atlas() {
        let s = SurfaceMesh::from_scene(&udim_plane(2), 0).expect("uv");
        let (material, layout) = &s.udims[0];
        assert_eq!(layout.tiles, [1001, 1002, 1011]);
        assert_eq!((layout.columns, layout.rows), (2, 2));
        assert_eq!(s.texture_size(*material, [256, 256]), [512, 512]);
        assert_eq!(s.udim_strays, 0);
        for t in 0..s.triangles.len() as u32 {
            let tile = s.triangle_tile[t as usize];
            let [x0, y0, x1, y1] = s.triangle_texel_bounds(t, 512, 512);
            for uv in s.triangle_uvs(t) {
                let p = uv * 512.0;
                assert!(
                    p.x >= x0 as f32 && p.x <= x1 as f32 && p.y >= y0 as f32 && p.y <= y1 as f32,
                    "triangle {t} (tile {tile}) has uv {uv} outside its cell"
                );
                let (back, _) = layout
                    .from_atlas(uv.min(Vec2::splat(0.9999)))
                    .expect("cell");
                assert_eq!(back, tile);
            }
        }
        // Tile 1002 is the second cell, to the right of 1001.
        let in_1002 = (0..s.triangles.len())
            .find(|&t| s.triangle_tile[t] == 1002)
            .expect("1002");
        assert!(
            s.triangle_uvs(in_1002 as u32)
                .iter()
                .all(|uv| uv.x > 0.5 && uv.y < 0.5)
        );
        // Other meshes are untouched.
        let cube = SurfaceMesh::from_scene(&cube(1), 0).expect("uv");
        assert!(cube.udims.is_empty());
        assert!(cube.triangle_tile.iter().all(|&t| t == 1001));
    }

    /// Every fixture's triangles must face outward (geometric normal agrees with vertex normals).
    #[test]
    fn fixtures_are_wound_consistently() {
        for scene in [
            step_block(2),
            uv_sphere(16, 8, 1.0),
            split_seam_plane(4),
            cylinder(16, 2),
            mirrored_plane(4),
            cube(2),
            udim_plane(2),
        ] {
            let s = SurfaceMesh::from_scene(&scene, 0).expect("uv set");
            for tri in 0..s.triangles.len() as u32 {
                let face = s.face_normal(tri);
                let avg: Vec3 = s.triangle_normals(tri).iter().sum();
                assert!(
                    face.dot(avg) > 0.0,
                    "{:?} triangle {tri} is inward-facing",
                    scene.source
                );
            }
        }
    }
}
