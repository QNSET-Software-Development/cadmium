//! Geometry and UV validation with actionable diagnostics.

use crate::scene::Scene;
use crate::uv_raster;
use crate::words::counted;
use glam::Vec2;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Info,
    Warning,
    /// The scene cannot be painted correctly until this is resolved.
    Error,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Diagnostic {
    pub severity: Severity,
    /// Stable machine-readable code, e.g. `"uv.overlap"`.
    pub code: &'static str,
    /// Object identity path, when the issue is object-specific.
    pub object: Option<String>,
    pub message: String,
}

/// The farthest from the origin a model may reach, in scene units. Lengths are squared and
/// multiplied on the way to the screen: beyond this they stop being numbers (a model at
/// 1e38 opened as an empty view with a brush "inf units across").
pub const MAX_COORDINATE: f32 = 1e12;

/// The least a model's largest side may be: below it the model has no size the brush, the
/// camera and the bakes can work with (every point in one place, or scaled to nothing).
pub const MIN_SIZE: f32 = 1e-9;

/// Resolution of the coverage grid used to estimate UV overlap. Overlaps smaller than one cell
/// of this grid may go unreported.
const OVERLAP_GRID: u32 = 512;

pub fn validate(scene: &Scene) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let mut push = |severity, code, object: Option<&str>, message: String| {
        out.push(Diagnostic {
            severity,
            code,
            object: object.map(str::to_owned),
            message,
        });
    };

    if scene.objects.is_empty() {
        push(
            Severity::Error,
            "scene.empty",
            None,
            "The scene contains no triangle meshes.".into(),
        );
    }

    // The model's size and place in the scene (its points as the scene places them).
    let (mut lo, mut hi) = (glam::Vec3::INFINITY, glam::Vec3::NEG_INFINITY);
    let (mut placed, mut finite) = (true, true);
    for object in &scene.objects {
        for &p in &object.positions {
            finite &= p.is_finite();
            let w = object.world_from_object.transform_point3(p);
            placed &= w.is_finite();
            lo = lo.min(w);
            hi = hi.max(w);
        }
    }
    let any_points = scene.objects.iter().any(|o| !o.positions.is_empty());
    if finite && any_points {
        // (Meaningless unless every point was placed: tested first.)
        let reach = lo.abs().max(hi.abs()).max_element();
        let size = (hi - lo).max_element();
        if !placed {
            push(
                Severity::Error,
                "scene.bad_transform",
                None,
                "An object's placement in the scene is not a number (its transform is damaged)."
                    .into(),
            );
        } else if reach > MAX_COORDINATE {
            push(
                Severity::Error,
                "scene.too_far",
                None,
                format!(
                    "The model reaches {reach:.1e} units from the origin, too far to work with. Scale it down, or move it to the origin, in your DCC tool."
                ),
            );
        } else if size < MIN_SIZE {
            push(
                Severity::Error,
                "scene.no_size",
                None,
                "The model has no size: all its points are in one place (or it is scaled to nothing)."
                    .into(),
            );
        }
    }

    for (slot_index, slot) in scene.materials.iter().enumerate() {
        let used = scene
            .objects
            .iter()
            .any(|o| o.triangle_material.contains(&(slot_index as u32)));
        if !used {
            push(
                Severity::Info,
                "material.unused",
                None,
                format!(
                    "Material `{}` is not assigned to any triangle; no Texture Set will be created for it.",
                    slot.name
                ),
            );
        }
    }

    for object in &scene.objects {
        let path = Some(object.path.as_str());
        let vertex_count = object.positions.len();

        if object.triangles.is_empty() {
            push(
                Severity::Warning,
                "mesh.empty",
                path,
                format!("`{}` has no triangles.", object.path),
            );
            continue;
        }
        if object
            .triangles
            .iter()
            .flatten()
            .any(|&i| i as usize >= vertex_count)
        {
            push(
                Severity::Error,
                "mesh.index_out_of_range",
                path,
                format!("`{}` references vertices that do not exist.", object.path),
            );
            continue;
        }
        if object.positions.iter().any(|p| !p.is_finite()) {
            push(
                Severity::Error,
                "mesh.non_finite_position",
                path,
                format!("`{}` has NaN or infinite vertex positions.", object.path),
            );
        }
        if object.normals.len() != vertex_count || object.normals.iter().any(|n| !n.is_finite()) {
            push(
                Severity::Warning,
                "mesh.bad_normals",
                path,
                format!("`{}` has missing or invalid normals.", object.path),
            );
        }

        // Degenerate triangles, relative to the object's size.
        let extent = object.positions.iter().fold(
            (glam::Vec3::INFINITY, glam::Vec3::NEG_INFINITY),
            |(lo, hi), &p| (lo.min(p), hi.max(p)),
        );
        let diag2 = (extent.1 - extent.0)
            .length_squared()
            .max(f32::MIN_POSITIVE);
        let degenerate = object
            .triangles
            .iter()
            .filter(|t| {
                let [a, b, c] = t.map(|i| object.positions[i as usize]);
                (b - a).cross(c - a).length_squared() <= diag2 * diag2 * 1e-14
            })
            .count();
        if degenerate > 0 {
            push(
                Severity::Warning,
                "mesh.degenerate_triangles",
                path,
                format!(
                    "`{}` has {}; they receive no paint and may produce shading artifacts.",
                    object.path,
                    counted(degenerate, "zero-area triangle")
                ),
            );
        }

        let Some(uvs) = object.uv_sets.first() else {
            push(
                Severity::Error,
                "uv.missing",
                path,
                format!("`{}` has no UV coordinates.", object.path),
            );
            continue;
        };
        if uvs.len() != vertex_count || uvs.iter().any(|uv| !uv.is_finite()) {
            push(
                Severity::Error,
                "uv.invalid",
                path,
                format!(
                    "`{}` has missing or non-finite UV coordinates.",
                    object.path
                ),
            );
            continue;
        }

        let tri_uvs = |t: &[u32; 3]| t.map(|i| uvs[i as usize]);
        let mut tiles: Vec<u32> = Vec::new();
        let (mut strays, mut crossing) = (0usize, 0usize);
        for t in &object.triangles {
            let (tile, valid, inside) = crate::udim::triangle_tile(tri_uvs(t));
            if !valid {
                strays += 1;
            } else if !inside {
                crossing += 1;
            }
            tiles.push(tile);
        }
        tiles.sort_unstable();
        tiles.dedup();
        if tiles != [crate::udim::FIRST_TILE] {
            let list: Vec<String> = tiles.iter().map(u32::to_string).collect();
            push(
                Severity::Info,
                "uv.udim",
                path,
                format!(
                    "`{}` uses UDIM tiles {}; they are painted as one Texture Set and exported one file per tile.",
                    object.path,
                    list.join(", ")
                ),
            );
        }
        if strays > 0 {
            push(
                Severity::Warning,
                "uv.outside_udim_range",
                path,
                format!(
                    "`{}` has {} left of u = 0, right of u = 10 or below v = 0; they are painted in the nearest tile.",
                    object.path,
                    counted(strays, "triangle")
                ),
            );
        }
        if crossing > 0 {
            push(
                Severity::Warning,
                "uv.crosses_udim_tiles",
                path,
                format!(
                    "`{}` has {} crossing a UDIM tile border; they are painted only inside their tile.",
                    object.path,
                    counted(crossing, "triangle")
                ),
            );
        }

        let zero_area_uv = object
            .triangles
            .iter()
            .filter(|t| uv_raster::signed_area2(tri_uvs(t)).abs() < 1e-12)
            .count();
        if zero_area_uv > degenerate {
            push(
                Severity::Warning,
                "uv.zero_area",
                path,
                format!(
                    "`{}` has {} with collapsed UVs; they cannot hold painted detail.",
                    object.path,
                    counted(zero_area_uv - degenerate, "triangle")
                ),
            );
        }

        let overlap = overlap_fraction(object.triangles.iter().map(tri_uvs));
        if overlap > 0.0 {
            push(
                Severity::Warning,
                "uv.overlap",
                path,
                format!(
                    "About {:.1}% of `{}`'s UV area overlaps: painting one part also paints the other. Expected for mirrored UVs.",
                    overlap * 100.0,
                    object.path
                ),
            );
        }
    }
    out.sort_by_key(|d| std::cmp::Reverse(d.severity));
    out
}

/// Fraction of covered unit-tile texels that are covered more than once.
fn overlap_fraction(triangles: impl Iterator<Item = [Vec2; 3]>) -> f32 {
    let n = OVERLAP_GRID;
    let scale = Vec2::splat(n as f32);
    let mut cover = vec![0u8; (n * n) as usize];
    for t in triangles {
        uv_raster::rasterize(t.map(|uv| uv * scale), n, n, |x, y, _| {
            let c = &mut cover[(y * n + x) as usize];
            *c = c.saturating_add(1);
        });
    }
    let covered = cover.iter().filter(|&&c| c > 0).count();
    let multi = cover.iter().filter(|&&c| c > 1).count();
    if covered == 0 {
        0.0
    } else {
        multi as f32 / covered as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    fn codes(scene: &Scene) -> Vec<&'static str> {
        validate(scene).iter().map(|d| d.code).collect()
    }

    #[test]
    fn clean_fixtures_produce_no_warnings() {
        for scene in [
            fixtures::split_seam_plane(8),
            fixtures::cube(2),
            fixtures::cylinder(24, 2),
        ] {
            let d = validate(&scene);
            assert!(d.iter().all(|d| d.severity == Severity::Info), "{d:#?}");
        }
    }

    #[test]
    fn models_without_a_workable_size_or_place_are_errors() {
        let errors = |scene: &Scene| -> Vec<&'static str> {
            validate(scene)
                .iter()
                .filter(|d| d.severity == Severity::Error)
                .map(|d| d.code)
                .collect()
        };
        let cube = fixtures::cube(1);
        assert!(errors(&cube).is_empty());
        // Scaled to nothing, or every point in one place.
        let mut scene = cube.clone();
        scene.objects[0].world_from_object = glam::Mat4::from_scale(glam::Vec3::ZERO);
        assert_eq!(errors(&scene), ["scene.no_size"]);
        let mut scene = cube.clone();
        for p in &mut scene.objects[0].positions {
            *p = glam::Vec3::ONE;
        }
        assert_eq!(errors(&scene), ["scene.no_size"]);
        // Too far from the origin for the arithmetic on the way to the screen.
        let mut scene = cube.clone();
        scene.objects[0].world_from_object = glam::Mat4::from_scale(glam::Vec3::splat(1e30));
        assert_eq!(errors(&scene), ["scene.too_far"]);
        let mut scene = cube.clone();
        scene.objects[0].world_from_object =
            glam::Mat4::from_translation(glam::Vec3::new(0.0, 5e12, 0.0));
        assert_eq!(errors(&scene), ["scene.too_far"]);
        // A damaged transform.
        let mut scene = cube.clone();
        scene.objects[0].world_from_object = glam::Mat4::from_scale(glam::Vec3::splat(f32::NAN));
        assert_eq!(errors(&scene), ["scene.bad_transform"]);
        // Large and small models that are fine: a building in millimetres, a part in metres.
        for scale in [1e5, 1e-4] {
            let mut scene = cube.clone();
            scene.objects[0].world_from_object = glam::Mat4::from_scale(glam::Vec3::splat(scale));
            assert!(errors(&scene).is_empty(), "{scale}");
        }
        // A flat model has a size.
        assert!(errors(&fixtures::split_seam_plane(2)).is_empty());
    }

    #[test]
    fn mirrored_uvs_are_reported_as_overlap() {
        assert!(codes(&fixtures::mirrored_plane(4)).contains(&"uv.overlap"));
    }

    #[test]
    fn missing_uvs_are_errors() {
        let mut scene = fixtures::cube(1);
        scene.objects[0].uv_sets.clear();
        let d = validate(&scene);
        assert_eq!(d[0].severity, Severity::Error);
        assert_eq!(d[0].code, "uv.missing");
    }

    #[test]
    fn udim_tiles_are_reported() {
        let mut scene = fixtures::cube(1);
        for uv in &mut scene.objects[0].uv_sets[0][..4] {
            uv.x += 1.0;
        }
        assert!(codes(&scene).contains(&"uv.udim"));
        assert!(!codes(&fixtures::cube(1)).contains(&"uv.udim"));
        assert!(!codes(&fixtures::udim_plane(2)).contains(&"uv.crosses_udim_tiles"));
        let mut stray = fixtures::cube(1);
        for uv in &mut stray.objects[0].uv_sets[0] {
            uv.x -= 3.0;
        }
        assert!(codes(&stray).contains(&"uv.outside_udim_range"));
    }
}
