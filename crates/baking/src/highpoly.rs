//! High-poly sources: meshes projected onto the paint mesh, flattened to world space and
//! grouped for matching by name.

use cadmium_document::{IdSource, MatchMode};
use cadmium_mesh::{Bvh, RayHit, Scene, SurfaceMesh};
use glam::{Vec3, Vec4};
use std::collections::HashMap;

/// Every triangle of the high-poly meshes in world space.
#[derive(Debug, Default)]
pub struct HighPoly {
    pub triangles: Vec<[Vec3; 3]>,
    /// Shading normal per triangle corner.
    pub normals: Vec<[Vec3; 3]>,
    /// Linear vertex colour per triangle corner (white where the source has none).
    pub colors: Vec<[Vec4; 3]>,
    /// Index into `object_names` per triangle.
    pub object: Vec<u32>,
    /// Index into `material_names` per triangle.
    pub material: Vec<u32>,
    pub object_names: Vec<String>,
    pub material_names: Vec<String>,
}

/// How many times larger or smaller than the model a high poly may be before a bake says so.
pub const SIZE_MISMATCH: f32 = 4.0;

/// What to say when a high poly (bounds `high`) cannot be the detail of the model (bounds
/// `low`): it is many times its size, or lies nowhere near it. Meshes are read in their files'
/// units, so a model exported in metres and its high poly in centimetres are a hundred times
/// apart, and the bake finds nothing; the cause is not obvious from an empty normal map.
pub fn mismatch_warning(low: (Vec3, Vec3), high: (Vec3, Vec3)) -> Option<String> {
    let size = |(lo, hi): (Vec3, Vec3)| (hi - lo).max_element();
    let (low_size, high_size) = (size(low), size(high));
    if !(low_size > 0.0 && high_size > 0.0) {
        return None;
    }
    let ratio = high_size / low_size;
    if !(1.0 / SIZE_MISMATCH..=SIZE_MISMATCH).contains(&ratio) {
        let (times, way) = if ratio > 1.0 {
            (ratio, "larger")
        } else {
            (1.0 / ratio, "smaller")
        };
        return Some(format!(
            "The high poly is about {times:.0} times {way} than the model ({high_size:.3} against {low_size:.3} units across): probably different units. Scale one to match."
        ));
    }
    // The same size but apart: farther than the two together reach.
    let gap = (low.0 - high.1).max(high.0 - low.1).max_element();
    if gap > 0.5 * low_size {
        return Some(format!(
            "The high poly is {gap:.3} units away from the model. Export both from the same position."
        ));
    }
    None
}

impl HighPoly {
    /// The corners of the box around every triangle.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        self.triangles.iter().flatten().fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(lo, hi), &p| (lo.min(p), hi.max(p)),
        )
    }

    /// Flattens `scenes` (each a loaded high-poly file) into one world-space triangle soup.
    pub fn from_scenes(scenes: &[Scene]) -> HighPoly {
        let mut out = HighPoly::default();
        let mut materials: HashMap<String, u32> = HashMap::new();
        for scene in scenes {
            let slots: Vec<u32> = scene
                .materials
                .iter()
                .map(|m| {
                    let next = materials.len() as u32;
                    *materials.entry(m.name.clone()).or_insert_with(|| {
                        out.material_names.push(m.name.clone());
                        next
                    })
                })
                .collect();
            for object in &scene.objects {
                let index = out.object_names.len() as u32;
                out.object_names.push(object.name.clone());
                let m = object.world_from_object;
                let normal_matrix = m.inverse().transpose();
                let mirrored = m.determinant() < 0.0;
                let positions: Vec<Vec3> = object
                    .positions
                    .iter()
                    .map(|&p| m.transform_point3(p))
                    .collect();
                let normals: Vec<Vec3> = object
                    .normals
                    .iter()
                    .map(|&n| normal_matrix.transform_vector3(n).normalize_or_zero())
                    .collect();
                let has_colors = object.colors.len() == object.positions.len();
                for (k, tri) in object.triangles.iter().enumerate() {
                    let tri = if mirrored {
                        [tri[0], tri[2], tri[1]]
                    } else {
                        *tri
                    };
                    let idx = tri.map(|i| i as usize);
                    out.triangles.push(idx.map(|i| positions[i]));
                    out.normals
                        .push(idx.map(|i| normals.get(i).copied().unwrap_or(Vec3::ZERO)));
                    out.colors.push(idx.map(|i| {
                        if has_colors {
                            object.colors[i]
                        } else {
                            Vec4::ONE
                        }
                    }));
                    out.object.push(index);
                    let slot = object.triangle_material.get(k).copied().unwrap_or(0);
                    out.material
                        .push(slots.get(slot as usize).copied().unwrap_or(0));
                }
            }
        }
        if out.material_names.is_empty() {
            out.material_names.push("default".into());
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }

    pub fn face_normal(&self, triangle: u32) -> Vec3 {
        let [a, b, c] = self.triangles[triangle as usize];
        (b - a).cross(c - a).normalize_or_zero()
    }

    /// The shading normal at a hit (the face normal where the corners have none).
    pub fn normal_at(&self, triangle: u32, w: Vec3) -> Vec3 {
        let [a, b, c] = self.normals[triangle as usize];
        let n = a * w.x + b * w.y + c * w.z;
        n.try_normalize()
            .unwrap_or_else(|| self.face_normal(triangle))
    }

    pub fn position_at(&self, triangle: u32, w: Vec3) -> Vec3 {
        let [a, b, c] = self.triangles[triangle as usize];
        a * w.x + b * w.y + c * w.z
    }

    /// The ID colour at a hit, sRGB-encoded in `[0, 1]`.
    pub fn id_at(&self, source: IdSource, triangle: u32, w: Vec3) -> Vec3 {
        match source {
            IdSource::Object => {
                name_color(&self.object_names[self.object[triangle as usize] as usize])
            }
            IdSource::Material => {
                name_color(&self.material_names[self.material[triangle as usize] as usize])
            }
            IdSource::VertexColor => {
                let [a, b, c] = self.colors[triangle as usize];
                let lin = (a * w.x + b * w.y + c * w.z).truncate();
                lin.clamp(Vec3::ZERO, Vec3::ONE)
                    .to_array()
                    .map(cadmium_material::color::linear_to_srgb)
                    .into()
            }
        }
    }
}

/// A distinct, saturated colour for a name (stable across runs and platforms), sRGB-encoded.
pub fn name_color(name: &str) -> Vec3 {
    // FNV-1a.
    let mut h: u32 = 0x811c_9dc5;
    for b in name.bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    let hue = (h & 0xffff) as f32 / 65536.0;
    let sat = 0.55 + 0.4 * ((h >> 16) & 0xff) as f32 / 255.0;
    let val = 0.75 + 0.25 * ((h >> 24) & 0xff) as f32 / 255.0;
    hsv(hue, sat, val)
}

fn hsv(h: f32, s: f32, v: f32) -> Vec3 {
    let k = |n: f32| {
        let k = (n + h * 6.0) % 6.0;
        v - v * s * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    Vec3::new(k(5.0), k(3.0), k(1.0))
}

/// The name a part is matched by: lowercase, without `suffix` and without a trailing
/// numbered copy marker (`.001`).
pub fn match_key(name: &str, suffix: &str) -> String {
    let mut n = name.trim().to_lowercase();
    if let Some((stem, digits)) = n.rsplit_once('.')
        && !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
    {
        n = stem.to_owned();
    }
    let suffix = suffix.trim().to_lowercase();
    if !suffix.is_empty()
        && let Some(stem) = n.strip_suffix(&suffix)
    {
        n = stem.to_owned();
    }
    n
}

/// Ray-casting structures over the high poly: one BVH over everything, plus one per name group
/// when matching by name.
#[derive(Debug)]
pub struct Targets {
    all: Bvh,
    /// Name groups when matching by name: each group's BVH and the high-poly triangle of each
    /// of its primitives.
    groups: Vec<(Bvh, Vec<u32>)>,
    /// Group of each low-poly object (`None`: no high-poly part matches it).
    low_groups: Vec<Option<usize>>,
    by_name: bool,
}

impl Targets {
    pub fn new(
        high: &HighPoly,
        low: &SurfaceMesh,
        mode: MatchMode,
        low_suffix: &str,
        high_suffix: &str,
    ) -> Targets {
        let all = Bvh::build(&high.triangles);
        let mut groups = Vec::new();
        let mut low_groups = Vec::new();
        let by_name = mode == MatchMode::ByName;
        if by_name {
            let mut members: HashMap<String, Vec<u32>> = HashMap::new();
            for (t, &o) in high.object.iter().enumerate() {
                let key = match_key(&high.object_names[o as usize], high_suffix);
                members.entry(key).or_default().push(t as u32);
            }
            // Sorted so group indices are stable.
            let mut members: Vec<(String, Vec<u32>)> = members.into_iter().collect();
            members.sort_by(|a, b| a.0.cmp(&b.0));
            let keys: HashMap<String, usize> = members
                .iter()
                .enumerate()
                .map(|(i, (k, _))| (k.clone(), i))
                .collect();
            for (_, tris) in members {
                let soup: Vec<[Vec3; 3]> =
                    tris.iter().map(|&t| high.triangles[t as usize]).collect();
                groups.push((Bvh::build(&soup), tris));
            }
            low_groups = low
                .object_names
                .iter()
                .map(|n| keys.get(&match_key(n, low_suffix)).copied())
                .collect();
        }
        Targets {
            all,
            groups,
            low_groups,
            by_name,
        }
    }

    /// The whole high poly (occlusion and thickness rays).
    pub fn all(&self) -> &Bvh {
        &self.all
    }

    /// Name groups (empty unless matching by name): BVH and high-poly triangle per primitive.
    pub fn groups(&self) -> &[(Bvh, Vec<u32>)] {
        &self.groups
    }

    /// What rays from low-poly object `object` are cast against: `None` = everything, else the
    /// name group index (`Some(None)`: nothing matches).
    pub fn group_of(&self, object: u32) -> Option<Option<usize>> {
        self.by_name
            .then(|| self.low_groups.get(object as usize).copied().flatten())
    }

    /// Low-poly objects that no high-poly part matches (by name).
    pub fn unmatched<'a>(&self, low: &'a SurfaceMesh) -> Vec<&'a str> {
        if !self.by_name {
            return Vec::new();
        }
        low.object_names
            .iter()
            .zip(&self.low_groups)
            .filter(|(_, g)| g.is_none())
            .map(|(n, _)| n.as_str())
            .collect()
    }

    /// The nearest hit along the ray for a point on low-poly object `object`, skipping faces
    /// that point away from the ray when `front_only`. Hit triangles index the high poly.
    pub fn cast(
        &self,
        object: u32,
        origin: Vec3,
        dir: Vec3,
        t_max: f32,
        front_only: bool,
    ) -> Option<RayHit> {
        let (bvh, ids) = match self.group_of(object) {
            Some(group) => {
                let (bvh, ids) = &self.groups[group?];
                (bvh, Some(ids))
            }
            None => (&self.all, None),
        };
        let mut start = 0.0f32;
        // Step past back faces (at most a few layers) until a front face or nothing is hit.
        for _ in 0..16 {
            let o = origin + dir * start;
            let mut hit = bvh.intersect(o, dir, t_max - start)?;
            hit.t += start;
            if let Some(ids) = ids {
                hit.triangle = ids[hit.triangle as usize];
            }
            if hit.front_facing || !front_only {
                return Some(hit);
            }
            start = hit.t + t_max.max(1e-6) * 1e-5;
            if start >= t_max {
                return None;
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_polys_of_another_size_or_place_are_warned_about() {
        let cube = |lo: f32, hi: f32| (Vec3::splat(lo), Vec3::splat(hi));
        // A high poly a little larger than the model (its detail stands out) is as it should be.
        assert_eq!(mismatch_warning(cube(-1.0, 1.0), cube(-1.1, 1.1)), None);
        assert_eq!(mismatch_warning(cube(-1.0, 1.0), cube(-0.5, 0.6)), None);
        // Centimetres against metres, either way round.
        let w = mismatch_warning(cube(-1.0, 1.0), cube(-100.0, 100.0)).expect("larger");
        assert!(w.contains("100 times larger") && w.contains("units"), "{w}");
        let w = mismatch_warning(cube(-100.0, 100.0), cube(-1.0, 1.0)).expect("smaller");
        assert!(w.contains("100 times smaller"), "{w}");
        // The right size in the wrong place.
        let w = mismatch_warning(cube(-1.0, 1.0), cube(9.0, 11.0)).expect("apart");
        assert!(w.contains("units away from the model"), "{w}");
        // Nothing to compare.
        assert_eq!(mismatch_warning(cube(0.0, 0.0), cube(-1.0, 1.0)), None);
        // The bounds of a triangle soup.
        let h = HighPoly {
            triangles: vec![
                [Vec3::ZERO, Vec3::X, Vec3::Y],
                [Vec3::NEG_ONE, Vec3::Z, Vec3::ONE],
            ],
            ..Default::default()
        };
        assert_eq!(h.bounds(), (Vec3::NEG_ONE, Vec3::ONE));
    }

    #[test]
    fn match_keys_strip_suffixes_and_copy_numbers() {
        assert_eq!(match_key("Bolt_low", "_low"), "bolt");
        assert_eq!(match_key("bolt_HIGH.001", "_high"), "bolt");
        assert_eq!(match_key("Plate", "_low"), "plate");
        assert_eq!(match_key("v1.5x", "_low"), "v1.5x");
    }

    #[test]
    fn name_colors_are_stable_and_distinct() {
        let a = name_color("Body");
        assert_eq!(a, name_color("Body"));
        assert!((a - name_color("Strap")).length() > 0.05);
        assert!(a.min_element() >= 0.0 && a.max_element() <= 1.0);
    }
}
