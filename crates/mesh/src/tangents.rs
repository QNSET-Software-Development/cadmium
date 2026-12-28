//! MikkTSpace tangents: the tangent frame normal maps are baked and displayed in, matching what
//! Blender, Unreal, Unity and glTF viewers use.
//!
//! Texture coordinates are fed with V pointing up (`1 - v`), so the tangent's `w` sign gives
//! the OpenGL-convention bitangent: `B = w * cross(N, T)`.

use crate::SurfaceMesh;
use glam::{Vec3, Vec4};

struct Faces<'a> {
    surface: &'a SurfaceMesh,
    out: Vec<[Vec4; 3]>,
}

impl bevy_mikktspace::Geometry for Faces<'_> {
    fn num_faces(&self) -> usize {
        self.surface.triangles.len()
    }

    fn num_vertices_of_face(&self, _face: usize) -> usize {
        3
    }

    fn position(&self, face: usize, vert: usize) -> [f32; 3] {
        self.surface.positions[self.surface.triangles[face][vert] as usize].to_array()
    }

    fn normal(&self, face: usize, vert: usize) -> [f32; 3] {
        self.surface.normals[self.surface.triangles[face][vert] as usize].to_array()
    }

    fn tex_coord(&self, face: usize, vert: usize) -> [f32; 2] {
        let uv = self.surface.uvs[self.surface.triangles[face][vert] as usize];
        [uv.x, 1.0 - uv.y]
    }

    fn set_tangent(
        &mut self,
        tangent_space: Option<bevy_mikktspace::TangentSpace>,
        face: usize,
        vert: usize,
    ) {
        if let Some(t) = tangent_space {
            self.out[face][vert] = Vec4::from_array(t.tangent_encoded());
        }
    }
}

/// A tangent perpendicular to `n` when MikkTSpace has none (degenerate texture coordinates).
fn fallback(n: Vec3) -> Vec4 {
    n.normalize_or(Vec3::Z).any_orthonormal_vector().extend(1.0)
}

/// Per-triangle-corner tangents `(xyz, w = bitangent sign)` for `surface`.
pub fn tangents(surface: &SurfaceMesh) -> Vec<[Vec4; 3]> {
    let fallbacks: Vec<[Vec4; 3]> = surface
        .triangles
        .iter()
        .map(|tri| tri.map(|i| fallback(surface.normals[i as usize])))
        .collect();
    let mut faces = Faces {
        surface,
        out: fallbacks,
    };
    if let Err(e) = bevy_mikktspace::generate_tangents(&mut faces) {
        log::warn!("tangent generation failed ({e:?}); using fallback tangents");
    }
    faces.out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    #[test]
    fn tangents_follow_u_and_the_bitangent_points_up_in_v() {
        // The split-seam plane's left island: +x is +u, +y is -v (so +v up).
        let scene = fixtures::split_seam_plane(2);
        let s = SurfaceMesh::from_scene(&scene, 0).expect("uv");
        assert_eq!(s.tangents.len(), s.triangles.len());
        let left = (0..s.triangles.len())
            .find(|&t| s.triangle_positions(t as u32)[0].x < -0.1)
            .expect("left triangle");
        for t in s.tangents[left] {
            assert!((t.truncate() - Vec3::X).length() < 1e-4, "{t}");
            let b = t.w * Vec3::Z.cross(t.truncate());
            assert!((b - Vec3::Y).length() < 1e-4, "bitangent {b}");
        }
        // The right island is turned a quarter: U runs along +y there.
        let right = (0..s.triangles.len())
            .find(|&t| s.triangle_positions(t as u32)[0].x > 0.1)
            .expect("right triangle");
        assert!((s.tangents[right][0].truncate() - Vec3::Y).length() < 1e-4);
    }
}
