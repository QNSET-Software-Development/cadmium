//! Painting-tool logic that is independent of the UI toolkit: polygon-fill selection and the
//! settings a stroke is begun with.

use cadmium_mesh::{Bvh, SurfaceMesh};
use cadmium_painting::{
    BrushParams, ChannelValues, PathShape, StrokeOptions, StrokeView, Tool, ViewFrame,
};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Everything a stroke is begun with besides where it starts.
#[derive(Debug, Clone)]
pub struct StrokeSpec {
    pub tool: Tool,
    pub brush: BrushParams,
    pub values: ChannelValues,
    /// Gray level deposited when the target is a mask (1 = reveal).
    pub mask_value: f32,
    /// The camera, for screen-space tools (clone, smudge, blur, projection, stencils).
    pub view: Option<StrokeView>,
    pub options: StrokeOptions,
    /// A brush sized on screen: its radius in the view's units (each sample then records the
    /// world radius that appears that size where it lies).
    pub screen_radius: Option<f32>,
    /// Where symmetric copies are mirrored and rotated about; `None` is the model's centre.
    pub symmetry_center: Option<Vec3>,
}

impl StrokeSpec {
    pub fn new(tool: Tool, brush: BrushParams, values: ChannelValues, mask_value: f32) -> Self {
        StrokeSpec {
            tool,
            brush,
            values,
            mask_value,
            view: None,
            options: StrokeOptions::default(),
            screen_radius: None,
            symmetry_center: None,
        }
    }

    /// The undo label of the stroke.
    pub fn label(&self) -> &'static str {
        match (self.tool, self.options.fill.is_some()) {
            (Tool::Paint, true) => "Polygon fill",
            (Tool::Erase, true) => "Polygon erase",
            (Tool::Paint, false) if self.options.projection.is_some() => "Projection stroke",
            (_, false) if let Some(p) = &self.options.path => match p.shape {
                PathShape::Line => "Path",
                PathShape::Fill => "Filled path",
                PathShape::Ribbon { .. } => "Ribbon",
            },
            (Tool::Paint, false) => "Paint stroke",
            (Tool::Erase, false) => "Erase stroke",
            (Tool::Smudge, _) => "Smudge stroke",
            (Tool::Clone, _) => "Clone stroke",
            (Tool::Blur, _) => "Blur stroke",
        }
    }
}

/// The barycentric weights of point `p` of the triangle `a`, `b`, `c` (of its plane's nearest
/// point for a `p` off it); a third each for a triangle without area.
pub fn barycentric(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let (v0, v1, v2) = (b - a, c - a, p - a);
    let (d00, d01, d11) = (v0.dot(v0), v0.dot(v1), v1.dot(v1));
    let (d20, d21) = (v2.dot(v0), v2.dot(v1));
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1e-20 {
        return Vec3::splat(1.0 / 3.0);
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    Vec3::new(1.0 - v - w, v, w)
}

/// What one click of the polygon-fill tool selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FillMode {
    Triangle,
    /// The source polygon the triangle was cut from (OBJ keeps polygons). For formats that
    /// store only triangles, the triangle and its partner across its diagonal (coplanar,
    /// sharing their longest edge), as quads are triangulated.
    #[default]
    Polygon,
    /// The whole mesh object.
    Object,
    /// The connected UV island.
    UvIsland,
    /// Everything with the same material (the whole Texture Set).
    Material,
}

impl FillMode {
    pub const ALL: [FillMode; 5] = [
        FillMode::Triangle,
        FillMode::Polygon,
        FillMode::Object,
        FillMode::UvIsland,
        FillMode::Material,
    ];

    pub fn label(self) -> &'static str {
        match self {
            FillMode::Triangle => "Triangle",
            FillMode::Polygon => "Polygon",
            FillMode::Object => "Mesh",
            FillMode::UvIsland => "UV island",
            FillMode::Material => "Material",
        }
    }
}

/// Triangle adjacency for polygon-fill selection, built once per mesh.
#[derive(Debug, Clone)]
pub struct FillTopology {
    /// The other triangle of each triangle's quad, or `u32::MAX`.
    quad_partner: Vec<u32>,
    /// UV island of each triangle.
    island: Vec<u32>,
}

/// Quantized position for edge matching (vertices are often split along seams).
fn pkey(p: Vec3) -> [i64; 3] {
    (p * 1e5).round().as_i64vec3().to_array()
}

fn ukey(p: Vec2) -> [i64; 2] {
    (p * 1e6).round().as_i64vec2().to_array()
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        parent[x as usize] = parent[parent[x as usize] as usize];
        x = parent[x as usize];
    }
    x
}

impl FillTopology {
    pub fn build(surface: &SurfaceMesh) -> FillTopology {
        let n = surface.triangles.len();
        // Edges by position (for quads) and by position + UV (for islands).
        let mut by_position: HashMap<([i64; 3], [i64; 3]), Vec<u32>> = HashMap::new();
        type UvEdge = ([i64; 3], [i64; 2], [i64; 3], [i64; 2]);
        let mut by_uv: HashMap<UvEdge, Vec<u32>> = HashMap::new();
        for t in 0..n as u32 {
            let p = surface.triangle_positions(t);
            let uv = surface.triangle_uvs(t);
            for k in 0..3 {
                let (a, b) = (k, (k + 1) % 3);
                let (mut ka, mut kb) = ((pkey(p[a]), ukey(uv[a])), (pkey(p[b]), ukey(uv[b])));
                if ka > kb {
                    std::mem::swap(&mut ka, &mut kb);
                }
                by_position.entry((ka.0, kb.0)).or_default().push(t);
                by_uv.entry((ka.0, ka.1, kb.0, kb.1)).or_default().push(t);
            }
        }
        // Quads: two coplanar triangles of one object that share each other's longest edge.
        let longest = |t: u32| {
            let p = surface.triangle_positions(t);
            let (k, _) = (0..3)
                .map(|k| (k, (p[(k + 1) % 3] - p[k]).length_squared()))
                .fold((0, -1.0), |best, e| if e.1 > best.1 { e } else { best });
            let (mut a, mut b) = (pkey(p[k]), pkey(p[(k + 1) % 3]));
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            (a, b)
        };
        let mut quad_partner = vec![u32::MAX; n];
        for t in 0..n as u32 {
            let edge = longest(t);
            let Some(shared) = by_position.get(&edge) else {
                continue;
            };
            if shared.len() != 2 {
                continue;
            }
            let o = if shared[0] == t { shared[1] } else { shared[0] };
            if o == t
                || longest(o) != edge
                || surface.triangle_object[o as usize] != surface.triangle_object[t as usize]
                || surface.face_normal(o).dot(surface.face_normal(t)) < 0.999
            {
                continue;
            }
            quad_partner[t as usize] = o;
        }
        // Islands: union triangles sharing an edge with matching positions and UVs.
        let mut parent: Vec<u32> = (0..n as u32).collect();
        for tris in by_uv.values() {
            for w in tris.windows(2) {
                let (a, b) = (find(&mut parent, w[0]), find(&mut parent, w[1]));
                if a != b {
                    parent[a.max(b) as usize] = a.min(b);
                }
            }
        }
        let island = (0..n as u32).map(|t| find(&mut parent, t)).collect();
        FillTopology {
            quad_partner,
            island,
        }
    }

    /// The triangles one click on `triangle` selects in `mode`.
    pub fn select(&self, surface: &SurfaceMesh, triangle: u32, mode: FillMode) -> Vec<u32> {
        let t = triangle as usize;
        if t >= surface.triangles.len() {
            return Vec::new();
        }
        match mode {
            FillMode::Triangle => vec![triangle],
            FillMode::Polygon => match surface.triangle_face.get(t).copied() {
                Some(face) if face != u32::MAX => (0..surface.triangles.len() as u32)
                    .filter(|&o| surface.triangle_face[o as usize] == face)
                    .collect(),
                _ => match self.quad_partner[t] {
                    u32::MAX => vec![triangle],
                    o => vec![triangle.min(o), triangle.max(o)],
                },
            },
            FillMode::Object => {
                let object = surface.triangle_object[t];
                (0..surface.triangles.len() as u32)
                    .filter(|&o| surface.triangle_object[o as usize] == object)
                    .collect()
            }
            FillMode::UvIsland => {
                let island = self.island[t];
                (0..surface.triangles.len() as u32)
                    .filter(|&o| self.island[o as usize] == island)
                    .collect()
            }
            FillMode::Material => {
                let material = surface.triangle_material[t];
                (0..surface.triangles.len() as u32)
                    .filter(|&o| surface.triangle_material[o as usize] == material)
                    .collect()
            }
        }
    }
}

/// Finds the triangle of one Texture Set under a texture coordinate: a uniform grid over the
/// 0-1 tile, each cell listing the triangles whose UV bounds overlap it.
#[derive(Debug, Clone)]
pub struct UvGrid {
    cells: Vec<Vec<u32>>,
}

const UV_GRID: usize = 128;

fn uv_barycentric(p: Vec2, [a, b, c]: [Vec2; 3]) -> Option<Vec3> {
    let (v0, v1, v2) = (b - a, c - a, p - a);
    let d = v0.x * v1.y - v1.x * v0.y;
    if d.abs() < 1e-14 {
        return None;
    }
    let v = (v2.x * v1.y - v1.x * v2.y) / d;
    let w = (v0.x * v2.y - v2.x * v0.y) / d;
    Some(Vec3::new(1.0 - v - w, v, w))
}

impl UvGrid {
    /// The grid for triangles of material slot `material`.
    pub fn build(surface: &SurfaceMesh, material: u32) -> UvGrid {
        let mut cells = vec![Vec::new(); UV_GRID * UV_GRID];
        let cell = |x: f32| ((x * UV_GRID as f32).floor().max(0.0) as usize).min(UV_GRID - 1);
        for t in 0..surface.triangles.len() as u32 {
            if surface.triangle_material[t as usize] != material {
                continue;
            }
            let uv = surface.triangle_uvs(t);
            let lo = uv[0].min(uv[1]).min(uv[2]);
            let hi = uv[0].max(uv[1]).max(uv[2]);
            if hi.x < 0.0 || hi.y < 0.0 || lo.x > 1.0 || lo.y > 1.0 {
                continue;
            }
            for y in cell(lo.y)..=cell(hi.y) {
                for x in cell(lo.x)..=cell(hi.x) {
                    cells[y * UV_GRID + x].push(t);
                }
            }
        }
        UvGrid { cells }
    }

    /// The triangle covering `uv` and the barycentric weights there (the lowest triangle index
    /// where UVs overlap), of the triangles `shown`.
    pub fn locate(
        &self,
        surface: &SurfaceMesh,
        uv: Vec2,
        shown: impl Fn(u32) -> bool,
    ) -> Option<(u32, Vec3)> {
        if !(0.0..1.0).contains(&uv.x) || !(0.0..1.0).contains(&uv.y) {
            return None;
        }
        let x = (uv.x * UV_GRID as f32) as usize;
        let y = (uv.y * UV_GRID as f32) as usize;
        self.cells[y.min(UV_GRID - 1) * UV_GRID + x.min(UV_GRID - 1)]
            .iter()
            .filter(|&&t| shown(t))
            .find_map(|&t| {
                let b = uv_barycentric(uv, surface.triangle_uvs(t))?;
                (b.min_element() >= -1e-5).then_some((t, b))
            })
    }
}

/// The surface's U direction on `triangle` (unit length; zero for degenerate UVs).
pub fn uv_tangent(surface: &SurfaceMesh, triangle: u32) -> Vec3 {
    let [a, b, c] = surface.triangle_positions(triangle);
    let [p, q, r] = surface.triangle_uvs(triangle);
    let (e1, e2) = (b - a, c - a);
    let (d1, d2) = (q - p, r - p);
    let det = d1.x * d2.y - d2.x * d1.y;
    if det.abs() < 1e-14 {
        return Vec3::ZERO;
    }
    ((e1 * d2.y - e2 * d1.y) / det).normalize_or_zero()
}

/// The world radius that spans `screen_radius` view units at point `p` of a stroke seen
/// through `view` (camera space: at `p`'s depth; UV space: on the layout's local scale
/// `uv_scale`).
pub fn world_radius(view: &StrokeView, screen_radius: f32, p: Vec3, uv_scale: f32) -> Option<f32> {
    let frame = view.frame();
    let per_world = match view.space {
        cadmium_painting::ViewSpace::Uv => uv_scale,
        cadmium_painting::ViewSpace::Camera => {
            let a = frame.to_view(p)?;
            // A world-unit step across the screen at p.
            let right = (frame.inverse.transform_vector3(Vec3::X)).normalize_or_zero();
            let b = frame.to_view(p + right * 1e-3)?;
            (b - a).length() / 1e-3
        }
    };
    (per_world > 0.0 && per_world.is_finite()).then(|| screen_radius / per_world)
}

/// UV-space view units per world unit on `triangle` (2 view units span the UV tile).
pub fn uv_scale(surface: &SurfaceMesh, triangle: u32, aspect: f32) -> f32 {
    let [a, b, c] = surface.triangle_positions(triangle);
    let [p, q, r] = surface.triangle_uvs(triangle);
    let world = (b - a).cross(c - a).length();
    let uv = ((q - p).perp_dot(r - p)).abs();
    if world <= 0.0 || uv <= 0.0 {
        return 0.0;
    }
    2.0 * (uv * aspect / world).sqrt()
}

/// Triangles whose centre lies inside the screen rectangle `[lo, hi]` (view units) and is
/// visible from the camera: front-facing and not behind other surfaces (of those `shown`).
pub fn triangles_in_rect(
    surface: &SurfaceMesh,
    bvh: &Bvh,
    frame: &ViewFrame,
    lo: Vec2,
    hi: Vec2,
    shown: impl Fn(u32) -> bool,
) -> Vec<u32> {
    (0..surface.triangles.len() as u32)
        .filter(|&t| shown(t))
        .filter(|&t| {
            let [a, b, c] = surface.triangle_positions(t);
            let center = (a + b + c) / 3.0;
            let Some(v) = frame.to_view(center) else {
                return false;
            };
            if v.cmplt(lo).any() || v.cmpgt(hi).any() {
                return false;
            }
            let (origin, dir) = frame.ray(v);
            if surface.face_normal(t).dot(dir) >= 0.0 {
                return false;
            }
            bvh.intersect_where(origin, dir, 1.0, &shown)
                .is_some_and(|h| h.triangle == t || (origin + dir * h.t - center).length() < 1e-4)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadmium_mesh::fixtures;

    fn surface(scene: cadmium_mesh::Scene) -> SurfaceMesh {
        SurfaceMesh::from_scene(&scene, 0).expect("uv")
    }

    #[test]
    fn polygon_mode_pairs_quad_triangles() {
        let s = surface(fixtures::split_seam_plane(2));
        let topo = FillTopology::build(&s);
        for t in 0..s.triangles.len() as u32 {
            let quad = topo.select(&s, t, FillMode::Polygon);
            assert_eq!(
                quad.len(),
                2,
                "every triangle of the grid has its quad partner"
            );
            assert!(quad.contains(&t));
            // Partners share the quad's diagonal and form a square cell.
            let area: f32 = quad
                .iter()
                .map(|&q| {
                    let [a, b, c] = s.triangle_positions(q);
                    (b - a).cross(c - a).length() * 0.5
                })
                .sum();
            assert!((area - 0.25).abs() < 1e-4, "a 0.5 \u{d7} 0.5 cell: {area}");
        }
    }

    #[test]
    fn uv_islands_and_objects() {
        let s = surface(fixtures::split_seam_plane(2));
        let topo = FillTopology::build(&s);
        // Two islands meet at x = 0 in 3D but not in UV.
        let left = topo.select(&s, 0, FillMode::UvIsland);
        assert_eq!(left.len(), s.triangles.len() / 2);
        assert!(left.iter().all(|&t| {
            let [a, b, c] = s.triangle_positions(t);
            (a + b + c).x / 3.0 < 0.0
        }));
        assert_eq!(
            topo.select(&s, 0, FillMode::Object).len(),
            s.triangles.len(),
            "one object"
        );
        assert_eq!(topo.select(&s, 3, FillMode::Triangle), vec![3]);
        // The cube: six faces, six islands.
        let cube = surface(fixtures::cube(2));
        let topo = FillTopology::build(&cube);
        let island = topo.select(&cube, 0, FillMode::UvIsland);
        assert_eq!(island.len(), cube.triangles.len() / 6);
    }

    #[test]
    fn imported_polygons_are_filled_whole() {
        use std::io::Write;
        let dir = tempfile::tempdir().expect("tempdir");
        let obj = dir.path().join("ngon.obj");
        let mut f = std::fs::File::create(&obj).expect("create");
        // A hexagon (one face) next to a quad (one face), sharing an edge.
        writeln!(
            f,
            "v 0 0 0
v 1 0 0
v 1.5 0.8 0
v 1 1.6 0
v 0 1.6 0
v -0.5 0.8 0
v 2 0 0
v 2.5 0.8 0
             vt 0 0
vt 0.3 0
vt 0.45 0.25
vt 0.3 0.5
vt 0 0.5
vt -0.1 0.25
vt 0.6 0
vt 0.75 0.25
             f 1/1 2/2 3/3 4/4 5/5 6/6
f 2/2 7/7 8/8 3/3"
        )
        .expect("write");
        drop(f);
        let scene = cadmium_mesh::import::import(&obj).expect("import");
        let s = surface(scene);
        assert_eq!(s.triangles.len(), 4 + 2);
        let topo = FillTopology::build(&s);
        let hexagon = topo.select(&s, 0, FillMode::Polygon);
        assert_eq!(
            hexagon,
            vec![0, 1, 2, 3],
            "all four triangles of the hexagon"
        );
        assert_eq!(topo.select(&s, 5, FillMode::Polygon), vec![4, 5]);
        assert_eq!(topo.select(&s, 5, FillMode::Material).len(), 6);
    }

    #[test]
    fn uv_grid_finds_the_triangle_under_a_texture_coordinate() {
        let s = surface(fixtures::split_seam_plane(4));
        let grid = UvGrid::build(&s, 0);
        // The left island's centre, uv (0.25, 0.5), is the 3D point (-0.5, 0.5, 0).
        let (t, b) = grid
            .locate(&s, Vec2::new(0.25, 0.5), |_| true)
            .expect("covered");
        let p = s.interpolate_position(t, b);
        assert!((p - Vec3::new(-0.5, 0.5, 0.0)).length() < 1e-4, "{p}");
        assert!(
            grid.locate(&s, Vec2::new(0.5, 0.5), |_| true).is_none(),
            "between the islands"
        );
        assert!(grid.locate(&s, Vec2::new(1.5, 0.5), |_| true).is_none());
        // 0.4 uv per world unit = 0.8 view units.
        assert!((uv_scale(&s, t, 1.0) - 0.8).abs() < 1e-4);
    }

    #[test]
    fn rectangle_selects_visible_front_faces_only() {
        let s = surface(fixtures::cube(2));
        let tris: Vec<[Vec3; 3]> = (0..s.triangles.len() as u32)
            .map(|t| s.triangle_positions(t))
            .collect();
        let bvh = Bvh::build(&tris);
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let view = glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y);
        let proj = glam::camera::rh::proj::directx::perspective(0.8, 1.0, 0.1, 100.0);
        let frame = StrokeView::new(proj * view, 1.0).frame();
        let all = triangles_in_rect(
            &s,
            &bvh,
            &frame,
            Vec2::splat(-2.0),
            Vec2::splat(2.0),
            |_| true,
        );
        // Only the +Z face is visible head-on.
        assert_eq!(all.len(), s.triangles.len() / 6);
        assert!(all.iter().all(|&t| s.face_normal(t).z > 0.99));
        let half = triangles_in_rect(
            &s,
            &bvh,
            &frame,
            Vec2::new(0.0, -2.0),
            Vec2::splat(2.0),
            |_| true,
        );
        assert!(!half.is_empty() && half.len() < all.len());
    }
}
