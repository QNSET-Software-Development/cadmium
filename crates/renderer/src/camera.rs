use glam::{Mat4, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI};

/// The ground grid reaches this many scene radii from the middle.
const GRID_REACH: f32 = 13.0;

/// Orbit camera around a target point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub distance: f32,
    /// Radians around +Y.
    pub yaw: f32,
    /// Radians above the horizon, up to straight above (or below).
    pub pitch: f32,
    pub fov_y: f32,
    /// Without perspective: what is far looks as large as what is near. The view then shows
    /// what a perspective one shows at the target's distance.
    pub ortho: bool,
    /// The middle and the radius of all there is to see (the depth the view must hold).
    pub scene: (Vec3, f32),
}

/// The field of view of a new view: 40 degrees.
pub const DEFAULT_FOV: f32 = 0.698_131_7;
/// The narrowest and the widest field of view.
pub const FOV_RANGE: (f32, f32) = (0.087_266_46, 1.919_862_2);

/// The views along the axes: what it is called, and its yaw and pitch.
pub const STANDARD_VIEWS: [(&str, f32, f32); 6] = [
    ("Front", 0.0, 0.0),
    ("Back", PI, 0.0),
    ("Left", -FRAC_PI_2, 0.0),
    ("Right", FRAC_PI_2, 0.0),
    ("Top", 0.0, FRAC_PI_2),
    ("Bottom", 0.0, -FRAC_PI_2),
];

impl Default for OrbitCamera {
    fn default() -> Self {
        OrbitCamera {
            target: Vec3::ZERO,
            distance: 3.0,
            yaw: 0.6,
            pitch: 0.35,
            fov_y: DEFAULT_FOV,
            ortho: false,
            scene: (Vec3::ZERO, 1.0),
        }
    }
}

impl OrbitCamera {
    /// Frames all there is to see: a bounding box.
    pub fn frame(&mut self, min: Vec3, max: Vec3) {
        self.set_scene(min, max);
        self.frame_part(min, max);
    }

    /// Says what there is to see, without moving.
    pub fn set_scene(&mut self, min: Vec3, max: Vec3) {
        if min.is_finite() && max.is_finite() {
            self.scene = ((min + max) * 0.5, ((max - min).length() * 0.5).max(1e-3));
        }
    }

    /// Frames a part of the scene.
    pub fn frame_part(&mut self, min: Vec3, max: Vec3) {
        if !(min.is_finite() && max.is_finite()) {
            return;
        }
        self.target = (min + max) * 0.5;
        let radius = ((max - min).length() * 0.5).max(1e-3);
        self.distance = radius / (self.fov_y * 0.5).sin() * 1.1;
    }

    /// From the target towards the viewer.
    pub fn backward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(cp * sy, sp, cp * cy)
    }

    pub fn eye(&self) -> Vec3 {
        self.target + self.backward() * self.distance
    }

    /// From a point of the scene towards the viewer.
    pub fn towards_viewer(&self, p: Vec3) -> Vec3 {
        if self.ortho {
            self.backward()
        } else {
            (self.eye() - p).normalize_or(self.backward())
        }
    }

    pub fn view(&self) -> Mat4 {
        // Up as the camera has it, which is still there when it looks straight down.
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let up = Vec3::new(-sp * sy, cp, -sp * cy);
        glam::camera::rh::view::look_at_mat4(self.eye(), self.target, up)
    }

    /// Looks from `yaw` and `pitch`, at the same point from as far.
    pub fn look(&mut self, yaw: f32, pitch: f32) {
        self.yaw = yaw;
        self.pitch = pitch.clamp(-FRAC_PI_2, FRAC_PI_2);
    }

    /// Changes the field of view, moving nearer or further so that the target stays as large.
    pub fn set_fov(&mut self, fov_y: f32) {
        let fov_y = fov_y.clamp(FOV_RANGE.0, FOV_RANGE.1);
        self.distance *= (self.fov_y * 0.5).tan() / (fov_y * 0.5).tan();
        self.fov_y = fov_y;
    }

    /// The vertical field of view in a view of `aspect` (width over height). A view at least
    /// as wide as it is high has `fov_y`. A narrower one has what keeps its *width* showing
    /// what a square view shows, so that a framed model fits whatever the view's shape (in
    /// the half-width 3D view of the 3D + 2D layout it was cut off at both sides).
    pub fn fov_y_for(&self, aspect: f32) -> f32 {
        if aspect >= 1.0 || !aspect.is_finite() {
            return self.fov_y;
        }
        // (A sliver of a view is not widened without end.)
        2.0 * ((self.fov_y * 0.5).tan() / aspect.max(0.25)).atan()
    }

    pub fn projection(&self, aspect: f32) -> Mat4 {
        if !self.ortho {
            return self.perspective(aspect);
        }
        // All of the scene and the grid, before the camera and behind it.
        let middle = (self.eye() - self.scene.0).dot(self.backward());
        let reach = self.scene.1 * GRID_REACH;
        let half = self.view_height(aspect) * 0.5;
        let across = half * aspect.max(1e-3);
        glam::camera::rh::proj::directx::orthographic(
            -across,
            across,
            -half,
            half,
            middle - reach,
            middle + reach,
        )
    }

    /// The projection with perspective, also while the view has none.
    pub fn perspective(&self, aspect: f32) -> Mat4 {
        let near = (self.distance * 0.01).max(1e-4);
        let far = (self.eye() - self.scene.0).length() + self.scene.1 * GRID_REACH;
        // WebGPU NDC: depth in [0, 1], Y up.
        glam::camera::rh::proj::directx::perspective(
            self.fov_y_for(aspect),
            aspect.max(1e-3),
            near,
            far.max(self.distance * 100.0 + 10.0),
        )
    }

    pub fn orbit(&mut self, delta: Vec2) {
        self.yaw -= delta.x;
        self.pitch = (self.pitch + delta.y).clamp(-FRAC_PI_2, FRAC_PI_2);
    }

    /// The height, in world units, of what a view of `aspect` shows at the target's depth.
    pub fn view_height(&self, aspect: f32) -> f32 {
        2.0 * self.distance * (self.fov_y_for(aspect) * 0.5).tan()
    }

    /// Moves the target in the view plane by `delta` in units of the view height, in a view
    /// of `aspect`.
    pub fn pan(&mut self, delta: Vec2, aspect: f32) {
        let view = self.view();
        let right = view.row(0).truncate();
        let up = view.row(1).truncate();
        let scale = self.view_height(aspect);
        self.target += (-right * delta.x + up * delta.y) * scale;
    }

    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(1e-3, 1e6);
    }

    /// World-space ray through a viewport position given in `[0, 1]^2` (origin top-left).
    pub fn ray(&self, ndc01: Vec2, aspect: f32) -> (Vec3, Vec3) {
        let inv = (self.projection(aspect) * self.view()).inverse();
        let ndc = Vec2::new(ndc01.x * 2.0 - 1.0, 1.0 - ndc01.y * 2.0);
        let near = inv.project_point3(ndc.extend(0.0));
        let far = inv.project_point3(ndc.extend(1.0));
        (near, (far - near).normalize())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn center_ray_points_at_target() {
        let cam = OrbitCamera::default();
        let (origin, dir) = cam.ray(Vec2::splat(0.5), 1.5);
        let to_target = (cam.target - origin).normalize();
        assert!(dir.dot(to_target) > 0.9999);
    }

    #[test]
    fn without_perspective_the_target_stays_as_large() {
        let mut cam = OrbitCamera::default();
        cam.frame(Vec3::splat(-2.0), Vec3::splat(2.0));
        for aspect in [0.6, 1.0, 1.7] {
            let place = |cam: &OrbitCamera, p: Vec3| {
                (cam.projection(aspect) * cam.view()).project_point3(p)
            };
            let up = cam.view().row(1).truncate();
            let mut flat = cam;
            flat.ortho = true;
            let (a, b) = (place(&cam, up), place(&flat, up));
            assert!((a.truncate() - b.truncate()).length() < 1e-3, "{a} {b}");
            // Moving away along the view changes nothing on screen, only the depth.
            let far = place(&flat, up - flat.backward() * 5.0);
            assert!((far.truncate() - b.truncate()).length() < 1e-4 && far.z > b.z);
            // What is behind the eye is still drawn: zoomed in, the model is.
            flat.distance = 0.01;
            let near = place(&flat, Vec3::splat(2.0));
            assert!((0.0..1.0).contains(&near.z), "{near}");
            // All rays go one way, and start before the model.
            let (from, dir) = flat.ray(Vec2::new(0.9, 0.2), aspect);
            assert!(dir.dot(-flat.backward()) > 0.9999);
            assert!((from - Vec3::ZERO).dot(flat.backward()) > 2.0 * 3f32.sqrt());
            assert_eq!(flat.towards_viewer(Vec3::X), flat.backward());
        }
    }

    #[test]
    fn views_along_the_axes_and_other_lenses() {
        let mut cam = OrbitCamera::default();
        for (name, yaw, pitch) in STANDARD_VIEWS {
            cam.look(yaw, pitch);
            let from = match name {
                "Front" => Vec3::Z,
                "Back" => -Vec3::Z,
                "Left" => -Vec3::X,
                "Right" => Vec3::X,
                "Top" => Vec3::Y,
                _ => -Vec3::Y,
            };
            assert!((cam.backward() - from).length() < 1e-5, "{name}");
            let m = cam.view();
            assert!(m.is_finite(), "{name}");
            // What is up on screen: up, or for the views from above and below, away or near.
            let up = m.row(1).truncate();
            let expected = match name {
                "Top" => -Vec3::Z,
                "Bottom" => Vec3::Z,
                _ => Vec3::Y,
            };
            assert!((up - expected).length() < 1e-5, "{name}: {up}");
        }
        // Another lens shows the target as large.
        let before = cam.view_height(1.0);
        cam.set_fov(1.2);
        assert!((cam.view_height(1.0) / before - 1.0).abs() < 1e-4);
        cam.set_fov(9.0);
        assert_eq!(cam.fov_y, FOV_RANGE.1);
        // Framing a part keeps the depth of the whole.
        cam.frame(Vec3::splat(-10.0), Vec3::splat(10.0));
        let scene = cam.scene;
        cam.frame_part(Vec3::ZERO, Vec3::ONE);
        assert_eq!(cam.scene, scene);
        assert_eq!(cam.target, Vec3::splat(0.5));
        let far = (cam.projection(1.0) * cam.view()).project_point3(-cam.backward() * 17.0);
        assert!(far.z < 1.0, "{far}");
    }

    #[test]
    fn framing_contains_bounds() {
        let mut cam = OrbitCamera::default();
        cam.frame(Vec3::splat(-2.0), Vec3::splat(2.0));
        assert!(cam.distance > 3.0_f32.sqrt() * 2.0);
        // In a wide view, a square one and a narrow one (half of a split window): every
        // corner of the box is inside the view.
        for aspect in [2.0, 1.0, 0.57, 0.3] {
            let m = cam.projection(aspect) * cam.view();
            for i in 0..8 {
                let corner = Vec3::new(
                    if i & 1 == 0 { -2.0 } else { 2.0 },
                    if i & 2 == 0 { -2.0 } else { 2.0 },
                    if i & 4 == 0 { -2.0 } else { 2.0 },
                );
                let p = m.project_point3(corner);
                assert!(
                    p.x.abs() <= 1.0 && p.y.abs() <= 1.0,
                    "aspect {aspect}: {corner} is at {p}"
                );
            }
        }
        // A view at least as wide as high keeps its field of view; a narrower one widens it.
        assert_eq!(cam.fov_y_for(1.0), cam.fov_y);
        assert_eq!(cam.fov_y_for(1.8), cam.fov_y);
        assert!(cam.fov_y_for(0.5) > cam.fov_y);
        assert_eq!(cam.fov_y_for(0.01), cam.fov_y_for(0.25));
        // Panning by a view's height moves the target by what the view shows.
        let before = cam.target;
        cam.pan(Vec2::new(0.0, 1.0), 0.5);
        let moved = (cam.target - before).length();
        assert!((moved - cam.view_height(0.5)).abs() < 1e-3);
    }
}
