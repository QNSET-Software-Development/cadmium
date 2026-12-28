//! Looking at the model: views along the axes, with and without perspective, and the cameras a
//! project keeps.

use crate::keymap::Action;
use crate::session::{Level, Session};
use cadmium_document::{MAX_CAMERAS, SavedCamera};
use cadmium_mesh::scene::SceneCamera;
use cadmium_renderer::OrbitCamera;
use cadmium_renderer::camera::{FOV_RANGE, STANDARD_VIEWS};
use glam::Vec3;

/// The camera as a project keeps it.
pub fn saved(name: String, c: &OrbitCamera) -> SavedCamera {
    SavedCamera {
        name,
        target: c.target.to_array(),
        distance: c.distance,
        yaw: c.yaw,
        pitch: c.pitch,
        fov_y: c.fov_y,
        ortho: c.ortho,
    }
}

/// Puts `camera` where `from` was kept.
pub fn restore(camera: &mut OrbitCamera, from: &SavedCamera) {
    camera.target = Vec3::from(from.target);
    camera.distance = from.distance.max(1e-3);
    camera.look(from.yaw, from.pitch);
    camera.fov_y = from.fov_y.clamp(FOV_RANGE.0, FOV_RANGE.1);
    camera.ortho = from.ortho;
}

/// A camera of the mesh's file as a project keeps it: it turns about what it looks at in the
/// middle of the model (`center`, `radius`). (Tilted sideways, it is put upright.)
pub fn imported(c: &SceneCamera, center: Vec3, radius: f32) -> Option<SavedCamera> {
    let eye = c.world_from_camera.transform_point3(Vec3::ZERO);
    let forward = c
        .world_from_camera
        .transform_vector3(-Vec3::Z)
        .try_normalize()?;
    if !eye.is_finite() {
        return None;
    }
    let mut distance = (center - eye).dot(forward).max(radius * 0.05);
    let back = -forward;
    // (A file may leave the lens out.)
    let mut fov_y = if c.fov_y > 0.01 {
        c.fov_y.clamp(FOV_RANGE.0, FOV_RANGE.1)
    } else {
        cadmium_renderer::camera::DEFAULT_FOV
    };
    if let Some(height) = c.ortho_height {
        // What it shows is as high: at the distance where a usual lens would show as much.
        fov_y = cadmium_renderer::camera::DEFAULT_FOV;
        let from = eye + forward * distance;
        distance = (height / 2.0 / (fov_y / 2.0).tan()).max(1e-3);
        return Some(SavedCamera {
            name: c.name.clone(),
            target: from.to_array(),
            distance,
            yaw: back.x.atan2(back.z),
            pitch: back.y.clamp(-1.0, 1.0).asin(),
            fov_y,
            ortho: true,
        });
    }
    let camera = SavedCamera {
        name: c.name.clone(),
        target: (eye + forward * distance).to_array(),
        distance,
        yaw: back.x.atan2(back.z),
        pitch: back.y.clamp(-1.0, 1.0).asin(),
        fov_y,
        ortho: false,
    };
    camera.validate().is_ok().then_some(camera)
}

impl crate::workspace::Workspace {
    /// The cameras of the mesh's file become the new project's.
    pub(crate) fn take_over_cameras(&mut self) {
        let (lo, hi) = self.surface.bounds();
        let (center, radius) = ((lo + hi) * 0.5, (hi - lo).length() * 0.5);
        for c in self.scene.cameras.iter().take(MAX_CAMERAS) {
            if let Some(mut kept) = imported(c, center, radius) {
                kept.name = self.project.view.free_name(&kept.name);
                self.project.view.cameras.push(kept);
            }
        }
    }
}

impl Session {
    /// The view along an axis the camera is in, if it is in one (an index into
    /// [`STANDARD_VIEWS`]).
    pub fn standard_view(&self) -> Option<usize> {
        let here = self.camera.backward();
        let up = self.camera.view().row(1).truncate();
        STANDARD_VIEWS.iter().position(|&(_, yaw, pitch)| {
            let mut there = self.camera;
            there.look(yaw, pitch);
            there.backward().dot(here) > 0.999_99 && there.view().row(1).truncate().dot(up) > 0.9999
        })
    }

    /// Looks along an axis (an index into [`STANDARD_VIEWS`]); from there already, from the
    /// other side.
    pub fn look_along(&mut self, view: usize) {
        let view = if self.standard_view() == Some(view) {
            view ^ 1
        } else {
            view
        };
        if let Some(&(_, yaw, pitch)) = STANDARD_VIEWS.get(view) {
            self.camera.look(yaw, pitch);
        }
    }

    pub(crate) fn camera_action(&mut self, action: Action) {
        match action {
            Action::TogglePerspective => self.camera.ortho = !self.camera.ortho,
            Action::SaveCamera => self.save_camera(),
            Action::ViewFront => self.look_along(0),
            Action::ViewBack => self.look_along(1),
            Action::ViewLeft => self.look_along(2),
            Action::ViewRight => self.look_along(3),
            Action::ViewTop => self.look_along(4),
            Action::ViewBottom => self.look_along(5),
            _ => {}
        }
    }

    /// Keeps the view as it is as a camera of the project.
    pub fn save_camera(&mut self) {
        let camera = self.camera;
        let Some(ws) = &mut self.ws else { return };
        let name = ws.project.view.free_name("Camera");
        let kept = saved(name.clone(), &camera);
        match ws.edit_view("Save camera", |v| v.cameras.push(kept)) {
            Ok(_) => self.notify(
                Level::Success,
                format!("Saved the view as \u{201c}{name}\u{201d}."),
            ),
            Err(e) => self.notify(Level::Error, e),
        }
    }

    /// Looks from the project's camera `index`.
    pub fn use_camera(&mut self, index: usize) {
        if let Some(ws) = &self.ws
            && let Some(c) = ws.project.view.cameras.get(index)
        {
            restore(&mut self.camera, c);
        }
    }

    /// Changes, renames or (with `None`) deletes the project's camera `index`.
    pub fn change_camera(&mut self, index: usize, label: &str, to: Option<SavedCamera>) {
        let Some(ws) = &mut self.ws else { return };
        if index >= ws.project.view.cameras.len() {
            return;
        }
        let done = ws.edit_view(label, |v| match to {
            Some(c) => v.cameras[index] = c,
            None => {
                v.cameras.remove(index);
            }
        });
        if let Err(e) = done {
            self.notify(Level::Error, e);
        }
    }

    /// The project's camera `index` takes the view as it is now.
    pub fn update_camera(&mut self, index: usize) {
        let name = self
            .ws
            .as_ref()
            .and_then(|ws| ws.project.view.cameras.get(index))
            .map(|c| c.name.clone());
        if let Some(name) = name {
            let to = saved(name, &self.camera);
            self.change_camera(index, "Move camera", Some(to));
        }
    }

    pub fn rename_camera(&mut self, index: usize, name: &str) {
        let name = name.trim();
        let Some(ws) = &self.ws else { return };
        let view = &ws.project.view;
        let Some(c) = view.cameras.get(index) else {
            return;
        };
        if name.is_empty() || c.name == name {
            return;
        }
        let to = SavedCamera {
            name: view.free_name(name),
            ..c.clone()
        };
        self.change_camera(index, "Rename camera", Some(to));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat4;

    fn session() -> Session {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws = Some(crate::workspace::Workspace::new_project("fixture:cube", 64).expect("cube"));
        s
    }

    #[test]
    fn cameras_are_kept_with_the_project() {
        let mut s = session();
        s.camera.look(1.0, 0.2);
        s.camera.ortho = true;
        s.save_camera();
        let there = s.camera;
        s.camera.look(-2.0, 0.9);
        s.camera.ortho = false;
        s.camera.set_fov(1.0);
        s.save_camera();
        let names = |s: &Session| -> Vec<String> {
            let ws = s.ws.as_ref().expect("open");
            ws.project
                .view
                .cameras
                .iter()
                .map(|c| c.name.clone())
                .collect()
        };
        assert_eq!(names(&s), ["Camera", "Camera 2"]);
        s.use_camera(0);
        assert_eq!(s.camera, there);
        // Renamed (never to a name another has), moved, deleted; each can be undone.
        s.rename_camera(1, " Close ");
        s.rename_camera(1, "  ");
        s.rename_camera(1, "Camera");
        assert_eq!(names(&s), ["Camera", "Camera 2"]);
        s.undo(false);
        assert_eq!(names(&s), ["Camera", "Close"]);
        s.camera.look(0.5, 0.5);
        s.update_camera(0);
        s.camera.look(0.0, 0.0);
        s.use_camera(0);
        assert_eq!((s.camera.yaw, s.camera.pitch), (0.5, 0.5));
        s.change_camera(0, "Delete camera", None);
        assert_eq!(names(&s), ["Close"]);
        s.undo(false);
        s.undo(false);
        s.use_camera(0);
        assert_eq!(s.camera, there);
        // Out of range: nothing.
        s.use_camera(9);
        s.change_camera(9, "Delete camera", None);
        assert_eq!(names(&s).len(), 2);
    }

    #[test]
    fn a_view_along_an_axis_turns_round_the_second_time() {
        let mut s = session();
        assert_eq!(s.standard_view(), None);
        s.camera_action(Action::ViewFront);
        assert_eq!(s.standard_view(), Some(0));
        s.camera_action(Action::ViewFront);
        assert_eq!(s.standard_view(), Some(1));
        s.camera_action(Action::ViewTop);
        assert_eq!(s.standard_view(), Some(4));
        s.camera_action(Action::ViewTop);
        assert_eq!(s.standard_view(), Some(5));
        s.camera_action(Action::ViewLeft);
        assert_eq!(s.standard_view(), Some(2));
        assert!(!s.camera.ortho);
        s.camera_action(Action::TogglePerspective);
        assert!(s.camera.ortho);
    }

    #[test]
    fn cameras_of_the_meshs_file_are_taken_over() {
        let eye = Vec3::new(3.0, 2.0, 4.0);
        let at = Vec3::new(0.0, 0.5, 0.0);
        let place = glam::camera::rh::view::look_at_mat4(eye, at, Vec3::Y).inverse();
        let c = SceneCamera {
            name: "Shot".into(),
            world_from_camera: place,
            fov_y: 0.6,
            ortho_height: None,
        };
        let kept = imported(&c, at, 1.0).expect("a camera");
        let mut view = OrbitCamera::default();
        restore(&mut view, &kept);
        assert!((view.eye() - eye).length() < 1e-4, "{}", view.eye());
        assert!((view.target - at).length() < 1e-4);
        assert_eq!((view.fov_y, view.ortho), (0.6, false));
        // Without perspective: as high as it was.
        let flat = SceneCamera {
            ortho_height: Some(2.5),
            ..c.clone()
        };
        restore(&mut view, &imported(&flat, at, 1.0).expect("a camera"));
        assert!(view.ortho && (view.view_height(1.0) - 2.5).abs() < 1e-4);
        assert!(view.towards_viewer(at).dot((eye - at).normalize()) > 0.9999);
        // One that is nowhere is left out.
        let lost = SceneCamera {
            world_from_camera: Mat4::ZERO,
            ..c
        };
        assert!(imported(&lost, at, 1.0).is_none());
    }
}
