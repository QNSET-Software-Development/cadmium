//! Handles in the 3D view for where a picture is projected from: arrows move it along its axes,
//! the middle moves it across the view, rings turn it, and the square sizes it. Every drag is one
//! undo step, worked out from where it began, so that nothing adds up on the way.
//!
//! A decal (a flat picture laid once) slides over the surface by its middle. A picture stretched over
//! a grid has the grid's points instead of arrows: each can be put anywhere on the model.

use crate::pictures::PictureOf;
use crate::session::Session;
use cadmium_painting::{Repeat, TEXTURE_SIZE, TexturePlacement, TextureProjection, WarpGrid};
use glam::{Quat, Vec2, Vec3};

/// Length of the arrows and radius of the rings (points of the screen).
const ARROW: f32 = 84.0;
const RING: f32 = 66.0;
/// How near the pointer has to be to a handle to hold it.
const REACH: f32 = 7.0;
/// Lines a ring is drawn with.
const RING_LINES: usize = 48;
/// Turning snaps to this with Ctrl held (degrees).
const SNAP: f32 = 15.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Handle {
    /// Along the projection's x, y or z.
    Move(usize),
    /// Across the view.
    Middle,
    /// About its x, y or z.
    Turn(usize),
    Size,
    /// A point of the grid.
    Point(usize),
}

/// A handle as it is on screen: a line of points (one, for the middle and the square), each with
/// whether it is on the near side.
#[derive(Debug, Clone, PartialEq)]
pub struct HandleShape {
    pub handle: Handle,
    pub points: Vec<(Vec2, bool)>,
}

/// The handles of the selected picture as they are on screen.
#[derive(Debug, Clone, PartialEq)]
pub struct Gizmo {
    pub shapes: Vec<HandleShape>,
    pub center: Vec2,
    /// The edge of one repeat of a flat picture.
    pub outline: Vec<Vec2>,
    /// The lines of a grid, each point with whether it is on the near side.
    pub lines: Vec<Vec<(Vec2, bool)>>,
}

/// A handle being dragged.
#[derive(Debug, Clone, PartialEq)]
pub struct GizmoDrag {
    pub handle: Handle,
    pub of: PictureOf,
    /// The pointer and the placement when it was taken.
    from: Vec2,
    before: TexturePlacement,
    grid: Option<Box<WarpGrid>>,
}

impl Session {
    /// The placement that has handles now, and where it is in the world.
    fn handled(&self) -> Option<(PictureOf, TexturePlacement, Vec3, f32)> {
        if !self.settings.picture_handles {
            return None;
        }
        let of = self.selected_picture()?;
        let p = self.placement(of)?;
        if p.projection == TextureProjection::Uv {
            return None;
        }
        let (lo, hi) = self.ws.as_ref()?.surface.bounds();
        Some((of, p, p.center_in(lo, hi), (hi - lo).length().max(1e-6)))
    }

    /// World units to a point of the screen at `at`.
    fn world_per_point(&self, at: Vec3) -> Option<f32> {
        let r = self.viewport_rect;
        if r.height() < 1.0 {
            return None;
        }
        if self.camera.ortho {
            return Some(self.camera.view_height(r.width() / r.height()) / r.height());
        }
        let eye = self.camera.eye();
        let forward = (self.camera.target - eye).normalize_or(-Vec3::Z);
        let depth = (at - eye).dot(forward);
        let fov = self.camera.fov_y_for(r.width() / r.height());
        (depth > 1e-6).then(|| 2.0 * depth * (fov * 0.5).tan() / r.height())
    }

    /// The handles of the selected picture, when it is projected and in view.
    pub fn gizmo(&self) -> Option<Gizmo> {
        let (of, p, center, model) = self.handled()?;
        let height = self.ws.as_ref()?.picture_height(of);
        let unit = self.world_per_point(center)?;
        let middle = self.world_to_screen(center)?;
        let turn = p.turn();
        // (A ring that faces the viewer is near all round.)
        let towards = self.camera.towards_viewer(center);
        let near = |at: Vec3| (at - center).dot(towards) >= -0.05 * RING * unit;
        let axes = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| turn * a);
        let mut shapes = Vec::new();
        let grid = self.shown_grid();
        for (k, a) in axes.into_iter().enumerate() {
            // (A grid is only turned on the surface.)
            if grid.is_some() && k != 2 {
                continue;
            }
            let (u, v) = (axes[(k + 1) % 3], axes[(k + 2) % 3]);
            let ring = (0..=RING_LINES)
                .filter_map(|i| {
                    let t = i as f32 / RING_LINES as f32 * std::f32::consts::TAU;
                    let at = center + (u * t.cos() + v * t.sin()) * RING * unit;
                    Some((self.world_to_screen(at)?, near(at)))
                })
                .collect();
            shapes.push(HandleShape {
                handle: Handle::Turn(k),
                points: ring,
            });
            if grid.is_none()
                && let Some(tip) = self.world_to_screen(center + a * ARROW * unit)
            {
                shapes.push(HandleShape {
                    handle: Handle::Move(k),
                    points: vec![(middle, true), (tip, true)],
                });
            }
        }
        let mut lines = Vec::new();
        if let (Some(grid), Some(ws)) = (&grid, &self.ws) {
            let ground = ws.ground();
            let seen = |at: Vec3, normal: Vec3| {
                let near = self.camera.towards_viewer(at).dot(normal) > 0.0;
                Some((self.world_to_screen(at)?, near))
            };
            for (n, along) in [(grid.rows, true), (grid.columns, false)] {
                let steps = 6 * if along { grid.columns } else { grid.rows };
                for line in 0..=n {
                    let fixed = line as f32 / n as f32;
                    lines.push(
                        (0..=steps)
                            .filter_map(|k| {
                                let t = k as f32 / steps as f32;
                                let (s, t) = if along { (t, fixed) } else { (fixed, t) };
                                let (at, normal) = grid.sheet(&ground, s, t);
                                seen(at, normal)
                            })
                            .collect(),
                    );
                }
            }
            for k in 0..grid.points.len() {
                if let Some(at) = grid.point(k, &ground).and_then(|(p, n)| seen(p, n))
                    && at.1
                {
                    shapes.push(HandleShape {
                        handle: Handle::Point(k),
                        points: vec![at],
                    });
                }
            }
        }
        shapes.push(HandleShape {
            handle: Handle::Size,
            points: vec![(middle + Vec2::new(ARROW, -ARROW) * 0.8, true)],
        });
        shapes.push(HandleShape {
            handle: Handle::Middle,
            points: vec![(middle, true)],
        });
        let outline = if p.projection == TextureProjection::Planar {
            let spin = Quat::from_rotation_z(p.rotation_deg.to_radians());
            let half = 0.5 * p.size * model;
            [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
                .iter()
                .filter_map(|[x, y]| {
                    let corner =
                        turn * (spin * Vec3::new(x * half, y * half * height * p.stretch, 0.0));
                    self.world_to_screen(center + corner)
                })
                .collect()
        } else {
            Vec::new()
        };
        Some(Gizmo {
            shapes,
            lines,
            center: middle,
            outline: if outline.len() == 4 {
                outline
            } else {
                Vec::new()
            },
        })
    }

    /// The grid whose points can be moved now.
    fn shown_grid(&self) -> Option<Box<WarpGrid>> {
        let (placement, grid) = self.laid(self.selected_picture()?)?;
        grid.filter(|_| placement.projection == TextureProjection::Warp)
    }

    /// The handle under screen position `pos`.
    pub fn handle_at(&self, pos: Vec2) -> Option<Handle> {
        let gizmo = self.gizmo()?;
        // (The last drawn is on top: the middle, the square, then arrows and rings.)
        let mut best: Option<(f32, Handle)> = None;
        for shape in gizmo.shapes.iter().rev() {
            let far = match shape.points.as_slice() {
                [(only, _)] => (only.distance(pos) - 3.0).max(0.0),
                points => points
                    .windows(2)
                    .filter(|w| w[0].1 || w[1].1)
                    .map(|w| to_segment(pos, w[0].0, w[1].0))
                    .fold(f32::MAX, f32::min),
            };
            if far <= REACH && best.is_none_or(|(b, _)| far + 1.0 < b) {
                best = Some((far, shape.handle));
            }
        }
        best.map(|(_, h)| h)
    }

    /// Takes hold of the handle under `pos`; returns whether there is one.
    pub fn grab_handle(&mut self, pos: Vec2) -> bool {
        let (Some(handle), Some((of, before, ..))) = (self.handle_at(pos), self.handled()) else {
            return false;
        };
        self.gizmo_drag = Some(GizmoDrag {
            handle,
            of,
            from: pos,
            before,
            grid: self.shown_grid(),
        });
        true
    }

    /// The pointer dragging a handle is at `pos` (`snap`: turning in steps).
    pub fn drag_handle(&mut self, pos: Vec2, snap: bool) {
        let Some(drag) = self.gizmo_drag.clone() else {
            return;
        };
        let Some((lo, hi)) = self.ws.as_ref().map(|ws| ws.surface.bounds()) else {
            return;
        };
        let model = (hi - lo).length().max(1e-6);
        let before = drag.before;
        let center = before.center_in(lo, hi);
        let (Some(unit), Some(middle)) =
            (self.world_per_point(center), self.world_to_screen(center))
        else {
            return;
        };
        let turn = before.turn();
        let axis = |k: usize| turn * [Vec3::X, Vec3::Y, Vec3::Z][k];
        let view = self.camera.view();
        let mut after = before;
        let moved = |by: Vec3| {
            let c = Vec3::from(before.center) + by / model;
            c.clamp(Vec3::splat(-100.0), Vec3::splat(100.0)).to_array()
        };
        // Where on the model the pointer is, for what slides over it.
        let slides = drag.grid.is_some()
            || (before.projection == TextureProjection::Planar && before.repeat == Repeat::Once);
        let under = slides.then(|| self.pick_at(pos)).flatten();
        match drag.handle {
            Handle::Point(k) => {
                let Some(mut grid) = drag.grid else { return };
                self.edit_laid(drag.of, "Move grid point", true, |(_, warp), ground| {
                    let Some((at, normal)) = grid.point(k, ground) else {
                        return;
                    };
                    match under {
                        Some(hit) => grid.set_point(k, ground, hit.position, hit.normal),
                        None => {
                            // Off the model it goes across the view.
                            let view = glam::Quat::from_mat4(&view).conjugate();
                            let d = (pos - drag.from) * unit;
                            let to = at + view * Vec3::new(d.x, -d.y, 0.0);
                            grid.set_point(k, ground, to, normal);
                        }
                    }
                    *warp = Some(grid);
                });
                return;
            }
            Handle::Size if drag.grid.is_some() => {
                let grown = pos.distance(middle) / drag.from.distance(middle).max(1.0);
                let size = drag.grid.map_or([0.1; 2], |g| g.size);
                self.edit_grid(drag.of, "Scale image", true, |g| {
                    g.size = size.map(|s| (s * grown).clamp(1e-3, 10.0));
                });
                return;
            }
            Handle::Middle if let Some(hit) = under => {
                after.center = ((hit.position - (lo + hi) * 0.5) / model).to_array();
                let half = 0.5 * model * drag.grid.as_ref().map_or(before.size, |g| g.size[0]);
                let normal = self
                    .ws
                    .as_ref()
                    .map_or(hit.normal, |ws| ws.facing(hit.position, hit.normal, half));
                after.set_turn(Quat::from_rotation_arc(axis(2), normal) * turn);
            }
            Handle::Move(k) => {
                // Along the arrow as it is on screen.
                let length = ARROW * unit;
                let Some(tip) = self.world_to_screen(center + axis(k) * length) else {
                    return;
                };
                let arrow = tip - middle;
                let share = (pos - drag.from).dot(arrow) / arrow.length_squared().max(16.0);
                after.center = moved(axis(k) * length * share);
            }
            Handle::Middle => {
                let view = glam::Quat::from_mat4(&self.camera.view()).conjugate();
                let d = (pos - drag.from) * unit;
                after.center = moved(view * Vec3::new(d.x, -d.y, 0.0));
            }
            Handle::Turn(k) => {
                let (a, b) = (drag.from - middle, pos - middle);
                if a.length() < 1.0 || b.length() < 1.0 {
                    return;
                }
                // Counter-clockwise on screen is a positive turn about an axis towards the eye.
                let towards = axis(k).dot(self.camera.towards_viewer(center)) >= 0.0;
                let mut angle = -a.angle_to(b);
                if snap {
                    let step = SNAP.to_radians();
                    angle = (angle / step).round() * step;
                }
                let angle = if towards { angle } else { -angle };
                after.set_turn(Quat::from_axis_angle(axis(k), angle) * turn);
            }
            Handle::Size => {
                let grown = pos.distance(middle) / drag.from.distance(middle).max(1.0);
                after.size = (before.size * grown).clamp(TEXTURE_SIZE.0, TEXTURE_SIZE.1);
            }
        }
        let label = match drag.handle {
            Handle::Move(_) | Handle::Middle => "Move image",
            Handle::Turn(_) => "Rotate image",
            Handle::Size | Handle::Point(_) => "Scale image",
        };
        self.edit_placement(drag.of, label, true, |p| *p = after);
    }

    /// Lets go of the handle.
    pub fn drop_handle(&mut self) {
        if self.gizmo_drag.take().is_some() {
            self.seal_edit();
        }
    }
}

fn to_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::Workspace;
    use cadmium_material::Channel;
    use cadmium_painting::{BuiltinAlpha, TextureSource};
    use std::sync::Arc;

    /// A cube with a fill whose roughness is a picture projected flat, seen from the front.
    fn session() -> Session {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        let mut ws = Workspace::new_project("fixture:cube", 64).expect("workspace");
        ws.add_layer(true).expect("a fill");
        let layer = ws.active_layer.expect("selected");
        let source = TextureSource::Builtin(BuiltinAlpha::Canvas);
        let texture = crate::pictures::texture_for(Channel::Roughness, source);
        ws.set_fill_texture(layer, Channel::Roughness, Some(texture))
            .expect("a picture");
        ws.edit_fill_textures(layer, "Flat", false, |t| {
            t.placement.projection = TextureProjection::Planar;
        })
        .expect("flat");
        s.ws = Some(ws);
        s.viewport_rect = crate::geometry::Rect {
            min: Vec2::ZERO,
            max: Vec2::new(800.0, 600.0),
        };
        (s.camera.yaw, s.camera.pitch) = (0.0, 0.0);
        s.camera.target = Vec3::ZERO;
        s
    }

    fn placed(s: &Session) -> TexturePlacement {
        s.placement(PictureOf::Fill).expect("a picture")
    }

    fn drag(s: &mut Session, from: Vec2, to: Vec2, snap: bool) {
        assert!(s.grab_handle(from), "nothing to hold at {from}");
        s.drag_handle(from.lerp(to, 0.4), snap);
        s.drag_handle(to, snap);
        s.drop_handle();
    }

    #[test]
    fn handles_move_turn_and_size_a_picture() {
        let mut s = session();
        let middle = Vec2::new(400.0, 300.0);
        let g = s.gizmo().expect("handles");
        assert!(g.center.distance(middle) < 0.01, "{}", g.center);
        assert_eq!((g.shapes.len(), g.outline.len()), (8, 4));
        // Its x is to the right, its y up.
        let tip = middle + Vec2::new(ARROW, 0.0);
        assert_eq!(s.handle_at(tip), Some(Handle::Move(0)));
        assert_eq!(s.handle_at(middle), Some(Handle::Middle));
        assert_eq!(s.handle_at(Vec2::new(20.0, 20.0)), None);
        drag(&mut s, tip, tip + Vec2::new(40.0, 25.0), false);
        let c = placed(&s).center;
        assert!(
            c[0] > 0.01 && c[1].abs() < 1e-4 && c[2].abs() < 1e-4,
            "{c:?}"
        );
        // The arrow is now where the pointer left it.
        let g = s.gizmo().expect("handles");
        assert!((g.center.x - 440.0).abs() < 1.0, "{}", g.center);
        // Across the view.
        let from = g.center;
        drag(&mut s, from, middle + Vec2::new(0.0, -50.0), false);
        let g = s.gizmo().expect("handles");
        assert!(g.center.distance(middle - Vec2::new(0.0, 50.0)) < 1.0);
        let from = g.center;
        drag(&mut s, from, middle, false);

        // About z, which faces the viewer: a quarter turn counter-clockwise.
        let at = |deg: f32| {
            let a = deg.to_radians();
            middle + Vec2::new(a.cos(), -a.sin()) * RING
        };
        assert_eq!(s.handle_at(at(30.0)), Some(Handle::Turn(2)));
        drag(&mut s, at(30.0), at(118.0), true);
        let q = placed(&s).turn();
        assert!((q * Vec3::X).distance(Vec3::Y) < 1e-3, "{}", q * Vec3::X);
        // Twice the distance from the middle, twice the size.
        let square = middle + Vec2::new(ARROW, -ARROW) * 0.8;
        let before = placed(&s).size;
        drag(&mut s, square, middle + (square - middle) * 2.0, false);
        assert!((placed(&s).size / before - 2.0).abs() < 0.01);

        // Each drag was one step.
        let ws = s.ws.as_mut().expect("ws");
        for label in ["Scale image", "Rotate image", "Move image"] {
            assert_eq!(ws.undo().as_deref(), Some(label));
        }
        assert!((placed(&s).turn() * Vec3::X).distance(Vec3::X) < 1e-4);
        // None for a picture by UVs, or when they are switched off.
        s.edit_placement(PictureOf::Fill, "x", false, |p| {
            p.projection = TextureProjection::Uv;
        });
        assert!(s.gizmo().is_none());
        s.edit_placement(PictureOf::Fill, "x", false, |p| {
            p.projection = TextureProjection::Triplanar;
        });
        assert!(s.gizmo().is_some_and(|g| g.outline.is_empty()));
        s.settings.picture_handles = false;
        assert!(s.gizmo().is_none() && !s.grab_handle(middle));
    }

    #[test]
    fn a_picture_is_placed_as_the_view_sees_the_model() {
        let mut s = session();
        // From the right, and a little nearer than the whole model.
        s.camera.yaw = std::f32::consts::FRAC_PI_2;
        s.place_picture_from_view(PictureOf::Fill);
        let p = placed(&s);
        assert_eq!(p.projection, TextureProjection::Planar);
        let q = p.turn();
        assert!(
            (q * Vec3::Z).distance(Vec3::X) < 1e-3,
            "it faces the viewer"
        );
        assert!((q * Vec3::Y).distance(Vec3::Y) < 1e-3, "upright");
        // Its middle is on the face looked at.
        let (lo, hi) = s.ws.as_ref().expect("ws").surface.bounds();
        assert!(p.center_in(lo, hi).distance(Vec3::new(0.5, 0.0, 0.0)) < 1e-3);
        assert!(p.size > 0.05 && p.size < 2.0, "{}", p.size);
    }
}
