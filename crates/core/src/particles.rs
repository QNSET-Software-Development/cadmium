//! Particle brushes: paint laid by particles that leave the brush and travel over the surface.
//!
//! While the brush is held, it lets go of particles (a few at a time, every half radius it
//! moves). Each starts somewhere under the brush and then moves over the surface on its own:
//! pulled one way (down a wall like a leak, along the wind), heading off in a direction of
//! its own, wandering as it goes. It paints as it travels, thinner and fainter towards the end
//! of its life.
//!
//! The paths are worked out as the stroke is painted and stored in it as ordinary samples
//! (one segment a particle), so a particle stroke is replayed, saved and undone like any other
//! and never simulated again.

use crate::session::Session;
use crate::tools::StrokeSpec;
use crate::workspace::{Hit, Workspace};
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Steps a particle takes, at most (a bound on the work of one emission).
pub const MAX_STEPS: usize = 240;

/// Particles one emission lets go, at most.
pub const MAX_PARTICLES: u32 = 32;

/// Samples a particle stroke holds, at most: the brush lets no more particles go after that
/// (a stroke is kept whole in the project, and replayed whole).
pub const MAX_SAMPLES: usize = 60_000;

/// How a particle brush's particles behave.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ParticleSettings {
    /// Particles let go at a time.
    pub count: u32,
    /// How far a particle travels, in brush radii.
    pub life: f32,
    /// A particle's size, as a fraction of the brush's.
    pub size: f32,
    /// How strongly particles are pulled along `direction` (gravity, wind): 0 to 1.
    pub pull: f32,
    /// Where the pull points, in the model's space.
    pub direction: [f32; 3],
    /// How much each particle heads off its own way at first: 0 to 1.
    pub spread: f32,
    /// How much particles wander as they go: 0 to 1.
    pub wander: f32,
    /// The fraction of its size a particle has left at the end of its life.
    pub taper: f32,
    /// The fraction of the brush's flow a particle has left at the end of its life.
    pub fade: f32,
}

impl Default for ParticleSettings {
    fn default() -> Self {
        PRESETS[0].1
    }
}

/// The presets, by name: leaks run down, rain falls in short streaks, spread crawls out every
/// way, veins wander far and thin, wind blows sideways.
pub const PRESETS: [(&str, ParticleSettings); 5] = [
    (
        "Leaks",
        ParticleSettings {
            count: 6,
            life: 30.0,
            size: 0.12,
            pull: 1.0,
            direction: [0.0, -1.0, 0.0],
            spread: 0.15,
            wander: 0.25,
            taper: 0.3,
            fade: 0.4,
        },
    ),
    (
        "Rain",
        ParticleSettings {
            count: 10,
            life: 10.0,
            size: 0.08,
            pull: 1.0,
            direction: [0.0, -1.0, 0.0],
            spread: 0.05,
            wander: 0.05,
            taper: 0.6,
            fade: 0.2,
        },
    ),
    (
        "Spread",
        ParticleSettings {
            count: 12,
            life: 8.0,
            size: 0.12,
            pull: 0.0,
            direction: [0.0, -1.0, 0.0],
            spread: 1.0,
            wander: 0.3,
            taper: 0.3,
            fade: 0.3,
        },
    ),
    (
        "Veins",
        ParticleSettings {
            count: 5,
            life: 25.0,
            size: 0.05,
            pull: 0.0,
            direction: [0.0, -1.0, 0.0],
            spread: 1.0,
            wander: 0.9,
            taper: 0.5,
            fade: 0.8,
        },
    ),
    (
        "Wind",
        ParticleSettings {
            count: 12,
            life: 20.0,
            size: 0.06,
            pull: 1.0,
            direction: [1.0, 0.0, 0.0],
            spread: 0.2,
            wander: 0.4,
            taper: 0.5,
            fade: 0.2,
        },
    ),
];

/// The directions the pull can be given in the panel.
pub const DIRECTIONS: [(&str, [f32; 3]); 6] = [
    ("Down", [0.0, -1.0, 0.0]),
    ("Up", [0.0, 1.0, 0.0]),
    ("+X", [1.0, 0.0, 0.0]),
    ("\u{2212}X", [-1.0, 0.0, 0.0]),
    ("+Z", [0.0, 0.0, 1.0]),
    ("\u{2212}Z", [0.0, 0.0, -1.0]),
];

impl ParticleSettings {
    /// The preset `name` (any case), if there is one.
    pub fn preset(name: &str) -> Option<ParticleSettings> {
        PRESETS
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name.trim()))
            .map(|(_, p)| *p)
    }

    /// The name of the preset these settings are, if they are one.
    pub fn preset_name(&self) -> Option<&'static str> {
        PRESETS.iter().find(|(_, p)| p == self).map(|(n, _)| *n)
    }

    /// The settings with every number in its range.
    pub fn sanitized(mut self) -> ParticleSettings {
        let unit = |v: f32, d: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { d };
        self.count = self.count.clamp(1, MAX_PARTICLES);
        self.life = if self.life.is_finite() {
            self.life.clamp(0.5, 60.0)
        } else {
            10.0
        };
        self.size = unit(self.size, 0.1).max(0.01);
        self.pull = unit(self.pull, 1.0);
        self.spread = unit(self.spread, 0.2);
        self.wander = unit(self.wander, 0.2);
        self.taper = unit(self.taper, 0.5);
        self.fade = unit(self.fade, 0.5);
        let d = Vec3::from(self.direction);
        self.direction = if d.is_finite() && d.length() > 1e-6 {
            d.normalize().to_array()
        } else {
            [0.0, -1.0, 0.0]
        };
        self
    }
}

/// The particle tool's state between emissions.
#[derive(Debug, Clone, Copy, Default)]
pub struct ParticleState {
    /// Where the brush last let particles go.
    pub last: Option<Vec3>,
    /// Emissions so far (each has its own random numbers).
    pub emitted: u64,
}

/// Numbers that look random and are the same every time for one seed.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// A unit vector in the plane across `normal`.
    fn tangent(&mut self, normal: Vec3) -> Vec3 {
        let (t, b) = normal.normalize_or(Vec3::Z).any_orthonormal_pair();
        let a = self.next() * std::f32::consts::TAU;
        t * a.cos() + b * a.sin()
    }
}

/// `path` without the places a straight run between its neighbours passes within `tolerance`
/// of (Ramer, Douglas and Peucker's way): a leak running straight down a wall is its two ends.
fn straightened(path: Vec<(Hit, f32)>, tolerance: f32) -> Vec<(Hit, f32)> {
    if path.len() < 3 {
        return path;
    }
    let mut keep = vec![false; path.len()];
    keep[0] = true;
    keep[path.len() - 1] = true;
    let mut spans = vec![(0, path.len() - 1)];
    while let Some((a, b)) = spans.pop() {
        let (from, to) = (path[a].0.position, path[b].0.position);
        let along = to - from;
        let length = along.length_squared();
        let mut worst = (tolerance, None);
        for (i, (hit, _)) in path.iter().enumerate().take(b).skip(a + 1) {
            let d = hit.position - from;
            let t = if length > 0.0 {
                (d.dot(along) / length).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let off = (d - along * t).length();
            if off > worst.0 {
                worst = (off, Some(i));
            }
        }
        if let Some(i) = worst.1 {
            keep[i] = true;
            spans.push((a, i));
            spans.push((i, b));
        }
    }
    path.into_iter()
        .zip(keep)
        .filter_map(|(p, keep)| keep.then_some(p))
        .collect()
}

impl Workspace {
    /// The paths of the particles one emission lets go at `at`, under a brush of `radius`, over
    /// the surface of Texture Set slot `set`: for each particle the places it passes, each
    /// with how far through its life it is there (0 to 1). With `centre`, the first particle
    /// starts at `at` itself. The same `seed` gives the same paths.
    pub fn particle_paths(
        &self,
        set: usize,
        at: &Hit,
        radius: f32,
        settings: &ParticleSettings,
        seed: u64,
        centre: bool,
    ) -> Vec<Vec<(Hit, f32)>> {
        let p = settings.sanitized();
        let pull = Vec3::from(p.direction);
        let travel = p.life * radius;
        let size = radius * p.size;
        let step = (size * 0.8).max(travel / MAX_STEPS as f32).max(1e-6);
        let steps = ((travel / step).ceil() as usize).clamp(1, MAX_STEPS);
        // The pull as far as a surface facing `n` lets it act.
        let along = |n: Vec3| pull - n * pull.dot(n);
        let mut paths = Vec::with_capacity(p.count as usize);
        for i in 0..p.count {
            let mut random = Random(seed ^ (u64::from(i) + 1).wrapping_mul(0xd6e8_feb8_6659_fd93));
            // Somewhere under the brush.
            let start = if centre && i == 0 {
                *at
            } else {
                let offset = random.tangent(at.normal) * radius * random.next().sqrt();
                let found =
                    self.nearest_surface(at.position + offset, at.normal, radius * 2.0, Some(set));
                let Some(found) = found else { continue };
                found
            };
            // Its own way and the pull's. Nothing slows a particle down; the pull speeds it up
            // to one step a step.
            let mut velocity =
                random.tangent(start.normal) * p.spread + along(start.normal) * p.pull;
            // The way it is wandering just now: it turns a little every step, so the particle
            // meanders rather than shakes.
            let mut drift = random.tangent(start.normal);
            let mut here = start;
            let mut path = vec![(start, 0.0)];
            for k in 1..=steps {
                let n = here.normal;
                if p.pull * n.dot(pull) > 0.6 {
                    // Pulled off the surface (a drop under a ledge): it is gone.
                    break;
                }
                drift = (drift - n * drift.dot(n) + random.tangent(n) * 0.5).normalize_or_zero();
                velocity -= n * velocity.dot(n);
                let speed = velocity.length();
                velocity += along(n) * p.pull * 0.35 + drift * p.wander * 0.3 * speed;
                velocity = velocity.clamp_length_max(1.0);
                if velocity.length() < 0.05 {
                    // It has come to rest (pulled straight into a floor, say).
                    break;
                }
                // Where it gets to: looked for a little under the surface first (over an edge
                // that finds the face beyond it, not the edge again), then a little above it
                // (in a corner that finds the face standing in its way). The surface found
                // lies under or over the place asked for; where it lies beside it instead, it
                // has ended there (the border of an open mesh) or turned (a corner).
                let advance = |lift: f32| {
                    let to = here.position + velocity * step + n * step * lift;
                    let next = self.nearest_surface(to, n, step * 3.0, Some(set))?;
                    let moved = next.position.distance(here.position) >= step * 0.02;
                    let off = to - next.position;
                    let face = self.surface.face_normal(next.triangle);
                    let beside = (off - face * off.dot(face)).length();
                    moved.then_some((next, beside <= step * 0.3))
                };
                let under = advance(-0.5);
                let next = match under {
                    Some((next, true)) => Some(next),
                    _ => advance(0.5).filter(|(_, on)| *on).map(|(next, _)| next),
                };
                let Some(next) = next else {
                    // The surface ends here: as far as its border (unless it is there
                    // already, and would only slide along it), and no further.
                    if let Some((border, _)) = under
                        && border.position.distance(here.position) >= velocity.length() * step * 0.3
                    {
                        path.push((border, k as f32 / steps as f32));
                    }
                    break;
                };
                here = next;
                path.push((here, k as f32 / steps as f32));
            }
            paths.push(straightened(path, size * 0.1));
        }
        paths
    }

    /// Lets go of one emission of particles at `at` into the stroke being painted (see
    /// [`Workspace::particle_paths`]): each particle a segment of the stroke, thinner and
    /// fainter along its life. `first` is the emission the stroke began with: its first
    /// particle carries on from the stroke's own first sample.
    pub fn emit_particles(
        &mut self,
        at: &Hit,
        radius: f32,
        settings: &ParticleSettings,
        seed: u64,
        first: bool,
    ) {
        let Some(set) = at.set else { return };
        if self.live_samples().0 >= MAX_SAMPLES {
            return;
        }
        let p = settings.sanitized();
        let paths = self.particle_paths(set, at, radius, &p, seed, first);
        let size = radius * p.size;
        for (k, path) in paths.iter().enumerate() {
            for (j, (hit, life)) in path.iter().enumerate() {
                if first && k == 0 && j == 0 {
                    continue;
                }
                let flow = 1.0 + (p.fade - 1.0) * life;
                let radius = size * (1.0 + (p.taper - 1.0) * life);
                self.continue_stroke_as(hit, flow, Some(radius.max(size * 0.02)), j == 0);
            }
        }
    }
}

impl Session {
    /// The stroke a particle brush begins at `hit`: its own size is a particle's, a fraction
    /// of the brush's there (a brush sized on screen has there the size it is seen with).
    pub fn particle_spec(&self, mut spec: StrokeSpec, hit: &Hit) -> StrokeSpec {
        spec.brush.radius =
            self.brush_radius_at(hit.position) * self.settings.paint.particles.sanitized().size;
        spec
    }

    /// The particle brush lets particles go at `hit` (see [`Workspace::emit_particles`]).
    pub fn emit_particles(&mut self, hit: &Hit, first: bool) {
        let radius = self.brush_radius_at(hit.position);
        let settings = self.settings.paint.particles;
        let Some(ws) = &mut self.ws else { return };
        let seed = ws
            .project
            .next_id
            .wrapping_mul(0x2545_f491_4f6c_dd1d)
            .wrapping_add(self.particles.emitted);
        ws.emit_particles(hit, radius, &settings, seed, first);
        self.particles.last = Some(hit.position);
        self.particles.emitted += 1;
    }

    /// The brush has moved to `hit` with the particle tool held: particles are let go again
    /// every half radius it travels.
    pub fn move_particles(&mut self, hit: &Hit) {
        let radius = self.brush_radius_at(hit.position);
        let due = self
            .particles
            .last
            .is_none_or(|last| last.distance(hit.position) >= radius * 0.5);
        if due {
            self.emit_particles(hit, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::ToolKind;
    use cadmium_material::Channel;
    use std::sync::Arc;

    fn workspace(fixture: &str) -> Workspace {
        Workspace::new_project(fixture, 128).expect("workspace")
    }

    /// The split-seam plane: a wall at z = 0, x from -1 to 1, y (up) from 0 to 1.
    fn wall() -> Workspace {
        workspace("fixture:split_seam_plane")
    }

    fn on_wall(ws: &Workspace, x: f32, y: f32) -> Hit {
        ws.pick(Vec3::new(x, y, 5.0), -Vec3::Z)
            .expect("on the wall")
    }

    fn positions(paths: &[Vec<(Hit, f32)>]) -> Vec<Vec<Vec3>> {
        paths
            .iter()
            .map(|p| p.iter().map(|(h, _)| h.position).collect())
            .collect()
    }

    #[test]
    fn settings_stay_in_their_ranges_and_presets_are_found_by_name() {
        assert_eq!(ParticleSettings::default().preset_name(), Some("Leaks"));
        for (name, preset) in PRESETS {
            assert_eq!(ParticleSettings::preset(&name.to_uppercase()), Some(preset));
            // A preset is within the ranges as it is.
            assert_eq!(preset.sanitized(), preset, "{name}");
        }
        assert_eq!(ParticleSettings::preset("lava"), None);
        let wild = ParticleSettings {
            count: 9000,
            life: f32::NAN,
            size: -1.0,
            pull: 7.0,
            direction: [0.0, 0.0, 0.0],
            spread: f32::INFINITY,
            wander: -0.5,
            taper: 2.0,
            fade: f32::NAN,
        }
        .sanitized();
        assert_eq!(wild.count, MAX_PARTICLES);
        assert_eq!((wild.life, wild.size, wild.pull), (10.0, 0.01, 1.0));
        assert_eq!(
            (wild.spread, wild.wander, wild.taper, wild.fade),
            (0.2, 0.0, 1.0, 0.5)
        );
        assert_eq!(wild.direction, [0.0, -1.0, 0.0]);
        assert!(wild.preset_name().is_none());
        // What a project or a settings file from before particles has: the first preset.
        let old: ParticleSettings = serde_json::from_str("{}").expect("defaults");
        assert_eq!(old, PRESETS[0].1);
    }

    #[test]
    fn one_seed_gives_the_same_paths_and_another_seed_others() {
        let ws = wall();
        let at = on_wall(&ws, 0.3, 0.9);
        let leaks = PRESETS[0].1;
        let a = positions(&ws.particle_paths(0, &at, 0.05, &leaks, 11, false));
        let b = positions(&ws.particle_paths(0, &at, 0.05, &leaks, 11, false));
        let c = positions(&ws.particle_paths(0, &at, 0.05, &leaks, 12, false));
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.len(), leaks.count as usize);
        // With `centre` the first particle starts where the brush is, the others as before.
        let d = positions(&ws.particle_paths(0, &at, 0.05, &leaks, 11, true));
        assert_eq!(d[0][0], at.position);
        assert_ne!(a[0][0], at.position);
        assert_eq!(a[1..], d[1..]);
    }

    #[test]
    fn leaks_run_down_a_wall_and_stay_on_it() {
        let ws = wall();
        let at = on_wall(&ws, 0.3, 0.9);
        let radius = 0.05;
        let paths = ws.particle_paths(0, &at, radius, &PRESETS[0].1, 3, false);
        assert_eq!(paths.len(), 6);
        for path in &paths {
            let (first, last) = (path[0].0.position, path[path.len() - 1].0.position);
            // They start under the brush and end far below it (the wall ends at y = 0).
            assert!(first.distance(at.position) <= radius * 1.0001, "{first}");
            assert!(last.y < 0.1, "{last}");
            assert!(
                (last.x - first.x).abs() < 0.3 * (first.y - last.y),
                "{first} {last}"
            );
            assert!(path.len() <= MAX_STEPS + 1);
            for pair in path.windows(2) {
                let ((a, life_a), (b, life_b)) = (pair[0], pair[1]);
                // Down all the way, on the wall, older at every place.
                assert!(b.position.y < a.position.y);
                assert!(b.position.z.abs() < 1e-6 && b.normal.z > 0.99);
                assert!(life_b > life_a && life_b <= 1.0);
            }
            // A run this straight is told in few places.
            assert!(path.len() < 80, "{}", path.len());
        }
        // Rain is the same, shorter: it stops a third of the way down.
        for path in &ws.particle_paths(0, &at, radius, &PRESETS[1].1, 3, false) {
            let (first, last) = (path[0].0.position, path[path.len() - 1].0.position);
            let fall = first.y - last.y;
            assert!((0.3..=0.505).contains(&fall), "{fall}");
            assert!((path[path.len() - 1].1 - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn particles_spread_every_way_or_rest_or_are_pulled_off() {
        let ws = wall();
        let at = on_wall(&ws, 0.0, 0.5);
        let spread = PRESETS[2].1;
        let paths = ws.particle_paths(0, &at, 0.03, &spread, 5, false);
        let mut quadrants = [false; 4];
        for path in &paths {
            let way = path[path.len() - 1].0.position - path[0].0.position;
            assert!(way.length() > 0.03 * 3.0, "{way}");
            quadrants[usize::from(way.x > 0.0) + 2 * usize::from(way.y > 0.0)] = true;
        }
        assert!(
            quadrants.iter().filter(|q| **q).count() >= 3,
            "{quadrants:?}"
        );
        // Neither pulled nor sent off: they stay where they began.
        let still = ParticleSettings {
            pull: 0.0,
            spread: 0.0,
            ..spread
        };
        let paths = ws.particle_paths(0, &at, 0.03, &still, 5, false);
        assert!(paths.len() == 12 && paths.iter().all(|p| p.len() == 1));
        // Pulled straight into the surface (a floor under gravity): at rest. Pulled straight
        // off it (a ceiling): gone.
        for direction in [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]] {
            let pulled = ParticleSettings {
                pull: 1.0,
                direction,
                ..still
            };
            let paths = ws.particle_paths(0, &at, 0.03, &pulled, 5, false);
            assert!(paths.iter().all(|p| p.len() == 1), "{direction:?}");
        }
    }

    #[test]
    fn particles_go_over_edges_round_corners_and_drop_off_underneath() {
        // The step block: from its top (y = 1, x from -1 to 0) over the edge, down the inner
        // wall (x = 0), along the step (y = 0, x from 0 to 1), over its edge, down the side
        // (x = 1) and off at the bottom (y = -1).
        let ws = workspace("fixture:step_block");
        let at = ws
            .pick(Vec3::new(-0.3, 5.0, 0.1), -Vec3::Y)
            .expect("on the top");
        let settings = ParticleSettings {
            count: 1,
            life: 45.0,
            size: 0.1,
            pull: 1.0,
            direction: [0.3, -1.0, 0.0],
            spread: 0.0,
            wander: 0.0,
            taper: 0.5,
            fade: 0.5,
        };
        let radius = 0.1;
        let paths = ws.particle_paths(0, &at, radius, &settings, 1, true);
        let path: Vec<Vec3> = paths[0].iter().map(|(h, _)| h.position).collect();
        let near = |x: f32, y: f32| {
            path.iter()
                .position(|p| (p.x - x).abs() < 0.06 && (p.y - y).abs() < 0.06)
        };
        let corners = [
            near(0.0, 1.0),
            near(0.0, 0.0),
            near(1.0, 0.0),
            near(1.0, -1.0),
        ];
        assert!(corners.iter().all(Option::is_some), "{corners:?} {path:?}");
        assert!(corners.windows(2).all(|w| w[0] < w[1]), "{corners:?}");
        // It never leaves the surface, nor its plane (nothing sends it sideways).
        for p in &path {
            let on = ws
                .nearest_surface(*p, Vec3::ZERO, 0.01, Some(0))
                .expect("on the block");
            assert!(
                on.position.distance(*p) < 1e-5 && (p.z - 0.1).abs() < 1e-4,
                "{p}"
            );
        }
        // Under the block it is gone: nothing is on the bottom face.
        let last = path[path.len() - 1];
        assert!(last.y < -0.9 && last.x > 0.9, "{last}");
        assert!(
            paths[0][paths[0].len() - 1].1 < 1.0,
            "it ended before its life did"
        );
    }

    #[test]
    fn a_particle_stroke_is_one_stroke_and_one_undo_step() {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        s.ws = Some(wall());
        s.set_tool(ToolKind::Particles);
        s.settings.paint.base_color = [1.0, 0.0, 0.0];
        s.settings.paint.size = 0.03;
        let red = |s: &Session| -> Vec<f32> {
            let ws = s.ws.as_ref().expect("ws");
            ws.evaluators[0]
                .composite(&ws.project.texture_sets[0], Channel::BaseColor)
                .iter()
                .map(|c| c.x - c.y)
                .collect()
        };
        let before = red(&s);
        let at = on_wall(s.ws.as_ref().expect("ws"), 0.3, 0.9);
        let radius = s.brush_radius_at(at.position);
        assert_eq!(s.settings.paint.particles.preset_name(), Some("Leaks"));
        // (Leaks short enough to end on the wall, and wide enough for its 128 texels.)
        s.settings.paint.particles.life = 6.0;
        s.settings.paint.particles.size = 0.5;
        let leaks = s.settings.paint.particles;
        // The brush goes down, moves a hair (nothing new), then a radius along (more).
        let spec = s
            .stroke_spec(ToolKind::Particles, None, None, 1.0)
            .expect("a stroke");
        let spec = s.particle_spec(spec, &at);
        assert!((spec.brush.radius - radius * leaks.size).abs() < 1e-7);
        assert!(spec.brush.pressure_flow && !spec.brush.pressure_size);
        s.ws.as_mut()
            .expect("ws")
            .begin_stroke_with(&at, spec)
            .expect("begun");
        s.particles = Default::default();
        s.emit_particles(&at, true);
        let count = |s: &Session| s.ws.as_ref().expect("ws").live_samples();
        let (samples, segments) = count(&s);
        assert_eq!(segments, 6);
        let ws = s.ws.as_ref().expect("ws");
        let hair = on_wall(ws, 0.3 + radius * 0.3, 0.9);
        let along = on_wall(ws, 0.3 + radius, 0.9);
        s.move_particles(&hair);
        assert_eq!(count(&s), (samples, segments));
        s.move_particles(&along);
        assert_eq!(count(&s).1, 12);
        assert_eq!(s.particles.emitted, 2);
        s.ws.as_mut().expect("ws").end_stroke();

        let ws = s.ws.as_mut().expect("ws");
        let strokes = ws.target_strokes().expect("a paint layer").2.to_vec();
        assert_eq!(strokes.len(), 1);
        let stroke = &strokes[0];
        assert_eq!(
            stroke.samples.iter().filter(|x| x.segment_start).count(),
            11
        );
        let size = radius * leaks.size;
        // Every particle thins and fades along its life, from the brush's own size and flow
        // to the share of them the settings leave it.
        let mut low = (f32::MAX, f32::MAX);
        for sample in &stroke.samples[1..] {
            let r = sample.radius.expect("a size of its own");
            assert!(r <= size * 1.0001 && r >= size * leaks.taper * 0.999, "{r}");
            assert!(sample.pressure <= 1.0 && sample.pressure >= leaks.fade - 1e-4);
            low = (low.0.min(r / size), low.1.min(sample.pressure));
        }
        assert!(
            low.0 < leaks.taper + 0.2 && low.1 < leaks.fade + 0.2,
            "{low:?}"
        );
        // Paint where no brush has been: far below it, along a leak.
        let painted = red(&s);
        let ws = s.ws.as_mut().expect("ws");
        let far = stroke
            .samples
            .iter()
            .find(|x| x.position.y < 0.75 && x.radius.is_some_and(|r| r > size * 0.5))
            .expect("a leak that got that far");
        let far = on_wall(ws, far.position.x, far.position.y);
        let (_, tx, ty) = ws.hit_texel(&far).expect("a texel");
        assert!(painted[(ty * 128 + tx) as usize] > 0.3);
        assert_ne!(before, painted);
        // One step back, and one forward again.
        assert_eq!(ws.history.undo_label(), Some("Paint stroke"));
        ws.undo();
        assert!(ws.target_strokes().expect("layer").2.is_empty());
        assert_eq!(red(&s), before);
        s.ws.as_mut().expect("ws").redo();
        assert_eq!(red(&s), painted);
    }
}
