//! Rounds the pointer's way into a curve.
//!
//! The pointer reports where it is now and then; painted straight from one report to the next, a
//! quick stroke is a chain of corners. The smoother lays a curve through the reports instead
//! (centripetal Catmull-Rom, as paths have) and gives the points along it. What is recorded is
//! the curve: a stroke's own data stays plain samples.
//!
//! The curve between two reports depends on the one after them, so it lags one report behind;
//! when the pointer rests or lets go, it catches up.

use glam::Vec2;

/// How far a curve may leave the straight line before it needs points of its own (points of the
/// screen).
const FLAT: f32 = 0.2;

/// Points along a curve between two reports, at most.
const MAX_POINTS: usize = 256;

#[derive(Debug, Clone, Default)]
pub struct Smoother {
    /// The last reports, newest last: up to three.
    last: Vec<Vec2>,
    /// The way to the newest report has been given already (the pointer rested there).
    caught_up: bool,
}

impl Smoother {
    /// A stroke begins at `at`.
    pub fn start(at: Vec2) -> Self {
        Smoother {
            last: vec![at],
            caught_up: true,
        }
    }

    /// The pointer is at `p` now: appends the points the brush goes through that are certain,
    /// no further apart than `step` where the way bends.
    pub fn push(&mut self, p: Vec2, step: f32, out: &mut Vec<Vec2>) {
        let Some(&newest) = self.last.last() else {
            self.last.push(p);
            out.push(p);
            self.caught_up = true;
            return;
        };
        if newest.distance(p) < 0.01 {
            return;
        }
        if !self.caught_up {
            self.segment(Some(p), step, out);
        }
        self.last.push(p);
        if self.last.len() > 3 {
            self.last.remove(0);
        }
        self.caught_up = false;
    }

    /// The pointer rests or has let go: appends the rest of the way to where it is.
    pub fn catch_up(&mut self, step: f32, out: &mut Vec<Vec2>) {
        if !self.caught_up {
            self.segment(None, step, out);
            self.caught_up = true;
        }
    }

    /// The way from the last report but one to the last, `next` being the one after it.
    fn segment(&self, next: Option<Vec2>, step: f32, out: &mut Vec<Vec2>) {
        let n = self.last.len();
        if n < 2 {
            return;
        }
        let (b, c) = (self.last[n - 2], self.last[n - 1]);
        // Beyond the ends the way is taken to go straight on.
        let a = if n > 2 { self.last[n - 3] } else { b * 2.0 - c };
        let d = next.unwrap_or(c * 2.0 - b);
        let at = |t: f32| cadmium_painting::catmull_rom_2d(a, b, c, d, t);
        let chord = c - b;
        let off = |p: Vec2| (chord.perp_dot(p - b) / chord.length().max(1e-6)).abs();
        let bend = [0.25, 0.5, 0.75]
            .map(|t| off(at(t)))
            .into_iter()
            .fold(0.0, f32::max);
        if bend > FLAT {
            let steps = ((chord.length() / step.max(0.5)).ceil() as usize).clamp(2, MAX_POINTS);
            out.extend((1..steps).map(|k| at(k as f32 / steps as f32)));
        }
        out.push(c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(points: &[Vec2]) -> Vec<Vec2> {
        let mut s = Smoother::start(points[0]);
        let mut out = vec![points[0]];
        for &p in &points[1..] {
            s.push(p, 3.0, &mut out);
        }
        s.catch_up(3.0, &mut out);
        out
    }

    #[test]
    fn corners_become_curves_through_the_same_points() {
        // A quick circle, reported eight times.
        let circle: Vec<Vec2> = (0..=8)
            .map(|i| Vec2::from_angle(i as f32 * std::f32::consts::TAU / 8.0) * 100.0)
            .collect();
        let way = run(&circle);
        for p in &circle {
            assert!(
                way.iter().any(|q| q.distance(*p) < 1e-3),
                "{p} is on the way"
            );
        }
        for pair in way.windows(2) {
            assert!(pair[0].distance(pair[1]) < 4.5, "{} {}", pair[0], pair[1]);
        }
        // Straight lines between the reports come as near as 92.4 to the centre; the curve
        // stays by the circle, but for its two ends, where nothing says how it goes on.
        let nearest = |way: &[Vec2]| way.iter().map(|p| p.length()).fold(f32::MAX, f32::min);
        assert!(nearest(&way) > 95.0, "{}", nearest(&way));
        let place = |p: Vec2| {
            way.iter()
                .position(|q| q.distance(p) < 1e-3)
                .expect("there")
        };
        let inner = &way[place(circle[1])..=place(circle[7])];
        assert!(nearest(inner) > 98.5, "{}", nearest(inner));
    }

    #[test]
    fn straight_ways_stay_as_they_were_reported() {
        let line: Vec<Vec2> = (0..5).map(|i| Vec2::new(i as f32 * 40.0, 7.0)).collect();
        assert_eq!(run(&line), line);
        // One place, however often it is reported, is one point.
        assert_eq!(run(&[Vec2::ONE; 4]), [Vec2::ONE]);
    }

    #[test]
    fn a_resting_pointer_is_caught_up_with_once() {
        let mut s = Smoother::start(Vec2::ZERO);
        let mut out = Vec::new();
        s.push(Vec2::new(30.0, 0.0), 3.0, &mut out);
        assert!(out.is_empty(), "the way there depends on what follows");
        s.catch_up(3.0, &mut out);
        assert_eq!(out, [Vec2::new(30.0, 0.0)]);
        s.catch_up(3.0, &mut out);
        assert_eq!(out.len(), 1);
        // On from there, nothing is painted twice.
        s.push(Vec2::new(30.0, 30.0), 3.0, &mut out);
        s.push(Vec2::new(0.0, 30.0), 3.0, &mut out);
        s.catch_up(3.0, &mut out);
        assert_eq!(
            out.iter()
                .filter(|p| p.distance(Vec2::new(30.0, 0.0)) < 0.1)
                .count(),
            1
        );
        assert_eq!(out.last(), Some(&Vec2::new(0.0, 30.0)));
    }
}
