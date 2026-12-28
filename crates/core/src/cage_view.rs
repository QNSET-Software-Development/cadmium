//! The cage of a bake as it is seen in the 3D view: where rays start, for the active Texture Set's
//! settings. It is worked out in the background.

use crate::session::{Level, Session};
use crate::workspace::BakeJob;
use cadmium_document::BakeSettings;
use glam::Vec3;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// What a cage follows from: the model (its generation), the Texture Set, and the settings.
type Key = (u64, usize, String);

type Made = Option<(Key, Result<Vec<Vec3>, String>)>;

#[derive(Debug, Default)]
pub struct CageView {
    /// It is shown.
    pub on: bool,
    shown: Option<Key>,
    /// The one that could not be made: it is not tried again.
    failed: Option<Key>,
    making: Arc<AtomicBool>,
    made: Arc<Mutex<Made>>,
}

fn key(s: &Session, set: usize, b: &BakeSettings) -> Key {
    let of = (
        (&b.high_poly, b.match_mode, &b.low_suffix, &b.high_suffix),
        (&b.cage, b.auto_cage, b.frontal_distance.to_bits()),
        b.average_normals,
    );
    (s.mesh_generation, set, format!("{of:?}"))
}

impl Session {
    /// Shows the cage or takes it away.
    pub fn show_cage(&mut self, on: bool) {
        self.cage_view.on = on && self.ws.is_some();
        self.cage_view.failed = None;
    }

    pub fn making_cage(&self) -> bool {
        self.cage_view.on && self.cage_view.making.load(Relaxed)
    }

    /// Brings the renderer's cage in line with the settings. `wait`: it is made at once.
    pub(crate) fn sync_cage(&mut self, wait: bool) {
        let wanted = self.ws.as_ref().filter(|_| self.cage_view.on).map(|ws| {
            let set = ws.active_set;
            key(self, set, &ws.project.texture_sets[set].bake)
        });
        let Some(wanted) = wanted else {
            if self.cage_view.shown.take().is_some()
                && let Some(r) = &mut self.renderer
            {
                r.set_cage(None);
            }
            return;
        };
        let view = &mut self.cage_view;
        if view.shown.as_ref() == Some(&wanted) || view.failed.as_ref() == Some(&wanted) {
            return;
        }
        let mut done = view.made.lock().unwrap_or_else(|e| e.into_inner()).take();
        if done.as_ref().is_none_or(|(k, _)| *k != wanted) {
            if view.making.swap(true, Relaxed) {
                return;
            }
            let Some(ws) = &self.ws else { return };
            let job = ws.bake_job();
            let (made, making) = (view.made.clone(), view.making.clone());
            let waker = self.waker.clone();
            let set = wanted.1;
            let of = wanted.clone();
            let make = move || {
                let cage = BakeJob::cage(job, set);
                *made.lock().unwrap_or_else(|e| e.into_inner()) = Some((of, cage));
                making.store(false, Relaxed);
                waker();
            };
            if !wait {
                std::thread::spawn(make);
                return;
            }
            make();
            done = view.made.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
        let (Some((key, cage)), Some(ws)) = (done, &self.ws) else {
            return;
        };
        match cage {
            Ok(positions) => {
                if let Some(r) = &mut self.renderer {
                    r.set_cage(Some((&ws.surface, &positions, &ws.material_to_set)));
                }
                self.cage_view.shown = Some(key);
            }
            Err(e) => {
                self.cage_view.failed = Some(key);
                self.notify(Level::Error, format!("The cage cannot be shown: {e}."));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::PendingAction;

    #[test]
    fn the_cage_is_where_rays_start() {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        s.settings.new_resolution = 64;
        s.perform(PendingAction::Open("fixture:cube".into()));
        s.wait_for_job();
        let cage = |s: &Session| {
            let ws = s.ws.as_ref().expect("open");
            BakeJob::cage(ws.bake_job(), ws.active_set)
        };
        // Without a cage of its own: everywhere as far out as the setting says.
        s.edit_bake(true, |b| b.frontal_distance = 0.1);
        let ws = s.ws.as_ref().expect("open");
        let size = ws.model_size();
        let out = cage(&s).expect("made");
        assert_eq!(out.len(), ws.surface.positions.len());
        for (p, c) in ws.surface.positions.iter().zip(&out) {
            assert!((p.distance(*c) - 0.1 * size).abs() < 1e-3 * size);
        }
        // The automatic one goes no further than that, and hugs the high poly.
        s.edit_bake(true, |b| {
            b.high_poly = vec!["fixture:cube".into()];
            b.auto_cage = true;
        });
        let ws = s.ws.as_ref().expect("open");
        for (p, c) in ws.surface.positions.iter().zip(&cage(&s).expect("made")) {
            assert!(p.distance(*c) <= 0.1 * size * 1.001);
        }
        // It is made once for the same settings, and what is wrong is said once.
        s.show_cage(true);
        s.sync_cage(true);
        assert!(s.cage_view.shown.is_some());
        s.edit_bake(true, |b| b.cage = Some("nowhere.obj".into()));
        s.sync_cage(true);
        s.sync_cage(true);
        let said = s
            .log
            .iter()
            .filter(|e| e.text.contains("cage cannot be shown"));
        assert_eq!(said.count(), 1);
        s.show_cage(false);
        s.sync_cage(true);
        assert!(s.cage_view.shown.is_none());
    }
}
