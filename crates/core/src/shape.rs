//! Painted height shown as shape: the view, its shadows and path tracing get a finer mesh that is
//! moved by the height channel ([`cadmium_mesh::tessellate`]). The model itself stays as it is:
//! what is painted, baked and exported does not change.

use crate::session::{Level, Session};
use crate::tracing::Slot;
use cadmium_material::Channel;
use cadmium_mesh::tessellate::{FineMesh, HeightMap};
use cadmium_renderer::Shape;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// How fine the mesh is that shows heights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Detail {
    Low,
    #[default]
    Medium,
    High,
    Highest,
}

impl Detail {
    pub const ALL: [Detail; 4] = [Detail::Low, Detail::Medium, Detail::High, Detail::Highest];

    /// About how many triangles the finer mesh has.
    pub fn triangles(self) -> usize {
        match self {
            Detail::Low => 250_000,
            Detail::Medium => 750_000,
            Detail::High => 2_000_000,
            Detail::Highest => 5_000_000,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Detail::Low => "Low (250 thousand triangles)",
            Detail::Medium => "Medium (750 thousand)",
            Detail::High => "High (2 million)",
            Detail::Highest => "Highest (5 million)",
        }
    }
}

/// Whether the view shows height as shape: the user's settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ShapeSettings {
    pub on: bool,
    pub detail: Detail,
}

/// The card's buffers, or why there are none, and the mesh they are for.
type MadeShape = (String, Result<Shape, String>);

/// The finer mesh, and what is made of it.
#[derive(Default)]
pub struct ShapeStore {
    /// What it was made for, and the mesh (made by whoever comes first: the view or a tracer).
    fine: Option<(String, Slot<Arc<FineMesh>>)>,
    /// The card's buffers a thread has made, for which mesh.
    made: Arc<Mutex<Option<MadeShape>>>,
    making: Arc<AtomicBool>,
    /// The one the renderer has.
    shown: Option<String>,
}

impl std::fmt::Debug for ShapeStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShapeStore")
            .field("shown", &self.shown)
            .finish_non_exhaustive()
    }
}

/// What it takes to make the finer mesh.
#[derive(Clone)]
pub(crate) struct FineWork {
    pub key: String,
    surface: Arc<cadmium_mesh::SurfaceMesh>,
    /// The materials whose heights are shown.
    wanted: Vec<bool>,
    detail: Detail,
    slot: Slot<Arc<FineMesh>>,
}

impl FineWork {
    pub fn mesh(&self) -> Arc<FineMesh> {
        let wanted = |m: u32| self.wanted.get(m as usize).copied().unwrap_or(false);
        self.slot
            .get_or_init(|| {
                let budget = self.detail.triangles();
                Arc::new(FineMesh::new(&self.surface, wanted, budget))
            })
            .clone()
    }
}

/// The finer mesh with the heights that move it, by Texture Set, and how far a height of 1 is.
#[derive(Clone)]
pub(crate) struct Relief {
    pub work: FineWork,
    pub heights: Arc<Vec<Option<HeightMap>>>,
    pub amounts: Vec<f32>,
}

impl Relief {
    /// The finer mesh, moved.
    pub fn surface(&self, material_to_set: &[Option<usize>]) -> cadmium_mesh::SurfaceMesh {
        let fine = self.work.mesh();
        let at = fine.moved(|r| {
            let set = material_to_set.get(r.material as usize).copied().flatten();
            let map = set.and_then(|s| Some((self.heights.get(s)?.as_ref()?, self.amounts[s])));
            map.map_or(0.0, |(map, amount)| map.read(r.uv) * amount)
        });
        fine.placed(&at)
    }
}

impl Session {
    /// How far a height of 1 moves the surface, by Texture Set.
    fn shape_amounts(&self) -> Vec<f32> {
        let Some(ws) = &self.ws else {
            return Vec::new();
        };
        let size = ws.model_size();
        let sets = ws.project.texture_sets.iter();
        sets.map(|t| match t.channels.contains(&Channel::Height) {
            true => t.surface.displacement * size,
            false => 0.0,
        })
        .collect()
    }

    /// The finer mesh the settings ask for, if they do and there is something to be moved.
    pub(crate) fn fine_work(&mut self) -> Option<FineWork> {
        let on = self.settings.shape.on;
        let amounts = self.shape_amounts();
        let ws = self.ws.as_ref()?;
        let wanted: Vec<bool> = ws
            .material_to_set
            .iter()
            .map(|s| s.is_some_and(|s| amounts.get(s).is_some_and(|a| *a > 0.0)))
            .collect();
        if !on || !wanted.contains(&true) {
            self.shape.fine = None;
            return None;
        }
        let detail = self.settings.shape.detail;
        let key = format!("{} {detail:?} {wanted:?}", self.mesh_generation);
        if self.shape.fine.as_ref().is_none_or(|(k, _)| *k != key) {
            self.shape.fine = Some((key.clone(), Default::default()));
        }
        let (_, slot) = self.shape.fine.as_ref()?;
        Some(FineWork {
            key,
            surface: ws.surface.clone(),
            wanted,
            detail,
            slot: slot.clone(),
        })
    }

    /// Gives the renderer the finer mesh, or takes it away, as the settings say: before what was
    /// painted is composited. It is made in the background, unless it is waited for (`wait`).
    pub(crate) fn sync_shape(&mut self, wait: bool) {
        // (Seams are marked on the model's own triangles.)
        let work = self.fine_work().filter(|_| !self.marks_seams());
        let (Some(ws), Some(renderer), Some(gpu)) =
            (&mut self.ws, &mut self.renderer, &mut self.gpu)
        else {
            return;
        };
        let store = &mut self.shape;
        let Some(work) = work else {
            renderer.set_shape(None);
            gpu.set_keep_heights(false);
            store.shown = None;
            return;
        };
        if !renderer.has_shape() {
            store.shown = None;
        }
        if store.shown.as_ref() == Some(&work.key) {
            return;
        }
        let mut done = store.made.lock().unwrap_or_else(|e| e.into_inner());
        if done.as_ref().is_none_or(|(k, _)| *k != work.key) {
            *done = None;
            if store.making.swap(true, Relaxed) {
                return;
            }
            let (device, queue) = (renderer.device().clone(), renderer.queue().clone());
            let sets = ws.material_to_set.clone();
            let made = store.made.clone();
            let making = store.making.clone();
            let waker = self.waker.clone();
            let key = work.key.clone();
            let make = move || {
                let fine = work.mesh();
                let (shape, full) = cadmium_gpu::out_of_memory_during(&device, || {
                    Shape::new(&device, &queue, &work.surface, &fine, &sets)
                });
                let shape = match full {
                    true => Err("not enough graphics memory".to_owned()),
                    false => Ok(shape),
                };
                *made.lock().unwrap_or_else(|e| e.into_inner()) = Some((work.key, shape));
                making.store(false, Relaxed);
                waker();
            };
            drop(done);
            if !wait {
                std::thread::spawn(make);
                return;
            }
            make();
            done = store.made.lock().unwrap_or_else(|e| e.into_inner());
            debug_assert!(done.as_ref().is_some_and(|(k, _)| *k == key));
        }
        let Some((key, shape)) = done.take() else {
            return;
        };
        drop(done);
        match shape {
            Ok(shape) => {
                renderer.set_shape(Some(shape));
                store.shown = Some(key);
                gpu.set_keep_heights(true);
                // (Every Texture Set's heights are to be read once.)
                ws.show_again();
            }
            Err(e) => {
                self.settings.shape.on = false;
                self.notify(Level::Error, format!("No displacement: {e}."));
            }
        }
    }

    /// Moves the renderer's finer mesh, once what was painted is composited.
    pub(crate) fn place_shape(&mut self) {
        let amounts = self.shape_amounts();
        if let Some(renderer) = &mut self.renderer
            && renderer.has_shape()
        {
            renderer.place_shape(&amounts);
        }
    }

    /// The finer mesh is being made.
    pub fn making_shape(&self) -> bool {
        self.settings.shape.on && self.shape.making.load(Relaxed)
    }

    /// What path tracing needs to show height as shape, if it is to: the heights as they are now.
    /// Blocks where the graphics card has them.
    pub(crate) fn relief(&mut self) -> Option<Relief> {
        let work = self.fine_work()?;
        let amounts = self.shape_amounts();
        let ws = self.ws.as_mut()?;
        let mut heights = Vec::new();
        for (set, &amount) in amounts.iter().enumerate() {
            if amount <= 0.0 {
                heights.push(None);
                continue;
            }
            let (width, height) = {
                let m = ws.evaluators[set].map();
                (m.width(), m.height())
            };
            let mut values: Vec<f32> = Vec::with_capacity((width * height) as usize);
            let read = self.gpu.as_mut().is_some_and(|gpu| {
                ws.sync_to(gpu, set).is_ok()
                    && gpu
                        .export_channel_bands(set, Channel::Height, &mut |band| {
                            values.extend(band.iter().map(|v| v.x));
                        })
                        .is_some()
            });
            if !read {
                let all = ws.evaluators[set].composite(ws.stack(set), Channel::Height);
                values = all.iter().map(|v| v.x).collect();
            }
            heights.push(Some(HeightMap {
                width,
                height,
                values: Arc::new(values),
                repeat: ws.repeats(set),
            }));
        }
        Some(Relief {
            work,
            heights: Arc::new(heights),
            amounts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadmium_document::{Command, LayerContent};

    /// A session with a ball whose fill layer is as high as `height`, without a graphics card.
    fn session(height: f32) -> Session {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        let mut ws =
            crate::workspace::Workspace::new_project("fixture:uv_sphere", 64).expect("a ball");
        ws.add_layer(true).expect("a fill");
        let id = ws.active_layer.expect("the new one");
        let set = ws.project.texture_sets[0].id;
        let mut content = ws.project.texture_sets[0]
            .layer(id)
            .expect("there")
            .content
            .clone();
        if let LayerContent::Fill { values, .. } = &mut content {
            values.insert(Channel::Height, [height; 4]);
        }
        ws.execute(
            "Height",
            Command::SetLayerContent {
                set,
                layer: id,
                content,
            },
        )
        .expect("filled");
        s.ws = Some(ws);
        s
    }

    #[test]
    fn a_height_all_over_makes_a_larger_ball() {
        let mut s = session(0.5);
        assert!(s.relief().is_none(), "it is off");
        s.settings.shape = ShapeSettings {
            on: true,
            detail: Detail::Low,
        };
        let relief = s.relief().expect("on");
        let ws = s.ws.as_ref().expect("open");
        let radius = |m: &cadmium_mesh::SurfaceMesh| {
            let (lo, hi) = m.bounds();
            (hi - lo).max_element() * 0.5
        };
        let (first, moved) = (radius(&ws.surface), relief.surface(&ws.material_to_set));
        let by = 0.5 * 0.02 * ws.model_size();
        assert!((radius(&moved) - first - by).abs() < 1e-3 * first);
        assert!(moved.triangles.len() > 100_000);
        // The finer mesh is made once; another one is another.
        let again = s.fine_work().expect("on");
        assert!(Arc::ptr_eq(&again.mesh(), &relief.work.mesh()));
        s.settings.shape.detail = Detail::Medium;
        assert_ne!(s.fine_work().expect("on").key, relief.work.key);
        // Path tracing sees it.
        s.settings.shape.detail = Detail::Low;
        let ball = s.trace_mesh().expect("open").ball.1;
        s.settings.shape.on = false;
        let flat = s.trace_mesh().expect("open").ball.1;
        assert!(
            (ball / flat - 1.0 - by / first).abs() < 2e-3,
            "{ball} {flat}"
        );
        // Without the channel, or a distance, there is nothing to show.
        s.settings.shape.on = true;
        let ws = s.ws.as_mut().expect("open");
        ws.project.texture_sets[0].surface.displacement = 0.0;
        assert!(s.fine_work().is_none());
    }
}
