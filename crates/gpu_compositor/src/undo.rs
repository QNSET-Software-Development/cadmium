//! Stroke checkpoints: the paint tiles each GPU stroke replaced, kept so that undo puts them back
//! instead of rebuilding the layer from all its strokes, and redo paints only the strokes that
//! came back. Checkpoints share the tile pool with the paint and are limited by a budget; the
//! oldest go first, after which undoing that far rebuilds the layer as before.

use crate::tiles::{NONE, SliceKey, TileStore};
use cadmium_document::LayerId;
use cadmium_painting::{DirtyRect, Stroke};
use std::collections::{HashMap, VecDeque};

/// Pool bytes checkpoints may hold per Texture Set.
pub const CHECKPOINT_BUDGET_BYTES: u64 = 512 << 20;

/// What one stroke changed.
#[derive(Debug)]
pub(crate) struct Checkpoint {
    /// (slice, tile, the pool tile it held before the stroke, or [`NONE`] when it had none).
    pub(crate) tiles: Vec<(u32, u32, u32)>,
    /// Slices the stroke created (its first paint in a channel).
    pub(crate) created: Vec<SliceKey>,
    /// Texels the stroke may have changed.
    pub(crate) rect: DirtyRect,
    pub(crate) age: u64,
}

impl Default for Checkpoint {
    fn default() -> Self {
        Checkpoint {
            tiles: Vec::new(),
            created: Vec::new(),
            rect: DirtyRect::EMPTY,
            age: 0,
        }
    }
}

impl Checkpoint {
    /// Pool tiles it holds.
    fn held(&self) -> u32 {
        self.tiles.iter().filter(|t| t.2 != NONE).count() as u32
    }

    /// Frees the pre-stroke tiles (the checkpoint is dropped, not restored).
    fn discard(self, store: &mut TileStore) {
        for (_, _, before) in self.tiles {
            store.free_tile(before);
        }
    }
}

/// Which strokes a GPU raster holds and how to step back through them.
#[derive(Debug)]
pub(crate) struct RasterHistory {
    /// The strokes the raster holds, oldest first; `None` when unknown (a stroke ended without
    /// its document copy).
    pub(crate) applied: Option<Vec<Stroke>>,
    /// Checkpoints of the newest strokes of `applied`, oldest first.
    checkpoints: VecDeque<Checkpoint>,
    /// The brush alpha and image libraries the strokes were painted with.
    pub(crate) context: (usize, usize),
    /// Signature of the stack below the raster the strokes were painted over (see
    /// `crate::brush::Below`; 0 when none was given).
    pub(crate) below: u64,
}

/// The checkpoints of one Texture Set.
#[derive(Debug)]
pub(crate) struct History {
    rasters: HashMap<LayerId, RasterHistory>,
    /// Pool tiles held by all checkpoints.
    held: u32,
    /// Most tiles checkpoints may hold.
    budget: u32,
    age: u64,
}

impl History {
    pub(crate) fn new(budget_tiles: u32) -> Self {
        History {
            rasters: HashMap::new(),
            held: 0,
            budget: budget_tiles,
            age: 0,
        }
    }

    pub(crate) fn get(&self, raster: LayerId) -> Option<&RasterHistory> {
        self.rasters.get(&raster)
    }

    /// Checkpoints held for `raster`.
    pub(crate) fn depth(&self, raster: LayerId) -> usize {
        self.rasters.get(&raster).map_or(0, |h| h.checkpoints.len())
    }

    /// Pool tiles held by checkpoints.
    pub(crate) fn held(&self) -> u32 {
        self.held
    }

    /// Changes the budget, dropping the oldest checkpoints beyond it.
    pub(crate) fn set_budget(&mut self, budget_tiles: u32, store: &mut TileStore) {
        self.budget = budget_tiles;
        self.enforce(store);
    }

    /// A stroke begins on `raster`, over the stack below with signature `below`: tracks it if
    /// it was not (`empty`: it holds no paint, so it holds no strokes).
    pub(crate) fn touch(
        &mut self,
        raster: LayerId,
        empty: bool,
        context: (usize, usize),
        below: u64,
    ) {
        self.rasters.entry(raster).or_insert_with(|| RasterHistory {
            applied: empty.then(Vec::new),
            checkpoints: VecDeque::new(),
            context,
            below,
        });
    }

    /// Forgets `raster` (it is gone or being rebuilt), freeing its checkpoints.
    pub(crate) fn forget(&mut self, raster: LayerId, store: &mut TileStore) {
        if let Some(h) = self.rasters.remove(&raster) {
            for cp in h.checkpoints {
                self.held -= cp.held();
                cp.discard(store);
            }
        }
    }

    /// Restarts `raster` empty (before rebuilding it from its strokes).
    pub(crate) fn reset(
        &mut self,
        raster: LayerId,
        store: &mut TileStore,
        context: (usize, usize),
        below: u64,
    ) {
        self.forget(raster, store);
        self.touch(raster, true, context, below);
    }

    /// Records a finished stroke: `stroke` is its document copy (`None` when the caller has
    /// none, which makes the raster's strokes unknown unless nothing changed).
    pub(crate) fn record(
        &mut self,
        raster: LayerId,
        stroke: Option<&Stroke>,
        mut cp: Checkpoint,
        store: &mut TileStore,
    ) {
        let h = self.rasters.entry(raster).or_insert_with(|| RasterHistory {
            applied: None,
            checkpoints: VecDeque::new(),
            context: (0, 0),
            below: 0,
        });
        match (stroke, h.applied.as_mut()) {
            (Some(s), Some(list)) => {
                list.push(s.clone());
                cp.age = self.age;
                self.age += 1;
                self.held += cp.held();
                h.checkpoints.push_back(cp);
                self.enforce(store);
            }
            (None, _) if cp.tiles.is_empty() => {
                // Nothing painted: drop the channels it opened.
                for key in cp.created {
                    store.release(key);
                }
            }
            _ => {
                h.applied = None;
                for old in std::mem::take(&mut h.checkpoints) {
                    self.held -= old.held();
                    old.discard(store);
                }
                cp.discard(store);
            }
        }
    }

    /// Takes back the newest stroke of `raster` from its checkpoint; returns the texels that
    /// changed, or `None` when there is no checkpoint.
    pub(crate) fn undo(&mut self, raster: LayerId, store: &mut TileStore) -> Option<DirtyRect> {
        let h = self.rasters.get_mut(&raster)?;
        let list = h.applied.as_mut()?;
        let cp = h.checkpoints.pop_back()?;
        list.pop();
        self.held -= cp.held();
        for &(slice, tile, before) in cp.tiles.iter().rev() {
            store.free_tile(store.page(slice, tile));
            store.set_page(slice, tile, before);
        }
        for &key in &cp.created {
            store.release(key);
        }
        Some(cp.rect)
    }

    /// Frees the oldest checkpoint of any raster; false when there is none.
    pub(crate) fn evict_oldest(&mut self, store: &mut TileStore) -> bool {
        let oldest = self
            .rasters
            .iter()
            .filter_map(|(id, h)| h.checkpoints.front().map(|c| (c.age, *id)))
            .min();
        let Some((_, id)) = oldest else {
            return false;
        };
        let h = self.rasters.get_mut(&id).expect("found above");
        let cp = h.checkpoints.pop_front().expect("found above");
        self.held -= cp.held();
        cp.discard(store);
        true
    }

    fn enforce(&mut self, store: &mut TileStore) {
        while self.held > self.budget && self.evict_oldest(store) {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brush::checkpoint_steps;

    fn stroke(seed: u64, sample_all: bool) -> Stroke {
        let mut s = Stroke {
            view: None,
            options: Default::default(),
            tool: cadmium_painting::Tool::Smudge,
            brush: Default::default(),
            values: Default::default(),
            seed,
            samples: Vec::new(),
        };
        s.options.sample_all = sample_all;
        s
    }

    fn history(applied: &[Stroke], below: u64) -> RasterHistory {
        RasterHistory {
            applied: Some(applied.to_vec()),
            checkpoints: VecDeque::new(),
            context: (1, 2),
            below,
        }
    }

    #[test]
    fn checkpoints_of_strokes_reading_below_need_the_same_stack() {
        let reads = [stroke(1, true), stroke(2, true), stroke(3, true)];
        let h = history(&reads, 7);
        // Undoing one stroke over the same stack below: from its checkpoint.
        assert_eq!(
            checkpoint_steps(&h, &reads, &reads[..2], (1, 2), 7, 3),
            Some((2, 1))
        );
        // Redoing it: paint just that stroke.
        let h2 = history(&reads[..2], 7);
        assert_eq!(
            checkpoint_steps(&h2, &reads[..2], &reads, (1, 2), 7, 0),
            Some((2, 0))
        );
        // The stack below changed: the strokes paint something else now, so rebuild.
        assert_eq!(checkpoint_steps(&h, &reads, &reads, (1, 2), 8, 3), None);
        assert_eq!(
            checkpoint_steps(&h, &reads, &reads[..2], (1, 2), 8, 3),
            None
        );
        // Strokes that do not read below ignore the stack.
        let own = [stroke(1, false), stroke(2, false)];
        let h = history(&own, 7);
        assert_eq!(
            checkpoint_steps(&h, &own, &own[..1], (1, 2), 8, 2),
            Some((1, 1))
        );
        // Other libraries, or more to take back than checkpoints kept: rebuild.
        assert_eq!(checkpoint_steps(&h, &own, &own[..1], (1, 3), 7, 2), None);
        assert_eq!(checkpoint_steps(&h, &own, &[], (1, 2), 7, 1), None);
    }
}
