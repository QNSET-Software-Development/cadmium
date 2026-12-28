//! Tiled materials: which layers are ones, and the detail of their tiles in the 3D view. (Their
//! export is in [`crate::layered`].)
//!
//! The Texture Set's own maps are always right; what a tile has beyond them is drawn here, on a
//! thread, and the view lays the difference over the maps ([`cadmium_renderer::tiles`]).

use crate::session::Session;
use crate::workspace::Workspace;
use cadmium_compositor::tiles::{self, MAX_TILED, Tile, Tiled};
use cadmium_document::{Command, Layer, LayerContent, LayerId, TiledMaterial};
use cadmium_gpu_compositor::GpuCompositor;
use cadmium_material::{Channel, color};
use cadmium_painting::{ImageLibrary, Repeat, TextureContext, TextureProjection};
use cadmium_renderer::tiles::{Cell, Laid, doublings, finer, level_there};
use cadmium_renderer::trace::TraceMaps;
use cadmium_renderer::{Renderer, TileLevel, TilePictures, TilePlace, TileStamp};
use glam::Vec3;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// A tile this large is shown while a larger one is drawn.
const FIRST: u32 = 512;

const MANY: &str = "A Texture Set has at most eight tiled materials.";

/// A tile for the view.
struct Made {
    set: usize,
    stamp: TileStamp,
    pictures: TilePictures,
}

/// The tiles being drawn for the view.
#[derive(Default)]
pub struct TileStore {
    made: Arc<Mutex<Option<Made>>>,
    making: Arc<AtomicBool>,
    /// What there was when all of them were there.
    settled: Option<String>,
}

impl std::fmt::Debug for TileStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TileStore")
            .field("making", &self.making)
            .finish()
    }
}

/// One to be drawn.
struct Work {
    set: usize,
    stamp: TileStamp,
    layer: Layer,
    tiled: Tiled,
    images: Arc<ImageLibrary>,
    ctx: TextureContext,
    height_scale: f32,
}

impl Work {
    fn draw(&self) -> Made {
        let with = (&*self.images, &self.ctx, self.height_scale);
        Made {
            set: self.set,
            stamp: self.stamp,
            pictures: pictures(&self.layer, &self.tiled, with, self.stamp.size),
        }
    }
}

/// One repeat of `layer`, the tiled material `tiled`, `size` texels wide, as the view reads it: at
/// every size down to a texel. From the size it has on the Texture Set down it is drawn at that size,
/// as it is there; that is not the mean of a larger one (lines, for one, are never thinner than a
/// texel).
fn pictures(
    layer: &Layer,
    tiled: &Tiled,
    (images, ctx, height_scale): (&ImageLibrary, &TextureContext, f32),
    size: u32,
) -> TilePictures {
    let there = level_there(size, place(tiled, ctx, None).texels) as u32;
    let first = match there {
        0 => tiles::draw_as_on(layer, images, ctx, size),
        _ => tiles::draw(layer, images, ctx, size),
    };
    let mut maps = Maps::of(&first, tiled, height_scale);
    let mut levels = vec![maps.level()];
    for k in 1..=size.ilog2() {
        maps = match k < there {
            true => maps.halved(),
            false => {
                let on = TextureContext {
                    tile: ctx.tile.map(|t| (t >> (k - there)).max(1)),
                    ..*ctx
                };
                let drawn = tiles::draw_as_on(layer, images, &on, size >> k);
                Maps::of(&drawn, tiled, height_scale)
            }
        };
        levels.push(maps.level());
    }
    TilePictures { size, levels }
}

/// A tile's base colour, its occlusion with roughness and metalness, and its normals.
struct Maps {
    side: usize,
    maps: [Vec<Vec3>; 3],
}

impl Maps {
    fn of(tile: &Tile, tiled: &Tiled, height_scale: f32) -> Maps {
        let normals = tile.normals(&tiled.lie, height_scale);
        let n = (tile.size * tile.size) as usize;
        let value = |c: Channel, i: usize| match tile.values.get(&c) {
            Some(v) => v.at(i).truncate(),
            None => c.default_value().truncate(),
        };
        let orm = |i: usize| {
            Vec3::new(
                value(Channel::AmbientOcclusion, i).x,
                value(Channel::Roughness, i).x,
                value(Channel::Metallic, i).x,
            )
        };
        Maps {
            side: tile.size as usize,
            maps: [
                (0..n).map(|i| value(Channel::BaseColor, i)).collect(),
                (0..n).map(orm).collect(),
                normals.unwrap_or_else(|| vec![Vec3::Z; n]),
            ],
        }
    }

    /// At half the size.
    fn halved(&self) -> Maps {
        let (side, half) = (self.side, self.side / 2);
        let maps = self.maps.each_ref().map(|m| {
            let mean = |i: usize| {
                let k = i / half * 2 * side + i % half * 2;
                (m[k] + m[k + 1] + m[k + side] + m[k + side + 1]) * 0.25
            };
            (0..half * half).map(mean).collect()
        });
        Maps { side: half, maps }
    }

    fn level(&self) -> TileLevel {
        let byte = color::quantize_u8;
        let bytes = |m: &[Vec3], f: &dyn Fn(f32) -> u8| -> Vec<u8> {
            let one = |v: &Vec3| [f(v.x), f(v.y), f(v.z), 255];
            m.iter().flat_map(one).collect()
        };
        let [base, orm, normal] = &self.maps;
        TileLevel {
            base: bytes(base, &|v| byte(color::linear_to_srgb(v))),
            orm: bytes(orm, &byte),
            normal: bytes(normal, &|v| byte(0.5 * v + 0.5)),
        }
    }
}

/// Where the repeats of `t` are, for a Texture Set with UV tiles of `ctx`.
fn place(t: &Tiled, ctx: &TextureContext, slot: Option<u32>) -> TilePlace {
    let texels = ((ctx.tile[0] as f32) * (ctx.tile[1] as f32)).sqrt();
    TilePlace {
        u: t.lie.u.to_array(),
        v: t.lie.v.to_array(),
        from: t.lie.from.to_array(),
        right: t.lie.right.to_array(),
        up: t.lie.up.to_array(),
        texels: texels / t.lie.density().max(1e-6),
        slot,
    }
}

/// Makes the first three of `maps`, the maps of Texture Set `set`, as fine as its tiled materials (at
/// most doubled `most` times), with their detail.
pub(crate) fn refine(ws: &Workspace, set: usize, maps: &mut TraceMaps, most: u32) {
    let (ev, stack) = (&ws.evaluators[set], ws.stack(set));
    let tiled = ev.tiled(stack);
    let ctx = ev.texture_context();
    let places: Vec<TilePlace> = tiled.iter().map(|t| place(t, &ctx, None)).collect();
    let each = places.iter().zip(&tiled).map(|(p, t)| (p.texels, t.size));
    let by = doublings((maps.width, maps.height), each).min(most);
    if by == 0 {
        return;
    }
    let whole = cadmium_painting::DirtyRect {
        x0: 0,
        y0: 0,
        x1: maps.width,
        y1: maps.height,
    };
    let with = (&**ws.images(), &ctx, stack.height_scale);
    let draw = |t: &Tiled| Some(pictures(stack.layer(t.layer)?, t, with, t.size));
    let cells = ws.udim_layout(set).map(|l| {
        let all = 0..l.tiles.len();
        all.map(|k| Cell::of(l, k)).collect()
    });
    let laid = Laid {
        places,
        pictures: tiled.iter().filter_map(draw).collect(),
        weights: &ev.tile_weights(stack, &tiled, whole),
        cells: cells.unwrap_or_else(|| vec![Cell::WHOLE]),
    };
    finer(maps, by, &laid);
}

/// Which slot each of `ids` has: its own, or one nobody needs any more.
fn slots(ids: &[u64], held: &[Option<TileStamp>]) -> Vec<usize> {
    let of = |id: u64| held.iter().position(|s| s.is_some_and(|s| s.layer == id));
    let mut free = (0..held.len()).filter(|k| held[*k].is_none_or(|s| !ids.contains(&s.layer)));
    ids.iter()
        .filter_map(|id| of(*id).or_else(|| free.next()))
        .collect()
}

/// Lays the tiles of `ws` that are there in `renderer`, and gives the next one to be drawn.
fn next_work(ws: &Workspace, renderer: &mut Renderer) -> Option<Work> {
    let mut next = None;
    for (&set, tiled) in &ws.tiled {
        if tiled.is_empty() || set >= ws.evaluators.len() || renderer.weights_texture(set).is_none()
        {
            continue;
        }
        let stack = ws.stack(set);
        let (ctx, images) = (ws.evaluators[set].texture_context(), ws.images().clone());
        let largest = tiled.iter().map(|t| t.size).max().unwrap_or(1);
        let room = renderer.ensure_tiles(set, largest, tiled.len());
        let held = renderer.tile_stamps(set).to_vec();
        let ids: Vec<u64> = tiled.iter().map(|t| t.layer.0).collect();
        let slots = slots(&ids, &held);
        let mut places = Vec::new();
        for (t, &slot) in tiled.iter().zip(&slots) {
            let Some(layer) = stack.layer(t.layer) else {
                places.push(place(t, &ctx, None));
                continue;
            };
            // (The largest take over a gigabyte while they are drawn.)
            let size = match t.size.min(room) {
                s @ 2049.. if !crate::memory::available(u64::from(s).pow(2) * 100) => s / 2,
                s => s,
            };
            let mut state = DefaultHasher::new();
            format!("{:?} {:?} {:?}", layer.content, t.lie, ctx.tile).hash(&mut state);
            stack.height_scale.to_bits().hash(&mut state);
            ws.images_changes.hash(&mut state);
            let state = state.finish();
            let stamp = |size| TileStamp {
                layer: t.layer.0,
                state,
                size,
            };
            // (One of what the layer was before would show through what it is now.)
            let has = held[slot].filter(|s| s.layer == t.layer.0 && s.state == state);
            places.push(place(t, &ctx, has.map(|_| slot as u32)));
            let first = next.is_none() || set == ws.active_set;
            if has != Some(stamp(size)) && first {
                // (A small one first, where there is none.)
                let size = if has.is_none() { size.min(FIRST) } else { size };
                next = Some(Work {
                    set,
                    stamp: stamp(size),
                    layer: Layer {
                        mask: None,
                        ..layer.clone()
                    },
                    tiled: t.clone(),
                    images: images.clone(),
                    ctx,
                    height_scale: stack.height_scale,
                });
            }
        }
        renderer.place_tiles(set, places);
    }
    next
}

/// Shows `made`, if its layer still is a tiled material.
fn put(ws: &Workspace, renderer: &mut Renderer, made: &Made) {
    let Some(tiled) = ws.tiled.get(&made.set) else {
        return;
    };
    let ids: Vec<u64> = tiled.iter().map(|t| t.layer.0).collect();
    let slots = slots(&ids, renderer.tile_stamps(made.set));
    let of = ids
        .iter()
        .zip(slots)
        .find(|(id, _)| **id == made.stamp.layer);
    if let Some((_, slot)) = of {
        renderer.put_tile(made.set, slot as u32, made.stamp, &made.pictures);
    }
}

/// Works out the weights that are not there yet and draws all the tiles `ws` needs, and shows them.
pub fn finish(
    ws: &mut Workspace,
    renderer: &mut Renderer,
    gpu: &mut GpuCompositor,
) -> Result<(), String> {
    let waiting = std::mem::take(&mut ws.unweighed);
    if !waiting.is_empty() {
        for set in waiting {
            if let Some(compile) = gpu.prepare_weights(set) {
                compile();
            }
            ws.recomposite(set);
        }
        crate::session::composite_pending(ws, renderer, gpu)?;
    }
    show_all(ws, renderer);
    Ok(())
}

/// Draws all the tiles `ws` needs, one after another, and shows them.
fn show_all(ws: &Workspace, renderer: &mut Renderer) {
    // (Each layer needs two at most: a small one and the whole.)
    let most = 2 * MAX_TILED * ws.evaluators.len();
    for _ in 0..=most {
        let Some(work) = next_work(ws, renderer) else {
            return;
        };
        put(ws, renderer, &work.draw());
    }
}

impl Session {
    /// Brings the tiles of the view up to date with the maps, a step at a time: they are drawn in
    /// the background, unless they are waited for (`wait`).
    pub(crate) fn sync_tiles(&mut self, wait: bool) {
        let (Some(ws), Some(renderer), Some(gpu)) =
            (&mut self.ws, &mut self.renderer, &mut self.gpu)
        else {
            return;
        };
        if !self.settings.show_tiles {
            return;
        }
        if wait {
            if let Err(e) = finish(ws, renderer, gpu) {
                self.notify(crate::session::Level::Error, e);
            }
            return;
        }
        let store = &mut self.tiles;
        let made = store.made.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(made) = made {
            put(ws, renderer, &made);
        }
        // Weights that waited for their shader are worked out now, for the next frame.
        let making = store.making.load(Relaxed);
        let sets: Vec<usize> = ws.unweighed.iter().copied().collect();
        let mut compile = Vec::new();
        for set in sets {
            match gpu.prepare_weights(set) {
                Some(f) => compile.push(f),
                None => {
                    ws.unweighed.remove(&set);
                    ws.recomposite(set);
                    (self.waker)();
                }
            }
        }
        let there = |r: &Renderer| {
            let (mesh, changes) = (self.mesh_generation, r.tile_changes());
            format!("{} {} {mesh} {changes}", ws.revision, ws.active_set)
        };
        let settled = store.settled.as_ref() == Some(&there(renderer));
        if making || (settled && compile.is_empty()) {
            return;
        }
        let work = next_work(ws, renderer);
        if work.is_none() && compile.is_empty() {
            store.settled = Some(there(renderer));
            return;
        }
        store.settled = None;
        store.making.store(true, Relaxed);
        let (made, making, waker) = (store.made.clone(), store.making.clone(), self.waker());
        let wanted = work.as_ref().map(|w| (w.set, w.stamp));
        std::thread::spawn(move || {
            let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                compile.into_iter().for_each(|f| f());
                work.map(|w| w.draw())
            }));
            // (One that cannot be drawn is not tried again and again: it has no detail.)
            let none = |(set, stamp)| Made {
                set,
                stamp,
                pictures: TilePictures {
                    size: stamp.size,
                    levels: Vec::new(),
                },
            };
            let done = done.unwrap_or_else(|_| wanted.map(none));
            *made.lock().unwrap_or_else(|e| e.into_inner()) = done;
            making.store(false, Relaxed);
            waker();
        });
    }

    /// Whether a tile of the view is still being drawn.
    pub fn drawing_tiles(&self) -> bool {
        self.tiles.making.load(Relaxed)
    }
}

impl Workspace {
    /// Why fill layer `layer` of the active Texture Set cannot be a tiled material as it is, or is
    /// one no longer (`None`: it can, or is).
    pub fn tiling_problem(&self, layer: LayerId) -> Option<&'static str> {
        let l = self.set().layer(layer)?;
        if let Some(why) = self.project.tiling_problem(l) {
            return Some(why);
        }
        let ev = &self.evaluators[self.active_set];
        let whole = self.stack(self.active_set).layer(layer).unwrap_or(l);
        if tiles::aspect(whole, &ev.texture_context(), self.images()).is_none() {
            return Some("Its images have different proportions: a tile has only one shape.");
        }
        let count = self.tiled_layers().filter(|id| *id != layer).count();
        (count >= MAX_TILED).then_some(MANY)
    }

    /// Fill layer `layer` of the active Texture Set laid by its UVs and repeated, if that is all that
    /// keeps it from being a tiled material.
    pub fn laid_by_uvs(&self, layer: LayerId) -> Option<LayerContent> {
        let mut copy = self.set().layer(layer)?.clone();
        if let LayerContent::Fill {
            textures: Some(t), ..
        } = &mut copy.content
        {
            t.placement.projection = TextureProjection::Uv;
            t.placement.repeat = Repeat::Tile;
        }
        let was = &self.set().layer(layer)?.content;
        let helps = self.project.tiling_problem(&copy).is_none() && copy.content != *was;
        helps.then_some(copy.content)
    }

    /// The layers of the active Texture Set that are marked as tiled materials.
    fn tiled_layers(&self) -> impl Iterator<Item = LayerId> {
        let mut out = Vec::new();
        self.stack(self.active_set).walk(&mut |l, _| {
            if l.tiled.is_some() && matches!(l.content, LayerContent::Fill { .. }) {
                out.push(l.id);
            }
        });
        out.into_iter()
    }

    /// Makes a fill layer of the active Texture Set a tiled material, or an ordinary layer again. One
    /// that was laid another way is laid by the UVs then.
    pub fn set_layer_tiled(
        &mut self,
        layer: LayerId,
        tiled: Option<TiledMaterial>,
    ) -> Result<(), String> {
        let l = self.set().layer(layer).ok_or("layer not found")?;
        if l.tiled == tiled {
            return Ok(());
        }
        let set = self.set().id;
        if tiled.is_some()
            && let Some(why) = self.tiling_problem(layer)
        {
            let content = self.laid_by_uvs(layer).ok_or(why)?;
            return self.execute(
                "Tiled material",
                Command::Batch(vec![
                    Command::SetLayerContent {
                        set,
                        layer,
                        content,
                    },
                    Command::SetLayerTiled { set, layer, tiled },
                ]),
            );
        }
        let label = match tiled {
            Some(_) => "Tiled material",
            None => "Not a tiled material",
        };
        self.execute(label, Command::SetLayerTiled { set, layer, tiled })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::script::ScriptServer;
    use serde_json::json;

    /// Bricks over half of a fill, turned, in a Texture Set of `side` texels.
    fn bricks(target: &str, side: u32, size: f32, tile: u32) -> ScriptServer {
        let mut s = ScriptServer::new(None);
        let mut call =
            |m: &str, p: serde_json::Value| s.call(m, &p).unwrap_or_else(|e| panic!("{m}: {e}"));
        call("open", json!({"path": target, "resolution": side}));
        let below = call("add_layer", json!({"kind": "fill"}));
        call(
            "set_fill",
            json!({"layer": below, "base_color": "#406080", "roughness": 0.3}),
        );
        let layer = call("add_layer", json!({"kind": "fill", "name": "Bricks"}));
        let placement = json!({"projection": "uv", "size": size, "rotation_deg": 90.0});
        call(
            "set_fill",
            json!({"layer": layer, "graph": "Brick Wall", "placement": placement}),
        );
        call("tile_layer", json!({"layer": layer, "size": tile}));
        call("set_layer", json!({"layer": layer, "opacity": 0.75}));
        s
    }

    /// The mean difference of the first three maps of `a` and `b`, from 0 to 255, where the model is.
    fn off(a: &TraceMaps, b: &TraceMaps, valid: &[bool]) -> [f32; 3] {
        assert_eq!((a.width, a.height), (b.width, b.height));
        let mean = |a: &[[u8; 4]], b: &[[u8; 4]]| {
            let one = |(a, b): (&[u8; 4], &[u8; 4])| {
                (0..3).map(|k| f32::from(a[k].abs_diff(b[k]))).sum::<f32>() / 3.0
            };
            let there = a.iter().zip(b).zip(valid).filter(|(_, v)| **v);
            let all: Vec<f32> = there.map(|(ab, _)| one(ab)).collect();
            all.iter().sum::<f32>() / all.len() as f32
        };
        [
            mean(&a.base, &b.base),
            mean(&a.orm, &b.orm),
            mean(&a.normal, &b.normal),
        ]
    }

    #[test]
    fn tiles_give_a_small_texture_set_the_detail_of_a_large_one() {
        // (On UDIM tiles a repeat goes on from one to the next.)
        for (target, size, side) in [("fixture:cube", 0.5, 64), ("fixture:udim_plane", 0.4, 128)] {
            let small = bricks(target, side, size, 4 * side);
            let large = bricks(target, 4 * side, size, 4 * side);
            let of = |s: &ScriptServer, tiles| {
                let ws = s.session.ws.as_ref().expect("open");
                crate::tracing::maps_of(ws, 0, tiles)
            };
            let wanted = of(&large, false);
            let ws = small.session.ws.as_ref().expect("open");
            let mut fine = of(&small, false);
            refine(ws, 0, &mut fine, 2);
            // Without the tiles: as it is, only larger.
            let mut plain = of(&small, false);
            let none = Laid {
                places: Vec::new(),
                pictures: Vec::new(),
                weights: &vec![[0.0; 8]; plain.base.len()],
                cells: vec![Cell::WHOLE],
            };
            finer(&mut plain, 2, &none);
            let on_it = large.session.ws.as_ref().expect("open").evaluators[0]
                .map()
                .valid_mask();
            let off = |m: &TraceMaps| off(m, &wanted, &on_it);
            let (with, without) = (off(&fine), off(&plain));
            eprintln!("{target}: {with:?} without {without:?}");
            for (k, (with, without)) in with.iter().zip(without).enumerate() {
                // (Roughness is all but the same everywhere.)
                let share = if k == 1 { 1.0 } else { 0.55 };
                assert!(
                    *with < share * without,
                    "{target} map {k}: {with} and {without}"
                );
            }
        }
    }

    #[test]
    fn a_fill_laid_another_way_is_laid_by_the_uvs() {
        let mut s = bricks("fixture:cube", 64, 0.5, 256);
        let ws = s.session.ws.as_mut().expect("open");
        let layer = ws.project.texture_sets[0].layers.last().expect("bricks").id;
        ws.set_layer_tiled(layer, None).expect("an ordinary layer");
        let laid =
            |ws: &Workspace| match &ws.project.texture_sets[0].layer(layer).expect("it").content {
                LayerContent::Fill {
                    textures: Some(t), ..
                } => t.placement.projection,
                _ => panic!("a fill"),
            };
        let mut content = ws.project.texture_sets[0]
            .layer(layer)
            .expect("it")
            .content
            .clone();
        if let LayerContent::Fill {
            textures: Some(t), ..
        } = &mut content
        {
            t.placement.projection = TextureProjection::Triplanar;
        }
        let set = ws.project.texture_sets[0].id;
        ws.execute(
            "Another way",
            Command::SetLayerContent {
                set,
                layer,
                content,
            },
        )
        .expect("laid on three axes");
        assert!(ws.tiling_problem(layer).is_some());
        ws.set_layer_tiled(layer, Some(TiledMaterial::default()))
            .expect("laid by the UVs");
        assert_eq!(laid(ws), TextureProjection::Uv);
        assert_eq!(ws.tiling_problem(layer), None);
        // One step back undoes both.
        ws.undo().expect("undone");
        assert_eq!(laid(ws), TextureProjection::Triplanar);
        assert!(
            ws.project.texture_sets[0]
                .layer(layer)
                .expect("it")
                .tiled
                .is_none()
        );
        ws.add_layer(false).expect("a paint layer");
        let paint = ws.active_layer.expect("the new one");
        assert!(
            ws.set_layer_tiled(paint, Some(TiledMaterial::default()))
                .is_err()
        );
    }

    #[test]
    fn slots_stay_with_their_layers() {
        let held = |layer| {
            Some(TileStamp {
                layer,
                state: 1,
                size: 16,
            })
        };
        assert_eq!(slots(&[5, 7], &[None, None]), [0, 1]);
        assert_eq!(slots(&[7, 9], &[held(5), held(7)]), [1, 0]);
        assert_eq!(slots(&[7, 5], &[held(5), held(7)]), [1, 0]);
    }
}
