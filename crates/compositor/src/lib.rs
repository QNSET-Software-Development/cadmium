//! Evaluates a Texture Set's layer stack into channel images.
//!
//! Layer rasters and surface attributes are caches derived from authored document data plus
//! (rebuildable) baked mesh maps; any of them can be dropped and rebuilt at any time. Generators
//! are evaluated per texel on demand, so editing them costs nothing until a texel is actually
//! composited (the interactive path runs on the GPU, see `gpu_compositor`).
//!
//! This is the CPU reference: the GPU compositor must produce the same results (tested).
//!
//! Composition model, per texel and channel (straight, linear values):
//! * A layer contributes `src` with coverage `alpha = layer coverage * opacity * mask`, combined
//!   as `out = lerp(below, blend(below, src), alpha)`.
//! * Groups are pass-through: children composite onto the running result, and the group's
//!   opacity and mask then fade between the result before and after the group.
//! * Filter layers change the running result (`src = filter(below)`) and blend it like content.
//!   Blurs read the texels around each one, so a region is evaluated with a margin. Beyond the
//!   border of a UV island they read on across the seam (see [`seams`]): there, the layers below
//!   as they are without the filters among them that read around a texel and without stack
//!   anchors (the "plain" stack).
//! * Masks start from a base value and apply their effects bottom to top. Stack anchors read
//!   the running result just above another layer.

mod blend;
pub mod filter;
mod parts;
pub mod seams;
pub mod tiles;

pub use blend::blend;
pub use parts::PartMap;

use cadmium_baking::{BakedMaps, SurfaceAttributes};
use cadmium_document::{
    BLUR_OFFSETS, BlendMode, FilterKind, Layer, LayerContent, LayerId, Mask, MaskBlend,
    MaskEffectKind, TextureSet, TextureSetId, curve, levels,
};
use cadmium_graph::{Flat, Prepared as PreparedGraph, Program, Setting};
use cadmium_material::normal::reoriented_blend;
use cadmium_material::{Channel, Semantics};
use cadmium_mesh::{Bvh, SurfaceMesh};
use cadmium_painting::{
    AlphaLibrary, BelowMaps, DirtyRect, ImageLibrary, LayerRaster, PaintTarget, PreparedPlacement,
    PreparedTexture, TexelMap, TextureContext, TexturePoint, rasterize_strokes,
};
use cadmium_procedural::{Generator, GeneratorContext, Prepared, SurfacePoint};
use glam::{Vec3, Vec4};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Gutter (in texels) around UV islands that receives seam-correct extrapolated paint.
pub const DEFAULT_GUTTER_TEXELS: f32 = 4.0;

/// Cached evaluation state for one Texture Set at its current resolution.
#[derive(Debug)]
pub struct SetEvaluator {
    pub set: TextureSetId,
    /// Material slot index in the scene that this Texture Set paints.
    pub material: u32,
    /// Texels across one full tile: the texture width, or a full-size UDIM tile of an atlas.
    /// Texture-space sizes (mask blur and warp) are fractions of a tile's width.
    tile_side: u32,
    /// Texels of a full tile, across and down.
    tile: [u32; 2],
    /// The UDIM layout the texel map was built for.
    layout: Option<cadmium_mesh::UdimLayout>,
    /// Each UDIM tile's texel rectangle `[x, y, width, height]` (empty without UDIMs).
    tile_cells: Vec<[u32; 4]>,
    /// Each UDIM tile's place in UV space (columns right, rows up), in the order of the cells.
    tile_places: Vec<[u32; 2]>,
    /// World size of a texel, on average.
    texel_world: f32,
    /// Incremented whenever the texel map is rebuilt.
    map_generation: u64,
    /// The mesh's UVs are others now: the texel map is to be rebuilt at the next sync.
    stale: bool,
    map: Arc<TexelMap>,
    attrs: Arc<SurfaceAttributes>,
    baked: Option<Arc<BakedMaps>>,
    /// Whether `baked` has a tangent-space normal map with detail (blended under the stack).
    baked_normal: bool,
    /// Incremented whenever `baked` or the surface attributes change.
    bake_generation: u64,
    /// Paint layers and mask paint effects, keyed by their id.
    rasters: HashMap<LayerId, LayerRaster>,
    /// The strokes each raster was last rasterized from. A raster without an entry has been
    /// edited live and is reconciled by [`SetEvaluator::mark_current`] or a replay.
    sources: HashMap<LayerId, Vec<cadmium_painting::Stroke>>,
    /// Region of each raster changed since the last [`SetEvaluator::take_dirty_rasters`].
    dirty: HashMap<LayerId, DirtyRect>,
    /// GPU-raster mode: paint is rasterized on the GPU; this evaluator only tracks which strokes
    /// each raster must hold (`sources`) and which need replaying there (`replays`). CPU
    /// rasters stay empty, so CPU compositing then omits paint.
    gpu_rasters: bool,
    replays: HashSet<LayerId>,
    /// Brush alphas available to strokes (built-ins plus the project's imported images).
    alphas: Arc<AlphaLibrary>,
    /// Projection and stencil images available to strokes.
    images: Arc<ImageLibrary>,
    /// Rasters being edited by a live stroke (their `sources` entry is absent meanwhile).
    live_edit: HashSet<LayerId>,
    /// For layers whose strokes read the layers below them: the signature of that stack when
    /// the layer's raster was built (see [`SetEvaluator::below_signature`]).
    below_sigs: HashMap<LayerId, u64>,
    /// The stack below the layer a live stroke paints: (layer, signature, composited maps; the
    /// maps only on the CPU).
    live_below: Option<(LayerId, u64, Option<BelowMaps>)>,
    /// UV island of every triangle, and (built when first needed) of every texel.
    triangle_islands: Arc<Vec<u16>>,
    islands: std::sync::OnceLock<Arc<Vec<u16>>>,
    /// The paths of the mesh's objects, and (while a layer is limited to some) the part every
    /// texel is on.
    objects: Arc<Vec<String>>,
    parts: Option<Arc<PartMap>>,
    /// The seams between islands, and (built when first needed) the islands' aprons.
    seam_edges: Arc<Vec<seams::SeamEdge>>,
    seams: std::sync::OnceLock<Arc<seams::Seams>>,
}

impl SetEvaluator {
    pub fn new(surface: &SurfaceMesh, set: &TextureSet, material: u32) -> Self {
        let [w, h] = surface.texture_size(material, set.resolution);
        let map = Arc::new(TexelMap::build(
            surface,
            material,
            w,
            h,
            DEFAULT_GUTTER_TEXELS,
        ));
        let attrs = Arc::new(SurfaceAttributes::compute(surface, &map));
        let layout = surface.udim_layout(material).cloned();
        let triangle_islands = triangle_islands(surface, material);
        let seam_edges = seams::seam_edges(surface, material, (w, h), &triangle_islands);
        SetEvaluator {
            set: set.id,
            material,
            tile_side: side_of(set.resolution),
            tile: set.resolution,
            tile_cells: tile_cells(layout.as_ref(), set.resolution),
            tile_places: tile_places(layout.as_ref()),
            texel_world: texel_world(surface, material, (w, h)),
            layout,
            map_generation: 0,
            stale: false,
            map,
            attrs,
            baked: None,
            baked_normal: false,
            bake_generation: 0,
            rasters: HashMap::new(),
            sources: HashMap::new(),
            dirty: HashMap::new(),
            gpu_rasters: false,
            replays: HashSet::new(),
            alphas: Arc::new(AlphaLibrary::default()),
            images: Arc::new(ImageLibrary::default()),
            live_edit: HashSet::new(),
            below_sigs: HashMap::new(),
            live_below: None,
            triangle_islands: Arc::new(triangle_islands),
            islands: std::sync::OnceLock::new(),
            objects: Default::default(),
            parts: None,
            seam_edges: Arc::new(seam_edges),
            seams: std::sync::OnceLock::new(),
        }
    }

    /// The mesh has other UVs: everything is built again at the next [`SetEvaluator::sync`].
    pub fn surface_changed(&mut self) {
        self.stale = true;
    }

    /// What the mesh's objects are called: layers are limited to parts by these names.
    pub fn set_objects(&mut self, paths: Arc<Vec<String>>) {
        self.objects = paths;
        self.parts = None;
    }

    /// The part every texel is on, while a layer is limited to some.
    pub fn parts(&self) -> Option<&Arc<PartMap>> {
        self.parts.as_ref()
    }

    /// The seams between this Texture Set's UV islands and the islands' aprons: what filters
    /// and mask blurs read beyond an island's border (see [`seams`]). Built when first needed.
    pub fn seams(&self) -> &Arc<seams::Seams> {
        self.seams.get_or_init(|| {
            Arc::new(seams::Seams::build(
                self.seam_edges.as_ref().clone(),
                (self.map.width(), self.map.height()),
                &self.attrs.valid,
                self.islands(),
                seams::apron_texels(self.tile_side),
                DEFAULT_GUTTER_TEXELS,
            ))
        })
    }

    /// Where a change in `rect` shows across seams to filters and mask blurs reading up to
    /// `reach` texels around a texel: rectangles to composite as well as `rect` (each grown by
    /// the reach, like `rect`). See [`seams::Seams::images`].
    pub fn seam_images(&self, rect: DirtyRect, reach: u32) -> Vec<DirtyRect> {
        if reach == 0 || self.seam_edges.is_empty() {
            return Vec::new();
        }
        self.seams().images_within(rect, reach)
    }

    /// UV island of every texel (1-based; 0 off the surface): filters and mask blurs only
    /// sample texels of the island of the texel they compute. Built when first needed.
    pub fn islands(&self) -> &Arc<Vec<u16>> {
        self.islands.get_or_init(|| {
            let mut out = vec![0u16; self.map.texel_count()];
            for t in 0..self.map.triangle_count() {
                for s in self.map.samples_of(t as u32) {
                    let o = &mut out[s.texel as usize];
                    if *o == 0 {
                        *o = self.triangle_islands.get(t).copied().unwrap_or(0);
                    }
                }
            }
            Arc::new(out)
        })
    }

    /// Switches to GPU-raster mode (see the `gpu_rasters` field): drops CPU rasters and asks
    /// for every raster to be replayed on the GPU.
    pub fn use_gpu_rasters(&mut self) {
        self.gpu_rasters = true;
        self.rasters.clear();
        self.dirty.clear();
        self.request_replay_all();
    }

    /// Replaces the brush alpha library (after resources were added or removed). Rasters
    /// whose strokes use an alpha whose image changed availability are replayed by the caller.
    pub fn set_alphas(&mut self, alphas: Arc<AlphaLibrary>) {
        self.alphas = alphas;
    }

    pub fn alphas(&self) -> &Arc<AlphaLibrary> {
        &self.alphas
    }

    /// Replaces the projection and stencil image library (see [`SetEvaluator::set_alphas`]).
    pub fn set_images(&mut self, images: Arc<ImageLibrary>) {
        self.images = images;
    }

    pub fn images(&self) -> &Arc<ImageLibrary> {
        &self.images
    }

    /// Material slot of the Texture Set this evaluator paints.
    pub fn material(&self) -> u32 {
        self.material
    }

    pub fn gpu_rasters(&self) -> bool {
        self.gpu_rasters
    }

    /// Texels along the longer side of one full tile (a full-size UDIM tile of an atlas, else the
    /// texture): what sizes in the texture are fractions of.
    pub fn tile_side(&self) -> u32 {
        self.tile_side
    }

    /// Each UDIM tile's texel rectangle `[x, y, width, height]` (empty without UDIMs).
    pub fn tile_cells(&self) -> &[[u32; 4]] {
        &self.tile_cells
    }

    /// Each UDIM tile's place in UV space (columns right, rows up), in the order of
    /// [`SetEvaluator::tile_cells`].
    pub fn tile_places(&self) -> &[[u32; 2]] {
        &self.tile_places
    }

    /// What pictures are placed relative to.
    pub fn texture_context(&self) -> TextureContext {
        TextureContext {
            bounds_min: self.attrs.bounds_min,
            bounds_max: self.attrs.bounds_max,
            tile: self.tile,
            texel_world: self.texel_world,
        }
    }

    /// The point of the surface texel `i` shows, as pictures are read at it.
    fn texture_point(&self, i: usize) -> TexturePoint {
        texture_point(
            &self.attrs,
            self.baked.as_deref(),
            &self.tile_cells,
            &self.tile_places,
            i,
        )
    }

    /// Changes whenever the texel map is rebuilt (new resolution or UDIM layout).
    pub fn map_generation(&self) -> u64 {
        self.map_generation
    }

    /// Asks for every known raster to be replayed (the GPU lost or reallocated its copies).
    pub fn request_replay_all(&mut self) {
        self.replays.extend(self.sources.keys().copied());
    }

    /// Rasters to rebuild on the GPU, with the strokes each must hold.
    pub fn take_replays(&mut self) -> Vec<(LayerId, Vec<cadmium_painting::Stroke>)> {
        let ids: Vec<LayerId> = self.replays.drain().collect();
        ids.into_iter()
            .filter_map(|id| self.sources.get(&id).map(|s| (id, s.clone())))
            .collect()
    }

    /// A live stroke starts editing raster `id`; it is reconciled by
    /// [`SetEvaluator::mark_current`] when the stroke is committed. If the raster still awaits
    /// a GPU replay, that replay is returned (its strokes as of now) so it can run *before* the
    /// stroke's dabs.
    pub fn begin_live(&mut self, id: LayerId) -> Option<Vec<cadmium_painting::Stroke>> {
        let pending = self.replays.remove(&id);
        let strokes = self.sources.remove(&id);
        self.live_edit.insert(id);
        if pending { strokes } else { None }
    }

    fn has_raster(&self, id: LayerId) -> bool {
        if self.gpu_rasters {
            self.sources.contains_key(&id) || self.live_edit.contains(&id)
        } else {
            self.rasters.contains_key(&id)
        }
    }

    pub fn map(&self) -> &TexelMap {
        &self.map
    }

    /// The texel map, shared (for background bakes).
    pub fn shared_map(&self) -> Arc<TexelMap> {
        self.map.clone()
    }

    pub fn attributes(&self) -> &Arc<SurfaceAttributes> {
        &self.attrs
    }

    pub fn baked(&self) -> Option<&Arc<BakedMaps>> {
        self.baked.as_ref()
    }

    /// The baked maps when their tangent-space normal map has detail: it is the base the
    /// layer stack's normals are blended onto.
    pub fn baked_normal(&self) -> Option<&BakedMaps> {
        self.baked.as_deref().filter(|_| self.baked_normal)
    }

    /// Changes whenever the surface attributes or baked maps change (GPU caches key on it).
    pub fn bake_generation(&self) -> u64 {
        self.bake_generation
    }

    /// Ids of all paint rasters (CPU-cached, or held on the GPU in GPU-raster mode).
    pub fn raster_ids(&self) -> Vec<LayerId> {
        if self.gpu_rasters {
            self.sources
                .keys()
                .chain(self.live_edit.iter())
                .copied()
                .collect()
        } else {
            self.rasters.keys().copied().collect()
        }
    }

    /// Records that `rect` of raster `id` changed (live painting).
    pub fn mark_raster_dirty(&mut self, id: LayerId, rect: DirtyRect) {
        if rect.is_empty() {
            return;
        }
        let e = self.dirty.entry(id).or_insert(DirtyRect::EMPTY);
        *e = e.union(rect);
    }

    /// Rasters changed since the last call, with the changed region of each.
    pub fn take_dirty_rasters(&mut self) -> Vec<(LayerId, DirtyRect)> {
        self.dirty.drain().collect()
    }

    fn full_rect(&self) -> DirtyRect {
        DirtyRect {
            x0: 0,
            y0: 0,
            x1: self.map.width(),
            y1: self.map.height(),
        }
    }

    /// Installs (or clears) baked mesh maps. Generators re-evaluate on the next sync.
    pub fn set_baked(&mut self, baked: Option<Arc<BakedMaps>>) {
        if baked
            .as_ref()
            .is_some_and(|b| (b.width, b.height) != (self.map.width(), self.map.height()))
        {
            return; // Stale bake from another resolution.
        }
        self.baked_normal = baked.as_ref().is_some_and(|b| b.has_normal_detail());
        self.baked = baked;
        self.bake_generation += 1;
    }

    pub fn target<'a>(&'a self, surface: &'a SurfaceMesh, bvh: &'a Bvh) -> PaintTarget<'a> {
        PaintTarget {
            below: None,
            surface,
            bvh,
            map: &self.map,
            alphas: &self.alphas,
            images: &self.images,
            material: self.material,
        }
    }

    /// A signature of the stack below `layer`: its layers (content, strokes, masks, settings),
    /// the mesh bakes generators read, and the signatures of layers below that themselves read
    /// their lower stack. A layer reading the stack below must be rebuilt when it changes.
    pub fn below_signature(&self, set: &TextureSet, layer: LayerId) -> u64 {
        let Some(below) = set.below(layer) else {
            return 0;
        };
        let mut h = cadmium_painting::ResourceId::of(
            &serde_json::to_vec(&below.layers).unwrap_or_default(),
        )
        .0;
        let mix = |h: &mut u64, v: u64| *h = (*h ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        mix(&mut h, self.bake_generation);
        below.walk(&mut |l, _| {
            if let Some(sig) = self.below_sigs.get(&l.id) {
                mix(&mut h, *sig);
            }
            // (What is written of a layer leaves these out: how the graphs it uses are made, and
            // the pictures laid over a grid of points, which stand here as strokes.)
            let mut content = |text: String| {
                mix(&mut h, cadmium_painting::ResourceId::of(text.as_bytes()).0);
            };
            for graph in l.graph_uses().filter_map(|g| g.flat.as_ref()) {
                content(format!("{graph:?}"));
            }
            let painted = match &l.content {
                LayerContent::Paint { strokes } => strokes.as_slice(),
                _ => &[],
            };
            let masks = l.mask.iter().flat_map(|m| &m.effects);
            let masks = masks.flat_map(|e| match &e.kind {
                MaskEffectKind::Paint { strokes } => strokes.as_slice(),
                _ => &[],
            });
            for warp in painted
                .iter()
                .chain(masks)
                .filter_map(|s| s.options.warp.as_ref())
            {
                content(format!("{warp:?}"));
            }
        });
        h
    }

    /// The stack below `layer` composited for `channels` (finished, straight values; normals not
    /// shaded by height), from the CPU rasters.
    pub fn below_maps(&self, set: &TextureSet, layer: LayerId, channels: &[Channel]) -> BelowMaps {
        let Some(mut below) = set.below(layer) else {
            return BelowMaps::default();
        };
        // Strokes read layer data: normals are not shaded by height or the baked normal map.
        below.height_scale = 0.0;
        let full = self.full_rect();
        BelowMaps {
            channels: channels
                .iter()
                .map(|&c| {
                    let values = par_bands(full, |band| {
                        self.stack_region(&below, &below.layers, &[c], band, None)
                            .pop()
                            .unwrap_or_default()
                    });
                    (c, values)
                })
                .collect(),
        }
    }

    /// Prepares a live stroke on `layer` that reads the stack below it: records the stack's
    /// signature and, on the CPU, composites it for `channels`.
    pub fn begin_below(&mut self, set: &TextureSet, layer: LayerId, channels: &[Channel]) {
        let sig = self.below_signature(set, layer);
        let maps = (!self.gpu_rasters).then(|| self.below_maps(set, layer, channels));
        self.live_below = Some((layer, sig, maps));
    }

    /// Rebuilds layers whose strokes read the stack below them when that stack changed. Returns
    /// whether any was rebuilt (or queued for a GPU replay).
    pub fn refresh_dependents(
        &mut self,
        surface: &SurfaceMesh,
        bvh: &Bvh,
        set: &TextureSet,
    ) -> bool {
        let mut rebuilt = false;
        let mut dependents = Vec::new();
        set.walk(&mut |l, _| {
            if l.samples_below() {
                dependents.push(l.id);
            }
        });
        self.below_sigs.retain(|id, _| dependents.contains(id));
        for id in dependents {
            let sig = self.below_signature(set, id);
            if self.below_sigs.get(&id) == Some(&sig) || self.live_edit.contains(&id) {
                continue;
            }
            if let Some(LayerContent::Paint { strokes }) = set.layer(id).map(|l| &l.content) {
                let strokes = strokes.clone();
                self.replay(surface, bvh, id, &strokes, Some(set));
                rebuilt = true;
            }
        }
        rebuilt
    }

    /// Re-evaluates one layer's paint caches (content and mask paint effects) from its authored
    /// data.
    pub fn rebuild_layer(
        &mut self,
        surface: &SurfaceMesh,
        bvh: &Bvh,
        set: &TextureSet,
        layer: &Layer,
    ) {
        if let LayerContent::Paint { strokes } = &layer.content {
            self.replay_if_changed(surface, bvh, layer.id, strokes, Some(set));
        }
        if let Some(mask) = &layer.mask {
            for e in &mask.effects {
                if let MaskEffectKind::Paint { strokes } = &e.kind {
                    self.replay_if_changed(surface, bvh, e.id, strokes, None);
                }
            }
        }
        self.refresh_dependents(surface, bvh, set);
    }

    /// Paints raster `id` of `layer` (its content, or a paint effect of its mask) anew from its
    /// strokes, whatever it holds. (CPU rasters; with paint on the GPU its replay is an op of
    /// its own.)
    pub fn repaint(
        &mut self,
        surface: &SurfaceMesh,
        bvh: &Bvh,
        set: &TextureSet,
        layer: &Layer,
        id: LayerId,
    ) {
        if let LayerContent::Paint { strokes } = &layer.content
            && layer.id == id
        {
            self.replay(surface, bvh, id, strokes, Some(set));
        }
        for e in layer.mask.iter().flat_map(|m| &m.effects) {
            if let MaskEffectKind::Paint { strokes } = &e.kind
                && e.id == id
            {
                self.replay(surface, bvh, id, strokes, None);
            }
        }
    }

    /// Replays `strokes` unless the cached raster was already built from exactly these
    /// strokes (so editing a mask does not re-rasterize unchanged paint).
    fn replay_if_changed(
        &mut self,
        surface: &SurfaceMesh,
        bvh: &Bvh,
        id: LayerId,
        strokes: &[cadmium_painting::Stroke],
        set: Option<&TextureSet>,
    ) {
        if self.has_raster(id)
            && self
                .sources
                .get(&id)
                .is_some_and(|s| s.as_slice() == strokes)
        {
            return;
        }
        self.replay(surface, bvh, id, strokes, set);
    }

    /// Re-evaluates every layer of `set` whose strokes are not those its rasters were painted from
    /// (the linked copies of a layer that changed).
    pub fn rebuild_changed(&mut self, surface: &SurfaceMesh, bvh: &Bvh, set: &TextureSet) {
        let mut layers = Vec::new();
        set.walk(&mut |l, _| layers.push(l));
        for l in layers {
            if let LayerContent::Paint { strokes } = &l.content
                && !self.live_edit.contains(&l.id)
            {
                self.replay_if_changed(surface, bvh, l.id, strokes, Some(set));
            }
            for e in l.mask.iter().flat_map(|m| &m.effects) {
                if let MaskEffectKind::Paint { strokes } = &e.kind
                    && !self.live_edit.contains(&e.id)
                {
                    self.replay_if_changed(surface, bvh, e.id, strokes, None);
                }
            }
        }
        self.refresh_dependents(surface, bvh, set);
    }

    /// Records that the live-edited rasters of `layer` (its content and mask paint effects)
    /// now match the document, after a live stroke was committed.
    pub fn mark_current(&mut self, layer: &Layer) {
        if let Some((id, sig, _)) = self.live_below.take() {
            if id == layer.id && layer.samples_below() {
                self.below_sigs.insert(id, sig);
            } else if id != layer.id {
                self.live_below = Some((id, sig, None));
            }
        }
        let gpu = self.gpu_rasters;
        let mut note = |id: LayerId, strokes: &[cadmium_painting::Stroke]| {
            let edited = if gpu {
                self.live_edit.remove(&id)
            } else {
                self.rasters.contains_key(&id)
            };
            if edited && !self.sources.contains_key(&id) {
                self.sources.insert(id, strokes.to_vec());
            }
        };
        if let LayerContent::Paint { strokes } = &layer.content {
            note(layer.id, strokes);
        }
        if let Some(mask) = &layer.mask {
            for e in &mask.effects {
                if let MaskEffectKind::Paint { strokes } = &e.kind {
                    note(e.id, strokes);
                }
            }
        }
    }

    /// Rebuilds raster `id` from `strokes`. `set` is given for layer content (not mask effects):
    /// strokes that read the stack below then see it.
    fn replay(
        &mut self,
        surface: &SurfaceMesh,
        bvh: &Bvh,
        id: LayerId,
        strokes: &[cadmium_painting::Stroke],
        set: Option<&TextureSet>,
    ) {
        let reads_below = strokes
            .iter()
            .any(|s| s.options.sample_all && s.tool.reads_layer());
        let set = set.filter(|_| reads_below);
        if let Some(set) = set {
            let sig = self.below_signature(set, id);
            self.below_sigs.insert(id, sig);
        }
        if self.gpu_rasters {
            self.live_edit.remove(&id);
            self.sources.insert(id, strokes.to_vec());
            self.replays.insert(id);
            return;
        }
        let below = set.map(|set| {
            let mut channels: Vec<Channel> = strokes
                .iter()
                .filter(|s| s.options.sample_all)
                .flat_map(|s| s.values.keys().copied())
                .collect();
            channels.sort();
            channels.dedup();
            self.below_maps(set, id, &channels)
        });
        let mut raster = self
            .rasters
            .remove(&id)
            .unwrap_or_else(|| LayerRaster::new(self.map.width(), self.map.height()));
        raster.clear();
        rasterize_strokes(
            PaintTarget {
                below: below.as_ref(),
                surface,
                bvh,
                map: &self.map,
                alphas: &self.alphas,
                images: &self.images,
                material: self.material,
            },
            strokes,
            &mut raster,
        );
        self.rasters.insert(id, raster);
        self.sources.insert(id, strokes.to_vec());
        let full = self.full_rect();
        self.mark_raster_dirty(id, full);
    }

    /// What `strokes` paint as a mask (the value a mask's paint effect holds), for every texel:
    /// rasterized here on the CPU, whoever keeps the Texture Set's rasters.
    pub fn rasterize_coverage(
        &self,
        surface: &SurfaceMesh,
        bvh: &Bvh,
        strokes: &[cadmium_painting::Stroke],
    ) -> Vec<f32> {
        let mut raster = LayerRaster::new(self.map.width(), self.map.height());
        rasterize_strokes(
            PaintTarget {
                below: None,
                surface,
                bvh,
                map: &self.map,
                alphas: &self.alphas,
                images: &self.images,
                material: self.material,
            },
            strokes,
            &mut raster,
        );
        match raster.channel(Channel::Opacity) {
            // Premultiplied grey: the value times its coverage, over a black mask.
            Some(px) => px.iter().map(|p| p.x).collect(),
            None => vec![0.0; self.map.texel_count()],
        }
    }

    /// Brings caches in line with `set`: rebuilds everything on a resolution change, builds what
    /// is missing or stale, and drops caches of removed layers and effects.
    pub fn sync(&mut self, surface: &SurfaceMesh, bvh: &Bvh, set: &TextureSet) {
        let [w, h] = surface.texture_size(self.material, set.resolution);
        self.tile_side = side_of(set.resolution);
        self.tile = set.resolution;
        let layout = surface.udim_layout(self.material);
        self.tile_cells = tile_cells(layout, set.resolution);
        self.tile_places = tile_places(layout);
        if std::mem::take(&mut self.stale)
            || (w, h) != (self.map.width(), self.map.height())
            || layout != self.layout.as_ref()
        {
            self.layout = layout.cloned();
            self.map_generation += 1;
            self.map = Arc::new(TexelMap::build(
                surface,
                self.material,
                w,
                h,
                DEFAULT_GUTTER_TEXELS,
            ));
            self.attrs = Arc::new(SurfaceAttributes::compute(surface, &self.map));
            self.texel_world = texel_world(surface, self.material, (w, h));
            self.triangle_islands = Arc::new(triangle_islands(surface, self.material));
            self.islands = std::sync::OnceLock::new();
            self.seam_edges = Arc::new(seams::seam_edges(
                surface,
                self.material,
                (w, h),
                &self.triangle_islands,
            ));
            self.seams = std::sync::OnceLock::new();
            self.parts = None;
            self.rasters.clear();
            self.sources.clear();
            self.dirty.clear();
            self.replays.clear();
            self.live_edit.clear();
            self.baked = None;
            self.bake_generation += 1;
        }
        let mut live: HashSet<LayerId> = HashSet::new();
        let mut layers: Vec<&Layer> = Vec::new();
        set.walk(&mut |l, _| layers.push(l));
        if !layers.iter().any(|l| l.parts.is_some()) {
            self.parts = None;
        } else if self.parts.is_none() {
            self.parts = Some(Arc::new(PartMap::build(surface, &self.map, &self.objects)));
        }
        for layer in layers {
            live.insert(layer.id);
            if let LayerContent::Paint { strokes } = &layer.content
                && !self.has_raster(layer.id)
            {
                self.replay(surface, bvh, layer.id, strokes, Some(set));
            }
            if let Some(mask) = &layer.mask {
                for e in &mask.effects {
                    live.insert(e.id);
                    if let MaskEffectKind::Paint { strokes } = &e.kind
                        && !self.has_raster(e.id)
                    {
                        self.replay(surface, bvh, e.id, strokes, None);
                    }
                }
            }
        }
        self.rasters.retain(|id, _| live.contains(id));
        self.sources.retain(|id, _| live.contains(id));
        self.dirty.retain(|id, _| live.contains(id));
        self.replays.retain(|id| live.contains(id));
        self.live_edit.retain(|id| live.contains(id));
        self.refresh_dependents(surface, bvh, set);
    }

    /// A cached paint raster (paint layer or mask paint effect).
    pub fn raster(&self, id: LayerId) -> Option<&LayerRaster> {
        self.rasters.get(&id)
    }

    /// Mutable access to a paint raster for live painting.
    pub fn raster_mut(&mut self, id: LayerId) -> &mut LayerRaster {
        let (w, h) = (self.map.width(), self.map.height());
        self.sources.remove(&id);
        self.rasters
            .entry(id)
            .or_insert_with(|| LayerRaster::new(w, h))
    }

    /// Splits the borrow so a live stroke can read the map while writing a raster.
    pub fn target_and_raster<'a>(
        &'a mut self,
        surface: &'a SurfaceMesh,
        bvh: &'a Bvh,
        id: LayerId,
    ) -> (PaintTarget<'a>, &'a mut LayerRaster) {
        let (w, h) = (self.map.width(), self.map.height());
        self.sources.remove(&id);
        let raster = self
            .rasters
            .entry(id)
            .or_insert_with(|| LayerRaster::new(w, h));
        (
            PaintTarget {
                surface,
                bvh,
                map: &self.map,
                alphas: &self.alphas,
                images: &self.images,
                material: self.material,
                below: self
                    .live_below
                    .as_ref()
                    .filter(|(l, _, _)| *l == id)
                    .and_then(|(_, _, maps)| maps.as_ref()),
            },
            raster,
        )
    }

    /// Composites `channel` over the whole texture, in parallel. Values are straight (not
    /// premultiplied), linear, with `w = 1`.
    pub fn composite(&self, set: &TextureSet, channel: Channel) -> Vec<Vec4> {
        let full = DirtyRect {
            x0: 0,
            y0: 0,
            x1: self.map.width(),
            y1: self.map.height(),
        };
        par_bands(full, |band| self.composite_rect(set, channel, band))
    }

    /// Composites `channel` for `rect` only, row-major within the rectangle.
    pub fn composite_rect(&self, set: &TextureSet, channel: Channel, rect: DirtyRect) -> Vec<Vec4> {
        self.composite_rect_channels(set, &[channel], rect)
            .pop()
            .unwrap_or_default()
    }

    /// Composites several channels for `rect`, evaluating each layer mask only once. The normal
    /// channel includes the detail of the height channel (see [`height_normal`]) on top of the
    /// baked normal map.
    pub fn composite_rect_channels(
        &self,
        set: &TextureSet,
        channels: &[Channel],
        rect: DirtyRect,
    ) -> Vec<Vec<Vec4>> {
        let mut out = self.stack_region(set, &set.layers, channels, rect, None);
        if let Some(k) = channels.iter().position(|&c| c == Channel::Normal) {
            self.mix_normal_detail(set, rect, &mut out[k]);
        }
        out
    }

    /// Whether the height channel shades the normal map: the set has height content and a
    /// non-zero height scale. (The GPU skips the height pass under the same condition.)
    pub fn height_shades_normal(&self, set: &TextureSet) -> bool {
        if set.height_scale <= 0.0 {
            return false;
        }
        let masks = HashMap::new();
        let mut program = Vec::new();
        self.compile(
            &set.layers,
            Channel::Height,
            &masks,
            &mut program,
            None,
            false,
        );
        program
            .iter()
            .any(|op| matches!(op, Op::Layer { .. } | Op::Filter { .. }))
    }

    /// Finishes composited normals `normals` over `rect`: the height channel's detail is
    /// applied, then the result is blended onto the baked normal map (both reoriented normal
    /// blends).
    fn mix_normal_detail(&self, set: &TextureSet, rect: DirtyRect, normals: &mut [Vec4]) {
        self.mix_normals(set, rect, normals, self.baked_normal());
    }

    fn mix_normals(
        &self,
        set: &TextureSet,
        rect: DirtyRect,
        normals: &mut [Vec4],
        baked: Option<&BakedMaps>,
    ) {
        let shade = self.height_shades_normal(set);
        if !shade {
            if let Some(b) = baked {
                let (w, rw) = (self.map.width() as usize, (rect.x1 - rect.x0) as usize);
                for y in rect.y0..rect.y1 {
                    for x in rect.x0..rect.x1 {
                        let k = (y - rect.y0) as usize * rw + (x - rect.x0) as usize;
                        let base = b.normal_at(y as usize * w + x as usize);
                        let n = reoriented_blend(base, normals[k].truncate());
                        normals[k] = finish(n.extend(1.0), Channel::Normal);
                    }
                }
            }
            return;
        }
        let (w, h) = (self.map.width(), self.map.height());
        // Heights one texel around the rectangle (for central differences).
        let e = DirtyRect {
            x0: rect.x0.saturating_sub(1),
            y0: rect.y0.saturating_sub(1),
            x1: (rect.x1 + 1).min(w),
            y1: (rect.y1 + 1).min(h),
        };
        let heights = self
            .stack_region(set, &set.layers, &[Channel::Height], e, None)
            .pop()
            .unwrap_or_default();
        let ew = (e.x1 - e.x0) as usize;
        let at = |x: u32, y: u32| heights[(y - e.y0) as usize * ew + (x - e.x0) as usize].x;
        let rw = (rect.x1 - rect.x0) as usize;
        for y in rect.y0..rect.y1 {
            for x in rect.x0..rect.x1 {
                let k = (y - rect.y0) as usize * rw + (x - rect.x0) as usize;
                let tile = self.tile_cells.iter().copied().find(|&[tx, ty, tw, th]| {
                    (tx..tx + tw).contains(&x) && (ty..ty + th).contains(&y)
                });
                let tile = tile.unwrap_or([0, 0, w, h]);
                let detail = height_normal(at, x, y, tile, set.height_scale);
                let mut n = finish(
                    reoriented_blend(normals[k].truncate(), detail).extend(1.0),
                    Channel::Normal,
                );
                if let Some(b) = baked {
                    let base = b.normal_at((y * w + x) as usize);
                    n = finish(
                        reoriented_blend(base, n.truncate()).extend(1.0),
                        Channel::Normal,
                    );
                }
                normals[k] = n;
            }
        }
    }

    /// Finished values of `channels` over `rect` (row-major per channel) for the stack `layers`
    /// of `root`, or, with `stop`, the stack's result just above that layer. Filters read texels
    /// around each one, so the stack is evaluated over `rect` grown by their reach and cut back.
    fn stack_region(
        &self,
        root: &TextureSet,
        layers: &[Layer],
        channels: &[Channel],
        rect: DirtyRect,
        stop: Option<Stop>,
    ) -> Vec<Vec<Vec4>> {
        let none = HashMap::new();
        let margin = channels
            .iter()
            .map(|&c| {
                let mut program = Vec::new();
                self.compile(layers, c, &none, &mut program, stop, false);
                program.iter().map(|op| self.op_reach(op)).sum::<u32>()
            })
            .max()
            .unwrap_or(0);
        let e = self.grow(rect, margin);
        let mut masks = HashMap::new();
        self.evaluate_masks(root, layers, e, &mut masks, stop, false);
        channels
            .iter()
            .map(|&c| {
                let mut program = Vec::new();
                self.compile(layers, c, &masks, &mut program, stop, false);
                crop(self.run(root, layers, &program, c, e), e, rect)
            })
            .collect()
    }

    /// What the layers of `set` from `first` on (in its list) lay over those below them, for
    /// `channel`: per texel their value, and in `w` how far they cover it. Laid over the same layers
    /// as Normal, it comes to what they come to, whatever their blend modes and filters do.
    pub fn lift(&self, set: &TextureSet, first: usize, channel: Channel) -> Vec<Vec4> {
        let first = first.min(set.layers.len());
        let below = self.raw(set, first, first, channel);
        let with = self.raw(set, first, set.layers.len(), channel);
        below
            .into_iter()
            .zip(with)
            .map(|(b, w)| lifted(b, w, channel))
            .collect()
    }

    /// The running values of `channel` after the first `end` layers of `set`, not finished, `w`
    /// being how far those from `first` on cover the texel.
    fn raw(&self, set: &TextureSet, first: usize, end: usize, channel: Channel) -> Vec<Vec4> {
        let none = HashMap::new();
        let program = self.covering(set, first, end, channel, &none);
        let margin = program.iter().map(|op| self.op_reach(op)).sum();
        let layers = &set.layers[..end];
        par_bands(self.full_rect(), |rect| {
            let e = self.grow(rect, margin);
            let mut masks = HashMap::new();
            self.evaluate_masks(set, layers, e, &mut masks, None, false);
            let program = self.covering(set, first, end, channel, &masks);
            crop(self.run_raw(set, layers, &program, channel, e), e, rect)
        })
    }

    /// The program of [`SetEvaluator::raw`].
    fn covering<'a>(
        &'a self,
        set: &'a TextureSet,
        first: usize,
        end: usize,
        channel: Channel,
        masks: &'a HashMap<LayerId, Vec<f32>>,
    ) -> Vec<Op<'a>> {
        let mut program = Vec::new();
        let (below, over) = set.layers[..end].split_at(first);
        self.compile(below, channel, masks, &mut program, None, false);
        program.push(Op::Cover);
        self.compile(over, channel, masks, &mut program, None, false);
        program
    }

    /// The *plain* stack of `layers` below layer `before` over `rect`, for `channel`: the
    /// running values there (`finished`: the finished ones) without the filters that read
    /// around a texel and without stack anchors. It is what a filter reads across a seam (the
    /// GPU computes it by running the program at the texel across, where it has no fields).
    fn plain_region(
        &self,
        root: &TextureSet,
        layers: &[Layer],
        channel: Channel,
        rect: DirtyRect,
        before: LayerId,
        finished: bool,
    ) -> Vec<Vec4> {
        let stop = Some(Stop::Before(before));
        let mut masks = HashMap::new();
        self.evaluate_masks(root, layers, rect, &mut masks, stop, true);
        let mut program = Vec::new();
        self.compile(layers, channel, &masks, &mut program, stop, true);
        let values = self.run_raw(root, layers, &program, channel, rect);
        if finished {
            values.into_iter().map(|v| finish(v, channel)).collect()
        } else {
            values
        }
    }

    /// What filter layer `layer` reads across seams from region `e`: the plain stack below it
    /// (see [`SetEvaluator::plain_region`]) over a rectangle around the texels that the apron
    /// texels of `e` (no further than `reach` from their edges) stand for.
    #[allow(clippy::too_many_arguments)]
    fn remote(
        &self,
        root: &TextureSet,
        layers: &[Layer],
        layer: LayerId,
        channel: Channel,
        e: DirtyRect,
        reach: f32,
        finished: bool,
    ) -> Remote {
        let mut rect = DirtyRect::EMPTY;
        let seams = self.seams();
        if !seams.is_empty() {
            let (islands, w) = (self.islands(), self.map.width());
            for y in e.y0..e.y1 {
                for x in e.x0..e.x1 {
                    if let Some((j, _)) = seams.source(x, y, reach, &self.attrs.valid, islands) {
                        let (jx, jy) = (j as u32 % w, j as u32 / w);
                        rect = rect.union(DirtyRect {
                            x0: jx,
                            y0: jy,
                            x1: jx + 1,
                            y1: jy + 1,
                        });
                    }
                }
            }
        }
        let values = if rect.is_empty() {
            Vec::new()
        } else {
            self.plain_region(root, layers, channel, rect, layer, finished)
        };
        Remote { rect, values }
    }

    /// What a filter at texel `i` reads at texel `(x, y)`: the texel's place in region `e` when
    /// it is on `i`'s island, the value across the seam when it is in that island's apron.
    fn around(
        &self,
        e: DirtyRect,
        i: usize,
        x: i64,
        y: i64,
        reach: f32,
        remote: &Remote,
    ) -> Option<Around> {
        let (w, h) = (self.map.width() as i64, self.map.height() as i64);
        let islands = self.islands();
        if x < 0 || y < 0 || x >= w || y >= h || islands[i] == 0 {
            return None;
        }
        let j = (y * w + x) as usize;
        if self.attrs.valid[j] && islands[j] == islands[i] {
            let inside = x >= e.x0 as i64 && x < e.x1 as i64 && y >= e.y0 as i64 && y < e.y1 as i64;
            return inside.then(|| {
                Around::Here(
                    (y as u32 - e.y0) as usize * (e.x1 - e.x0) as usize
                        + (x as u32 - e.x0) as usize,
                )
            });
        }
        let (source, owner) =
            self.seams()
                .source(x as u32, y as u32, reach, &self.attrs.valid, islands)?;
        if owner != islands[i] {
            return None;
        }
        remote.get(self.map.width(), source).map(Around::Across)
    }

    /// Texels op `op` reads around each texel, along each axis.
    fn op_reach(&self, op: &Op<'_>) -> u32 {
        match op {
            Op::Filter { kind, .. } => match *kind {
                FilterKind::Emboss { radius, .. } => filter::tap_reach(radius, self.tile_side),
                // (Its normals are evaluated over their own region, a texel wider.)
                FilterKind::NormalToHeight { radius, .. } => {
                    filter::blur_reach(radius, self.tile_side)
                }
                // Height to normal reads heights evaluated over their own region.
                _ => kind
                    .radius()
                    .map_or(0, |r| filter::blur_reach(r, self.tile_side)),
            },
            _ => 0,
        }
    }

    /// `rect` grown by `margin` texels on every side, within the texture.
    fn grow(&self, rect: DirtyRect, margin: u32) -> DirtyRect {
        DirtyRect {
            x0: rect.x0.saturating_sub(margin),
            y0: rect.y0.saturating_sub(margin),
            x1: (rect.x1 + margin).min(self.map.width()),
            y1: (rect.y1 + margin).min(self.map.height()),
        }
    }

    /// Mask values over `rect` (row-major) for every visible masked layer of `layers` composited
    /// up to `stop` (see [`SetEvaluator::compile`]). Returns whether `stop` was reached.
    fn evaluate_masks(
        &self,
        root: &TextureSet,
        layers: &[Layer],
        rect: DirtyRect,
        out: &mut HashMap<LayerId, Vec<f32>>,
        stop: Option<Stop>,
        plain: bool,
    ) -> bool {
        let width = self.map.width() as usize;
        for layer in layers {
            if stop == Some(Stop::Before(layer.id)) {
                return true;
            }
            if !layer.props.visible || layer.props.opacity <= 0.0 || layer.guide {
                if stop.is_some_and(|s| subtree_contains(layer, s.layer())) {
                    return true;
                }
                continue;
            }
            // A group cut short by `stop` is never finished, so its mask is not needed.
            let cut = stop.is_some_and(|s| {
                (s.layer() != layer.id || matches!(s, Stop::Before(_)))
                    && subtree_contains(layer, s.layer())
            });
            if !cut {
                let mask = layer
                    .mask
                    .as_ref()
                    .and_then(|m| self.mask_eval(root, layer.id, m, rect, plain));
                // The parts of the model it is on.
                let parts = layer.parts.as_ref().zip(self.parts.as_deref());
                let parts = parts.map(|(p, map)| (map.shown(p), &map.texels));
                if mask.is_some() || parts.is_some() {
                    let values = (rect.y0..rect.y1)
                        .flat_map(|y| {
                            (rect.x0..rect.x1).map(move |x| y as usize * width + x as usize)
                        })
                        .map(|i| match &parts {
                            Some((shown, texels)) if !shown[usize::from(texels[i])] => 0.0,
                            _ => mask.as_ref().map_or(1.0, |m| m.value(i)),
                        })
                        .collect();
                    out.insert(layer.id, values);
                }
            }
            if let LayerContent::Group { children } = &layer.content
                && self.evaluate_masks(root, children, rect, out, stop, plain)
            {
                return true;
            }
            if stop == Some(Stop::After(layer.id)) {
                return true;
            }
        }
        false
    }

    /// Runs a channel program (of `layers` in `root`) over region `e`, op by op; returns the
    /// finished values.
    fn run(
        &self,
        root: &TextureSet,
        layers: &[Layer],
        program: &[Op<'_>],
        channel: Channel,
        e: DirtyRect,
    ) -> Vec<Vec4> {
        self.run_raw(root, layers, program, channel, e)
            .into_iter()
            .map(|v| finish(v, channel))
            .collect()
    }

    /// As [`SetEvaluator::run`], returning the running values as the last op leaves them (what
    /// a filter above it reads).
    fn run_raw(
        &self,
        root: &TextureSet,
        layers: &[Layer],
        program: &[Op<'_>],
        channel: Channel,
        e: DirtyRect,
    ) -> Vec<Vec4> {
        let n = ((e.x1 - e.x0) * (e.y1 - e.y0)) as usize;
        let default = channel.default_value();
        if program.is_empty() {
            // Nothing writes this channel: it is the default everywhere.
            return vec![default; n];
        }
        let (width, ew) = (self.map.width() as usize, (e.x1 - e.x0) as usize);
        let global = |k: usize| (e.y0 as usize + k / ew) * width + e.x0 as usize + k % ew;
        let mut acc = vec![default; n];
        // What is below each group that is open, and whether it is in one put together by itself.
        let mut stack: Vec<(Vec<Vec4>, bool)> = Vec::new();
        let mut alone = false;
        let lay = |alone: bool| if alone { blend::blend_alone } else { blend };
        for op in program {
            match op {
                Op::Layer {
                    src: Src::Graph(g),
                    blend: mode,
                    opacity,
                    mask,
                } => {
                    let reads = &g.graph.program.below;
                    let below: Vec<Vec<Vec4>> = reads
                        .iter()
                        .map(|&(c, blur)| {
                            if c == channel && blur <= 0.0 {
                                let now = |v: &Vec4| if alone { blend::seen(*v, c) } else { *v };
                                acc.iter().map(|v| finish(now(v), c)).collect()
                            } else {
                                self.graph_below(root, layers, g, c, blur, e)
                            }
                        })
                        .collect();
                    let mut here = vec![Vec4::ZERO; reads.len()];
                    let mut out = Vec::new();
                    for (k, a) in acc.iter_mut().enumerate() {
                        let alpha = opacity * mask.map_or(1.0, |m| m[k]);
                        if alpha <= 0.0 {
                            continue;
                        }
                        for (h, b) in here.iter_mut().zip(&below) {
                            *h = b[k];
                        }
                        let i = global(k);
                        let surface = surface_point(&self.attrs, self.baked.as_deref(), i);
                        let mut cover =
                            g.graph
                                .run(&self.texture_point(i), &surface, &here, &mut out);
                        if let Some(m) = g.mask {
                            cover *= out[m].x.clamp(0.0, 1.0);
                        }
                        if cover > 0.0 {
                            *a = lay(alone)(*a, out[g.value], *mode, cover * alpha, channel);
                        }
                    }
                }
                Op::Layer {
                    src,
                    blend: mode,
                    opacity,
                    mask,
                } => {
                    for (k, a) in acc.iter_mut().enumerate() {
                        let (value, coverage) = match src {
                            // (Above.)
                            Src::Graph(_) => continue,
                            Src::Fill(v) => (*v, 1.0),
                            Src::Texture(t) => {
                                let at = t.0.coords(&self.texture_point(global(k)));
                                t.1.value(&at)
                            }
                            Src::Paint(px) => {
                                let p = px[global(k)];
                                if p.w <= 1e-6 {
                                    continue;
                                }
                                (p / p.w, p.w)
                            }
                        };
                        let alpha = coverage * opacity * mask.map_or(1.0, |m| m[k]);
                        if alpha > 0.0 {
                            *a = lay(alone)(*a, value, *mode, alpha, channel);
                        }
                    }
                }
                Op::Cover => acc.iter_mut().for_each(|a| a.w = 0.0),
                Op::Push { by_itself } => {
                    stack.push((acc.clone(), alone));
                    if *by_itself {
                        acc.fill(default.truncate().extend(0.0));
                        alone = true;
                    }
                }
                Op::Pop {
                    opacity,
                    mask,
                    blend: mode,
                } => {
                    let below;
                    (below, alone) = stack.pop().unwrap_or_else(|| (vec![default; n], false));
                    for (k, a) in acc.iter_mut().enumerate() {
                        let alpha = opacity * mask.map_or(1.0, |m| m[k]);
                        *a = match mode {
                            Some(mode) if a.w * alpha > 0.0 => {
                                lay(alone)(below[k], *a, *mode, a.w * alpha, channel)
                            }
                            Some(_) => below[k],
                            None if alone => blend::fade_alone(below[k], *a, alpha),
                            None => below[k].lerp(*a, alpha),
                        };
                    }
                }
                Op::Filter {
                    kind,
                    blend: mode,
                    opacity,
                    mask,
                    layer,
                } => {
                    // (What a filter reads around a texel has to have a value where nothing is.)
                    let shown: Vec<Vec4>;
                    let from = if alone && kind.reads_neighbours() {
                        shown = acc.iter().map(|v| blend::seen(*v, channel)).collect();
                        &shown
                    } else {
                        &acc
                    };
                    let filtered = self.apply_filter(root, layers, *layer, kind, channel, from, e);
                    for (k, a) in acc.iter_mut().enumerate() {
                        let alpha = opacity * mask.map_or(1.0, |m| m[k]);
                        if alpha > 0.0 {
                            // (It changes what is there, and covers nothing more.)
                            let cover = a.w;
                            *a = blend(*a, filtered[k], *mode, alpha, channel);
                            if alone {
                                a.w = cover;
                            }
                        }
                    }
                }
            }
        }
        if alone {
            // (It ended in a group: this is what is seen of it.)
            acc.iter_mut().for_each(|v| *v = blend::seen(*v, channel));
        }
        acc
    }

    /// What a graph in a fill reads below it: the finished values of `channel` there over region
    /// `e`, blurred over `blur`. (Across a seam, where the plain stack is evaluated, as they are.)
    fn graph_below(
        &self,
        root: &TextureSet,
        layers: &[Layer],
        g: &GraphSource,
        channel: Channel,
        blur: f32,
        e: DirtyRect,
    ) -> Vec<Vec4> {
        if g.plain {
            return self.plain_region(root, layers, channel, e, g.layer, true);
        }
        let under = |rect| {
            self.stack_region(root, layers, &[channel], rect, Some(Stop::Before(g.layer)))
                .pop()
                .unwrap_or_default()
        };
        if blur <= 0.0 {
            return under(e);
        }
        let around = self.grow(e, filter::blur_reach(blur, self.tile_side));
        let values = under(around);
        let r = blur * self.tile_side as f32;
        let reach = filter::blur_apron(r, filter::field_spacing(r), DEFAULT_GUTTER_TEXELS);
        let remote = self.remote(root, layers, g.layer, channel, around, reach, true);
        crop(
            self.blurred(&values, around, blur, &|v| v, &remote),
            around,
            e,
        )
    }

    /// The graph `flat` of a fill, laid by `placement`, for one channel; `None` if it does not give
    /// it.
    fn graph_source(
        &self,
        flat: &Flat,
        placement: &cadmium_painting::TexturePlacement,
        channel: Channel,
        layer: LayerId,
        plain: bool,
    ) -> Option<GraphSource> {
        if !flat.gives(channel) {
            return None;
        }
        let program = Program::of_fill(flat, &[channel]).ok()?;
        let at = |c| program.outputs.iter().position(|(o, _)| *o == c);
        let (value, mask) = (at(Some(channel))?, at(None));
        Some(GraphSource {
            graph: self.prepared_graph(program, placement),
            value,
            mask,
            layer,
            plain,
        })
    }

    fn prepared_graph(
        &self,
        program: Program,
        placement: &cadmium_painting::TexturePlacement,
    ) -> PreparedGraph {
        PreparedGraph::new(
            program,
            placement,
            Setting {
                ctx: &self.texture_context(),
                images: &self.images,
            },
        )
    }

    /// `kind` (filter layer `layer` in `layers` of `root`) applied to the running result `acc`
    /// of `channel` over region `e`.
    #[allow(clippy::too_many_arguments)]
    fn apply_filter(
        &self,
        root: &TextureSet,
        layers: &[Layer],
        layer: LayerId,
        kind: &FilterKind,
        channel: Channel,
        acc: &[Vec4],
        e: DirtyRect,
    ) -> Vec<Vec4> {
        let each = |f: &dyn Fn(Vec4) -> Vec4| acc.iter().map(|&v| f(v)).collect();
        let gutter = DEFAULT_GUTTER_TEXELS;
        // What a blur of `radius` reads across seams.
        let beyond = |radius: f32| {
            let r = radius * self.tile_side as f32;
            let reach = filter::blur_apron(r, filter::field_spacing(r), gutter);
            self.remote(root, layers, layer, channel, e, reach, false)
        };
        match *kind {
            FilterKind::NormalToHeight { strength, radius } => {
                // The finished normals of the stack below the filter, one texel around.
                let around = self.grow(e, 1);
                let normals = self
                    .stack_region(
                        root,
                        layers,
                        &[Channel::Normal],
                        around,
                        Some(Stop::Before(layer)),
                    )
                    .pop()
                    .unwrap_or_default();
                let reach = filter::tap_apron(1, gutter);
                let remote = self.remote(root, layers, layer, Channel::Normal, around, reach, true);
                let flat = Vec4::new(0.0, 0.0, 1.0, 1.0);
                // The divergence of the slopes they describe...
                let divergence: Vec<Vec4> = (0..acc.len())
                    .map(|k| {
                        let (x, y, i) = self.region_texel(e, k);
                        let read = |dx: i64, dy: i64| {
                            let found = self.around(
                                around,
                                i,
                                x as i64 + dx,
                                y as i64 + dy,
                                reach,
                                &remote,
                            );
                            match found {
                                Some(Around::Here(j)) => Some(normals[j]),
                                Some(Around::Across(v)) => Some(v),
                                None => None,
                            }
                        };
                        let centre = read(0, 0).unwrap_or(flat);
                        let side = self.tile_side_of(self.region_texel(e, k).2);
                        let at = |dx: i64, dy: i64| {
                            filter::normal_slope(read(dx, dy).unwrap_or(centre).truncate(), side)
                        };
                        Vec4::splat(filter::slope_divergence([
                            at(-1, 0),
                            at(1, 0),
                            at(0, -1),
                            at(0, 1),
                        ]))
                    })
                    .collect();
                // ...summed over every scale up to the radius is the height.
                let mut height = vec![0.0f32; acc.len()];
                for octave in filter::height_octaves(radius) {
                    let blurred = self.spread(&divergence, e, octave);
                    for (k, h) in height.iter_mut().enumerate() {
                        let (_, _, i) = self.region_texel(e, k);
                        let r = octave * self.tile_side_of(i);
                        *h += filter::height_octave_weight(r) * blurred[k].x;
                    }
                }
                acc.iter()
                    .zip(height)
                    .map(|(v, h)| {
                        let h = h * strength;
                        Vec4::new(h, h, h, v.w)
                    })
                    .collect()
            }
            FilterKind::Blur { radius } => self.blurred(acc, e, radius, &|v| v, &beyond(radius)),
            FilterKind::Sharpen { radius, amount } => {
                let blurred = self.blurred(acc, e, radius, &|v| v, &beyond(radius));
                acc.iter()
                    .zip(blurred)
                    .map(|(&v, b)| v + (v - b) * amount)
                    .collect()
            }
            FilterKind::HighPass { radius } => {
                let blurred = self.blurred(acc, e, radius, &|v| v, &beyond(radius));
                acc.iter()
                    .zip(blurred)
                    .map(|(&v, b)| filter::high_pass(v, b, channel))
                    .collect()
            }
            FilterKind::Bevel { width, threshold } => {
                let input = move |v| filter::bevel_input(v, threshold);
                let blurred = self.blurred(acc, e, width, &input, &beyond(width));
                acc.iter()
                    .zip(blurred)
                    .map(|(&v, b)| filter::bevel(v, b, threshold))
                    .collect()
            }
            FilterKind::Levels { low, high, gamma } => {
                each(&|v| filter::levels_filter(v, channel, low, high, gamma))
            }
            FilterKind::ColorCorrection {
                hue,
                saturation,
                brightness,
                contrast,
            } => {
                each(&|v| filter::color_correct(v, channel, hue, saturation, brightness, contrast))
            }
            FilterKind::GradientMap { stops, count } => {
                each(&|v| filter::gradient_map(v, channel, &stops, count))
            }
            FilterKind::Emboss {
                radius,
                angle,
                strength,
            } => {
                let reach = filter::tap_apron(filter::tap_reach(radius, self.tile_side), gutter);
                let remote = self.remote(root, layers, layer, channel, e, reach, false);
                (0..acc.len())
                    .map(|k| {
                        let (x, y, i) = self.region_texel(e, k);
                        let r = radius * self.tile_side_of(i);
                        let (ox, oy) = filter::emboss_offset(r, angle);
                        let at = |dx: i64, dy: i64| match self.around(
                            e,
                            i,
                            x as i64 + dx,
                            y as i64 + dy,
                            reach,
                            &remote,
                        ) {
                            Some(Around::Here(j)) => acc[j],
                            Some(Around::Across(v)) => v,
                            None => acc[k],
                        };
                        filter::emboss(acc[k], at(ox, oy), at(-ox, -oy), strength, channel)
                    })
                    .collect()
            }
            FilterKind::HeightToNormal { strength } => {
                // The finished height of the stack below the filter, one texel around.
                let h = self.grow(e, 1);
                let heights = self
                    .stack_region(
                        root,
                        layers,
                        &[Channel::Height],
                        h,
                        Some(Stop::Before(layer)),
                    )
                    .pop()
                    .unwrap_or_default();
                let reach = filter::tap_apron(1, gutter);
                let remote = self.remote(root, layers, layer, Channel::Height, h, reach, true);
                (0..acc.len())
                    .map(|k| {
                        let (x, y, i) = self.region_texel(e, k);
                        let read = |dx: i64, dy: i64| match self.around(
                            h,
                            i,
                            x as i64 + dx,
                            y as i64 + dy,
                            reach,
                            &remote,
                        ) {
                            Some(Around::Here(j)) => Some(heights[j].x),
                            Some(Around::Across(v)) => Some(v.x),
                            None => None,
                        };
                        let centre = read(0, 0);
                        let at = |dx: i64, dy: i64| read(dx, dy).or(centre).unwrap_or(0.0);
                        let slopes = [at(-1, 0), at(1, 0), at(0, -1), at(0, 1)];
                        let side = self.tile_side_of(self.region_texel(e, k).2);
                        filter::height_to_normal(acc[k], slopes, side, strength)
                    })
                    .collect()
            }
        }
    }

    /// Texel `k` of region `e`: its coordinates and index in the texture.
    fn region_texel(&self, e: DirtyRect, k: usize) -> (u32, u32, usize) {
        let ew = (e.x1 - e.x0) as usize;
        let (x, y) = (e.x0 + (k % ew) as u32, e.y0 + (k / ew) as u32);
        (x, y, (y * self.map.width() + x) as usize)
    }

    /// Texels along the longer side of the UDIM tile texel `i` is in.
    fn tile_side_of(&self, i: usize) -> f32 {
        cell_side(&self.tile_cells, self.tile_side as f32, self.map.width(), i)
    }

    /// A blur of `input(values)` over region `e`, read back at every texel (see
    /// [`filter`]): averaged into lattice cells per UV island, blurred along rows then columns
    /// over each island and its apron, and interpolated from the cells of a texel's island.
    /// `remote` is what the aprons in `e` stand for. Texels off the surface (or without cells
    /// of their island around) keep `input(value)`. The GPU's field passes in `composite.wgsl`
    /// compute the same.
    fn blurred(
        &self,
        values: &[Vec4],
        e: DirtyRect,
        radius: f32,
        input: &dyn Fn(Vec4) -> Vec4,
        remote: &Remote,
    ) -> Vec<Vec4> {
        self.blur_field(values, e, radius, input, Some(remote))
    }

    /// `values` spread over `radius` within each UV island, as a source is (normal to height
    /// sums such spreads): like [`SetEvaluator::blurred`], but what lies beyond an island
    /// counts as nothing instead of being left out of the average, and there are no aprons.
    /// Texels without cells of their island around get 0.
    fn spread(&self, values: &[Vec4], e: DirtyRect, radius: f32) -> Vec<Vec4> {
        self.blur_field(values, e, radius, &|v| v, None)
    }

    /// [`SetEvaluator::blurred`] (with `remote`) or [`SetEvaluator::spread`] (without).
    fn blur_field(
        &self,
        values: &[Vec4],
        e: DirtyRect,
        radius: f32,
        input: &dyn Fn(Vec4) -> Vec4,
        remote: Option<&Remote>,
    ) -> Vec<Vec4> {
        let islands = self.islands();
        let seams = self.seams();
        let valid = &self.attrs.valid;
        let (w, h) = (self.map.width(), self.map.height());
        let full = radius * self.tile_side as f32;
        let g = filter::field_spacing(full);
        let apron = match remote {
            Some(_) => filter::blur_apron(full, g, DEFAULT_GUTTER_TEXELS),
            None => 0.0,
        };
        let (cx0, cy0) = (e.x0 / g, e.y0 / g);
        let (nx, ny) = (e.x1.div_ceil(g) - cx0, e.y1.div_ceil(g) - cy0);
        // Cell sums, for the first two islands met in the cell: a sample counts for the island
        // it is on, and for the island whose apron it is in (as the value across). First on
        // the finest lattice, whose cells take in every texel...
        let levels = filter::field_levels(g);
        let g0 = levels[0];
        let fine = g / g0;
        let (fx0, fy0, mut fnx, mut fny) = (cx0 * fine, cy0 * fine, nx * fine, ny * fine);
        let mut cells: Vec<[Record; 2]> = Vec::with_capacity((fnx * fny) as usize);
        for cy in fy0..fy0 + fny {
            for cx in fx0..fx0 + fnx {
                let mut cell = [Record::NONE; 2];
                for y in filter::cell_samples(g0).map(|o| cy * g0 + o) {
                    for x in filter::cell_samples(g0).map(|o| cx * g0 + o) {
                        if x >= w || y >= h || x < e.x0 || x >= e.x1 || y < e.y0 || y >= e.y1 {
                            continue;
                        }
                        let i = (y * w + x) as usize;
                        if valid[i] && islands[i] != 0 {
                            let k = ((y - e.y0) * (e.x1 - e.x0) + x - e.x0) as usize;
                            Record::add(&mut cell, islands[i], || Some(input(values[k])));
                        }
                        if let Some(remote) = remote
                            && let Some((source, owner)) = seams.source(x, y, apron, valid, islands)
                        {
                            Record::add(&mut cell, owner, || remote.get(w, source).map(input));
                        }
                    }
                }
                cells.push(cell);
            }
        }
        // ...then level by level: a cell is the sum of the cells of the level before in it.
        for pair in levels.windows(2) {
            let f = pair[1] / pair[0];
            let (wide_nx, wide_ny) = (fnx / f, fny / f);
            let mut wide = Vec::with_capacity((wide_nx * wide_ny) as usize);
            for cy in 0..wide_ny {
                for cx in 0..wide_nx {
                    let mut cell = [Record::NONE; 2];
                    for j in 0..f {
                        for i in 0..f {
                            for part in cells[((cy * f + j) * fnx + cx * f + i) as usize] {
                                Record::merge(&mut cell, part);
                            }
                        }
                    }
                    wide.push(cell);
                }
            }
            (cells, fnx, fny) = (wide, wide_nx, wide_ny);
        }
        for record in cells.iter_mut().flatten() {
            if record.n > 0 {
                record.v /= record.n as f32;
            }
        }
        // Rows, then columns, each island's cells over its cells.
        let pass = |src: &[[Record; 2]], columns: bool| -> Vec<[Record; 2]> {
            (0..src.len())
                .map(|c| {
                    let mut cell = src[c];
                    let (lx, ly) = ((c as u32 % nx) as i64, (c as u32 / nx) as i64);
                    let (cx, cy) = (cx0 + lx as u32, cy0 + ly as u32);
                    let centre =
                        ((cy * g + g / 2).min(h - 1) * w + (cx * g + g / 2).min(w - 1)) as usize;
                    let r = radius * self.tile_side_of(centre);
                    let Some(taps) = filter::field_taps(r, g) else {
                        return cell;
                    };
                    for record in cell.iter_mut().filter(|r| r.n > 0) {
                        let (mut sum, mut total) = (Vec4::ZERO, 0.0);
                        for j in -taps..=taps {
                            let wgt = filter::field_weight(j, g, r);
                            if remote.is_none() {
                                // A spread: every tap counts, with nothing where there is none.
                                total += wgt;
                            }
                            let (nx_, ny_) = if columns {
                                (lx, ly + j as i64)
                            } else {
                                (lx + j as i64, ly)
                            };
                            if nx_ < 0 || ny_ < 0 || nx_ >= nx as i64 || ny_ >= ny as i64 {
                                continue;
                            }
                            let Some(nv) =
                                Record::of(&src[(ny_ * nx as i64 + nx_) as usize], record.island)
                            else {
                                continue;
                            };
                            sum += nv * wgt;
                            if remote.is_some() {
                                total += wgt;
                            }
                        }
                        record.v = sum / total;
                    }
                    cell
                })
                .collect()
        };
        let cells = pass(&pass(&cells, false), true);
        (0..values.len())
            .map(|k| {
                let (x, y, i) = self.region_texel(e, k);
                let fallback = match remote {
                    Some(_) => input(values[k]),
                    None => Vec4::ZERO,
                };
                if !self.attrs.valid[i] || islands[i] == 0 {
                    return fallback;
                }
                let (bx, fx) = filter::lattice_coordinate(x, g);
                let (by, fy) = filter::lattice_coordinate(y, g);
                let (mut sum, mut total) = (Vec4::ZERO, 0.0);
                for dy in 0..2i64 {
                    for dx in 0..2i64 {
                        let wgt = if dx == 0 { 1.0 - fx } else { fx }
                            * if dy == 0 { 1.0 - fy } else { fy };
                        if wgt <= 0.0 {
                            continue;
                        }
                        let (lx, ly) = (bx + dx - cx0 as i64, by + dy - cy0 as i64);
                        if lx < 0 || ly < 0 || lx >= nx as i64 || ly >= ny as i64 {
                            continue;
                        }
                        if let Some(v) =
                            Record::of(&cells[(ly * nx as i64 + lx) as usize], islands[i])
                        {
                            sum += v * wgt;
                            total += wgt;
                        }
                    }
                }
                if total > 0.0 { sum / total } else { fallback }
            })
            .collect()
    }

    /// The mask of `layer` (in `set`) at full resolution (for thumbnails and display), or `None`
    /// if it has no enabled mask.
    pub fn mask_values(&self, set: &TextureSet, layer: &Layer) -> Option<Vec<f32>> {
        let mask = self.mask_eval(set, layer.id, layer.mask.as_ref()?, self.full_rect(), false)?;
        Some((0..self.map.texel_count()).map(|i| mask.value(i)).collect())
    }

    /// Mask values of `layer` (in `set`) at the given texels (for thumbnails), or `None` without
    /// an enabled mask.
    pub fn mask_samples(
        &self,
        set: &TextureSet,
        layer: &Layer,
        texels: impl Iterator<Item = usize>,
    ) -> Option<Vec<f32>> {
        let mask = self.mask_eval(set, layer.id, layer.mask.as_ref()?, self.full_rect(), false)?;
        Some(texels.map(|i| mask.value(i)).collect())
    }

    /// Output of one mask effect (generator or paint) for display.
    pub fn effect_values(&self, set: &TextureSet, effect: LayerId) -> Option<Vec<f32>> {
        if let Some(MaskEffectKind::Generator { generator }) =
            set.mask_effect(effect).map(|(_, e)| &e.kind)
        {
            return Some(evaluate_generator(
                generator,
                &self.attrs,
                self.baked.as_deref(),
            ));
        }
        if let Some((owner, e)) = set.mask_effect(effect)
            && matches!(
                e.kind,
                MaskEffectKind::Graph { .. } | MaskEffectKind::Texture { .. }
            )
        {
            let mut alone = Mask::new(cadmium_document::MaskBase::Black);
            alone.effects.push(cadmium_document::MaskEffect {
                enabled: true,
                opacity: 1.0,
                blend: MaskBlend::Normal,
                ..e.clone()
            });
            let mask = self.mask_eval(set, owner.id, &alone, self.full_rect(), false)?;
            return Some((0..self.map.texel_count()).map(|i| mask.value(i)).collect());
        }
        let px = self.rasters.get(&effect)?.channel(Channel::Opacity)?;
        Some(px.iter().map(|p| p.x).collect())
    }

    /// Compiles `layers` for `channel`. With `stop`, compiling ends right after that layer (or
    /// where it would be, when it or a group holding it is hidden): the program then computes
    /// the stack's result there. `plain` leaves out the filters that read around a texel (see
    /// [`SetEvaluator::plain_region`]). Returns whether `stop` was reached.
    fn compile<'a>(
        &'a self,
        layers: &'a [Layer],
        channel: Channel,
        masks: &'a HashMap<LayerId, Vec<f32>>,
        program: &mut Vec<Op<'a>>,
        stop: Option<Stop>,
        plain: bool,
    ) -> bool {
        for layer in layers {
            if stop == Some(Stop::Before(layer.id)) {
                return true;
            }
            if !layer.props.visible || layer.props.opacity <= 0.0 || layer.guide {
                if stop.is_some_and(|s| subtree_contains(layer, s.layer())) {
                    return true;
                }
                continue;
            }
            let mask = masks.get(&layer.id).map(Vec::as_slice);
            let mix = layer.props.mix(channel);
            match (&layer.content, mix) {
                (LayerContent::Group { children }, mix) => {
                    let start = program.len();
                    let blend = mix
                        .map(|(_, mode)| mode)
                        .filter(|m| *m != BlendMode::Normal);
                    program.push(Op::Push {
                        by_itself: blend.is_some(),
                    });
                    if self.compile(children, channel, masks, program, stop, plain) {
                        return true;
                    }
                    match mix {
                        Some((opacity, _)) if program.len() > start + 1 => {
                            program.push(Op::Pop {
                                opacity,
                                mask,
                                blend,
                            });
                        }
                        // Nothing in it for this channel, or not to be seen.
                        _ => program.truncate(start),
                    }
                }
                // (The layer leaves this channel alone.)
                (_, None) => {}
                // (Put together before anything is computed: see `Project::resolved`.)
                (LayerContent::Linked { .. }, _) => {}
                (LayerContent::Fill { values, textures }, Some((opacity, mode))) => {
                    let graph = textures.as_deref().and_then(|t| {
                        let flat = t.graph.as_ref()?.flat.as_deref()?;
                        self.graph_source(flat, &t.placement, channel, layer.id, plain)
                    });
                    let picture = textures
                        .as_deref()
                        .and_then(|t| Some((t.channels.get(&channel)?, &t.placement)));
                    let src = match picture {
                        _ if graph.is_some() => graph.map(|g| Src::Graph(Box::new(g))),
                        // (Nothing while its image is missing.)
                        Some((t, placement)) => {
                            let ctx = self.texture_context();
                            t.prepare(Some(channel), placement, &ctx, &self.images)
                                .map(|t| Src::Texture(Box::new((placement.prepare(&ctx), t))))
                        }
                        None => values.get(&channel).map(|v| Src::Fill(Vec4::from(*v))),
                    };
                    if let Some(src) = src {
                        program.push(Op::Layer {
                            src,
                            blend: mode,
                            opacity,
                            mask,
                        });
                    }
                }
                (LayerContent::Paint { .. }, Some((opacity, mode))) => {
                    if let Some(px) = self.rasters.get(&layer.id).and_then(|r| r.channel(channel)) {
                        program.push(Op::Layer {
                            src: Src::Paint(px),
                            blend: mode,
                            opacity,
                            mask,
                        });
                    }
                }
                (LayerContent::Filter { filter }, Some((opacity, mode))) => {
                    if filter.applies_to(channel) && !(plain && filter.kind.reads_neighbours()) {
                        program.push(Op::Filter {
                            kind: filter.kind,
                            blend: mode,
                            opacity,
                            mask,
                            layer: layer.id,
                        });
                    }
                }
            }
            if stop == Some(Stop::After(layer.id)) {
                return true;
            }
        }
        false
    }

    /// Prepares `mask` of layer `owner` (in `root`) for evaluation over `rect`. `plain` leaves
    /// out its stack anchors (see [`SetEvaluator::plain_region`]).
    fn mask_eval<'a>(
        &'a self,
        root: &TextureSet,
        owner: LayerId,
        mask: &'a Mask,
        rect: DirtyRect,
        plain: bool,
    ) -> Option<MaskEval<'a>> {
        if !mask.enabled {
            return None;
        }
        let effects: Vec<_> = mask
            .effects
            .iter()
            .filter(|e| e.enabled && e.opacity > 0.0)
            .collect();
        // Blurs and warps read their samples this far around a texel.
        let reach = effects
            .iter()
            .map(|e| e.kind.reach(self.tile_side))
            .max()
            .unwrap_or(0);
        let effects = effects
            .into_iter()
            .filter_map(|e| {
                let src = match &e.kind {
                    MaskEffectKind::Fill { value } => EffSrc::Const(*value),
                    MaskEffectKind::Paint { .. } => {
                        EffSrc::Paint(self.rasters.get(&e.id)?.channel(Channel::Opacity)?)
                    }
                    MaskEffectKind::Generator { generator } => {
                        EffSrc::Gen(Box::new(generator.prepare(self.generator_context())))
                    }
                    MaskEffectKind::Texture {
                        texture, placement, ..
                    } => {
                        let ctx = self.texture_context();
                        let t = texture.prepare(None, placement, &ctx, &self.images)?;
                        EffSrc::Texture(Box::new((placement.prepare(&ctx), t)))
                    }
                    MaskEffectKind::Graph { graph, placement } => {
                        let program = Program::of_mask(graph.flat.as_deref()?).ok()?;
                        if program.outputs.is_empty() {
                            return None;
                        }
                        EffSrc::Graph(Box::new(self.prepared_graph(program, placement)))
                    }
                    MaskEffectKind::Levels { low, high, gamma } => {
                        EffSrc::Levels(*low, *high, *gamma)
                    }
                    MaskEffectKind::Curve { points } => EffSrc::Curve(*points),
                    MaskEffectKind::Blur { radius } => EffSrc::Blur(*radius),
                    MaskEffectKind::Warp {
                        intensity,
                        scale,
                        seed,
                    } => EffSrc::Warp {
                        intensity: *intensity,
                        scale: *scale * self.generator_context().size(),
                        noise: Box::new(cadmium_procedural::noise::Perlin::new(*seed)),
                    },
                    MaskEffectKind::Anchor {
                        layer,
                        channel,
                        stack: false,
                    } => EffSrc::Anchor(self.rasters.get(layer)?.channel(*channel)?, *channel),
                    MaskEffectKind::Anchor {
                        layer,
                        channel,
                        stack: true,
                    } => {
                        if plain || !root.stack_anchor_valid(owner, *layer) {
                            return None;
                        }
                        let rect = self.grow(rect, reach);
                        let values = self
                            .stack_region(
                                root,
                                &root.layers,
                                &[*channel],
                                rect,
                                Some(Stop::After(*layer)),
                            )
                            .pop()
                            .unwrap_or_default()
                            .into_iter()
                            .map(|v| anchor_value(v, *channel))
                            .collect();
                        EffSrc::Stack { values, rect }
                    }
                };
                Some((src, e.opacity, e.blend))
            })
            .collect();
        Some(MaskEval {
            base: mask.base.value(),
            invert: mask.invert,
            effects,
            attrs: &self.attrs,
            baked: self.baked.as_deref(),
            side: self.tile_side as f32,
            cells: &self.tile_cells,
            places: &self.tile_places,
            islands: (reach > 0).then(|| self.islands().as_slice()),
            seams: (reach > 0).then(|| self.seams().as_ref()),
        })
    }

    fn generator_context(&self) -> GeneratorContext {
        GeneratorContext {
            bounds_min: self.attrs.bounds_min,
            bounds_max: self.attrs.bounds_max,
        }
    }
}

/// The plain stack below a filter over a rectangle across seams (see
/// [`SetEvaluator::remote`]).
struct Remote {
    rect: DirtyRect,
    values: Vec<Vec4>,
}

impl Remote {
    /// The value at `texel` of a `width`-wide texture.
    fn get(&self, width: u32, texel: usize) -> Option<Vec4> {
        let (x, y) = (texel as u32 % width, texel as u32 / width);
        let r = self.rect;
        (x >= r.x0 && x < r.x1 && y >= r.y0 && y < r.y1)
            .then(|| self.values[((y - r.y0) * (r.x1 - r.x0) + x - r.x0) as usize])
    }
}

/// What a filter reads at a texel near the one it computes (see [`SetEvaluator::around`]).
enum Around {
    /// The texel at this place in the region.
    Here(usize),
    /// The value across a seam.
    Across(Vec4),
}

/// A lattice cell's average for one UV island (its texels and the texels of its apron).
#[derive(Clone, Copy)]
struct Record {
    v: Vec4,
    n: u32,
    island: u16,
}

impl Record {
    const NONE: Record = Record {
        v: Vec4::ZERO,
        n: 0,
        island: 0,
    };

    /// Adds a sample of `island` to the cell: to the island's record, or to a free one (a cell
    /// keeps the first two islands it meets).
    fn add(cell: &mut [Record; 2], island: u16, value: impl FnOnce() -> Option<Vec4>) {
        let k = match cell.iter().position(|r| r.island == island) {
            Some(k) => k,
            None => match cell.iter().position(|r| r.island == 0) {
                Some(k) => k,
                None => return,
            },
        };
        if let Some(v) = value() {
            cell[k].island = island;
            cell[k].v += v;
            cell[k].n += 1;
        }
    }

    /// Adds the samples of `part` (a record of a finer cell) to the cell, likewise.
    fn merge(cell: &mut [Record; 2], part: Record) {
        if part.n == 0 {
            return;
        }
        let free = || cell.iter().position(|r| r.island == 0);
        if let Some(k) = cell
            .iter()
            .position(|r| r.island == part.island)
            .or_else(free)
        {
            cell[k].island = part.island;
            cell[k].v += part.v;
            cell[k].n += part.n;
        }
    }

    /// The cell's value for `island`.
    fn of(cell: &[Record; 2], island: u16) -> Option<Vec4> {
        cell.iter()
            .find(|r| r.island == island && r.n > 0)
            .map(|r| r.v)
    }
}

enum Src<'a> {
    Fill(Vec4),
    /// A picture laid on the model.
    Texture(Box<(PreparedPlacement, PreparedTexture)>),
    /// A procedural graph.
    Graph(Box<GraphSource>),
    /// Premultiplied paint raster.
    Paint(&'a [Vec4]),
}

/// A graph as what a fill lays over one channel.
struct GraphSource {
    graph: PreparedGraph,
    /// Which of its outputs is the channel's value, and which its mask.
    value: usize,
    mask: Option<usize>,
    /// The fill, for what is below it.
    layer: LayerId,
    /// It is evaluated in the plain stack ([`SetEvaluator::plain_region`]).
    plain: bool,
}

/// One step of a compiled channel program. Masks are pre-evaluated over the composited region
/// and indexed by the texel's position within it.
enum Op<'a> {
    Layer {
        src: Src<'a>,
        blend: BlendMode,
        opacity: f32,
        mask: Option<&'a [f32]>,
    },
    /// From here on, how far each texel is covered is counted (in `w`).
    Cover,
    /// A group begins: from what is below it on, or by itself.
    Push { by_itself: bool },
    /// It ends: faded to, or blended if it was put together by itself.
    Pop {
        blend: Option<BlendMode>,
        opacity: f32,
        mask: Option<&'a [f32]>,
    },
    /// A filter layer: the filtered running result, blended onto it.
    Filter {
        kind: FilterKind,
        blend: BlendMode,
        opacity: f32,
        mask: Option<&'a [f32]>,
        layer: LayerId,
    },
}

/// Where compiling a stack ends early: the stack's result just after or just before a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stop {
    After(LayerId),
    Before(LayerId),
}

impl Stop {
    fn layer(self) -> LayerId {
        match self {
            Stop::After(l) | Stop::Before(l) => l,
        }
    }
}

/// UV island of every triangle (1-based, wrapping past 65535; 0 for triangles of other
/// materials): triangles sharing a point (a position with its UV) share an island. Vertices
/// that importers split for other reasons (hard edges, objects) do not divide islands.
fn triangle_islands(surface: &SurfaceMesh, material: u32) -> Vec<u16> {
    let point = seams::weld(surface, material, true);
    let mut parent: Vec<u32> = (0..surface.positions.len() as u32).collect();
    fn find(parent: &mut [u32], mut v: u32) -> u32 {
        while parent[v as usize] != v {
            parent[v as usize] = parent[parent[v as usize] as usize];
            v = parent[v as usize];
        }
        v
    }
    let ours = |t: usize| surface.triangle_material[t] == material;
    for (t, tri) in surface.triangles.iter().enumerate() {
        if ours(t) {
            let a = find(&mut parent, point[tri[0] as usize]);
            for &v in &tri[1..] {
                let b = find(&mut parent, point[v as usize]);
                parent[b as usize] = a;
            }
        }
    }
    let mut ids: HashMap<u32, u16> = HashMap::new();
    surface
        .triangles
        .iter()
        .enumerate()
        .map(|(t, tri)| {
            if !ours(t) {
                return 0;
            }
            let root = find(&mut parent, point[tri[0] as usize]);
            let next = (ids.len() % 65535) as u16 + 1;
            *ids.entry(root).or_insert(next)
        })
        .collect()
}

/// Whether `layer` is `id` or contains it.
fn subtree_contains(layer: &Layer, id: LayerId) -> bool {
    layer.id == id
        || matches!(&layer.content, LayerContent::Group { children }
            if children.iter().any(|c| subtree_contains(c, id)))
}

/// Texels across the UDIM tile texel `i` of a `texture_width`-wide texture is in (`width`
/// without UDIMs).
fn cell_side(cells: &[[u32; 4]], side: f32, texture_width: u32, i: usize) -> f32 {
    let (x, y) = (i as u32 % texture_width, i as u32 / texture_width);
    cells
        .iter()
        .find(|c| x >= c[0] && x < c[0] + c[2] && y >= c[1] && y < c[1] + c[3])
        .map_or(side, |c| c[2].max(c[3]) as f32)
}

/// The longer side of a tile.
fn side_of([w, h]: [u32; 2]) -> u32 {
    w.max(h)
}

enum EffSrc<'a> {
    Const(f32),
    Paint(&'a [Vec4]),
    Gen(Box<Prepared>),
    /// A picture laid on the model.
    Texture(Box<(PreparedPlacement, PreparedTexture)>),
    /// A procedural graph; its one output is the value.
    Graph(Box<PreparedGraph>),
    Levels(f32, f32, f32),
    Curve([f32; 5]),
    /// Radius as a fraction of the tile width.
    Blur(f32),
    /// Displacement as a fraction of the tile width; noise scale in world units.
    Warp {
        intensity: f32,
        scale: f32,
        noise: Box<cadmium_procedural::noise::Perlin>,
    },
    /// Another layer's premultiplied paint in one channel.
    Anchor(&'a [Vec4], Channel),
    /// The stack's result above another layer (anchor values) over `rect`, row-major.
    Stack {
        values: Vec<f32>,
        rect: DirtyRect,
    },
}

/// The mask value an anchor reads from premultiplied paint `p` of `channel` (without coverage).
pub fn anchor_value(p: Vec4, channel: Channel) -> f32 {
    let v = p / p.w;
    match channel {
        c if c.is_color() => v.truncate().dot(Vec3::new(0.2126, 0.7152, 0.0722)),
        Channel::Height => v.x + 0.5,
        _ => v.x,
    }
    .clamp(0.0, 1.0)
}

/// The part `rect` of `values` laid out over region `e` (both row-major).
fn crop(values: Vec<Vec4>, e: DirtyRect, rect: DirtyRect) -> Vec<Vec4> {
    if e == rect {
        return values;
    }
    let ew = (e.x1 - e.x0) as usize;
    (rect.y0..rect.y1)
        .flat_map(|y| {
            let row = (y - e.y0) as usize * ew;
            let x0 = row + (rect.x0 - e.x0) as usize;
            values[x0..x0 + (rect.x1 - rect.x0) as usize]
                .iter()
                .copied()
        })
        .collect()
}

/// Each UDIM tile's texel rectangle in an atlas of `resolution`-sized full tiles.
fn tile_cells(layout: Option<&cadmium_mesh::UdimLayout>, resolution: [u32; 2]) -> Vec<[u32; 4]> {
    layout.map_or_else(Vec::new, |l| {
        (0..l.tiles.len())
            .map(|k| {
                let (x, y, w, h) = l.tile_rect(k, resolution);
                [x, y, w, h]
            })
            .collect()
    })
}

/// Each UDIM tile's place in UV space: columns right, rows up.
fn tile_places(layout: Option<&cadmium_mesh::UdimLayout>) -> Vec<[u32; 2]> {
    layout.map_or_else(Vec::new, |l| {
        l.tiles
            .iter()
            .map(|t| {
                let o = cadmium_mesh::udim::tile_origin(*t);
                [o.x as u32, -o.y as u32]
            })
            .collect()
    })
}

/// World size of a texel of `material`'s texture of `size` texels, on average over its surface.
fn texel_world(surface: &SurfaceMesh, material: u32, (w, h): (u32, u32)) -> f32 {
    let (mut world, mut texels) = (0.0f64, 0.0f64);
    for t in 0..surface.triangles.len() {
        if surface.triangle_material[t] != material {
            continue;
        }
        let [a, b, c] = surface.triangle_positions(t as u32);
        world += f64::from((b - a).cross(c - a).length());
        let [a, b, c] = surface.triangle_uvs(t as u32);
        texels += f64::from((b - a).perp_dot(c - a).abs()) * f64::from(w) * f64::from(h);
    }
    if texels > 0.0 && world > 0.0 {
        (world / texels).sqrt() as f32
    } else {
        1.0
    }
}

/// The point of the surface texel `i` shows, as pictures are read at it (what the GPU's
/// `texture_point` finds). `cells` and `places` are those of the UDIM tiles, if any.
fn texture_point(
    attrs: &SurfaceAttributes,
    baked: Option<&BakedMaps>,
    cells: &[[u32; 4]],
    places: &[[u32; 2]],
    i: usize,
) -> TexturePoint {
    let (x, y) = (i as u32 % attrs.width, i as u32 / attrs.width);
    let (cell, place) = cells
        .iter()
        .zip(places)
        .find(|(c, _)| x >= c[0] && x < c[0] + c[2] && y >= c[1] && y < c[1] + c[3])
        .map_or(([0, 0, attrs.width, attrs.height], [0, 0]), |(c, p)| {
            (*c, *p)
        });
    let uv = glam::Vec2::new(
        place[0] as f32 + ((x - cell[0]) as f32 + 0.5) / cell[2] as f32,
        place[1] as f32 + 1.0 - ((y - cell[1]) as f32 + 0.5) / cell[3] as f32,
    );
    let valid = attrs.valid[i];
    TexturePoint {
        valid,
        uv,
        position: if valid {
            noise_position(attrs, baked, i)
        } else {
            Vec3::ZERO
        },
        normal: baked.map_or_else(|| attrs.normal(i), |b| b.world_normal_at(i)),
        tangent: attrs.tangent(i),
    }
}

/// Position used for noise at texel `i` (the baked high-poly position when there is one, as for
/// generators).
fn noise_position(attrs: &SurfaceAttributes, baked: Option<&BakedMaps>, i: usize) -> Vec3 {
    baked.map_or_else(|| attrs.quantized_position(i), |b| b.position_at(i))
}

struct MaskEval<'a> {
    base: f32,
    invert: bool,
    effects: Vec<(EffSrc<'a>, f32, MaskBlend)>,
    attrs: &'a SurfaceAttributes,
    baked: Option<&'a BakedMaps>,
    /// Texels across one full tile, and each UDIM tile's rectangle: blur and warp sizes are
    /// fractions of the width of the tile a texel is in.
    side: f32,
    cells: &'a [[u32; 4]],
    places: &'a [[u32; 2]],
    /// UV island of every texel, when blurs and warps sample around texels: samples are taken
    /// on the island of the texel they are taken for...
    islands: Option<&'a [u16]>,
    /// ...and beyond its border across the seam (see [`seams`]).
    seams: Option<&'a seams::Seams>,
}

impl MaskEval<'_> {
    fn value(&self, i: usize) -> f32 {
        let mut v = self.base;
        for k in 0..self.effects.len() {
            v = self.step(k, v, i);
        }
        if self.invert { 1.0 - v } else { v }
    }

    /// The mask at texel `j` after effects `0..end`, skipping blurs and warps (the samples a
    /// blur or warp takes; the GPU cannot nest them). A sample taken `across` a seam also skips
    /// stack anchors (the GPU knows the stack only around the texels it computes).
    fn prefix(&self, end: usize, j: usize, across: bool) -> f32 {
        let mut v = self.base;
        for k in 0..end {
            match self.effects[k].0 {
                EffSrc::Blur(_) | EffSrc::Warp { .. } => {}
                EffSrc::Stack { .. } if across => {}
                _ => v = self.step(k, v, j),
            }
        }
        v
    }

    /// Texels along the longer side of the tile texel `i` is in.
    fn tile_side_at(&self, i: usize) -> f32 {
        cell_side(self.cells, self.side, self.attrs.width, i)
    }

    /// Where a sample `(dx, dy)` texels from texel `i` is taken: at that texel when it is on
    /// `i`'s island; at the texel across the seam (and `true`) when it is in the island's apron.
    fn neighbour(&self, i: usize, dx: f32, dy: f32) -> Option<(usize, bool)> {
        let (w, h) = (self.attrs.width as i64, self.attrs.height as i64);
        let (x, y) = (i as i64 % w, i as i64 / w);
        let (nx, ny) = (x + (dx + 0.5).floor() as i64, y + (dy + 0.5).floor() as i64);
        if !(0..w).contains(&nx) || !(0..h).contains(&ny) {
            return None;
        }
        let j = (ny * w + nx) as usize;
        let Some(islands) = self.islands else {
            return self.attrs.valid[j].then_some((j, false));
        };
        if self.attrs.valid[j] && islands[j] == islands[i] {
            return Some((j, false));
        }
        let (source, owner) = self.seams?.source(
            nx as u32,
            ny as u32,
            f32::INFINITY,
            &self.attrs.valid,
            islands,
        )?;
        (owner == islands[i]).then_some((source, true))
    }

    /// Applies effect `k` to the value `v` at texel `i`.
    fn step(&self, k: usize, v: f32, i: usize) -> f32 {
        let (src, opacity, mode) = &self.effects[k];
        let width = self.tile_side_at(i);
        match src {
            EffSrc::Const(c) => mode.apply(v, *c, *opacity),
            EffSrc::Gen(g) => mode.apply(v, generator_at(g, self.attrs, self.baked, i), *opacity),
            EffSrc::Texture(t) => {
                let point = texture_point(self.attrs, self.baked, self.cells, self.places, i);
                let (value, cover) = t.1.value(&t.0.coords(&point));
                if cover <= 0.0 {
                    return v;
                }
                mode.apply(v, value.x.clamp(0.0, 1.0), cover * opacity)
            }
            EffSrc::Graph(g) => {
                let point = texture_point(self.attrs, self.baked, self.cells, self.places, i);
                let surface = surface_point(self.attrs, self.baked, i);
                // (What is below, for a mask, is the mask so far.)
                let below = vec![Vec4::splat(v); g.program.below.len()];
                let mut out = Vec::new();
                let cover = g.run(&point, &surface, &below, &mut out);
                if cover <= 0.0 {
                    return v;
                }
                mode.apply(v, out[0].x.clamp(0.0, 1.0), cover * opacity)
            }
            EffSrc::Paint(px) => {
                let p = px[i];
                if p.w <= 1e-6 {
                    v
                } else {
                    mode.apply(v, p.x / p.w, p.w * opacity)
                }
            }
            EffSrc::Levels(lo, hi, gamma) => v + (levels(v, *lo, *hi, *gamma) - v) * opacity,
            EffSrc::Curve(points) => v + (curve(v, points) - v) * opacity,
            EffSrc::Blur(radius) => {
                if !self.attrs.valid[i] {
                    return v;
                }
                let r = radius * width;
                let (mut sum, mut n) = (self.prefix(k, i, false), 1.0);
                for [ox, oy] in BLUR_OFFSETS {
                    if let Some((j, across)) = self.neighbour(i, ox * r, oy * r) {
                        sum += self.prefix(k, j, across);
                        n += 1.0;
                    }
                }
                v + (sum / n - v) * opacity
            }
            EffSrc::Warp {
                intensity,
                scale,
                noise,
            } => {
                if !self.attrs.valid[i] {
                    return v;
                }
                let p = noise_position(self.attrs, self.baked, i) / scale.max(1e-6);
                let amount = 2.0 * intensity * width;
                let dx = (noise.fbm(p, 3, 0.5) - 0.5) * amount;
                let dy = (noise.fbm(p + Vec3::new(17.0, 31.0, 47.0), 3, 0.5) - 0.5) * amount;
                match self.neighbour(i, dx, dy) {
                    Some((j, across)) => v + (self.prefix(k, j, across) - v) * opacity,
                    None => v,
                }
            }
            EffSrc::Anchor(px, channel) => {
                let p = px[i];
                if p.w <= 1e-6 {
                    v
                } else {
                    mode.apply(v, anchor_value(p, *channel), p.w * opacity)
                }
            }
            EffSrc::Stack { values, rect } => {
                let w = self.attrs.width;
                let (x, y) = (i as u32 % w, i as u32 / w);
                if x < rect.x0 || x >= rect.x1 || y < rect.y0 || y >= rect.y1 {
                    return v;
                }
                let k = ((y - rect.y0) * (rect.x1 - rect.x0) + x - rect.x0) as usize;
                mode.apply(v, values[k], *opacity)
            }
        }
    }
}

/// Slope per tile of height-field derivative at height scale 1: a height rise of 1 over 1% of the
/// tile's longer side gives a slope of 1 (45 degrees).
pub const HEIGHT_NORMAL_SCALE: f32 = 0.01;

/// The tangent-space normal (OpenGL convention: +X along +u, +Y along -v) of the height field
/// `height(x, y)` at texel `(x, y)` of the tile that is the rectangle `tile` (x, y, width, height)
/// of the texture, or all of it: the differences of the texels beside it (at the tile's edges, where
/// one is missing, of the other and the texel itself), scaled by `scale * HEIGHT_NORMAL_SCALE`. The
/// GPU's `height_detail` in `composite.wgsl` computes the same.
pub fn height_normal(
    height: impl Fn(u32, u32) -> f32,
    x: u32,
    y: u32,
    tile: [u32; 4],
    scale: f32,
) -> Vec3 {
    let [tx, ty, w, h] = tile;
    let side = w.max(h) as f32;
    let beside = |at: u32, start: u32, size: u32| {
        let (low, high) = (at.max(start + 1) - 1, (at + 1).min(start + size.max(1) - 1));
        (low, high, high.saturating_sub(low).max(1) as f32)
    };
    let (left, right, across) = beside(x, tx, w);
    let (above, under, down) = beside(y, ty, h);
    let du = (height(right, y) - height(left, y)) / across * side;
    let dv = (height(x, under) - height(x, above)) / down * side;
    let k = HEIGHT_NORMAL_SCALE * scale;
    Vec3::new(-k * du, k * dv, 1.0).normalize()
}

/// What was laid over `below` for it to become `with`, covered as far as `with.w` says: the value
/// that, laid over `below` as Normal at that coverage, gives `with` again. For the GPU's raw values
/// (`GpuCompositor::lift`) as for the CPU's.
pub fn lifted(below: Vec4, with: Vec4, channel: Channel) -> Vec4 {
    let cover = with.w.clamp(0.0, 1.0);
    if cover < 1e-4 {
        return Vec4::ZERO;
    }
    let v = below.truncate() + (with.truncate() - below.truncate()) / cover;
    if channel != Channel::Normal {
        return v.extend(cover);
    }
    // Normals are kept at unit length, and mixed ones are shorter: they weigh less, so that the
    // direction they give over `below` is the same.
    let weight = cover * v.length();
    let cover = weight / (1.0 - cover + weight).max(1e-6);
    v.normalize_or(Vec3::Z).extend(cover)
}

/// Final per-channel cleanup.
fn finish(v: Vec4, channel: Channel) -> Vec4 {
    let rgb = v.truncate();
    let rgb = match channel {
        Channel::Normal => rgb.normalize_or(Vec3::Z),
        Channel::Height => rgb.clamp(Vec3::splat(-1.0), Vec3::splat(1.0)),
        c if c.semantics() == Semantics::Data => rgb.clamp(Vec3::ZERO, Vec3::ONE),
        _ => rgb.max(Vec3::ZERO),
    };
    rgb.extend(1.0)
}

/// Runs `f` over horizontal bands of `rect` on all cores and concatenates the rows.
pub fn par_bands<T: Send>(rect: DirtyRect, f: impl Fn(DirtyRect) -> Vec<T> + Sync) -> Vec<T> {
    let rows = (rect.y1.saturating_sub(rect.y0)) as usize;
    let width = (rect.x1.saturating_sub(rect.x0)) as usize;
    let threads = if rows * width < 64 * 1024 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(rows.max(1))
    };
    if threads <= 1 {
        return f(rect);
    }
    let band = rows.div_ceil(threads);
    let bands: Vec<DirtyRect> = (0..threads)
        .map(|i| DirtyRect {
            x0: rect.x0,
            x1: rect.x1,
            y0: rect.y0 + (i * band) as u32,
            y1: (rect.y0 + ((i + 1) * band) as u32).min(rect.y1),
        })
        .filter(|b| !b.is_empty())
        .collect();
    let f = &f;
    let parts: Vec<Vec<T>> = std::thread::scope(|scope| {
        let handles: Vec<_> = bands.iter().map(|&b| scope.spawn(move || f(b))).collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });
    // Concatenate into an exactly sized buffer (a flattening collect would grow and copy it
    // repeatedly, which dominated the cost of full-texture composites).
    let mut out = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    for part in parts {
        out.extend(part);
    }
    out
}

/// Evaluates a generator for every texel, in parallel. Without baked maps, AO and thickness
/// read as 1 and curvature as flat (0.5).
pub fn evaluate_generator(
    generator: &Generator,
    attrs: &SurfaceAttributes,
    baked: Option<&BakedMaps>,
) -> Vec<f32> {
    let prepared = generator.prepare(GeneratorContext {
        bounds_min: attrs.bounds_min,
        bounds_max: attrs.bounds_max,
    });
    let width = attrs.width;
    let full = DirtyRect {
        x0: 0,
        y0: 0,
        x1: attrs.width,
        y1: attrs.height,
    };
    par_bands(full, |band| {
        let mut out = Vec::with_capacity(((band.y1 - band.y0) * width) as usize);
        for y in band.y0..band.y1 {
            for x in 0..width {
                out.push(generator_at(
                    &prepared,
                    attrs,
                    baked,
                    (y * width + x) as usize,
                ));
            }
        }
        out
    })
}

/// A generator's value at texel `i`: 0 outside the surface; without baked maps, AO and thickness
/// read as 1 and curvature as flat (0.5).
pub fn generator_at(
    prepared: &Prepared,
    attrs: &SurfaceAttributes,
    baked: Option<&BakedMaps>,
    i: usize,
) -> f32 {
    if !attrs.valid[i] {
        return 0.0;
    }
    prepared.evaluate(&surface_point(attrs, baked, i))
}

/// A surface with nothing to it.
fn surface_plain() -> SurfacePoint {
    SurfacePoint {
        position: Vec3::ZERO,
        normal: Vec3::Z,
        ao: 1.0,
        curvature: 0.5,
        thickness: 1.0,
        id: Vec3::ZERO,
    }
}

/// The surface at texel `i`, as generators and graphs see it; off the surface, a plain one.
fn surface_point(attrs: &SurfaceAttributes, baked: Option<&BakedMaps>, i: usize) -> SurfacePoint {
    if !attrs.valid[i] {
        return surface_plain();
    }
    // Baked maps carry the high poly's detail (and equal the attributes without one).
    SurfacePoint {
        position: baked.map_or_else(|| attrs.quantized_position(i), |b| b.position_at(i)),
        normal: baked.map_or(attrs.normal(i), |b| b.world_normal_at(i)),
        ao: baked.map_or(1.0, |b| b.ao_at(i)),
        curvature: baked.map_or(0.5, |b| b.curvature_at(i)),
        thickness: baked.map_or(1.0, |b| b.thickness_at(i)),
        id: baked.map_or(Vec3::ZERO, |b| b.id_at(i)),
    }
}

#[cfg(test)]
mod graph_tests;
#[cfg(test)]
mod layer_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod texture_tests;
#[cfg(test)]
mod tile_tests;
