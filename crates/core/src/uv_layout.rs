//! The UV layout as it is worked on: how it is measured and shown, texel density, the model's real
//! size, and unwrapping in the background.

use crate::session::{Level, Session};
use crate::units::LengthUnit;
use crate::workspace::Workspace;
use cadmium_document::Command;
use cadmium_mesh::unwrap::UnwrapSettings;
use cadmium_mesh::{LayoutStats, SurfaceMesh, UvIslands, udim, uv_raster};
use cadmium_painting::{TexturePlacement, TextureProjection};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError};

/// What the UV layout panel is set to.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UvSettings {
    pub unwrap: UnwrapSettings,
    /// Room between islands, in texels of the Texture Set.
    pub margin: f32,
    /// Every Texture Set at once, not the active one alone.
    pub all_sets: bool,
    /// The texel density aimed for, in texels to a centimetre.
    pub density: f32,
    /// What the views show of the layout.
    pub shown: LayoutView,
}

impl Default for UvSettings {
    fn default() -> Self {
        UvSettings {
            unwrap: UnwrapSettings::default(),
            margin: 8.0,
            all_sets: false,
            density: 10.24,
            shown: LayoutView::Islands,
        }
    }
}

/// The range [`UvSettings::density`] is kept to.
pub const DENSITY: (f32, f32) = (0.01, 1000.0);

/// What is shown of a UV layout, in colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayoutView {
    /// Every island in a colour of its own.
    #[default]
    Islands,
    /// What shares its texture with something else, in red.
    Overlaps,
    /// How much each triangle is stretched: from green to red.
    Stretch,
    /// How many texels there are to a length: blue too few, green as many as aimed for, red too
    /// many.
    Density,
}

impl LayoutView {
    pub const ALL: [LayoutView; 4] = [
        LayoutView::Islands,
        LayoutView::Overlaps,
        LayoutView::Stretch,
        LayoutView::Density,
    ];

    pub fn label(self) -> &'static str {
        match self {
            LayoutView::Islands => "Islands",
            LayoutView::Overlaps => "Overlaps",
            LayoutView::Stretch => "Stretch",
            LayoutView::Density => "Density",
        }
    }

    /// What its colours mean.
    pub fn hint(self) -> &'static str {
        match self {
            LayoutView::Islands => "Each island in a color of its own.",
            LayoutView::Overlaps => "Red: overlaps something else.",
            LayoutView::Stretch => "Green: none. Yellow: 25 %. Red: 50 % or more.",
            LayoutView::Density => {
                "Green: target density. Blue: a quarter of it or less. Red: four times it or more."
            }
        }
    }
}

/// A layout, measured.
#[derive(Debug, Clone, Default)]
pub struct LayoutInfo {
    /// The [`SurfaceMesh::uv_revision`] it is of.
    pub revision: u64,
    /// The shapes of the tiles it was measured with ([`Workspace::tile_shapes`]).
    pub shapes: BTreeMap<u32, f32>,
    pub islands: UvIslands,
    /// By material.
    pub stats: BTreeMap<u32, LayoutStats>,
    /// Which triangles share their texture.
    pub overlapping: Vec<bool>,
}

impl LayoutInfo {
    pub fn measure(surface: &SurfaceMesh, shapes: BTreeMap<u32, f32>) -> LayoutInfo {
        let islands = UvIslands::find(surface);
        let materials: std::collections::BTreeSet<u32> =
            surface.triangle_material.iter().copied().collect();
        LayoutInfo {
            revision: surface.uv_revision,
            stats: materials
                .into_iter()
                .map(|m| {
                    let shape = shapes.get(&m).copied().unwrap_or(1.0);
                    (m, islands.stats(surface, m, shape))
                })
                .collect(),
            overlapping: islands.overlapping(surface),
            islands,
            shapes,
        }
    }
}

/// The layout's measures, taken in the background when they are asked for.
#[derive(Debug, Default)]
pub struct Measuring {
    info: Option<Arc<LayoutInfo>>,
    running: Option<(u64, Receiver<LayoutInfo>)>,
}

/// Colours from blue over green to red, for -1 to 1.
fn scale(v: f32) -> [u8; 3] {
    const STOPS: [[f32; 3]; 5] = [
        [40.0, 70.0, 220.0],
        [40.0, 170.0, 220.0],
        [60.0, 190.0, 80.0],
        [240.0, 200.0, 50.0],
        [225.0, 50.0, 40.0],
    ];
    let at = (v.clamp(-1.0, 1.0) + 1.0) * 2.0;
    let k = (at.floor() as usize).min(3);
    let f = at - k as f32;
    std::array::from_fn(|c| (STOPS[k][c] + (STOPS[k + 1][c] - STOPS[k][c]) * f) as u8)
}

/// A colour for the island numbered `n`, unlike those of the ones before and after it.
fn island_color(n: u32) -> [u8; 3] {
    let hue = (n as f32 * 0.618_034).fract();
    let (s, v) = (
        [0.55, 0.75, 0.4][n as usize % 3],
        [0.95, 0.75, 0.85][(n / 3) as usize % 3],
    );
    let rgb = |k: f32| {
        let k = (k + hue * 6.0) % 6.0;
        (v - v * s * k.min(4.0 - k).clamp(0.0, 1.0)) * 255.0
    };
    [rgb(5.0) as u8, rgb(3.0) as u8, rgb(1.0) as u8]
}

impl Workspace {
    /// Texels to a metre of the surface of Texture Set `set`, on average.
    pub fn texel_density(&self, set: usize, stats: &LayoutStats) -> f64 {
        let side = side_of(self.project.texture_sets[set].resolution);
        f64::from(stats.density) * side / self.project.unit
    }

    /// Every triangle of the surface in the colour `view` gives it, `aim` being the texel density
    /// aimed for (texels to a metre).
    pub fn layout_colors(&self, info: &LayoutInfo, view: LayoutView, aim: f64) -> Vec<[u8; 3]> {
        const PLAIN: [u8; 3] = [120, 122, 128];
        let s = &self.surface;
        let side = |t: usize| {
            let set = self
                .material_to_set
                .get(s.triangle_material[t] as usize)
                .copied()
                .flatten()?;
            let tile = s.triangle_tile.get(t).copied().unwrap_or(udim::FIRST_TILE);
            Some(side_of(self.tile_resolution(set, tile)))
        };
        (0..s.triangles.len())
            .map(|t| match view {
                LayoutView::Islands => info.islands.of.get(t).map_or(PLAIN, |&i| island_color(i)),
                LayoutView::Overlaps => {
                    if info.overlapping.get(t).copied().unwrap_or(false) {
                        [225, 50, 40]
                    } else {
                        PLAIN
                    }
                }
                LayoutView::Stretch => {
                    let material = &s.triangle_material[t];
                    let shape = info.shapes.get(material).copied().unwrap_or(1.0);
                    let own = info
                        .islands
                        .of
                        .get(t)
                        .map_or(0.0, |&i| info.islands.islands[i as usize].density());
                    let own = own * shape.sqrt();
                    match s.triangle_stretches(t as u32, shape) {
                        Some((long, short)) if own > 0.0 => {
                            let off = (long / own).max(own / short.max(own * 1e-3)) - 1.0;
                            scale(off * 2.0)
                        }
                        _ => PLAIN,
                    }
                }
                LayoutView::Density => {
                    let [a, b, c] = s.triangle_positions(t as u32);
                    let area = f64::from(0.5 * (b - a).cross(c - a).length());
                    let uv = s.authored_triangle_uvs(t as u32);
                    let flat = f64::from(0.5 * uv_raster::signed_area2(uv).abs());
                    match side(t) {
                        Some(side) if area > 0.0 && flat > 0.0 && aim > 0.0 => {
                            let has = (flat / area).sqrt() * side / self.project.unit;
                            scale(((has / aim).log2() * 0.5) as f32)
                        }
                        _ => PLAIN,
                    }
                }
            })
            .collect()
    }

    /// The layout of Texture Set `set` as a picture, its triangles in `colors`: width, height and
    /// RGBA pixels.
    pub fn layout_pixels(&self, set: usize, colors: &[[u8; 3]]) -> (u32, u32, Vec<u8>) {
        const MOST: u32 = 1024;
        let map = self.evaluators[set].map();
        let (w, h) = (map.width(), map.height());
        let step = w.max(h).div_ceil(MOST).max(1);
        // (Small textures are drawn larger: the islands' shapes are looked at, not texels.)
        let grow = (MOST / w.max(h).max(1)).max(1);
        let (w, h) = if step > 1 {
            (w.div_ceil(step), h.div_ceil(step))
        } else {
            (w * grow, h * grow)
        };
        let mut out: Vec<u8> = [16, 16, 18, 255].repeat((w * h) as usize);
        let size = glam::Vec2::new(w as f32, h as f32);
        let s = &self.surface;
        for t in 0..s.triangles.len() {
            if s.triangle_material[t] != self.evaluators[set].material {
                continue;
            }
            let c = colors.get(t).copied().unwrap_or_default();
            let uv = s.triangle_uvs(t as u32).map(|p| p * size);
            uv_raster::rasterize(uv, w, h, |x, y, _| {
                let at = 4 * (y * w + x) as usize;
                out[at..at + 3].copy_from_slice(&c);
            });
        }
        (w, h, out)
    }

    /// How large the model is, in metres: across, up and deep.
    pub fn real_size(&self) -> [f64; 3] {
        let (lo, hi) = self.surface.bounds();
        (hi - lo)
            .to_array()
            .map(|v| f64::from(v) * self.project.unit)
    }

    /// Says how many metres a length of one in the mesh is. Pictures with a real size keep it.
    pub fn set_unit(&mut self, metres: f64) -> Result<(), String> {
        if metres == self.project.unit {
            return Ok(());
        }
        let mut commands = vec![Command::SetUnit(metres)];
        commands.extend(self.real_sizes(metres, &self.surface));
        self.execute_whatever_is_locked("Size of the model", Command::Batch(commands))
    }

    /// How long a length of one in a picture's `size` is, in metres: by which its real size is
    /// told.
    pub fn picture_scale(
        &self,
        set: usize,
        projection: TextureProjection,
        surface: &SurfaceMesh,
        unit: f64,
    ) -> Option<f64> {
        let metres = match projection {
            TextureProjection::Uv => {
                let material = self.evaluators.get(set)?.material;
                let (mut area, mut flat) = (0.0f64, 0.0f64);
                for t in 0..surface.triangles.len() {
                    if surface.triangle_material[t] == material {
                        let [a, b, c] = surface.triangle_positions(t as u32);
                        area += f64::from((b - a).cross(c - a).length());
                        let uv = surface.authored_triangle_uvs(t as u32);
                        flat += f64::from(uv_raster::signed_area2(uv).abs());
                    }
                }
                // (A size is told in widths of the tile.)
                let shape = crate::workspace::shape_of(self.project.texture_sets[set].resolution);
                (area / flat / f64::from(shape)).sqrt() * unit
            }
            TextureProjection::Planar | TextureProjection::Triplanar => {
                f64::from(self.model_size()) * unit
            }
            // (Round a ball or a tube a repeat is a share of the turn.)
            _ => return None,
        };
        (metres.is_finite() && metres > 0.0).then_some(metres)
    }

    /// `placement` with the size its real size comes to here.
    pub fn sized(
        &self,
        set: usize,
        placement: &TexturePlacement,
        surface: &SurfaceMesh,
        unit: f64,
    ) -> TexturePlacement {
        let mut out = *placement;
        if let Some(real) = placement.real
            && let Some(one) = self.picture_scale(set, placement.projection, surface, unit)
        {
            let (lo, hi) = cadmium_painting::TEXTURE_SIZE;
            out.size = ((f64::from(real) / one) as f32).clamp(lo, hi);
        }
        out
    }

    /// Gives the pictures with a real size among `layers` the size it comes to.
    pub(crate) fn size_layers(
        &self,
        set: usize,
        layers: &mut Vec<cadmium_document::Layer>,
        surface: &SurfaceMesh,
        unit: f64,
    ) {
        let mut ts = cadmium_document::TextureSet {
            layers: std::mem::take(layers),
            ..self.project.texture_sets[set].bare()
        };
        ts.for_each_placement_mut(&mut |p, _| *p = self.sized(set, p, surface, unit));
        *layers = ts.layers;
    }

    /// `layer` with its pictures as large as their real size comes to on this model.
    pub(crate) fn with_real_sizes(
        &self,
        layer: cadmium_document::Layer,
    ) -> cadmium_document::Layer {
        let mut one = vec![layer];
        self.size_layers(self.active_set, &mut one, &self.surface, self.project.unit);
        one.remove(0)
    }

    /// The same for all that is there, after the mesh was replaced (nothing to undo).
    pub(crate) fn keep_real_sizes(&mut self) {
        for command in self.real_sizes(self.project.unit, &self.surface) {
            match self.project.apply(command) {
                Ok((_, affected)) => self.refresh(affected),
                Err(e) => log::error!("images keep the size they had: {e}"),
            }
        }
    }

    /// What makes every picture with a real size have it, with `unit` metres to a length of one.
    fn real_sizes(&self, unit: f64, surface: &SurfaceMesh) -> Vec<Command> {
        let mut out = Vec::new();
        for (i, ts) in self.project.texture_sets.iter().enumerate() {
            let mut layers = ts.layers.clone();
            self.size_layers(i, &mut layers, surface, unit);
            if layers != ts.layers {
                out.push(Command::SetLayers { set: ts.id, layers });
            }
        }
        out
    }

    /// The resolution nearest to `aim` texels to a metre that Texture Set `set` can have.
    pub fn resolution_for(&self, set: usize, stats: &LayoutStats, aim: f64) -> [u32; 2] {
        let now = self.texel_density(set, stats);
        let res = self.project.texture_sets[set].resolution;
        if now <= 0.0 || aim <= 0.0 {
            return res;
        }
        // The longer side as near as a power of two is; the shape stays.
        let long = f64::from(res[0].max(res[1]));
        let side = 2f64.powf((long * aim / now).log2().round().clamp(5.0, 13.0));
        let mut out = res.map(|r| ((f64::from(r) / long * side).round() as u32).max(1));
        while out[0].max(out[1]) > 256 && !self.resolution_fits(set, out) {
            out = out.map(|r| (r / 2).max(1));
        }
        out
    }
}

/// The side of a square with as many texels.
fn side_of([w, h]: [u32; 2]) -> f64 {
    (f64::from(w) * f64::from(h)).sqrt()
}

/// What colours of a layout were made for.
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutKey {
    mesh: u64,
    revision: u64,
    pub view: LayoutView,
    /// Texel density also depends on these: what is aimed for, the unit and the resolutions.
    aim: u64,
    unit: u64,
    resolutions: Vec<([u32; 2], BTreeMap<u32, u8>)>,
}

impl Session {
    /// What the layout's colours depend on, as it is now.
    pub fn layout_key(&self) -> Option<LayoutKey> {
        let ws = self.ws.as_ref()?;
        let view = self.settings.uv.shown;
        let dense = view == LayoutView::Density;
        Some(LayoutKey {
            mesh: self.mesh_generation,
            revision: ws.surface.uv_revision,
            view,
            aim: if dense {
                self.density_aim().to_bits()
            } else {
                0
            },
            unit: if dense { ws.project.unit.to_bits() } else { 0 },
            resolutions: ws
                .project
                .texture_sets
                .iter()
                .filter(|_| dense || view == LayoutView::Stretch)
                .map(|t| (t.resolution, t.tile_scales.clone()))
                .collect(),
        })
    }

    /// Every triangle's colour in the layout's view, once the layout is measured.
    pub fn layout_colors(&mut self) -> Option<Vec<[u8; 3]>> {
        self.measure_layout();
        let info = self.layout_info()?;
        let ws = self.ws.as_ref()?;
        Some(ws.layout_colors(info, self.settings.uv.shown, self.density_aim()))
    }

    /// Brings the model's colours in the 3D view of the layout up to date.
    pub(crate) fn color_layout(&mut self) {
        let key = self.layout_key();
        if key.is_none() || self.layout_colored == key {
            return;
        }
        let Some(colors) = self.layout_colors() else {
            return;
        };
        if let Some(r) = &mut self.renderer {
            r.set_layout_colors(&colors);
            self.layout_colored = key;
        }
    }

    /// The layout's measures, if they are up to date.
    pub fn layout_info(&self) -> Option<&Arc<LayoutInfo>> {
        let ws = self.ws.as_ref()?;
        self.measuring
            .info
            .as_ref()
            .filter(|i| i.revision == ws.surface.uv_revision && i.shapes == ws.tile_shapes())
    }

    /// Takes the layout's measures in the background if there are none (each frame something shows
    /// them).
    pub fn measure_layout(&mut self) {
        let Some(ws) = &self.ws else { return };
        let revision = ws.surface.uv_revision;
        if let Some((of, rx)) = &self.measuring.running {
            match rx.try_recv() {
                Ok(info) => {
                    let _ = of;
                    self.measuring.info = Some(Arc::new(info));
                    self.measuring.running = None;
                }
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => self.measuring.running = None,
            }
        }
        if self.layout_info().is_some() {
            return;
        }
        let Some(ws) = &self.ws else { return };
        let (tx, rx) = std::sync::mpsc::channel();
        let (surface, shapes) = (ws.surface.clone(), ws.tile_shapes());
        let waker = self.waker();
        std::thread::spawn(move || {
            let _ = tx.send(LayoutInfo::measure(&surface, shapes));
            waker();
        });
        self.measuring.running = Some((revision, rx));
    }

    /// Whether the selected layer or mask effect has a picture laid by the UVs: its real size is
    /// told by the layout's measures.
    pub fn picture_needs_layout(&self) -> bool {
        use crate::pictures::PictureOf;
        [PictureOf::Fill, PictureOf::Mask].into_iter().any(|of| {
            self.placement(of)
                .is_some_and(|p| p.projection == TextureProjection::Uv)
        })
    }

    /// [`Session::measure_layout`], and waits for it.
    pub fn measured_layout(&mut self) -> Option<Arc<LayoutInfo>> {
        while self.layout_info().is_none() {
            self.measure_layout();
            self.ws.as_ref()?;
            if self.layout_info().is_none() {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        self.layout_info().cloned()
    }

    /// The Texture Sets the UV layout panel is for: the active one, or all.
    pub fn uv_sets(&self) -> Vec<usize> {
        let Some(ws) = &self.ws else {
            return Vec::new();
        };
        if self.settings.uv.all_sets {
            (0..ws.project.texture_sets.len())
                .filter(|&i| ws.evaluators[i].material != u32::MAX)
                .collect()
        } else {
            vec![ws.active_set]
        }
    }

    /// The density aimed for, in texels to a metre.
    pub fn density_aim(&self) -> f64 {
        f64::from(self.settings.uv.density) * 100.0
    }

    /// Unwraps `sets` in the background as `settings` say.
    pub fn unwrap(&mut self, sets: Vec<usize>, settings: UnwrapSettings) {
        let (what, stage) = if settings.flatten {
            ("Unwrapping", "Making islands")
        } else {
            ("Packing the UV islands", "Finding the largest size")
        };
        let progress = Arc::new(cadmium_baking::Progress::default());
        progress.begin(stage, 1000);
        let p = progress.clone();
        self.change_uvs(what, Some(progress), move |ws| {
            let done = std::sync::atomic::AtomicUsize::new(0);
            let told = |share: f32| {
                let now = (share * 1000.0) as usize;
                let before = done.fetch_max(now, std::sync::atomic::Ordering::Relaxed);
                p.advance(now.saturating_sub(before));
                !p.is_cancelled()
            };
            let report = ws.unwrap(&sets, &settings, &told)?;
            Ok((report.summary(), report))
        });
    }

    /// Goes back to the UVs in the mesh's file, for `sets`.
    pub fn restore_file_uvs(&mut self, sets: Vec<usize>) {
        self.change_uvs("Restoring the original UVs", None, move |ws| {
            let report = ws.restore_file_uvs(&sets)?;
            Ok(("Restored the original UVs".into(), report))
        });
    }

    pub(crate) fn change_uvs(
        &mut self,
        label: &str,
        progress: Option<Arc<cadmium_baking::Progress>>,
        work: impl FnOnce(&mut Workspace) -> Result<(String, crate::uvs::UvReport), String>
        + Send
        + 'static,
    ) {
        self.spawn_with_workspace(label, None, move |ws| {
            let (mut said, report) = work(ws)?;
            for lost in &report.lost {
                said.push_str(". ");
                said.push_str(lost);
            }
            ws.bake_again = report.rebake;
            Ok(said)
        });
        if let Some(job) = &mut self.job {
            job.progress = progress;
        }
    }

    /// Gives `sets` the resolutions nearest to the density aimed for (one step to undo).
    pub fn match_density(&mut self, sets: Vec<usize>) {
        let Some(info) = self.measured_layout() else {
            return;
        };
        let aim = self.density_aim();
        let Some(ws) = &self.ws else { return };
        let mut commands = Vec::new();
        let mut need = 0;
        for &i in &sets {
            let Some(stats) = info.stats.get(&ws.evaluators[i].material) else {
                continue;
            };
            let resolution = ws.resolution_for(i, stats, aim);
            let ts = &ws.project.texture_sets[i];
            if resolution != ts.resolution {
                let [w, h] = ws.texture_size(i, resolution);
                if resolution[0] > ts.resolution[0] {
                    need += crate::memory::set_bytes(u64::from(w) * u64::from(h));
                }
                commands.push(Command::SetResolution {
                    set: ts.id,
                    resolution,
                });
            }
        }
        if commands.is_empty() {
            self.notify(Level::Info, "Resolutions already match that density.");
            return;
        }
        if need > 0 && !crate::memory::available(need) {
            let msg = format!(
                "Not enough memory for that density: about {} needed. Close other applications, or aim for less.",
                crate::memory::size_label(need)
            );
            self.notify(Level::Error, msg);
            return;
        }
        let count = commands.len();
        self.spawn_with_workspace("Changing resolutions", None, move |ws| {
            ws.execute("Match texel density", Command::Batch(commands))
                .map(|()| match count {
                    1 => "Changed the resolution of 1 Texture Set".to_owned(),
                    n => format!("Changed the resolutions of {n} Texture Sets"),
                })
        });
    }

    /// Makes the model `metres` large along `axis` (0 across, 1 up, 2 deep), as far as its unit
    /// goes: the mesh stays as it is.
    pub fn set_real_size(&mut self, axis: usize, metres: f64) {
        let Some(ws) = &mut self.ws else { return };
        let now = ws.real_size()[axis];
        if now <= 0.0 {
            return;
        }
        let (lo, hi) = cadmium_document::UNIT_RANGE;
        let unit = (ws.project.unit * metres / now).clamp(lo, hi);
        if let Err(e) = ws.set_unit(unit) {
            self.notify(Level::Error, e);
        }
    }

    /// A length on the model as it is shown: in the unit the user reads.
    pub fn length(&self, scene: f32) -> String {
        let unit = self.ws.as_ref().map_or(1.0, |w| w.project.unit);
        self.settings.length_unit.write(f64::from(scene) * unit)
    }

    /// The unit lengths are shown in.
    pub fn length_unit(&self) -> LengthUnit {
        self.settings.length_unit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadmium_document::{Layer, LayerContent, LayerId};
    use cadmium_painting::{SurfaceTexture, TextureSource};

    fn open(mesh: &str) -> Session {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.perform(crate::session::PendingAction::Open(mesh.into()));
        s.wait_for_job();
        assert!(s.ws.is_some());
        s
    }

    /// A fill layer with a picture laid in `projection`.
    fn picture(s: &mut Session, projection: TextureProjection) -> LayerId {
        let ws = s.ws.as_mut().expect("open");
        let mut textures = cadmium_document::FillTextures::default();
        let source = TextureSource::Builtin(cadmium_painting::BuiltinAlpha::Bricks);
        let channel = cadmium_material::Channel::Height;
        textures
            .channels
            .insert(channel, SurfaceTexture::new(source));
        textures.placement.projection = projection;
        let id = ws.new_id();
        let mut layer = Layer::fill(id, "Bricks", Default::default());
        layer.content = LayerContent::Fill {
            values: Default::default(),
            textures: Some(Box::new(textures)),
        };
        ws.insert_layer("Add", layer).expect("added");
        id
    }

    fn size(s: &Session) -> TexturePlacement {
        s.placement(crate::pictures::PictureOf::Fill)
            .expect("a picture")
    }

    #[test]
    fn density_is_counted_in_texels_to_a_real_length() {
        let mut s = open("fixture:cube");
        let info = s.measured_layout().expect("measured");
        let ws = s.ws.as_mut().expect("open");
        let stats = info.stats[&0];
        let side = f64::from(ws.project.texture_sets[0].resolution[0]);
        let before = ws.texel_density(0, &stats);
        assert!((before - side * f64::from(stats.density)).abs() < 1e-6);
        // A cube ten times as small has ten times as many texels to a metre.
        ws.set_unit(0.1).expect("smaller");
        assert!((ws.texel_density(0, &stats) / before - 10.0).abs() < 1e-6);
        let d = ws.texel_density(0, &stats);
        assert_eq!(
            f64::from(ws.resolution_for(0, &stats, d / 4.0)[0]),
            side / 4.0
        );
        assert_eq!(ws.resolution_for(0, &stats, d * 1e9), [8192; 2]);
        // Coloured by it: green where it is as aimed for, blue below, red above.
        let color = |aim: f64| ws.layout_colors(&info, LayoutView::Density, aim)[0];
        let (low, right, high) = (color(d * 16.0), color(d), color(d / 16.0));
        assert!(low[2] > 200 && right[1] > 180 && high[0] > 200);
        for view in LayoutView::ALL {
            let colors = ws.layout_colors(&info, view, d);
            assert_eq!(colors.len(), ws.surface.triangles.len());
            let (w, h, px) = ws.layout_pixels(0, &colors);
            assert_eq!(px.len(), (w * h * 4) as usize);
        }
    }

    #[test]
    fn pictures_with_a_real_size_keep_it() {
        use crate::pictures::PictureOf;
        let mut s = open("fixture:cube");
        picture(&mut s, TextureProjection::Triplanar);
        let one = s
            .picture_unit(TextureProjection::Triplanar)
            .expect("of the model's size");
        assert!((one - 3f64.sqrt()).abs() < 1e-6, "{one}");
        s.set_real_width(PictureOf::Fill, Some(0.25));
        let first = size(&s);
        assert!((f64::from(first.size) * one - 0.25).abs() < 1e-6);
        assert_eq!(first.real, Some(0.25));
        // The model is half as large: the picture is twice as large on it. One step to undo.
        s.ws.as_mut().expect("open").set_unit(0.5).expect("smaller");
        assert!((size(&s).size / first.size - 2.0).abs() < 1e-5);
        s.undo(false);
        assert_eq!(size(&s), first);
        // Sized by hand it is told anew; laid in another way it is forgotten.
        s.edit_placement(PictureOf::Fill, "Size", false, |p| p.size *= 2.0);
        assert!((size(&s).real.expect("still") - 0.5).abs() < 1e-6);
        s.edit_placement(PictureOf::Fill, "Lay", false, |p| {
            p.projection = TextureProjection::Uv;
        });
        assert_eq!(size(&s).real, None);

        // By the UVs: other ones make its size another, for it to be as wide as it was.
        assert_eq!(s.picture_unit(TextureProjection::Uv), None, "not measured");
        assert!(s.picture_needs_layout());
        s.measured_layout().expect("measured");
        s.set_real_width(PictureOf::Fill, Some(0.5));
        let before = size(&s);
        let one = s.picture_unit(TextureProjection::Uv).expect("measured");
        assert!((f64::from(before.size) * one - 0.5).abs() < 1e-4);
        s.unwrap(vec![0], UnwrapSettings::default());
        s.wait_for_job();
        s.measured_layout().expect("measured");
        let after = size(&s);
        let now = s.picture_unit(TextureProjection::Uv).expect("measured");
        assert!((now / one - 1.0).abs() > 0.05, "another layout");
        assert!((f64::from(after.size) * now - 0.5).abs() < 1e-3);
        assert_eq!(after.real, before.real);

        // A layer that comes from elsewhere is sized for this model.
        let ws = s.ws.as_mut().expect("open");
        let mut layer = ws.project.texture_sets[0]
            .layer(ws.active_layer.expect("selected"))
            .expect("there")
            .clone();
        layer.id = ws.new_id();
        if let LayerContent::Fill {
            textures: Some(t), ..
        } = &mut layer.content
        {
            t.placement.size = 50.0;
        }
        ws.insert_layer("Add", layer).expect("added");
        assert!((size(&s).size - after.size).abs() < 1e-4);
    }

    #[test]
    fn a_brush_can_have_a_real_size() {
        let mut s = open("fixture:cube");
        s.settings.paint.real_sized = true;
        s.settings.paint.real_size = 0.1;
        assert!((s.brush_radius() - 0.05).abs() < 1e-6);
        assert_eq!(s.length(2.0 * s.brush_radius()), "10 cm");
        s.set_real_size(1, 0.5);
        assert!((s.brush_radius() - 0.1).abs() < 1e-6, "of a smaller model");
        assert_eq!(s.length(2.0 * s.brush_radius()), "10 cm");
        s.scale_brush(2.0);
        assert!((s.settings.paint.real_size - 0.2).abs() < 1e-6);
    }

    #[test]
    fn unwrapping_can_be_cancelled_and_bakes_again() {
        let mut s = open("fixture:cube");
        s.bake();
        s.wait_for_job();
        let baked = |s: &Session| {
            let ws = s.ws.as_ref().expect("open");
            ws.project.texture_sets[0].baked.is_some()
        };
        assert!(baked(&s));
        s.unwrap(vec![0], UnwrapSettings::default());
        s.wait_for_job();
        assert!(baked(&s), "for the new layout");
        assert!(s.ws.as_ref().expect("open").has_made_uvs(0));
        s.unwrap(
            vec![0],
            UnwrapSettings {
                tiles: 2,
                ..Default::default()
            },
        );
        if let Some(p) = s.job.as_ref().and_then(|j| j.progress.as_ref()) {
            p.cancel();
        }
        s.wait_for_job();
        assert!(s.ws.is_some() && !s.busy());
    }
}
