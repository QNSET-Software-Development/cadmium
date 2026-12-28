//! A Texture Set made larger than it is worked on, for an export.
//!
//! Paint is strokes and everything over it is made by rules, so textures can be made at any size: a
//! project is worked on small and exported large. A Texture Set with UDIM tiles is made a tile at a
//! time, the others lying beside it as they are worked on (strokes and filters read across them),
//! so that no more than one large tile is ever held, however many there are.

use crate::workspace::{BakeFailure, BakeJob, BakeShared, Workspace, effective_tile_scales};
use cadmium_baking::{BakedMaps, Progress, SurfaceAttributes};
use cadmium_compositor::SetEvaluator;
use cadmium_document::{MAX_TILE_HALVINGS, TextureSet};
use cadmium_mesh::{Bvh, SurfaceMesh, UdimLayout};
use cadmium_painting::{AlphaLibrary, ImageLibrary};
use glam::Vec3;
use std::sync::Arc;

/// Each part of a texture with its rectangle (x, y, width, height): the UDIM tiles, or all of it.
type Cells = Vec<[u32; 4]>;

/// What making a Texture Set (or a UDIM tile of it) larger needs, apart from the workspace.
pub(crate) struct Enlarging {
    /// Its layers, at the size to be made.
    stack: TextureSet,
    tile: Option<u32>,
    material: u32,
    surface: Arc<SurfaceMesh>,
    bvh: Arc<Bvh>,
    objects: Arc<Vec<String>>,
    alphas: Arc<AlphaLibrary>,
    images: Arc<ImageLibrary>,
    gpu_painting: bool,
    /// The mesh maps there are, on what surface data, and where its tiles lie.
    baked: Option<(Arc<BakedMaps>, Arc<SurfaceAttributes>, Cells)>,
    /// Bakes them at the size made.
    job: Option<BakeJob>,
    note: Option<String>,
}

/// A Texture Set (or the UDIM tile `tile` of it) at another size than it is worked on.
pub(crate) struct Enlarged {
    pub stack: TextureSet,
    pub surface: Arc<SurfaceMesh>,
    pub bvh: Arc<Bvh>,
    pub evaluator: SetEvaluator,
    /// The tile and where it is in the texture.
    pub tile: Option<(u32, [u32; 4])>,
    /// What there is to say about its mesh maps.
    pub note: Option<String>,
}

fn cells(surface: &SurfaceMesh, material: u32, resolution: [u32; 2]) -> Cells {
    match surface.udim_layout(material) {
        None => vec![[0, 0, resolution[0], resolution[1]]],
        Some(l) => (0..l.tiles.len())
            .map(|k| {
                let (x, y, w, h) = l.tile_rect(k, resolution);
                [x, y, w, h]
            })
            .collect(),
    }
}

impl Workspace {
    /// How many times Texture Set `set` is doubled for its textures to be at least `size` texels
    /// along the longer side (0: they are that large, or no size is asked for).
    pub fn doublings(&self, set: usize, size: Option<u32>) -> u32 {
        let [w, h] = self.project.texture_sets[set].resolution;
        let longer = w.max(h).max(1);
        size.map_or(0, |s| s.div_ceil(longer).next_power_of_two().ilog2())
    }

    /// The layers of Texture Set `set` doubled `by` times: all of it, or its UDIM tile `tile` with
    /// the others as they are.
    fn doubled(&self, set: usize, tile: Option<u32>, by: u32) -> TextureSet {
        let mut stack = self.stack(set).clone();
        stack.baked = None;
        stack.resolution = stack.resolution.map(|r| r << by);
        if let (Some(tile), Some(layout)) = (tile, self.udim_layout(set)) {
            let own = effective_tile_scales(&self.project.texture_sets[set]);
            stack.tile_scales = layout
                .tiles
                .iter()
                .map(|t| {
                    let k = own.get(t).copied().unwrap_or(0);
                    let less = if *t == tile { 0 } else { by as u8 };
                    (*t, (k + less).min(MAX_TILE_HALVINGS))
                })
                .filter(|(_, k)| *k > 0)
                .collect();
        }
        stack
    }

    /// Whether Texture Set `set` (or its tile `tile`) can be made that much larger.
    pub fn can_double(&self, set: usize, tile: Option<u32>, by: u32) -> bool {
        let [w, h] = self.project.texture_sets[set].resolution;
        if u64::from(w.max(h)) << by.min(32) > u64::from(crate::workspace::MAX_TEXTURE_SIDE) {
            return false;
        }
        let stack = self.doubled(set, tile, by);
        let size = match self.udim_layout(set) {
            None => stack.resolution,
            Some(l) => UdimLayout::with_scales(l.tiles.clone(), &effective_tile_scales(&stack))
                .texture_size(stack.resolution),
        };
        crate::workspace::within_limits(size)
    }

    /// What making Texture Set `set` (or its UDIM tile `tile`) `by` doublings larger needs. With
    /// `bake` its mesh maps are baked at that size, else (or when they are not of what they would
    /// be baked from now) enlarged.
    pub(crate) fn enlarging(
        &self,
        set: usize,
        tile: Option<u32>,
        by: u32,
        bake: Option<(
            &Arc<BakeShared>,
            Option<Arc<cadmium_gpu_compositor::GpuBaker>>,
        )>,
    ) -> Enlarging {
        let ev = &self.evaluators[set];
        let ts = &self.project.texture_sets[set];
        let mut note = None;
        let baked = ev.baked().map(|maps| {
            let from = cells(&self.surface, ev.material, ts.resolution);
            (maps.clone(), ev.attributes().clone(), from)
        });
        let mut job = None;
        if let Some((shared, baker)) = bake.filter(|_| baked.is_some()) {
            if self.bake_state(set) == Some(true) {
                let mut bake = self.bake_job();
                bake.only_set(ts.id, shared.clone());
                if let Some(baker) = baker {
                    bake.use_gpu(baker);
                }
                job = Some(bake);
            } else {
                note = Some(format!(
                    "Mesh maps of {} are out of date and were enlarged. Rebake them and export again.",
                    ts.material
                ));
            }
        }
        Enlarging {
            stack: self.doubled(set, tile, by),
            tile,
            material: ev.material,
            surface: self.surface.clone(),
            bvh: self.bvh.clone(),
            objects: Arc::new(self.scene.objects.iter().map(|o| o.path.clone()).collect()),
            alphas: self.alphas.clone(),
            images: ev.images().clone(),
            gpu_painting: self.gpu_painting(),
            baked,
            job,
            note,
        }
    }
}

impl Enlarging {
    /// Makes it. Its paint is still to be put on by the graphics card, if that is what paints.
    pub fn run(self, progress: &Progress) -> Result<Enlarged, String> {
        let Enlarging {
            stack,
            tile,
            material,
            surface,
            bvh,
            mut note,
            ..
        } = self;
        let mut surface = (*surface).clone();
        surface.set_tile_scales(material, &effective_tile_scales(&stack));
        let surface = Arc::new(surface);
        let [w, h] = surface.texture_size(material, stack.resolution);
        let need = crate::memory::set_bytes(u64::from(w) * u64::from(h));
        if !crate::memory::available(need) {
            return Err(format!(
                "not enough memory for {} at that size (about {} needed)",
                stack.material,
                crate::memory::size_label(need)
            ));
        }
        let mut ev = SetEvaluator::new(&surface, &stack, material);
        ev.set_objects(self.objects);
        ev.set_alphas(self.alphas);
        ev.set_images(self.images);
        if self.gpu_painting {
            ev.use_gpu_rasters();
        }
        let to = cells(&surface, material, stack.resolution);
        let at = tile.and_then(|tile| {
            let k = surface
                .udim_layout(material)?
                .tiles
                .iter()
                .position(|t| *t == tile)?;
            Some((tile, to[k]))
        });
        if let Some((maps, attrs, from)) = self.baked {
            let mut new = Arc::new(resampled(&maps, &attrs, &from, ev.attributes(), &to));
            if let Some(job) = self.job {
                let [x0, y0, tw, th] = at.map_or([0, 0, w, h], |(_, r)| r);
                let texels = (0..w * h)
                    .map(|t| {
                        let (x, y) = (t % w, t / w);
                        x >= x0 && x < x0 + tw && y >= y0 && y < y0 + th
                    })
                    .collect();
                match job.at_another_size(
                    &surface,
                    &bvh,
                    &ev,
                    &stack,
                    new.clone(),
                    texels,
                    progress,
                ) {
                    Ok(Some(maps)) => new = maps,
                    Ok(None) => {
                        note = Some(format!(
                            "Mesh maps of {} are out of date and were enlarged. Rebake them and export again.",
                            stack.material
                        ));
                    }
                    Err(BakeFailure::Cancelled) => return Err("canceled".into()),
                    Err(BakeFailure::Failed(e)) => {
                        note = Some(format!(
                            "Mesh maps of {} were enlarged, not baked: {e}",
                            stack.material
                        ));
                    }
                }
            }
            ev.set_baked(Some(new));
        }
        ev.sync(&surface, &bvh, &stack);
        Ok(Enlarged {
            stack,
            surface,
            bvh,
            evaluator: ev,
            tile: at,
            note,
        })
    }
}

/// One row of every map.
struct Row<'a> {
    y: u32,
    ao: &'a mut [u16],
    curvature: &'a mut [u16],
    thickness: &'a mut [u16],
    normal: &'a mut [u32],
    world_normal: &'a mut [u32],
    position: &'a mut [[u16; 3]],
    heights: &'a mut [u16],
    id: &'a mut [[u8; 4]],
    opacity: &'a mut [u16],
    bent_normal: &'a mut [u32],
}

/// The mesh maps `old`, whose tiles lie at `from`, on the texture with the surface data `attrs`,
/// where they lie at `to`: smoothly enlarged, and as they were where a tile's size is the same.
fn resampled(
    old: &BakedMaps,
    old_attrs: &SurfaceAttributes,
    from: &[[u32; 4]],
    attrs: &SurfaceAttributes,
    to: &[[u32; 4]],
) -> BakedMaps {
    use cadmium_baking::{oct_decode16, oct_encode16};
    let mut out = BakedMaps::neutral(attrs, &old.settings);
    (out.bounds, out.skew) = (old.bounds, old.skew);
    out.made.clone_from(&old.made);
    let width = attrs.width as usize;
    let mut rows: Vec<Row> = Vec::with_capacity(attrs.height as usize);
    {
        let mut ao = out.ao.chunks_mut(width);
        let mut curvature = out.curvature.chunks_mut(width);
        let mut thickness = out.thickness.chunks_mut(width);
        let mut normal = out.normal.chunks_mut(width);
        let mut world_normal = out.world_normal.chunks_mut(width);
        let mut position = out.position.chunks_mut(width);
        let mut heights = out.heights.chunks_mut(width);
        let mut id = out.id.chunks_mut(width);
        let mut opacity = out.opacity.chunks_mut(width);
        let mut bent_normal = out.bent_normal.chunks_mut(width);
        for y in 0..attrs.height {
            let mut row = || {
                Some(Row {
                    y,
                    ao: ao.next()?,
                    curvature: curvature.next()?,
                    thickness: thickness.next()?,
                    normal: normal.next()?,
                    world_normal: world_normal.next()?,
                    position: position.next()?,
                    heights: heights.next()?,
                    id: id.next()?,
                    opacity: opacity.next()?,
                    bent_normal: bent_normal.next()?,
                })
            };
            rows.extend(row());
        }
    }
    let fill = |row: &mut Row| {
        for (a, b) in from.iter().zip(to) {
            if row.y < b[1] || row.y >= b[1] + b[3] {
                continue;
            }
            // Where a texel's middle is among the old texels of its tile, and the nearest two.
            let near = |k: u32, new: u32, old: u32| {
                let at = (k as f32 + 0.5) * old as f32 / new as f32 - 0.5;
                let low = at.floor();
                let clamp = |v: f32| v.clamp(0.0, old as f32 - 1.0) as u32;
                (clamp(low), clamp(low + 1.0), at - low)
            };
            let (y0, y1, fy) = near(row.y - b[1], b[3], a[3]);
            for x in b[0]..b[0] + b[2] {
                let i = x as usize;
                if !attrs.valid[row.y as usize * width + i] {
                    continue;
                }
                let (x0, x1, fx) = near(x - b[0], b[2], a[2]);
                let at = |x: u32, y: u32| ((a[1] + y) * old.width + a[0] + x) as usize;
                let mut taps = [
                    (at(x0, y0), (1.0 - fx) * (1.0 - fy)),
                    (at(x1, y0), fx * (1.0 - fy)),
                    (at(x0, y1), (1.0 - fx) * fy),
                    (at(x1, y1), fx * fy),
                ];
                let mut sum = 0.0;
                for (t, weight) in &mut taps {
                    if !old_attrs.valid[*t] {
                        *weight = 0.0;
                    }
                    sum += *weight;
                }
                if sum <= 0.0 {
                    continue;
                }
                let value = |map: &[u16]| {
                    let v: f32 = taps.iter().map(|(t, w)| f32::from(map[*t]) * w).sum();
                    (v / sum).round() as u16
                };
                let direction = |map: &[u32]| {
                    let v: Vec3 = taps.iter().map(|(t, w)| oct_decode16(map[*t]) * *w).sum();
                    let nearest = taps
                        .iter()
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .map_or(0, |(t, _)| map[*t]);
                    if taps.iter().filter(|(_, w)| *w > 0.0).count() < 2 {
                        return nearest;
                    }
                    v.try_normalize().map_or(nearest, oct_encode16)
                };
                row.ao[i] = value(&old.ao);
                row.curvature[i] = value(&old.curvature);
                row.thickness[i] = value(&old.thickness);
                row.heights[i] = value(&old.heights);
                row.opacity[i] = value(&old.opacity);
                row.normal[i] = direction(&old.normal);
                row.world_normal[i] = direction(&old.world_normal);
                row.bent_normal[i] = direction(&old.bent_normal);
                row.position[i] = std::array::from_fn(|k| {
                    let v: f32 = taps
                        .iter()
                        .map(|(t, w)| f32::from(old.position[*t][k]) * w)
                        .sum();
                    (v / sum).round() as u16
                });
                // (Colours that tell parts apart do not mix.)
                if let Some((t, _)) = taps.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                    row.id[i] = old.id[*t];
                }
            }
        }
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = rows.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for rows in rows.chunks_mut(share) {
            scope.spawn(|| rows.iter_mut().for_each(&fill));
        }
    });
    drop(rows);
    out
}

#[cfg(test)]
mod tests {
    use crate::session::Session;
    use crate::workspace::Workspace;
    use cadmium_document::{Command, FilterKind, Layer, LayerContent, Mask, MaskBase, MaskEffect};
    use cadmium_export::preset::WrittenFile;
    use cadmium_material::Channel;
    use cadmium_painting::{BuiltinAlpha, SurfaceTexture, TextureSource};
    use cadmium_procedural::Generator;
    use glam::Vec3;
    use std::path::Path;

    fn session(model: &str, side: u32) -> Session {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws = Some(Workspace::new_project(model, side).expect("workspace"));
        s.settings.export.preset = "Separate maps".into();
        s
    }

    /// A stroke at height `y`, bricks with relief, dirt by the baked maps, and a blur when that is
    /// wanted.
    fn work(s: &mut Session, xs: [f32; 3], y: f32, blur: bool) {
        let ws = s.ws.as_mut().expect("ws");
        let hits = xs.map(|x| ws.pick(Vec3::new(x, y, 5.0), -Vec3::Z).expect("a hit"));
        let brush = cadmium_painting::BrushParams {
            radius: 0.1,
            ..Default::default()
        };
        let red = [(Channel::BaseColor, [1.0, 0.0, 0.0, 1.0])].into();
        ws.begin_stroke(&hits[0], cadmium_painting::Tool::Paint, brush, red, 1.0)
            .expect("begun");
        for h in &hits[1..] {
            ws.continue_stroke(Some(h));
        }
        ws.end_stroke();
        let mut bricks = Layer::fill(ws.new_id(), "Bricks", Default::default());
        let mut textures = cadmium_document::FillTextures::default();
        let source = TextureSource::Builtin(BuiltinAlpha::Bricks);
        textures
            .channels
            .insert(Channel::Height, SurfaceTexture::new(source));
        bricks.content = LayerContent::Fill {
            values: Default::default(),
            textures: Some(Box::new(textures)),
        };
        ws.insert_layer("Bricks", bricks).expect("a layer");
        let values = [(Channel::Roughness, [0.9; 4])].into();
        let mut dirt = Layer::fill(ws.new_id(), "Dirt", values);
        let mut mask = Mask::new(MaskBase::Black);
        let generator = Generator::Dirt(Default::default());
        mask.effects
            .push(MaskEffect::generator(ws.new_id(), generator));
        dirt.mask = Some(mask);
        ws.insert_layer("Dirt", dirt).expect("a layer");
        if blur {
            ws.add_filter_layer(FilterKind::Blur { radius: 0.02 })
                .expect("a filter");
        }
        s.edit_bake(true, |b| (b.ao_rays, b.thickness_rays) = (8, 4));
        s.bake();
        s.wait_for_job();
    }

    fn export(s: &mut Session, dir: &Path, size: u32) -> Vec<WrittenFile> {
        s.settings.export.size = size;
        let req = s.export_request(dir.to_owned());
        s.export_blocking(req).expect("export").files
    }

    fn values(f: &WrittenFile) -> Vec<f32> {
        cadmium_image_io::read_png(&f.path).expect("read").data
    }

    /// Exporting at a larger size is changing the resolution, baking and exporting.
    #[test]
    fn a_larger_export_is_the_one_of_a_project_worked_on_that_large() {
        let dir = tempfile::tempdir().expect("dir");
        for shape in [[64, 64], [128, 64]] {
            let of = |shape: [u32; 2]| {
                let mut s = session("fixture:step_block", 64);
                let ws = s.ws.as_mut().expect("ws");
                ws.change_resolution(0, shape).expect("resolution");
                work(&mut s, [-0.6, -0.2, 0.3], -0.5, true);
                s
            };
            let mut large = of(shape.map(|v| v * 4));
            let wanted = export(&mut large, &dir.path().join("a"), 0);
            let mut small = of(shape);
            let got = export(&mut small, &dir.path().join("b"), shape[0] * 4);
            assert!(wanted.len() > 3, "{}", wanted.len());
            assert_eq!(wanted.len(), got.len());
            for (a, b) in wanted.iter().zip(&got) {
                assert_eq!((b.width, b.height), (shape[0] * 4, shape[1] * 4));
                assert!(values(a) == values(b), "{}", a.path.display());
            }
            // The project is as it was, and exports so.
            let ws = small.ws.as_ref().expect("ws");
            assert_eq!(ws.project.texture_sets[0].resolution, shape);
            let same = export(&mut small, &dir.path().join("c"), 0);
            assert_eq!((same[0].width, same[0].height), (shape[0], shape[1]));
            // Without baking, the maps there are are enlarged: close, but not the same.
            small.settings.export.bake = false;
            let near = export(&mut small, &dir.path().join("d"), shape[0] * 4);
            let mut most = 0.0f32;
            for (a, b) in wanted.iter().zip(&near) {
                let (a, b) = (values(a), values(b));
                let sum: f32 = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).sum();
                most = most.max(sum / a.len() as f32);
            }
            assert!(most > 0.0 && most < 0.02, "{most}");
        }
    }

    /// UDIM tiles are made one at a time, each at its own share of the size.
    #[test]
    fn udim_tiles_are_enlarged_one_at_a_time() {
        let dir = tempfile::tempdir().expect("dir");
        let of = |side: u32| {
            let mut s = session("fixture:udim_plane", side);
            let ws = s.ws.as_mut().expect("ws");
            let set = ws.project.texture_sets[0].id;
            let (tile, scale) = (1002, 1);
            ws.execute("Tile", Command::SetTileScale { set, tile, scale })
                .expect("a scale");
            work(&mut s, [0.8, 1.0, 1.2], 0.5, false);
            s
        };
        let wanted = export(&mut of(512), &dir.path().join("a"), 0);
        let mut small = of(128);
        let got = export(&mut small, &dir.path().join("b"), 512);
        assert_eq!(wanted.len(), got.len());
        let mut tiles = std::collections::BTreeSet::new();
        for b in &got {
            let a = wanted
                .iter()
                .find(|a| a.path.file_name() == b.path.file_name())
                .expect("the same files");
            let side = if b.udim == Some(1002) { 256 } else { 512 };
            assert_eq!((b.width, b.height), (side, side));
            assert_eq!((a.width, a.udim), (b.width, b.udim));
            // (A tile lies elsewhere in the texture: positions round another way in the last bit.)
            let apart = values(a)
                .iter()
                .zip(values(b))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(apart <= 1.001 / 255.0, "{} {apart}", a.path.display());
            tiles.insert(b.udim);
        }
        assert_eq!(tiles.len(), 3);

        // A model takes them as it would take whole textures, and its shape from their height.
        let model = |s: &mut Session, name: &str, size: u32| {
            s.settings.export.size = size;
            let m = &mut s.settings.export.model;
            m.format = cadmium_export::model::ModelFormat::Obj;
            (m.relief, m.relief_depth, m.subdivide) = (true, 0.05, 1);
            let path = dir.path().join(name).join("plane.obj");
            let req = s.model_request(path);
            let report = s.export_blocking(req).expect("export");
            let text = std::fs::read_to_string(&report.model[0]).expect("read");
            let points: Vec<f32> = text
                .lines()
                .filter_map(|l| l.strip_prefix("v "))
                .flat_map(|l| l.split(' ').map(|v| v.parse::<f32>().expect("a number")))
                .collect();
            (points, report.files.len())
        };
        let (a, files) = model(&mut of(512), "m", 0);
        let (b, same) = model(&mut small, "n", 512);
        assert!(files > 3 && files == same && a.len() == b.len());
        assert!(a.iter().any(|v| *v != 0.0 && v.abs() < 0.03), "relief");
        assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-4));

        // Far more tiles than fit at once are no obstacle; a single one that does not is.
        let ws = small.ws.as_ref().expect("ws");
        assert!(ws.can_double(0, Some(1001), 6) && !ws.can_double(0, Some(1001), 8));
        // Maps that are out of date are enlarged, which is said.
        small.edit_bake(true, |b| b.ao_rays = 9);
        let mark = small.log_mark();
        export(&mut small, &dir.path().join("c"), 256);
        let said = small.log_since(mark);
        assert!(said.iter().any(|e| e.text.contains("were enlarged")));
    }
}
