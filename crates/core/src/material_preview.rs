//! Pictures of materials and masks for the library: each is laid on a small ball
//! ([`cadmium_mesh::fixtures::material_ball`]) by the processor's compositor and shaded here,
//! away from the project and the graphics card, on threads of their own.

use crate::session::Waker;
use cadmium_baking::{BakeInput, BakedMaps, Progress};
use cadmium_compositor::SetEvaluator;
use cadmium_document::{BakeSettings, Layer, LayerId, Mask, MeshSource, Project, TextureSet};
use cadmium_graph::Graph;
use cadmium_material::Channel;
use cadmium_material::openpbr::{self, Point};
use cadmium_mesh::{Bvh, SurfaceMesh};
use cadmium_painting::{ChannelValues, ImageLibrary};
use glam::{Vec2, Vec3, Vec4};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, mpsc};

/// Texels a side of the ball's texture.
const TEXTURE: u32 = 256;
/// Samples a side of a picture's pixel.
const SAMPLES: u32 = 2;

/// What a picture is of.
#[derive(Debug, Clone)]
pub enum Subject {
    /// Made in the preview's own project (ids are its own).
    Built(crate::library::SmartMaterial),
    BuiltMask(fn(&mut Project) -> Mask),
    /// (With the graphs they use.)
    Layer(Box<Layer>, Vec<Graph>),
    Mask(Box<Mask>, Vec<Graph>),
    /// A ready-made graph.
    Graph(&'static Graph),
}

/// A point of the ball a sample of the picture sees.
#[derive(Debug, Clone, Copy)]
struct Seen {
    uv: Vec2,
    normal: Vec3,
    tangent: Vec4,
    /// From the point to the viewer.
    view: Vec3,
}

/// The ball, its baked maps and what each sample of a picture of `side` pixels sees.
struct Stage {
    surface: SurfaceMesh,
    project: Project,
    baked: Arc<BakedMaps>,
    side: u32,
    seen: Vec<Option<Seen>>,
}

impl Stage {
    fn new(side: u32) -> Option<Stage> {
        let scene = cadmium_mesh::fixtures::material_ball(64);
        let surface = SurfaceMesh::from_scene(&scene, 0).ok()?;
        let triangles: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
            .map(|t| surface.triangle_positions(t))
            .collect();
        let bvh = Bvh::build(&triangles);
        let mut project = Project::new(
            MeshSource {
                path: "fixture:material_ball".into(),
                sha256: String::new(),
                uv_set: 0,
                embed: false,
                fold_uvs: false,
                cut_uvs: false,
            },
            scene.objects.iter().map(|o| o.path.clone()),
            scene.materials.iter().map(|m| m.name.clone()),
            [TEXTURE; 2],
        );
        let set = &mut project.texture_sets[0];
        set.layers.clear();
        set.channels = Channel::ALL[..Channel::SURFACE].to_vec();
        let ev = SetEvaluator::new(&surface, &project.texture_sets[0], 0);
        let settings = BakeSettings::default();
        let baked = cadmium_baking::bake(
            &BakeInput {
                surface: &surface,
                bvh: &bvh,
                map: ev.map(),
                attrs: ev.attributes(),
                settings: &settings,
                high: None,
                cage: None,
                previous: None,
                objects: None,
                skew: None,
                texels: None,
                high_unread: false,
            },
            &Progress::default(),
        )
        .ok()?;
        // Seen a little from above, all of it in the picture.
        let eye = Vec3::new(0.0, 1.35, 5.2);
        let forward = (Vec3::new(0.0, -0.12, 0.0) - eye).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let zoom = 0.236;
        let n = side * SAMPLES;
        let seen = (0..n * n)
            .map(|i| {
                let at = |v: u32| (v as f32 + 0.5) / n as f32 * 2.0 - 1.0;
                let (x, y) = (at(i % n), -at(i / n));
                let ray = (forward + (right * x + up * y) * zoom).normalize();
                let hit = bvh.intersect(eye, ray, f32::MAX)?;
                let w = hit.barycentric;
                Some(Seen {
                    uv: surface.interpolate_uv(hit.triangle, w),
                    normal: surface.interpolate_normal(hit.triangle, w),
                    tangent: surface.interpolate_tangent(hit.triangle, w),
                    view: -ray,
                })
            })
            .collect();
        Some(Stage {
            surface,
            project,
            baked: Arc::new(baked),
            side,
            seen,
        })
    }

    fn evaluator(&self, set: &TextureSet, images: &Arc<ImageLibrary>) -> SetEvaluator {
        let mut ev = SetEvaluator::new(&self.surface, set, 0);
        ev.set_images(images.clone());
        ev.set_baked(Some(self.baked.clone()));
        ev
    }

    /// The layers `subject` shows, and whether it is a mask (then a pale layer over a dark one).
    fn dressed(&self, subject: &Subject) -> Option<(Project, bool)> {
        let mut p = self.project.clone();
        let (layer, mask) = match subject {
            Subject::Built(m) => (m.build(&mut p), None),
            Subject::Layer(l, used) => {
                let mut l = l.as_ref().clone();
                crate::workspace::reassign_ids(&mut l, &mut p);
                let new = crate::graphs::bring_with(&mut p, used, std::slice::from_mut(&mut l));
                p.graphs = new;
                (l, None)
            }
            Subject::Graph(g) => {
                let (_, new) = crate::graphs::bring(&mut p, std::slice::from_ref(*g));
                let id = new.first()?.id;
                p.graphs = new;
                let layer = LayerId(p.allocate_id());
                if crate::graphs::is_mask(g) {
                    let mut mask = Mask::new(cadmium_document::MaskBase::Black);
                    let with = cadmium_graph::GraphUse::new(id);
                    let mut e = cadmium_document::MaskEffect::graph(layer, with, &g.name);
                    if let cadmium_document::MaskEffectKind::Graph { placement, .. } = &mut e.kind {
                        *placement = crate::graphs::first_placement(true);
                    }
                    mask.effects.push(e);
                    (self.pale(&mut p), Some(mask))
                } else {
                    // (A filter is shown on something.)
                    if g.reads_below(&[])
                        && let Some(under) = crate::graphs::preset("Hex Tiles")
                    {
                        let (_, new) = crate::graphs::bring(&mut p, std::slice::from_ref(under));
                        let id = new.first()?.id;
                        p.graphs.extend(new);
                        let l = LayerId(p.allocate_id());
                        let l = crate::graphs::fill_of(l, id, "Below");
                        p.texture_sets[0].layers.push(l);
                    }
                    (crate::graphs::fill_of(layer, id, &g.name), None)
                }
            }
            Subject::BuiltMask(build) => {
                let mask = build(&mut p);
                (self.pale(&mut p), Some(mask))
            }
            Subject::Mask(m, used) => {
                let mut mask = m.as_ref().clone();
                for e in &mut mask.effects {
                    e.id = LayerId(p.allocate_id());
                }
                let (mask, new) = crate::graphs::mask_with(&mut p, used, mask);
                p.graphs = new;
                (self.pale(&mut p), Some(mask))
            }
        };
        let is_mask = mask.is_some();
        let mut layer = layer;
        if is_mask {
            layer.mask = mask;
        }
        let more = crate::pictures::channels_beyond(&layer, &|id| p.graph(id));
        for c in more {
            if !p.texture_sets[0].channels.contains(&c) {
                p.texture_sets[0].channels.push(c);
            }
        }
        // (Its images are the library's: the preview's project does not hold their files.)
        p.texture_sets[0].layers.push(layer);
        Some((p, is_mask))
    }

    fn pale(&self, p: &mut Project) -> Layer {
        let mut v = ChannelValues::new();
        v.insert(Channel::BaseColor, [0.8, 0.8, 0.8, 1.0]);
        v.insert(Channel::Roughness, [0.6; 4]);
        Layer::fill(LayerId(p.allocate_id()), "Mask", v)
    }

    fn render(&self, subject: &Subject, images: &Arc<ImageLibrary>) -> Option<Vec<u8>> {
        let (project, mask) = self.dressed(subject)?;
        let resolved = project.resolved(0);
        let set = resolved.as_ref().unwrap_or(&project.texture_sets[0]);
        let ev = self.evaluator(set, images);
        let map = |c| ev.composite(set, c);
        let color = map(Channel::BaseColor);
        let rough = map(Channel::Roughness);
        let metal = map(Channel::Metallic);
        let normal = map(Channel::Normal);
        let glow = map(Channel::Emissive);
        // Coats, fuzz, glass and what else there is besides.
        let extras: Vec<(Channel, Vec<Vec4>)> = set
            .channels
            .iter()
            .filter(|c| !c.is_standard())
            .map(|&c| (c, map(c)))
            .collect();
        let at = |m: &[Vec4], uv: Vec2| -> Vec4 {
            let t = uv * TEXTURE as f32 - Vec2::splat(0.5);
            let f = t.floor();
            let r = t - f;
            let texel = |x: f32, y: f32| {
                let k = |v: f32| (v.max(0.0) as u32).min(TEXTURE - 1);
                m[(k(y) * TEXTURE + k(x)) as usize]
            };
            let top = texel(f.x, f.y).lerp(texel(f.x + 1.0, f.y), r.x);
            let bottom = texel(f.x, f.y + 1.0).lerp(texel(f.x + 1.0, f.y + 1.0), r.x);
            top.lerp(bottom, r.y)
        };
        let ao = |uv: Vec2| {
            let k = |v: f32| ((v * TEXTURE as f32) as u32).min(TEXTURE - 1);
            self.baked.ao_at((k(uv.y) * TEXTURE + k(uv.x)) as usize)
        };
        let mut out = Vec::with_capacity((self.side * self.side * 4) as usize);
        let n = self.side * SAMPLES;
        for y in 0..self.side {
            for x in 0..self.side {
                let (mut sum, mut covered) = (Vec3::ZERO, 0.0);
                for s in 0..SAMPLES * SAMPLES {
                    let (sx, sy) = (x * SAMPLES + s % SAMPLES, y * SAMPLES + s / SAMPLES);
                    let Some(p) = &self.seen[(sy * n + sx) as usize] else {
                        continue;
                    };
                    let t = p.tangent.truncate();
                    let b = p.normal.cross(t) * p.tangent.w;
                    let m = at(&normal, p.uv);
                    let bumped = (t * m.x + b * m.y + p.normal * m.z).normalize_or(p.normal);
                    let base = at(&color, p.uv).truncate();
                    let base = if mask {
                        // (Hidden parts dark, shown parts pale.)
                        base.lerp(
                            Vec3::splat(0.05),
                            1.0 - ((base.x - 0.21) / 0.59).clamp(0.0, 1.0),
                        )
                    } else {
                        base
                    };
                    let (metal, rough) = (at(&metal, p.uv).x, at(&rough, p.uv).x);
                    let lit = if extras.is_empty() {
                        shade(base, metal, rough, bumped, p.view, ao(p.uv))
                    } else {
                        let mut point = Point {
                            base_color: base,
                            metalness: metal,
                            roughness: rough.max(0.03),
                            ..Default::default()
                        };
                        for (c, m) in &extras {
                            put(&mut point, *c, at(m, p.uv));
                        }
                        shade_layered(&point, bumped, p.view, t, ao(p.uv))
                    };
                    // (Bright spots are bent down before the samples are averaged.)
                    let lit = lit + at(&glow, p.uv).truncate();
                    sum += lit / (Vec3::ONE + lit * 0.28);
                    covered += 1.0;
                }
                let c = if covered > 0.0 {
                    sum / covered
                } else {
                    Vec3::ZERO
                };
                let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                let srgb = |v: f32| byte(cadmium_material::color::linear_to_srgb(v));
                let share = covered / (SAMPLES * SAMPLES) as f32;
                out.extend([srgb(c.x), srgb(c.y), srgb(c.z), byte(share)]);
            }
        }
        Some(out)
    }
}

/// Light from direction `d` in the little studio the ball stands in: a sky brighter at the top,
/// a large soft lamp to the left, a strip to the right, all softened by `rough`.
fn studio(d: Vec3, rough: f32) -> Vec3 {
    let soft = |from: Vec3, size: f32, strength: f32| {
        let width = 0.04 + 0.9 * rough;
        let t = ((d.dot(from.normalize()) - size) / width + 0.5).clamp(0.0, 1.0);
        // (The wider it is spread, the fainter.)
        strength * t * t * (3.0 - 2.0 * t) / (1.0 + 2.2 * rough)
    };
    let sky = 0.10 + 0.34 * (0.5 + 0.5 * d.y).powi(2);
    let lamps = soft(Vec3::new(-0.62, 0.72, 0.58), 0.86, 3.6)
        + soft(Vec3::new(0.95, 0.25, 0.25), 0.93, 1.6)
        + soft(Vec3::new(0.1, 0.9, -0.6), 0.9, 1.0);
    Vec3::new(0.96, 0.98, 1.0) * sky + Vec3::new(1.0, 0.98, 0.95) * lamps
}

fn shade(base: Vec3, metal: f32, rough: f32, n: Vec3, v: Vec3, ao: f32) -> Vec3 {
    let facing = n.dot(v).clamp(0.02, 1.0);
    let mirror = (n * 2.0 * n.dot(v) - v).normalize_or(n);
    let f0 = Vec3::splat(0.04).lerp(base, metal);
    // (The mirror's share, with the edge's gain falling off with roughness.)
    let edge = (1.0 - facing).powi(5) * (1.0 - rough).powi(2);
    let f = f0 + (Vec3::ONE - f0) * edge;
    let diffuse = base * (1.0 - metal) * studio(n, 1.0) * 1.35;
    let hidden = 0.35 + 0.65 * ao;
    (diffuse * (Vec3::ONE - f) + studio(mirror, rough) * f) * hidden
}

/// Sets what `channel` says of a surface.
fn put(p: &mut Point, channel: Channel, v: Vec4) {
    let color = v.truncate();
    match channel {
        Channel::SpecularLevel => p.specular_level = v.x,
        Channel::SpecularColor => p.specular_color = color,
        Channel::Anisotropy => p.anisotropy = v.x,
        Channel::Coat => p.coat = v.x,
        Channel::CoatColor => p.coat_color = color,
        Channel::CoatRoughness => p.coat_roughness = v.x.max(0.03),
        Channel::Fuzz => p.fuzz = v.x,
        Channel::FuzzColor => p.fuzz_color = color,
        Channel::FuzzRoughness => p.fuzz_roughness = v.x,
        Channel::Subsurface => p.subsurface = v.x,
        Channel::SubsurfaceColor => p.subsurface_color = color,
        Channel::Transmission => p.transmission = v.x,
        Channel::TransmissionColor => p.transmission_color = color,
        Channel::ThinFilm => p.film = v.x,
        Channel::ThinFilmThickness => p.film_thickness = v.x,
        _ => {}
    }
}

/// [`shade`] for a surface with more to it: each of its layers in the same studio. `along`: the
/// way its fine lines run.
fn shade_layered(p: &Point, n: Vec3, v: Vec3, along: Vec3, ao: f32) -> Vec3 {
    let facing = n.dot(v).clamp(0.02, 1.0);
    let o = p.lobes(facing, facing);
    let mirror = |n: Vec3| (n * 2.0 * n.dot(v) - v).normalize_or(n);
    // Lines draw a reflection out across them: it is seen at normals turned that way.
    let across = n.cross(along).normalize_or(Vec3::Y);
    let reflected = |rough: f32, lines: f32| {
        if lines <= 0.01 {
            return studio(mirror(n), rough);
        }
        let turned = |k: f32| (n + across * k * 0.55 * lines).normalize_or(n);
        let all = [-1.0, -0.5, 0.0, 0.5, 1.0].map(|k| studio(mirror(turned(k)), rough));
        all.iter().sum::<Vec3>() / 5.0
    };
    let part = |f, rough| openpbr::albedo(f, facing, rough).all;
    let matt = studio(n, 1.0) * 1.35;
    let mut light = (o.diffuse + o.fuzz * 1.6) * matt;
    // (Light from all round gets under skin.)
    light += o.subsurface * (studio(n, 1.0) * 0.8 + studio(-v, 1.0) * 0.35 + 0.12) * 1.2;
    light += o.coat * part(&o.coat_fresnel, o.coat_roughness) * reflected(o.coat_roughness, 0.0);
    let base = o.metal * part(&o.metal_fresnel, o.roughness)
        + o.gloss * part(&o.gloss_fresnel, o.roughness);
    light += base * reflected(o.roughness, p.anisotropy);
    // Glass: what is behind it, upside down, and brighter towards its edge.
    let bent = (-v * 0.55 - n).normalize_or(-v);
    let behind = studio(bent, o.roughness.max(0.12)) * 1.5 + 0.04 + 0.25 * (1.0 - facing).powi(3);
    light += o.through * p.transmission_color * behind;
    light * (0.35 + 0.65 * ao)
}

/// The stage for pictures of `side` pixels (made once; one size is used at a time).
fn stage(side: u32) -> Option<&'static Stage> {
    static STAGE: OnceLock<Option<Stage>> = OnceLock::new();
    STAGE
        .get_or_init(|| Stage::new(side))
        .as_ref()
        .filter(|s| s.side == side)
}

/// Pixels a side of a preview.
pub const SIDE: u32 = 128;

/// A picture of `subject`, [`SIDE`] pixels a side: sRGB with its coverage. `images` are those its
/// pictures are made of.
pub fn preview(subject: &Subject, images: &Arc<ImageLibrary>) -> Option<Vec<u8>> {
    stage(SIDE)?.render(subject, images)
}

/// Reads the images of a subject from where they are kept; on the preview's thread.
pub type Images = Box<dyn FnOnce() -> ImageLibrary + Send>;

struct Job {
    key: String,
    /// When it was last asked for ([`Previews::begin`]).
    wanted: u64,
    subject: Subject,
    images: Images,
}

/// A preview's key, and its picture unless it could not be drawn.
type Drawn = (String, Option<Vec<u8>>);

/// Previews as they are asked for, drawn in the background.
#[derive(Default)]
pub struct Previews {
    done: HashMap<String, Arc<Vec<u8>>>,
    asked: HashSet<String>,
    queue: Arc<Mutex<VecDeque<Job>>>,
    results: Option<(mpsc::Sender<Drawn>, mpsc::Receiver<Drawn>)>,
    /// Counts the times a panel was drawn.
    now: u64,
    /// Threads at work, as far as is known here.
    threads: Arc<std::sync::atomic::AtomicUsize>,
}

impl std::fmt::Debug for Previews {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Previews")
            .field("done", &self.done.len())
            .field("asked", &self.asked.len())
            .finish_non_exhaustive()
    }
}

/// Takes the first of the jobs asked for last.
fn next(queue: &mut VecDeque<Job>) -> Option<Job> {
    let newest = queue.iter().map(|j| j.wanted).max()?;
    let at = queue.iter().position(|j| j.wanted == newest)?;
    queue.remove(at)
}

/// Threads that draw previews at once (each uses more to composite).
const THREADS: usize = 2;

impl Previews {
    /// A panel begins to ask for what it shows: that is drawn before what it no longer does.
    pub fn begin(&mut self) {
        self.now += 1;
    }

    /// The preview kept by `key`, if it is ready; otherwise it is begun (once), and `waker` is
    /// called when it is there.
    pub fn get(
        &mut self,
        key: &str,
        waker: &Waker,
        subject: impl FnOnce() -> Option<(Subject, Images)>,
    ) -> Option<Arc<Vec<u8>>> {
        self.collect();
        if let Some(p) = self.done.get(key) {
            return Some(p.clone());
        }
        if self.asked.contains(key) {
            if let Ok(mut q) = self.queue.lock()
                && let Some(job) = q.iter_mut().find(|j| j.key == key)
            {
                job.wanted = self.now;
            }
        } else if let Some((subject, images)) = subject() {
            self.asked.insert(key.to_owned());
            if let Ok(mut q) = self.queue.lock() {
                q.push_back(Job {
                    key: key.to_owned(),
                    wanted: self.now,
                    subject,
                    images,
                });
            }
            self.work(waker);
        }
        None
    }

    /// Whether some are still to come.
    pub fn busy(&self) -> bool {
        self.done.len() < self.asked.len()
    }

    fn collect(&mut self) {
        if let Some((_, results)) = &self.results {
            for (key, picture) in results.try_iter() {
                // (One that failed stays empty and is not tried again.)
                self.done.insert(key, Arc::new(picture.unwrap_or_default()));
            }
        }
    }

    fn work(&mut self, waker: &Waker) {
        use std::sync::atomic::Ordering::AcqRel;
        let (sender, _) = self.results.get_or_insert_with(mpsc::channel);
        if self.threads.fetch_add(1, AcqRel) >= THREADS {
            self.threads.fetch_sub(1, AcqRel);
            return;
        }
        let (queue, sender) = (self.queue.clone(), sender.clone());
        let (waker, threads) = (waker.clone(), self.threads.clone());
        std::thread::spawn(move || {
            loop {
                let job = queue.lock().ok().and_then(|mut q| next(&mut q));
                let Some(job) = job else { break };
                let images = Arc::new((job.images)());
                let picture = preview(&job.subject, &images);
                if sender.send((job.key, picture)).is_err() {
                    break;
                }
                waker();
            }
            threads.fetch_sub(1, AcqRel);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::{smart_masks, smart_materials};

    fn mean(px: &[u8]) -> [f32; 3] {
        let shown: Vec<&[u8]> = px.chunks(4).filter(|c| c[3] == 255).collect();
        std::array::from_fn(|k| {
            shown.iter().map(|c| f32::from(c[k])).sum::<f32>() / shown.len() as f32
        })
    }

    #[test]
    fn previews_show_what_a_material_is_like() {
        let images = Arc::default();
        let of = |name: &str| {
            let m = smart_materials()
                .into_iter()
                .find(|m| m.name == name)
                .expect(name);
            preview(&Subject::Built(m), &images).expect("a picture")
        };
        let gold = of("Gold");
        assert_eq!(gold.len(), (SIDE * SIDE * 4) as usize);
        // The ball fills the picture without touching its edge.
        let covered = gold.chunks(4).filter(|c| c[3] == 255).count() as f32;
        let share = covered / (SIDE * SIDE) as f32;
        assert!((0.45..0.8).contains(&share), "{share}");
        let row = SIDE as usize * 4;
        let ends = [&gold[..row], &gold[gold.len() - row..]];
        assert!(ends.iter().all(|r| r.chunks(4).all(|c| c[3] == 0)));
        let [r, g, b] = mean(&gold);
        assert!(r > g && g > b + 20.0, "{r} {g} {b}");
        let [r, g, b] = mean(&of("Blue Tiles"));
        assert!(b > r + 15.0, "{r} {g} {b}");
        // Black is darker than white.
        assert!(mean(&of("Black Rubber"))[1] + 60.0 < mean(&of("Plaster"))[1]);
        // What is beyond the usual channels shows: glass is brighter than white paint is dark, the
        // edge of velvet is lighter than its middle.
        let [r, g, b] = mean(&of("Bottle Glass"));
        assert!(g > r + 12.0 && g > b + 12.0, "{r} {g} {b}");
        let velvet = of("Velvet");
        let at = |x: usize, y: usize| i32::from(velvet[(y * SIDE as usize + x) * 4]);
        let middle = at(SIDE as usize / 2, SIDE as usize / 3);
        let edge = (0..SIDE as usize / 2)
            .map(|x| at(x, SIDE as usize / 3))
            .max();
        assert!(edge > Some(middle + 25), "{edge:?} {middle}");
        // A mask that shows some of the ball is neither all dark nor all pale.
        let edges = &smart_masks()[0];
        let px = preview(&Subject::BuiltMask(edges.build), &images).expect("a mask");
        let light = px.chunks(4).filter(|c| c[3] == 255 && c[0] > 120).count();
        assert!(light > 40 && (light as f32) < 0.6 * covered, "{light}");
    }

    #[test]
    fn previews_are_drawn_in_the_background_once() {
        let (woken, waited) = mpsc::channel();
        let woken = Mutex::new(woken);
        let waker: Waker = Arc::new(move || {
            let _ = woken.lock().map(|w| w.send(()));
        });
        let mut p = Previews::default();
        let ask = |p: &mut Previews| {
            p.get("brass", &waker, || {
                let m = smart_materials()
                    .into_iter()
                    .find(|m| m.name == "Brass")
                    .expect("brass");
                Some((Subject::Built(m), Box::new(ImageLibrary::default)))
            })
        };
        assert!(ask(&mut p).is_none() && p.busy());
        assert!(ask(&mut p).is_none() || !p.busy(), "asked for once");
        waited
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("woken when it is there");
        assert!(ask(&mut p).is_some_and(|px| !px.is_empty()));
        assert!(!p.busy());
    }

    #[test]
    fn what_is_shown_now_is_drawn_first() {
        let job = |key: &str, wanted: u64| Job {
            key: key.into(),
            wanted,
            subject: Subject::BuiltMask(smart_masks()[0].build),
            images: Box::new(ImageLibrary::default),
        };
        let mut q: VecDeque<Job> = [job("a", 1), job("b", 3), job("c", 1), job("d", 3)].into();
        let order: Vec<String> = std::iter::from_fn(|| Some(next(&mut q)?.key)).collect();
        assert_eq!(order, ["b", "d", "a", "c"]);
    }

    #[test]
    #[ignore = "writes a picture of every built-in material and mask, to look at"]
    fn picture_of_all_materials() {
        let Ok(path) = std::env::var("CADMIUM_MATERIAL_SHEET") else {
            return;
        };
        let images = Arc::default();
        let subjects: Vec<Subject> = smart_materials()
            .into_iter()
            .map(Subject::Built)
            .chain(smart_masks().iter().map(|m| Subject::BuiltMask(m.build)))
            .collect();
        let (side, across) = (SIDE as usize, 12);
        let (w, h) = (side * across, side * subjects.len().div_ceil(across));
        let mut out = vec![0x1cu8; w * h * 3];
        for (k, s) in subjects.iter().enumerate() {
            let px = preview(s, &images).expect("a picture");
            let (cx, cy) = (k % across * side, k / across * side);
            for (i, c) in px.chunks(4).enumerate() {
                let at = ((cy + i / side) * w + cx + i % side) * 3;
                let a = f32::from(c[3]) / 255.0;
                for j in 0..3 {
                    let under = f32::from(out[at + j]);
                    out[at + j] = (f32::from(c[j]) * a + under * (1.0 - a)) as u8;
                }
            }
        }
        let mut file = format!("P6\n{w} {h}\n255\n").into_bytes();
        file.extend(out);
        std::fs::write(path, file).expect("write");
    }
}
