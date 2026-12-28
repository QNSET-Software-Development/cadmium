//! Path-traced pictures of the 3D view: a thread of their own traces them, on the graphics card or
//! on the processor, and what it has so far is shown at any time. The view traces while it is
//! looked at and nothing in it changes; a picture for a file is waited for.

use crate::picture::Picture;
use crate::session::{Level, Session};
use crate::shape::Relief;
use cadmium_material::display::DisplayTable;
use cadmium_material::{Channel, ExtraMap, color};
use cadmium_renderer::environment::EnvironmentMap;
use cadmium_renderer::trace::{Scene, Sky, TraceMaps, TraceMesh, TraceSettings, View};
use cadmium_renderer::trace_card::{CardMaps, CardMesh, CardProgram, CardSky, CardTracer};
use cadmium_renderer::{Background, FrameParams, TracedPixel};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How pictures are traced: the user's settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderSettings {
    /// The 3D view follows the light while nothing changes.
    pub live: bool,
    /// Paths through each pixel of the view, and of a picture for a file.
    pub view_samples: u32,
    pub samples: u32,
    pub bounces: u32,
    /// Very bright single paths are held back, at the cost of a little light.
    pub no_specks: bool,
    /// The noise that is left is taken out ([`cadmium_renderer::denoised`]).
    pub denoise: bool,
    /// On the processor, also where there is a graphics card.
    pub on_processor: bool,
    /// Pictures for files: traced (or as the view draws them), their size, and whether what is
    /// behind the model is left out.
    pub traced: bool,
    /// (0: as large as the view is.)
    pub width: u32,
    pub height: u32,
    pub transparent: bool,
    /// Where the last one was saved.
    pub folder: Option<PathBuf>,
}

impl Default for RenderSettings {
    fn default() -> Self {
        RenderSettings {
            live: false,
            view_samples: 256,
            samples: 512,
            bounces: 8,
            no_specks: true,
            denoise: true,
            on_processor: false,
            traced: true,
            width: 1920,
            height: 1080,
            transparent: false,
            folder: None,
        }
    }
}

/// The most samples there are to ask for.
pub const MAX_SAMPLES: u32 = 65_536;

impl RenderSettings {
    fn trace(&self) -> TraceSettings {
        TraceSettings {
            bounces: self.bounces.clamp(1, cadmium_renderer::trace::MAX_BOUNCES),
            clamp: if self.no_specks { 20.0 } else { 0.0 },
        }
    }
}

/// What the thread tells is told no more often.
const TELL: Duration = Duration::from_millis(40);

/// Quality of the JPEG files pictures of the view are saved as.
pub const JPEG_QUALITY: u8 = 95;

/// When the noise is taken out: at first after this many samples, then whenever there are twice as
/// many, and at the end. (What is shown between is as clean as it was last.)
const CLEAN_FROM: f32 = 4.0;

struct Cleaning {
    next: f32,
}

impl Cleaning {
    fn new(on: bool) -> Option<Cleaning> {
        on.then_some(Cleaning { next: CLEAN_FROM })
    }

    fn is_due(&mut self, samples: f32, done: bool) -> bool {
        let due = samples >= self.next || (done && samples >= 2.0);
        while samples >= self.next {
            self.next *= 2.0;
        }
        due
    }
}

/// How long nothing in the view may change before it is traced.
const REST: Duration = Duration::from_millis(180);

/// What the thread tells.
#[derive(Debug, Default)]
struct Told {
    /// On the processor: the pixels so far.
    pixels: Vec<TracedPixel>,
    /// On the card: where they are.
    sums: Option<wgpu::Buffer>,
    samples: f32,
    done: bool,
}

/// A picture being traced.
#[derive(Debug)]
pub struct Tracing {
    stop: Arc<AtomicBool>,
    told: Arc<Mutex<Told>>,
    /// Counts what was told.
    news: Arc<AtomicU32>,
    pub size: (u32, u32),
    pub samples: u32,
    pub on_card: bool,
    started: Instant,
    finished: Option<Duration>,
    /// What was uploaded last of what the processor traced.
    uploaded: Option<(u32, wgpu::Buffer)>,
}

impl Drop for Tracing {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// How far a picture is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Progress {
    pub samples: f32,
    pub of: u32,
    pub time: Duration,
    pub done: bool,
}

impl Tracing {
    pub fn progress(&mut self) -> Progress {
        let told = lock(&self.told);
        let (samples, done) = (told.samples, told.done);
        drop(told);
        if done && self.finished.is_none() {
            self.finished = Some(self.started.elapsed());
        }
        Progress {
            samples,
            of: self.samples,
            time: self.finished.unwrap_or_else(|| self.started.elapsed()),
            done,
        }
    }

    pub fn news(&self) -> u32 {
        self.news.load(Relaxed)
    }
}

/// What tracing is given again and again, kept while it stays the same.
#[derive(Default)]
pub struct TraceStore {
    /// The model as it is shown, by its generation and what is hidden.
    mesh: Option<KeptMesh>,
    sky: Option<KeptSky>,
    program: Slot<Arc<CardProgram>>,
    /// The maps on the card, and what they were copied for.
    maps: Option<(String, CardMaps)>,
    /// A thread is making some of these.
    preparing: Arc<AtomicBool>,
    /// A picture asked for while they are made.
    queued: Option<Queued>,
    /// What the view was last asked to show, and since when.
    asked: Option<(String, Instant)>,
    /// What is being traced for the view.
    live: Option<(String, Tracing)>,
    /// The picture being traced for a file, and one being written.
    picture: Option<PictureJob>,
    writing: Option<Receiver<Result<PathBuf, String>>>,
    /// How large the 3D view is, in pixels.
    pub view_size: (u32, u32),
    /// Counts the pictures drawn with the view's renderer: the view is to be drawn again.
    pub drawn: u32,
}

/// The model as it was for `key`, and what is made of it.
struct KeptMesh {
    key: String,
    relief: Option<Relief>,
    mesh: Slot<Arc<TraceMesh>>,
    card: Slot<CardMesh>,
}

/// The environment (named by `key`), and what is made of it.
struct KeptSky {
    key: String,
    environment: Arc<EnvironmentMap>,
    sky: Slot<Arc<Sky>>,
    card: Slot<CardSky>,
}

/// Something made once, by whoever comes first.
pub(crate) type Slot<T> = Arc<OnceLock<T>>;

#[derive(Debug)]
struct Queued {
    size: (u32, u32),
    samples: u32,
    frame: FrameParams,
    path: PathBuf,
}

/// A picture being traced for a file, and what the view was like.
#[derive(Debug)]
struct PictureJob {
    tracing: Tracing,
    frame: FrameParams,
    path: PathBuf,
}

impl std::fmt::Debug for TraceStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TraceStore")
            .field("asked", &self.asked)
            .field("live", &self.live)
            .finish_non_exhaustive()
    }
}

/// The surface to trace, before it is a [`TraceMesh`] (which the thread makes).
struct Model {
    surface: Arc<cadmium_mesh::SurfaceMesh>,
    /// Its height as shape.
    relief: Option<Relief>,
    materials: Vec<Option<usize>>,
    hidden: Option<cadmium_painting::HiddenParts>,
}

impl Model {
    fn trace(&self) -> TraceMesh {
        let is = |m: u32, set| self.materials.get(m as usize) == Some(&Some(set));
        let moved = self.relief.as_ref().map(|r| r.surface(&self.materials));
        let surface = moved.as_ref().unwrap_or(&self.surface);
        TraceMesh::new(surface, &self.materials, |set, object, tile| {
            self.hidden.as_ref().is_none_or(|h| {
                h.objects.binary_search(&object).is_err()
                    && !h.materials.iter().any(|&m| is(m, set))
                    && !h.tiles.iter().any(|&[m, t]| t == tile && is(m, set))
            })
        })
    }
}

/// What takes a while to make, and is kept: the model's tree, the environment's sums, the card's
/// program.
struct Groundwork {
    model: Model,
    environment: Arc<EnvironmentMap>,
    mesh: Slot<Arc<TraceMesh>>,
    sky: Slot<Arc<Sky>>,
    /// For the card.
    card: Option<ForCard>,
}

struct ForCard {
    device: wgpu::Device,
    queue: wgpu::Queue,
    mesh: Slot<CardMesh>,
    sky: Slot<CardSky>,
    program: Slot<Arc<CardProgram>>,
}

impl Groundwork {
    fn mesh(&self) -> Arc<TraceMesh> {
        self.mesh
            .get_or_init(|| Arc::new(self.model.trace()))
            .clone()
    }

    fn sky(&self) -> Arc<Sky> {
        self.sky
            .get_or_init(|| Arc::new(Sky::new(&self.environment)))
            .clone()
    }

    /// The card's part of it, made now where it is not yet.
    fn on_card(&self, c: &ForCard) -> (CardMesh, CardSky, Arc<CardProgram>) {
        let (d, q) = (&c.device, &c.queue);
        let mesh = c.mesh.get_or_init(|| CardMesh::new(d, q, &self.mesh()));
        let sky = c.sky.get_or_init(|| CardSky::new(d, q, &self.sky()));
        let program = c.program.get_or_init(|| Arc::new(CardProgram::new(d)));
        (mesh.clone(), sky.clone(), program.clone())
    }

    fn is_made(&self) -> bool {
        match &self.card {
            Some(c) => c.mesh.get().is_some() && c.sky.get().is_some() && c.program.get().is_some(),
            // (The processor's thread makes it itself.)
            None => true,
        }
    }

    fn make(&self) {
        if let Some(c) = &self.card {
            self.on_card(c);
        }
    }
}

/// Threads the processor traces with: all but those that keep the window going.
fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().saturating_sub(2).max(1))
}

/// Traces on the processor: one sample of every pixel after another.
fn on_processor(
    scene: &Scene,
    view: &View,
    samples: u32,
    stop: &AtomicBool,
    tell: &dyn Fn(&[TracedPixel], u32, bool),
) {
    let (w, h) = view.size;
    let mut pixels = vec![TracedPixel::default(); (w * h) as usize];
    const ROWS: usize = 8;
    for k in 0..samples {
        let bands: Mutex<Vec<(usize, &mut [TracedPixel])>> = Mutex::new(
            pixels
                .chunks_mut(w as usize * ROWS)
                .enumerate()
                .rev()
                .collect(),
        );
        std::thread::scope(|s| {
            for _ in 0..threads() {
                s.spawn(|| {
                    loop {
                        let Some((band, rows)) = lock(&bands).pop() else {
                            return;
                        };
                        for (i, p) in rows.iter_mut().enumerate() {
                            if stop.load(Relaxed) {
                                return;
                            }
                            let x = (i % w as usize) as u32;
                            let y = (band * ROWS + i / w as usize) as u32;
                            if k == 0 {
                                let d = scene.distance(view, x, y);
                                p.distance = if d.is_finite() { d } else { -1.0 };
                            }
                            p.add(&scene.sample(view, x, y, k));
                        }
                    }
                });
            }
        });
        if stop.load(Relaxed) {
            return;
        }
        tell(&pixels, k + 1, k + 1 == samples);
    }
}

impl Session {
    /// What is made once for the model, the environment and the card as they are.
    fn groundwork(&mut self) -> Result<Groundwork, String> {
        let fine = self.fine_work().map(|w| w.key);
        let ws = self.ws.as_ref().ok_or("no project is open")?;
        let mut key = format!("{} {:?}", self.mesh_generation, ws.hidden());
        if let Some(fine) = fine {
            // (What is painted moves it, and how far it goes.)
            let sets = ws.project.texture_sets.iter();
            let far: Vec<f32> = sets.map(|t| t.surface.displacement).collect();
            key = format!("{key} {fine} {} {far:?}", ws.revision);
        }
        if self.traces.mesh.as_ref().is_none_or(|m| m.key != key) {
            self.traces.mesh = Some(KeptMesh {
                key,
                relief: self.relief(),
                mesh: Default::default(),
                card: Default::default(),
            });
        }
        let ws = self.ws.as_ref().ok_or("no project is open")?;
        let store = &mut self.traces;
        let key = match &self.renderer {
            Some(r) => r.environment_generation().to_string(),
            None => self.settings.light.environment.clone(),
        };
        if store.sky.as_ref().is_none_or(|s| s.key != key) {
            let map = match &self.renderer {
                Some(r) => r.environment().clone(),
                None => self.environments.now(&self.settings.light.environment),
            };
            store.sky = Some(KeptSky {
                key,
                environment: Arc::new(map),
                sky: Default::default(),
                card: Default::default(),
            });
        }
        let model = store.mesh.as_ref().ok_or("no model")?;
        let kept = store.sky.as_ref().ok_or("no environment")?;
        let card = self.renderer.as_ref();
        let card = card.filter(|_| !self.settings.render.on_processor);
        Ok(Groundwork {
            model: Model {
                surface: ws.surface.clone(),
                relief: model.relief.clone(),
                materials: ws.material_to_set.clone(),
                hidden: ws.hidden().cloned(),
            },
            environment: kept.environment.clone(),
            mesh: model.mesh.clone(),
            sky: kept.sky.clone(),
            card: card.map(|r| ForCard {
                device: r.device().clone(),
                queue: r.queue().clone(),
                mesh: model.card.clone(),
                sky: kept.card.clone(),
                program: store.program.clone(),
            }),
        })
    }

    /// The model as it is traced.
    #[cfg(test)]
    pub(crate) fn trace_mesh(&mut self) -> Result<Arc<TraceMesh>, String> {
        Ok(self.groundwork()?.mesh())
    }

    /// Whether all that takes a while is made; if not it is, in the background.
    fn ready_to_trace(&mut self) -> bool {
        let Ok(work) = self.groundwork() else {
            // (Who starts to trace says what is wrong.)
            return true;
        };
        if work.is_made() {
            return true;
        }
        let preparing = self.traces.preparing.clone();
        if !preparing.swap(true, Relaxed) {
            let waker = self.waker.clone();
            std::thread::spawn(move || {
                work.make();
                preparing.store(false, Relaxed);
                waker();
            });
        }
        false
    }

    /// Starts to trace the view `frame` shows, in `size`.
    fn start_tracing(
        &mut self,
        size: (u32, u32),
        frame: &FrameParams,
        samples: u32,
        settings: TraceSettings,
    ) -> Result<Tracing, String> {
        let work = self.groundwork()?;
        let ws = self.ws.as_ref().ok_or("no project is open")?;
        let view = View::new(size, frame, &work.environment, settings);
        let mut maps = Vec::new();
        let card = if let (Some(c), Some(r)) = (&work.card, &self.renderer) {
            let limits = c.device.limits();
            if CardTracer::bytes(size) > limits.max_storage_buffer_binding_size {
                return Err(format!("{} \u{d7} {} pixels are too many", size.0, size.1));
            }
            let (mesh, sky, program) = work.on_card(c);
            if work.mesh().triangles() == 0 {
                return Err("there is nothing to see".into());
            }
            let key = format!(
                "{} {} {:?} {:?} {} {} {}",
                self.mesh_generation,
                ws.revision,
                frame.surfaces,
                frame.painted,
                frame.unit,
                frame.tiles,
                r.tile_changes()
            );
            let kept = self.traces.maps.take().filter(|(k, _)| *k == key);
            let ((maps, card), full) = cadmium_gpu::out_of_memory_during(&c.device, || {
                let maps = kept.map_or_else(|| r.card_maps(frame), |(_, m)| m);
                let scene = r.card_scene(mesh, sky, maps.clone());
                (maps, r.card_tracer(program, &scene, &view, samples))
            });
            if full {
                return Err("not enough graphics memory".into());
            }
            self.traces.maps = Some((key, maps));
            Some(card)
        } else {
            maps = match &self.renderer {
                Some(r) => r.read_maps(frame),
                None => (0..ws.project.texture_sets.len())
                    .map(|k| Some(maps_of(ws, k, frame.tiles)))
                    .collect(),
            };
            None
        };
        let on_card = card.is_some();
        let stop = Arc::new(AtomicBool::new(false));
        let told = Arc::new(Mutex::new(Told {
            sums: card.as_ref().map(|c| c.sums.clone()),
            ..Default::default()
        }));
        let news = Arc::new(AtomicU32::new(0));
        let tracing = Tracing {
            stop: stop.clone(),
            told: told.clone(),
            news: news.clone(),
            size,
            samples,
            on_card,
            started: Instant::now(),
            finished: None,
            uploaded: None,
        };
        let waker = self.waker.clone();
        let mut cleaning = Cleaning::new(self.settings.render.denoise);
        let device = work.card.as_ref().map(|c| c.device.clone());
        std::thread::spawn(move || match card {
            Some(mut card) => {
                let mut last: Option<Instant> = None;
                let began = Instant::now();
                loop {
                    let more = card.turn(&|| stop.load(Relaxed));
                    if stop.load(Relaxed) {
                        return;
                    }
                    let samples = card.progress().0;
                    let due = last.is_none_or(|t| t.elapsed() >= TELL);
                    if more && !(due && samples >= 1.0) {
                        continue;
                    }
                    let due = cleaning.as_mut().is_some_and(|c| c.is_due(samples, !more));
                    let clean = device.as_ref().filter(|_| due).and_then(|d| {
                        // (Where there is no room for it, it is shown as it is.)
                        let (b, full) = cadmium_gpu::out_of_memory_during(d, || card.cleaned());
                        b.filter(|_| !full)
                    });
                    last = Some(Instant::now());
                    {
                        let mut told = lock(&told);
                        if due {
                            told.sums = clean.or_else(|| Some(card.sums.clone()));
                        }
                        told.samples = samples;
                        told.done = !more;
                    }
                    news.fetch_add(1, Relaxed);
                    waker();
                    if !more {
                        log::info!(
                            "Rendered {} \u{d7} {} at {samples:.0} samples in {:.1} s",
                            size.0,
                            size.1,
                            began.elapsed().as_secs_f32()
                        );
                        return;
                    }
                }
            }
            None => {
                let scene = Scene {
                    mesh: work.mesh(),
                    maps: Arc::new(maps),
                    sky: work.sky(),
                    environment: work.environment.clone(),
                };
                let last = std::cell::Cell::new(None::<Instant>);
                let cleaning = std::cell::RefCell::new(cleaning);
                on_processor(&scene, &view, samples, &stop, &|pixels, k, done| {
                    if !done && last.get().is_some_and(|t| t.elapsed() < TELL) {
                        return;
                    }
                    let clean = cleaning.borrow_mut().as_mut().and_then(|c| {
                        let due = c.is_due(k as f32, done);
                        due.then(|| cadmium_renderer::denoised(pixels, view.size.0 as usize))
                    });
                    last.set(Some(Instant::now()));
                    {
                        let mut told = lock(&told);
                        // (Once it is clean, it is shown so until it is cleaned again.)
                        let cleaned = cleaning.borrow().is_some() && k as f32 >= CLEAN_FROM;
                        if let Some(clean) = clean {
                            told.pixels = clean;
                        } else if !cleaned {
                            told.pixels.clear();
                            told.pixels.extend_from_slice(pixels);
                        }
                        told.samples = k as f32;
                        told.done = done;
                    }
                    news.fetch_add(1, Relaxed);
                    waker();
                });
            }
        });
        Ok(tracing)
    }

    /// What `tracing` has so far, where the renderer reads it.
    fn sums(&self, tracing: &mut Tracing) -> Option<wgpu::Buffer> {
        let news = tracing.news();
        if news == 0 {
            return None;
        }
        if tracing.on_card {
            return lock(&tracing.told).sums.clone();
        }
        if let Some((n, b)) = &tracing.uploaded
            && *n == news
        {
            return Some(b.clone());
        }
        let buffer = self
            .renderer
            .as_ref()?
            .upload_sums(&lock(&tracing.told).pixels);
        tracing.uploaded = Some((news, buffer.clone()));
        Some(buffer)
    }

    /// The 3D view traced: called every frame while it is to be. `still`: nothing is changing just
    /// now. Returns what is to be developed ([`cadmium_renderer::Renderer::develop`]); without it the
    /// view is to be drawn as ever (nothing is traced yet, or something changed).
    pub fn trace_view(
        &mut self,
        size: (u32, u32),
        frame: &FrameParams,
        still: bool,
    ) -> Option<wgpu::Buffer> {
        if !still || self.traces.picture.is_some() {
            self.stop_tracing();
            return None;
        }
        let ws = self.ws.as_ref()?;
        let render = &self.settings.render;
        let key = format!(
            "{size:?} {:?} {:?} {:?} {} {} {} {:?} {} {} {} {:?} {} {} {}",
            frame.camera,
            frame.lighting,
            frame.surfaces,
            frame.painted,
            frame.unit,
            ws.revision,
            ws.hidden(),
            self.mesh_generation,
            self.renderer
                .as_ref()
                .map_or(0, |r| r.environment_generation() + r.tile_changes()),
            frame.tiles,
            render.trace(),
            render.view_samples,
            render.on_processor,
            render.denoise,
        );
        let now = Instant::now();
        let since = match &self.traces.asked {
            Some((k, since)) if *k == key => *since,
            _ => {
                self.traces.asked = Some((key.clone(), now));
                now
            }
        };
        if self.traces.live.as_ref().is_some_and(|(k, _)| *k != key) {
            self.traces.live = None;
        }
        if self.traces.live.is_none() {
            let rested = now.duration_since(since);
            if rested < REST {
                if since == now {
                    // (Looked at again when it has rested long enough.)
                    let waker = self.waker.clone();
                    std::thread::spawn(move || {
                        std::thread::sleep(REST + Duration::from_millis(5));
                        waker();
                    });
                }
                return None;
            }
            let samples = render.view_samples.clamp(1, MAX_SAMPLES);
            let settings = render.trace();
            if !self.ready_to_trace() {
                return None;
            }
            match self.start_tracing(size, frame, samples, settings) {
                Ok(t) => self.traces.live = Some((key, t)),
                Err(e) => {
                    self.settings.render.live = false;
                    self.notify(Level::Error, format!("Cannot path trace: {e}."));
                    return None;
                }
            }
        }
        let (key, mut tracing) = self.traces.live.take()?;
        let sums = self.sums(&mut tracing);
        self.traces.live = Some((key, tracing));
        sums
    }

    /// Changes with what is traced of the view.
    pub fn trace_news(&self) -> u32 {
        self.traces.live.as_ref().map_or(0, |(_, t)| t.news())
    }

    /// How far the traced view is, while there is one.
    pub fn trace_progress(&mut self) -> Option<Progress> {
        let (_, t) = self.traces.live.as_mut()?;
        Some(t.progress())
    }

    /// The view is not traced any more.
    pub fn stop_tracing(&mut self) {
        self.traces.live = None;
        self.traces.asked = None;
    }

    /// Path tracing is turned off: what it kept is let go (but for the card's program).
    pub fn forget_tracing(&mut self) {
        self.stop_tracing();
        if self.traces.queued.is_none() {
            self.traces.mesh = None;
            self.traces.sky = None;
            self.traces.maps = None;
        }
    }

    /// Path tracing cannot begin yet: what it needs is being made.
    pub fn preparing_to_trace(&self) -> bool {
        self.traces.preparing.load(Relaxed)
    }

    /// Starts a traced picture of the view for a file.
    pub fn trace_picture(
        &mut self,
        size: (u32, u32),
        frame: &FrameParams,
        samples: u32,
    ) -> Result<Tracing, String> {
        self.stop_tracing();
        let settings = self.settings.render.trace();
        self.start_tracing(size, frame, samples.clamp(1, MAX_SAMPLES), settings)
    }

    /// How large a picture for a file is.
    pub fn picture_size(&self) -> (u32, u32) {
        let r = &self.settings.render;
        match (r.width, r.height) {
            (0, _) | (_, 0) => {
                let (w, h) = self.traces.view_size;
                (w.max(1), h.max(1))
            }
            size => size,
        }
    }

    /// Asks where a picture of the view is to be saved, and makes it.
    pub fn save_picture_dialog(&mut self) {
        let Some(ws) = &self.ws else { return };
        let mut dialog = crate::dialog::FileDialog::new()
            .set_title("Save image of the view")
            .add_filter("Images", &crate::picture::PICTURE_FILES)
            .set_file_name(format!(
                "{}.png",
                Path::new(&ws.display_name())
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
            ));
        if let Some(folder) = &self.settings.render.folder {
            dialog = dialog.set_directory(folder);
        }
        if let Some(mut path) = dialog.save_file() {
            if path.extension().is_none() {
                path.set_extension("png");
            }
            self.settings.render.folder = path.parent().map(Path::to_owned);
            self.save_picture(&path);
        }
    }

    /// Makes a picture of the view as the settings say, for `path`: drawn at once, or traced in the
    /// background ([`Session::poll_picture`]).
    pub fn save_picture(&mut self, path: &Path) {
        if self.making_picture() {
            self.notify(Level::Warn, "An image is still rendering.");
            return;
        }
        let size = self.picture_size();
        let r = self.settings.render.clone();
        if !r.traced {
            match self.draw_picture(size, r.transparent) {
                Ok(p) => self.write_picture(p, path.to_owned()),
                Err(e) => self.notify(Level::Error, format!("Image not saved: {e}.")),
            }
            return;
        }
        match self.prepare_picture(size) {
            Ok(()) => {
                self.traces.queued = Some(Queued {
                    size,
                    samples: r.samples,
                    frame: self.picture_frame(r.transparent),
                    path: path.to_owned(),
                });
                self.poll_picture();
            }
            Err(e) => self.notify(Level::Error, format!("Image not saved: {e}.")),
        }
    }

    fn write_picture(&mut self, picture: Picture, path: PathBuf) {
        self.traces.drawn += 1;
        let (tx, rx) = std::sync::mpsc::channel();
        self.traces.writing = Some(rx);
        let waker = self.waker.clone();
        std::thread::spawn(move || {
            let done = picture.write(&path, JPEG_QUALITY).map(|()| path);
            let _ = tx.send(done);
            waker();
        });
    }

    /// Goes on with the picture being made for a file: called every frame.
    pub fn poll_picture(&mut self) {
        if self.traces.queued.is_some()
            && self.ready_to_trace()
            && let Some(q) = self.traces.queued.take()
        {
            match self.trace_picture(q.size, &q.frame, q.samples) {
                Ok(tracing) => {
                    self.traces.picture = Some(PictureJob {
                        tracing,
                        frame: q.frame,
                        path: q.path,
                    });
                }
                Err(e) => self.notify(Level::Error, format!("Image not saved: {e}.")),
            }
        }
        if let Some(job) = &mut self.traces.picture
            && job.tracing.progress().done
        {
            self.end_picture(true);
        }
        let Some(rx) = &self.traces.writing else {
            return;
        };
        use std::sync::mpsc::TryRecvError;
        let done = match rx.try_recv() {
            Err(TryRecvError::Empty) => return,
            Ok(done) => done,
            Err(TryRecvError::Disconnected) => Err("it could not be written".into()),
        };
        self.traces.writing = None;
        match done {
            Ok(path) => self.notify(Level::Success, format!("Saved {}.", path.display())),
            Err(e) => self.notify(Level::Error, format!("Image not saved: {e}.")),
        }
    }

    /// Ends the picture being traced for a file, and saves what there is of it if it is to be kept.
    pub fn end_picture(&mut self, keep: bool) {
        self.traces.queued = None;
        let Some(mut job) = self.traces.picture.take() else {
            return;
        };
        if !keep {
            self.notify(Level::Info, "Image not saved.");
            return;
        }
        match self.developed(&mut job.tracing, &job.frame) {
            Ok(p) => self.write_picture(p, job.path),
            Err(e) => self.notify(Level::Error, format!("Image not saved: {e}.")),
        }
    }

    /// How far the picture for a file is, while one is traced.
    pub fn picture_progress(&mut self) -> Option<Progress> {
        Some(self.traces.picture.as_mut()?.tracing.progress())
    }

    /// Whether a picture is being made, which is lost if the application is closed.
    pub fn making_picture(&self) -> bool {
        let t = &self.traces;
        t.queued.is_some() || t.picture.is_some() || t.writing.is_some()
    }

    /// What was traced, developed as the view is.
    pub fn developed(
        &mut self,
        tracing: &mut Tracing,
        frame: &FrameParams,
    ) -> Result<Picture, String> {
        let size = tracing.size;
        let sums = self.sums(tracing);
        if let Some(renderer) = &mut self.renderer {
            let sums = sums.ok_or("nothing has been traced yet")?;
            let device = renderer.device().clone();
            let (made, full) = cadmium_gpu::out_of_memory_during(&device, || {
                renderer.develop(size, frame, &sums);
                renderer.read_target()
            });
            if let Some((w, h, rgba)) = made.filter(|_| !full) {
                return Ok(Picture { size: (w, h), rgba });
            }
            // (There is no room for it on the card: without the lens and film effects.)
            if tracing.on_card || lock(&tracing.told).pixels.is_empty() {
                return Err("not enough graphics memory".into());
            }
        }
        let table = self.display_table();
        let told = lock(&tracing.told);
        Ok(develop(size, &told.pixels, frame, table.as_deref()))
    }
}

/// Develops on the processor: exposure, the display transform and the backdrop. (The lens and film
/// effects are the graphics card's.)
fn develop(
    size: (u32, u32),
    pixels: &[TracedPixel],
    frame: &FrameParams,
    table: Option<&DisplayTable>,
) -> Picture {
    let back = match frame.lighting.background {
        Background::Color(c) => Vec3::from(c),
        // (The view's dark one, without its trace of the environment.)
        _ => Vec3::splat(0.035),
    };
    let rgba = pixels
        .iter()
        .flat_map(|p| {
            let k = 1.0 / p.count.max(1.0);
            let cover = (p.light[3] * k).clamp(0.0, 1.0);
            let light = Vec3::new(p.light[0], p.light[1], p.light[2]) * k;
            let bare = if cover > 1e-3 { light / cover } else { light };
            let shown = frame.transform.show(bare * frame.exposure, table);
            let (c, a) = if frame.bare {
                (shown, cover)
            } else {
                (shown * cover + back * (1.0 - cover), 1.0)
            };
            let byte = |v: f32| color::quantize_u8(color::linear_to_srgb(v));
            [byte(c.x), byte(c.y), byte(c.z), color::quantize_u8(a)]
        })
        .collect();
    Picture { size, rgba }
}

/// The maps of Texture Set `set`, worked out on the processor, as the graphics card has them; with
/// `tiles`, the first three as fine as its tiled materials.
pub(crate) fn maps_of(ws: &crate::workspace::Workspace, set: usize, tiles: bool) -> TraceMaps {
    let (ev, stack) = (&ws.evaluators[set], ws.stack(set));
    let map = ev.map();
    let ts = &ws.project.texture_sets[set];
    let channel = |c: Channel| ev.composite(stack, c);
    let byte = color::quantize_u8;
    let light = |v: f32| byte(color::linear_to_srgb(v));
    let base = channel(Channel::BaseColor)
        .iter()
        .map(|v| [light(v.x), light(v.y), light(v.z), 255])
        .collect();
    let (ao, rough, metal) = (
        channel(Channel::AmbientOcclusion),
        channel(Channel::Roughness),
        channel(Channel::Metallic),
    );
    let orm = (0..ao.len())
        .map(|i| [byte(ao[i].x), byte(rough[i].x), byte(metal[i].x), 255])
        .collect();
    let normal = channel(Channel::Normal)
        .iter()
        .map(|v| [v.x, v.y, v.z].map(|x| byte(x * 0.5 + 0.5)))
        .map(|[x, y, z]| [x, y, z, 255])
        .collect();
    let pair = |(c, v): (Channel, Channel)| -> Vec<[u8; 4]> {
        let (c, v) = (channel(c), channel(v));
        c.iter()
            .zip(&v)
            .map(|(c, v)| [light(c.x), light(c.y), light(c.z), byte(v.x)])
            .collect()
    };
    let layers = ExtraMap::layers(&ts.channels).0;
    let extras = std::array::from_fn(|k| {
        let m = ExtraMap::ALL[k];
        layers[k]?;
        Some(match m.pair() {
            Some(both) => pair(both),
            None => {
                let of = match m {
                    ExtraMap::Fine => [
                        Channel::Anisotropy,
                        Channel::AnisotropyAngle,
                        Channel::CoatRoughness,
                        Channel::FuzzRoughness,
                    ],
                    _ => [
                        Channel::ThinFilm,
                        Channel::ThinFilmThickness,
                        Channel::ThinFilm,
                        Channel::ThinFilm,
                    ],
                }
                .map(channel);
                (0..of[0].len())
                    .map(|i| [0, 1, 2, 3].map(|k: usize| byte(of[k][i].x)))
                    .collect()
            }
        })
    });
    let mut maps = TraceMaps {
        width: map.width(),
        height: map.height(),
        base,
        orm,
        normal,
        extras,
        surface: ts.surface,
        repeat: ws.repeats(set),
    };
    if tiles {
        crate::tiles::refine(ws, set, &mut maps, u32::MAX);
    }
    maps
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> Session {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        let ws = crate::workspace::Workspace::new_project("fixture:cube", 64).expect("cube");
        s.ws = Some(ws);
        s.frame_model();
        s.settings.render = RenderSettings {
            samples: 4,
            width: 40,
            height: 30,
            ..Default::default()
        };
        s
    }

    /// Goes on until no picture is made any more.
    fn finish(s: &mut Session) {
        let from = Instant::now();
        while s.making_picture() {
            s.poll_picture();
            assert!(from.elapsed().as_secs() < 60, "it takes too long");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn pictures_are_traced_in_the_background_and_saved() {
        let dir = tempfile::tempdir().expect("dir");
        let mut s = session();
        let path = dir.path().join("new folder").join("cube.png");
        s.save_picture(&path);
        assert!(s.making_picture());
        // Only one at a time.
        s.save_picture(&dir.path().join("other.png"));
        assert_eq!(s.log.last().expect("said").level, Level::Warn);
        finish(&mut s);
        assert_eq!(s.log.last().expect("said").level, Level::Success);
        let bytes = std::fs::read(&path).expect("written");
        let (w, h, rgba) = cadmium_image_io::decode_rgba8(&bytes).expect("a picture");
        assert_eq!((w, h), (40, 30));
        let at = |x: usize, y: usize| i32::from(rgba[(y * 40 + x) * 4]);
        assert!((at(20, 15) - at(1, 1)).abs() > 30, "the cube is not seen");
        assert!(!dir.path().join("other.png").exists());

        // One that would take very long is saved as it is, or not at all.
        s.settings.render.samples = MAX_SAMPLES;
        for keep in [true, false] {
            let path = dir.path().join(format!("{keep}.jpg"));
            s.save_picture(&path);
            let from = Instant::now();
            while s.picture_progress().is_none_or(|p| p.samples < 1.0) {
                s.poll_picture();
                assert!(from.elapsed().as_secs() < 60, "it takes too long");
                std::thread::sleep(Duration::from_millis(2));
            }
            let p = s.picture_progress().expect("under way");
            assert!(!p.done && p.of == MAX_SAMPLES);
            s.end_picture(keep);
            finish(&mut s);
            assert_eq!(path.exists(), keep);
        }

        // What cannot be written is said.
        s.settings.render.samples = 1;
        s.save_picture(&dir.path().join("cube.txt"));
        finish(&mut s);
        let last = s.log.last().expect("said");
        assert!(
            last.level == Level::Error && last.text.contains("txt"),
            "{}",
            last.text
        );
    }

    #[test]
    fn what_was_made_is_kept_while_it_is_the_same() {
        let mut s = session();
        let first = s.groundwork().expect("open").mesh();
        assert_eq!(
            first.triangles(),
            s.ws.as_ref().expect("open").surface.triangles.len()
        );
        assert!(Arc::ptr_eq(&first, &s.groundwork().expect("open").mesh()));
        // A hidden part is not traced.
        let ws = s.ws.as_mut().expect("open");
        ws.set_hidden(&[crate::parts::PartRef::Set(0)], true)
            .expect("hidden");
        ws.update_hidden();
        let less = s.groundwork().expect("open").mesh();
        assert!(less.triangles() < first.triangles() && less.triangles() > 0);
        s.forget_tracing();
        assert!(s.traces.mesh.is_none());
        s.ws = None;
        assert!(s.groundwork().is_err());
    }
}
