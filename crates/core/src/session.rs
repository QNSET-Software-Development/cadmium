//! The running application without its user interface: the open workspace, the GPU renderer and
//! compositor, settings, background jobs and the actions menus and shortcuts trigger. Every UI
//! shell (and scripting) drives the same session. Long operations run as background jobs so the
//! window never freezes; destructive transitions (opening another file, quitting) are guarded by
//! an unsaved-changes prompt the shell shows while [`Session::pending`] is set.

use crate::geometry::Rect;
use crate::keymap::Action;
use crate::recovery::{AutosaveNote, Recoverable, Recovery};
use crate::settings::{Settings, ToolKind};
use crate::words::counted;
use crate::workspace::{
    BakeFailure, BakeOutcome, FIXTURE_PREFIX, GpuStrokeOp, Hit, SampledMaterial, Workspace,
};
use cadmium_document::Command;
use cadmium_gpu_compositor::{GpuCompositor, Targets};
use cadmium_material::Channel;
use cadmium_mesh::Severity;
use cadmium_painting::{BrushParams, DirtyRect};
use cadmium_renderer::{MapKind, OrbitCamera, Renderer, ViewMode};
use glam::{Vec2, Vec3};
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Image file extensions Cadmium imports.
pub const IMAGE_EXTENSIONS: [&str; 10] = [
    "png", "jpg", "jpeg", "tga", "bmp", "tif", "tiff", "svg", "exr", "hdr",
];
/// Entries the session's log keeps (the oldest leave first).
pub const MAX_LOG_ENTRIES: usize = 500;

/// Whether `path` names an image file Cadmium imports.
pub fn is_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// Asks the UI to redraw; background jobs call it when they finish.
pub type Waker = Arc<dyn Fn() + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Info,
    Success,
    Warn,
    Error,
}

#[derive(Debug, Clone)]
pub struct LogEntry {
    pub level: Level,
    pub text: String,
    pub at: Instant,
}

#[derive(Debug, Clone)]
pub struct Toast {
    pub level: Level,
    pub text: String,
    pub until: Instant,
}

/// Autosave bookkeeping.
#[derive(Debug)]
pub struct Autosave {
    /// When the current workspace was last autosaved (or opened).
    pub last: Instant,
    /// The workspace revision the last autosave captured.
    pub revision: Option<u64>,
    /// An autosave is being written in the background.
    pub running: Arc<AtomicBool>,
    /// The last autosave's failure, reported once.
    pub error: Arc<Mutex<Option<String>>>,
}

impl Default for Autosave {
    fn default() -> Self {
        Autosave {
            last: Instant::now(),
            revision: None,
            running: Default::default(),
            error: Default::default(),
        }
    }
}

/// An action that would discard the open project and therefore needs confirmation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PendingAction {
    Open(String),
    /// Open an autosave a crash left behind.
    Recover(Box<Recoverable>),
    Quit,
}

/// Result delivered by a background job.
#[derive(Debug)]
pub enum JobDone {
    Opened {
        target: String,
        result: Result<(Box<Workspace>, Vec<String>), String>,
    },
    /// The mesh was not opened: its UVs look tiled, and the user is to say how to read them.
    AskUvs {
        target: String,
        stats: cadmium_mesh::udim::TileStats,
    },
    /// The project's mesh was replaced: the workspace built on the new one.
    Reimported { ws: Box<Workspace>, target: String },
    /// A job that borrowed the workspace returns it, with a message or an error.
    Returned {
        ws: Box<Workspace>,
        result: Result<String, String>,
        then: Option<PendingAction>,
    },
    /// A recovered autosave was opened.
    Recovered {
        recoverable: Box<Recoverable>,
        result: Result<(Box<Workspace>, Vec<String>), String>,
    },
    /// A background bake finished (the workspace stayed usable meanwhile).
    Baked {
        result: Result<BakeOutcome, BakeFailure>,
        seconds: f32,
    },
    /// A background export finished.
    Exported(Result<crate::export::ExportReport, String>),
}

/// A mesh waiting for the user to say how its UVs outside the 0-1 square are read (see
/// [`Session::answer_uvs`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UvQuestion {
    pub target: String,
    pub stats: cadmium_mesh::udim::TileStats,
}

/// What a job is, which decides what may start while it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobKind {
    /// Opens, replaces or rebuilds the workspace: nothing else starts until it is done.
    Blocking,
    /// A background bake. A job that changes the workspace replaces it (its maps would be for
    /// a document that no longer exists).
    Bake,
    /// A background export. Jobs that change the workspace wait for it.
    Export,
}

#[derive(Debug)]
pub struct Job {
    pub label: String,
    pub kind: JobKind,
    pub started: Instant,
    rx: Receiver<JobDone>,
    /// Progress and cancellation, for jobs that report them (baking, exporting).
    pub progress: Option<Arc<cadmium_baking::Progress>>,
}

/// A save being written in the background. The workspace stays open and usable meanwhile: the
/// writer has its own copy of the document.
#[derive(Debug)]
struct Saving {
    rx: Receiver<Result<PathBuf, String>>,
    /// The workspace that was saved ([`Session::mesh_generation`]) and its revision then.
    generation: u64,
    revision: u64,
    started: Instant,
    then: Option<PendingAction>,
}

pub struct Session {
    pub ws: Option<Workspace>,
    pub renderer: Option<Renderer>,
    /// Evaluates layer stacks on the GPU into the renderer's maps.
    pub gpu: Option<GpuCompositor>,
    pub gpu_label: String,
    pub settings: Settings,
    pub camera: OrbitCamera,
    /// Incremented each time a new mesh is installed (UI caches keyed on the mesh reset).
    pub mesh_generation: u64,
    pub waker: Waker,
    /// The UV layout's measures.
    pub(crate) measuring: crate::uv_layout::Measuring,
    /// What the colours of the model in the UV layout's view were made for.
    pub(crate) layout_colored: Option<crate::uv_layout::LayoutKey>,

    // Viewport.
    /// The 3D viewport's rectangle, in the shell's logical screen units.
    pub viewport_rect: Rect,
    /// The surface under the pointer.
    pub hover: Option<Hit>,
    /// The pointer over the viewport.
    pub hover_pos: Option<Vec2>,
    /// The primary button went down in the viewport with a painting tool but off the model;
    /// the stroke starts as soon as the pointer reaches the surface.
    pub stroke_armed: bool,
    /// Lazy mouse: where the brush is (screen), trailing the pointer during a stroke.
    pub lazy: Option<Vec2>,
    /// Rounds the pointer's way while a stroke is painted.
    pub smoother: crate::smoothing::Smoother,
    /// The images of the user's materials, and a number that changes with their library.
    pub library_images: crate::user_library::ImageStore,
    /// The environments that can stand around the model.
    pub environments: crate::lighting::EnvironmentStore,
    /// The file light is shown by.
    pub display: crate::display::DisplayStore,
    /// The finer mesh that shows height.
    pub shape: crate::shape::ShapeStore,
    /// The tiles of tiled materials, for the 3D view.
    pub tiles: crate::tiles::TileStore,
    /// What path tracing keeps between pictures.
    pub traces: crate::tracing::TraceStore,
    pub plugins: crate::plugins::Plugins,
    pub library_generation: u64,
    /// The handle of a projected picture being dragged.
    pub gizmo_drag: Option<crate::gizmo::GizmoDrag>,
    /// When the view was last brought up to date, and how long that took.
    synced: Option<(Instant, Duration)>,
    /// A text was just added: its field is to have the keyboard.
    pub text_wanted: bool,
    /// World position where the last stroke ended (start of a Shift-click straight line).
    pub last_stroke_end: Option<Vec3>,
    /// Clone source (view units of `clone_space`), set with Ctrl+click in the 3D or 2D view.
    pub clone_source: Option<Vec2>,
    pub clone_space: cadmium_painting::ViewSpace,
    /// Aligned cloning: the source's offset from the first stroke after the source was set.
    pub clone_offset: Option<Vec2>,
    /// The Projection tool's image placement and per-channel images.
    pub projection: cadmium_painting::Projection,
    /// The stencil over every brush tool (when enabled and an image is chosen).
    pub stencil_enabled: bool,
    pub stencil_image: Option<cadmium_painting::ResourceId>,
    /// The files the project is made of, as they were found.
    pub files: crate::files::Files,
    /// The maps the last bake made, by Texture Set.
    pub last_bake: Vec<(
        cadmium_document::TextureSetId,
        Vec<cadmium_document::MeshMapKind>,
    )>,
    pub stencil_placement: cadmium_painting::Placement,
    pub stencil_invert: bool,
    /// Polygon fill: where a rectangle drag started (screen).
    pub fill_drag: Option<Vec2>,
    /// The path tool's path being made or edited (see [`crate::paths`]).
    pub path: crate::paths::PathState,
    /// The particle brush between emissions (see [`crate::particles`]).
    pub particles: crate::particles::ParticleState,
    /// What was being painted before the quick mask: the layer and mask effect to go back to.
    pub quick_mask_return: Option<(
        Option<cadmium_document::LayerId>,
        Option<cadmium_document::LayerId>,
    )>,
    /// The live stroke was started in the 2D view (which then feeds it).
    pub stroke_in_uv: bool,
    /// The layers copied last, and the mask, to be pasted (in another project, too).
    pub layer_clips: (
        Option<crate::layer_ops::LayerClip>,
        Option<crate::layer_ops::LayerClip>,
    ),
    /// Counts what is copied: the shell tells the system's clipboard, or "paste" would not reach
    /// the application.
    pub clipboard_generation: u64,
    /// Clicks on the model say which parts this layer is limited to.
    pub picking_parts: Option<cadmium_document::LayerId>,
    /// Seams or UV islands are worked on by hand.
    pub by_hand: Option<crate::by_hand::ByHand>,
    pub(crate) edges: crate::by_hand::Edges,
    /// The cage of the active Texture Set's bake, over the model.
    pub cage_view: crate::cage_view::CageView,
    pub(crate) seams_shown: Option<crate::by_hand::ShownSeams>,
    /// The next click on the model sets the symmetry centre.
    pub picking_symmetry_center: bool,
    /// Picking an ID colour for a Color selection generator: (layer, effect, colour slot).
    pub picking_id_color: Option<(cadmium_document::LayerId, cadmium_document::LayerId, usize)>,
    /// Polygon fill hover preview: the triangle and mode it was computed for, and the
    /// selection with its outline edges (world space).
    pub fill_hover: Option<(u32, crate::tools::FillMode, Vec<[Vec3; 2]>)>,

    /// The 2D UV view.
    pub uv: crate::uv_view::UvView,

    /// The user cancelled a bake; do not auto-bake again until they bake explicitly.
    pub bake_declined: bool,
    /// This process's recovery session (none in scripted runs).
    pub recovery: Option<Recovery>,
    /// Autosaves of a session that did not close, offered at startup.
    pub recoverable: Vec<Recoverable>,
    /// The autosaves the open project was recovered from: kept until it is saved, or autosaved
    /// again.
    recovered: Vec<Recoverable>,
    /// The running bake started by itself (what is on the layers needs its maps).
    baking_unasked: bool,
    pub autosave: Autosave,

    // Feedback.
    pub log: Vec<LogEntry>,
    /// Entries ever logged (the log itself keeps the last [`MAX_LOG_ENTRIES`]); see
    /// [`Session::log_since`].
    logged: u64,
    pub toasts: Vec<Toast>,
    pub job: Option<Job>,
    /// The save in flight, if any (see [`Session::is_saving`]).
    saving: Option<Saving>,
    /// An action waiting for the unsaved-changes prompt.
    pub pending: Option<PendingAction>,
    /// A mesh waiting for the choice of how its UV tiles are read (the shell asks).
    pub uv_question: Option<UvQuestion>,
    /// The model (see `mesh_generation`) whose hard edges were spoken of.
    hard_edges_told: Option<u64>,
    /// The step of the history that is gone to ([`Session::go_to_step`]), and the one it was at
    /// when a job was started to take the next one back.
    history_goal: Option<(usize, Option<usize>)>,
    /// The baked maps the renderer has as pictures, by Texture Set: which, and of which bake.
    mesh_map_pictures: Vec<Option<(cadmium_document::MeshMapKind, u64, u64)>>,
    /// How the project being opened is made, where that was asked for.
    pub(crate) making: Option<crate::making::Making>,
    /// How a mesh opened as a new project has its UV tiles read when nothing was chosen for
    /// it: the application asks ([`UvTiles::Ask`]); scripts and the headless tools fold a
    /// layout that looks tiled.
    pub uv_tiles: crate::workspace::UvTiles,
    /// The choice just made for a mesh, for the open that follows it.
    uv_answer: Option<(String, crate::workspace::UvTiles)>,
    /// Quitting was confirmed: the shell closes its window.
    pub quit_requested: bool,
    /// The result of the last export (what it wrote, for the export dialog).
    pub last_export: Option<Result<crate::export::ExportReport, String>>,
    /// Texture Sets the running export has still to read.
    pub(crate) export_feed: Option<crate::export::ExportFeed>,
    /// GPU errors nothing caught (installed by the app on its device).
    pub gpu_errors: Option<cadmium_gpu::GpuErrors>,
    /// Texture Sets reported as not fitting in GPU memory, with the size reported (so the
    /// message is not repeated every frame).
    gpu_starved: HashMap<usize, [u32; 2]>,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("ws", &self.ws.as_ref().map(Workspace::display_name))
            .field("gpu_label", &self.gpu_label)
            .field("job", &self.job.as_ref().map(|j| &j.label))
            .field("pending", &self.pending)
            .finish_non_exhaustive()
    }
}

impl Session {
    pub fn new(
        renderer: Option<Renderer>,
        gpu_label: String,
        settings: Settings,
        waker: Waker,
    ) -> Self {
        let undo_budget = (settings.undo_memory_mb as u64) << 20;
        let ready_budget = (settings.ready_memory_mb as u64) << 20;
        let (narrow, wide) = cadmium_renderer::camera::FOV_RANGE;
        let fov_y = settings.field_of_view.to_radians().clamp(narrow, wide);
        Session {
            ws: None,
            gpu: renderer.as_ref().map(|r| {
                let mut gpu = GpuCompositor::new(r.device(), r.queue());
                gpu.set_checkpoint_budget(undo_budget);
                gpu.set_ready_budget(ready_budget);
                gpu
            }),
            renderer,
            gpu_label,
            settings,
            camera: OrbitCamera {
                fov_y,
                ..Default::default()
            },
            mesh_generation: 0,
            measuring: Default::default(),
            layout_colored: None,
            waker,
            viewport_rect: Rect::NOTHING,
            hover: None,
            hover_pos: None,
            stroke_armed: false,
            lazy: None,
            smoother: Default::default(),
            library_images: Default::default(),
            environments: Default::default(),
            display: Default::default(),
            shape: Default::default(),
            tiles: Default::default(),
            traces: Default::default(),
            plugins: Default::default(),
            library_generation: 0,
            gizmo_drag: None,
            synced: None,
            text_wanted: false,
            last_stroke_end: None,
            clone_source: None,
            clone_space: cadmium_painting::ViewSpace::Camera,
            clone_offset: None,
            projection: cadmium_painting::Projection {
                space: Default::default(),
                images: Default::default(),
                placement: cadmium_painting::Placement::default(),
            },
            stencil_enabled: false,
            stencil_image: None,
            files: Default::default(),
            last_bake: Vec::new(),
            stencil_placement: cadmium_painting::Placement {
                scale: 1.0,
                ..Default::default()
            },
            stencil_invert: false,
            fill_drag: None,
            path: Default::default(),
            particles: Default::default(),
            quick_mask_return: None,
            stroke_in_uv: false,
            layer_clips: (None, None),
            clipboard_generation: 0,
            picking_parts: None,
            by_hand: None,
            edges: None,
            cage_view: Default::default(),
            seams_shown: None,
            picking_symmetry_center: false,
            picking_id_color: None,
            fill_hover: None,
            uv: Default::default(),
            bake_declined: false,
            recovery: None,
            recoverable: Vec::new(),
            recovered: Vec::new(),
            baking_unasked: false,
            autosave: Autosave::default(),
            log: Vec::new(),
            logged: 0,
            uv_question: None,
            hard_edges_told: None,
            history_goal: None,
            mesh_map_pictures: Vec::new(),
            making: None,
            uv_tiles: Default::default(),
            uv_answer: None,
            toasts: Vec::new(),
            job: None,
            saving: None,
            pending: None,
            last_export: None,
            export_feed: None,
            gpu_errors: None,
            gpu_starved: HashMap::new(),
            quit_requested: false,
        }
    }

    // ----- Feedback -------------------------------------------------------------------------

    /// Records a message in the log and, for anything but routine info, shows a notification.
    pub fn notify(&mut self, level: Level, text: impl Into<String>) {
        let text = text.into();
        match level {
            Level::Info | Level::Success => log::info!("{text}"),
            Level::Warn => log::warn!("{text}"),
            Level::Error => log::error!("{text}"),
        }
        let secs = match level {
            Level::Error => 9,
            Level::Warn => 6,
            _ => 3,
        };
        self.toasts.push(Toast {
            level,
            text: text.clone(),
            until: Instant::now() + Duration::from_secs(secs),
        });
        if self.toasts.len() > 5 {
            self.toasts.remove(0);
        }
        self.log_only(level, text);
    }

    pub fn log_only(&mut self, level: Level, text: impl Into<String>) {
        self.log.push(LogEntry {
            level,
            text: text.into(),
            at: Instant::now(),
        });
        self.logged += 1;
        if self.log.len() > MAX_LOG_ENTRIES {
            self.log.remove(0);
        }
    }

    /// A position in the log, for [`Session::log_since`].
    pub fn log_mark(&self) -> u64 {
        self.logged
    }

    /// The entries logged since `mark` was taken (those the log still holds). An index into
    /// `log` would not do: once the log is full, old entries leave as new ones arrive.
    pub fn log_since(&self, mark: u64) -> &[LogEntry] {
        let new = usize::try_from(self.logged.saturating_sub(mark)).unwrap_or(usize::MAX);
        &self.log[self.log.len().saturating_sub(new)..]
    }

    // ----- Jobs -----------------------------------------------------------------------------

    /// Whether the workspace is being opened, rebuilt or saved, so nothing else that changes
    /// it may start. Background bakes and exports do not block; see
    /// [`Session::bake_progress`].
    pub fn busy(&self) -> bool {
        self.saving.is_some()
            || self
                .job
                .as_ref()
                .is_some_and(|j| j.kind == JobKind::Blocking)
            || self.export_holds_workspace()
    }

    /// Whether a save is being written.
    pub fn is_saving(&self) -> bool {
        self.saving.is_some()
    }

    /// Progress of the running background job (a bake or an export), if any.
    pub fn bake_progress(&self) -> Option<&Arc<cadmium_baking::Progress>> {
        self.job.as_ref().and_then(|j| j.progress.as_ref())
    }

    /// Whether mesh maps are being baked.
    pub fn is_baking(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.kind == JobKind::Bake)
    }

    /// Whether textures are being exported.
    pub fn is_exporting(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.kind == JobKind::Export)
    }

    /// Whether a job that changes the workspace may start now. When something that must not be
    /// interrupted is running (a save, an export, another such job), says so and returns false.
    fn may_start(&mut self, what: &str) -> bool {
        let running = if self.saving.is_some() {
            Some("Saving".to_owned())
        } else {
            self.job
                .as_ref()
                .filter(|j| j.kind != JobKind::Bake)
                .map(|j| j.label.clone())
        };
        match running {
            Some(running) => {
                self.notify(
                    Level::Warn,
                    format!("{what} has to wait: \u{201c}{running}\u{201d} is still running."),
                );
                false
            }
            None => true,
        }
    }

    /// Wakes the shell so it polls the running job.
    pub(crate) fn waker(&self) -> Waker {
        self.waker.clone()
    }

    /// Starts `work` as the running job. Callers make sure nothing but a bake is running
    /// ([`Session::may_start`], or no job at all).
    pub(crate) fn spawn(
        &mut self,
        kind: JobKind,
        label: impl Into<String>,
        work: impl FnOnce() -> JobDone + Send + 'static,
    ) {
        // A newer job replaces a running background bake.
        if let Some(old) = &self.job {
            debug_assert!(
                old.kind == JobKind::Bake,
                "a job replaced \u{201c}{}\u{201d}",
                old.label
            );
            if let Some(p) = &old.progress {
                p.cancel();
            }
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let waker = self.waker.clone();
        std::thread::spawn(move || {
            let done = work();
            let _ = tx.send(done);
            waker();
        });
        self.job = Some(Job {
            label: label.into(),
            kind,
            started: Instant::now(),
            rx,
            progress: None,
        });
    }

    /// Runs `work` on the workspace in the background. The workspace is unavailable to the UI
    /// until the job returns it.
    pub(crate) fn spawn_with_workspace(
        &mut self,
        label: &str,
        then: Option<PendingAction>,
        work: impl FnOnce(&mut Workspace) -> Result<String, String> + Send + 'static,
    ) {
        if self.ws.is_none() || !self.may_start(label) {
            return;
        }
        let Some(mut ws) = self.ws.take() else { return };
        let what = format!("\u{201c}{label}\u{201d}");
        self.spawn(JobKind::Blocking, label, move || {
            // (Should it panic, the project is not lost with it.)
            let work = AssertUnwindSafe(|| work(&mut ws));
            let result = catch_unwind(work).unwrap_or_else(|_| Err(task_died(&what)));
            JobDone::Returned {
                ws: Box::new(ws),
                result,
                then,
            }
        });
    }

    /// Bakes mesh maps for all Texture Sets in the background, with progress and cancel. The
    /// workspace stays usable; results are installed when the bake finishes.
    pub fn bake(&mut self) {
        self.bake_objects(None);
    }

    /// Bakes mesh maps in the background for the paint-mesh objects named `objects` only (the
    /// rest keep their previous bake), or for everything.
    pub fn bake_objects(&mut self, objects: Option<Vec<String>>) {
        self.bake_with(objects, false);
    }

    /// Bakes every map again, also those nothing they are made from has changed of.
    pub fn bake_everything(&mut self, objects: Option<Vec<String>>) {
        self.bake_with(objects, true);
    }

    fn bake_with(&mut self, objects: Option<Vec<String>>, everything: bool) {
        if self.is_baking() {
            return;
        }
        if let Some(job) = &self.job {
            let text = format!(
                "Baking has to wait: \u{201c}{}\u{201d} is still running.",
                job.label
            );
            self.notify(Level::Warn, text);
            return;
        }
        let Some(ws) = &self.ws else { return };
        let mut job = ws.bake_job();
        if let Some(objects) = objects
            && let Err(e) = job.only_objects(objects)
        {
            self.notify(Level::Error, e);
            return;
        }
        if everything {
            job.everything();
        }
        if let Some(gpu) = &self.gpu {
            job.use_gpu(gpu.baker());
        }
        let progress = Arc::new(cadmium_baking::Progress::default());
        let p = progress.clone();
        self.spawn(JobKind::Bake, "Baking mesh maps", move || {
            let started = Instant::now();
            let result = job.run(&p);
            JobDone::Baked {
                result,
                seconds: started.elapsed().as_secs_f32(),
            }
        });
        if let Some(job) = &mut self.job {
            job.progress = Some(progress);
        }
        self.bake_declined = false;
        self.baking_unasked = false;
    }

    /// [`Session::bake`] for what needs mesh maps and has none: no step of the history of its own.
    fn bake_unasked(&mut self) {
        let free = self.job.is_none();
        self.bake();
        self.baking_unasked = free && self.is_baking();
    }

    /// Says once of a model that its baked normals will show lines, and what to do about it: where the
    /// shading breaks inside a UV island. (Only of those baked from a high poly: others are flat.)
    fn tell_of_hard_edges(&mut self) {
        let Some(ws) = &self.ws else { return };
        let normal = cadmium_document::MeshMapKind::Normal;
        let of = |s: &&cadmium_document::TextureSet| s.bake.has_high_poly();
        let sets: Vec<_> = ws.project.texture_sets.iter().filter(of).collect();
        let baked = self
            .last_bake
            .iter()
            .any(|(id, kinds)| kinds.contains(&normal) && sets.iter().any(|s| s.id == *id));
        // (Counted once a model; in a very large one it would take a moment.)
        let told = self.hard_edges_told == Some(self.mesh_generation);
        if !baked || told || ws.surface.triangles.len() > 300_000 {
            return;
        }
        self.hard_edges_told = Some(self.mesh_generation);
        let hard = ws.surface.unsplit_hard_edges();
        if hard > 0 {
            self.notify(
                Level::Info,
                format!(
                    "Baked normals show thin lines at {}: the shading breaks inside a UV island. Unwrap with \u{201c}Also at hard shading edges\u{201d} (UV Layout), or split the UVs there.",
                    counted(hard, "edge")
                ),
            );
        }
    }

    /// What to say of a bake that made the maps `made` and left `unchanged` Texture Sets as they
    /// were.
    fn told_of_bake(
        &self,
        made: &[(
            cadmium_document::TextureSetId,
            Vec<cadmium_document::MeshMapKind>,
        )],
        unchanged: usize,
    ) -> Option<String> {
        let ws = self.ws.as_ref()?;
        if made.is_empty() {
            return (unchanged > 0).then(|| "Mesh maps are up to date.".to_owned());
        }
        let kinds: std::collections::BTreeSet<_> = made
            .iter()
            .flat_map(|(_, kinds)| kinds.iter().copied())
            .collect();
        let all = made.iter().all(|(id, kinds)| {
            let set = ws.project.texture_sets.iter().find(|s| s.id == *id);
            set.is_none_or(|s| {
                let asked = cadmium_document::MeshMapKind::ALL;
                asked.iter().filter(|k| s.bake.maps.get(**k)).count() == kinds.len()
            })
        });
        let what = if all {
            "mesh maps".to_owned()
        } else {
            let names: Vec<String> = kinds.iter().map(|k| k.label().to_lowercase()).collect();
            format!("again: {}", names.join(", "))
        };
        Some(format!(
            "Baked {what} for {}",
            counted(made.len(), "Texture Set")
        ))
    }

    /// Opens a recovered autosave as an unsaved project at its original location.
    pub fn recover(&mut self, r: Recoverable) {
        let label = format!("Recovering {}", r.note.name);
        if !self.may_start(&label) {
            // Still offered: the shell asks again.
            self.recoverable.insert(0, r);
            return;
        }
        let gpu = self.gpu.is_some();
        self.spawn(JobKind::Blocking, label, move || {
            let home = r
                .note
                .project_path
                .clone()
                .unwrap_or_else(|| r.file.clone());
            let result =
                Workspace::open_package(&r.file, &home, gpu).map(|(ws, w)| (Box::new(ws), w));
            JobDone::Recovered {
                recoverable: Box::new(r),
                result,
            }
        });
    }

    /// Removes the autosaves the open project was recovered from: it was saved, or let go of.
    pub fn forget_recovered(&mut self) {
        for r in std::mem::take(&mut self.recovered) {
            Recovery::discard(&r);
        }
    }

    /// Autosaves unsaved changes in the background when the interval has passed (not while
    /// painting, and only when something changed since the last autosave).
    pub fn maybe_autosave(&mut self) {
        if let Some(e) = self.autosave.error.lock().ok().and_then(|mut e| e.take()) {
            self.notify(Level::Warn, format!("Autosave failed: {e}"));
        }
        let interval = Duration::from_secs(self.settings.autosave_minutes.max(1) as u64 * 60);
        let Some(ws) = &self.ws else { return };
        let Some(recovery) = &mut self.recovery else {
            return;
        };
        if !self.settings.autosave
            || !ws.modified
            || ws.is_painting()
            || self.autosave.revision == Some(ws.revision)
            || self.autosave.last.elapsed() < interval
            || self.autosave.running.load(Ordering::Acquire)
        {
            return;
        }
        let name = ws.display_name();
        let (file, note_path) = recovery.next_slot(
            &name,
            ws.project_path.as_deref(),
            self.settings.autosave_keep.clamp(1, 20) as usize,
        );
        let note = AutosaveNote {
            project_path: ws.project_path.clone(),
            name,
        };
        let (project, mesh, bake_sources) = ws.snapshot();
        self.autosave.revision = Some(ws.revision);
        self.autosave.last = Instant::now();
        let superseded = std::mem::take(&mut self.recovered);
        let running = self.autosave.running.clone();
        let error = self.autosave.error.clone();
        running.store(true, Ordering::Release);
        std::thread::spawn(move || {
            // Marks the autosave as over however this thread ends: left "running" after a
            // panic, no autosave would ever be written again.
            struct Over(Arc<AtomicBool>, Arc<Mutex<Option<String>>>);
            impl Drop for Over {
                fn drop(&mut self) {
                    if std::thread::panicking()
                        && let Ok(mut slot) = self.1.lock()
                    {
                        *slot = Some("it stopped unexpectedly".into());
                    }
                    self.0.store(false, Ordering::Release);
                }
            }
            let over = Over(running, error);
            let result =
                cadmium_project_io::to_bytes_with(&project, mesh.as_deref(), &bake_sources)
                    .map_err(|e| e.to_string())
                    .and_then(|bytes| Recovery::write(&file, &note_path, &bytes, &note));
            if result.is_ok() {
                superseded.iter().for_each(Recovery::discard);
            }
            if let Err(e) = result
                && let Ok(mut slot) = over.1.lock()
            {
                *slot = Some(e);
            }
        });
    }

    /// Cancels the running background job. Cancelling a bake also stops automatic re-baking
    /// until the user bakes explicitly.
    pub fn cancel_bake(&mut self) {
        let Some(job) = &self.job else { return };
        let Some(p) = &job.progress else { return };
        p.cancel();
        if job.kind == JobKind::Bake {
            self.bake_declined = true;
        }
    }

    /// Bakes automatically when generators need mesh maps that do not exist yet (unless the
    /// user cancelled a bake, until they bake explicitly).
    pub fn maybe_auto_bake(&mut self) {
        if self.job.is_none()
            && !self.bake_declined
            && self
                .ws
                .as_ref()
                .is_some_and(|w| w.needs_bake() && !w.is_painting())
        {
            self.notify(
                Level::Info,
                "Baking ambient occlusion, curvature and thickness for generators\u{2026}",
            );
            self.bake_unasked();
        }
    }

    /// Collects a finished job or save, if any.
    pub fn poll_job(&mut self) {
        self.feed_export();
        if let Some(saving) = &self.saving {
            match saving.rx.try_recv() {
                Ok(result) => self.finish_save(result),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    self.finish_save(Err(task_died("The save")));
                }
            }
        }
        let Some(job) = &self.job else { return };
        // (Putting the maps in ends the stroke that is being painted: they wait for its end.)
        if job.kind == JobKind::Bake && self.ws.as_ref().is_some_and(|w| w.is_painting()) {
            return;
        }
        let done = match job.rx.try_recv() {
            Ok(done) => done,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => {
                // Its thread ended without a result: it panicked.
                let (label, kind) = (job.label.clone(), job.kind);
                self.job = None;
                self.end_export_feed();
                if kind == JobKind::Bake {
                    // Not started again by itself: it would only crash again.
                    self.bake_declined = true;
                }
                self.notify(Level::Error, task_died(&format!("\u{201c}{label}\u{201d}")));
                return;
            }
        };
        self.job = None;
        self.finish(done);
    }

    /// Waits for the running job and save to finish and collects them (scripting and tests).
    pub fn wait_for_job(&mut self) {
        self.wait_for_job_with(&mut |_| {});
    }

    /// [`Session::wait_for_job`], calling `tick` now and then while a job runs (to report its
    /// progress).
    pub fn wait_for_job_with(&mut self, tick: &mut dyn FnMut(&Session)) {
        loop {
            self.feed_export();
            if let Some(saving) = &self.saving {
                let result = saving
                    .rx
                    .recv()
                    .unwrap_or_else(|_| Err(task_died("The save")));
                self.finish_save(result);
                continue;
            }
            if self.job.is_none() {
                break;
            }
            // (Also before the first wait: a job is reported even if it is over at once.)
            tick(self);
            let Some(job) = &self.job else { break };
            match job.rx.recv_timeout(Duration::from_millis(50)) {
                Ok(done) => {
                    self.job = None;
                    self.finish(done);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => self.poll_job(),
            }
        }
    }

    /// Handles a finished save: the workspace it was written from now lives at that path, and
    /// is unmodified unless it was edited while the file was written.
    fn finish_save(&mut self, result: Result<PathBuf, String>) {
        let Some(saving) = self.saving.take() else {
            return;
        };
        let path = match result {
            Ok(path) => path,
            Err(e) => {
                self.notify(Level::Error, format!("Could not save: {e}"));
                return;
            }
        };
        self.settings.push_recent(&path.display().to_string());
        self.notify(Level::Success, format!("Saved {}", path.display()));
        // What was autosaved before is older than the file now. (Not one that is being written, or
        // was since: there was more to keep.)
        let autosaved =
            self.autosave.running.load(Ordering::Acquire) || self.autosave.last > saving.started;
        if self.mesh_generation == saving.generation {
            self.forget_recovered();
            if let (Some(ws), Some(recovery), false) = (&self.ws, &mut self.recovery, autosaved) {
                recovery.saved(&ws.display_name(), ws.project_path.as_deref());
            }
        }
        self.plugins_after_save(&path);
        if self.mesh_generation != saving.generation {
            // Another project was opened meanwhile; the file is written all the same.
            return;
        }
        if let Some(ws) = &mut self.ws {
            ws.project_path = Some(path);
            if ws.revision == saving.revision {
                ws.modified = false;
            }
        }
        if let Some(action) = saving.then {
            // Asks again if the project was edited while it was being saved.
            self.ask(action);
        }
    }

    fn finish(&mut self, done: JobDone) {
        match done {
            JobDone::Recovered {
                recoverable,
                result,
            } => match result {
                Ok((mut ws, warnings)) => {
                    ws.project_path = recoverable.note.project_path.clone();
                    ws.modified = true;
                    let target = ws.display_name();
                    self.install(*ws, &target, false);
                    // (Its files stay until what is in them is saved.)
                    self.recovered.push(*recoverable);
                    for w in warnings {
                        self.notify(Level::Warn, w);
                    }
                    self.notify(
                        Level::Success,
                        format!("Recovered {}. Save it to keep it.", target),
                    );
                }
                Err(e) => self.notify(
                    Level::Error,
                    format!("Could not recover {}: {e}", recoverable.note.name),
                ),
            },
            JobDone::Opened { target, result } => match result {
                Ok((ws, warnings)) => {
                    self.install(*ws, &target, true);
                    for w in warnings {
                        self.notify(Level::Warn, w);
                    }
                    if self.making.take().is_some_and(|m| m.bake) {
                        self.bake();
                    }
                }
                Err(e) => self.notify(
                    Level::Error,
                    format!("Could not open {}: {e}", short_name(&target)),
                ),
            },
            JobDone::AskUvs { target, stats } => {
                self.uv_question = Some(UvQuestion { target, stats });
            }
            JobDone::Baked { result, seconds } => match result {
                Ok(outcome) => {
                    let asked = !std::mem::take(&mut self.baking_unasked);
                    for w in &outcome.warnings {
                        self.notify(Level::Warn, w.clone());
                    }
                    let made: Vec<_> = outcome
                        .bakes
                        .iter()
                        .filter(|b| !b.made.is_empty())
                        .map(|b| (b.set, b.made.clone()))
                        .collect();
                    let unchanged = outcome.unchanged;
                    let installed = self
                        .ws
                        .as_mut()
                        .map_or(0, |ws| ws.install_bakes_as(outcome.bakes, asked));
                    if let Some(text) = self.told_of_bake(&made, unchanged)
                        && (installed > 0 || made.is_empty())
                    {
                        let text = match made.is_empty() {
                            true => text,
                            false => format!("{text} in {seconds:.1} s"),
                        };
                        self.notify(Level::Success, text);
                    }
                    self.last_bake = made;
                    self.tell_of_hard_edges();
                }
                Err(e @ BakeFailure::Cancelled) => self.notify(Level::Info, e.to_string()),
                Err(e) => {
                    self.bake_declined = true;
                    self.notify(Level::Error, e.to_string())
                }
            },
            JobDone::Exported(result) => self.finish_export(result),
            JobDone::Reimported { ws, target } => self.install_as(*ws, &target, false, true),
            JobDone::Returned { ws, result, then } => {
                self.ws = Some(*ws);
                let again = self
                    .ws
                    .as_mut()
                    .is_some_and(|w| std::mem::take(&mut w.bake_again));
                match result {
                    Ok(msg) => {
                        if !msg.is_empty() {
                            self.notify(Level::Success, msg);
                        }
                        // (The mesh maps there were are of the UVs it had.)
                        if again {
                            self.bake_unasked();
                        }
                        if let Some(action) = then {
                            self.perform(action);
                        }
                    }
                    Err(e) if e == "canceled" => self.notify(Level::Info, "Canceled."),
                    Err(e) => self.notify(Level::Error, e),
                }
            }
        }
    }

    // ----- Opening, saving, exporting -------------------------------------------------------

    /// Requests `action`, asking about unsaved changes first (the shell shows the prompt while
    /// [`Session::pending`] is set and answers with [`Session::perform`] or by saving first).
    pub fn request(&mut self, action: PendingAction) {
        // (What a new project was to be like, had it been made, is not for another.)
        self.making = None;
        self.ask(action);
    }

    pub(crate) fn ask(&mut self, action: PendingAction) {
        if self.busy() {
            let what = match &action {
                PendingAction::Open(target) => format!("Opening {}", short_name(target)),
                PendingAction::Recover(r) => format!("Recovering {}", r.note.name),
                PendingAction::Quit => "Quitting".to_owned(),
            };
            self.may_start(&what);
            return;
        }
        if self.ws.as_ref().is_some_and(|w| w.modified) {
            self.pending = Some(action);
        } else {
            self.perform(action);
        }
    }

    pub fn perform(&mut self, action: PendingAction) {
        self.pending = None;
        match action {
            PendingAction::Quit => self.quit_requested = true,
            PendingAction::Recover(r) => {
                self.recoverable.retain(|other| other.file != r.file);
                self.recover(*r);
            }
            PendingAction::Open(target) => {
                // (Kept until it is open: how its UVs are read may be asked first.)
                self.making = self.making.take().filter(|m| m.mesh == target);
                let making = self.making.clone();
                let wanted = making.as_ref().map(|m| m.resolution);
                let resolution = wanted.unwrap_or(self.settings.new_resolution);
                let label = format!("Opening {}", short_name(&target));
                if !self.may_start(&label) {
                    return;
                }
                let t = target.clone();
                let gpu = self.gpu.is_some();
                // How its UV tiles are read: as just chosen for it, or by the session's rule.
                let uvs = match self.uv_answer.take() {
                    Some((chosen_for, choice)) if chosen_for == target => choice,
                    _ => making.as_ref().and_then(|m| m.uvs).unwrap_or(self.uv_tiles),
                };
                self.uv_question = None;
                self.spawn(JobKind::Blocking, label, move || {
                    use crate::workspace::NewProject;
                    let is_project = cadmium_project_io::is_project_path(Path::new(&t));
                    let result = if is_project {
                        Workspace::open_project_for(Path::new(&t), gpu)
                            .map(|(ws, warnings)| (Box::new(ws), warnings))
                    } else {
                        match Workspace::new_project_with(&t, resolution, gpu, uvs) {
                            Ok(NewProject::Opened(mut ws)) => {
                                if let Some(making) = &making {
                                    making.apply(&mut ws);
                                }
                                Ok((ws, Vec::new()))
                            }
                            Ok(NewProject::AskUvs(stats)) => {
                                return JobDone::AskUvs { target: t, stats };
                            }
                            Err(e) => Err(e),
                        }
                    };
                    JobDone::Opened { target: t, result }
                });
            }
        }
    }

    /// Answers [`Session::uv_question`]: opens the mesh with its UVs folded into the 0-1
    /// square (`Some(true)`) or as UDIM tiles (`Some(false)`), or not at all (`None`).
    pub fn answer_uvs(&mut self, fold: Option<bool>) {
        let Some(question) = self.uv_question.take() else {
            return;
        };
        if let Some(fold) = fold {
            let choice = if fold {
                crate::workspace::UvTiles::Fold
            } else {
                crate::workspace::UvTiles::Udim
            };
            self.uv_answer = Some((question.target.clone(), choice));
            self.perform(PendingAction::Open(question.target));
        }
    }

    /// Makes `ws` the open workspace. `remember` adds it to the recent files.
    fn install(&mut self, ws: Workspace, target: &str, remember: bool) {
        self.install_as(ws, target, remember, false);
    }

    /// [`Session::install`]. `replaced`: `ws` is the open project on another mesh (`target`),
    /// not another project: the camera stays where it is, and the message says what happened.
    fn install_as(&mut self, mut ws: Workspace, target: &str, remember: bool, replaced: bool) {
        let notices = std::mem::take(&mut ws.notices);
        if !replaced {
            self.forget_recovered();
        }
        self.gpu_starved.clear();
        let warnings = ws
            .diagnostics
            .iter()
            .filter(|d| d.severity != Severity::Info)
            .count();
        for d in &ws.diagnostics {
            let level = if d.severity == Severity::Info {
                Level::Info
            } else {
                Level::Warn
            };
            self.log_only(level, d.message.clone());
        }
        let (lo, hi) = ws.surface.bounds();
        self.camera.set_scene(lo, hi);
        if !replaced {
            self.camera.frame(lo, hi);
        }
        if let Some(g) = &mut self.gpu {
            g.clear();
        }
        if let Some(r) = &mut self.renderer {
            r.clear_maps();
            r.set_mesh(&ws.surface, &ws.material_to_set);
        }
        self.mesh_generation += 1;
        // Nothing that points into the project or the model that was open carries over: the
        // clone source and the start of a Shift-click line were places on that model, the
        // projection and stencil images were its images, and the 2D view was zoomed into its
        // layout.
        self.hover = None;
        self.hover_pos = None;
        self.fill_hover = None;
        self.fill_drag = None;
        self.stroke_armed = false;
        self.stroke_in_uv = false;
        self.lazy = None;
        self.last_stroke_end = None;
        self.clone_source = None;
        self.clone_offset = None;
        self.picking_symmetry_center = false;
        self.picking_id_color = None;
        self.picking_parts = None;
        self.by_hand = None;
        self.edges = None;
        self.cage_view = Default::default();
        self.seams_shown = None;
        self.projection.images.clear();
        self.stencil_image = None;
        self.uv.fit();
        self.uv.hover_uv = None;
        self.uv.fill_drag = None;
        self.uv.fill_hover = None;
        // A bake cancelled in that project does not hold this one's automatic bakes back.
        self.bake_declined = false;
        let summary = format!(
            "{} {}: {}, {}{}",
            if replaced {
                "Replaced the mesh with"
            } else {
                "Opened"
            },
            short_name(target),
            counted(ws.surface.triangles.len(), "triangle"),
            counted(ws.project.texture_sets.len(), "Texture Set"),
            if replaced {
                ". Paint re-applied; undo history cleared"
            } else {
                ""
            }
        );
        self.autosave.last = Instant::now();
        self.autosave.revision = None;
        // (The next frame looks at them.)
        self.files = Default::default();
        // (What a crash report says was open: sizes, not names.)
        crate::diagnostics::note(
            "Project",
            format!(
                "{} triangles, Texture Sets at {}",
                ws.surface.triangles.len(),
                (0..ws.project.texture_sets.len())
                    .map(|i| ws.resolution_label(i))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
        if remember && !target.starts_with(FIXTURE_PREFIX) {
            let recent = ws
                .project_path
                .as_ref()
                .map_or(target.to_owned(), |p| p.display().to_string());
            self.settings.push_recent(&recent);
        }
        self.ws = Some(ws);
        for notice in notices {
            self.notify(Level::Warn, notice);
        }
        if warnings > 0 {
            self.notify(
                Level::Warn,
                format!(
                    "{summary}. {} about the mesh: see the Log panel.",
                    counted(warnings, "warning")
                ),
            );
        } else {
            self.notify(Level::Success, summary);
        }
    }

    pub fn open_project_dialog(&mut self) {
        if let Some(path) = crate::dialog::FileDialog::new()
            .set_title("Open project")
            .add_filter(
                "Cadmium project",
                &[
                    cadmium_project_io::FILE_EXTENSION,
                    cadmium_project_io::LEGACY_FILE_EXTENSIONS[0],
                ],
            )
            .pick_file()
        {
            self.request(PendingAction::Open(path.display().to_string()));
        }
    }

    /// Asks for a mesh file to replace the open project's mesh with (see
    /// [`Session::replace_mesh`]).
    pub fn replace_mesh_dialog(&mut self) {
        if self.ws.is_none() {
            self.notify(Level::Warn, "Open a project first.");
            return;
        }
        if let Some(path) = crate::dialog::FileDialog::new()
            .set_title("Replace the project's mesh")
            .add_filter(
                "Meshes",
                &[
                    "glb", "gltf", "fbx", "obj", "usd", "usda", "usdc", "usdz", "abc",
                ],
            )
            .pick_file()
        {
            self.replace_mesh(path);
        }
    }

    /// Replaces the open project's mesh with the file `path`, in the background: a revised
    /// version of the model, with the layers, masks and paint kept (see
    /// [`Workspace::with_mesh`]). If it cannot be (no such file, no UVs, none of the project's
    /// materials), the project stays as it is and the reason is said.
    pub fn replace_mesh(&mut self, path: PathBuf) {
        let target = path.display().to_string();
        let label = format!("Replacing the mesh with {}", short_name(&target));
        if self.ws.is_none() || !self.may_start(&label) {
            return;
        }
        if self.is_baking() {
            self.notify(
                Level::Warn,
                "Replacing the mesh has to wait: a bake is running.",
            );
            return;
        }
        let Some(mut ws) = self.ws.take() else { return };
        // (A stroke still being painted ends on the mesh it was painted on.)
        if ws.is_painting() {
            ws.end_stroke();
        }
        self.spawn(JobKind::Blocking, &label, move || {
            let new = catch_unwind(AssertUnwindSafe(|| ws.with_mesh(&path)));
            match new.unwrap_or_else(|_| Err("reading it stopped unexpectedly".into())) {
                Ok(new) => JobDone::Reimported {
                    ws: Box::new(new),
                    target,
                },
                Err(e) => JobDone::Returned {
                    ws: Box::new(ws),
                    result: Err(format!("The mesh was not replaced: {e}")),
                    then: None,
                },
            }
        });
    }

    /// Asks for the mesh of a new project.
    pub fn choose_mesh_dialog(&self) -> Option<String> {
        crate::dialog::FileDialog::new()
            .set_title("New project from mesh")
            .add_filter(
                "Meshes",
                &[
                    "glb", "gltf", "fbx", "obj", "usd", "usda", "usdc", "usdz", "abc",
                ],
            )
            .pick_file()
            .map(|path| path.display().to_string())
    }

    /// Saves to the current path, or asks for one. `then` runs after a successful save.
    pub fn save(&mut self, save_as: bool, then: Option<PendingAction>) {
        let Some(ws) = &self.ws else { return };
        let path = match (&ws.project_path, save_as) {
            (Some(p), false) => p.clone(),
            _ => {
                let default_name = ws
                    .project_path
                    .as_deref()
                    .and_then(|p| p.file_name())
                    .map_or_else(
                        || format!("untitled.{}", cadmium_project_io::FILE_EXTENSION),
                        |n| n.to_string_lossy().into_owned(),
                    );
                let mut dialog = crate::dialog::FileDialog::new()
                    .set_title("Save project")
                    .add_filter("Cadmium project", &[cadmium_project_io::FILE_EXTENSION])
                    .set_file_name(default_name);
                if let Some(dir) = ws.project_path.as_deref().and_then(Path::parent) {
                    dialog = dialog.set_directory(dir);
                }
                let Some(mut p) = dialog.save_file() else {
                    return;
                };
                if p.extension().is_none() {
                    p.set_extension(cadmium_project_io::FILE_EXTENSION);
                }
                p
            }
        };
        self.save_to(path, then);
    }

    /// Saves to `path` in the background, from a copy of the document: the workspace stays
    /// open and usable, and a running bake or export carries on. `then` runs after a successful
    /// save.
    pub fn save_to(&mut self, path: PathBuf, then: Option<PendingAction>) {
        if self.busy() {
            // (Says what it waits for. A bake or an export does not hold a save up.)
            self.may_start("Saving");
            return;
        }
        let Some(ws) = &mut self.ws else { return };
        // A stroke still being applied belongs in the file.
        ws.end_stroke();
        // (Relative bake-source paths resolve against where the project was until now.)
        for w in ws.refresh_bake_sources() {
            log::warn!("{w}");
        }
        let (project, mesh, bake_sources) = ws.snapshot();
        let revision = ws.revision;
        let (tx, rx) = std::sync::mpsc::channel();
        let waker = self.waker.clone();
        std::thread::spawn(move || {
            let result =
                cadmium_project_io::save_with(&project, mesh.as_deref(), &bake_sources, &path)
                    .map(|_| path)
                    .map_err(|e| e.to_string());
            let _ = tx.send(result);
            waker();
        });
        self.saving = Some(Saving {
            rx,
            generation: self.mesh_generation,
            revision,
            started: Instant::now(),
            then,
        });
    }

    /// Imports the image file at `path` into the project. With the Projection tool it fills the
    /// first channel without an image; with the stencil enabled and empty it becomes the
    /// stencil.
    pub fn import_image_file(
        &mut self,
        path: &Path,
        read_as: cadmium_document::ReadAs,
    ) -> Option<cadmium_painting::ResourceId> {
        self.ws.as_ref()?;
        let name = crate::pictures::stem(path);
        let result = crate::files::ImageFile::read(path).and_then(|file| {
            self.ws
                .as_mut()
                .ok_or_else(String::new)?
                .import_image(file, read_as)
        });
        match result {
            Ok(id) => {
                self.notify(
                    Level::Success,
                    format!("Imported image \u{201c}{name}\u{201d}"),
                );
                if self.stencil_enabled
                    && self.stencil_image.is_none()
                    && self.settings.paint.tool != ToolKind::Projection
                {
                    self.stencil_image = Some(id);
                } else if self.settings.paint.tool == ToolKind::Projection
                    && !self.projection.images.values().any(|&i| i == id)
                {
                    let free = self
                        .settings
                        .paint
                        .values()
                        .keys()
                        .copied()
                        .find(|c| !self.projection.images.contains_key(c));
                    if let Some(c) = free {
                        self.projection.images.insert(c, id);
                    }
                }
                Some(id)
            }
            Err(e) => {
                self.notify(Level::Error, e);
                None
            }
        }
    }

    /// Asks for an image file and imports it (see [`Session::import_image_file`]).
    pub fn import_image_dialog(
        &mut self,
        read_as: cadmium_document::ReadAs,
    ) -> Option<cadmium_painting::ResourceId> {
        let path = crate::dialog::FileDialog::new()
            .set_title("Import image")
            .add_filter("Images", &IMAGE_EXTENSIONS)
            .pick_file()?;
        self.import_image_file(&path, read_as)
    }

    /// The project's images (for projection and stencils): id and name.
    pub fn image_resources(&self) -> Vec<(cadmium_painting::ResourceId, String)> {
        self.ws.as_ref().map_or_else(Vec::new, |ws| {
            ws.project
                .resources
                .iter()
                .filter(|r| r.kind == cadmium_document::ResourceKind::Image)
                .map(|r| (r.id, r.name.clone()))
                .collect()
        })
    }

    /// Opens or imports a file dropped on the window: images are imported, meshes and projects
    /// open (asking about unsaved changes first).
    pub fn dropped(&mut self, path: &Path) {
        if is_image_path(path) {
            self.import_image_file(path, Default::default());
        } else if let Some((plugin, name)) = self.importer_for(path) {
            self.import_with_plugin(&plugin, &name, Some(path.to_owned()));
        } else {
            self.request(PendingAction::Open(path.display().to_string()));
        }
    }

    /// Takes export presets from files; the last one is chosen.
    pub fn load_export_presets(&mut self, paths: &[PathBuf]) {
        for path in paths {
            match crate::export::read_preset(path) {
                Ok(p) => {
                    let name = self.settings.export.add_preset(p);
                    self.notify(
                        Level::Success,
                        format!("Loaded the export preset \u{201c}{name}\u{201d}."),
                    );
                }
                Err(e) => self.notify(Level::Error, e),
            }
        }
    }

    pub fn load_export_presets_dialog(&mut self) {
        let picked = crate::dialog::FileDialog::new()
            .set_title("Load export presets")
            .add_filter("Export presets", &[crate::export::PRESET_EXTENSION])
            .pick_files();
        self.load_export_presets(&picked.unwrap_or_default());
    }

    /// Asks where the chosen export preset is to be saved, to give it to others.
    pub fn save_export_preset_dialog(&mut self) {
        let preset = self.settings.export.chosen();
        let extension = crate::export::PRESET_EXTENSION;
        let name = preset.name.replace(['/', '\\', ':'], "-");
        let picked = crate::dialog::FileDialog::new()
            .set_title("Save the export preset")
            .add_filter("Export presets", &[extension])
            .set_file_name(format!("{name}.{extension}"))
            .save_file();
        let Some(mut path) = picked else { return };
        if path.extension().is_none() {
            path.set_extension(extension);
        }
        match crate::export::write_preset(&path, &preset) {
            Ok(()) => self.notify(Level::Success, format!("Saved {}.", path.display())),
            Err(e) => self.notify(Level::Error, format!("The preset was not saved. {e}")),
        }
    }

    /// The window was closed without anyone being asked (the system ends the program): work that was
    /// not saved is offered at the next start, so its autosaves stay.
    pub fn ended_by_the_system(&mut self) {
        // (Without a project a job has it: nobody knows.)
        let unsaved = self.ws.as_ref().is_none_or(|w| w.modified);
        if let Some(r) = self.recovery.as_mut().filter(|_| !unsaved) {
            r.finish();
        }
    }

    /// Files dropped on the window, `hit` being the place of the model under them: an image by
    /// itself becomes a decal there.
    pub fn dropped_at(&mut self, paths: &[PathBuf], hit: Option<&Hit>) {
        match (paths, hit) {
            ([image], Some(hit)) if is_image_path(image) && self.ws.is_some() => {
                self.add_decal_file(image, Some(hit));
            }
            _ => self.dropped_together(paths),
        }
    }

    /// Files dropped on the window together: several images are a material's, and material files
    /// go to the library.
    pub fn dropped_together(&mut self, paths: &[PathBuf]) {
        use crate::user_library::is_material_file;
        let (materials, paths): (Vec<PathBuf>, Vec<PathBuf>) =
            paths.iter().cloned().partition(|p| is_material_file(p));
        self.import_library_files(&materials);
        let (presets, paths): (Vec<PathBuf>, Vec<PathBuf>) = paths
            .into_iter()
            .partition(|p| crate::export::is_preset_file(p));
        self.load_export_presets(&presets);
        // Pictures of light stand around the model.
        let (lights, paths): (Vec<PathBuf>, Vec<PathBuf>) = paths
            .into_iter()
            .partition(|p| crate::lighting::is_light_file(p));
        for light in &lights {
            self.import_environment(light);
        }
        let paths = &paths[..];
        let images: Vec<PathBuf> = paths.iter().filter(|p| is_image_path(p)).cloned().collect();
        let material = self.ws.is_some() && images.len() > 1;
        if material {
            self.import_material_files(&images);
        }
        for path in paths {
            if !(material && is_image_path(path)) {
                self.dropped(path);
            }
        }
    }

    /// The composited material under `hit` (eyedropper), from the GPU when painting there.
    pub fn sample_material(&mut self, hit: &Hit) -> Option<SampledMaterial> {
        self.flush_gpu().ok()?;
        let ws = self.ws.as_mut()?;
        if !ws.gpu_painting() {
            return ws.sample_material(hit);
        }
        let gpu = self.gpu.as_mut()?;
        let (set, x, y) = ws.hit_texel(hit)?;
        let stack = crate::workspace::stack_of(&ws.linked, &ws.project, set);
        gpu.sync(set, stack, &mut ws.evaluators[set], &ws.surface, &ws.bvh)
            .ok()?;
        let v = gpu.sample(set, x, y)?;
        let at = |c: Channel| v[c.index()];
        let b = at(Channel::BaseColor);
        Some(SampledMaterial {
            base_color: [b.x, b.y, b.z],
            roughness: at(Channel::Roughness).x,
            metallic: at(Channel::Metallic).x,
            others: ws.project.texture_sets[set]
                .channels
                .iter()
                .filter(|c| !c.is_standard())
                .map(|&c| (c, at(c).to_array()))
                .collect(),
        })
    }

    /// Paints UDIM tile `tile` of Texture Set `set` at `resolution` along its longer side: the
    /// set's resolution or one of its halvings (down to
    /// [`crate::workspace::MIN_TILE_RESOLUTION`] along the shorter side).
    pub fn set_tile_resolution(&mut self, set: usize, tile: u32, resolution: u32) {
        let Some(ws) = &self.ws else { return };
        let Some(s) = ws.project.texture_sets.get(set) else {
            return;
        };
        let sizes = crate::workspace::tile_sizes(s.resolution);
        let scale = sizes.iter().position(|r| r[0].max(r[1]) == resolution);
        let Some(scale) = scale.map(|k| k as u8) else {
            let msg = format!(
                "Tile {tile} can be painted at {} or a halving of it (at least {}), not {resolution}.",
                crate::workspace::size_text(s.resolution),
                crate::workspace::MIN_TILE_RESOLUTION
            );
            self.notify(Level::Error, msg);
            return;
        };
        let current = s.tile_scales.get(&tile).copied().unwrap_or(0);
        if current == scale {
            return;
        }
        // A tile painted larger makes the Texture Set's texture larger: is there memory for
        // it? (At most what the set takes with every tile at full size.)
        let [w, h] = ws.texture_size(set, s.resolution);
        let need = crate::memory::set_bytes(u64::from(w) * u64::from(h));
        if scale < current && !crate::memory::available(need) {
            let msg = format!(
                "Not enough memory for tile {tile} at {resolution}: {} needs about {}.",
                s.material,
                crate::memory::size_label(need)
            );
            self.notify(Level::Error, msg);
            return;
        }
        let id = s.id;
        let name = s.material.clone();
        self.spawn_with_workspace(
            &format!("Rebuilding {name}: tile {tile} at {resolution}"),
            None,
            move |ws| {
                ws.execute(
                    "Change tile resolution",
                    Command::SetTileScale {
                        set: id,
                        tile,
                        scale,
                    },
                )
                .map(|()| String::new())
            },
        );
    }

    /// Gives Texture Set `set` another resolution (per tile): width and height.
    pub fn set_resolution(&mut self, set: usize, resolution: [u32; 2]) {
        let Some(ws) = &self.ws else { return };
        let Some(s) = ws.project.texture_sets.get(set) else {
            return;
        };
        let label = crate::workspace::size_text(resolution);
        if !ws.resolution_fits(set, resolution) {
            let [w, h] = ws.texture_size(set, resolution);
            let msg = format!(
                "{} cannot use {label} per tile: its UDIM tiles together would be {w} \u{d7} {h}.",
                s.material
            );
            self.notify(Level::Error, msg);
            return;
        }
        // Is there memory for it? (Running out while rebuilding would end the process.)
        let [w, h] = ws.texture_size(set, resolution);
        let need = crate::memory::set_bytes(u64::from(w) * u64::from(h));
        let texels = |[w, h]: [u32; 2]| u64::from(w) * u64::from(h);
        if texels(resolution) > texels(s.resolution) && !crate::memory::available(need) {
            let msg = format!(
                "Not enough memory for {} at {label}: about {} needed. Close other applications, or choose a lower resolution.",
                s.material,
                crate::memory::size_label(need)
            );
            self.notify(Level::Error, msg);
            return;
        }
        let name = s.material.clone();
        self.spawn_with_workspace(&format!("Rebuilding {name} at {label}"), None, move |ws| {
            ws.change_resolution(set, resolution)
                .map(|()| String::new())
        });
    }

    pub fn undo(&mut self, redo: bool) {
        // (Islands that are being moved are not in the project yet.)
        if !redo && self.undo_arranging() {
            return;
        }
        let Some(ws) = &mut self.ws else { return };
        // Undoing a change of resolution rebuilds the Texture Set, as making it did: in the
        // background, not with the window frozen until it is done.
        if ws.undo_rebuilds(redo) {
            ws.end_stroke();
            let label = if redo {
                "Redoing a change of resolution"
            } else {
                "Undoing a change of resolution"
            };
            self.spawn_with_workspace(label, None, move |ws| {
                let done = if redo { ws.redo() } else { ws.undo() };
                match done {
                    Some(e) if e.contains("failed") => Err(e),
                    _ => Ok(String::new()),
                }
            });
            return;
        }
        let label = if redo { ws.redo() } else { ws.undo() };
        if let Some(l) = label {
            self.log_only(
                Level::Info,
                format!("{} {l}", if redo { "Redo:" } else { "Undo:" }),
            );
        }
    }

    /// Goes to the state after the first `step` steps of the history (0: as it was opened), undoing
    /// or redoing what is between.
    pub fn go_to_step(&mut self, step: usize) {
        self.history_goal = Some((step, None));
        self.walk_history();
    }

    /// Goes on to the step asked for, if any. (A few steps at a time, so that the window answers;
    /// those that rebuild a Texture Set are jobs of their own.)
    pub fn walk_history(&mut self) {
        let Some((goal, tried)) = self.history_goal else {
            return;
        };
        if self.busy() {
            return;
        }
        let until = Instant::now() + std::time::Duration::from_millis(30);
        while let Some(ws) = &mut self.ws {
            let at = ws.history.undo_len();
            if at == goal {
                break;
            }
            let redo = at < goal;
            if ws.undo_rebuilds(redo) {
                if tried == Some(at) {
                    // (It could not be done, and that was said.)
                    break;
                }
                self.history_goal = Some((goal, Some(at)));
                self.undo(redo);
                return;
            }
            let _ = if redo { ws.redo() } else { ws.undo() };
            if ws.history.undo_len() == at {
                // (There is no such step, or it could not be taken back.)
                break;
            }
            if Instant::now() > until {
                (self.waker)();
                return;
            }
        }
        self.history_goal = None;
    }

    /// Gives the renderer the baked map the 3D view is set to show, for every Texture Set that has
    /// one, where it does not have it yet.
    pub fn sync_mesh_map(&mut self) {
        // (It was chosen in another project: this one has none to show.)
        let baked = |ws: &Workspace| {
            let mut sets = 0..ws.project.texture_sets.len();
            sets.any(|i| ws.bake_state(i).is_some())
        };
        if self.view_mode() == ViewMode::Picture && self.ws.as_ref().is_some_and(|ws| !baked(ws)) {
            self.settings.view_mode = 0;
        }
        if self.view_mode() != ViewMode::Picture {
            return;
        }
        let kind = self.settings.view_mesh_map;
        let sets = self
            .ws
            .as_ref()
            .map_or(0, |ws| ws.project.texture_sets.len());
        self.mesh_map_pictures.resize(sets, None);
        for set in 0..sets {
            let Some(ws) = &self.ws else { return };
            let bake = ws.evaluators[set].bake_generation();
            let wanted = ws
                .bake_state(set)
                .map(|_| (kind, bake, self.mesh_generation));
            if self.mesh_map_pictures[set] == wanted {
                continue;
            }
            self.mesh_map_pictures[set] = wanted;
            let picture = wanted.and_then(|_| crate::uv_view::mesh_map_picture(self, set, kind));
            if let Some(renderer) = &mut self.renderer {
                let size = |(w, h, rgba): &(u32, u32, Vec<u8>)| (*w, *h, rgba.clone());
                renderer.set_picture(set, picture.as_ref().map(size));
            }
        }
    }

    // ----- Painting helpers -------------------------------------------------------------------

    /// Brush radius in world units for the current model.
    pub fn brush_radius(&self) -> f32 {
        let p = &self.settings.paint;
        if p.real_sized {
            let unit = self.ws.as_ref().map_or(1.0, |w| w.project.unit);
            return (0.5 * f64::from(p.real_size) / unit) as f32;
        }
        p.size * self.ws.as_ref().map_or(1.0, Workspace::model_size)
    }

    pub fn brush(&self) -> BrushParams {
        BrushParams {
            radius: self.brush_radius(),
            ..self.settings.paint.brush
        }
    }

    /// What a stroke deposits now: the channels the paint settings have on, but none of OpenPBR's
    /// others that the Texture Set does not have.
    pub fn paint_values(&self) -> cadmium_painting::ChannelValues {
        let mut values = self.settings.paint.values();
        let channels = self
            .ws
            .as_ref()
            .and_then(|ws| ws.project.texture_sets.get(ws.active_set))
            .map(|set| &set.channels);
        values.retain(|c, _| c.is_standard() || channels.is_some_and(|all| all.contains(c)));
        values
    }

    /// A frame of the 3D view as the settings and the project have it, without brush cursors.
    pub fn frame(&self) -> cadmium_renderer::FrameParams {
        let s = &self.settings;
        let mut frame = cadmium_renderer::FrameParams {
            camera: self.camera,
            mode: self.view_mode(),
            exposure: s.exposure,
            lighting: s.light.look(s.environment),
            wireframe: s.wire.look(),
            show_grid: s.show_grid,
            transform: s.display.transform,
            effects: s.effects,
            tiles: s.show_tiles,
            ..Default::default()
        };
        if let Some(ws) = &self.ws {
            frame.surfaces = ws.project.texture_sets.iter().map(|t| t.surface).collect();
            frame.unit = ws.project.unit as f32;
            frame.painted = ws.revision;
        }
        frame
    }

    pub fn view_mode(&self) -> ViewMode {
        ViewMode::ALL
            .get(self.settings.view_mode)
            .copied()
            .unwrap_or_default()
    }

    /// What `channel` is called: by the project, if it has a name of its own for it.
    pub fn channel_name(&self, channel: cadmium_material::Channel) -> &str {
        match &self.ws {
            Some(ws) => ws.project.channel_name(channel),
            None => channel.display_name(),
        }
    }

    /// What view mode `mode` is called: a channel of the project's own, as the project calls it.
    pub fn view_label(&self, mode: ViewMode) -> String {
        match mode {
            ViewMode::Channel(c) => self.channel_name(c).to_owned(),
            ViewMode::Picture => format!("{} (baked)", self.settings.view_mesh_map.label()),
            _ => mode.label().to_owned(),
        }
    }

    /// Executes a keyboard-bindable command (from a shortcut or a menu). Actions that only
    /// concern the user interface (opening windows) are returned for the shell to handle.
    pub fn run_action(&mut self, action: Action) -> Option<Action> {
        if self.busy() {
            return None;
        }
        let view = |s: &mut Self, i: usize| s.settings.view_mode = i;
        match action {
            Action::ReplaceMesh => self.replace_mesh_dialog(),
            Action::ImportMaterial => self.import_material_dialog(),
            Action::OpenProject => self.open_project_dialog(),
            Action::Save => self.save(false, None),
            Action::SaveAs => self.save(true, None),
            // The shell opens its export dialog.
            Action::ExportTextures
            | Action::ExportModel
            | Action::ProjectFiles
            | Action::GraphEditor
            | Action::NewFromMesh
            | Action::FindCommand => {
                return Some(action);
            }
            Action::Preferences | Action::ShowShortcuts => return Some(action),
            Action::Undo => self.undo(false),
            Action::Redo => self.undo(true),
            Action::AddGroup => {
                if let Some(Err(e)) = self.ws.as_mut().map(Workspace::add_group) {
                    self.notify(Level::Error, e);
                }
            }
            Action::SwapMaskColor => {
                self.settings.paint.mask_value = if self.settings.paint.mask_value > 0.5 {
                    0.0
                } else {
                    1.0
                }
            }
            Action::AddPaintLayer | Action::AddFillLayer => {
                let fill = action == Action::AddFillLayer;
                if let Some(Err(e)) = self.ws.as_mut().map(|ws| ws.add_layer(fill)) {
                    self.notify(Level::Error, e);
                }
            }
            Action::AddTextDecal => self.add_text_decal(&Default::default()),
            Action::AddDecal => self.add_decal_dialog(),
            Action::ToolPaint => self.set_tool(ToolKind::Paint),
            Action::ToolErase => self.set_tool(ToolKind::Erase),
            Action::ToolProjection => self.set_tool(ToolKind::Projection),
            Action::ToolPolygonFill => self.set_tool(ToolKind::PolygonFill),
            Action::ToolSmudge => self.set_tool(ToolKind::Smudge),
            Action::ToolClone => self.set_tool(ToolKind::Clone),
            Action::ToolBlur => self.set_tool(ToolKind::Blur),
            Action::QuickMask => self.toggle_quick_mask(),
            Action::QuickMaskInvert => self.invert_quick_mask(),
            Action::QuickMaskClear => self.clear_quick_mask(),
            Action::ToolPath => self.set_tool(ToolKind::Path),
            Action::ToolParticles => self.set_tool(ToolKind::Particles),
            Action::PathFinish => self.finish_path(),
            Action::PathDeletePoint => {
                if self.settings.paint.tool == ToolKind::Path {
                    self.delete_path_point();
                }
            }
            Action::ToolEyedropper => self.set_tool(ToolKind::Eyedropper),
            // Held, not pressed: see the viewport.
            Action::TransformImage => {}
            Action::BrushSmaller => self.scale_brush(1.0 / 1.2),
            Action::BrushLarger => self.scale_brush(1.2),
            Action::PreviousTool => self.cycle_tool(-1),
            Action::NextTool => self.cycle_tool(1),
            Action::FrameModel => self.frame_model(),
            Action::ToggleGrid => self.settings.show_grid = !self.settings.show_grid,
            Action::ToggleWireframe => self.settings.wire.on = !self.settings.wire.on,
            Action::ToggleShadows => self.settings.light.shadows = !self.settings.light.shadows,
            Action::TogglePathTracing => self.settings.render.live = !self.settings.render.live,
            Action::SavePicture => self.save_picture_dialog(),
            Action::TogglePerspective
            | Action::ViewFront
            | Action::ViewBack
            | Action::ViewLeft
            | Action::ViewRight
            | Action::ViewTop
            | Action::ViewBottom
            | Action::SaveCamera => self.camera_action(action),
            Action::CopyLayers
            | Action::CutLayers
            | Action::PasteLayers
            | Action::PasteLinked
            | Action::DuplicateLayers
            | Action::DeleteLayers
            | Action::GroupLayers
            | Action::SoloLayers
            | Action::LockLayers
            | Action::FlattenLayers => self.layers_action(action),
            Action::HidePart | Action::IsolatePart | Action::IsolateSet | Action::ShowAllParts => {
                self.parts_action(action)
            }
            Action::ViewMaterial => view(self, 0),
            Action::ViewBaseColor => view(self, 1),
            Action::ViewRoughness => view(self, 2),
            Action::ViewMetallic => view(self, 3),
            Action::ViewNormal => view(self, 4),
            Action::ViewUvChecker => view(self, 5),
            Action::ViewUvLayout => view(self, 6),
            Action::ZoomIn => self.settings.step_ui_scale(1),
            Action::ZoomOut => self.settings.step_ui_scale(-1),
            Action::ZoomReset => self.settings.ui_scale = 1.0,
        }
        None
    }

    /// Frames the camera on the model (on what is shown of it).
    pub fn frame_model(&mut self) {
        if let Some(ws) = &self.ws {
            let (lo, hi) = ws.shown_bounds();
            self.camera.frame_part(lo, hi);
        }
    }

    pub fn set_tool(&mut self, tool: ToolKind) {
        self.settings.paint.tool = tool;
        self.leave_plugin_tool();
        self.fill_drag = None;
        // Another tool ends the path being made (its stroke stays, and can be taken up again).
        self.finish_path();
    }

    /// Whether the brush's circle follows the pointer.
    pub fn shows_brush(&self) -> bool {
        if self.marks_seams() {
            return false;
        }
        match self.plugins.tool() {
            Some((_, tool)) => tool.brush_cursor,
            None => self.settings.paint.tool.uses_brush(),
        }
    }

    /// Switches to the tool `step` places after the current one in the toolbar, wrapping.
    pub fn cycle_tool(&mut self, step: isize) {
        let all = ToolKind::ALL;
        let i = all
            .iter()
            .position(|&t| t == self.settings.paint.tool)
            .unwrap_or(0) as isize;
        let next = all[(i + step).rem_euclid(all.len() as isize) as usize];
        self.set_tool(next);
    }

    /// Scales the brush by `factor`: its screen size when it is sized on screen, otherwise its
    /// size relative to the model, each kept within its slider's range.
    pub fn scale_brush(&mut self, factor: f32) {
        let p = &mut self.settings.paint;
        if p.screen_sized {
            p.screen_size = (p.screen_size * factor).clamp(1.0, 400.0);
        } else if p.real_sized {
            let (lo, hi) = crate::settings::REAL_SIZE;
            p.real_size = (p.real_size * factor).clamp(lo, hi);
        } else {
            p.size = (p.size * factor).clamp(0.001, 0.5);
        }
    }

    /// The current camera as a stroke records it.
    pub fn stroke_view(&self) -> Option<cadmium_painting::StrokeView> {
        let r = self.viewport_rect;
        if !r.is_positive() {
            return None;
        }
        let aspect = r.width() / r.height();
        Some(cadmium_painting::StrokeView::new(
            self.camera.projection(aspect) * self.camera.view(),
            aspect,
        ))
    }

    /// A viewport position in view units (x in `[-aspect, aspect]`, y in `[-1, 1]`, +y up).
    pub fn screen_to_view(&self, pos: Vec2) -> Vec2 {
        let r = self.viewport_rect;
        let h = r.height().max(1.0);
        Vec2::new(
            (pos.x - r.center().x) / h * 2.0,
            (r.center().y - pos.y) / h * 2.0,
        )
    }

    /// The inverse of [`Session::screen_to_view`].
    pub fn view_to_screen(&self, v: Vec2) -> Vec2 {
        view_to_screen_in(self.viewport_rect, v)
    }

    /// View units per screen point in the 3D viewport.
    pub fn viewport_units_per_point(&self) -> f32 {
        2.0 / self.viewport_rect.height().max(1.0)
    }

    /// Projects a world position into the viewport (screen points), if it is in front of the
    /// camera.
    pub fn world_to_screen(&self, p: Vec3) -> Option<Vec2> {
        let r = self.viewport_rect;
        let aspect = r.width() / r.height().max(1.0);
        let clip = self.camera.projection(aspect) * self.camera.view() * p.extend(1.0);
        if clip.w <= 1e-6 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        Some(Vec2::new(
            r.min.x + (ndc.x * 0.5 + 0.5) * r.width(),
            r.min.y + (0.5 - ndc.y * 0.5) * r.height(),
        ))
    }

    /// The surface under viewport position `pos`, if any.
    pub fn pick_at(&self, pos: Vec2) -> Option<Hit> {
        let ws = self.ws.as_ref()?;
        let r = self.viewport_rect;
        if !r.contains(pos) || r.width() < 1.0 || r.height() < 1.0 {
            return None;
        }
        let uv = Vec2::new(
            (pos.x - r.min.x) / r.width(),
            (pos.y - r.min.y) / r.height(),
        );
        let (origin, dir) = self.camera.ray(uv, r.width() / r.height());
        ws.pick(origin, dir)
    }

    /// The point of the model in the middle of the 3D view (or what the camera turns about), how
    /// the view is turned (its z towards the viewer), and the height of what it shows at that
    /// distance.
    pub fn view_onto_model(&self) -> Option<(Vec3, glam::Quat, f32)> {
        let ws = self.ws.as_ref()?;
        let r = self.viewport_rect;
        let aspect = if r.height() >= 1.0 {
            r.width() / r.height()
        } else {
            1.0
        };
        let eye = self.camera.eye();
        let forward = (self.camera.target - eye).normalize_or(-Vec3::Z);
        // (Without perspective the model may reach behind the eye.)
        let from = if self.camera.ortho {
            self.camera.ray(Vec2::splat(0.5), aspect).0
        } else {
            eye
        };
        let middle = ws
            .pick(from, forward)
            .map_or(self.camera.target, |hit| hit.position);
        let turn = glam::Quat::from_mat4(&self.camera.view())
            .conjugate()
            .normalize();
        let height = if self.camera.ortho {
            self.camera.view_height(aspect)
        } else {
            2.0 * (middle - eye).dot(forward) * (self.camera.fov_y_for(aspect) * 0.5).tan()
        };
        Some((middle, turn, height))
    }

    /// The brush radius (world units) a stroke at `p` would have: relative to the model, or the
    /// screen size seen at `p`'s depth.
    pub fn brush_radius_at(&self, p: Vec3) -> f32 {
        let paint = &self.settings.paint;
        if paint.screen_sized
            && let Some(view) = self.stroke_view()
            && let Some(r) = crate::tools::world_radius(
                &view,
                paint.screen_size * self.viewport_units_per_point(),
                p,
                0.0,
            )
        {
            return r;
        }
        self.brush_radius()
    }

    /// The brush radius on screen, approximated at the orbit target's depth.
    pub fn screen_brush_radius(&self) -> f32 {
        if self.settings.paint.screen_sized {
            return self.settings.paint.screen_size;
        }
        let rect = self.viewport_rect;
        let aspect = rect.width() / rect.height().max(1.0);
        self.brush_radius() / self.camera.view_height(aspect) * rect.height()
    }

    /// The brush cursor at `at` and, with symmetry on, at each symmetric copy (about the
    /// symmetry centre, as strokes are).
    pub fn brush_cursors(&self, at: Vec3) -> Vec<(Vec3, f32)> {
        let radius = self.brush_radius_at(at);
        let symmetry = self.settings.paint.brush.symmetry;
        if !symmetry.is_active() {
            return vec![(at, radius)];
        }
        let Some(c) = self.symmetry_center() else {
            return vec![(at, radius)];
        };
        symmetry
            .transforms()
            .into_iter()
            .take(cadmium_renderer::MAX_BRUSH_CURSORS)
            .map(|m| (c + m * (at - c), radius))
            .collect()
    }

    /// The symmetry centre strokes use.
    pub fn symmetry_center(&self) -> Option<Vec3> {
        let ws = self.ws.as_ref()?;
        Some(match self.settings.paint.symmetry_center {
            Some(c) => Vec3::from(c),
            None => {
                let (lo, hi) = ws.surface.bounds();
                (lo + hi) * 0.5
            }
        })
    }

    /// The stencil to apply, when enabled with an image.
    pub fn stencil(&self) -> Option<cadmium_painting::Stencil> {
        let image = self.stencil_image.filter(|_| self.stencil_enabled)?;
        Some(cadmium_painting::Stencil {
            image,
            placement: self.stencil_placement,
            invert: self.stencil_invert,
        })
    }

    /// Sets the clone source at `at` (view units of `space`).
    pub fn set_clone_source(&mut self, space: cadmium_painting::ViewSpace, at: Vec2) {
        self.clone_source = Some(at);
        self.clone_space = space;
        self.clone_offset = None;
        self.notify(Level::Info, "Clone source set. Paint to copy from it.");
    }

    /// The settings a stroke of `tool` is begun with, painted through `view` (the 3D camera or
    /// the 2D view's UV space) and starting at `start` in its view units. Starting a clone
    /// stroke fixes the aligned clone offset.
    ///
    /// `units_per_point` converts screen points to the view's units there (for screen-sized
    /// brushes).
    pub fn stroke_spec(
        &mut self,
        tool: ToolKind,
        view: Option<cadmium_painting::StrokeView>,
        start: Option<Vec2>,
        units_per_point: f32,
    ) -> Result<crate::tools::StrokeSpec, String> {
        let space = view.map(|v| v.space).unwrap_or_default();
        let p = &self.settings.paint;
        let mut spec = crate::tools::StrokeSpec::new(
            tool.paint_tool().unwrap_or_default(),
            self.brush(),
            self.paint_values(),
            p.mask_value,
        );
        spec.view = view;
        if p.screen_sized {
            spec.screen_radius = Some(p.screen_size * units_per_point);
        }
        spec.symmetry_center = p.symmetry_center.map(Vec3::from);
        if space == cadmium_painting::ViewSpace::Uv {
            // Symmetry mirrors 3D positions; the 2D view paints the layout itself.
            spec.brush.symmetry = Default::default();
        }
        spec.options.stencil = self.stencil();
        spec.options.blur_radius = p.tools.blur_radius;
        spec.options.sample_all = p.tools.sample_all && spec.tool.reads_layer();
        match tool {
            ToolKind::Projection => {
                if self.projection.images.is_empty() {
                    return Err("Choose an image in Properties to project.".into());
                }
                spec.options.projection = Some(self.projection.clone());
            }
            ToolKind::Clone => {
                let source = self
                    .clone_source
                    .filter(|_| self.clone_space == space)
                    .ok_or(match space {
                        cadmium_painting::ViewSpace::Camera => {
                            "Ctrl+click the model to set the clone source first."
                        }
                        cadmium_painting::ViewSpace::Uv => {
                            "Ctrl+click in the 2D view to set the clone source there first."
                        }
                    })?;
                let start = start.unwrap_or(source);
                let offset = match self.clone_offset {
                    Some(o) if p.tools.clone_aligned => o,
                    _ => source - start,
                };
                if p.tools.clone_aligned {
                    self.clone_offset = Some(offset);
                }
                spec.options.clone_offset = offset.to_array();
            }
            ToolKind::PolygonFill => {
                if p.tools.fill_erase {
                    spec.tool = cadmium_painting::Tool::Erase;
                }
                spec.brush.flow = 1.0;
                // A fill is a fill: no grain in it, and no dab that differs.
                spec.brush.grain = Default::default();
                spec.brush.variation = Default::default();
            }
            ToolKind::Particles => {
                // The stroke is the particles': every sample carries its own size (see
                // `Session::particle_spec` for the stroke's), and they fade along their life
                // through the flow.
                spec.brush.pressure_flow = true;
                spec.brush.pressure_size = false;
                // (They thin out and fade by the particles' own settings.)
                spec.brush.size_fade_out = 0.0;
                spec.brush.opacity_fade_out = 0.0;
                spec.screen_radius = None;
            }
            _ => {}
        }
        Ok(spec)
    }

    /// Without a renderer (a script's session): sends what has been painted since the last
    /// time to the graphics card. The application does this every frame
    /// ([`Session::sync_gpu`]); a session without frames does it after each command and before
    /// it reads textures back. (Until it did, a stroke painted after an export was missing
    /// from the next one: the card had the layer already, and never got the stroke.)
    pub fn flush_gpu(&mut self) -> Result<(), String> {
        if self.renderer.is_some() {
            return Ok(());
        }
        let (Some(ws), Some(gpu)) = (&mut self.ws, &mut self.gpu) else {
            return Ok(());
        };
        if !ws.gpu_painting() {
            return Ok(());
        }
        composite_pending_to(ws, None, gpu)
    }

    /// Sends everything painted so far to the graphics card, so that it can be read back.
    pub(crate) fn finish_gpu(&mut self) -> Result<(), String> {
        match (&mut self.ws, &mut self.renderer, &mut self.gpu) {
            (Some(ws), Some(renderer), Some(gpu)) => composite_pending(ws, renderer, gpu),
            _ => self.flush_gpu(),
        }
    }

    /// How many shaders are ready of those the graphics card needs, while some are not: the first
    /// start after an update compiles them, which takes seconds.
    pub fn preparing(&self) -> Option<(usize, usize)> {
        let (done, total) = self.gpu.as_ref()?.prepared();
        (done < total).then_some((done, total))
    }

    /// Paints all that waits to be painted now, not in the next frame (which has other things to
    /// do: the first one of a project opens the window's panels as well).
    pub fn paint_textures(&mut self) {
        if let Err(e) = self.finish_gpu() {
            log::warn!("{e}");
        }
    }

    /// A handle is dragged faster than its picture can be laid (a large one at a high resolution):
    /// the picture waits for a moment, and the handles go on under the pointer.
    pub fn catching_up(&self) -> bool {
        self.gizmo_drag.is_some()
            && self
                .synced
                .is_some_and(|(at, took)| took > Duration::from_millis(25) && at.elapsed() < took)
    }

    /// Advances the live stroke within the frame budget, then uploads changed texture regions
    /// and (re)allocates GPU maps as needed. Returns true while a stroke still has work queued.
    pub fn sync_gpu(&mut self) -> bool {
        if self.catching_up() {
            return true;
        }
        let started = Instant::now();
        let busy = self
            .ws
            .as_mut()
            .is_some_and(|ws| ws.advance_stroke(Some(crate::workspace::STROKE_FRAME_BUDGET)));
        let (Some(ws), Some(renderer), Some(_)) = (&mut self.ws, &mut self.renderer, &self.gpu)
        else {
            return busy;
        };
        // A UDIM tile changed size: the mesh's texture coordinates moved.
        if ws.take_surface_changed() {
            renderer.set_mesh(&ws.surface, &ws.material_to_set);
            self.mesh_generation += 1;
        }
        self.check_by_hand();
        self.sync_shape(false);
        self.sync_seams();
        self.sync_cage(false);
        let (Some(ws), Some(renderer), Some(gpu)) =
            (&mut self.ws, &mut self.renderer, &mut self.gpu)
        else {
            return busy;
        };
        let result = composite_pending(ws, renderer, gpu);
        self.place_shape();
        self.sync_tiles(false);
        if ViewMode::ALL.get(self.settings.view_mode) == Some(&ViewMode::UvLayout) {
            self.color_layout();
        }
        let (Some(ws), Some(_)) = (&mut self.ws, &self.renderer) else {
            return busy;
        };
        self.synced = Some((Instant::now(), started.elapsed()));
        // (Parts are picked on the whole model.)
        self.picking_parts = self.picking_parts.filter(|l| ws.active_layer == Some(*l));
        ws.focus_parts = self.settings.paint.focus_parts && self.picking_parts.is_none();
        ws.update_hidden();
        self.sync_parts();
        self.handle_gpu_memory();
        if let Err(e) = result
            && !e.contains("enough free memory")
        {
            self.notify(Level::Error, e);
        }
        for e in self
            .gpu_errors
            .as_ref()
            .map(|g| g.take())
            .unwrap_or_default()
        {
            if e.out_of_memory {
                self.notify(
                    Level::Error,
                    "Out of graphics memory. Lower Texture Set resolutions, or close other programs that use the GPU.",
                );
            } else {
                self.log_only(Level::Error, format!("GPU error: {}", e.message));
            }
        }
        busy
    }

    /// Texture Sets the GPU had no memory for. A new import nothing was done to yet is lowered
    /// to half the resolution (outside the undo history) and tried again; otherwise the set is
    /// reported once, and stays unshown until its resolution is lowered.
    fn handle_gpu_memory(&mut self) {
        // Looked at again once the workspace is free (a set lowered here needs a rebuild job).
        if self.busy() || self.job.as_ref().is_some_and(|j| j.kind == JobKind::Export) {
            return;
        }
        let (Some(ws), Some(renderer), Some(gpu)) = (&self.ws, &self.renderer, &self.gpu) else {
            return;
        };
        let mut lower = None;
        let mut report = Vec::new();
        for set in 0..ws.project.texture_sets.len() {
            let size = {
                let m = ws.evaluators[set].map();
                [m.width(), m.height()]
            };
            if !(gpu.out_of_memory(set) || renderer.out_of_memory(set)) {
                self.gpu_starved.remove(&set);
                continue;
            }
            if self.gpu_starved.get(&set) == Some(&size) {
                continue;
            }
            let ts = &ws.project.texture_sets[set];
            let res = ts.resolution;
            if ws.is_untouched() && res[0].max(res[1]) > 256 {
                // One set at a time; the others are looked at again when it is done.
                if lower.is_none() {
                    self.gpu_starved.insert(set, size);
                    lower = Some((set, res.map(|r| (r / 2).max(1)), ts.material.clone(), res));
                }
            } else {
                self.gpu_starved.insert(set, size);
                report.push(format!(
                    "{} does not fit in graphics memory at {} ({size_w} \u{d7} {size_h}) and is not shown. Lower its resolution in Texture Sets.",
                    ts.material,
                    ws.resolution_label(set),
                    size_w = size[0],
                    size_h = size[1],
                ));
            }
        }
        for message in report {
            self.notify(Level::Error, message);
        }
        if let Some((set, resolution, name, from)) = lower {
            self.spawn_with_workspace(
                &format!("Fitting {name} in graphics memory"),
                None,
                move |ws| {
                    ws.set_resolution_unrecorded(set, resolution).map(|()| {
                        format!(
                            "{name} did not fit in graphics memory at {}; it now uses {}.",
                            crate::workspace::size_text(from),
                            crate::workspace::size_text(resolution)
                        )
                    })
                },
            );
        }
    }

    pub fn window_title(&self) -> String {
        match &self.ws {
            Some(ws) => format!(
                "{}{} - Cadmium",
                ws.display_name(),
                if ws.modified { " \u{2022}" } else { "" }
            ),
            None => "Cadmium".into(),
        }
    }
}

/// What to say when `what` (a background thread) ended without a result: it panicked, and the
/// crash report says why.
fn task_died(what: &str) -> String {
    match crate::diagnostics::last_report() {
        Some(report) => format!("{what} crashed. Report saved to {}.", report.display()),
        None => format!("{what} stopped unexpectedly."),
    }
}

/// File name for display (or the fixture name).
pub fn short_name(target: &str) -> String {
    if let Some(name) = target.strip_prefix(FIXTURE_PREFIX) {
        return format!("demo \u{201c}{name}\u{201d}");
    }
    PathBuf::from(target)
        .file_name()
        .map_or_else(|| target.to_owned(), |n| n.to_string_lossy().into_owned())
}

/// Recomposites every region the workspace marked as changed, on the GPU, straight into the
/// renderer's material maps. Returns an error message if a Texture Set's stack cannot be
/// compiled (it then keeps its previous maps).
pub fn composite_pending(
    ws: &mut Workspace,
    renderer: &mut Renderer,
    gpu: &mut GpuCompositor,
) -> Result<(), String> {
    composite_pending_to(ws, Some(renderer), gpu)
}

/// [`composite_pending`] with or without a renderer to show the result in. Without one (a
/// script's session) the strokes painted since the last time still go to the graphics card,
/// where an export reads them back; nothing is composited for display.
pub fn composite_pending_to(
    ws: &mut Workspace,
    mut renderer: Option<&mut Renderer>,
    gpu: &mut GpuCompositor,
) -> Result<(), String> {
    for set in std::mem::take(&mut ws.realloc) {
        if let Some(renderer) = renderer.as_deref_mut() {
            let m = ws.evaluators[set].map();
            let channels = &ws.project.texture_sets[set].channels;
            renderer.ensure_maps(set, m.width(), m.height(), channels);
        }
    }
    let ops = ws.take_gpu_ops();
    let mut regions = ws.take_pending();
    if let Some(renderer) = renderer.as_deref_mut() {
        // (A set's channels say which maps it has.)
        for &(set, _) in &regions {
            let m = ws.evaluators[set].map();
            let channels = &ws.project.texture_sets[set].channels;
            renderer.ensure_maps(set, m.width(), m.height(), channels);
        }
    }
    // The quick mask shows over the model while it is what the brush paints.
    for set in 0..ws.evaluators.len() {
        if renderer.is_none() {
            break;
        }
        let shown = match set == ws.active_set {
            true if ws.quick_mask_editing() => cadmium_gpu_compositor::GUIDE_QUICK_MASK,
            true if ws.skew_editing() => cadmium_gpu_compositor::GUIDE_BAKE_SKEW,
            _ => 0,
        };
        if gpu.set_guides(set, shown) {
            // What is shown changed, though the document did not.
            ws.revision += 1;
            let m = ws.evaluators[set].map();
            regions.push((
                set,
                DirtyRect {
                    x0: 0,
                    y0: 0,
                    x1: m.width(),
                    y1: m.height(),
                },
            ));
        }
    }
    let mut sets: Vec<usize> = regions.iter().map(|(s, _)| *s).collect();
    sets.extend(ops.iter().map(|op| match op {
        GpuStrokeOp::Replay { set, .. }
        | GpuStrokeOp::Begin { set, .. }
        | GpuStrokeOp::Dabs { set, .. }
        | GpuStrokeOp::End { set, .. } => *set,
    }));
    // (The one that is worked on last, so that it is the one that stays ready.)
    let active = ws.active_set;
    sets.sort_unstable_by_key(|s| (*s == active, *s));
    sets.dedup();
    let mut result = Ok(());
    let sync = |ws: &mut Workspace, gpu: &mut GpuCompositor, set: usize| {
        ws.sync_to(gpu, set)
            .map_err(|e| format!("{}: {e}", ws.project.texture_sets[set].material))?;
        ws.tiled.insert(set, gpu.tiled(set).to_vec());
        if gpu.prepare_weights(set).is_some() {
            ws.unweighed.insert(set);
        }
        Ok(())
    };
    let show =
        |gpu: &GpuCompositor, renderer: Option<&mut Renderer>, set: usize, mut rect: DirtyRect| {
            let Some(renderer) = renderer else { return };
            if renderer.ensure_weights(set, gpu.tiled(set).len())
                && let Some(map) = renderer.map_texture(set, MapKind::BaseColor)
            {
                // (What was not asked for before is worked out everywhere.)
                rect = DirtyRect {
                    x0: 0,
                    y0: 0,
                    x1: map.width(),
                    y1: map.height(),
                };
            }
            let map = |kind| renderer.map_texture(set, kind);
            if let (Some(base), Some(orm), Some(normal)) = (
                map(MapKind::BaseColor),
                map(MapKind::Orm),
                map(MapKind::Normal),
            ) {
                let extras = renderer.extras_texture(set);
                let weights = renderer.weights_texture(set);
                gpu.composite(
                    set,
                    rect,
                    Targets {
                        base,
                        orm,
                        normal,
                        extras,
                        weights,
                    },
                );
                if !rect.is_empty() {
                    renderer.take_heights(set, gpu.heights(set));
                }
            }
        };
    let set_of = |op: &GpuStrokeOp| match op {
        GpuStrokeOp::Replay { set, .. }
        | GpuStrokeOp::Begin { set, .. }
        | GpuStrokeOp::Dabs { set, .. }
        | GpuStrokeOp::End { set, .. } => *set,
    };
    // GPU state first (replays after undo, new attributes), then this frame's brush work.
    let mut rebuilt = Vec::new();
    for &set in &sets {
        if let Err(e) = sync(ws, gpu, set) {
            result = Err(e);
        }
        regions.push((set, gpu.take_replayed(set)));
        if gpu.take_rebuilt(set) {
            rebuilt.push(set);
        }
        // Without brush work it is ready to be shown, before the next set may need its memory.
        if !ops.iter().any(|op| set_of(op) == set) {
            let rect = regions
                .extract_if(.., |(s, _)| *s == set)
                .fold(DirtyRect::EMPTY, |all, (_, r)| all.union(r));
            show(gpu, renderer.as_deref_mut(), set, rect);
        }
    }
    // A set rebuilt from the document (new resolution or UDIM layout) already holds the strokes
    // queued before it.
    let ops: Vec<GpuStrokeOp> = ops
        .into_iter()
        .filter(|op| !rebuilt.contains(&set_of(op)))
        .collect();
    if !ops.is_empty() {
        for op in ops {
            // (Strokes in several Texture Sets may not fit at once.)
            let set = set_of(&op);
            if gpu.is_resting(set)
                && let Err(e) = sync(ws, gpu, set)
            {
                result = Err(e);
            }
            match op {
                GpuStrokeOp::Replay {
                    set,
                    raster,
                    strokes,
                } => {
                    let target = ws.evaluators[set].target(&ws.surface, &ws.bvh);
                    let ts = ws.stack(set);
                    let below = ts.below(raster);
                    let below = below.as_ref().map(|b| cadmium_gpu_compositor::Below {
                        set: b,
                        signature: ws.evaluators[set].below_signature(ts, raster),
                    });
                    let changed = gpu.replay(set, target, raster, &strokes, below);
                    if !changed.is_empty() {
                        regions.push((set, changed));
                    }
                }
                GpuStrokeOp::Begin { set, raster, dabs } => {
                    let target = ws.evaluators[set].target(&ws.surface, &ws.bvh);
                    let ts = ws.stack(set);
                    let below = ts.below(raster);
                    let below = below.as_ref().map(|b| cadmium_gpu_compositor::Below {
                        set: b,
                        signature: ws.evaluators[set].below_signature(ts, raster),
                    });
                    gpu.begin_stroke(set, target, raster, &dabs, below);
                }
                GpuStrokeOp::Dabs { set, dabs } => {
                    let target = ws.evaluators[set].target(&ws.surface, &ws.bvh);
                    let rect = gpu.apply_dabs(set, target, &dabs);
                    if !rect.is_empty() {
                        regions.push((set, rect));
                    }
                }
                GpuStrokeOp::End { set, stroke } => gpu.end_stroke(set, stroke.as_deref()),
            }
        }
        // A first stroke on a layer adds raster slices the program must reference.
        for &set in &sets {
            if let Err(e) = sync(ws, gpu, set) {
                result = Err(e);
            }
            regions.push((set, gpu.take_replayed(set)));
        }
    }
    let mut merged: Vec<(usize, DirtyRect)> = Vec::new();
    for (set, rect) in regions {
        match merged.iter_mut().find(|(s, _)| *s == set) {
            Some((_, r)) => *r = r.union(rect),
            None => merged.push((set, rect)),
        }
    }
    for (set, rect) in merged {
        if gpu.is_resting(set)
            && let Err(e) = sync(ws, gpu, set)
        {
            result = Err(e);
        }
        show(gpu, renderer.as_deref_mut(), set, rect);
    }
    result
}

/// Screen position of camera view units `v` in viewport rectangle `r` (see
/// [`Session::screen_to_view`]).
pub fn view_to_screen_in(r: Rect, v: Vec2) -> Vec2 {
    let h = r.height().max(1.0);
    Vec2::new(r.center().x + v.x * h * 0.5, r.center().y - v.y * h * 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> Session {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        s.ws = Some(Workspace::new_project("fixture:cube", 32).expect("workspace"));
        s
    }

    fn layers(s: &Session) -> usize {
        s.ws.as_ref().expect("ws").project.texture_sets[0]
            .layers
            .len()
    }

    fn waits(s: &Session) -> usize {
        s.log
            .iter()
            .filter(|e| e.level == Level::Warn && e.text.contains("has to wait"))
            .count()
    }

    #[test]
    fn saving_leaves_the_workspace_open_and_an_export_running() {
        let mut s = session();
        let dir = tempfile::tempdir().expect("dir");
        // Five Texture Sets: an export that is still reading sets while the rest happens.
        s.ws = Some(crate::export::tests::five_sets(dir.path()));
        s.settings.export.size = 16;
        let req = s.export_request(dir.path().join("textures"));
        // (An export too large to read every set first: the workspace stays open.)
        crate::memory::with_limit(0, || s.start_export(req));
        assert!(s.is_exporting());
        s.ws.as_mut().expect("ws").add_layer(false).expect("layer");
        let path = dir.path().join("p.cdproj");
        s.save_to(path.clone(), None);
        // The project stays open while its file is written, and the export carries on.
        assert!(s.ws.is_some() && s.is_saving() && s.busy());
        assert!(s.is_exporting());
        s.wait_for_job();
        assert!(!s.is_saving() && !s.busy());
        let ws = s.ws.as_ref().expect("ws");
        assert_eq!(ws.project_path.as_deref(), Some(path.as_path()));
        assert!(!ws.modified && path.exists());
        assert!(s.last_export.clone().expect("exported").is_ok());
        assert_eq!(waits(&s), 0);
    }

    #[test]
    fn edits_made_while_saving_stay_unsaved() {
        let mut s = session();
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("p.cdproj");
        s.ws.as_mut().expect("ws").add_layer(false).expect("layer");
        // Saving before quitting, and an edit while the file is written:
        s.save_to(path.clone(), Some(PendingAction::Quit));
        s.ws.as_mut().expect("ws").add_layer(true).expect("layer");
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("ws");
        assert_eq!(ws.project_path.as_deref(), Some(path.as_path()));
        assert!(ws.modified, "the second layer is not in the file");
        // So quitting asks again instead of dropping it.
        assert!(!s.quit_requested);
        assert_eq!(s.pending, Some(PendingAction::Quit));
        let layers = ws.project.texture_sets[0].layers.len();
        let (saved, _) = Workspace::open_project(&path).expect("reopen");
        assert_eq!(saved.project.texture_sets[0].layers.len(), layers - 1);
        // Saved again with nothing changing meanwhile, it quits.
        s.pending = None;
        s.save_to(path, Some(PendingAction::Quit));
        s.wait_for_job();
        assert!(s.quit_requested && !s.ws.as_ref().expect("ws").modified);
    }

    /// Undoing (and redoing) a change of resolution rebuilds the Texture Set in the background,
    /// as the change itself did; any other undo is immediate.
    #[test]
    fn undoing_a_resolution_change_is_a_background_job() {
        let mut s = session();
        let resolution =
            |s: &Session| s.ws.as_ref().expect("ws").project.texture_sets[0].resolution;
        s.ws.as_mut().expect("ws").add_layer(true).expect("layer");
        s.set_resolution(0, [64; 2]);
        assert!(s.busy() && s.ws.is_none(), "rebuilding in the background");
        s.wait_for_job();
        assert_eq!(resolution(&s), [64, 64]);

        s.undo(false);
        assert!(s.busy() && s.ws.is_none(), "undone in the background too");
        // Nothing else that needs the project happens meanwhile (the panels show the job).
        s.undo(false);
        s.set_resolution(0, [128; 2]);
        s.wait_for_job();
        assert!(!s.busy(), "neither started anything");
        assert_eq!(resolution(&s), [32, 32]);
        assert_eq!(layers(&s), 2, "only the resolution was undone");

        s.undo(true);
        assert!(s.busy());
        s.wait_for_job();
        assert_eq!(resolution(&s), [64, 64]);

        // An ordinary undo (the fill layer) is immediate.
        s.undo(false);
        s.wait_for_job();
        s.undo(false);
        assert!(!s.busy() && s.ws.is_some());
        assert_eq!(layers(&s), 1);
    }

    /// Not enough memory is a message, a refusal or a lower resolution to start at, decided
    /// before anything is built (building without the memory would end the process).
    #[test]
    fn not_enough_memory_is_found_before_building() {
        use crate::memory::{set_bytes, with_limit};
        let errors = |s: &Session| -> Vec<String> {
            s.log
                .iter()
                .filter(|e| e.level == Level::Error)
                .map(|e| e.text.clone())
                .collect()
        };
        // Raising a resolution without the memory for it is refused, and nothing is rebuilt.
        let mut s = session();
        with_limit(set_bytes(64 * 64) - 1, || s.set_resolution(0, [64; 2]));
        assert!(!s.busy() && s.ws.is_some());
        let e = errors(&s);
        assert!(e.len() == 1 && e[0].contains("Not enough memory") && e[0].contains("64\u{b2}"));
        // Lowering one is not: it frees memory.
        with_limit(set_bytes(64 * 64), || s.set_resolution(0, [64; 2]));
        s.wait_for_job();
        with_limit(0, || s.set_resolution(0, [32; 2]));
        s.wait_for_job();
        assert_eq!(
            s.ws.as_ref().expect("ws").project.texture_sets[0].resolution,
            [32, 32]
        );
        assert_eq!(errors(&s).len(), 1, "no new refusal");

        // A new import starts at what there is memory for, and says so...
        let ws = with_limit(set_bytes(512 * 512), || {
            Workspace::new_project("fixture:cube", 2048).expect("opens lower")
        });
        assert!(
            ws.project
                .texture_sets
                .iter()
                .all(|t| t.resolution == [512, 512])
        );
        assert!(
            ws.notices.len() == 1
                && ws.notices[0].contains("Not enough memory")
                && ws.notices[0].contains("Side 512\u{b2}, Cap 512\u{b2}"),
            "{:?}",
            ws.notices
        );
        // (One message however many sets there are: a long list is cut.)
        let names: Vec<String> = (1..=7).map(|i| format!("Set {i}")).collect();
        assert_eq!(crate::workspace::some_of(&names[..2], 4), "Set 1, Set 2");
        assert_eq!(
            crate::workspace::some_of(&names, 4),
            "Set 1, Set 2, Set 3, Set 4 and 3 more"
        );
        // ...down to 256^2, below which it cannot be opened at all.
        let e = with_limit(100, || Workspace::new_project("fixture:cube", 2048))
            .expect_err("no memory at all");
        assert!(
            e.contains("Not enough memory") && e.contains("256\u{b2}"),
            "{e}"
        );

        // A saved project is opened at the resolution its paint has, or not at all.
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("p.cdproj");
        let mut ws = Workspace::new_project("fixture:cube", 512).expect("ws");
        ws.save(Some(&path)).expect("save");
        let e = with_limit(set_bytes(256 * 256), || Workspace::open_project(&path))
            .map(|_| ())
            .expect_err("not opened lower");
        assert!(e.contains("\u{201c}Side\u{201d} at 512\u{b2}"), "{e}");
        with_limit(set_bytes(512 * 512), || Workspace::open_project(&path)).expect("opens");
    }

    #[test]
    fn a_failed_save_keeps_the_project_modified_and_does_not_go_on() {
        let mut s = session();
        let dir = tempfile::tempdir().expect("dir");
        s.ws.as_mut().expect("ws").add_layer(false).expect("layer");
        // A folder that does not exist.
        let path = dir.path().join("missing").join("p.cdproj");
        s.save_to(path, Some(PendingAction::Quit));
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("ws");
        assert!(ws.modified && ws.project_path.is_none());
        assert!(!s.quit_requested && s.pending.is_none());
        let last = s.log.last().expect("log");
        assert!(
            last.level == Level::Error && last.text.starts_with("Could not save"),
            "{}",
            last.text
        );
    }

    #[test]
    fn an_export_is_not_replaced_and_cancelling_it_is_not_declining_bakes() {
        let mut s = session();
        let dir = tempfile::tempdir().expect("dir");
        // Five Texture Sets: an export that is still reading sets while the rest happens.
        s.ws = Some(crate::export::tests::five_sets(dir.path()));
        s.settings.export.size = 16;
        let req = s.export_request(dir.path().join("textures"));
        // (An export too large to read every set first: the workspace stays open.)
        crate::memory::with_limit(0, || s.start_export(req.clone()));
        // Opening another mesh, a rebuild and a bake wait for it, and say so.
        s.perform(PendingAction::Open("fixture:uv_sphere".into()));
        assert_eq!(waits(&s), 1);
        s.set_resolution(0, [64; 2]);
        assert_eq!(waits(&s), 2);
        s.bake();
        assert_eq!(waits(&s), 3);
        assert!(s.is_exporting() && s.ws.is_some());
        s.wait_for_job();
        assert!(s.last_export.clone().expect("done").is_ok());
        let ws = s.ws.as_ref().expect("ws");
        assert_eq!(ws.project.texture_sets[0].resolution, [32, 32]);
        assert_eq!(ws.project.texture_sets.len(), 5, "still the same mesh");

        s.start_export(req);
        s.cancel_bake();
        s.wait_for_job();
        assert!(s.last_export.clone().expect("done").is_err());
        assert!(!s.bake_declined);
    }

    #[test]
    fn opening_a_project_forgets_what_pointed_into_the_last_one() {
        let mut s = session();
        let image = {
            let png = cadmium_image_io::encode_png_raw(&cadmium_image_io::RawImage {
                width: 1,
                height: 1,
                components: 4,
                pixels: cadmium_image_io::RawPixels::U8(vec![255, 0, 0, 255]),
            })
            .expect("png");
            let ws = s.ws.as_mut().expect("ws");
            ws.import_image(("dot", png).into(), Default::default())
                .expect("image")
        };
        s.projection.images.insert(Channel::BaseColor, image);
        s.stencil_image = Some(image);
        s.set_clone_source(cadmium_painting::ViewSpace::Camera, Vec2::new(0.2, 0.1));
        s.clone_offset = Some(Vec2::ONE);
        s.last_stroke_end = Some(Vec3::ONE);
        s.picking_symmetry_center = true;
        s.bake_declined = true;
        s.uv.zoom = Some(4000.0);
        s.uv.pan = Vec2::new(300.0, -200.0);

        s.perform(PendingAction::Open("fixture:uv_sphere".into()));
        s.wait_for_job();
        assert_eq!(s.ws.as_ref().expect("ws").project.texture_sets.len(), 1);
        assert!(s.projection.images.is_empty() && s.stencil_image.is_none());
        assert!(s.clone_source.is_none() && s.clone_offset.is_none());
        assert!(s.last_stroke_end.is_none() && !s.picking_symmetry_center);
        assert!(!s.bake_declined);
        assert!(s.uv.zoom.is_none() && s.uv.pan == Vec2::ZERO);
    }

    /// A job whose thread panics is reported by name, and a bake is not started again by
    /// itself (an automatic bake that crashes would crash again at once, for ever).
    #[test]
    fn a_job_that_dies_is_reported_and_a_bake_is_not_restarted() {
        let mut s = session();
        s.spawn(JobKind::Bake, "Baking mesh maps", || {
            panic!("a test's deliberate panic in a job")
        });
        s.wait_for_job();
        assert!(s.job.is_none() && s.bake_declined);
        let last = s.log.last().expect("log");
        assert_eq!(last.level, Level::Error);
        assert!(
            last.text
                .starts_with("\u{201c}Baking mesh maps\u{201d} stopped unexpectedly."),
            "{}",
            last.text
        );
        // The session carries on.
        s.ws.as_mut().expect("ws").add_layer(false).expect("layer");
    }

    /// A bake that started by itself is no step of its own: undone, it would start again at once,
    /// and nothing before it could be undone.
    #[test]
    fn what_needed_a_bake_is_undone_in_one_step() {
        let mut s = session();
        let ws = s.ws.as_mut().expect("open");
        let rust = crate::library::smart_materials().remove(0);
        let layer = rust.build(&mut ws.project);
        ws.insert_layer("Insert rust", layer).expect("inserted");
        assert!(ws.needs_bake());
        let steps = |s: &Session| s.ws.as_ref().expect("open").history.undo_len();
        assert_eq!(steps(&s), 1);
        s.maybe_auto_bake();
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("open");
        assert!(ws.bake_state(0).is_some() && ws.modified);
        // One undo takes the material away, and one redo brings it back.
        s.undo(false);
        s.maybe_auto_bake();
        s.wait_for_job();
        assert_eq!(steps(&s), 0);
        s.undo(true);
        s.maybe_auto_bake();
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("open");
        assert_eq!(ws.history.steps(), (vec!["Insert rust"], vec![]));
        assert!(ws.bake_state(0).is_some());
        // A bake asked for is a step.
        s.bake_everything(None);
        s.wait_for_job();
        assert_eq!(steps(&s), 2);
    }

    #[test]
    fn any_step_of_the_history_is_gone_to() {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        s.ws = Workspace::new_project("fixture:cube", 16).ok();
        for _ in 0..4 {
            let ws = s.ws.as_mut().expect("open");
            ws.add_layer(true).expect("a fill");
        }
        let layers = |s: &Session| {
            let ws = s.ws.as_ref().expect("open");
            ws.project.texture_sets[0].layers.len()
        };
        let (all, of) = (layers(&s), |s: &Session| {
            let ws = s.ws.as_ref().expect("open");
            let (done, undone) = ws.history.steps();
            (done.len(), undone.len())
        });
        assert_eq!(of(&s), (4, 0));
        s.go_to_step(1);
        assert_eq!((of(&s), layers(&s)), ((1, 3), all - 3));
        s.go_to_step(3);
        assert_eq!((of(&s), layers(&s)), ((3, 1), all - 1));
        s.go_to_step(0);
        assert_eq!((of(&s), layers(&s)), ((0, 4), all - 4));
        // One that is not there: as far as there are some, and it is over.
        s.go_to_step(99);
        assert_eq!((of(&s), s.history_goal), ((4, 0), None));
    }

    #[test]
    fn a_recovery_that_cannot_start_is_still_offered() {
        let mut s = session();
        let dir = tempfile::tempdir().expect("dir");
        // An autosave of a session that died.
        let (mut crashed, _) = Recovery::start(dir.path()).expect("start");
        let (file, note_path) = crashed.next_slot("Cube", None, 1);
        let bytes = {
            let (project, mesh, sources) = s.ws.as_ref().expect("ws").snapshot();
            cadmium_project_io::to_bytes_with(&project, mesh.as_deref(), &sources).expect("bytes")
        };
        let note = AutosaveNote {
            project_path: None,
            name: "Cube".into(),
        };
        Recovery::write(&file, &note_path, &bytes, &note).expect("autosave");
        drop(crashed);
        let (mut recovery, mut found) = Recovery::start(dir.path()).expect("restart");
        let r = found.pop().expect("offered");

        // While another project is still being opened, recovering waits and is offered again.
        s.perform(PendingAction::Open("fixture:uv_sphere".into()));
        s.recover(r);
        assert_eq!(waits(&s), 1);
        assert_eq!(s.recoverable.len(), 1);
        s.wait_for_job();
        assert_eq!(s.ws.as_ref().expect("ws").project.texture_sets.len(), 1);
        // Then it recovers as unsaved work.
        let r = s.recoverable.remove(0);
        s.recover(r);
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("ws");
        assert_eq!(ws.project.texture_sets.len(), 2, "the cube again");
        assert!(ws.modified && ws.project_path.is_none());
        // Its file is kept until the work is saved: another crash would lose it.
        assert!(file.exists());
        s.save_to(dir.path().join("cube.cdproj"), None);
        s.wait_for_job();
        assert!(!s.ws.as_ref().expect("ws").modified && !file.exists());
        recovery.finish();
    }
}
