//! Application state independent of the UI toolkit: the open project, its mesh, evaluation
//! caches, history and the live stroke. Everything here is testable headlessly.

use crate::files::ImageFile;
use crate::tools::{FillMode, FillTopology, StrokeSpec};
use cadmium_baking::BakedMaps;
use cadmium_compositor::SetEvaluator;
use cadmium_document::ReadAs;
use cadmium_document::{
    Affected, BakeSettings, Command, History, Layer, LayerContent, LayerId, Mask, MaskEffectKind,
    MeshSource, Project, Resource, ResourceId, ResourceKind, StrokeTarget, TextureSetId,
};
use cadmium_material::Channel;
use cadmium_mesh::{
    Bvh, Diagnostic, Scene, Severity, SurfaceMesh, Vec3, fixtures, import, validate,
};
use cadmium_painting::{
    AlphaImage, AlphaLibrary, BrushParams, ChannelValues, Dab, DabQueue, DirtyRect, ImageLibrary,
    RgbaImage, Stroke, StrokeSample, StrokeSession, SurfaceRef, Tool, ViewFrame,
};
use std::path::{Path, PathBuf};

pub const FIXTURE_PREFIX: &str = "fixture:";

/// How UVs outside the 0-1 square are read when a mesh is opened as a new project.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UvTiles {
    /// Folded into the 0-1 square when the layout looks tiled (a texture that repeats, or
    /// shells parked outside the square), as UDIM tiles otherwise.
    #[default]
    FoldIfTiled,
    /// The same, but a layout that looks tiled is not opened: the caller asks the user first
    /// ([`NewProject::AskUvs`]).
    Ask,
    /// Folded into the 0-1 square.
    Fold,
    /// One UDIM tile for every square of UV space the mesh uses.
    Udim,
}

/// What opening a mesh as a new project came to.
#[derive(Debug)]
pub enum NewProject {
    Opened(Box<Workspace>),
    /// Its UVs look tiled, and [`UvTiles::Ask`] was given: how they lie, for the question.
    AskUvs(cadmium_mesh::udim::TileStats),
}

/// A kind of layer to add (see [`Workspace::add_new_layer`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NewLayer {
    Paint,
    Fill,
    Group,
    Filter(cadmium_document::FilterKind),
}

/// A surface hit under the cursor.
#[derive(Debug, Clone, Copy)]
pub struct Hit {
    pub position: Vec3,
    pub normal: Vec3,
    pub view_dir: Vec3,
    /// Texture Set slot that owns the hit triangle, if any.
    pub set: Option<usize>,
    pub surface: SurfaceRef,
    /// Flattened surface triangle and barycentric weights of the hit.
    pub triangle: u32,
    pub barycentric: Vec3,
    /// Texture coordinates, for hits picked in the 2D view.
    pub uv: Option<glam::Vec2>,
    /// The surface's U direction at the hit (UV-aligned stamps).
    pub tangent: Vec3,
}

/// Material values sampled from the composited layer stack (eyedropper).
#[derive(Debug, Clone, PartialEq)]
pub struct SampledMaterial {
    pub base_color: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    /// Those of OpenPBR's other channels that the Texture Set has.
    pub others: std::collections::BTreeMap<Channel, [f32; 4]>,
}

/// Time a live stroke may spend applying dabs per frame; the rest carries over to later frames
/// so the interface never stalls, however large the brush.
pub const STROKE_FRAME_BUDGET: std::time::Duration = std::time::Duration::from_millis(12);

#[derive(Debug)]
struct LiveStroke {
    set: usize,
    layer: LayerId,
    stroke: Stroke,
    painter: Painter,
    started: std::time::Instant,
    needs_segment_start: bool,
    /// The pointer was released; commit once all queued dabs are applied.
    releasing: bool,
    /// Layer content or a mask paint effect.
    target: StrokeTarget,
    /// Raster the stroke writes: the layer id or the mask effect id.
    raster_id: LayerId,
    /// Undo label.
    label: &'static str,
    /// Screen-sized brush: its radius in the stroke view's units.
    screen_radius: Option<f32>,
}

/// Who applies a live stroke's dabs.
#[derive(Debug)]
enum Painter {
    /// The CPU reference rasterizer (headless use and tests).
    Cpu(Box<StrokeSession>),
    /// The GPU brush: dabs are handed over as [`GpuStrokeOp`]s.
    Gpu(Box<DabQueue>),
}

impl Painter {
    fn queue_sample(&mut self, sample: StrokeSample) {
        match self {
            Painter::Cpu(s) => s.queue_sample(sample),
            Painter::Gpu(q) => q.push(sample),
        }
    }
}

/// Brush work for the GPU, applied in order by the GPU compositor (GPU painting mode).
#[derive(Debug, Clone)]
pub enum GpuStrokeOp {
    /// Rebuild `raster` from `strokes` first (it was waiting for a replay when a stroke began).
    Replay {
        set: usize,
        raster: LayerId,
        strokes: Vec<Stroke>,
    },
    /// A stroke starts on `raster` with the settings and channel values of `dabs`.
    Begin {
        set: usize,
        raster: LayerId,
        dabs: Box<DabQueue>,
    },
    Dabs {
        set: usize,
        dabs: Vec<Dab>,
    },
    /// The stroke ends; `stroke` is the copy the document keeps (none when nothing was
    /// painted), which lets an undo take it back from its checkpoint.
    End {
        set: usize,
        stroke: Option<Box<Stroke>>,
    },
}

/// Smallest resolution a UDIM tile may be painted at.
pub const MIN_TILE_RESOLUTION: u32 = 64;

/// `set`'s UDIM tile halvings as they apply at its resolution: each tile is halved at most down
/// to [`MIN_TILE_RESOLUTION`] and only while the resolution divides evenly.
pub fn effective_tile_scales(
    set: &cadmium_document::TextureSet,
) -> std::collections::BTreeMap<u32, u8> {
    // (The shorter side is what becomes too small.)
    let [w, h] = set.resolution;
    let whole = |k: u8| w.is_multiple_of(1 << k) && h.is_multiple_of(1 << k);
    set.tile_scales
        .iter()
        .filter_map(|(&tile, &k)| {
            let mut k = k.min(cadmium_document::MAX_TILE_HALVINGS);
            while k > 0 && (!whole(k) || w.min(h) >> k < MIN_TILE_RESOLUTION) {
                k -= 1;
            }
            (k > 0).then_some((tile, k))
        })
        .collect()
}

/// Resolutions (per UDIM tile) within `budget` texels in all: from `start`, the Texture Set
/// with the most texels (`texels(set, resolution)`; the first of equals) is halved until the
/// total fits or every set is at 256.
pub fn fit_texel_budget(
    start: &[u32],
    texels: impl Fn(usize, u32) -> u64,
    budget: u64,
) -> Vec<u32> {
    let mut res = start.to_vec();
    loop {
        let total: u64 = (0..res.len()).map(|i| texels(i, res[i])).sum();
        let largest = (0..res.len())
            .filter(|&i| res[i] > 256)
            .max_by_key(|&i| (texels(i, res[i]), std::cmp::Reverse(i)));
        match largest {
            Some(i) if total > budget => res[i] /= 2,
            _ => return res,
        }
    }
}

/// The resolutions a UDIM tile of a Texture Set at `full` may use: `full` and its halvings.
pub fn tile_sizes(full: [u32; 2]) -> Vec<[u32; 2]> {
    (0..=u32::from(cadmium_document::MAX_TILE_HALVINGS))
        .take_while(|&k| {
            let whole = full.iter().all(|r| r.is_multiple_of(1 << k));
            k == 0 || whole && full[0].min(full[1]) >> k >= MIN_TILE_RESOLUTION
        })
        .map(|k| full.map(|r| r >> k))
        .collect()
}

/// Whether a texture may be this large.
pub fn within_limits([w, h]: [u32; 2]) -> bool {
    w <= MAX_TEXTURE_SIDE
        && h <= MAX_TEXTURE_SIDE
        && u64::from(w) * u64::from(h) <= MAX_TEXTURE_TEXELS
}

/// Whether a Texture Set may have this resolution chosen for it: powers of two, up to 64 times as
/// long as the other, at least 64 along the shorter side (or square).
pub fn shapes([w, h]: [u32; 2]) -> bool {
    w.is_power_of_two() && h.is_power_of_two() && (w == h || w.min(h) >= MIN_TILE_RESOLUTION)
}

/// "2048^2", or "2048x1024".
pub fn size_text([w, h]: [u32; 2]) -> String {
    if w == h {
        format!("{w}\u{b2}")
    } else {
        format!("{w} \u{d7} {h}")
    }
}

/// How high tiles of this resolution are, in their widths.
pub fn shape_of([w, h]: [u32; 2]) -> f32 {
    h.max(1) as f32 / w.max(1) as f32
}

/// Largest texture side a Texture Set may have (all UDIM tiles together).
pub const MAX_TEXTURE_SIDE: u32 = 16384;
/// Largest number of texels a Texture Set may have (all UDIM tiles together): two 8K textures.
pub const MAX_TEXTURE_TEXELS: u64 = 2 * 8192 * 8192;
/// Most texels all Texture Sets of a new import start with together: eight 2048^2 textures
/// (about 1.4 GB of GPU memory and 0.7 GB of RAM). A mesh with many materials or UDIM tiles
/// starts at lower resolutions, raised per Texture Set when wanted.
pub const IMPORT_TEXEL_BUDGET: u64 = 8 * 2048 * 2048;

#[derive(Debug)]
pub struct Workspace {
    /// The mesh, with the UVs it is painted by.
    pub scene: Scene,
    /// The mesh as its file has it, when the project has UVs of its own ([`crate::uvs`]).
    pub(crate) file_scene: Option<std::sync::Arc<Scene>>,
    /// The mesh maps were dropped with the UVs they were of: they are to be baked again.
    pub(crate) bake_again: bool,
    /// Shared so background bakes can read the mesh while the workspace stays usable.
    pub surface: std::sync::Arc<SurfaceMesh>,
    pub bvh: std::sync::Arc<Bvh>,
    pub diagnostics: Vec<Diagnostic>,
    /// What opening changed for the user to know (resolutions lowered to fit), shown once.
    pub notices: Vec<String>,
    pub project: Project,
    pub project_path: Option<PathBuf>,
    pub history: History,
    /// One per Texture Set, in `project.texture_sets` order.
    pub evaluators: Vec<SetEvaluator>,
    /// Texture Set slot for each scene material slot.
    pub material_to_set: Vec<Option<usize>>,
    pub active_set: usize,
    pub active_layer: Option<LayerId>,
    /// Selected effect in the active layer's mask (a paint effect receives brush strokes).
    pub active_effect: Option<LayerId>,
    /// Unsaved changes.
    pub modified: bool,
    /// What the project hides ([`crate::parts`]), in the mesh's numbers, and what it was looked up
    /// for.
    pub(crate) hidden: Option<cadmium_painting::HiddenParts>,
    pub(crate) hidden_for: Option<crate::parts::HiddenFor>,
    /// While a layer limited to parts of the model is painted, the other parts are hidden.
    pub focus_parts: bool,
    /// Texture Sets with linked copies as they are put together (see [`Workspace::stack`]).
    pub(crate) linked: Vec<Option<std::sync::Arc<cadmium_document::TextureSet>>>,
    /// Layers selected besides the active one, and which that was
    /// ([`Workspace::selected_layers`]).
    pub(crate) also_selected: (Option<LayerId>, Vec<LayerId>),
    /// The layers shown alone, and in which Texture Set. A way to look, not part of the project.
    pub(crate) solo: Option<(usize, Vec<LayerId>)>,
    /// The text being changed: changes that follow each other are one undo step.
    pub(crate) typing: Option<crate::decals::TextIn>,
    /// First flattened triangle index of each scene object (for object-local triangle ids).
    object_tri_offsets: Vec<u32>,
    /// Project object index for each scene object.
    scene_to_project_object: Vec<u32>,
    live: Option<LiveStroke>,
    /// Paint on the GPU: live strokes become [`GpuStrokeOp`]s and rasters live on the GPU.
    gpu_painting: bool,
    gpu_ops: Vec<GpuStrokeOp>,
    /// Brush alphas: built-ins plus the project's imported images (decoded).
    pub(crate) alphas: std::sync::Arc<AlphaLibrary>,
    /// Projection and stencil images: the project's image resources (decoded).
    images: std::sync::Arc<ImageLibrary>,
    /// Counts how often they were built anew.
    pub(crate) images_changes: u64,
    /// Resources the alpha and image libraries were built from.
    alpha_ids: Vec<ResourceId>,
    /// Polygon-fill adjacency, built on first use.
    fill_topology: std::sync::OnceLock<FillTopology>,
    /// Per Texture Set: the UV-space triangle lookup for the 2D view, built on first use.
    uv_grids: Vec<std::sync::OnceLock<crate::tools::UvGrid>>,
    /// Regions of Texture Sets to recomposite (on the GPU) since the last
    /// [`Workspace::take_pending`].
    pending: Vec<(usize, DirtyRect)>,
    /// The image of the quick mask last made for strokes to carry, with what it was made of
    /// (see [`Workspace::quick_mask_image`]).
    pub(crate) quick_snapshot: Option<(u64, ResourceId)>,
    /// Texture Sets whose GPU maps must be (re)allocated before uploading.
    pub realloc: Vec<usize>,
    /// The tiled materials of the Texture Sets that were composited, in the order of their weights.
    pub tiled: std::collections::BTreeMap<usize, Vec<cadmium_compositor::tiles::Tiled>>,
    /// Texture Sets whose weights are not worked out, for want of a compiled shader.
    pub(crate) unweighed: std::collections::BTreeSet<usize>,
    /// The surface's UVs moved (a UDIM tile changed size): the renderer's mesh must be uploaded
    /// again. See [`Workspace::take_surface_changed`].
    surface_changed: bool,
    /// Incremented on every change to layer content or the stack (drives thumbnail refresh).
    pub revision: u64,
    /// Per Texture Set: the stored bake whose maps its evaluator holds.
    installed_bakes: Vec<Option<cadmium_document::SharedBake>>,
    /// The mesh's source files, embedded in the project when saving (none for demo meshes).
    mesh_files: Option<std::sync::Arc<cadmium_project_io::MeshFiles>>,
    /// High-poly and cage meshes carried in the project (by the path the bake settings store),
    /// for Texture Sets that embed their bake sources; see [`Workspace::refresh_bake_sources`].
    bake_sources: BakeSources,
    /// Size and modification time of each bake source file when it was last read.
    bake_source_stamps: std::collections::HashMap<String, (u64, Option<std::time::SystemTime>)>,
}

/// Embedded bake sources by stored path.
pub type BakeSources =
    std::collections::BTreeMap<String, std::sync::Arc<cadmium_project_io::MeshFiles>>;

/// A file's unit, if a model can have it.
fn sound_unit(metres: Option<f64>) -> Option<f64> {
    let (lo, hi) = cadmium_document::UNIT_RANGE;
    metres.filter(|m| (lo..=hi).contains(m))
}

/// The first `most` of `items` in a sentence, and how many more there are: "A, B and 12
/// more". (A message that names every Texture Set of a large model is not read.)
pub fn some_of(items: &[String], most: usize) -> String {
    if items.len() <= most {
        return items.join(", ");
    }
    format!(
        "{} and {} more",
        items[..most].join(", "),
        items.len() - most
    )
}

impl Workspace {
    /// Starts a new project from a mesh file or `fixture:<name>` (CPU rasters).
    pub fn new_project(mesh: &str, resolution: u32) -> Result<Workspace, String> {
        Self::new_project_for(mesh, resolution, false)
    }

    /// Opens a project file (CPU rasters).
    pub fn open_project(path: &Path) -> Result<(Workspace, Vec<String>), String> {
        Self::open_project_for(path, false)
    }

    /// Like [`Workspace::new_project`]; with `gpu_painting`, strokes are rasterized on the GPU
    /// only (see [`Workspace::use_gpu_painting`]), so nothing is replayed on the CPU.
    pub fn new_project_for(
        mesh: &str,
        resolution: u32,
        gpu_painting: bool,
    ) -> Result<Workspace, String> {
        match Self::new_project_with(mesh, resolution, gpu_painting, UvTiles::FoldIfTiled)? {
            NewProject::Opened(ws) => Ok(*ws),
            NewProject::AskUvs(_) => Err("the mesh's UV layout needs a choice".into()),
        }
    }

    /// Like [`Workspace::new_project_for`], with a say in how UVs outside the 0-1 square are
    /// read.
    pub fn new_project_with(
        mesh: &str,
        resolution: u32,
        gpu_painting: bool,
        uvs: UvTiles,
    ) -> Result<NewProject, String> {
        let (mut scene, sha256) = load_scene(Path::new(mesh))?;
        let stats = scene.uv_tiles(0);
        let fold = match uvs {
            UvTiles::Fold => true,
            UvTiles::Udim => false,
            UvTiles::FoldIfTiled => stats.looks_tiled(),
            UvTiles::Ask if stats.looks_tiled() => return Ok(NewProject::AskUvs(stats)),
            UvTiles::Ask => false,
        };
        let folded = fold && scene.fold_uvs(0, true) > 0;
        let mesh_files = read_mesh_files(Path::new(mesh))?;
        let project = Project::new(
            MeshSource {
                path: mesh.into(),
                sha256,
                uv_set: 0,
                embed: true,
                fold_uvs: folded,
                cut_uvs: folded,
            },
            scene.objects.iter().map(|o| o.path.clone()),
            scene
                .materials
                .iter()
                .filter(|m| is_material_used(&scene, &m.name))
                .map(|m| m.name.clone()),
            [resolution, resolution],
        );
        let mut project = project;
        project.unit = sound_unit(scene.unit).unwrap_or(1.0);
        let mut ws = Self::from_parts(scene, project, None, gpu_painting)?;
        ws.mesh_files = mesh_files.map(std::sync::Arc::new);
        ws.take_over_cameras();
        if folded {
            ws.notices.push(format!(
                "UVs outside the 0\u{2013}1 square ({} of {} triangles) were folded into it.",
                stats.outside_square, stats.triangles
            ));
        }
        Ok(NewProject::Opened(Box::new(ws)))
    }

    /// Like [`Workspace::open_project`], optionally in GPU painting mode.
    pub fn open_project_for(
        path: &Path,
        gpu_painting: bool,
    ) -> Result<(Workspace, Vec<String>), String> {
        Self::open_package(path, path, gpu_painting)
    }

    /// Opens the project stored at `file`, resolving its relative mesh path against `home`
    /// (the project's own location; they differ for recovered autosaves).
    ///
    /// The mesh comes from its source file when that is unchanged. When the source is missing or
    /// changed and the project carries an embedded copy, the copy is used, so the strokes land
    /// on the geometry they were painted on.
    pub fn open_package(
        file: &Path,
        home: &Path,
        gpu_painting: bool,
    ) -> Result<(Workspace, Vec<String>), String> {
        let loaded = cadmium_project_io::load(file).map_err(|e| e.to_string())?;
        let mut project = loaded.project;
        // Images of quick masks that no stroke carries any more (strokes undone before the
        // project was saved leave them behind): nothing can be redone here that needs them.
        let unused: Vec<ResourceId> = project
            .resources
            .iter()
            .filter(|r| {
                r.name == crate::quick_mask::QUICK_MASK_IMAGE && !project.resource_in_use(r.id)
            })
            .map(|r| r.id)
            .collect();
        project.resources.retain(|r| !unused.contains(&r.id));
        let mut warnings = Vec::new();
        let stored = project.mesh.path.clone();
        let fixture = stored.to_string_lossy().starts_with(FIXTURE_PREFIX);
        let mut source = if fixture {
            stored.clone()
        } else {
            cadmium_project_io::resolve_relative(home, &stored)
        };
        // A project and its mesh that were moved together are still beside each other.
        if !fixture && !source.is_file() {
            let beside = source
                .file_name()
                .and_then(|name| Some(home.parent()?.join(name)))
                .filter(|p| p.is_file());
            if let Some(beside) = beside {
                project.mesh.path.clone_from(&beside);
                source = beside;
            }
        }
        let source_hash = (!fixture)
            .then(|| cadmium_project_io::hash_file(&source).ok())
            .flatten();
        let unchanged = fixture
            || source_hash
                .as_deref()
                .is_some_and(|h| project.mesh.sha256.is_empty() || h == project.mesh.sha256);
        let (scene, mesh_files) = match (unchanged, loaded.mesh) {
            (true, embedded) => {
                let (scene, _) = load_scene_for(&source, &project)?;
                let files = match embedded {
                    Some(f) => Some(f),
                    None => read_mesh_files(&source)?,
                };
                (scene, files)
            }
            (false, Some(files)) => {
                let main = extract_mesh(&files)?;
                let (scene, _) = load_scene_for(&main, &project)?;
                warnings.push(if source_hash.is_some() {
                    format!(
                        "{} has changed on disk. Using the copy stored in the project.",
                        source.display()
                    )
                } else {
                    format!(
                        "{} was not found. Using the copy stored in the project.",
                        source.display()
                    )
                });
                (scene, Some(files))
            }
            (false, None) => {
                let (scene, _) = load_scene_for(&source, &project).map_err(|e| {
                    if source.is_file() {
                        return e;
                    }
                    format!(
                        "The project's mesh, {}, was not found. Put {} beside the project file to open it.",
                        source.display(),
                        source.file_name().unwrap_or_default().to_string_lossy()
                    )
                })?;
                warnings.push(format!(
                    "{} has changed on disk. Strokes are re-applied by 3D position.",
                    source.display()
                ));
                (scene, read_mesh_files(&source)?)
            }
        };
        let mut ws = Self::from_parts(scene, project, Some(home.to_owned()), gpu_painting)?;
        if loaded.schema < 18 {
            ws.relief_per_tile();
        }
        ws.mesh_files = mesh_files.map(std::sync::Arc::new);
        ws.bake_sources = loaded.bake_sources;
        Ok((ws, warnings))
    }

    /// Before schema 18 relief from height counted per texture, which is several tiles across for a
    /// UDIM Texture Set: what was set then is made to come to the same per tile.
    fn relief_per_tile(&mut self) {
        use cadmium_document::{FilterKind, MAX_FILTER_STRENGTH};
        fn filters(layers: &mut [Layer], by: f32) {
            for l in layers {
                match &mut l.content {
                    LayerContent::Group { children } => filters(children, by),
                    LayerContent::Filter { filter } => match &mut filter.kind {
                        FilterKind::HeightToNormal { strength } => {
                            *strength = (*strength * by).min(MAX_FILTER_STRENGTH);
                        }
                        FilterKind::NormalToHeight { strength, .. } => *strength /= by,
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
        let mut changed = false;
        for i in 0..self.project.texture_sets.len() {
            let across = self.udim_layout(i).map(|l| (l.columns * l.rows) as f32);
            let by = across.unwrap_or(1.0).sqrt();
            if by > 1.0 {
                let set = &mut self.project.texture_sets[i];
                set.height_scale = (set.height_scale * by).min(cadmium_document::MAX_HEIGHT_SCALE);
                filters(&mut set.layers, by);
                changed = true;
            }
        }
        if changed {
            self.refresh(Affected::Stacks);
        }
    }

    /// This project on the mesh `mesh`: a revised version of its own, usually. Texture Sets
    /// stay with their materials (by name), with their layers, masks and settings; strokes are
    /// applied again where they lie in space, so paint stays where the surface still is. A
    /// material that is new gets a Texture Set; one that is gone keeps its Texture Set, which
    /// shows on nothing until a mesh has the material again. Baked mesh maps were of the old
    /// mesh and are dropped (the bake settings and high-poly sources stay: bake again). The
    /// new workspace has no undo history: what replaced the mesh is said in its notices.
    pub fn with_mesh(&self, mesh: &Path) -> Result<Workspace, String> {
        let (mut scene, sha256) = load_scene(mesh)?;
        if self.project.mesh.fold_uvs {
            scene.fold_uvs(self.project.mesh.uv_set as usize, true);
        }
        let mesh_files = read_mesh_files(mesh)?;
        let mut project = self.project.clone();
        // (Strokes find their place on the new mesh by where they are: from here on it is cut, too.)
        project.mesh.cut_uvs = project.mesh.fold_uvs;
        // Seams are along triangles: they stay on objects that have the same ones.
        let marked = project.seams.len();
        project.seams.retain(|s| {
            let of = |scene: &Scene| {
                let object = scene.objects.iter().find(|o| o.path == s.object);
                object.map(|o| (o.triangles.len(), o.triangle_face.clone()))
            };
            of(&scene).is_some_and(|new| of(self.file_scene()) == Some(new))
        });
        let unmarked = marked - project.seams.len();
        // (A unit that was set by hand stays, unless the file is in other units than the old one.)
        if let Some(unit) = sound_unit(scene.unit).filter(|_| scene.unit != self.scene.unit) {
            project.unit = unit;
        }
        project.mesh.path = mesh.into();
        project.mesh.sha256 = sha256;
        project.objects = scene
            .objects
            .iter()
            .map(|o| cadmium_document::ObjectRecord {
                path: o.path.clone(),
            })
            .collect();
        let used: Vec<String> = scene
            .materials
            .iter()
            .filter(|m| is_material_used(&scene, &m.name))
            .map(|m| m.name.clone())
            .collect();
        // New materials: a Texture Set each, at the resolution the others have.
        let resolution = project
            .texture_sets
            .iter()
            .map(|t| t.resolution)
            .max()
            .unwrap_or([2048, 2048]);
        let gone: Vec<String> = project
            .texture_sets
            .iter()
            .filter(|t| !used.contains(&t.material))
            .map(|t| t.material.clone())
            .collect();
        // (Another model altogether is a new project, not this one's mesh.)
        if gone.len() == project.texture_sets.len() {
            return Err(format!(
                "none of this project's materials ({}) is in that mesh (it has: {})",
                some_of(&gone, 4),
                some_of(&used, 4)
            ));
        }
        let mut added = Vec::new();
        for name in &used {
            if !project.texture_sets.iter().any(|t| &t.material == name) {
                project.add_texture_set(name.clone(), resolution);
                added.push(name.clone());
            }
        }
        let rebake = project.texture_sets.iter().any(|t| t.baked.is_some());
        for set in &mut project.texture_sets {
            set.baked = None;
        }
        // (Compared as the files have them: UVs made for a mesh split its vertices.)
        let (laid, notices) = crate::uvs::prepare(scene.clone(), &mut project)?;
        let (surface, bvh) = surface_of(&laid.scene, project.mesh.uv_set as usize)?;
        drop(laid);
        let moved = reanchor_strokes(
            &mut project,
            &self.project,
            self.file_scene(),
            &scene,
            (surface, bvh),
        )?;
        let mut ws = Self::from_parts_as(
            scene,
            project,
            self.project_path.clone(),
            self.gpu_painting,
            false,
        )?;
        ws.mesh_files = mesh_files.map(std::sync::Arc::new);
        ws.bake_sources = self.bake_sources.clone();
        ws.modified = true;
        ws.active_set = self.active_set.min(ws.project.texture_sets.len() - 1);
        ws.notices.extend(notices);
        ws.keep_real_sizes();
        if unmarked > 0 {
            ws.notices.push(format!(
                "Seams marked on {} were dropped: the new mesh has other triangles there.",
                crate::words::counted(unmarked, "object")
            ));
        }
        if !added.is_empty() {
            ws.notices.push(format!(
                "The new mesh has {}, each with a Texture Set of its own now: {}.",
                crate::words::counted(added.len(), "new material"),
                some_of(&added, 4)
            ));
        }
        if !gone.is_empty() {
            ws.notices.push(format!(
                "The new mesh has no material named {}: {} kept, and will show again on a mesh that has {}.",
                some_of(&gone, 4),
                if gone.len() == 1 { "its Texture Set is" } else { "their Texture Sets are" },
                if gone.len() == 1 { "it" } else { "them" }
            ));
        }
        if rebake {
            ws.notices
                .push("Baked mesh maps of the old mesh were dropped. Bake again.".into());
        }
        if moved.left > 0 {
            ws.notices.push(format!(
                "{} of {} stroke points found no surface near them on the new mesh and stay where they were.",
                moved.left,
                moved.left + moved.exact + moved.nearest
            ));
        }
        Ok(ws)
    }

    /// The mesh files written into the project: `None` when embedding is off (or for demo
    /// meshes, which are built in).
    pub fn embedded_mesh(&self) -> Option<&cadmium_project_io::MeshFiles> {
        self.mesh_files
            .as_deref()
            .filter(|_| self.project.mesh.embed)
    }

    /// Everything an autosave needs, detached from the workspace (cheap to clone: the meshes
    /// are shared).
    pub fn snapshot(
        &self,
    ) -> (
        Project,
        Option<std::sync::Arc<cadmium_project_io::MeshFiles>>,
        BakeSources,
    ) {
        (
            self.project.clone(),
            self.mesh_files.clone().filter(|_| self.project.mesh.embed),
            self.bake_sources.clone(),
        )
    }

    /// Brings the embedded bake sources in line with the bake settings: every high poly and
    /// cage of a Texture Set that embeds its sources is read from its file (again when the file
    /// changed), or kept from the project when the file is gone; others are dropped. Returns
    /// warnings for sources that can be neither read nor kept.
    pub fn refresh_bake_sources(&mut self) -> Vec<String> {
        let mut wanted: Vec<String> = Vec::new();
        for set in &self.project.texture_sets {
            let b = &set.bake;
            if b.embed_sources {
                wanted.extend(b.high_poly.iter().cloned());
                wanted.extend(b.cage.iter().cloned());
            }
        }
        wanted.retain(|p| !p.starts_with(FIXTURE_PREFIX));
        wanted.sort();
        wanted.dedup();
        let mut warnings = Vec::new();
        for stored in &wanted {
            let path = resolve_source(self.project_path.as_deref(), stored);
            let stamp = std::fs::metadata(&path)
                .ok()
                .map(|m| (m.len(), m.modified().ok()));
            match stamp {
                Some(stamp)
                    if self.bake_source_stamps.get(stored) == Some(&stamp)
                        && self.bake_sources.contains_key(stored) => {}
                Some(stamp) => match read_mesh_files(&path) {
                    Ok(Some(files)) => {
                        self.bake_sources
                            .insert(stored.clone(), std::sync::Arc::new(files));
                        self.bake_source_stamps.insert(stored.clone(), stamp);
                    }
                    Ok(None) => {}
                    Err(e) => warnings.push(e),
                },
                None if self.bake_sources.contains_key(stored) => {}
                None => warnings.push(format!(
                    "{} was not found and is not saved in the project.",
                    path.display()
                )),
            }
        }
        self.bake_sources.retain(|k, _| wanted.contains(k));
        self.bake_source_stamps.retain(|k, _| wanted.contains(k));
        warnings
    }

    pub(crate) fn from_parts(
        scene: Scene,
        project: Project,
        project_path: Option<PathBuf>,
        gpu_painting: bool,
    ) -> Result<Workspace, String> {
        // A project that was never saved is a new import: its Texture Sets may still start
        // lower than asked.
        let fresh = project_path.is_none();
        Self::from_parts_as(scene, project, project_path, gpu_painting, fresh)
    }

    /// [`Workspace::from_parts`]. `fresh`: nothing is painted yet, so Texture Sets that do not
    /// fit (the budget a new project starts within, the memory there is) start at a lower
    /// resolution; otherwise they keep theirs, and one there is no memory for is an error.
    fn from_parts_as(
        scene: Scene,
        mut project: Project,
        project_path: Option<PathBuf>,
        gpu_painting: bool,
        fresh: bool,
    ) -> Result<Workspace, String> {
        let (laid, mut notices) = crate::uvs::prepare(scene, &mut project)?;
        let (scene, file_scene) = (laid.scene, laid.file);
        let diagnostics = validate(&scene);
        if let Some(d) = diagnostics.iter().find(|d| d.severity == Severity::Error) {
            return Err(d.message.clone());
        }
        let mut surface = SurfaceMesh::from_scene(&scene, project.mesh.uv_set as usize)
            .map_err(|e| e.to_string())?;
        // UDIM tiles painted smaller change the atlas layout.
        for set in &project.texture_sets {
            if let Some(m) = scene.materials.iter().position(|m| m.name == set.material) {
                surface.set_tile_scales(m as u32, &effective_tile_scales(set));
            }
        }
        // Texture Sets of a new import that start lower than asked: to fit the budget a new
        // project starts within, and for want of memory to build them. Each is said once, for
        // all the sets it happened to (a mesh may have dozens).
        let mut over_budget: Vec<usize> = Vec::new();
        let mut short_of_memory: Vec<usize> = Vec::new();
        // A UDIM Texture Set's tiles share one texture: keep it within the size limits.
        for set in &mut project.texture_sets {
            let Some(layout) = scene
                .materials
                .iter()
                .position(|m| m.name == set.material)
                .and_then(|m| surface.udim_layout(m as u32))
            else {
                continue;
            };
            let mut res = set.resolution;
            while res[0].max(res[1]) > 256 && !within_limits(layout.texture_size(res)) {
                res = res.map(|r| (r / 2).max(1));
            }
            if res != set.resolution {
                notices.push(format!(
                    "{}: {} UDIM tiles at {} would exceed the texture limits; using {} per tile.",
                    set.material,
                    layout.tiles.len(),
                    size_text(set.resolution),
                    size_text(res)
                ));
                set.resolution = res;
            }
        }
        // A new import starts within IMPORT_TEXEL_BUDGET: the largest Texture Sets are halved
        // until all of them fit (an opened project keeps the resolutions it was saved with).
        if fresh {
            let layouts: Vec<Option<&cadmium_mesh::UdimLayout>> = project
                .texture_sets
                .iter()
                .map(|set| {
                    scene
                        .materials
                        .iter()
                        .position(|m| m.name == set.material)
                        .and_then(|m| surface.udim_layout(m as u32))
                })
                .collect();
            let texels = |i: usize, r: u32| -> u64 {
                let [w, h] = layouts[i]
                    .as_ref()
                    .map_or([r, r], |l| l.texture_size([r, r]));
                u64::from(w) * u64::from(h)
            };
            let start: Vec<u32> = project
                .texture_sets
                .iter()
                .map(|s| s.resolution[0])
                .collect();
            let res = fit_texel_budget(&start, texels, IMPORT_TEXEL_BUDGET);
            for (i, &r) in res.iter().enumerate() {
                if r != start[i] {
                    project.texture_sets[i].resolution = [r, r];
                    over_budget.push(i);
                }
            }
        }
        let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
            .map(|t| surface.triangle_positions(t))
            .collect();
        let bvh = Bvh::build(&tris);

        let material_to_set: Vec<Option<usize>> = scene
            .materials
            .iter()
            .map(|m| {
                project
                    .texture_sets
                    .iter()
                    .position(|s| s.material == m.name)
            })
            .collect();
        let (alphas, alpha_warnings) = build_alpha_library(&project);
        let alphas = std::sync::Arc::new(alphas);
        let (images, image_warnings) = build_image_library(&project, &ImageLibrary::default());
        let images = std::sync::Arc::new(images);
        for w in alpha_warnings.into_iter().chain(image_warnings) {
            log::warn!("{w}");
        }
        let alpha_ids: Vec<ResourceId> = project.resources.iter().map(|r| r.id).collect();
        let object_paths: Vec<String> = scene.objects.iter().map(|o| o.path.clone()).collect();
        let object_paths = std::sync::Arc::new(object_paths);
        let mut linked = Vec::new();
        let mut evaluators = Vec::new();
        for i in 0..project.texture_sets.len() {
            // A Texture Set whose material vanished keeps its data but cannot be evaluated.
            let material = scene
                .materials
                .iter()
                .position(|m| m.name == project.texture_sets[i].material)
                .map(|i| i as u32)
                .unwrap_or(u32::MAX);
            // Is there memory to build it? Running out while building ends the process
            // without a word, so it is asked first: a new import starts lower, an opened
            // project (whose paint is at the resolution it was saved with) says why it cannot
            // be opened.
            let asked = project.texture_sets[i].resolution;
            loop {
                let set = &project.texture_sets[i];
                let [w, h] = surface.texture_size(material, set.resolution);
                let need = crate::memory::set_bytes(u64::from(w) * u64::from(h));
                if material == u32::MAX || crate::memory::available(need) {
                    break;
                }
                if fresh && set.resolution[0] > 256 {
                    project.texture_sets[i].resolution = set.resolution.map(|r| r / 2);
                } else {
                    return Err(format!(
                        "Not enough memory for the Texture Set \u{201c}{}\u{201d} at {}: about {} needed. Close other applications and try again.",
                        set.material,
                        size_text(set.resolution),
                        crate::memory::size_label(need)
                    ));
                }
            }
            if project.texture_sets[i].resolution != asked {
                short_of_memory.push(i);
            }
            linked.push(project.resolved(i).map(std::sync::Arc::new));
            let set = stack_of(&linked, &project, i);
            let mut ev = SetEvaluator::new(&surface, set, material);
            ev.set_objects(object_paths.clone());
            ev.set_alphas(alphas.clone());
            ev.set_images(images.clone());
            if gpu_painting {
                ev.use_gpu_rasters();
            }
            ev.sync(&surface, &bvh, set);
            evaluators.push(ev);
        }
        let named = |sets: &[usize]| {
            let names: Vec<String> = sets
                .iter()
                .map(|&i| {
                    let set = &project.texture_sets[i];
                    format!("{} {}", set.material, size_text(set.resolution))
                })
                .collect();
            some_of(&names, 4)
        };
        over_budget.retain(|i| !short_of_memory.contains(i));
        if !over_budget.is_empty() {
            notices.push(format!(
                "To save memory, Texture Sets start at lower resolutions: {}. Raise them in Texture Sets.",
                named(&over_budget)
            ));
        }
        if !short_of_memory.is_empty() {
            notices.push(format!(
                "Not enough memory for the full resolution. Texture Sets start lower: {}.",
                named(&short_of_memory)
            ));
        }
        let mut object_tri_offsets = Vec::with_capacity(scene.objects.len());
        let mut acc = 0u32;
        for o in &scene.objects {
            object_tri_offsets.push(acc);
            acc += o.triangles.len() as u32;
        }
        let scene_to_project_object = scene
            .objects
            .iter()
            .map(|o| {
                project
                    .objects
                    .iter()
                    .position(|p| p.path == o.path)
                    .map(|i| i as u32)
                    .unwrap_or(u32::MAX)
            })
            .collect();
        let active_layer = project
            .texture_sets
            .first()
            .and_then(|s| s.layers.last())
            .map(|l| l.id);
        let realloc = (0..project.texture_sets.len()).collect();
        let pending = (0..project.texture_sets.len())
            .map(|i| (i, full_rect(&evaluators[i])))
            .collect();
        let uv_grids = (0..project.texture_sets.len())
            .map(|_| std::sync::OnceLock::new())
            .collect();
        let n_sets = project.texture_sets.len();
        let mut ws = Workspace {
            scene,
            file_scene,
            bake_again: false,
            surface: std::sync::Arc::new(surface),
            bvh: std::sync::Arc::new(bvh),
            diagnostics,
            notices,
            project,
            project_path,
            history: History::default(),
            evaluators,
            material_to_set,
            active_set: 0,
            active_layer,
            active_effect: None,
            modified: false,
            hidden: None,
            hidden_for: None,
            focus_parts: true,
            linked,
            also_selected: (None, Vec::new()),
            solo: None,
            typing: None,
            object_tri_offsets,
            scene_to_project_object,
            live: None,
            pending,
            quick_snapshot: None,
            realloc,
            tiled: Default::default(),
            unweighed: Default::default(),
            images_changes: 0,
            surface_changed: false,
            gpu_painting,
            gpu_ops: Vec::new(),
            alphas,
            images,
            alpha_ids,
            fill_topology: std::sync::OnceLock::new(),
            uv_grids,
            revision: 0,
            installed_bakes: vec![None; n_sets],
            mesh_files: None,
            bake_sources: Default::default(),
            bake_source_stamps: Default::default(),
        };
        ws.sync_baked();
        ws.update_hidden();
        Ok(ws)
    }

    /// The project's number for an object of the scene.
    pub(crate) fn project_object(&self, object: usize) -> Option<usize> {
        let k = self.scene_to_project_object.get(object)?;
        Some(*k as usize)
    }

    pub fn save(&mut self, path: Option<&Path>) -> Result<PathBuf, String> {
        let path = match (path, &self.project_path) {
            (Some(p), _) => p.to_owned(),
            (None, Some(p)) => p.clone(),
            (None, None) => return Err("Choose a file name to save the project.".into()),
        };
        // (Relative bake-source paths resolve against where the project was until now.)
        for w in self.refresh_bake_sources() {
            log::warn!("{w}");
        }
        cadmium_project_io::save_with(
            &self.project,
            self.embedded_mesh(),
            &self.bake_sources,
            &path,
        )
        .map_err(|e| e.to_string())?;
        self.project_path = Some(path.clone());
        self.modified = false;
        Ok(path)
    }

    /// Exports every Texture Set, compositing on the CPU (headless use and tests).
    pub fn export(&self, out_dir: &Path) -> Result<Vec<PathBuf>, String> {
        self.export_with(out_dir, &mut |set, c| {
            Some(self.evaluators[set].composite(self.stack(set), c))
        })
    }

    /// Exports every Texture Set with channel images from `images(set, channel)` (for example
    /// read back from the GPU compositor).
    pub fn export_with(
        &self,
        out_dir: &Path,
        images: &mut dyn FnMut(usize, Channel) -> Option<Vec<glam::Vec4>>,
    ) -> Result<Vec<PathBuf>, String> {
        let name = self.export_name();
        let mut files = Vec::new();
        for (i, (set, ev)) in self
            .project
            .texture_sets
            .iter()
            .zip(&self.evaluators)
            .enumerate()
        {
            files.extend(
                cadmium_export::export_channels(
                    ev.map(),
                    &mut |c| images(i, c),
                    set,
                    &name,
                    out_dir,
                    &Default::default(),
                )
                .map_err(|e| e.to_string())?,
            );
        }
        Ok(files)
    }

    /// Lays Texture Set `set`'s UDIM tiles out for its tile sizes. When that moves the surface's
    /// UVs, the surface is replaced and its UV-derived caches are dropped; the renderer must
    /// then take the new mesh ([`Workspace::take_surface_changed`]).
    fn apply_tile_scales(&mut self, set: usize) {
        let Some(material) = self.evaluators.get(set).map(|e| e.material) else {
            return;
        };
        let scales = effective_tile_scales(&self.project.texture_sets[set]);
        let Some(current) = self.surface.udim_layout(material) else {
            return;
        };
        if cadmium_mesh::UdimLayout::with_scales(current.tiles.clone(), &scales) == *current {
            return;
        }
        let mut surface = (*self.surface).clone();
        surface.set_tile_scales(material, &scales);
        self.replace_surface(surface);
    }

    /// This mesh with other UVs: what was found by those it had is dropped.
    pub(crate) fn replace_surface(&mut self, surface: SurfaceMesh) {
        self.surface = std::sync::Arc::new(surface);
        self.surface_changed = true;
        self.uv_grids
            .iter_mut()
            .for_each(|g| *g = std::sync::OnceLock::new());
        self.fill_topology = std::sync::OnceLock::new();
    }

    /// The baked maps Texture Set `set` shows are to be looked up again.
    pub(crate) fn forget_bake(&mut self, set: usize) {
        self.installed_bakes[set] = None;
    }

    /// Whether the surface's UVs changed since the last call (the renderer's mesh is stale).
    pub fn take_surface_changed(&mut self) -> bool {
        std::mem::take(&mut self.surface_changed)
    }

    /// The resolution UDIM tile `tile` of Texture Set `set` is painted at.
    pub fn tile_resolution(&self, set: usize, tile: u32) -> [u32; 2] {
        let s = &self.project.texture_sets[set];
        let halvings = effective_tile_scales(s).get(&tile).copied().unwrap_or(0);
        s.resolution.map(|r| r >> halvings)
    }

    /// How high the tiles of the Texture Set of each material are, in their widths.
    pub fn tile_shapes(&self) -> std::collections::BTreeMap<u32, f32> {
        self.evaluators
            .iter()
            .zip(&self.project.texture_sets)
            .map(|(e, s)| (e.material, shape_of(s.resolution)))
            .collect()
    }

    /// How many times as wide as high the texture of Texture Set `set` is (its whole UDIM atlas):
    /// the proportions of the 2D view.
    pub fn texture_aspect(&self, set: usize) -> f32 {
        let map = self.evaluators[set].map();
        map.width().max(1) as f32 / map.height().max(1) as f32
    }

    /// The texture size of Texture Set `set` at `resolution` per tile (its UDIM atlas, or the
    /// resolution itself).
    pub fn texture_size(&self, set: usize, resolution: [u32; 2]) -> [u32; 2] {
        self.udim_layout(set)
            .map_or(resolution, |l| l.texture_size(resolution))
    }

    /// Whether Texture Set `set` can be painted at `resolution` per tile: its whole texture
    /// (all UDIM tiles together) must stay within [`MAX_TEXTURE_SIDE`] per side and
    /// [`MAX_TEXTURE_TEXELS`].
    pub fn resolution_fits(&self, set: usize, resolution: [u32; 2]) -> bool {
        within_limits(self.texture_size(set, resolution))
    }

    /// "2048^2", "2048x1024", or "2048^2 * 3 tiles" for a UDIM Texture Set.
    pub fn resolution_label(&self, set: usize) -> String {
        let res = size_text(self.project.texture_sets[set].resolution);
        match self.udim_layout(set) {
            Some(l) if l.scales.iter().any(|&k| k > 0) => {
                format!("up to {res} \u{d7} {} tiles", l.tiles.len())
            }
            Some(l) if l.tiles.len() > 1 => format!("{res} \u{d7} {} tiles", l.tiles.len()),
            Some(l) => format!("{res} \u{b7} tile {}", l.tiles[0]),
            None => res,
        }
    }

    /// The UDIM layout of Texture Set `set` (its texture is an atlas of these tiles), or `None`
    /// when it uses only the 0-1 tile.
    pub fn udim_layout(&self, set: usize) -> Option<&cadmium_mesh::UdimLayout> {
        let material = self.evaluators.get(set)?.material;
        self.surface.udim_layout(material)
    }

    /// The project name used in exported file names: the project file's name, or the mesh's
    /// for a project not saved yet.
    pub fn export_name(&self) -> String {
        let mesh = self.project.mesh.path.to_string_lossy();
        let mesh = mesh.strip_prefix(FIXTURE_PREFIX).map_or_else(
            || {
                self.project
                    .mesh
                    .path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
            },
            |name| Some(name.to_owned()),
        );
        self.project_path
            .as_deref()
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().into_owned())
            .or(mesh)
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| "untitled".into())
    }

    pub fn pick(&self, origin: Vec3, dir: Vec3) -> Option<Hit> {
        let hit = match &self.hidden {
            None => self.bvh.intersect(origin, dir, f32::INFINITY),
            Some(h) => self.bvh.intersect_where(origin, dir, f32::INFINITY, |t| {
                !h.hides_triangle(&self.surface, t)
            }),
        }?;
        let t = hit.triangle;
        let mut n = self.surface.interpolate_normal(t, hit.barycentric);
        if n == Vec3::ZERO {
            n = self.surface.face_normal(t);
        }
        if n.dot(dir) > 0.0 {
            n = -n; // Hit from behind: orient towards the viewer.
        }
        Some(self.hit_at(t, hit.barycentric, origin + dir * hit.t, n, dir))
    }

    /// The hit at `position` (barycentric weights `barycentric`) of surface triangle `t`, with
    /// the normal `normal`, seen along `view_dir`.
    pub(crate) fn hit_at(
        &self,
        t: u32,
        barycentric: Vec3,
        position: Vec3,
        normal: Vec3,
        view_dir: Vec3,
    ) -> Hit {
        let object = self.surface.triangle_object[t as usize] as usize;
        Hit {
            position,
            normal,
            view_dir,
            set: self
                .material_to_set
                .get(self.surface.triangle_material[t as usize] as usize)
                .copied()
                .flatten(),
            surface: SurfaceRef {
                object: self.scene_to_project_object[object],
                triangle: t - self.object_tri_offsets[object],
                barycentric: barycentric.to_array(),
            },
            triangle: t,
            barycentric,
            uv: None,
            tangent: crate::tools::uv_tangent(&self.surface, t),
        }
    }

    /// The surface of Texture Set slot `set` at texture coordinates `uv` (the 2D view): the
    /// point, with the view looking down its normal.
    pub fn pick_uv(&self, set: usize, uv: glam::Vec2) -> Option<Hit> {
        let material = self.evaluators.get(set)?.material();
        let grid = self
            .uv_grids
            .get(set)?
            .get_or_init(|| crate::tools::UvGrid::build(&self.surface, material));
        let (t, barycentric) = grid.locate(&self.surface, uv, |t| self.shows_triangle(t))?;
        let object = self.surface.triangle_object[t as usize] as usize;
        let mut normal = self.surface.interpolate_normal(t, barycentric);
        if normal == Vec3::ZERO {
            normal = self.surface.face_normal(t);
        }
        Some(Hit {
            position: self.surface.interpolate_position(t, barycentric),
            normal,
            view_dir: -normal,
            set: Some(set),
            surface: SurfaceRef {
                object: self.scene_to_project_object[object],
                triangle: t - self.object_tri_offsets[object],
                barycentric: barycentric.to_array(),
            },
            triangle: t,
            barycentric,
            uv: Some(uv),
            tangent: crate::tools::uv_tangent(&self.surface, t),
        })
    }

    /// UV-space view units per world unit on the hit's triangle (sizes brushes in the 2D view).
    pub fn uv_scale(&self, hit: &Hit) -> f32 {
        let material = self.surface.triangle_material[hit.triangle as usize];
        let set = self.material_to_set.get(material as usize).copied();
        let aspect = set.flatten().map_or(1.0, |s| self.texture_aspect(s));
        crate::tools::uv_scale(&self.surface, hit.triangle, aspect)
    }

    /// The triangles of Texture Set slot `set` whose UV centre lies in the rectangle `[lo, hi]`
    /// of texture coordinates, expanded to whole fill items.
    pub fn fill_selection_in_uv_rect(
        &self,
        set: usize,
        lo: glam::Vec2,
        hi: glam::Vec2,
        mode: FillMode,
    ) -> Vec<u32> {
        let Some(material) = self.evaluators.get(set).map(|e| e.material()) else {
            return Vec::new();
        };
        let mut out: Vec<u32> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for t in 0..self.surface.triangles.len() as u32 {
            if self.surface.triangle_material[t as usize] != material || seen.contains(&t) {
                continue;
            }
            let [a, b, c] = self.surface.triangle_uvs(t);
            let center = (a + b + c) / 3.0;
            if center.cmplt(lo).any() || center.cmpgt(hi).any() {
                continue;
            }
            for o in self.fill_selection(t, mode) {
                if seen.insert(o) {
                    out.push(o);
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// A hit at the centre of `triangle`, seen along `view_dir` (polygon fill by rectangle,
    /// where no surface may be under the pointer).
    pub fn hit_on_triangle(&self, triangle: u32, view_dir: Vec3) -> Option<Hit> {
        let t = triangle as usize;
        if t >= self.surface.triangles.len() {
            return None;
        }
        let barycentric = Vec3::splat(1.0 / 3.0);
        let object = self.surface.triangle_object[t] as usize;
        let mut normal = self.surface.face_normal(triangle);
        if normal.dot(view_dir) > 0.0 {
            normal = -normal;
        }
        Some(Hit {
            position: self.surface.interpolate_position(triangle, barycentric),
            normal,
            view_dir,
            set: self
                .material_to_set
                .get(self.surface.triangle_material[t] as usize)
                .copied()
                .flatten(),
            surface: SurfaceRef {
                object: self.scene_to_project_object[object],
                triangle: triangle - self.object_tri_offsets[object],
                barycentric: barycentric.to_array(),
            },
            triangle,
            barycentric,
            uv: None,
            tangent: crate::tools::uv_tangent(&self.surface, triangle),
        })
    }

    /// The UV-space boundary of a triangle selection (edges not shared in UV by two selected
    /// triangles), at most `limit` edges, for outlining it in the 2D view.
    pub fn uv_outline(&self, triangles: &[u32], limit: usize) -> Vec<[glam::Vec2; 2]> {
        let key = |p: glam::Vec2| (p * 1e6).round().as_i64vec2().to_array();
        type Edges = std::collections::HashMap<([i64; 2], [i64; 2]), (u32, [glam::Vec2; 2])>;
        let mut count = Edges::default();
        for &t in triangles {
            let p = self.surface.triangle_uvs(t);
            for k in 0..3 {
                let (a, b) = (p[k], p[(k + 1) % 3]);
                let (ka, kb) = (key(a), key(b));
                let k = if ka <= kb { (ka, kb) } else { (kb, ka) };
                count.entry(k).or_insert((0, [a, b])).0 += 1;
            }
        }
        count
            .into_values()
            .filter(|(n, _)| *n == 1)
            .map(|(_, e)| e)
            .take(limit)
            .collect()
    }

    /// The boundary edges of a triangle selection (edges not shared by two selected
    /// triangles), at most `limit` of them, for outlining it.
    pub fn outline(&self, triangles: &[u32], limit: usize) -> Vec<[Vec3; 2]> {
        let key = |p: Vec3| (p * 1e5).round().as_i64vec3().to_array();
        // (edge endpoints, quantized) -> (number of selected triangles using it, the edge).
        type Edges = std::collections::HashMap<([i64; 3], [i64; 3]), (u32, [Vec3; 2])>;
        let mut count = Edges::default();
        for &t in triangles {
            let p = self.surface.triangle_positions(t);
            for k in 0..3 {
                let (a, b) = (p[k], p[(k + 1) % 3]);
                let (ka, kb) = (key(a), key(b));
                let k = if ka <= kb { (ka, kb) } else { (kb, ka) };
                count.entry(k).or_insert((0, [a, b])).0 += 1;
            }
        }
        count
            .into_values()
            .filter(|(n, _)| *n == 1)
            .map(|(_, e)| e)
            .take(limit)
            .collect()
    }

    /// Samples the composited material of the hit's Texture Set at the hit point.
    pub fn sample_material(&self, hit: &Hit) -> Option<SampledMaterial> {
        let set = hit.set?;
        let ev = self.evaluators.get(set)?;
        let ts = self.stack(set);
        let uv = self.surface.interpolate_uv(hit.triangle, hit.barycentric);
        let (w, h) = (ev.map().width(), ev.map().height());
        let x = ((uv.x * w as f32) as i64).clamp(0, w as i64 - 1) as u32;
        let y = ((uv.y * h as f32) as i64).clamp(0, h as i64 - 1) as u32;
        let rect = DirtyRect {
            x0: x,
            y0: y,
            x1: x + 1,
            y1: y + 1,
        };
        let one = |c| ev.composite_rect(ts, c, rect)[0];
        // The colour as it is shown and exported: within 0-1. (The compositor works in an
        // open-ended linear space, where layers blended with Add reach above 1; picked as it
        // is there, the brush would paint a colour no picture can show.)
        let b = one(Channel::BaseColor).clamp(glam::Vec4::ZERO, glam::Vec4::ONE);
        Some(SampledMaterial {
            base_color: [b.x, b.y, b.z],
            roughness: one(Channel::Roughness).x,
            metallic: one(Channel::Metallic).x,
            others: ts
                .channels
                .iter()
                .filter(|c| !c.is_standard())
                .map(|&c| {
                    (
                        c,
                        one(c).clamp(glam::Vec4::ZERO, glam::Vec4::ONE).to_array(),
                    )
                })
                .collect(),
        })
    }

    /// UV-space edges of the given Texture Set's triangles (deduplicated), for the 2D view.
    pub fn uv_edges(&self, set: usize) -> Vec<[glam::Vec2; 2]> {
        let Some(ev) = self.evaluators.get(set) else {
            return Vec::new();
        };
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for (t, tri) in self.surface.triangles.iter().enumerate() {
            if self.surface.triangle_material[t] != ev.material || !self.shows_triangle(t as u32) {
                continue;
            }
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let (ua, ub) = (self.surface.uvs[a as usize], self.surface.uvs[b as usize]);
                // Key by UV coordinates so seams (split vertices) still dedupe shared edges.
                let k = |v: glam::Vec2| ((v.x * 1e5) as i64, (v.y * 1e5) as i64);
                let key = if k(ua) < k(ub) {
                    (k(ua), k(ub))
                } else {
                    (k(ub), k(ua))
                };
                if seen.insert(key) {
                    out.push([ua, ub]);
                }
            }
        }
        out
    }

    /// Duplicates a layer (with children and mask) directly above it, with fresh ids.
    pub fn duplicate_layer(&mut self, layer: LayerId) -> Result<(), String> {
        self.duplicate_layers(&[layer])
    }

    /// Inserts `layer` directly above the active layer (in the same group), selecting it.
    /// Ids inside `layer` must already be allocated from this project.
    pub fn insert_layer(&mut self, label: &str, layer: Layer) -> Result<(), String> {
        self.insert_layer_with(label, Vec::new(), layer)
    }

    /// [`Workspace::insert_layer`] after what puts the images and graphs it uses in the project, in
    /// one undo step.
    pub fn insert_layer_with(
        &mut self,
        label: &str,
        before: Vec<Command>,
        layer: Layer,
    ) -> Result<(), String> {
        let layer = self.with_real_sizes(layer);
        let channels = self.channels_for(&layer, &before);
        let (parent, index) = self.place_above_active();
        let set_id = self.project.texture_sets[self.active_set].id;
        let id = layer.id;
        let insert = Command::InsertLayer {
            set: set_id,
            parent,
            index,
            layer,
        };
        let insert = after(before, insert);
        // (A coat, say, needs its channel.)
        let insert = match channels {
            Some(channels) => Command::Batch(vec![channels, insert]),
            None => insert,
        };
        self.execute(label, insert)?;
        self.active_layer = Some(id);
        self.active_effect = None;
        Ok(())
    }

    /// Where a new layer goes: just above the selected one, else on top.
    pub(crate) fn place_above_active(&self) -> (Option<LayerId>, usize) {
        let set = &self.project.texture_sets[self.active_set];
        self.active_layer
            .and_then(|l| set.locate(l))
            .map_or((None, set.layers.len()), |(p, i)| (p, i + 1))
    }

    /// Wraps a layer in a new group (one undo step).
    pub fn group_layer(&mut self, layer: LayerId) -> Result<(), String> {
        self.group_layers(&[layer]).map(|_| ())
    }

    /// Moves a group's children up to its parent in place of the group, then removes it.
    pub fn ungroup(&mut self, group: LayerId) -> Result<(), String> {
        let set = &self.project.texture_sets[self.active_set];
        let (parent, index) = set.locate(group).ok_or("layer not found")?;
        let children: Vec<LayerId> = set
            .children(Some(group))
            .ok_or("not a group")?
            .iter()
            .map(|l| l.id)
            .collect();
        let set_id = set.id;
        let mut cmds: Vec<Command> = children
            .iter()
            .enumerate()
            .map(|(k, &c)| Command::MoveLayer {
                set: set_id,
                layer: c,
                parent,
                to_index: index + 1 + k,
            })
            .collect();
        cmds.push(Command::RemoveLayer {
            set: set_id,
            layer: group,
        });
        self.execute("Ungroup", Command::Batch(cmds))?;
        self.active_layer = children.last().copied();
        Ok(())
    }

    /// Replaces a layer's mask. `merging` collapses a continuous edit into one undo step.
    pub fn set_mask(
        &mut self,
        layer: LayerId,
        mask: Option<Mask>,
        label: &str,
        merging: bool,
    ) -> Result<(), String> {
        let set_id = self.project.texture_sets[self.active_set].id;
        let cmd = Command::SetLayerMask {
            set: set_id,
            layer,
            mask,
        };
        if merging {
            self.execute_merging(label, cmd)
        } else {
            self.execute(label, cmd)
        }
    }

    /// Gives `layer` a mask after what puts the images and graphs it uses in the project, in one
    /// undo step.
    pub fn set_mask_with(
        &mut self,
        label: &str,
        before: Vec<Command>,
        layer: LayerId,
        mask: Mask,
    ) -> Result<(), String> {
        let set = self.project.texture_sets[self.active_set].id;
        let mask = Some(mask);
        let set_mask = Command::SetLayerMask { set, layer, mask };
        self.execute(label, after(before, set_mask))
    }

    /// Allocates an id for a new layer or mask effect.
    pub fn new_id(&mut self) -> LayerId {
        LayerId(self.project.allocate_id())
    }

    /// The pictures of the maps `settings` says are from elsewhere (with `more` resources that are
    /// not in the project yet).
    fn imported_maps(&self, settings: &BakeSettings, more: &[Resource]) -> ImportedMaps {
        let read = |id: &ResourceId| {
            let there = more.iter().find(|r| r.id == *id);
            let r = there.or_else(|| self.project.resource(*id))?;
            Some(std::sync::Arc::new(r.data.clone()))
        };
        let map = |m: &cadmium_document::ImportedMap| crate::mesh_maps::Pictures {
            tiles: m
                .tiles
                .iter()
                .filter_map(|(tile, id)| Some((*tile, read(id)?)))
                .collect(),
            directx: m.directx,
        };
        let all = settings.imported.iter();
        all.map(|(kind, m)| (*kind, map(m))).collect()
    }

    /// A bake of Texture Set `set` alone, with other settings than it has.
    pub(crate) fn bake_job_with(
        &self,
        settings: &BakeSettings,
        set: usize,
        more: &[Resource],
    ) -> BakeJob {
        let mut job = self.bake_job();
        let mut own = job.sets.swap_remove(set);
        own.settings = settings.clone();
        own.imported = self.imported_maps(settings, more);
        job.sets = vec![own];
        job
    }

    /// Everything a background bake needs, detached from the workspace.
    pub fn bake_job(&self) -> BakeJob {
        BakeJob {
            surface: self.surface.clone(),
            bvh: self.bvh.clone(),
            project_path: self.project_path.clone(),
            gpu: None,
            objects: None,
            everything: false,
            only_imported: false,
            shared: Default::default(),
            unstored: false,
            embedded: self.bake_sources.clone(),
            splitting: self.splitting(),
            sets: self
                .project
                .texture_sets
                .iter()
                .zip(&self.evaluators)
                .enumerate()
                .map(|(i, (set, ev))| BakeJobSet {
                    id: set.id,
                    tile_scales: effective_tile_scales(set),
                    map: ev.shared_map(),
                    attrs: ev.attributes().clone(),
                    settings: set.bake.clone(),
                    material: ev.material(),
                    imported: self.imported_maps(&set.bake, &[]),
                    previous: ev.baked().cloned().zip(self.installed_bakes[i].clone()),
                    skew: self.skew_painted(i),
                    skew_strokes: self.skew_strokes(i).unwrap_or_default().to_vec(),
                    texels: None,
                })
                .collect(),
        }
    }

    /// Installs finished bakes, stores them in the project (one undo step) and refreshes the
    /// generators that read them. Bakes for Texture Sets that no longer exist, or whose
    /// resolution changed meanwhile, are ignored. Returns how many were installed.
    pub fn install_bakes(&mut self, bakes: Vec<FinishedBake>) -> usize {
        self.install_bakes_as(bakes, true)
    }

    /// [`Workspace::install_bakes`], as a `step` to undo or, for a bake that nobody asked for, not:
    /// undone, it would start again at once, and hold up undoing what it was needed for.
    pub(crate) fn install_bakes_as(&mut self, bakes: Vec<FinishedBake>, step: bool) -> usize {
        let commands = self.taken_over(bakes);
        let installed = commands.len();
        let stored = match step {
            _ if installed == 0 => Ok(()),
            true => self.execute("Bake mesh maps", Command::Batch(commands)),
            false => self.apply_unrecorded(Command::Batch(commands)),
        };
        if let Err(e) = stored {
            log::error!("storing the bake failed: {e}");
        }
        self.revision += 1;
        installed
    }

    /// Installs bakes as one step with what goes `before` them.
    pub(crate) fn install_with(
        &mut self,
        label: &str,
        before: Vec<Command>,
        bakes: Vec<FinishedBake>,
    ) -> Result<(), String> {
        let mut commands = before;
        commands.extend(self.taken_over(bakes));
        let done = self.execute(label, Command::Batch(commands));
        if done.is_err() {
            // (As the project says they are.)
            self.sync_baked();
        }
        self.revision += 1;
        done
    }

    /// The bakes in use, and the commands that put them into the project.
    fn taken_over(&mut self, bakes: Vec<FinishedBake>) -> Vec<Command> {
        let mut commands = Vec::new();
        for bake in bakes {
            let Some(i) = self.set_index(bake.set) else {
                continue;
            };
            let ev = &mut self.evaluators[i];
            if (bake.maps.width, bake.maps.height) != (ev.map().width(), ev.map().height()) {
                continue;
            }
            let stored = std::sync::Arc::new(bake.stored);
            ev.set_baked(Some(bake.maps));
            // The maps are installed already: storing them must not decode them again.
            self.installed_bakes[i] = Some(stored.clone());
            commands.push(Command::SetBaked {
                set: bake.set,
                baked: Some(stored),
            });
            let set = stack_of(&self.linked, &self.project, i);
            ev.sync(&self.surface, &self.bvh, set);
            self.pending.push((i, full_rect(&self.evaluators[i])));
        }
        commands
    }

    /// Brings every evaluator's mesh maps in line with the bakes stored in the project
    /// (opening a project, undoing or redoing a bake, changing resolution).
    fn sync_baked(&mut self) {
        for i in 0..self.evaluators.len() {
            let set = &self.project.texture_sets[i];
            let ev = &self.evaluators[i];
            let size = [ev.map().width(), ev.map().height()];
            let scales = effective_tile_scales(set);
            let wanted = set
                .baked
                .clone()
                .filter(|b| b.resolution == size && b.tile_scales == scales);
            let held = self.installed_bakes[i]
                .clone()
                .filter(|_| ev.baked().is_some());
            let same = match (&wanted, &held) {
                (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            };
            if same {
                continue;
            }
            let maps = wanted.as_ref().and_then(|b| {
                BakedMaps::load(b, ev.attributes())
                    .map_err(|e| log::warn!("{}: {e}", set.material))
                    .ok()
            });
            let ev = &mut self.evaluators[i];
            ev.set_baked(maps.map(std::sync::Arc::new));
            let set = stack_of(&self.linked, &self.project, i);
            ev.sync(&self.surface, &self.bvh, set);
            self.installed_bakes[i] = wanted;
            self.pending.push((i, full_rect(&self.evaluators[i])));
        }
    }

    /// Bakes every Texture Set synchronously (tests; the app bakes in the background).
    #[cfg(test)]
    pub fn bake_all(&mut self, progress: &cadmium_baking::Progress) -> Result<String, String> {
        let started = std::time::Instant::now();
        let outcome = self.bake_job().run(progress).map_err(|e| e.to_string())?;
        let n = self.install_bakes(outcome.bakes);
        Ok(format!(
            "Baked mesh maps for {} in {:.1} s",
            crate::words::counted(n, "Texture Set"),
            started.elapsed().as_secs_f32()
        ))
    }

    /// Sets colour `slot` of the Color selection generator `effect` in `layer`'s mask (in the
    /// active Texture Set), selecting it if it was not yet.
    pub fn set_selected_color(
        &mut self,
        layer: LayerId,
        effect: LayerId,
        slot: usize,
        color: [f32; 3],
    ) -> Result<(), String> {
        let set = &self.project.texture_sets[self.active_set];
        let mut mask = set
            .layer(layer)
            .and_then(|l| l.mask.clone())
            .ok_or("The layer has no mask.")?;
        let e = mask
            .effect_mut(effect)
            .ok_or("The mask effect no longer exists.")?;
        let MaskEffectKind::Generator {
            generator: cadmium_procedural::Generator::ColorSelection(g),
        } = &mut e.kind
        else {
            return Err("The mask effect is not a Color selection.".into());
        };
        if slot >= cadmium_procedural::MAX_SELECTED_COLORS {
            return Err(format!("color slot {slot} is out of range"));
        }
        g.colors[slot] = color;
        g.count = g.count.max(slot as u32 + 1);
        self.set_mask(layer, Some(mask), "Pick ID color", false)
    }

    /// The baked ID colour (sRGB-encoded) of the surface under `hit`, when its Texture Set is
    /// baked.
    pub fn baked_id_at(&self, hit: &Hit) -> Option<[f32; 3]> {
        let set = hit.set?;
        let ev = self.evaluators.get(set)?;
        let maps = ev.baked()?;
        let uv = self.surface.interpolate_uv(hit.triangle, hit.barycentric);
        let x = ((uv.x * maps.width as f32) as i64).clamp(0, maps.width as i64 - 1) as usize;
        let y = ((uv.y * maps.height as f32) as i64).clamp(0, maps.height as i64 - 1) as usize;
        Some(maps.id_at(y * maps.width as usize + x).to_array())
    }

    /// Writes Texture Set `set`'s baked maps to `dir` as `<material>_<map>.png` (one
    /// `<material>_<map>.<tile>.png` per UDIM tile): 16-bit, except the 8-bit ID map. Normals are
    /// encoded `n * 0.5 + 0.5` (OpenGL convention).
    pub fn export_mesh_maps(&self, set: usize, dir: &Path) -> Result<Vec<PathBuf>, String> {
        use cadmium_image_io::{BitDepth, Image, Layout, write_png};
        let maps = self.evaluators[set]
            .baked()
            .ok_or("This Texture Set has not been baked yet.")?;
        let material = &self.project.texture_sets[set].material;
        let stem: String = material
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        // The whole texture, or each UDIM tile's cell of the atlas: (tile, x, y, width, height).
        type Region = (Option<u32>, (u32, u32, u32, u32));
        let regions: Vec<Region> = match self.udim_layout(set) {
            Some(l) => {
                let tile = [maps.width / l.columns, maps.height / l.rows];
                l.tiles
                    .iter()
                    .enumerate()
                    .map(|(k, &t)| (Some(t), l.tile_rect(k, tile)))
                    .collect()
            }
            None => vec![(None, (0, 0, maps.width, maps.height))],
        };
        let mut written = Vec::new();
        for kind in cadmium_document::MeshMapKind::ALL {
            let color = matches!(
                kind,
                cadmium_document::MeshMapKind::Normal
                    | cadmium_document::MeshMapKind::WorldNormal
                    | cadmium_document::MeshMapKind::BentNormal
                    | cadmium_document::MeshMapKind::Position
                    | cadmium_document::MeshMapKind::Id
            );
            for &(udim, (rx, ry, rw, rh)) in &regions {
                let data: Vec<f32> = (0..rh)
                    .flat_map(|y| (0..rw).map(move |x| ((ry + y) * maps.width + rx + x) as usize))
                    .flat_map(|i| {
                        let v = maps.display(kind, i);
                        if color {
                            v.to_array().to_vec()
                        } else {
                            vec![v.x]
                        }
                    })
                    .collect();
                let image = Image {
                    width: rw,
                    height: rh,
                    layout: if color { Layout::Rgb } else { Layout::Gray },
                    data,
                };
                let depth = if kind == cadmium_document::MeshMapKind::Id {
                    BitDepth::Eight
                } else {
                    BitDepth::Sixteen
                };
                let tile = udim.map(|t| format!(".{t}")).unwrap_or_default();
                let path = dir.join(format!("{stem}_{}{tile}.png", kind.file_suffix()));
                write_png(&path, &image, depth).map_err(|e| e.to_string())?;
                written.push(path);
            }
        }
        Ok(written)
    }

    /// Bake state of a Texture Set: `None` = not baked, `Some(true)` = baked with its current
    /// settings, `Some(false)` = baked but the settings changed since.
    pub fn bake_state(&self, set: usize) -> Option<bool> {
        Some(self.stale_maps(set)?.is_empty())
    }

    /// The maps of a Texture Set's bake that its settings ask for and that were made from something
    /// else than they say now; `None`: not baked.
    pub fn stale_maps(&self, set: usize) -> Option<Vec<cadmium_document::MeshMapKind>> {
        self.evaluators.get(set)?.baked()?;
        let stored = self.installed_bakes.get(set)?.as_ref()?;
        let now = &self.project.texture_sets[set].bake;
        let skew = now.skew_fingerprint(self.skew_fingerprint(set));
        // (Files elsewhere may be others: baking looks into them.)
        let moved = stored.settings.high_poly != now.high_poly || stored.settings.cage != now.cage;
        Some(
            cadmium_document::MeshMapKind::ALL
                .into_iter()
                .filter(|&kind| {
                    let made = stored.made_from(kind);
                    if now.imported.contains_key(&kind) {
                        return made.settings != now.fingerprint(kind);
                    }
                    let as_set = made.settings == now.fingerprint(kind) && made.skew == skew;
                    now.maps.get(kind) && (moved || !as_set)
                })
                .collect(),
        )
    }

    /// Whether some Texture Set uses generators that need mesh maps it does not have yet.
    pub fn needs_bake(&self) -> bool {
        self.project.texture_sets.iter().zip(&self.evaluators).any(|(set, ev)| {
            let mut needs = false;
            set.walk(&mut |l, _| {
                needs |= l.mask.as_ref().is_some_and(|m| m.effects.iter().any(|e| matches!(&e.kind, MaskEffectKind::Generator { generator } if generator.needs_bake())));
            });
            needs && ev.baked().is_none()
        })
    }

    pub fn rename_layer(&mut self, layer: LayerId, name: &str) -> Result<(), String> {
        let set = &self.project.texture_sets[self.active_set];
        let l = set.layer(layer).ok_or("layer not found")?;
        let name = name.trim();
        if name.is_empty() || name == l.props.name {
            return Ok(());
        }
        let props = cadmium_document::LayerProps {
            name: name.to_owned(),
            ..l.props.clone()
        };
        let set_id = set.id;
        self.execute(
            "Rename layer",
            Command::SetLayerProps {
                set: set_id,
                layer,
                props,
            },
        )
    }

    /// Where a brush stroke would go: the active paint layer's content, or the selected paint
    /// effect of the active layer's mask. The error explains what to select instead.
    pub fn paint_target(&self) -> Result<(LayerId, StrokeTarget), String> {
        let set = &self.project.texture_sets[self.active_set];
        let layer = self
            .active_layer
            .and_then(|l| set.layer(l))
            .ok_or("Select a layer to paint on, or add one with +.")?;
        if let Some(l) = set.lock_on(layer.id) {
            return Err(locked(l));
        }
        if let Some(effect) = self
            .active_effect
            .and_then(|e| layer.mask.as_ref()?.effect(e))
        {
            return match effect.kind {
                MaskEffectKind::Paint { .. } => Ok((layer.id, StrokeTarget::MaskEffect(effect.id))),
                _ => Err(format!(
                    "\u{201c}{}\u{201d} is edited with sliders. Add a Paint effect to paint the mask.",
                    effect.name
                )),
            };
        }
        match layer.content {
            LayerContent::Paint { .. } => Ok((layer.id, StrokeTarget::Content)),
            LayerContent::Fill { .. } => Err(format!(
                "\u{201c}{}\u{201d} is a fill layer. Select a paint layer, or add a Paint effect to its mask.",
                layer.props.name
            )),
            LayerContent::Group { .. } => Err(format!(
                "\u{201c}{}\u{201d} is a group. Select a layer inside it, or paint the group's mask.",
                layer.props.name
            )),
            LayerContent::Linked { .. } => Err(format!(
                "\u{201c}{}\u{201d} is a linked copy: paint the original, or unlink the copy.",
                layer.props.name
            )),
            LayerContent::Filter { .. } => Err(format!(
                "\u{201c}{}\u{201d} is a filter layer. Select a paint layer, or paint its mask.",
                layer.props.name
            )),
        }
    }

    pub fn is_painting(&self) -> bool {
        self.live.is_some()
    }

    /// The brush alphas available to strokes (built-ins and imported images).
    pub fn alphas(&self) -> &std::sync::Arc<AlphaLibrary> {
        &self.alphas
    }

    /// Imports an image as a brush alpha (embedded in the project; undoable) and returns its id.
    /// Importing the same file twice reuses the existing resource.
    pub fn import_alpha(&mut self, file: ImageFile) -> Result<ResourceId, String> {
        let name = file.name.clone();
        let resource = file.resource(ResourceKind::BrushAlpha, ReadAs::Value)?;
        let resource = crate::files::of_its_own(resource, self.project.resources.iter());
        cadmium_image_io::decode_alpha(&resource.data)
            .map_err(|e| format!("Not a usable image: {e}"))?;
        let id = resource.id;
        match self.project.resource(id) {
            Some(r) if r.kind == ResourceKind::BrushAlpha => {}
            Some(_) => return Err("This file is already imported as an image.".into()),
            None => self.execute(
                &format!("Import alpha {name}"),
                Command::AddResource { resource },
            )?,
        }
        Ok(id)
    }

    /// Removes an imported alpha that no stroke uses.
    pub fn remove_alpha(&mut self, id: ResourceId) -> Result<(), String> {
        self.execute("Remove alpha", Command::RemoveResource { id })
    }

    /// Projection and stencil images (the project's image resources, decoded).
    pub fn images(&self) -> &std::sync::Arc<ImageLibrary> {
        &self.images
    }

    /// The project's projection and stencil image resources.
    pub fn image_resources(&self) -> impl Iterator<Item = &Resource> {
        self.project
            .resources
            .iter()
            .filter(|r| r.kind == ResourceKind::Image)
    }

    /// Imports an image for projection or stencils (embedded in the project; undoable) and
    /// returns its id. Importing the same file twice reuses the existing resource.
    pub fn import_image(&mut self, file: ImageFile, read_as: ReadAs) -> Result<ResourceId, String> {
        let name = file.name.clone();
        let resource = file.resource(ResourceKind::Image, read_as)?;
        let resource = crate::files::of_its_own(resource, self.project.resources.iter());
        cadmium_image_io::decode_rgba8(&resource.data)
            .map_err(|e| format!("Not a usable image: {e}"))?;
        let id = resource.id;
        match self.project.resource(id) {
            Some(r) if r.kind == ResourceKind::Image => {}
            Some(_) => return Err("This file is already imported as a brush alpha.".into()),
            None => self.execute(
                &format!("Import image {name}"),
                Command::AddResource { resource },
            )?,
        }
        Ok(id)
    }

    /// Removes an imported image that no stroke uses.
    pub fn remove_image(&mut self, id: ResourceId) -> Result<(), String> {
        self.execute("Remove image", Command::RemoveResource { id })
    }

    /// Rebuilds the alpha and image libraries when the project's resources changed.
    fn sync_alphas(&mut self) {
        let ids: Vec<ResourceId> = self.project.resources.iter().map(|r| r.id).collect();
        if ids == self.alpha_ids {
            return;
        }
        let (library, warnings) = build_alpha_library(&self.project);
        let (images, image_warnings) = build_image_library(&self.project, &self.images);
        for w in warnings.into_iter().chain(image_warnings) {
            log::warn!("{w}");
        }
        self.alphas = std::sync::Arc::new(library);
        self.images = std::sync::Arc::new(images);
        self.images_changes += 1;
        for ev in &mut self.evaluators {
            ev.set_alphas(self.alphas.clone());
            ev.set_images(self.images.clone());
        }
        self.alpha_ids = ids;
    }

    /// The triangles a polygon-fill click on `triangle` selects
    /// (hidden parts aside).
    pub fn fill_selection(&self, triangle: u32, mode: FillMode) -> Vec<u32> {
        let mut selected = self
            .fill_topology
            .get_or_init(|| FillTopology::build(&self.surface))
            .select(&self.surface, triangle, mode);
        selected.retain(|&t| self.shows_triangle(t));
        selected
    }

    /// The triangles a polygon-fill rectangle `[lo, hi]` (view units of `frame`) selects: every
    /// item (triangle, polygon, mesh or island) with a visible triangle inside it.
    pub fn fill_selection_in_rect(
        &self,
        frame: &ViewFrame,
        lo: glam::Vec2,
        hi: glam::Vec2,
        mode: FillMode,
    ) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let shown = |t| self.shows_triangle(t);
        for t in crate::tools::triangles_in_rect(&self.surface, &self.bvh, frame, lo, hi, shown) {
            if seen.contains(&t) {
                continue;
            }
            for o in self.fill_selection(t, mode) {
                if seen.insert(o) {
                    out.push(o);
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// Whether rasters are painted and kept on the GPU (then CPU compositing omits paint, so
    /// export, thumbnails and sampling read from the GPU compositor).
    pub fn gpu_painting(&self) -> bool {
        self.gpu_painting
    }

    /// Brush work queued for the GPU since the last call.
    pub fn take_gpu_ops(&mut self) -> Vec<GpuStrokeOp> {
        std::mem::take(&mut self.gpu_ops)
    }

    /// The texel under `hit`: (Texture Set slot, x, y).
    pub fn hit_texel(&self, hit: &Hit) -> Option<(usize, u32, u32)> {
        let set = hit.set?;
        let ev = self.evaluators.get(set)?;
        let uv = self.surface.interpolate_uv(hit.triangle, hit.barycentric);
        let (w, h) = (ev.map().width(), ev.map().height());
        let x = ((uv.x * w as f32) as i64).clamp(0, w as i64 - 1) as u32;
        let y = ((uv.y * h as f32) as i64).clamp(0, h as i64 - 1) as u32;
        Some((set, x, y))
    }

    /// Begins a stroke at `hit`. Clicking a surface of another Texture Set switches to it.
    /// `mask_value` is the gray level deposited when the target is a mask (1 = reveal).
    pub fn begin_stroke(
        &mut self,
        hit: &Hit,
        tool: Tool,
        brush: BrushParams,
        values: ChannelValues,
        mask_value: f32,
    ) -> Result<(), String> {
        self.begin_stroke_with(hit, StrokeSpec::new(tool, brush, values, mask_value))
    }

    /// Begins a stroke with every tool setting (camera, clone offset, projection, stencil,
    /// polygon-fill selection). Resources the project lacks are dropped, a fill selection is
    /// limited to the Texture Set being painted, and for a mask the projected image paints the
    /// mask's gray level.
    pub fn begin_stroke_with(&mut self, hit: &Hit, spec: StrokeSpec) -> Result<(), String> {
        self.begin_stroke_empty(hit, spec)?;
        self.continue_stroke(Some(hit));
        Ok(())
    }

    /// The stroke that `spec` begins at `hit`, with no samples yet, and what it is painted on: the
    /// Texture Set (made the active one), the layer and the target in it.
    pub(crate) fn stroke_of(
        &mut self,
        hit: &Hit,
        spec: &StrokeSpec,
    ) -> Result<(usize, LayerId, StrokeTarget, Stroke), String> {
        self.update_hidden();
        let StrokeSpec {
            tool,
            brush,
            values,
            mask_value,
            view,
            mut options,
            screen_radius,
            symmetry_center,
        } = spec.clone();
        let Some(set) = hit.set else {
            return Err("This surface has no Texture Set.".into());
        };
        if set != self.active_set {
            self.select_set(set);
        }
        let (layer, target) = self.paint_target()?;
        // Past what is hidden now.
        if options.hidden.is_none() {
            options.hidden = self.hidden.clone();
        }
        // Through the quick mask, as it is now.
        if options.mask.is_none() {
            options.mask = self.quick_mask_image(set, layer);
        }
        let values = match target {
            StrokeTarget::Content => values,
            StrokeTarget::MaskEffect(_) => {
                let mut v = ChannelValues::new();
                let g = mask_value.clamp(0.0, 1.0);
                v.insert(Channel::Opacity, [g, g, g, 1.0]);
                v
            }
        };
        let mut brush = brush;
        brush.measured_fades = true;
        // A brush sized on screen has the size it is seen with here, for its grain to go by.
        if let Some(world) = screen_radius.and_then(|r| {
            let view = view?;
            let scale = crate::tools::uv_scale(&self.surface, hit.triangle, view.aspect);
            crate::tools::world_radius(&view, r, hit.position, scale)
        }) {
            brush.radius = world;
        }
        // Symmetry is about the chosen centre, or the model's.
        let (lo, hi) = self.surface.bounds();
        brush.symmetry.center = symmetry_center.unwrap_or((lo + hi) * 0.5).to_array();
        brush = brush.without_alphas(|a| match a {
            cadmium_painting::BrushAlpha::Image(id) => self.project.resource(id).is_none(),
            _ => false,
        });
        let has = |id: ResourceId| self.project.resource(id).is_some();
        if let Some(p) = &mut options.projection {
            p.images.retain(|_, id| has(*id));
            if let StrokeTarget::MaskEffect(_) = target {
                // A mask is painted through its gray level: project the first image there.
                let first = p.images.values().next().copied();
                p.images.clear();
                if let Some(id) = first {
                    p.images.insert(Channel::Opacity, id);
                }
            }
            if p.images.is_empty() {
                options.projection = None;
            }
        }
        if options.stencil.as_ref().is_some_and(|s| !has(s.image)) {
            options.stencil = None;
        }
        if let Some(fill) = &mut options.fill {
            let material = self.evaluators[set].material();
            fill.retain(|&t| self.surface.triangle_material.get(t as usize) == Some(&material));
            if fill.is_empty() {
                return Err("Nothing to fill on this Texture Set.".into());
            }
        }
        let stroke = Stroke {
            tool,
            brush: brush.sanitized(),
            values,
            seed: self.project.next_id,
            samples: Vec::new(),
            view,
            options,
        };
        Ok((set, layer, target, stroke))
    }

    /// [`Workspace::begin_stroke_with`], with no sample at `hit` yet.
    pub(crate) fn begin_stroke_empty(&mut self, hit: &Hit, spec: StrokeSpec) -> Result<(), String> {
        let (set, layer, target, stroke) = self.stroke_of(hit, &spec)?;
        let raster_id = match target {
            StrokeTarget::Content => layer,
            StrokeTarget::MaskEffect(e) => e,
        };
        if let StrokeTarget::Content = target
            && stroke.options.sample_all
            && stroke.tool.reads_layer()
        {
            let channels: Vec<Channel> = stroke.values.keys().copied().collect();
            let stack = stack_of(&self.linked, &self.project, set);
            self.evaluators[set].begin_below(stack, layer, &channels);
        }
        let painter = if self.gpu_painting {
            if let Some(strokes) = self.evaluators[set].begin_live(raster_id) {
                self.gpu_ops.push(GpuStrokeOp::Replay {
                    set,
                    raster: raster_id,
                    strokes,
                });
            }
            self.gpu_ops.push(GpuStrokeOp::Begin {
                set,
                raster: raster_id,
                dabs: Box::new(DabQueue::new(&stroke)),
            });
            Painter::Gpu(Box::new(DabQueue::new(&stroke)))
        } else {
            Painter::Cpu(Box::new(StrokeSession::new(
                &stroke,
                self.evaluators[set].map(),
            )))
        };
        self.live = Some(LiveStroke {
            set,
            layer,
            stroke,
            painter,
            started: std::time::Instant::now(),
            needs_segment_start: false,
            releasing: false,
            target,
            raster_id,
            label: spec.label(),
            screen_radius: spec.screen_radius,
        });
        Ok(())
    }

    /// Adds a sample as it is (a path's, which are made all at once).
    pub(crate) fn continue_stroke_sample(&mut self, sample: StrokeSample) {
        if let Some(live) = self.live.as_mut().filter(|l| !l.releasing) {
            live.stroke.samples.push(sample);
            live.painter.queue_sample(sample);
        }
    }

    /// Adds a sample; `None` means the pointer is off the surface (the next hit starts a new
    /// segment instead of connecting through empty space).
    pub fn continue_stroke(&mut self, hit: Option<&Hit>) {
        let Some(live) = &mut self.live else { return };
        if live.releasing {
            return;
        }
        let Some(hit) = hit else {
            live.needs_segment_start = !live.stroke.samples.is_empty();
            return;
        };
        let radius = live.screen_radius.and_then(|r| {
            let view = live.stroke.view?;
            let scale = crate::tools::uv_scale(&self.surface, hit.triangle, view.aspect);
            crate::tools::world_radius(&view, r, hit.position, scale)
        });
        let sample = StrokeSample {
            tangent: (hit.tangent != Vec3::ZERO).then(|| hit.tangent.to_array()),
            radius,
            position: hit.position,
            normal: hit.normal,
            view_dir: hit.view_dir,
            pressure: 1.0,
            time: live.started.elapsed().as_secs_f32(),
            surface: Some(hit.surface),
            opacity: None,
            segment_start: std::mem::take(&mut live.needs_segment_start),
            uv: hit.uv.map(|uv| uv.to_array()),
        };
        live.stroke.samples.push(sample);
        live.painter.queue_sample(sample);
    }

    /// The samples of the stroke being painted, and how many segments they make.
    pub fn live_samples(&self) -> (usize, usize) {
        self.live.as_ref().map_or((0, 0), |live| {
            let samples = &live.stroke.samples;
            let breaks = samples.iter().filter(|s| s.segment_start).count();
            (samples.len(), breaks + usize::from(!samples.is_empty()))
        })
    }

    /// Adds a sample to the live stroke at `hit` with a flow (as pen pressure gives it) and a
    /// radius of its own; `begins` starts a new segment of the stroke there. Particle brushes
    /// lay their particles' paths with it.
    pub fn continue_stroke_as(&mut self, hit: &Hit, flow: f32, radius: Option<f32>, begins: bool) {
        let Some(live) = &mut self.live else { return };
        if live.releasing {
            return;
        }
        let sample = StrokeSample {
            tangent: (hit.tangent != Vec3::ZERO).then(|| hit.tangent.to_array()),
            radius,
            position: hit.position,
            normal: hit.normal,
            view_dir: hit.view_dir,
            pressure: flow.clamp(0.0, 1.0),
            time: live.started.elapsed().as_secs_f32(),
            surface: Some(hit.surface),
            opacity: None,
            segment_start: begins && !live.stroke.samples.is_empty(),
            uv: None,
        };
        live.stroke.samples.push(sample);
        live.painter.queue_sample(sample);
    }

    /// Applies queued dabs of the live stroke for up to `budget` (all of them when `None`).
    /// Commits the stroke once it has been released and fully applied. Returns true while work
    /// remains, so the caller keeps requesting frames.
    pub fn advance_stroke(&mut self, budget: Option<std::time::Duration>) -> bool {
        let Some(live) = &mut self.live else {
            return false;
        };
        let done = match &mut live.painter {
            Painter::Cpu(session) => {
                let deadline = budget.map(|b| std::time::Instant::now() + b);
                let ev = &mut self.evaluators[live.set];
                let (target, raster) =
                    ev.target_and_raster(&self.surface, &self.bvh, live.raster_id);
                let dirty = session.process(target, raster, deadline);
                if !dirty.is_empty() {
                    ev.mark_raster_dirty(live.raster_id, dirty);
                    self.pending.push((live.set, dirty));
                }
                session.pending_dabs() == 0
            }
            // The GPU applies every dab of a frame in well under the frame budget.
            Painter::Gpu(queue) => {
                if !queue.is_empty() {
                    self.gpu_ops.push(GpuStrokeOp::Dabs {
                        set: live.set,
                        dabs: queue.drain(),
                    });
                }
                true
            }
        };
        if done && live.releasing {
            self.end_stroke();
            return false;
        }
        !done || live.releasing
    }

    /// Marks the live stroke as finished by the user. It is committed by
    /// [`Workspace::advance_stroke`] once its remaining dabs are applied.
    pub fn release_stroke(&mut self) {
        if let Some(live) = &mut self.live {
            live.releasing = true;
        }
    }

    /// Applies any remaining dabs immediately and commits the live stroke to the document.
    ///
    /// A brush that tapers at the end of a stroke could not do so while the stroke was painted:
    /// where it ends is known now, and it is painted again with its taper.
    pub fn end_stroke(&mut self) {
        let tapers = |s: &Stroke| s.brush.tapers_out() && s.samples.len() > 1;
        if let Some(live) = &mut self.live {
            match &mut live.painter {
                Painter::Cpu(session) => {
                    let ev = &mut self.evaluators[live.set];
                    let (target, raster) =
                        ev.target_and_raster(&self.surface, &self.bvh, live.raster_id);
                    let dirty = session.process(target, raster, None);
                    if !dirty.is_empty() {
                        ev.mark_raster_dirty(live.raster_id, dirty);
                        self.pending.push((live.set, dirty));
                    }
                }
                Painter::Gpu(queue) => {
                    if !queue.is_empty() {
                        self.gpu_ops.push(GpuStrokeOp::Dabs {
                            set: live.set,
                            dabs: queue.drain(),
                        });
                    }
                    // What has been painted, which is not yet the stroke the document gets when
                    // its end is still to be tapered.
                    let mut painted = live.stroke.clone();
                    if tapers(&painted) {
                        painted.brush.size_fade_out = 0.0;
                        painted.brush.opacity_fade_out = 0.0;
                    }
                    self.gpu_ops.push(GpuStrokeOp::End {
                        set: live.set,
                        stroke: (!painted.samples.is_empty()).then(|| Box::new(painted)),
                    });
                }
            }
        }
        let Some(live) = self.live.take() else { return };
        if live.stroke.samples.is_empty() {
            // Nothing was painted: the raster still matches the document.
            if let Some(l) = self.project.texture_sets[live.set].layer(live.layer) {
                self.evaluators[live.set].mark_current(l);
            }
            return;
        }
        let set_id = self.project.texture_sets[live.set].id;
        let label = live.label;
        let taper = tapers(&live.stroke);
        match self.history.execute(
            &mut self.project,
            label,
            Command::AddStroke {
                set: set_id,
                layer: live.layer,
                target: live.target,
                stroke: live.stroke,
            },
        ) {
            Ok(_) => {
                self.modified = true;
                self.revision += 1;
                if let Some(l) = self.project.texture_sets[live.set].layer(live.layer) {
                    self.evaluators[live.set].mark_current(l);
                    if taper && !self.gpu_painting {
                        self.evaluators[live.set].repaint(
                            &self.surface,
                            &self.bvh,
                            stack_of(&self.linked, &self.project, live.set),
                            l,
                            live.raster_id,
                        );
                        self.pending
                            .push((live.set, full_rect(&self.evaluators[live.set])));
                    } else if taper && let Some(strokes) = l.strokes_of(live.target) {
                        // The graphics card takes the untapered stroke back from its
                        // checkpoint and paints the tapered one.
                        self.gpu_ops.push(GpuStrokeOp::Replay {
                            set: live.set,
                            raster: live.raster_id,
                            strokes: strokes.to_vec(),
                        });
                    }
                }
                // The layer's linked copies take the stroke over.
                let mut rebuilt = self.update_links();
                for &set in &rebuilt {
                    let stack = stack_of(&self.linked, &self.project, set);
                    self.evaluators[set].rebuild_changed(&self.surface, &self.bvh, stack);
                }
                // Layers above that read the stack below them see the new paint.
                let stack = stack_of(&self.linked, &self.project, live.set);
                let ev = &mut self.evaluators[live.set];
                if ev.refresh_dependents(&self.surface, &self.bvh, stack)
                    && !rebuilt.contains(&live.set)
                {
                    rebuilt.push(live.set);
                }
                for set in rebuilt {
                    self.queue_replays(set);
                    self.pending.push((set, full_rect(&self.evaluators[set])));
                }
            }
            Err(e) => {
                log::error!("stroke could not be committed: {e}");
                self.rebuild_layer(live.set, live.layer, true);
            }
        }
    }

    /// Runs a document command through history and refreshes caches.
    /// Whether this is a new import nothing was done to yet (never saved, nothing to undo).
    pub fn is_untouched(&self) -> bool {
        self.project_path.is_none() && self.history.undo_label().is_none()
    }

    /// Changes Texture Set `set`'s resolution (per UDIM tile) outside the undo history: for
    /// fitting a new import to the graphics card, which undo should not bring back.
    pub fn set_resolution_unrecorded(
        &mut self,
        set: usize,
        resolution: [u32; 2],
    ) -> Result<(), String> {
        self.end_stroke();
        let id = self
            .project
            .texture_sets
            .get(set)
            .ok_or("There is no such Texture Set.")?
            .id;
        let (_, affected) = self
            .project
            .apply(Command::SetResolution {
                set: id,
                resolution,
            })
            .map_err(|e| e.to_string())?;
        self.refresh(affected);
        Ok(())
    }

    pub fn execute(&mut self, label: &str, cmd: Command) -> Result<(), String> {
        self.end_stroke();
        self.check_locks(&cmd)?;
        let affected = self
            .history
            .execute(&mut self.project, label, cmd)
            .map_err(|e| e.to_string())?;
        self.modified = true;
        self.refresh(affected);
        Ok(())
    }

    /// Applies `cmd` as no step of the history.
    fn apply_unrecorded(&mut self, cmd: Command) -> Result<(), String> {
        self.end_stroke();
        let (_, affected) = self.project.apply(cmd).map_err(|e| e.to_string())?;
        self.modified = true;
        self.refresh(affected);
        Ok(())
    }

    /// [`Workspace::execute`] for what is not an edit of the layers: locks do not hold it up.
    pub(crate) fn execute_whatever_is_locked(
        &mut self,
        label: &str,
        cmd: Command,
    ) -> Result<(), String> {
        self.end_stroke();
        let affected = self
            .history
            .execute(&mut self.project, label, cmd)
            .map_err(|e| e.to_string())?;
        self.modified = true;
        self.refresh(affected);
        Ok(())
    }

    /// Like [`Workspace::execute`] but merges a continuous gesture into one undo step; call
    /// [`Workspace::seal`] when the gesture ends.
    pub fn execute_merging(&mut self, label: &str, cmd: Command) -> Result<(), String> {
        self.end_stroke();
        self.check_locks(&cmd)?;
        let affected = self
            .history
            .execute_merging(&mut self.project, label, cmd)
            .map_err(|e| e.to_string())?;
        self.modified = true;
        self.refresh(affected);
        Ok(())
    }

    pub fn seal(&mut self) {
        self.history.seal();
    }

    /// Whether the next undo (or redo) rebuilds a Texture Set (see
    /// [`cadmium_document::History::next_rebuilds`]).
    pub fn undo_rebuilds(&self, redo: bool) -> bool {
        self.history.next_rebuilds(redo)
    }

    pub fn undo(&mut self) -> Option<String> {
        self.end_stroke();
        let label = self.history.undo_label().map(str::to_owned);
        match self.history.undo(&mut self.project) {
            Ok(Some(a)) => {
                self.modified = true;
                self.refresh(a);
                label
            }
            Ok(None) => None,
            Err(e) => Some(format!("Undo failed: {e}")),
        }
    }

    pub fn redo(&mut self) -> Option<String> {
        self.end_stroke();
        let label = self.history.redo_label().map(str::to_owned);
        match self.history.redo(&mut self.project) {
            Ok(Some(a)) => {
                self.modified = true;
                self.refresh(a);
                label
            }
            Ok(None) => None,
            Err(e) => Some(format!("Redo failed: {e}")),
        }
    }

    pub(crate) fn set_index(&self, id: cadmium_document::TextureSetId) -> Option<usize> {
        self.project.texture_sets.iter().position(|s| s.id == id)
    }

    /// Queues all of Texture Set `set` for compositing.
    pub(crate) fn recomposite(&mut self, set: usize) {
        self.pending.push((set, full_rect(&self.evaluators[set])));
    }

    /// Texture Set `set` as it is evaluated: with its linked copies put together.
    pub fn stack(&self, set: usize) -> &cadmium_document::TextureSet {
        stack_of(&self.linked, &self.project, set)
    }

    /// Brings the graphics card's copy of Texture Set `set` up to date, as it is shown now.
    pub fn sync_to(
        &mut self,
        gpu: &mut cadmium_gpu_compositor::GpuCompositor,
        set: usize,
    ) -> Result<(), cadmium_gpu_compositor::program::CompileError> {
        gpu.set_solo(set, self.solo_in(set));
        let stack = stack_of(&self.linked, &self.project, set);
        gpu.sync(
            set,
            stack,
            &mut self.evaluators[set],
            &self.surface,
            &self.bvh,
        )
    }

    /// Puts linked copies together again. Returns the Texture Sets in which that made a difference
    /// (their evaluators do not know yet).
    fn update_links(&mut self) -> Vec<usize> {
        let mut changed = Vec::new();
        if !self.project.needs_resolving() && self.linked.iter().all(Option::is_none) {
            return changed;
        }
        for i in 0..self.linked.len() {
            let new = self.project.resolved(i);
            if self.linked[i].as_deref() != new.as_ref() {
                self.linked[i] = new.map(std::sync::Arc::new);
                changed.push(i);
            }
        }
        changed
    }

    /// With paint on the GPU: queues the rasters of `set` that need painting again after what is
    /// queued already, from the bottom of the stack up.
    fn queue_replays(&mut self, set: usize) {
        if !self.gpu_painting {
            return;
        }
        let mut order = Vec::new();
        self.stack(set).walk(&mut |l, _| {
            order.push(l.id);
            order.extend(l.mask.iter().flat_map(|m| &m.effects).map(|e| e.id));
        });
        let mut replays = self.evaluators[set].take_replays();
        replays.sort_by_key(|(id, _)| order.iter().position(|o| o == id));
        for (raster, strokes) in replays {
            self.gpu_ops.push(GpuStrokeOp::Replay {
                set,
                raster,
                strokes,
            });
        }
    }

    pub(crate) fn refresh(&mut self, affected: Affected) {
        self.revision += 1;
        self.validate_selection();
        self.sync_alphas();
        self.check_solo();
        let mut relinked = self.update_links();
        if matches!(affected, Affected::Strokes { .. }) && !self.project.has_links() {
            // (Only the layer that was painted differs: nothing more is to be done for the others.)
            relinked.clear();
        }
        self.refresh_affected(affected);
        for i in relinked {
            let stack = stack_of(&self.linked, &self.project, i);
            let ev = &mut self.evaluators[i];
            ev.sync(&self.surface, &self.bvh, stack);
            ev.rebuild_changed(&self.surface, &self.bvh, stack);
            self.pending.push((i, full_rect(&self.evaluators[i])));
        }
        // (The evaluators know now which part of the model each texel is on.)
        self.update_hidden();
        self.sync_baked();
    }

    fn refresh_affected(&mut self, affected: Affected) {
        match affected {
            Affected::Bake { .. } | Affected::Resources | Affected::View => {}
            Affected::LayerContent { set, layer } => {
                if let Some(i) = self.set_index(set) {
                    self.rebuild_layer(i, layer, true);
                }
            }
            Affected::Strokes { set, layer } => {
                if let Some(i) = self.set_index(set) {
                    // On the GPU, replaying the strokes reports the texels that changed.
                    self.rebuild_layer(i, layer, !self.gpu_painting);
                }
            }
            Affected::Stack { set } | Affected::TextureSet { set } => {
                if let Some(i) = self.set_index(set) {
                    self.refresh_stack(i);
                }
            }
            Affected::Stacks => (0..self.evaluators.len()).for_each(|i| self.refresh_stack(i)),
            Affected::Uvs => {
                self.lay_out_again();
                (0..self.evaluators.len()).for_each(|i| self.refresh_stack(i));
            }
        }
    }

    /// Everything is to be shown afresh: whoever shows it is new.
    pub fn show_again(&mut self) {
        for i in 0..self.evaluators.len() {
            self.realloc.push(i);
            self.pending.push((i, full_rect(&self.evaluators[i])));
        }
    }

    /// Whether the texture of Texture Set `set` repeats beyond the square.
    pub fn repeats(&self, set: usize) -> bool {
        let of_set = |t: usize| {
            let m = self.surface.triangle_material[t] as usize;
            self.material_to_set.get(m) == Some(&Some(set))
        };
        let wraps = |m: &u32| self.material_to_set.get(*m as usize) == Some(&Some(set));
        self.udim_layout(set).is_none()
            && (self.surface.wraps.iter().any(wraps)
                || cadmium_renderer::uvs_repeat(
                    self.surface
                        .triangles
                        .iter()
                        .enumerate()
                        .filter(|(t, _)| of_set(*t))
                        .flat_map(|(_, tri)| tri.iter().map(|&i| self.surface.uvs[i as usize])),
                ))
    }

    /// The first triangle of scene object `object`.
    pub(crate) fn object_start(&self, object: usize) -> u32 {
        self.object_tri_offsets[object]
    }

    /// Brings Texture Set `i`'s evaluator in line with its layers, resolution and tiles.
    fn refresh_stack(&mut self, i: usize) {
        self.apply_tile_scales(i);
        let size = |ev: &SetEvaluator| (ev.map().width(), ev.map().height());
        let before = size(&self.evaluators[i]);
        let stack = stack_of(&self.linked, &self.project, i);
        self.evaluators[i].sync(&self.surface, &self.bvh, stack);
        if before != size(&self.evaluators[i]) {
            self.realloc.push(i);
        }
        self.pending.push((i, full_rect(&self.evaluators[i])));
        let s = &self.project.texture_sets[i];
        if self.active_set == i && self.active_layer.is_none_or(|l| s.layer(l).is_none()) {
            self.active_layer = s.layers.last().map(|l| l.id);
        }
    }

    /// Drops selections that no longer exist (after undo, delete, etc.).
    fn validate_selection(&mut self) {
        let set = &self.project.texture_sets[self.active_set];
        if self.active_layer.is_none_or(|l| set.layer(l).is_none()) {
            self.active_layer = set.layers.last().map(|l| l.id);
        }
        let owner_has_effect = |e: LayerId| {
            self.active_layer
                .and_then(|l| set.layer(l))
                .and_then(|l| l.mask.as_ref())
                .is_some_and(|m| m.effect(e).is_some())
        };
        if self.active_effect.is_some_and(|e| !owner_has_effect(e)) {
            self.active_effect = None;
        }
    }

    /// Re-evaluates `layer`; `recomposite` queues the whole Texture Set for compositing.
    fn rebuild_layer(&mut self, set: usize, layer: LayerId, recomposite: bool) {
        let stack = stack_of(&self.linked, &self.project, set);
        if let Some(l) = stack.layer(layer) {
            self.evaluators[set].rebuild_layer(&self.surface, &self.bvh, stack, l);
        }
        // Without recompositing, an empty region still brings the set to the next GPU sync.
        let rect = if recomposite {
            full_rect(&self.evaluators[set])
        } else {
            DirtyRect::EMPTY
        };
        self.pending.push((set, rect));
    }

    pub fn select_set(&mut self, set: usize) {
        if set < self.project.texture_sets.len() {
            self.active_set = set;
            self.active_layer = self.project.texture_sets[set].layers.last().map(|l| l.id);
            self.active_effect = None;
        }
    }

    pub fn add_layer(&mut self, fill: bool) -> Result<(), String> {
        let kind = if fill {
            NewLayer::Fill
        } else {
            NewLayer::Paint
        };
        self.add_new_layer(kind, None).map(|_| ())
    }

    pub fn add_group(&mut self) -> Result<(), String> {
        self.add_new_layer(NewLayer::Group, None).map(|_| ())
    }

    /// Adds a filter layer of `kind` above the active layer, changing every channel of the
    /// Texture Set.
    pub fn add_filter_layer(&mut self, kind: cadmium_document::FilterKind) -> Result<(), String> {
        self.add_new_layer(NewLayer::Filter(kind), None).map(|_| ())
    }

    /// Adds a layer of `kind` above the active layer, as one undo step, and returns its id.
    /// `name` replaces the usual name ("Layer 3", "Group", the filter's) unless it is blank.
    pub fn add_new_layer(&mut self, kind: NewLayer, name: Option<&str>) -> Result<LayerId, String> {
        let set = &self.project.texture_sets[self.active_set];
        let mut count = 0;
        set.walk(&mut |_, _| count += 1);
        let channels = set.channels.clone();
        let id = LayerId(self.project.allocate_id());
        let name = name.map(str::trim).filter(|n| !n.is_empty());
        let (label, layer) = match kind {
            NewLayer::Paint => (
                "Add paint layer",
                Layer::paint(id, name.unwrap_or(&format!("Layer {}", count + 1))),
            ),
            NewLayer::Fill => {
                let mut v = ChannelValues::new();
                v.insert(
                    Channel::BaseColor,
                    Channel::BaseColor.default_value().to_array(),
                );
                v.insert(Channel::Roughness, [0.5; 4]);
                v.insert(Channel::Metallic, [0.0; 4]);
                (
                    "Add fill layer",
                    Layer::fill(id, name.unwrap_or(&format!("Fill {}", count + 1)), v),
                )
            }
            NewLayer::Group => (
                "Add group",
                Layer::group(id, name.unwrap_or("Group"), Vec::new()),
            ),
            NewLayer::Filter(kind) => (
                "Add filter layer",
                Layer::filter(
                    id,
                    name.unwrap_or(kind.label()),
                    cadmium_document::LayerFilter::new(kind, channels),
                ),
            ),
        };
        self.insert_layer(label, layer)?;
        Ok(id)
    }

    /// Replaces filter layer `layer`'s filter (`merge`: part of a continuous edit).
    pub fn set_filter(
        &mut self,
        layer: LayerId,
        filter: cadmium_document::LayerFilter,
        merge: bool,
    ) -> Result<(), String> {
        filter.validate()?;
        let set = &self.project.texture_sets[self.active_set];
        if !matches!(
            set.layer(layer).map(|l| &l.content),
            Some(LayerContent::Filter { .. })
        ) {
            return Err("not a filter layer".into());
        }
        let cmd = Command::SetLayerContent {
            set: set.id,
            layer,
            content: LayerContent::Filter { filter },
        };
        if merge {
            self.execute_merging("Edit filter", cmd)
        } else {
            self.execute("Edit filter", cmd)
        }
    }

    /// Takes the regions to recomposite since the last call, merged per Texture Set. An empty
    /// region means the set needs a GPU sync only (its stroke replays report what changed).
    pub fn take_pending(&mut self) -> Vec<(usize, DirtyRect)> {
        let mut merged: Vec<(usize, DirtyRect)> = Vec::new();
        for (set, rect) in self.pending.drain(..) {
            match merged.iter_mut().find(|(s, _)| *s == set) {
                Some((_, r)) => *r = r.union(rect),
                None => merged.push((set, rect)),
            }
        }
        merged
    }

    /// Mesh size, used to scale brush radius defaults.
    pub fn model_size(&self) -> f32 {
        let (lo, hi) = self.surface.bounds();
        (hi - lo).length().max(1e-6)
    }

    pub fn display_name(&self) -> String {
        self.project_path
            .as_deref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Untitled".into())
    }
}

/// A detached bake of every Texture Set's mesh maps (see [`Workspace::bake_job`]).
pub struct BakeJob {
    surface: std::sync::Arc<SurfaceMesh>,
    bvh: std::sync::Arc<Bvh>,
    /// Relative high-poly and cage paths resolve against the project file.
    project_path: Option<PathBuf>,
    /// Bake the per-texel pass on the GPU (falling back to the CPU when it cannot).
    gpu: Option<std::sync::Arc<cadmium_gpu_compositor::GpuBaker>>,
    sets: Vec<BakeJobSet>,
    /// Bake only the texels of these paint-mesh objects (by name); the rest keep the previous
    /// bake. `None`: everything.
    objects: Option<Vec<String>>,
    /// Bake the maps that would stay as they are, too.
    everything: bool,
    /// Only read the maps that were baked elsewhere.
    pub(crate) only_imported: bool,
    /// What several jobs use together.
    shared: std::sync::Arc<BakeShared>,
    /// The maps are only wanted as they are, not as a project stores them.
    unstored: bool,
    /// Bake sources carried in the project, used when their files are missing.
    embedded: BakeSources,
    /// The model's UVs were folded or made here, which split vertices: a cage is split the same
    /// way, so that it still has the model's vertices.
    splitting: crate::uvs::Splitting,
}

struct BakeJobSet {
    id: TextureSetId,
    /// The UDIM tile sizes the bake's atlas has.
    tile_scales: std::collections::BTreeMap<u32, u8>,
    map: std::sync::Arc<cadmium_painting::TexelMap>,
    attrs: std::sync::Arc<cadmium_baking::SurfaceAttributes>,
    settings: BakeSettings,
    /// The material it is, and the pictures of maps that were baked elsewhere.
    material: u32,
    imported: ImportedMaps,
    /// The bake there is, and how it is stored.
    previous: Option<(
        std::sync::Arc<BakedMaps>,
        std::sync::Arc<cadmium_document::StoredBake>,
    )>,
    /// The skew map as painted (for every texel, 0 to 1) and what identifies it.
    skew: Option<(Vec<f32>, u64)>,
    /// The strokes it is painted with.
    skew_strokes: Vec<cadmium_painting::Stroke>,
    /// The texels to bake (`None`: all of them).
    texels: Option<Vec<bool>>,
}

/// The pictures of maps that were baked elsewhere.
type ImportedMaps =
    std::collections::BTreeMap<cadmium_document::MeshMapKind, crate::mesh_maps::Pictures>;

/// What the bakes of one export use together: high polys once read, and whether the meshes are
/// still those a Texture Set was baked from.
#[derive(Default)]
pub struct BakeShared {
    high_polys: std::sync::Mutex<HighPolys>,
    same: std::sync::Mutex<std::collections::HashMap<TextureSetId, bool>>,
}

/// High polys by the files they were read from.
type HighPolys = std::collections::HashMap<Vec<String>, std::sync::Arc<cadmium_baking::HighPoly>>;

impl std::fmt::Debug for BakeShared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BakeShared").finish_non_exhaustive()
    }
}

/// One Texture Set's finished bake: the maps and their stored (encoded) form.
pub struct FinishedBake {
    pub set: TextureSetId,
    /// The maps that were made; the rest is as it was.
    pub made: Vec<cadmium_document::MeshMapKind>,
    pub maps: std::sync::Arc<BakedMaps>,
    pub stored: cadmium_document::StoredBake,
}

/// The bakes of a [`BakeJob`] and what the artist should know about them.
pub struct BakeOutcome {
    pub bakes: Vec<FinishedBake>,
    /// Texture Sets nothing had to be made for.
    pub unchanged: usize,
    pub warnings: Vec<String>,
}

impl std::fmt::Debug for BakeJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BakeJob")
            .field("project_path", &self.project_path)
            .field("sets", &self.sets.len())
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for FinishedBake {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FinishedBake")
            .field("set", &self.set)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for BakeOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BakeOutcome")
            .field("bakes", &self.bakes.len())
            .field("warnings", &self.warnings)
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BakeFailure {
    Cancelled,
    Failed(String),
}

impl std::fmt::Display for BakeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BakeFailure::Cancelled => f.write_str("Baking canceled."),
            BakeFailure::Failed(e) => write!(f, "Baking failed: {e}"),
        }
    }
}

impl BakeJob {
    /// Bakes on the GPU with `baker`.
    pub fn use_gpu(&mut self, baker: std::sync::Arc<cadmium_gpu_compositor::GpuBaker>) {
        self.gpu = Some(baker);
    }

    /// Bakes only the texels of the paint-mesh objects named `objects`; the rest keep each
    /// Texture Set's previous bake. Unknown names are an error.
    pub fn only_objects(&mut self, objects: Vec<String>) -> Result<(), String> {
        if let Some(name) = objects
            .iter()
            .find(|n| !self.surface.object_names.contains(n))
        {
            return Err(format!("the model has no object \u{201c}{name}\u{201d}"));
        }
        self.objects = Some(objects);
        Ok(())
    }

    /// Bakes every map its Texture Set asks for, not only those that would come out different.
    pub fn everything(&mut self) {
        self.everything = true;
    }

    /// Only Texture Set `set`, with what the other bakes of an export have read already.
    pub(crate) fn only_set(&mut self, set: TextureSetId, shared: std::sync::Arc<BakeShared>) {
        self.sets.retain(|s| s.id == set);
        self.shared = shared;
    }

    /// Bakes the job's only Texture Set again at another size: on the texture of `ev` (with the
    /// layers `stack` on `surface`), the texels `texels`, the others being as in `maps`. The
    /// result is `None` when the meshes are not those the bake there is was made from.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn at_another_size(
        mut self,
        surface: &std::sync::Arc<SurfaceMesh>,
        bvh: &std::sync::Arc<Bvh>,
        ev: &SetEvaluator,
        stack: &cadmium_document::TextureSet,
        maps: std::sync::Arc<BakedMaps>,
        texels: Vec<bool>,
        progress: &cadmium_baking::Progress,
    ) -> Result<Option<std::sync::Arc<BakedMaps>>, BakeFailure> {
        let Some(mut set) = self.sets.pop() else {
            return Ok(None);
        };
        let Some((before, stored)) = set.previous.take() else {
            return Ok(None);
        };
        let known = self
            .shared
            .same
            .lock()
            .ok()
            .and_then(|s| s.get(&set.id).copied());
        let same = match known {
            Some(same) => same,
            None => {
                let mesh = mesh_fingerprint(&self.surface);
                let sources = self.sources_of(&set, mesh).map_err(BakeFailure::Failed)?;
                let same = cadmium_document::MeshMapKind::ALL
                    .into_iter()
                    .filter(|k| set.settings.baked_here().maps.get(*k))
                    .all(|k| before.made_from(k).sources == sources);
                if let Ok(mut all) = self.shared.same.lock() {
                    all.insert(set.id, same);
                }
                same
            }
        };
        if !same {
            return Ok(None);
        }
        self.surface = surface.clone();
        self.bvh = bvh.clone();
        set.tile_scales = effective_tile_scales(stack);
        set.map = ev.shared_map();
        set.attrs = ev.attributes().clone();
        set.previous = Some((maps, stored));
        set.skew = set.skew.map(|(_, fingerprint)| {
            let painted = ev.rasterize_coverage(surface, bvh, &set.skew_strokes);
            (painted, fingerprint)
        });
        set.texels = Some(texels);
        self.sets = vec![set];
        self.everything = true;
        self.unstored = true;
        let outcome = self.run(progress)?;
        Ok(outcome.bakes.into_iter().next().map(|b| b.maps))
    }

    /// What identifies the meshes `set` is baked from: the paint mesh (`mesh`), as it lies on its
    /// textures, and the contents of the high polys and the cage.
    fn sources_of(&self, set: &BakeJobSet, mesh: u64) -> Result<u64, String> {
        let mut hash = Hash::default();
        hash.word(mesh);
        hash.word(u64::from(set.map.width()) << 32 | u64::from(set.map.height()));
        for (tile, by) in &set.tile_scales {
            hash.word(u64::from(*tile) << 8 | u64::from(*by));
        }
        if set.settings.has_high_poly() {
            for stored in set.settings.high_poly.iter().chain(&set.settings.cage) {
                let path = resolve_source(self.project_path.as_deref(), stored);
                let read = if stored.starts_with(FIXTURE_PREFIX) || path.exists() {
                    read_mesh_files(&path)?.map(std::sync::Arc::new)
                } else {
                    self.embedded.get(stored).cloned()
                };
                match read {
                    Some(files) => {
                        for (name, bytes) in &files.files {
                            hash.bytes(name.as_bytes());
                            hash.bytes(bytes);
                        }
                    }
                    // (A demo mesh, or one that is not there, as loading it will say.)
                    None => hash.bytes(stored.as_bytes()),
                }
            }
        }
        Ok(hash.0.max(1))
    }

    /// The file to load for bake source `stored`: the file itself while it exists, else the
    /// copy carried in the project (written to a cache folder).
    fn resolve(&self, stored: &str) -> Result<PathBuf, String> {
        let path = resolve_source(self.project_path.as_deref(), stored);
        if path.exists() || stored.starts_with(FIXTURE_PREFIX) {
            return Ok(path);
        }
        match self.embedded.get(stored) {
            Some(files) => extract_mesh(files),
            None => Ok(path),
        }
    }

    /// Where the rays of Texture Set slot `set` start: the cage file, the automatic cage, or as far
    /// out as the settings say.
    pub(crate) fn cage(job: BakeJob, set: usize) -> Result<Vec<Vec3>, String> {
        use cadmium_baking::{HighPoly, Targets};
        let of = job.sets.get(set).ok_or("there is no such Texture Set")?;
        let s = &of.settings;
        let size = of.attrs.model_size();
        let reach = s.frontal_distance.max(1e-6) * size;
        if let Some(file) = &s.cage {
            return read_cage(&job.resolve(file)?, &job.splitting, &job.surface);
        }
        if !(s.auto_cage && s.has_high_poly()) {
            return Ok(cadmium_baking::plain_cage(
                &job.surface,
                reach,
                s.average_normals,
            ));
        }
        let mut scenes = Vec::new();
        for file in &s.high_poly {
            scenes.push(load_scene(&job.resolve(file)?)?.0);
        }
        let high = HighPoly::from_scenes(&scenes);
        let targets = Targets::new(
            &high,
            &job.surface,
            s.match_mode,
            &s.low_suffix,
            &s.high_suffix,
        );
        Ok(cadmium_baking::auto_cage(
            &job.surface,
            &targets,
            reach,
            size,
        ))
    }

    pub fn run(self, progress: &cadmium_baking::Progress) -> Result<BakeOutcome, BakeFailure> {
        use cadmium_baking::{BakeInput, HighPoly, Targets};
        let mut warnings = Vec::new();
        let objects: Option<Vec<bool>> = self.objects.as_ref().map(|names| {
            self.surface
                .object_names
                .iter()
                .map(|n| names.contains(n))
                .collect()
        });
        let mut bakes = Vec::new();
        let mut unchanged = 0;
        progress.begin("Looking for changes", 1);
        let mesh = mesh_fingerprint(&self.surface);
        for set in &self.sets {
            let all = &set.settings;
            // (What is from elsewhere is not baked: it is read, over the maps that are.)
            let mut own = all.baked_here();
            if self.only_imported {
                own.maps = cadmium_document::BakeMaps::NONE;
            }
            let s = &own;
            let previous = set.previous.as_ref().filter(|(maps, _)| {
                (maps.width, maps.height) == (set.attrs.width, set.attrs.height)
            });
            // (All of it is baked whatever it was made from, and nobody will ask.)
            let sources = if self.unstored {
                1
            } else {
                self.sources_of(set, mesh).map_err(BakeFailure::Failed)?
            };
            let painted = set.skew.as_ref().map_or(0, |(_, fingerprint)| *fingerprint);
            let plan = cadmium_baking::again::Plan::new(
                s,
                previous.map(|(maps, _)| &**maps),
                sources,
                s.skew_fingerprint(painted),
                self.everything,
            );
            let from_elsewhere: Vec<_> = set
                .imported
                .iter()
                .filter(|(kind, _)| {
                    let made = previous.map(|(maps, _)| maps.made_from(**kind).settings);
                    self.everything || made != Some(all.fingerprint(**kind))
                })
                .collect();
            if plan.is_empty() && from_elsewhere.is_empty() {
                unchanged += 1;
                // (The same meshes in other places: the bake is of those from now on.)
                if let Some((maps, stored)) = previous
                    && (stored.settings.high_poly != s.high_poly || stored.settings.cage != s.cage)
                {
                    bakes.push(FinishedBake {
                        set: set.id,
                        made: Vec::new(),
                        maps: maps.clone(),
                        stored: cadmium_document::StoredBake {
                            settings: all.clone(),
                            ..(**stored).clone()
                        },
                    });
                }
                continue;
            }
            let high = if s.has_high_poly() && plan.projects() {
                let known = self.shared.high_polys.lock().ok();
                if let Some(h) = known.and_then(|all| all.get(&s.high_poly).cloned()) {
                    Some(h)
                } else {
                    progress.begin("Loading the high poly", s.high_poly.len());
                    let mut scenes = Vec::new();
                    for file in &s.high_poly {
                        if progress.is_cancelled() {
                            return Err(BakeFailure::Cancelled);
                        }
                        let path = self.resolve(file).map_err(BakeFailure::Failed)?;
                        let (scene, _) = load_scene(&path).map_err(BakeFailure::Failed)?;
                        scenes.push(scene);
                        progress.advance(1);
                    }
                    let h = std::sync::Arc::new(HighPoly::from_scenes(&scenes));
                    if h.is_empty() {
                        return Err(BakeFailure::Failed(
                            "the high-poly meshes have no triangles".into(),
                        ));
                    }
                    // Another size or place (files in different units, usually) bakes nothing,
                    // and an empty map does not say why.
                    if let Some(w) = cadmium_baking::highpoly::mismatch_warning(
                        self.surface.bounds(),
                        h.bounds(),
                    ) {
                        warnings.push(w);
                    }
                    if let Ok(mut all) = self.shared.high_polys.lock() {
                        all.insert(s.high_poly.clone(), h.clone());
                    }
                    Some(h)
                }
            } else {
                None
            };
            let targets = high.as_ref().map(|h| {
                let t = Targets::new(
                    h,
                    &self.surface,
                    s.match_mode,
                    &s.low_suffix,
                    &s.high_suffix,
                );
                let unmatched = t.unmatched(&self.surface);
                if !unmatched.is_empty() {
                    warnings.push(format!(
                        "No high-poly part matches {} by name: nothing is baked there.",
                        unmatched.join(", ")
                    ));
                }
                t
            });
            let cage = match (&s.cage, &targets) {
                (Some(file), Some(_)) => {
                    let path = self.resolve(file).map_err(BakeFailure::Failed)?;
                    Some(
                        read_cage(&path, &self.splitting, &self.surface)
                            .map_err(BakeFailure::Failed)?,
                    )
                }
                (None, Some(targets)) if s.auto_cage => {
                    progress.begin("Fitting the cage", 1);
                    let size = set.attrs.model_size();
                    let reach = s.frontal_distance.max(1e-6) * size;
                    Some(cadmium_baking::auto_cage(
                        &self.surface,
                        targets,
                        reach,
                        size,
                    ))
                }
                _ => None,
            };
            // The skew map as the bake uses it: held back near hard edges.
            let skew_weights = match &set.skew {
                Some((painted, _)) => Some(
                    cadmium_baking::skew_weights(&self.surface, &set.attrs, painted, s, progress)
                        .map_err(|_| BakeFailure::Cancelled)?,
                ),
                None => None,
            };
            let skew = skew_weights.as_deref().zip(set.skew.as_ref()).map(
                |(weights, (_, fingerprint))| cadmium_baking::Skew {
                    weights,
                    fingerprint: *fingerprint,
                },
            );
            let input = BakeInput {
                surface: &self.surface,
                bvh: &self.bvh,
                map: &set.map,
                attrs: &set.attrs,
                settings: s,
                high: high.as_deref().zip(targets.as_ref()),
                cage: cage.as_deref(),
                previous: previous.map(|(maps, _)| &**maps),
                objects: objects.as_deref(),
                skew,
                texels: set.texels.as_deref(),
                high_unread: s.has_high_poly() && high.is_none(),
            };
            let bake = |input: &BakeInput| {
                let gpu = match &self.gpu {
                    Some(baker) => match baker.bake(input, progress) {
                        Ok(maps) => Some(maps),
                        Err(cadmium_gpu_compositor::GpuBakeError::Cancelled) => {
                            return Err(BakeFailure::Cancelled);
                        }
                        Err(e) => {
                            warnings.push(format!(
                                "GPU baking failed ({}). Baked on the CPU.",
                                match e {
                                    cadmium_gpu_compositor::GpuBakeError::TooLarge(why) => why,
                                    _ => "the device failed".into(),
                                }
                            ));
                            None
                        }
                    },
                    None => None,
                };
                match gpu {
                    Some(maps) => Ok(maps),
                    None => {
                        cadmium_baking::bake(input, progress).map_err(|_| BakeFailure::Cancelled)
                    }
                }
            };
            let mut maps = cadmium_baking::again::bake_changes(&input, &plan, bake)?;
            let mut made = plan.maps();
            for (kind, pictures) in from_elsewhere {
                progress.begin("Reading the maps from elsewhere", 1);
                let tiles = self.surface.udim_layout(set.material);
                crate::mesh_maps::read_into(&mut maps, *kind, pictures, tiles)
                    .map_err(BakeFailure::Failed)?;
                let from = cadmium_document::MadeFrom {
                    settings: all.fingerprint(*kind),
                    sources: 1,
                    skew: 0,
                };
                maps.made.insert(*kind, from);
                made.push(*kind);
            }
            maps.settings = all.clone();
            if self.only_imported
                && let Some((_, stored)) = previous
            {
                // (The maps that were baked are still those of the files from then.)
                maps.settings
                    .high_poly
                    .clone_from(&stored.settings.high_poly);
                maps.settings.cage.clone_from(&stored.settings.cage);
            }
            if self.unstored {
                bakes.push(FinishedBake {
                    set: set.id,
                    made,
                    maps: std::sync::Arc::new(maps),
                    stored: cadmium_document::StoredBake {
                        settings: all.clone(),
                        resolution: [set.attrs.width, set.attrs.height],
                        bounds: [0.0; 6],
                        maps: Vec::new(),
                        tile_scales: set.tile_scales.clone(),
                        skew: 0,
                        made: Default::default(),
                        turned: None,
                    },
                });
                continue;
            }
            progress.begin("Storing the maps", 1);
            let before = previous.map(|(_, stored)| (&**stored, made.as_slice()));
            let mut stored = maps.store_over(before).map_err(BakeFailure::Failed)?;
            stored.tile_scales = set.tile_scales.clone();
            bakes.push(FinishedBake {
                set: set.id,
                made,
                maps: std::sync::Arc::new(maps),
                stored,
            });
        }
        Ok(BakeOutcome {
            bakes,
            unchanged,
            warnings,
        })
    }
}

/// Tells contents apart: not for anything someone would want to forge.
#[derive(Default)]
struct Hash(u64);

impl Hash {
    fn word(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(23) ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 ^= self.0 >> 29;
    }

    fn bytes(&mut self, bytes: &[u8]) {
        self.word(bytes.len() as u64);
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.word(u64::from_le_bytes(word));
        }
    }

    fn floats(&mut self, values: &[f32]) {
        for pair in values.chunks(2) {
            let bits = |i: usize| pair.get(i).map_or(0, |v| u64::from(v.to_bits()));
            self.word(bits(0) << 32 | bits(1));
        }
    }
}

/// What identifies the paint mesh as a bake sees it: its shape, its parts and its UVs.
fn mesh_fingerprint(surface: &SurfaceMesh) -> u64 {
    let mut hash = Hash::default();
    for v in 0..surface.positions.len() {
        hash.floats(&surface.positions[v].to_array());
        hash.floats(&surface.normals[v].to_array());
        hash.floats(&surface.uvs[v].to_array());
    }
    for (t, corners) in surface.triangles.iter().enumerate() {
        let [a, b, c] = corners.map(u64::from);
        hash.word(a << 32 | b);
        let object = u64::from(surface.triangle_object[t]);
        hash.word(c << 32 | object);
        hash.word(u64::from(surface.triangle_material[t]));
    }
    for name in &surface.object_names {
        hash.bytes(name.as_bytes());
    }
    hash.0
}

/// How the stroke points of a project were moved to another mesh ([`reanchor_strokes`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Reanchored {
    /// On an object whose triangles are the ones they were: the same place on the same
    /// triangle, wherever it is now.
    pub exact: usize,
    /// On the nearest surface of their material.
    pub nearest: usize,
    /// Nothing near: left where they were.
    pub left: usize,
}

/// Moves every stroke point of `project` from the mesh `old_scene` (whose objects
/// `old_project` lists) onto `scene`, so that paint follows the surface when a project's mesh
/// is replaced by a revised one:
///
/// - a point painted on an object that is still there with the same triangles (its vertices
///   moved: the shape was edited, the topology kept) goes to the same place on the same
///   triangle;
/// - any other goes to the nearest point of the surfaces of its Texture Set's material, when
///   there is one within reach (four times the brush's radius, or a twentieth of the model's
///   size if that is more);
/// - else it stays, and paints what lies there, if anything does.
///
/// Strokes are re-rasterized from their points when the workspace is built, so this is all
/// that moving the paint takes.
pub(crate) fn reanchor_strokes(
    project: &mut Project,
    old_project: &Project,
    old_scene: &Scene,
    scene: &Scene,
    (surface, bvh): (SurfaceMesh, Bvh),
) -> Result<Reanchored, String> {
    let (lo, hi) = surface.bounds();
    let size = (hi - lo).length();
    // Old objects (by their place in the old project's table) that are in the new scene with
    // the triangles they had: (the new object, its index).
    let same = old_project
        .objects
        .iter()
        .map(|record| {
            let old = old_scene.objects.iter().find(|o| o.path == record.path)?;
            let (index, new) = scene
                .objects
                .iter()
                .enumerate()
                .find(|(_, o)| o.path == record.path)?;
            (old.triangles == new.triangles).then_some((index, new))
        })
        .collect();
    let numbers = Renumbering::new(old_scene, scene, &surface);
    let mesh = NewMesh { same, surface, bvh };
    let mut done = Reanchored::default();
    for set in &mut project.texture_sets {
        // A Texture Set whose material the new mesh does not have keeps its strokes as they
        // are: they are for the mesh that has it again.
        let Some(material) = scene
            .materials
            .iter()
            .position(|m| m.name == set.material)
            .map(|m| m as u32)
        else {
            continue;
        };
        set.for_each_stroke_mut(&mut |stroke| {
            if let Some(fill) = &mut stroke.options.fill {
                *fill = numbers.triangles(fill, |p| {
                    nearest_triangle(&mesh.bvh, &mesh.surface, p, size * 0.05, material)
                });
            }
            if let Some(hidden) = &mut stroke.options.hidden {
                *hidden = numbers.hidden(hidden);
            }
            let brush_radius = stroke.brush.radius;
            // The points of a path are moved as the stroke's samples are.
            let mut points: Vec<StrokeSample> = stroke
                .options
                .path
                .iter()
                .flat_map(|path| &path.points)
                .map(|p| StrokeSample {
                    position: p.position,
                    normal: p.normal,
                    view_dir: -p.normal,
                    pressure: 1.0,
                    time: 0.0,
                    surface: p.surface,
                    opacity: None,
                    segment_start: false,
                    uv: None,
                    tangent: None,
                    radius: None,
                })
                .collect();
            for sample in stroke.samples.iter_mut().chain(points.iter_mut()) {
                let reach = (4.0 * sample.radius.unwrap_or(brush_radius)).max(size * 0.05);
                match mesh.place(sample, reach, material) {
                    Found::Same => done.exact += 1,
                    Found::Nearest(_) => done.nearest += 1,
                    Found::Nothing => done.left += 1,
                }
            }
            if let Some(path) = &mut stroke.options.path {
                for (p, moved) in path.points.iter_mut().zip(&points) {
                    p.position = moved.position;
                    p.normal = moved.normal;
                    p.surface = moved.surface;
                }
            }
        });
    }
    reanchor_decals(project, old_project, old_scene, scene, &mesh, &numbers)?;
    Ok(done)
}

/// The triangles of `scene`, and what finds them.
fn surface_of(scene: &Scene, uv_set: usize) -> Result<(SurfaceMesh, Bvh), String> {
    let surface = SurfaceMesh::from_scene(scene, uv_set).map_err(|e| e.to_string())?;
    let triangles: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
        .map(|t| surface.triangle_positions(t))
        .collect();
    let bvh = Bvh::build(&triangles);
    Ok((surface, bvh))
}

/// The mesh that takes another's place.
struct NewMesh<'a> {
    /// Each object of the old project that is here with the triangles it had: its number here.
    same: Vec<Option<(usize, &'a cadmium_mesh::MeshObject)>>,
    surface: SurfaceMesh,
    bvh: Bvh,
}

/// Where a point of the old mesh is on the new one.
enum Found {
    /// At the same place of the same triangle.
    Same,
    /// On the nearest surface, this triangle.
    Nearest(u32),
    Nothing,
}

impl NewMesh<'_> {
    /// Moves `sample` of the old mesh to where it is on this one, on `material`.
    fn place(&self, sample: &mut StrokeSample, reach: f32, material: u32) -> Found {
        // The same place on the same triangle.
        let exact = sample.surface.and_then(|at| {
            let (index, object) = (*self.same.get(at.object as usize)?)?;
            let tri = object.triangles.get(at.triangle as usize)?;
            let m = object.world_from_object;
            let w = Vec3::from(at.barycentric);
            let corner = |k: usize| m.transform_point3(object.positions[tri[k] as usize]);
            let position = corner(0) * w.x + corner(1) * w.y + corner(2) * w.z;
            let normals = glam::Mat3::from_mat4(m).inverse().transpose();
            let normal = (0..3)
                .map(|k| {
                    object
                        .normals
                        .get(tri[k] as usize)
                        .copied()
                        .unwrap_or(Vec3::Z)
                        * w[k]
                })
                .sum::<Vec3>();
            let normal = (normals * normal).normalize_or(sample.normal);
            position
                .is_finite()
                .then_some((index as u32, position, normal))
        });
        if let Some((object, position, normal)) = exact {
            sample.position = position;
            sample.normal = normal;
            if let Some(at) = &mut sample.surface {
                at.object = object;
            }
            return Found::Same;
        }
        // The nearest surface of the material, within reach. (The link to a triangle is of the
        // old mesh either way.)
        sample.surface = None;
        let near = nearest_triangle(&self.bvh, &self.surface, sample.position, reach, material);
        let Some(t) = near else {
            return Found::Nothing;
        };
        let [a, b, c] = self.surface.triangle_positions(t);
        let face = (b - a).cross(c - a).normalize_or(sample.normal);
        // Its own side of the surface stays its side.
        sample.normal = if face.dot(sample.normal) < 0.0 {
            -face
        } else {
            face
        };
        sample.position = cadmium_mesh::bvh::closest_point_on_triangle(sample.position, a, b, c);
        Found::Nearest(t)
    }
}

/// The shares of the corners of triangle `t` in its point `p`.
fn shares_at(surface: &SurfaceMesh, t: u32, p: Vec3) -> Vec3 {
    let [a, b, c] = surface.triangle_positions(t);
    crate::tools::barycentric(p, a, b, c)
}

/// Moves the decals of `project` (pictures laid once at a place, and warped ones) with the surface
/// they are on, as large as they were.
fn reanchor_decals(
    project: &mut Project,
    old_project: &Project,
    old_scene: &Scene,
    scene: &Scene,
    mesh: &NewMesh<'_>,
    numbers: &Renumbering<'_>,
) -> Result<(), String> {
    use cadmium_painting::{Ground, Repeat, TexturePlacement, TextureProjection, WarpFit};
    let is_decal = |p: &TexturePlacement| match p.projection {
        TextureProjection::Warp => true,
        TextureProjection::Planar => p.repeat == Repeat::Once,
        _ => false,
    };
    let mut any = false;
    for set in &mut project.texture_sets {
        set.for_each_placement_mut(&mut |p, _| any |= is_decal(p));
    }
    if !any {
        return Ok(());
    }
    let (surface, bvh) = surface_of(old_scene, old_project.mesh.uv_set as usize)?;
    let was = Ground::new(&surface, &bvh);
    let now = Ground::new(&mesh.surface, &mesh.bvh);
    let scale = was.size() / now.size();
    let slot = |scene: &Scene, name: &str| {
        let slot = scene.materials.iter().position(|m| m.name == name);
        slot.map(|m| m as u32)
    };
    for set in &mut project.texture_sets {
        let (Some(from), Some(to)) = (slot(old_scene, &set.material), slot(scene, &set.material))
        else {
            continue;
        };
        // Where a place at or near the surface goes, and how what is there turns.
        let reach = 0.05 * was.size();
        let carry = |p: Vec3| -> Option<(Vec3, glam::Quat)> {
            let t = nearest_triangle(&bvh, &surface, p, reach, from)?;
            let [a, b, c] = surface.triangle_positions(t);
            let q = cadmium_mesh::bvh::closest_point_on_triangle(p, a, b, c);
            let shares = shares_at(&surface, t, q);
            let normal = surface.interpolate_normal(t, shares);
            let object = surface.triangle_object[t as usize] as usize;
            let path = &old_scene.objects[object].path;
            let record = old_project.objects.iter().position(|o| o.path == *path)?;
            let mut sample = StrokeSample {
                position: q,
                normal,
                view_dir: -normal,
                pressure: 1.0,
                time: 0.0,
                surface: Some(SurfaceRef {
                    object: record as u32,
                    triangle: t - numbers.old_first[object],
                    barycentric: shares.to_array(),
                }),
                opacity: None,
                segment_start: false,
                uv: None,
                tangent: None,
                radius: None,
            };
            match mesh.place(&mut sample, 0.05 * now.size(), to) {
                Found::Nothing => return None,
                Found::Same => {}
                Found::Nearest(t) => {
                    let shares = shares_at(&mesh.surface, t, sample.position);
                    sample.normal = mesh.surface.interpolate_normal(t, shares);
                }
            }
            let turn = match (normal.try_normalize(), sample.normal.try_normalize()) {
                (Some(a), Some(b)) if a.dot(b) < 0.99999 => glam::Quat::from_rotation_arc(a, b),
                _ => glam::Quat::IDENTITY,
            };
            Some((sample.position + turn * (p - q), turn))
        };
        set.for_each_placement_mut(&mut |placement, warp| {
            if !is_decal(placement) {
                return;
            }
            let center = was.middle() + Vec3::from(placement.center) * was.size();
            // (Not near the surface: it stays where it is.)
            let (at, turn) = carry(center).unwrap_or((center, glam::Quat::IDENTITY));
            let still = |a: Vec3, b: Vec3| a.distance(b) < 1e-5 * was.size();
            let same_place = still(at, center)
                && turn == glam::Quat::IDENTITY
                && still(was.lo, now.lo)
                && still(was.hi, now.hi);
            let relative = |p: Vec3| ((p - now.middle()) / now.size()).to_array();
            if !same_place {
                placement.center = relative(at);
                placement.set_turn(turn * placement.turn());
                if placement.projection == TextureProjection::Planar {
                    placement.size *= scale;
                    placement.depth *= scale;
                }
            }
            let Some(grid) = warp
                .as_deref_mut()
                .filter(|_| placement.projection == TextureProjection::Warp)
            else {
                return;
            };
            if !same_place {
                grid.size = grid.size.map(|s| s * scale);
                grid.depth *= scale;
            }
            if !grid.moved {
                let mut fresh = grid.clone();
                crate::decals::lay_again(placement, &mut fresh, &now);
                // (Where nothing changed the grid stays as it is, to the last digit.)
                let near = |a: [f32; 3], b: [f32; 3]| Vec3::from(a).distance(b.into()) < 1e-5;
                let mut points = fresh.points.iter().zip(&grid.points);
                if !same_place || !points.all(|(a, b)| near(a.position, b.position)) {
                    *grid = fresh;
                }
                return;
            }
            for p in &mut grid.points {
                let old = was.middle() + Vec3::from(p.position) * was.size();
                let carried = if grid.fit == WarpFit::Flat {
                    None
                } else {
                    carry(old)
                };
                let (to, turned) = carried.unwrap_or((at + turn * (old - center), turn));
                if same_place && still(to, old) && turned == glam::Quat::IDENTITY {
                    continue;
                }
                p.position = relative(to);
                p.normal = (turned * Vec3::from(p.normal)).to_array();
            }
        });
    }
    Ok(())
}

/// The triangle of `material` nearest to `p`, within `reach` of it.
fn nearest_triangle(
    bvh: &Bvh,
    surface: &SurfaceMesh,
    p: Vec3,
    reach: f32,
    material: u32,
) -> Option<u32> {
    let mut best: Option<(f32, u32)> = None;
    bvh.for_each_in_sphere(p, reach, |t| {
        if surface.triangle_material[t as usize] != material {
            return;
        }
        let [a, b, c] = surface.triangle_positions(t);
        let q = cadmium_mesh::bvh::closest_point_on_triangle(p, a, b, c);
        let d = (q - p).length_squared();
        if best.is_none_or(|(best, _)| d < best) {
            best = Some((d, t));
        }
    });
    best.map(|(_, t)| t)
}

/// What the objects, triangles and materials of a mesh are called by number in the mesh that
/// replaces it. (Polygon fills keep triangles, and strokes what was hidden, by number.)
struct Renumbering<'a> {
    old: &'a Scene,
    /// The first triangle of each old object and of each new one.
    old_first: Vec<u32>,
    new_first: Vec<u32>,
    /// For each old object: the new one of its path, and whether its triangles are the same.
    objects: Vec<Option<(usize, bool)>>,
    materials: Vec<Option<u32>>,
    triangles: u32,
}

impl<'a> Renumbering<'a> {
    fn new(old: &'a Scene, new: &Scene, surface: &SurfaceMesh) -> Self {
        let first = |scene: &Scene| {
            let mut next = 0;
            scene
                .objects
                .iter()
                .map(|o| {
                    let first = next;
                    next += o.triangles.len() as u32;
                    first
                })
                .collect()
        };
        Renumbering {
            old,
            old_first: first(old),
            new_first: first(new),
            objects: old
                .objects
                .iter()
                .map(|o| {
                    let k = new.objects.iter().position(|n| n.path == o.path)?;
                    Some((k, new.objects[k].triangles == o.triangles))
                })
                .collect(),
            materials: old
                .materials
                .iter()
                .map(|m| {
                    let k = new.materials.iter().position(|n| n.name == m.name)?;
                    Some(k as u32)
                })
                .collect(),
            triangles: surface.triangles.len() as u32,
        }
    }

    /// The triangles `old` are now: the same ones of an object that kept its triangles, else
    /// those `nearest` to where they were.
    fn triangles(&self, old: &[u32], nearest: impl Fn(Vec3) -> Option<u32>) -> Vec<u32> {
        let mut out: Vec<u32> = old
            .iter()
            .filter_map(|&t| {
                let k = self.old_first.partition_point(|&f| f <= t).checked_sub(1)?;
                let object = self.old.objects.get(k)?;
                let local = t - self.old_first[k];
                let corners = object.triangles.get(local as usize)?;
                match self.objects[k] {
                    Some((new, true)) => Some(self.new_first[new] + local),
                    _ => {
                        let sum: Vec3 = corners.iter().map(|&i| object.positions[i as usize]).sum();
                        nearest(object.world_from_object.transform_point3(sum / 3.0))
                    }
                }
            })
            .filter(|&t| t < self.triangles)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    fn hidden(&self, old: &cadmium_painting::HiddenParts) -> cadmium_painting::HiddenParts {
        let object = |&o: &u32| Some((*self.objects.get(o as usize)?)?.0 as u32);
        let material = |&m: &u32| *self.materials.get(m as usize)?;
        let tile = |&[m, tile]: &[u32; 2]| Some([material(&m)?, tile]);
        cadmium_painting::HiddenParts {
            objects: old.objects.iter().filter_map(object).collect(),
            materials: old.materials.iter().filter_map(material).collect(),
            tiles: old.tiles.iter().filter_map(tile).collect(),
        }
        .sorted()
    }
}

/// Reads the cage mesh `path` for the paint mesh `low`, whose UVs may have been folded or made here:
/// the cage is split the same way (`splitting`), so that its vertices are split where the model's
/// were. The error says why it cannot be the cage.
pub(crate) fn read_cage(
    path: &Path,
    splitting: &crate::uvs::Splitting,
    low: &SurfaceMesh,
) -> Result<Vec<Vec3>, String> {
    let (mut scene, _) = load_scene(path)?;
    splitting.apply(&mut scene);
    cage_positions(&scene, low).map_err(|e| {
        if splitting.fold {
            format!("{e}. The model's UVs were folded into the 0\u{2013}1 square: the cage needs the same UVs as the model.")
        } else {
            e
        }
    })
}

/// The cage's vertex positions in world space, one per paint-mesh vertex. The cage must have
/// the paint mesh's topology (the same objects, vertices and triangles in the same order).
fn cage_positions(scene: &Scene, low: &SurfaceMesh) -> Result<Vec<Vec3>, String> {
    let mut positions = Vec::new();
    let mut triangles = Vec::new();
    for o in &scene.objects {
        let base = positions.len() as u32;
        let m = o.world_from_object;
        let mirrored = m.determinant() < 0.0;
        positions.extend(o.positions.iter().map(|&p| m.transform_point3(p)));
        triangles.extend(o.triangles.iter().map(|t| {
            let [a, b, c] = t.map(|i| i + base);
            if mirrored { [a, c, b] } else { [a, b, c] }
        }));
    }
    if positions.len() != low.positions.len() || triangles != low.triangles {
        return Err(format!(
            "the cage does not match the paint mesh ({} vertices and {} triangles; the paint mesh has {} and {})",
            positions.len(),
            triangles.len(),
            low.positions.len(),
            low.triangles.len()
        ));
    }
    Ok(positions)
}

/// Decodes the project's brush-alpha resources. Images that fail to decode are reported and
/// left out (strokes using them then stamp as round brushes).
fn build_alpha_library(project: &Project) -> (AlphaLibrary, Vec<String>) {
    let mut library = AlphaLibrary::default();
    let mut warnings = Vec::new();
    for r in &project.resources {
        if r.kind != ResourceKind::BrushAlpha {
            continue;
        }
        match cadmium_image_io::decode_alpha(&r.data) {
            Ok((w, h, luma)) => library.insert(r.id, AlphaImage::from_luma(w, h, &luma)),
            Err(e) => warnings.push(format!(
                "Brush alpha {:?} could not be decoded: {e}",
                r.name
            )),
        }
    }
    (library, warnings)
}

/// `command`, once `before` has put what it needs in the project.
fn after(mut before: Vec<Command>, command: Command) -> Command {
    if before.is_empty() {
        return command;
    }
    before.push(command);
    Command::Batch(before)
}

/// The project's images, decoded; those `before` has already are taken from it. Also says which
/// could not be decoded.
fn build_image_library(project: &Project, before: &ImageLibrary) -> (ImageLibrary, Vec<String>) {
    let mut library = ImageLibrary::default();
    let mut new = Vec::new();
    for r in &project.resources {
        if r.kind == ResourceKind::Image && !library.take_over(r.id, before) {
            new.push(r);
        }
    }
    let warnings = decode_images(&new, &mut library);
    (library, warnings)
}

/// An SVG file for the image library, which has it drawn at the sizes it is shown at.
#[derive(Debug)]
struct Vector(cadmium_image_io::VectorImage);

impl cadmium_painting::Drawing for Vector {
    fn fits(&self, width: u32, height: u32) -> bool {
        cadmium_image_io::VectorImage::fits(width, height)
    }

    fn draw(&self, width: u32, height: u32) -> Option<RgbaImage> {
        Some(RgbaImage {
            width,
            height,
            data: self.0.draw(width, height)?,
        })
    }
}

/// Decodes images into `library`; returns what could not be.
pub(crate) fn decode_images(new: &[&Resource], library: &mut ImageLibrary) -> Vec<String> {
    let mut warnings = Vec::new();
    // Large images take a while each: a few at a time.
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(6));
    for part in new.chunks(threads) {
        let decoded: Vec<_> = std::thread::scope(|scope| {
            let jobs: Vec<_> = part
                .iter()
                .map(|r| scope.spawn(|| cadmium_image_io::decode_image(&r.data)))
                .collect();
            jobs.into_iter().map(|j| j.join()).collect()
        });
        for (r, image) in part.iter().zip(decoded) {
            match image {
                Ok(Ok(i)) => {
                    library.insert(
                        r.id,
                        RgbaImage {
                            width: i.width,
                            height: i.height,
                            data: i.rgba,
                        },
                    );
                    if let Some(deep) = i.deep {
                        library.insert_deep(r.id, deep);
                    }
                    if cadmium_image_io::vector::is_svg(&r.data)
                        && let Ok(v) = cadmium_image_io::VectorImage::read(&r.data)
                    {
                        library.insert_drawing(r.id, std::sync::Arc::new(Vector(v)));
                    }
                }
                Ok(Err(e)) => {
                    warnings.push(format!("Image {:?} could not be decoded: {e}", r.name));
                }
                Err(_) => warnings.push(format!("Image {:?} could not be decoded.", r.name)),
            }
        }
    }
    warnings
}

/// Gives a layer subtree (and its mask effects) fresh ids from the project.
pub fn reassign_ids(layer: &mut Layer, project: &mut Project) {
    fn assign(
        layer: &mut Layer,
        project: &mut Project,
        map: &mut std::collections::HashMap<LayerId, LayerId>,
    ) {
        let new = LayerId(project.allocate_id());
        map.insert(layer.id, new);
        layer.id = new;
        if let Some(mask) = &mut layer.mask {
            for e in &mut mask.effects {
                e.id = LayerId(project.allocate_id());
            }
        }
        if let LayerContent::Group { children } = &mut layer.content {
            for c in children {
                assign(c, project, map);
            }
        }
    }
    // Anchors to layers inside the copy follow the copies.
    // So do linked copies of them.
    fn remap(layer: &mut Layer, map: &std::collections::HashMap<LayerId, LayerId>) {
        if let LayerContent::Linked { layer: of, .. } = &mut layer.content
            && let Some(&new) = map.get(of)
        {
            *of = new;
        }
        if let Some(mask) = &mut layer.mask {
            for e in &mut mask.effects {
                if let MaskEffectKind::Anchor { layer: target, .. } = &mut e.kind
                    && let Some(&new) = map.get(target)
                {
                    *target = new;
                }
            }
        }
        if let LayerContent::Group { children } = &mut layer.content {
            for c in children {
                remap(c, map);
            }
        }
    }
    let mut map = std::collections::HashMap::new();
    assign(layer, project, &mut map);
    remap(layer, &map);
}

/// [`Workspace::stack`], leaving the workspace's other fields free.
pub(crate) fn stack_of<'a>(
    linked: &'a [Option<std::sync::Arc<cadmium_document::TextureSet>>],
    project: &'a Project,
    set: usize,
) -> &'a cadmium_document::TextureSet {
    match linked.get(set) {
        Some(Some(stack)) => stack,
        _ => &project.texture_sets[set],
    }
}

/// Why a locked layer (or one in a locked group) is not changed.
pub(crate) fn locked(layer: &Layer) -> String {
    format!("\u{201c}{}\u{201d} is locked.", layer.props.name)
}

fn full_rect(ev: &SetEvaluator) -> DirtyRect {
    DirtyRect {
        x0: 0,
        y0: 0,
        x1: ev.map().width(),
        y1: ev.map().height(),
    }
}

fn is_material_used(scene: &Scene, name: &str) -> bool {
    let Some(index) = scene.materials.iter().position(|m| m.name == name) else {
        return false;
    };
    scene
        .objects
        .iter()
        .any(|o| o.triangle_material.contains(&(index as u32)))
}

/// Where bake source `stored` (a high poly or cage path as the bake settings keep it) is on
/// disk: relative paths resolve against the project file.
pub(crate) fn resolve_source(project: Option<&Path>, stored: &str) -> PathBuf {
    let p = Path::new(stored);
    match project {
        Some(project) if !stored.starts_with(FIXTURE_PREFIX) => {
            cadmium_project_io::resolve_relative(project, p)
        }
        _ => p.to_owned(),
    }
}

/// Imports a mesh file or builds a named fixture. Returns the scene and the file hash.
/// Reads the files importing `path` uses, to embed them in the project (`None` for demo
/// meshes).
fn read_mesh_files(path: &Path) -> Result<Option<cadmium_project_io::MeshFiles>, String> {
    if path.to_string_lossy().starts_with(FIXTURE_PREFIX) {
        return Ok(None);
    }
    let dir = path.parent().unwrap_or(Path::new("."));
    let mut files = Vec::new();
    for f in import::source_files(path) {
        let bytes = std::fs::read(&f).map_err(|e| format!("{}: {e}", f.display()))?;
        let name = f
            .strip_prefix(dir)
            .unwrap_or(&f)
            .components()
            .map(|c| c.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        files.push((name, bytes));
    }
    let main = files.first().map(|(n, _)| n.clone()).unwrap_or_default();
    Ok(Some(cadmium_project_io::MeshFiles { main, files }))
}

/// Writes an embedded mesh to a cache folder (named by its content) and returns the path of its
/// main file, for importing.
pub(crate) fn extract_mesh(files: &cadmium_project_io::MeshFiles) -> Result<PathBuf, String> {
    use sha2::Digest;
    // (It is one of them, whose names are looked at below: another could be any file there is.)
    if !files.files.iter().any(|(name, _)| *name == files.main) {
        return Err(format!("the embedded mesh has no file {:?}", files.main));
    }
    let mut hasher = sha2::Sha256::new();
    for (name, bytes) in &files.files {
        hasher.update(name.as_bytes());
        hasher.update(bytes);
    }
    let key: String = hasher
        .finalize()
        .iter()
        .take(12)
        .map(|b| format!("{b:02x}"))
        .collect();
    let dir = std::env::temp_dir().join("cadmium-mesh-cache").join(key);
    for (name, bytes) in &files.files {
        let rel = Path::new(name);
        // (Only Windows sees a drive in `C:/x`; what one system refuses, all do.)
        let drive = matches!(name.as_bytes(), [d, b':', ..] if d.is_ascii_alphabetic());
        if drive
            || rel.is_absolute()
            || rel
                .components()
                .any(|c| !matches!(c, std::path::Component::Normal(_)))
        {
            return Err(format!(
                "the embedded mesh file name {name:?} is not allowed"
            ));
        }
        let path = dir.join(rel);
        if std::fs::metadata(&path).is_ok_and(|m| m.len() == bytes.len() as u64) {
            continue;
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(dir.join(&files.main))
}

pub(crate) fn load_scene(path: &Path) -> Result<(Scene, String), String> {
    let s = path.to_string_lossy();
    if let Some(name) = s.strip_prefix(FIXTURE_PREFIX) {
        let scene = fixtures::by_name(name).ok_or_else(|| {
            format!(
                "Unknown demo mesh `{name}`. Available: {}",
                fixtures::NAMES.join(", ")
            )
        })?;
        return Ok((scene, String::new()));
    }
    let scene = import::import(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let sha = cadmium_project_io::hash_file(path).map_err(|e| e.to_string())?;
    Ok((scene, sha))
}

/// Loads the scene an existing project was painted on. An OBJ file whose materials no material
/// library defined used to be read with all of them as one material, "default"; a project
/// saved from such an import names its Texture Sets that way, so its mesh is read that way
/// again (when that matches more of its Texture Sets).
fn load_scene_for(path: &Path, project: &Project) -> Result<(Scene, String), String> {
    let (mut scene, sha) = load_scene(path)?;
    // (Folded as when the project was made: its Texture Sets are of the folded layout.)
    if project.mesh.fold_uvs {
        scene.fold_uvs(project.mesh.uv_set as usize, project.mesh.cut_uvs);
    }
    let matched = |scene: &Scene| {
        project
            .texture_sets
            .iter()
            .filter(|set| scene.materials.iter().any(|m| m.name == set.material))
            .count()
    };
    let is_obj = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("obj"));
    if is_obj
        && matched(&scene) < project.texture_sets.len()
        && let Ok(mut old) = import::import_obj_library_materials(path)
        && matched(&old) > matched(&scene)
    {
        if project.mesh.fold_uvs {
            old.fold_uvs(project.mesh.uv_set as usize, project.mesh.cut_uvs);
        }
        return Ok((old, sha));
    }
    Ok((scene, sha))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The files a project carries go into a folder of their own, and its mesh is one of them.
    #[test]
    fn embedded_meshes_name_no_files_elsewhere() {
        let files = |main: &str, names: &[&str]| cadmium_project_io::MeshFiles {
            main: main.into(),
            files: names
                .iter()
                .map(|n| ((*n).to_owned(), b"o x".to_vec()))
                .collect(),
        };
        for (main, names) in [
            ("../../secret.obj", vec!["a.obj"]),
            ("../a.obj", vec!["../a.obj"]),
            ("a.obj", vec!["a.obj", "b/../../c.mtl"]),
            ("C:/Windows/win.ini", vec!["C:/Windows/win.ini"]),
            ("/etc/passwd", vec!["/etc/passwd"]),
        ] {
            assert!(
                extract_mesh(&files(main, &names)).is_err(),
                "{main} {names:?}"
            );
        }
        let good = extract_mesh(&files("a.obj", &["a.obj", "tex/a.mtl"])).expect("written");
        assert!(good.is_file() && good.starts_with(std::env::temp_dir()));
        assert!(good.with_file_name("tex").join("a.mtl").is_file());
    }

    /// A project saved when an OBJ without its material library was read as one "default"
    /// material still opens with its Texture Set on the whole model.
    #[test]
    fn projects_from_before_usemtl_names_keep_their_texture_sets() {
        let dir = tempfile::tempdir().expect("dir");
        let obj = dir.path().join("two.obj");
        std::fs::write(
            &obj,
            "o Quad\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl Red\nf 1/1 2/2 3/3\nusemtl Blue\nf 1/1 3/3 4/4\n",
        )
        .expect("obj");
        // Now: a Texture Set per material name.
        let mut ws = Workspace::new_project(&obj.to_string_lossy(), 32).expect("new");
        let names: Vec<&str> = ws
            .project
            .texture_sets
            .iter()
            .map(|s| s.material.as_str())
            .collect();
        assert_eq!(names, ["Red", "Blue"]);
        let path = dir.path().join("new.cdproj");
        ws.save(Some(&path)).expect("save");
        let (again, _) = Workspace::open_project(&path).expect("reopen");
        assert_eq!(again.material_to_set, [Some(0), Some(1)]);

        // Then: one Texture Set, "default", for everything.
        ws.project.texture_sets.truncate(1);
        ws.project.texture_sets[0].material = "default".into();
        let old = dir.path().join("old.cdproj");
        ws.save(Some(&old)).expect("save");
        let (opened, _) = Workspace::open_project(&old).expect("open old");
        assert_eq!(opened.scene.materials.len(), 1);
        assert_eq!(opened.scene.materials[0].name, "default");
        assert_eq!(opened.material_to_set, [Some(0)]);
    }

    #[test]
    fn new_imports_start_within_the_texel_budget() {
        let r2 = |r: u32| u64::from(r) * u64::from(r);
        // Ten 2048^2 sets: the largest are halved, first ones first, until the total fits.
        let start = vec![2048; 10];
        let res = fit_texel_budget(&start, |_, r| r2(r), IMPORT_TEXEL_BUDGET);
        let total: u64 = res.iter().map(|&r| r2(r)).sum();
        assert!(total <= IMPORT_TEXEL_BUDGET, "{res:?}");
        assert_eq!(
            res,
            [1024, 1024, 1024, 2048, 2048, 2048, 2048, 2048, 2048, 2048]
        );
        // Within the budget: unchanged.
        assert_eq!(
            fit_texel_budget(&[2048, 4096], |_, r| r2(r), IMPORT_TEXEL_BUDGET),
            [2048, 4096]
        );
        // A UDIM set of 40 tiles is the one lowered.
        let tiles = |i: usize| if i == 1 { 40 } else { 1 };
        let res = fit_texel_budget(&[2048, 2048], |i, r| tiles(i) * r2(r), IMPORT_TEXEL_BUDGET);
        assert_eq!(res, [2048, 512]);
        // Nothing goes below 256, even when the budget cannot be met.
        assert_eq!(fit_texel_budget(&[1024; 3], |_, r| r2(r), 1), [256; 3]);
    }
    use glam::Vec4;

    fn red() -> ChannelValues {
        let mut v = ChannelValues::new();
        v.insert(Channel::BaseColor, [1.0, 0.0, 0.0, 1.0]);
        v
    }

    /// Mesh files for the tests of replacing a project's mesh: a unit square of `n` * `n`
    /// quads in the plane z = 0 with the material `wall` (when given), and beside it one quad
    /// with the material `trim` (when given).
    pub(crate) fn wall_obj(
        dir: &Path,
        name: &str,
        n: u32,
        wall: Option<&str>,
        trim: Option<&str>,
    ) -> PathBuf {
        wall_obj_at(dir, name, n, wall, trim, Vec3::ZERO)
    }

    /// [`wall_obj`] with the wall moved by `shift`.
    pub(crate) fn wall_obj_at(
        dir: &Path,
        name: &str,
        n: u32,
        wall: Option<&str>,
        trim: Option<&str>,
        shift: Vec3,
    ) -> PathBuf {
        let mut obj = String::new();
        let mut count = 0;
        if let Some(material) = wall {
            for j in 0..=n {
                for i in 0..=n {
                    let (a, b) = (i as f32 / n as f32, j as f32 / n as f32);
                    obj += &format!(
                        "v {} {} {}\nvt {} {}\n",
                        a + shift.x,
                        b + shift.y,
                        shift.z,
                        0.1 + 0.8 * a,
                        0.1 + 0.8 * b
                    );
                }
            }
            obj += &format!("vn 0 0 1\nusemtl {material}\n");
            let w = n + 1;
            for j in 0..n {
                for i in 0..n {
                    let (a, b, c, d) = (
                        j * w + i + 1,
                        j * w + i + 2,
                        (j + 1) * w + i + 2,
                        (j + 1) * w + i + 1,
                    );
                    obj += &format!("f {a}/{a}/1 {b}/{b}/1 {c}/{c}/1 {d}/{d}/1\n");
                }
            }
            count = (n + 1) * (n + 1);
        }
        if let Some(material) = trim {
            obj += "v 2 0 0\nv 3 0 0\nv 3 1 0\nv 2 1 0\n";
            obj += "vt 0.1 0.1\nvt 0.9 0.1\nvt 0.9 0.9\nvt 0.1 0.9\nvn 0 0 1\n";
            let (v, n) = (count + 1, if wall.is_some() { 2 } else { 1 });
            obj += &format!(
                "usemtl {material}\nf {}/{}/{n} {}/{}/{n} {}/{}/{n} {}/{}/{n}\n",
                v,
                v,
                v + 1,
                v + 1,
                v + 2,
                v + 2,
                v + 3,
                v + 3
            );
        }
        let path = dir.join(name);
        std::fs::write(&path, obj).expect("write");
        path
    }

    /// Replacing a project's mesh with a revised one: the paint stays where the surface is,
    /// Texture Sets follow the materials, and a mesh that cannot be this project's is refused.
    #[test]
    fn a_revised_mesh_keeps_the_paint_and_follows_the_materials() {
        let dir = tempfile::tempdir().expect("dir");
        let first = wall_obj(dir.path(), "wall.obj", 1, Some("Wall"), None);
        let mut ws = Workspace::new_project(&first.to_string_lossy(), 64).expect("workspace");
        let at = |ws: &Workspace, x: f32, y: f32| {
            ws.pick(Vec3::new(x, y, 5.0), -Vec3::Z)
                .expect("on the mesh")
        };
        let colour = |ws: &Workspace, x: f32, y: f32| {
            ws.sample_material(&at(ws, x, y))
                .expect("a color")
                .base_color
        };
        let brush = BrushParams {
            radius: 0.15,
            hardness: 1.0,
            ..Default::default()
        };
        let hit = at(&ws, 0.5, 0.5);
        ws.begin_stroke(&hit, Tool::Paint, brush, red(), 1.0)
            .expect("paint");
        ws.end_stroke();
        assert!(colour(&ws, 0.5, 0.5)[0] > 0.9 && colour(&ws, 0.5, 0.5)[1] < 0.1);
        let wall = ws.project.texture_sets[0].clone();

        // Revised: the wall cut finer (other vertices, other triangles), and a trim beside it.
        let second = wall_obj(dir.path(), "wall2.obj", 4, Some("Wall"), Some("Trim"));
        let revised = ws.with_mesh(&second).expect("replaced");
        assert_eq!(revised.surface.triangles.len(), 4 * 4 * 2 + 2);
        let names: Vec<&str> = revised
            .project
            .texture_sets
            .iter()
            .map(|t| t.material.as_str())
            .collect();
        assert_eq!(names, ["Wall", "Trim"]);
        // The wall's Texture Set is the one it was, layer and stroke; the trim's is new.
        assert_eq!(revised.project.texture_sets[0].id, wall.id);
        let strokes_of = |ws: &Workspace| match &ws.project.texture_sets[0].layers[0].content {
            LayerContent::Paint { strokes } => strokes.clone(),
            _ => panic!("a paint layer"),
        };
        assert_eq!(revised.project.texture_sets[0].layers.len(), 1);
        assert_eq!(
            revised.project.texture_sets[0].layers[0].id,
            wall.layers[0].id
        );
        assert_eq!(strokes_of(&revised).len(), 1);
        assert_eq!(
            strokes_of(&revised)[0].samples.len(),
            strokes_of(&ws)[0].samples.len()
        );
        assert_eq!(revised.project.texture_sets[1].resolution, wall.resolution);
        assert_eq!(revised.project.id, ws.project.id, "the same project");
        assert_eq!(revised.project.mesh.path, second);
        assert_ne!(revised.project.mesh.sha256, ws.project.mesh.sha256);
        assert!(revised.project.validate().is_ok());
        // The paint is where it was, on the new triangles; nothing else is painted.
        let c = colour(&revised, 0.5, 0.5);
        assert!(c[0] > 0.9 && c[1] < 0.1, "still red at the center: {c:?}");
        assert!(colour(&revised, 0.1, 0.1)[1] > 0.15, "not in the corner");
        assert!(colour(&revised, 2.5, 0.5)[1] > 0.15, "nor on the trim");
        assert!(revised.modified && revised.history.undo_label().is_none());
        assert!(
            revised
                .notices
                .iter()
                .any(|n| n.contains("new material") && n.contains("Trim")),
            "{:?}",
            revised.notices
        );
        // The revised mesh can be painted, on both Texture Sets.
        let mut revised = revised;
        let hit = at(&revised, 2.5, 0.5);
        revised
            .begin_stroke(&hit, Tool::Paint, brush, red(), 1.0)
            .expect("paint the trim");
        revised.end_stroke();
        assert!(colour(&revised, 2.5, 0.5)[0] > 0.9);

        // A mesh without the wall: its Texture Set is kept (with its paint), and comes back.
        let third = wall_obj(dir.path(), "trim.obj", 1, None, Some("Trim"));
        let trimmed = revised.with_mesh(&third).expect("replaced");
        assert_eq!(trimmed.project.texture_sets.len(), 2);
        assert_eq!(
            trimmed.project.texture_sets[0].layers, revised.project.texture_sets[0].layers,
            "untouched while its material is away"
        );
        assert!(
            trimmed
                .notices
                .iter()
                .any(|n| n.contains("no material named Wall")),
            "{:?}",
            trimmed.notices
        );
        assert!(
            colour(&trimmed, 2.5, 0.5)[0] > 0.9,
            "the trim keeps its paint"
        );
        let back = trimmed.with_mesh(&second).expect("replaced");
        assert!(colour(&back, 0.5, 0.5)[0] > 0.9, "the wall's paint is back");
        assert!(back.notices.is_empty(), "{:?}", back.notices);

        // The paint follows the surface. The same triangles, moved a long way (the shape
        // edited, the topology kept): every point is where it was on its triangle.
        let colour_at = |ws: &Workspace, p: Vec3| {
            let hit = ws.pick(p + Vec3::Z * 9.0, -Vec3::Z).expect("on the mesh");
            ws.sample_material(&hit).expect("a color").base_color
        };
        let far = Vec3::new(3.0, -2.0, 1.5);
        let moved = wall_obj_at(dir.path(), "moved.obj", 1, Some("Wall"), None, far);
        let followed = ws.with_mesh(&moved).expect("replaced");
        let c = colour_at(&followed, Vec3::new(0.5, 0.5, 0.0) + far);
        assert!(
            c[0] > 0.9 && c[1] < 0.1,
            "the paint went with its triangle: {c:?}"
        );
        assert!(followed.notices.is_empty(), "{:?}", followed.notices);
        {
            let LayerContent::Paint { strokes } =
                &followed.project.texture_sets[0].layers[0].content
            else {
                panic!("a paint layer");
            };
            let sample = strokes[0].samples[0];
            assert!((sample.position - (Vec3::new(0.5, 0.5, 0.0) + far)).length() < 1e-4);
            assert!(sample.surface.is_some(), "still on its triangle");
        }
        // Other triangles, moved a little (more than the brush is wide): the nearest surface.
        let near = Vec3::new(0.0, 0.0, 0.25);
        let nudged = wall_obj_at(dir.path(), "nudged.obj", 4, Some("Wall"), None, near);
        let followed = ws.with_mesh(&nudged).expect("replaced");
        let c = colour_at(&followed, Vec3::new(0.5, 0.5, 0.0) + near);
        assert!(
            c[0] > 0.9 && c[1] < 0.1,
            "the paint is on the nearest surface: {c:?}"
        );
        assert!(followed.notices.is_empty(), "{:?}", followed.notices);
        // Other triangles, far away: nothing is near, the points stay, and that is said.
        let away = wall_obj_at(dir.path(), "away.obj", 4, Some("Wall"), None, far);
        let lost = ws.with_mesh(&away).expect("replaced");
        let c = colour_at(&lost, Vec3::new(0.5, 0.5, 0.0) + far);
        assert!(c[1] > 0.15, "no paint there: {c:?}");
        assert!(
            lost.notices
                .iter()
                .any(|n| n.contains("found no surface near them")),
            "{:?}",
            lost.notices
        );

        // What cannot be this project's mesh is refused, and says why.
        let other = wall_obj(dir.path(), "glass.obj", 1, Some("Glass"), None);
        let e = ws
            .with_mesh(&other)
            .expect_err("no material of the project's");
        assert!(
            e.contains("none of this project's materials") && e.contains("Glass"),
            "{e}"
        );
        assert!(ws.with_mesh(&dir.path().join("missing.obj")).is_err());
        let empty = dir.path().join("empty.obj");
        std::fs::write(&empty, "# nothing\n").expect("write");
        assert!(ws.with_mesh(&empty).is_err());
    }

    fn paint_line(ws: &mut Workspace) {
        let dir = -Vec3::Z;
        let hits: Vec<Hit> = (0..10)
            .filter_map(|i| ws.pick(Vec3::new(-0.3 + 0.06 * i as f32, 0.1, 5.0), dir))
            .collect();
        assert_eq!(hits.len(), 10);
        ws.begin_stroke(
            &hits[0],
            Tool::Paint,
            BrushParams {
                radius: 0.1,
                ..Default::default()
            },
            red(),
            1.0,
        )
        .expect("begin");
        for h in &hits[1..] {
            ws.continue_stroke(Some(h));
        }
        ws.end_stroke();
    }

    /// A front view of the cube fixture (whose +Z face is at z = 0.5).
    fn front_view() -> cadmium_painting::StrokeView {
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let view = glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y);
        let proj = glam::camera::rh::proj::directx::perspective(0.6, 1.0, 0.1, 100.0);
        cadmium_painting::StrokeView::new(proj * view, 1.0)
    }

    /// Applies one stroke along `xs` (at height `y`) on the cube's front face.
    fn tool_stroke(ws: &mut Workspace, spec: crate::tools::StrokeSpec, xs: &[f32], y: f32) {
        let hits: Vec<Hit> = xs
            .iter()
            .filter_map(|&x| ws.pick(Vec3::new(x, y, 5.0), -Vec3::Z))
            .collect();
        assert_eq!(hits.len(), xs.len());
        ws.begin_stroke_with(&hits[0], spec).expect("begin");
        for h in &hits[1..] {
            ws.continue_stroke(Some(h));
        }
        ws.end_stroke();
    }

    /// The tool strokes of `painting_tools_work_end_to_end`, using image `image`.
    fn apply_tools(ws: &mut Workspace, image: ResourceId) {
        use crate::tools::{FillMode, StrokeSpec};
        let view = Some(front_view());
        let brush = BrushParams {
            radius: 0.12,
            hardness: 0.7,
            ..Default::default()
        };
        let mut values = red();
        values.insert(Channel::Roughness, [0.2; 4]);
        let spec = |tool| StrokeSpec {
            view,
            ..StrokeSpec::new(tool, brush, values.clone(), 1.0)
        };
        let line: Vec<f32> = (0..=8).map(|i| -0.3 + 0.075 * i as f32).collect();
        // Projection of the imported image.
        let mut projection = spec(Tool::Paint);
        projection.options.projection = Some(cadmium_painting::Projection {
            space: Default::default(),
            images: [(Channel::BaseColor, image)].into(),
            placement: cadmium_painting::Placement {
                scale: 0.3,
                ..Default::default()
            },
        });
        tool_stroke(ws, projection, &line, 0.2);
        // A stencilled stroke.
        let mut stencilled = spec(Tool::Paint);
        stencilled.options.stencil = Some(cadmium_painting::Stencil {
            image,
            placement: cadmium_painting::Placement {
                scale: 0.2,
                tile: true,
                ..Default::default()
            },
            invert: false,
        });
        tool_stroke(ws, stencilled, &line, -0.2);
        // Clone the projected band down onto empty surface.
        let mut clone = spec(Tool::Clone);
        clone.options.clone_offset = [0.0, 0.17];
        tool_stroke(ws, clone, &line, 0.0);
        tool_stroke(ws, spec(Tool::Smudge), &[-0.2, -0.1, 0.0, 0.1], 0.2);
        tool_stroke(ws, spec(Tool::Blur), &line, -0.2);
        // Polygon fill of the quad under (0.35, -0.35).
        let hit = ws.pick(Vec3::new(0.35, -0.35, 5.0), -Vec3::Z).expect("hit");
        let mut fill = spec(Tool::Paint);
        fill.options.fill = Some(ws.fill_selection(hit.triangle, FillMode::Polygon));
        ws.begin_stroke_with(&hit, fill).expect("fill");
        ws.end_stroke();
    }

    /// A screen-sized brush records, per sample, the world radius that spans its screen size at
    /// that depth; a custom symmetry centre is stored in the stroke.
    #[test]
    fn screen_sized_brushes_and_symmetry_centres_are_recorded() {
        use crate::tools::StrokeSpec;
        let mut ws = Workspace::new_project("fixture:cube", 64).expect("workspace");
        let view = front_view();
        let mut spec = StrokeSpec {
            view: Some(view),
            ..StrokeSpec::new(Tool::Paint, BrushParams::default(), red(), 1.0)
        };
        spec.screen_radius = Some(0.1);
        spec.symmetry_center = Some(Vec3::new(0.2, 0.0, 0.0));
        spec.brush.symmetry.mirror = [true, false, false];
        tool_stroke(&mut ws, spec, &[-0.2, 0.0, 0.2], 0.0);
        let set = &ws.project.texture_sets[0];
        let layer = set.layer(ws.active_layer.expect("layer")).expect("layer");
        let LayerContent::Paint { strokes } = &layer.content else {
            panic!("paint layer")
        };
        let stroke = strokes.last().expect("stroke");
        assert_eq!(stroke.brush.symmetry.center, [0.2, 0.0, 0.0]);
        // front_view: eye at z = 5, fov 0.6; the face is at z = 0.5, 4.5 units away.
        let expected = 0.1 * 4.5 * (0.3f32).tan();
        for sample in &stroke.samples {
            let r = sample.radius.expect("radius recorded");
            assert!((r - expected).abs() / expected < 0.03, "{r} vs {expected}");
            assert!(sample.tangent.is_some(), "the U direction is recorded");
        }
    }

    /// Painting in the 2D view: strokes picked by texture coordinates paint the surface there
    /// (seamlessly: a dab at a UV seam also reaches the other island), projections land by UV,
    /// and the GPU workspace agrees.
    #[test]
    fn painting_in_the_2d_view() {
        use crate::tools::StrokeSpec;
        use cadmium_painting::StrokeView;
        fn paint_2d(ws: &mut Workspace, spec_for: &dyn Fn(f32) -> StrokeSpec, uvs: &[glam::Vec2]) {
            let hits: Vec<Hit> = uvs.iter().filter_map(|&uv| ws.pick_uv(0, uv)).collect();
            assert_eq!(hits.len(), uvs.len(), "every uv is on the surface");
            let spec = spec_for(ws.uv_scale(&hits[0]));
            ws.begin_stroke_with(&hits[0], spec).expect("begin");
            for h in &hits[1..] {
                ws.continue_stroke(Some(h));
            }
            ws.end_stroke();
        }
        let brush = BrushParams {
            radius: 0.1,
            hardness: 0.8,
            ..Default::default()
        };
        let red_spec = move |scale: f32| StrokeSpec {
            view: Some(StrokeView::uv(scale, 1.0)),
            ..StrokeSpec::new(Tool::Paint, brush, red(), 1.0)
        };
        let line = |a: glam::Vec2, b: glam::Vec2| -> Vec<glam::Vec2> {
            (0..=10).map(|i| a.lerp(b, i as f32 / 10.0)).collect()
        };
        let build = |ws: &mut Workspace| {
            assert!(
                ws.pick_uv(0, glam::Vec2::new(0.5, 0.5)).is_none(),
                "between islands"
            );
            let hit = ws
                .pick_uv(0, glam::Vec2::new(0.25, 0.5))
                .expect("left island");
            assert!((hit.position - Vec3::new(-0.5, 0.5, 0.0)).length() < 0.01);
            assert!((ws.uv_scale(&hit) - 0.8).abs() < 1e-3);
            // Along the left island's right edge, which is the 3D seam at x = 0.
            paint_2d(
                ws,
                &red_spec,
                &line(glam::Vec2::new(0.44, 0.35), glam::Vec2::new(0.44, 0.65)),
            );
            // A smudge dragged in the layout.
            let smudge = move |scale: f32| StrokeSpec {
                view: Some(StrokeView::uv(scale, 1.0)),
                ..StrokeSpec::new(Tool::Smudge, brush, red(), 1.0)
            };
            paint_2d(
                ws,
                &smudge,
                &line(glam::Vec2::new(0.42, 0.5), glam::Vec2::new(0.3, 0.5)),
            );
        };
        let mut cpu = Workspace::new_project("fixture:split_seam_plane", 128).expect("workspace");
        build(&mut cpu);
        let layer = cpu.active_layer.expect("layer");
        let px = |ws: &Workspace, uv: glam::Vec2| {
            let (w, h) = (
                ws.evaluators[0].map().width(),
                ws.evaluators[0].map().height(),
            );
            let t = (uv.y * h as f32) as u32 * w + (uv.x * w as f32) as u32;
            ws.evaluators[0]
                .raster(layer)
                .and_then(|r| r.channel(Channel::BaseColor))
                .map_or(Vec4::ZERO, |p| p[t as usize])
        };
        assert!(
            px(&cpu, glam::Vec2::new(0.44, 0.5)).w > 0.9,
            "painted where the layout was"
        );
        // The right island holds the other side of the seam (its u runs along 3D y, v along x).
        assert!(
            px(&cpu, glam::Vec2::new(0.75, 0.31)).w > 0.5,
            "and across the seam"
        );
        assert!(
            px(&cpu, glam::Vec2::new(0.36, 0.5)).w > 0.05,
            "smudged in the layout"
        );
        assert_eq!(cpu.undo().as_deref(), Some("Smudge stroke"));
        cpu.redo();

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("uv.cdproj");
        cpu.save(Some(&path)).expect("save");
        let (reopened, _) = Workspace::open_project(&path).expect("open");
        assert_eq!(
            reopened.evaluators[0].composite(&reopened.project.texture_sets[0], Channel::BaseColor),
            cpu.evaluators[0].composite(&cpu.project.texture_sets[0], Channel::BaseColor),
            "2D strokes replay identically"
        );

        let Some((_, device, queue)) = cadmium_gpu::test_device() else {
            eprintln!("no GPU adapter; skipping the GPU half");
            return;
        };
        let mut renderer = cadmium_renderer::Renderer::new(&device, &queue);
        let mut gpu = cadmium_gpu_compositor::GpuCompositor::new(&device, &queue);
        let mut ws =
            Workspace::new_project_for("fixture:split_seam_plane", 128, true).expect("workspace");
        renderer.set_mesh(&ws.surface, &ws.material_to_set);
        build(&mut ws);
        crate::session::composite_pending(&mut ws, &mut renderer, &mut gpu).expect("composite");
        let want = cpu.evaluators[0].composite(&cpu.project.texture_sets[0], Channel::BaseColor);
        let got = gpu.export_channel(0, Channel::BaseColor).expect("export");
        let worst = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (*a - *b).abs().max_element())
            .fold(0.0f32, f32::max);
        assert!(worst < 6e-3, "GPU: max difference {worst}");
    }

    /// Clone sampling all layers copies a lower layer's paint into the layer above, and follows
    /// later edits (and undos) of the lower layer; the GPU workspace does the same.
    #[test]
    fn sample_all_layers_reads_and_follows_the_stack_below() {
        use crate::tools::StrokeSpec;
        let frame = front_view().frame();
        let screen = |p: Vec3| frame.to_view(p).expect("visible");
        let line: Vec<f32> = (0..=8).map(|i| -0.3 + 0.075 * i as f32).collect();
        let color = |rgb: [f32; 3]| {
            let mut v = ChannelValues::new();
            v.insert(Channel::BaseColor, [rgb[0], rgb[1], rgb[2], 1.0]);
            v
        };
        let paint = |ws: &mut Workspace, rgb: [f32; 3], y: f32| {
            let spec = StrokeSpec {
                view: Some(front_view()),
                ..StrokeSpec::new(
                    Tool::Paint,
                    BrushParams {
                        radius: 0.12,
                        hardness: 0.8,
                        ..Default::default()
                    },
                    color(rgb),
                    1.0,
                )
            };
            tool_stroke(ws, spec, &line, y);
        };
        let clone = |ws: &mut Workspace, sample_all: bool| {
            let mut spec = StrokeSpec {
                view: Some(front_view()),
                ..StrokeSpec::new(
                    Tool::Clone,
                    BrushParams {
                        radius: 0.12,
                        hardness: 0.8,
                        ..Default::default()
                    },
                    color([1.0; 3]),
                    1.0,
                )
            };
            spec.options.sample_all = sample_all;
            spec.options.clone_offset =
                (screen(Vec3::new(0.0, 0.2, 0.5)) - screen(Vec3::new(0.0, -0.2, 0.5))).to_array();
            tool_stroke(ws, spec, &line, -0.2);
        };
        // The colour the top layer holds at the clone target.
        let target_color = |ws: &Workspace, layer: LayerId| -> Vec4 {
            let hit = ws.pick(Vec3::new(0.0, -0.2, 5.0), -Vec3::Z).expect("hit");
            let (set, x, y) = ws.hit_texel(&hit).expect("texel");
            let w = ws.evaluators[set].map().width();
            ws.evaluators[set]
                .raster(layer)
                .and_then(|r| r.channel(Channel::BaseColor))
                .map_or(Vec4::ZERO, |px| px[(y * w + x) as usize])
        };
        let build = |ws: &mut Workspace| -> (LayerId, LayerId) {
            let bottom = ws.active_layer.expect("layer");
            paint(ws, [1.0, 0.0, 0.0], 0.2);
            ws.add_layer(false).expect("layer");
            let top = ws.active_layer.expect("top");
            clone(ws, true);
            // Smudge and blur reading the stack below, away from the clone target.
            for (tool, y) in [(Tool::Smudge, 0.0), (Tool::Blur, 0.3)] {
                let mut spec = StrokeSpec {
                    view: Some(front_view()),
                    ..StrokeSpec::new(
                        tool,
                        BrushParams {
                            radius: 0.1,
                            ..Default::default()
                        },
                        color([1.0; 3]),
                        1.0,
                    )
                };
                spec.options.sample_all = true;
                tool_stroke(ws, spec, &[-0.2, -0.1, 0.0, 0.1], y);
            }
            (bottom, top)
        };

        let mut cpu = Workspace::new_project("fixture:cube", 64).expect("workspace");
        let (bottom, top) = build(&mut cpu);
        let c = target_color(&cpu, top);
        assert!(
            c.w > 0.95 && c.x > 0.9 && c.z < 0.1,
            "red copied from below: {c}"
        );
        // Without sampling all layers, the empty top layer has nothing to copy.
        let mut alone = Workspace::new_project("fixture:cube", 64).expect("workspace");
        paint(&mut alone, [1.0, 0.0, 0.0], 0.2);
        alone.add_layer(false).expect("layer");
        let alone_top = alone.active_layer.expect("top");
        clone(&mut alone, false);
        assert!(target_color(&alone, alone_top).w < 0.01);

        // Repainting the lower layer updates the clone; undo restores it.
        cpu.active_layer = Some(bottom);
        paint(&mut cpu, [0.0, 0.0, 1.0], 0.2);
        let c = target_color(&cpu, top);
        assert!(
            c.z > 0.9 && c.x < 0.1,
            "the clone follows the layer below: {c}"
        );
        assert_eq!(cpu.undo().as_deref(), Some("Paint stroke"));
        let c = target_color(&cpu, top);
        assert!(c.x > 0.9 && c.z < 0.1, "and its undo: {c}");
        // Hiding the lower layer leaves nothing to copy.
        let set_id = cpu.project.texture_sets[0].id;
        let mut props = cpu.project.texture_sets[0]
            .layer(bottom)
            .expect("bottom")
            .props
            .clone();
        props.visible = false;
        cpu.execute(
            "Hide",
            Command::SetLayerProps {
                set: set_id,
                layer: bottom,
                props: props.clone(),
            },
        )
        .expect("hide");
        assert!(
            target_color(&cpu, top).x < 0.6,
            "only the default base color is copied"
        );
        cpu.undo();
        assert!(target_color(&cpu, top).x > 0.9);

        // Saved and reopened, it replays identically.
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("below.cdproj");
        cpu.save(Some(&path)).expect("save");
        let (reopened, _) = Workspace::open_project(&path).expect("open");
        assert_eq!(
            reopened.evaluators[0].composite(&reopened.project.texture_sets[0], Channel::BaseColor),
            cpu.evaluators[0].composite(&cpu.project.texture_sets[0], Channel::BaseColor)
        );

        // The GPU workspace agrees at every step.
        let Some((_, device, queue)) = cadmium_gpu::test_device() else {
            eprintln!("no GPU adapter; skipping the GPU half");
            return;
        };
        let mut renderer = cadmium_renderer::Renderer::new(&device, &queue);
        let mut gpu = cadmium_gpu_compositor::GpuCompositor::new(&device, &queue);
        let mut ws = Workspace::new_project_for("fixture:cube", 64, true).expect("workspace");
        renderer.set_mesh(&ws.surface, &ws.material_to_set);
        let mut reference = Workspace::new_project("fixture:cube", 64).expect("workspace");
        let mut check = |ws: &mut Workspace, reference: &Workspace, what: &str| {
            crate::session::composite_pending(ws, &mut renderer, &mut gpu).expect("composite");
            let want = reference.evaluators[0]
                .composite(&reference.project.texture_sets[0], Channel::BaseColor);
            let got = gpu.export_channel(0, Channel::BaseColor).expect("export");
            let worst = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (*a - *b).abs().max_element())
                .fold(0.0f32, f32::max);
            // Smudge compounds half-float rounding (see the brush tests).
            assert!(worst < 6e-3, "{what}: max difference {worst}");
        };
        let (gb, _) = build(&mut ws);
        let (rb, _) = build(&mut reference);
        check(&mut ws, &reference, "cloned from below");
        ws.active_layer = Some(gb);
        reference.active_layer = Some(rb);
        paint(&mut ws, [0.0, 0.0, 1.0], 0.2);
        paint(&mut reference, [0.0, 0.0, 1.0], 0.2);
        check(&mut ws, &reference, "lower layer repainted");
        ws.undo();
        reference.undo();
        check(&mut ws, &reference, "undone");
    }

    /// Every painting tool through the workspace: projection of an imported image, stencil,
    /// clone, smudge, blur and polygon fill. Undo labels, save and reopen (identical replay),
    /// protection of images in use, and GPU painting against the CPU workspace.
    #[test]
    fn painting_tools_work_end_to_end() {
        let dir = tempfile::tempdir().expect("tempdir");
        let png = dir.path().join("photo.png");
        let data: Vec<f32> = (0..16 * 16)
            .flat_map(|i| {
                if i % 16 < 8 {
                    [0.9, 0.1, 0.1]
                } else {
                    [0.1, 0.2, 0.9]
                }
            })
            .collect();
        cadmium_image_io::write_png(
            &png,
            &cadmium_image_io::Image {
                width: 16,
                height: 16,
                layout: cadmium_image_io::Layout::Rgb,
                data,
            },
            cadmium_image_io::BitDepth::Eight,
        )
        .expect("png");
        let bytes = std::fs::read(&png).expect("read");

        let mut cpu = Workspace::new_project("fixture:cube", 64).expect("workspace");
        assert!(
            cpu.import_image(("bad", b"nope".to_vec()).into(), ReadAs::Color)
                .is_err()
        );
        let image = cpu
            .import_image(("photo", bytes.clone()).into(), ReadAs::Color)
            .expect("import");
        assert_eq!(
            cpu.import_image(("photo", bytes.clone()).into(), ReadAs::Color)
                .expect("again"),
            image
        );
        assert!(
            cpu.import_alpha(("photo", bytes.clone()).into()).is_err(),
            "one file is either an alpha or an image"
        );
        assert_eq!(cpu.image_resources().count(), 1);
        let before = cpu.evaluators[0].composite(&cpu.project.texture_sets[0], Channel::BaseColor);
        apply_tools(&mut cpu, image);
        let set = &cpu.project.texture_sets[0];
        let after = cpu.evaluators[0].composite(set, Channel::BaseColor);
        assert_ne!(before, after);
        // The projected image's two colours both landed.
        let reddish = after.iter().filter(|c| c.x > 0.6 && c.z < 0.3).count();
        let bluish = after.iter().filter(|c| c.z > 0.6 && c.x < 0.3).count();
        assert!(reddish > 20 && bluish > 20, "{reddish} {bluish}");
        assert!(cpu.remove_image(image).is_err(), "strokes use the image");

        // Save and reopen: every tool replays identically.
        let path = dir.path().join("tools.cdproj");
        cpu.save(Some(&path)).expect("save");
        let (reopened, warnings) = Workspace::open_project(&path).expect("open");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(reopened.project, cpu.project);
        for channel in [Channel::BaseColor, Channel::Roughness] {
            assert_eq!(
                reopened.evaluators[0].composite(&reopened.project.texture_sets[0], channel),
                cpu.evaluators[0].composite(&cpu.project.texture_sets[0], channel),
                "{channel:?} replays identically"
            );
        }

        // GPU painting does the same.
        if let Some((_, device, queue)) = cadmium_gpu::test_device() {
            let mut renderer = cadmium_renderer::Renderer::new(&device, &queue);
            let mut gpu = cadmium_gpu_compositor::GpuCompositor::new(&device, &queue);
            let mut ws = Workspace::new_project_for("fixture:cube", 64, true).expect("workspace");
            renderer.set_mesh(&ws.surface, &ws.material_to_set);
            let id = ws
                .import_image(("photo", bytes).into(), ReadAs::Color)
                .expect("import");
            apply_tools(&mut ws, id);
            crate::session::composite_pending(&mut ws, &mut renderer, &mut gpu).expect("composite");
            for channel in [Channel::BaseColor, Channel::Roughness] {
                let want = cpu.evaluators[0].composite(&cpu.project.texture_sets[0], channel);
                let got = gpu.export_channel(0, channel).expect("export");
                let worst = want
                    .iter()
                    .zip(&got)
                    .map(|(a, b)| (*a - *b).abs().max_element())
                    .fold(0.0f32, f32::max);
                // The smudge stroke compounds half-float rounding (see the brush tests).
                assert!(worst < 6e-3, "GPU {channel:?}: max difference {worst}");
            }
        } else {
            eprintln!("no GPU adapter; skipping the GPU half");
        }

        // Undo walks back through the tools by name; then the image can go.
        for label in [
            "Polygon fill",
            "Blur stroke",
            "Smudge stroke",
            "Clone stroke",
            "Paint stroke",
            "Projection stroke",
        ] {
            assert_eq!(cpu.undo().as_deref(), Some(label));
        }
        assert_eq!(
            cpu.evaluators[0].composite(&cpu.project.texture_sets[0], Channel::BaseColor),
            before
        );
        cpu.remove_image(image).expect("unused now");
        assert_eq!(cpu.image_resources().count(), 0);
        assert!(cpu.images().get(image).is_none());
        cpu.undo();
        assert!(cpu.images().get(image).is_some(), "undo restores the image");
    }

    /// UDIM tiles at mixed resolutions on the GPU match the CPU: the atlas is rebuilt, strokes
    /// replay into it, and a blurred mask blurs by each tile's own width.
    #[test]
    fn udim_tiles_of_mixed_size_match_on_the_gpu() {
        let Some((_, device, queue)) = cadmium_gpu::test_device() else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let mut renderer = cadmium_renderer::Renderer::new(&device, &queue);
        let mut gpu = cadmium_gpu_compositor::GpuCompositor::new(&device, &queue);
        let mut ws =
            Workspace::new_project_for("fixture:udim_plane", 128, true).expect("workspace");
        let mut cpu = Workspace::new_project("fixture:udim_plane", 128).expect("workspace");
        renderer.set_mesh(&ws.surface, &ws.material_to_set);
        crate::session::composite_pending(&mut ws, &mut renderer, &mut gpu).expect("composite");
        for w in [&mut ws, &mut cpu] {
            let hits: Vec<Hit> = (0..9)
                .filter_map(|i| w.pick(Vec3::new(0.8 + 0.05 * i as f32, 0.5, 5.0), -Vec3::Z))
                .collect();
            w.begin_stroke(
                &hits[0],
                Tool::Paint,
                BrushParams {
                    radius: 0.1,
                    ..Default::default()
                },
                red(),
                1.0,
            )
            .expect("begin");
            for h in &hits[1..] {
                w.continue_stroke(Some(h));
            }
            w.end_stroke();
            let set = w.project.texture_sets[0].id;
            for (tile, scale) in [(1002, 1), (1011, 1)] {
                w.execute(
                    "Tile resolution",
                    Command::SetTileScale { set, tile, scale },
                )
                .expect("scale");
            }
            let layer = w.active_layer.expect("layer");
            let (a, b) = (w.new_id(), w.new_id());
            let mut blur = cadmium_document::MaskEffect::blur(b);
            blur.kind = cadmium_document::MaskEffectKind::Blur { radius: 0.03 };
            let mask = Mask {
                effects: vec![
                    cadmium_document::MaskEffect::generator(
                        a,
                        cadmium_procedural::Generator::Noise(cadmium_procedural::NoiseMask {
                            scale: 0.05,
                            ..Default::default()
                        }),
                    ),
                    blur,
                ],
                ..Mask::new(cadmium_document::MaskBase::Black)
            };
            w.set_mask(layer, Some(mask), "Mask", false).expect("mask");
        }
        crate::session::composite_pending(&mut ws, &mut renderer, &mut gpu).expect("composite");
        assert_eq!(
            (
                ws.evaluators[0].map().width(),
                ws.evaluators[0].map().height()
            ),
            (256, 128)
        );
        let want = cpu.evaluators[0].composite(&cpu.project.texture_sets[0], Channel::BaseColor);
        let got = gpu.export_channel(0, Channel::BaseColor).expect("export");
        let worst = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (*a - *b).abs().max_element())
            .fold(0.0f32, f32::max);
        assert!(worst < 3e-3, "max difference {worst}");
        // Red reached both tiles.
        let red_in = |x0: u32, x1: u32, y1: u32| {
            (0..y1).any(|y| (x0..x1).any(|x| got[(y * 256 + x) as usize].x > 0.6))
        };
        let layout = ws.udim_layout(0).expect("udim").clone();
        let (x, _, w2, h2) = layout.tile_rect(layout.index(1002).expect("1002"), [128, 128]);
        assert_eq!((w2, h2), (64, 64));
        assert!(red_in(0, 128, 128), "1001");
        assert!(red_in(x, x + w2, h2), "1002");
    }

    /// GPU painting mode end to end (brush ops, composite, undo/redo replay, mask painting,
    /// export) against the CPU workspace doing the same edits.
    #[test]
    fn gpu_painting_matches_cpu_painting() {
        let Some((_, device, queue)) = cadmium_gpu::test_device() else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let mut renderer = cadmium_renderer::Renderer::new(&device, &queue);
        let mut gpu = cadmium_gpu_compositor::GpuCompositor::new(&device, &queue);
        let mut ws = Workspace::new_project_for("fixture:cube", 64, true).expect("workspace");
        let mut cpu = Workspace::new_project("fixture:cube", 64).expect("workspace");
        assert!(ws.gpu_painting() && !cpu.gpu_painting());
        renderer.set_mesh(&ws.surface, &ws.material_to_set);
        fn flush(
            ws: &mut Workspace,
            renderer: &mut cadmium_renderer::Renderer,
            gpu: &mut cadmium_gpu_compositor::GpuCompositor,
        ) {
            crate::session::composite_pending(ws, renderer, gpu).expect("composite");
        }
        flush(&mut ws, &mut renderer, &mut gpu);
        let compare = |gpu: &cadmium_gpu_compositor::GpuCompositor, cpu: &Workspace, what: &str| {
            for channel in [Channel::BaseColor, Channel::Roughness, Channel::Metallic] {
                let want = cpu.evaluators[0].composite(&cpu.project.texture_sets[0], channel);
                let got = gpu.export_channel(0, channel).expect("export");
                let worst = want
                    .iter()
                    .zip(&got)
                    .map(|(a, b)| (*a - *b).abs().max_element())
                    .fold(0.0f32, f32::max);
                if worst >= 3e-3 {
                    let bad: Vec<(usize, Vec4, Vec4)> = want
                        .iter()
                        .zip(&got)
                        .enumerate()
                        .filter(|(_, (a, b))| (**a - **b).abs().max_element() >= 3e-3)
                        .map(|(i, (a, b))| (i, *a, *b))
                        .collect();
                    println!(
                        "{what} {channel:?}: {} texels differ; first {:?}",
                        bad.len(),
                        &bad[..bad.len().min(6)]
                    );
                }
                assert!(worst < 3e-3, "{what} {channel:?}: max difference {worst}");
            }
        };

        // Content strokes.
        for w in [&mut ws, &mut cpu] {
            paint_line(w);
        }
        flush(&mut ws, &mut renderer, &mut gpu);
        compare(&gpu, &cpu, "painted");
        assert!(ws.take_gpu_ops().is_empty(), "ops were consumed");

        // Undo replays on the GPU; redo restores.
        for w in [&mut ws, &mut cpu] {
            assert_eq!(w.undo().as_deref(), Some("Paint stroke"));
        }
        flush(&mut ws, &mut renderer, &mut gpu);
        compare(&gpu, &cpu, "undone");
        for w in [&mut ws, &mut cpu] {
            w.redo();
        }
        flush(&mut ws, &mut renderer, &mut gpu);
        compare(&gpu, &cpu, "redone");

        // A black mask with a painted reveal.
        for w in [&mut ws, &mut cpu] {
            let layer = w.active_layer.expect("layer");
            let effect = w.new_id();
            let mask = Mask {
                effects: vec![cadmium_document::MaskEffect::paint(effect)],
                ..Mask::new(cadmium_document::MaskBase::Black)
            };
            w.set_mask(layer, Some(mask), "Add mask", false)
                .expect("mask");
            w.active_effect = Some(effect);
            paint_line(w);
        }
        flush(&mut ws, &mut renderer, &mut gpu);
        {
            let layer = ws.active_layer.expect("layer");
            let effect = ws.active_effect.expect("effect");
            for (id, ch) in [(layer, Channel::BaseColor), (effect, Channel::Opacity)] {
                let g = gpu.read_raster(0, id, ch).expect("gpu raster");
                let c = cpu.evaluators[0]
                    .raster(id)
                    .and_then(|r| r.channel(ch))
                    .expect("cpu raster");
                let worst = g
                    .iter()
                    .zip(c)
                    .map(|(a, b)| (*a - *b).abs().max_element())
                    .fold(0.0f32, f32::max);
                assert!(worst < 2e-3, "raster {id:?} {ch:?}: max difference {worst}");
            }
            let set = &ws.project.texture_sets[0];
            let (_, e) = set.mask_effect(effect).expect("effect");
            if let cadmium_document::MaskEffectKind::Paint { strokes } = &e.kind {
                let mut fresh = cadmium_painting::LayerRaster::new(64, 64);
                cadmium_painting::rasterize_strokes(
                    ws.evaluators[0].target(&ws.surface, &ws.bvh),
                    strokes,
                    &mut fresh,
                );
                let f = fresh.channel(Channel::Opacity).expect("fresh");
                let g = gpu
                    .read_raster(0, effect, Channel::Opacity)
                    .expect("gpu raster");
                let c = cpu.evaluators[0]
                    .raster(effect)
                    .and_then(|r| r.channel(Channel::Opacity))
                    .expect("cpu raster");
                let d = |x: &[Vec4], y: &[Vec4]| {
                    x.iter()
                        .zip(y)
                        .map(|(a, b)| (*a - *b).abs().max_element())
                        .fold(0.0f32, f32::max)
                };
                assert_eq!(strokes.len(), 1);
                assert!(
                    d(f, &g) < 2e-3,
                    "GPU mask raster differs from a fresh rasterization"
                );
                assert_eq!(
                    d(f, c),
                    0.0,
                    "CPU mask raster differs from a fresh rasterization"
                );
            }
        }
        compare(&gpu, &cpu, "masked");

        // Export through the GPU path writes the same files as the CPU path.
        let dir = tempfile::tempdir().expect("tempdir");
        let files = ws
            .export_with(dir.path(), &mut |set, c| gpu.export_channel(set, c))
            .expect("export");
        assert_eq!(files.len(), 10, "5 channels \u{d7} 2 Texture Sets");
    }

    #[test]
    fn live_stroke_commits_and_undo_restores_pixels() {
        let mut ws = Workspace::new_project("fixture:cube", 128).expect("workspace");
        let pristine = ws.take_pending();
        assert_eq!(pristine.len(), 2, "both Texture Sets composite initially");
        ws.evaluators[0].take_dirty_rasters();
        paint_line(&mut ws);
        assert!(ws.modified);
        let painted = ws.take_pending();
        assert_eq!(
            painted.len(),
            1,
            "only the painted Texture Set recomposites"
        );
        let dirty = ws.evaluators[0].take_dirty_rasters();
        assert_eq!(dirty.len(), 1, "the painted raster is marked for upload");
        assert!(!dirty[0].1.is_empty());

        let live_raster =
            ws.evaluators[0].composite(&ws.project.texture_sets[0], Channel::BaseColor);
        // Replaying the committed document from scratch must reproduce the live result exactly.
        let set = &ws.project.texture_sets[0];
        let mut fresh = SetEvaluator::new(&ws.surface, set, ws.evaluators[0].material);
        fresh.sync(&ws.surface, &ws.bvh, set);
        assert_eq!(live_raster, fresh.composite(set, Channel::BaseColor));

        assert_eq!(ws.undo().as_deref(), Some("Paint stroke"));
        let undone = ws.evaluators[0].composite(&ws.project.texture_sets[0], Channel::BaseColor);
        assert!(
            undone
                .iter()
                .all(|v| (v.x - Channel::BaseColor.default_value().x).abs() < 1e-6),
            "undo must clear the stroke"
        );
        ws.redo();
        assert_eq!(
            live_raster,
            ws.evaluators[0].composite(&ws.project.texture_sets[0], Channel::BaseColor)
        );
    }

    /// An imported alpha is embedded in the project, used by strokes, saved and reloaded, and
    /// protected from removal while strokes use it.
    #[test]
    fn imported_alpha_round_trips_and_is_protected() {
        let dir = tempfile::tempdir().expect("tempdir");
        // A 32x32 PNG: a white diagonal band on black.
        let png = dir.path().join("band.png");
        let data: Vec<f32> = (0..32 * 32i32)
            .map(|i| {
                if (i % 32 - i / 32).abs() < 6 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        cadmium_image_io::write_png(
            &png,
            &cadmium_image_io::Image {
                width: 32,
                height: 32,
                layout: cadmium_image_io::Layout::Gray,
                data,
            },
            cadmium_image_io::BitDepth::Eight,
        )
        .expect("png");
        let bytes = std::fs::read(&png).expect("read");
        let mut ws = Workspace::new_project("fixture:cube", 64).expect("workspace");
        assert!(
            ws.import_alpha(("bad", b"not an image".to_vec()).into())
                .is_err()
        );
        let id = ws
            .import_alpha(("band", bytes.clone()).into())
            .expect("import");
        assert_eq!(
            ws.import_alpha(("band", bytes).into()).expect("again"),
            id,
            "same file, same resource"
        );
        assert_eq!(ws.project.resources.len(), 1);
        assert!(
            ws.alphas()
                .get(cadmium_painting::BrushAlpha::Image(id))
                .is_some()
        );

        let hits: Vec<Hit> = (0..10)
            .filter_map(|i| ws.pick(Vec3::new(-0.3 + 0.06 * i as f32, 0.1, 5.0), -Vec3::Z))
            .collect();
        let brush = BrushParams {
            radius: 0.15,
            alpha: cadmium_painting::BrushAlpha::Image(id),
            ..Default::default()
        };
        ws.begin_stroke(&hits[0], Tool::Paint, brush, red(), 1.0)
            .expect("begin");
        for h in &hits[1..] {
            ws.continue_stroke(Some(h));
        }
        ws.end_stroke();
        assert!(ws.remove_alpha(id).is_err(), "in use");

        let path = dir.path().join("alpha.cdproj");
        ws.save(Some(&path)).expect("save");
        let (reopened, warnings) = Workspace::open_project(&path).expect("open");
        assert!(warnings.is_empty());
        assert_eq!(reopened.project, ws.project);
        let set = &ws.project.texture_sets[0];
        assert_eq!(
            ws.evaluators[0].composite(set, Channel::BaseColor),
            reopened.evaluators[0].composite(&reopened.project.texture_sets[0], Channel::BaseColor),
            "the stamp replays identically after reopening"
        );
        // A round brush paints differently: the alpha really shaped the stroke.
        let mut round = Workspace::new_project("fixture:cube", 64).expect("workspace");
        round
            .begin_stroke(
                &hits[0],
                Tool::Paint,
                BrushParams {
                    radius: 0.15,
                    ..Default::default()
                },
                red(),
                1.0,
            )
            .expect("begin");
        for h in &hits[1..] {
            round.continue_stroke(Some(h));
        }
        round.end_stroke();
        assert_ne!(
            round.evaluators[0].composite(&round.project.texture_sets[0], Channel::BaseColor),
            ws.evaluators[0].composite(set, Channel::BaseColor)
        );
        // Once the stroke is undone the alpha can go, and undo brings it back.
        assert_eq!(ws.undo().as_deref(), Some("Paint stroke"));
        ws.remove_alpha(id).expect("remove");
        assert!(ws.project.resources.is_empty());
        assert!(
            ws.alphas()
                .get(cadmium_painting::BrushAlpha::Image(id))
                .is_none()
        );
        ws.undo();
        assert!(
            ws.alphas()
                .get(cadmium_painting::BrushAlpha::Image(id))
                .is_some()
        );
    }

    #[test]
    fn save_and_reopen_fixture_project() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut ws = Workspace::new_project("fixture:cube", 64).expect("workspace");
        paint_line(&mut ws);
        let path = dir.path().join("demo.cdproj");
        ws.save(Some(&path)).expect("save");
        let (reopened, warnings) = Workspace::open_project(&path).expect("open");
        assert!(warnings.is_empty());
        assert_eq!(reopened.project, ws.project);
        let a = ws.evaluators[0].composite(&ws.project.texture_sets[0], Channel::BaseColor);
        let b =
            reopened.evaluators[0].composite(&reopened.project.texture_sets[0], Channel::BaseColor);
        assert_eq!(a, b);
        let files = reopened.export(&dir.path().join("tex")).expect("export");
        assert_eq!(files.len(), 10, "5 channels \u{d7} 2 Texture Sets");
    }

    /// Not a correctness test: per-frame CPU cost of a large-brush stroke (dab application),
    /// the scenario that froze the UI. Compositing runs on the GPU (`gpu_timing`). Run with
    /// `cargo test --release -p cadmium-core stroke_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn stroke_timing() {
        for (res, size) in [(2048, 0.05), (2048, 0.3)] {
            let mut ws = Workspace::new_project("fixture:uv_sphere", res).expect("workspace");
            let radius = size * ws.model_size();
            let hits: Vec<Hit> = (0..30)
                .filter_map(|i| ws.pick(Vec3::new(-0.6 + 0.04 * i as f32, 0.1, 5.0), -Vec3::Z))
                .collect();
            ws.begin_stroke(
                &hits[0],
                Tool::Paint,
                BrushParams {
                    radius,
                    ..Default::default()
                },
                red(),
                1.0,
            )
            .expect("begin");
            let mut worst = std::time::Duration::ZERO;
            for h in &hits[1..] {
                let t = std::time::Instant::now();
                ws.continue_stroke(Some(h));
                ws.advance_stroke(Some(STROKE_FRAME_BUDGET));
                worst = worst.max(t.elapsed());
            }
            let t = std::time::Instant::now();
            ws.end_stroke();
            println!(
                "{res}\u{b2} brush {:.0}% of model: worst frame {worst:?}; queued dabs at release took {:?}",
                size * 100.0,
                t.elapsed()
            );
        }
    }

    /// A quad facing +Z with UVs and a material library, as an OBJ next to its MTL.
    fn write_quad_obj(dir: &Path, z: f32) -> PathBuf {
        std::fs::write(dir.join("quad.mtl"), "newmtl Paint\nKd 1 1 1\n").expect("mtl");
        let obj = dir.join("quad.obj");
        std::fs::write(
            &obj,
            format!(
                "mtllib quad.mtl\no Quad\nv -1 -1 {z}\nv 1 -1 {z}\nv 1 1 {z}\nv -1 1 {z}\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\nusemtl Paint\nf 1/1/1 2/2/1 3/3/1 4/4/1\n"
            ),
        )
        .expect("obj");
        obj
    }

    /// Projects carry their mesh: with the source moved away or changed, reopening uses the
    /// embedded copy (and says so), and the painting is intact.
    /// A stroke's end tapers once the stroke is finished: what the layer then holds is what its
    /// strokes make when they are painted from the start, on the layer and on a mask, and undo
    /// and redo go by it.
    #[test]
    fn a_finished_stroke_is_painted_again_with_its_taper() {
        let mut ws = Workspace::new_project("fixture:split_seam_plane", 128).expect("workspace");
        let on = |ws: &Workspace, x: f32| {
            ws.pick(Vec3::new(x, 0.5, 5.0), -Vec3::Z)
                .expect("on the plane")
        };
        let brush = BrushParams {
            radius: 0.12,
            hardness: 0.9,
            size_fade_out: 5.0,
            ..Default::default()
        };
        let paint = |ws: &mut Workspace, channel: Channel| {
            let first = on(ws, -0.7);
            let mut values = ChannelValues::new();
            values.insert(channel, [1.0; 4]);
            ws.begin_stroke(&first, Tool::Paint, brush, values, 1.0)
                .expect("a stroke");
            for i in 1..=14 {
                let hit = on(ws, -0.7 + 0.1 * i as f32);
                ws.continue_stroke(Some(&hit));
                ws.advance_stroke(None);
            }
            // While it is painted its end is as wide as the rest.
            ws.release_stroke();
            ws.advance_stroke(None);
        };
        let shown = |ws: &Workspace| {
            ws.evaluators[0].composite(&ws.project.texture_sets[0], Channel::Roughness)
        };
        let at = |ws: &Workspace, map: &[glam::Vec4], x: f32, y: f32| {
            let hit = ws
                .pick(Vec3::new(x, y, 5.0), -Vec3::Z)
                .expect("on the plane");
            let (_, tx, ty) = ws.hit_texel(&hit).expect("a texel");
            map[(ty * 128 + tx) as usize].x
        };
        // The same strokes painted from the start.
        let reopened = |ws: &mut Workspace| {
            let dir = tempfile::tempdir().expect("dir");
            let file = dir.path().join("taper.cdproj");
            ws.save(Some(&file)).expect("saves");
            shown(&Workspace::open_project(&file).expect("opens").0)
        };
        let before = shown(&ws);
        paint(&mut ws, Channel::Roughness);
        let after = shown(&ws);
        // Full width at the start, hardly any at the end.
        assert!(at(&ws, &after, -0.5, 0.58) > 0.95);
        assert!(at(&ws, &after, 0.62, 0.58) < 0.7);
        ws.undo();
        assert_eq!(shown(&ws), before);
        ws.redo();
        assert_eq!(shown(&ws), after);
        assert_eq!(reopened(&mut ws), after);
        // On a mask that hides the layer but where it is painted.
        let layer = ws.active_layer.expect("a layer");
        let effect = ws.new_id();
        let mask = Mask {
            effects: vec![cadmium_document::MaskEffect::paint(effect)],
            ..Mask::new(cadmium_document::MaskBase::Black)
        };
        ws.set_mask(layer, Some(mask), "Add mask", false)
            .expect("a mask");
        assert!(at(&ws, &shown(&ws), -0.5, 0.5) < 0.9, "hidden");
        ws.active_effect = Some(effect);
        paint(&mut ws, Channel::Opacity);
        let masked = shown(&ws);
        assert!(at(&ws, &masked, -0.5, 0.58) > 0.95);
        assert!(at(&ws, &masked, 0.62, 0.58) < 0.7);
        assert_eq!(reopened(&mut ws), masked);
        let l = &ws.project.texture_sets[0].layers[0];
        for target in [StrokeTarget::Content, StrokeTarget::MaskEffect(effect)] {
            assert_eq!(l.strokes_of(target).map(<[_]>::len), Some(1), "{target:?}");
        }
    }

    #[test]
    fn projects_carry_their_mesh() {
        let src = tempfile::tempdir().expect("source dir");
        let obj = write_quad_obj(src.path(), 0.0);
        let mut ws = Workspace::new_project(&obj.to_string_lossy(), 64).expect("workspace");
        let brush = BrushParams {
            radius: 0.3,
            ..Default::default()
        };
        let spec = crate::tools::StrokeSpec::new(Tool::Paint, brush, red(), 1.0);
        tool_stroke(&mut ws, spec, &[-0.4, 0.0, 0.4], 0.0);
        let painted = ws.evaluators[0].composite(&ws.project.texture_sets[0], Channel::BaseColor);

        let out = tempfile::tempdir().expect("project dir");
        let path = out.path().join("carry.cdproj");
        ws.save(Some(&path)).expect("save");
        let names: Vec<String> = ws
            .embedded_mesh()
            .expect("embedded")
            .files
            .iter()
            .map(|(n, _)| n.clone())
            .collect();
        assert_eq!(names, ["quad.obj", "quad.mtl"]);

        // Unchanged source: opens from it, silently.
        let (back, warnings) = Workspace::open_project(&path).expect("open");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(back.project, ws.project);

        // The source changes (moved along Z): the embedded copy keeps the painting in place.
        write_quad_obj(src.path(), 0.5);
        let (back, warnings) = Workspace::open_project(&path).expect("open changed");
        assert!(
            warnings[0].contains("the copy stored in the project"),
            "{warnings:?}"
        );
        let again = back.evaluators[0].composite(&back.project.texture_sets[0], Channel::BaseColor);
        assert_eq!(again, painted);
        assert!(back.surface.positions.iter().all(|p| p.z == 0.0));

        // The source disappears: still opens.
        std::fs::remove_file(&obj).expect("remove source");
        let (back, warnings) = Workspace::open_project(&path).expect("open missing");
        assert!(warnings[0].contains("not found"), "{warnings:?}");
        assert_eq!(back.project, ws.project);
        // Saving again keeps carrying the mesh.
        let mut back = back;
        back.save(None).expect("resave");
        assert!(
            cadmium_project_io::load(&path)
                .expect("load")
                .mesh
                .is_some()
        );
    }

    /// Linking instead of embedding leaves the mesh out of the file.
    #[test]
    fn linked_meshes_stay_out_of_the_file() {
        let src = tempfile::tempdir().expect("source dir");
        let obj = write_quad_obj(src.path(), 0.0);
        let mut ws = Workspace::new_project(&obj.to_string_lossy(), 32).expect("workspace");
        ws.project.mesh.embed = false;
        let path = src.path().join("linked.cdproj");
        ws.save(Some(&path)).expect("save");
        assert!(
            cadmium_project_io::load(&path)
                .expect("load")
                .mesh
                .is_none()
        );
        std::fs::remove_file(&obj).expect("remove source");
        assert!(Workspace::open_project(&path).is_err());
    }

    /// High-poly bakes are stored in the project: undo and redo swap them, saving and
    /// reopening restores them without re-baking, and they export as PNGs.
    /// A UDIM Texture Set bakes over its whole atlas (every tile's cell gets ambient occlusion
    /// and curvature) and exports its mesh maps one file per tile.
    #[test]
    fn udim_sets_bake_every_tile_and_export_maps_per_tile() {
        let mut ws = Workspace::new_project("fixture:udim_plane", 32).expect("workspace");
        ws.bake_all(&cadmium_baking::Progress::default())
            .expect("bake");
        let baked = ws.evaluators[0].baked().expect("installed").clone();
        assert_eq!((baked.width, baked.height), (64, 64));
        let layout = ws.udim_layout(0).expect("udim").clone();
        let valid = ws.evaluators[0].attributes().valid.clone();
        for k in 0..layout.tiles.len() {
            let (x, y, w, h) = layout.tile_rect(k, [32, 32]);
            let covered = (y..y + h)
                .flat_map(|yy| (x..x + w).map(move |xx| (yy * 64 + xx) as usize))
                .filter(|&i| valid[i])
                .count();
            assert!(
                covered > 32 * 32 / 2,
                "tile {} has {covered} texels on the surface",
                layout.tiles[k]
            );
        }
        // The empty fourth cell has no surface.
        assert!((32..64).all(|y| (32..64).all(|x| !valid[(y * 64 + x) as usize])));
        let dir = tempfile::tempdir().expect("dir");
        let written = ws.export_mesh_maps(0, dir.path()).expect("export");
        assert_eq!(written.len(), cadmium_document::MeshMapKind::ALL.len() * 3);
        let ao = dir.path().join("Tiles_ambient_occlusion.1011.png");
        assert!(written.contains(&ao), "{written:?}");
        let img = cadmium_image_io::read_png(&ao).expect("read");
        assert_eq!((img.width, img.height), (32, 32));
    }

    #[test]
    fn high_poly_bakes_are_stored_undone_and_reopened() {
        let mut ws = Workspace::new_project("fixture:uv_sphere", 64).expect("workspace");
        let settings = BakeSettings {
            high_poly: vec!["fixture:cube".into()],
            frontal_distance: 0.3,
            rear_distance: 0.3,
            ao_rays: 8,
            thickness_rays: 4,
            ..Default::default()
        };
        let set_id = ws.project.texture_sets[0].id;
        ws.execute(
            "Bake settings",
            Command::SetBakeSettings {
                set: set_id,
                settings: settings.clone(),
            },
        )
        .expect("settings");
        assert_eq!(ws.bake_state(0), None);
        ws.bake_all(&cadmium_baking::Progress::default())
            .expect("bake");
        assert_eq!(ws.bake_state(0), Some(true));
        let baked = ws.evaluators[0].baked().expect("installed").clone();
        // The sphere inside a cube: the cube's flat faces tilt the sphere's normals.
        assert!(baked.has_normal_detail());
        assert!(ws.project.texture_sets[0].baked.is_some());

        assert!(ws.undo().is_some());
        assert!(ws.project.texture_sets[0].baked.is_none());
        assert!(ws.evaluators[0].baked().is_none());
        assert!(ws.redo().is_some());
        let redone = ws.evaluators[0].baked().expect("redone").clone();
        assert_eq!(redone.normal, baked.normal);

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("baked.cdproj");
        ws.save(Some(&path)).expect("save");
        let (back, _) = Workspace::open_project(&path).expect("open");
        assert_eq!(back.bake_state(0), Some(true));
        let reopened = back.evaluators[0].baked().expect("restored");
        assert_eq!(reopened.normal, baked.normal);
        assert_eq!(reopened.world_normal, baked.world_normal);
        assert_eq!(reopened.id, baked.id);

        let files = back.export_mesh_maps(0, dir.path()).expect("export");
        assert_eq!(files.len(), cadmium_document::MeshMapKind::ALL.len());
        for f in &files {
            let img = cadmium_image_io::read_png(f).expect("png");
            assert_eq!((img.width, img.height), (64, 64));
        }

        // A missing high poly fails the bake with its path in the message.
        let mut broken = settings;
        broken.high_poly = vec![dir.path().join("missing.obj").to_string_lossy().into()];
        ws.execute(
            "Bake settings",
            Command::SetBakeSettings {
                set: set_id,
                settings: broken,
            },
        )
        .expect("settings");
        let err = ws
            .bake_job()
            .run(&cadmium_baking::Progress::default())
            .expect_err("fails");
        assert!(err.to_string().contains("missing.obj"), "{err}");
    }

    /// With "Save in project", the high poly travels in the project: a reopened project bakes
    /// from the carried copy once the file is gone, and stops carrying it when switched off.
    #[test]
    fn embedded_high_polys_bake_without_their_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        // A cube around the unit sphere, as an OBJ file.
        let high = dir.path().join("high.obj");
        let mut obj = String::new();
        for i in 0..8 {
            let c = |b: usize| if i >> b & 1 == 1 { 1.2 } else { -1.2 };
            obj += &format!(
                "v {} {} {}
",
                c(0),
                c(1),
                c(2)
            );
        }
        for f in [
            [1, 3, 4, 2],
            [5, 6, 8, 7],
            [1, 2, 6, 5],
            [3, 7, 8, 4],
            [1, 5, 7, 3],
            [2, 4, 8, 6],
        ] {
            obj += &format!(
                "f {} {} {}
f {} {} {}
",
                f[0], f[1], f[2], f[0], f[2], f[3]
            );
        }
        std::fs::write(&high, obj).expect("obj");
        let mut ws = Workspace::new_project("fixture:uv_sphere", 32).expect("workspace");
        let set = ws.project.texture_sets[0].id;
        let settings = BakeSettings {
            high_poly: vec![high.to_string_lossy().into()],
            embed_sources: true,
            frontal_distance: 0.3,
            rear_distance: 0.3,
            ao_rays: 4,
            thickness_rays: 2,
            ..Default::default()
        };
        ws.execute(
            "Bake settings",
            Command::SetBakeSettings {
                set,
                settings: settings.clone(),
            },
        )
        .expect("settings");
        let path = dir.path().join("carried.cdproj");
        ws.save(Some(&path)).expect("save");
        std::fs::remove_file(&high).expect("remove the high poly");
        let (mut back, _) = Workspace::open_project(&path).expect("open");
        back.bake_all(&cadmium_baking::Progress::default())
            .expect("bakes from the carried copy");
        assert!(
            back.evaluators[0]
                .baked()
                .expect("baked")
                .has_normal_detail()
        );
        // Saved again with the file still gone: the copy is kept.
        back.save(None).expect("save again");
        let (mut again, _) = Workspace::open_project(&path).expect("open");
        again
            .bake_all(&cadmium_baking::Progress::default())
            .expect("still carried");
        // Switched off: no longer carried, so the bake needs the file.
        again
            .execute(
                "Bake settings",
                Command::SetBakeSettings {
                    set,
                    settings: BakeSettings {
                        embed_sources: false,
                        ..settings
                    },
                },
            )
            .expect("settings");
        again.save(None).expect("save");
        let (mut last, _) = Workspace::open_project(&path).expect("open");
        let err = last
            .bake_all(&cadmium_baking::Progress::default())
            .expect_err("the file is needed");
        assert!(err.contains("high.obj"), "{err}");
    }

    /// Picking an ID colour from the model fills a Color selection generator's slot with the
    /// baked ID map's colour there, and the mask then selects that part.
    #[test]
    fn id_colours_are_picked_from_the_model() {
        let mut ws = Workspace::new_project("fixture:cube", 32).expect("workspace");
        ws.bake_all(&cadmium_baking::Progress::default())
            .expect("bake");
        let layer_id = ws.new_id();
        let effect_id = ws.new_id();
        let layer = Layer {
            mask: Some(Mask {
                effects: vec![cadmium_document::MaskEffect::generator(
                    effect_id,
                    cadmium_procedural::Generator::ColorSelection(Default::default()),
                )],
                ..Mask::new(cadmium_document::MaskBase::Black)
            }),
            ..Layer::fill(layer_id, "Selected", red())
        };
        ws.insert_layer("Insert", layer).expect("insert");
        let hit = ws.pick(Vec3::new(0.1, 0.1, 5.0), -Vec3::Z).expect("hit");
        let color = ws.baked_id_at(&hit).expect("baked id");
        // Low as high, ID by mesh name: the cube's colour.
        let expected = cadmium_baking::highpoly::name_color("cube");
        assert!((Vec3::from(color) - expected).abs().max_element() < 1.0 / 255.0 + 1e-4);
        ws.set_selected_color(layer_id, effect_id, 0, color)
            .expect("pick");
        let set = &ws.project.texture_sets[ws.active_set];
        let Some(MaskEffectKind::Generator {
            generator: cadmium_procedural::Generator::ColorSelection(g),
        }) = set
            .layer(layer_id)
            .and_then(|l| l.mask.as_ref())
            .and_then(|m| m.effects.first())
            .map(|e| &e.kind)
        else {
            panic!("color selection")
        };
        assert_eq!(g.count, 1);
        let values = ws.evaluators[ws.active_set]
            .effect_values(set, effect_id)
            .expect("values");
        let attrs = ws.evaluators[ws.active_set].attributes();
        assert!(
            values
                .iter()
                .zip(&attrs.valid)
                .all(|(&v, &valid)| !valid || v == 1.0),
            "the whole (one-part) cube is selected"
        );
        assert!(
            ws.set_selected_color(layer_id, effect_id, 9, color)
                .is_err()
        );
    }

    /// The app's bake job on the GPU installs the same maps as on the CPU.
    #[test]
    fn gpu_bake_jobs_match_cpu_bake_jobs() {
        let Some((_, device, queue)) = cadmium_gpu::test_device() else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let mut ws = Workspace::new_project("fixture:uv_sphere", 64).expect("workspace");
        let set_id = ws.project.texture_sets[0].id;
        ws.execute(
            "Bake settings",
            Command::SetBakeSettings {
                set: set_id,
                settings: BakeSettings {
                    high_poly: vec!["fixture:cube".into()],
                    frontal_distance: 0.3,
                    rear_distance: 0.3,
                    ao_rays: 8,
                    thickness_rays: 4,
                    ..Default::default()
                },
            },
        )
        .expect("settings");
        let progress = cadmium_baking::Progress::default();
        let cpu = ws.bake_job().run(&progress).expect("cpu");
        let mut job = ws.bake_job();
        job.use_gpu(std::sync::Arc::new(cadmium_gpu_compositor::GpuBaker::new(
            &device, &queue,
        )));
        let gpu = job.run(&progress).expect("gpu");
        assert!(gpu.warnings.is_empty(), "{:?}", gpu.warnings);
        let (c, g) = (&cpu.bakes[0].maps, &gpu.bakes[0].maps);
        let same = (0..c.texel_count())
            .filter(|&t| c.normal[t] == g.normal[t] && c.id[t] == g.id[t])
            .count();
        assert!(same as f32 > 0.99 * c.texel_count() as f32, "{same}");
        assert!(g.has_normal_detail());
    }

    /// Not a test: writes a demo project baked from a rippled high-poly sphere (an OBJ written
    /// next to it) to `$CADMIUM_DEMO_DIR`, for screenshots. Run with
    /// `cargo test --release -p cadmium-core write_bake_demo -- --ignored`.
    #[test]
    #[ignore]
    fn write_bake_demo() {
        use std::fmt::Write as _;
        let Ok(dir) = std::env::var("CADMIUM_DEMO_DIR") else {
            eprintln!("set CADMIUM_DEMO_DIR");
            return;
        };
        let dir = PathBuf::from(dir);
        let mut high = fixtures::uv_sphere(256, 128, 1.0);
        let o = &mut high.objects[0];
        for p in &mut o.positions {
            let d = p.normalize();
            let ripple = (d.y * 30.0).sin() * 0.012 + (d.x.atan2(d.z) * 12.0).sin().powi(8) * 0.02;
            *p = d * (1.0 + ripple);
        }
        o.generate_smooth_normals();
        let mut obj = String::from(
            "o sphere_high
",
        );
        for (p, n) in o.positions.iter().zip(&o.normals) {
            let c = if p.y > 0.3 {
                "0.9 0.2 0.1"
            } else {
                "0.1 0.4 0.9"
            };
            writeln!(obj, "v {} {} {} {c}", p.x, p.y, p.z).ok();
            writeln!(obj, "vn {} {} {}", n.x, n.y, n.z).ok();
        }
        for t in &o.triangles {
            let [a, b, c] = t.map(|i| i + 1);
            writeln!(obj, "f {a}//{a} {b}//{b} {c}//{c}").ok();
        }
        let high_path = dir.join("sphere_high.obj");
        std::fs::write(&high_path, obj).expect("write obj");
        let mut ws = Workspace::new_project("fixture:uv_sphere", 1024).expect("workspace");
        let set_id = ws.project.texture_sets[0].id;
        ws.execute(
            "Bake settings",
            Command::SetBakeSettings {
                set: set_id,
                settings: BakeSettings {
                    high_poly: vec![high_path.to_string_lossy().into()],
                    frontal_distance: 0.03,
                    rear_distance: 0.03,
                    antialiasing: 2,
                    id_source: cadmium_document::IdSource::VertexColor,
                    ..Default::default()
                },
            },
        )
        .expect("settings");
        println!(
            "{}",
            ws.bake_all(&cadmium_baking::Progress::default())
                .expect("bake")
        );
        let path = ws.save(Some(&dir.join("bake_demo.cdproj"))).expect("save");
        println!("{}", path.display());
    }

    /// Not a correctness test: end-to-end GPU cost of what the UI does each frame, on a 2048^2
    /// sphere carrying a smart material (three generator masks): a full recomposite after a
    /// generator edit, and a brush-sized region during painting. Run with
    /// `cargo test --release -p cadmium-core gpu_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn gpu_timing() {
        let Some((_, device, queue)) = cadmium_gpu::test_device() else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let mut ws = Workspace::new_project("fixture:uv_sphere", 2048).expect("workspace");
        let t = std::time::Instant::now();
        ws.bake_all(&cadmium_baking::Progress::default())
            .expect("bake");
        println!("bake 2048\u{b2}: {:?}", t.elapsed());
        let material = &crate::library::smart_materials()[0];
        let layer = material.build(&mut ws.project);
        ws.insert_layer("Insert", layer).expect("insert");
        let mut gpu = cadmium_gpu_compositor::GpuCompositor::new(&device, &queue);
        let maps =
            [0, 1, 2].map(|_| cadmium_gpu_compositor::map_texture(&device, "map", 2048, 2048));
        let targets = cadmium_gpu_compositor::Targets {
            base: &maps[0],
            orm: &maps[1],
            normal: &maps[2],
            extras: None,
            weights: None,
        };
        let wait = || {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        };
        let t = std::time::Instant::now();
        gpu.sync(
            0,
            &ws.project.texture_sets[0],
            &mut ws.evaluators[0],
            &ws.surface,
            &ws.bvh,
        )
        .expect("sync");
        gpu.composite(0, full_rect(&ws.evaluators[0]), targets);
        wait();
        println!(
            "opening: first sync + composite (uploads surface attributes): {:?}",
            t.elapsed()
        );

        let set = &ws.project.texture_sets[0];
        let mut target = None;
        set.walk(&mut |l, _| {
            if target.is_none() && l.mask.is_some() {
                target = Some((l.id, l.mask.clone().expect("mask")));
            }
        });
        let (id, mut mask) = target.expect("masked layer");
        let mut times = Vec::new();
        for k in 0..20 {
            if let MaskEffectKind::Generator {
                generator: cadmium_procedural::Generator::EdgeWear(g),
            } = &mut mask.effects[0].kind
            {
                g.level = 0.3 + 0.02 * k as f32;
            }
            let t = std::time::Instant::now();
            ws.set_mask(id, Some(mask.clone()), "Edit mask", true)
                .expect("edit");
            let t_edit = t.elapsed();
            for (set, rect) in ws.take_pending() {
                gpu.sync(
                    set,
                    &ws.project.texture_sets[set],
                    &mut ws.evaluators[set],
                    &ws.surface,
                    &ws.bvh,
                )
                .expect("sync");
                let t_sync = t.elapsed();
                gpu.composite(set, rect, targets);
                wait();
                if k == 19 {
                    println!(
                        "  document edit {t_edit:?}, GPU sync {:?}, composite {:?}",
                        t_sync - t_edit,
                        t.elapsed() - t_sync
                    );
                }
            }
            wait();
            times.push(t.elapsed());
        }
        times.sort();
        println!(
            "generator slider update, full 2048\u{b2} recomposite: median {:?}, worst {:?}",
            times[times.len() / 2],
            times[times.len() - 1]
        );

        let full = full_rect(&ws.evaluators[0]);
        gpu.composite(0, full, targets);
        wait();
        let t = std::time::Instant::now();
        for _ in 0..10 {
            gpu.composite(0, full, targets);
        }
        wait();
        println!(
            "full 2048\u{b2} composite alone: {:?} each",
            t.elapsed() / 10
        );
        let rect = DirtyRect {
            x0: 900,
            y0: 900,
            x1: 1100,
            y1: 1100,
        };
        let t = std::time::Instant::now();
        for _ in 0..10 {
            gpu.composite(0, rect, targets);
        }
        wait();
        println!(
            "200\u{d7}200 brush-region recomposite: {:?} each",
            t.elapsed() / 10
        );
    }

    /// Not a correctness test: per-frame cost of painting on the GPU (dab generation, triangle
    /// queries, brush dispatches, recomposite) at 2048^2 with small and huge brushes, under the
    /// smart material from `gpu_timing`. Run with
    /// `cargo test --release -p cadmium-core gpu_stroke_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn gpu_stroke_timing() {
        let Some((_, device, queue)) = cadmium_gpu::test_device() else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let mut renderer = cadmium_renderer::Renderer::new(&device, &queue);
        let mut gpu = cadmium_gpu_compositor::GpuCompositor::new(&device, &queue);
        let mut ws =
            Workspace::new_project_for("fixture:uv_sphere", 2048, true).expect("workspace");
        renderer.set_mesh(&ws.surface, &ws.material_to_set);
        let layer = crate::library::smart_materials()[0].build(&mut ws.project);
        ws.insert_layer("Insert", layer).expect("insert");
        ws.add_layer(false).expect("paint layer");
        crate::session::composite_pending(&mut ws, &mut renderer, &mut gpu).expect("composite");
        let wait = || {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        };
        wait();
        for size in [0.05, 0.3, 0.6] {
            let radius = size * ws.model_size();
            let hits: Vec<Hit> = (0..40)
                .filter_map(|i| ws.pick(Vec3::new(-0.6 + 0.03 * i as f32, 0.1, 5.0), -Vec3::Z))
                .collect();
            let mut times = Vec::new();
            for (k, h) in hits.iter().enumerate() {
                let t = std::time::Instant::now();
                if k == 0 {
                    ws.begin_stroke(
                        h,
                        Tool::Paint,
                        BrushParams {
                            radius,
                            ..Default::default()
                        },
                        red(),
                        1.0,
                    )
                    .expect("begin");
                } else {
                    ws.continue_stroke(Some(h));
                }
                ws.advance_stroke(Some(STROKE_FRAME_BUDGET));
                crate::session::composite_pending(&mut ws, &mut renderer, &mut gpu)
                    .expect("composite");
                wait();
                times.push(t.elapsed());
            }
            ws.end_stroke();
            crate::session::composite_pending(&mut ws, &mut renderer, &mut gpu).expect("composite");
            wait();
            times.sort();
            println!(
                "2048\u{b2} brush {:.0}% of model: frame median {:?}, worst {:?}",
                size * 100.0,
                times[times.len() / 2],
                times[times.len() - 1]
            );
        }
    }

    #[test]
    fn clicking_another_texture_set_switches_to_it() {
        let mut ws = Workspace::new_project("fixture:cube", 64).expect("workspace");
        // Top face is the `Cap` material (second Texture Set).
        let hit = ws.pick(Vec3::new(0.0, 5.0, 0.0), -Vec3::Y).expect("hit");
        assert_eq!(hit.set, Some(1));
        ws.begin_stroke(&hit, Tool::Paint, BrushParams::default(), red(), 1.0)
            .expect("begin");
        ws.end_stroke();
        assert_eq!(ws.active_set, 1);
    }
}
