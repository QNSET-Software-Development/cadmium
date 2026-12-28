//! User settings persisted between sessions.

use crate::keymap::Keymap;
use cadmium_material::Channel;
use cadmium_painting::{BrushParams, ChannelValues, PathShape, Tool};
use serde::{Deserialize, Serialize};

pub const STORAGE_KEY: &str = "cadmium.settings";
pub const DOCK_KEY: &str = "cadmium.dock";
pub const MAX_RECENT: usize = 10;
pub const MAX_RECENT_COLORS: usize = 10;

/// The interactive tool. Painting tools map to [`Tool`]; the eyedropper samples instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ToolKind {
    #[default]
    Paint,
    Erase,
    /// Paints images projected from the screen.
    Projection,
    /// Fills whole triangles, polygons, meshes or UV islands.
    PolygonFill,
    Smudge,
    Clone,
    Blur,
    /// Paints strokes along curves through points clicked on the model; the points can be
    /// moved afterwards (see [`crate::paths`]).
    Path,
    /// Lets go of particles that travel over the surface and paint as they go (see
    /// [`crate::particles`]).
    Particles,
    Eyedropper,
}

impl ToolKind {
    pub const ALL: [ToolKind; 10] = [
        ToolKind::Paint,
        ToolKind::Erase,
        ToolKind::Projection,
        ToolKind::PolygonFill,
        ToolKind::Path,
        ToolKind::Particles,
        ToolKind::Smudge,
        ToolKind::Clone,
        ToolKind::Blur,
        ToolKind::Eyedropper,
    ];

    pub fn paint_tool(self) -> Option<Tool> {
        match self {
            ToolKind::Paint
            | ToolKind::Projection
            | ToolKind::PolygonFill
            | ToolKind::Path
            | ToolKind::Particles => Some(Tool::Paint),
            ToolKind::Erase => Some(Tool::Erase),
            ToolKind::Smudge => Some(Tool::Smudge),
            ToolKind::Clone => Some(Tool::Clone),
            ToolKind::Blur => Some(Tool::Blur),
            ToolKind::Eyedropper => None,
        }
    }

    /// Whether the tool paints with brush dabs (and so shows the brush cursor and settings).
    pub fn uses_brush(self) -> bool {
        !matches!(self, ToolKind::PolygonFill | ToolKind::Eyedropper)
    }

    /// Whether the tool deposits the material's channel values (rather than moving the
    /// layer's own paint around).
    pub fn deposits_material(self) -> bool {
        matches!(
            self,
            ToolKind::Paint
                | ToolKind::Projection
                | ToolKind::PolygonFill
                | ToolKind::Path
                | ToolKind::Particles
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            ToolKind::Paint => "Paint",
            ToolKind::Erase => "Erase",
            ToolKind::Projection => "Projection",
            ToolKind::PolygonFill => "Polygon Fill",
            ToolKind::Path => "Path",
            ToolKind::Particles => "Particles",
            ToolKind::Smudge => "Smudge",
            ToolKind::Clone => "Clone",
            ToolKind::Blur => "Blur",
            ToolKind::Eyedropper => "Eyedropper",
        }
    }

    /// The keymap action that selects this tool.
    pub fn action(self) -> crate::keymap::Action {
        use crate::keymap::Action;
        match self {
            ToolKind::Paint => Action::ToolPaint,
            ToolKind::Erase => Action::ToolErase,
            ToolKind::Projection => Action::ToolProjection,
            ToolKind::PolygonFill => Action::ToolPolygonFill,
            ToolKind::Smudge => Action::ToolSmudge,
            ToolKind::Clone => Action::ToolClone,
            ToolKind::Blur => Action::ToolBlur,
            ToolKind::Path => Action::ToolPath,
            ToolKind::Particles => Action::ToolParticles,
            ToolKind::Eyedropper => Action::ToolEyedropper,
        }
    }
}

/// Options of the tools beyond the brush.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolOptions {
    /// What one polygon-fill click selects.
    pub fill_mode: crate::tools::FillMode,
    /// Polygon fill removes paint instead of filling.
    pub fill_erase: bool,
    /// Blur kernel radius as a fraction of the brush radius.
    pub blur_radius: f32,
    /// Clone keeps the source's offset from the first stroke for every later stroke (instead
    /// of restarting at the source each stroke).
    pub clone_aligned: bool,
    /// Clone, smudge and blur read the visible result of the layers below (with the selected
    /// layer on top) instead of the selected layer alone.
    pub sample_all: bool,
    /// What paths do: paint, erase, smudge or blur.
    pub path_tool: Tool,
    /// What the path tool makes of its paths.
    pub path_shape: PathShape,
    /// The ribbon used last.
    pub path_ribbon: Option<cadmium_painting::Ribbon>,
}

impl Default for ToolOptions {
    fn default() -> Self {
        ToolOptions {
            fill_mode: crate::tools::FillMode::Polygon,
            fill_erase: false,
            blur_radius: 0.35,
            clone_aligned: true,
            sample_all: false,
            path_tool: Tool::Paint,
            path_shape: PathShape::Line,
            path_ribbon: None,
        }
    }
}

/// What a stroke deposits into one of OpenPBR's channels, and whether it does.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OtherValue {
    pub on: bool,
    pub value: [f32; 4],
}

/// Brush and material settings for new strokes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PaintSettings {
    pub tool: ToolKind,
    pub brush: BrushParams,
    /// Brush radius as a fraction of the model's bounding diagonal.
    pub size: f32,
    /// Linear RGB.
    pub base_color: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub use_base_color: bool,
    pub use_roughness: bool,
    pub use_metallic: bool,
    /// While a layer that is limited to parts of the model is painted, the others are hidden.
    #[serde(default = "yes")]
    pub focus_parts: bool,
    /// Gray level painted into masks: 1 reveals the layer, 0 hides it.
    #[serde(default = "one")]
    pub mask_value: f32,
    /// Lazy mouse: the brush trails the pointer by this many screen points (0 = off), which
    /// smooths strokes. The smoothed path is what is recorded.
    pub lazy_mouse: f32,
    /// Round the pointer's way into a curve (see [`crate::smoothing`]).
    pub smooth: bool,
    /// Height deposited, in `[-1, 1]` (bumps up when positive).
    pub height: f32,
    /// Linear RGB emission.
    pub emissive: [f32; 3],
    /// Tangent-space normal tilt (x, y) deposited; (0, 0) paints flat.
    pub normal_tilt: [f32; 2],
    pub use_height: bool,
    pub use_emissive: bool,
    pub use_normal: bool,
    /// Opacity (alpha) deposited.
    pub opacity: f32,
    pub use_opacity: bool,
    /// What OpenPBR's other channels are painted with, by channel.
    pub others: std::collections::BTreeMap<Channel, OtherValue>,
    pub tools: ToolOptions,
    /// How the particle brush's particles behave.
    pub particles: crate::particles::ParticleSettings,
    /// Size the brush on screen (`screen_size` points) instead of relative to the model.
    pub screen_sized: bool,
    /// Brush radius on screen, in points.
    pub screen_size: f32,
    /// The brush is as large as `real_size` says, whatever the model's size (unless it is sized on
    /// screen).
    pub real_sized: bool,
    /// How wide the brush is, in metres.
    pub real_size: f32,
    /// Symmetry centre; `None` is the centre of the model's bounding box.
    pub symmetry_center: Option<[f32; 3]>,
}

fn yes() -> bool {
    true
}

fn one() -> f32 {
    1.0
}

impl Default for PaintSettings {
    fn default() -> Self {
        PaintSettings {
            tool: ToolKind::Paint,
            focus_parts: true,
            brush: BrushParams {
                hardness: 0.6,
                ..Default::default()
            },
            size: 0.03,
            base_color: [0.6, 0.08, 0.05],
            roughness: 0.35,
            metallic: 0.0,
            use_base_color: true,
            use_roughness: true,
            use_metallic: false,
            mask_value: 1.0,
            lazy_mouse: 0.0,
            smooth: true,
            height: 0.5,
            emissive: [1.0, 0.6, 0.2],
            normal_tilt: [0.0, 0.0],
            use_height: false,
            use_emissive: false,
            use_normal: false,
            opacity: 1.0,
            use_opacity: false,
            others: Default::default(),
            tools: ToolOptions::default(),
            particles: Default::default(),
            screen_sized: false,
            screen_size: 40.0,
            real_sized: false,
            real_size: 0.05,
            symmetry_center: None,
        }
    }
}

/// What a stroke deposits: the material part of the paint settings, for brushes that are saved
/// with it.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MaterialValues {
    pub base_color: Option<[f32; 3]>,
    pub roughness: Option<f32>,
    pub metallic: Option<f32>,
    pub height: Option<f32>,
    pub emissive: Option<[f32; 3]>,
    pub normal_tilt: Option<[f32; 2]>,
    pub opacity: Option<f32>,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub others: std::collections::BTreeMap<Channel, [f32; 4]>,
}

impl MaterialValues {
    /// The channels `p` paints and their values.
    pub fn of(p: &PaintSettings) -> Self {
        MaterialValues {
            base_color: p.use_base_color.then_some(p.base_color),
            roughness: p.use_roughness.then_some(p.roughness),
            metallic: p.use_metallic.then_some(p.metallic),
            height: p.use_height.then_some(p.height),
            emissive: p.use_emissive.then_some(p.emissive),
            normal_tilt: p.use_normal.then_some(p.normal_tilt),
            opacity: p.use_opacity.then_some(p.opacity),
            others: p
                .others
                .iter()
                .filter(|(_, o)| o.on)
                .map(|(c, o)| (*c, o.value))
                .collect(),
        }
    }

    /// Makes `p` paint these channels with these values, and no others.
    pub fn apply(&self, p: &mut PaintSettings) {
        fn set<T: Copy>(value: Option<T>, on: &mut bool, to: &mut T) {
            *on = value.is_some();
            if let Some(v) = value {
                *to = v;
            }
        }
        set(self.base_color, &mut p.use_base_color, &mut p.base_color);
        set(self.roughness, &mut p.use_roughness, &mut p.roughness);
        set(self.metallic, &mut p.use_metallic, &mut p.metallic);
        set(self.height, &mut p.use_height, &mut p.height);
        set(self.emissive, &mut p.use_emissive, &mut p.emissive);
        set(self.normal_tilt, &mut p.use_normal, &mut p.normal_tilt);
        set(self.opacity, &mut p.use_opacity, &mut p.opacity);
        for o in p.others.values_mut() {
            o.on = false;
        }
        for (&c, &value) in &self.others {
            p.others.insert(c, OtherValue { on: true, value });
        }
    }
}

/// A saved brush: shape, dynamics and stroke settings (not symmetry, which is a tool option),
/// and the material it paints if it was saved with one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BrushPreset {
    pub name: String,
    /// The group it is shown in (empty: the user's own).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub group: String,
    /// Radius as a fraction of the model size.
    pub size: f32,
    pub brush: BrushParams,
    /// What it paints; `None` leaves the material as it is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub material: Option<MaterialValues>,
}

impl Default for BrushPreset {
    fn default() -> Self {
        BrushPreset {
            name: "Brush".into(),
            group: String::new(),
            size: 0.03,
            brush: BrushParams::default(),
            material: None,
        }
    }
}

impl BrushPreset {
    /// Applies the preset to the paint settings, keeping the current symmetry.
    pub fn apply(&self, paint: &mut PaintSettings) {
        let symmetry = paint.brush.symmetry;
        paint.brush = self.brush;
        paint.brush.symmetry = symmetry;
        paint.size = self.size;
        if let Some(material) = &self.material {
            material.apply(paint);
        }
    }

    /// A preset capturing the current brush.
    pub fn capture(name: &str, paint: &PaintSettings) -> BrushPreset {
        let mut brush = paint.brush;
        brush.symmetry = Default::default();
        BrushPreset {
            name: name.to_owned(),
            size: paint.size,
            brush,
            ..Default::default()
        }
    }
}

impl PaintSettings {
    /// Channel values a new stroke deposits (or, for erase, the channels it erases).
    pub fn values(&self) -> ChannelValues {
        let mut v = ChannelValues::new();
        if self.use_base_color {
            let [r, g, b] = self.base_color;
            v.insert(Channel::BaseColor, [r, g, b, 1.0]);
        }
        if self.use_roughness {
            v.insert(Channel::Roughness, [self.roughness; 4]);
        }
        if self.use_metallic {
            v.insert(Channel::Metallic, [self.metallic; 4]);
        }
        if self.use_height {
            v.insert(Channel::Height, [self.height.clamp(-1.0, 1.0); 4]);
        }
        if self.use_emissive {
            let [r, g, b] = self.emissive;
            v.insert(Channel::Emissive, [r, g, b, 1.0]);
        }
        if self.use_normal {
            v.insert(Channel::Normal, self.normal().extend(0.0).to_array());
        }
        if self.use_opacity {
            v.insert(Channel::Opacity, [self.opacity.clamp(0.0, 1.0); 4]);
        }
        let others = self.others.iter().filter(|(_, o)| o.on);
        v.extend(others.map(|(c, o)| (*c, o.value)));
        v
    }

    /// What `channel` (one of [`PaintSettings::others`]) is painted with, and whether it is. Before
    /// it was ever set: strongly, where that shows more than how the channel starts.
    pub fn other(&self, channel: Channel) -> OtherValue {
        self.others.get(&channel).copied().unwrap_or(OtherValue {
            on: false,
            value: match channel {
                Channel::Coat
                | Channel::Fuzz
                | Channel::Subsurface
                | Channel::Transmission
                | Channel::ThinFilm => [1.0; 4],
                Channel::Anisotropy => [0.5; 4],
                _ => channel.default_value().to_array(),
            },
        })
    }

    /// Paints with what the eyedropper found.
    pub fn take(&mut self, m: &crate::workspace::SampledMaterial) {
        self.base_color = m.base_color;
        self.roughness = m.roughness;
        self.metallic = m.metallic;
        for (&c, &value) in &m.others {
            let on = self.other(c).on;
            self.others.insert(c, OtherValue { on, value });
        }
        self.tool = ToolKind::Paint;
    }

    /// The tangent-space normal the normal channel deposits (from [`PaintSettings::normal_tilt`]).
    pub fn normal(&self) -> glam::Vec3 {
        let [x, y] = self.normal_tilt.map(|t| t.clamp(-0.95, 0.95));
        glam::Vec3::new(x, y, (1.0 - x * x - y * y).max(0.0).sqrt()).normalize_or(glam::Vec3::Z)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub paint: PaintSettings,
    /// Index into `ViewMode::ALL`.
    pub view_mode: usize,
    /// The baked map the 3D view shows when it is set to show one.
    pub view_mesh_map: cadmium_document::MeshMapKind,
    pub exposure: f32,
    /// The environment's brightness.
    pub environment: f32,
    pub light: crate::lighting::LightSettings,
    pub wire: crate::lighting::WireSettings,
    /// What the lens and the film do to the 3D view, and how its light is shown.
    pub effects: cadmium_renderer::Effects,
    pub display: crate::display::DisplaySettings,
    /// Height shown as shape.
    pub shape: crate::shape::ShapeSettings,
    /// How the view and pictures of it are path traced.
    pub render: crate::tracing::RenderSettings,
    /// Of a new view, in degrees.
    pub field_of_view: f32,
    pub show_grid: bool,
    /// Tiled materials show the detail of their tiles in the 3D view.
    pub show_tiles: bool,
    /// Most recent first. Project files, meshes or `fixture:` targets.
    pub recent: Vec<String>,
    /// Linear RGB, most recent first.
    pub recent_colors: Vec<[f32; 3]>,
    /// Texture resolution for new projects.
    pub new_resolution: u32,
    pub keymap: Keymap,
    /// Interface zoom factor.
    pub ui_scale: f32,
    /// Greet with the start window when there is no project to go on with.
    pub show_welcome: bool,
    /// Reopen the most recent project at startup (otherwise a demo mesh opens).
    pub reopen_last: bool,
    /// Show the splash screen (a small window with the wordmark and what is loading) while the
    /// application starts.
    pub show_splash: bool,
    /// The user's saved brushes.
    pub brush_presets: Vec<BrushPreset>,
    /// Show the handles of a projected picture in the 3D view.
    pub picture_handles: bool,
    /// What the brush shelf shows, favourites and the brushes used last.
    pub brush_shelf: crate::shelf::Shelf,
    /// What the library shows.
    pub library_shelf: crate::shelf::Shelf,
    /// What to do when images of the project change on disk.
    pub when_files_change: crate::files::WhenChanged,
    /// Autosave unsaved work to the recovery folder.
    pub autosave: bool,
    /// Minutes between autosaves.
    pub autosave_minutes: u32,
    /// Autosaves kept per project (rotating).
    pub autosave_keep: u32,
    /// Where the dockable panels are.
    pub layout: crate::layout::DockLayout,
    /// The user's presets of light, effects and bakes.
    pub light_presets: crate::presets::Presets<crate::presets::LightPreset>,
    pub effect_presets: crate::presets::Presets<cadmium_renderer::Effects>,
    pub bake_presets: crate::presets::Presets<cadmium_document::BakeSettings>,
    /// Export choices and the user's export presets.
    pub export: crate::export::ExportSettings,
    /// The user's own smart materials and masks.
    pub library: crate::library::UserLibrary,
    /// GPU memory (MiB per Texture Set) stroke checkpoints may keep, so undo takes strokes
    /// back without repainting their layer.
    pub undo_memory_mb: u32,
    /// GPU memory the Texture Sets' surface data may take together, in MB: sets not worked on
    /// lately give theirs back beyond it.
    pub ready_memory_mb: u32,
    /// What lengths are shown in.
    pub length_unit: crate::units::LengthUnit,
    /// How models are unwrapped, and what is shown of their layout.
    pub uv: crate::uv_layout::UvSettings,
    /// Sections of the panels the user folded (true) or opened (false), by panel and title.
    pub folds: std::collections::BTreeMap<String, bool>,
}

/// The range [`PaintSettings::real_size`] is kept to, in metres.
pub const REAL_SIZE: (f32, f32) = (1e-5, 1e3);

impl Default for Settings {
    fn default() -> Self {
        Settings {
            paint: PaintSettings::default(),
            view_mode: 0,
            view_mesh_map: cadmium_document::MeshMapKind::AmbientOcclusion,
            exposure: 1.0,
            environment: 1.0,
            light: Default::default(),
            wire: Default::default(),
            effects: Default::default(),
            display: Default::default(),
            shape: Default::default(),
            render: Default::default(),
            field_of_view: 40.0,
            show_grid: true,
            show_tiles: true,
            recent: Vec::new(),
            recent_colors: Vec::new(),
            new_resolution: 2048,
            keymap: Keymap::default(),
            ui_scale: 1.0,
            show_welcome: true,
            reopen_last: true,
            show_splash: true,
            brush_presets: Vec::new(),
            picture_handles: true,
            brush_shelf: Default::default(),
            when_files_change: Default::default(),
            autosave: true,
            autosave_minutes: 5,
            autosave_keep: 3,
            layout: Default::default(),
            light_presets: Default::default(),
            effect_presets: Default::default(),
            bake_presets: Default::default(),
            export: Default::default(),
            library: Default::default(),
            library_shelf: Default::default(),
            undo_memory_mb: DEFAULT_UNDO_MEMORY_MB,
            ready_memory_mb: DEFAULT_READY_MEMORY_MB,
            length_unit: Default::default(),
            uv: Default::default(),
            folds: Default::default(),
        }
    }
}

/// Default for [`Settings::ready_memory_mb`].
pub const DEFAULT_READY_MEMORY_MB: u32 = (cadmium_gpu_compositor::READY_BUDGET_BYTES >> 20) as u32;
/// Range of [`Settings::ready_memory_mb`] offered.
pub const READY_MEMORY_MB: (u32, u32) = (256, 8192);

/// Default for [`Settings::undo_memory_mb`].
pub const DEFAULT_UNDO_MEMORY_MB: u32 = 512;
/// Largest [`Settings::undo_memory_mb`] offered.
pub const MAX_UNDO_MEMORY_MB: u32 = 4096;

/// Interface zoom steps for the zoom shortcuts.
pub const UI_SCALE_STEPS: [f32; 9] = [0.75, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0];

impl Settings {
    /// Steps the interface zoom to the next larger (`dir` > 0) or smaller step.
    pub fn step_ui_scale(&mut self, dir: i32) {
        let current = self.ui_scale;
        self.ui_scale = if dir > 0 {
            UI_SCALE_STEPS
                .into_iter()
                .find(|&s| s > current + 1e-3)
                .unwrap_or(UI_SCALE_STEPS[UI_SCALE_STEPS.len() - 1])
        } else {
            UI_SCALE_STEPS
                .into_iter()
                .rev()
                .find(|&s| s < current - 1e-3)
                .unwrap_or(UI_SCALE_STEPS[0])
        };
    }

    pub fn push_recent(&mut self, target: &str) {
        self.recent.retain(|r| r != target);
        self.recent.insert(0, target.to_owned());
        self.recent.truncate(MAX_RECENT);
    }

    pub fn push_recent_color(&mut self, c: [f32; 3]) {
        let same = |a: &[f32; 3]| a.iter().zip(&c).all(|(x, y)| (x - y).abs() < 1e-4);
        self.recent_colors.retain(|r| !same(r));
        self.recent_colors.insert(0, c);
        self.recent_colors.truncate(MAX_RECENT_COLORS);
    }
}

/// Starter material presets: (name, sRGB 8-bit base colour, roughness, metallic). Values follow
/// common physically based reference charts.
pub const MATERIAL_PRESETS: [(&str, [u8; 3], f32, f32); 10] = [
    ("Steel", [196, 199, 199], 0.35, 1.0),
    ("Aluminum", [232, 234, 234], 0.4, 1.0),
    ("Gold", [255, 195, 86], 0.25, 1.0),
    ("Copper", [242, 163, 135], 0.3, 1.0),
    ("Red paint", [170, 30, 25], 0.4, 0.0),
    ("Blue paint", [30, 70, 160], 0.4, 0.0),
    ("White plastic", [220, 220, 215], 0.5, 0.0),
    ("Rubber", [35, 35, 35], 0.9, 0.0),
    ("Wood", [120, 80, 50], 0.7, 0.0),
    ("Concrete", [150, 148, 140], 0.95, 0.0),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brush_presets_keep_symmetry_and_persist() {
        use crate::brush_library::builtin_brush_presets;
        let mut paint = PaintSettings::default();
        paint.brush.symmetry.mirror = [true, false, false];
        let presets = builtin_brush_presets();
        assert!(presets.len() >= 8);
        let splatter = presets
            .iter()
            .find(|p| p.name == "Splatter")
            .expect("splatter");
        splatter.apply(&mut paint);
        assert_eq!(paint.brush.alpha, splatter.brush.alpha);
        assert!(
            paint.brush.symmetry.mirror[0],
            "symmetry is a tool option, not part of a preset"
        );
        let mine = BrushPreset::capture("Mine", &paint);
        assert!(!mine.brush.symmetry.is_active());
        let mut settings = Settings::default();
        settings.brush_presets.push(mine.clone());
        settings.paint.lazy_mouse = 25.0;
        let json = serde_json::to_string(&settings).expect("json");
        let back: Settings = serde_json::from_str(&json).expect("parse");
        assert_eq!(back.brush_presets, vec![mine]);
        assert_eq!(back.paint.lazy_mouse, 25.0);
        // Saved with its material, a brush brings its channels and values, and only those.
        let mut paint = PaintSettings {
            use_metallic: true,
            metallic: 1.0,
            use_roughness: false,
            ..Default::default()
        };
        let mut with = BrushPreset::capture("Gold leaf", &paint);
        with.material = Some(MaterialValues::of(&paint));
        paint = PaintSettings::default();
        paint.use_height = true;
        with.apply(&mut paint);
        assert!(paint.use_metallic && !paint.use_roughness && !paint.use_height);
        assert_eq!(paint.metallic, 1.0);
        let json = serde_json::to_string(&with).expect("json");
        assert_eq!(
            serde_json::from_str::<BrushPreset>(&json).expect("parse"),
            with
        );
    }

    #[test]
    fn settings_tolerate_missing_and_unknown_fields() {
        let s: Settings =
            serde_json::from_str(r#"{"exposure": 2.0, "something_new": 1}"#).expect("parse");
        assert_eq!(s.exposure, 2.0);
        assert_eq!(s.paint, PaintSettings::default());
    }

    #[test]
    fn recent_lists_are_deduplicated_and_bounded() {
        let mut s = Settings::default();
        for i in 0..15 {
            s.push_recent(&format!("p{i}"));
        }
        s.push_recent("p10");
        assert_eq!(s.recent.len(), MAX_RECENT);
        assert_eq!(s.recent[0], "p10");
        assert_eq!(s.recent.iter().filter(|r| *r == "p10").count(), 1);
    }
}
