//! Viewport renderer. Renders the painted mesh into an offscreen texture that the UI layer
//! displays; it knows nothing about the UI toolkit.

pub mod camera;
mod denoise;
pub mod effects;
pub mod environment;
pub mod flat;
mod maps;
mod pipelines;
mod post;
mod shadows;
pub mod shape;
pub mod tiles;
pub mod trace;
pub mod trace_card;
mod tracing;

pub use camera::OrbitCamera;
pub use denoise::denoised;
pub use effects::Effects;
pub use environment::EnvironmentMap;
pub use flat::FlatMap;
pub use maps::{MapKind, scatter_radius};
use shape::MeshSource;
pub use shape::Shape;
pub use tiles::{TileLevel, TilePictures, TilePlace, TileStamp};
pub use tracing::TracedPixel;

use bytemuck::{Pod, Zeroable};
use cadmium_material::display::{DisplayTable, DisplayTransform};
use cadmium_material::{Channel, ExtraMap, SurfaceSettings, openpbr};
use cadmium_mesh::SurfaceMesh;
use environment::{AMBIENT_LIGHTS, LEVELS};
use glam::{Mat4, Vec3, Vec4};
use maps::{GpuMaps, SurfaceUniform};
use pipelines::{Kind, Pipelines};
use post::{Develop, LIGHT_FORMAT, Post};

/// Brush cursors the viewport can draw at once (the brush and its symmetric copies).
pub const MAX_BRUSH_CURSORS: usize = 16;
pub const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// WebGPU guarantees 4x multisampling for these formats.
const SAMPLES: u32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewMode {
    #[default]
    Lit,
    BaseColor,
    Roughness,
    Metallic,
    Normal,
    UvChecker,
    /// The UV layout: each triangle in a colour of its own ([`Renderer::set_layout_colors`]).
    UvLayout,
    /// One of the other channels on its own.
    Channel(Channel),
    /// Another picture of each Texture Set, laid over the model as it is ([`Renderer::set_picture`]).
    Picture,
}

impl ViewMode {
    /// How many of [`ViewMode::ALL`] show more than one of the other channels.
    pub const MAIN: usize = 7;

    pub const ALL: [ViewMode; 35] = [
        ViewMode::Lit,
        ViewMode::BaseColor,
        ViewMode::Roughness,
        ViewMode::Metallic,
        ViewMode::Normal,
        ViewMode::UvChecker,
        ViewMode::UvLayout,
        ViewMode::Channel(Channel::AmbientOcclusion),
        ViewMode::Channel(Channel::Opacity),
        ViewMode::Channel(Channel::Emissive),
        ViewMode::Channel(Channel::SpecularLevel),
        ViewMode::Channel(Channel::SpecularColor),
        ViewMode::Channel(Channel::Anisotropy),
        ViewMode::Channel(Channel::AnisotropyAngle),
        ViewMode::Channel(Channel::Coat),
        ViewMode::Channel(Channel::CoatColor),
        ViewMode::Channel(Channel::CoatRoughness),
        ViewMode::Channel(Channel::Fuzz),
        ViewMode::Channel(Channel::FuzzColor),
        ViewMode::Channel(Channel::FuzzRoughness),
        ViewMode::Channel(Channel::Subsurface),
        ViewMode::Channel(Channel::SubsurfaceColor),
        ViewMode::Channel(Channel::Transmission),
        ViewMode::Channel(Channel::TransmissionColor),
        ViewMode::Channel(Channel::ThinFilm),
        ViewMode::Channel(Channel::ThinFilmThickness),
        ViewMode::Channel(Channel::Custom1),
        ViewMode::Channel(Channel::Custom2),
        ViewMode::Channel(Channel::Custom3),
        ViewMode::Channel(Channel::Custom4),
        ViewMode::Channel(Channel::CustomColor1),
        ViewMode::Channel(Channel::CustomColor2),
        ViewMode::Channel(Channel::CustomColor3),
        ViewMode::Channel(Channel::CustomColor4),
        ViewMode::Picture,
    ];

    /// The number the shader knows it by.
    fn number(self) -> usize {
        match self {
            ViewMode::Channel(c) => ViewMode::MAIN + c.index(),
            ViewMode::Picture => 255,
            _ => ViewMode::ALL.iter().position(|m| *m == self).unwrap_or(0),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ViewMode::Lit => "Material",
            ViewMode::BaseColor => "Base Color",
            ViewMode::Roughness => "Roughness",
            ViewMode::Metallic => "Metallic",
            ViewMode::Normal => "Normal (world)",
            ViewMode::UvChecker => "UV Checker",
            ViewMode::UvLayout => "UV Layout",
            ViewMode::Channel(c) => c.display_name(),
            ViewMode::Picture => "Picture",
        }
    }
}

/// Where the main light comes from.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum LightFrom {
    /// The environment's own: its sun, if it has one; in the studio, lamps by the camera.
    #[default]
    Environment,
    /// Over the viewer's shoulder.
    Camera,
    /// This direction (towards the light).
    Direction(Vec3),
}

/// What is behind the model.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Background {
    /// Almost black, with a trace of the environment.
    #[default]
    Dark,
    /// The environment, `0` sharp to `1` blurred.
    Environment(f32),
    /// One colour (linear RGB).
    Color([f32; 3]),
}

/// How shadows look.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowLook {
    /// How dark they are, 0 to 1.
    pub strength: f32,
    /// How soft the main light's are, 0 to 1.
    pub softness: f32,
    /// The model throws one on the ground.
    pub ground: bool,
}

/// The light in the view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lighting {
    /// How bright the environment is.
    pub intensity: f32,
    /// How far the environment is turned about the vertical, in degrees.
    pub rotation: f32,
    pub light: LightFrom,
    /// How bright the main light is.
    pub strength: f32,
    pub shadows: Option<ShadowLook>,
    pub background: Background,
}

impl Default for Lighting {
    fn default() -> Self {
        Lighting {
            intensity: 1.0,
            rotation: 0.0,
            light: LightFrom::Environment,
            strength: 1.0,
            shadows: None,
            background: Background::Dark,
        }
    }
}

/// The polygons' edges over the model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wireframe {
    /// Linear RGB.
    pub color: [f32; 3],
    pub opacity: f32,
}

/// The light of the lamps by the camera, and of a light put somewhere by hand.
const LAMP: Vec3 = Vec3::new(1.7, 1.65, 1.6);

/// Towards the main light, its light, and how much of the light from behind there is.
pub fn main_light(
    lighting: &Lighting,
    environment: &EnvironmentMap,
    camera: &OrbitCamera,
) -> (Vec3, Vec3, f32) {
    // From upper-left, slightly in front of the camera.
    let by_camera = camera
        .view()
        .inverse()
        .transform_vector3(Vec3::new(-0.5, 0.8, 0.6))
        .normalize_or(Vec3::Y);
    let (towards, color, rim) = match lighting.light {
        LightFrom::Camera => (by_camera, LAMP, 1.0),
        LightFrom::Direction(d) => (d.normalize_or(Vec3::Y), LAMP, 0.0),
        LightFrom::Environment if environment.camera_lights => (by_camera, LAMP, 1.0),
        LightFrom::Environment => match environment.sun {
            Some(sun) => (
                environment::turned(sun.direction, lighting.rotation),
                sun.color * lighting.intensity,
                0.0,
            ),
            None => (Vec3::Y, Vec3::ZERO, 0.0),
        },
    };
    let strength = lighting.strength.max(0.0);
    (towards, color * strength, rim * strength)
}

/// Per-frame inputs.
#[derive(Debug, Clone)]
pub struct FrameParams {
    pub camera: OrbitCamera,
    pub mode: ViewMode,
    pub exposure: f32,
    pub lighting: Lighting,
    pub wireframe: Option<Wireframe>,
    /// Brush cursor centers and radii: the brush first, then its symmetric copies (up to
    /// [`MAX_BRUSH_CURSORS`] are drawn).
    pub brushes: Vec<(Vec3, f32)>,
    pub show_grid: bool,
    /// How light is shown ([`Renderer::set_display_table`] for a table).
    pub transform: DisplayTransform,
    pub effects: Effects,
    /// What the surface of each Texture Set slot is like all over (the usual one where there is
    /// none).
    pub surfaces: Vec<SurfaceSettings>,
    /// How many metres a length of one in the model is.
    pub unit: f32,
    /// Counts the changes of the material maps: what is cut out throws other shadows.
    pub painted: u64,
    /// Nothing is behind the model, and the picture says how far it covers each pixel.
    pub bare: bool,
    /// Tiled materials have the detail of their tiles, beyond that of the maps.
    pub tiles: bool,
    /// Seams that are marked and a bake's cage are drawn over the model, while they are shown.
    pub aids: bool,
}

impl Default for FrameParams {
    fn default() -> Self {
        FrameParams {
            camera: OrbitCamera::default(),
            mode: ViewMode::Lit,
            exposure: 1.0,
            lighting: Lighting::default(),
            wireframe: None,
            brushes: Vec::new(),
            show_grid: false,
            transform: DisplayTransform::default(),
            effects: Effects::default(),
            surfaces: Vec::new(),
            unit: 1.0,
            painted: 0,
            bare: false,
            tiles: true,
            aids: true,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FrameUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    backward: [f32; 4],
    brushes: [[f32; 4]; MAX_BRUSH_CURSORS],
    params: [f32; 4],
    key_dir: [f32; 4],
    key_color: [f32; 4],
    grid: [f32; 4],
    grid_extent: [f32; 4],
    environment: [f32; 4],
    background: [f32; 4],
    wire: [f32; 4],
    shadow: [f32; 4],
    shadow_offset: [f32; 4],
    key_view: [[f32; 4]; 4],
    ambient_views: [[[f32; 4]; 4]; AMBIENT_LIGHTS],
    ambient: [[f32; 4]; AMBIENT_LIGHTS],
    display: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    /// MikkTSpace tangent; w: bitangent sign.
    tangent: [f32; 4],
    /// Bit `k`: the triangle's side across from corner `k` is one of its polygon's.
    sides: u32,
    /// The UVs as pictures are laid by them: v up, whole numbers counting UDIM tiles; and how often
    /// the resolution of the tile it is in is halved.
    laid: [f32; 3],
}

/// A mesh, where each of its vertices is to be, and the Texture Set slot of each material.
pub type Cage<'a> = (&'a SurfaceMesh, &'a [Vec3], &'a [Option<usize>]);

/// A run of vertices of one Texture Set slot, one object and one UDIM tile.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Part {
    vertices: std::ops::Range<u32>,
    set: usize,
    object: u32,
    tile: u32,
}

#[derive(Debug)]
struct GpuMesh {
    /// Three of its own for every triangle.
    vertices: wgpu::Buffer,
    /// The colour of each of them in the UV layout's view (RGBA, 8 bits).
    colors: wgpu::Buffer,
    /// Which triangle of the surface each one drawn is.
    order: Vec<u32>,
    /// The whole model, and what is shown of it: vertex ranges per Texture Set slot.
    parts: Vec<Part>,
    draws: Vec<(std::ops::Range<u32>, usize)>,
    /// Ground grid placement: center on the floor, cell size, half extent.
    grid: (Vec3, f32, f32),
    /// The ball around the model.
    ball: (Vec3, f32),
    triangles: usize,
    /// Counts the changes of the model and of what is shown of it.
    generation: u64,
}

#[derive(Debug)]
struct Target {
    size: (u32, u32),
    msaa_view: wgpu::TextureView,
    color: wgpu::Texture,
    color_view: wgpu::TextureView,
    /// `Rgba8Unorm` view of `color` for UI display (gamma-encoded bytes, no sRGB decode).
    display_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
}

/// The display transform's table, if there is one.
#[derive(Debug)]
struct Table {
    view: wgpu::TextureView,
    changes: u64,
}

#[derive(Debug)]
pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: Pipelines,
    post: Post,
    /// What highlights send back ([`openpbr::ALBEDO`]).
    albedo: wgpu::TextureView,
    table_sampler: wgpu::Sampler,
    table: Table,
    /// Stands in for the maps a Texture Set does not have.
    no_extras: wgpu::Texture,
    environment: EnvironmentMap,
    /// The environment's pictures: reflections, and the light on matt surfaces.
    environment_views: [wgpu::TextureView; 2],
    environment_sampler: wgpu::Sampler,
    /// Counts the environments set.
    environment_generation: u64,
    shadows: shadows::Shadows,
    sampler: wgpu::Sampler,
    /// Samples a texture as repeating: for Texture Sets whose UVs reach outside the 0-1 square
    /// (see [`uvs_repeat`]).
    sampler_repeat: wgpu::Sampler,
    /// Per Texture Set slot: whether its maps are sampled as repeating.
    repeat: Vec<bool>,
    /// The UDIM tiles of each, or the one square.
    cells: Vec<Vec<tiles::Cell>>,
    frame_buffer: wgpu::Buffer,
    frame_bind_group: wgpu::BindGroup,
    mesh: Option<GpuMesh>,
    /// The finer mesh that shows height as shape.
    shape: Option<Shape>,
    mesh_changes: u64,
    layout_changes: u64,
    /// The colour of each triangle in the view of the layout, and the lines along its sides
    /// ([`Renderer::set_lines`]).
    layout_colors: Vec<[u8; 3]>,
    lines: Vec<u8>,
    /// Another shape of the model, seen through over it ([`Renderer::set_cage`]).
    cage: Option<GpuMesh>,
    maps: Vec<Option<GpuMaps>>,
    /// The tiled materials of those that have some.
    tiles: Vec<Option<tiles::GpuTiles>>,
    tile_changes: u64,
    /// Stand in for them.
    no_tiles: (wgpu::Buffer, wgpu::Sampler),
    /// Texture Set slots whose maps did not fit in GPU memory (see [`Renderer::ensure_maps`]).
    out_of_memory: std::collections::HashSet<usize>,
    next_generation: u64,
    target: Option<Target>,
    /// What the 2D view shows ([`Renderer::draw_flat`]).
    flat: Option<wgpu::Texture>,
    /// The pictures [`ViewMode::Picture`] shows, by Texture Set slot, and how often they changed.
    pictures: Vec<Option<wgpu::BindGroup>>,
    picture_changes: u64,
}

impl Renderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Renderer {
        let pipelines = Pipelines::new(device);
        // (Those every view needs.)
        for kind in [Kind::Model, Kind::Background, Kind::Grid, Kind::Ground] {
            pipelines.get(kind);
        }
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("material maps"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let sampler_repeat = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("material maps, repeating"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let tile_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tiles"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame uniforms"),
            size: std::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // (Round the sides of the picture, not over its poles.)
        let environment_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("environment"),
            address_mode_u: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let environment = EnvironmentMap::built_in(environment::STUDIO).expect("built in");
        let environment_views = environment_textures(device, queue, &environment);
        let shadows = shadows::Shadows::new(
            device,
            std::mem::size_of::<Vertex>() as u64,
            &pipelines.maps,
        );
        // (Not repeating: a table ends at its edges.)
        let table_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tables"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let half4 = |v: [f32; 4]| v.map(half::f16::from_f32);
        let albedo: Vec<_> = openpbr::ALBEDO.iter().map(|v| half4(*v)).collect();
        let (columns, rows) = openpbr::TABLE;
        let albedo = light_texture(
            device,
            queue,
            "albedo of highlights",
            [columns as u32, rows as u32, 1],
            &albedo,
        );
        let table = Table {
            view: light_texture(device, queue, "no table", [2; 3], &[half4([0.0; 4]); 8]),
            changes: 0,
        };
        let no_extras = extras_texture(device, "no other maps", (1, 1), 1);
        let frame_bind_group = frame_bind_group(
            device,
            &pipelines.frame,
            &frame_buffer,
            &environment_views,
            &environment_sampler,
            &shadows,
            (&albedo, &table_sampler, &table.view),
        );
        Renderer {
            device: device.clone(),
            queue: queue.clone(),
            post: Post::new(device, queue),
            pipelines,
            albedo,
            table_sampler,
            table,
            no_extras,
            environment,
            environment_views,
            environment_sampler,
            environment_generation: 0,
            shadows,
            sampler,
            sampler_repeat,
            repeat: Vec::new(),
            cells: Vec::new(),
            frame_buffer,
            frame_bind_group,
            mesh: None,
            shape: None,
            mesh_changes: 0,
            layout_changes: 0,
            layout_colors: Vec::new(),
            lines: Vec::new(),
            cage: None,
            maps: Vec::new(),
            tiles: Vec::new(),
            tile_changes: 0,
            no_tiles: (tiles::uniform_buffer(device), tile_sampler),
            out_of_memory: Default::default(),
            next_generation: 1,
            target: None,
            flat: None,
            pictures: Vec::new(),
            picture_changes: 0,
        }
    }

    /// Uploads `surface`. `material_to_set[m]` is the Texture Set slot drawn for material `m`.
    pub fn set_mesh(&mut self, surface: &SurfaceMesh, material_to_set: &[Option<usize>]) {
        let built = MeshSource {
            surface,
            sides: &polygon_sides(surface),
            from: None,
        }
        .build(
            &self.device,
            &self.queue,
            material_to_set,
            wgpu::BufferUsages::empty(),
        );
        let repeat = built.repeat;
        // Maps that exist already are bound again where the way they are sampled changed.
        let changed: Vec<usize> = (0..repeat.len().max(self.repeat.len()))
            .filter(|&s| repeat.get(s) != self.repeat.get(s))
            .collect();
        self.repeat = repeat;
        self.cells = built.cells;
        for set in changed {
            self.bind_maps(set);
        }
        self.mesh_changes += 1;
        self.shape = None;
        self.layout_colors.clear();
        self.lines.clear();
        self.cage = None;
        self.mesh = Some(GpuMesh {
            generation: self.mesh_changes,
            ..built.mesh
        });
    }

    fn shown(&self) -> Option<&GpuMesh> {
        shown(&self.shape, &self.mesh)
    }

    /// Shows the height of the painted channels as shape, on a finer mesh ([`Shape::new`]; none:
    /// the model as it is). It is seen once [`Renderer::take_heights`] was given the heights and
    /// [`Renderer::place_shape`] was called.
    pub fn set_shape(&mut self, shape: Option<Shape>) {
        if shape.is_none() && self.shape.is_none() {
            return;
        }
        self.mesh_changes += 1;
        self.shape = shape.map(|mut s| {
            s.mesh.generation = self.mesh_changes;
            s
        });
        if self.shape.is_none()
            && let Some(m) = &mut self.mesh
        {
            m.generation = self.mesh_changes;
        }
    }

    pub fn has_shape(&self) -> bool {
        self.shape.is_some()
    }

    /// Counts the changes of the model and of its shape.
    pub fn mesh_changes(&self) -> u64 {
        self.mesh_changes
    }

    /// The heights of Texture Set slot `set` changed (none: nothing in it has a height).
    pub fn take_heights(&self, set: usize, heights: Option<&wgpu::Texture>) {
        if let Some(shape) = &self.shape {
            let repeats = self.repeat.get(set).copied().unwrap_or(false);
            shape.take(&self.device, &self.queue, set, repeats, heights);
        }
    }

    /// Moves the finer mesh to its heights, a height of 1 being `amounts` far in each Texture Set,
    /// if anything changed. Returns whether something did.
    pub fn place_shape(&mut self, amounts: &[f32]) -> bool {
        let Some(shape) = &mut self.shape else {
            return false;
        };
        if !shape.place(&self.device, &self.queue, amounts) {
            return false;
        }
        self.mesh_changes += 1;
        shape.mesh.generation = self.mesh_changes;
        true
    }

    pub fn has_mesh(&self) -> bool {
        self.mesh.is_some()
    }

    /// The colours of [`ViewMode::UvLayout`]: one (sRGB) for every triangle of the surface.
    pub fn set_layout_colors(&mut self, colors: &[[u8; 3]]) {
        self.layout_colors = colors.to_vec();
        self.write_layout();
    }

    /// Lines over the model along sides of its triangles, a byte for each of them: bit `k` for the
    /// side across from corner `k`, bit `3 + k` for one that stands out. (Not on a mesh that shows
    /// height as shape.) Empty: none.
    pub fn set_lines(&mut self, lines: &[u8]) {
        if self.lines.is_empty() && lines.is_empty() {
            return;
        }
        self.lines = lines.to_vec();
        self.write_layout();
    }

    /// Shows the mesh once more over itself, seen through, with its vertices in other places: a
    /// bake's cage. `None`: takes it away.
    pub fn set_cage(&mut self, cage: Option<Cage<'_>>) {
        self.layout_changes += 1;
        self.cage = cage.map(|(surface, positions, sets)| {
            let moved = SurfaceMesh {
                positions: positions.to_vec(),
                ..surface.clone()
            };
            let source = MeshSource {
                surface: &moved,
                sides: &polygon_sides(surface),
                from: None,
            };
            let usage = wgpu::BufferUsages::empty();
            source.build(&self.device, &self.queue, sets, usage).mesh
        });
    }

    fn draw_cage(&self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(cage) = &self.cage {
            pass.set_pipeline(&self.pipelines.get(Kind::Cage));
            pass.set_vertex_buffer(0, cage.vertices.slice(..));
            pass.set_vertex_buffer(1, cage.colors.slice(..));
            for (range, _) in &cage.draws {
                pass.draw(range.clone(), 0..1);
            }
        }
    }

    fn write_layout(&mut self) {
        let shape = self.shape.as_ref().map(|s| &s.mesh);
        for (k, mesh) in self.mesh.iter().chain(shape).enumerate() {
            let data: Vec<u8> = mesh
                .order
                .iter()
                .flat_map(|&t| {
                    let color = self.layout_colors.get(t as usize);
                    let [r, g, b] = color.copied().unwrap_or([128; 3]);
                    let lines = self.lines.get(t as usize).filter(|_| k == 0);
                    [r, g, b, lines.copied().unwrap_or(0)].repeat(3)
                })
                .collect();
            if !data.is_empty() {
                self.queue.write_buffer(&mesh.colors, 0, &data);
            }
        }
        self.layout_changes += 1;
    }

    /// Counts the changes of the UV layout's colours.
    pub fn layout_changes(&self) -> u64 {
        self.layout_changes
    }

    /// Shows only the parts of the model `shown` says so of, by Texture Set slot and object.
    pub fn set_visible(&mut self, shown: impl Fn(usize, u32, u32) -> bool) {
        let shape = self.shape.as_mut().map(|s| &mut s.mesh);
        for mesh in self.mesh.iter_mut().chain(shape) {
            let draws = draws(&mesh.parts, &shown);
            if draws != mesh.draws {
                mesh.draws = draws;
                self.mesh_changes += 1;
                mesh.generation = self.mesh_changes;
            }
        }
    }

    /// Lights the view with `environment`.
    pub fn set_environment(&mut self, environment: EnvironmentMap) {
        self.environment_views = environment_textures(&self.device, &self.queue, &environment);
        self.environment = environment;
        self.environment_generation += 1;
        self.bind_frame();
    }

    pub fn environment(&self) -> &EnvironmentMap {
        &self.environment
    }

    /// Counts the environments set: a view of an earlier one is out of date.
    pub fn environment_generation(&self) -> u64 {
        self.environment_generation
    }

    fn bind_frame(&mut self) {
        self.frame_bind_group = frame_bind_group(
            &self.device,
            &self.pipelines.frame,
            &self.frame_buffer,
            &self.environment_views,
            &self.environment_sampler,
            &self.shadows,
            (&self.albedo, &self.table_sampler, &self.table.view),
        );
    }

    /// The table [`DisplayTransform::Table`] shows light by.
    pub fn set_display_table(&mut self, table: &DisplayTable) {
        let texels: Vec<_> = table
            .colors
            .iter()
            .map(|c| [c.x, c.y, c.z, 1.0].map(half::f16::from_f32))
            .collect();
        let size = [table.side as u32; 3];
        self.table.view = light_texture(&self.device, &self.queue, "display table", size, &texels);
        self.table.changes += 1;
        self.bind_frame();
    }

    /// Counts the tables set: a view of an earlier one is out of date.
    pub fn display_changes(&self) -> u64 {
        self.table.changes
    }

    /// Makes what the effects need, in the background, so that turning them on does not wait.
    pub fn prepare_effects(&self) {
        let pipelines = self.pipelines.clone();
        std::thread::spawn(move || pipelines.prepare());
    }

    /// Creates the material maps of Texture Set slot `set` at `width` * `height` that `channels`
    /// need (unless they exist at that size), as a set nothing is painted on has them. Returns
    /// false when the GPU has no memory for them: the set then has no maps (it is not drawn) until
    /// a later call succeeds.
    pub fn ensure_maps(
        &mut self,
        set: usize,
        width: u32,
        height: u32,
        channels: &[Channel],
    ) -> bool {
        let layers = ExtraMap::layers(channels).0;
        if self
            .maps(set)
            .is_some_and(|m| m.size == (width, height) && m.layers == layers)
        {
            return true;
        }
        let device = self.device.clone();
        let ((), out_of_memory) = cadmium_gpu::out_of_memory_during(&device, || {
            self.create_maps(set, width, height, channels)
        });
        if out_of_memory {
            if let Some(m) = self.maps.get_mut(set) {
                *m = None;
            }
            self.out_of_memory.insert(set);
            return false;
        }
        self.out_of_memory.remove(&set);
        true
    }

    /// Whether the last [`Renderer::ensure_maps`] for `set` found no room in GPU memory.
    pub fn out_of_memory(&self, set: usize) -> bool {
        self.out_of_memory.contains(&set)
    }

    fn create_maps(&mut self, set: usize, width: u32, height: u32, channels: &[Channel]) {
        let make = |label, view_formats: &[wgpu::TextureFormat]| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats,
            })
        };
        // Those that are there at this size stay (and what is painted in them).
        let old = self
            .maps
            .get_mut(set)
            .and_then(Option::take)
            .filter(|m| m.size == (width, height));
        let fresh = old.is_none();
        // Compute shaders write the maps through `Rgba8Unorm` views (storage cannot be sRGB);
        // shading samples base colour through an sRGB view so the GPU decodes it, and UI
        // toolkits display the raw gamma-encoded bytes through the Unorm view.
        let (base, orm, normal, generation) = match old {
            Some(m) => (m.base, m.orm, m.normal, m.generation),
            None => {
                self.next_generation += 1;
                (
                    make("base color", &[wgpu::TextureFormat::Rgba8UnormSrgb]),
                    make("orm", &[]),
                    make("normal", &[]),
                    self.next_generation - 1,
                )
            }
        };
        let (layers, count) = ExtraMap::layers(channels);
        let extras =
            (count > 0).then(|| extras_texture(&self.device, "other maps", (width, height), count));
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("surface"),
            size: std::mem::size_of::<SurfaceUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group =
            self.maps_bind_group(set, [&base, &orm, &normal], extras.as_ref(), &uniform);
        let maps = GpuMaps {
            size: (width, height),
            generation,
            base,
            orm,
            normal,
            extras,
            layers,
            uniform,
            written: None,
            bind_group,
        };
        let fill = |px: [u8; 4]| px.repeat((width * height) as usize);
        let whole = (0, 0, width, height);
        if fresh {
            for (kind, px) in [
                (MapKind::BaseColor, [128, 128, 128, 255]),
                (MapKind::Orm, [255, 128, 0, 255]),
                (MapKind::Normal, [128, 128, 255, 255]),
            ] {
                write_rect(&self.queue, maps.texture(kind), 0, whole, &fill(px));
            }
        }
        if let Some(t) = &maps.extras {
            for (map, layer) in ExtraMap::ALL.into_iter().zip(layers) {
                if let Some(layer) = layer {
                    write_rect(&self.queue, t, layer, whole, &fill(maps::untouched(map)));
                }
            }
        }
        if set >= self.maps.len() {
            self.maps.resize_with(set + 1, || None);
        }
        self.maps[set] = Some(maps);
    }

    /// Binds the maps of Texture Set slot `set` again, where what goes with them changed.
    fn bind_maps(&mut self, set: usize) {
        let Some(m) = self.maps(set) else { return };
        let bind_group = self.maps_bind_group(
            set,
            [&m.base, &m.orm, &m.normal],
            m.extras.as_ref(),
            &m.uniform,
        );
        if let Some(Some(m)) = self.maps.get_mut(set) {
            m.bind_group = bind_group;
        }
    }

    /// The bind group of Texture Set slot `set`'s maps: the textures, how they are sampled, and
    /// what the surface is like.
    fn maps_bind_group(
        &self,
        set: usize,
        [base, orm, normal]: [&wgpu::Texture; 3],
        extras: Option<&wgpu::Texture>,
        uniform: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let srgb = wgpu::TextureViewDescriptor {
            format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            ..Default::default()
        };
        let layers = wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        };
        let extras = extras.unwrap_or(&self.no_extras);
        let views = [
            base.create_view(&srgb),
            view(orm),
            view(normal),
            extras.create_view(&wgpu::TextureViewDescriptor {
                dimension: layers.dimension,
                ..srgb
            }),
            extras.create_view(&layers),
        ];
        let sampler = if self.repeat.get(set).copied().unwrap_or(false) {
            &self.sampler_repeat
        } else {
            &self.sampler
        };
        let tiles = self.tiles.get(set).and_then(Option::as_ref);
        let pictures = tiles.and_then(|t| t.pictures.as_ref());
        let tile_views = [
            tiles
                .map_or(&self.no_extras, |t| &t.weights)
                .create_view(&layers),
            pictures.map_or(&self.no_extras, |p| &p.colors).create_view(
                &wgpu::TextureViewDescriptor {
                    dimension: layers.dimension,
                    ..srgb
                },
            ),
            pictures
                .map_or(&self.no_extras, |p| &p.values)
                .create_view(&layers),
        ];
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let texture = |k: usize| wgpu::BindingResource::TextureView(&views[k]);
        let tile = |k: usize| wgpu::BindingResource::TextureView(&tile_views[k]);
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material maps"),
            layout: &self.pipelines.maps,
            entries: &[
                entry(0, texture(0)),
                entry(1, texture(1)),
                entry(2, texture(2)),
                entry(3, wgpu::BindingResource::Sampler(sampler)),
                entry(4, texture(3)),
                entry(5, texture(4)),
                entry(6, uniform.as_entire_binding()),
                entry(7, tile(0)),
                entry(8, tile(1)),
                entry(9, tile(2)),
                entry(
                    10,
                    tiles
                        .map_or(&self.no_tiles.0, |t| &t.uniform)
                        .as_entire_binding(),
                ),
                entry(11, wgpu::BindingResource::Sampler(&self.no_tiles.1)),
            ],
        })
    }

    /// The texture of the maps besides the first three (for compute writes), if the set has any.
    pub fn extras_texture(&self, set: usize) -> Option<&wgpu::Texture> {
        self.maps(set)?.extras.as_ref()
    }

    fn maps(&self, set: usize) -> Option<&GpuMaps> {
        self.maps.get(set).and_then(Option::as_ref)
    }

    /// A view of a map for display in UI image widgets, with its allocation generation (the view
    /// must be re-registered when the generation changes). The view is `Rgba8Unorm`, so the UI
    /// receives the stored bytes: sRGB-encoded colour for base colour, raw values for data maps.
    pub fn map_display_view(
        &self,
        set: usize,
        kind: MapKind,
    ) -> Option<(wgpu::TextureView, u64, (u32, u32))> {
        let m = self.maps(set)?;
        let view = m.texture(kind).create_view(&wgpu::TextureViewDescriptor {
            format: Some(wgpu::TextureFormat::Rgba8Unorm),
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            ..Default::default()
        });
        Some((view, m.generation, m.size))
    }

    /// The texture behind a map (for compute writes, readback, and UIs that show wgpu textures
    /// themselves: `Rgba8Unorm`, gamma-encoded for base colour).
    pub fn map_texture(&self, set: usize, kind: MapKind) -> Option<&wgpu::Texture> {
        self.maps(set).map(|m| m.texture(kind))
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn clear_maps(&mut self) {
        self.maps.clear();
        self.tiles.clear();
        self.pictures.clear();
        self.out_of_memory.clear();
    }

    /// The picture [`ViewMode::Picture`] shows on Texture Set slot `set` (width, height and RGBA8
    /// pixels, rows from the top), or none.
    pub fn set_picture(&mut self, set: usize, picture: Option<(u32, u32, Vec<u8>)>) {
        if set >= self.pictures.len() {
            self.pictures.resize_with(set + 1, || None);
        }
        self.picture_changes += 1;
        self.pictures[set] = picture.map(|(width, height, rgba)| {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("picture on the model"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            write_rect(&self.queue, &texture, 0, (0, 0, width, height), &rgba);
            let repeats = self.repeat.get(set).copied().unwrap_or(false);
            let sampler = match repeats {
                true => &self.sampler_repeat,
                false => &self.sampler,
            };
            let view = texture.create_view(&Default::default());
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("picture on the model"),
                layout: &self.pipelines.behind,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            })
        });
    }

    /// Counts the changes of those pictures.
    pub fn picture_changes(&self) -> u64 {
        self.picture_changes
    }

    /// Uploads RGBA8 data for the rectangle `(x, y, w, h)` of one map.
    pub fn upload(&self, set: usize, kind: MapKind, rect: (u32, u32, u32, u32), rgba8: &[u8]) {
        if let Some(maps) = self.maps(set) {
            write_rect(&self.queue, maps.texture(kind), 0, rect, rgba8);
        }
    }

    /// Renders a frame into the offscreen target (resized to `size`) and returns a view of it for
    /// display in a UI that expects gamma-encoded `Rgba8Unorm` textures.
    pub fn render(&mut self, size: (u32, u32), params: &FrameParams) -> &wgpu::TextureView {
        self.draw(size, params, None)
    }

    /// Shows what was traced ([`trace_card::CardTracer::sums`], [`Renderer::upload_sums`]) with the
    /// view's effects, in the place of a rendered frame.
    pub fn develop(
        &mut self,
        size: (u32, u32),
        params: &FrameParams,
        sums: &wgpu::Buffer,
    ) -> &wgpu::TextureView {
        self.draw(size, params, Some(sums))
    }

    fn draw(
        &mut self,
        size: (u32, u32),
        params: &FrameParams,
        traced: Option<&wgpu::Buffer>,
    ) -> &wgpu::TextureView {
        let size = (size.0.max(1), size.1.max(1));
        if self.target.as_ref().is_none_or(|t| t.size != size) {
            self.target = Some(self.create_target(size));
        }
        let aspect = size.0 as f32 / size.1 as f32;
        let cam = params.camera;
        let eye = cam.eye();
        let view_proj: Mat4 = cam.projection(aspect) * cam.view();
        let behind = (cam.perspective(aspect) * cam.view()).inverse();
        let lighting = &params.lighting;
        let (key, key_color, rim) = main_light(lighting, &self.environment, &cam);
        let mode = params.mode.number() as f32;
        let mut brushes = [[0.0; 4]; MAX_BRUSH_CURSORS];
        for (slot, (c, r)) in brushes.iter_mut().zip(&params.brushes) {
            *slot = c.extend(*r).to_array();
        }
        let brush_count = params.brushes.len().min(MAX_BRUSH_CURSORS) as f32;
        let (grid_center, grid_cell, grid_extent) = self
            .mesh
            .as_ref()
            .map_or((Vec3::ZERO, 1.0, 10.0), |m| m.grid);
        // (Only the lit material shows shadows, and light that was followed has its own.)
        let look = lighting
            .shadows
            .filter(|_| params.mode == ViewMode::Lit && self.mesh.is_some() && traced.is_none());
        if look.is_some() && self.shadows.allocate(&self.device) {
            self.bind_frame();
        }
        let ball = self.shown().map_or((Vec3::ZERO, 1.0), |m| m.ball);
        let casts = key_color.max_element() > 1e-4;
        let key_view = shadows::light_view(key, ball.0, ball.1);
        let count = shadows::ambient_count(self.shown().map_or(0, |m| m.triangles));
        let ambient: Vec<Vec4> = self
            .environment
            .ambient
            .iter()
            .map(|a| environment::turned(a.truncate(), lighting.rotation).extend(a.w))
            .collect();
        let ambient_views: [Mat4; AMBIENT_LIGHTS] =
            std::array::from_fn(|k| shadows::light_view(ambient[k].truncate(), ball.0, ball.1));
        let (sin, cos) = lighting.rotation.to_radians().sin_cos();
        let last = (LEVELS - 1) as f32;
        let (background, blur) = match lighting.background {
            Background::Dark => ([0.0; 4], 0.0),
            Background::Environment(blur) => ([0.0, 0.0, 0.0, 1.0], blur.clamp(0.0, 1.0) * last),
            Background::Color([r, g, b]) => ([r, g, b, 2.0], 0.0),
        };
        // A texel of a shadow map, in world units.
        let texel = |size: u32| 2.02 * ball.1 / size as f32;
        let uniform = FrameUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: behind.to_cols_array_2d(),
            eye: eye.extend(f32::from(u8::from(cam.ortho))).to_array(),
            backward: cam.backward().extend(0.0).to_array(),
            brushes,
            params: Vec4::new(mode, params.exposure, lighting.intensity, 1.0).to_array(),
            key_dir: key.extend(0.0).to_array(),
            key_color: key_color.extend(rim).to_array(),
            grid: grid_center.extend(grid_cell).to_array(),
            grid_extent: [
                grid_extent,
                brush_count,
                f32::from(u8::from(!params.aids)),
                0.0,
            ],
            environment: [cos, sin, last, blur],
            background,
            wire: params.wireframe.map_or([0.0; 4], |w| {
                [
                    w.color[0],
                    w.color[1],
                    w.color[2],
                    w.opacity.clamp(0.0, 1.0),
                ]
            }),
            shadow: look.map_or([0.0; 4], |l| {
                [
                    l.strength.clamp(0.0, 1.0),
                    (0.5 + 5.5 * l.softness.clamp(0.0, 1.0)) / shadows::KEY_SIZE as f32,
                    count as f32,
                    f32::from(u8::from(casts)),
                ]
            }),
            shadow_offset: [
                texel(shadows::KEY_SIZE) * (2.0 + 6.0 * look.map_or(0.0, |l| l.softness)),
                texel(shadows::AMBIENT_SIZE) * 1.5,
                2.02 * ball.1,
                ball.1,
            ],
            key_view: key_view.to_cols_array_2d(),
            ambient_views: ambient_views.map(|m| m.to_cols_array_2d()),
            ambient: std::array::from_fn(|k| ambient[k].to_array()),
            display: [
                params.transform as u32 as f32,
                0.0,
                params.unit * 100.0,
                size.0.max(size.1) as f32,
            ],
        };
        self.queue
            .write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&uniform));

        self.write_surfaces(params, ball.1);
        self.write_tiles(params.tiles);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("viewport"),
            });
        let ground = look.is_some_and(|l| l.ground)
            && self
                .mesh
                .as_ref()
                // (Not over the model, when it is looked at from below.)
                .is_some_and(|m| cam.towards_viewer(m.grid.0).y > 0.0);
        if look.is_some()
            && let Some(mesh) = shown(&self.shape, &self.mesh)
        {
            // (What is cut out lets light by.)
            let draws: Vec<shadows::Draw> = mesh
                .draws
                .iter()
                .map(|(range, set)| shadows::Draw {
                    range: range.clone(),
                    cut: self
                        .maps(*set)
                        .filter(|m| m.has(ExtraMap::Emission))
                        .map(|m| m.bind_group.clone()),
                })
                .collect();
            let painted = match draws.iter().any(|d| d.cut.is_some()) {
                true => format!("{} {:?}", params.painted, params.surfaces),
                false => String::new(),
            };
            self.shadows.draw(
                &self.queue,
                &mut encoder,
                (casts.then_some(key_view), &ambient_views[..count]),
                &format!("{} {painted}", mesh.generation),
                &mesh.vertices,
                &draws,
            );
        }
        // Glass and skin are made of what is around them: they need the scene as light, as the
        // effects do.
        let has = |map: ExtraMap| {
            self.shown()
                .into_iter()
                .flat_map(|m| &m.draws)
                .any(|(_, set)| self.maps(*set).is_some_and(|m| m.has(map)))
        };
        let lit = params.mode == ViewMode::Lit;
        let glass = lit && has(ExtraMap::Transmission);
        let under = lit && has(ExtraMap::Subsurface);
        if traced.is_some() || lit && (glass || under || params.bare || params.effects.any()) {
            let develop = Develop {
                size,
                effects: params.effects,
                transform: params.transform,
                exposure: params.exposure,
                projection: cam.projection(aspect),
                distance: cam.distance,
                radius: &self.scatter_radii(params),
                bare: params.bare,
                seed: 0.0,
            };
            self.post.begin(&develop);
            let (light, depth) = match traced {
                Some(sums) => self.post.gather(&mut encoder, size, sums),
                None => self.draw_light(&mut encoder, params, size, (glass, under), ground),
            };
            let overlays = self.mesh.is_some()
                && (params.show_grid
                    || params.wireframe.is_some()
                    || !params.brushes.is_empty()
                    || params.aids && (!self.lines.is_empty() || self.cage.is_some()));
            self.finish(
                &mut encoder,
                params,
                &develop,
                (&light, &depth),
                overlays.then_some(traced.is_none()),
            );
        } else {
            self.post.rest();
            self.draw_shown(&mut encoder, params, ground);
        }
        self.queue.submit([encoder.finish()]);
        &self.target.as_ref().expect("made above").display_view
    }

    /// The radius of the ball the shown model fits in.
    fn model_across(&self) -> f32 {
        self.shown().map_or(1.0, |m| m.ball.1)
    }

    /// Tells the shader what the surfaces are like, where that changed.
    fn write_surfaces(&mut self, params: &FrameParams, size: f32) {
        for (set, maps) in self.maps.iter_mut().enumerate() {
            let Some(maps) = maps else { continue };
            let settings = params.surfaces.get(set).copied().unwrap_or_default();
            // (The model's size: across its ball.)
            let uniform =
                SurfaceUniform::new(&settings, &maps.layers, set, params.unit, 2.0 * size);
            if maps.written != Some(uniform) {
                self.queue
                    .write_buffer(&maps.uniform, 0, bytemuck::bytes_of(&uniform));
                maps.written = Some(uniform);
            }
        }
    }

    fn scatter_radii(&self, params: &FrameParams) -> Vec<[f32; 3]> {
        (0..self.maps.len())
            .map(|set| {
                let s = params.surfaces.get(set).copied().unwrap_or_default();
                scatter_radius(&s, params.unit)
            })
            .collect()
    }

    /// Draws the parts of the model `wanted` says so of (by whether their Texture Set can be seen
    /// through) with `kind`.
    fn draw_model(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        kind: Kind,
        wanted: impl Fn(&GpuMaps) -> bool,
    ) {
        let Some(mesh) = self.shown() else { return };
        pass.set_pipeline(&self.pipelines.get(kind));
        pass.set_vertex_buffer(0, mesh.vertices.slice(..));
        pass.set_vertex_buffer(1, mesh.colors.slice(..));
        for (range, set) in &mesh.draws {
            if let Some(maps) = self.maps(*set).filter(|m| wanted(m)) {
                if !matches!(kind, Kind::Marks | Kind::Depth) {
                    pass.set_bind_group(1, &maps.bind_group, &[]);
                }
                if kind == Kind::Picture {
                    let Some(Some(picture)) = self.pictures.get(*set) else {
                        continue;
                    };
                    pass.set_bind_group(2, picture, &[]);
                }
                pass.draw(range.clone(), 0..1);
            }
        }
    }

    /// The view as it is shown, in one pass.
    fn draw_shown(&self, encoder: &mut wgpu::CommandEncoder, params: &FrameParams, ground: bool) {
        let target = self.target.as_ref().expect("made before");
        let mut pass = scene_pass(
            encoder,
            &[(&target.msaa_view, Some(&target.color_view), false)],
            (&target.depth_view, false, false),
        );
        pass.set_bind_group(0, &self.frame_bind_group, &[]);
        pass.set_pipeline(&self.pipelines.get(Kind::Background));
        pass.draw(0..3, 0..1);
        self.draw_model(&mut pass, Kind::Model, |_| true);
        if params.mode == ViewMode::Picture {
            // (Over the model without one: where there is none, that is seen.)
            self.draw_model(&mut pass, Kind::Picture, |_| true);
        }
        if self.mesh.is_some() {
            if ground {
                pass.set_pipeline(&self.pipelines.get(Kind::Ground));
                pass.draw(0..6, 0..1);
            }
            if params.show_grid {
                pass.set_pipeline(&self.pipelines.get(Kind::Grid));
                pass.draw(0..6, 0..1);
            }
            if params.aids {
                self.draw_cage(&mut pass);
            }
        }
    }

    /// The scene as light, and its depth.
    fn draw_light(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        params: &FrameParams,
        size: (u32, u32),
        (glass, under): (bool, bool),
        ground: bool,
    ) -> (wgpu::Texture, wgpu::Texture) {
        let target = self.target.as_ref().expect("made before");
        let post = &self.post;
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let light4 = view(&post.texture("light, four samples", size, LIGHT_FORMAT, 1, SAMPLES));
        let under4 = under
            .then(|| view(&post.texture("under, four samples", size, LIGHT_FORMAT, 1, SAMPLES)));
        {
            let mut targets = vec![(&light4, None, true)];
            targets.extend(under4.as_ref().map(|v| (v, None, true)));
            let mut pass = scene_pass(encoder, &targets, (&target.depth_view, false, true));
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            if matches!(params.lighting.background, Background::Environment(_)) && !params.bare {
                pass.set_pipeline(&self.pipelines.get(Kind::Sky(under)));
                pass.draw(0..3, 0..1);
            }
            self.draw_model(&mut pass, Kind::Light(under), |m| {
                !m.has(ExtraMap::Transmission)
            });
            if ground && self.mesh.is_some() {
                pass.set_pipeline(&self.pipelines.get(Kind::GroundLight(under)));
                pass.draw(0..6, 0..1);
            }
        }
        let (mut light, mut depth) = post.resolve(
            encoder,
            size,
            "scene",
            &light4,
            &target.depth_view,
            under4.as_ref(),
        );
        if glass {
            let behind = post.behind(encoder, size, &light);
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("behind glass"),
                layout: &self.pipelines.behind,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view(&behind)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(post.sampler_between()),
                    },
                ],
            });
            {
                let mut pass = scene_pass(
                    encoder,
                    &[(&light4, None, true)],
                    (&target.depth_view, true, true),
                );
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                pass.set_bind_group(2, &group, &[]);
                self.draw_model(&mut pass, Kind::Glass, |m| m.has(ExtraMap::Transmission));
            }
            let front;
            (front, depth) =
                post.resolve(encoder, size, "glass", &light4, &target.depth_view, None);
            light = post.over(encoder, size, &light, &front);
        }
        (light, depth)
    }

    /// Light and depth developed with the effects into the view's picture, and what lies over it
    /// (`overlays`, if there is something: whether how far off the model is has been drawn).
    fn finish(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        params: &FrameParams,
        develop: &Develop<'_>,
        (light, depth): (&wgpu::Texture, &wgpu::Texture),
        overlays: Option<bool>,
    ) {
        let target = self.target.as_ref().expect("made before");
        let size = develop.size;
        let post = &self.post;
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let backdrop = view(&post.texture("backdrop", size, LIGHT_FORMAT, 1, 1));
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("backdrop"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &backdrop,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Default::default(),
                })],
                ..Default::default()
            });
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_pipeline(&self.pipelines.get(Kind::Backdrop));
            pass.draw(0..3, 0..1);
        }
        post.develop(
            encoder,
            develop,
            light,
            depth,
            &backdrop,
            (&self.table.view, &self.table_sampler),
            (&target.color_view, COLOR_FORMAT),
        );
        if let Some(there) = overlays {
            let over = view(&post.texture("overlays", size, COLOR_FORMAT, 1, 1));
            {
                let mut pass = scene_pass(
                    encoder,
                    &[(&target.msaa_view, Some(&over), false)],
                    (&target.depth_view, there, false),
                );
                pass.set_bind_group(0, &self.frame_bind_group, &[]);
                if !there {
                    self.draw_model(&mut pass, Kind::Depth, |_| true);
                }
                self.draw_model(&mut pass, Kind::Marks, |_| true);
                if params.aids {
                    self.draw_cage(&mut pass);
                }
                if params.show_grid {
                    pass.set_pipeline(&self.pipelines.get(Kind::Grid));
                    pass.draw(0..6, 0..1);
                }
            }
            post.lay(encoder, &over, (&target.color_view, COLOR_FORMAT));
        }
    }

    /// The texture the last [`Renderer::render`] drew into (`Rgba8Unorm` holding sRGB-encoded
    /// bytes, usable as a render attachment and for sampling), for UIs that show wgpu textures
    /// themselves. It is
    /// replaced when the frame size changes.
    pub fn target_texture(&self) -> Option<&wgpu::Texture> {
        self.target.as_ref().map(|t| &t.color)
    }

    /// Reads the last rendered frame back as tightly packed sRGB-encoded RGBA8. Blocks until the
    /// GPU finishes; intended for snapshots and golden-image tests, not per-frame use.
    pub fn read_target(&self) -> Option<(u32, u32, Vec<u8>)> {
        let target = self.target.as_ref()?;
        let (w, h) = target.size;
        let unpadded = w * 4;
        let padded = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.color,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range().ok()?;
        let mut out = Vec::with_capacity((unpadded * h) as usize);
        for row in data.chunks(padded as usize) {
            out.extend_from_slice(&row[..unpadded as usize]);
        }
        drop(data);
        buffer.unmap();
        Some((w, h, out))
    }

    fn create_target(&self, size: (u32, u32)) -> Target {
        let desc = |label, format, samples, usage| wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        };
        let msaa = self.device.create_texture(&desc(
            "viewport color (msaa)",
            COLOR_FORMAT,
            SAMPLES,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        ));
        // Stored as `Rgba8Unorm` holding sRGB-encoded bytes (written through an sRGB view), so
        // UIs that sample the texture itself show it without decoding it again.
        let color = self.device.create_texture(&wgpu::TextureDescriptor {
            view_formats: &[COLOR_FORMAT],
            ..desc(
                "viewport color",
                wgpu::TextureFormat::Rgba8Unorm,
                1,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            )
        });
        let depth = self.device.create_texture(&desc(
            "viewport depth",
            DEPTH_FORMAT,
            SAMPLES,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        ));
        Target {
            size,
            msaa_view: msaa.create_view(&Default::default()),
            color_view: color.create_view(&wgpu::TextureViewDescriptor {
                format: Some(COLOR_FORMAT),
                ..Default::default()
            }),
            display_view: color.create_view(&Default::default()),
            color,
            depth_view: depth.create_view(&Default::default()),
        }
    }
}

/// A pass over the scene into `targets` (each with what its samples are resolved into, and whether
/// they are kept), cleared; the depth is there already or cleared, and kept or not.
fn scene_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    targets: &[(&wgpu::TextureView, Option<&wgpu::TextureView>, bool)],
    (depth, there, kept): (&wgpu::TextureView, bool, bool),
) -> wgpu::RenderPass<'e> {
    let store = |kept| match kept {
        true => wgpu::StoreOp::Store,
        false => wgpu::StoreOp::Discard,
    };
    let attachments: Vec<_> = targets
        .iter()
        .map(|&(view, resolve_target, kept)| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: store(kept),
                },
            })
        })
        .collect();
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("viewport"),
        color_attachments: &attachments,
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(wgpu::Operations {
                load: match there {
                    true => wgpu::LoadOp::Load,
                    false => wgpu::LoadOp::Clear(1.0),
                },
                store: store(kept),
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

fn frame_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame: &wgpu::Buffer,
    [reflections, matt]: &[wgpu::TextureView; 2],
    environment: &wgpu::Sampler,
    shadows: &shadows::Shadows,
    (albedo, tables, table): (&wgpu::TextureView, &wgpu::Sampler, &wgpu::TextureView),
) -> wgpu::BindGroup {
    let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
    let view = wgpu::BindingResource::TextureView;
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("frame"),
        layout,
        entries: &[
            entry(0, frame.as_entire_binding()),
            entry(1, view(reflections)),
            entry(2, view(matt)),
            entry(3, wgpu::BindingResource::Sampler(environment)),
            entry(4, view(shadows.key_view())),
            entry(5, view(shadows.ambient_view())),
            entry(6, wgpu::BindingResource::Sampler(&shadows.sampler)),
            entry(7, view(albedo)),
            entry(8, wgpu::BindingResource::Sampler(tables)),
            entry(9, view(table)),
        ],
    })
}

/// The mesh that is drawn: with its height as shape, where there is one.
fn shown<'a>(shape: &'a Option<Shape>, mesh: &'a Option<GpuMesh>) -> Option<&'a GpuMesh> {
    let shape = shape.as_ref().filter(|s| s.is_placed());
    shape.map(|s| &s.mesh).or(mesh.as_ref())
}

/// Uploads an environment's pictures: the reflections (each level a mip) and the light on matt
/// surfaces.
fn environment_textures(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    environment: &EnvironmentMap,
) -> [wgpu::TextureView; 2] {
    let matt = std::slice::from_ref(&environment.matt);
    [
        environment_texture(device, queue, "environment", &environment.levels),
        environment_texture(device, queue, "environment, matt", matt),
    ]
}

/// Uploads a picture of light, each of `levels` a mip.
fn environment_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    levels: &[environment::Level],
) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: levels[0].width,
            height: levels[0].height,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (k, level) in levels.iter().enumerate() {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: k as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&level.texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(level.width * 8),
                rows_per_image: Some(level.height),
            },
            wgpu::Extent3d {
                width: level.width,
                height: level.height,
                depth_or_array_layers: 1,
            },
        );
    }
    texture.create_view(&Default::default())
}

/// The vertex ranges of the parts shown, joined where they follow each other.
fn draws(
    parts: &[Part],
    shown: impl Fn(usize, u32, u32) -> bool,
) -> Vec<(std::ops::Range<u32>, usize)> {
    let mut out: Vec<(std::ops::Range<u32>, usize)> = Vec::new();
    for p in parts.iter().filter(|p| shown(p.set, p.object, p.tile)) {
        match out.last_mut() {
            Some((r, set)) if *set == p.set && r.end == p.vertices.start => {
                r.end = p.vertices.end;
            }
            _ => out.push((p.vertices.clone(), p.set)),
        }
    }
    out
}

/// For each triangle, which of its sides are sides of the polygon it was cut from (bit `k`: the
/// side across from corner `k`). All three where the polygons are not known.
fn polygon_sides(surface: &SurfaceMesh) -> Vec<u32> {
    let mut out = vec![0b111; surface.triangles.len()];
    let mut start = 0;
    let mut sides: Vec<([[u32; 3]; 2], usize, usize)> = Vec::new();
    while start < out.len() {
        let face = surface.triangle_face[start];
        let mut end = start + 1;
        while face != u32::MAX && end < out.len() && surface.triangle_face[end] == face {
            end += 1;
        }
        if end - start > 1 {
            // A side two of the polygon's triangles share is inside it. (Shared by where it is:
            // the triangles may have vertices of their own.)
            sides.clear();
            for t in start..end {
                let corners = surface
                    .triangle_positions(t as u32)
                    .map(|p| p.to_array().map(f32::to_bits));
                for k in 0..3 {
                    let mut side = [corners[(k + 1) % 3], corners[(k + 2) % 3]];
                    side.sort_unstable();
                    sides.push((side, t, k));
                }
            }
            sides.sort_unstable();
            for pair in sides.windows(2) {
                if pair[0].0 == pair[1].0 {
                    for &(_, t, k) in pair {
                        out[t] &= !(1 << k);
                    }
                }
            }
        }
        start = end;
    }
    out
}

/// Whether a Texture Set whose triangles have the UV corners `uvs` is drawn as a texture that
/// repeats: some of them reach outside the 0-1 square. That is a mesh whose UVs were folded
/// into the square (`MeshObject::fold_uvs`): a triangle larger than the square, or one across
/// its edge, shows the texture again where it leaves it, as the texture will be used. (Drawn
/// clamped instead, it showed the texture's edge texels smeared across the rest of the
/// triangle.) A set inside the square is not, so that the texels at one edge never blend with
/// those at the other.
pub fn uvs_repeat(uvs: impl IntoIterator<Item = glam::Vec2>) -> bool {
    uvs.into_iter()
        .any(|uv| uv.is_finite() && (uv.min_element() < -1e-3 || uv.max_element() > 1.001))
}

/// The texture of `layers` maps of other channels (written by
/// `cadmium_gpu_compositor::Targets::extras`): its colours can be read through an sRGB view.
fn extras_texture(
    device: &wgpu::Device,
    label: &str,
    (width, height): (u32, u32),
    layers: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
    })
}

/// A texture of half floats: flat, or with a depth.
fn light_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    [width, height, depth]: [u32; 3],
    texels: &[[half::f16; 4]],
) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: depth,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: if depth > 1 {
            wgpu::TextureDimension::D3
        } else {
            wgpu::TextureDimension::D2
        },
        format: LIGHT_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(texels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 8),
            rows_per_image: Some(height),
        },
        size,
    );
    texture.create_view(&Default::default())
}

fn write_rect(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    layer: u32,
    rect: (u32, u32, u32, u32),
    rgba8: &[u8],
) {
    write_level(queue, texture, (layer, 0), rect, rgba8);
}

/// Writes `rect` of a level of a layer.
fn write_level(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    (layer, mip_level): (u32, u32),
    (x, y, w, h): (u32, u32, u32, u32),
    rgba8: &[u8],
) {
    if w == 0 || h == 0 || rgba8.len() < (w * h * 4) as usize {
        return;
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level,
            origin: wgpu::Origin3d { x, y, z: layer },
            aspect: wgpu::TextureAspect::All,
        },
        rgba8,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 4),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_uvs_outside_the_square_are_drawn_repeating() {
        use glam::Vec2;
        let cube = cadmium_mesh::fixtures::cube(1);
        let surface = SurfaceMesh::from_scene(&cube, 0).expect("uv set");
        assert!(!uvs_repeat(surface.uvs.iter().copied()));
        assert!(!uvs_repeat([Vec2::ZERO, Vec2::ONE, Vec2::new(1.0, 0.0)]));
        // A triangle four squares wide, folded so that its centre is in the square.
        assert!(uvs_repeat([
            Vec2::new(-2.0, -1.0),
            Vec2::new(2.0, -1.0),
            Vec2::new(2.0, 3.0)
        ]));
        assert!(uvs_repeat([Vec2::new(0.5, 1.2)]));
        // Not a number is no reason for anything.
        assert!(!uvs_repeat([Vec2::new(f32::NAN, 0.5)]));
    }

    #[test]
    fn the_shaders_are_valid_and_their_uniforms_are_laid_out_as_written() {
        for (name, source) in [
            ("viewport.wgsl", pipelines::shader_source()),
            ("shadow.wgsl", shadows::SHADER_SOURCE.to_owned()),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            for (_, ty) in module.types.iter() {
                if ty.name.as_deref() == Some("SetSurface")
                    && let wgpu::naga::TypeInner::Struct { span, .. } = &ty.inner
                {
                    assert_eq!(*span as usize, std::mem::size_of::<SurfaceUniform>());
                }
                if ty.name.as_deref() == Some("Frame")
                    && let wgpu::naga::TypeInner::Struct { members, span } = &ty.inner
                {
                    assert_eq!(*span as usize, std::mem::size_of::<FrameUniform>());
                    let offset = |field: &str| {
                        let m = members.iter().find(|m| m.name.as_deref() == Some(field));
                        m.unwrap_or_else(|| panic!("no {field}")).offset as usize
                    };
                    for (field, at) in [
                        ("eye", std::mem::offset_of!(FrameUniform, eye)),
                        ("params", std::mem::offset_of!(FrameUniform, params)),
                        ("key_color", std::mem::offset_of!(FrameUniform, key_color)),
                        (
                            "environment",
                            std::mem::offset_of!(FrameUniform, environment),
                        ),
                        ("wire", std::mem::offset_of!(FrameUniform, wire)),
                        (
                            "shadow_offset",
                            std::mem::offset_of!(FrameUniform, shadow_offset),
                        ),
                        (
                            "ambient_views",
                            std::mem::offset_of!(FrameUniform, ambient_views),
                        ),
                        ("ambient", std::mem::offset_of!(FrameUniform, ambient)),
                        ("display", std::mem::offset_of!(FrameUniform, display)),
                    ] {
                        assert_eq!(offset(field), at, "{field}");
                    }
                }
            }
        }
    }

    /// No pixel's work depends on anything but small constants.
    #[test]
    fn the_shaders_loops_are_bounded() {
        let source = pipelines::shader_source();
        let count = |text: &str| source.matches(text).count();
        // 25 looks at the main light's map, and 3 for each of the environment's lights.
        assert_eq!(count("var y = -2; y <= 2; y = y + 1"), 1);
        assert_eq!(count("var x = -2; x <= 2; x = x + 1"), 1);
        assert_eq!(count("let count = min(u32(frame.shadow.z), 32u);"), 1);
        assert_eq!(AMBIENT_LIGHTS, 32);
        // The two lights, the four samples of what is seen through, the three colours glass parts.
        assert_eq!(count("var k = 0u; k < 2u; k = k + 1u"), 1);
        assert_eq!(count("var k = 0u; k < 4u; k = k + 1u"), 1);
        assert_eq!(count("var k = 0u; k < 3u; k = k + 1u"), 2);
        assert_eq!(count("var k = 0u; k < min(count, 16u); k = k + 1u"), 1);
        // The tiled materials of a Texture Set.
        assert_eq!(count("let count = min(tiled.count.x, MAX_TILES);"), 1);
        assert_eq!(count("var k = 0u; k < count; k = k + 1u"), 2);
        assert_eq!(count("for ("), 9, "a loop these checks do not know");
        assert_eq!(count("while ") + count("loop "), 0);
    }

    #[test]
    fn the_diagonals_of_polygons_are_not_sides() {
        // The cube's faces are quads of two triangles each: every triangle has one diagonal.
        let mut scene = cadmium_mesh::fixtures::cube(1);
        let object = &mut scene.objects[0];
        let n = object.triangles.len();
        object.triangle_face = (0..n as u32).map(|t| t / 2).collect();
        let surface = SurfaceMesh::from_scene(&scene, 0).expect("surface");
        let sides = polygon_sides(&surface);
        for (t, s) in sides.iter().enumerate() {
            assert_eq!(s.count_ones(), 2, "triangle {t}: {s:b}");
            // The side left out is the longest.
            let k = (0..3).find(|k| s & (1 << k) == 0).expect("one");
            let p = surface.triangle_positions(t as u32);
            let length = |k: usize| p[(k + 1) % 3].distance(p[(k + 2) % 3]);
            assert!((0..3).all(|j| length(j) <= length(k) + 1e-5));
        }
        // Without polygons, every side counts.
        scene.objects[0].triangle_face.clear();
        let surface = SurfaceMesh::from_scene(&scene, 0).expect("surface");
        assert!(polygon_sides(&surface).iter().all(|&s| s == 0b111));
    }

    #[test]
    fn hidden_parts_are_left_out_of_what_is_drawn() {
        let part = |from: u32, to: u32, set, object, tile| Part {
            vertices: from..to,
            set,
            object,
            tile,
        };
        let parts = [
            part(0, 6, 0, 0, 1001),
            part(6, 9, 0, 1, 1001),
            part(9, 12, 0, 2, 1002),
            part(12, 18, 1, 1, 1001),
        ];
        // All of it: one draw for each Texture Set.
        assert_eq!(draws(&parts, |_, _, _| true), [(0..12, 0), (12..18, 1)]);
        assert_eq!(
            draws(&parts, |_, object, _| object != 1),
            [(0..6, 0), (9..12, 0)]
        );
        assert_eq!(draws(&parts, |set, _, _| set == 1), [(12..18, 1)]);
        assert_eq!(draws(&parts, |_, _, tile| tile == 1002), [(9..12, 0)]);
        assert!(draws(&parts, |_, _, _| false).is_empty());
    }

    #[test]
    fn the_main_light_is_the_suns_the_cameras_or_ones_own() {
        let camera = OrbitCamera::default();
        let studio = EnvironmentMap::built_in(environment::STUDIO).expect("studio");
        let day = EnvironmentMap::built_in("Clear Day").expect("day");
        let grey = EnvironmentMap::built_in("Overcast").expect("grey");
        let mut lighting = Lighting::default();
        let (by_camera, color, rim) = main_light(&lighting, &studio, &camera);
        assert_eq!((color, rim), (LAMP, 1.0));
        // The sun turns with its sky and gets brighter with it.
        let sun = day.sun.expect("sun");
        assert_eq!(
            main_light(&lighting, &day, &camera),
            (sun.direction, sun.color, 0.0)
        );
        lighting.rotation = 180.0;
        lighting.intensity = 2.0;
        let (towards, color, _) = main_light(&lighting, &day, &camera);
        assert!((towards.x + sun.direction.x).abs() < 1e-4);
        assert!((towards.y - sun.direction.y).abs() < 1e-4);
        assert!((color - sun.color * 2.0).length() < 1e-4);
        // A grey sky has none.
        assert_eq!(main_light(&lighting, &grey, &camera).1, Vec3::ZERO);
        lighting.light = LightFrom::Camera;
        assert_eq!(main_light(&lighting, &grey, &camera).0, by_camera);
        lighting.light = LightFrom::Direction(Vec3::X * 3.0);
        lighting.strength = 0.5;
        assert_eq!(
            main_light(&lighting, &day, &camera),
            (Vec3::X, LAMP * 0.5, 0.0)
        );
    }

    /// Compiles the shader and all pipelines on a real device and renders every view mode.
    /// Skips when no adapter is present (headless CI without GPU).
    #[test]
    fn pipeline_builds_and_renders() {
        let Some((_, device, queue)) = cadmium_gpu::test_device() else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let mut r = Renderer::new(&device, &queue);
        let scene = cadmium_mesh::fixtures::cube(1);
        let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv set");
        r.set_mesh(&surface, &[Some(0), Some(1)]);
        r.ensure_maps(
            0,
            64,
            64,
            &[Channel::BaseColor, Channel::Coat, Channel::Subsurface],
        );
        r.ensure_maps(1, 32, 32, &[Channel::Transmission, Channel::Opacity]);
        let mut camera = OrbitCamera::default();
        camera.frame(Vec3::splat(-0.5), Vec3::splat(0.5));
        r.set_layout_colors(&vec![[255, 0, 0]; surface.triangles.len()]);
        for mode in ViewMode::ALL {
            r.render(
                (64, 48),
                &FrameParams {
                    camera,
                    mode,
                    exposure: 1.0,
                    lighting: Lighting {
                        shadows: Some(ShadowLook {
                            strength: 1.0,
                            softness: 0.3,
                            ground: true,
                        }),
                        background: Background::Environment(0.2),
                        ..Default::default()
                    },
                    wireframe: Some(Wireframe {
                        color: [1.0; 3],
                        opacity: 0.5,
                    }),
                    brushes: vec![(Vec3::ZERO, 0.1), (Vec3::X, 0.1)],
                    show_grid: true,
                    ..Default::default()
                },
            );
        }
        let (w, h, px) = r.read_target().expect("readback");
        assert_eq!((w, h, px.len()), (64, 48, 64 * 48 * 4));
        for kind in [MapKind::BaseColor, MapKind::Orm, MapKind::Normal] {
            assert!(r.map_display_view(0, kind).is_some());
        }
    }
}
