//! What the view is given of each Texture Set: its maps, and what its surface is like all over.

use bytemuck::{Pod, Zeroable};
use cadmium_material::openpbr::OpacityMode;
use cadmium_material::{Channel, ExtraMap, SurfaceSettings};

/// Which of the material maps a texture upload targets. All maps are `Rgba8Unorm` textures that
/// the GPU compositor writes with compute shaders; base colour holds sRGB-encoded bytes and is
/// sampled through an `Rgba8UnormSrgb` view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapKind {
    /// sRGB-encoded base colour.
    BaseColor,
    /// r = AO, g = roughness, b = metallic (linear data).
    Orm,
    /// Encoded OpenGL tangent-space normal.
    Normal,
}

/// `SetSurface` of `viewport.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct SurfaceUniform {
    layers: [i32; ExtraMap::COUNT],
    base: [f32; 4],
    more: [f32; 4],
    inside: [f32; 4],
    scatter: [f32; 4],
    radius: [f32; 4],
    film: [f32; 4],
}

impl SurfaceUniform {
    /// `unit`: how many metres a length of one in the model is; `size`: how large the model is.
    pub fn new(
        s: &SurfaceSettings,
        layers: &[Option<u32>; ExtraMap::COUNT],
        set: usize,
        unit: f32,
        size: f32,
    ) -> SurfaceUniform {
        let length = |cm: f32| cm * 0.01 / unit.max(1e-9);
        let [sr, sg, sb] = s.transmission_scatter;
        let [r, g, b] = scatter_radius(s, unit);
        SurfaceUniform {
            layers: layers.map(|l| l.map_or(-1, |l| l as i32)),
            base: [s.ior, s.diffuse_roughness, s.coat_ior, s.coat_darkening],
            more: [
                s.coat_relief,
                s.emission,
                match s.opacity {
                    OpacityMode::Blend => 0.0,
                    OpacityMode::Cutout => 1.0,
                    OpacityMode::Ignore => 2.0,
                },
                s.cutoff,
            ],
            inside: [
                length(s.transmission_depth),
                s.transmission_scatter_anisotropy,
                s.dispersion,
                s.abbe_number,
            ],
            scatter: [sr, sg, sb, f32::from(u8::from(s.thin_walled))],
            radius: [r, g, b, s.subsurface_anisotropy],
            film: [
                s.thin_film_ior,
                s.displacement * size,
                0.0,
                (set + 1) as f32,
            ],
        }
    }
}

/// How far each colour of light gets under the surface, in lengths of the model.
pub fn scatter_radius(s: &SurfaceSettings, unit: f32) -> [f32; 3] {
    s.subsurface_radius_scale
        .map(|k| k * s.subsurface_radius * 0.01 / unit.max(1e-9))
}

#[derive(Debug)]
pub(crate) struct GpuMaps {
    pub size: (u32, u32),
    /// Incremented whenever the textures are reallocated, so UI-side registrations can refresh.
    pub generation: u64,
    pub base: wgpu::Texture,
    pub orm: wgpu::Texture,
    pub normal: wgpu::Texture,
    /// The maps its other channels need, a layer each.
    pub extras: Option<wgpu::Texture>,
    pub layers: [Option<u32>; ExtraMap::COUNT],
    pub uniform: wgpu::Buffer,
    pub written: Option<SurfaceUniform>,
    pub bind_group: wgpu::BindGroup,
}

impl GpuMaps {
    pub fn texture(&self, kind: MapKind) -> &wgpu::Texture {
        match kind {
            MapKind::BaseColor => &self.base,
            MapKind::Orm => &self.orm,
            MapKind::Normal => &self.normal,
        }
    }

    pub fn has(&self, map: ExtraMap) -> bool {
        self.layers[map as usize].is_some()
    }
}

/// What the layers of a set with `channels` are before anything is painted.
pub(crate) fn untouched(map: ExtraMap) -> [u8; 4] {
    let value = |c: Channel| {
        let v = c.default_value();
        let byte = |x: f32| {
            let x = if c.is_color() {
                cadmium_material::color::linear_to_srgb(x)
            } else {
                x
            };
            cadmium_material::color::quantize_u8(x)
        };
        [byte(v.x), byte(v.y), byte(v.z)]
    };
    if let Some((color, v)) = map.pair() {
        let [r, g, b] = value(color);
        return [r, g, b, value(v)[0]];
    }
    match map {
        ExtraMap::Fine => [
            value(Channel::Anisotropy)[0],
            value(Channel::AnisotropyAngle)[0],
            value(Channel::CoatRoughness)[0],
            value(Channel::FuzzRoughness)[0],
        ],
        _ => [
            value(Channel::ThinFilm)[0],
            value(Channel::ThinFilmThickness)[0],
            0,
            255,
        ],
    }
}
