//! Pictures laid over the surface: what fill layers and masks take a picture for instead of one
//! value. An imported image or one of the built-in repeating textures is placed on the model by a
//! projection (its UVs, three planes, one plane, a cylinder or a sphere) and read at every texel.
//!
//! The rule is shared: this module prepares a placement and a texture ([`TexturePlacement::prepare`],
//! [`SurfaceTexture::prepare`]) for the CPU reference compositor, which samples them here, and
//! for the GPU compositor, whose shader (`place` and `texture_value` in `composite.wgsl`) does the
//! same with the same numbers.
//!
//! A picture finer than the Texture Set's texels is halved until it is not, once for the whole
//! layer, so that it does not alias and neither side needs to filter across sizes.

use crate::alpha::{ALPHA_SIZE, ResourceId};
use crate::builtin::{BuiltinAlpha, TILE_SIDE};
use crate::image::{ImageLibrary, luminance, srgb_lut};
use crate::ribbon::BuiltinRibbon;
use cadmium_material::color::linear_to_srgb;
use cadmium_material::{Channel, Semantics};
use glam::{EulerRot, Quat, Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;
use std::sync::Arc;

/// Where a picture comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub enum TextureSource {
    /// One of the built-in alphas, grey: the repeating ones 1024 texels a side, with 16 bits.
    Builtin(BuiltinAlpha),
    /// An imported image (a project resource).
    Image(ResourceId),
    /// One of the built-in ribbons: its height, and how solid it is. (Laid along paths.)
    Ribbon(BuiltinRibbon),
}

impl TextureSource {
    /// Its size in texels (`None`: its image is missing).
    pub fn size(self, images: &ImageLibrary) -> Option<(u32, u32)> {
        match self {
            TextureSource::Builtin(a) if a.tiles() => Some((TILE_SIDE, TILE_SIDE)),
            TextureSource::Builtin(_) => Some((ALPHA_SIZE, ALPHA_SIZE)),
            TextureSource::Ribbon(r) => Some(r.size()),
            TextureSource::Image(id) => {
                let i = images.get(id)?;
                Some((i.width.max(1), i.height.max(1)))
            }
        }
    }
}

/// Which part of a picture is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Component {
    /// Its colour (its brightness, for a channel of one value).
    #[default]
    Color,
    Red,
    Green,
    Blue,
    Alpha,
}

impl Component {
    pub const ALL: [Component; 5] = [
        Component::Color,
        Component::Red,
        Component::Green,
        Component::Blue,
        Component::Alpha,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Component::Color => "Color",
            Component::Red => "Red",
            Component::Green => "Green",
            Component::Blue => "Blue",
            Component::Alpha => "Alpha",
        }
    }
}

/// A picture as one channel (or a mask) takes it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SurfaceTexture {
    pub source: TextureSource,
    #[serde(default, skip_serializing_if = "is_default")]
    pub component: Component,
    /// The values black and white stand for; for a normal map, `high` multiplies the normals
    /// (x and y: their strength; -y: a map whose green points down).
    #[serde(default = "zeros", skip_serializing_if = "is_zeros")]
    pub low: [f32; 3],
    #[serde(default = "ones", skip_serializing_if = "is_ones")]
    pub high: [f32; 3],
}

fn zeros() -> [f32; 3] {
    [0.0; 3]
}

fn ones() -> [f32; 3] {
    [1.0; 3]
}

fn is_zeros(v: &[f32; 3]) -> bool {
    *v == [0.0; 3]
}

fn is_ones(v: &[f32; 3]) -> bool {
    *v == [1.0; 3]
}

fn is_default<T: Default + PartialEq>(v: &T) -> bool {
    *v == T::default()
}

/// How a picture is laid on the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureProjection {
    /// By the model's UVs: once per tile at size 1.
    #[default]
    Uv,
    /// Along three axes, blended by which way the surface faces: no seams, no stretching.
    Triplanar,
    /// Straight through the model along one direction.
    Planar,
    /// Wrapped around an axis.
    Cylindrical,
    /// Wrapped around a point.
    Spherical,
    /// Stretched over a grid of points on the model (a [`crate::WarpGrid`]).
    Warp,
}

impl TextureProjection {
    pub const ALL: [TextureProjection; 6] = [
        TextureProjection::Uv,
        TextureProjection::Triplanar,
        TextureProjection::Planar,
        TextureProjection::Cylindrical,
        TextureProjection::Spherical,
        TextureProjection::Warp,
    ];

    pub fn label(self) -> &'static str {
        match self {
            TextureProjection::Uv => "UV",
            TextureProjection::Triplanar => "Triplanar",
            TextureProjection::Planar => "Planar",
            TextureProjection::Cylindrical => "Cylindrical",
            TextureProjection::Spherical => "Spherical",
            TextureProjection::Warp => "Warp",
        }
    }

    /// Whether the size is a share of a whole (the UV tile, a turn around the axis) rather than of
    /// the model's size.
    pub fn counts_repeats(self) -> bool {
        !matches!(
            self,
            TextureProjection::Triplanar | TextureProjection::Planar
        )
    }
}

/// What lies beyond a picture's edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Repeat {
    /// The picture again.
    #[default]
    Tile,
    /// The picture again, every other one mirrored.
    Mirror,
    /// Nothing.
    Once,
}

impl Repeat {
    pub const ALL: [Repeat; 3] = [Repeat::Tile, Repeat::Mirror, Repeat::Once];

    pub fn label(self) -> &'static str {
        match self {
            Repeat::Tile => "Repeat",
            Repeat::Mirror => "Mirror",
            Repeat::Once => "Once",
        }
    }
}

/// Where a picture lies. Sizes and places are relative to the model (its bounding box's diagonal
/// and middle), so a placement means the same on a revised or another model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TexturePlacement {
    pub projection: TextureProjection,
    pub repeat: Repeat,
    /// Width of one repeat: a share of the UV tile, of the model's size, or of a full turn.
    pub size: f32,
    /// Height of a repeat relative to what the picture's proportions make it. (By the UVs of a
    /// square tile: to the tile, which every picture covers. On tiles that are not square pictures
    /// keep their proportions, in texels: see [`covering_stretch`].)
    pub stretch: f32,
    /// Turned in its own plane, degrees counter-clockwise.
    pub rotation_deg: f32,
    /// Shifted, in repeats.
    pub offset: [f32; 2],
    /// Middle of the projection, from the model's middle, in model sizes.
    pub center: [f32; 3],
    /// How the projection is turned (degrees about x, y and z).
    pub turn_deg: [f32; 3],
    /// Triplanar: how softly the three sides blend, 0-1.
    pub blend: f32,
    /// Planar: surfaces turned further than this from the projection get nothing (180: none).
    pub max_angle_deg: f32,
    /// Planar: how deep the projection reaches, in model sizes (0: all the way through).
    pub depth: f32,
    /// How wide a repeat is in reality, in metres, where that is what is wanted: `size` is what it
    /// comes to on the model it is on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub real: Option<f32>,
}

impl Default for TexturePlacement {
    fn default() -> Self {
        TexturePlacement {
            projection: TextureProjection::Uv,
            repeat: Repeat::Tile,
            size: 1.0,
            stretch: 1.0,
            rotation_deg: 0.0,
            offset: [0.0; 2],
            center: [0.0; 3],
            turn_deg: [0.0; 3],
            blend: 0.25,
            max_angle_deg: 180.0,
            depth: 0.0,
            real: None,
        }
    }
}

/// The ranges placements are kept to.
pub const TEXTURE_SIZE: (f32, f32) = (0.001, 100.0);
pub const TEXTURE_STRETCH: (f32, f32) = (0.01, 100.0);

impl TexturePlacement {
    /// A placement along three axes, a repeat being `size` of the model.
    pub fn triplanar(size: f32) -> Self {
        TexturePlacement {
            projection: TextureProjection::Triplanar,
            size,
            ..Default::default()
        }
    }

    pub fn turn(&self) -> Quat {
        let [x, y, z] = self.turn_deg.map(f32::to_radians);
        Quat::from_euler(EulerRot::YXZ, y, x, z).normalize()
    }

    /// Sets how the projection is turned.
    pub fn set_turn(&mut self, q: Quat) {
        let (y, x, z) = q.normalize().to_euler(EulerRot::YXZ);
        self.turn_deg = [x, y, z].map(f32::to_degrees);
    }

    /// The same picture over a UV tile instead of a grid of points (which stands for one while a
    /// picture is warped).
    pub(crate) fn over_a_tile(&self) -> Self {
        TexturePlacement {
            projection: TextureProjection::Uv,
            ..*self
        }
    }

    /// The projection's middle on a model with these bounds.
    pub fn center_in(&self, lo: Vec3, hi: Vec3) -> Vec3 {
        (lo + hi) * 0.5 + Vec3::from(self.center) * model_size(lo, hi)
    }

    pub fn validate(&self) -> Result<(), String> {
        let within = |name: &str, v: f32, (lo, hi): (f32, f32)| {
            if (lo..=hi).contains(&v) {
                Ok(())
            } else {
                Err(format!("{name} {v} is outside [{lo}, {hi}]"))
            }
        };
        within("size", self.size, TEXTURE_SIZE)?;
        within("stretch", self.stretch, TEXTURE_STRETCH)?;
        within("rotation", self.rotation_deg, (-360.0, 360.0))?;
        within("blend", self.blend, (0.0, 1.0))?;
        within("angle", self.max_angle_deg, (0.0, 180.0))?;
        within("depth", self.depth, (0.0, 100.0))?;
        for v in self.offset {
            within("offset", v, (-1000.0, 1000.0))?;
        }
        for v in self.center {
            within("center", v, (-100.0, 100.0))?;
        }
        for v in self.turn_deg {
            within("turn", v, (-360.0, 360.0))?;
        }
        Ok(())
    }

    /// The placement in the numbers the CPU and the GPU sample by.
    pub fn prepare(&self, ctx: &TextureContext) -> PreparedPlacement {
        let size = self.size.clamp(TEXTURE_SIZE.0, TEXTURE_SIZE.1);
        let (sin, cos) = self.rotation_deg.to_radians().sin_cos();
        let model = model_size(ctx.bounds_min, ctx.bounds_max);
        let turn = self.turn();
        let mut p = PreparedPlacement {
            projection: self.projection,
            repeat: self.repeat,
            turn,
            center: self.center_in(ctx.bounds_min, ctx.bounds_max),
            scale: 1.0 / (size * model),
            cos,
            sin,
            offset: Vec2::from(self.offset) + Vec2::splat(0.5),
            extra: [0.0; 2],
        };
        match self.projection {
            TextureProjection::Uv | TextureProjection::Warp => {
                // A picture laid once lies in the middle of the tile; a repeated one starts at
                // its corner.
                let anchor = if self.repeat == Repeat::Once {
                    0.5
                } else {
                    0.0
                };
                p.center = Vec3::new(anchor, anchor, 0.0);
                p.offset = Vec2::from(self.offset) + Vec2::splat(anchor);
                p.scale = 1.0 / size;
                // (Pictures keep their proportions on tiles that are not square.)
                p.extra[0] = ctx.tile[1].max(1) as f32 / ctx.tile[0].max(1) as f32;
            }
            TextureProjection::Triplanar => {
                let hard = 1.0 - self.blend.clamp(0.0, 1.0);
                p.extra[0] = 2.0 + 30.0 * hard * hard;
            }
            TextureProjection::Planar => {
                p.extra[0] = if self.max_angle_deg >= 180.0 {
                    -2.0
                } else {
                    self.max_angle_deg.to_radians().cos()
                };
                p.extra[1] = self.depth.max(0.0) * model;
            }
            TextureProjection::Cylindrical => {
                // Along the axis the picture keeps its proportions at this distance from it.
                let half = (ctx.bounds_max - ctx.bounds_min) * 0.5;
                let across = |axis: Vec3| {
                    let a = turn * axis;
                    a.abs().dot(half)
                };
                let radius = across(Vec3::X).max(across(Vec3::Z)).max(1e-6);
                p.extra[0] = radius;
                p.scale = 1.0 / (size * TAU * radius);
            }
            TextureProjection::Spherical => p.scale = 1.0 / (size * TAU),
        }
        p
    }

    /// The width of one repeat in texels of the Texture Set (on average, where the projection
    /// is not the model's own).
    pub fn repeat_texels(&self, ctx: &TextureContext) -> f32 {
        let size = self.size.clamp(TEXTURE_SIZE.0, TEXTURE_SIZE.1);
        let texel = ctx.texel_world.max(1e-12);
        match self.projection {
            TextureProjection::Uv | TextureProjection::Warp => size * ctx.tile[0] as f32,
            TextureProjection::Triplanar | TextureProjection::Planar => {
                size * model_size(ctx.bounds_min, ctx.bounds_max) / texel
            }
            TextureProjection::Cylindrical => size * TAU * self.prepare(ctx).extra[0] / texel,
            TextureProjection::Spherical => {
                size * TAU * 0.5 * model_size(ctx.bounds_min, ctx.bounds_max) / 3f32.sqrt() / texel
            }
        }
    }
}

/// The [`TexturePlacement::stretch`] with which a picture laid by the UVs at size 1 covers a tile of
/// `tile` texels, all of it and once.
pub fn covering_stretch(tile: [u32; 2], picture: (u32, u32)) -> f32 {
    let [w, h] = tile.map(|v| v.max(1) as f32);
    if w == h {
        return 1.0;
    }
    (h / w * picture.0.max(1) as f32 / picture.1.max(1) as f32)
        .clamp(TEXTURE_STRETCH.0, TEXTURE_STRETCH.1)
}

fn model_size(lo: Vec3, hi: Vec3) -> f32 {
    (hi - lo).length().max(1e-6)
}

/// What placements are relative to: the model and the Texture Set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextureContext {
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    /// Texels of one UV tile, across and down.
    pub tile: [u32; 2],
    /// World size of a texel, on average over the Texture Set's surface.
    pub texel_world: f32,
}

/// A placement in the numbers both compositors sample by.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreparedPlacement {
    pub projection: TextureProjection,
    pub repeat: Repeat,
    pub turn: Quat,
    /// World position of its middle; UV: the point of the tile it is turned and sized about.
    pub center: Vec3,
    /// Repeats per world unit (UV: per tile; around an axis or a point: per radian).
    pub scale: f32,
    pub cos: f32,
    pub sin: f32,
    /// The picture's coordinates (in repeats, v up) at the middle.
    pub offset: Vec2,
    /// UV: the height of a tile in its widths. Triplanar: the exponent of the blend. Planar: the cosine of the widest angle, and the
    /// depth in world units. Cylindrical: the radius it is in proportion at.
    pub extra: [f32; 2],
}

/// A point of the surface a picture is read at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TexturePoint {
    /// Off the surface there are only UVs.
    pub valid: bool,
    /// UVs, v up, whole numbers counting UDIM tiles.
    pub uv: Vec2,
    pub position: Vec3,
    pub normal: Vec3,
    /// The surface's tangent (`w`: which side the bitangent is on), for normal maps.
    pub tangent: Vec4,
}

/// Where a picture is read for one point: on up to three planes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextureCoords {
    /// Place on each plane, in repeats of the picture's width from the middle.
    pub at: [Vec2; 3],
    /// Share of each plane; they sum to 1.
    pub weight: [f32; 3],
    /// How far the projection covers the point.
    pub cover: f32,
    /// For normal maps, per plane: the picture's right and up in the surface's tangent space.
    pub axes: [[Vec2; 2]; 3],
}

/// Fades 0 -> 1 around `edge` over `width`.
fn ramp(v: f32, edge: f32, width: f32) -> f32 {
    ((v - edge) / width + 0.5).clamp(0.0, 1.0)
}

impl PreparedPlacement {
    /// Where the picture is read at `p`. The shader's `place` is a port of this.
    pub fn coords(&self, p: &TexturePoint) -> TextureCoords {
        let mut out = TextureCoords {
            at: [Vec2::ZERO; 3],
            weight: [1.0, 0.0, 0.0],
            cover: 1.0,
            axes: [[Vec2::X, Vec2::Y]; 3],
        };
        if self.projection == TextureProjection::Uv {
            let at = (p.uv - self.center.truncate()) * Vec2::new(1.0, self.extra[0]);
            let (at, right, up) = self.turned(at, Vec2::X, Vec2::Y);
            out.at[0] = at;
            out.axes[0] = [right, up];
            return out;
        }
        if !p.valid {
            out.cover = 0.0;
            return out;
        }
        let back = self.turn.conjugate();
        let q = back * (p.position - self.center);
        let n = back * p.normal;
        // The surface's tangent frame, in the projection's own.
        let side = if p.tangent.w < 0.0 { -1.0 } else { 1.0 };
        let t = (p.tangent.truncate() - p.normal * p.normal.dot(p.tangent.truncate()))
            .normalize_or(p.normal.any_orthonormal_vector());
        let b = back * (p.normal.cross(t) * side);
        let t = back * t;
        let flat = |v: Vec3| Vec2::new(v.dot(t), v.dot(b));
        let mut plane = |k: usize, at: Vec2, right: Vec3, up: Vec3| {
            let (at, right, up) = self.turned(at, flat(right), flat(up));
            out.at[k] = at;
            out.axes[k] = [right, up];
        };
        match self.projection {
            // (A warped picture is painted before it gets here: see `crate::laid`.)
            TextureProjection::Uv | TextureProjection::Warp => {}
            TextureProjection::Triplanar => {
                let sign = |v: f32| if v < 0.0 { -1.0 } else { 1.0 };
                let s = Vec3::new(sign(n.x), sign(n.y), sign(n.z));
                plane(0, Vec2::new(-s.x * q.z, q.y), -Vec3::Z * s.x, Vec3::Y);
                plane(1, Vec2::new(q.x, -s.y * q.z), Vec3::X, -Vec3::Z * s.y);
                plane(2, Vec2::new(s.z * q.x, q.y), Vec3::X * s.z, Vec3::Y);
                let power = self.extra[0];
                let mut w = [n.x, n.y, n.z].map(|v| v.abs().powf(power));
                let strongest = w[0].max(w[1]).max(w[2]);
                for v in &mut w {
                    if *v < 0.004 * strongest {
                        *v = 0.0;
                    }
                }
                let sum = (w[0] + w[1] + w[2]).max(1e-20);
                out.weight = w.map(|v| v / sum);
            }
            TextureProjection::Planar => {
                plane(0, q.truncate(), Vec3::X, Vec3::Y);
                if self.extra[0] > -1.5 {
                    out.cover *= ramp(n.z, self.extra[0], 0.05);
                }
                if self.extra[1] > 0.0 {
                    out.cover *= ramp(-q.z.abs(), -0.5 * self.extra[1], 0.05 * self.extra[1]);
                }
            }
            TextureProjection::Cylindrical => {
                let around = q.x.atan2(q.z);
                let right = Vec3::new(around.cos(), 0.0, -around.sin());
                plane(0, Vec2::new(around * self.extra[0], q.y), right, Vec3::Y);
            }
            TextureProjection::Spherical => {
                let around = q.x.atan2(q.z);
                let (sin, cos) = around.sin_cos();
                let up = (q.y / q.length().max(1e-12)).clamp(-1.0, 1.0);
                let across = (1.0 - up * up).max(0.0).sqrt();
                plane(
                    0,
                    Vec2::new(around, up.asin()),
                    Vec3::new(cos, 0.0, -sin),
                    Vec3::new(-up * sin, across, -up * cos),
                );
            }
        }
        out
    }

    /// A place on a plane (with its right and up) as the turned picture has it.
    pub(crate) fn turned(&self, at: Vec2, right: Vec2, up: Vec2) -> (Vec2, Vec2, Vec2) {
        let (c, s) = (self.cos, self.sin);
        (
            Vec2::new(c * at.x + s * at.y, c * at.y - s * at.x) * self.scale,
            right * c + up * s,
            up * c - right * s,
        )
    }
}

/// How a picture's texels are packed (one word each, on the CPU and the GPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TexelFormat {
    /// 8 bits each: sRGB colour, alpha.
    Color = 0,
    /// 8 bits each: raw values, alpha.
    Data = 1,
    /// 16 bits: one raw value; 8 bits: alpha.
    Scalar = 2,
}

/// A picture at one size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureMip {
    pub width: u32,
    pub height: u32,
    pub format: TexelFormat,
    pub words: Vec<u32>,
}

/// What a [`TextureMip`] is of (the key both compositors keep it by).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MipKey {
    pub source: TextureSource,
    pub component: Component,
    pub format: TexelFormat,
    /// Times it has been halved (below 0: an SVG file drawn at twice its size, and so on).
    pub level: i32,
}

fn decode(format: TexelFormat, word: u32) -> Vec4 {
    let byte = |shift: u32| (word >> shift & 0xff) as usize;
    match format {
        TexelFormat::Color => {
            let lut = srgb_lut();
            Vec4::new(
                lut[byte(0)],
                lut[byte(8)],
                lut[byte(16)],
                byte(24) as f32 / 255.0,
            )
        }
        TexelFormat::Data => {
            Vec4::new(
                byte(0) as f32,
                byte(8) as f32,
                byte(16) as f32,
                byte(24) as f32,
            ) / 255.0
        }
        TexelFormat::Scalar => {
            let v = (word & 0xffff) as f32 / 65535.0;
            Vec4::new(v, v, v, byte(16) as f32 / 255.0)
        }
    }
}

fn encode(format: TexelFormat, v: Vec4) -> u32 {
    let byte = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u32;
    let four = |x: f32, y: f32, z: f32| byte(x) | byte(y) << 8 | byte(z) << 16 | byte(v.w) << 24;
    match format {
        TexelFormat::Color => four(
            linear_to_srgb(v.x),
            linear_to_srgb(v.y),
            linear_to_srgb(v.z),
        ),
        TexelFormat::Data => four(v.x, v.y, v.z),
        TexelFormat::Scalar => (v.x.clamp(0.0, 1.0) * 65535.0).round() as u32 | byte(v.w) << 16,
    }
}

impl TextureMip {
    /// Read between its texels at `at` (0-1, v up); over the left and right edge into itself with
    /// `wraps`.
    pub fn sample(&self, at: Vec2, wraps: bool) -> Vec4 {
        let (x, y) = (
            at.x * self.width as f32 - 0.5,
            (1.0 - at.y) * self.height as f32 - 0.5,
        );
        let (fx, fy) = (x.floor(), y.floor());
        let column = |i: f32| {
            let (i, n) = (i as i32, self.width as i32);
            if wraps {
                i.rem_euclid(n) as u32
            } else {
                i.clamp(0, n - 1) as u32
            }
        };
        let row = |i: f32| (i as i32).clamp(0, self.height as i32 - 1) as u32;
        let (x0, x1, y0, y1) = (column(fx), column(fx + 1.0), row(fy), row(fy + 1.0));
        let top = self.texel(x0, y0).lerp(self.texel(x1, y0), x - fx);
        let bottom = self.texel(x0, y1).lerp(self.texel(x1, y1), x - fx);
        top.lerp(bottom, y - fy)
    }

    fn texel(&self, x: u32, y: u32) -> Vec4 {
        decode(self.format, self.words[(y * self.width + x) as usize])
    }

    /// The picture at half the size: each texel the mean of those it covers, by their alpha.
    fn halved(&self) -> TextureMip {
        let (w, h) = ((self.width / 2).max(1), (self.height / 2).max(1));
        // The texels (with their shares) under texel `i` of `n` over `of` texels.
        let under = |i: u32, n: u32, of: u32| -> Vec<(u32, f32)> {
            let step = of as f32 / n as f32;
            let (a, b) = (i as f32 * step, (i + 1) as f32 * step);
            (a as u32..(b.ceil() as u32).min(of))
                .filter_map(|k| {
                    let share = b.min(k as f32 + 1.0) - a.max(k as f32);
                    (share > 1e-4).then_some((k, share))
                })
                .collect()
        };
        let columns: Vec<_> = (0..w).map(|x| under(x, w, self.width)).collect();
        let mut words = vec![0u32; (w * h) as usize];
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
        let rows = (h as usize).div_ceil(threads).max(16);
        std::thread::scope(|scope| {
            for (k, part) in words.chunks_mut(rows * w as usize).enumerate() {
                let columns = &columns;
                scope.spawn(move || {
                    for (r, row) in part.chunks_mut(w as usize).enumerate() {
                        let lines = under((k * rows + r) as u32, h, self.height);
                        for (out, cells) in row.iter_mut().zip(columns) {
                            let (mut sum, mut plain, mut n) = (Vec4::ZERO, Vec4::ZERO, 0.0);
                            for &(y, wy) in &lines {
                                for &(x, wx) in cells {
                                    let v = self.texel(x, y);
                                    let share = wx * wy;
                                    sum += (v.truncate() * v.w).extend(v.w) * share;
                                    plain += v * share;
                                    n += share;
                                }
                            }
                            let v = if sum.w > 1e-6 {
                                (sum.truncate() / sum.w).extend(sum.w / n)
                            } else {
                                (plain.truncate() / n).extend(0.0)
                            };
                            *out = encode(self.format, v);
                        }
                    }
                });
            }
        });
        TextureMip {
            width: w,
            height: h,
            format: self.format,
            words,
        }
    }
}

/// A picture ready to be read for one channel.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedTexture {
    pub mip: Arc<TextureMip>,
    pub key: MipKey,
    pub low: Vec3,
    pub high: Vec3,
    /// Heights of a repeat per width: the picture's proportions and the stretch.
    pub aspect: f32,
    pub repeat: Repeat,
    pub offset: Vec2,
    /// Texels of the Texture Set across a repeat (the edge of a picture laid once is a texel
    /// wide).
    pub texels: f32,
    /// Its colours are normals.
    pub normal: bool,
}

impl SurfaceTexture {
    pub fn new(source: TextureSource) -> Self {
        SurfaceTexture {
            source,
            component: Component::Color,
            low: zeros(),
            high: ones(),
        }
    }

    pub fn image(&self) -> Option<ResourceId> {
        match self.source {
            TextureSource::Image(id) => Some(id),
            TextureSource::Builtin(_) | TextureSource::Ribbon(_) => None,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self
            .low
            .iter()
            .chain(&self.high)
            .all(|v| (-100.0..=100.0).contains(v))
        {
            Ok(())
        } else {
            Err(format!(
                "texture values {:?} to {:?} are outside [-100, 100]",
                self.low, self.high
            ))
        }
    }

    /// The picture for `channel` (`None`: for a mask) at the size `placement` shows it at, or
    /// `None` while its image is missing.
    pub fn prepare(
        &self,
        channel: Option<Channel>,
        placement: &TexturePlacement,
        ctx: &TextureContext,
        images: &ImageLibrary,
    ) -> Option<PreparedTexture> {
        let normal = channel == Some(Channel::Normal);
        let color = channel.is_some_and(|c| c.semantics() == Semantics::Color);
        let grey = !matches!(self.source, TextureSource::Image(_));
        let format = if normal {
            TexelFormat::Data
        } else if color && !grey && self.component == Component::Color {
            TexelFormat::Color
        } else {
            TexelFormat::Scalar
        };
        // (Only a single value has a component to choose.)
        let component = match format {
            TexelFormat::Scalar => self.component,
            _ => Component::Color,
        };
        let (width, height) = self.source.size(images)?;
        let texels = placement.repeat_texels(ctx).max(1e-3);
        let level = images.level(self.source, width as f32 / texels);
        let key = MipKey {
            source: self.source,
            component,
            format,
            level,
        };
        let proportions = match placement.projection {
            TextureProjection::Uv | TextureProjection::Warp if ctx.tile[0] == ctx.tile[1] => 1.0,
            _ => width as f32 / height as f32,
        };
        Some(PreparedTexture {
            mip: images.mip(key)?,
            key,
            low: Vec3::from(self.low),
            high: Vec3::from(self.high),
            aspect: proportions
                / placement
                    .stretch
                    .clamp(TEXTURE_STRETCH.0, TEXTURE_STRETCH.1),
            repeat: placement.repeat,
            offset: placement.prepare(ctx).offset,
            texels,
            normal,
        })
    }
}

impl PreparedTexture {
    /// The value at a point and how far it covers it. The shader's `texture_value` is a port of
    /// this.
    pub fn value(&self, at: &TextureCoords) -> (Vec4, f32) {
        let (mut sum, mut slope, mut cover) = (Vec3::ZERO, Vec2::ZERO, 0.0);
        for k in 0..3 {
            let share = at.weight[k];
            if share <= 0.0 {
                continue;
            }
            let (v, c, flip) = self.read(at.at[k]);
            let c = c * share;
            if self.normal {
                let n = (v * 2.0 - Vec3::ONE) * self.high;
                let steep = Vec2::new(n.x, n.y) * flip / n.z.max(0.05);
                slope += (at.axes[k][0] * steep.x + at.axes[k][1] * steep.y) * c;
            } else {
                sum += (self.low + (self.high - self.low) * v) * c;
            }
            cover += c;
        }
        if cover <= 1e-6 {
            return (Vec4::ZERO, 0.0);
        }
        let v = if self.normal {
            (slope / cover).extend(1.0).normalize()
        } else {
            sum / cover
        };
        (v.extend(1.0), cover * at.cover)
    }

    /// The picture at a place on one plane: its colour as it is stored, and its alpha.
    pub fn at(&self, at: Vec2) -> (Vec3, f32) {
        let (v, cover, _) = self.read(at);
        (v, cover)
    }

    /// The picture at a place on one plane: its colour, how far it covers the place, and the
    /// signs of its axes there.
    fn read(&self, at: Vec2) -> (Vec3, f32, Vec2) {
        let (w, h) = (self.mip.width as f32, self.mip.height as f32);
        // In repeats, v up, from the picture's lower left corner.
        let mut s = Vec2::new(at.x, at.y * self.aspect) + self.offset;
        let (mut cover, mut flip) = (1.0, Vec2::ONE);
        match self.repeat {
            Repeat::Tile => s -= s.floor(),
            Repeat::Mirror => {
                s -= (s * 0.5).floor() * 2.0;
                for k in 0..2 {
                    if s[k] > 1.0 {
                        s[k] = 2.0 - s[k];
                        flip[k] = -1.0;
                    }
                }
            }
            Repeat::Once => {
                let across = Vec2::new(self.texels, self.texels / self.aspect);
                let edge = s.min(Vec2::ONE - s) * across + Vec2::splat(0.5);
                cover = edge.x.clamp(0.0, 1.0) * edge.y.clamp(0.0, 1.0);
                if cover <= 0.0 {
                    return (Vec3::ZERO, 0.0, flip);
                }
            }
        }
        let (x, y) = (s.x * w - 0.5, (1.0 - s.y) * h - 0.5);
        let (fx, fy) = (x.floor(), y.floor());
        let wraps = self.repeat == Repeat::Tile;
        let index = |i: f32, n: u32| -> u32 {
            let i = i as i32;
            if wraps {
                i.rem_euclid(n as i32) as u32
            } else {
                i.clamp(0, n as i32 - 1) as u32
            }
        };
        let (x0, x1) = (index(fx, self.mip.width), index(fx + 1.0, self.mip.width));
        let (y0, y1) = (index(fy, self.mip.height), index(fy + 1.0, self.mip.height));
        let (tx, ty) = (x - fx, y - fy);
        let texel = |x, y| self.mip.texel(x, y);
        let top = texel(x0, y0).lerp(texel(x1, y0), tx);
        let bottom = texel(x0, y1).lerp(texel(x1, y1), tx);
        let v = top.lerp(bottom, ty);
        (v.truncate(), cover * v.w, flip)
    }
}

impl ImageLibrary {
    /// How often `source` is halved when it is `finer` times as fine as where it is shown. A drawing
    /// is drawn larger where it is coarser.
    pub(crate) fn level(&self, source: TextureSource, finer: f32) -> i32 {
        let least = match source {
            TextureSource::Image(id) => -self.enlarges(id),
            _ => 0,
        };
        (finer.log2().round() as i32).clamp(least, 16)
    }

    /// The picture `key` names, made when it is first asked for; `None` when its image is
    /// missing.
    pub fn mip(&self, key: MipKey) -> Option<Arc<TextureMip>> {
        if let Some(m) = self.kept_mip(&key) {
            return Some(m);
        }
        let mip = if key.level <= 0 {
            self.whole(key)?
        } else {
            // From the next larger one (kept as well: a slider passes through the sizes).
            let larger = self.mip(MipKey {
                level: key.level - 1,
                ..key
            })?;
            if larger.width == 1 && larger.height == 1 {
                larger.as_ref().clone()
            } else {
                larger.halved()
            }
        };
        let mip = Arc::new(mip);
        self.keep_mip(key, mip.clone());
        Some(mip)
    }

    fn whole(&self, key: MipKey) -> Option<TextureMip> {
        let (width, height, words) = match key.source {
            TextureSource::Builtin(a) => {
                let word = |v: u16| match key.format {
                    TexelFormat::Scalar => u32::from(v) | (0xff << 16),
                    _ => (u32::from(v >> 8) * 0x01_0101) | (0xff << 24),
                };
                match a.tile() {
                    Some(t) => (TILE_SIDE, TILE_SIDE, t.iter().map(|&v| word(v)).collect()),
                    None => {
                        let words = a.image().data.iter();
                        let words = words.map(|&v| word(u16::from(v) * 257)).collect();
                        (ALPHA_SIZE, ALPHA_SIZE, words)
                    }
                }
            }
            TextureSource::Ribbon(r) => {
                let (w, h) = r.size();
                let words = r.words().iter();
                let words = match key.format {
                    TexelFormat::Scalar => words.copied().collect(),
                    // (Grey: the height's upper 8 bits.)
                    _ => words
                        .map(|&v| ((v >> 8 & 0xff) * 0x01_0101) | (v >> 16 & 0xff) << 24)
                        .collect(),
                };
                (w, h, words)
            }
            TextureSource::Image(id) => {
                let larger = (key.level < 0)
                    .then(|| self.drawn(id, -key.level))
                    .flatten();
                let image = match &larger {
                    Some(i) => i,
                    None => self.get(id)?,
                };
                let deep = self.deep(id).filter(|_| larger.is_none());
                let texel = |i: usize| -> [f32; 4] {
                    match deep {
                        Some(d) => std::array::from_fn(|k| f32::from(d[i * 4 + k]) / 65535.0),
                        None => std::array::from_fn(|k| f32::from(image.data[i * 4 + k]) / 255.0),
                    }
                };
                let count = (image.width * image.height) as usize;
                let words = (0..count)
                    .map(|i| match key.format {
                        // (As they are: 8 bits are what these keep.)
                        TexelFormat::Color | TexelFormat::Data => {
                            u32::from_le_bytes(std::array::from_fn(|k| image.data[i * 4 + k]))
                        }
                        TexelFormat::Scalar => {
                            let c = texel(i);
                            let (v, a) = match key.component {
                                Component::Color => (luminance(Vec3::new(c[0], c[1], c[2])), c[3]),
                                Component::Red => (c[0], c[3]),
                                Component::Green => (c[1], c[3]),
                                Component::Blue => (c[2], c[3]),
                                Component::Alpha => (c[3], 1.0),
                            };
                            encode(TexelFormat::Scalar, Vec4::new(v, v, v, a))
                        }
                    })
                    .collect();
                (image.width, image.height, words)
            }
        };
        Some(TextureMip {
            width,
            height,
            format: key.format,
            words,
        })
    }
}
