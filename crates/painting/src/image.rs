//! Projection and stencil images, and the screen-space placement that maps surface points onto
//! them.
//!
//! An image is an imported project resource kept as 8-bit RGBA. It is sampled bilinearly
//! after each texel is decoded, sRGB colours through [`srgb_lut`] and data channels as-is. The
//! GPU brush (`image_texel` / `image_sample` in `brush.wgsl`) applies the same rule, using the
//! same table.

use crate::alpha::ResourceId;
use crate::texture::{MipKey, TextureMip};
use cadmium_material::{Channel, Semantics};
use glam::{Mat4, Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// An 8-bit RGBA image, row-major, top row first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// How an image texel is decoded for a channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decode {
    /// sRGB-encoded colour -> linear RGB; alpha is linear.
    Color,
    /// Raw values (roughness, height, normal maps...).
    Data,
}

impl Decode {
    pub fn for_channel(channel: Channel) -> Decode {
        match channel.semantics() {
            Semantics::Color => Decode::Color,
            _ => Decode::Data,
        }
    }
}

/// sRGB -> linear for every 8-bit level. The CPU and GPU decode through this table so they
/// agree exactly.
pub fn srgb_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|i| cadmium_material::color::srgb_to_linear(i as f32 / 255.0))
    })
}

impl RgbaImage {
    pub fn aspect(&self) -> f32 {
        self.width.max(1) as f32 / self.height.max(1) as f32
    }

    /// Texel `(x, y)` (clamped to the image), decoded.
    pub fn texel(&self, x: u32, y: u32, decode: Decode) -> Vec4 {
        let x = x.min(self.width.saturating_sub(1));
        let y = y.min(self.height.saturating_sub(1));
        let i = ((y * self.width + x) * 4) as usize;
        let px = &self.data[i..i + 4];
        match decode {
            Decode::Color => {
                let lut = srgb_lut();
                Vec4::new(
                    lut[px[0] as usize],
                    lut[px[1] as usize],
                    lut[px[2] as usize],
                    px[3] as f32 / 255.0,
                )
            }
            Decode::Data => Vec4::new(
                px[0] as f32 / 255.0,
                px[1] as f32 / 255.0,
                px[2] as f32 / 255.0,
                px[3] as f32 / 255.0,
            ),
        }
    }

    /// Bilinear sample at image coordinates `(u, v)` in `[0, 1]^2` (v down, texel centres at
    /// `(i + 0.5) / size`), clamped to the edge.
    pub fn sample(&self, uv: Vec2, decode: Decode) -> Vec4 {
        let (w, h) = (self.width.max(1) as f32, self.height.max(1) as f32);
        let x = (uv.x * w - 0.5).clamp(0.0, w - 1.0);
        let y = (uv.y * h - 0.5).clamp(0.0, h - 1.0);
        let (ix, iy) = (x as u32, y as u32);
        let (tx, ty) = (x - ix as f32, y - iy as f32);
        let a = self.texel(ix, iy, decode);
        let b = self.texel(ix + 1, iy, decode);
        let c = self.texel(ix, iy + 1, decode);
        let d = self.texel(ix + 1, iy + 1, decode);
        let top = a + (b - a) * tx;
        let bottom = c + (d - c) * tx;
        top + (bottom - top) * ty
    }
}

/// An image made of shapes, which can be drawn at any size.
pub trait Drawing: std::fmt::Debug + Send + Sync {
    /// Whether it can be drawn this large.
    fn fits(&self, width: u32, height: u32) -> bool;
    fn draw(&self, width: u32, height: u32) -> Option<RgbaImage>;
}

/// Imported images available to strokes (projection sources and stencils).
#[derive(Debug, Clone, Default)]
pub struct ImageLibrary {
    /// What the images that are drawings (SVG files) are drawn by, where they are shown larger.
    drawings: HashMap<ResourceId, Arc<dyn Drawing>>,
    images: HashMap<ResourceId, Arc<RgbaImage>>,
    /// The full values of images with 16 bits a channel (RGBA), for textures of single values.
    deep: HashMap<ResourceId, Arc<Vec<u16>>>,
    /// Pictures made of the images for textures (shared by copies of the library).
    mips: Arc<Mutex<Mips>>,
}

#[derive(Debug, Default)]
struct Mips {
    kept: HashMap<MipKey, (Arc<TextureMip>, u64)>,
    /// Counts up with every use.
    clock: u64,
}

/// Words of pictures kept that nothing uses (each 4 bytes).
const KEPT_WORDS: usize = 64 << 20;

impl ImageLibrary {
    pub fn empty() -> &'static ImageLibrary {
        static EMPTY: OnceLock<ImageLibrary> = OnceLock::new();
        EMPTY.get_or_init(ImageLibrary::default)
    }

    pub fn insert(&mut self, id: ResourceId, image: RgbaImage) {
        self.images.insert(id, Arc::new(image));
    }

    pub fn get(&self, id: ResourceId) -> Option<&Arc<RgbaImage>> {
        self.images.get(&id)
    }

    /// Adds the 16-bit values (RGBA) of an image already inserted.
    pub fn insert_deep(&mut self, id: ResourceId, values: Vec<u16>) {
        if self
            .images
            .get(&id)
            .is_some_and(|i| i.data.len() == values.len())
        {
            self.deep.insert(id, Arc::new(values));
        }
    }

    /// Adds what an image already inserted is drawn by.
    pub fn insert_drawing(&mut self, id: ResourceId, drawing: Arc<dyn Drawing>) {
        self.drawings.insert(id, drawing);
    }

    /// How often image `id` can be doubled in size and be as sharp as before.
    pub(crate) fn enlarges(&self, id: ResourceId) -> i32 {
        let (Some(d), Some(i)) = (self.drawings.get(&id), self.images.get(&id)) else {
            return 0;
        };
        (1..=4)
            .take_while(|k| d.fits(i.width << k, i.height << k))
            .last()
            .unwrap_or(0)
    }

    /// Image `id` drawn at its size doubled `times` times.
    pub(crate) fn drawn(&self, id: ResourceId, times: i32) -> Option<Arc<RgbaImage>> {
        let i = self.images.get(&id)?;
        let times = times.clamp(0, 4);
        self.drawings
            .get(&id)?
            .draw(i.width << times, i.height << times)
            .map(Arc::new)
    }

    pub(crate) fn deep(&self, id: ResourceId) -> Option<&Arc<Vec<u16>>> {
        self.deep.get(&id)
    }

    /// Takes image `id` over from `other` if it is there (an id is the hash of its file: the
    /// image is the same), so that it is not decoded again.
    pub fn take_over(&mut self, id: ResourceId, other: &ImageLibrary) -> bool {
        let Some(image) = other.images.get(&id) else {
            return false;
        };
        self.images.insert(id, image.clone());
        if let Some(d) = other.deep.get(&id) {
            self.deep.insert(id, d.clone());
        }
        if let Some(d) = other.drawings.get(&id) {
            self.drawings.insert(id, d.clone());
        }
        self.mips = other.mips.clone();
        true
    }

    pub(crate) fn kept_mip(&self, key: &MipKey) -> Option<Arc<TextureMip>> {
        let mut mips = self.mips.lock().unwrap_or_else(|e| e.into_inner());
        mips.clock += 1;
        let now = mips.clock;
        mips.kept.get_mut(key).map(|(m, used)| {
            *used = now;
            m.clone()
        })
    }

    /// Keeps a picture, letting go of those used longest ago when there are many (what a
    /// compositor holds stays with it).
    pub(crate) fn keep_mip(&self, key: MipKey, mip: Arc<TextureMip>) {
        let mut mips = self.mips.lock().unwrap_or_else(|e| e.into_inner());
        mips.clock += 1;
        let now = mips.clock;
        mips.kept.insert(key, (mip, now));
        let mut total: usize = mips.kept.values().map(|(m, _)| m.words.len()).sum();
        while total > KEPT_WORDS && mips.kept.len() > 1 {
            let Some(oldest) = mips
                .kept
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(k, _)| *k)
            else {
                break;
            };
            if let Some((m, _)) = mips.kept.remove(&oldest) {
                total -= m.words.len();
            }
        }
    }

    pub fn ids(&self) -> impl Iterator<Item = ResourceId> + '_ {
        self.images.keys().copied()
    }
}

/// Which "screen" a stroke's screen-space tools work in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewSpace {
    /// The 3D view's camera.
    #[default]
    Camera,
    /// The 2D view: the UV layout, in the proportions of the texture (see [`uv_to_view`]).
    Uv,
}

/// Converts texture coordinates to UV-space view units: x right, y up, the texture spanning
/// `[-aspect, aspect] * [-1, 1]`, `aspect` being its width by its height.
pub fn uv_to_view(uv: Vec2, aspect: f32) -> Vec2 {
    Vec2::new((uv.x * 2.0 - 1.0) * aspect, 1.0 - uv.y * 2.0)
}

/// The inverse of [`uv_to_view`].
pub fn view_to_uv(view: Vec2, aspect: f32) -> Vec2 {
    Vec2::new((view.x / aspect + 1.0) * 0.5, (1.0 - view.y) * 0.5)
}

/// The view a stroke was painted from: the camera of the 3D view, or the UV layout of the 2D
/// view. Screen-space tools (projection, stencils, clone offsets, smudge and blur lookups) work
/// through it, so replay does not depend on the current view.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StrokeView {
    /// Projection * view, column-major (WebGPU clip space: depth in `[0, 1]`). Unused in UV
    /// space.
    pub view_proj: [[f32; 4]; 4],
    /// Viewport width / height. In UV space, the texture's (1 in strokes from before textures
    /// could be other than square: their view was the UV square whatever the texture's shape).
    pub aspect: f32,
    #[serde(default, skip_serializing_if = "is_camera")]
    pub space: ViewSpace,
    /// UV space: view units per world unit where the stroke started (sizes the blur kernel).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub uv_scale: f32,
}

fn is_camera(s: &ViewSpace) -> bool {
    *s == ViewSpace::Camera
}

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

impl StrokeView {
    pub fn new(view_proj: Mat4, aspect: f32) -> StrokeView {
        StrokeView {
            view_proj: view_proj.to_cols_array_2d(),
            aspect,
            space: ViewSpace::Camera,
            uv_scale: 0.0,
        }
    }

    /// A stroke painted in the 2D view of a texture `aspect` times as wide as it is high, where
    /// `uv_scale` view units span one world unit.
    pub fn uv(uv_scale: f32, aspect: f32) -> StrokeView {
        StrokeView {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            aspect,
            space: ViewSpace::Uv,
            uv_scale: if uv_scale.is_finite() {
                uv_scale.max(0.0)
            } else {
                0.0
            },
        }
    }

    pub fn matrix(&self) -> Mat4 {
        Mat4::from_cols_array_2d(&self.view_proj)
    }

    /// Precomputed matrices for repeated projection and ray queries.
    pub fn frame(&self) -> ViewFrame {
        let m = self.matrix();
        ViewFrame {
            view_proj: m,
            inverse: m.inverse(),
            aspect: self.aspect.max(1e-6),
            space: self.space,
            uv_scale: self.uv_scale,
        }
    }
}

/// [`StrokeView`] with its inverse, for evaluation.
#[derive(Debug, Clone, Copy)]
pub struct ViewFrame {
    pub view_proj: Mat4,
    pub inverse: Mat4,
    pub aspect: f32,
    pub space: ViewSpace,
    pub uv_scale: f32,
}

impl ViewFrame {
    /// Where the surface point `p` with texture coordinates `uv` lies in the stroke's view, in
    /// view units, or `None` behind the camera.
    pub fn point(&self, p: Vec3, uv: Vec2) -> Option<Vec2> {
        match self.space {
            ViewSpace::Camera => self.to_view(p),
            ViewSpace::Uv => Some(uv_to_view(uv, self.aspect)),
        }
    }

    /// The point's screen position in *view units*: x in `[-aspect, aspect]`, y in `[-1, 1]`
    /// (+y up), or `None` behind the camera.
    pub fn to_view(&self, p: Vec3) -> Option<Vec2> {
        let c = self.view_proj * p.extend(1.0);
        if c.w <= 1e-9 {
            return None;
        }
        Some(Vec2::new(c.x / c.w * self.aspect, c.y / c.w))
    }

    /// The camera ray through a screen position in view units: `(origin on the near plane,
    /// direction to the far plane)`. Points along it are `origin + t * dir` for `t in [0, 1]`.
    pub fn ray(&self, view: Vec2) -> (Vec3, Vec3) {
        let ndc = Vec2::new(view.x / self.aspect, view.y);
        let near = self.inverse * ndc.extend(0.0).extend(1.0);
        let far = self.inverse * ndc.extend(1.0).extend(1.0);
        let near = near.truncate() / near.w;
        let far = far.truncate() / far.w;
        (near, far - near)
    }
}

/// Where an image sits on screen.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Placement {
    /// Centre in view units (see [`ViewFrame::to_view`]).
    pub center: [f32; 2],
    /// Half the image height in view units (1 = the image spans the viewport's height).
    pub scale: f32,
    /// Counter-clockwise rotation in degrees.
    pub rotation_deg: f32,
    /// Repeat the image beyond its edges instead of leaving them unpainted.
    pub tile: bool,
}

impl Default for Placement {
    fn default() -> Self {
        Placement {
            center: [0.0, 0.0],
            scale: 0.5,
            rotation_deg: 0.0,
            tile: false,
        }
    }
}

impl Placement {
    pub fn sanitized(mut self) -> Placement {
        let finite = |v: f32, d: f32| if v.is_finite() { v } else { d };
        self.center = self.center.map(|c| finite(c, 0.0).clamp(-100.0, 100.0));
        self.scale = finite(self.scale, 0.5).clamp(1e-3, 100.0);
        self.rotation_deg = finite(self.rotation_deg, 0.0).rem_euclid(360.0);
        self
    }

    /// Image coordinates `[0, 1]^2` (v down) of a screen position for an image of `aspect`
    /// (width / height), or `None` outside an untiled image.
    pub fn image_uv(&self, view: Vec2, aspect: f32) -> Option<Vec2> {
        let (s, c) = self.rotation_deg.to_radians().sin_cos();
        let d = view - Vec2::from(self.center);
        // Rotate by -rotation into the image frame.
        let local = Vec2::new(d.x * c + d.y * s, -d.x * s + d.y * c) / self.scale;
        let uv = Vec2::new(local.x / aspect.max(1e-6) * 0.5 + 0.5, 0.5 - local.y * 0.5);
        if self.tile {
            Some(uv - uv.floor())
        } else if (0.0..=1.0).contains(&uv.x) && (0.0..=1.0).contains(&uv.y) {
            Some(uv)
        } else {
            None
        }
    }

    /// The image's four corners in view units (top-left, top-right, bottom-right,
    /// bottom-left), for drawing the overlay.
    pub fn corners(&self, aspect: f32) -> [Vec2; 4] {
        let (s, c) = self.rotation_deg.to_radians().sin_cos();
        let (hw, hh) = (self.scale * aspect, self.scale);
        [(-hw, hh), (hw, hh), (hw, -hh), (-hw, -hh)]
            .map(|(x, y)| Vec2::from(self.center) + Vec2::new(x * c - y * s, x * s + y * c))
    }
}

/// Where a projection's images are laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectionSpace {
    /// Placed on the screen (or the 2D view's layout).
    #[default]
    Screen,
    /// Across each dab's stamp: a textured brush.
    Brush,
}

/// Paints images projected from the screen (or across each stamp) instead of constant channel
/// values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Projection {
    /// Image per channel; channels without one deposit the stroke's constant value.
    pub images: std::collections::BTreeMap<Channel, ResourceId>,
    pub placement: Placement,
    #[serde(default, skip_serializing_if = "is_screen")]
    pub space: ProjectionSpace,
}

fn is_screen(s: &ProjectionSpace) -> bool {
    *s == ProjectionSpace::Screen
}

/// A screen-space mask over every dab: paint passes where the image is white (its luminance
/// times its alpha).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stencil {
    pub image: ResourceId,
    pub placement: Placement,
    #[serde(default)]
    pub invert: bool,
}

/// Rec. 709 luminance of raw (data) values.
pub fn luminance(v: Vec3) -> f32 {
    v.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

impl Stencil {
    /// Stencil strength at a screen position (0 outside an untiled stencil, or 1 when inverted).
    pub fn value(&self, image: &RgbaImage, view: Vec2) -> f32 {
        let v = self
            .placement
            .image_uv(view, image.aspect())
            .map_or(0.0, |uv| {
                let t = image.sample(uv, Decode::Data);
                luminance(t.truncate()) * t.w
            });
        if self.invert { 1.0 - v } else { v }
    }
}

/// The value an image deposits into `channel` (straight, linear), and its alpha.
pub fn image_deposit(texel: Vec4, channel: Channel) -> (Vec4, f32) {
    let rgb = texel.truncate();
    let v = match channel {
        c if c.is_color() => rgb,
        Channel::Normal => (rgb * 2.0 - Vec3::ONE).normalize_or(Vec3::Z),
        _ => Vec3::splat(luminance(rgb)),
    };
    (v.extend(1.0), texel.w)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checker() -> RgbaImage {
        // 2x1: black | white, opaque.
        RgbaImage {
            width: 2,
            height: 1,
            data: vec![0, 0, 0, 255, 255, 255, 255, 255],
        }
    }

    #[test]
    fn placement_maps_the_image_rectangle() {
        let p = Placement {
            center: [0.5, 0.0],
            scale: 0.5,
            ..Default::default()
        };
        // A 2:1 image of half-height 0.5 spans x in [-0.5, 1.5], y in [-0.5, 0.5].
        let uv = p.image_uv(Vec2::new(-0.5, 0.5), 2.0).expect("corner");
        assert!((uv - Vec2::ZERO).length() < 1e-6);
        let uv = p.image_uv(Vec2::new(1.5, -0.5), 2.0).expect("corner");
        assert!((uv - Vec2::ONE).length() < 1e-6);
        assert!(p.image_uv(Vec2::new(1.7, 0.0), 2.0).is_none());
        let tiled = Placement { tile: true, ..p };
        let uv = tiled.image_uv(Vec2::new(1.75, 0.0), 2.0).expect("tiled");
        assert!((uv.x - 0.125).abs() < 1e-5);
        // Corners agree with the mapping.
        let corners = p.corners(2.0);
        assert!((corners[0] - Vec2::new(-0.5, 0.5)).length() < 1e-6);
        assert!((corners[2] - Vec2::new(1.5, -0.5)).length() < 1e-6);
    }

    #[test]
    fn rotation_turns_the_image() {
        let p = Placement {
            rotation_deg: 90.0,
            scale: 1.0,
            ..Default::default()
        };
        // Rotated 90 degrees CCW: the image's right edge (u = 1) points up.
        let uv = p.image_uv(Vec2::new(0.0, 0.9), 1.0).expect("inside");
        assert!(uv.x > 0.9, "{uv}");
    }

    #[test]
    fn sampling_decodes_then_interpolates() {
        let img = checker();
        let mid = img.sample(Vec2::new(0.5, 0.5), Decode::Color);
        assert!((mid.x - 0.5).abs() < 1e-6, "linear-space average: {mid}");
        let edge = img.sample(Vec2::new(0.0, 0.5), Decode::Data);
        assert_eq!(edge.x, 0.0);
        let grey = RgbaImage {
            width: 1,
            height: 1,
            data: vec![128, 128, 128, 255],
        };
        let c = grey.sample(Vec2::splat(0.5), Decode::Color).x;
        assert!((c - 0.2158605).abs() < 1e-5, "{c}");
    }

    #[test]
    fn view_round_trips_through_rays() {
        let view =
            glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let proj = glam::camera::rh::proj::directx::perspective(0.8, 1.5, 0.1, 100.0);
        let frame = StrokeView::new(proj * view, 1.5).frame();
        let p = Vec3::new(0.3, -0.2, 0.4);
        let s = frame.to_view(p).expect("in front");
        let (o, d) = frame.ray(s);
        // p lies on the ray.
        let t = (p - o).dot(d) / d.length_squared();
        assert!((o + d * t - p).length() < 1e-4);
        assert!(frame.to_view(Vec3::new(0.0, 0.0, 9.0)).is_none(), "behind");
    }

    #[test]
    fn stencil_masks_by_luminance() {
        let img = checker();
        let st = Stencil {
            image: ResourceId(1),
            placement: Placement {
                scale: 1.0,
                ..Default::default()
            },
            invert: false,
        };
        assert!(st.value(&img, Vec2::new(-1.5, 0.0)) < 0.01);
        assert!(st.value(&img, Vec2::new(1.5, 0.0)) > 0.99);
        assert_eq!(st.value(&img, Vec2::new(5.0, 0.0)), 0.0);
        let inv = Stencil { invert: true, ..st };
        assert_eq!(inv.value(&img, Vec2::new(5.0, 0.0)), 1.0);
    }
}
