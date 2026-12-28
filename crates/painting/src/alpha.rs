//! Brush alphas: grayscale stamp shapes multiplied with a dab's radial falloff.
//!
//! Built-in alphas are generated procedurally (deterministically, so no image assets are
//! needed and replay is exact on every machine). Imported alphas are project resources
//! identified by a hash of their file bytes. Every alpha is resampled to an
//! [`ALPHA_SIZE`]^2 8-bit image, which the CPU rasterizer and the GPU brush sample with the same
//! bilinear rule.

use crate::builtin::BuiltinAlpha;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// Side of the square image every alpha is resampled to.
pub const ALPHA_SIZE: u32 = 256;

/// Identity of an imported resource: a 64-bit FNV-1a hash of its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ResourceId(pub u64);

impl ResourceId {
    pub fn of(bytes: &[u8]) -> ResourceId {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        ResourceId(h)
    }
}

/// The stamp shape of a brush.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub enum BrushAlpha {
    /// No stamp: the radial falloff alone.
    #[default]
    Round,
    Builtin(BuiltinAlpha),
    /// An imported image (a project resource).
    Image(ResourceId),
}

impl BrushAlpha {
    pub fn label(self) -> String {
        match self {
            BrushAlpha::Round => "Round".into(),
            BrushAlpha::Builtin(b) => b.label().into(),
            BrushAlpha::Image(id) => format!("Image {:08x}", id.0 as u32),
        }
    }
}

/// An [`ALPHA_SIZE`]^2 8-bit stamp.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlphaImage {
    pub data: Vec<u8>,
}

impl AlphaImage {
    /// Resamples a `width * height` grayscale image (row-major, top row first) to the standard
    /// size by box filtering (bilinear when enlarging).
    pub fn from_luma(width: u32, height: u32, luma: &[u8]) -> AlphaImage {
        let (w, h) = (width.max(1) as usize, height.max(1) as usize);
        let s = ALPHA_SIZE as usize;
        let at = |x: usize, y: usize| {
            luma.get(y.min(h - 1) * w + x.min(w - 1))
                .copied()
                .unwrap_or(0) as f32
        };
        let mut data = Vec::with_capacity(s * s);
        for oy in 0..s {
            for ox in 0..s {
                // Source footprint of this output texel.
                let (x0, x1) = (
                    ox as f32 * w as f32 / s as f32,
                    (ox + 1) as f32 * w as f32 / s as f32,
                );
                let (y0, y1) = (
                    oy as f32 * h as f32 / s as f32,
                    (oy + 1) as f32 * h as f32 / s as f32,
                );
                let v = if x1 - x0 >= 1.0 && y1 - y0 >= 1.0 {
                    let mut sum = 0.0;
                    let mut n = 0.0;
                    for y in y0 as usize..(y1.ceil() as usize).min(h) {
                        for x in x0 as usize..(x1.ceil() as usize).min(w) {
                            sum += at(x, y);
                            n += 1.0;
                        }
                    }
                    sum / f32::max(n, 1.0)
                } else {
                    let fx = ((x0 + x1) * 0.5 - 0.5).max(0.0);
                    let fy = ((y0 + y1) * 0.5 - 0.5).max(0.0);
                    let (ix, iy) = (fx as usize, fy as usize);
                    let (tx, ty) = (fx - ix as f32, fy - iy as f32);
                    let top = at(ix, iy) * (1.0 - tx) + at(ix + 1, iy) * tx;
                    let bottom = at(ix, iy + 1) * (1.0 - tx) + at(ix + 1, iy + 1) * tx;
                    top * (1.0 - ty) + bottom * ty
                };
                data.push(v.round().clamp(0.0, 255.0) as u8);
            }
        }
        AlphaImage { data }
    }

    /// Bilinear sample at stamp coordinates `(u, v)` in `[-1, 1]^2` (+v up); 0 outside.
    /// The GPU brush (`alpha_sample` in `brush.wgsl`) uses the same rule.
    pub fn sample(&self, u: f32, v: f32) -> f32 {
        if !(-1.0..=1.0).contains(&u) || !(-1.0..=1.0).contains(&v) {
            return 0.0;
        }
        let s = ALPHA_SIZE as f32;
        let x = ((u * 0.5 + 0.5) * s - 0.5).clamp(0.0, s - 1.0);
        let y = ((0.5 - v * 0.5) * s - 0.5).clamp(0.0, s - 1.0);
        let (ix, iy) = (x as u32, y as u32);
        let (tx, ty) = (x - ix as f32, y - iy as f32);
        let at = |x: u32, y: u32| {
            let n = ALPHA_SIZE - 1;
            self.data[(y.min(n) * ALPHA_SIZE + x.min(n)) as usize] as f32 / 255.0
        };
        let top = at(ix, iy) + (at(ix + 1, iy) - at(ix, iy)) * tx;
        let bottom = at(ix, iy + 1) + (at(ix + 1, iy + 1) - at(ix, iy + 1)) * tx;
        top + (bottom - top) * ty
    }

    /// Bilinear sample of the image repeated endlessly, one repeat to a unit. The GPU brush
    /// (`alpha_tiled` in `brush.wgsl`) uses the same rule.
    pub fn tiled(&self, u: f32, v: f32) -> f32 {
        let s = ALPHA_SIZE as f32;
        let (x, y) = ((u - u.floor()) * s - 0.5, (v - v.floor()) * s - 0.5);
        let (fx, fy) = (x.floor(), y.floor());
        let (tx, ty) = (x - fx, y - fy);
        // -1 is the last texel.
        let wrap = |i: f32| (i as i32 + ALPHA_SIZE as i32) as u32 % ALPHA_SIZE;
        let at =
            |x: f32, y: f32| self.data[(wrap(y) * ALPHA_SIZE + wrap(x)) as usize] as f32 / 255.0;
        let top = at(fx, fy) + (at(fx + 1.0, fy) - at(fx, fy)) * tx;
        let bottom = at(fx, fy + 1.0) + (at(fx + 1.0, fy + 1.0) - at(fx, fy + 1.0)) * tx;
        top + (bottom - top) * ty
    }

    /// A built-in alpha's image (drawn on first use; see [`crate::draw_builtin_alphas`]).
    pub fn builtin(kind: BuiltinAlpha) -> &'static AlphaImage {
        kind.image()
    }
}

/// The alphas a project can use: the built-ins plus its imported images.
#[derive(Debug, Clone, Default)]
pub struct AlphaLibrary {
    images: HashMap<ResourceId, Arc<AlphaImage>>,
}

impl AlphaLibrary {
    /// A library with only the built-in alphas.
    pub fn builtins() -> &'static AlphaLibrary {
        static EMPTY: OnceLock<AlphaLibrary> = OnceLock::new();
        EMPTY.get_or_init(AlphaLibrary::default)
    }

    pub fn insert(&mut self, id: ResourceId, image: AlphaImage) {
        self.images.insert(id, Arc::new(image));
    }

    /// The stamp for `alpha`; `None` for [`BrushAlpha::Round`] and for unknown images (which
    /// then paint as round, so a missing resource never blocks a replay).
    pub fn get(&self, alpha: BrushAlpha) -> Option<&AlphaImage> {
        match alpha {
            BrushAlpha::Round => None,
            BrushAlpha::Builtin(b) => Some(AlphaImage::builtin(b)),
            BrushAlpha::Image(id) => self.images.get(&id).map(|a| a.as_ref()),
        }
    }

    pub fn image_ids(&self) -> impl Iterator<Item = ResourceId> + '_ {
        self.images.keys().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_are_deterministic_and_non_trivial() {
        crate::draw_builtin_alphas();
        for &b in BuiltinAlpha::ALL {
            let a = AlphaImage::builtin(b);
            assert_eq!(a.data.len(), (ALPHA_SIZE * ALPHA_SIZE) as usize);
            // (Every one drawn twice would take long: a few of each kind of generator.)
            if (b as usize).is_multiple_of(7) {
                assert_eq!(
                    *a,
                    crate::builtin::generate(b),
                    "{b:?} must be deterministic"
                );
            }
            let filled = a.data.iter().filter(|&&v| v > 128).count() as f32 / a.data.len() as f32;
            assert!((0.005..0.98).contains(&filled), "{b:?} covers {filled}");
        }
    }

    #[test]
    fn sampling_is_bilinear_and_zero_outside() {
        let mut data = vec![0u8; (ALPHA_SIZE * ALPHA_SIZE) as usize];
        // Right half white.
        for y in 0..ALPHA_SIZE {
            for x in ALPHA_SIZE / 2..ALPHA_SIZE {
                data[(y * ALPHA_SIZE + x) as usize] = 255;
            }
        }
        let a = AlphaImage { data };
        assert_eq!(a.sample(-0.5, 0.0), 0.0);
        assert_eq!(a.sample(0.5, 0.0), 1.0);
        assert!(
            (a.sample(0.0, 0.3) - 0.5).abs() < 1e-6,
            "halfway between the two columns"
        );
        assert_eq!(a.sample(1.2, 0.0), 0.0);
    }

    #[test]
    fn resampling_preserves_a_constant_and_orientation() {
        let a = AlphaImage::from_luma(3, 2, &[200; 6]);
        assert!(a.data.iter().all(|&v| v == 200));
        // A 512^2 image whose top half is white maps to a top-white stamp (+v up).
        let mut big = vec![0u8; 512 * 512];
        big[..512 * 256].fill(255);
        let a = AlphaImage::from_luma(512, 512, &big);
        assert_eq!(a.sample(0.0, 0.5), 1.0);
        assert_eq!(a.sample(0.0, -0.5), 0.0);
    }

    #[test]
    fn resource_ids_follow_content() {
        assert_eq!(ResourceId::of(b"abc"), ResourceId::of(b"abc"));
        assert_ne!(ResourceId::of(b"abc"), ResourceId::of(b"abd"));
    }

    #[test]
    fn alpha_serializes_readably() {
        let a = BrushAlpha::Builtin(BuiltinAlpha::Star);
        let json = serde_json::to_string(&a).expect("json");
        assert_eq!(json, r#"{"kind":"builtin","id":"star"}"#);
        assert_eq!(serde_json::from_str::<BrushAlpha>(&json).expect("parse"), a);
        assert_eq!(
            serde_json::to_string(&BrushAlpha::Round).expect("json"),
            r#"{"kind":"round"}"#
        );
    }
}
