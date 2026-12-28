//! Tangent-space normal encoding and composition.

use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Green-channel convention of an encoded normal map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NormalConvention {
    /// +Y up (Blender, glTF, Unity). The internal working convention.
    #[default]
    OpenGl,
    /// -Y up (Unreal, 3ds Max).
    DirectX,
}

/// Encodes a unit tangent-space normal into `[0, 1]^3` for storage.
pub fn encode(n: Vec3, convention: NormalConvention) -> Vec3 {
    let n = n.normalize_or(Vec3::Z);
    let n = match convention {
        NormalConvention::OpenGl => n,
        NormalConvention::DirectX => Vec3::new(n.x, -n.y, n.z),
    };
    n * 0.5 + Vec3::splat(0.5)
}

/// Decodes a `[0, 1]^3` normal map value into a unit OpenGL-convention vector.
pub fn decode(c: Vec3, convention: NormalConvention) -> Vec3 {
    let n = c * 2.0 - Vec3::ONE;
    let n = match convention {
        NormalConvention::OpenGl => n,
        NormalConvention::DirectX => Vec3::new(n.x, -n.y, n.z),
    };
    n.normalize_or(Vec3::Z)
}

/// Reoriented Normal Mapping (Barre-Brisebois & Hill, 2012): applies `detail` on top of `base`
/// as if `detail` were authored on the surface described by `base`. Both are unit tangent-space
/// vectors; the result is unit length.
///
/// Chosen as the documented normal-composition method. It preserves detail
/// strength on slopes, unlike linear or "whiteout" blending.
pub fn reoriented_blend(base: Vec3, detail: Vec3) -> Vec3 {
    let t = base + Vec3::Z;
    let u = detail * Vec3::new(-1.0, -1.0, 1.0);
    (t * t.dot(u) / t.z - u).normalize_or(Vec3::Z)
}

/// The normal `detail` was laid over to give `blended`: the inverse of [`reoriented_blend`]. (That
/// mirrors `detail`, tipped over, at the half-way between the base and straight up; so the half-way
/// is between what goes in and what comes out.)
pub fn reoriented_base(blended: Vec3, detail: Vec3) -> Vec3 {
    let u = Vec3::new(-detail.x, -detail.y, detail.z);
    let half = (blended + u).normalize_or(Vec3::Z);
    let base = 2.0 * half.z * half - Vec3::Z;
    // (Nothing leans over the horizon.)
    base.with_z(base.z.max(0.0)).normalize_or(Vec3::Z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn unit() -> impl Strategy<Value = Vec3> {
        // Upper hemisphere, as tangent-space normals are.
        (-0.9f32..0.9, -0.9f32..0.9).prop_map(|(x, y)| {
            let z = (1.0 - (x * x + y * y).min(0.99)).sqrt();
            Vec3::new(x, y, z).normalize()
        })
    }

    #[test]
    fn flat_detail_is_identity() {
        let base = Vec3::new(0.3, -0.2, 0.9).normalize();
        assert!((reoriented_blend(base, Vec3::Z) - base).length() < 1e-5);
        assert!((reoriented_blend(Vec3::Z, base) - base).length() < 1e-5);
    }

    proptest! {
        #[test]
        fn what_detail_was_laid_over_is_found_again(base in unit(), detail in unit()) {
            // (Where the detail lies along the mirror, every base gives nearly the same normal, one
            // that points into the surface: the closer to it, the less is left to find.)
            prop_assume!(along_the_mirror(base, detail).abs() > 1e-3);
            let blended = reoriented_blend(base, detail);
            let found = reoriented_base(blended, detail);
            prop_assert!((reoriented_blend(found, detail) - blended).length() < 2e-3);
            prop_assert!((found - base).length() < 2e-3, "{found} {base}");
        }
    }

    /// Zero where `detail`, tipped over, lies along the mirror at the half-way between `base` and
    /// straight up.
    fn along_the_mirror(base: Vec3, detail: Vec3) -> f32 {
        (base + Vec3::Z).dot(Vec3::new(-detail.x, -detail.y, detail.z))
    }

    #[test]
    fn detail_along_the_mirror_still_gives_a_normal() {
        let base = Vec3::new(0.280_016_63, 0.177_279_79, 0.943_484_3);
        let detail = Vec3::new(0.536_371_5, 0.830_005_5, 0.152_958_74);
        assert!(along_the_mirror(base, detail).abs() < 1e-3);
        // As it comes, and with nothing at all left to go by.
        let tipped = Vec3::new(-detail.x, -detail.y, detail.z);
        for blended in [reoriented_blend(base, detail), -tipped] {
            let found = reoriented_base(blended, detail);
            assert!((found.length() - 1.0).abs() < 1e-4, "{found}");
            assert!(found.z >= 0.0, "{found}");
        }
    }

    #[test]
    fn directx_flips_green() {
        let n = Vec3::new(0.0, 1.0, 0.0);
        assert!((encode(n, NormalConvention::DirectX).y - 0.0).abs() < 1e-6);
        assert!((encode(n, NormalConvention::OpenGl).y - 1.0).abs() < 1e-6);
    }

    proptest! {
        #[test]
        fn encode_decode_round_trip(n in unit()) {
            for c in [NormalConvention::OpenGl, NormalConvention::DirectX] {
                prop_assert!((decode(encode(n, c), c) - n).length() < 1e-5);
            }
        }

        #[test]
        fn blend_is_unit(a in unit(), b in unit()) {
            let r = reoriented_blend(a, b);
            prop_assert!((r.length() - 1.0).abs() < 1e-4);
        }
    }
}
