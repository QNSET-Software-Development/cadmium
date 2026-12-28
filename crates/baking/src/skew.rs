//! The bake's skew map.
//!
//! Rays that project a high poly leave the paint mesh along its normals, smoothed across its
//! edges so that no gaps open between its faces. On a face much larger than the detail above
//! it, those directions lean (more the nearer an edge), and the projected detail leans with
//! them: a hole drilled straight down bakes as a slanted one. Where the skew map is painted,
//! a ray is turned towards the face's own normal instead: straight out of the surface.
//!
//! Straight rays open the gaps again at the paint mesh's hard edges, so near those the map can
//! be held back ([`BakeSettings::skew_protect_edges`]).

use crate::curvature::{Grid, creases, segment_distance};
use crate::{Cancelled, Progress, SurfaceAttributes, per_texel};
use cadmium_document::BakeSettings;
use cadmium_mesh::SurfaceMesh;

/// A bake's skew map.
#[derive(Debug, Clone, Copy)]
pub struct Skew<'a> {
    /// For every texel, how far its rays are turned from the (smoothed) normal to the face's
    /// own: 0 (not at all) to 1 (all the way). See [`skew_weights`].
    pub weights: &'a [f32],
    /// What identifies the painted map; kept with the bake ([`crate::BakedMaps::skew`]).
    pub fingerprint: u64,
}

/// How far a ray keeps its turn at `distance` from a hard edge of strength `strength` (0 to
/// 1), where edges are protected up to `reach` with `contrast`: nothing of it at the edge,
/// all of it from `reach` on.
pub fn edge_factor(distance: f32, reach: f32, contrast: f32, strength: f32) -> f32 {
    if reach <= 0.0 || distance >= reach {
        return 1.0;
    }
    let t = (distance / reach).clamp(0.0, 1.0);
    // Contrast steepens the ramp about its middle: at 0 it spans the whole reach.
    let slope = 1.0 / (1.0 - contrast.clamp(0.0, 0.95));
    let ramp = ((t - 0.5) * slope + 0.5).clamp(0.0, 1.0);
    1.0 - strength.clamp(0.0, 1.0) * (1.0 - ramp)
}

/// The weights a bake turns its rays by ([`Skew::weights`]): the map as it was `painted` (for
/// every texel, 0 to 1), held back near the paint mesh's hard edges when `settings` protect
/// them.
pub fn skew_weights(
    surface: &SurfaceMesh,
    attrs: &SurfaceAttributes,
    painted: &[f32],
    settings: &BakeSettings,
    progress: &Progress,
) -> Result<Vec<f32>, Cancelled> {
    let clean = |v: f32| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let at = |t: usize| painted.get(t).copied().map_or(0.0, clean);
    let size = attrs.model_size();
    let reach = settings.skew_edge_distance * size;
    if !settings.skew_protect_edges || !reach.is_finite() || reach <= 0.0 {
        return Ok((0..attrs.texel_count()).map(at).collect());
    }
    let creases = creases(surface, size);
    let grid = Grid::new(&creases, reach);
    let contrast = settings.skew_edge_contrast;
    per_texel(attrs, progress, "Skew map", |t, _| {
        let weight = at(t);
        if weight <= 0.0 {
            return 0.0;
        }
        let p = attrs.position(t);
        let mut factor = 1.0f32;
        for &i in grid.near(p) {
            let c = &creases[i as usize];
            let d = segment_distance(p, c.a, c.b);
            factor = factor.min(edge_factor(d, reach, contrast, c.strength.abs()));
        }
        weight * factor
    })
    .map(|mut weights| {
        // (Texels off the surface are not evaluated: they turn nothing.)
        for (t, w) in weights.iter_mut().enumerate() {
            if !attrs.valid[t] {
                *w = 0.0;
            }
        }
        weights
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edges_hold_the_skew_back_within_their_reach() {
        // At the edge nothing is turned; from the reach on, everything.
        assert_eq!(edge_factor(0.0, 0.1, 0.0, 1.0), 0.0);
        assert_eq!(edge_factor(0.1, 0.1, 0.0, 1.0), 1.0);
        assert_eq!(edge_factor(0.5, 0.1, 0.0, 1.0), 1.0);
        // Without contrast the turn grows evenly across the reach.
        assert!((edge_factor(0.025, 0.1, 0.0, 1.0) - 0.25).abs() < 1e-6);
        assert!((edge_factor(0.05, 0.1, 0.0, 1.0) - 0.5).abs() < 1e-6);
        // With it, the change gathers about the middle.
        assert_eq!(edge_factor(0.025, 0.1, 0.5, 1.0), 0.0);
        assert!((edge_factor(0.05, 0.1, 0.5, 1.0) - 0.5).abs() < 1e-6);
        assert_eq!(edge_factor(0.075, 0.1, 0.5, 1.0), 1.0);
        // (At its most the change takes a twentieth of the reach.)
        assert_eq!(edge_factor(0.04, 0.1, 1.0, 1.0), 0.0);
        assert_eq!(edge_factor(0.06, 0.1, 1.0, 1.0), 1.0);
        // A soft edge holds back less; no reach, nothing.
        assert!((edge_factor(0.0, 0.1, 0.0, 0.25) - 0.75).abs() < 1e-6);
        assert_eq!(edge_factor(0.0, 0.0, 0.0, 1.0), 1.0);
        // Never out of range, and never less far from the edge.
        let mut last = 0.0;
        for k in 0..=100 {
            let f = edge_factor(k as f32 * 0.002, 0.1, 0.7, 0.9);
            assert!((0.0..=1.0).contains(&f) && f >= last, "{k}: {f}");
            last = f;
        }
    }
}
