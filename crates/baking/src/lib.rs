//! Mesh-map baking.
//!
//! A bake projects high-poly meshes onto the paint mesh ([`highpoly`], [`projection`]): rays
//! leave the paint mesh's surface (or a cage) and the first high-poly face they meet gives each
//! texel its tangent-space and world-space normal, position, height and ID colour; ambient
//! occlusion and thickness are traced from those points and curvature follows the projected
//! normals. Without high-poly sources the paint mesh is its own source ("low as high"). Maps are
//! evaluated through the same texel->surface correspondence the brush uses, so they are
//! seam-consistent and align with painted texels; anti-aliasing samples a grid inside texels.
//!
//! All bakers run on the CPU in parallel; the GPU bakers in `cadmium_gpu_compositor` must
//! match these results.

pub mod again;
pub mod cage;
mod curvature;
pub mod highpoly;
pub mod maps;
pub mod projection;
mod skew;

pub use cage::{auto_cage, plain_cage};
pub use highpoly::{HighPoly, Targets};
pub use maps::{
    BakedMaps, decode_position, decode_tangent, encode_position, encode_tangent, flat_normal,
    oct_decode16, oct_encode16, unit16, unorm16,
};
pub use projection::TexelResult;
pub use skew::{Skew, skew_weights};

use cadmium_document::{BakeMaps, BakeSettings, MeshMapKind};
use cadmium_mesh::{Bvh, SurfaceMesh};
use cadmium_painting::{TexelMap, TexelState};
use glam::Vec3;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// World-space position and shading normal for every texel of a Texture Set.
///
/// Kept compact for large textures: a texel's position is its texel-map sample's (shared, not
/// copied) and its normal is stored octahedral 16:16 ([`oct_encode16`]), 11 bytes per texel.
#[derive(Debug, Clone)]
pub struct SurfaceAttributes {
    pub width: u32,
    pub height: u32,
    /// Per texel: the texel-map sample representing it (`u32::MAX` off the surface).
    sample: Vec<u32>,
    /// Per texel: the shading normal, [`oct_encode16`].
    normal: Vec<u32>,
    /// Per texel: the MikkTSpace tangent, [`encode_tangent`].
    tangent: Vec<u16>,
    /// Texels that represent the surface (interior or gutter).
    pub valid: Vec<bool>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    map: Arc<TexelMap>,
}

impl SurfaceAttributes {
    pub fn compute(surface: &SurfaceMesh, map: &Arc<TexelMap>) -> SurfaceAttributes {
        let n = map.texel_count();
        let mut sample = vec![u32::MAX; n];
        let mut normal = vec![oct_encode16(Vec3::Z); n];
        let mut tangent = vec![encode_tangent(glam::Vec4::new(1.0, 0.0, 0.0, 1.0)); n];
        let mut valid = vec![false; n];
        let offsets = map.triangle_offsets();
        for tri in 0..map.triangle_count() as u32 {
            let first = offsets[tri as usize];
            for (k, s) in map.samples_of(tri).iter().enumerate() {
                let t = s.texel as usize;
                if valid[t] {
                    continue; // Mirrored texels: the first surface point represents the texel.
                }
                valid[t] = true;
                sample[t] = first + k as u32;
                let w = map.barycentric(surface, tri, s.texel);
                let mut nrm = surface.interpolate_normal(tri, w);
                if nrm == Vec3::ZERO {
                    nrm = surface.face_normal(tri);
                }
                normal[t] = oct_encode16(nrm);
                tangent[t] = encode_tangent(surface.interpolate_tangent(tri, w));
            }
        }
        let (bounds_min, bounds_max) = surface.bounds();
        SurfaceAttributes {
            width: map.width(),
            height: map.height(),
            sample,
            normal,
            tangent,
            valid,
            bounds_min,
            bounds_max,
            map: map.clone(),
        }
    }

    /// World position of texel `t` (the origin off the surface).
    pub fn position(&self, t: usize) -> Vec3 {
        match self.sample[t] {
            u32::MAX => Vec3::ZERO,
            s => self.map.samples()[s as usize].position,
        }
    }

    /// Texel `t`'s position as 16-bit fractions of the bounds (how the GPU holds it).
    pub fn encoded_position(&self, t: usize) -> [u16; 3] {
        encode_position(self.position(t), (self.bounds_min, self.bounds_max))
    }

    /// Texel `t`'s position at the GPU's precision (16-bit fractions of the bounds): what
    /// procedural generators read, so the CPU reference sees what the GPU sees.
    pub fn quantized_position(&self, t: usize) -> Vec3 {
        decode_position(self.encoded_position(t), (self.bounds_min, self.bounds_max))
    }

    /// The surface's tangent at texel `t` (`w`: which side the bitangent is on), at the
    /// precision the GPU has it.
    pub fn tangent(&self, t: usize) -> glam::Vec4 {
        decode_tangent(self.tangent[t])
    }

    /// Every texel's tangent, [`encode_tangent`].
    pub fn tangents(&self) -> &[u16] {
        &self.tangent
    }

    /// Shading normal of texel `t` (+Z off the surface).
    pub fn normal(&self, t: usize) -> Vec3 {
        oct_decode16(self.normal[t])
    }

    /// The packed normal of texel `t` ([`oct_encode16`]).
    pub fn normal_bits(&self, t: usize) -> u32 {
        self.normal[t]
    }

    pub fn texel_count(&self) -> usize {
        self.valid.len()
    }

    pub fn model_size(&self) -> f32 {
        (self.bounds_max - self.bounds_min).length().max(1e-6)
    }
}

/// Shared progress and cancellation for a bake running on worker threads.
#[derive(Debug, Default)]
pub struct Progress {
    done: AtomicUsize,
    total: AtomicUsize,
    cancel: AtomicBool,
    stage: Mutex<String>,
}

impl Progress {
    pub fn fraction(&self) -> f32 {
        let total = self.total.load(Ordering::Relaxed).max(1);
        (self.done.load(Ordering::Relaxed) as f32 / total as f32).clamp(0.0, 1.0)
    }

    pub fn stage(&self) -> String {
        self.stage.lock().map(|s| s.clone()).unwrap_or_default()
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    pub fn begin(&self, stage: &str, total: usize) {
        if let Ok(mut s) = self.stage.lock() {
            *s = stage.to_owned();
        }
        self.done.store(0, Ordering::Relaxed);
        self.total.store(total, Ordering::Relaxed);
    }

    pub fn advance(&self, n: usize) {
        self.done.fetch_add(n, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

/// Everything one Texture Set's bake reads.
#[derive(Debug, Clone, Copy)]
pub struct BakeInput<'a> {
    pub surface: &'a SurfaceMesh,
    /// The paint mesh's BVH (occlusion when it is its own source).
    pub bvh: &'a Bvh,
    pub map: &'a TexelMap,
    pub attrs: &'a SurfaceAttributes,
    pub settings: &'a BakeSettings,
    /// High-poly source and its ray targets; `None` bakes the paint mesh from itself.
    pub high: Option<(&'a HighPoly, &'a Targets)>,
    /// Cage position for every paint-mesh vertex.
    pub cage: Option<&'a [Vec3]>,
    /// The previous bake: maps not selected in `settings.maps` are kept from it.
    pub previous: Option<&'a BakedMaps>,
    /// The paint-mesh objects to bake (indexed like `SurfaceMesh::triangle_object`); `None`
    /// bakes them all. Texels of other objects keep the previous bake.
    pub objects: Option<&'a [bool]>,
    /// The skew map: where rays leave the paint mesh straight.
    pub skew: Option<Skew<'a>>,
    /// The texels to bake (`None`: all of them); the others keep the previous bake.
    pub texels: Option<&'a [bool]>,
    /// There is a high poly, left out of `high` because none of the maps reads it: the previous
    /// bake has its normals and its bounds.
    pub high_unread: bool,
}

impl BakeInput<'_> {
    /// Whether texel `t` is baked (see [`BakeInput::texels`]).
    pub fn bakes_texel(&self, t: usize) -> bool {
        self.texels
            .is_none_or(|texels| texels.get(t).copied().unwrap_or(false))
    }

    /// Whether texels on paint-mesh triangle `tri` are baked (see [`BakeInput::objects`]).
    pub fn bakes_triangle(&self, tri: u32) -> bool {
        self.objects.is_none_or(|objects| {
            self.surface
                .triangle_object
                .get(tri as usize)
                .and_then(|&o| objects.get(o as usize))
                .copied()
                .unwrap_or(false)
        })
    }
}

impl<'a> BakeInput<'a> {
    /// A bake of the paint mesh from itself with `settings`.
    pub fn low(
        surface: &'a SurfaceMesh,
        bvh: &'a Bvh,
        map: &'a TexelMap,
        attrs: &'a SurfaceAttributes,
        settings: &'a BakeSettings,
    ) -> BakeInput<'a> {
        BakeInput {
            surface,
            bvh,
            map,
            attrs,
            settings,
            high: None,
            cage: None,
            previous: None,
            objects: None,
            skew: None,
            texels: None,
            high_unread: false,
        }
    }
}

/// Bakes the selected maps for one Texture Set on the CPU.
pub fn bake(input: &BakeInput, progress: &Progress) -> Result<BakedMaps, Cancelled> {
    let mut out = begin(input);
    if needs_projection(input.settings) {
        let selected = input.settings.maps;
        let projector = projection::Projector::new(
            input,
            out.bounds,
            selected.ao || selected.bent_normal,
            selected.thickness,
        );
        parallel_texels(
            input.attrs,
            progress,
            projection_stage(input),
            |t| {
                let (tri, _) = projector.samples[t];
                (tri != u32::MAX && input.bakes_texel(t) && input.bakes_triangle(tri))
                    .then(|| projector.texel(t))
            },
            |t, r| {
                if let Some(r) = r {
                    store_texel(&mut out, selected, t, &r)
                }
            },
        )?;
    }
    finish(input, &mut out, progress)?;
    Ok(out)
}

/// The maps a bake starts from: neutral values, or the previous bake's for maps not selected,
/// with positions normalized to a box holding the paint mesh and the high poly.
pub fn begin(input: &BakeInput) -> BakedMaps {
    let settings = input.settings;
    let attrs = input.attrs;
    let mut out = BakedMaps::neutral(attrs, settings);
    out.skew = input.skew.map_or(0, |s| s.fingerprint);
    if let Some((high, _)) = input.high {
        let (lo, hi) = high
            .triangles
            .iter()
            .flatten()
            .fold((attrs.bounds_min, attrs.bounds_max), |(lo, hi), &p| {
                (lo.min(p), hi.max(p))
            });
        out.bounds = (lo, hi);
        out.position = (0..attrs.texel_count())
            .map(|t| encode_position(attrs.position(t), out.bounds))
            .collect();
    }
    if let Some(prev) = input
        .previous
        .filter(|p| (p.width, p.height) == (attrs.width, attrs.height))
    {
        if input.high_unread {
            out.bounds = prev.bounds;
        }
        for kind in MeshMapKind::ALL {
            // A bake of some objects or texels keeps every map's others.
            if !settings.maps.get(kind) || input.objects.is_some() || input.texels.is_some() {
                out.copy_map(kind, prev);
            }
        }
    }
    out
}

/// Whether the per-texel pass (projection, occlusion, thickness) has work to do.
pub fn needs_projection(settings: &BakeSettings) -> bool {
    settings.maps.needs_projection()
}

/// The progress label of the per-texel pass.
pub fn projection_stage(input: &BakeInput) -> &'static str {
    if input.high.is_some() {
        "Projecting the high poly"
    } else if input.settings.maps.ao
        || input.settings.maps.thickness
        || input.settings.maps.bent_normal
    {
        "Ambient occlusion and thickness"
    } else {
        "Surface maps"
    }
}

/// Writes one texel's per-texel results into the selected maps.
pub fn store_texel(out: &mut BakedMaps, selected: BakeMaps, t: usize, r: &TexelResult) {
    if selected.normal {
        out.normal[t] = r.normal;
    }
    if selected.world_normal {
        out.world_normal[t] = r.world_normal;
    }
    if selected.position {
        out.position[t] = r.position;
    }
    if selected.height {
        out.heights[t] = unorm16(r.height);
    }
    if selected.id {
        out.id[t] = r.id;
    }
    if selected.ao {
        out.ao[t] = unorm16(r.ao);
    }
    if selected.thickness {
        out.thickness[t] = unorm16(r.thickness);
    }
    if selected.opacity {
        out.opacity[t] = unorm16(r.opacity);
    }
    if selected.bent_normal {
        out.bent_normal[t] = r.bent_normal;
    }
}

/// The passes after the per-texel one: curvature, from the projected normals with a high
/// poly (they carry its edges and cavities), else from the paint mesh.
pub fn finish(
    input: &BakeInput,
    out: &mut BakedMaps,
    progress: &Progress,
) -> Result<(), Cancelled> {
    if !input.settings.maps.curvature {
        return Ok(());
    }
    let attrs = input.attrs;
    let width = input.settings.curvature_width.max(1e-4) * attrs.model_size();
    let curvature = if input.high.is_some() || input.high_unread {
        let maps = &*out;
        curvature::bake(None, attrs, &|t| maps.world_normal_at(t), width, progress)?
    } else {
        curvature::bake(
            Some(input.surface),
            attrs,
            &|t| attrs.normal(t),
            width,
            progress,
        )?
    };
    if input.objects.is_none() {
        out.curvature = curvature.into_iter().map(unorm16).collect();
        return Ok(());
    }
    // (The other objects keep theirs.)
    let samples = projection::texel_samples(input.surface, input.map);
    for (t, c) in curvature.into_iter().enumerate() {
        if input.bakes_triangle(samples[t].0) {
            out.curvature[t] = unorm16(c);
        }
    }
    Ok(())
}

/// Evaluates `f` for every valid texel in parallel, handing each result to `sink` (on the
/// calling thread) as chunks complete, so results never need a full-size staging copy.
/// Texels off the surface are skipped.
pub(crate) fn parallel_texels<T: Send + Default>(
    attrs: &SurfaceAttributes,
    progress: &Progress,
    stage: &str,
    f: impl Fn(usize) -> T + Sync,
    mut sink: impl FnMut(usize, T),
) -> Result<(), Cancelled> {
    let n = attrs.texel_count();
    progress.begin(stage, n);
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    let chunk = n.div_ceil(threads * 8).clamp(1024, 65536);
    let next = AtomicUsize::new(0);
    let (tx, rx) = std::sync::mpsc::channel::<(usize, Vec<T>)>();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let tx = tx.clone();
            let (next, f) = (&next, &f);
            scope.spawn(move || {
                // Work stealing over chunks: each thread claims the next unprocessed range.
                loop {
                    if progress.is_cancelled() {
                        break;
                    }
                    let start = next.fetch_add(chunk, Ordering::Relaxed);
                    if start >= n {
                        break;
                    }
                    let end = (start + chunk).min(n);
                    let values = (start..end)
                        .map(|t| if attrs.valid[t] { f(t) } else { T::default() })
                        .collect();
                    progress.advance(end - start);
                    if tx.send((start, values)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        for (start, values) in rx {
            for (t, v) in (start..).zip(values) {
                if attrs.valid[t] {
                    sink(t, v);
                }
            }
        }
    });
    if progress.is_cancelled() {
        return Err(Cancelled);
    }
    Ok(())
}

/// Evaluates `f` for every valid texel in parallel; invalid texels get 1.
pub(crate) fn per_texel(
    attrs: &SurfaceAttributes,
    progress: &Progress,
    stage: &str,
    f: impl Fn(usize, u32) -> f32 + Sync,
) -> Result<Vec<f32>, Cancelled> {
    let mut out = vec![1.0f32; attrs.texel_count()];
    parallel_texels(
        attrs,
        progress,
        stage,
        |t| f(t, t as u32),
        |t, v| out[t] = v,
    )?;
    Ok(out)
}

/// Hash for decorrelating per-texel sample sequences.
fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// The `i`-th of `n` cosine-weighted directions around `n_dir`, rotated per texel (`seed`) so
/// neighbouring texels use different directions (noise instead of banding).
pub fn cosine_direction(n_dir: Vec3, i: u32, n: u32, seed: u32) -> Vec3 {
    // Hammersley point, Cranley-Patterson rotated.
    let rot1 = (hash(seed) as f32) / u32::MAX as f32;
    let rot2 = (hash(seed ^ 0x9e37_79b9) as f32) / u32::MAX as f32;
    let u1 = ((i as f32 + 0.5) / n as f32 + rot1).fract();
    let u2 = ((i.reverse_bits() as f32) / 4_294_967_296.0 + rot2).fract();
    let r = u1.sqrt();
    let phi = std::f32::consts::TAU * u2;
    let local = Vec3::new(r * phi.cos(), r * phi.sin(), (1.0 - u1).max(0.0).sqrt());
    let (t, b) = n_dir.any_orthonormal_pair();
    (t * local.x + b * local.y + n_dir * local.z).normalize_or(n_dir)
}

/// Rays `first .. first + count` of a `total`-ray Hammersley set.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Rays {
    pub first: u32,
    pub count: u32,
    pub total: u32,
}

/// Unoccluded fraction of `rays` from `p` (normal `n`), and the sum of the unoccluded rays'
/// directions (the bent normal, unnormalized).
pub(crate) fn occlusion(
    bvh: &Bvh,
    p: Vec3,
    n: Vec3,
    rays: Rays,
    max_dist: f32,
    size: f32,
    seed: u32,
) -> (f32, Vec3) {
    let origin = p + n * (size * 2e-4);
    let (mut hits, mut open) = (0u32, Vec3::ZERO);
    for i in rays.first..rays.first + rays.count {
        let dir = cosine_direction(n, i, rays.total, seed);
        if bvh.occluded(origin, dir, max_dist) {
            hits += 1;
        } else {
            open += dir;
        }
    }
    (1.0 - hits as f32 / rays.count as f32, open)
}

/// Mean distance (as a fraction of `max_dist`) to the surface behind `p`, along `rays`.
pub(crate) fn thickness(
    bvh: &Bvh,
    p: Vec3,
    n: Vec3,
    rays: Rays,
    max_dist: f32,
    size: f32,
    seed: u32,
) -> f32 {
    let origin = p - n * (size * 2e-4);
    let total: f32 = (rays.first..rays.first + rays.count)
        .map(|i| {
            let dir = cosine_direction(-n, i, rays.total, seed);
            bvh.intersect(origin, dir, max_dist)
                .map_or(max_dist, |h| h.t)
        })
        .sum();
    (total / rays.count as f32 / max_dist).clamp(0.0, 1.0)
}

/// Mean of a scalar map (16-bit unorm) over texels that are interior to UV islands (for tests
/// and diagnostics).
pub fn interior_mean(
    values: &[u16],
    map: &TexelMap,
    select: impl Fn(Vec3) -> bool,
    attrs: &SurfaceAttributes,
) -> Option<f32> {
    let (sum, n) = (0..values.len())
        .filter(|&t| map.state(t as u32) == TexelState::Interior && select(attrs.position(t)))
        .fold((0.0f32, 0usize), |(s, n), t| (s + unit16(values[t]), n + 1));
    (n > 0).then(|| sum / n as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadmium_mesh::fixtures;

    struct Baked {
        map: std::sync::Arc<TexelMap>,
        attrs: SurfaceAttributes,
        maps: BakedMaps,
    }

    fn bake_fixture(scene: cadmium_mesh::Scene, res: u32) -> Baked {
        let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv set");
        let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
            .map(|t| surface.triangle_positions(t))
            .collect();
        let bvh = Bvh::build(&tris);
        let map = std::sync::Arc::new(TexelMap::build(&surface, 0, res, res, 2.0));
        let attrs = SurfaceAttributes::compute(&surface, &map);
        // Test maps are low resolution, so edges are spread wider than the default.
        let settings = BakeSettings {
            ao_rays: 64,
            curvature_width: 0.06,
            ..Default::default()
        };
        let maps = bake(
            &BakeInput::low(&surface, &bvh, &map, &attrs, &settings),
            &Progress::default(),
        )
        .expect("bake");
        Baked { map, attrs, maps }
    }

    #[test]
    fn attributes_match_the_surface() {
        let b = bake_fixture(fixtures::uv_sphere(32, 16, 1.0), 64);
        for t in 0..b.attrs.texel_count() {
            if b.map.state(t as u32) == TexelState::Interior {
                assert!((b.attrs.position(t).length() - 1.0).abs() < 0.02);
                assert!(b.attrs.normal(t).dot(b.attrs.position(t).normalize()) > 0.99);
            }
        }
    }

    #[test]
    fn convex_shapes_are_unoccluded_and_concave_corners_are_dark() {
        let sphere = bake_fixture(fixtures::uv_sphere(32, 16, 1.0), 64);
        let mean =
            interior_mean(&sphere.maps.ao, &sphere.map, |_| true, &sphere.attrs).expect("texels");
        assert!(mean > 0.99, "sphere AO {mean}");

        // The step block's inner corner is at x = y = 0 (after centering); faces meeting there
        // are occluded, the far outer faces are not.
        let step = bake_fixture(fixtures::step_block(4), 128);
        let near_corner = interior_mean(
            &step.maps.ao,
            &step.map,
            |p| p.x.abs() < 0.15 && p.y.abs() < 0.15,
            &step.attrs,
        )
        .expect("corner texels");
        let outer = interior_mean(
            &step.maps.ao,
            &step.map,
            |p| p.x > 0.9 || p.y > 0.9,
            &step.attrs,
        )
        .expect("outer texels");
        assert!(
            near_corner < outer - 0.1,
            "corner {near_corner} vs outer {outer}"
        );
    }

    #[test]
    fn curvature_marks_convex_edges_and_concave_corners() {
        let step = bake_fixture(fixtures::step_block(4), 128);
        let c = &step.maps.curvature;
        // Flat face centres are neutral.
        let flat = interior_mean(
            c,
            &step.map,
            |p| p.z.abs() > 0.49 && (p.x + 0.5).abs() < 0.2 && (p.y + 0.5).abs() < 0.2,
            &step.attrs,
        )
        .expect("flat");
        assert!((flat - 0.5).abs() < 0.03, "flat {flat}");
        // Outer convex corner edge (x = 1, y = -1 after centering).
        let convex = interior_mean(
            c,
            &step.map,
            |p| (p.x - 1.0).abs() < 0.06 && (p.y + 1.0).abs() < 0.06,
            &step.attrs,
        )
        .expect("convex");
        assert!(convex > 0.7, "convex {convex}");
        // Inner concave corner edge (x = y = 0).
        let concave = interior_mean(
            c,
            &step.map,
            |p| p.x.abs() < 0.06 && p.y.abs() < 0.06,
            &step.attrs,
        )
        .expect("concave");
        assert!(concave < 0.3, "concave {concave}");
    }

    #[test]
    fn thin_parts_are_thin() {
        let sphere = bake_fixture(fixtures::uv_sphere(32, 16, 1.0), 48);
        let mean = interior_mean(&sphere.maps.thickness, &sphere.map, |_| true, &sphere.attrs)
            .expect("texels");
        // Max distance is 0.3 * model size (~1.04) - less than the 2.0 diameter, so mostly thick.
        assert!(mean > 0.8, "sphere thickness {mean}");
    }

    #[test]
    fn cancellation_stops_the_bake() {
        let scene = fixtures::cube(2);
        let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv");
        let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
            .map(|t| surface.triangle_positions(t))
            .collect();
        let bvh = Bvh::build(&tris);
        let map = std::sync::Arc::new(TexelMap::build(&surface, 0, 64, 64, 2.0));
        let attrs = SurfaceAttributes::compute(&surface, &map);
        let progress = Progress::default();
        progress.cancel();
        let settings = BakeSettings::default();
        assert_eq!(
            bake(
                &BakeInput::low(&surface, &bvh, &map, &attrs, &settings),
                &progress
            )
            .map(|_| ()),
            Err(Cancelled)
        );
    }
}
