//! Procedural generators: mask values computed from the surface (position, normal) and baked mesh
//! maps (ambient occlusion, curvature, thickness, ID colours), broken up with world-space noise.
//!
//! Generators are pure functions of their parameters and the surface, so they are fully
//! non-destructive: they re-evaluate on any mesh, resolution or bake change.

pub mod noise;

use glam::Vec3;
use noise::Perlin;
use serde::{Deserialize, Serialize};

/// Everything a generator may read about one point of the surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfacePoint {
    pub position: Vec3,
    /// Unit world-space shading normal.
    pub normal: Vec3,
    /// Ambient occlusion in `[0, 1]` (1 = fully open). 1 when not baked.
    pub ao: f32,
    /// Curvature in `[0, 1]`: 0.5 flat, above convex (edges), below concave (cavities).
    pub curvature: f32,
    /// Thickness in `[0, 1]` (1 = thick). 1 when not baked.
    pub thickness: f32,
    /// The baked ID colour (sRGB-encoded, `[0, 1]`). Black when not baked.
    pub id: Vec3,
}

/// Model-level context for scale-relative parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeneratorContext {
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

impl GeneratorContext {
    pub fn size(&self) -> f32 {
        (self.bounds_max - self.bounds_min).length().max(1e-6)
    }
}

/// World-space noise that roughens a generator's edge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Breakup {
    /// 0 = clean threshold, 1 = strongly broken up.
    pub amount: f32,
    /// Noise feature size as a fraction of the model size.
    pub scale: f32,
    pub seed: u32,
}

impl Default for Breakup {
    fn default() -> Self {
        Breakup {
            amount: 0.5,
            scale: 0.08,
            seed: 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EdgeWear {
    /// How far wear spreads from convex edges, `[0, 1]`.
    pub level: f32,
    /// Sharpness of the wear boundary, `[0, 1]`.
    pub contrast: f32,
    pub breakup: Breakup,
}

impl Default for EdgeWear {
    fn default() -> Self {
        EdgeWear {
            level: 0.45,
            contrast: 0.6,
            breakup: Breakup::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Dirt {
    /// How far dirt spreads out of cavities and occluded areas, `[0, 1]`.
    pub level: f32,
    pub contrast: f32,
    /// Balance between ambient occlusion (0) and concave curvature (1).
    pub cavity_weight: f32,
    pub breakup: Breakup,
}

impl Default for Dirt {
    fn default() -> Self {
        Dirt {
            level: 0.5,
            contrast: 0.4,
            cavity_weight: 0.4,
            breakup: Breakup {
                amount: 0.6,
                scale: 0.05,
                seed: 2,
            },
        }
    }
}

/// Selects surfaces facing a world direction (e.g. dust settling on top).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Directional {
    pub direction: [f32; 3],
    pub level: f32,
    pub contrast: f32,
    pub breakup: Breakup,
}

impl Default for Directional {
    fn default() -> Self {
        Directional {
            direction: [0.0, 1.0, 0.0],
            level: 0.3,
            contrast: 0.6,
            breakup: Breakup {
                amount: 0.35,
                scale: 0.06,
                seed: 3,
            },
        }
    }
}

/// A linear ramp through the model's bounding box along a world direction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Gradient {
    pub direction: [f32; 3],
    /// Ramp start and end as fractions along the bounding box, `[0, 1]`.
    pub start: f32,
    pub end: f32,
    pub breakup: Breakup,
}

impl Default for Gradient {
    fn default() -> Self {
        Gradient {
            direction: [0.0, -1.0, 0.0],
            start: 0.0,
            end: 0.6,
            breakup: Breakup {
                amount: 0.2,
                scale: 0.1,
                seed: 4,
            },
        }
    }
}

/// The character of fractal noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoiseStyle {
    /// Soft clouds (fractal Brownian motion).
    #[default]
    Smooth,
    /// Billowy grunge (sum of absolute noise).
    Turbulent,
    /// Sharp veins and ridges.
    Ridged,
}

impl NoiseStyle {
    pub const ALL: [NoiseStyle; 3] = [
        NoiseStyle::Smooth,
        NoiseStyle::Turbulent,
        NoiseStyle::Ridged,
    ];

    pub fn label(self) -> &'static str {
        match self {
            NoiseStyle::Smooth => "Smooth",
            NoiseStyle::Turbulent => "Grunge",
            NoiseStyle::Ridged => "Ridged",
        }
    }

    /// Index used by the GPU program.
    pub fn index(self) -> u32 {
        match self {
            NoiseStyle::Smooth => 0,
            NoiseStyle::Turbulent => 1,
            NoiseStyle::Ridged => 2,
        }
    }
}

/// Fractal noise as a mask.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NoiseMask {
    /// Feature size as a fraction of the model size.
    pub scale: f32,
    pub octaves: u32,
    /// Fraction of the surface covered, `[0, 1]`.
    pub level: f32,
    pub contrast: f32,
    pub seed: u32,
    pub style: NoiseStyle,
}

impl Default for NoiseMask {
    fn default() -> Self {
        NoiseMask {
            scale: 0.1,
            octaves: 5,
            level: 0.5,
            contrast: 0.3,
            seed: 5,
            style: NoiseStyle::Smooth,
        }
    }
}

/// What a [`Cellular`] generator draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellMode {
    /// Whole cells, each randomly in or out (tiles, patches, flakes).
    #[default]
    Cells,
    /// The borders between cells (cracks, crazing).
    Edges,
    /// Round spots at the cell centres (rust pits, rivets).
    Spots,
}

impl CellMode {
    pub const ALL: [CellMode; 3] = [CellMode::Cells, CellMode::Edges, CellMode::Spots];

    pub fn label(self) -> &'static str {
        match self {
            CellMode::Cells => "Cells",
            CellMode::Edges => "Cracks",
            CellMode::Spots => "Spots",
        }
    }

    pub fn index(self) -> u32 {
        match self {
            CellMode::Cells => 0,
            CellMode::Edges => 1,
            CellMode::Spots => 2,
        }
    }
}

/// Cellular (Voronoi) patterns in world space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Cellular {
    pub mode: CellMode,
    /// Cell size as a fraction of the model size.
    pub scale: f32,
    /// How irregular the cells are, `[0, 1]` (0: a regular grid).
    pub jitter: f32,
    /// Coverage (cells: share of cells in; cracks: width; spots: size), `[0, 1]`.
    pub level: f32,
    pub contrast: f32,
    pub seed: u32,
}

impl Default for Cellular {
    fn default() -> Self {
        Cellular {
            mode: CellMode::Cells,
            scale: 0.08,
            jitter: 0.9,
            level: 0.4,
            contrast: 0.8,
            seed: 6,
        }
    }
}

/// Thin streaks running along a direction (scratches, brushed metal, rain streaks).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Scratches {
    /// The streaks run along this world direction.
    pub direction: [f32; 3],
    /// How elongated the streaks are (1: not at all).
    pub length: f32,
    /// Spacing between streaks as a fraction of the model size.
    pub scale: f32,
    /// Share of the surface where scratches appear, `[0, 1]`.
    pub density: f32,
    /// Streak width, `[0, 1]`.
    pub width: f32,
    pub seed: u32,
}

impl Default for Scratches {
    fn default() -> Self {
        Scratches {
            direction: [1.0, 0.0, 0.0],
            length: 12.0,
            scale: 0.04,
            density: 0.5,
            width: 0.2,
            seed: 7,
        }
    }
}

/// A baked mesh map as a mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeshMapInput {
    #[default]
    AmbientOcclusion,
    Curvature,
    Thickness,
}

impl MeshMapInput {
    pub const ALL: [MeshMapInput; 3] = [
        MeshMapInput::AmbientOcclusion,
        MeshMapInput::Curvature,
        MeshMapInput::Thickness,
    ];

    pub fn label(self) -> &'static str {
        match self {
            MeshMapInput::AmbientOcclusion => "Ambient occlusion",
            MeshMapInput::Curvature => "Curvature",
            MeshMapInput::Thickness => "Thickness",
        }
    }

    pub fn index(self) -> u32 {
        match self {
            MeshMapInput::AmbientOcclusion => 0,
            MeshMapInput::Curvature => 1,
            MeshMapInput::Thickness => 2,
        }
    }
}

/// A baked mesh map, thresholded.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MeshMapMask {
    pub map: MeshMapInput,
    pub level: f32,
    pub contrast: f32,
    /// Use `1 - map` (cavities instead of edges, occluded instead of open).
    pub invert: bool,
}

impl Default for MeshMapMask {
    fn default() -> Self {
        MeshMapMask {
            map: MeshMapInput::Curvature,
            level: 0.5,
            contrast: 0.5,
            invert: false,
        }
    }
}

/// Most colours one [`ColorSelection`] picks.
pub const MAX_SELECTED_COLORS: usize = 3;

/// Selects the parts of the baked ID map that have chosen colours.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorSelection {
    /// sRGB-encoded ID colours; the first `count` are selected.
    pub colors: [[f32; 3]; MAX_SELECTED_COLORS],
    pub count: u32,
    /// Largest per-channel difference that still selects a texel.
    pub tolerance: f32,
    /// Width of the soft edge beyond the tolerance.
    pub softness: f32,
}

impl Default for ColorSelection {
    fn default() -> Self {
        ColorSelection {
            colors: [[1.0, 1.0, 1.0]; MAX_SELECTED_COLORS],
            count: 0,
            tolerance: 0.02,
            softness: 0.0,
        }
    }
}

impl ColorSelection {
    /// Selection strength of ID colour `id`.
    pub fn select(&self, id: Vec3) -> f32 {
        let n = (self.count as usize).min(MAX_SELECTED_COLORS);
        let d = self.colors[..n]
            .iter()
            .map(|&c| (id - Vec3::from(c)).abs().max_element())
            .fold(f32::INFINITY, f32::min);
        let tol = self.tolerance.max(0.0);
        if d <= tol {
            1.0
        } else if self.softness <= 1e-6 {
            0.0
        } else {
            1.0 - smoothstep(tol, tol + self.softness, d)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Generator {
    EdgeWear(EdgeWear),
    Dirt(Dirt),
    Directional(Directional),
    Gradient(Gradient),
    Noise(NoiseMask),
    ColorSelection(ColorSelection),
    Cellular(Cellular),
    Scratches(Scratches),
    MeshMap(MeshMapMask),
}

impl Generator {
    /// One generator of each kind with default parameters.
    pub fn defaults() -> [Generator; 9] {
        [
            Generator::EdgeWear(EdgeWear::default()),
            Generator::Dirt(Dirt::default()),
            Generator::Directional(Directional::default()),
            Generator::Gradient(Gradient::default()),
            Generator::Noise(NoiseMask::default()),
            Generator::Cellular(Cellular::default()),
            Generator::Scratches(Scratches::default()),
            Generator::MeshMap(MeshMapMask::default()),
            Generator::ColorSelection(ColorSelection::default()),
        ]
    }

    /// Whether every setting is in the range the interface offers (scripts set them freely):
    /// amounts and levels in 0-1, noise scales between 0.005 and 0.5 of the model, 1 to 8
    /// octaves, scratch lengths of 1 to 40, a direction that points somewhere. Says which is
    /// not.
    pub fn validate(&self) -> Result<(), String> {
        let unit = |name: &str, v: f32| {
            if (0.0..=1.0).contains(&v) {
                Ok(())
            } else {
                Err(format!("{name} {v} is outside [0, 1]"))
            }
        };
        let scale = |name: &str, v: f32| {
            if (0.005..=0.5).contains(&v) {
                Ok(())
            } else {
                Err(format!("{name} {v} is outside [0.005, 0.5]"))
            }
        };
        let direction = |d: &[f32; 3]| {
            let len2: f32 = d.iter().map(|c| c * c).sum();
            if d.iter().all(|c| c.is_finite()) && len2 > 1e-12 && len2 < 1e12 {
                Ok(())
            } else {
                Err(format!("direction {d:?} does not point anywhere"))
            }
        };
        let breakup = |b: &Breakup| {
            unit("breakup amount", b.amount)?;
            scale("breakup scale", b.scale)
        };
        match self {
            Generator::EdgeWear(p) => {
                unit("level", p.level)?;
                unit("contrast", p.contrast)?;
                breakup(&p.breakup)
            }
            Generator::Dirt(p) => {
                unit("level", p.level)?;
                unit("contrast", p.contrast)?;
                unit("cavity_weight", p.cavity_weight)?;
                breakup(&p.breakup)
            }
            Generator::Directional(p) => {
                direction(&p.direction)?;
                unit("level", p.level)?;
                unit("contrast", p.contrast)?;
                breakup(&p.breakup)
            }
            Generator::Gradient(p) => {
                direction(&p.direction)?;
                unit("start", p.start)?;
                unit("end", p.end)?;
                breakup(&p.breakup)
            }
            Generator::Noise(p) => {
                scale("scale", p.scale)?;
                if !(1..=8).contains(&p.octaves) {
                    return Err(format!("octaves {} is outside [1, 8]", p.octaves));
                }
                unit("level", p.level)?;
                unit("contrast", p.contrast)
            }
            Generator::Cellular(p) => {
                scale("scale", p.scale)?;
                unit("jitter", p.jitter)?;
                unit("level", p.level)?;
                unit("contrast", p.contrast)
            }
            Generator::Scratches(p) => {
                direction(&p.direction)?;
                if !(1.0..=40.0).contains(&p.length) {
                    return Err(format!("length {} is outside [1, 40]", p.length));
                }
                scale("scale", p.scale)?;
                unit("density", p.density)?;
                unit("width", p.width)
            }
            Generator::MeshMap(p) => {
                unit("level", p.level)?;
                unit("contrast", p.contrast)
            }
            Generator::ColorSelection(p) => {
                if p.count as usize > MAX_SELECTED_COLORS {
                    return Err(format!(
                        "count {} is more than {MAX_SELECTED_COLORS} colors",
                        p.count
                    ));
                }
                for c in p.colors.iter().flatten() {
                    unit("color", *c)?;
                }
                if !(0.0..=0.5).contains(&p.tolerance) {
                    return Err(format!("tolerance {} is outside [0, 0.5]", p.tolerance));
                }
                unit("softness", p.softness)
            }
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Generator::EdgeWear(_) => "Edge wear",
            Generator::Dirt(_) => "Dirt",
            Generator::Directional(_) => "Directional",
            Generator::Gradient(_) => "Gradient",
            Generator::Noise(_) => "Noise",
            Generator::ColorSelection(_) => "Color selection",
            Generator::Cellular(_) => "Cellular",
            Generator::Scratches(_) => "Scratches",
            Generator::MeshMap(_) => "Mesh map",
        }
    }

    /// Whether the generator reads baked mesh maps (and is meaningless without them).
    pub fn needs_bake(&self) -> bool {
        matches!(
            self,
            Generator::EdgeWear(_)
                | Generator::Dirt(_)
                | Generator::ColorSelection(_)
                | Generator::MeshMap(_)
        )
    }

    /// Prepared evaluator (noise tables built once, not per texel).
    pub fn prepare(&self, ctx: GeneratorContext) -> Prepared {
        let seed = match self {
            Generator::EdgeWear(g) => g.breakup.seed,
            Generator::Dirt(g) => g.breakup.seed,
            Generator::Directional(g) => g.breakup.seed,
            Generator::Gradient(g) => g.breakup.seed,
            Generator::Noise(g) => g.seed,
            Generator::Cellular(g) => g.seed,
            Generator::Scratches(g) => g.seed,
            Generator::ColorSelection(_) | Generator::MeshMap(_) => 0,
        };
        Prepared {
            generator: *self,
            ctx,
            noise: Perlin::new(seed),
        }
    }
}

/// A generator ready to evaluate many points.
#[derive(Debug, Clone)]
pub struct Prepared {
    generator: Generator,
    ctx: GeneratorContext,
    noise: Perlin,
}

/// Smooth threshold: `level` moves the boundary (higher covers more), `contrast` sharpens it.
pub fn threshold(x: f32, level: f32, contrast: f32) -> f32 {
    let (lo, hi) = threshold_edges(level, contrast);
    smoothstep(lo, hi, x)
}

/// The input range over which [`threshold`] ramps from 0 to 1.
fn threshold_edges(level: f32, contrast: f32) -> (f32, f32) {
    let center = 1.0 - level.clamp(0.0, 1.0);
    let half = 0.5 * (1.0 - contrast.clamp(0.0, 1.0)) + 0.01;
    (center - half, center + half)
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Prepared {
    fn breakup(&self, b: &Breakup, p: Vec3) -> f32 {
        if b.amount <= 0.0 {
            return 0.0;
        }
        let scale = (b.scale * self.ctx.size()).max(1e-6);
        (self.noise.fbm(p / scale, 4, 0.55) - 0.5) * 2.0 * b.amount
    }

    /// `threshold(x + breakup / 2)`, skipping the noise where it cannot change the result
    /// (breakup is bounded by its amount), which is most of the surface for edge and cavity
    /// masks.
    fn thresholded(&self, x: f32, b: &Breakup, p: Vec3, level: f32, contrast: f32) -> f32 {
        let (lo, hi) = threshold_edges(level, contrast);
        let reach = 0.5 * b.amount.max(0.0);
        if x + reach <= lo {
            return 0.0;
        }
        if x - reach >= hi {
            return 1.0;
        }
        smoothstep(lo, hi, x + self.breakup(b, p) * 0.5)
    }

    /// Mask value in `[0, 1]` at one surface point.
    pub fn evaluate(&self, s: &SurfacePoint) -> f32 {
        let v = match &self.generator {
            Generator::EdgeWear(g) => {
                let convex = ((s.curvature - 0.5) * 2.0).clamp(0.0, 1.0);
                self.thresholded(convex, &g.breakup, s.position, g.level, g.contrast)
            }
            Generator::Dirt(g) => {
                let concave = ((0.5 - s.curvature) * 2.0).clamp(0.0, 1.0);
                // A 90-degree inner corner already blocks half the hemisphere (AO ~0.5), so that
                // counts as fully occluded; open surfaces stay clean.
                let occluded = ((1.0 - s.ao) * 2.0).clamp(0.0, 1.0);
                let w = g.cavity_weight.clamp(0.0, 1.0);
                let d = occluded * (1.0 - w) + concave * w;
                self.thresholded(d, &g.breakup, s.position, g.level, g.contrast)
            }
            Generator::Directional(g) => {
                let dir = Vec3::from(g.direction).normalize_or(Vec3::Y);
                let facing = s.normal.dot(dir) * 0.5 + 0.5;
                self.thresholded(facing, &g.breakup, s.position, g.level, g.contrast)
            }
            Generator::Gradient(g) => {
                let dir = Vec3::from(g.direction).normalize_or(Vec3::Y);
                // Project the bounding box onto the direction to normalize the ramp.
                let corners = (0..8).map(|i| {
                    let (lo, hi) = (self.ctx.bounds_min, self.ctx.bounds_max);
                    Vec3::new(
                        if i & 1 == 0 { lo.x } else { hi.x },
                        if i & 2 == 0 { lo.y } else { hi.y },
                        if i & 4 == 0 { lo.z } else { hi.z },
                    )
                    .dot(dir)
                });
                let (lo, hi) = corners.fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), d| {
                    (a.min(d), b.max(d))
                });
                let t = (s.position.dot(dir) - lo) / (hi - lo).max(1e-6)
                    + self.breakup(&g.breakup, s.position) * 0.25;
                let (a, b) = (g.start.min(g.end - 1e-3), g.end);
                1.0 - smoothstep(a, b, t)
            }
            Generator::Noise(g) => {
                let scale = (g.scale * self.ctx.size()).max(1e-6);
                let p = s.position / scale;
                let n = match g.style {
                    NoiseStyle::Smooth => self.noise.fbm(p, g.octaves, 0.55),
                    NoiseStyle::Turbulent => self.noise.turbulence(p, g.octaves, 0.55),
                    NoiseStyle::Ridged => self.noise.ridged(p, g.octaves, 0.55),
                };
                threshold(n, g.level, g.contrast)
            }
            Generator::ColorSelection(g) => g.select(s.id),
            Generator::Cellular(g) => {
                let scale = (g.scale * self.ctx.size()).max(1e-6);
                let (d1, d2, cell) = self.noise.cellular(s.position / scale, g.jitter);
                let x = match g.mode {
                    CellMode::Cells => cell,
                    // Near a border the two nearest points are equally far.
                    CellMode::Edges => 1.0 - ((d2 - d1) * 2.0).clamp(0.0, 1.0),
                    CellMode::Spots => 1.0 - (d1 * 1.5).clamp(0.0, 1.0),
                };
                threshold(x, g.level, g.contrast)
            }
            Generator::Scratches(g) => {
                let dir = Vec3::from(g.direction).normalize_or(Vec3::X);
                let scale = (g.scale * self.ctx.size()).max(1e-6);
                // Squash space along the direction so noise features stretch along it.
                let p = s.position;
                let along = p.dot(dir);
                let q = p + dir * (along * (1.0 / g.length.max(1.0) - 1.0));
                let n = self.noise.noise(q / scale).abs();
                let width = g.width.clamp(0.0, 1.0) * 0.25 + 0.002;
                let line = 1.0 - smoothstep(0.0, width, n);
                let patches = threshold(
                    self.noise
                        .fbm(p / (scale * 3.0) + Vec3::splat(17.0), 3, 0.5),
                    g.density,
                    0.5,
                );
                line * patches
            }
            Generator::MeshMap(g) => {
                let x = match g.map {
                    MeshMapInput::AmbientOcclusion => s.ao,
                    MeshMapInput::Curvature => s.curvature,
                    MeshMapInput::Thickness => s.thickness,
                };
                threshold(if g.invert { 1.0 - x } else { x }, g.level, g.contrast)
            }
        };
        v.clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> GeneratorContext {
        GeneratorContext {
            bounds_min: Vec3::splat(-1.0),
            bounds_max: Vec3::splat(1.0),
        }
    }

    fn point(curvature: f32, ao: f32, normal: Vec3) -> SurfacePoint {
        SurfacePoint {
            position: Vec3::new(0.3, 0.1, 0.2),
            normal,
            ao,
            curvature,
            thickness: 1.0,
            id: Vec3::ZERO,
        }
    }

    #[test]
    fn color_selection_picks_id_colours() {
        let mut g = ColorSelection {
            count: 2,
            tolerance: 0.05,
            ..Default::default()
        };
        g.colors[0] = [1.0, 0.0, 0.0];
        g.colors[1] = [0.0, 0.0, 1.0];
        assert_eq!(g.select(Vec3::new(0.98, 0.02, 0.0)), 1.0);
        assert_eq!(g.select(Vec3::new(0.0, 0.01, 0.97)), 1.0);
        assert_eq!(g.select(Vec3::new(0.0, 1.0, 0.0)), 0.0);
        // A soft edge fades out beyond the tolerance.
        g.softness = 0.1;
        let half = g.select(Vec3::new(0.9, 0.0, 0.0));
        assert!(half > 0.3 && half < 0.7, "{half}");
        // Nothing picked: nothing selected.
        g.count = 0;
        assert_eq!(g.select(Vec3::new(1.0, 0.0, 0.0)), 0.0);
        let prepared = Generator::ColorSelection(g).prepare(ctx());
        assert_eq!(prepared.evaluate(&point(0.5, 1.0, Vec3::Y)), 0.0);
    }

    fn clean<T>(mut g: T, set: impl Fn(&mut T)) -> T {
        set(&mut g);
        g
    }

    #[test]
    fn edge_wear_follows_convexity() {
        let g = Generator::EdgeWear(clean(EdgeWear::default(), |g| g.breakup.amount = 0.0))
            .prepare(ctx());
        assert_eq!(
            g.evaluate(&point(0.5, 1.0, Vec3::Y)),
            0.0,
            "flat areas are not worn"
        );
        assert!(
            g.evaluate(&point(1.0, 1.0, Vec3::Y)) > 0.99,
            "sharp convex edges are worn"
        );
        assert_eq!(
            g.evaluate(&point(0.0, 1.0, Vec3::Y)),
            0.0,
            "cavities are not worn"
        );
    }

    #[test]
    fn early_out_matches_full_evaluation() {
        let generators = [
            Generator::EdgeWear(EdgeWear::default()),
            Generator::Dirt(Dirt::default()),
            Generator::Directional(Directional::default()),
        ];
        for g in generators {
            let prepared = g.prepare(ctx());
            let breakup = match g {
                Generator::EdgeWear(e) => e.breakup,
                Generator::Dirt(d) => d.breakup,
                Generator::Directional(d) => d.breakup,
                _ => unreachable!(),
            };
            let (level, contrast) = match g {
                Generator::EdgeWear(e) => (e.level, e.contrast),
                Generator::Dirt(d) => (d.level, d.contrast),
                Generator::Directional(d) => (d.level, d.contrast),
                _ => unreachable!(),
            };
            for k in 0..200 {
                let x = k as f32 / 199.0;
                let p = Vec3::new(k as f32 * 0.37, -0.2 * k as f32, 0.11 * k as f32);
                let full = threshold(x + prepared.breakup(&breakup, p) * 0.5, level, contrast);
                assert_eq!(prepared.thresholded(x, &breakup, p, level, contrast), full);
            }
        }
    }

    #[test]
    fn dirt_collects_in_cavities_and_occlusion() {
        let g = Generator::Dirt(clean(Dirt::default(), |g| g.breakup.amount = 0.0)).prepare(ctx());
        assert!(g.evaluate(&point(0.0, 0.0, Vec3::Y)) > 0.99);
        assert!(g.evaluate(&point(0.5, 1.0, Vec3::Y)) < 0.01);
    }

    #[test]
    fn directional_selects_facing_surfaces() {
        let g = Generator::Directional(clean(Directional::default(), |g| g.breakup.amount = 0.0))
            .prepare(ctx());
        assert!(g.evaluate(&point(0.5, 1.0, Vec3::Y)) > 0.99);
        assert!(g.evaluate(&point(0.5, 1.0, -Vec3::Y)) < 0.01);
    }

    #[test]
    fn level_increases_coverage_monotonically() {
        let samples: Vec<SurfacePoint> = (0..200)
            .map(|i| SurfacePoint {
                position: Vec3::new(i as f32 * 0.013, (i as f32 * 0.7).sin(), 0.0),
                normal: Vec3::Y,
                ao: 1.0,
                curvature: 0.5,
                thickness: 1.0,
                id: Vec3::ZERO,
            })
            .collect();
        let coverage = |level: f32| {
            let g = Generator::Noise(NoiseMask {
                level,
                ..Default::default()
            })
            .prepare(ctx());
            samples.iter().map(|s| g.evaluate(s)).sum::<f32>()
        };
        assert!(coverage(0.2) < coverage(0.5) && coverage(0.5) < coverage(0.8));
    }

    fn surface(i: usize) -> SurfacePoint {
        let t = i as f32;
        SurfacePoint {
            position: Vec3::new((t * 0.37).sin(), (t * 0.11).cos() * 0.8, t * 0.003 - 0.5),
            normal: Vec3::Y,
            ao: (t * 0.05).sin() * 0.5 + 0.5,
            curvature: (t * 0.07).cos() * 0.5 + 0.5,
            thickness: 0.7,
            id: Vec3::ZERO,
        }
    }

    #[test]
    fn new_generators_cover_more_as_level_rises() {
        let gens = |level: f32| {
            [
                Generator::Cellular(Cellular {
                    level,
                    ..Default::default()
                }),
                Generator::Cellular(Cellular {
                    mode: CellMode::Edges,
                    level,
                    ..Default::default()
                }),
                Generator::Cellular(Cellular {
                    mode: CellMode::Spots,
                    level,
                    ..Default::default()
                }),
                Generator::Scratches(Scratches {
                    density: level,
                    ..Default::default()
                }),
                Generator::MeshMap(MeshMapMask {
                    level,
                    ..Default::default()
                }),
                Generator::Noise(NoiseMask {
                    level,
                    style: NoiseStyle::Turbulent,
                    ..Default::default()
                }),
                Generator::Noise(NoiseMask {
                    level,
                    style: NoiseStyle::Ridged,
                    ..Default::default()
                }),
            ]
        };
        let coverage = |g: Generator| {
            let p = g.prepare(ctx());
            (0..400).map(|i| p.evaluate(&surface(i))).sum::<f32>()
        };
        for (low, high) in gens(0.2).into_iter().zip(gens(0.8)) {
            let (a, b) = (coverage(low), coverage(high));
            assert!(a < b, "{} covers {a} at 0.2 and {b} at 0.8", low.label());
            assert!(b > 0.0);
        }
    }

    #[test]
    fn scratches_run_along_their_direction() {
        let g = Generator::Scratches(Scratches {
            density: 1.0,
            ..Default::default()
        })
        .prepare(ctx());
        let at = |p: Vec3| {
            g.evaluate(&SurfacePoint {
                position: p,
                ..surface(0)
            })
        };
        // Neighbouring samples differ less along the streaks (x) than across them (y).
        let (mut along, mut across) = (0.0, 0.0);
        for i in 0..400 {
            let p = Vec3::new(i as f32 * 0.0123, (i as f32 * 0.7).sin() * 0.5, 0.1);
            along += (at(p) - at(p + Vec3::X * 0.004)).abs();
            across += (at(p) - at(p + Vec3::Y * 0.004)).abs();
        }
        assert!(along * 2.0 < across, "along {along}, across {across}");
    }

    #[test]
    fn mesh_map_reads_and_inverts_its_map() {
        let p = |map, invert| {
            Generator::MeshMap(MeshMapMask {
                map,
                invert,
                level: 0.5,
                contrast: 1.0,
            })
            .prepare(ctx())
        };
        let s = SurfacePoint {
            ao: 0.1,
            curvature: 0.9,
            thickness: 0.2,
            ..surface(0)
        };
        assert!(p(MeshMapInput::Curvature, false).evaluate(&s) > 0.99);
        assert!(p(MeshMapInput::Curvature, true).evaluate(&s) < 0.01);
        assert!(p(MeshMapInput::AmbientOcclusion, false).evaluate(&s) < 0.01);
        assert!(p(MeshMapInput::AmbientOcclusion, true).evaluate(&s) > 0.99);
        assert!(p(MeshMapInput::Thickness, true).evaluate(&s) > 0.99);
        assert!(Generator::MeshMap(MeshMapMask::default()).needs_bake());
    }

    #[test]
    fn serializes_with_type_tags_and_defaults() {
        let g = Generator::EdgeWear(EdgeWear::default());
        let json = serde_json::to_string(&g).expect("serialize");
        assert!(json.contains("\"type\":\"edge_wear\""), "{json}");
        let partial: Generator =
            serde_json::from_str(r#"{"type":"dirt","level":0.9}"#).expect("parse");
        match partial {
            Generator::Dirt(d) => {
                assert_eq!((d.level, d.contrast), (0.9, Dirt::default().contrast))
            }
            other => panic!("{other:?}"),
        }
    }
}
