use crate::alpha::BrushAlpha;
use cadmium_material::Channel;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tool {
    #[default]
    Paint,
    /// Removes coverage from the current layer only; underlying layers are untouched.
    Erase,
    /// Drags the layer's paint along the stroke.
    Smudge,
    /// Copies the layer's paint from a screen-space offset (see
    /// [`crate::StrokeOptions::clone_offset`]).
    Clone,
    /// Softens the layer's paint under the brush.
    Blur,
}

impl Tool {
    pub const ALL: [Tool; 5] = [
        Tool::Paint,
        Tool::Erase,
        Tool::Smudge,
        Tool::Clone,
        Tool::Blur,
    ];

    /// Whether what the tool deposits depends on the painted point (it reads the layer or an
    /// image there), not only on the stroke's constant values.
    pub fn reads_layer(self) -> bool {
        matches!(self, Tool::Smudge | Tool::Clone | Tool::Blur)
    }

    pub fn label(self) -> &'static str {
        match self {
            Tool::Paint => "Paint",
            Tool::Erase => "Erase",
            Tool::Smudge => "Smudge",
            Tool::Clone => "Clone",
            Tool::Blur => "Blur",
        }
    }
}

/// Brush settings captured with every stroke so the stroke can be re-rasterized identically.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BrushParams {
    /// Brush radius in world units at full pressure.
    pub radius: f32,
    /// Fraction of the radius with full strength before falloff begins, in `[0, 1]`.
    pub hardness: f32,
    /// Dab spacing as a fraction of the dab diameter.
    pub spacing: f32,
    /// Per-dab strength in `[0, 1]`; dabs build up towards `opacity` within one stroke.
    pub flow: f32,
    /// Maximum coverage a single stroke can reach, in `[0, 1]`.
    pub opacity: f32,
    /// Pressure scales radius when enabled.
    pub pressure_size: bool,
    /// Pressure scales flow when enabled.
    pub pressure_flow: bool,
    /// Surfaces whose normal is more than this angle (degrees) away from the view direction are
    /// not painted. 90 degrees paints everything facing the camera.
    pub backface_angle_deg: f32,
    /// Stamp shape multiplied with the radial falloff.
    pub alpha: BrushAlpha,
    /// Stamp rotation in degrees, in the view plane.
    pub angle_deg: f32,
    /// Stamp height relative to its width, in `(0, 1]` (1 = round/square).
    pub aspect: f32,
    /// Rotates the stamp with the direction of the stroke.
    pub follow_path: bool,
    /// Random size variation per dab, `[0, 1]` (1 = 0-200% of the radius).
    pub size_jitter: f32,
    /// Random rotation per dab, `[0, 1]` (1 = +-180 degrees).
    pub angle_jitter: f32,
    /// Random flow reduction per dab, `[0, 1]`.
    pub flow_jitter: f32,
    /// Random offset of each dab in the view plane, in radii, `[0, 4]`.
    pub scatter: f32,
    /// Mirror and radial copies of every dab.
    pub symmetry: Symmetry,
    /// The plane the stamp lies in.
    pub alignment: Alignment,
    /// Paint only surfaces the stroke's camera sees (no painting through the model).
    pub occlusion: bool,
    /// Size ramps up from nothing over this many brush radii at the start of a stroke.
    pub size_fade_in: f32,
    /// Flow ramps up from nothing over this many brush radii at the start of a stroke.
    pub flow_fade_in: f32,
    // Settings below came later (schema 12): each is off in a stroke that does not name it, so
    // strokes from before paint as they did (`tests/frozen.rs`).
    /// Fade-ins are measured along the stroke. Without this (strokes from before it) they are
    /// measured as they were then: only the rest of the way to a dab counted after each sample,
    /// so the closer together a stroke's samples lay, the longer its fade-ins ran.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub measured_fades: bool,
    /// Size shrinks to nothing over this many brush radii at the end of a stroke. The end is
    /// known once the stroke is finished: it is painted untapered until then.
    #[serde(skip_serializing_if = "is_zero")]
    pub size_fade_out: f32,
    /// Opacity fades to nothing over this many brush radii at the end of a stroke.
    #[serde(skip_serializing_if = "is_zero")]
    pub opacity_fade_out: f32,
    /// Further stamp shapes: every dab takes [`BrushParams::alpha`] or one of these, at random.
    #[serde(skip_serializing_if = "no_shapes")]
    pub more_alphas: [Option<BrushAlpha>; 3],
    #[serde(skip_serializing_if = "Grain::is_default")]
    pub grain: Grain,
    #[serde(skip_serializing_if = "Variation::is_off")]
    pub variation: Variation,
}

fn is_zero(v: &f32) -> bool {
    *v == 0.0
}

fn no_shapes(shapes: &[Option<BrushAlpha>; 3]) -> bool {
    shapes.iter().all(Option::is_none)
}

/// Stamp shapes a brush may have, at most.
pub const MAX_SHAPES: usize = 4;

/// A texture lying still on the surface under the moving stamp, as paper does under a crayon: it
/// limits how much paint the stroke may leave, point by point. It is laid on the model along the
/// three axes and blended where they meet, so it has no seams.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Grain {
    /// The texture, repeated; [`BrushAlpha::Round`] is none.
    pub texture: BrushAlpha,
    /// Side of one repeat, in brush radii.
    pub scale: f32,
    /// How far the texture's dark parts keep paint off, in `[0, 1]`.
    pub depth: f32,
}

impl Default for Grain {
    fn default() -> Self {
        Grain {
            texture: BrushAlpha::Round,
            scale: 4.0,
            depth: 0.8,
        }
    }
}

impl Grain {
    pub fn is_off(&self) -> bool {
        self.texture == BrushAlpha::Round || self.depth <= 0.0
    }

    /// Whether nothing of it was changed. (A grain that is off can have settings all the same, and
    /// they are kept: a project is only saved if it reads back exactly as it is.)
    fn is_default(&self) -> bool {
        *self == Grain::default()
    }
}

/// How much what a dab deposits differs from dab to dab, each in `[0, 1]` and seeded by the
/// stroke, so a replay deposits the same.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Variation {
    /// Hue of the colours (1 = +-180 degrees).
    pub hue: f32,
    /// Saturation of the colours (1 = from grey to twice as strong).
    pub saturation: f32,
    /// Lightness of the colours (1 = +-half of the range).
    pub lightness: f32,
    /// Roughness (1 = +-1).
    pub roughness: f32,
    /// Height (1 = +-1).
    pub height: f32,
}

impl Variation {
    pub fn is_off(&self) -> bool {
        *self == Variation::default()
    }

    /// Whether dabs differ in what they deposit into `channel`.
    pub fn varies(&self, channel: Channel) -> bool {
        match channel {
            c if c.is_color() => self.hue > 0.0 || self.saturation > 0.0 || self.lightness > 0.0,
            Channel::Roughness => self.roughness > 0.0,
            Channel::Height => self.height > 0.0,
            _ => false,
        }
    }

    /// What a dab with the random numbers `r` (each in `[-1, 1]`) deposits into `channel` when
    /// the stroke's value is `value`.
    pub fn apply(&self, channel: Channel, value: glam::Vec4, r: [f32; 5]) -> glam::Vec4 {
        match channel {
            c if c.is_color() => {
                let [h, s, v] = to_hsv(value.truncate());
                from_hsv([
                    (h + 0.5 * self.hue * r[0]).rem_euclid(1.0),
                    (s * (1.0 + self.saturation * r[1])).clamp(0.0, 1.0),
                    (v + 0.5 * self.lightness * r[2]).clamp(0.0, 1.0),
                ])
                .extend(value.w)
            }
            Channel::Roughness => {
                let v = (value.x + self.roughness * r[3]).clamp(0.0, 1.0);
                glam::Vec3::splat(v).extend(value.w)
            }
            Channel::Height => {
                let v = (value.x + self.height * r[4]).clamp(-1.0, 1.0);
                glam::Vec3::splat(v).extend(value.w)
            }
            _ => value,
        }
    }
}

/// Hue, saturation and value of a linear colour, of the colour as it is seen (sRGB-encoded).
fn to_hsv(linear: glam::Vec3) -> [f32; 3] {
    let c = linear
        .clamp(glam::Vec3::ZERO, glam::Vec3::ONE)
        .to_array()
        .map(cadmium_material::color::linear_to_srgb);
    let (max, min) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
    let d = max - min;
    let h = if d <= 0.0 {
        0.0
    } else if max == c[0] {
        ((c[1] - c[2]) / d).rem_euclid(6.0) / 6.0
    } else if max == c[1] {
        ((c[2] - c[0]) / d + 2.0) / 6.0
    } else {
        ((c[0] - c[1]) / d + 4.0) / 6.0
    };
    [h, if max > 0.0 { d / max } else { 0.0 }, max]
}

/// The linear colour of a hue, saturation and value (see [`to_hsv`]).
fn from_hsv([h, s, v]: [f32; 3]) -> glam::Vec3 {
    let channel = |n: f32| {
        let k = (n + h * 6.0).rem_euclid(6.0);
        v - v * s * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    glam::Vec3::from(
        [channel(5.0), channel(3.0), channel(1.0)].map(cadmium_material::color::srgb_to_linear),
    )
}

/// The plane a dab's stamp lies in (it is evaluated in 3D either way, so seams never show).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Alignment {
    /// The view plane: the stamp looks the same on screen however the surface turns.
    #[default]
    Camera,
    /// The surface's tangent plane, oriented by the view: shapes do not stretch on slopes.
    Normal,
    /// The tangent plane, oriented along the texture's U direction.
    Uv,
    /// The tangent plane, oriented along the stroke.
    Path,
}

impl Alignment {
    pub const ALL: [Alignment; 4] = [
        Alignment::Camera,
        Alignment::Normal,
        Alignment::Uv,
        Alignment::Path,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Alignment::Camera => "Camera",
            Alignment::Normal => "Surface",
            Alignment::Uv => "UV",
            Alignment::Path => "Stroke",
        }
    }
}

/// Symmetric copies of a stroke: every dab is also stamped mirrored across the selected world
/// planes through `center`, and rotated `radial` times about `axis` through `center`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Symmetry {
    /// Mirror across the planes x = c.x, y = c.y, z = c.z.
    pub mirror: [bool; 3],
    /// Number of radial copies (1 = off).
    pub radial: u32,
    /// Radial axis: 0 = X, 1 = Y, 2 = Z.
    pub axis: u8,
    pub center: [f32; 3],
}

impl Default for Symmetry {
    fn default() -> Self {
        Symmetry {
            mirror: [false; 3],
            radial: 1,
            axis: 1,
            center: [0.0; 3],
        }
    }
}

impl Symmetry {
    /// Largest number of copies allowed (mirror * radial).
    pub const MAX_COPIES: usize = 64;

    pub fn is_active(&self) -> bool {
        self.mirror.iter().any(|&m| m) || self.radial > 1
    }

    /// The linear part of every copy's transform about `center`, identity first.
    pub fn transforms(&self) -> Vec<glam::Mat3> {
        let mut mirrors = vec![glam::Mat3::IDENTITY];
        for (axis, &on) in self.mirror.iter().enumerate() {
            if on {
                let mut flip = glam::Vec3::ONE;
                flip[axis] = -1.0;
                let reflect = glam::Mat3::from_diagonal(flip);
                let extra: Vec<glam::Mat3> = mirrors.iter().map(|m| reflect * *m).collect();
                mirrors.extend(extra);
            }
        }
        let n = self.radial.clamp(1, Self::MAX_COPIES as u32);
        let axis = match self.axis {
            0 => glam::Vec3::X,
            2 => glam::Vec3::Z,
            _ => glam::Vec3::Y,
        };
        let mut out = Vec::new();
        for k in 0..n {
            let rot =
                glam::Mat3::from_axis_angle(axis, std::f32::consts::TAU * k as f32 / n as f32);
            for m in &mirrors {
                out.push(rot * *m);
            }
        }
        out.truncate(Self::MAX_COPIES);
        out
    }
}

impl Default for BrushParams {
    fn default() -> Self {
        BrushParams {
            radius: 0.05,
            hardness: 0.5,
            spacing: 0.1,
            flow: 1.0,
            opacity: 1.0,
            pressure_size: true,
            pressure_flow: false,
            backface_angle_deg: 90.0,
            alpha: BrushAlpha::Round,
            angle_deg: 0.0,
            aspect: 1.0,
            follow_path: false,
            size_jitter: 0.0,
            angle_jitter: 0.0,
            flow_jitter: 0.0,
            scatter: 0.0,
            symmetry: Symmetry::default(),
            alignment: Alignment::Camera,
            occlusion: false,
            size_fade_in: 0.0,
            flow_fade_in: 0.0,
            measured_fades: false,
            size_fade_out: 0.0,
            opacity_fade_out: 0.0,
            more_alphas: [None; 3],
            grain: Grain::default(),
            variation: Variation::default(),
        }
    }
}

impl BrushParams {
    /// Returns a copy with every field clamped into its valid range.
    pub fn sanitized(mut self) -> Self {
        let finite_or = |v: f32, d: f32| if v.is_finite() { v } else { d };
        let d = BrushParams::default();
        self.radius = finite_or(self.radius, d.radius).max(1e-6);
        self.hardness = finite_or(self.hardness, d.hardness).clamp(0.0, 1.0);
        self.spacing = finite_or(self.spacing, d.spacing).clamp(0.01, 10.0);
        self.flow = finite_or(self.flow, d.flow).clamp(0.0, 1.0);
        self.opacity = finite_or(self.opacity, d.opacity).clamp(0.0, 1.0);
        self.backface_angle_deg =
            finite_or(self.backface_angle_deg, d.backface_angle_deg).clamp(0.0, 180.0);
        self.angle_deg = finite_or(self.angle_deg, 0.0).rem_euclid(360.0);
        self.aspect = finite_or(self.aspect, 1.0).clamp(0.05, 1.0);
        self.size_jitter = finite_or(self.size_jitter, 0.0).clamp(0.0, 1.0);
        self.angle_jitter = finite_or(self.angle_jitter, 0.0).clamp(0.0, 1.0);
        self.flow_jitter = finite_or(self.flow_jitter, 0.0).clamp(0.0, 1.0);
        self.scatter = finite_or(self.scatter, 0.0).clamp(0.0, 4.0);
        self.size_fade_in = finite_or(self.size_fade_in, 0.0).clamp(0.0, 50.0);
        self.flow_fade_in = finite_or(self.flow_fade_in, 0.0).clamp(0.0, 50.0);
        self.size_fade_out = finite_or(self.size_fade_out, 0.0).clamp(0.0, 50.0);
        self.opacity_fade_out = finite_or(self.opacity_fade_out, 0.0).clamp(0.0, 50.0);
        self.grain.scale = finite_or(self.grain.scale, 4.0).clamp(0.05, 100.0);
        self.grain.depth = finite_or(self.grain.depth, 0.8).clamp(0.0, 1.0);
        let v = &mut self.variation;
        for amount in [
            &mut v.hue,
            &mut v.saturation,
            &mut v.lightness,
            &mut v.roughness,
            &mut v.height,
        ] {
            *amount = finite_or(*amount, 0.0).clamp(0.0, 1.0);
        }
        self.symmetry.radial = self.symmetry.radial.clamp(1, Symmetry::MAX_COPIES as u32);
        self.symmetry.axis = self.symmetry.axis.min(2);
        self.symmetry.center = self.symmetry.center.map(|c| finite_or(c, 0.0));
        self
    }

    /// The stamp shapes a dab is given one of, and how many there are; the rest repeat the
    /// first.
    pub fn shapes(&self) -> ([BrushAlpha; MAX_SHAPES], usize) {
        let mut shapes = [self.alpha; MAX_SHAPES];
        let mut n = 1;
        for shape in self.more_alphas.iter().flatten() {
            shapes[n] = *shape;
            n += 1;
        }
        (shapes, n)
    }

    /// Every alpha the brush uses: its shapes and its grain.
    pub fn alphas(&self) -> impl Iterator<Item = BrushAlpha> {
        let (shapes, n) = self.shapes();
        shapes
            .into_iter()
            .take(n)
            .chain((!self.grain.is_off()).then_some(self.grain.texture))
    }

    /// Replaces the alphas `gone` says are not there: a shape by the round one, a further shape
    /// and the grain by none.
    pub fn without_alphas(mut self, gone: impl Fn(BrushAlpha) -> bool) -> Self {
        if gone(self.alpha) {
            self.alpha = BrushAlpha::Round;
        }
        for shape in &mut self.more_alphas {
            *shape = shape.filter(|a| !gone(*a));
        }
        if gone(self.grain.texture) {
            self.grain.texture = BrushAlpha::Round;
        }
        self
    }

    /// The brush with other alphas: for each of its own ([`BrushParams::alphas`]) what `f` says.
    pub fn with_alphas(mut self, f: impl Fn(BrushAlpha) -> BrushAlpha) -> Self {
        self.alpha = f(self.alpha);
        for shape in &mut self.more_alphas {
            *shape = shape.map(&f);
        }
        self.grain.texture = f(self.grain.texture);
        self
    }

    /// Whether the end of a stroke is painted differently from the rest of it.
    pub fn tapers_out(&self) -> bool {
        self.size_fade_out > 0.0 || self.opacity_fade_out > 0.0
    }

    pub fn radius_at(&self, pressure: f32) -> f32 {
        if self.pressure_size {
            self.radius * pressure.clamp(0.05, 1.0)
        } else {
            self.radius
        }
    }

    pub fn flow_at(&self, pressure: f32) -> f32 {
        if self.pressure_flow {
            self.flow * pressure.clamp(0.0, 1.0)
        } else {
            self.flow
        }
    }
}

/// Radial falloff for normalized distance `t = d / radius`. 1 inside the hard core, smoothly
/// reaching 0 at `t = 1`.
pub fn falloff(t: f32, hardness: f32) -> f32 {
    if t >= 1.0 {
        return 0.0;
    }
    if t <= hardness {
        return 1.0;
    }
    let x = ((t - hardness) / (1.0 - hardness)).clamp(0.0, 1.0);
    1.0 - x * x * (3.0 - 2.0 * x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn falloff_is_monotonic_and_bounded() {
        for h in [0.0, 0.3, 0.99, 1.0] {
            let mut prev = 1.0;
            for i in 0..=100 {
                let f = falloff(i as f32 / 100.0, h);
                assert!((0.0..=1.0).contains(&f));
                assert!(f <= prev + 1e-6);
                prev = f;
            }
            assert_eq!(falloff(1.0, h), 0.0);
        }
    }

    #[test]
    fn variation_keeps_colours_in_range_and_leaves_the_rest() {
        let c = glam::Vec4::new(0.6, 0.08, 0.05, 1.0);
        let none = Variation::default().apply(Channel::BaseColor, c, [1.0; 5]);
        assert!((none - c).abs().max_element() < 1e-5, "{none}");
        let v = Variation {
            hue: 1.0,
            saturation: 1.0,
            lightness: 1.0,
            roughness: 0.5,
            height: 0.5,
        };
        for k in 0..=20 {
            let r = [k as f32 / 10.0 - 1.0; 5];
            let out = v.apply(Channel::BaseColor, c, r);
            assert!(
                out.min_element() >= 0.0 && out.max_element() <= 1.0,
                "{out}"
            );
        }
        // A third of the hue circle makes red green.
        let hue = Variation {
            hue: 1.0,
            ..Default::default()
        };
        let green = hue.apply(
            Channel::BaseColor,
            glam::Vec4::new(1.0, 0.0, 0.0, 1.0),
            [2.0 / 3.0, 0.0, 0.0, 0.0, 0.0],
        );
        assert!(
            (green - glam::Vec4::new(0.0, 1.0, 0.0, 1.0))
                .abs()
                .max_element()
                < 1e-4
        );
        assert_eq!(
            v.apply(Channel::Roughness, c, [0.0, 0.0, 0.0, 1.0, 0.0]).x,
            1.0
        );
        assert_eq!(
            v.apply(Channel::Height, c, [0.0, 0.0, 0.0, 0.0, -1.0]).x,
            0.6 - 0.5
        );
        assert_eq!(v.apply(Channel::Metallic, c, [1.0; 5]), c);
        assert!(v.varies(Channel::Height) && !v.varies(Channel::Metallic));
    }

    #[test]
    fn settings_that_are_off_are_not_written() {
        // Old builds of Cadmium and the frozen strokes know nothing of them.
        let json = serde_json::to_value(BrushParams::default()).expect("json");
        for name in [
            "measured_fades",
            "size_fade_out",
            "opacity_fade_out",
            "more_alphas",
            "grain",
            "variation",
        ] {
            assert!(json.get(name).is_none(), "{name}");
        }
        let on = BrushParams {
            size_fade_out: 2.0,
            more_alphas: [None, Some(BrushAlpha::Round), None],
            grain: Grain {
                texture: BrushAlpha::Builtin(crate::BuiltinAlpha::Grunge),
                ..Default::default()
            },
            ..Default::default()
        };
        let json = serde_json::to_string(&on).expect("json");
        assert_eq!(
            serde_json::from_str::<BrushParams>(&json).expect("parse"),
            on
        );
        assert_eq!(on.shapes().1, 2);
        assert_eq!(on.alphas().count(), 3);
        let without = on.without_alphas(|a| a != BrushAlpha::Round);
        assert!(without.grain.is_off());
    }

    #[test]
    fn sanitize_rejects_nan() {
        let b = BrushParams {
            radius: f32::NAN,
            flow: 7.0,
            ..Default::default()
        }
        .sanitized();
        assert_eq!(b.radius, BrushParams::default().radius);
        assert_eq!(b.flow, 1.0);
    }
}
