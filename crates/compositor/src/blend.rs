//! Layer blend modes on straight, linear channel values.

use cadmium_document::BlendMode;
use cadmium_material::Channel;
use glam::{Vec3, Vec4};

fn per_component(d: Vec3, s: Vec3, f: impl Fn(f32, f32) -> f32) -> Vec3 {
    Vec3::new(f(d.x, s.x), f(d.y, s.y), f(d.z, s.z))
}

fn lum(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

fn sat(c: Vec3) -> f32 {
    c.max_element() - c.min_element()
}

/// `c` as light as `l`, its colour kept as far as there is room for it below `top`.
fn set_lum(c: Vec3, l: f32, top: f32) -> Vec3 {
    let mut c = c + (l - lum(c));
    let low = c.min_element();
    if low < 0.0 {
        c = Vec3::splat(l) + (c - l) * (l / (l - low));
    }
    let high = c.max_element();
    if high > top {
        c = Vec3::splat(l) + (c - l) * ((top - l) / (high - l));
    }
    c
}

/// `c` with its strongest and weakest part `s` apart, the weakest at 0.
fn set_sat(c: Vec3, s: f32) -> Vec3 {
    let low = c.min_element();
    let apart = c.max_element() - low;
    if apart <= 1e-6 {
        return Vec3::ZERO;
    }
    (c - low) * (s / apart)
}

/// What `mode` makes of `s` over `d`.
fn combined(d: Vec3, s: Vec3, mode: BlendMode, channel: Channel) -> Vec3 {
    use cadmium_material::Semantics;
    let colors = channel.semantics() == Semantics::Color;
    let top = d.max_element().max(s.max_element()).max(1.0);
    let result = match mode {
        // (What is no colour has no hue to change: it stays, or takes the layer's value.)
        BlendMode::Hue | BlendMode::Saturation | BlendMode::Color if !colors => d,
        BlendMode::Luminosity if !colors => s,
        BlendMode::Hue => set_lum(set_sat(s, sat(d)), lum(d), top),
        BlendMode::Saturation => set_lum(set_sat(d, sat(s)), lum(d), top),
        BlendMode::Color => set_lum(s, lum(d), top),
        BlendMode::Luminosity => set_lum(d, lum(s), top),
        BlendMode::Normal | BlendMode::Isolated => s,
        BlendMode::Multiply => d * s,
        BlendMode::Screen => Vec3::ONE - (Vec3::ONE - d) * (Vec3::ONE - s),
        BlendMode::Overlay => per_component(d, s, |d, s| {
            if d < 0.5 {
                2.0 * d * s
            } else {
                1.0 - 2.0 * (1.0 - d) * (1.0 - s)
            }
        }),
        BlendMode::Add => d + s,
        BlendMode::Subtract => d - s,
        BlendMode::Darken => d.min(s),
        BlendMode::Lighten => d.max(s),
        BlendMode::Difference => (d - s).abs(),
    };
    // Height and normals are signed; everything else is non-negative.
    if matches!(channel, Channel::Height | Channel::Normal) {
        result
    } else {
        result.max(Vec3::ZERO)
    }
}

/// Blends `src` over `below` with `mode` at coverage `alpha` (`[0, 1]`). `below.w` is how far the
/// texel was covered before (1 in a finished stack, where it stays 1).
pub fn blend(below: Vec4, src: Vec4, mode: BlendMode, alpha: f32, channel: Channel) -> Vec4 {
    let d = below.truncate();
    let result = combined(d, src.truncate(), mode, channel);
    let alpha = alpha.clamp(0.0, 1.0);
    d.lerp(result, alpha)
        .extend(below.w + (1.0 - below.w) * alpha)
}

/// [`blend`] in a group that is put together by itself: `below.xyz` is the value of what is there as
/// far as something is, `below.w`. Where nothing is, a layer is as it is, whatever its mode.
pub fn blend_alone(below: Vec4, src: Vec4, mode: BlendMode, alpha: f32, channel: Channel) -> Vec4 {
    let (d, s) = (below.truncate(), src.truncate());
    let alpha = alpha.clamp(0.0, 1.0);
    let cover = below.w + alpha - below.w * alpha;
    if cover <= 1e-6 {
        return below;
    }
    let laid = s.lerp(combined(d, s, mode, channel), below.w);
    ((d * (below.w * (1.0 - alpha)) + laid * alpha) / cover).extend(cover)
}

/// Fades a group from `below` to `with` in one that is put together by itself.
pub fn fade_alone(below: Vec4, with: Vec4, alpha: f32) -> Vec4 {
    let cover = below.w + (with.w - below.w) * alpha;
    if cover <= 1e-6 {
        return below;
    }
    let parts = below.truncate() * (below.w * (1.0 - alpha)) + with.truncate() * (with.w * alpha);
    (parts / cover).extend(cover)
}

/// What is seen of a group that is put together by itself, over nothing but the channel's default.
pub fn seen(v: Vec4, channel: Channel) -> Vec4 {
    let nothing = channel.default_value().truncate();
    nothing.lerp(v.truncate(), v.w).extend(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hue_saturation_colour_and_luminosity_each_take_their_part() {
        let c = Channel::BaseColor;
        let (below, layer) = (Vec4::new(0.5, 0.2, 0.1, 1.0), Vec4::new(0.1, 0.3, 0.7, 1.0));
        let of = |mode| blend(below, layer, mode, 1.0, c).truncate();
        let (d, s) = (below.truncate(), layer.truncate());
        let hue = of(BlendMode::Hue);
        assert!((lum(hue) - lum(d)).abs() < 1e-5 && hue.z > hue.y && hue.y > hue.x);
        assert!((lum(of(BlendMode::Color)) - lum(d)).abs() < 1e-5);
        assert!((lum(of(BlendMode::Luminosity)) - lum(s)).abs() < 1e-5);
        let strong = of(BlendMode::Saturation);
        assert!((sat(strong) - sat(s)).abs() < 1e-5 && (lum(strong) - lum(d)).abs() < 1e-5);
        // Grey has no colour to give, and nothing leaves its range.
        let grey = Vec4::new(0.3, 0.3, 0.3, 1.0);
        let bleached = blend(below, grey, BlendMode::Saturation, 1.0, c).truncate();
        assert!(sat(bleached) < 1e-6);
        for mode in BlendMode::ALL {
            for l in [Vec4::ZERO, Vec4::ONE, Vec4::new(1.0, 0.0, 0.0, 1.0)] {
                for d in [Vec4::W, Vec4::ONE, Vec4::new(0.0, 0.0, 1.0, 1.0), below] {
                    let v = blend(d, l, mode, 1.0, c);
                    assert!(v.is_finite() && v.min_element() >= 0.0, "{mode:?}: {v}");
                }
            }
        }
        // Values that are no colours.
        let r = Channel::Roughness;
        assert_eq!(blend(v(0.2), v(0.9), BlendMode::Hue, 1.0, r).x, 0.2);
        assert_eq!(blend(v(0.2), v(0.9), BlendMode::Luminosity, 1.0, r).x, 0.9);
    }

    #[test]
    fn a_group_by_itself_holds_its_layers_and_how_far_they_reach() {
        let c = Channel::BaseColor;
        let nothing = Vec4::ZERO;
        // Over nothing every layer is as it is.
        let one = blend_alone(nothing, v(0.4), BlendMode::Multiply, 0.5, c);
        assert!((one - Vec4::new(0.4, 0.4, 0.4, 0.5)).length() < 1e-6);
        // Laid at once, as Normal, Normal layers are what they are one after the other.
        let two = blend_alone(one, v(0.9), BlendMode::Normal, 0.3, c);
        let below = v(0.1);
        let apart = blend(below, two, BlendMode::Normal, two.w, c);
        let each = blend(below, v(0.4), BlendMode::Normal, 0.5, c);
        let each = blend(each, v(0.9), BlendMode::Normal, 0.3, c);
        assert!((apart.x - each.x).abs() < 1e-6);
        // Covered all over, it is as in a stack.
        let full = v(0.6);
        for mode in BlendMode::ALL {
            let a = blend_alone(full, v(0.3), mode, 0.7, c);
            assert!(
                (a - blend(full, v(0.3), mode, 0.7, c)).length() < 1e-6,
                "{mode:?}"
            );
        }
        assert!(
            (fade_alone(nothing, v(0.8), 0.25) - Vec4::new(0.8, 0.8, 0.8, 0.25)).length() < 1e-6
        );
        assert!((seen(nothing, c) - c.default_value()).length() < 1e-6);
    }

    fn v(x: f32) -> Vec4 {
        Vec4::new(x, x, x, 1.0)
    }

    #[test]
    fn modes() {
        let c = Channel::Roughness;
        let r = |m, d, s| blend(v(d), v(s), m, 1.0, c).x;
        assert_eq!(r(BlendMode::Normal, 0.2, 0.7), 0.7);
        assert!((r(BlendMode::Multiply, 0.5, 0.5) - 0.25).abs() < 1e-6);
        assert!((r(BlendMode::Screen, 0.5, 0.5) - 0.75).abs() < 1e-6);
        assert!((r(BlendMode::Overlay, 0.25, 0.5) - 0.25).abs() < 1e-6);
        assert!((r(BlendMode::Add, 0.25, 0.5) - 0.75).abs() < 1e-6);
        assert_eq!(r(BlendMode::Subtract, 0.25, 0.5), 0.0);
        assert_eq!(r(BlendMode::Darken, 0.25, 0.5), 0.25);
        assert_eq!(r(BlendMode::Lighten, 0.25, 0.5), 0.5);
        assert!((r(BlendMode::Difference, 0.25, 0.75) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn signed_channels_keep_their_sign() {
        // A normal leaning towards -u and -v, and a height below zero, stay as they are;
        // a colour cannot go below black.
        let lean = Vec4::new(-0.6, -0.3, 0.74, 1.0);
        let flat = Vec4::new(0.0, 0.0, 1.0, 1.0);
        assert_eq!(
            blend(flat, lean, BlendMode::Normal, 1.0, Channel::Normal),
            lean
        );
        assert_eq!(
            blend(v(0.0), v(-0.5), BlendMode::Normal, 1.0, Channel::Height).x,
            -0.5
        );
        assert_eq!(
            blend(v(0.2), v(0.5), BlendMode::Subtract, 1.0, Channel::BaseColor).x,
            0.0
        );
    }

    #[test]
    fn alpha_interpolates() {
        let out = blend(v(0.0), v(1.0), BlendMode::Normal, 0.25, Channel::Roughness);
        assert!((out.x - 0.25).abs() < 1e-6);
        assert_eq!(
            blend(v(0.3), v(0.9), BlendMode::Multiply, 0.0, Channel::Roughness).x,
            0.3
        );
    }
}
