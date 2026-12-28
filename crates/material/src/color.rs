//! Colour transfer functions (IEC 61966-2-1 sRGB).

/// sRGB-encoded value in `[0, 1]` to linear light.
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear light to sRGB-encoded. Values above 1 are extrapolated (callers clamp when
/// quantizing).
pub fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Rounds a `[0, 1]` value to 8 bits, clamping out-of-range input.
pub fn quantize_u8(c: f32) -> u8 {
    (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Rounds a `[0, 1]` value to 16 bits, clamping out-of-range input.
pub fn quantize_u16(c: f32) -> u16 {
    (c.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn reference_values() {
        // Mid-grey 0.5 encoded corresponds to ~0.214 linear.
        assert!((srgb_to_linear(0.5) - 0.214_041).abs() < 1e-5);
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-6);
    }

    proptest! {
        #[test]
        fn transfer_round_trip(c in 0.0f32..=1.0) {
            prop_assert!((linear_to_srgb(srgb_to_linear(c)) - c).abs() < 1e-5);
        }

        #[test]
        fn transfer_is_monotonic(a in 0.0f32..=1.0, b in 0.0f32..=1.0) {
            prop_assume!(a < b);
            prop_assert!(srgb_to_linear(a) <= srgb_to_linear(b));
        }
    }
}
