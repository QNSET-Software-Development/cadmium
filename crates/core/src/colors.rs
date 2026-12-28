//! Colour text as artists type it.

use cadmium_material::color;

/// `#RRGGBB` of a linear colour (sRGB-encoded, as artists expect).
pub fn hex_of(linear: [f32; 3]) -> String {
    let [r, g, b] = linear.map(|c| color::quantize_u8(color::linear_to_srgb(c)));
    format!("#{r:02X}{g:02X}{b:02X}")
}

/// Parses `#RRGGBB` / `RRGGBB` into a linear colour.
pub fn parse_hex(s: &str) -> Option<[f32; 3]> {
    let s = s.trim().trim_start_matches('#');
    if s.len() != 6 || !s.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let byte = |i: usize| u8::from_str_radix(&s[i..i + 2], 16).ok();
    Some([byte(0)?, byte(2)?, byte(4)?].map(|v| color::srgb_to_linear(v as f32 / 255.0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trips() {
        let c = parse_hex("#3A7FC2").expect("parse");
        assert_eq!(hex_of(c), "#3A7FC2");
        assert!(parse_hex("12345").is_none());
    }
}
