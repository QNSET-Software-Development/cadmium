//! Real lengths: how they are written, and typed.

use serde::{Deserialize, Serialize};

/// What lengths are shown in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LengthUnit {
    Millimetres,
    #[default]
    Centimetres,
    Metres,
    Inches,
    Feet,
}

impl LengthUnit {
    pub const ALL: [LengthUnit; 5] = [
        LengthUnit::Millimetres,
        LengthUnit::Centimetres,
        LengthUnit::Metres,
        LengthUnit::Inches,
        LengthUnit::Feet,
    ];

    pub fn label(self) -> &'static str {
        match self {
            LengthUnit::Millimetres => "Millimeters",
            LengthUnit::Centimetres => "Centimeters",
            LengthUnit::Metres => "Meters",
            LengthUnit::Inches => "Inches",
            LengthUnit::Feet => "Feet",
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            LengthUnit::Millimetres => "mm",
            LengthUnit::Centimetres => "cm",
            LengthUnit::Metres => "m",
            LengthUnit::Inches => "in",
            LengthUnit::Feet => "ft",
        }
    }

    /// One of it, in metres.
    pub fn metres(self) -> f64 {
        match self {
            LengthUnit::Millimetres => 0.001,
            LengthUnit::Centimetres => 0.01,
            LengthUnit::Metres => 1.0,
            LengthUnit::Inches => 0.0254,
            LengthUnit::Feet => 0.3048,
        }
    }

    /// A length in metres, written in this unit: "12.5 cm".
    pub fn write(self, metres: f64) -> String {
        format!("{} {}", number(metres / self.metres()), self.short())
    }

    /// A length as it is typed: a number in this unit, or in the one named behind it. In metres.
    pub fn read(self, text: &str) -> Option<f64> {
        let text = text.trim().to_lowercase().replace(',', ".");
        let at = text
            .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+')))
            .unwrap_or(text.len());
        let (value, unit) = text.split_at(at);
        let unit = match unit.trim() {
            "" => self,
            "\"" | "inch" | "inches" => LengthUnit::Inches,
            "'" | "foot" | "feet" => LengthUnit::Feet,
            u => LengthUnit::ALL.into_iter().find(|l| l.short() == u)?,
        };
        let metres = value.parse::<f64>().ok()? * unit.metres();
        (metres.is_finite() && metres > 0.0).then_some(metres)
    }
}

/// `v` with three digits that count, and no zeros that do not.
pub fn number(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return "0".into();
    }
    let digits = (2 - v.abs().log10().floor() as i32).clamp(0, 9) as usize;
    let text = format!("{v:.digits$}");
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_are_written_and_read() {
        let cm = LengthUnit::Centimetres;
        assert_eq!(cm.write(0.125), "12.5 cm");
        assert_eq!(cm.write(1.8), "180 cm");
        assert_eq!(LengthUnit::Metres.write(0.00125), "0.00125 m");
        assert_eq!(LengthUnit::Inches.write(0.0254), "1 in");
        assert_eq!(LengthUnit::Millimetres.write(12345.0), "12345000 mm");
        for (text, metres) in [
            ("12.5", 0.125),
            ("12,5 cm", 0.125),
            ("2m", 2.0),
            ("3 mm", 0.003),
            ("1 ft", 0.3048),
            ("2\"", 0.0508),
        ] {
            let read = cm.read(text).expect(text);
            assert!((read - metres).abs() < 1e-9, "{text}: {read}");
        }
        for text in ["", "tall", "0", "-3", "5 parsecs"] {
            assert_eq!(cm.read(text), None, "{text}");
        }
        for unit in LengthUnit::ALL {
            let back = unit.read(&unit.write(0.5)).expect("read");
            assert!((back - 0.5).abs() < 0.002, "{unit:?}");
        }
    }
}
