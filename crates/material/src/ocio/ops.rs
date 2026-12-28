//! What a configuration's transforms are made of, one simple step after another.

use super::lut::{Lut1, Lut3};
use super::{aces1, aces2};
use crate::space::{ACES_WHITE, D65, Primaries, adaptation};
use glam::{DMat3, DVec3};
use std::sync::Arc;

/// What happens to negative numbers under an exponent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Negative {
    /// They become 0.
    Clamp,
    /// As positive ones, on the other side.
    Mirror,
    /// They stay.
    Pass,
}

/// One step on a colour.
#[derive(Debug, Clone)]
pub enum Op {
    Matrix(DMat3, DVec3),
    Curves(Arc<Lut1>, bool),
    Grid(Arc<Lut3>),
    Power(DVec3, Negative),
    /// A power with a straight piece at black, as sRGB has: exponent, offset; `true`: to light.
    PowerLine(DVec3, DVec3, bool, Negative),
    /// `log_side_slope * log_base(lin_side_slope * x + lin_side_offset) + log_side_offset`, or
    /// back.
    Log(Log, bool),
    Range {
        low: Option<f64>,
        high: Option<f64>,
    },
    Saturation(f64),
    /// SMPTE ST 2084, light of 100 nits being 1; `true`: to light.
    Pq(bool),
    /// The curve of HLG; `true`: to light.
    Hlg(bool),
    /// What makes light of HLG brighter on a screen of 1000 nits.
    HlgSurround,
    AcesCct(bool),
    AcesCc(bool),
    GamutCompress,
    Aces1(aces1::Output),
    Aces2(Arc<aces2::Output>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Log {
    pub base: f64,
    pub log_slope: DVec3,
    pub log_offset: DVec3,
    pub lin_slope: DVec3,
    pub lin_offset: DVec3,
    /// Below it the curve is a straight line, of this slope (or going on as it does there).
    pub line: Option<(DVec3, Option<DVec3>)>,
}

impl Log {
    /// The straight piece: its end, slope and offset.
    fn piece(&self, k: usize) -> Option<(f64, f64, f64)> {
        let (end, slope) = self.line?;
        let at = self.lin_slope[k] * end[k] + self.lin_offset[k];
        let slope = slope.map_or(
            self.log_slope[k] * self.lin_slope[k] / (at * self.base.ln()),
            |s| s[k],
        );
        let there = self.log_slope[k] * at.log(self.base) + self.log_offset[k];
        Some((end[k], slope, there - slope * end[k]))
    }

    fn apply(&self, x: DVec3, back: bool) -> DVec3 {
        let one = |k: usize| {
            let x = x[k];
            let piece = self.piece(k);
            if back {
                if let Some((end, slope, offset)) = piece
                    && x <= slope * end + offset
                {
                    return (x - offset) / slope;
                }
                let y = self.base.powf((x - self.log_offset[k]) / self.log_slope[k]);
                return (y - self.lin_offset[k]) / self.lin_slope[k];
            }
            if let Some((end, slope, offset)) = piece
                && x <= end
            {
                return slope * x + offset;
            }
            let y = (self.lin_slope[k] * x + self.lin_offset[k]).max(f64::from(f32::MIN_POSITIVE));
            self.log_slope[k] * y.log(self.base) + self.log_offset[k]
        };
        DVec3::new(one(0), one(1), one(2))
    }
}

fn each(v: DVec3, f: impl Fn(f64) -> f64) -> DVec3 {
    DVec3::new(f(v.x), f(v.y), f(v.z))
}

/// Numbers below zero as `how` says, others by `f`.
fn signed(v: f64, how: Negative, f: impl Fn(f64) -> f64) -> f64 {
    match how {
        _ if v >= 0.0 => f(v),
        Negative::Clamp => f(0.0),
        Negative::Mirror => -f(-v),
        Negative::Pass => v,
    }
}

const PQ: [f64; 5] = [
    0.159_301_757_812_5,
    78.843_75,
    0.835_937_5,
    18.851_562_5,
    18.687_5,
];

fn pq(v: f64, back: bool) -> f64 {
    let [m1, m2, c1, c2, c3] = PQ;
    signed(v, Negative::Mirror, |v| {
        if back {
            let p = v.powf(1.0 / m2);
            100.0 * ((p - c1).max(0.0) / (c2 - c3 * p)).powf(1.0 / m1)
        } else {
            let p = (v / 100.0).powf(m1);
            ((c1 + c2 * p) / (1.0 + c3 * p)).powf(m2)
        }
    })
}

fn hlg(v: f64, back: bool) -> f64 {
    let (a, b, c) = (0.178_832_77, 0.284_668_92, 0.559_910_73);
    signed(v, Negative::Mirror, |v| match back {
        true if v <= 0.5 => v * v / 3.0,
        true => (((v - c) / a).exp() + b) / 12.0,
        false if v <= 1.0 / 12.0 => (3.0 * v).sqrt(),
        false => a * (12.0 * v - b).ln() + c,
    })
}

impl Op {
    pub fn apply(&self, x: DVec3) -> DVec3 {
        match self {
            Op::Matrix(m, offset) => *m * x + *offset,
            Op::Curves(lut, false) => lut.apply(x),
            Op::Curves(lut, true) => lut.invert(x),
            Op::Grid(lut) => lut.apply(x),
            Op::Power(p, how) => {
                let one = |k: usize| signed(x[k], *how, |v| v.powf(p[k]));
                DVec3::new(one(0), one(1), one(2))
            }
            Op::PowerLine(gamma, offset, to_light, how) => {
                let one = |k: usize| {
                    let (g, o) = (gamma[k], offset[k]);
                    // Where the straight piece ends, coded, and its slope.
                    let end = o / (g - 1.0);
                    let slope = ((end + o) / (1.0 + o)).powf(g) / end;
                    let f = |v: f64| match to_light {
                        true if v <= end => v * slope,
                        true => ((v + o) / (1.0 + o)).powf(g),
                        false if v <= end * slope => v / slope,
                        false => (1.0 + o) * v.powf(1.0 / g) - o,
                    };
                    match how {
                        Negative::Mirror => signed(x[k], *how, f),
                        // (The straight piece goes on.)
                        _ => f(x[k]),
                    }
                };
                DVec3::new(one(0), one(1), one(2))
            }
            Op::Log(log, back) => log.apply(x, *back),
            Op::Range { low, high } => each(x, |v| {
                let v = low.map_or(v, |l| if v > l { v } else { l });
                high.map_or(v, |h| v.min(h))
            }),
            Op::Saturation(s) => {
                let y = x.dot(DVec3::new(0.2126, 0.7152, 0.0722));
                DVec3::splat(y).lerp(x, *s)
            }
            Op::Pq(back) => each(x, |v| pq(v, *back)),
            Op::Hlg(back) => each(x, |v| hlg(v, *back)),
            Op::HlgSurround => {
                // (From light on a screen of 1000 nits to that of the scene: BT.2100.)
                let y = x.dot(DVec3::new(0.2627, 0.6780, 0.0593)).max(1e-10);
                x * y.powf((1.0 - 1.2) / 1.2)
            }
            Op::AcesCct(true) => each(x, |v| match v {
                v if v <= 0.155_251_141_552_511 => {
                    (v - 0.072_905_534_195_835_5) / 10.540_237_741_654_5
                }
                v => (v * 17.52 - 9.72).exp2().min(65_504.0),
            }),
            Op::AcesCct(false) => each(x, |v| match v {
                v if v <= 0.007_812_5 => 10.540_237_741_654_5 * v + 0.072_905_534_195_835_5,
                v => (v.log2() + 9.72) / 17.52,
            }),
            Op::AcesCc(true) => each(x, |v| match v {
                v if v <= (9.72 - 15.0) / 17.52 => {
                    ((v * 17.52 - 9.72).exp2() - 2f64.powi(-16)) * 2.0
                }
                v => (v * 17.52 - 9.72).exp2().min(65_504.0),
            }),
            Op::AcesCc(false) => each(x, |v| match v {
                v if v < 2f64.powi(-15) => {
                    ((2f64.powi(-16) + v.max(0.0) * 0.5).log2() + 9.72) / 17.52
                }
                v => (v.log2() + 9.72) / 17.52,
            }),
            Op::GamutCompress => aces1::compress(x),
            Op::Aces1(how) => aces1::output(x, *how),
            Op::Aces2(out) => out.apply(x),
        }
    }

    /// The step back.
    pub fn inverse(&self) -> Result<Op, String> {
        Ok(match self {
            Op::Matrix(m, offset) => {
                if m.determinant().abs() < 1e-20 {
                    return Err("a matrix has no inverse".into());
                }
                let back = m.inverse();
                Op::Matrix(back, back * -*offset)
            }
            Op::Curves(lut, back) => Op::Curves(lut.clone(), !back),
            Op::Power(p, how) => Op::Power(1.0 / *p, *how),
            Op::PowerLine(g, o, to_light, how) => Op::PowerLine(*g, *o, !to_light, *how),
            Op::Log(log, back) => Op::Log(*log, !back),
            // (What was cut off is gone: nothing more is.)
            Op::Range { .. } => Op::Range {
                low: None,
                high: None,
            },
            Op::Saturation(s) if *s != 0.0 => Op::Saturation(1.0 / s),
            Op::Pq(back) => Op::Pq(!back),
            Op::Hlg(back) => Op::Hlg(!back),
            Op::AcesCct(back) => Op::AcesCct(!back),
            Op::AcesCc(back) => Op::AcesCc(!back),
            Op::Grid(_) => return Err("a 3D table cannot be gone through backward".into()),
            _ => return Err("one of its steps cannot be gone backward".into()),
        })
    }
}

fn matrix(m: DMat3) -> Op {
    Op::Matrix(m, DVec3::ZERO)
}

/// XYZ under `white` to `p`'s light.
fn to_light(p: &Primaries, adapted: bool) -> DMat3 {
    let m = p.to_xyz().inverse();
    if adapted {
        m * adaptation(D65, p.white)
    } else {
        m
    }
}

/// The transforms OpenColorIO has names for.
pub fn builtin(style: &str) -> Result<Vec<Op>, String> {
    const SRGB: (f64, f64) = (2.4, 0.055);
    let upper = style.to_ascii_uppercase();
    let unknown = || format!("the built-in transform \u{201c}{style}\u{201d} is not known here");
    let ap1 = Primaries::AP1.to(&Primaries::AP0);
    if let Some(display) = upper.strip_prefix("DISPLAY - CIE-XYZ-D65_TO_") {
        let (name, how) = match display.strip_suffix(" - MIRROR NEGS") {
            Some(n) => (n, Negative::Mirror),
            None => (display, Negative::Clamp),
        };
        let power = |p: Primaries, adapted: bool, gamma: f64| {
            vec![
                matrix(to_light(&p, adapted)),
                Op::Power(DVec3::splat(1.0 / gamma), how),
            ]
        };
        let line = |p: Primaries, how: Negative| {
            vec![
                matrix(to_light(&p, false)),
                Op::PowerLine(DVec3::splat(SRGB.0), DVec3::splat(SRGB.1), false, how),
            ]
        };
        return Ok(match name {
            "SRGB" => line(Primaries::REC709, how),
            "DISPLAYP3" => line(Primaries::P3_D65, Negative::Mirror),
            "DISPLAYP3-HDR" => line(Primaries::P3_D65, Negative::Mirror),
            "REC.1886-REC.709" => power(Primaries::REC709, false, 2.4),
            "REC.1886-REC.2020" => power(Primaries::REC2020, false, 2.4),
            "G2.2-REC.709" => power(Primaries::REC709, false, 2.2),
            "G2.6-P3-D65" => power(Primaries::P3_D65, false, 2.6),
            "G2.6-P3-D60-BFD" => power(Primaries::P3_D60, true, 2.6),
            "G2.6-P3-DCI-BFD" => power(Primaries::P3_DCI, true, 2.6),
            "REC.2100-PQ" => vec![matrix(to_light(&Primaries::REC2020, false)), Op::Pq(false)],
            "ST2084-P3-D65" => vec![matrix(to_light(&Primaries::P3_D65, false)), Op::Pq(false)],
            "REC.2100-HLG-1000NIT" => vec![
                matrix(to_light(&Primaries::REC2020, false) * 0.1),
                Op::HlgSurround,
                Op::Hlg(false),
            ],
            _ => return Err(unknown()),
        });
    }
    if let Some(name) = upper.strip_prefix("ACES-OUTPUT - ACES2065-1_TO_CIE-XYZ-D65 - ") {
        let one = |video, limit| Ok(vec![Op::Aces1(aces1::Output { video, limit })]);
        match name {
            "SDR-VIDEO_1.0" => return one(true, None),
            "SDR-CINEMA_1.0" => return one(false, None),
            "SDR-VIDEO-REC709LIM_1.1" => return one(true, Some(Primaries::REC709)),
            "SDR-VIDEO-P3LIM_1.1" => return one(true, Some(Primaries::P3_D65)),
            "SDR-CINEMA-REC709LIM_1.1" => return one(false, Some(Primaries::REC709)),
            _ => {}
        }
        // ACES 2: `SDR-100nit-REC709_2.0`.
        let parts = name.strip_suffix("_2.0").and_then(|n| {
            let (_, rest) = n.split_once('-')?;
            let (nits, limit) = rest.split_once("NIT-")?;
            Some((nits.parse::<f64>().ok()?, limit))
        });
        let (nits, limit) = parts.ok_or_else(unknown)?;
        let limit = match limit {
            "REC709" => Primaries::REC709,
            "P3-D65" => Primaries::P3_D65,
            "REC2020" => Primaries::REC2020,
            _ => return Err(unknown()),
        };
        return Ok(vec![Op::Aces2(Arc::new(aces2::Output::new(limit, nits)))]);
    }
    let to_xyz = |p: Primaries| matrix(adaptation(ACES_WHITE, D65) * p.to_xyz());
    Ok(match upper.as_str() {
        "IDENTITY" => Vec::new(),
        "UTILITY - ACES-AP0_TO_CIE-XYZ-D65_BFD" => vec![to_xyz(Primaries::AP0)],
        "UTILITY - ACES-AP1_TO_CIE-XYZ-D65_BFD" => vec![to_xyz(Primaries::AP1)],
        "UTILITY - ACES-AP1_TO_LINEAR-REC709_BFD" => {
            vec![matrix(Primaries::AP1.to(&Primaries::REC709))]
        }
        "ACESCG_TO_ACES2065-1" => vec![matrix(ap1)],
        "ACESCCT_TO_ACES2065-1" => vec![Op::AcesCct(true), matrix(ap1)],
        "ACESCC_TO_ACES2065-1" => vec![Op::AcesCc(true), matrix(ap1)],
        "CURVE - ACESCCT-LOG_TO_LINEAR" => vec![Op::AcesCct(true)],
        "CURVE - ST-2084_TO_LINEAR" => vec![Op::Pq(true)],
        "CURVE - LINEAR_TO_ST-2084" => vec![Op::Pq(false)],
        "ACES-LMT - ACES 1.3 REFERENCE GAMUT COMPRESSION" => vec![Op::GamutCompress],
        _ => return Err(unknown()),
    })
}
