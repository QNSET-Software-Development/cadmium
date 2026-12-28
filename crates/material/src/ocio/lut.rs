//! Look-up tables from files: `.cube`, `.spi1d`, `.spi3d`, and the matrices of `.spimtx`.

use glam::{DMat3, DVec3};

/// Entries a table of three dimensions has along a side, at most.
const MAX_SIDE: usize = 256;
const MAX_ENTRIES: usize = 1 << 20;

/// A curve for each colour, evenly spaced over `low` to `high`.
#[derive(Debug, Clone, PartialEq)]
pub struct Lut1 {
    pub low: DVec3,
    pub high: DVec3,
    pub values: Vec<DVec3>,
}

/// Colours on a grid over `low` to `high`, red fastest.
#[derive(Debug, Clone, PartialEq)]
pub struct Lut3 {
    pub low: DVec3,
    pub high: DVec3,
    pub side: [usize; 3],
    pub values: Vec<DVec3>,
    pub tetrahedral: bool,
}

/// What a file holds.
#[derive(Debug, Clone, PartialEq)]
pub enum LutFile {
    Curves(Lut1),
    Grid(Lut3),
    Matrix(DMat3, DVec3),
}

impl Lut1 {
    pub fn apply(&self, x: DVec3) -> DVec3 {
        let last = self.values.len() - 1;
        let one = |k: usize| {
            let t = (x[k] - self.low[k]) / (self.high[k] - self.low[k]);
            // (Not a number: as black.)
            let t = if t > 0.0 { t.min(1.0) } else { 0.0 } * last as f64;
            let i = (t as usize).min(last.saturating_sub(1));
            let (a, b) = (self.values[i][k], self.values[(i + 1).min(last)][k]);
            a + (b - a) * (t - i as f64)
        };
        DVec3::new(one(0), one(1), one(2))
    }

    /// What it was given for `y`, if it rises (or falls) all along.
    pub fn invert(&self, y: DVec3) -> DVec3 {
        let last = self.values.len() - 1;
        let one = |k: usize| {
            let at = |i: usize| self.values[i][k];
            let falls = at(last) < at(0);
            let below = |i: usize| match falls {
                true => at(i) > y[k],
                false => at(i) < y[k],
            };
            // The first entry that is not below it.
            let (mut lo, mut hi) = (0, last);
            while lo < hi {
                let m = (lo + hi) / 2;
                if below(m) { lo = m + 1 } else { hi = m }
            }
            let t = if lo == 0 {
                // (The end of a flat start.)
                let flat = (0..last).take_while(|&i| at(i + 1) == at(0)).count();
                if y[k] == at(0) { flat as f64 } else { 0.0 }
            } else {
                let (a, b) = (at(lo - 1), at(lo));
                let part = if a == b { 0.0 } else { (y[k] - a) / (b - a) };
                (lo - 1) as f64 + part.clamp(0.0, 1.0)
            };
            self.low[k] + (self.high[k] - self.low[k]) * t / last.max(1) as f64
        };
        DVec3::new(one(0), one(1), one(2))
    }
}

impl Lut3 {
    pub fn apply(&self, x: DVec3) -> DVec3 {
        let [nr, ng, nb] = self.side;
        let mut cell = [0usize; 3];
        let mut f = [0.0f64; 3];
        for k in 0..3 {
            let last = self.side[k] - 1;
            let t = (x[k] - self.low[k]) / (self.high[k] - self.low[k]);
            let t = if t > 0.0 { t.min(1.0) } else { 0.0 } * last as f64;
            cell[k] = (t as usize).min(last.saturating_sub(1));
            f[k] = t - cell[k] as f64;
        }
        let at = |d: [usize; 3]| {
            let c = |k: usize, n: usize| (cell[k] + d[k]).min(n - 1);
            self.values[(c(2, nb) * ng + c(1, ng)) * nr + c(0, nr)]
        };
        if !self.tetrahedral {
            let row = |g, b| at([0, g, b]).lerp(at([1, g, b]), f[0]);
            let plane = |b| row(0, b).lerp(row(1, b), f[1]);
            return plane(0).lerp(plane(1), f[2]);
        }
        // From black to white of the cell, along the sides in the order of how far in it is.
        let mut order = [0, 1, 2];
        order.sort_by(|&a, &b| f[b].total_cmp(&f[a]));
        let mut corner = [0; 3];
        let mut sum = at(corner);
        for k in order {
            let before = at(corner);
            corner[k] = 1;
            sum += (at(corner) - before) * f[k];
        }
        sum
    }
}

fn numbers(line: &str) -> Option<Vec<f64>> {
    let all: Option<Vec<f64>> = line.split_whitespace().map(|t| t.parse().ok()).collect();
    all.filter(|v| !v.is_empty() && v.iter().all(|x: &f64| x.is_finite()))
}

fn triple(v: &[f64]) -> Option<DVec3> {
    match v {
        [x] => Some(DVec3::splat(*x)),
        [x, y, z] => Some(DVec3::new(*x, *y, *z)),
        _ => None,
    }
}

fn cube(text: &str) -> Result<LutFile, String> {
    let (mut low, mut high) = (DVec3::ZERO, DVec3::ONE);
    let mut size: Option<(bool, usize)> = None;
    let mut values = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let wrong = || format!("line {}: \u{201c}{line}\u{201d} was not expected", i + 1);
        if let Some(v) = numbers(line) {
            values.push(triple(&v).filter(|_| v.len() == 3).ok_or_else(wrong)?);
            continue;
        }
        let (word, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let given = numbers(rest);
        let range = |g: &Option<Vec<f64>>| match g.as_deref() {
            Some([a, b]) => Some((DVec3::splat(*a), DVec3::splat(*b))),
            _ => None,
        };
        match word {
            "TITLE" => {}
            "LUT_1D_SIZE" | "LUT_3D_SIZE" => {
                let n = rest.trim().parse().ok().filter(|n| *n >= 2);
                size = Some((word == "LUT_3D_SIZE", n.ok_or_else(wrong)?));
            }
            "DOMAIN_MIN" => low = given.as_deref().and_then(triple).ok_or_else(wrong)?,
            "DOMAIN_MAX" => high = given.as_deref().and_then(triple).ok_or_else(wrong)?,
            "LUT_1D_INPUT_RANGE" | "LUT_3D_INPUT_RANGE" => {
                (low, high) = range(&given).ok_or_else(wrong)?;
            }
            _ => return Err(wrong()),
        }
    }
    let (grid, n) = size.ok_or("it does not say how large it is")?;
    grid_or_curves(grid, [n; 3], low, high, values)
}

fn grid_or_curves(
    grid: bool,
    side: [usize; 3],
    low: DVec3,
    high: DVec3,
    values: Vec<DVec3>,
) -> Result<LutFile, String> {
    let wanted = if grid {
        side[0] * side[1] * side[2]
    } else {
        side[0]
    };
    if grid && side.iter().any(|n| *n > MAX_SIDE) || !grid && side[0] > MAX_ENTRIES {
        return Err("it is too large".into());
    }
    if values.len() != wanted {
        return Err(format!("it has {} colors, not {wanted}", values.len()));
    }
    if (high - low).min_element() <= 0.0 {
        return Err("its range is empty".into());
    }
    Ok(match grid {
        true => LutFile::Grid(Lut3 {
            low,
            high,
            side,
            values,
            tetrahedral: false,
        }),
        false => LutFile::Curves(Lut1 { low, high, values }),
    })
}

fn spi1d(text: &str) -> Result<LutFile, String> {
    let (mut low, mut high) = (0.0, 1.0);
    let (mut length, mut components) = (0, 1);
    let mut lines = text.lines().map(str::trim);
    for line in lines.by_ref() {
        let mut words = line.split_whitespace();
        let word = words.next().unwrap_or_default();
        let mut number = || words.next().and_then(|w| w.parse::<f64>().ok());
        match word {
            "From" => {
                (low, high) = number()
                    .zip(number())
                    .ok_or("its \u{201c}From\u{201d} has no two numbers")?;
            }
            "Length" => length = number().unwrap_or(0.0) as usize,
            "Components" => components = number().unwrap_or(0.0) as usize,
            "{" => break,
            _ => {}
        }
    }
    let mut values = Vec::new();
    for line in lines
        .take_while(|l| !l.starts_with('}'))
        .filter(|l| !l.is_empty())
    {
        let v = numbers(line).ok_or_else(|| format!("\u{201c}{line}\u{201d} was not expected"))?;
        values.push(match (components, v.as_slice()) {
            (1, [a, ..]) => DVec3::splat(*a),
            (2, [a, b, ..]) => DVec3::new(*a, *b, 0.0),
            (3, [a, b, c, ..]) => DVec3::new(*a, *b, *c),
            _ => return Err("a line has too few numbers".into()),
        });
    }
    if length < 2 {
        return Err("it does not say how long it is".into());
    }
    let ends = (DVec3::splat(low), DVec3::splat(high));
    grid_or_curves(false, [length; 3], ends.0, ends.1, values)
}

fn spi3d(text: &str) -> Result<LutFile, String> {
    // Two lines of what it is, then its size, then `r g b  red green blue`.
    let mut lines = text
        .lines()
        .skip(2)
        .map(str::trim)
        .filter(|l| !l.is_empty());
    let size = lines.next().and_then(numbers).unwrap_or_default();
    let side = match size.as_slice() {
        [r, g, b] if size.iter().all(|n| (2.0..=MAX_SIDE as f64).contains(n)) => {
            [*r as usize, *g as usize, *b as usize]
        }
        _ => return Err("it does not say how large it is".into()),
    };
    let mut values = vec![DVec3::NAN; side[0] * side[1] * side[2]];
    for line in lines {
        let v = numbers(line).ok_or_else(|| format!("\u{201c}{line}\u{201d} was not expected"))?;
        let [r, g, b, x, y, z] = v[..] else {
            return Err(format!("\u{201c}{line}\u{201d} has no six numbers"));
        };
        let at = [r, g, b].map(|n| n as usize);
        if (0..3).any(|k| at[k] >= side[k]) {
            return Err(format!("\u{201c}{line}\u{201d} is outside of it"));
        }
        values[(at[2] * side[1] + at[1]) * side[0] + at[0]] = DVec3::new(x, y, z);
    }
    if values.iter().any(|v| v.is_nan()) {
        return Err("some of its colors are missing".into());
    }
    grid_or_curves(true, side, DVec3::ZERO, DVec3::ONE, values)
}

fn spimtx(text: &str) -> Result<LutFile, String> {
    let v = numbers(&text.replace('\n', " ")).unwrap_or_default();
    let [a, b, c, x, d, e, f, y, g, h, i, z] = v[..] else {
        return Err("it does not have twelve numbers".into());
    };
    let m = DMat3::from_cols_array(&[a, d, g, b, e, h, c, f, i]);
    // (The offsets are for whole numbers of 16 bits.)
    Ok(LutFile::Matrix(m, DVec3::new(x, y, z) / 65535.0))
}

/// Reads a file by the ending of its name.
pub fn read(name: &str, text: &str) -> Result<LutFile, String> {
    let ending = name.rsplit('.').next().unwrap_or_default();
    match ending.to_ascii_lowercase().as_str() {
        "cube" => cube(text),
        "spi1d" => spi1d(text),
        "spi3d" => spi3d(text),
        "spimtx" => spimtx(text),
        other => Err(format!(
            "tables of the type \u{201c}{other}\u{201d} cannot be read"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(n: usize, f: impl Fn(DVec3) -> DVec3) -> String {
        let mut text = format!("TITLE \"a test\"\n# comment\nLUT_3D_SIZE {n}\n");
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let v = f(DVec3::new(r as f64, g as f64, b as f64) / (n - 1) as f64);
                    text += &format!("{} {} {}\n", v.x, v.y, v.z);
                }
            }
        }
        text
    }

    #[test]
    fn grids_are_read_and_interpolated() {
        // What is linear is met exactly, by both ways of interpolating.
        let f = |c: DVec3| DVec3::new(c.y, 0.5 * c.x + 0.25 * c.z, 1.0 - c.z);
        let LutFile::Grid(mut lut) = read("a.CUBE", &grid(5, f)).expect("read") else {
            panic!("a grid");
        };
        for tetrahedral in [false, true] {
            lut.tetrahedral = tetrahedral;
            for c in [
                DVec3::new(0.1, 0.77, 0.4),
                DVec3::new(0.99, 0.0, 0.5),
                DVec3::ONE,
            ] {
                assert!((lut.apply(c) - f(c)).abs().max_element() < 1e-9);
            }
            assert_eq!(lut.apply(DVec3::new(-1.0, 9.0, f64::NAN)), f(DVec3::Y));
        }
        let spi = "SPILUT 1.0\n3 3\n2 2 2\n0 0 0 0 0 0\n0 0 1 0 0 1\n0 1 0 0 1 0\n0 1 1 0 1 1\n\
                   1 0 0 1 0 0\n1 0 1 1 0 1\n1 1 0 1 1 0\n1 1 1 1 1 1\n";
        let LutFile::Grid(same) = read("a.spi3d", spi).expect("read") else {
            panic!("a grid");
        };
        let c = DVec3::new(0.2, 0.5, 0.9);
        assert!((same.apply(c) - c).abs().max_element() < 1e-12);
    }

    #[test]
    fn curves_are_read_and_turned_round() {
        let text = "Version 1\nFrom -1.0 3.0\nLength 5\nComponents 1\n{\n 0.0\n 0.1\n 0.4\n 0.8\n 1.0\n}\n";
        let LutFile::Curves(lut) = read("a.spi1d", text).expect("read") else {
            panic!("curves");
        };
        assert!((lut.apply(DVec3::splat(0.5)).x - 0.25).abs() < 1e-12);
        assert_eq!(
            lut.apply(DVec3::new(-9.0, 9.0, 1.0)),
            DVec3::new(0.0, 1.0, 0.4)
        );
        for x in [-1.0, 0.3, 1.9, 3.0] {
            let there = lut.apply(DVec3::splat(x));
            assert!((lut.invert(there).x - x).abs() < 1e-9, "{x}");
        }
        let text = "LUT_1D_SIZE 2\nLUT_1D_INPUT_RANGE 0.0 2.0\n0 0 0\n1 2 3\n";
        let LutFile::Curves(lut) = read("a.cube", text).expect("read") else {
            panic!("curves");
        };
        assert_eq!(lut.apply(DVec3::ONE), DVec3::new(0.5, 1.0, 1.5));
    }

    #[test]
    fn broken_files_are_refused() {
        for (name, text) in [
            ("a.cube", "LUT_3D_SIZE 2\n0 0 0\n"),
            ("a.cube", "LUT_3D_SIZE 99999\n0 0 0\n"),
            ("a.cube", "0 0 0\n"),
            ("a.cube", "LUT_1D_SIZE 2\n0 0 0\n1 1\n"),
            ("a.spi1d", "Length 3\nComponents 1\n{\n0\n1\n}\n"),
            ("a.spi3d", "SPILUT\n3 3\n2 2 2\n0 0 9 0 0 0\n"),
            ("a.spi3d", "SPILUT\n3 3\n2 2 2\n0 0 0 0 0 0\n"),
            ("a.spimtx", "1 2 3"),
            ("a.csp", ""),
        ] {
            assert!(read(name, text).is_err(), "{name}: {text}");
        }
    }
}
