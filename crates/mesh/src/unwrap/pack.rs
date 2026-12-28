//! Packing islands into tiles: every island is a pattern of cells, laid where it fits lowest,
//! into the holes others leave as well; as large as all of them fit.

use glam::DVec2;

/// Which ways an island may be turned to fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Turns {
    None,
    /// By quarters.
    Quarters,
    /// Any way: it is first turned to where it is narrowest.
    Any,
}

/// What is packed as one: an island, or several that lie on each other.
#[derive(Debug, Clone, Default)]
pub struct Item {
    pub triangles: Vec<[DVec2; 3]>,
}

/// Where an item goes: turned by `turn` (cosine and sine), scaled, then moved. Up is up, and tile
/// `tile` is the square from its lower left corner on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Place {
    pub turn: DVec2,
    pub scale: f64,
    pub shift: DVec2,
    pub tile: u32,
}

impl Place {
    /// Where `p` goes, in widths of its tile from the lower left corner.
    pub fn of(&self, p: DVec2) -> DVec2 {
        self.turn.rotate(p) * self.scale + self.shift
    }
}

/// An item as cells: rows of bits, from below.
#[derive(Clone)]
struct Pattern {
    w: usize,
    h: usize,
    words: usize,
    bits: Vec<u64>,
}

impl Pattern {
    fn new(w: usize, h: usize) -> Self {
        let words = w.div_ceil(64);
        Pattern {
            w,
            h,
            words,
            bits: vec![0; words * h],
        }
    }

    fn get(&self, x: usize, y: usize) -> bool {
        self.bits[y * self.words + x / 64] >> (x % 64) & 1 != 0
    }

    fn set(&mut self, x: usize, y: usize) {
        self.bits[y * self.words + x / 64] |= 1 << (x % 64);
    }

    /// Turned by a quarter to the left.
    fn turned(&self) -> Pattern {
        let mut out = Pattern::new(self.h, self.w);
        for y in 0..self.h {
            for x in 0..self.w {
                if self.get(x, y) {
                    out.set(self.h - 1 - y, x);
                }
            }
        }
        out
    }

    /// The runs of cells in row `y`: from, to.
    fn runs(&self, y: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut x = 0;
        while x < self.w {
            if self.get(x, y) {
                let from = x;
                while x < self.w && self.get(x, y) {
                    x += 1;
                }
                out.push((from, x));
            } else {
                x += 1;
            }
        }
        out
    }
}

/// From which cell to which, of the runs of cells in a row.
type Runs = Vec<(usize, usize)>;

/// Where an item was laid: its quarter turns, the tile, the cell of its lower left corner, and the
/// size and base of its pattern ([`Drawn`]).
type Laid = (u8, usize, (usize, usize), DVec2, DVec2);

/// The items drawn on cells of one size, in the ways they may lie.
struct Drawn {
    /// Quarter turns, the pattern, and its runs by row.
    ways: Vec<(u8, Pattern, Vec<Runs>)>,
    /// The first pattern's size, and where its lower left corner is in scaled lengths.
    size: DVec2,
    base: DVec2,
}

/// An item with the sides that border it, for drawing.
struct Shape {
    triangles: Vec<[DVec2; 3]>,
    rim: Vec<[DVec2; 2]>,
    lo: DVec2,
    hi: DVec2,
    area: f64,
}

impl Shape {
    fn new(item: &Item, turn: DVec2) -> Shape {
        let triangles: Vec<[DVec2; 3]> = item
            .triangles
            .iter()
            .map(|t| t.map(|p| turn.rotate(p)))
            .collect();
        // A side only one triangle has is part of the rim.
        let mut sides: Vec<([u64; 4], [DVec2; 2])> = triangles
            .iter()
            .flat_map(|t| {
                (0..3).map(|k| {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    let (p, q) = if (a.x, a.y) <= (b.x, b.y) {
                        (a, b)
                    } else {
                        (b, a)
                    };
                    let bits = [p.x, p.y, q.x, q.y].map(|v| (v + 0.0).to_bits());
                    (bits, [a, b])
                })
            })
            .collect();
        sides.sort_unstable_by_key(|s| s.0);
        let rim = sides
            .chunk_by(|a, b| a.0 == b.0)
            .filter(|s| s.len() == 1)
            .map(|s| s[0].1)
            .collect();
        let (mut lo, mut hi) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
        for p in triangles.iter().flatten() {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        let area = triangles
            .iter()
            .map(|[a, b, c]| 0.5 * (*b - *a).perp_dot(*c - *a).abs())
            .sum();
        Shape {
            triangles,
            rim,
            lo,
            hi,
            area,
        }
    }

    /// Drawn with `scale` cells to a length, everything nearer than `gap` cells with it.
    fn draw(&self, scale: f64, gap: f64, quarters: bool) -> Drawn {
        let pad = gap.ceil() + 1.0;
        let base = self.lo * scale - DVec2::splat(pad);
        let size = ((self.hi - self.lo) * scale + DVec2::splat(2.0 * pad)).ceil();
        let (w, h) = (size.x as usize, size.y as usize);
        let mut pattern = Pattern::new(w.max(1), h.max(1));
        for t in &self.triangles {
            let t = t.map(|p| p * scale - base);
            let lo = t[0].min(t[1]).min(t[2]);
            let hi = t[0].max(t[1]).max(t[2]);
            if (hi - lo).max_element() < 1.0 {
                // (Smaller than a cell: the one it is in.)
                let m = (t[0] + t[1] + t[2]) / 3.0;
                pattern.set((m.x as usize).min(w - 1), (m.y as usize).min(h - 1));
                continue;
            }
            let turn = (t[1] - t[0]).perp_dot(t[2] - t[0]).signum();
            for y in lo.y.floor() as usize..=(hi.y.floor() as usize).min(h - 1) {
                // Where the row's middle crosses the triangle.
                let v = y as f64 + 0.5;
                let (mut from, mut to) = (lo.x, hi.x);
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    let d = (b - a) * turn;
                    // Inside: cross(d, p - a) >= 0.
                    let c = d.x * (v - a.y) + d.y * a.x;
                    if d.y > 0.0 {
                        to = to.min(c / d.y);
                    } else if d.y < 0.0 {
                        from = from.max(c / d.y);
                    } else if d.x * (v - a.y) < 0.0 {
                        to = f64::NEG_INFINITY;
                    }
                }
                if from <= to {
                    let last = (to.floor() as usize).min(w - 1);
                    for x in from.max(0.0).floor() as usize..=last {
                        pattern.set(x, y);
                    }
                }
            }
        }
        // The rim, as wide as the gap: a cell any of which is within it.
        let reach = gap + std::f64::consts::FRAC_1_SQRT_2;
        for [a, b] in &self.rim {
            let (a, b) = (*a * scale - base, *b * scale - base);
            let along = b - a;
            let long = along.length_squared().max(1e-300);
            let (y0, y1) = (a.y.min(b.y) - reach, a.y.max(b.y) + reach);
            for y in y0.floor().max(0.0) as usize..=(y1.floor().max(0.0) as usize).min(h - 1) {
                let v = y as f64 + 0.5;
                // The part of the side near this row bounds which cells are looked at.
                let (mut s0, mut s1) = (0.0f64, 1.0f64);
                if along.y.abs() > 1e-12 {
                    let p = (v - reach - a.y) / along.y;
                    let q = (v + reach - a.y) / along.y;
                    s0 = s0.max(p.min(q));
                    s1 = s1.min(p.max(q));
                }
                if s0 > s1 {
                    continue;
                }
                let (p, q) = (a.x + along.x * s0, a.x + along.x * s1);
                let x0 = (p.min(q) - reach).floor().max(0.0) as usize;
                let x1 = ((p.max(q) + reach).floor().max(0.0) as usize).min(w - 1);
                for x in x0..=x1 {
                    let c = DVec2::new(x as f64 + 0.5, v);
                    let s = ((c - a).dot(along) / long).clamp(0.0, 1.0);
                    if (a + along * s - c).length_squared() <= reach * reach {
                        pattern.set(x, y);
                    }
                }
            }
        }
        let mut ways = vec![(0u8, pattern)];
        if quarters {
            for k in 1..4 {
                let next = ways[k - 1].1.turned();
                ways.push((k as u8, next));
            }
        }
        Drawn {
            ways: ways
                .into_iter()
                .map(|(k, p)| {
                    let runs = (0..p.h).map(|y| p.runs(y)).collect();
                    (k, p, runs)
                })
                .collect(),
            size: DVec2::new(w as f64, h as f64),
            base,
        }
    }
}

/// The turn after which `item` has the smallest rectangle around it.
fn narrowest(item: &Item) -> DVec2 {
    let mut points: Vec<DVec2> = item.triangles.iter().flatten().copied().collect();
    let hull = hull(&mut points);
    let mut best = (f64::MAX, DVec2::X);
    for i in 0..hull.len() {
        let d = hull[(i + 1) % hull.len()] - hull[i];
        let Some(d) = d.try_normalize() else { continue };
        // Turned so that this side lies along the bottom.
        let turn = DVec2::new(d.x, -d.y);
        let (mut lo, mut hi) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
        for p in &hull {
            let p = turn.rotate(*p);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let size = hi - lo;
        let area = size.x * size.y;
        if area < best.0 * (1.0 - 1e-9) {
            // (Lying, not standing: shelves fill better.)
            let lying = if size.y > size.x {
                DVec2::new(-turn.y, turn.x)
            } else {
                turn
            };
            best = (area, lying);
        }
    }
    best.1
}

/// The points around all others, counter-clockwise.
fn hull(points: &mut Vec<DVec2>) -> Vec<DVec2> {
    points.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    points.dedup();
    if points.len() < 3 {
        return points.clone();
    }
    let mut out: Vec<DVec2> = Vec::new();
    for pass in 0..2 {
        let start = out.len();
        let mut add = |p: DVec2| {
            while out.len() >= start + 2 {
                let (a, b) = (out[out.len() - 2], out[out.len() - 1]);
                if (b - a).perp_dot(p - a) <= 0.0 {
                    out.pop();
                } else {
                    break;
                }
            }
            out.push(p);
        };
        if pass == 0 {
            points.iter().copied().for_each(&mut add);
        } else {
            points.iter().rev().copied().for_each(&mut add);
        }
        out.pop();
    }
    out
}

/// One tile being filled, of `n` cells across and `m` up.
struct Tile {
    n: usize,
    m: usize,
    words: usize,
    bits: Vec<u64>,
    /// No row below this one has room left.
    floor: usize,
}

impl Tile {
    fn new((n, m): (usize, usize)) -> Tile {
        let words = n.div_ceil(64);
        Tile {
            n,
            m,
            words,
            bits: vec![0; words * m],
            floor: 0,
        }
    }

    /// The lowest place (then the leftmost) where the pattern lies on nothing, lower than `below`
    /// (its upper edge).
    fn room(
        &self,
        p: &Pattern,
        runs: &[Vec<(usize, usize)>],
        below: usize,
        taken: &mut Vec<u64>,
    ) -> Option<(usize, usize)> {
        if p.w > self.n || p.h > self.m {
            return None;
        }
        let last = (self.m - p.h).min(below.saturating_sub(p.h + 1));
        if below <= p.h {
            return None;
        }
        // Cells a left edge cannot be at: beyond the last that fits, and wherever a run would
        // meet something.
        let width = self.n - p.w + 1;
        let words = width.div_ceil(64);
        for y in self.floor..=last {
            taken.clear();
            taken.resize(words, 0);
            if !width.is_multiple_of(64) {
                taken[words - 1] = !0 << (width % 64);
            }
            // (The rows in the order of a coarse comb: what is in the way shows early.)
            let rows = runs.len();
            let step = (rows / 7).max(1);
            let mut full = false;
            'rows: for from in 0..step {
                for r in (from..rows).step_by(step) {
                    let row = &self.bits[(y + r) * self.words..(y + r + 1) * self.words];
                    if row.iter().all(|w| *w == 0) {
                        continue;
                    }
                    for &(a, b) in &runs[r] {
                        shifted_down(row, a, b, taken);
                    }
                    if taken.iter().all(|w| *w == !0) {
                        full = true;
                        break 'rows;
                    }
                }
            }
            if full {
                continue;
            }
            for (k, w) in taken.iter().enumerate() {
                if *w != !0 {
                    return Some((64 * k + w.trailing_ones() as usize, y));
                }
            }
        }
        None
    }

    fn lay(&mut self, runs: &[Vec<(usize, usize)>], (x, y): (usize, usize)) {
        for (r, runs) in runs.iter().enumerate() {
            let row = &mut self.bits[(y + r) * self.words..(y + r + 1) * self.words];
            for &(a, b) in runs {
                for c in x + a..x + b {
                    row[c / 64] |= 1 << (c % 64);
                }
            }
        }
        while self.floor < self.m {
            let row = &self.bits[self.floor * self.words..(self.floor + 1) * self.words];
            let count: usize = row.iter().map(|w| w.count_ones() as usize).sum();
            // (A crack of a cell or two is no room.)
            if count + 2 < self.n {
                break;
            }
            self.floor += 1;
        }
    }
}

/// Marks in `out` every `x` for which one of the cells `x + a .. x + b` of `row` is taken.
fn shifted_down(row: &[u64], a: usize, b: usize, out: &mut [u64]) {
    let word = |row: &[u64], shift: usize, i: usize| {
        let (k, s) = (i + shift / 64, shift % 64);
        let low = row.get(k).copied().unwrap_or(0) >> s;
        if s == 0 {
            low
        } else {
            low | (row.get(k + 1).copied().unwrap_or(0) << (64 - s))
        }
    };
    // Spread by doubling: after a step, bit x says something of the next `len` cells.
    let mut spread = row.to_vec();
    let mut len = 1;
    while 2 * len <= b - a {
        for i in 0..spread.len() {
            // (Forwards: word i only reads words from i on, which are not spread yet but for i.)
            let w = word(&spread, len, i);
            spread[i] |= w;
        }
        len *= 2;
    }
    for (i, o) in out.iter_mut().enumerate() {
        *o |= word(&spread, a, i) | word(&spread, b - len, i);
    }
}

/// Packs at `scale` cells to a length into `tiles` tiles of `n` (across, up) cells. `None`: not all
/// fit.
fn fits(
    shapes: &[Shape],
    order: &[usize],
    scale: f64,
    n: (usize, usize),
    gap: f64,
    tiles: usize,
    quarters: bool,
) -> Option<Vec<Laid>> {
    // Too large at first sight?
    let cells: f64 = shapes.iter().map(|s| s.area).sum::<f64>() * scale * scale;
    if cells > (n.0 * n.1 * tiles) as f64 {
        return None;
    }
    let mut filled: Vec<Tile> = Vec::new();
    let mut out = vec![(0u8, 0usize, (0usize, 0usize), DVec2::ZERO, DVec2::ZERO); shapes.len()];
    let mut taken = Vec::new();
    for &i in order {
        let drawn = shapes[i].draw(scale, gap, quarters);
        let mut placed = None;
        for k in 0..tiles {
            if k == filled.len() {
                filled.push(Tile::new(n));
            }
            let mut best: Option<(usize, usize, usize, (usize, usize))> = None;
            for (w, (_, p, runs)) in drawn.ways.iter().enumerate() {
                let below = best.map_or(n.1 + 1, |b| b.0);
                if let Some(at) = filled[k].room(p, runs, below, &mut taken) {
                    let top = at.1 + p.h;
                    if best.is_none_or(|b| (top, at.0) < (b.0, b.1)) {
                        best = Some((top, at.0, w, at));
                    }
                }
            }
            if let Some((_, _, w, at)) = best {
                filled[k].lay(&drawn.ways[w].2, at);
                placed = Some((drawn.ways[w].0, k, at, drawn.size, drawn.base));
                break;
            }
        }
        out[i] = placed?;
    }
    Some(out)
}

/// Packs `items` into `tiles` tiles `shape` times as high as they are wide, `margin` apart (a share
/// of a tile's width), all of them scaled alike and as large as they fit. `told` hears how far it is, about, and says whether to go on.
pub fn pack(
    items: &[Item],
    turns: Turns,
    margin: f64,
    tiles: u32,
    shape: f64,
    told: &(dyn Fn(f32) -> bool + Sync),
) -> Option<Vec<Place>> {
    // (How many sizes have to be tried shows only at the end: each takes a part of what is left.)
    let tried = std::cell::Cell::new(0);
    let going = || told(1.0 - 0.88f32.powi(tried.get()));
    let tiles = tiles.max(1) as usize;
    let first: Vec<DVec2> = items
        .iter()
        .map(|i| match turns {
            Turns::Any => narrowest(i),
            _ => DVec2::X,
        })
        .collect();
    let shapes: Vec<Shape> = items
        .iter()
        .zip(&first)
        .map(|(i, turn)| Shape::new(i, *turn))
        .collect();
    let quarters = turns != Turns::None;
    let extent = shapes
        .iter()
        .map(|s| (s.hi - s.lo).max_element())
        .fold(0.0, f64::max);
    let area: f64 = shapes.iter().map(|s| s.area).sum();
    if extent <= 0.0 || extent.is_nan() {
        // (Nothing has a size: everything in one place.)
        let place = |turn: &DVec2| Place {
            turn: *turn,
            scale: 0.0,
            shift: DVec2::new(0.5, 0.5 * shape),
            tile: 0,
        };
        return Some(first.iter().map(place).collect());
    }
    // The longest first; of those as long, the larger.
    let mut order: Vec<usize> = (0..shapes.len()).collect();
    let long = |i: usize| {
        let d = shapes[i].hi - shapes[i].lo;
        d.max_element() + 0.4 * d.min_element()
    };
    order.sort_by(|&a, &b| {
        long(b)
            .total_cmp(&long(a))
            .then(shapes[b].area.total_cmp(&shapes[a].area))
            .then(a.cmp(&b))
    });
    // First on coarse cells, to find about how large; then on fine ones.
    let fine = ((2.0 / margin.max(1e-6)).ceil() as usize).clamp(512, 1024);
    let coarse = 256usize;
    // (So many along the longer side.)
    let across = |n: usize| ((n as f64 / shape.max(1.0)).round() as usize).max(8);
    let try_at = |scale: f64, n: usize| {
        if !going() {
            return None;
        }
        // (`scale` in tiles to a length.)
        tried.set(tried.get() + 1);
        let n = across(n);
        let gap = (0.5 * margin * n as f64).max(0.25);
        let up = ((n as f64 * shape) as usize).max(1);
        let scale = scale * n as f64;
        fits(&shapes, &order, scale, (n, up), gap, tiles, quarters)
    };
    let mut high = (tiles as f64 * shape / area.max(1e-300))
        .sqrt()
        .min(shape.max(1.0) / extent * 1.0001);
    let mut low = high * 0.5;
    while try_at(low, coarse).is_none() {
        if !going() || low < high * 1e-4 {
            return None;
        }
        high = low;
        low *= 0.6;
    }
    while high > low * 1.02 {
        let middle = 0.5 * (low + high);
        if try_at(middle, coarse).is_some() {
            low = middle;
        } else {
            high = middle;
        }
        if !going() {
            return None;
        }
    }
    // Fine cells waste less: a little larger may fit now.
    let mut scale = low * 1.08;
    let found = loop {
        if let Some(found) = try_at(scale, fine) {
            break found;
        }
        if !going() || scale < low * 0.2 {
            return None;
        }
        scale *= 0.985;
    };
    let n = across(fine) as f64;
    let quarter = [DVec2::X, DVec2::Y, DVec2::NEG_X, DVec2::NEG_Y];
    Some(
        found
            .into_iter()
            .zip(&first)
            .map(|((k, tile, (x, y), size, base), first)| {
                // In the pattern a point is at p * scale - base, then turned with it.
                let own = -base;
                let turned = match k {
                    0 => own,
                    1 => DVec2::new(size.y - own.y, own.x),
                    2 => size - own,
                    _ => DVec2::new(own.y, size.x - own.x),
                };
                Place {
                    turn: quarter[k as usize].rotate(*first),
                    scale,
                    shift: (DVec2::new(x as f64, y as f64) + turned) / n,
                    tile: tile as u32,
                }
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rectangle(w: f64, h: f64, turn: f64) -> Item {
        let r = DVec2::from_angle(turn);
        let c = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)].map(|(x, y)| r.rotate(DVec2::new(x, y)));
        Item {
            triangles: vec![[c[0], c[1], c[2]], [c[0], c[2], c[3]]],
        }
    }

    /// Cells of a fine grid that are covered, by how many items (with `grow` around them).
    fn cover(items: &[Item], places: &[Place], tile: u32, n: usize) -> Vec<u8> {
        let mut out = vec![0u8; n * n];
        for (item, place) in items.iter().zip(places) {
            if place.tile != tile {
                continue;
            }
            let mut own = vec![false; n * n];
            for t in &item.triangles {
                let t = t.map(|p| {
                    let p = place.of(p);
                    assert!(
                        (0.0..=1.0).contains(&p.x) && (0.0..=1.0).contains(&p.y),
                        "{p}"
                    );
                    (p * n as f64).as_vec2()
                });
                crate::uv_raster::rasterize(t, n as u32, n as u32, |x, y, _| {
                    own[y as usize * n + x as usize] = true;
                });
            }
            own.iter()
                .zip(&mut out)
                .for_each(|(o, c)| *c += u8::from(*o));
        }
        out
    }

    #[test]
    fn items_fill_the_tile_apart_from_each_other() {
        let items: Vec<Item> = (0..60)
            .map(|i| {
                let (w, h) = (1.0 + (i * 7 % 5) as f64, 0.4 + (i * 3 % 4) as f64 * 0.7);
                rectangle(w, h, i as f64)
            })
            .collect();
        let margin = 4.0 / 1024.0;
        let places = pack(&items, Turns::Any, margin, 1, 1.0, &|_| true).expect("packed");
        let n = 1024;
        let c = cover(&items, &places, 0, n);
        assert!(c.iter().all(|c| *c <= 1), "nothing overlaps");
        let filled = c.iter().filter(|c| **c > 0).count() as f64 / (n * n) as f64;
        assert!(filled > 0.78, "{filled}");
        // Apart: around every covered cell, for three cells, there is nobody else.
        let mut owner = vec![usize::MAX; n * n];
        for (k, item) in items.iter().enumerate() {
            let one = cover(std::slice::from_ref(item), &places[k..=k], 0, n);
            one.iter()
                .zip(&mut owner)
                .filter(|(c, _)| **c > 0)
                .for_each(|(_, o)| *o = k);
        }
        for y in 0..n - 3 {
            for x in 0..n - 3 {
                let o = owner[y * n + x];
                if o == usize::MAX {
                    continue;
                }
                for (dx, dy) in [(3, 0), (0, 3), (2, 2)] {
                    let p = owner[(y + dy) * n + x + dx];
                    assert!(p == o || p == usize::MAX, "{o} and {p} touch at {x}, {y}");
                }
            }
        }
        assert!(places.iter().all(|p| p.scale == places[0].scale));
    }

    #[test]
    fn small_items_go_into_holes_and_turns_are_as_asked() {
        // A frame with a hole, and what fits into it.
        let mut frame = Item::default();
        for (x, y, w, h) in [
            (0.0, 0.0, 10.0, 1.0),
            (0.0, 9.0, 10.0, 1.0),
            (0.0, 1.0, 1.0, 8.0),
            (9.0, 1.0, 1.0, 8.0),
        ] {
            let mut part = rectangle(w, h, 0.0);
            part.triangles
                .iter_mut()
                .flatten()
                .for_each(|p| *p += DVec2::new(x, y));
            frame.triangles.extend(part.triangles);
        }
        let items = [frame, rectangle(7.0, 3.0, 0.0), rectangle(7.0, 4.0, 0.0)];
        let places = pack(&items, Turns::None, 0.01, 1, 1.0, &|_| true).expect("packed");
        assert!(places[0].scale > 0.09, "{}", places[0].scale);
        assert!(places.iter().all(|p| p.turn == DVec2::X));
        assert!(cover(&items, &places, 0, 512).iter().all(|c| *c <= 1));
        // Over several tiles they are larger.
        let many: Vec<Item> = (0..8).map(|_| rectangle(1.0, 1.0, 0.0)).collect();
        let one = pack(&many, Turns::Quarters, 0.01, 1, 1.0, &|_| true).expect("packed");
        let two = pack(&many, Turns::Quarters, 0.01, 2, 1.0, &|_| true).expect("packed");
        assert!(two[0].scale > 1.25 * one[0].scale);
        assert!(two.iter().any(|p| p.tile == 1) && two.iter().all(|p| p.tile < 2));
        // On a tile twice as wide as high two squares lie side by side, on one twice as high above
        // each other, and none of them over its edge.
        let two: Vec<Item> = (0..2).map(|_| rectangle(1.0, 1.0, 0.0)).collect();
        for shape in [0.5, 2.0] {
            let p = pack(&two, Turns::Quarters, 0.01, 1, shape, &|_| true).expect("packed");
            assert!(p[0].scale > 0.95 * shape.min(1.0), "{}", p[0].scale);
            for p in &p {
                let corners = [DVec2::ZERO, DVec2::ONE].map(|c| p.of(c));
                assert!(corners.iter().all(|c| c.min_element() >= 0.0));
                assert!(corners.iter().all(|c| c.x <= 1.0 && c.y <= shape));
            }
        }
        // And told to stop, it stops.
        assert!(pack(&many, Turns::Any, 0.01, 1, 1.0, &|_| false).is_none());
    }
}
