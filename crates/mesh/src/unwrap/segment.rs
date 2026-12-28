//! Cutting the surface into islands: along hard edges first, then wherever a piece cannot be laid
//! flat well enough: a tube is slit, anything else is parted in two along a short line.

use super::flatten::{Fault, Flat, Piece, Scratch, flatten};
use super::topology::{NONE, Topology, side};
use glam::DVec3;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Condvar, Mutex};

/// How islands are cut and laid flat.
#[derive(Debug, Clone, Copy)]
pub struct Rules {
    /// Sides that bend at least this much are seams (radians; above pi: none).
    pub crease: f32,
    /// So are sides along which the shading breaks.
    pub breaks: bool,
    /// The most an island may be stretched (0.2: lengths off by a fifth).
    pub stretch: f64,
    /// 1: islands keep their lengths as well as they can; 0: only their angles.
    pub areas: f64,
    /// A piece with less surface than this is a few texels: it may be stretched more before it is
    /// cut again ([`Rules::most`]).
    pub small: f64,
}

impl Rules {
    /// The most `triangles` may be stretched.
    fn most(&self, surface: &Topology, triangles: &[u32]) -> f64 {
        let area: f64 = triangles.iter().map(|&t| surface.areas[t as usize]).sum();
        if area < self.small {
            self.stretch.max(1.5)
        } else {
            self.stretch
        }
    }
}

/// An island: its triangles, and where their corners lie flat.
#[derive(Debug, Clone)]
pub struct Island {
    pub piece: Piece,
    pub flat: Flat,
}

/// Seams between triangles that are one piece otherwise: a bit for each side.
struct Cuts(Vec<AtomicU8>);

impl Cuts {
    fn has(&self, t: u32, k: usize) -> bool {
        self.0[t as usize].load(Ordering::Relaxed) & (1 << k) != 0
    }

    fn set(&self, t: u32, k: usize, on: bool) {
        let bit = 1u8 << k;
        if on {
            self.0[t as usize].fetch_or(bit, Ordering::Relaxed);
        } else {
            self.0[t as usize].fetch_and(!bit, Ordering::Relaxed);
        }
    }
}

/// Says how far it is (0 to 1); returns whether to go on.
pub type Told<'a> = &'a (dyn Fn(f32) -> bool + Sync);

/// The parts of `all` that hang together across sides `joined` says yes to.
pub fn parts(
    surface: &Topology,
    all: &[u32],
    joined: impl Fn(u32, usize) -> bool,
) -> Vec<Vec<u32>> {
    let mut within = vec![false; surface.len()];
    all.iter().for_each(|&t| within[t as usize] = true);
    let mut out = Vec::new();
    let mut open = Vec::new();
    for &t in all {
        if !std::mem::replace(&mut within[t as usize], false) {
            continue;
        }
        let mut part = vec![t];
        open.push(t);
        while let Some(t) = open.pop() {
            for k in 0..3 {
                let s = surface.beside[t as usize][k];
                if s != NONE && within[s as usize] && joined(t, k) {
                    within[s as usize] = false;
                    part.push(s);
                    open.push(s);
                }
            }
        }
        part.sort_unstable();
        out.push(part);
    }
    out
}

/// Cuts `all` into islands. `None` when it was told to stop.
pub fn islands(
    surface: &Topology,
    all: &[u32],
    rules: &Rules,
    told: Told<'_>,
) -> Option<Vec<Island>> {
    let seam = |t: u32, k: usize| {
        let bend = surface.bends[t as usize][k];
        // (A break in the shading where the surface goes straight on is a seam of the file's.)
        surface.marked[t as usize][k]
            || bend >= rules.crease
            || (rules.breaks && surface.broken[t as usize][k] && bend > 10f32.to_radians())
    };
    let first = parts(surface, all, |t, k| !seam(t, k));
    let cuts = Cuts((0..surface.len()).map(|_| AtomicU8::new(0)).collect());
    let found = laid_flat(surface, first, &cuts, rules, true, told)?;
    joined_again(surface, found, &cuts, &seam, rules, told)
}

/// Lays islands flat that are cut already; those that cannot be are cut further.
pub fn flattened(
    surface: &Topology,
    given: Vec<Vec<u32>>,
    rules: &Rules,
    told: Told<'_>,
) -> Option<Vec<Island>> {
    let cuts = Cuts((0..surface.len()).map(|_| AtomicU8::new(0)).collect());
    // (Seams that were marked by hand divide them, too.)
    let given = given
        .iter()
        .flat_map(|g| parts(surface, g, |t, k| !surface.marked[t as usize][k]))
        .collect();
    laid_flat(surface, given, &cuts, rules, true, told)
}

/// What becomes of a piece that is looked at.
enum Outcome {
    Flat(Box<Island>),
    Cut(Vec<Vec<u32>>),
}

fn laid_flat(
    surface: &Topology,
    first: Vec<Vec<u32>>,
    cuts: &Cuts,
    rules: &Rules,
    slit: bool,
    told: Told<'_>,
) -> Option<Vec<Island>> {
    let total: usize = first.iter().map(Vec::len).sum::<usize>().max(1);
    struct Work {
        open: Vec<Vec<u32>>,
        busy: usize,
        done: Vec<Island>,
        triangles: usize,
        stopped: bool,
    }
    let work = Mutex::new(Work {
        open: first,
        busy: 0,
        done: Vec::new(),
        triangles: 0,
        stopped: false,
    });
    let bell = Condvar::new();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut scratch = Scratch::new(surface);
                loop {
                    let piece = {
                        let mut w = work.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if w.stopped {
                                return;
                            }
                            // The largest first: what is left at the end is little.
                            let k = (0..w.open.len()).max_by_key(|&i| w.open[i].len());
                            if let Some(k) = k {
                                w.busy += 1;
                                break w.open.swap_remove(k);
                            }
                            if w.busy == 0 {
                                bell.notify_all();
                                return;
                            }
                            w = bell.wait(w).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let outcome = looked_at(surface, piece, cuts, rules, slit, &mut scratch);
                    let mut w = work.lock().unwrap_or_else(|e| e.into_inner());
                    w.busy -= 1;
                    match outcome {
                        Outcome::Flat(island) => {
                            w.triangles += island.piece.triangles.len();
                            w.done.push(*island);
                        }
                        Outcome::Cut(parts) => w.open.extend(parts),
                    }
                    if !told(w.triangles as f32 / total as f32) {
                        w.stopped = true;
                    }
                    bell.notify_all();
                }
            });
        }
    });
    let work = work.into_inner().unwrap_or_else(|e| e.into_inner());
    if work.stopped {
        return None;
    }
    // (Whichever thread was first: the same model gives the same islands.)
    let mut done = work.done;
    done.sort_unstable_by_key(|i| i.piece.triangles.first().copied());
    Some(done)
}

/// Pieces above this many triangles are parted before they are solved, unless they are nearly
/// flat.
const LARGE: usize = 150_000;

fn looked_at(
    surface: &Topology,
    triangles: Vec<u32>,
    cuts: &Cuts,
    rules: &Rules,
    slit: bool,
    scratch: &mut Scratch,
) -> Outcome {
    let last = triangles.len() <= 1;
    if triangles.len() > LARGE && bent(surface, &triangles) > 1.2 {
        return Outcome::Cut(parted(surface, &triangles, cuts));
    }
    let mut slits = 0;
    loop {
        let cut = |t: u32, k: usize| cuts.has(t, k) || surface.marked[t as usize][k];
        let piece = Piece::new(surface, triangles.clone(), cut, scratch);
        // A closed surface has to be opened.
        let fault = if piece.rings.is_empty() && !last {
            Fault::Folds
        } else {
            let most = rules.most(surface, &triangles);
            match flatten(surface, &piece, rules.areas, most) {
                Ok(flat) => return Outcome::Flat(Box::new(Island { piece, flat })),
                Err(fault) => fault,
            }
        };
        if last {
            // A triangle by itself always lies flat; one that is hardly one lies in a point.
            let at = vec![glam::DVec2::ZERO; piece.places.len()];
            let flat = Flat {
                at,
                ..Default::default()
            };
            return Outcome::Flat(Box::new(Island { piece, flat }));
        }
        // A tube: slit from end to end.
        let hopeless = matches!(fault, Fault::Stretched(s) if s > 20.0) && slits > 0;
        if slit
            && piece.rings.len() >= 2
            && slits < 6
            && !hopeless
            && slit_open(surface, &piece, cuts)
        {
            slits += 1;
            continue;
        }
        return Outcome::Cut(parted(surface, &triangles, cuts));
    }
}

/// The largest angle between a triangle's normal and the average one, but for a hundredth of the
/// area (radians).
fn bent(surface: &Topology, triangles: &[u32]) -> f64 {
    let (normal, area) = facing(surface, triangles);
    let Some(normal) = normal.try_normalize() else {
        return std::f64::consts::PI;
    };
    let mut all: Vec<(f64, f64)> = triangles
        .iter()
        .map(|&t| {
            (
                surface.normals[t as usize].dot(normal),
                surface.areas[t as usize],
            )
        })
        .filter(|(_, a)| *a > 0.0)
        .collect();
    all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut seen = 0.0;
    all.iter()
        .find(|(_, a)| {
            seen += a;
            seen > 0.01 * area
        })
        .map_or(0.0, |(d, _)| d.clamp(-1.0, 1.0).acos())
}

fn facing(surface: &Topology, triangles: &[u32]) -> (DVec3, f64) {
    triangles.iter().fold((DVec3::ZERO, 0.0), |(n, a), &t| {
        let area = surface.areas[t as usize];
        (n + surface.normals[t as usize] * area, a + area)
    })
}

/// Marks a seam from the longest border of `piece` to the next one, along creases where there are
/// some and as short as it can be. Returns whether there was a way.
fn slit_open(surface: &Topology, piece: &Piece, cuts: &Cuts) -> bool {
    let mut rings: Vec<usize> = (0..piece.rings.len()).collect();
    rings.sort_by(|&a, &b| piece.ring_length(b).total_cmp(&piece.ring_length(a)));
    let n = piece.places.len();
    // The sides at each vertex.
    let mut starts = vec![0u32; n + 1];
    let ends = |t: usize, k: usize| side(piece.corners[t], k);
    for t in 0..piece.corners.len() {
        for k in 0..3 {
            let (a, b) = ends(t, k);
            starts[a as usize + 1] += 1;
            starts[b as usize + 1] += 1;
        }
    }
    for i in 0..n {
        starts[i + 1] += starts[i];
    }
    let mut next = starts.clone();
    let mut sides = vec![(0u32, 0u8); starts[n] as usize];
    for t in 0..piece.corners.len() {
        for k in 0..3 {
            let (a, b) = ends(t, k);
            for i in [a, b] {
                sides[next[i as usize] as usize] = (t as u32, k as u8);
                next[i as usize] += 1;
            }
        }
    }
    let mut goal = vec![false; n];
    let mut start = vec![false; n];
    piece.rings[rings[1]]
        .iter()
        .for_each(|&i| goal[i as usize] = true);
    piece.rings[rings[0]]
        .iter()
        .for_each(|&i| start[i as usize] = true);
    let mut far = vec![f64::MAX; n];
    let mut from: Vec<Option<(u32, u32, u8)>> = vec![None; n];
    let mut open = BinaryHeap::new();
    let key = |d: f64| Reverse(d.to_bits());
    for &i in &piece.rings[rings[0]] {
        far[i as usize] = 0.0;
        open.push((key(0.0), i));
    }
    let mut end = None;
    while let Some((Reverse(d), i)) = open.pop() {
        let d = f64::from_bits(d);
        if d > far[i as usize] {
            continue;
        }
        if goal[i as usize] {
            end = Some(i);
            break;
        }
        for &(t, k) in &sides[starts[i as usize] as usize..starts[i as usize + 1] as usize] {
            let (a, b) = ends(t as usize, k as usize);
            let j = if a == i { b } else { a };
            let whole = piece.triangles[t as usize];
            let bend = f64::from(surface.bends[whole as usize][k as usize]);
            // (Not along a border: that is a seam already. Nor across a flat face: what has to be
            // slit there is better parted.)
            if start[j as usize] || surface.diagonal[whole as usize][k as usize] || bend < 5e-4 {
                continue;
            }
            let l = piece.places[i as usize].distance(piece.places[j as usize]);
            // (Along a crease it is hidden.)
            let cost = l * (1.0 - 0.6 * bend.min(1.0));
            let to = d + cost.max(1e-12 * surface.size);
            if to < far[j as usize] {
                far[j as usize] = to;
                from[j as usize] = Some((i, t, k));
                open.push((key(to), j));
            }
        }
    }
    let Some(mut i) = end else { return false };
    let mut any = false;
    while let Some((before, t, k)) = from[i as usize] {
        let whole = piece.triangles[t as usize];
        cuts.set(whole, k as usize, true);
        if let Some((s, j)) = surface.across(whole, k as usize) {
            cuts.set(s, j, true);
        }
        any = true;
        i = before;
    }
    any
}

/// Whether a side lies within a flat face: the surface goes straight on across it.
fn level_side(surface: &Topology, t: u32, k: usize) -> bool {
    surface.diagonal[t as usize][k] || surface.bends[t as usize][k] < 0.004
}

/// Parts `triangles` in two (or more, where they fall apart) along a short line between two halves
/// that each face one way as far as that goes.
fn parted(surface: &Topology, triangles: &[u32], cuts: &Cuts) -> Vec<Vec<u32>> {
    // (Seams inside it were for the whole: its parts get their own.)
    for &t in triangles {
        for k in 0..3 {
            if cuts.has(t, k) {
                cuts.set(t, k, false);
            }
        }
    }
    let n = triangles.len();
    if n <= 3 {
        return triangles.iter().map(|&t| vec![t]).collect();
    }
    let index = |t: u32| triangles.binary_search(&t).ok();
    let beside: Vec<[u32; 3]> = triangles
        .iter()
        .map(|&t| {
            surface.beside[t as usize].map(|s| {
                if s == NONE {
                    NONE
                } else {
                    index(s).map_or(NONE, |i| i as u32)
                }
            })
        })
        .collect();
    let middle: Vec<DVec3> = triangles.iter().map(|&t| surface.middle(t)).collect();
    let normal: Vec<DVec3> = triangles
        .iter()
        .map(|&t| surface.normals[t as usize])
        .collect();
    let area: Vec<f64> = triangles
        .iter()
        .map(|&t| surface.areas[t as usize])
        .collect();
    let (lo, hi) = middle
        .iter()
        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(*p), hi.max(*p))
        });
    let across = (hi - lo).length().max(1e-300);
    // How far triangles are from each other: along the surface, and in the way they face.
    let farthest = |from: usize| {
        (0..n)
            .filter(|&i| area[i] > 0.0)
            .max_by(|&a, &b| {
                let d = |i: usize| {
                    (middle[i] - middle[from]).length_squared() / (across * across)
                        + 0.5 * (normal[i] - normal[from]).length_squared()
                };
                d(a).total_cmp(&d(b)).then(b.cmp(&a))
            })
            .unwrap_or(0)
    };
    let first = (0..n)
        .max_by(|&a, &b| area[a].total_cmp(&area[b]).then(b.cmp(&a)))
        .unwrap_or(0);
    let mut seeds = [farthest(first), 0];
    seeds[1] = farthest(seeds[0]);
    if seeds[0] == seeds[1] {
        seeds[1] = usize::from(seeds[0] == 0);
    }
    let mut look = seeds.map(|s| normal[s]);
    let mut far = [vec![0.0f64; n], vec![0.0f64; n]];
    let mut whose = vec![0u8; n];
    for round in 0..5 {
        for (k, far) in far.iter_mut().enumerate() {
            far.fill(f64::MAX);
            let mut open = BinaryHeap::new();
            far[seeds[k]] = 0.0;
            open.push((Reverse(0f64.to_bits()), seeds[k] as u32));
            while let Some((Reverse(d), i)) = open.pop() {
                let (d, i) = (f64::from_bits(d), i as usize);
                if d > far[i] {
                    continue;
                }
                for (e, &j) in beside[i].iter().enumerate() {
                    if j == NONE {
                        continue;
                    }
                    let j = j as usize;
                    let bend = f64::from(surface.bends[triangles[i] as usize][e]);
                    // (A flat face goes to one side whole.)
                    if level_side(surface, triangles[i], e) {
                        if d < far[j] {
                            far[j] = d;
                            open.push((Reverse(d.to_bits()), j as u32));
                        }
                        continue;
                    }
                    let step = middle[i].distance(middle[j]) / across;
                    let off = (normal[j] - look[k]).length_squared();
                    let to = d + step * (0.3 + 2.0 * off) + 0.15 * (1.0 - bend.cos()) + 1e-12;
                    if to < far[j] {
                        far[j] = to;
                        open.push((Reverse(to.to_bits()), j as u32));
                    }
                }
            }
        }
        let mut sums = [(DVec3::ZERO, DVec3::ZERO, 0.0); 2];
        for i in 0..n {
            let k = usize::from(far[1][i] < far[0][i]);
            whose[i] = k as u8;
            let s = &mut sums[k];
            s.0 += normal[i] * area[i];
            s.1 += middle[i] * area[i];
            s.2 += area[i];
        }
        if round == 4 || sums.iter().any(|s| s.2 <= 0.0) {
            break;
        }
        let mut again = seeds;
        for k in 0..2 {
            look[k] = sums[k].0.normalize_or(look[k]);
            let center = sums[k].1 / sums[k].2;
            let nearest = (0..n)
                .filter(|&i| whose[i] == k as u8 && area[i] > 0.0)
                .min_by(|&a, &b| {
                    let d = |i: usize| {
                        (middle[i] - center).length_squared() / (across * across)
                            + (normal[i] - look[k]).length_squared()
                    };
                    d(a).total_cmp(&d(b)).then(a.cmp(&b))
                });
            again[k] = nearest.unwrap_or(seeds[k]);
        }
        if again == seeds && round > 0 {
            break;
        }
        if again[0] == again[1] {
            break;
        }
        seeds = again;
    }
    shorten(surface, triangles, &beside, &far, &mut whose);
    let both = parts(surface, triangles, |t, k| {
        let s = surface.beside[t as usize][k];
        match (index(t), index(s)) {
            (Some(a), Some(b)) => whose[a] == whose[b],
            _ => false,
        }
    });
    if both.len() > 1 {
        return both;
    }
    // Nothing was parted (it is one strange shape): one half of the list and the other.
    let (a, b) = triangles.split_at(n / 2);
    [a, b]
        .iter()
        .flat_map(|half| parts(surface, half, |_, _| true))
        .collect()
}

/// Moves the line between two halves to where it is shortest (a minimum cut), within the band of
/// triangles that are about as near to one as to the other. Creases count as short.
fn shorten(
    surface: &Topology,
    triangles: &[u32],
    beside: &[[u32; 3]],
    far: &[Vec<f64>; 2],
    whose: &mut [u8],
) {
    let n = triangles.len();
    // The band, each with its number in it.
    let mut number = vec![NONE; n];
    let mut band: Vec<u32> = Vec::new();
    for i in 0..n {
        let (a, b) = (far[0][i], far[1][i]);
        if a < f64::MAX && b < f64::MAX && (a - b).abs() < 0.3 * (a + b) {
            number[i] = band.len() as u32;
            band.push(i as u32);
        }
    }
    if band.is_empty() || band.len() > 200_000 {
        return;
    }
    // Neighbours in the band with what it costs to cut between them; what borders on a half
    // outside it belongs there.
    struct Link {
        to: u32,
        room: f64,
    }
    let m = band.len();
    let (source, sink) = (m as u32, m as u32 + 1);
    let mut links: Vec<Link> = Vec::new();
    let mut at: Vec<Vec<u32>> = vec![Vec::new(); m + 2];
    let mut join = |a: u32, b: u32, there: f64, back: f64| {
        at[a as usize].push(links.len() as u32);
        links.push(Link { to: b, room: there });
        at[b as usize].push(links.len() as u32);
        links.push(Link { to: a, room: back });
    };
    let average = surface.size / (n as f64).sqrt();
    for (k, &i) in band.iter().enumerate() {
        for (e, &j) in beside[i as usize].iter().enumerate() {
            if j == NONE {
                continue;
            }
            let t = triangles[i as usize];
            let bend = f64::from(surface.bends[t as usize][e]);
            let mut cost = surface.side_length(t, e) * (1.0 - 0.75 * (bend / 0.9).min(1.0));
            if level_side(surface, t, e) {
                cost *= 25.0;
            }
            let cost = cost + 1e-4 * average;
            let other = number[j as usize];
            if other == NONE {
                if whose[j as usize] == 0 {
                    join(source, k as u32, cost, 0.0);
                } else {
                    join(k as u32, sink, cost, 0.0);
                }
            } else if other > k as u32 {
                join(k as u32, other, cost, cost);
            }
        }
    }
    let Some(level) = max_flow(&mut links, &at, source, sink) else {
        return;
    };
    // (`level`: what can still be reached from the first half.)
    for (k, &i) in band.iter().enumerate() {
        whose[i as usize] = u8::from(!level[k]);
    }

    /// Fills the net from `source` to `sink` (Dinic's way). What can still be reached from the
    /// source then, or `None` when one side of it is missing.
    fn max_flow(links: &mut [Link], at: &[Vec<u32>], source: u32, sink: u32) -> Option<Vec<bool>> {
        if at[source as usize].is_empty() || at[sink as usize].is_empty() {
            return None;
        }
        let n = at.len();
        let least = links.iter().map(|l| l.room).fold(0.0, f64::max) * 1e-9;
        let mut level = vec![NONE; n];
        for _ in 0..10_000 {
            level.fill(NONE);
            level[source as usize] = 0;
            let mut queue = std::collections::VecDeque::from([source]);
            while let Some(i) = queue.pop_front() {
                for &l in &at[i as usize] {
                    let l = &links[l as usize];
                    if l.room > least && level[l.to as usize] == NONE {
                        level[l.to as usize] = level[i as usize] + 1;
                        queue.push_back(l.to);
                    }
                }
            }
            if level[sink as usize] == NONE {
                return Some(level.iter().map(|&l| l != NONE).collect());
            }
            let mut next = vec![0usize; n];
            let mut path: Vec<u32> = Vec::new();
            let mut i = source;
            loop {
                if i == sink {
                    let room = path
                        .iter()
                        .map(|&l| links[l as usize].room)
                        .fold(f64::MAX, f64::min);
                    for &l in &path {
                        links[l as usize].room -= room;
                        links[(l ^ 1) as usize].room += room;
                    }
                    // Back to before the link that is full now.
                    let full = path
                        .iter()
                        .position(|&l| links[l as usize].room <= least)
                        .unwrap_or(0);
                    i = links[(path[full] ^ 1) as usize].to;
                    path.truncate(full);
                    continue;
                }
                let mut on = None;
                while next[i as usize] < at[i as usize].len() {
                    let l = at[i as usize][next[i as usize]];
                    let link = &links[l as usize];
                    if link.room > least && level[link.to as usize] == level[i as usize] + 1 {
                        on = Some((l, link.to));
                        break;
                    }
                    next[i as usize] += 1;
                }
                match (on, path.pop()) {
                    (Some((l, to)), before) => {
                        path.extend(before);
                        path.push(l);
                        i = to;
                    }
                    (None, Some(l)) => {
                        i = links[(l ^ 1) as usize].to;
                        next[i as usize] += 1;
                    }
                    (None, None) => break,
                }
            }
        }
        None
    }
}

/// Joins islands again that were parted on the way and lie flat together as well: a surface parted
/// in halves again and again comes out in more pieces than it needs.
fn joined_again(
    surface: &Topology,
    mut islands: Vec<Island>,
    cuts: &Cuts,
    seam: &(impl Fn(u32, usize) -> bool + Sync),
    rules: &Rules,
    told: Told<'_>,
) -> Option<Vec<Island>> {
    // (Never enough to matter in time: a try costs as much as laying both flat.)
    let mut tries = 6 * islands.len() + 20;
    let mut scratch = Scratch::new(surface);
    let mut refused: std::collections::HashSet<(u32, u32)> = Default::default();
    loop {
        // Which island each triangle is in, by the lowest triangle in it (it stays when others are
        // joined).
        let mut of = vec![NONE; surface.len()];
        for (k, island) in islands.iter().enumerate() {
            island
                .piece
                .triangles
                .iter()
                .for_each(|&t| of[t as usize] = k as u32);
        }
        let mut shared: std::collections::BTreeMap<(u32, u32), f64> = Default::default();
        let mut round = vec![0.0; islands.len()];
        for (k, island) in islands.iter().enumerate() {
            for &(i, e) in &island.piece.border {
                let t = island.piece.triangles[i as usize];
                let l = surface.side_length(t, e as usize);
                round[k] += l;
                let s = surface.beside[t as usize][e as usize];
                if s == NONE || seam(t, e as usize) {
                    continue;
                }
                let j = of[s as usize];
                if j != NONE && (k as u32) < j {
                    *shared.entry((k as u32, j)).or_default() += l;
                }
            }
        }
        let name = |k: u32| islands[k as usize].piece.triangles[0];
        let mut pairs: Vec<(f64, u32, u32)> = shared
            .into_iter()
            .filter(|&((a, b), _)| !refused.contains(&(name(a), name(b))))
            .map(|((a, b), l)| {
                let least = round[a as usize].min(round[b as usize]).max(1e-300);
                (l / least, a, b)
            })
            .filter(|p| p.0 > 0.12)
            .collect();
        pairs.sort_by(|x, y| y.0.total_cmp(&x.0).then((x.1, x.2).cmp(&(y.1, y.2))));
        // As many pairs at once as have no island in common.
        let mut taken = vec![false; islands.len()];
        let mut some = Vec::new();
        for (_, a, b) in pairs {
            let sum = islands[a as usize].piece.triangles.len()
                + islands[b as usize].piece.triangles.len();
            if taken[a as usize] || taken[b as usize] || sum > 40_000 || tries == 0 {
                continue;
            }
            taken[a as usize] = true;
            taken[b as usize] = true;
            tries -= 1;
            some.push((a, b));
        }
        if some.is_empty() {
            return Some(islands);
        }
        if !told(1.0) {
            return None;
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
        let mut results: Vec<(usize, Option<Island>)> = if some.len() < 4 {
            some.iter()
                .enumerate()
                .map(|(i, &pair)| (i, both(surface, &islands, pair, cuts, rules, &mut scratch)))
                .collect()
        } else {
            std::thread::scope(|scope| {
                let jobs: Vec<_> = (0..threads)
                    .map(|_| {
                        scope.spawn(|| {
                            let mut scratch = Scratch::new(surface);
                            let mut out = Vec::new();
                            loop {
                                let i = next.fetch_add(1, Ordering::Relaxed);
                                let Some(&pair) = some.get(i) else { break };
                                let done = both(surface, &islands, pair, cuts, rules, &mut scratch);
                                out.push((i, done));
                            }
                            out
                        })
                    })
                    .collect();
                jobs.into_iter()
                    .flat_map(|j| j.join().unwrap_or_default())
                    .collect()
            })
        };
        results.sort_by_key(|r| r.0);
        let mut gone = vec![false; islands.len()];
        let mut made = Vec::new();
        for (i, result) in results {
            let (a, b) = some[i];
            match result {
                Some(island) => {
                    gone[a as usize] = true;
                    gone[b as usize] = true;
                    made.push(island);
                }
                None => {
                    refused.insert((name(a), name(b)));
                }
            }
        }
        let mut k = 0;
        islands.retain(|_| {
            k += 1;
            !gone[k - 1]
        });
        islands.extend(made);
        islands.sort_unstable_by_key(|i| i.piece.triangles.first().copied());
    }
}

/// Two islands as one, if that lies flat well enough.
fn both(
    surface: &Topology,
    islands: &[Island],
    (a, b): (u32, u32),
    cuts: &Cuts,
    rules: &Rules,
    scratch: &mut Scratch,
) -> Option<Island> {
    let mut triangles = islands[a as usize].piece.triangles.clone();
    triangles.extend(&islands[b as usize].piece.triangles);
    triangles.sort_unstable();
    let cut = |t: u32, k: usize| cuts.has(t, k) || surface.marked[t as usize][k];
    let piece = Piece::new(surface, triangles, cut, scratch);
    if piece.rings.len() != 1 && piece.euler != 1 {
        // (Round something: it would have to be slit.)
        let flatly = bent(surface, &piece.triangles) < 1.2;
        if piece.rings.is_empty() || !flatly {
            return None;
        }
    }
    let most = rules.most(surface, &piece.triangles);
    let flat = flatten(surface, &piece, rules.areas, most).ok()?;
    Some(Island { piece, flat })
}
