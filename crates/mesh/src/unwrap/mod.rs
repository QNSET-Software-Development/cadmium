//! Making UVs: cutting a surface into islands, laying them flat, and packing them into tiles.
//!
//! The three steps can be done apart: islands may be those of the UVs the mesh has, laid flat anew
//! or left in their shape, and only packed again.

mod edges;
mod flatten;
mod pack;
mod segment;
mod solve;
mod topology;

use crate::scene::Scene;
use flatten::Flat;
use glam::{DVec2, DVec3, Vec2};
use pack::{Item, Place, Turns};
use segment::{Island, Rules, Told};
use serde::{Deserialize, Serialize};
use topology::{NONE, Topology};

pub use edges::{Edge, EdgeGraph};
pub use flatten::stretches;

/// Where islands begin and end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Seams {
    /// Hard edges where the model has them, otherwise as few seams as the stretch allows.
    #[default]
    Automatic,
    /// Along every edge that is sharp enough.
    HardSurface,
    /// Edges are only a hint: for figures and other soft shapes.
    Organic,
    /// Where they were marked by hand ([`Scene::seams`]), and only where it cannot be laid flat
    /// otherwise anywhere else.
    Marked,
    /// The islands of the UVs the mesh has.
    Keep,
}

impl Seams {
    pub const ALL: [Seams; 5] = [
        Seams::Automatic,
        Seams::HardSurface,
        Seams::Organic,
        Seams::Marked,
        Seams::Keep,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Seams::Automatic => "Automatic",
            Seams::HardSurface => "Hard surface",
            Seams::Organic => "Organic",
            Seams::Marked => "Marked edges",
            Seams::Keep => "Current islands",
        }
    }
}

/// Which way up islands lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Facing {
    /// Their straight edges along the picture's sides.
    #[default]
    Straight,
    /// The model's up is the picture's up: grain and dirt run the same way everywhere.
    Up,
    /// However they fill the tile best.
    Any,
}

impl Facing {
    pub const ALL: [Facing; 3] = [Facing::Straight, Facing::Up, Facing::Any];

    pub fn label(self) -> &'static str {
        match self {
            Facing::Straight => "Straight",
            Facing::Up => "Upright",
            Facing::Any => "Any",
        }
    }
}

/// How UVs are made.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UnwrapSettings {
    pub seams: Seams,
    /// Edges at least this sharp are seams, in degrees ([`Seams::HardSurface`]).
    pub crease: f32,
    /// Edges the shading breaks at are seams, too (as normal maps want it).
    pub hard_edges: bool,
    /// Islands are laid flat anew. Off (with [`Seams::Keep`]): they keep their shapes.
    pub flatten: bool,
    /// The most an island may be stretched (0.2: lengths off by a fifth); one that would be is cut.
    pub stretch: f32,
    /// What stretch is left goes into angles (1) or areas (0).
    pub areas: f32,
    pub facing: Facing,
    /// Borders this close to straight are made straight, in degrees (0: none).
    pub straighten: f32,
    /// Every island as large for its surface as the others. Off: those that are kept keep their
    /// sizes to each other.
    pub even: bool,
    /// Islands that lie on each other (mirrored halves that share their texture) stay together.
    pub stacked: bool,
    /// Room between islands, as a share of the tile's width.
    pub margin: f32,
    /// How many UDIM tiles they are spread over, at most (as many as make them larger).
    pub tiles: u32,
    /// How high a tile is in its widths: the texture's height by its width. Islands keep their
    /// proportions in the texture's texels.
    #[serde(skip_serializing_if = "is_square")]
    pub shape: f32,
}

fn is_square(shape: &f32) -> bool {
    *shape == 1.0
}

impl Default for UnwrapSettings {
    fn default() -> Self {
        UnwrapSettings {
            seams: Seams::Automatic,
            crease: 40.0,
            hard_edges: true,
            flatten: true,
            stretch: 0.25,
            areas: 1.0,
            facing: Facing::Straight,
            straighten: 8.0,
            even: true,
            stacked: true,
            margin: 8.0 / 2048.0,
            tiles: 1,
            shape: 1.0,
        }
    }
}

/// The most tiles islands are spread over.
pub const MAX_TILES: u32 = 50;

impl UnwrapSettings {
    /// Within what makes sense.
    pub fn sanitized(mut self) -> Self {
        let d = Self::default();
        let within = |v: f32, lo: f32, hi: f32, d: f32| {
            if v.is_finite() { v.clamp(lo, hi) } else { d }
        };
        self.crease = within(self.crease, 5.0, 180.0, d.crease);
        self.stretch = within(self.stretch, 0.02, 2.0, d.stretch);
        self.areas = within(self.areas, 0.0, 1.0, d.areas);
        self.straighten = within(self.straighten, 0.0, 30.0, d.straighten);
        self.margin = within(self.margin, 0.0, 0.1, d.margin);
        self.tiles = self.tiles.clamp(1, MAX_TILES);
        self.shape = within(self.shape, 1.0 / 64.0, 64.0, d.shape);
        self
    }
}

/// UVs made for the triangles of one material.
#[derive(Debug, Clone, Default)]
pub struct Unwrapped {
    /// Object, triangle in it, and the UVs of its corners (origin at the top left, UDIM tiles in
    /// their places).
    pub corners: Vec<(u32, u32, [Vec2; 3])>,
    pub islands: usize,
    /// How much lengths are stretched but for the worst twentieth, and on average, over all
    /// islands.
    pub stretch: f32,
    pub mean: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnwrapError {
    /// It was told to stop.
    Stopped,
    /// The material is on no triangle.
    Nothing,
}

impl std::fmt::Display for UnwrapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            UnwrapError::Stopped => "canceled",
            UnwrapError::Nothing => "there is nothing to unwrap",
        })
    }
}

impl std::error::Error for UnwrapError {}

/// Makes UVs for everything of `scene` with the material `material`. What has no UVs is cut into
/// islands whatever the settings say of those that are there.
pub fn unwrap(
    scene: &Scene,
    material: u32,
    uv_set: usize,
    settings: &UnwrapSettings,
    told: &(dyn Fn(f32) -> bool + Sync),
) -> Result<Unwrapped, UnwrapError> {
    let settings = settings.sanitized();
    let mut surface = Topology::new(scene, material, uv_set);
    let shape = f64::from(settings.shape);
    // (From here on in widths of a tile, both ways.)
    for p in surface.uvs.iter_mut().flatten().flatten() {
        p.y *= settings.shape;
    }
    if surface.len() == 0 {
        return Err(UnwrapError::Nothing);
    }
    // (Laying flat takes most of the time.)
    let packing = if settings.flatten { 0.75 } else { 0.1 };
    let early = |p: f32| told(0.02 + (packing - 0.05) * p);
    let mut islands = made(&surface, &settings, &early).ok_or(UnwrapError::Stopped)?;
    let count = islands.len();
    arrange(&surface, &settings, &mut islands);
    if !told(packing) {
        return Err(UnwrapError::Stopped);
    }
    let dust = dust(&surface, &mut islands, settings.tiles);
    let items: Vec<Item> = islands.iter().map(|i| i.item(&surface)).collect();
    let mut stacks = if settings.stacked {
        stacked(&items, &islands)
    } else {
        (0..items.len()).map(|i| vec![i]).collect()
    };
    if dust.len() > 1 {
        stacks
            .iter_mut()
            .for_each(|s| s.retain(|i| !dust.contains(i)));
        stacks.retain(|s| !s.is_empty());
        stacks.push(dust.into_iter().collect());
    }
    let packed: Vec<Item> = stacks
        .iter()
        .map(|s| Item {
            triangles: s
                .iter()
                .flat_map(|&i| items[i].triangles.iter().copied())
                .collect(),
        })
        .collect();
    let turns = match settings.facing {
        Facing::Up => Turns::None,
        Facing::Straight => Turns::Quarters,
        Facing::Any => Turns::Any,
    };
    let late = |p: f32| told(packing + (0.98 - packing) * p);
    let places = pack::pack(
        &packed,
        turns,
        f64::from(settings.margin),
        settings.tiles,
        shape,
        &late,
    )
    .ok_or(UnwrapError::Stopped)?;
    let mut out = Unwrapped {
        islands: count,
        ..Default::default()
    };
    let mut stretch: Vec<(f64, f64)> = Vec::new();
    for (stack, place) in stacks.iter().zip(&places) {
        for &i in stack {
            let island = &islands[i];
            let area: f64 = island
                .triangles
                .iter()
                .map(|&t| surface.areas[t as usize])
                .sum();
            stretch.push((island.stretch, area));
            out.mean += (island.mean * area) as f32;
            for (&t, at) in island.triangles.iter().zip(&island.at) {
                let (object, triangle) = surface.source[t as usize];
                out.corners
                    .push((object, triangle, at.map(|p| canonical(place, p, shape))));
            }
        }
    }
    let area: f64 = stretch.iter().map(|s| s.1).sum::<f64>().max(1e-300);
    out.mean /= area as f32;
    stretch.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    // (Of what can be seen: not a crumb that is stretched.)
    let mut seen = 0.0;
    let worst = stretch.iter().find(|s| {
        seen += s.1;
        seen > 1e-3 * area
    });
    out.stretch = worst.map_or(0.0, |s| s.0 as f32);
    // (Mirrored objects were turned the right way out: their corners go back in the file's order.)
    for (object, _, uv) in &mut out.corners {
        if scene.objects[*object as usize]
            .world_from_object
            .determinant()
            < 0.0
        {
            uv.swap(1, 2);
        }
    }
    out.corners.sort_unstable_by_key(|c| (c.0, c.1));
    told(1.0);
    Ok(out)
}

/// A packed point as UVs are kept: from the top left, tiles beside and above the first.
fn canonical(place: &Place, p: DVec2, shape: f64) -> Vec2 {
    let q = (place.of(p) / DVec2::new(1.0, shape)).clamp(DVec2::ZERO, DVec2::ONE);
    let (column, row) = (place.tile % 10, place.tile / 10);
    DVec2::new(q.x + f64::from(column), 1.0 - q.y - f64::from(row)).as_vec2()
}

/// An island on its way into a tile: the corners of its triangles, laid flat.
struct Laid {
    triangles: Vec<u32>,
    at: Vec<[DVec2; 3]>,
    stretch: f64,
    mean: f64,
    /// The UVs it had, if it keeps its shape.
    kept: bool,
}

impl Laid {
    fn new(island: Island) -> Laid {
        let Island { piece, flat } = island;
        Laid {
            at: piece
                .corners
                .iter()
                .map(|c| c.map(|i| flat.at[i as usize]))
                .collect(),
            triangles: piece.triangles,
            stretch: flat.stretch,
            mean: flat.mean,
            kept: false,
        }
    }

    fn item(&self, surface: &Topology) -> Item {
        // (Triangles without area are left out: they only make rims.)
        let whole = |t: u32| surface.areas[t as usize] > 0.0;
        let mut triangles: Vec<[DVec2; 3]> = self
            .triangles
            .iter()
            .zip(&self.at)
            .filter(|(t, _)| whole(**t))
            .map(|(_, at)| *at)
            .collect();
        if triangles.is_empty() {
            triangles.push(self.at.first().copied().unwrap_or_default());
        }
        Item { triangles }
    }

    fn turn(&mut self, by: DVec2) {
        self.at
            .iter_mut()
            .flatten()
            .for_each(|p| *p = by.rotate(*p));
    }

    fn scale(&mut self, by: f64) {
        self.at.iter_mut().flatten().for_each(|p| *p *= by);
    }
}

/// Cuts and flattens as the settings say.
fn made(surface: &Topology, settings: &UnwrapSettings, told: Told<'_>) -> Option<Vec<Laid>> {
    let (kept, new): (Vec<u32>, Vec<u32>) = (0..surface.len() as u32)
        .partition(|&t| settings.seams == Seams::Keep && surface.uvs[t as usize].is_some());
    let mut out: Vec<Laid> = Vec::new();
    let total = surface.len() as f32;
    // (8 by 8 texels of a tile with 1024 on a side.)
    let tiles = f64::from(settings.tiles.max(1));
    let small = surface.areas.iter().sum::<f64>() / tiles / (128.0 * 128.0);
    if !kept.is_empty() {
        let part = kept.len() as f32 / total;
        let found = islands_of(surface, &kept);
        if settings.flatten {
            let rules = Rules {
                crease: f32::MAX,
                breaks: false,
                stretch: f64::from(settings.stretch),
                areas: f64::from(settings.areas),
                small,
            };
            let told = |p: f32| told(p * part);
            let islands = segment::flattened(surface, found, &rules, &told)?;
            let limits = straight_limits(settings);
            out.extend(straightened(surface, islands, &rules, limits));
        } else {
            out.extend(found.into_iter().map(|i| as_it_was(surface, i)));
        }
    }
    if new.is_empty() {
        return Some(out);
    }
    // Every object, and every part of one that hangs together, by itself: hard edges on one say
    // nothing of the others.
    let shells = segment::parts(surface, &new, |_, _| true);
    let tell = settings.hard_edges && surface.breaks_tell();
    let done = std::sync::atomic::AtomicUsize::new(kept.len());
    let (mut hard, mut soft) = (Vec::new(), Vec::new());
    for shell in shells {
        let is_hard = match settings.seams {
            Seams::HardSurface => true,
            Seams::Organic | Seams::Marked => false,
            _ => looks_hard(surface, &shell, tell),
        };
        if is_hard { &mut hard } else { &mut soft }.extend(shell);
    }
    for (some, is_hard) in [(hard, true), (soft, false)] {
        if some.is_empty() {
            continue;
        }
        let rules = Rules {
            crease: if is_hard {
                settings.crease.to_radians()
            } else {
                f32::MAX
            },
            breaks: is_hard && tell,
            stretch: f64::from(settings.stretch),
            areas: f64::from(settings.areas),
            small,
        };
        let before = done.load(std::sync::atomic::Ordering::Relaxed) as f32 / total;
        let part = some.len() as f32 / total;
        let told = |p: f32| told(before + part * p);
        let islands = segment::islands(surface, &some, &rules, &told)?;
        done.fetch_add(some.len(), std::sync::atomic::Ordering::Relaxed);
        out.extend(straightened(
            surface,
            islands,
            &rules,
            straight_limits(settings),
        ));
    }
    Some(out)
}

/// How far from straight borders are made straight (radians), if at all.
fn straight_limits(settings: &UnwrapSettings) -> Option<f64> {
    (settings.facing == Facing::Straight && settings.straighten > 0.0)
        .then(|| f64::from(settings.straighten).to_radians())
}

/// Islands turned with their edges along the picture's sides, and their borders made straight
/// where they are nearly so.
fn straightened(
    surface: &Topology,
    islands: Vec<Island>,
    rules: &Rules,
    within: Option<f64>,
) -> Vec<Laid> {
    let Some(within) = within else {
        return islands.into_iter().map(Laid::new).collect();
    };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let mut done: Vec<(usize, Flat)> = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(island) = islands.get(i) else { break };
                        let (piece, mut flat) = (&island.piece, island.flat.clone());
                        let sides = piece.rings.iter().flat_map(|r| {
                            (0..r.len()).map(|i| {
                                let (a, b) = (r[i], r[(i + 1) % r.len()]);
                                flat.at[b as usize] - flat.at[a as usize]
                            })
                        });
                        let turn = straight_turn(sides);
                        flat.at.iter_mut().for_each(|p| *p = turn.rotate(*p));
                        let most = rules.stretch;
                        let flat =
                            flatten::straighten(surface, piece, &flat, rules.areas, within, most);
                        out.push((i, flat));
                    }
                    out
                })
            })
            .collect();
        jobs.into_iter()
            .flat_map(|j| j.join().unwrap_or_default())
            .collect()
    });
    done.sort_by_key(|d| d.0);
    if done.len() != islands.len() {
        return islands.into_iter().map(Laid::new).collect();
    }
    islands
        .into_iter()
        .zip(done)
        .map(|(island, (_, flat))| {
            Laid::new(Island {
                piece: island.piece,
                flat,
            })
        })
        .collect()
}

/// The turn (by less than an eighth) that brings most of the length of `sides` across or up.
fn straight_turn(sides: impl Iterator<Item = DVec2>) -> DVec2 {
    // Directions a quarter apart count as one: by four times their angle. Long sides count more
    // than as many short ones: they show.
    let mut bins = [0.0f64; 360];
    let mut all: Vec<(f64, f64)> = Vec::new();
    for d in sides {
        let l = d.length();
        if l > 0.0 {
            let a = d.y.atan2(d.x).rem_euclid(std::f64::consts::FRAC_PI_2);
            all.push((a, l));
        }
    }
    let quarter = std::f64::consts::FRAC_PI_2;
    for &(a, l) in &all {
        let k = (a / quarter * 360.0) as usize % 360;
        for d in 0..9usize {
            let near = 1.0 - (d as f64 - 4.0).abs() / 5.0;
            bins[(k + 360 + d - 4) % 360] += l * near;
        }
    }
    let Some(best) = (0..360).max_by(|&a, &b| bins[a].total_cmp(&bins[b]).then(b.cmp(&a))) else {
        return DVec2::X;
    };
    if all.is_empty() {
        return DVec2::X;
    }
    // The average of what lies near it.
    let center = (best as f64 + 0.5) / 360.0 * quarter;
    let (mut sum, mut long) = (0.0, 0.0);
    for (a, l) in all {
        let d = (a - center + 1.5 * quarter).rem_euclid(quarter) - 0.5 * quarter;
        if d.abs() < 1.5f64.to_radians() {
            sum += d * l;
            long += l;
        }
    }
    let angle = center + if long > 0.0 { sum / long } else { 0.0 };
    let angle = if angle > 0.5 * quarter {
        angle - quarter
    } else {
        angle
    };
    DVec2::from_angle(-angle)
}

/// Whether a shell is made of faces that meet in edges, rather than one soft surface.
fn looks_hard(surface: &Topology, shell: &[u32], breaks: bool) -> bool {
    let (mut sharp, mut area) = (0.0, 0.0);
    for &t in shell {
        area += surface.areas[t as usize];
        for k in 0..3 {
            let bend = surface.bends[t as usize][k].to_degrees();
            let broken = surface.broken[t as usize][k];
            // (A sharp edge that is shaded smooth is a coarse model of something soft.)
            if bend >= 80.0 || broken && (bend >= 50.0 || breaks && bend > 10.0) {
                // (Each side is seen from both triangles.)
                sharp += 0.5 * surface.side_length(t, k);
            }
        }
    }
    sharp >= 2.0 * area.sqrt()
}

/// The islands of the UVs `some` triangles have.
fn islands_of(surface: &Topology, some: &[u32]) -> Vec<Vec<u32>> {
    segment::parts(surface, some, |t, k| {
        let Some((s, j)) = surface.across(t, k) else {
            return false;
        };
        let (Some(a), Some(b)) = (surface.uvs[t as usize], surface.uvs[s as usize]) else {
            return false;
        };
        let same = |p: Vec2, q: Vec2| (p - q).abs().max_element() < 1e-5;
        same(a[k], b[(j + 1) % 3]) && same(a[(k + 1) % 3], b[j])
    })
}

/// An island in the shape its UVs have.
fn as_it_was(surface: &Topology, triangles: Vec<u32>) -> Laid {
    // (Up is up from here on.)
    let at: Vec<[DVec2; 3]> = triangles
        .iter()
        .map(|&t| {
            surface.uvs[t as usize]
                .unwrap_or_default()
                .map(|p| DVec2::new(f64::from(p.x), -f64::from(p.y)))
        })
        .collect();
    let (mut own, mut flat) = (0.0, 0.0);
    for (&t, at) in triangles.iter().zip(&at) {
        own += surface.areas[t as usize];
        flat += 0.5 * (at[1] - at[0]).perp_dot(at[2] - at[0]).abs();
    }
    let scale = if flat > 0.0 { (own / flat).sqrt() } else { 0.0 };
    let (mut worst, mut sum) = (Vec::new(), 0.0);
    for (&t, at) in triangles.iter().zip(&at) {
        let area = surface.areas[t as usize];
        if area <= 0.0 || scale <= 0.0 {
            continue;
        }
        let [a, b, c] = surface.corners(t);
        let l = a.distance(b);
        let x = (b - a) / l;
        let along = (c - a).dot(x);
        let shape = [
            DVec2::new(l, 0.0),
            DVec2::new(along, ((c - a) - x * along).length()),
        ];
        // (Mirrored islands are as good.)
        let (long, short) = stretches(shape, [(at[1] - at[0]) * scale, (at[2] - at[0]) * scale]);
        let s = long.max(1.0 / short.max(1e-3)) - 1.0;
        worst.push((s, area));
        sum += s * area;
    }
    worst.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut seen = 0.0;
    let stretch = worst
        .iter()
        .find(|(_, a)| {
            seen += a;
            seen > 0.05 * own
        })
        .map_or(0.0, |w| w.0);
    Laid {
        triangles,
        at,
        stretch,
        mean: if own > 0.0 { sum / own } else { 0.0 },
        kept: true,
    }
}

/// Turns and sizes the islands as they are to be packed.
fn arrange(surface: &Topology, settings: &UnwrapSettings, islands: &mut [Laid]) {
    // Sizes: each as large as its surface, or those that are kept as they were to each other.
    let sizes: Vec<(f64, f64)> = islands
        .iter()
        .map(|i| {
            let own: f64 = i.triangles.iter().map(|&t| surface.areas[t as usize]).sum();
            let flat: f64 =
                i.at.iter()
                    .map(|a| 0.5 * (a[1] - a[0]).perp_dot(a[2] - a[0]).abs())
                    .sum();
            (own, flat)
        })
        .collect();
    let kept = |f: &dyn Fn(&(f64, f64)) -> f64| -> f64 {
        let some = islands.iter().zip(&sizes).filter(|(i, _)| i.kept);
        some.map(|(_, s)| f(s)).sum()
    };
    let (own, flat) = (kept(&|s| s.0), kept(&|s| s.1));
    let as_kept = if flat > 0.0 { (own / flat).sqrt() } else { 1.0 };
    for (island, (own, flat)) in islands.iter_mut().zip(sizes) {
        let by = if island.kept && !settings.even {
            as_kept
        } else if flat > 0.0 {
            (own / flat).sqrt()
        } else {
            0.0
        };
        island.scale(by);
        let turn = match settings.facing {
            Facing::Up => upright(surface, island),
            // (Those laid flat anew are straight already.)
            Facing::Straight if island.kept => {
                let sides = rim(surface, island);
                straight_turn(sides.into_iter())
            }
            _ => DVec2::X,
        };
        island.turn(turn);
    }
}

/// The sides of a kept island that border it.
fn rim(surface: &Topology, island: &Laid) -> Vec<DVec2> {
    let within: std::collections::HashSet<u32> = island.triangles.iter().copied().collect();
    let mut out = Vec::new();
    for (&t, at) in island.triangles.iter().zip(&island.at) {
        for k in 0..3 {
            let s = surface.beside[t as usize][k];
            if s == NONE || !within.contains(&s) {
                out.push(at[(k + 1) % 3] - at[k]);
            }
        }
    }
    out
}

/// The turn that brings the model's up to the picture's up (on what lies level, away from the
/// viewer).
fn upright(surface: &Topology, island: &Laid) -> DVec2 {
    let mut sums = [DVec2::ZERO; 2];
    let mut level = 0.0;
    let mut all = 0.0;
    for (&t, at) in island.triangles.iter().zip(&island.at) {
        let area = surface.areas[t as usize];
        if area <= 0.0 {
            continue;
        }
        let [a, b, c] = surface.corners(t);
        let n = surface.normals[t as usize];
        all += area;
        level += area * n.y.abs();
        for (k, up) in [DVec3::Y, -DVec3::Z].into_iter().enumerate() {
            let up = up - n * n.dot(up);
            // `up` as a mix of the triangle's sides, and the same mix of its flat ones.
            let (e, f) = (b - a, c - a);
            let (ee, ef, ff) = (e.dot(e), e.dot(f), f.dot(f));
            let det = ee * ff - ef * ef;
            if det <= 0.0 {
                continue;
            }
            let (ue, uf) = (up.dot(e), up.dot(f));
            let (x, y) = ((ue * ff - uf * ef) / det, (uf * ee - ue * ef) / det);
            let d = (at[1] - at[0]) * x + (at[2] - at[0]) * y;
            sums[k] += d.normalize_or_zero() * area * up.length();
        }
    }
    let up = if level > 0.96 * all { sums[1] } else { sums[0] };
    match up.try_normalize() {
        // Turned from `up` to (0, 1).
        Some(u) => DVec2::new(u.y, u.x),
        None => DVec2::X,
    }
}

/// The islands too small for anything to be painted on them: with far less surface than a texel
/// has however they are packed, though slivers may be a few texels long. They are all put in one
/// place, together, for they would take more room by the margins around them than the rest of the
/// model.
fn dust(surface: &Topology, islands: &mut [Laid], tiles: u32) -> std::collections::BTreeSet<usize> {
    let area: f64 = surface.areas.iter().sum();
    // (A tile's side in lengths of the surface, were it filled to the last corner.)
    let side = (area / f64::from(tiles.max(1))).sqrt();
    let least = side / 16384.0;
    let mut out = std::collections::BTreeSet::new();
    for (k, island) in islands.iter_mut().enumerate() {
        let points = || island.at.iter().flatten();
        let lo = points().fold(DVec2::INFINITY, |a, p| a.min(*p));
        let hi = points().fold(DVec2::NEG_INFINITY, |a, p| a.max(*p));
        let own: f64 = island
            .triangles
            .iter()
            .map(|&t| surface.areas[t as usize])
            .sum();
        if own < least * least && (hi - lo).max_element() < side / 256.0 {
            island.at.iter_mut().flatten().for_each(|p| *p -= lo);
            out.insert(k);
        }
    }
    out
}

/// Islands that lie on each other where they are kept: those with about the same bounds.
fn stacked(items: &[Item], islands: &[Laid]) -> Vec<Vec<usize>> {
    let bounds: Vec<(DVec2, DVec2)> = items
        .iter()
        .map(|i| {
            i.triangles
                .iter()
                .flatten()
                .fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(lo, hi), p| {
                    (lo.min(*p), hi.max(*p))
                })
        })
        .collect();
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut by: std::collections::HashMap<[i64; 4], usize> = Default::default();
    for (i, island) in islands.iter().enumerate() {
        if !island.kept {
            out.push(vec![i]);
            continue;
        }
        let (lo, hi) = bounds[i];
        // (Bounds the same to a two-hundredth of the island's own size.)
        let grain = ((hi - lo).max_element() / 200.0).max(1e-9);
        let key = |x: i64, y: i64| {
            let q = |v: f64| (v / grain).round() as i64;
            let size = (hi - lo).max_element().log2().mul_add(8.0, 0.5).floor() as i64;
            [q(lo.x) + x, q(lo.y) + y, size, 0]
        };
        let near = (-1..=1)
            .flat_map(|x| (-1..=1).map(move |y| (x, y)))
            .find_map(|(x, y)| by.get(&key(x, y)).copied())
            .filter(|&k| {
                let (l, h) = bounds[out[k][0]];
                (l - lo)
                    .abs()
                    .max_element()
                    .max((h - hi).abs().max_element())
                    < 1.5 * grain
            });
        match near {
            Some(k) => out[k].push(i),
            None => {
                by.insert(key(0, 0), out.len());
                out.push(vec![i]);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests;
