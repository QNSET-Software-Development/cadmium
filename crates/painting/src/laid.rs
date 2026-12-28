//! Paint laid on the surface in one piece instead of dab by dab: ribbons, the insides of closed
//! paths, and pictures warped over a grid.
//!
//! What a piece lays on every texel is worked out here, on the processor, for both compositors
//! ([`LaidPaint`]): the graphics card is only given the result to blend. A ribbon is the surface
//! near the path, each point taking the picture where the path passes it closest; a filled path is
//! the part of the surface its curve goes around, found by spreading over the triangles from the
//! curve inwards; a warped picture is read where the surface is closest to the sheet through the
//! grid's points.

use crate::raster::{DirtyRect, LayerRaster, PaintTarget, StrokeEval, StrokeSetup};
use crate::stroke::{Dab, PathShape, Stroke, StrokeSample};
use crate::texture::{
    PreparedTexture, SurfaceTexture, TextureContext, TextureCoords, TextureMip, TexturePlacement,
    TextureSource,
};
use crate::warp::{Ground, WarpGrid};
use crate::{Component, Ribbon, Tool, facing_normal};
use cadmium_material::Channel;
use cadmium_mesh::bvh::closest_point_on_triangle;
use glam::{Vec2, Vec3, Vec4};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// A fill layer's or mask's pictures laid over a grid: how the evaluators are given them (as a
/// stroke that is no part of the project).
#[derive(Debug, Clone, PartialEq)]
pub struct WarpedPicture {
    pub grid: WarpGrid,
    pub placement: TexturePlacement,
    pub channels: BTreeMap<Channel, SurfaceTexture>,
    /// What cuts all of it out.
    pub shape: Option<SurfaceTexture>,
}

impl Stroke {
    /// Whether the stroke is laid in one piece ([`LaidPaint`]) instead of painted by dabs.
    pub fn is_laid(&self) -> bool {
        self.options.warp.is_some()
            || self
                .options
                .path
                .as_ref()
                .is_some_and(|p| p.shape != PathShape::Line)
    }
}

/// Boxes that are searched for what is nearest to a point.
#[derive(Debug, Default)]
struct Tree {
    nodes: Vec<Node>,
    items: Vec<u32>,
    /// Each item's bounds.
    boxes: Vec<(Vec3, Vec3)>,
}

#[derive(Debug, Clone, Copy)]
struct Node {
    lo: Vec3,
    hi: Vec3,
    /// Its first item, or the first of its two children (the other follows).
    start: u32,
    /// Items, or 0 when it has children.
    count: u32,
}

/// The squared distance of `p` from a box.
fn box_distance(lo: Vec3, hi: Vec3, p: Vec3) -> f32 {
    (lo - p).max(p - hi).max(Vec3::ZERO).length_squared()
}

impl Node {
    fn distance(&self, p: Vec3) -> f32 {
        box_distance(self.lo, self.hi, p)
    }
}

impl Tree {
    fn new(boxes: &[(Vec3, Vec3)]) -> Tree {
        let mut tree = Tree {
            nodes: Vec::new(),
            items: (0..boxes.len() as u32).collect(),
            boxes: boxes.to_vec(),
        };
        if boxes.is_empty() {
            return tree;
        }
        let node = |items: &[u32], start: usize| {
            let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
            for i in items {
                lo = lo.min(boxes[*i as usize].0);
                hi = hi.max(boxes[*i as usize].1);
            }
            Node {
                lo,
                hi,
                start: start as u32,
                count: items.len() as u32,
            }
        };
        tree.nodes.push(node(&tree.items, 0));
        let mut open = vec![0usize];
        while let Some(k) = open.pop() {
            let n = tree.nodes[k];
            if n.count <= 4 {
                continue;
            }
            let (from, to) = (n.start as usize, (n.start + n.count) as usize);
            let size = n.hi - n.lo;
            let axis = if size.x >= size.y && size.x >= size.z {
                0
            } else if size.y >= size.z {
                1
            } else {
                2
            };
            let middle = |i: u32| {
                let (a, b) = boxes[i as usize];
                a[axis] + b[axis]
            };
            let half = (from + to) / 2;
            tree.items[from..to].select_nth_unstable_by(half - from, |a, b| {
                middle(*a).total_cmp(&middle(*b)).then(a.cmp(b))
            });
            let first = tree.nodes.len();
            tree.nodes.push(node(&tree.items[from..half], from));
            tree.nodes.push(node(&tree.items[half..to], half));
            tree.nodes[k].start = first as u32;
            tree.nodes[k].count = 0;
            open.extend([first, first + 1]);
        }
        tree
    }

    /// The item nearest to `p` no further than `reach`, by its squared distance (`None`: it does not
    /// count). Of two as near, the first. `guess`, one that may be near, makes it quicker, and
    /// changes nothing else.
    fn nearest(
        &self,
        p: Vec3,
        reach: f32,
        guess: Option<u32>,
        mut distance: impl FnMut(u32) -> Option<f32>,
    ) -> Option<u32> {
        let mut best = (reach * reach, u32::MAX);
        if let Some((d, i)) = guess.and_then(|i| Some((distance(i)?, i)))
            && d <= best.0
        {
            best = (d, i);
        }
        // (A box is left out only when it is clearly farther: rounding must not decide.)
        let farther = |d: f32, best: f32| d > best * (1.0 + 1e-4) + 1e-20;
        let mut stack = [(0.0f32, 0u32); 64];
        let mut top = usize::from(!self.nodes.is_empty());
        while top > 0 {
            top -= 1;
            let (d, k) = stack[top];
            if farther(d, best.0) {
                continue;
            }
            let n = self.nodes[k as usize];
            if n.count == 0 {
                let near = |k: u32| (self.nodes[k as usize].distance(p), k);
                let (a, b) = (near(n.start), near(n.start + 1));
                let (first, then) = if a.0 <= b.0 { (a, b) } else { (b, a) };
                for next in [then, first] {
                    if !farther(next.0, best.0) {
                        stack[top] = next;
                        top += 1;
                    }
                }
                continue;
            }
            for &i in &self.items[n.start as usize..(n.start + n.count) as usize] {
                let (lo, hi) = self.boxes[i as usize];
                if farther(box_distance(lo, hi, p), best.0) {
                    continue;
                }
                if let Some(d) = distance(i)
                    && (d < best.0 || (d == best.0 && i < best.1))
                {
                    best = (d, i);
                }
            }
        }
        (best.1 != u32::MAX).then_some(best.1)
    }

    /// Every item whose box is within `reach` of `p`.
    fn within(&self, p: Vec3, reach: f32, out: &mut Vec<u32>) {
        out.clear();
        let mut stack = [0u32; 64];
        let mut top = usize::from(!self.nodes.is_empty());
        while top > 0 {
            top -= 1;
            let n = self.nodes[stack[top] as usize];
            if n.distance(p) > reach * reach {
                continue;
            }
            if n.count == 0 {
                stack[top] = n.start;
                stack[top + 1] = n.start + 1;
                top += 2;
            } else {
                out.extend(&self.items[n.start as usize..(n.start + n.count) as usize]);
            }
        }
    }
}

/// A place along the curve.
#[derive(Debug, Clone, Copy)]
struct Post {
    at: Vec3,
    normal: Vec3,
    /// The way the curve runs, and what lies to its left.
    ahead: Vec3,
    left: Vec3,
    /// Half the ribbon's width.
    half: f32,
    /// How far along it is, in the ribbon's widths.
    along: f32,
    opacity: f32,
}

/// From one post to the next.
#[derive(Debug, Clone, Copy)]
struct Link {
    a: u32,
    b: u32,
    /// Nothing comes before `a`, or after `b`.
    first: bool,
    last: bool,
}

/// The curve of a stroke's path on the surface, and its symmetric copies.
#[derive(Debug, Default)]
struct Curve {
    posts: Vec<Post>,
    links: Vec<Link>,
    /// Links of one copy, and the copies' length in widths.
    per_copy: usize,
    total: f32,
    tree: Tree,
    closed: bool,
}

impl Curve {
    fn new(stroke: &Stroke) -> Curve {
        let brush = stroke.brush.sanitized();
        let path = stroke.options.path.as_ref();
        let closed = path.is_some_and(|p| p.is_loop());
        let samples = distinct(&stroke.samples);
        let n = samples.len();
        if n < 2 {
            return Curve::default();
        }
        // (What is filled is a loop, also where its curve leaves the surface: straight across.)
        let bridged = closed && path.is_some_and(|p| p.shape == PathShape::Fill);
        let joined = |i: usize| i > 0 && (bridged || !samples[i].segment_start);
        let whole = (1..n).all(joined);
        // A closed path comes back to its first sample: they are one.
        let closed = closed && whole;
        let same = closed
            && samples[0].position.distance(samples[n - 1].position)
                <= 1e-4 * samples[0].position.distance(samples[1].position).max(1e-9);
        let n = if same { n - 1 } else { n };
        let ring = closed && n > 2;
        let position = |i: usize| samples[i].position;
        let mut posts: Vec<Post> = Vec::with_capacity(n);
        let mut along = 0.0f32;
        for (i, sample) in samples.iter().enumerate().take(n) {
            let before = if i == 0 {
                ring.then(|| position(n - 1))
            } else {
                joined(i).then(|| position(i - 1))
            };
            let after = if i + 1 == n {
                ring.then(|| position(0))
            } else {
                joined(i + 1).then(|| position(i + 1))
            };
            let here = position(i);
            let normal = sample.normal.normalize_or(Vec3::Y);
            let way = |v: Vec3| v.normalize_or_zero();
            let ahead = before.map_or(Vec3::ZERO, |b| way(here - b))
                + after.map_or(Vec3::ZERO, |a| way(a - here));
            let ahead =
                (ahead - normal * ahead.dot(normal)).normalize_or(normal.any_orthonormal_vector());
            let half = sample.radius.unwrap_or(brush.radius).max(1e-6);
            if let (Some(b), Some(last)) = (before, posts.last()) {
                along += here.distance(b) / (half + last.half);
            }
            posts.push(Post {
                at: here,
                normal,
                ahead,
                left: normal.cross(ahead),
                half,
                along,
                opacity: sample.opacity.unwrap_or(1.0).clamp(0.0, 1.0),
            });
        }
        let mut links = Vec::with_capacity(n);
        for i in 1..n {
            if joined(i) {
                links.push(Link {
                    a: i as u32 - 1,
                    b: i as u32,
                    first: !ring && !joined(i - 1),
                    last: !ring && (i + 1 == n || !joined(i + 1)),
                });
            }
        }
        let mut total = along;
        if ring {
            // The last piece leads to a post of its own at the start, a whole way along.
            let (first, last) = (posts[0], posts[n - 1]);
            total += first.at.distance(last.at) / (first.half + last.half);
            posts.push(Post {
                along: total,
                ..first
            });
            links.push(Link {
                a: n as u32 - 1,
                b: n as u32,
                first: false,
                last: false,
            });
        }
        let center = Vec3::from(brush.symmetry.center);
        let (one, per_copy) = (posts.clone(), links.len());
        for (k, m) in brush.symmetry.transforms().into_iter().enumerate().skip(1) {
            let turned = |v: Vec3| m * v;
            let from = (k * one.len()) as u32;
            posts.extend(one.iter().map(|p| Post {
                at: center + m * (p.at - center),
                normal: turned(p.normal),
                ahead: turned(p.ahead),
                left: turned(p.left),
                ..*p
            }));
            let copy: Vec<Link> = links[..per_copy]
                .iter()
                .map(|l| Link {
                    a: l.a + from,
                    b: l.b + from,
                    ..*l
                })
                .collect();
            links.extend(copy);
        }
        let boxes: Vec<(Vec3, Vec3)> = links
            .iter()
            .map(|l| {
                let (a, b) = (posts[l.a as usize].at, posts[l.b as usize].at);
                (a.min(b), a.max(b))
            })
            .collect();
        Curve {
            tree: Tree::new(&boxes),
            posts,
            links,
            per_copy,
            total,
            closed: ring,
        }
    }

    fn ends(&self, link: u32) -> (&Post, &Post) {
        let l = self.links[link as usize];
        (&self.posts[l.a as usize], &self.posts[l.b as usize])
    }

    /// How far along link `link` (0-1) `p` is, not kept to its ends.
    fn share(&self, link: u32, p: Vec3) -> f32 {
        let (a, b) = self.ends(link);
        let d = b.at - a.at;
        (p - a.at).dot(d) / d.length_squared().max(1e-20)
    }

    /// The posts of a link mixed at `t`.
    fn between(&self, link: u32, t: f32) -> Post {
        let (a, b) = self.ends(link);
        let mix = |x: f32, y: f32| x + (y - x) * t;
        let normal = a.normal.lerp(b.normal, t).normalize_or(a.normal);
        let level = |v: Vec3, d: Vec3| (v - normal * v.dot(normal)).normalize_or(d);
        Post {
            at: a.at.lerp(b.at, t),
            normal,
            ahead: level(a.ahead.lerp(b.ahead, t), a.ahead),
            left: level(a.left.lerp(b.left, t), a.left),
            half: mix(a.half, b.half),
            along: mix(a.along, b.along),
            opacity: mix(a.opacity, b.opacity),
        }
    }
}

/// The samples without those that lie on the one before them.
fn distinct(samples: &[StrokeSample]) -> Vec<StrokeSample> {
    let mut out: Vec<StrokeSample> = Vec::with_capacity(samples.len());
    let size = samples
        .windows(2)
        .map(|w| w[0].position.distance(w[1].position))
        .fold(0.0f32, f32::max);
    for s in samples {
        match out.last() {
            Some(l) if !s.segment_start && l.position.distance(s.position) <= size * 1e-4 => {}
            _ => out.push(*s),
        }
    }
    out
}

/// What a piece lays on a texel: how much, and where its picture is read.
#[derive(Debug, Clone, Copy)]
struct Cell {
    texel: u32,
    /// Where pieces of a ribbon cross, the later one lies on top.
    order: u32,
    amount: f32,
    at: Vec2,
    /// The picture's right and up in the surface's tangent space (warped normal maps).
    axes: [Vec2; 2],
}

/// Where the paint of each channel comes from.
#[derive(Debug)]
enum Source {
    /// The material's values.
    Plain,
    Ribbon {
        mip: Arc<TextureMip>,
        ribbon: Ribbon,
        /// An alpha: its brightness is how solid it is.
        grey: bool,
    },
    /// Each channel's picture.
    Warp(Vec<Option<PreparedTexture>>),
}

/// What a laid stroke gives every texel it reaches.
#[derive(Debug)]
pub struct LaidPaint {
    values: Vec<(Channel, Vec4)>,
    erase: bool,
    /// By texel, then from the lowest to the topmost.
    cells: Vec<Cell>,
    source: Source,
}

/// Where a triangle's texels are in the world: the side of one.
fn texel_side(target: &PaintTarget<'_>, t: u32) -> f32 {
    let [a, b, c] = target.surface.triangle_positions(t);
    let world = (b - a).cross(c - a).length();
    let size = Vec2::new(target.map.width() as f32, target.map.height() as f32);
    let [u, v, w] = target.surface.triangle_uvs(t).map(|uv| uv * size);
    let texels = (v - u).perp_dot(w - u).abs();
    if texels > 1e-9 {
        (world / texels).sqrt()
    } else {
        0.0
    }
}

/// The shading normal at `p` of triangle `t`.
fn shading(target: &PaintTarget<'_>, t: u32, p: Vec3) -> Vec3 {
    facing_normal(
        target.surface.triangle_positions(t),
        target.surface.triangle_normals(t),
        p,
    )
}

/// Runs `f` for each of `triangles` that is of the target's Texture Set and not hidden, on several
/// threads, and puts what they give together in order.
fn over_triangles(
    target: &PaintTarget<'_>,
    setup: &StrokeSetup,
    triangles: &[u32],
    f: impl Fn(u32, &mut Vec<Cell>) + Sync,
) -> Vec<Cell> {
    let hidden = setup.options.hidden.as_ref();
    let wanted: Vec<u32> = triangles
        .iter()
        .copied()
        .filter(|&t| {
            target.surface.triangle_material[t as usize] == target.material
                && !target.map.samples_of(t).is_empty()
                && !hidden.is_some_and(|h| h.hides_triangle(target.surface, t))
        })
        .collect();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let part = 32;
    let mut parts: Vec<(usize, Vec<Cell>)> = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..threads.min(wanted.len().div_ceil(part)).max(1))
            .map(|_| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(some) = wanted.chunks(part).nth(k) else {
                            break;
                        };
                        let mut cells = Vec::new();
                        some.iter().for_each(|&t| f(t, &mut cells));
                        out.push((k, cells));
                    }
                    out
                })
            })
            .collect();
        jobs.into_iter()
            .flat_map(|j| j.join().unwrap_or_default())
            .collect()
    });
    parts.sort_unstable_by_key(|(k, _)| *k);
    parts.into_iter().flat_map(|(_, c)| c).collect()
}

/// Puts the cells in order (by texel, then by height) and keeps, of the samples of one texel, the
/// strongest at each height.
fn settle(mut cells: Vec<Cell>) -> Vec<Cell> {
    fn settled(mut cells: Vec<Cell>) -> Vec<Cell> {
        // (Stable: of two as strong, the one of the lower triangle.)
        cells.sort_by(|a, b| {
            (a.texel, a.order)
                .cmp(&(b.texel, b.order))
                .then(b.amount.total_cmp(&a.amount))
        });
        cells.dedup_by_key(|c| (c.texel, c.order));
        cells
    }
    cells.retain(|c| c.amount > 0.0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    if cells.len() < 50_000 || threads == 1 {
        return settled(cells);
    }
    // Each thread takes a range of texels with about as many cells as the others.
    let mut some: Vec<u32> = cells
        .iter()
        .step_by(cells.len() / 1024)
        .map(|c| c.texel)
        .collect();
    some.sort_unstable();
    let bound = |k: usize| match k {
        0 => 0,
        k if k == threads => u32::MAX,
        k => some[k * some.len() / threads],
    };
    let all = &cells;
    let parts: Vec<Vec<Cell>> = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..threads)
            .map(|k| {
                // (No texel has the highest number: a texture is smaller.)
                let range = bound(k)..bound(k + 1);
                scope.spawn(move || {
                    let own = all.iter().filter(|c| range.contains(&c.texel));
                    settled(own.copied().collect())
                })
            })
            .collect();
        jobs.into_iter()
            .map(|j| j.join().expect("sorting does not fail"))
            .collect()
    });
    parts.concat()
}

impl LaidPaint {
    /// What `stroke` lays on `target`.
    pub fn new(target: PaintTarget<'_>, stroke: &Stroke) -> LaidPaint {
        let setup = StrokeSetup::new(stroke);
        let empty = |values| LaidPaint {
            values,
            erase: false,
            cells: Vec::new(),
            source: Source::Plain,
        };
        let mut paint = if let Some(w) = &stroke.options.warp {
            warped(&target, &setup, w)
        } else {
            let shape = stroke.options.path.as_ref().map(|p| &p.shape);
            let curve = Curve::new(stroke);
            match shape {
                _ if curve.links.is_empty() => empty(Vec::new()),
                Some(PathShape::Ribbon { ribbon }) => {
                    laid_ribbon(&target, &setup, &curve, ribbon.sanitized())
                }
                Some(PathShape::Fill) => LaidPaint {
                    cells: filled(&target, &setup, &curve),
                    ..empty(Vec::new())
                },
                _ => empty(Vec::new()),
            }
        };
        paint.values = setup.values.clone();
        paint.erase = setup.tool == Tool::Erase;
        paint.cells = settle(paint.cells);
        paint
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// The channels it lays paint on, in the stroke's order.
    pub fn channels(&self) -> impl ExactSizeIterator<Item = Channel> + '_ {
        self.values.iter().map(|(c, _)| *c)
    }

    /// It takes paint away.
    pub fn erases(&self) -> bool {
        self.erase
    }

    /// The texels it reaches, in order, each with where its cells are.
    pub fn texels(&self) -> impl Iterator<Item = (u32, std::ops::Range<usize>)> + '_ {
        let mut from = 0;
        std::iter::from_fn(move || {
            let texel = self.cells.get(from)?.texel;
            let end = from
                + self.cells[from..]
                    .iter()
                    .take_while(|c| c.texel == texel)
                    .count();
            let range = from..end;
            from = end;
            Some((texel, range))
        })
    }

    /// What the cells of one texel lay on the stroke's channel `k` together: value times cover, and
    /// cover. The layer becomes `this + before * (1 - cover)` (erasing: only the second part).
    pub fn value(&self, k: usize, cells: std::ops::Range<usize>) -> Vec4 {
        let mut out = Vec4::ZERO;
        for c in &self.cells[cells] {
            let (v, cover) = self.read(k, c);
            let m = (c.amount * cover).clamp(0.0, 1.0);
            out = out * (1.0 - m) + v.extend(1.0) * m;
        }
        out
    }

    fn read(&self, k: usize, c: &Cell) -> (Vec3, f32) {
        let (channel, value) = self.values[k];
        let value = value.truncate();
        match &self.source {
            Source::Plain => (value, 1.0),
            Source::Ribbon { mip, ribbon, grey } => {
                let v = mip.sample(c.at, ribbon.wraps());
                let cover = if *grey { v.x } else { v.w };
                let shade = v.truncate().dot(Vec3::new(0.2126, 0.7152, 0.0722));
                let v = match channel {
                    c if c.is_color() && ribbon.colors && !grey => v.truncate(),
                    Channel::Height if ribbon.relief && !grey => value * shade,
                    _ => value,
                };
                (v, cover)
            }
            Source::Warp(textures) => match &textures[k] {
                None => (value, 1.0),
                Some(t) => {
                    let (v, cover) = t.value(&TextureCoords {
                        at: [c.at, Vec2::ZERO, Vec2::ZERO],
                        weight: [1.0, 0.0, 0.0],
                        cover: 1.0,
                        axes: [c.axes, [Vec2::X, Vec2::Y], [Vec2::X, Vec2::Y]],
                    });
                    (v.truncate(), cover)
                }
            },
        }
    }

    /// Lays it on a layer. Returns what changed.
    pub fn apply(&self, width: u32, layer: &mut LayerRaster) -> DirtyRect {
        let mut dirty = DirtyRect::EMPTY;
        let channels: Vec<Channel> = self.channels().collect();
        let mut buffers = layer.channels_mut(&channels);
        for (texel, cells) in self.texels() {
            for (k, buffer) in buffers.iter_mut().enumerate() {
                let paint = self.value(k, cells.clone());
                let before = &mut buffer[texel as usize];
                *before *= 1.0 - paint.w;
                if !self.erase {
                    *before += paint;
                }
            }
            dirty.include(texel % width, texel / width);
        }
        dirty
    }
}

/// How far the quick mask and the grain let a stroke paint a place.
struct Limits<'a> {
    eval: StrokeEval<'a>,
    dab: Dab,
    size: (u32, u32),
    on: bool,
}

impl<'a> Limits<'a> {
    fn new(target: PaintTarget<'a>, setup: &'a StrokeSetup) -> Self {
        Limits {
            on: setup.options.mask.is_some() || setup.grain.is_some(),
            eval: StrokeEval::new(setup, target),
            size: (target.map.width(), target.map.height()),
            dab: Dab {
                center: Vec3::ZERO,
                normal: Vec3::Y,
                view_dir: -Vec3::Y,
                radius: 1.0,
                flow: 1.0,
                right: Vec3::X,
                up: Vec3::Z,
                aspect: 1.0,
                travel: Vec3::ZERO,
                fill: true,
                travel_view: Vec2::ZERO,
                opacity: 1.0,
                shape: 0,
                vary: [0.0; 5],
            },
        }
    }

    fn at(&self, p: Vec3, texel: u32, t: u32) -> f32 {
        if !self.on {
            return 1.0;
        }
        let (w, h) = self.size;
        let uv = Vec2::new(
            ((texel % w) as f32 + 0.5) / w as f32,
            ((texel / w) as f32 + 0.5) / h as f32,
        );
        self.eval.limit(p, uv, &self.dab, t)
    }
}

/// The triangles within `reach` of the curve's links, in order.
fn near(target: &PaintTarget<'_>, curve: &Curve, reach: impl Fn(&Post, &Post) -> f32) -> Vec<u32> {
    let mut seen = vec![false; target.surface.triangles.len()];
    for k in 0..curve.links.len() as u32 {
        let (a, b) = curve.ends(k);
        let half = a.at.distance(b.at) * 0.5;
        target
            .bvh
            .for_each_in_sphere((a.at + b.at) * 0.5, half + reach(a, b), |t| {
                seen[t as usize] = true;
            });
    }
    (0..seen.len() as u32)
        .filter(|t| seen[*t as usize])
        .collect()
}

/// Where one strand of a ribbon passes a point.
struct Strand {
    /// The first of its links that are near.
    first: u32,
    /// The closest: how far away it is (squared), which link, and how far along that.
    best: (f32, u32, f32),
}

fn laid_ribbon(
    target: &PaintTarget<'_>,
    setup: &StrokeSetup,
    curve: &Curve,
    ribbon: Ribbon,
) -> LaidPaint {
    let nothing = LaidPaint {
        values: Vec::new(),
        erase: false,
        cells: Vec::new(),
        source: Source::Plain,
    };
    let Some((w, h)) = ribbon.picture.size(target.images) else {
        return nothing;
    };
    let proportion = w as f32 / h as f32;
    // The picture as fine as the finest texels under it are.
    let triangles = near(target, curve, |a, b| a.half.max(b.half) * 1.5);
    let mut sides: Vec<f32> = triangles
        .iter()
        .filter(|t| target.surface.triangle_material[**t as usize] == target.material)
        .map(|t| texel_side(target, *t))
        .filter(|s| *s > 0.0)
        .collect();
    sides.sort_unstable_by(f32::total_cmp);
    let Some(&side) = sides.get(sides.len() / 4) else {
        return nothing;
    };
    let widest = curve.posts.iter().map(|p| p.half).fold(0.0, f32::max);
    let finer = h as f32 * side / (2.0 * widest);
    let level = target.images.level(ribbon.picture, finer);
    let Some(mip) = target.images.mip(ribbon.key(level)) else {
        return nothing;
    };
    let limits = Limits::new(*target, setup);
    let cells = over_triangles(target, setup, &triangles, |t, out| {
        let texel = texel_side(target, t).max(1e-9);
        let mut links = Vec::new();
        let mut strands: Vec<Strand> = Vec::new();
        for s in target.map.samples_of(t) {
            let p = s.position;
            let normal = shading(target, t, p);
            curve.tree.within(p, widest * 1.5 + texel, &mut links);
            links.sort_unstable();
            // Links that follow each other are one strand of the ribbon: the point is where
            // it is closest. Strands that cross lie over each other in the order of the path.
            strands.clear();
            let mut k = 0;
            while k < links.len() {
                let mut best: Option<(f32, u32, f32)> = None;
                let first = links[k];
                let mut last = first;
                while k < links.len() && links[k] <= last + 1 {
                    let l = links[k];
                    if l != last && (l as usize).is_multiple_of(curve.per_copy) {
                        break;
                    }
                    last = l;
                    k += 1;
                    let share = curve.share(l, p);
                    let post = curve.between(l, share.clamp(0.0, 1.0));
                    if normal.dot(post.normal) <= setup.cos_limit {
                        continue;
                    }
                    let d = (p - post.at).length_squared();
                    if best.is_none_or(|(least, _, _)| d < least) {
                        best = Some((d, l, share));
                    }
                }
                let Some(best) = best else { continue };
                // A closed curve's end follows on its start.
                let copy = |l: u32| l as usize / curve.per_copy;
                let begun = strands.iter_mut().find(|s| {
                    curve.closed
                        && copy(s.first) == copy(last)
                        && (s.first as usize).is_multiple_of(curve.per_copy)
                        && (last as usize + 1).is_multiple_of(curve.per_copy)
                });
                match begun {
                    Some(s) if best.0 < s.best.0 => s.best = best,
                    Some(_) => {}
                    None => strands.push(Strand { first, best }),
                }
            }
            for &Strand {
                best: (_, l, share),
                ..
            } in &strands
            {
                let link = curve.links[l as usize];
                let post = curve.between(l, share.clamp(0.0, 1.0));
                let d = p - post.at;
                let above = d.dot(post.normal);
                if above.abs() > post.half {
                    continue;
                }
                let flat = d - post.normal * above;
                let sideways = flat.dot(post.left);
                // Beyond an end the ribbon is cut straight; round a corner it is as wide as
                // everywhere.
                let past = (share < 0.0 && link.first) || (share > 1.0 && link.last);
                let off = if past {
                    sideways
                } else {
                    flat.length().copysign(sideways)
                };
                // How far within the ends it is.
                let (a, b) = curve.ends(l);
                let length = a.at.distance(b.at);
                let mut within = f32::INFINITY;
                if link.first {
                    within = within.min(share * length);
                }
                if link.last {
                    within = within.min((1.0 - share) * length);
                }
                let mut amount = ((post.half - off.abs()) / texel + 0.5).clamp(0.0, 1.0)
                    * (within / texel + 0.5).clamp(0.0, 1.0);
                if amount <= 0.0 {
                    continue;
                }
                let Some(u) = ribbon.place(post.along, curve.total, proportion, curve.closed)
                else {
                    continue;
                };
                let v = (off / post.half * 0.5 + 0.5).clamp(0.0, 1.0);
                let v = if ribbon.flip[1] { 1.0 - v } else { v };
                amount *= setup.opacity * post.opacity * limits.at(p, s.texel, t);
                out.push(Cell {
                    texel: s.texel,
                    order: l,
                    amount,
                    at: Vec2::new(u, v),
                    axes: [Vec2::X, Vec2::Y],
                });
            }
        }
    });
    LaidPaint {
        cells,
        source: Source::Ribbon {
            mip,
            grey: matches!(ribbon.picture, TextureSource::Builtin(_)),
            ribbon,
        },
        ..nothing
    }
}

/// The surface inside the curve of a closed path. Next to the curve each point is inside or not by
/// the side of the curve it is on; from there the inside spreads from triangle to triangle.
fn filled(target: &PaintTarget<'_>, setup: &StrokeSetup, curve: &Curve) -> Vec<Cell> {
    let mut cells = Vec::new();
    // (Two points go round nothing.)
    if !curve.closed {
        return cells;
    }
    let limits = Limits::new(*target, setup);
    for copy in 0..curve.links.len() / curve.per_copy.max(1) {
        cells.extend(filled_copy(target, setup, curve, copy, &limits));
    }
    cells
}

fn filled_copy(
    target: &PaintTarget<'_>,
    setup: &StrokeSetup,
    curve: &Curve,
    copy: usize,
    limits: &Limits<'_>,
) -> Vec<Cell> {
    let links = copy * curve.per_copy..(copy + 1) * curve.per_copy;
    let inner = inner_sides(curve, links.clone());
    let link = |k: u32| (links.start + k as usize) as u32;
    let boxes: Vec<(Vec3, Vec3)> = (0..links.len() as u32)
        .map(|k| {
            let (a, b) = curve.ends(link(k));
            (a.at.min(b.at), a.at.max(b.at))
        })
        .collect();
    let tree = Tree::new(&boxes);
    let longest = (0..links.len() as u32)
        .map(|k| {
            let (a, b) = curve.ends(link(k));
            a.at.distance(b.at)
        })
        .fold(0.0f32, f32::max);
    let widest = curve.posts.iter().map(|p| p.half).fold(0.0, f32::max);
    let soft = 2.0 * widest * (1.0 - setup.hardness);
    let band = (0.6 * longest).max(0.5 * soft);
    // How far inside the curve a point is (negative outside), by the piece of it closest to it.
    let inside = |p: Vec3, normal: Vec3, reach: f32| -> Option<(f32, f32)> {
        let k = tree.nearest(p, reach, None, |k| {
            let t = curve.share(link(k), p).clamp(0.0, 1.0);
            let (a, b) = curve.ends(link(k));
            if normal.dot(a.normal.lerp(b.normal, t)) <= 0.0 {
                return None;
            }
            Some((p - a.at.lerp(b.at, t)).length_squared())
        })?;
        let share = curve.share(link(k), p);
        let post = curve.between(link(k), share.clamp(0.0, 1.0));
        let d = p - post.at;
        let flat = d - post.normal * d.dot(post.normal);
        // (At a corner both pieces' sides count: the post's left is between them.)
        let (a, b) = curve.ends(link(k));
        let left = if (0.0..=1.0).contains(&share) {
            post.normal.cross(b.at - a.at)
        } else {
            // (Not its `left`: that of a mirrored copy is mirrored, and lies on its right.)
            post.normal.cross(post.ahead)
        };
        let side = if flat.dot(left) * inner[k as usize] < 0.0 {
            -1.0
        } else {
            1.0
        };
        // Between two parts of the inside there is no edge.
        let d = if inner[k as usize] == 0.0 {
            f32::INFINITY
        } else {
            flat.length() * side
        };
        Some((d, post.opacity))
    };
    let mut state = vec![0u8; target.surface.triangles.len()];
    const EDGE: u8 = 1;
    const INSIDE: u8 = 2;
    const SEEN: u8 = 3;
    for k in 0..links.len() as u32 {
        let (a, b) = curve.ends(link(k));
        let normal = a.normal + b.normal;
        let half = a.at.distance(b.at) * 0.5;
        target
            .bvh
            .for_each_in_sphere((a.at + b.at) * 0.5, half + band, |t| {
                if target.surface.face_normal(t).dot(normal) > 0.0 {
                    state[t as usize] = EDGE;
                }
            });
    }
    // The triangles next to one, over its sides.
    let beside = |t: u32, out: &mut Vec<u32>| {
        out.clear();
        let [a, b, c] = target.surface.triangle_positions(t);
        let size = (b - a).length().max((c - b).length()).max((a - c).length());
        for (p, q) in [(a, b), (b, c), (c, a)] {
            for at in [0.5, 0.21, 0.79] {
                target
                    .bvh
                    .for_each_in_sphere(p.lerp(q, at), size * 1e-4 + 1e-7, |n| {
                        if n != t && !out.contains(&n) {
                            out.push(n);
                        }
                    });
            }
        }
    };
    let far = f32::MAX.sqrt() * 0.5;
    let says = |t: u32| -> bool {
        let [a, b, c] = target.surface.triangle_positions(t);
        inside((a + b + c) / 3.0, target.surface.face_normal(t), far).is_some_and(|(d, _)| d > 0.0)
    };
    let edge: Vec<u32> = (0..state.len() as u32)
        .filter(|t| state[*t as usize] == EDGE)
        .collect();
    // Where the edge ends, and whether it says that is inside. A part is inside when most of the
    // places the edge leads into it from say so.
    let mut around = Vec::new();
    let mut doors: Vec<(u32, bool)> = Vec::new();
    for &t in &edge {
        beside(t, &mut around);
        for &n in &around {
            if state[n as usize] == 0 {
                doors.push((n, says(n)));
            }
        }
    }
    doors.sort_unstable();
    doors.dedup();
    let said: HashMap<u32, bool> = doors.iter().copied().collect();
    let outside = doors.iter().filter(|d| !d.1).count();
    for &(door, _) in doors.iter().filter(|d| d.1) {
        if state[door as usize] != 0 {
            continue;
        }
        let (mut part, mut votes) = (vec![door], [0usize; 2]);
        state[door as usize] = SEEN;
        let mut k = 0;
        while k < part.len() {
            let t = part[k];
            k += 1;
            if let Some(&yes) = said.get(&t) {
                votes[usize::from(yes)] += 1;
                // (Most of the outside's places are reached: this is it.)
                if votes[0] > votes[1] + outside / 2 {
                    break;
                }
            }
            beside(t, &mut around);
            for &n in &around {
                if state[n as usize] == 0 {
                    state[n as usize] = SEEN;
                    part.push(n);
                }
            }
        }
        if votes[1] >= votes[0] && k == part.len() {
            part.iter().for_each(|t| state[*t as usize] = INSIDE);
        }
    }
    let triangles: Vec<u32> = (0..state.len() as u32)
        .filter(|t| matches!(state[*t as usize], EDGE | INSIDE))
        .collect();
    let opacity = curve.posts.first().map_or(1.0, |p| p.opacity);
    over_triangles(target, setup, &triangles, |t, out| {
        let whole = state[t as usize] == INSIDE;
        let texel = texel_side(target, t).max(1e-9);
        let width = soft.max(texel);
        for s in target.map.samples_of(t) {
            let p = s.position;
            let (amount, opacity) = if whole {
                (1.0, opacity)
            } else {
                let normal = shading(target, t, p);
                match inside(p, normal, far) {
                    Some((d, o)) => {
                        let x = (d / width + 0.5).clamp(0.0, 1.0);
                        (x * x * (3.0 - 2.0 * x), o)
                    }
                    None => continue,
                }
            };
            let amount = amount * setup.opacity * opacity * limits.at(p, s.texel, t);
            out.push(Cell {
                texel: s.texel,
                order: 0,
                amount,
                at: Vec2::ZERO,
                axes: [Vec2::X, Vec2::Y],
            });
        }
    })
}

/// For each of the curve's `links`, which side of it is inside: 1 its left, -1 its right, 0 both
/// (it lies within the inside).
fn inner_sides(curve: &Curve, links: std::ops::Range<usize>) -> Vec<f32> {
    let points: Vec<(Vec3, Vec3)> = links
        .clone()
        .map(|l| curve.ends(l as u32).0)
        .map(|p| (p.at, p.normal))
        .collect();
    let n = points.len();
    let middle = points.iter().map(|p| p.0).sum::<Vec3>() / n.max(1) as f32;
    let area: Vec3 = (0..n)
        .map(|k| (points[k].0 - middle).cross(points[(k + 1) % n].0 - middle))
        .sum::<Vec3>()
        * 0.5;
    let out = points
        .iter()
        .map(|p| p.1)
        .sum::<Vec3>()
        .normalize_or(area.normalize_or(Vec3::Y));
    // Seen from above, along the way the surface faces on average.
    let (right, up) = out.any_orthonormal_pair();
    let flat: Vec<Vec2> = points
        .iter()
        .map(|p| Vec2::new((p.0 - middle).dot(right), (p.0 - middle).dot(up)))
        .collect();
    let crosses = {
        let boxes: Vec<(Vec3, Vec3)> = (0..n)
            .map(|k| {
                let (a, b) = (flat[k], flat[(k + 1) % n]);
                (a.min(b).extend(0.0), a.max(b).extend(0.0))
            })
            .collect();
        let tree = Tree::new(&boxes);
        let mut near = Vec::new();
        (0..n).any(|k| {
            let (a, b) = (flat[k], flat[(k + 1) % n]);
            let m = ((a + b) * 0.5).extend(0.0);
            tree.within(m, a.distance(b) * 0.5, &mut near);
            near.iter().any(|&j| {
                let j = j as usize;
                let apart = k.abs_diff(j);
                if apart <= 1 || apart == n - 1 {
                    return false;
                }
                let (c, d) = (flat[j], flat[(j + 1) % n]);
                let side = |p: Vec2, q: Vec2, r: Vec2| (q - p).perp_dot(r - p);
                side(a, b, c) * side(a, b, d) < 0.0 && side(c, d, a) * side(c, d, b) < 0.0
                    // (Two sides of the model that lie over each other do not cross.)
                    && points[k].0.distance(points[j].0) < 4.0 * a.distance(b).max(c.distance(d))
            })
        })
    };
    let turn = if out.dot(area) < 0.0 { -1.0 } else { 1.0 };
    if !crosses {
        return vec![turn; n];
    }
    // It crosses itself: each piece by how often the curve goes round what is beside it.
    let winding = |p: Vec2| -> i32 {
        (0..n)
            .map(|k| {
                let (a, b) = (flat[k], flat[(k + 1) % n]);
                let side = (b - a).perp_dot(p - a);
                if a.y <= p.y && b.y > p.y && side > 0.0 {
                    1
                } else if a.y > p.y && b.y <= p.y && side < 0.0 {
                    -1
                } else {
                    0
                }
            })
            .sum()
    };
    (0..n)
        .map(|k| {
            let (a, b) = (flat[k], flat[(k + 1) % n]);
            let left = (b - a).perp().normalize_or_zero() * a.distance(b) * 0.02;
            let m = (a + b) * 0.5;
            match (winding(m + left) != 0, winding(m - left) != 0) {
                (true, true) => 0.0,
                (true, false) => 1.0,
                (false, true) => -1.0,
                (false, false) => turn,
            }
        })
        .collect()
}

/// A warped picture's sheet, cut into triangles.
struct Sheet {
    at: Vec<Vec3>,
    normal: Vec<Vec3>,
    /// Place in the picture, 0-1 from its lower left.
    st: Vec<Vec2>,
    triangles: Vec<[u32; 3]>,
    tree: Tree,
}

impl Sheet {
    fn new(grid: &WarpGrid, ground: &Ground<'_>) -> Sheet {
        let fine = 96u32.div_ceil(grid.columns.max(grid.rows)).clamp(6, 24);
        let (w, h) = (grid.columns * fine, grid.rows * fine);
        let mut sheet = Sheet {
            at: Vec::new(),
            normal: Vec::new(),
            st: Vec::new(),
            triangles: Vec::new(),
            tree: Tree::default(),
        };
        for y in 0..=h {
            for x in 0..=w {
                let st = Vec2::new(x as f32 / w as f32, y as f32 / h as f32);
                let (p, n) = grid.sheet(ground, st.x, st.y);
                sheet.at.push(p);
                sheet.normal.push(n);
                sheet.st.push(st);
            }
        }
        for y in 0..h {
            for x in 0..w {
                let a = y * (w + 1) + x;
                let (b, c, d) = (a + 1, a + w + 2, a + w + 1);
                sheet.triangles.extend([[a, b, c], [a, c, d]]);
            }
        }
        let boxes: Vec<(Vec3, Vec3)> = sheet
            .triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| sheet.at[i as usize]);
                (a.min(b).min(c), a.max(b).max(c))
            })
            .collect();
        sheet.tree = Tree::new(&boxes);
        sheet
    }
}

/// `m` as a row for each of the picture's directions: how a step on the surface moves over it.
fn gradients(e1: Vec3, e2: Vec3, st1: Vec2, st2: Vec2) -> Option<(Vec3, Vec3)> {
    let det = st1.perp_dot(st2);
    if det.abs() < 1e-20 {
        return None;
    }
    // How the place moves with the picture's coordinates.
    let ds = (e1 * st2.y - e2 * st1.y) / det;
    let dt = (e2 * st1.x - e1 * st2.x) / det;
    Some((ds, dt))
}

fn warped(target: &PaintTarget<'_>, setup: &StrokeSetup, w: &WarpedPicture) -> LaidPaint {
    let nothing = LaidPaint {
        values: Vec::new(),
        erase: false,
        cells: Vec::new(),
        source: Source::Plain,
    };
    if w.grid.validate().is_err() {
        return nothing;
    }
    let ground = Ground::new(target.surface, target.bvh);
    let sheet = Sheet::new(&w.grid, &ground);
    let reach = w.grid.reach(&ground);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let part = sheet.triangles.len().div_ceil(threads).max(1);
    let near: Vec<Vec<u32>> = std::thread::scope(|scope| {
        let jobs: Vec<_> = sheet
            .triangles
            .chunks(part)
            .map(|part| {
                let at = &sheet.at;
                scope.spawn(move || {
                    let mut seen = vec![false; target.surface.triangles.len()];
                    for t in part {
                        let [a, b, c] = t.map(|i| at[i as usize]);
                        let m = (a + b + c) / 3.0;
                        let r = m.distance(a).max(m.distance(b)).max(m.distance(c));
                        target
                            .bvh
                            .for_each_in_sphere(m, r + reach, |t| seen[t as usize] = true);
                    }
                    (0..seen.len() as u32)
                        .filter(|t| seen[*t as usize])
                        .collect()
                })
            })
            .collect();
        jobs.into_iter()
            .map(|j| j.join().expect("searching does not fail"))
            .collect()
    });
    let mut triangles = near.concat();
    triangles.sort_unstable();
    triangles.dedup();
    let mut sides: Vec<f32> = triangles
        .iter()
        .filter(|t| target.surface.triangle_material[**t as usize] == target.material)
        .map(|t| texel_side(target, *t))
        .filter(|s| *s > 0.0)
        .collect();
    sides.sort_unstable_by(f32::total_cmp);
    let Some(&side) = sides.get(sides.len() / 4) else {
        return nothing;
    };
    // Over the grid the picture is laid as over a UV tile: a tile as wide as the grid.
    let across = w.grid.size[0] * ground.size() / side;
    let ctx = TextureContext {
        bounds_min: ground.lo,
        bounds_max: ground.hi,
        tile: [across.round().clamp(1.0, 65536.0) as u32; 2],
        texel_world: side,
    };
    let placement = w.placement.over_a_tile();
    let prepared = placement.prepare(&ctx);
    let textures: Vec<Option<PreparedTexture>> = setup
        .values
        .iter()
        .map(|(c, _)| {
            w.channels
                .get(c)
                .and_then(|t| t.prepare(Some(*c), &placement, &ctx, target.images))
        })
        .collect();
    let shape = w.shape.map(|s| {
        let whole = SurfaceTexture {
            component: match s.component {
                Component::Color => Component::Alpha,
                c => c,
            },
            ..s
        };
        whole.prepare(None, &placement, &ctx, target.images)
    });
    // (Its picture is missing: nothing is there.)
    if matches!(shape, Some(None)) {
        return nothing;
    }
    let shape = shape.flatten();
    let widest = placement.max_angle_deg.clamp(0.0, 90.0);
    let cos_limit = widest.to_radians().cos().max(0.0);
    let limits = Limits::new(*target, setup);
    let cells = over_triangles(target, setup, &triangles, |t, out| {
        let texel = texel_side(target, t).max(1e-9);
        let mut last = None;
        for s in target.map.samples_of(t) {
            let p = s.position;
            let normal = shading(target, t, p);
            // (Beside the last one it is mostly the same triangle, or the next.)
            let nearest = sheet.tree.nearest(p, reach, last, |k| {
                let [a, b, c] = sheet.triangles[k as usize].map(|i| sheet.at[i as usize]);
                Some((closest_point_on_triangle(p, a, b, c) - p).length_squared())
            });
            last = nearest.or(last);
            let Some(k) = nearest else { continue };
            let corners = sheet.triangles[k as usize].map(|i| i as usize);
            let [a, b, c] = corners.map(|i| sheet.at[i]);
            let on = closest_point_on_triangle(p, a, b, c);
            let bary = barycentric(on, a, b, c);
            let mix = |v: [Vec3; 3]| v[0] * bary.x + v[1] * bary.y + v[2] * bary.z;
            let out_of = mix(corners.map(|i| sheet.normal[i])).normalize_or(normal);
            let faces = normal.dot(out_of);
            if faces <= cos_limit {
                continue;
            }
            let st = corners.map(|i| sheet.st[i]);
            let Some((ds, dt)) = gradients(b - a, c - a, st[1] - st[0], st[2] - st[0]) else {
                continue;
            };
            let mut at = st[0] * bary.x + st[1] * bary.y + st[2] * bary.z;
            // Beside the sheet, the picture goes on as it does at its edge.
            let off = p - on;
            let off = off - out_of * off.dot(out_of);
            let (ls, lt) = (ds.length().max(1e-12), dt.length().max(1e-12));
            for (k, step, l) in [(0, ds, ls), (1, dt, lt)] {
                let beyond = off.dot(step) / (l * l);
                if (at[k] < 1e-4 && beyond < 0.0) || (at[k] > 1.0 - 1e-4 && beyond > 0.0) {
                    at[k] += beyond;
                }
            }
            let inside = |v: f32, l: f32| (v.min(1.0 - v) * l / texel + 0.5).clamp(0.0, 1.0);
            // Fades over the last tenth of its reach.
            let height = (p - on).dot(out_of).abs() / reach;
            let mut amount = inside(at.x, ls)
                * inside(at.y, lt)
                * ((1.0 - height) * 10.0).clamp(0.0, 1.0)
                * ((faces - cos_limit) / 0.05).clamp(0.0, 1.0);
            if amount <= 0.0 {
                continue;
            }
            // The picture's directions as the surface's tangent space has them.
            let w = target.map.barycentric(target.surface, t, s.texel);
            let tangent = target.surface.interpolate_tangent(t, w);
            let side = if tangent.w < 0.0 { -1.0 } else { 1.0 };
            let along = tangent.truncate();
            let along =
                (along - normal * normal.dot(along)).normalize_or(normal.any_orthonormal_vector());
            let other = normal.cross(along) * side;
            let flat = |v: Vec3| Vec2::new(v.dot(along), v.dot(other));
            let (place, right, up) = prepared.turned(
                at - prepared.center.truncate(),
                flat(ds / ls),
                flat(dt / lt),
            );
            if let Some(shape) = &shape {
                let (v, cover) = shape.value(&TextureCoords {
                    at: [place, Vec2::ZERO, Vec2::ZERO],
                    weight: [1.0, 0.0, 0.0],
                    cover: 1.0,
                    axes: [[Vec2::X, Vec2::Y]; 3],
                });
                amount *= v.x.clamp(0.0, 1.0) * cover;
            }
            amount *= setup.opacity * limits.at(p, s.texel, t);
            out.push(Cell {
                texel: s.texel,
                order: 0,
                amount,
                at: place,
                axes: [right, up],
            });
        }
    });
    LaidPaint {
        cells,
        source: Source::Warp(textures),
        ..nothing
    }
}

fn barycentric(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let (v0, v1, v2) = (b - a, c - a, p - a);
    let (d00, d01, d11) = (v0.dot(v0), v0.dot(v1), v1.dot(v1));
    let (d20, d21) = (v2.dot(v0), v2.dot(v1));
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1e-30 {
        return Vec3::X;
    }
    let v = ((d11 * d20 - d01 * d21) / denom).clamp(0.0, 1.0);
    let w = ((d00 * d21 - d01 * d20) / denom).clamp(0.0, 1.0 - v);
    Vec3::new(1.0 - v - w, v, w)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small triangles all over the place, some of them twice.
    fn triangles(n: u32) -> Vec<[Vec3; 3]> {
        let mut x = 7u32;
        let mut roll = || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut place = |size: f32| Vec3::new(roll(), roll(), roll()) * size;
        (0..n)
            .map(|_| {
                let a = place(1.0);
                [a, a + place(0.1), a + place(0.1)]
            })
            .flat_map(|t| [t, t])
            .collect()
    }

    #[test]
    fn the_nearest_is_found_whatever_is_guessed() {
        let all = triangles(300);
        let boxes: Vec<(Vec3, Vec3)> = all
            .iter()
            .map(|[a, b, c]| (a.min(*b).min(*c), a.max(*b).max(*c)))
            .collect();
        let tree = Tree::new(&boxes);
        for (k, [p, ..]) in triangles(200).into_iter().enumerate() {
            let p = p * 1.4 - Vec3::splat(0.2);
            let distance = |i: u32| {
                let [a, b, c] = all[i as usize];
                Some((closest_point_on_triangle(p, a, b, c) - p).length_squared())
            };
            for reach in [0.05, 0.3, 10.0] {
                let slow = (0..all.len() as u32)
                    .map(|i| (distance(i).unwrap_or(f32::MAX), i))
                    .filter(|(d, _)| *d <= reach * reach)
                    .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
                    .map(|(_, i)| i);
                for guess in [None, slow, Some((k * 7) as u32 % 600)] {
                    assert_eq!(
                        tree.nearest(p, reach, guess, distance),
                        slow,
                        "{p} {guess:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn many_cells_are_settled_as_few_are() {
        let cell = |k: u32| Cell {
            texel: k.wrapping_mul(2_654_435_761) % 30_000,
            order: k % 3,
            amount: (k % 7) as f32 / 7.0,
            at: Vec2::new(k as f32, 0.0),
            axes: [Vec2::X, Vec2::Y],
        };
        let many = settle((0..200_000).map(cell).collect());
        let mut few: Vec<Cell> = Vec::new();
        for from in (0..30_000).step_by(3_000) {
            let part = (0..200_000)
                .map(cell)
                .filter(|c| (from..from + 3_000).contains(&c.texel));
            few.extend(settle(part.collect()));
        }
        let of = |c: &Cell| (c.texel, c.order, c.amount, c.at.x);
        assert!(many.iter().map(of).eq(few.iter().map(of)));
        assert!(many.len() > 60_000);
    }
}
