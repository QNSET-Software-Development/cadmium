//! Tiled materials: how far each of them is what is seen of a Texture Set, and one repeat of it by
//! itself. A game's shader puts the two together again ([`Lie`]), at a detail the Texture Set's own
//! textures do not have room for.
//!
//! The *weight* of a tiled material at a texel is how much of the result there is its own: what it
//! covers, less what the layers above it cover. Everything else (paint, decals, the layers below
//! where it is thin) is the *unique* part, whose share is what the weights leave of 1.

use crate::{HEIGHT_NORMAL_SCALE, Op, SetEvaluator, Src, surface_plain};
use cadmium_document::{Layer, LayerContent, LayerId, TextureSet};
use cadmium_graph::{Prepared as PreparedGraph, Program, Setting};
use cadmium_material::Channel;
use cadmium_material::normal::{reoriented_base, reoriented_blend};
use cadmium_painting::{
    DirtyRect, ImageLibrary, TextureContext, TextureCoords, TexturePlacement, TexturePoint,
    TextureProjection,
};
use glam::{Vec2, Vec3, Vec4};
use std::collections::{BTreeMap, HashMap};

/// The most tiled materials a Texture Set has: two pictures of four weights.
pub const MAX_TILED: usize = 8;

/// Texels of a tile that is the same everywhere.
pub const PLAIN: u32 = 16;

/// A tiled material of a Texture Set.
#[derive(Debug, Clone, PartialEq)]
pub struct Tiled {
    pub layer: LayerId,
    pub name: String,
    /// Texels of one repeat, across and down.
    pub size: u32,
    /// The channels it gives there.
    pub channels: Vec<Channel>,
    pub lie: Lie,
}

/// Where the repeats of a tiled material are.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lie {
    /// The place in a repeat (to the right and up, whole numbers counting repeats) of the UVs `uv`
    /// (v up, whole numbers counting UDIM tiles) is `(u * uv, v * uv) + from`.
    pub u: Vec2,
    pub v: Vec2,
    pub from: Vec2,
    /// Its right and up on the surface, along the tangent and the bitangent.
    pub right: Vec2,
    pub up: Vec2,
    /// Repeats across a UV tile, before it is stretched.
    pub repeats: f32,
}

impl Lie {
    /// `aspect`: how many repeats high as many texels are as one is wide.
    fn of(placement: &TexturePlacement, aspect: f32, ctx: &TextureContext) -> Lie {
        let p = placement.prepare(ctx);
        let at = |uv: Vec2| {
            let c = p.coords(&TexturePoint {
                valid: true,
                uv,
                position: Vec3::ZERO,
                normal: Vec3::Z,
                tangent: Vec4::new(1.0, 0.0, 0.0, 1.0),
            });
            (
                Vec2::new(c.at[0].x, c.at[0].y * aspect) + p.offset,
                c.axes[0],
            )
        };
        let (from, [right, up]) = at(Vec2::ZERO);
        let (x, y) = (at(Vec2::X).0 - from, at(Vec2::Y).0 - from);
        Lie {
            u: Vec2::new(x.x, y.x),
            v: Vec2::new(x.y, y.y),
            from,
            right,
            up,
            repeats: p.scale,
        }
    }

    /// Repeats across the square of a UV tile, on average of its two sides.
    pub fn density(&self) -> f32 {
        self.u.perp_dot(self.v).abs().sqrt()
    }

    /// The place in a repeat (0 to 1, to the right and up) of the UVs `uv`.
    pub fn at(&self, uv: Vec2) -> Vec2 {
        let s = Vec2::new(self.u.dot(uv), self.v.dot(uv)) + self.from;
        s - s.floor()
    }
}

/// How many repeats high as many texels are as one repeat of fill `layer` is wide: the same for all
/// its pictures and its graph, or it has no repeat of its own (`None`).
pub fn aspect(layer: &Layer, ctx: &TextureContext, images: &ImageLibrary) -> Option<f32> {
    let LayerContent::Fill {
        textures: Some(t), ..
    } = &layer.content
    else {
        return Some(1.0);
    };
    let plain = 1.0 / t.placement.stretch.clamp(0.01, 100.0);
    let mut all = t
        .channels
        .iter()
        .filter_map(|(c, p)| Some(p.prepare(Some(*c), &t.placement, ctx, images)?.aspect))
        .chain(t.graph.is_some().then_some(plain));
    let first = all.next().unwrap_or(plain);
    all.all(|a| (a - first).abs() < 1e-3 * first)
        .then_some(first)
}

/// The tiled materials of `set` (put together: see `Project::resolved`) that are seen, from the
/// bottom, at most [`MAX_TILED`]. One that cannot be tiled any more (its pictures lie another way
/// now) counts as any layer.
pub fn tiled(set: &TextureSet, ctx: &TextureContext, images: &ImageLibrary) -> Vec<Tiled> {
    type Found<'a> = (&'a TextureSet, &'a TextureContext, &'a ImageLibrary);
    fn go(with: Found<'_>, layers: &[Layer], out: &mut Vec<Tiled>) {
        let (set, ctx, images) = with;
        for l in layers {
            if !l.props.visible || l.props.opacity <= 0.0 || l.guide {
                continue;
            }
            match &l.content {
                LayerContent::Group { children } => {
                    // (Blended in another way, what is in the group is not what is seen.)
                    if l.props.only_covers() {
                        go(with, children, out);
                    }
                }
                LayerContent::Fill { textures, .. } => {
                    let Some(t) = l.tiled.filter(|_| l.tiling_problem().is_none()) else {
                        continue;
                    };
                    let given = l.fills();
                    let there = |c: &Channel| given.contains(c) && l.props.mix(*c).is_some();
                    let channels: Vec<Channel> =
                        set.channels.iter().copied().filter(there).collect();
                    if channels.is_empty() || out.len() >= MAX_TILED {
                        continue;
                    }
                    let Some(aspect) = aspect(l, ctx, images) else {
                        continue;
                    };
                    let placement = textures.as_ref().map(|t| t.placement);
                    // (One value everywhere lies any way.)
                    let placement = placement
                        .filter(|p| p.projection == TextureProjection::Uv)
                        .unwrap_or_default();
                    out.push(Tiled {
                        layer: l.id,
                        name: l.props.name.clone(),
                        // (A few are enough for one colour.)
                        size: textures.as_ref().map_or(t.size.min(PLAIN), |_| t.size),
                        channels,
                        lie: Lie::of(&placement, aspect, ctx),
                    });
                }
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    go((set, ctx, images), &set.layers, &mut out);
    out
}

/// What [`SetEvaluator::weigh`] works with.
struct Weighing<'a> {
    root: &'a TextureSet,
    tiled: &'a [Tiled],
    /// The channels any of them gives.
    channels: Vec<Channel>,
    masks: &'a HashMap<LayerId, Vec<f32>>,
    rect: DirtyRect,
}

impl SetEvaluator {
    /// The tiled materials of `set`, as [`tiled`].
    pub fn tiled(&self, set: &TextureSet) -> Vec<Tiled> {
        tiled(set, &self.texture_context(), &self.images)
    }

    /// The weights of the `tiled` materials of `set` over `rect`, row by row.
    pub fn tile_weights(
        &self,
        set: &TextureSet,
        tiled: &[Tiled],
        rect: DirtyRect,
    ) -> Vec<[f32; MAX_TILED]> {
        let n = ((rect.x1 - rect.x0) * (rect.y1 - rect.y0)) as usize;
        let mut weights = vec![[0.0; MAX_TILED]; n];
        if tiled.is_empty() {
            return weights;
        }
        let mut masks = HashMap::new();
        self.evaluate_masks(set, &set.layers, rect, &mut masks, None, false);
        let mut channels: Vec<Channel> = tiled.iter().flat_map(|t| t.channels.clone()).collect();
        channels.sort();
        channels.dedup();
        let with = Weighing {
            root: set,
            tiled,
            channels,
            masks: &masks,
            rect,
        };
        self.weigh(&with, &set.layers, &mut weights);
        weights
    }

    /// Lets `layers` have their share of `weights`: what a layer covers of any channel a material
    /// gives is no longer the material's.
    fn weigh(&self, with: &Weighing<'_>, layers: &[Layer], weights: &mut [[f32; MAX_TILED]]) {
        for layer in layers {
            if !layer.props.visible || layer.props.opacity <= 0.0 || layer.guide {
                continue;
            }
            if let LayerContent::Group { children } = &layer.content {
                let before = weights.to_vec();
                self.weigh(with, children, weights);
                let mask = with.masks.get(&layer.id);
                let most = |t: &Tiled| {
                    let mixes = t.channels.iter().filter_map(|c| layer.props.mix(*c));
                    mixes.map(|(opacity, _)| opacity).fold(0.0, f32::max)
                };
                let shares: Vec<f32> = with.tiled.iter().map(most).collect();
                for (k, (w, before)) in weights.iter_mut().zip(&before).enumerate() {
                    let m = mask.map_or(1.0, |m| m[k]);
                    for (t, share) in shares.iter().enumerate() {
                        w[t] = before[t] + (w[t] - before[t]) * share * m;
                    }
                }
                continue;
            }
            let mut covered = vec![[0f32; MAX_TILED]; weights.len()];
            for &channel in &with.channels {
                let Some(alpha) = self.covered(with, layer, channel) else {
                    continue;
                };
                for (t, _) in with
                    .tiled
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.channels.contains(&channel))
                {
                    for (c, a) in covered.iter_mut().zip(&alpha) {
                        c[t] = c[t].max(*a);
                    }
                }
            }
            let own = with.tiled.iter().position(|t| t.layer == layer.id);
            for (w, c) in weights.iter_mut().zip(&covered) {
                for t in 0..with.tiled.len() {
                    w[t] *= 1.0 - c[t];
                    if own == Some(t) {
                        w[t] += c[t];
                    }
                }
            }
        }
    }

    /// What tiled material `layer` of `set` is by itself over `rect`: the finished values of
    /// `channel` as the Texture Set has them wherever its weight is 1, normals with the slopes of
    /// its own height but without the baked ones.
    pub fn tile_alone(
        &self,
        set: &TextureSet,
        layer: &Layer,
        channel: Channel,
        rect: DirtyRect,
    ) -> Vec<Vec4> {
        let mut alone = layer.clone();
        (alone.mask, alone.parts) = (None, None);
        (alone.props.visible, alone.props.opacity) = (true, 1.0);
        alone.props.channels.clear();
        let alone = TextureSet {
            layers: vec![alone],
            ..set.clone_shallow()
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, 8));
        let rows = (rect.y1 - rect.y0).div_ceil(threads as u32).max(1);
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (rect.y0..rect.y1)
                .step_by(rows as usize)
                .map(|y0| {
                    let part = DirtyRect {
                        y0,
                        y1: (y0 + rows).min(rect.y1),
                        ..rect
                    };
                    let alone = &alone;
                    scope.spawn(move || {
                        let of = self.stack_region(alone, &alone.layers, &[channel], part, None);
                        let mut of = of.into_iter().next().unwrap_or_default();
                        if channel == Channel::Normal {
                            self.mix_normals(alone, part, &mut of, None);
                        }
                        of
                    })
                })
                .collect();
            let done = |j: std::thread::ScopedJoinHandle<'_, Vec<Vec4>>| match j.join() {
                Ok(out) => out,
                Err(e) => std::panic::resume_unwind(e),
            };
            jobs.into_iter().flat_map(done).collect()
        })
    }

    /// Leaves of `values` (the finished ones of `channel` over `rect` for the stack `set`) what is
    /// not the `tiled` materials', whose weights there are `weights`: what they are laid over to
    /// give `values` again.
    ///
    /// Values and colours are `unique * (1 - sum(w)) + sum(w * tile)`. Occlusion is
    /// `unique * (1 - sum(w) + sum(w * tile))`, and normals are the unique ones with
    /// `normalize(up * (1 - sum(w)) + sum(w * tile))` laid over them ([`reoriented_blend`]): so
    /// what is baked stays in the unique part of both wherever the materials are.
    pub fn without_tiles(
        &self,
        set: &TextureSet,
        tiled: &[Tiled],
        channel: Channel,
        rect: DirtyRect,
        weights: &[[u8; MAX_TILED]],
        values: &mut [Vec4],
    ) {
        let relief = |t: &Tiled| {
            channel == Channel::Normal
                && set.height_scale > 0.0
                && t.channels.contains(&Channel::Height)
        };
        // Files hold values from 0 to 1, and heights from -0.5 to 0.5: with what they hold it has to
        // come out right.
        let (least, most) = match channel {
            Channel::Height => (-0.5, 0.5),
            _ => (0.0, 1.0),
        };
        let held = |v: Vec3| v.clamp(Vec3::splat(least), Vec3::splat(most));
        let mut sums = vec![(0f32, Vec3::ZERO); values.len()];
        let mut any = false;
        for (k, t) in tiled.iter().enumerate() {
            let gives = t.channels.contains(&channel) || relief(t);
            let there = weights.iter().any(|w| w[k] > 0);
            let Some(layer) = set.layer(t.layer).filter(|_| gives && there) else {
                continue;
            };
            any = true;
            let alone = self.tile_alone(set, layer, channel, rect);
            for ((sum, w), v) in sums.iter_mut().zip(weights).zip(alone) {
                let w = f32::from(w[k]) / 255.0;
                let v = match channel {
                    Channel::Normal => v.truncate(),
                    _ => held(v.truncate()),
                };
                sum.0 += w;
                sum.1 += w * v;
            }
        }
        if !any {
            return;
        }
        for (v, (share, sum)) in values.iter_mut().zip(sums) {
            if share <= 0.0 {
                continue;
            }
            let rest = 1.0 - share;
            let left = match channel {
                Channel::Normal => {
                    let detail = (sum + rest.max(0.0) * Vec3::Z).normalize_or(Vec3::Z);
                    reoriented_base(v.truncate(), detail)
                }
                Channel::AmbientOcclusion => {
                    (v.truncate() / (rest + sum.x).max(1.0 / 255.0)).clamp(Vec3::ZERO, Vec3::ONE)
                }
                _ => {
                    // (Where next to nothing is left it does not matter, and is what it was.)
                    let left = (v.truncate() - sum) / rest.max(1e-3);
                    let left = held(left);
                    v.truncate().lerp(left, (rest * 50.0).clamp(0.0, 1.0))
                }
            };
            *v = left.extend(v.w);
        }
    }

    /// How far `layer` covers what is below it of `channel`; `None` where it leaves it alone.
    fn covered(&self, with: &Weighing<'_>, layer: &Layer, channel: Channel) -> Option<Vec<f32>> {
        let one = std::slice::from_ref(layer);
        let mut program = Vec::new();
        self.compile(one, channel, with.masks, &mut program, None, false);
        let (e, width) = (with.rect, self.map.width() as usize);
        let ew = (e.x1 - e.x0) as usize;
        let n = ew * (e.y1 - e.y0) as usize;
        let global = |k: usize| (e.y0 as usize + k / ew) * width + e.x0 as usize + k % ew;
        let shared =
            |opacity: f32, mask: Option<&[f32]>, k: usize| opacity * mask.map_or(1.0, |m| m[k]);
        let op = program.first()?;
        Some(match op {
            Op::Filter { opacity, mask, .. } => {
                (0..n).map(|k| shared(*opacity, *mask, k)).collect()
            }
            Op::Layer {
                src: Src::Graph(g),
                opacity,
                mask,
                ..
            } => {
                let reads = &g.graph.program.below;
                let below: Vec<Vec<Vec4>> = reads
                    .iter()
                    .map(|&(c, blur)| self.graph_below(with.root, &with.root.layers, g, c, blur, e))
                    .collect();
                let mut here = vec![Vec4::ZERO; reads.len()];
                let mut out = Vec::new();
                (0..n)
                    .map(|k| {
                        let alpha = shared(*opacity, *mask, k);
                        if alpha <= 0.0 {
                            return 0.0;
                        }
                        for (h, b) in here.iter_mut().zip(&below) {
                            *h = b[k];
                        }
                        let i = global(k);
                        let surface = crate::surface_point(&self.attrs, self.baked.as_deref(), i);
                        let point = self.texture_point(i);
                        let cover = g.graph.run(&point, &surface, &here, &mut out);
                        let inside = g.mask.map_or(1.0, |m| out[m].x.clamp(0.0, 1.0));
                        alpha * cover * inside
                    })
                    .collect()
            }
            Op::Layer {
                src, opacity, mask, ..
            } => (0..n)
                .map(|k| {
                    let cover = match src {
                        Src::Graph(_) => 0.0,
                        Src::Fill(_) => 1.0,
                        Src::Texture(t) => {
                            let at = t.0.coords(&self.texture_point(global(k)));
                            t.1.value(&at).1
                        }
                        Src::Paint(px) => px[global(k)].w,
                    };
                    cover * shared(*opacity, *mask, k)
                })
                .collect(),
            _ => return None,
        })
    }
}

/// Values of a channel over a tile, as small as they can be.
#[derive(Debug, Clone, PartialEq)]
pub enum Texels {
    /// The same everywhere.
    One(Vec4),
    Values(Vec<f32>),
    Colors(Vec<Vec3>),
}

impl Texels {
    fn new(channel: Channel, texels: impl Iterator<Item = Vec4>) -> Texels {
        match channel == Channel::Normal || channel.is_color() {
            true => Texels::Colors(texels.map(Vec4::truncate).collect()),
            false => Texels::Values(texels.map(|v| v.x).collect()),
        }
    }

    pub fn at(&self, i: usize) -> Vec4 {
        match self {
            Texels::One(v) => *v,
            Texels::Values(v) => Vec4::splat(v[i]).with_w(1.0),
            Texels::Colors(v) => v[i].extend(1.0),
        }
    }

    fn join(parts: Vec<Texels>) -> Option<Texels> {
        let mut parts = parts.into_iter();
        let mut all = parts.next()?;
        for part in parts {
            match (&mut all, part) {
                (Texels::Values(all), Texels::Values(more)) => all.extend(more),
                (Texels::Colors(all), Texels::Colors(more)) => all.extend(more),
                _ => {}
            }
        }
        Some(all)
    }
}

/// One repeat of a tiled material.
#[derive(Debug, Clone)]
pub struct Tile {
    /// Texels across and down.
    pub size: u32,
    /// Values of the channels it gives, in rows from the top.
    pub values: BTreeMap<Channel, Texels>,
}

/// Draws one repeat of fill layer `layer`, `size` texels wide, with the pictures of `images`. `ctx`
/// is of the Texture Set it is in.
pub fn draw(layer: &Layer, images: &ImageLibrary, ctx: &TextureContext, size: u32) -> Tile {
    let wide = match &layer.content {
        LayerContent::Fill {
            textures: Some(t), ..
        } => t.placement.size,
        _ => 1.0,
    };
    // A Texture Set on which a repeat is as many texels wide as the tile.
    let across = (size as f32 / wide.max(1e-6)).round().max(1.0);
    let down = across * ctx.tile[1] as f32 / ctx.tile[0].max(1) as f32;
    let on = TextureContext {
        tile: [across as u32, down.round().max(1.0) as u32],
        ..*ctx
    };
    draw_as_on(layer, images, &on, size)
}

/// [`draw`], with only the detail the layer has on a Texture Set of `ctx` (lines no thinner than a
/// texel of that, smaller sizes of its pictures), however many texels `size` are.
pub fn draw_as_on(layer: &Layer, images: &ImageLibrary, ctx: &TextureContext, size: u32) -> Tile {
    let size = size.max(1);
    let mut values = BTreeMap::new();
    let LayerContent::Fill {
        values: fills,
        textures,
    } = &layer.content
    else {
        return Tile { size, values };
    };
    let textures = textures.as_deref();
    let placement = textures.map(|t| t.placement).unwrap_or_default();
    // The place in the repeat of texel `i`.
    let place = |i: usize| {
        let (x, y) = (i as u32 % size, i as u32 / size);
        Vec2::new(x as f32 + 0.5, (size - y) as f32 - 0.5) / size as f32
    };
    let flat = textures.and_then(|t| t.graph.as_ref()?.flat.as_deref());
    if let Some(flat) = flat {
        let channels: Vec<Channel> = flat.channels().collect();
        if let Ok(program) = Program::of_fill(flat, &channels) {
            let setting = Setting { ctx, images };
            let straight = TexturePlacement {
                rotation_deg: 0.0,
                ..placement
            };
            let graph = PreparedGraph::new(program, &straight, setting);
            let aspect = 1.0 / placement.stretch.clamp(0.01, 100.0);
            let point = |uv: Vec2| TexturePoint {
                valid: true,
                uv,
                position: Vec3::ZERO,
                normal: Vec3::Z,
                tangent: Vec4::new(1.0, 0.0, 0.0, 1.0),
            };
            let s = |uv: Vec2| {
                let at = graph.placement.coords(&point(uv)).at[0];
                Vec2::new(at.x, at.y * aspect) + graph.placement.offset
            };
            let from = s(Vec2::ZERO);
            let step = s(Vec2::ONE) - from;
            let outputs = graph.program.outputs.iter().enumerate();
            let ports: Vec<(Channel, usize)> =
                outputs.filter_map(|(k, (c, _))| Some(((*c)?, k))).collect();
            let given: Vec<Channel> = ports.iter().map(|(c, _)| *c).collect();
            let below = vec![Vec4::ZERO; graph.program.below.len()];
            let all = in_parts(
                size,
                &given,
                &|out: &mut Vec<Vec4>, i, into: &mut [Vec4]| {
                    let uv = (place(i) - from) / step;
                    graph.run(&point(uv), &surface_plain(), &below, out);
                    for (into, (channel, port)) in into.iter_mut().zip(&ports) {
                        *into = crate::finish(out[*port], *channel);
                    }
                },
            );
            values.extend(given.into_iter().zip(all));
        }
    }
    let pictures = textures.into_iter().flat_map(|t| &t.channels);
    for (&channel, texture) in pictures {
        if values.contains_key(&channel) {
            continue;
        }
        let Some(t) = texture.prepare(Some(channel), &placement, ctx, images) else {
            continue;
        };
        let offset = placement.prepare(ctx).offset;
        // (On its own plane, unturned: how it lies on the surface is [`Lie`]'s.)
        let all = in_parts(size, &[channel], &|_: &mut (), i, into: &mut [Vec4]| {
            let s = place(i) - offset;
            let (v, cover) = t.value(&TextureCoords {
                at: [Vec2::new(s.x, s.y / t.aspect), Vec2::ZERO, Vec2::ZERO],
                weight: [1.0, 0.0, 0.0],
                cover: 1.0,
                axes: [[Vec2::X, Vec2::Y]; 3],
            });
            // (Where it is see-through the weights have less of it.)
            into[0] = match cover > 0.0 {
                true => crate::finish(v, channel),
                false => channel.default_value(),
            };
        });
        values.extend(all.into_iter().map(|v| (channel, v)));
    }
    for (&channel, value) in fills {
        let one = || Texels::One(crate::finish(Vec4::from(*value), channel));
        values.entry(channel).or_insert_with(one);
    }
    Tile { size, values }
}

/// The values of `channels` at every texel of a square, which `f` gives for one (with something of
/// its own to work in), worked out on a few threads.
fn in_parts<W: Default>(
    size: u32,
    channels: &[Channel],
    f: &(dyn Fn(&mut W, usize, &mut [Vec4]) + Sync),
) -> Vec<Texels> {
    let n = (size * size) as usize;
    let threads = std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, 8));
    let part = n.div_ceil(threads).max(1);
    let mut parts: Vec<Vec<Texels>> = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..n)
            .step_by(part)
            .map(|start| {
                scope.spawn(move || {
                    let empty = |c: &Channel| Texels::new(*c, std::iter::empty());
                    let mut out: Vec<Texels> = channels.iter().map(empty).collect();
                    let mut work = W::default();
                    let mut here = vec![Vec4::ZERO; channels.len()];
                    for i in start..(start + part).min(n) {
                        f(&mut work, i, &mut here);
                        for (out, v) in out.iter_mut().zip(&here) {
                            match out {
                                Texels::Values(out) => out.push(v.x),
                                Texels::Colors(out) => out.push(v.truncate()),
                                Texels::One(_) => {}
                            }
                        }
                    }
                    out
                })
            })
            .collect();
        let done = |j: std::thread::ScopedJoinHandle<'_, Vec<Texels>>| match j.join() {
            Ok(out) => out,
            Err(e) => std::panic::resume_unwind(e),
        };
        jobs.into_iter().map(done).collect()
    });
    let take = |k: usize| {
        let of_all = parts
            .iter_mut()
            .map(|p| std::mem::replace(&mut p[k], Texels::One(Vec4::ZERO)));
        Texels::join(of_all.collect()).unwrap_or(Texels::One(Vec4::ZERO))
    };
    (0..channels.len()).map(take).collect()
}

impl Tile {
    /// Its normals with the slopes of its height in them, as a Texture Set whose height is shaded
    /// `height_scale` strong shows them where it lies as `lie` says. `None` when it gives neither.
    pub fn normals(&self, lie: &Lie, height_scale: f32) -> Option<Vec<Vec3>> {
        let normals = self.values.get(&Channel::Normal);
        let heights = self
            .values
            .get(&Channel::Height)
            .filter(|_| height_scale > 0.0);
        if normals.is_none() && heights.is_none() {
            return None;
        }
        let side = self.size as usize;
        // Heights rise along the surface's own right and up; the tile has them along its own, which
        // are turned with it ([`Lie::right`]) and stretched.
        let stretch = lie.v.length() / lie.u.length().max(1e-9);
        let k = HEIGHT_NORMAL_SCALE * height_scale * lie.repeats * side as f32 * 0.5;
        let at = |i: usize| {
            let base = normals.map_or(Vec3::Z, |n| n.at(i).truncate());
            let Some(h) = heights else { return base };
            let (x, y) = (i % side, i / side);
            let of = |x: usize, y: usize| h.at((y % side) * side + x % side).x;
            let across = of(x + 1, y) - of(x + side - 1, y);
            let up = of(x, y + side - 1) - of(x, y + 1);
            let slope = Vec3::new(-k * across, -k * stretch * up, 1.0).normalize();
            reoriented_blend(base, slope).normalize_or(Vec3::Z)
        };
        Some((0..side * side).map(at).collect())
    }
}
