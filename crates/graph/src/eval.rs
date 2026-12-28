//! Running a graph's program for a point of the surface. This is the reference: `graph.wgsl` is a
//! port of it, function by function.

use crate::noise::{fractal, random, wrap};
use crate::program::{Code, Op, Operand, Program};
use cadmium_material::{Channel, color};
use cadmium_painting::{
    ImageLibrary, PreparedPlacement, PreparedTexture, Repeat, TextureContext, TexturePlacement,
    TexturePoint, TextureProjection,
};
use cadmium_procedural::{SurfacePoint, threshold};
use glam::{IVec3, Vec2, Vec3, Vec4};

/// What a graph is laid on, and the images it may show.
#[derive(Debug, Clone, Copy)]
pub struct Setting<'a> {
    pub ctx: &'a TextureContext,
    pub images: &'a ImageLibrary,
}

/// A program with everything that is the same for all points worked out.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub program: Program,
    pub placement: PreparedPlacement,
    /// Heights of a repeat per width.
    pub aspect: f32,
    /// Repeats across one texel of the Texture Set: edges are no sharper.
    pub texel: f32,
    /// Repeats per world unit, for places in the model.
    pub solid_scale: f32,
    /// Its pictures (`None` while their images are missing).
    pub pictures: Vec<Option<PreparedTexture>>,
}

/// Coordinates in the model beyond what is laid flat: the projection's own frame.
fn solid_scale(placement: &TexturePlacement, p: &PreparedPlacement, ctx: &TextureContext) -> f32 {
    match placement.projection {
        // (Around a point, sizes are shares of a turn: as wide as that is halfway out.)
        TextureProjection::Spherical => {
            let half = (ctx.bounds_max - ctx.bounds_min).length().max(1e-6) * 0.5 / 3f32.sqrt();
            p.scale / half
        }
        _ => p.scale,
    }
}

impl Prepared {
    pub fn new(mut program: Program, placement: &TexturePlacement, setting: Setting<'_>) -> Self {
        let ctx = setting.ctx;
        let p = placement.prepare(ctx);
        let texel = 1.0 / placement.repeat_texels(ctx).max(1e-3);
        for op in &mut program.ops {
            if op.code == Code::Extent {
                // How far the model's bounding box reaches along the direction.
                let d = Vec3::new(op.consts[0], op.consts[1], op.consts[2]);
                let (a, b) = (d * ctx.bounds_min, d * ctx.bounds_max);
                op.consts[4] = a.min(b).element_sum();
                op.consts[5] = a.max(b).element_sum();
            }
        }
        let pictures = program
            .pictures
            .iter()
            .map(|picture| {
                let laid = TexturePlacement {
                    size: placement.size / picture.repeats.max(1e-3),
                    repeat: Repeat::Tile,
                    ..*placement
                };
                let channel = if picture.normal {
                    Some(Channel::Normal)
                } else {
                    Some(Channel::BaseColor)
                };
                let mut t = picture
                    .texture
                    .prepare(channel, &laid, ctx, setting.images)?;
                // (A repeat is square to a graph, whatever the image's proportions.)
                t.aspect = 1.0;
                t.offset = Vec2::ZERO;
                Some(t)
            })
            .collect();
        Prepared {
            solid_scale: solid_scale(placement, &p, ctx),
            placement: p,
            aspect: 1.0 / placement.stretch.clamp(0.01, 100.0),
            texel,
            pictures,
            program,
        }
    }

    /// Whether a pattern starts over after a repeat: laid by UVs, and around an axis or a point.
    /// (Elsewhere there is no seam to hide, and patterns go on.)
    pub fn tiled(&self, solid: bool) -> bool {
        match self.placement.projection {
            TextureProjection::Uv | TextureProjection::Warp => true,
            TextureProjection::Cylindrical | TextureProjection::Spherical => !solid,
            TextureProjection::Triplanar | TextureProjection::Planar => false,
        }
    }

    /// How many planes it is evaluated on.
    pub fn planes(&self) -> usize {
        if self.program.flat && self.placement.projection == TextureProjection::Triplanar {
            3
        } else {
            1
        }
    }

    /// Runs the program at a point. `below` is what each of [`Program::below`] is there. `out`
    /// becomes the values of the outputs, in order; returns how far the projection covers the
    /// point (its values mean nothing where that is 0).
    pub fn run(
        &self,
        at: &TexturePoint,
        surface: &SurfacePoint,
        below: &[Vec4],
        out: &mut Vec<Vec4>,
    ) -> f32 {
        out.clear();
        out.resize(self.program.outputs.len(), Vec4::ZERO);
        let coords = self.placement.coords(at);
        if coords.cover <= 0.0 {
            return 0.0;
        }
        let solid = if self.placement.projection == TextureProjection::Uv {
            None
        } else {
            let back = self.placement.turn.conjugate();
            let q = back * (at.position - self.placement.center);
            Some(q * self.solid_scale + self.placement.offset.extend(0.0))
        };
        let planes = self.planes();
        let mut cover = 0.0;
        for k in 0..planes {
            let share = if planes == 1 { 1.0 } else { coords.weight[k] };
            if share <= 0.0 {
                continue;
            }
            let mut s =
                Vec2::new(coords.at[k].x, coords.at[k].y * self.aspect) + self.placement.offset;
            let mut inside = 1.0;
            match self.placement.repeat {
                Repeat::Tile => {}
                Repeat::Mirror => {
                    s -= (s * 0.5).floor() * 2.0;
                    s = Vec2::ONE - (s - Vec2::ONE).abs();
                }
                Repeat::Once => {
                    let edge = s.min(Vec2::ONE - s) / self.texel + Vec2::splat(0.5);
                    inside = edge.x.clamp(0.0, 1.0) * edge.y.clamp(0.0, 1.0);
                }
            }
            let point = Point {
                flat: s.extend(0.0),
                solid: solid.unwrap_or(s.extend(0.0)),
                surface,
                below,
                texel: self.texel,
            };
            let mut regs = [Vec4::ZERO; 64];
            let mut stops = [Vec4::ZERO; 9];
            for op in &self.program.ops {
                if op.code == Code::Stops {
                    for j in 0..3 {
                        stops[usize::from(op.mode) * 3 + j] =
                            Vec4::from_slice(&op.consts[j * 4..j * 4 + 4]);
                    }
                    continue;
                }
                let v = self.step(op, &regs, &point, &stops);
                regs[usize::from(op.to)] = v;
            }
            for (o, (channel, operand)) in out.iter_mut().zip(&self.program.outputs) {
                let v = read(*operand, &regs, &[0.0; 12]);
                let v = if *channel == Some(Channel::Normal) {
                    // A direction on this plane, as slopes in the surface's own directions.
                    let steep = Vec2::new(v.x, v.y) / v.z.max(0.05);
                    let axes = coords.axes[k];
                    (axes[0] * steep.x + axes[1] * steep.y).extend(0.0)
                } else {
                    v
                };
                *o += (sound(v) * share).extend(0.0);
            }
            cover += inside * share;
        }
        for (o, (channel, _)) in out.iter_mut().zip(&self.program.outputs) {
            let v = o.truncate();
            *o = if *channel == Some(Channel::Normal) {
                Vec3::new(v.x, v.y, 1.0).normalize()
            } else {
                v
            }
            .extend(1.0);
        }
        cover * coords.cover
    }

    fn step(&self, op: &Op, regs: &[Vec4; 64], at: &Point<'_>, stops: &[Vec4; 9]) -> Vec4 {
        let arg = |k: usize| read(op.inputs[k], regs, &op.consts);
        let val = |k: usize| arg(k).x;
        let c = &op.consts;
        let seed = c[0] as u32;
        let tiled = self.tiled(op.solid);
        let s = at.surface;
        let grey = |v: f32| Vec4::splat(v);
        match op.code {
            Code::Constant => Vec4::new(c[0], c[1], c[2], 1.0),
            Code::Place => if op.solid { at.solid } else { at.flat }.extend(0.0),
            Code::MeshMaps => {
                if op.mode == 0 {
                    let edges = ((s.curvature - 0.5) * 2.0).clamp(0.0, 1.0);
                    let cavities = ((0.5 - s.curvature) * 2.0).clamp(0.0, 1.0);
                    let shade = ((1.0 - s.ao) * 2.0).clamp(0.0, 1.0);
                    Vec4::new(edges, cavities, shade, 0.0)
                } else {
                    Vec4::new(s.ao, s.curvature, s.thickness, 0.0)
                }
            }
            Code::Facing => grey(s.normal.dot(Vec3::new(c[0], c[1], c[2])) * 0.5 + 0.5),
            Code::Extent => {
                let along = s.position.dot(Vec3::new(c[0], c[1], c[2]));
                grey(((along - c[4]) / (c[5] - c[4]).max(1e-6)).clamp(0.0, 1.0))
            }
            Code::IdColor => {
                let look = (s.id * 255.0 + Vec3::splat(0.5)).floor().as_ivec3();
                let linear = Vec3::from(s.id.to_array().map(color::srgb_to_linear));
                linear.extend(random(look, 0).x)
            }
            Code::Below => at
                .below
                .get(usize::from(op.mode))
                .copied()
                .unwrap_or(Vec4::ZERO),
            Code::Image => {
                let p = arg(0);
                match &self.pictures[usize::from(op.mode)] {
                    Some(t) => {
                        let (v, alpha) = t.at(Vec2::new(p.x, p.y) * c[0]);
                        let v = if t.normal {
                            (v * 2.0 - Vec3::ONE) * t.high
                        } else {
                            t.low + (t.high - t.low) * v
                        };
                        v.extend(alpha)
                    }
                    None => Vec4::ZERO,
                }
            }
            Code::Noise => {
                let n = count(val(1), tiled);
                grey(fractal(
                    arg(0) * n,
                    period(n, tiled),
                    whole(val(2)),
                    val(3).clamp(0.0, 1.0),
                    op.mode,
                    seed,
                ))
            }
            Code::Cells => {
                let n = count(val(1), tiled);
                cells(arg(0) * n, period(n, tiled), tiled, val(2), seed)
            }
            Code::Bricks => bricks(
                arg(0),
                [val(1), val(2)],
                [val(3), val(4), val(5)],
                seed,
                tiled,
                at.texel,
            ),
            Code::Shapes => shapes(
                arg(0),
                val(1),
                [val(2), val(3), val(4), val(5)],
                op.mode,
                seed,
                tiled,
                at.texel,
            ),
            Code::Hexagons => hexagons(arg(0), val(1), [val(2), val(3)], seed, tiled, at.texel),
            Code::Weave => weave(arg(0), val(1), val(2), seed, tiled, at.texel),
            Code::Waves => waves(
                arg(0),
                [val(1), val(2)],
                val(3),
                op.mode,
                seed,
                tiled,
                at.texel,
            ),
            Code::Checker => grey(checker(arg(0), [val(1), val(2)], tiled, at.texel)),
            Code::Ramp => grey(ramp(arg(0), op.mode)),
            Code::Scratches => scratches(
                arg(0),
                val(1),
                [val(2), val(3), val(4), val(5)],
                seed,
                tiled,
                at.texel,
            ),
            Code::Warp => {
                let n = count(val(2), tiled);
                let mut by = Vec3::ZERO;
                for k in 0..3 {
                    by[k] = fractal(
                        arg(0) * n,
                        period(n, tiled),
                        whole(val(3)),
                        0.55,
                        0,
                        seed.wrapping_add(k as u32 * 977),
                    ) - 0.5;
                }
                if tiled {
                    by.z = 0.0;
                }
                (arg(0) + by * (2.0 * val(1))).extend(0.0)
            }
            Code::Push => {
                let mut by = Vec3::new(val(2), val(3), val(4)) * val(1);
                if tiled {
                    by.z = 0.0;
                }
                (arg(0) + by).extend(0.0)
            }
            Code::Transform => {
                let p = arg(0);
                let (mut across, mut up, mut turn) = (val(1), val(2), val(3));
                if tiled {
                    // (Whole repeats and quarter turns: anything else would show the seam.)
                    (across, up) = (count(across, true), count(up, true));
                    turn = (turn / 90.0 + 0.5).floor() * 90.0;
                }
                let (sin, cos) = turn.to_radians().sin_cos();
                Vec4::new(
                    (cos * p.x + sin * p.y) * across + val(4),
                    (cos * p.y - sin * p.x) * up + val(5),
                    p.z * across,
                    0.0,
                )
            }
            Code::Levels => {
                let (low, high) = (val(1), val(2));
                let gamma = 1.0 / val(3).clamp(0.05, 10.0);
                let (from, to) = (val(4), val(5));
                let one = |v: f32| {
                    let t = ((v - low) / (high - low).max(1e-4)).clamp(0.0, 1.0);
                    from + (to - from) * t.powf(gamma)
                };
                let v = arg(0);
                Vec4::new(one(v.x), one(v.y), one(v.z), 1.0)
            }
            Code::Threshold => grey(threshold(val(0), val(1), val(2))),
            Code::Curve => {
                let x = val(0).clamp(0.0, 1.0) * 4.0;
                let k = (x.floor() as usize).min(3);
                grey((c[k] + (c[k + 1] - c[k]) * (x - k as f32)).clamp(0.0, 1.0))
            }
            Code::Posterize => {
                let n = (val(1) + 0.5).floor().max(2.0);
                let v = (arg(0) * n).floor().clamp(Vec3::ZERO, Vec3::splat(n - 1.0));
                (v / (n - 1.0)).extend(1.0)
            }
            // (Read by the gradient after them.)
            Code::Stops => Vec4::ZERO,
            Code::Gradient => {
                gradient(val(0), stops, usize::from(op.mode >> 4), op.mode & 15).extend(1.0)
            }
            Code::Adjust => adjust(arg(0), [val(1), val(2), val(3), val(4)]).extend(1.0),
            Code::Blend => {
                let (d, s) = (arg(0), arg(1));
                let r = blend(op.mode, d, s).max(Vec3::ZERO);
                (d + (r - d) * val(2).clamp(0.0, 1.0)).extend(1.0)
            }
            Code::Combine => Vec4::new(val(0), val(1), val(2), 1.0),
            Code::Math => {
                let (a, b) = (arg(0), arg(1));
                Vec4::new(
                    math(op.mode, a.x, b.x),
                    math(op.mode, a.y, b.y),
                    math(op.mode, a.z, b.z),
                    1.0,
                )
            }
            Code::Random => {
                // (Steps of 1/4096: the CPU and the GPU may differ in a value's last digits.)
                let i = (val(0).clamp(-1000.0, 1000.0) * 4096.0 + 0.5).floor() as i32;
                random(IVec3::new(i, 0, 0), seed).extend(1.0)
            }
        }
    }
}

struct Point<'a> {
    flat: Vec3,
    solid: Vec3,
    surface: &'a SurfacePoint,
    below: &'a [Vec4],
    texel: f32,
}

/// What an operand reads. (One value stands for all three.)
fn read(o: Operand, regs: &[Vec4; 64], consts: &[f32; 12]) -> Vec3 {
    let k = o.index();
    let v = if o.is_constant() {
        if o.swizzle() == 0 {
            return Vec3::new(consts[k], consts[k + 1], consts[k + 2]);
        }
        return Vec3::splat(consts[k]);
    } else {
        regs[k]
    };
    match o.swizzle() {
        0 => v.truncate(),
        1 => Vec3::splat(v.x),
        2 => Vec3::splat(v.y),
        3 => Vec3::splat(v.z),
        4 => Vec3::splat(v.w),
        _ => Vec3::splat(v.truncate().dot(Vec3::new(0.2126, 0.7152, 0.0722))),
    }
}

/// Values that are no numbers, or no sensible ones, are left out of the textures.
fn sound(v: Vec3) -> Vec3 {
    let one = |v: f32| if v.abs() < 1e6 { v } else { 0.0 };
    Vec3::new(one(v.x), one(v.y), one(v.z))
}

fn whole(v: f32) -> i32 {
    (v.clamp(-1000.0, 1000.0) + 0.5).floor() as i32
}

/// How often something is in a repeat: a whole number where the pattern starts over.
fn count(v: f32, tiled: bool) -> f32 {
    let v = v.clamp(0.01, 1024.0);
    if tiled { (v + 0.5).floor().max(1.0) } else { v }
}

fn period(n: f32, tiled: bool) -> i32 {
    if tiled { n as i32 } else { 0 }
}

/// An even [`count`]: patterns that differ from one row to the next.
fn even(v: f32, tiled: bool) -> f32 {
    let n = count(v, tiled);
    if tiled {
        ((n * 0.5 + 0.5).floor() * 2.0).max(2.0)
    } else {
        n
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// (A random value of the cell, how near its border is, how near its middle is, -)
fn cells(p: Vec3, period: i32, flat: bool, irregular: f32, seed: u32) -> Vec4 {
    // (Where the pattern lies flat, so do the cells.)
    let p = if flat { Vec3::new(p.x, p.y, 0.5) } else { p };
    let fl = p.floor();
    let cell = fl.as_ivec3();
    let mut j = Vec3::splat(irregular.clamp(0.0, 1.0));
    if flat {
        j.z = 0.0;
    }
    let deep = if flat { 0 } else { 1 };
    let (mut d1, mut d2, mut value) = (1e9f32, 1e9f32, 0.0);
    for dz in -deep..=deep {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let c = cell + IVec3::new(dx, dy, dz);
                let at = IVec3::new(wrap(c.x, period), wrap(c.y, period), wrap(c.z, period));
                let r = random(at, seed);
                let point = c.as_vec3() + Vec3::splat(0.5) + (r - Vec3::splat(0.5)) * j;
                let d = (point - p).length();
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                    value = random(at, seed.wrapping_add(1)).x;
                } else if d < d2 {
                    d2 = d;
                }
            }
        }
    }
    let border = 1.0 - ((d2 - d1) * 2.0).clamp(0.0, 1.0);
    let middle = 1.0 - (d1 * 1.5).clamp(0.0, 1.0);
    Vec4::new(value, border, middle, 0.0)
}

/// (The brick, a random value for each, places across and up it)
fn bricks(
    p: Vec3,
    [columns, rows]: [f32; 2],
    [shift, gap, bevel]: [f32; 3],
    seed: u32,
    tiled: bool,
    texel: f32,
) -> Vec4 {
    let columns = count(columns, tiled);
    let rows = if shift != 0.0 {
        even(rows, tiled)
    } else {
        count(rows, tiled)
    };
    let y = p.y * rows;
    let row = y.floor();
    let odd = row - (row * 0.5).floor() * 2.0;
    let x = p.x * columns + odd * shift;
    let column = x.floor();
    let f = Vec2::new(x - column, y - row);
    let at = IVec3::new(
        wrap(column as i32, period(columns, tiled)),
        wrap(row as i32, period(rows, tiled)),
        0,
    );
    let size = Vec2::new(1.0 / columns, 1.0 / rows);
    let small = size.x.min(size.y);
    let edge = gap.clamp(0.0, 1.0) * 0.5 * small;
    let soft = (bevel.clamp(0.0, 1.0) * 0.5 * small).max(texel);
    // How far into the corner's rounding a point is.
    let d = f.min(Vec2::ONE - f) * size;
    let into = (Vec2::splat(edge + soft) - d).max(Vec2::ZERO) / soft;
    let shape = 1.0 - smoothstep(0.0, 1.0, into.length());
    Vec4::new(shape, random(at, seed).x, f.x, f.y)
}

/// How far out `q` is in shape `kind` of size 1: 1 at its edge.
fn shape_distance(kind: u8, q: Vec2) -> f32 {
    let a = q.abs();
    match kind {
        1 => a.x.max(a.y),
        2 => a.x + a.y,
        // (Upright, its corners on the circle.)
        3 => (a.x * 1.732_050_8 + q.y).max(-q.y * 2.0),
        4 => (a.x * 0.866_025_4 + a.y * 0.5).max(a.y) * 1.154_700_5,
        5 => ((q.length() - 0.75).abs() * 4.0).min(1e6),
        6 => {
            let (long, short) = (a.x.max(a.y), a.x.min(a.y));
            long.max(short * 3.0)
        }
        _ => q.length(),
    }
}

/// (The shapes, a random value for each, how near the middle, -)
fn shapes(
    p: Vec3,
    n: f32,
    [size, softness, scatter, density]: [f32; 4],
    kind: u8,
    seed: u32,
    tiled: bool,
    texel: f32,
) -> Vec4 {
    let n = count(n, tiled);
    let q = Vec2::new(p.x, p.y) * n;
    let cell = q.floor();
    let scatter = scatter.clamp(0.0, 1.0);
    let mut best = Vec4::ZERO;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let c = cell + Vec2::new(dx as f32, dy as f32);
            let at = IVec3::new(
                wrap(c.x as i32, period(n, tiled)),
                wrap(c.y as i32, period(n, tiled)),
                0,
            );
            let r = random(at, seed);
            let r2 = random(at, seed.wrapping_add(1));
            if r2.x >= density {
                continue;
            }
            let middle = c + Vec2::splat(0.5) + Vec2::new(r.x - 0.5, r.y - 0.5) * scatter;
            let radius = (size * 0.5 * (1.0 - 0.6 * scatter * r.z)).max(1e-4);
            let (sin, cos) = ((r2.y - 0.5) * std::f32::consts::TAU * scatter).sin_cos();
            let o = (q - middle) / radius;
            let o = Vec2::new(cos * o.x + sin * o.y, cos * o.y - sin * o.x);
            let d = shape_distance(kind, o);
            let soft = softness.clamp(0.0, 1.0).max(texel * n / radius);
            let v = 1.0 - smoothstep(1.0 - soft, 1.0, d);
            let dome = (1.0 - d).clamp(0.0, 1.0);
            if v > best.x {
                best = Vec4::new(v, r2.z, dome.max(best.z), 0.0);
            }
        }
    }
    best
}

/// (The tile, a random value for each, how near the middle, -)
fn hexagons(
    p: Vec3,
    columns: f32,
    [gap, bevel]: [f32; 2],
    seed: u32,
    tiled: bool,
    texel: f32,
) -> Vec4 {
    const TALL: f32 = 1.732_050_8;
    let columns = count(columns, tiled);
    // (Two rows of tiles are sqrt(3) as high as one is wide. In a repeat there is a whole number of
    // such pairs, so there the tiles are a little higher or lower.)
    let pairs = if tiled {
        (columns / TALL + 0.5).floor().max(1.0)
    } else {
        columns / TALL
    };
    let q = Vec2::new(p.x * columns, p.y * pairs * TALL);
    let cell = Vec2::new(1.0, TALL);
    let ia = (q / cell).floor();
    let ib = (q / cell - Vec2::splat(0.5)).floor();
    let a = q - (ia + Vec2::splat(0.5)) * cell;
    let b = q - (ib + Vec2::ONE) * cell;
    let first = a.length_squared() < b.length_squared();
    let (o, i, which) = if first { (a, ia, 0) } else { (b, ib, 1) };
    let at = IVec3::new(
        wrap(i.x as i32, period(columns, tiled)),
        wrap(i.y as i32, period(pairs, tiled)),
        which,
    );
    let o = o.abs();
    let d = 0.5 - (o.x * 0.5 + o.y * 0.866_025_4).max(o.x);
    let edge = gap.clamp(0.0, 1.0) * 0.5;
    let soft = (bevel.clamp(0.0, 1.0) * 0.5).max(texel * columns);
    let shape = smoothstep(edge, edge + soft, d);
    Vec4::new(shape, random(at, seed).x, (d * 2.0).clamp(0.0, 1.0), 0.0)
}

/// (Height, where there are threads, whether the upper one runs up, a random value for it)
fn weave(p: Vec3, threads: f32, width: f32, seed: u32, tiled: bool, texel: f32) -> Vec4 {
    let n = even(threads, tiled);
    let q = Vec2::new(p.x, p.y) * n;
    let cell = q.floor();
    let f = q - cell - Vec2::splat(0.5);
    let sum = cell.x + cell.y;
    let odd = sum - (sum * 0.5).floor() * 2.0;
    // 1 where the thread running across is on top, -1 where the one running up is.
    let side = 1.0 - 2.0 * odd;
    let half = width.clamp(0.02, 1.0) * 0.5;
    let round = |d: f32| (1.0 - (d / half) * (d / half)).max(0.0).sqrt();
    let there = |d: f32| ((half - d.abs()) / (texel * n) + 0.5).clamp(0.0, 1.0);
    let bend = |along: f32| (std::f32::consts::PI * along).cos();
    let over = round(f.y) * (0.55 + 0.45 * side * bend(f.x));
    let up = round(f.x) * (0.55 - 0.45 * side * bend(f.y));
    let upper = over >= up;
    let thread = if upper { cell.y } else { cell.x };
    let at = IVec3::new(
        wrap(thread as i32, period(n, tiled)),
        if upper { 0 } else { 1 },
        0,
    );
    Vec4::new(
        over.max(up),
        there(f.y).max(there(f.x)),
        if upper { 0.0 } else { 1.0 },
        random(at, seed).x,
    )
}

/// (The wave, a random value for each, the place across it, -)
fn waves(
    p: Vec3,
    [across, up]: [f32; 2],
    phase: f32,
    kind: u8,
    seed: u32,
    tiled: bool,
    texel: f32,
) -> Vec4 {
    let n = |v: f32| {
        let v = v.clamp(-1024.0, 1024.0);
        if tiled { (v + 0.5).floor() } else { v }
    };
    let (across, up) = (n(across), n(up));
    let t = across * p.x + up * p.y + phase;
    let i = t.floor();
    let f = t - i;
    // How much of a wave a texel is.
    let step = (texel * Vec2::new(across, up).length()).clamp(1e-5, 0.5);
    let v = match kind {
        1 => 1.0 - (2.0 * f - 1.0).abs(),
        2 => {
            // (Up at 0, down at 1/2.)
            let d = if f < 0.25 {
                f
            } else if f < 0.75 {
                0.5 - f
            } else {
                f - 1.0
            };
            (d / step + 0.5).clamp(0.0, 1.0)
        }
        // (The jump is a texel wide.)
        3 => f.min((1.0 - f) / step),
        _ => 0.5 - 0.5 * (std::f32::consts::TAU * f).cos(),
    };
    // Where they run straight up or across, they are counted from the start again in each repeat.
    let around = if !tiled {
        0
    } else if up == 0.0 {
        across.abs() as i32
    } else if across == 0.0 {
        up.abs() as i32
    } else {
        1
    };
    let at = IVec3::new(wrap(i as i32, around), 0, 0);
    Vec4::new(v, random(at, seed).x, f, 0.0)
}

fn checker(p: Vec3, [columns, rows]: [f32; 2], tiled: bool, texel: f32) -> f32 {
    let n = Vec2::new(even(columns, tiled), even(rows, tiled));
    let q = Vec2::new(p.x, p.y) * n;
    let cell = q.floor();
    let f = q - cell;
    let sum = cell.x + cell.y;
    let odd = sum - (sum * 0.5).floor() * 2.0;
    let d = f.min(Vec2::ONE - f) / n;
    // Grey on the line itself.
    0.5 + (odd - 0.5) * (2.0 * d.x.min(d.y) / texel).min(1.0)
}

fn ramp(p: Vec3, kind: u8) -> f32 {
    let q = Vec2::new(p.x, p.y);
    let f = q - q.floor();
    let o = f - Vec2::splat(0.5);
    match kind {
        1 => 1.0 - (2.0 * f.x - 1.0).abs(),
        2 => (1.0 - 2.0 * o.length()).max(0.0),
        3 => 1.0 - 2.0 * o.x.abs().max(o.y.abs()),
        4 => {
            let t = o.y.atan2(o.x) / std::f32::consts::TAU;
            t - t.floor()
        }
        _ => f.x,
    }
}

/// (The lines, a random value for each, -, -)
fn scratches(
    p: Vec3,
    n: f32,
    [length, width, disorder, density]: [f32; 4],
    seed: u32,
    tiled: bool,
    texel: f32,
) -> Vec4 {
    let n = count(n, tiled);
    let q = Vec2::new(p.x, p.y) * n;
    let cell = q.floor();
    let half = length.clamp(0.0, 1.0).max(0.01);
    let thick = (width.clamp(0.0, 1.0) * 0.1).max(texel * n);
    let mut best = Vec4::ZERO;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let c = cell + Vec2::new(dx as f32, dy as f32);
            let at = IVec3::new(
                wrap(c.x as i32, period(n, tiled)),
                wrap(c.y as i32, period(n, tiled)),
                0,
            );
            let r = random(at, seed);
            let r2 = random(at, seed.wrapping_add(1));
            if r2.x >= density {
                continue;
            }
            let angle = (r.z - 0.5) * std::f32::consts::PI * disorder.clamp(0.0, 1.0);
            let (sin, cos) = angle.sin_cos();
            let o = q - (c + Vec2::new(r.x, r.y));
            let along = cos * o.x + sin * o.y;
            let off = cos * o.y - sin * o.x;
            // (Thinner towards its ends.)
            let end = 1.0 - (along / half).abs();
            if end <= 0.0 {
                continue;
            }
            let v =
                (1.0 - (off / thick).abs()).max(0.0) * (end * 3.0).min(1.0) * (0.4 + 0.6 * r2.y);
            if v > best.x {
                best = Vec4::new(v, r2.z, 0.0, 0.0);
            }
        }
    }
    best
}

fn look(c: Vec3) -> Vec3 {
    Vec3::from(c.max(Vec3::ZERO).to_array().map(color::linear_to_srgb))
}

fn linear(c: Vec3) -> Vec3 {
    Vec3::from(c.to_array().map(color::srgb_to_linear))
}

/// The gradient's colour at `t`: between stops, as the colours look.
fn gradient(t: f32, stops: &[Vec4; 9], n: usize, between: u8) -> Vec3 {
    let t = t.clamp(0.0, 1.0);
    let at = |k: usize| Vec3::new(stops[k].y, stops[k].z, stops[k].w);
    let mut c = look(at(0));
    for k in 0..n.clamp(2, 8) - 1 {
        if t > stops[k].x {
            let f = (t - stops[k].x) / (stops[k + 1].x - stops[k].x).max(1e-6);
            let f = f.clamp(0.0, 1.0);
            let f = match between {
                1 => f * f * (3.0 - 2.0 * f),
                2 => f.floor(),
                _ => f,
            };
            c = look(at(k)).lerp(look(at(k + 1)), f);
        }
    }
    linear(c)
}

/// Hue (turns), saturation, brightness and contrast of a colour as it looks.
fn adjust(c: Vec3, [hue, saturation, brightness, contrast]: [f32; 4]) -> Vec3 {
    let u = look(c);
    let (sin, cos) = (hue * std::f32::consts::TAU).sin_cos();
    let k = Vec3::splat(1.0 / 3f32.sqrt());
    let u = u * cos + k.cross(u) * sin + k * k.dot(u) * (1.0 - cos);
    let grey = Vec3::splat(u.dot(Vec3::new(0.2126, 0.7152, 0.0722)));
    let u = grey + (u - grey) * saturation;
    let u = (u - Vec3::splat(0.5)) * contrast + Vec3::splat(0.5 + brightness);
    linear(u.max(Vec3::ZERO))
}

fn overlay(d: f32, s: f32) -> f32 {
    if d < 0.5 {
        2.0 * d * s
    } else {
        1.0 - 2.0 * (1.0 - d) * (1.0 - s)
    }
}

fn blend(mode: u8, d: Vec3, s: Vec3) -> Vec3 {
    match mode {
        1 => d * s,
        2 => Vec3::ONE - (Vec3::ONE - d) * (Vec3::ONE - s),
        3 => Vec3::new(overlay(d.x, s.x), overlay(d.y, s.y), overlay(d.z, s.z)),
        4 => d + s,
        5 => d - s,
        6 => d.max(s),
        7 => d.min(s),
        8 => (d - s).abs(),
        _ => s,
    }
}

fn math(op: u8, a: f32, b: f32) -> f32 {
    match op {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => {
            if b.abs() < 1e-6 {
                0.0
            } else {
                a / b
            }
        }
        4 => a.min(b),
        5 => a.max(b),
        6 => (a - b).abs(),
        7 => {
            if a <= 0.0 {
                0.0
            } else {
                a.powf(b.clamp(-16.0, 16.0))
            }
        }
        8 => {
            if b.abs() < 1e-6 {
                0.0
            } else {
                a - (a / b).floor() * b
            }
        }
        9 => {
            if a > b {
                1.0
            } else {
                0.0
            }
        }
        10 => 1.0 - a,
        11 => a.abs(),
        12 => a - a.floor(),
        13 => a.floor(),
        14 => (a * std::f32::consts::TAU).sin() * 0.5 + 0.5,
        _ => a.max(0.0).sqrt(),
    }
}
