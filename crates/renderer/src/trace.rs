//! Path tracing: light is followed from the camera through the scene until it is found, which gives
//! soft shadows, light from one part of the model on another, light through glass and under skin as
//! they are. This is the reference on the processor; `shaders/render/trace.wgsl` does the same on
//! the graphics card, with the same random numbers.
//!
//! What a surface is comes from the same maps the view has ([`TraceMaps`]), and how it sends light
//! back from [`openpbr`]. The light is the environment, sampled by how bright its parts are, and
//! the main light (and the one from behind).

use crate::environment::{EnvironmentMap, Panorama, coords, direction, turned};
use crate::{Background, FrameParams, main_light};
use cadmium_material::openpbr::{self, Lobes, OpacityMode, Point};
use cadmium_material::{Channel, ExtraMap, SurfaceSettings, color::srgb_to_linear};
use cadmium_mesh::{Bvh, SurfaceMesh};
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::f32::consts::PI;
use std::sync::{Arc, LazyLock};

/// Places light bounces at, at most ([`TraceSettings::bounces`]).
pub const MAX_BOUNCES: u32 = 32;
/// Times light is scattered inside a body before it goes straight on.
pub const MAX_SCATTERS: u32 = 128;
/// Surfaces that are not there (cut out) a ray goes through, at most.
pub(crate) const MAX_CUT: u32 = 16;
/// Columns and rows of the table the environment is sampled by.
pub const SKY: (usize, usize) = (256, 128);

/// How a picture is traced.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraceSettings {
    pub bounces: u32,
    /// No light counts for more than this many times white (0: no limit): a few very bright paths
    /// would be specks.
    pub clamp: f32,
}

impl Default for TraceSettings {
    fn default() -> Self {
        TraceSettings {
            bounces: 8,
            clamp: 20.0,
        }
    }
}

/// The maps of one Texture Set, as the view has them: 8 bits, colours encoded.
#[derive(Debug, Clone, Default)]
pub struct TraceMaps {
    pub width: u32,
    pub height: u32,
    pub base: Vec<[u8; 4]>,
    pub orm: Vec<[u8; 4]>,
    pub normal: Vec<[u8; 4]>,
    /// Those of [`ExtraMap::ALL`] it has that make its surface.
    pub extras: [Option<Vec<[u8; 4]>>; ExtraMap::SURFACE],
    pub surface: SurfaceSettings,
    /// Its texture repeats beyond the square.
    pub repeat: bool,
}

#[derive(Debug, Clone, Copy)]
struct Tri {
    normals: [Vec3; 3],
    tangents: [Vec4; 3],
    uvs: [Vec2; 3],
    set: u32,
}

/// The model, ready for rays.
#[derive(Debug, Clone)]
pub struct TraceMesh {
    bvh: Bvh,
    places: Vec<[Vec3; 3]>,
    tris: Vec<Tri>,
    /// The ball around it, and the height of the ground under it.
    pub ball: (Vec3, f32),
    pub ground: (Vec3, f32),
}

impl TraceMesh {
    /// The triangles of `surface` that `shown` says so of (by Texture Set slot, object and tile),
    /// `material_to_set` telling the slot of each material.
    pub fn new(
        surface: &SurfaceMesh,
        material_to_set: &[Option<usize>],
        shown: impl Fn(usize, u32, u32) -> bool,
    ) -> TraceMesh {
        let mut places = Vec::new();
        let mut tris = Vec::new();
        for (t, corners) in surface.triangles.iter().enumerate() {
            let material = surface.triangle_material[t] as usize;
            let Some(set) = material_to_set.get(material).copied().flatten() else {
                continue;
            };
            let tile = surface.triangle_tile.get(t).copied().unwrap_or_default();
            if !shown(set, surface.triangle_object[t], tile) {
                continue;
            }
            let of = |v: &Vec<Vec3>| corners.map(|i| v[i as usize]);
            places.push(of(&surface.positions));
            tris.push(Tri {
                normals: of(&surface.normals),
                tangents: surface
                    .tangents
                    .get(t)
                    .copied()
                    .unwrap_or([Vec4::new(1.0, 0.0, 0.0, 1.0); 3]),
                uvs: corners.map(|i| surface.uvs[i as usize]),
                set: set as u32,
            });
        }
        let (lo, hi) = surface.bounds();
        let size = (hi - lo).max_element().max(1e-3);
        TraceMesh {
            bvh: Bvh::build(&places),
            places,
            tris,
            ball: ((lo + hi) * 0.5, ((hi - lo).length() * 0.5).max(1e-4)),
            ground: (
                Vec3::new((lo.x + hi.x) * 0.5, lo.y, (lo.z + hi.z) * 0.5),
                size * 4.0,
            ),
        }
    }

    pub fn triangles(&self) -> usize {
        self.tris.len()
    }
}

/// The environment, ready to be sampled.
#[derive(Debug, Clone)]
pub struct Sky {
    /// All of it, as a mirror shows it, and without its sun.
    whole: Panorama,
    rest: Panorama,
    /// The backdrop's blurs.
    levels: Vec<Panorama>,
    /// How bright each cell is (times how large), summed along each row, and the rows' sums:
    /// the last of each is 1.
    pub rows: Vec<f32>,
    pub columns: Vec<f32>,
    /// The light a level surface gets of it, by [`crate::environment`]'s matt picture.
    matt: Panorama,
}

fn open(l: &crate::environment::Level) -> Panorama {
    Panorama {
        width: l.width,
        height: l.height,
        data: l
            .texels
            .iter()
            .map(|t| [t[0], t[1], t[2]].map(|b| half::f16::from_bits(b).to_f32()))
            .collect(),
    }
}

/// The panorama at `uv`, between its texels (round its sides, not over its poles).
fn look(p: &Panorama, uv: Vec2) -> Vec3 {
    let (w, h) = (p.width as i32, p.height as i32);
    let (x, y) = (uv.x * w as f32 - 0.5, uv.y * h as f32 - 0.5);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let at = |dx: i32, dy: i32| {
        let x = (x.floor() as i32 + dx).rem_euclid(w);
        let y = (y.floor() as i32 + dy).clamp(0, h - 1);
        Vec3::from(p.data[(y * w + x) as usize])
    };
    at(0, 0)
        .lerp(at(1, 0), fx)
        .lerp(at(0, 1).lerp(at(1, 1), fx), fy)
}

fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

impl Sky {
    pub fn new(map: &EnvironmentMap) -> Sky {
        let whole = open(&map.levels[0]);
        let rest = map.without_sun();
        let (columns, rows) = SKY;
        let mut cells = vec![0.0f32; columns * rows];
        // Every texel counts, for its cell.
        let (w, h) = (rest.width as usize, rest.height as usize);
        for (i, c) in rest.data.iter().enumerate() {
            let (x, y) = (i % w, i / w);
            let area = ((y as f32 + 0.5) / h as f32 * PI).sin();
            cells[y * rows / h * columns + x * columns / w] += luminance(Vec3::from(*c)) * area;
        }
        // (Nowhere is so dark that it is never looked at: what is between texels would be missed.)
        let mean = cells.iter().sum::<f32>() / cells.len() as f32;
        for c in &mut cells {
            *c += 0.02 * mean + 1e-12;
        }
        let mut sums = vec![0.0f32; columns * rows];
        let mut down = vec![0.0f32; rows];
        let mut all = 0.0f64;
        for y in 0..rows {
            let row = &cells[y * columns..][..columns];
            let total: f64 = row.iter().map(|&v| f64::from(v)).sum();
            let mut sum = 0.0f64;
            for (x, &v) in row.iter().enumerate() {
                sum += f64::from(v);
                sums[y * columns + x] = (sum / total) as f32;
            }
            sums[y * columns + columns - 1] = 1.0;
            all += total;
            down[y] = all as f32;
        }
        for v in &mut down {
            *v = (f64::from(*v) / all) as f32;
        }
        down[rows - 1] = 1.0;
        Sky {
            whole,
            rest,
            levels: map.levels.iter().skip(1).map(open).collect(),
            rows: down,
            columns: sums,
            matt: open(&map.matt),
        }
    }

    /// The backdrop in direction `d` (not turned), from sharp (0) to the last level.
    fn backdrop(&self, d: Vec3, level: f32) -> Vec3 {
        let uv = coords(d);
        let last = self.levels.len() as f32;
        let level = level.clamp(0.0, last);
        let of = |k: usize| match k {
            0 => look(&self.whole, uv),
            k => look(&self.levels[k - 1], uv),
        };
        let k = level.floor() as usize;
        of(k).lerp(of((k + 1).min(self.levels.len())), level - k as f32)
    }

    /// A direction by how much light comes from it, and how likely it was (per solid angle).
    fn sample(&self, u: Vec2) -> (Vec3, f32) {
        let (columns, rows) = SKY;
        let y = self.rows.partition_point(|&v| v < u.y).min(rows - 1);
        let row = &self.columns[y * columns..][..columns];
        let x = row.partition_point(|&v| v < u.x).min(columns - 1);
        let within = |sums: &[f32], k: usize, u: f32| {
            let low = if k == 0 { 0.0 } else { sums[k - 1] };
            ((u - low) / (sums[k] - low).max(1e-12)).clamp(0.0, 0.999_99)
        };
        let uv = Vec2::new(
            (x as f32 + within(row, x, u.x)) / columns as f32,
            (y as f32 + within(&self.rows, y, u.y)) / rows as f32,
        );
        let d = direction(uv);
        (d, self.likely(d))
    }

    /// How likely [`Sky::sample`] gives `d`.
    fn likely(&self, d: Vec3) -> f32 {
        let (columns, rows) = SKY;
        let uv = coords(d);
        let x = ((uv.x * columns as f32) as usize).min(columns - 1);
        let y = ((uv.y * rows as f32) as usize).min(rows - 1);
        let step = |sums: &[f32], k: usize| sums[k] - if k == 0 { 0.0 } else { sums[k - 1] };
        let cell = step(&self.rows, y) * step(&self.columns[y * columns..][..columns], x);
        let across = (1.0 - d.y * d.y).max(1e-8).sqrt();
        cell * (columns * rows) as f32 / (2.0 * PI * PI * across)
    }
}

/// All a picture is traced from. (The camera and the light are not in it: they change more often.)
#[derive(Debug, Clone)]
pub struct Scene {
    pub mesh: Arc<TraceMesh>,
    pub maps: Arc<Vec<Option<TraceMaps>>>,
    pub sky: Arc<Sky>,
    pub environment: Arc<EnvironmentMap>,
}

/// The view a picture is traced for.
#[derive(Debug, Clone)]
pub struct View {
    /// From the picture to the world, and the camera's place; `flat`: rays go side by side.
    behind: Mat4,
    pub size: (u32, u32),
    /// The two lights: towards them, their light, and how wide they are (radius of the disc one
    /// away).
    pub lights: [(Vec3, Vec3, f32); 2],
    /// How bright the environment is, and its turn in degrees.
    pub intensity: f32,
    pub rotation: f32,
    /// The backdrop's blur, where it is the environment.
    pub backdrop: Option<f32>,
    /// How dark the shadow on the ground is, if there is one.
    pub ground: Option<f32>,
    pub settings: TraceSettings,
    /// How many metres a length of one is.
    pub unit: f32,
}

impl View {
    pub fn new(
        size: (u32, u32),
        frame: &FrameParams,
        environment: &EnvironmentMap,
        settings: TraceSettings,
    ) -> View {
        let cam = frame.camera;
        let aspect = size.0 as f32 / size.1 as f32;
        let l = &frame.lighting;
        let (key, color, rim) = main_light(l, environment, &cam);
        let soft = l.shadows.map_or(0.3, |s| s.softness);
        View {
            behind: (cam.projection(aspect) * cam.view()).inverse(),
            size,
            lights: [
                (key, color, 0.004 + 0.12 * soft * soft),
                (
                    Vec3::new(-key.x, 0.45, -key.z).normalize_or(Vec3::Y),
                    Vec3::new(0.6, 0.65, 0.75) * rim,
                    0.02,
                ),
            ],
            intensity: l.intensity,
            rotation: l.rotation,
            backdrop: match l.background {
                Background::Environment(blur) if !frame.bare => {
                    Some(blur * (environment.levels.len() - 1) as f32)
                }
                _ => None,
            },
            ground: l.shadows.filter(|s| s.ground).map(|s| s.strength),
            settings,
            unit: frame.unit,
        }
    }

    /// The ray through `at` (pixels, from the picture's upper left corner).
    fn ray(&self, at: Vec2) -> (Vec3, Vec3) {
        let x = 2.0 * at.x / self.size.0 as f32 - 1.0;
        let y = 1.0 - 2.0 * at.y / self.size.1 as f32;
        let near = self.behind.project_point3(Vec3::new(x, y, 0.0));
        let far = self.behind.project_point3(Vec3::new(x, y, 1.0));
        (near, (far - near).normalize_or(-Vec3::Z))
    }
}

// ---- Random numbers ---------------------------------------------------------------------------

fn hash(x: u32) -> u32 {
    let x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    let x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Laine and Karras' scrambling: Owen's, of numbers whose bits are in reverse.
fn scramble(x: u32, seed: u32) -> u32 {
    let mut x = x.reverse_bits().wrapping_add(seed);
    x ^= x.wrapping_mul(0x6c50_b47c);
    x ^= x.wrapping_mul(0xb82f_1e52);
    x ^= x.wrapping_mul(0xc7af_e638);
    x ^= x.wrapping_mul(0x8d22_f6e6);
    x.reverse_bits()
}

/// What one path found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    /// Its light; w: how far the pixel is covered.
    pub light: Vec4,
    /// What the surface it met first is painted with, and its normal there (white and nothing where
    /// it met none).
    pub albedo: Vec3,
    pub normal: Vec3,
}

/// The numbers of one path: pairs of Sobol's sequence, scrambled anew for each pixel and each pair
/// (Burley 2020), so that the samples of a pixel are spread evenly in every choice.
#[derive(Debug, Clone, Copy)]
pub struct Random {
    seed: u32,
    index: u32,
    pair: u32,
}

impl Random {
    pub fn new(x: u32, y: u32, sample: u32) -> Random {
        Random {
            seed: hash(x.wrapping_add(hash(y.wrapping_add(0x5bd1_e995)))),
            index: sample,
            pair: 0,
        }
    }

    /// Two numbers from 0 to 1.
    pub fn two(&mut self) -> Vec2 {
        let key = hash(self.seed ^ self.pair.wrapping_mul(0x9e37_79b9));
        self.pair += 1;
        let i = scramble(self.index, key);
        let mut second = 0u32;
        let mut v = 1u32 << 31;
        let mut rest = i;
        for _ in 0..32 {
            if rest & 1 == 1 {
                second ^= v;
            }
            rest >>= 1;
            v ^= v >> 1;
        }
        let unit = |b: u32| (b >> 8) as f32 / 16_777_216.0;
        Vec2::new(
            unit(scramble(i.reverse_bits(), hash(key ^ 0x51f2_9d1b))),
            unit(scramble(second, hash(key ^ 0xa3c5_9ac3))),
        )
    }
}

// ---- Surfaces ---------------------------------------------------------------------------------

/// sRGB bytes as light.
static LIGHT: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|k| srgb_to_linear(k as f32 / 255.0)));

impl TraceMaps {
    /// `map` at `uv`, between its texels; colours as light.
    pub(crate) fn read(&self, map: &[[u8; 4]], uv: Vec2, color: bool) -> Vec4 {
        // (The first three may be finer than the others.)
        let by = (self.base.len() / map.len().max(1)).max(1).ilog2() / 2;
        let (w, h) = ((self.width >> by) as i32, (self.height >> by) as i32);
        let uv = if self.repeat {
            uv - uv.floor()
        } else {
            uv.clamp(Vec2::ZERO, Vec2::ONE)
        };
        let (x, y) = (uv.x * w as f32 - 0.5, uv.y * h as f32 - 0.5);
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let at = |dx: i32, dy: i32| {
            let (x, y) = (x.floor() as i32 + dx, y.floor() as i32 + dy);
            let (x, y) = match self.repeat {
                true => (x.rem_euclid(w), y.rem_euclid(h)),
                false => (x.clamp(0, w - 1), y.clamp(0, h - 1)),
            };
            let t = map[(y * w + x) as usize];
            let light = |b: u8| match color {
                true => LIGHT[usize::from(b)],
                false => f32::from(b) / 255.0,
            };
            Vec4::new(
                light(t[0]),
                light(t[1]),
                light(t[2]),
                f32::from(t[3]) / 255.0,
            )
        };
        at(0, 0)
            .lerp(at(1, 0), fx)
            .lerp(at(0, 1).lerp(at(1, 1), fx), fy)
    }

    /// The weights of tiled materials at `uv`, between the texels of these maps.
    pub(crate) fn weights<const N: usize>(&self, all: &[[f32; N]], uv: Vec2) -> [f32; N] {
        let (w, h) = (self.width as i32, self.height as i32);
        let (x, y) = (uv.x * w as f32 - 0.5, uv.y * h as f32 - 0.5);
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let mut out = [0.0; N];
        for (dx, dy, share) in [
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ] {
            let (x, y) = (x.floor() as i32 + dx, y.floor() as i32 + dy);
            let (x, y) = match self.repeat {
                true => (x.rem_euclid(w), y.rem_euclid(h)),
                false => (x.clamp(0, w - 1), y.clamp(0, h - 1)),
            };
            for (out, v) in out.iter_mut().zip(all[(y * w + x) as usize]) {
                *out += share * v;
            }
        }
        out
    }

    fn extra(&self, map: ExtraMap, uv: Vec2) -> Vec4 {
        match (self.extras.get(map as usize), map.pair()) {
            (Some(Some(texels)), pair) => self.read(texels, uv, pair.is_some()),
            (_, Some((color, value))) => {
                let v = |c: Channel| c.default_value();
                v(color).truncate().extend(v(value).x)
            }
            (_, None) if map == ExtraMap::Fine => Vec4::new(0.0, 0.0, 0.0, 0.5),
            _ => Vec4::new(0.0, 0.5, 0.0, 0.0),
        }
    }

    /// How much of the surface is there at `uv`.
    fn opacity(&self, uv: Vec2) -> f32 {
        let s = &self.surface;
        if self.extras[ExtraMap::Emission as usize].is_none() {
            return 1.0;
        }
        match s.opacity {
            OpacityMode::Ignore => 1.0,
            OpacityMode::Blend => self.extra(ExtraMap::Emission, uv).w,
            OpacityMode::Cutout => {
                f32::from(u8::from(self.extra(ExtraMap::Emission, uv).w > s.cutoff))
            }
        }
    }

    fn point(&self, uv: Vec2) -> Point {
        let s = &self.surface;
        let orm = self.read(&self.orm, uv, false);
        let specular = self.extra(ExtraMap::Specular, uv);
        let coat = self.extra(ExtraMap::Coat, uv);
        let fuzz = self.extra(ExtraMap::Fuzz, uv);
        let under = self.extra(ExtraMap::Subsurface, uv);
        let through = self.extra(ExtraMap::Transmission, uv);
        let fine = self.extra(ExtraMap::Fine, uv);
        let film = self.extra(ExtraMap::Film, uv);
        Point {
            base_color: self.read(&self.base, uv, true).truncate(),
            metalness: orm.z,
            roughness: orm.y.clamp(0.03, 1.0),
            diffuse_roughness: s.diffuse_roughness,
            specular_level: specular.w,
            specular_color: specular.truncate(),
            anisotropy: fine.x,
            ior: s.ior,
            coat: coat.w,
            coat_color: coat.truncate(),
            coat_roughness: fine.z.max(0.03),
            coat_ior: s.coat_ior,
            coat_darkening: s.coat_darkening,
            fuzz: fuzz.w,
            fuzz_color: fuzz.truncate(),
            fuzz_roughness: fine.w,
            subsurface: under.w,
            subsurface_color: under.truncate(),
            transmission: through.w,
            transmission_color: through.truncate(),
            film: film.x,
            film_thickness: film.y,
            film_ior: s.thin_film_ior,
        }
    }
}

/// Axes to turn directions into, and back.
#[derive(Debug, Clone, Copy)]
struct Axes {
    t: Vec3,
    b: Vec3,
    n: Vec3,
}

impl Axes {
    fn into(self, d: Vec3) -> Vec3 {
        Vec3::new(d.dot(self.t), d.dot(self.b), d.dot(self.n))
    }

    fn out(self, d: Vec3) -> Vec3 {
        self.t * d.x + self.b * d.y + self.n * d.z
    }

    /// About `n`, the first axis along `t` as far as it can be.
    fn new(n: Vec3, t: Vec3) -> Axes {
        let mut t = t - n * n.dot(t);
        if t.length_squared() < 1e-10 {
            t = n.cross(if n.x.abs() > 0.7 { Vec3::Y } else { Vec3::X });
        }
        let t = t.normalize();
        Axes {
            t,
            b: n.cross(t),
            n,
        }
    }
}

/// A place a path is at: what the surface is there.
struct Place<'a> {
    at: Vec3,
    /// The triangle's own normal, on the ray's side.
    flat: Vec3,
    base: Axes,
    coat: Axes,
    point: Point,
    maps: &'a TraceMaps,
    emission: Vec3,
    /// The ray came from the side the triangle faces.
    front: bool,
}

/// What a path is inside of.
#[derive(Debug, Clone, Copy)]
struct Inside {
    /// How much light is lost, and of that scattered, for each length.
    lost: Vec3,
    scattered: Vec3,
    /// How far forward it is scattered.
    forward: f32,
    /// Under skin (and not in glass): it comes out as from a matt surface.
    skin: bool,
}

/// What light under a surface does so that `color` comes out of it (Kulla and Conty 2017): the
/// share that is scattered, not lost, each time.
pub fn scatter_albedo(color: Vec3, forward: f32) -> Vec3 {
    color.clamp(Vec3::ZERO, Vec3::splat(0.999)).map(|a| {
        let s = 4.097_12 + 4.208_63 * a - (9.592_17 + 41.680_8 * a + 17.712_6 * a * a).sqrt();
        (1.0 - s * s) / (1.0 - forward * s * s)
    })
}

/// Scattering that leans forward by `g` (Henyey and Greenstein), from direction `d`.
fn scatter(d: Vec3, g: f32, u: Vec2) -> Vec3 {
    let cos = if g.abs() < 1e-3 {
        1.0 - 2.0 * u.x
    } else {
        let q = (1.0 - g * g) / (1.0 - g + 2.0 * g * u.x);
        (1.0 + g * g - q * q) / (2.0 * g)
    }
    .clamp(-1.0, 1.0);
    let sin = (1.0 - cos * cos).max(0.0).sqrt();
    let (s, c) = (2.0 * PI * u.y).sin_cos();
    Axes::new(d, Vec3::X)
        .out(Vec3::new(sin * c, sin * s, cos))
        .normalize()
}

/// The indices glass has for red, green and blue light, by its Abbe number (Cauchy's formula).
fn dispersed(ior: f32, s: &SurfaceSettings, color: usize) -> f32 {
    if s.dispersion <= 0.0 {
        return ior;
    }
    const WAVES: [f32; 3] = [0.630, 0.532, 0.465];
    let square = |w: f32| 1.0 / (w * w);
    let b = (ior - 1.0) * s.dispersion / (s.abbe_number * (square(0.4861) - square(0.6563)));
    (ior + b * (square(WAVES[color]) - square(0.5876))).max(1.001)
}

fn bend(v: Vec3, h: Vec3, eta: f32) -> Option<Vec3> {
    // (`v` points away from the surface, on the side of `h`; `eta`: this side's index over the
    // other's.)
    let c = v.dot(h);
    let k = 1.0 - eta * eta * (1.0 - c * c);
    (k > 0.0).then(|| h * (eta * c - k.sqrt()) - v * eta)
}

/// The chances of the ways light goes on from a surface.
#[derive(Debug, Clone, Copy)]
struct Chances {
    fuzz: f32,
    coat: f32,
    shine: f32,
    matt: f32,
    skin: f32,
    through: f32,
}

impl Chances {
    fn of(o: &Lobes, cos: f32, coat_cos: f32) -> Chances {
        let shine = |w: Vec3, f: &openpbr::Fresnel, cos: f32, r: f32| {
            let a = openpbr::albedo(f, cos, r);
            luminance(w * a.all / a.again)
        };
        let gloss = shine(o.gloss, &o.gloss_fresnel, cos, o.roughness);
        let c = Chances {
            fuzz: luminance(o.fuzz),
            coat: shine(o.coat, &o.coat_fresnel, coat_cos, o.coat_roughness),
            shine: shine(o.metal, &o.metal_fresnel, cos, o.roughness) + gloss,
            matt: luminance(o.diffuse),
            skin: luminance(o.under),
            through: (luminance(o.through) - gloss).max(0.2 * luminance(o.through)),
        };
        let all = c.fuzz + c.coat + c.shine + c.matt + c.skin + c.through;
        if all <= 1e-9 {
            return Chances {
                fuzz: 0.0,
                coat: 0.0,
                shine: 0.0,
                matt: 1.0,
                skin: 0.0,
                through: 0.0,
            };
        }
        let k = 1.0 / all;
        Chances {
            fuzz: c.fuzz * k,
            coat: c.coat * k,
            shine: c.shine * k,
            matt: c.matt * k,
            skin: c.skin * k,
            through: c.through * k,
        }
    }

    /// How likely light is reflected towards `l` seen from `v` (both in the base's frame, and in
    /// the coat's).
    fn likely(&self, o: &Lobes, v: Vec3, l: Vec3, coat_v: Vec3, coat_l: Vec3) -> f32 {
        let facet = |v: Vec3, l: Vec3, a: Vec2| {
            if l.z <= 0.0 {
                return 0.0;
            }
            let h = (v + l).normalize();
            openpbr::d_ggx(h, a) / ((1.0 + openpbr::smith(v, a)) * 4.0 * v.z)
        };
        let mut p = 0.0;
        if self.fuzz > 0.0 {
            p += self.fuzz * openpbr::fuzz_lobe(v, l, o.fuzz_roughness);
        }
        if self.coat > 0.0 {
            p += self.coat * facet(coat_v, coat_l, o.coat_alpha);
        }
        if self.shine > 0.0 {
            p += self.shine * facet(v, l, o.alpha);
        }
        p + self.matt * l.z.max(0.0) / PI
    }
}

impl Scene {
    /// How far off the surface the next ray starts.
    fn gap(&self) -> f32 {
        3e-5 * self.mesh.ball.1
    }

    /// The nearest surface that is there along a ray, and how far it is. What is cut out, or lets
    /// some light by, is there as often as it says.
    fn meet(&self, mut from: Vec3, d: Vec3, r: &mut Random) -> Option<(f32, usize, Vec3, bool)> {
        let mut gone = 0.0;
        for _ in 0..MAX_CUT {
            let hit = self.mesh.bvh.intersect(from, d, f32::INFINITY)?;
            let t = hit.triangle as usize;
            let tri = &self.mesh.tris[t];
            let maps = self.maps.get(tri.set as usize)?.as_ref()?;
            let there = maps.opacity(uv_at(tri, hit.barycentric));
            if there >= 1.0 || r.two().x < there {
                return Some((gone + hit.t, t, hit.barycentric, hit.front_facing));
            }
            let step = hit.t + self.gap();
            gone += step;
            from += d * step;
        }
        None
    }

    /// How much light gets along a ray that nothing solid stops. `clear`: glass lets it by, tinted
    /// (for lights whose way through glass no path finds).
    fn passes(&self, mut from: Vec3, d: Vec3, clear: bool) -> Vec3 {
        let mut light = Vec3::ONE;
        for _ in 0..MAX_CUT {
            let Some(hit) = self.mesh.bvh.intersect(from, d, f32::INFINITY) else {
                return light;
            };
            let tri = &self.mesh.tris[hit.triangle as usize];
            let Some(Some(maps)) = self.maps.get(tri.set as usize) else {
                return light;
            };
            let uv = uv_at(tri, hit.barycentric);
            let there = maps.opacity(uv);
            let mut by = Vec3::splat(1.0 - there);
            if clear && maps.extras[ExtraMap::Transmission as usize].is_some() {
                let t = maps.extra(ExtraMap::Transmission, uv);
                // (Half the tint at each of its two sides.)
                by += there * t.w * t.truncate().map(f32::sqrt) * 0.96;
            }
            light *= by;
            if light.max_element() < 1e-3 {
                return Vec3::ZERO;
            }
            from += d * (hit.t + self.gap());
        }
        Vec3::ZERO
    }

    fn place(
        &self,
        from: Vec3,
        d: Vec3,
        (t, k, bary, front): (f32, usize, Vec3, bool),
    ) -> Place<'_> {
        let tri = &self.mesh.tris[k];
        let maps = self.maps[tri.set as usize].as_ref().expect("met");
        let uv = uv_at(tri, bary);
        let mix = |v: [Vec3; 3]| v[0] * bary.x + v[1] * bary.y + v[2] * bary.z;
        let side = if front { 1.0 } else { -1.0 };
        let normal = mix(tri.normals) * side;
        let tangent = mix(tri.tangents.map(|t| t.truncate())) * side;
        let encoded = maps.read(&maps.normal, uv, false).truncate() * 2.0 - 1.0;
        let across = tri.tangents[0].w * normal.cross(tangent);
        let n = (encoded.x * tangent + encoded.y * across + encoded.z * normal)
            .normalize_or(normal.normalize_or(-d));
        let smooth = normal.normalize_or(-d);
        // (A normal that leans away from the ray is turned up until it is seen.)
        let seen = |n: Vec3| {
            let c = n.dot(-d);
            if c < 0.01 {
                (n - d * (0.01 - c)).normalize()
            } else {
                n
            }
        };
        let (n, smooth) = (seen(n), seen(smooth));
        let point = maps.point(uv);
        let angle = maps.extra(ExtraMap::Fine, uv).y * 2.0 * PI;
        let base = Axes::new(n, tangent);
        let base = Axes::new(n, base.t * angle.cos() + base.b * angle.sin());
        let coat_n = seen(smooth.lerp(n, maps.surface.coat_relief).normalize_or(n));
        let flat = self.mesh.flat_normal(k) * side;
        Place {
            at: from + d * t,
            flat,
            base,
            coat: Axes::new(coat_n, base.t),
            point,
            maps,
            emission: maps.extra(ExtraMap::Emission, uv).truncate() * maps.surface.emission,
            front,
        }
    }

    /// The environment's light from `d`.
    fn sky(&self, view: &View, d: Vec3) -> Vec3 {
        look(&self.sky.rest, coords(turned(d, -view.rotation))) * view.intensity
    }

    /// The light that reaches a surface at `at` from the environment and the lights, each looked
    /// for once: `send` says how much of the light from a direction goes on, and how likely the
    /// path would have gone there itself.
    fn lit(
        &self,
        view: &View,
        at: Vec3,
        flat: Vec3,
        r: &mut Random,
        send: impl Fn(Vec3) -> (Vec3, f32),
    ) -> Vec3 {
        let start = |l: Vec3| at + flat * self.gap() * l.dot(flat).signum();
        let mut sum = Vec3::ZERO;
        let (d, likely) = self.sky.sample(r.two());
        let l = turned(d, view.rotation);
        if l.dot(flat) > 0.0 && likely > 0.0 && view.intensity > 0.0 {
            let (f, own) = send(l);
            if f.max_element() > 0.0 {
                let by = self.passes(start(l), l, false);
                sum += f * by * self.sky(view, l) / (likely + own);
            }
        }
        for (towards, color, wide) in view.lights {
            let u = r.two();
            if color.max_element() <= 0.0 {
                continue;
            }
            let disc = Vec2::from_angle(2.0 * PI * u.y) * u.x.sqrt() * wide;
            let l = Axes::new(towards, Vec3::X)
                .out(Vec3::new(disc.x, disc.y, 1.0))
                .normalize();
            if l.dot(flat) <= 0.0 {
                continue;
            }
            let (f, _) = send(l);
            if f.max_element() > 0.0 {
                sum += f * color * self.passes(start(l), l, true);
            }
        }
        sum
    }

    /// The light one path finds through `at` of the picture, and how much of the pixel the scene
    /// covers.
    fn follow(
        &self,
        view: &View,
        at: Vec2,
        r: &mut Random,
        first: &mut (Vec3, Vec3),
    ) -> (Vec3, f32) {
        let (mut from, mut d) = view.ray(at);
        let mut light = Vec3::ZERO;
        let mut left = Vec3::ONE;
        // How likely the last surface sent the path this way: 0 where nobody else looked for the
        // light there.
        let mut chance = 0.0f32;
        let mut inside: Option<Inside> = None;
        let mut color: Option<usize> = None;
        let (mut bounces, mut scatters) = (0u32, 0u32);
        // (No path does more: every turn is a bounce or a scattering.)
        for turn in 0..MAX_BOUNCES + MAX_SCATTERS + 1 {
            let hit = self.meet(from, d, r);
            if let Some(m) = inside {
                let far = hit.map_or(f32::INFINITY, |h| h.0);
                // One colour chooses how far; all are weighed.
                let share = left * m.lost;
                let share = share / share.element_sum().max(1e-20);
                let u = r.two();
                let k = if u.x < share.x {
                    0
                } else if u.x < share.x + share.y {
                    1
                } else {
                    2
                };
                let go = if m.scattered.max_element() > 0.0 {
                    -(1.0 - u.y).max(1e-9).ln() / m.lost[k].max(1e-9)
                } else {
                    f32::INFINITY
                };
                if go < far {
                    let by = (-m.lost * go).exp();
                    let likely = (share * m.lost * by).element_sum().max(1e-20);
                    left *= m.scattered * by / likely;
                    from += d * go;
                    d = scatter(d, m.forward, r.two());
                    scatters += 1;
                    chance = 0.0;
                    if !self.lives(&mut left, (scatters, 16), 1.0, r) {
                        break;
                    }
                    if scatters >= MAX_SCATTERS {
                        // (A white body lets some go on for very long: those go straight out, as
                        // weak as if they had gone on for as long again.)
                        let again = m.scattered / m.lost.max(Vec3::splat(1e-20));
                        left *= again.map(|a| a.powi(MAX_SCATTERS as i32));
                        inside = Some(Inside {
                            lost: m.lost - m.scattered,
                            scattered: Vec3::ZERO,
                            ..m
                        });
                    }
                    continue;
                }
                if hit.is_none() {
                    // (Out through a hole in the model.)
                    inside = None;
                } else {
                    let by = (-m.lost * far).exp();
                    let likely = match m.scattered.max_element() > 0.0 {
                        true => (share * by).element_sum().max(1e-20),
                        false => 1.0,
                    };
                    left *= by / likely;
                }
            }
            let Some(hit) = hit else {
                if turn == 0 {
                    return self.behind_all(view, from, d, r);
                }
                let sky = self.sky(view, d);
                let own = if chance > 0.0 {
                    chance / (chance + self.sky.likely(turned(d, -view.rotation)))
                } else {
                    1.0
                };
                light += self.held(view, left * sky * own, bounces);
                break;
            };
            let p = self.place(from, d, hit);
            let v = -d;
            if turn == 0 {
                // (Glass has what is behind it on it.)
                let clear = p.point.transmission * (1.0 - p.point.metalness);
                *first = (p.point.base_color.lerp(Vec3::ONE, clear), p.base.n);
            }
            if inside.is_some_and(|m| m.skin) {
                // Out of the skin: as from a matt surface, on its other side.
                inside = None;
                let out = -p.flat;
                let axes = Axes::new(out, Vec3::X);
                let send = |l: Vec3| {
                    let c = l.dot(out).max(0.0) / PI;
                    (Vec3::splat(c), c)
                };
                light += self.held(view, left * self.lit(view, p.at, out, r, send), bounces);
                d = axes.out(openpbr::sample_cosine(r.two()));
                chance = (d.dot(out) / PI).max(1e-6);
                from = p.at + out * self.gap();
                bounces += 1;
                if bounces > view.settings.bounces || !self.lives(&mut left, (bounces, 3), 0.98, r)
                {
                    break;
                }
                continue;
            }
            let s = &p.maps.surface;
            if let Some(m) = inside.filter(|_| !p.front && p.point.transmission > 0.0) {
                // Out of the glass, or back into it.
                let _ = m;
                let pick = *color.get_or_insert_with(|| (r.two().x * 3.0).min(2.0) as usize);
                let eta = dispersed(s.ior, s, pick);
                if s.dispersion > 0.0 && left.min_element() > 0.0 {
                    left *= only(pick);
                }
                let lv = p.base.into(v);
                let lv = Vec3::new(lv.x, lv.y, lv.z.max(1e-3)).normalize();
                let a = openpbr::alphas(p.point.roughness, p.point.anisotropy);
                let h = openpbr::sample_facet(lv, a, r.two());
                let back = openpbr::fresnel_exact(lv.dot(h), 1.0 / eta);
                let bent = bend(lv, h, eta).filter(|_| r.two().x >= back);
                let l = bent.unwrap_or(h * (2.0 * lv.dot(h)) - lv);
                let flat = Vec3::new(l.x, l.y, l.z.abs().max(1e-4));
                left *= (1.0 + openpbr::smith(lv, a))
                    / (1.0 + openpbr::smith(lv, a) + openpbr::smith(flat, a))
                    * openpbr::through_again(lv.z, p.point.roughness, false);
                d = p.base.out(l).normalize();
                let side = if bent.is_some() { -p.flat } else { p.flat };
                if bent.is_some() {
                    inside = None;
                }
                from = p.at + side * self.gap();
                chance = 0.0;
                bounces += 1;
                if bounces > view.settings.bounces.max(12)
                    || !self.lives(&mut left, (bounces, 6), 0.98, r)
                {
                    break;
                }
                continue;
            }
            let seen = |axes: Axes| {
                let q = axes.into(v);
                Vec3::new(q.x, q.y, q.z.max(1e-3)).normalize()
            };
            let (lv, cv) = (seen(p.base), seen(p.coat));
            let o = p.point.lobes(lv.z, cv.z);
            light += self.held(view, left * p.emission * o.over, bounces);
            if bounces >= view.settings.bounces {
                break;
            }
            let chances = Chances::of(&o, lv.z, cv.z);
            let send = |l: Vec3| {
                let (q, c) = (p.base.into(l), p.coat.into(l));
                (
                    o.reflected_here(lv, q, cv, c),
                    chances.likely(&o, lv, q, cv, c),
                )
            };
            light += self.held(view, left * self.lit(view, p.at, p.flat, r, send), bounces);

            // On.
            let mut u = r.two().x;
            let w = r.two();
            bounces += 1;
            if u < chances.skin {
                // Into the skin.
                let n = -p.base.n;
                d = Axes::new(n, Vec3::X).out(openpbr::sample_cosine(w));
                if d.dot(p.flat) >= 0.0 {
                    d = Axes::new(-p.flat, Vec3::X).out(openpbr::sample_cosine(w));
                }
                left *= o.under / chances.skin;
                let radius = crate::scatter_radius(s, view.unit).map(|r| r.max(1e-6));
                let g = s.subsurface_anisotropy.clamp(-0.95, 0.95);
                let lost = Vec3::ONE / Vec3::from(radius);
                inside = Some(Inside {
                    lost,
                    scattered: lost * scatter_albedo(p.point.subsurface_color, g),
                    forward: g,
                    skin: true,
                });
                from = p.at - p.flat * self.gap();
                chance = 0.0;
            } else if u < chances.skin + chances.through {
                // Through.
                let pick = *color.get_or_insert_with(|| (r.two().x * 3.0).min(2.0) as usize);
                let eta = dispersed(s.ior, s, pick);
                if s.dispersion > 0.0 && left.min_element() > 0.0 {
                    left *= only(pick);
                }
                let h = openpbr::sample_facet(lv, o.alpha, w);
                let f = o.gloss_fresnel.at(lv.dot(h)).max_element();
                left *= o.through * (1.0 - f) / chances.through
                    * openpbr::through_again(lv.z, o.roughness, s.thin_walled);
                let l = if s.thin_walled {
                    let l = h * (2.0 * lv.dot(h)) - lv;
                    Vec3::new(l.x, l.y, -l.z)
                } else {
                    match bend(lv, h, 1.0 / eta) {
                        Some(l) => l,
                        None => break,
                    }
                };
                let flat = Vec3::new(l.x, l.y, l.z.abs().max(1e-4));
                left *= (1.0 + openpbr::smith(lv, o.alpha))
                    / (1.0 + openpbr::smith(lv, o.alpha) + openpbr::smith(flat, o.alpha));
                d = p.base.out(l).normalize();
                if d.dot(p.flat) >= 0.0 {
                    break;
                }
                let deep = s.transmission_depth * 0.01 / view.unit.max(1e-9);
                if s.thin_walled || deep <= 0.0 {
                    left *= p.point.transmission_color;
                }
                if !s.thin_walled {
                    inside = Some(glass(&p.point, s, deep));
                }
                from = p.at - p.flat * self.gap();
                chance = 0.0;
            } else {
                u = (u - chances.skin - chances.through)
                    / (1.0 - chances.skin - chances.through).max(1e-6);
                let rest = 1.0 - chances.skin - chances.through;
                let mirror = |v: Vec3, a: Vec2| {
                    let h = openpbr::sample_facet(v, a, w);
                    h * (2.0 * v.dot(h)) - v
                };
                u *= rest;
                d = if u < chances.fuzz {
                    p.base.out(openpbr::sample_fuzz(lv, o.fuzz_roughness, w))
                } else if u < chances.fuzz + chances.coat {
                    p.coat.out(mirror(cv, o.coat_alpha))
                } else if u < chances.fuzz + chances.coat + chances.shine {
                    p.base.out(mirror(lv, o.alpha))
                } else {
                    p.base.out(openpbr::sample_cosine(w))
                }
                .normalize();
                if d.dot(p.flat) <= 0.0 {
                    break;
                }
                let (f, likely) = send(d);
                if likely <= 0.0 {
                    break;
                }
                left *= f / likely;
                chance = likely;
                from = p.at + p.flat * self.gap();
            }
            if !self.lives(&mut left, (bounces, 3), 0.98, r) {
                break;
            }
        }
        (light, 1.0)
    }

    /// Paths that carry little light are given up, by chance; those that go on carry more for it.
    /// (`likely`: how likely they go on at the most. Inside a white body all do: chance after
    /// chance would leave a few that carry very much.)
    fn lives(
        &self,
        left: &mut Vec3,
        (turn, from): (u32, u32),
        likely: f32,
        r: &mut Random,
    ) -> bool {
        if !left.is_finite() || left.max_element() <= 0.0 {
            return false;
        }
        if turn < from {
            return true;
        }
        let p = left.max_element().min(likely);
        if r.two().x >= p {
            return false;
        }
        *left /= p;
        true
    }

    /// Light found, no brighter than wanted (what is seen at once is not held back).
    fn held(&self, view: &View, light: Vec3, bounces: u32) -> Vec3 {
        if !light.is_finite() {
            return Vec3::ZERO;
        }
        let most = light.max_element();
        let limit = view.settings.clamp;
        if bounces == 0 || limit <= 0.0 || most <= limit {
            return light;
        }
        light * (limit / most)
    }

    /// What a camera ray that meets nothing sees: the backdrop, and the shadow on the ground.
    fn behind_all(&self, view: &View, from: Vec3, d: Vec3, r: &mut Random) -> (Vec3, f32) {
        let mut dark = 0.0;
        let (middle, wide) = self.mesh.ground;
        let t = (middle.y - from.y) / d.y;
        if let Some(strength) = view.ground
            && d.y < 0.0
            && t > 0.0
        {
            let at = from + d * t;
            let r0 = (at - middle).length() / wide;
            let fade = 1.0 - ((r0 - 0.5) / 0.5).clamp(0.0, 1.0);
            if fade > 0.0 {
                // How much light there would be, and how much of it something keeps away.
                let weigh = Vec3::new(0.2126, 0.7152, 0.0722);
                let sky = luminance(self.sky.on_level_ground()) * view.intensity;
                let lamps: f32 = view
                    .lights
                    .iter()
                    .map(|(l, c, _)| c.dot(weigh) * l.y.max(0.0) / PI)
                    .sum();
                let start = at + Vec3::Y * self.gap();
                let mut kept = 0.0;
                let (e, likely) = self.sky.sample(r.two());
                let l = turned(e, view.rotation);
                if l.y > 0.0 && likely > 0.0 {
                    let by = luminance(self.passes(start, l, false));
                    kept += luminance(self.sky(view, l)) * l.y / PI / likely * (1.0 - by);
                }
                for (towards, c, soft) in view.lights {
                    let u = r.two();
                    if c.max_element() <= 0.0 || towards.y <= 0.0 {
                        continue;
                    }
                    let disc = Vec2::from_angle(2.0 * PI * u.y) * u.x.sqrt() * soft;
                    let l = Axes::new(towards, Vec3::X)
                        .out(Vec3::new(disc.x, disc.y, 1.0))
                        .normalize();
                    let by = luminance(self.passes(start, l, true));
                    kept += c.dot(weigh) * l.y.max(0.0) / PI * (1.0 - by);
                }
                dark = kept / (sky + lamps).max(1e-6) * strength * fade * fade * (3.0 - 2.0 * fade);
            }
        }
        match view.backdrop {
            Some(blur) => {
                let c = self.sky.backdrop(turned(d, -view.rotation), blur) * view.intensity;
                (c * (1.0 - dark).max(0.0), 1.0)
            }
            None => (Vec3::ZERO, dark),
        }
    }

    /// Sample `k` of the pixel `(x, y)`.
    pub fn sample(&self, view: &View, x: u32, y: u32, k: u32) -> Sample {
        let mut r = Random::new(x, y, k);
        // (Spread over a pixel and a half, each side falling off evenly: edges are smooth.)
        let u = r.two();
        let tent = |u: f32| {
            if u < 0.5 {
                (2.0 * u).sqrt() - 1.0
            } else {
                1.0 - (2.0 - 2.0 * u).sqrt()
            }
        };
        let at = Vec2::new(
            x as f32 + 0.5 + 0.75 * tent(u.x),
            y as f32 + 0.5 + 0.75 * tent(u.y),
        );
        let mut first = (Vec3::ONE, Vec3::ZERO);
        let (light, cover) = self.follow(view, at, &mut r, &mut first);
        Sample {
            light: light.extend(cover),
            albedo: first.0,
            normal: first.1,
        }
    }

    /// How far off what the pixel's middle shows is (infinite: nothing).
    pub fn distance(&self, view: &View, x: u32, y: u32) -> f32 {
        let (from, d) = view.ray(Vec2::new(x as f32 + 0.5, y as f32 + 0.5));
        self.mesh
            .bvh
            .intersect(from, d, f32::INFINITY)
            .map_or(f32::INFINITY, |h| h.t)
    }
}

/// Three times the light of one colour, and none of the others.
fn only(color: usize) -> Vec3 {
    let mut c = Vec3::ZERO;
    c[color] = 3.0;
    c
}

/// The inside of glass: `deep` is how far light goes until it has the transmission's colour.
fn glass(p: &Point, s: &SurfaceSettings, deep: f32) -> Inside {
    if deep <= 0.0 {
        return Inside {
            lost: Vec3::ZERO,
            scattered: Vec3::ZERO,
            forward: 0.0,
            skin: false,
        };
    }
    let lost = p
        .transmission_color
        .max(Vec3::splat(1e-4))
        .map(|c| -c.ln() / deep);
    let scattered = Vec3::from(s.transmission_scatter) / deep;
    let absorbed = lost - scattered;
    // (More scattered than lost: then all of it is lost by that much more.)
    let absorbed = absorbed - absorbed.min_element().min(0.0);
    Inside {
        lost: absorbed + scattered,
        scattered,
        forward: s.transmission_scatter_anisotropy.clamp(-0.95, 0.95),
        skin: false,
    }
}

fn uv_at(t: &Tri, b: Vec3) -> Vec2 {
    t.uvs[0] * b.x + t.uvs[1] * b.y + t.uvs[2] * b.z
}

impl TraceMesh {
    pub(crate) fn bvh(&self) -> &Bvh {
        &self.bvh
    }

    /// The normals, tangents and texture coordinates of triangle `k`'s corners, and its Texture
    /// Set.
    pub(crate) fn corner_data(&self, k: usize) -> ([Vec3; 3], [Vec4; 3], [Vec2; 3], u32) {
        let t = &self.tris[k];
        (t.normals, t.tangents, t.uvs, t.set)
    }

    /// The normal of triangle `k` itself, on the side it faces.
    pub(crate) fn flat_normal(&self, k: usize) -> Vec3 {
        let [a, b, c] = self.places[k];
        (b - a)
            .cross(c - a)
            .normalize_or(self.tris[k].normals[0].normalize_or(Vec3::Y))
    }
}

impl Sky {
    /// The picture without its sun, as the card takes it.
    pub(crate) fn rest_level(&self) -> crate::environment::Level {
        crate::environment::Level::of(&self.rest)
    }

    /// The light the ground gets of it.
    pub(crate) fn on_level_ground(&self) -> Vec3 {
        look(&self.matt, coords(Vec3::Y))
    }
}

impl View {
    pub(crate) fn behind(&self) -> Mat4 {
        self.behind
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Lighting, OrbitCamera, ShadowLook};
    use cadmium_material::color::linear_to_srgb;

    /// The same light from everywhere.
    fn even() -> EnvironmentMap {
        EnvironmentMap::new(&Panorama::of(64, |_| Vec3::ONE)).expect("a sky")
    }

    fn byte(v: f32) -> u8 {
        (v * 255.0).round() as u8
    }

    /// Maps of one texel: the surface is the same all over.
    fn maps(p: &Point, surface: SurfaceSettings) -> TraceMaps {
        let c = |c: Vec3, w: f32| {
            let [r, g, b] = c.to_array().map(|v| byte(linear_to_srgb(v)));
            vec![[r, g, b, byte(w)]]
        };
        let mut extras: [Option<Vec<[u8; 4]>>; ExtraMap::SURFACE] = Default::default();
        extras[ExtraMap::Specular as usize] = Some(c(p.specular_color, p.specular_level));
        extras[ExtraMap::Coat as usize] = Some(c(p.coat_color, p.coat));
        extras[ExtraMap::Fuzz as usize] = Some(c(p.fuzz_color, p.fuzz));
        extras[ExtraMap::Subsurface as usize] = Some(c(p.subsurface_color, p.subsurface));
        extras[ExtraMap::Transmission as usize] = Some(c(p.transmission_color, p.transmission));
        extras[ExtraMap::Fine as usize] = Some(vec![[
            byte(p.anisotropy),
            0,
            byte(p.coat_roughness),
            byte(p.fuzz_roughness),
        ]]);
        TraceMaps {
            width: 1,
            height: 1,
            base: c(p.base_color, 1.0),
            orm: vec![[255, byte(p.roughness), byte(p.metalness), 255]],
            normal: vec![[128, 128, 255, 255]],
            extras,
            surface,
            repeat: false,
        }
    }

    fn ball(maps: TraceMaps, environment: EnvironmentMap) -> Scene {
        let scene = cadmium_mesh::fixtures::uv_sphere(64, 32, 1.0);
        let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv set");
        Scene {
            mesh: Arc::new(TraceMesh::new(&surface, &[Some(0)], |_, _, _| true)),
            maps: Arc::new(vec![Some(maps)]),
            sky: Arc::new(Sky::new(&environment)),
            environment: Arc::new(environment),
        }
    }

    fn view(scene: &Scene, lighting: Lighting, size: (u32, u32), bounces: u32) -> View {
        let mut camera = OrbitCamera::default();
        let (c, r) = scene.mesh.ball;
        camera.frame(c - Vec3::splat(r / 1.8), c + Vec3::splat(r / 1.8));
        let frame = FrameParams {
            camera,
            lighting,
            ..Default::default()
        };
        let settings = TraceSettings {
            bounces,
            clamp: 0.0,
        };
        View::new(size, &frame, &scene.environment, settings)
    }

    /// The mean light of the middle of the picture.
    fn middle(scene: &Scene, view: &View, samples: u32) -> Vec3 {
        let (w, h) = view.size;
        let mut sum = Vec3::ZERO;
        let mut n = 0.0;
        for y in 3 * h / 8..5 * h / 8 {
            for x in 3 * w / 8..5 * w / 8 {
                for k in 0..samples {
                    let c = scene.sample(view, x, y, k).light;
                    assert!(c.is_finite() && c.w == 1.0, "{c}");
                    sum += c.truncate();
                    n += 1.0;
                }
            }
        }
        sum / n
    }

    #[test]
    fn random_numbers_are_evenly_spread() {
        // In each pair, 256 samples fall into each of 16x16 cells once, whatever the pixel.
        for (x, y) in [(0, 0), (17, 5), (4000, 3)] {
            let mut seen = vec![[0u32; 256]; 3];
            for k in 0..256 {
                let mut r = Random::new(x, y, k);
                for cells in &mut seen {
                    let u = r.two();
                    assert!((0.0..1.0).contains(&u.x) && (0.0..1.0).contains(&u.y));
                    cells[(u.y * 16.0) as usize * 16 + (u.x * 16.0) as usize] += 1;
                }
            }
            for cells in &seen {
                assert!(cells.iter().all(|&n| n == 1), "{cells:?}");
            }
            assert_ne!(seen[0], seen[1].map(|n| n + 1));
        }
    }

    #[test]
    fn the_sky_is_sampled_by_its_brightness() {
        let bright = Vec3::new(0.3, 0.8, -0.5).normalize();
        let sky = |d: Vec3| Vec3::splat(0.2 + 6.0 * d.dot(bright).max(0.0).powi(30));
        let map = EnvironmentMap::new(&Panorama::of(256, sky)).expect("a sky");
        let s = Sky::new(&map);
        // How likely directions are sums to one, and what is drawn is drawn as likely as is said.
        let (mut all, mut near, mut drawn) = (0.0f64, 0.0f64, 0.0f64);
        let n = 400;
        let toward = |d: Vec3| d.dot(bright) > 0.9;
        for i in 0..n {
            for j in 0..n {
                let uv = Vec2::new((i as f32 + 0.5) / n as f32, (j as f32 + 0.5) / n as f32);
                let d = direction(uv);
                let area = 2.0 * PI * PI * (uv.y * PI).sin() / (n * n) as f32;
                let p = f64::from(s.likely(d) * area);
                all += p;
                near += if toward(d) { p } else { 0.0 };
                let (d, p) = s.sample(uv);
                assert!((p / s.likely(d) - 1.0).abs() < 1e-3 && p > 0.0);
                drawn += f64::from(u8::from(toward(d))) / f64::from(n * n);
            }
        }
        assert!((all - 1.0).abs() < 0.01, "{all}");
        assert!((near - drawn).abs() < 0.02 && near > 0.3, "{near} {drawn}");
    }

    /// White balls in even white light cannot be told from it, whatever they are made of: no light
    /// is made or lost on any way through them.
    #[test]
    fn white_balls_vanish_in_even_light() {
        let white = Point {
            base_color: Vec3::ONE,
            subsurface_color: Vec3::ONE,
            coat_darkening: 0.0,
            roughness: 0.4,
            ..Default::default()
        };
        let plain = SurfaceSettings {
            coat_darkening: 0.0,
            ..Default::default()
        };
        let small = SurfaceSettings {
            // (A twentieth of the ball.)
            subsurface_radius: 5.0,
            subsurface_radius_scale: [1.0; 3],
            ..plain
        };
        let cloudy = SurfaceSettings {
            transmission_depth: 100.0,
            transmission_scatter: [0.0; 3],
            ..plain
        };
        for (name, p, s, off) in [
            (
                "matt",
                Point {
                    specular_level: 0.0,
                    ..white
                },
                plain,
                0.01,
            ),
            ("glossy", white, plain, 0.03),
            (
                "metal",
                Point {
                    metalness: 1.0,
                    ..white
                },
                plain,
                0.03,
            ),
            (
                "coated",
                Point {
                    coat: 1.0,
                    coat_roughness: 0.3,
                    ..white
                },
                plain,
                0.03,
            ),
            ("velvet", Point { fuzz: 1.0, ..white }, plain, 0.03),
            (
                "glass",
                Point {
                    transmission: 1.0,
                    roughness: 0.05,
                    ..white
                },
                plain,
                0.03,
            ),
            (
                "rough glass",
                Point {
                    transmission: 1.0,
                    roughness: 0.5,
                    ..white
                },
                plain,
                0.05,
            ),
            (
                "frosted glass",
                Point {
                    transmission: 1.0,
                    roughness: 0.8,
                    ..white
                },
                plain,
                0.05,
            ),
            (
                "misty glass",
                Point {
                    transmission: 1.0,
                    roughness: 0.3,
                    ..white
                },
                plain,
                0.05,
            ),
            (
                "clear",
                Point {
                    transmission: 1.0,
                    roughness: 0.05,
                    ..white
                },
                cloudy,
                0.03,
            ),
            (
                "sheet",
                Point {
                    transmission: 1.0,
                    ..white
                },
                SurfaceSettings {
                    thin_walled: true,
                    ..plain
                },
                0.03,
            ),
            (
                "skin",
                Point {
                    subsurface: 1.0,
                    specular_level: 0.0,
                    ..white
                },
                small,
                0.04,
            ),
        ] {
            let scene = ball(maps(&p, s), even());
            let v = view(&scene, Lighting::default(), (32, 32), 32);
            let v = View {
                lights: [(Vec3::Y, Vec3::ZERO, 0.0); 2],
                ..v
            };
            let sky = scene.sky(&v, Vec3::Y).x;
            let seen = middle(&scene, &v, 128) / sky;
            assert!((seen - 1.0).abs().max_element() < off, "{name}: {seen}");
        }
    }

    /// Skin has the colour it is given, however light gets about under it.
    #[test]
    fn light_comes_out_of_skin_in_its_colour() {
        let color = Vec3::new(0.8, 0.5, 0.2);
        let p = Point {
            subsurface: 1.0,
            subsurface_color: color,
            specular_level: 0.0,
            ..Default::default()
        };
        for forward in [0.0, 0.6] {
            let s = SurfaceSettings {
                subsurface_radius: 1.0,
                subsurface_radius_scale: [1.0, 0.6, 0.3],
                subsurface_anisotropy: forward,
                ..Default::default()
            };
            let scene = ball(maps(&p, s), even());
            let v = view(&scene, Lighting::default(), (32, 32), 8);
            let v = View {
                lights: [(Vec3::Y, Vec3::ZERO, 0.0); 2],
                ..v
            };
            let seen = middle(&scene, &v, 128) / scene.sky(&v, Vec3::Y).x;
            assert!(
                (seen - color).abs().max_element() < 0.05,
                "{forward}: {seen}"
            );
        }
    }

    /// A matt ball in the light of a lamp is as bright as Lambert says, and dark on the far side.
    #[test]
    fn a_lamp_lights_what_faces_it() {
        let p = Point {
            base_color: Vec3::splat(0.5),
            specular_level: 0.0,
            ..Default::default()
        };
        let scene = ball(maps(&p, SurfaceSettings::default()), even());
        let v = view(&scene, Lighting::default(), (33, 33), 1);
        let (from, d) = v.ray(Vec2::splat(16.5));
        let lamp = |towards: Vec3| View {
            lights: [(towards, Vec3::splat(3.0), 0.0), (Vec3::Y, Vec3::ZERO, 0.0)],
            intensity: 0.0,
            ..v.clone()
        };
        let at = |v: &View| {
            let mut sum = 0.0;
            for k in 0..64 {
                sum += scene.sample(v, 16, 16, k).light.x / 64.0;
            }
            sum
        };
        let _ = from;
        assert!((at(&lamp(-d)) - 0.5 / PI * 3.0).abs() < 0.01);
        assert_eq!(at(&lamp(d)), 0.0);
        // From the side, by the cosine.
        let side = (-d + v.behind.transform_vector3(Vec3::X).normalize_or(Vec3::X)).normalize();
        let expected = 0.5 / PI * 3.0 * side.dot(-d);
        assert!((at(&lamp(side)) - expected).abs() < 0.03, "{expected}");
    }

    /// Without a backdrop the ball covers its pixels and the rest is clear, but for its shadow.
    #[test]
    fn the_ground_has_the_balls_shadow() {
        let scene = ball(
            maps(&Point::default(), SurfaceSettings::default()),
            EnvironmentMap::built_in(crate::environment::STUDIO).expect("studio"),
        );
        let lighting = Lighting {
            light: crate::LightFrom::Direction(Vec3::Y),
            strength: 3.0,
            shadows: Some(ShadowLook {
                strength: 1.0,
                softness: 0.2,
                ground: true,
            }),
            ..Default::default()
        };
        let v = view(&scene, lighting, (32, 32), 4);
        let cover = |x: u32, y: u32| {
            (0..256)
                .map(|k| scene.sample(&v, x, y, k).light.w)
                .sum::<f32>()
                / 256.0
        };
        // Above the ball nothing; the ball; under it, its shadow; far to the side, almost none.
        assert_eq!((cover(16, 0), cover(16, 14)), (0.0, 1.0));
        let shadow = cover(16, 26);
        assert!((0.3..=1.02).contains(&shadow), "{shadow}");
        assert!(cover(0, 24) < 0.6 * shadow);
        assert!(scene.distance(&v, 16, 14).is_finite());
        assert!(scene.distance(&v, 0, 0).is_infinite());
    }

    /// A painted ball in the sun, with few samples and its noise taken out, is nearer to one with
    /// many than it was; and one with many is not spoiled.
    #[test]
    fn a_noisy_picture_is_cleaned() {
        let bright = Vec3::new(0.3, 0.8, 0.5).normalize();
        let sky = |d: Vec3| Vec3::splat(0.2 + 30.0 * d.dot(bright).max(0.0).powi(60));
        let map = EnvironmentMap::new(&Panorama::of(256, sky)).expect("a sky");
        let mut maps = maps(&Point::default(), SurfaceSettings::default());
        // Squares of two colours, a few pixels large.
        (maps.width, maps.height) = (24, 12);
        let square = |i: usize| match (i % 24 + i / 24) % 2 {
            0 => [210, 60, 40, 255],
            _ => [60, 90, 200, 255],
        };
        maps.base = (0..24 * 12).map(square).collect();
        maps.orm = vec![[255, 90, 0, 255]; 24 * 12];
        maps.normal = vec![[128, 128, 255, 255]; 24 * 12];
        maps.extras = Default::default();
        let scene = ball(maps, map);
        let size = 112u32;
        let view = view(&scene, Lighting::default(), (size, size), 3);
        let traced = |from: u32, samples: u32| -> Vec<crate::TracedPixel> {
            let mut out = vec![crate::TracedPixel::default(); (size * size) as usize];
            std::thread::scope(|s| {
                for (y, row) in out.chunks_mut(size as usize).enumerate() {
                    let (scene, view) = (&scene, &view);
                    s.spawn(move || {
                        for (x, p) in row.iter_mut().enumerate() {
                            let (x, y) = (x as u32, y as u32);
                            let d = scene.distance(view, x, y);
                            p.distance = if d.is_finite() { d } else { -1.0 };
                            for k in from..from + samples {
                                p.add(&scene.sample(view, x, y, k));
                            }
                        }
                    });
                }
            });
            out
        };
        let truth = traced(1000, 1500);
        let off = |a: &[crate::TracedPixel]| {
            let is = |p: &crate::TracedPixel| Vec4::from(p.light) / p.count;
            let one = |(a, b): (&crate::TracedPixel, &crate::TracedPixel)| {
                // (As the eye sees it, more or less.)
                let see = |v: Vec4| v.truncate().map(|c| c.max(0.0).sqrt());
                see(is(a)).distance_squared(see(is(b)))
            };
            (a.iter().zip(&truth).map(one).sum::<f32>() / a.len() as f32).sqrt()
        };
        for (samples, share) in [(8, 0.6), (32, 0.85), (128, 1.1)] {
            let noisy = traced(0, samples);
            let clean = crate::denoised(&noisy, size as usize);
            let (before, after) = (off(&noisy), off(&clean));
            println!("{samples}: {before:.4} to {after:.4}");
            assert!(after < share * before, "{samples}: {before} to {after}");
        }
    }
}
