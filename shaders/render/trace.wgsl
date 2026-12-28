// Path tracing: a port of crates/renderer/src/trace.rs, which says what is done and why. Put after
// openpbr.wgsl.
//
// Every thread has one pixel. Each dispatch takes its path one turn further (one ray, what it meets,
// and the rays towards the lights from there); a path that ends adds its light to the pixel and the
// next one begins. So a dispatch does a small, bounded amount of work, whatever the scene is.

struct Scene {
    // From the picture to the world.
    behind: mat4x4<f32>,
    // Towards the two lights, w: how wide they are; and their light.
    lights: array<vec4<f32>, 2>,
    colors: array<vec4<f32>, 2>,
    // xy: the picture; zw: where this dispatch begins.
    size: vec4<u32>,
    // The last sample each pixel gets now (and how many come before the first), bounces, the first
    // row there are paths for: x, z, y, w.
    count: vec4<u32>,
    // The environment: its brightness, the cosine and sine of its turn, the backdrop's blur (below
    // 0: there is none).
    sky: vec4<f32>,
    // The ground: its middle, how far its shadow reaches; and how dark it is (0: none), the light
    // there without shadows, how far rays start from surfaces, how bright light may be.
    ground: vec4<f32>,
    more: vec4<f32>,
};

struct Node {
    low: vec3<f32>,
    // Leaf: first triangle. Interior: left child (right = left + 1).
    start: u32,
    high: vec3<f32>,
    count: u32,
};

// A triangle in the tree's order; a.w: its number.
struct Prim {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
};

struct Tri {
    // w: the corner's u and v.
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    // Tangents; w: the side the bitangent is on, the third corner's v, the Texture Set.
    t0: vec4<f32>,
    t1: vec4<f32>,
    t2: vec4<f32>,
    // u and v of the corners (the third one's v is t1.w).
    uv: vec4<f32>,
    u2: vec4<f32>,
};

struct Maps {
    // Width, height, 1: it repeats (and in the other bits how often the maps after the first three
    // are halved); opacity: 0 see-through, 1 cut out, 2 not shown.
    size: vec4<u32>,
    // The first texel of base colour, occlusion/roughness/metallic, normal; w: texels from row to
    // row (0: it has no maps).
    first: vec4<u32>,
    // Of the maps of `cadmium_material::ExtraMap`, or NONE.
    extras: array<vec4<u32>, 2>,
    // Index, diffuse roughness, index of the coat, how much the coat darkens.
    base: vec4<f32>,
    // How far the coat follows the relief, emission, where it is cut out, the film's index.
    more: vec4<f32>,
    // How deep light gets its colour, how far forward the inside scatters, dispersion, Abbe number.
    inside: vec4<f32>,
    // What clouds the inside; w = 1: a sheet.
    cloud: vec4<f32>,
    // How far light gets under the surface, how far forward it is scattered there.
    radius: vec4<f32>,
};

struct Path {
    // w: how likely the last surface sent it this way.
    at: vec4<f32>,
    // w: bits: bounces (8), scatterings (8), its colour + 1 (2), 1 << 18: it has met something,
    // 1 << 19: it is inside glass, 1 << 20: inside skin.
    way: vec4<f32>,
    // w: how many pairs of random numbers it has taken.
    left: vec4<f32>,
    // w: which sample of its pixel it is.
    light: vec4<f32>,
    // Inside: what is lost on each length, how far forward it is scattered; and what is scattered.
    lost: vec4<f32>,
    scattered: vec4<f32>,
};

struct Sum {
    // Light, and how far the pixel is covered.
    light: vec4<f32>,
    // How many samples; how far off what is there is (0: not known yet, below 0: nothing).
    count: f32,
    distance: f32,
    // What taking the noise out goes by (denoise.rs): squares of how bright each sample was,
    // summed; the middle of the normals met first, packed; what is painted there, summed, w: over
    // how many.
    squares: f32,
    normal: u32,
    albedo: vec4<f32>,
};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> prims: array<Prim>;
@group(0) @binding(3) var<storage, read> tris: array<Tri>;
@group(0) @binding(4) var<storage, read> texels: array<u32>;
@group(0) @binding(5) var<storage, read> maps: array<Maps>;
// sRGB bytes as light (256), then the sums the environment is sampled by: rows, then columns.
@group(0) @binding(6) var<storage, read> tables: array<f32>;
// How many pixels still had a path to follow, and how many paths ended.
@group(0) @binding(15) var<storage, read_write> tally: array<atomic<u32>, 2>;
@group(0) @binding(7) var<storage, read_write> paths: array<Path>;
@group(0) @binding(8) var<storage, read_write> sums: array<Sum>;
// The environment: as a mirror shows it and ever blurrier, without its sun, and as matt surfaces
// see it.
@group(0) @binding(9) var t_whole: texture_2d<f32>;
@group(0) @binding(10) var t_rest: texture_2d<f32>;
@group(0) @binding(11) var t_matt: texture_2d<f32>;
@group(0) @binding(12) var s_sky: sampler;
@group(0) @binding(13) var t_albedo: texture_2d<f32>;
@group(0) @binding(14) var s_table: sampler;

const NONE: u32 = 0xffffffffu;
const SKY_COLUMNS: u32 = 256u;
const SKY_ROWS: u32 = 128u;
const SKY_AT: u32 = 256u;
const FAR: f32 = 1e30;
const MAX_CUT: u32 = 16u;
const MAX_SCATTERS: u32 = 128u;
// Boxes of the tree one ray looks into at most, and how deep it is.
const MAX_STEPS: u32 = 2048u;
const STACK: u32 = 64u;

fn albedo_table(cosine: f32, roughness: f32) -> vec3<f32> {
    return textureSampleLevel(t_albedo, s_table, vec2<f32>(sqrt(clamp(cosine, 0.0, 1.0)), roughness), 0.0).xyz;
}

fn through_again(cosine: f32, roughness: f32, sheet: bool) -> f32 {
    let t = albedo_table(cosine, roughness);
    let all = max(1.0 / max(t.x + t.y, 1e-3), 1.0);
    return select(pow(all, 0.36), all, sheet);
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn top(c: vec3<f32>) -> f32 {
    return max(c.x, max(c.y, c.z));
}

// ---- Random numbers ---------------------------------------------------------------------------

fn hash(x0: u32) -> u32 {
    var x = (x0 ^ (x0 >> 16u)) * 0x7feb352du;
    x = (x ^ (x >> 15u)) * 0x846ca68bu;
    return x ^ (x >> 16u);
}

fn scramble(x0: u32, seed: u32) -> u32 {
    var x = reverseBits(x0) + seed;
    x = x ^ (x * 0x6c50b47cu);
    x = x ^ (x * 0xb82f1e52u);
    x = x ^ (x * 0xc7afe638u);
    x = x ^ (x * 0x8d22f6e6u);
    return reverseBits(x);
}

var<private> r_seed: u32;
var<private> r_index: u32;
var<private> r_pair: u32;

fn two() -> vec2<f32> {
    let key = hash(r_seed ^ (r_pair * 0x9e3779b9u));
    r_pair = r_pair + 1u;
    let i = scramble(r_index, key);
    var second = 0u;
    var v = 1u << 31u;
    var rest = i;
    for (var k = 0u; k < 32u; k = k + 1u) {
        if (rest & 1u) == 1u {
            second = second ^ v;
        }
        rest = rest >> 1u;
        v = v ^ (v >> 1u);
    }
    let a = scramble(reverseBits(i), hash(key ^ 0x51f29d1bu));
    let b = scramble(second, hash(key ^ 0xa3c59ac3u));
    return vec2<f32>(vec2<u32>(a >> 8u, b >> 8u)) / 16777216.0;
}

// ---- Rays -------------------------------------------------------------------------------------

struct Hit {
    t: f32,
    tri: u32,
    bary: vec3<f32>,
    front: bool,
};

fn enter(node: Node, origin: vec3<f32>, inverse: vec3<f32>, most: f32) -> f32 {
    let a = (node.low - origin) * inverse;
    let b = (node.high - origin) * inverse;
    let lo = min(a, b);
    let hi = max(a, b);
    let near = max(max(max(lo.x, lo.y), lo.z), 0.0);
    let far = min(min(min(hi.x, hi.y), hi.z), most);
    return select(-1.0, near, near <= far);
}

fn intersect(origin: vec3<f32>, dir: vec3<f32>) -> Hit {
    var hit = Hit(FAR, NONE, vec3<f32>(0.0), true);
    let inverse = 1.0 / dir;
    var stack: array<u32, STACK>;
    var height = 1u;
    stack[0] = 0u;
    for (var k = 0u; k < MAX_STEPS && height > 0u; k = k + 1u) {
        height = height - 1u;
        let node = nodes[stack[height]];
        if enter(node, origin, inverse, hit.t) < 0.0 {
            continue;
        }
        if node.count > 0u {
            for (var j = 0u; j < min(node.count, 8u); j = j + 1u) {
                let p = prims[node.start + j];
                let e1 = p.b.xyz - p.a.xyz;
                let e2 = p.c.xyz - p.a.xyz;
                let q = cross(dir, e2);
                let det = dot(e1, q);
                if abs(det) < 1e-12 {
                    continue;
                }
                let inv = 1.0 / det;
                let s = origin - p.a.xyz;
                let u = dot(s, q) * inv;
                let w = cross(s, e1);
                let v = dot(dir, w) * inv;
                let t = dot(e2, w) * inv;
                if u >= 0.0 && u <= 1.0 && v >= 0.0 && u + v <= 1.0 && t > 0.0 && t < hit.t {
                    hit = Hit(t, bitcast<u32>(p.a.w), vec3<f32>(1.0 - u - v, u, v), det > 0.0);
                }
            }
            continue;
        }
        let l = node.start;
        let a = enter(nodes[l], origin, inverse, hit.t);
        let b = enter(nodes[l + 1u], origin, inverse, hit.t);
        if height + 2u > STACK {
            continue;
        }
        // (The nearer one last: it is looked into first.)
        let left_first = a <= b;
        if a >= 0.0 && b >= 0.0 {
            stack[height] = select(l, l + 1u, left_first);
            stack[height + 1u] = select(l + 1u, l, left_first);
            height = height + 2u;
        } else if a >= 0.0 {
            stack[height] = l;
            height = height + 1u;
        } else if b >= 0.0 {
            stack[height] = l + 1u;
            height = height + 1u;
        }
    }
    return hit;
}

// ---- Surfaces ---------------------------------------------------------------------------------

fn uv_at(t: Tri, b: vec3<f32>) -> vec2<f32> {
    return t.uv.xy * b.x + t.uv.zw * b.y + t.u2.xy * b.z;
}

fn number_of(t: Tri) -> u32 {
    return bitcast<u32>(t.t2.w);
}

fn texel(m: Maps, first: u32, q: vec2<i32>, color: bool) -> vec4<f32> {
    let size = vec2<i32>(m.size.xy);
    var p = clamp(q, vec2<i32>(0), size - 1);
    if (m.size.z & 1u) != 0u {
        p = ((q % size) + size) % size;
    }
    let w = texels[first + u32(p.y) * m.first.w + u32(p.x)];
    if color {
        return vec4<f32>(tables[w & 0xffu], tables[(w >> 8u) & 0xffu], tables[(w >> 16u) & 0xffu],
            f32(w >> 24u) / 255.0);
    }
    return unpack4x8unorm(w);
}

fn look_up(m: Maps, first: u32, uv0: vec2<f32>, color: bool) -> vec4<f32> {
    let uv = select(clamp(uv0, vec2<f32>(0.0), vec2<f32>(1.0)), fract(uv0), (m.size.z & 1u) != 0u);
    let q = uv * vec2<f32>(m.size.xy) - 0.5;
    let f = fract(q);
    let i = vec2<i32>(floor(q));
    let a = mix(texel(m, first, i, color), texel(m, first, i + vec2<i32>(1, 0), color), f.x);
    let b = mix(texel(m, first, i + vec2<i32>(0, 1), color), texel(m, first, i + vec2<i32>(1, 1), color), f.x);
    return mix(a, b, f.y);
}

fn extra(m: Maps, k: u32, uv: vec2<f32>, none: vec4<f32>) -> vec4<f32> {
    let first = m.extras[k / 4u][k % 4u];
    if first == NONE {
        return none;
    }
    var coarse = m;
    let by = m.size.z >> 1u;
    if by > 0u {
        coarse.size.x = max(m.size.x >> by, 1u);
        coarse.size.y = max(m.size.y >> by, 1u);
        coarse.first.w = (coarse.size.x + 63u) / 64u * 64u;
    }
    return look_up(coarse, first, uv, k < 6u);
}

fn opacity_at(m: Maps, uv: vec2<f32>) -> f32 {
    if m.extras[0].x == NONE || m.size.w == 2u {
        return 1.0;
    }
    let a = extra(m, 0u, uv, vec4<f32>(0.0, 0.0, 0.0, 1.0)).w;
    return select(a, select(0.0, 1.0, a > m.more.z), m.size.w == 1u);
}

fn point_at(m: Maps, uv: vec2<f32>) -> Point {
    var p: Point;
    let white = vec3<f32>(1.0);
    p.base_color = look_up(m, m.first.x, uv, true).rgb;
    let orm = look_up(m, m.first.y, uv, false);
    p.roughness = clamp(orm.y, 0.03, 1.0);
    p.metalness = orm.z;
    p.diffuse_roughness = m.base.y;
    p.ior = m.base.x;
    p.coat_ior = m.base.z;
    p.coat_darkening = m.base.w;
    p.film_ior = m.more.w;
    let specular = extra(m, 1u, uv, vec4<f32>(1.0));
    p.specular_color = specular.rgb;
    p.specular_level = specular.a;
    let coat = extra(m, 2u, uv, vec4<f32>(white, 0.0));
    p.coat_color = coat.rgb;
    p.coat = coat.a;
    let fuzz = extra(m, 3u, uv, vec4<f32>(white, 0.0));
    p.fuzz_color = fuzz.rgb;
    p.fuzz = fuzz.a;
    let under = extra(m, 4u, uv, vec4<f32>(0.8, 0.8, 0.8, 0.0));
    p.subsurface_color = under.rgb;
    p.subsurface = under.a;
    let through = extra(m, 5u, uv, vec4<f32>(white, 0.0));
    p.transmission_color = through.rgb;
    p.transmission = through.a;
    let fine = extra(m, 6u, uv, vec4<f32>(0.0, 0.0, 0.0, 0.5));
    p.anisotropy = fine.x;
    p.coat_roughness = max(fine.z, 0.03);
    p.fuzz_roughness = fine.w;
    let film = extra(m, 7u, uv, vec4<f32>(0.0, 0.5, 0.0, 0.0));
    p.film = film.x;
    p.film_thickness = film.y;
    return p;
}

struct Axes {
    t: vec3<f32>,
    b: vec3<f32>,
    n: vec3<f32>,
};

fn into(a: Axes, d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(d, a.t), dot(d, a.b), dot(d, a.n));
}

fn out_of(a: Axes, d: vec3<f32>) -> vec3<f32> {
    return a.t * d.x + a.b * d.y + a.n * d.z;
}

fn axes(n: vec3<f32>, along: vec3<f32>) -> Axes {
    var t = along - n * dot(n, along);
    if dot(t, t) < 1e-10 {
        t = cross(n, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.7));
    }
    t = normalize(t);
    return Axes(t, cross(n, t), n);
}

fn normal_or(v: vec3<f32>, other: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    return select(other, v / max(l, 1e-30), l > 1e-20);
}

struct Place {
    at: vec3<f32>,
    flat_n: vec3<f32>,
    base: Axes,
    coat: Axes,
    p: Point,
    emission: vec3<f32>,
};

fn turned_up(n: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let c = dot(n, -d);
    if c < 0.01 {
        return normalize(n - d * (0.01 - c));
    }
    return n;
}

fn place(origin: vec3<f32>, d: vec3<f32>, h: Hit, tri: Tri, m: Maps) -> Place {
    var o: Place;
    let uv = uv_at(tri, h.bary);
    let side = select(-1.0, 1.0, h.front);
    let normal = (tri.n0.xyz * h.bary.x + tri.n1.xyz * h.bary.y + tri.n2.xyz * h.bary.z) * side;
    let tangent = (tri.t0.xyz * h.bary.x + tri.t1.xyz * h.bary.y + tri.t2.xyz * h.bary.z) * side;
    let encoded = look_up(m, m.first.z, uv, false).xyz * 2.0 - 1.0;
    let across = tri.t0.w * cross(normal, tangent);
    let smooth_n = normal_or(normal, -d);
    var n = normal_or(encoded.x * tangent + encoded.y * across + encoded.z * normal, smooth_n);
    n = turned_up(n, d);
    let round = turned_up(smooth_n, d);
    o.p = point_at(m, uv);
    let angle = extra(m, 6u, uv, vec4<f32>(0.0)).y * 2.0 * PI;
    let straight = axes(n, tangent);
    o.base = axes(n, straight.t * cos(angle) + straight.b * sin(angle));
    let coat_n = turned_up(normal_or(mix(round, n, m.more.x), n), d);
    o.coat = axes(coat_n, o.base.t);
    o.flat_n = vec3<f32>(tri.n0.w, tri.n1.w, tri.n2.w) * side;
    o.at = origin + d * h.t;
    o.emission = extra(m, 0u, uv, vec4<f32>(0.0)).rgb * m.more.y;
    return o;
}

// ---- The environment and the lights -----------------------------------------------------------

fn sky_uv(d: vec3<f32>) -> vec2<f32> {
    return vec2<f32>(atan2(d.x, -d.z) / (2.0 * PI) + 0.5, 0.5 - asin(clamp(d.y, -1.0, 1.0)) / PI);
}

// A direction of the world in the environment's pictures, and back.
fn to_sky(d: vec3<f32>) -> vec3<f32> {
    let c = scene.sky.y;
    let s = scene.sky.z;
    return vec3<f32>(c * d.x + s * d.z, d.y, c * d.z - s * d.x);
}

fn of_sky(d: vec3<f32>) -> vec3<f32> {
    let c = scene.sky.y;
    let s = scene.sky.z;
    return vec3<f32>(c * d.x - s * d.z, d.y, c * d.z + s * d.x);
}

fn sky_light(d: vec3<f32>) -> vec3<f32> {
    return textureSampleLevel(t_rest, s_sky, sky_uv(to_sky(d)), 0.0).rgb * scene.sky.x;
}

fn sum_at(base: u32, k: u32) -> f32 {
    return tables[base + k];
}

// The first of `n` sums (a power of two) from `base` that is not below u.
fn find_sum(base: u32, n: u32, u: f32) -> u32 {
    var low = 0u;
    var step = n / 2u;
    for (var k = 0u; k < 8u; k = k + 1u) {
        if step > 0u && tables[base + low + step - 1u] < u {
            low = low + step;
        }
        step = step / 2u;
    }
    return min(low, n - 1u);
}

fn before(base: u32, k: u32) -> f32 {
    if k == 0u {
        return 0.0;
    }
    return tables[base + k - 1u];
}

fn sky_likely(d: vec3<f32>) -> f32 {
    let uv = sky_uv(d);
    let x = min(u32(uv.x * f32(SKY_COLUMNS)), SKY_COLUMNS - 1u);
    let y = min(u32(uv.y * f32(SKY_ROWS)), SKY_ROWS - 1u);
    let row = SKY_AT + SKY_ROWS + y * SKY_COLUMNS;
    let cell = (sum_at(SKY_AT, y) - before(SKY_AT, y)) * (sum_at(row, x) - before(row, x));
    return cell * f32(SKY_COLUMNS * SKY_ROWS) / (2.0 * PI * PI * sqrt(max(1.0 - d.y * d.y, 1e-8)));
}

fn sky_sample(u: vec2<f32>) -> vec3<f32> {
    let y = find_sum(SKY_AT, SKY_ROWS, u.y);
    let row = SKY_AT + SKY_ROWS + y * SKY_COLUMNS;
    let x = find_sum(row, SKY_COLUMNS, u.x);
    let fx = clamp((u.x - before(row, x)) / max(sum_at(row, x) - before(row, x), 1e-12), 0.0, 0.99999);
    let fy = clamp((u.y - before(SKY_AT, y)) / max(sum_at(SKY_AT, y) - before(SKY_AT, y), 1e-12), 0.0, 0.99999);
    let uv = vec2<f32>((f32(x) + fx) / f32(SKY_COLUMNS), (f32(y) + fy) / f32(SKY_ROWS));
    let a = (uv.x - 0.5) * 2.0 * PI;
    let b = (0.5 - uv.y) * PI;
    return vec3<f32>(sin(a) * cos(b), sin(b), -cos(a) * cos(b));
}

fn passes(start: vec3<f32>, d: vec3<f32>, clear: bool) -> vec3<f32> {
    var light = vec3<f32>(1.0);
    var origin = start;
    for (var k = 0u; k < MAX_CUT; k = k + 1u) {
        let h = intersect(origin, d);
        if h.tri == NONE {
            return light;
        }
        let tri = tris[h.tri];
        let m = maps[number_of(tri)];
        if m.first.w == 0u {
            return light;
        }
        let uv = uv_at(tri, h.bary);
        let there = opacity_at(m, uv);
        var by = vec3<f32>(1.0 - there);
        if clear && m.extras[1].y != NONE {
            let t = extra(m, 5u, uv, vec4<f32>(0.0));
            by += there * t.w * sqrt(t.rgb) * 0.96;
        }
        light *= by;
        if top(light) < 1e-3 {
            return vec3<f32>(0.0);
        }
        origin += d * (h.t + scene.more.z);
    }
    return vec3<f32>(0.0);
}

// ---- How light goes on ------------------------------------------------------------------------

struct Chances {
    fuzz: f32,
    coat: f32,
    shine: f32,
    matt: f32,
    skin: f32,
    through: f32,
};

fn chances_of(o: Lobes, under: vec3<f32>) -> Chances {
    let gloss = luminance(o.gloss_all);
    var c = Chances(luminance(o.fuzz), luminance(o.coat_all), luminance(o.metal_all) + gloss,
        luminance(o.diffuse), luminance(under),
        max(luminance(o.through) - gloss, 0.2 * luminance(o.through)));
    let all = c.fuzz + c.coat + c.shine + c.matt + c.skin + c.through;
    if all <= 1e-9 {
        return Chances(0.0, 0.0, 0.0, 1.0, 0.0, 0.0);
    }
    let k = 1.0 / all;
    return Chances(c.fuzz * k, c.coat * k, c.shine * k, c.matt * k, c.skin * k, c.through * k);
}

fn facet_likely(v: vec3<f32>, l: vec3<f32>, a: vec2<f32>) -> f32 {
    if l.z <= 0.0 {
        return 0.0;
    }
    return d_ggx(normalize(v + l), a) / ((1.0 + smith(v, a)) * 4.0 * v.z);
}

// What a surface sends on of the light from a direction (rgb), and how likely the path would go
// there itself (w).
struct Sender {
    // 0: a matt surface that faces `out` (light comes out of skin there); 1: as `o` says.
    kind: u32,
    facing: vec3<f32>,
    o: Lobes,
    c: Chances,
    base: Axes,
    coat: Axes,
    lv: vec3<f32>,
    cv: vec3<f32>,
};

fn send(s: Sender, l: vec3<f32>) -> vec4<f32> {
    if s.kind == 0u {
        return vec4<f32>(max(dot(l, s.facing), 0.0) / PI);
    }
    let q = into(s.base, l);
    let c = into(s.coat, l);
    let f = reflected_on(s.o, s.lv, q, s.cv, c) + reflected_in(s.o, s.lv, q);
    var p = s.c.matt * max(q.z, 0.0) / PI;
    if s.c.fuzz > 0.0 {
        p += s.c.fuzz * fuzz_lobe(s.lv, q, s.o.fuzz_roughness);
    }
    if s.c.coat > 0.0 {
        p += s.c.coat * facet_likely(s.cv, c, s.o.coat_alpha);
    }
    if s.c.shine > 0.0 {
        p += s.c.shine * facet_likely(s.lv, q, s.o.alpha);
    }
    return vec4<f32>(f, p);
}

fn disc_way(k: u32, u: vec2<f32>) -> vec3<f32> {
    let a = 2.0 * PI * u.y;
    let disc = vec2<f32>(cos(a), sin(a)) * sqrt(u.x) * scene.lights[k].w;
    return normalize(out_of(axes(scene.lights[k].xyz, vec3<f32>(1.0, 0.0, 0.0)), vec3<f32>(disc, 1.0)));
}

fn lit(at: vec3<f32>, flat_n: vec3<f32>, s: Sender) -> vec3<f32> {
    // The three rays, one after another (in one loop: the way along them is in the text once).
    var sum = vec3<f32>(0.0);
    for (var k = 0u; k < 3u; k = k + 1u) {
        let u = two();
        var l: vec3<f32>;
        var light: vec3<f32>;
        var likely = 0.0;
        if k == 0u {
            let d = sky_sample(u);
            likely = sky_likely(d);
            l = of_sky(d);
            light = sky_light(l);
            if likely <= 0.0 {
                continue;
            }
        } else {
            light = scene.colors[k - 1u].rgb;
            l = disc_way(k - 1u, u);
        }
        if top(light) <= 0.0 || dot(l, flat_n) <= 0.0 {
            continue;
        }
        let f = send(s, l);
        if top(f.rgb) <= 0.0 {
            continue;
        }
        let by = passes(at + flat_n * scene.more.z, l, k > 0u);
        sum += f.rgb * by * light / select(1.0, likely + f.w, k == 0u);
    }
    return sum;
}

fn held(light: vec3<f32>, bounces: u32) -> vec3<f32> {
    let most = top(light);
    if !(most < 1e30) || !(most >= 0.0) {
        return vec3<f32>(0.0);
    }
    let limit = scene.more.w;
    if bounces == 0u || limit <= 0.0 || most <= limit {
        return light;
    }
    return light * (limit / most);
}

fn scatter(d: vec3<f32>, g: f32, u: vec2<f32>) -> vec3<f32> {
    var c = 1.0 - 2.0 * u.x;
    if abs(g) >= 1e-3 {
        let q = (1.0 - g * g) / (1.0 - g + 2.0 * g * u.x);
        c = (1.0 + g * g - q * q) / (2.0 * g);
    }
    c = clamp(c, -1.0, 1.0);
    let s = sqrt(max(1.0 - c * c, 0.0));
    let a = 2.0 * PI * u.y;
    return normalize(out_of(axes(d, vec3<f32>(1.0, 0.0, 0.0)), vec3<f32>(s * cos(a), s * sin(a), c)));
}

fn dispersed(ior: f32, m: Maps, color: u32) -> f32 {
    if m.inside.z <= 0.0 {
        return ior;
    }
    let waves = vec3<f32>(0.630, 0.532, 0.465);
    let w = waves[color];
    let b = (ior - 1.0) * m.inside.z / (m.inside.w * (1.0 / (0.4861 * 0.4861) - 1.0 / (0.6563 * 0.6563)));
    return max(ior + b * (1.0 / (w * w) - 1.0 / (0.5876 * 0.5876)), 1.001);
}

fn only(color: u32) -> vec3<f32> {
    return select(vec3<f32>(0.0), vec3<f32>(3.0), vec3<u32>(0u, 1u, 2u) == vec3<u32>(color));
}

fn scatter_albedo(color: vec3<f32>, g: f32) -> vec3<f32> {
    let a = clamp(color, vec3<f32>(0.0), vec3<f32>(0.999));
    let s = 4.09712 + 4.20863 * a - sqrt(9.59217 + 41.6808 * a + 17.7126 * a * a);
    return (1.0 - s * s) / (1.0 - g * s * s);
}

// ---- One turn of a path -----------------------------------------------------------------------

const MET: u32 = 0x40000u;
const GLASS: u32 = 0x80000u;
const SKIN: u32 = 0x100000u;

var<private> way_on: bool;

// Whether a path goes on; weak ones do by chance, and carry more for it.
fn lives(left: vec3<f32>, turn: u32, first: u32, likely: f32) -> vec3<f32> {
    let most = top(left);
    way_on = most > 0.0 && most < 1e30;
    if !way_on || turn < first {
        return left;
    }
    let p = min(most, likely);
    way_on = two().x < p;
    return left / p;
}

fn unseen(origin: vec3<f32>, d: vec3<f32>) -> vec4<f32> {
    var dark = 0.0;
    let t = (scene.ground.y - origin.y) / d.y;
    if scene.more.x > 0.0 && d.y < 0.0 && t > 0.0 {
        let at = origin + d * t;
        let r = length(at - scene.ground.xyz) / scene.ground.w;
        let fade = 1.0 - clamp((r - 0.5) / 0.5, 0.0, 1.0);
        if fade > 0.0 {
            var kept = 0.0;
            let start = at + vec3<f32>(0.0, scene.more.z, 0.0);
            for (var k = 0u; k < 3u; k = k + 1u) {
                let u = two();
                var l: vec3<f32>;
                var light = 0.0;
                if k == 0u {
                    let e = sky_sample(u);
                    let likely = sky_likely(e);
                    l = of_sky(e);
                    light = luminance(sky_light(l)) / max(likely, 1e-20);
                    if likely <= 0.0 {
                        continue;
                    }
                } else {
                    light = luminance(scene.colors[k - 1u].rgb);
                    l = disc_way(k - 1u, u);
                    if light <= 0.0 || scene.lights[k - 1u].y <= 0.0 {
                        continue;
                    }
                }
                if l.y > 0.0 {
                    kept += light * l.y / PI * (1.0 - luminance(passes(start, l, k > 0u)));
                }
            }
            dark = kept / scene.more.y * scene.more.x * fade * fade * (3.0 - 2.0 * fade);
        }
    }
    if scene.sky.w >= 0.0 {
        let c = textureSampleLevel(t_whole, s_sky, sky_uv(to_sky(d)), scene.sky.w).rgb * scene.sky.x;
        return vec4<f32>(c * max(1.0 - dark, 0.0), 1.0);
    }
    return vec4<f32>(0.0, 0.0, 0.0, dark);
}

fn tent(u: f32) -> f32 {
    if u < 0.5 {
        return sqrt(2.0 * u) - 1.0;
    }
    return 1.0 - sqrt(2.0 - 2.0 * u);
}

// The path of the pixel's sample `k` from the camera.
fn begin(pixel: vec2<u32>, k: u32) -> Path {
    var p: Path;
    r_index = k;
    r_pair = 0u;
    let u = two();
    let at = vec2<f32>(pixel) + 0.5 + 0.75 * vec2<f32>(tent(u.x), tent(u.y));
    let x = 2.0 * at.x / f32(scene.size.x) - 1.0;
    let y = 1.0 - 2.0 * at.y / f32(scene.size.y);
    let near = scene.behind * vec4<f32>(x, y, 0.0, 1.0);
    let far = scene.behind * vec4<f32>(x, y, 1.0, 1.0);
    p.at = vec4<f32>(near.xyz / near.w, 0.0);
    p.way = vec4<f32>(normalize(far.xyz / far.w - near.xyz / near.w), bitcast<f32>(0u));
    p.left = vec4<f32>(1.0, 1.0, 1.0, bitcast<f32>(r_pair));
    p.light = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(k));
    return p;
}

// Notes what a path met first, for taking the noise out later: what is painted there, and its normal
// (their middle over the samples, in 10 bits each).
fn meets(slot: u32, albedo: vec3<f32>, n: vec3<f32>) {
    let count = sums[slot].albedo.w + 1.0;
    var mean = vec3<f32>(0.0);
    if count > 1.0 {
        let p = sums[slot].normal;
        mean = vec3<f32>(vec3<u32>(p, p >> 10u, p >> 20u) & vec3<u32>(1023u)) / 1023.0 * 2.0 - 1.0;
    }
    mean += (n - mean) / count;
    let q = vec3<u32>(round(clamp(mean * 0.5 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0)) * 1023.0));
    sums[slot].normal = q.x | (q.y << 10u) | (q.z << 20u);
    sums[slot].albedo += vec4<f32>(albedo, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_turn(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pixel = scene.size.zw + gid.xy;
    if pixel.x >= scene.size.x || pixel.y >= scene.size.y {
        return;
    }
    let slot = pixel.y * scene.size.x + pixel.x;
    let mine = slot - scene.count.w * scene.size.x;
    var path = paths[mine];
    var k = bitcast<u32>(path.light.w);
    if k > scene.count.x {
        return;
    }
    atomicAdd(&tally[0], 1u);
    r_seed = hash(pixel.x + hash(pixel.y + 0x5bd1e995u));
    if k == 0u {
        // (Samples are counted from 1 here: memory begins as nothing.)
        path = begin(pixel, scene.count.z);
        k = scene.count.z + 1u;
    }
    r_index = k - 1u;
    r_pair = bitcast<u32>(path.left.w);
    var origin = path.at.xyz;
    var d = path.way.xyz;
    var left = path.left.xyz;
    var light = path.light.xyz;
    var chance = path.at.w;
    let bits = bitcast<u32>(path.way.w);
    var bounces = bits & 0xffu;
    var scatters = (bits >> 8u) & 0xffu;
    var color = (bits >> 16u) & 3u;
    let met = (bits & MET) != 0u;
    var body = bits & (GLASS | SKIN);
    var lost = path.lost.xyz;
    var scattered = path.scattered.xyz;
    var forward = path.lost.w;
    let most_bounces = scene.count.y;

    // What it meets. (What is not there lets it by.)
    var h: Hit;
    var gone = 0.0;
    var start = origin;
    h.tri = NONE;
    for (var j = 0u; j < MAX_CUT; j = j + 1u) {
        h = intersect(start, d);
        if h.tri == NONE {
            break;
        }
        let tri = tris[h.tri];
        let m = maps[number_of(tri)];
        if m.first.w == 0u {
            h.tri = NONE;
            break;
        }
        let there = opacity_at(m, uv_at(tri, h.bary));
        if there >= 1.0 || two().x < there {
            h.t = h.t + gone;
            break;
        }
        let step = h.t + scene.more.z;
        gone += step;
        start += d * step;
        h.tri = NONE;
    }
    if !met && sums[slot].distance == 0.0 {
        sums[slot].distance = select(h.t, -1.0, h.tri == NONE);
    }

    var cover = 1.0;
    var ended = false;
    var turned = false;
    if body != 0u {
        let far = select(h.t, FAR, h.tri == NONE);
        var share = left * lost;
        share = share / max(share.x + share.y + share.z, 1e-20);
        let u = two();
        let pick = select(select(2u, 1u, u.x < share.x + share.y), 0u, u.x < share.x);
        let clouded = top(scattered) > 0.0;
        let go = select(FAR, -log(max(1.0 - u.y, 1e-9)) / max(lost[pick], 1e-9), clouded);
        if go < far {
            let by = exp(-lost * go);
            left *= scattered * by / max(dot(share * lost, by), 1e-20);
            origin += d * go;
            d = scatter(d, forward, two());
            scatters = scatters + 1u;
            chance = 0.0;
            left = lives(left, scatters, 16u, 1.0);
            ended = !way_on;
            if scatters >= MAX_SCATTERS {
                left *= pow(scattered / max(lost, vec3<f32>(1e-20)), vec3<f32>(f32(MAX_SCATTERS)));
                lost = lost - scattered;
                scattered = vec3<f32>(0.0);
            }
            turned = true;
        } else if h.tri == NONE {
            body = 0u;
        } else {
            let by = exp(-lost * far);
            left *= by / select(1.0, max(dot(share, by), 1e-20), clouded);
        }
    }
    if !turned && h.tri == NONE {
        if !met {
            meets(slot, vec3<f32>(1.0), vec3<f32>(0.0));
            let seen = unseen(origin, d);
            light = seen.rgb;
            cover = seen.a;
        } else {
            var own = 1.0;
            if chance > 0.0 {
                own = chance / (chance + sky_likely(to_sky(d)));
            }
            light += held(left * sky_light(d) * own, bounces);
        }
        ended = true;
        turned = true;
    }
    if !turned {
        let tri = tris[h.tri];
        let m = maps[number_of(tri)];
        let p = place(origin, d, h, tri, m);
        let v = -d;
        if !met {
            // (Glass has what is behind it on it.)
            let clear = p.p.transmission * (1.0 - p.p.metalness);
            meets(slot, mix(p.p.base_color, vec3<f32>(1.0), clear), p.base.n);
        }
        let sheet = m.cloud.w > 0.5;
        var s: Sender;
        if body == SKIN {
            body = 0u;
            let away = -p.flat_n;
            s.kind = 0u;
            s.facing = away;
            light += held(left * lit(p.at, away, s), bounces);
            d = out_of(axes(away, vec3<f32>(1.0, 0.0, 0.0)), sample_cosine(two()));
            chance = max(dot(d, away) / PI, 1e-6);
            origin = p.at + away * scene.more.z;
            bounces = bounces + 1u;
            ended = bounces > most_bounces;
            if !ended {
                left = lives(left, bounces, 3u, 0.98);
                ended = !way_on;
            }
        } else if body == GLASS && !h.front && p.p.transmission > 0.0 {
            if color == 0u {
                color = min(u32(two().x * 3.0), 2u) + 1u;
            }
            let eta = dispersed(p.p.ior, m, color - 1u);
            if m.inside.z > 0.0 && min(left.x, min(left.y, left.z)) > 0.0 {
                left *= only(color - 1u);
            }
            var lv = into(p.base, v);
            lv = normalize(vec3<f32>(lv.xy, max(lv.z, 1e-3)));
            let a = alphas(p.p.roughness, p.p.anisotropy);
            let f = sample_facet(lv, a, two());
            let c = dot(lv, f);
            let back = fresnel_exact(c, 1.0 / eta);
            let q = 1.0 - eta * eta * (1.0 - c * c);
            // (The number is only drawn where light can get out.)
            var out = q > 0.0;
            if out {
                out = two().x >= back;
            }
            var l = f * (2.0 * c) - lv;
            if out {
                l = f * (eta * c - sqrt(max(q, 0.0))) - lv * eta;
            }
            let level = vec3<f32>(l.xy, max(abs(l.z), 1e-4));
            left *= (1.0 + smith(lv, a)) / (1.0 + smith(lv, a) + smith(level, a))
                * through_again(lv.z, p.p.roughness, false);
            d = normalize(out_of(p.base, l));
            let side = select(p.flat_n, -p.flat_n, out);
            if out {
                body = 0u;
            }
            origin = p.at + side * scene.more.z;
            chance = 0.0;
            bounces = bounces + 1u;
            ended = bounces > max(most_bounces, 12u);
            if !ended {
                left = lives(left, bounces, 6u, 0.98);
                ended = !way_on;
            }
        } else {
            var lv = into(p.base, v);
            lv = normalize(vec3<f32>(lv.xy, max(lv.z, 1e-3)));
            var cv = into(p.coat, v);
            cv = normalize(vec3<f32>(cv.xy, max(cv.z, 1e-3)));
            let o = lobes(p.p, lv.z, cv.z);
            light += held(left * p.emission * o.over, bounces);
            ended = bounces >= most_bounces;
            if !ended {
                let under = o.under;
                let c = chances_of(o, under);
                s.kind = 1u;
                s.o = o;
                s.c = c;
                s.base = p.base;
                s.coat = p.coat;
                s.lv = lv;
                s.cv = cv;
                light += held(left * lit(p.at, p.flat_n, s), bounces);
                let u = two().x;
                let w = two();
                bounces = bounces + 1u;
                if u < c.skin {
                    d = out_of(axes(-p.base.n, vec3<f32>(1.0, 0.0, 0.0)), sample_cosine(w));
                    if dot(d, p.flat_n) >= 0.0 {
                        d = out_of(axes(-p.flat_n, vec3<f32>(1.0, 0.0, 0.0)), sample_cosine(w));
                    }
                    left *= under / c.skin;
                    lost = 1.0 / max(m.radius.xyz, vec3<f32>(1e-6));
                    forward = clamp(m.radius.w, -0.95, 0.95);
                    scattered = lost * scatter_albedo(p.p.subsurface_color, forward);
                    body = SKIN;
                    origin = p.at - p.flat_n * scene.more.z;
                    chance = 0.0;
                } else if u < c.skin + c.through {
                    if color == 0u {
                        color = min(u32(two().x * 3.0), 2u) + 1u;
                    }
                    let eta = dispersed(p.p.ior, m, color - 1u);
                    if m.inside.z > 0.0 && min(left.x, min(left.y, left.z)) > 0.0 {
                        left *= only(color - 1u);
                    }
                    let f = sample_facet(lv, o.alpha, w);
                    let g = dot(lv, f);
                    left *= o.through * (1.0 - top(fresnel_at(o.gloss_fresnel, g))) / c.through
                        * through_again(lv.z, o.roughness, sheet);
                    var l = f * (2.0 * g) - lv;
                    if sheet {
                        l.z = -l.z;
                    } else {
                        let e = 1.0 / eta;
                        l = f * (e * g - sqrt(max(1.0 - e * e * (1.0 - g * g), 0.0))) - lv * e;
                    }
                    let level = vec3<f32>(l.xy, max(abs(l.z), 1e-4));
                    left *= (1.0 + smith(lv, o.alpha)) / (1.0 + smith(lv, o.alpha) + smith(level, o.alpha));
                    d = normalize(out_of(p.base, l));
                    ended = dot(d, p.flat_n) >= 0.0;
                    let deep = m.inside.x;
                    if sheet || deep <= 0.0 {
                        left *= p.p.transmission_color;
                    }
                    if !sheet {
                        body = GLASS;
                        lost = vec3<f32>(0.0);
                        scattered = vec3<f32>(0.0);
                        forward = clamp(m.inside.y, -0.95, 0.95);
                        if deep > 0.0 {
                            let all = -log(max(p.p.transmission_color, vec3<f32>(1e-4))) / deep;
                            scattered = m.cloud.rgb / deep;
                            var absorbed = all - scattered;
                            absorbed -= min(min(absorbed.x, min(absorbed.y, absorbed.z)), 0.0);
                            lost = absorbed + scattered;
                        }
                    }
                    origin = p.at - p.flat_n * scene.more.z;
                    chance = 0.0;
                } else {
                    let rest = u - c.skin - c.through;
                    if rest < c.fuzz {
                        d = out_of(p.base, sample_fuzz(lv, o.fuzz_roughness, w));
                    } else if rest < c.fuzz + c.coat {
                        let f = sample_facet(cv, o.coat_alpha, w);
                        d = out_of(p.coat, f * (2.0 * dot(cv, f)) - cv);
                    } else if rest < c.fuzz + c.coat + c.shine {
                        let f = sample_facet(lv, o.alpha, w);
                        d = out_of(p.base, f * (2.0 * dot(lv, f)) - lv);
                    } else {
                        d = out_of(p.base, sample_cosine(w));
                    }
                    d = normalize(d);
                    ended = dot(d, p.flat_n) <= 0.0;
                    if !ended {
                        let f = send(s, d);
                        ended = f.w <= 0.0;
                        left *= f.rgb / max(f.w, 1e-30);
                        chance = f.w;
                        origin = p.at + p.flat_n * scene.more.z;
                    }
                }
                if !ended {
                    left = lives(left, bounces, 3u, 0.98);
                    ended = !way_on;
                }
            }
        }
    }

    if ended {
        sums[slot].light = sums[slot].light + vec4<f32>(light, cover);
        sums[slot].count = sums[slot].count + 1.0;
        let bright = dot(light, vec3<f32>(0.2126, 0.7152, 0.0722)) + cover;
        sums[slot].squares = sums[slot].squares + bright * bright;
        atomicAdd(&tally[1], 1u);
        path = begin(pixel, k);
        path.light.w = bitcast<f32>(k + 1u);
    } else {
        let flags = bounces | (scatters << 8u) | (color << 16u) | MET | body;
        path.at = vec4<f32>(origin, chance);
        path.way = vec4<f32>(d, bitcast<f32>(flags));
        path.left = vec4<f32>(left, bitcast<f32>(r_pair));
        path.light = vec4<f32>(light, bitcast<f32>(k));
        path.lost = vec4<f32>(lost, forward);
        path.scattered = vec4<f32>(scattered, 0.0);
    }
    paths[mine] = path;
}
