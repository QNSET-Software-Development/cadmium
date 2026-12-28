// Procedural graphs: a port of `crates/graph/src/{eval,noise}.rs`, function by function. This text
// is put after `composite.wgsl` in the variants for programs that have graphs (see `shader_source`
// in crates/gpu_compositor), so the others are not a line longer for it.
//
// A graph is a run of ops: GRAPH_BEGIN, then for each plane of the projection GRAPH_PLANE, the
// nodes' ops (over the registers `g_regs`) and a GRAPH_GIVE for each output, which adds the
// plane's share to `g_out`. A GRAPH_LAY (a fill's channel) or MASK_GRAPH (a mask) then reads it.

// a: how many ops to pass over where the projection does not reach; v: turn; w: centre, scale of
// solid places; x: (aspect, repeats per texel, by UVs, -)
const OP_GRAPH_BEGIN: u32 = 29u;
// a: plane; b: how many ops to pass over where it has no share; c: 1: it is the only one
const OP_GRAPH_PLANE: u32 = 30u;
// a: code | mode << 8 | register << 16 | solid << 24 | tiled << 25 | inputs << 26; b, c: inputs
const OP_GRAPH: u32 = 31u;
// a: place in g_out; b: what (an input); c: 1: a normal
const OP_GRAPH_GIVE: u32 = 32u;

const G_CONSTANT: u32 = 0u;
const G_PLACE: u32 = 1u;
const G_MESH_MAPS: u32 = 2u;
const G_FACING: u32 = 3u;
const G_EXTENT: u32 = 4u;
const G_ID_COLOR: u32 = 5u;
const G_BELOW: u32 = 6u;
const G_IMAGE: u32 = 7u;
const G_NOISE: u32 = 8u;
const G_CELLS: u32 = 9u;
const G_BRICKS: u32 = 10u;
const G_SHAPES: u32 = 11u;
const G_HEXAGONS: u32 = 12u;
const G_WEAVE: u32 = 13u;
const G_WAVES: u32 = 14u;
const G_CHECKER: u32 = 15u;
const G_RAMP: u32 = 16u;
const G_SCRATCHES: u32 = 17u;
const G_WARP: u32 = 18u;
const G_PUSH: u32 = 19u;
const G_TRANSFORM: u32 = 20u;
const G_LEVELS: u32 = 21u;
const G_THRESHOLD: u32 = 22u;
const G_CURVE: u32 = 23u;
const G_POSTERIZE: u32 = 24u;
const G_STOPS: u32 = 25u;
const G_GRADIENT: u32 = 26u;
const G_ADJUST: u32 = 27u;
const G_BLEND: u32 = 28u;
const G_COMBINE: u32 = 29u;
const G_MATH: u32 = 30u;
const G_RANDOM: u32 = 31u;

const MAX_REGISTERS: u32 = 32u;
const MAX_TARGETS: u32 = 24u;

var<private> g_regs: array<vec4<f32>, MAX_REGISTERS>;
var<private> g_stops: array<vec4<f32>, 9>;
var<private> g_out: array<vec4<f32>, MAX_TARGETS>;
// How far the graph covers the texel (its projection does).
var<private> g_cover: f32;
var<private> g_surface: Surface;
var<private> g_solid: vec3<f32>;
var<private> g_flat: vec3<f32>;
var<private> g_aspect: f32;
var<private> g_texel: f32;
var<private> g_plane: u32;
var<private> g_share: f32;

// ---- Noise (crates/graph/src/noise.rs) ---------------------------------------------------------

fn g_hash(at: vec3<i32>, seed: u32) -> vec3<u32> {
    var v = bitcast<vec3<u32>>(at)
        + vec3<u32>(seed * 0x9e3779b9u, seed * 0x85ebca6bu, seed * 0xc2b2ae35u);
    v = v * 1664525u + vec3<u32>(1013904223u);
    v.x = v.x + v.y * v.z;
    v.y = v.y + v.z * v.x;
    v.z = v.z + v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x = v.x + v.y * v.z;
    v.y = v.y + v.z * v.x;
    v.z = v.z + v.x * v.y;
    return v;
}

fn g_random(at: vec3<i32>, seed: u32) -> vec3<f32> {
    return vec3<f32>(g_hash(at, seed) >> vec3<u32>(8u)) / 16777216.0;
}

fn g_wrap(i: vec3<i32>, period: i32) -> vec3<i32> {
    if period <= 0 {
        return i;
    }
    return ((i % period) + period) % period;
}

fn g_gradient_noise(p: vec3<f32>, period: i32, seed: u32) -> f32 {
    let fl = floor(p);
    let f = p - fl;
    let cell = vec3<i32>(fl);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var sum = 0.0;
    for (var k = 0; k < 8; k = k + 1) {
        let o = vec3<i32>(k & 1, (k >> 1u) & 1, k >> 2u);
        let h = g_hash(g_wrap(cell + o, period), seed).x >> 28u;
        let d = f - vec3<f32>(o);
        let a = select(d.y, d.x, h < 8u);
        var b = d.z;
        if h < 4u {
            b = d.y;
        } else if h == 12u || h == 14u {
            b = d.x;
        }
        let g = select(-a, a, (h & 1u) == 0u) + select(-b, b, (h & 2u) == 0u);
        let s = select(u, vec3<f32>(1.0) - u, o == vec3<i32>(0));
        sum = sum + g * (s.x * s.y * s.z);
    }
    return sum;
}

fn g_fractal(p: vec3<f32>, first: i32, octaves: i32, gain: f32, style: u32, seed: u32) -> f32 {
    var sum = 0.0;
    var amp = 1.0;
    var norm = 0.0;
    var q = p;
    var period = first;
    let n = clamp(octaves, 1, 8);
    for (var o = 0; o < n; o = o + 1) {
        let shift = vec3<f32>(0.37, 0.61, 0.5) * f32(o + 1);
        var v = g_gradient_noise(q + shift, period, seed + u32(o) * 101u);
        if style == 1u {
            v = abs(v);
        } else if style == 2u {
            let r = 1.0 - abs(v);
            v = r * r;
        }
        sum = sum + amp * v;
        norm = norm + amp;
        amp = amp * gain;
        q = q * 2.0;
        period = period * 2;
    }
    var v = sum / norm;
    if style == 0u {
        v = v * 0.75 + 0.5;
    } else if style == 1u {
        v = v * 1.6;
    }
    return clamp(v, 0.0, 1.0);
}

// ---- Patterns (crates/graph/src/eval.rs) -------------------------------------------------------

fn g_count(v: f32, tiled: bool) -> f32 {
    let c = clamp(v, 0.01, 1024.0);
    return select(c, max(floor(c + 0.5), 1.0), tiled);
}

fn g_even(v: f32, tiled: bool) -> f32 {
    let n = g_count(v, tiled);
    return select(n, max(floor(n * 0.5 + 0.5) * 2.0, 2.0), tiled);
}

fn g_period(n: f32, tiled: bool) -> i32 {
    return select(0, i32(n), tiled);
}

fn g_whole(v: f32) -> i32 {
    return i32(floor(clamp(v, -1000.0, 1000.0) + 0.5));
}

// A cell of a flat pattern, counted from the start again after a repeat.
fn g_cell(c: vec2<f32>, nx: f32, ny: f32, tiled: bool) -> vec3<i32> {
    return vec3<i32>(g_wrap(vec3<i32>(i32(c.x), 0, 0), g_period(nx, tiled)).x,
        g_wrap(vec3<i32>(i32(c.y), 0, 0), g_period(ny, tiled)).x, 0);
}

fn g_odd(v: f32) -> f32 {
    return v - floor(v * 0.5) * 2.0;
}

fn g_cells(at: vec3<f32>, period: i32, flat_cells: bool, irregular: f32, seed: u32) -> vec4<f32> {
    let p = select(at, vec3<f32>(at.xy, 0.5), flat_cells);
    let cell = vec3<i32>(floor(p));
    var j = vec3<f32>(clamp(irregular, 0.0, 1.0));
    if flat_cells {
        j.z = 0.0;
    }
    let deep = select(1, 0, flat_cells);
    var d1 = 1e9;
    var d2 = 1e9;
    var nearest = vec3<i32>(0);
    for (var dz = -deep; dz <= deep; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let c = cell + vec3<i32>(dx, dy, dz);
                let w = g_wrap(c, period);
                let r = g_random(w, seed);
                let point = vec3<f32>(c) + vec3<f32>(0.5) + (r - vec3<f32>(0.5)) * j;
                let d = length(point - p);
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                    nearest = w;
                } else if d < d2 {
                    d2 = d;
                }
            }
        }
    }
    let border = 1.0 - clamp((d2 - d1) * 2.0, 0.0, 1.0);
    let middle = 1.0 - clamp(d1 * 1.5, 0.0, 1.0);
    return vec4<f32>(g_random(nearest, seed + 1u).x, border, middle, 0.0);
}

fn g_bricks(p: vec3<f32>, columns_: f32, rows_: f32, shift: f32, gap: f32, bevel_: f32, seed: u32,
    tiled: bool) -> vec4<f32> {
    let columns = g_count(columns_, tiled);
    let rows = select(g_count(rows_, tiled), g_even(rows_, tiled), shift != 0.0);
    let y = p.y * rows;
    let row = floor(y);
    let x = p.x * columns + g_odd(row) * shift;
    let column = floor(x);
    let f = vec2<f32>(x - column, y - row);
    let size = vec2<f32>(1.0 / columns, 1.0 / rows);
    let small = min(size.x, size.y);
    let edge = clamp(gap, 0.0, 1.0) * 0.5 * small;
    let soft = max(clamp(bevel_, 0.0, 1.0) * 0.5 * small, g_texel);
    let d = min(f, vec2<f32>(1.0) - f) * size;
    let into = max(vec2<f32>(edge + soft) - d, vec2<f32>(0.0)) / soft;
    let shape = 1.0 - smoothstep(0.0, 1.0, length(into));
    return vec4<f32>(shape,
        g_random(g_cell(vec2<f32>(column, row), columns, rows, tiled), seed).x, f.x, f.y);
}

fn g_shape_distance(kind: u32, q: vec2<f32>) -> f32 {
    let a = abs(q);
    switch kind {
        case 1u: { return max(a.x, a.y); }
        case 2u: { return a.x + a.y; }
        case 3u: { return max(a.x * 1.7320508 + q.y, -q.y * 2.0); }
        case 4u: { return max(a.x * 0.8660254 + a.y * 0.5, a.y) * 1.1547005; }
        case 5u: { return min(abs(length(q) - 0.75) * 4.0, 1e6); }
        case 6u: { return max(max(a.x, a.y), min(a.x, a.y) * 3.0); }
        default: { return length(q); }
    }
}

// Shapes (kind < 8), or scratches: both look at the 3x3 cells around, each with one of them.
fn g_scattered(p: vec3<f32>, n_: f32, v: vec4<f32>, kind: u32, seed: u32, tiled: bool) -> vec4<f32> {
    let n = g_count(n_, tiled);
    let q = p.xy * n;
    let cell = floor(q);
    var best = vec4<f32>(0.0);
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let c = cell + vec2<f32>(f32(dx), f32(dy));
            let at = g_cell(c, n, n, tiled);
            let r = g_random(at, seed);
            let r2 = g_random(at, seed + 1u);
            if r2.x >= v.w {
                continue;
            }
            if kind == 8u {
                // v: (length, width, disorder, density)
                let along_half = max(clamp(v.x, 0.0, 1.0), 0.01);
                let thick = max(clamp(v.y, 0.0, 1.0) * 0.1, g_texel * n);
                let angle = (r.z - 0.5) * 3.14159265 * clamp(v.z, 0.0, 1.0);
                let sn = sin(angle);
                let cs = cos(angle);
                let o = q - (c + r.xy);
                let along = cs * o.x + sn * o.y;
                let off = cs * o.y - sn * o.x;
                let end = 1.0 - abs(along / along_half);
                if end <= 0.0 {
                    continue;
                }
                let s = max(1.0 - abs(off / thick), 0.0) * min(end * 3.0, 1.0) * (0.4 + 0.6 * r2.y);
                if s > best.x {
                    best = vec4<f32>(s, r2.z, 0.0, 0.0);
                }
                continue;
            }
            // v: (size, softness, scatter, density)
            let scatter = clamp(v.z, 0.0, 1.0);
            let middle = c + vec2<f32>(0.5) + (r.xy - vec2<f32>(0.5)) * scatter;
            let radius = max(v.x * 0.5 * (1.0 - 0.6 * scatter * r.z), 1e-4);
            let angle = (r2.y - 0.5) * TAU * scatter;
            let sn = sin(angle);
            let cs = cos(angle);
            let l = (q - middle) / radius;
            let d = g_shape_distance(kind, vec2<f32>(cs * l.x + sn * l.y, cs * l.y - sn * l.x));
            let soft = max(clamp(v.y, 0.0, 1.0), g_texel * n / radius);
            let s = 1.0 - smoothstep(1.0 - soft, 1.0, d);
            if s > best.x {
                best = vec4<f32>(s, r2.z, max(clamp(1.0 - d, 0.0, 1.0), best.z), 0.0);
            }
        }
    }
    return best;
}

fn g_hexagons(p: vec3<f32>, columns_: f32, gap: f32, bevel_: f32, seed: u32, tiled: bool) -> vec4<f32> {
    let tall = 1.7320508;
    let columns = g_count(columns_, tiled);
    let pairs = select(columns / tall, max(floor(columns / tall + 0.5), 1.0), tiled);
    let q = vec2<f32>(p.x * columns, p.y * pairs * tall);
    let cell = vec2<f32>(1.0, tall);
    let ia = floor(q / cell);
    let ib = floor(q / cell - vec2<f32>(0.5));
    let a = q - (ia + vec2<f32>(0.5)) * cell;
    let b = q - (ib + vec2<f32>(1.0)) * cell;
    let first = dot(a, a) < dot(b, b);
    let i = select(ib, ia, first);
    let at = g_cell(i, columns, pairs, tiled) + vec3<i32>(0, 0, select(1, 0, first));
    let o = abs(select(b, a, first));
    let d = 0.5 - max(o.x * 0.5 + o.y * 0.8660254, o.x);
    let edge = clamp(gap, 0.0, 1.0) * 0.5;
    let soft = max(clamp(bevel_, 0.0, 1.0) * 0.5, g_texel * columns);
    return vec4<f32>(smoothstep(edge, edge + soft, d), g_random(at, seed).x,
        clamp(d * 2.0, 0.0, 1.0), 0.0);
}

fn g_weave(p: vec3<f32>, threads: f32, width: f32, seed: u32, tiled: bool) -> vec4<f32> {
    let n = g_even(threads, tiled);
    let q = p.xy * n;
    let cell = floor(q);
    let f = q - cell - vec2<f32>(0.5);
    let side = 1.0 - 2.0 * g_odd(cell.x + cell.y);
    let half = clamp(width, 0.02, 1.0) * 0.5;
    let round_ = sqrt(max(vec2<f32>(1.0) - (f / half) * (f / half), vec2<f32>(0.0)));
    let there = clamp((vec2<f32>(half) - abs(f)) / (g_texel * n) + vec2<f32>(0.5), vec2<f32>(0.0),
        vec2<f32>(1.0));
    let bend = cos(3.14159265 * f);
    let over = round_.y * (0.55 + 0.45 * side * bend.x);
    let up = round_.x * (0.55 - 0.45 * side * bend.y);
    let upper = over >= up;
    let thread = select(cell.x, cell.y, upper);
    let i = g_wrap(vec3<i32>(i32(thread), 0, 0), g_period(n, tiled)).x;
    return vec4<f32>(max(over, up), max(there.x, there.y), select(1.0, 0.0, upper),
        g_random(vec3<i32>(i, select(1, 0, upper), 0), seed).x);
}

fn g_waves(p: vec3<f32>, across_: f32, up_: f32, phase: f32, kind: u32, seed: u32, tiled: bool) -> vec4<f32> {
    var n = clamp(vec2<f32>(across_, up_), vec2<f32>(-1024.0), vec2<f32>(1024.0));
    if tiled {
        n = floor(n + vec2<f32>(0.5));
    }
    let t = n.x * p.x + n.y * p.y + phase;
    let i = floor(t);
    let f = t - i;
    let texel_step = clamp(g_texel * length(n), 1e-5, 0.5);
    var v = 0.5 - 0.5 * cos(TAU * f);
    if kind == 1u {
        v = 1.0 - abs(2.0 * f - 1.0);
    } else if kind == 2u {
        var d = f - 1.0;
        if f < 0.25 {
            d = f;
        } else if f < 0.75 {
            d = 0.5 - f;
        }
        v = clamp(d / texel_step + 0.5, 0.0, 1.0);
    } else if kind == 3u {
        v = min(f, (1.0 - f) / texel_step);
    }
    var around = 0;
    if tiled {
        around = 1;
        if n.y == 0.0 {
            around = i32(abs(n.x));
        } else if n.x == 0.0 {
            around = i32(abs(n.y));
        }
    }
    let at = g_wrap(vec3<i32>(i32(i), 0, 0), around);
    return vec4<f32>(v, g_random(at, seed).x, f, 0.0);
}

fn g_checker(p: vec3<f32>, columns: f32, rows: f32, tiled: bool) -> f32 {
    let n = vec2<f32>(g_even(columns, tiled), g_even(rows, tiled));
    let q = p.xy * n;
    let cell = floor(q);
    let f = q - cell;
    let d = min(f, vec2<f32>(1.0) - f) / n;
    return 0.5 + (g_odd(cell.x + cell.y) - 0.5) * min(2.0 * min(d.x, d.y) / g_texel, 1.0);
}

fn g_ramp(p: vec3<f32>, kind: u32) -> f32 {
    let f = p.xy - floor(p.xy);
    let o = f - vec2<f32>(0.5);
    switch kind {
        case 1u: { return 1.0 - abs(2.0 * f.x - 1.0); }
        case 2u: { return max(1.0 - 2.0 * length(o), 0.0); }
        case 3u: { return 1.0 - 2.0 * max(abs(o.x), abs(o.y)); }
        case 4u: {
            let t = atan2(o.y, o.x) / TAU;
            return t - floor(t);
        }
        default: { return f.x; }
    }
}

fn g_look(c: vec3<f32>) -> vec3<f32> {
    let v = max(c, vec3<f32>(0.0));
    return vec3<f32>(linear_to_srgb(v.x), linear_to_srgb(v.y), linear_to_srgb(v.z));
}

fn g_linear(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(srgb_to_linear(c.x), srgb_to_linear(c.y), srgb_to_linear(c.z));
}

fn g_gradient(at: f32, count: u32, between: u32) -> vec3<f32> {
    let t = clamp(at, 0.0, 1.0);
    var c = g_look(g_stops[0].yzw);
    let n = clamp(count, 2u, 8u);
    for (var k = 0u; k + 1u < n; k = k + 1u) {
        let a = g_stops[k];
        let b = g_stops[k + 1u];
        if t > a.x {
            var f = clamp((t - a.x) / max(b.x - a.x, 1e-6), 0.0, 1.0);
            if between == 1u {
                f = f * f * (3.0 - 2.0 * f);
            } else if between == 2u {
                f = floor(f);
            }
            c = mix(g_look(a.yzw), g_look(b.yzw), f);
        }
    }
    return g_linear(c);
}

fn g_adjust(c: vec3<f32>, hue: f32, saturation: f32, brightness: f32, contrast: f32) -> vec3<f32> {
    var u = g_look(c);
    let sn = sin(hue * TAU);
    let cs = cos(hue * TAU);
    let k = vec3<f32>(1.0 / sqrt(3.0));
    u = u * cs + cross(k, u) * sn + k * dot(k, u) * (1.0 - cs);
    let grey = vec3<f32>(dot(u, vec3<f32>(0.2126, 0.7152, 0.0722)));
    u = grey + (u - grey) * saturation;
    u = (u - vec3<f32>(0.5)) * contrast + vec3<f32>(0.5 + brightness);
    return g_linear(max(u, vec3<f32>(0.0)));
}

fn g_blend(mode: u32, d: vec3<f32>, s: vec3<f32>) -> vec3<f32> {
    switch mode {
        case 1u: { return d * s; }
        case 2u: { return vec3<f32>(1.0) - (vec3<f32>(1.0) - d) * (vec3<f32>(1.0) - s); }
        case 3u: { return vec3<f32>(overlay1(d.x, s.x), overlay1(d.y, s.y), overlay1(d.z, s.z)); }
        case 4u: { return d + s; }
        case 5u: { return d - s; }
        case 6u: { return max(d, s); }
        case 7u: { return min(d, s); }
        case 8u: { return abs(d - s); }
        default: { return s; }
    }
}

fn g_math(op: u32, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    // (No division by nothing: what that gives is chosen away.)
    let none = abs(b) < vec3<f32>(1e-6);
    let by = select(b, vec3<f32>(1.0), none);
    switch op {
        case 0u: { return a + b; }
        case 1u: { return a - b; }
        case 2u: { return a * b; }
        case 3u: { return select(a / by, vec3<f32>(0.0), none); }
        case 4u: { return min(a, b); }
        case 5u: { return max(a, b); }
        case 6u: { return abs(a - b); }
        case 7u: {
            let low = a <= vec3<f32>(0.0);
            let v = pow(select(a, vec3<f32>(1.0), low), clamp(b, vec3<f32>(-16.0), vec3<f32>(16.0)));
            return select(v, vec3<f32>(0.0), low);
        }
        case 8u: { return select(a - floor(a / by) * by, vec3<f32>(0.0), none); }
        case 9u: { return select(vec3<f32>(0.0), vec3<f32>(1.0), a > b); }
        case 10u: { return vec3<f32>(1.0) - a; }
        case 11u: { return abs(a); }
        case 12u: { return a - floor(a); }
        case 13u: { return floor(a); }
        case 14u: { return sin(a * TAU) * 0.5 + vec3<f32>(0.5); }
        default: { return sqrt(max(a, vec3<f32>(0.0))); }
    }
}

// An image of the project at a place in repeats: its colour as stored, and its alpha. (The picture
// repeats; no edge, no projection: port of PreparedTexture::at.)
fn g_image(op: Op, at: vec2<f32>) -> vec4<f32> {
    let pic = Picture(op.c, i32(op.v.y), i32(op.v.z), u32(op.v.w), 1.0, 1.0);
    var s = at * op.v.x;
    s = s - floor(s);
    let q = vec2<f32>(s.x * f32(pic.width) - 0.5, (1.0 - s.y) * f32(pic.height) - 0.5);
    let f = floor(q);
    let r = q - f;
    var sum = vec4<f32>(0.0);
    for (var k = 0; k < 4; k = k + 1) {
        let o = vec2<i32>(k & 1, k >> 1u);
        let i = vec2<i32>(f) + o;
        let w = select(1.0 - r.x, r.x, o.x == 1) * select(1.0 - r.y, r.y, o.y == 1);
        sum = sum + w * pic_texel(pic, ((i.x % pic.width) + pic.width) % pic.width,
            ((i.y % pic.height) + pic.height) % pic.height);
    }
    var v = sum.xyz;
    if pic.format >= FORMAT_NORMALS {
        v = (v * 2.0 - vec3<f32>(1.0)) * op.x.xyz;
    } else {
        v = op.w.xyz + (op.x.xyz - op.w.xyz) * v;
    }
    return vec4<f32>(v, sum.w);
}

// ---- Running a graph ---------------------------------------------------------------------------

// What input `o` (cadmium_graph::Operand) of an op reads.
fn g_read(op: Op, o: u32) -> vec3<f32> {
    let i = o & 63u;
    let part = (o >> 6u) & 7u;
    var v: vec4<f32>;
    if ((o >> 9u) & 1u) != 0u {
        v = op.v;
        if i >= 8u {
            v = op.x;
        } else if i >= 4u {
            v = op.w;
        }
        if part == 0u {
            return v.xyz;
        }
        return vec3<f32>(v[i & 3u]);
    }
    v = g_regs[min(i, MAX_REGISTERS - 1u)];
    if part == 0u {
        return v.xyz;
    }
    if part == 5u {
        return vec3<f32>(dot(v.xyz, vec3<f32>(0.2126, 0.7152, 0.0722)));
    }
    return vec3<f32>(v[(part - 1u) & 3u]);
}

fn g_step(op: Op, m: f32, p: vec2<i32>) {
    let code = op.a & 0xffu;
    let mode = (op.a >> 8u) & 0xffu;
    let to = (op.a >> 16u) & 0xffu;
    let solid = ((op.a >> 24u) & 1u) != 0u;
    let tiled = ((op.a >> 25u) & 1u) != 0u;
    let inputs = op.a >> 26u;
    if code == G_STOPS {
        g_stops[(mode * 3u) % 9u] = op.v;
        g_stops[(mode * 3u + 1u) % 9u] = op.w;
        g_stops[(mode * 3u + 2u) % 9u] = op.x;
        return;
    }
    // (All at once, so that reading one is in the text once.)
    var a: array<vec3<f32>, 6>;
    for (var k = 0u; k < min(inputs, 6u); k = k + 1u) {
        a[k] = g_read(op, select(op.b, op.c, k >= 3u) >> ((k % 3u) * 10u));
    }
    let seed = u32(op.v.x);
    let s = g_surface;
    var r = vec4<f32>(0.0);
    switch code {
        case G_CONSTANT: { r = vec4<f32>(op.v.xyz, 1.0); }
        case G_PLACE: { r = vec4<f32>(select(g_flat, g_solid, solid), 0.0); }
        case G_MESH_MAPS: {
            if mode == 0u {
                r = vec4<f32>(clamp(vec3<f32>((s.curvature - 0.5) * 2.0, (0.5 - s.curvature) * 2.0,
                    (1.0 - s.ao) * 2.0), vec3<f32>(0.0), vec3<f32>(1.0)), 0.0);
            } else {
                r = vec4<f32>(s.ao, s.curvature, s.thickness, 0.0);
            }
        }
        case G_FACING: { r = vec4<f32>(dot(s.normal, op.v.xyz) * 0.5 + 0.5); }
        case G_EXTENT: {
            let along = dot(s.position, op.v.xyz);
            r = vec4<f32>(clamp((along - op.w.x) / max(op.w.y - op.w.x, 1e-6), 0.0, 1.0));
        }
        case G_ID_COLOR: {
            let look = vec3<i32>(floor(s.id * 255.0 + vec3<f32>(0.5)));
            r = vec4<f32>(g_linear(s.id), g_random(look, 0u).x);
        }
        case G_BELOW: { // v.x: field + 1; v.y: 1: the mask so far
            if op.v.y > 0.5 {
                r = vec4<f32>(m);
            } else {
                let c = min(mode, CHANNELS - 1u);
                r = finish(acc_now(c), c);
                if op.v.x > 0.5 {
                    r = field_interp(u32(op.v.x) - 1u, c, p, r);
                }
            }
        }
        case G_IMAGE: { r = g_image(op, a[0].xy); }
        case G_NOISE, G_WARP: {
            // (Together, so that the noise is in the text once.)
            let warp = code == G_WARP;
            let n = g_count(select(a[1].x, a[2].x, warp), tiled);
            let detail = g_whole(select(a[2].x, a[3].x, warp));
            let gain = select(clamp(a[3].x, 0.0, 1.0), 0.55, warp);
            let runs = select(1u, 3u, warp);
            var v = vec3<f32>(0.0);
            for (var k = 0u; k < runs; k = k + 1u) {
                v[k] = g_fractal(a[0] * n, g_period(n, tiled), detail, gain, select(mode, 0u, warp),
                    seed + k * 977u);
            }
            if warp {
                var by = v - vec3<f32>(0.5);
                if tiled {
                    by.z = 0.0;
                }
                r = vec4<f32>(a[0] + by * (2.0 * a[1].x), 0.0);
            } else {
                r = vec4<f32>(v.x);
            }
        }
        case G_CELLS: {
            let n = g_count(a[1].x, tiled);
            r = g_cells(a[0] * n, g_period(n, tiled), tiled, a[2].x, seed);
        }
        case G_BRICKS: {
            r = g_bricks(a[0], a[1].x, a[2].x, a[3].x, a[4].x, a[5].x, seed, tiled);
        }
        case G_SHAPES, G_SCRATCHES: {
            r = g_scattered(a[0], a[1].x, vec4<f32>(a[2].x, a[3].x, a[4].x, a[5].x),
                select(mode, 8u, code == G_SCRATCHES), seed, tiled);
        }
        case G_HEXAGONS: { r = g_hexagons(a[0], a[1].x, a[2].x, a[3].x, seed, tiled); }
        case G_WEAVE: { r = g_weave(a[0], a[1].x, a[2].x, seed, tiled); }
        case G_WAVES: { r = g_waves(a[0], a[1].x, a[2].x, a[3].x, mode, seed, tiled); }
        case G_CHECKER: { r = vec4<f32>(g_checker(a[0], a[1].x, a[2].x, tiled)); }
        case G_RAMP: { r = vec4<f32>(g_ramp(a[0], mode)); }
        case G_PUSH: {
            var by = vec3<f32>(a[2].x, a[3].x, a[4].x) * a[1].x;
            if tiled {
                by.z = 0.0;
            }
            r = vec4<f32>(a[0] + by, 0.0);
        }
        case G_TRANSFORM: {
            var n = vec2<f32>(a[1].x, a[2].x);
            var turned = a[3].x;
            if tiled {
                n = vec2<f32>(g_count(n.x, true), g_count(n.y, true));
                turned = floor(turned / 90.0 + 0.5) * 90.0;
            }
            let sn = sin(radians(turned));
            let cs = cos(radians(turned));
            let q = a[0];
            r = vec4<f32>((cs * q.x + sn * q.y) * n.x + a[4].x, (cs * q.y - sn * q.x) * n.y + a[5].x,
                q.z * n.x, 0.0);
        }
        case G_LEVELS: {
            let t = clamp((a[0] - a[1]) / max(a[2] - a[1], vec3<f32>(1e-4)), vec3<f32>(0.0),
                vec3<f32>(1.0));
            r = vec4<f32>(a[4] + (a[5] - a[4])
                * pow(t, vec3<f32>(1.0 / clamp(a[3].x, 0.05, 10.0))), 1.0);
        }
        case G_THRESHOLD: { r = vec4<f32>(threshold(a[0].x, a[1].x, a[2].x)); }
        case G_CURVE: { // (v, w.x: its points, as those of a mask's curve)
            r = vec4<f32>(curve(a[0].x, op));
        }
        case G_POSTERIZE: {
            let n = max(floor(a[1].x + 0.5), 2.0);
            r = vec4<f32>(clamp(floor(a[0] * n), vec3<f32>(0.0), vec3<f32>(n - 1.0)) / (n - 1.0), 1.0);
        }
        case G_GRADIENT: { r = vec4<f32>(g_gradient(a[0].x, mode >> 4u, mode & 15u), 1.0); }
        case G_ADJUST: {
            r = vec4<f32>(g_adjust(a[0], a[1].x, a[2].x, a[3].x, a[4].x), 1.0);
        }
        case G_BLEND: {
            let over = max(g_blend(mode, a[0], a[1]), vec3<f32>(0.0));
            r = vec4<f32>(a[0] + (over - a[0]) * clamp(a[2].x, 0.0, 1.0), 1.0);
        }
        case G_COMBINE: { r = vec4<f32>(a[0].x, a[1].x, a[2].x, 1.0); }
        case G_MATH: { r = vec4<f32>(g_math(mode, a[0], a[1]), 1.0); }
        default: { // Random
            let i = i32(floor(clamp(a[0].x, -1000.0, 1000.0) * 4096.0 + 0.5));
            r = vec4<f32>(g_random(vec3<i32>(i, 0, 0), seed), 1.0);
        }
    }
    g_regs[min(to, MAX_REGISTERS - 1u)] = r;
}

// An op of a graph; m: the mask so far.
fn graph_op(op: Op, p: vec2<i32>, m: f32, s: Surface) {
    switch op.code {
        case OP_GRAPH_BEGIN: {
            g_cover = 0.0;
            for (var k = 0u; k < MAX_TARGETS; k = k + 1u) {
                g_out[k] = vec4<f32>(0.0);
            }
            if pic_cover <= 0.0 {
                g_skip = op.a;
                return;
            }
            g_surface = s;
            if !s.valid {
                g_surface = Surface(false, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), 1.0, 0.5, 1.0,
                    vec3<f32>(0.0));
            }
            g_aspect = op.x.x;
            g_texel = op.x.y;
            let q = turn(vec4<f32>(-op.v.xyz, op.v.w), s.position - op.w.xyz);
            g_solid = q * op.w.w + vec3<f32>(pic_offset, 0.0);
        }
        case OP_GRAPH_PLANE: {
            g_plane = min(op.a, 2u);
            g_share = select(pic_share[g_plane], 1.0, op.c != 0u);
            if g_share <= 0.0 {
                g_skip = op.b;
                return;
            }
            var at = vec2<f32>(pic_at[g_plane].x, pic_at[g_plane].y * g_aspect) + pic_offset;
            var inside = 1.0;
            if pic_repeat == REPEAT_MIRROR {
                at = at - floor(at * 0.5) * 2.0;
                at = vec2<f32>(1.0) - abs(at - vec2<f32>(1.0));
            } else if pic_repeat != REPEAT_TILE {
                let edge = clamp(min(at, vec2<f32>(1.0) - at) / g_texel + vec2<f32>(0.5),
                    vec2<f32>(0.0), vec2<f32>(1.0));
                inside = edge.x * edge.y;
            }
            g_flat = vec3<f32>(at, 0.0);
            // (By the UVs there is no other place than that.)
            if op.v.x > 0.5 {
                g_solid = g_flat;
            }
            g_cover = g_cover + inside * g_share * pic_cover;
        }
        case OP_GRAPH: { g_step(op, m, p); }
        case OP_GRAPH_GIVE: {
            var v = g_read(op, op.b);
            if op.c != 0u {
                let steep = v.xy / max(v.z, 0.05);
                v = vec3<f32>(pic_axes[g_plane].xy * steep.x + pic_axes[g_plane].zw * steep.y, 0.0);
            }
            v = select(vec3<f32>(0.0), v, abs(v) < vec3<f32>(1e6));
            let k = min(op.a, MAX_TARGETS - 1u);
            g_out[k] = g_out[k] + vec4<f32>(v * g_share, 0.0);
        }
        default: {}
    }
}

// What the graph before a GRAPH_LAY lays over its channel (xyz), and how far it covers it (w).
fn graph_laid(op: Op) -> vec4<f32> {
    var v = g_out[min(op.c, MAX_TARGETS - 1u)].xyz;
    if op.a == CH_NORMAL {
        v = normalize(vec3<f32>(v.xy, 1.0));
    }
    var cover = g_cover;
    if op.v.x > 0.5 {
        cover = cover * clamp(g_out[min(u32(op.v.x) - 1u, MAX_TARGETS - 1u)].x, 0.0, 1.0);
    }
    return vec4<f32>(v, cover);
}

fn mask_graph(op: Op, m: f32) -> f32 {
    let v = clamp(g_out[min(op.a, MAX_TARGETS - 1u)].x, 0.0, 1.0);
    return mask_apply(op.b, m, v, g_cover * op.v.y);
}
