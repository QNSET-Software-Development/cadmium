// GPU brush: applies stroke dabs to a paint raster (one tiled slice per channel).
//
// Port of `cadmium_painting::raster::StrokeSession::apply_dab` (the CPU reference, tested for
// agreement in crates/gpu_compositor/tests). The CPU generates the dabs (identical spacing) and,
// per dab, the samples it can paint: of the triangles within reach and facing the viewer, those
// in the tiles its sphere meets (or all of them, for the polygon-fill selection). The GPU visits
// each of them:
//   cs_splat  - each texel keeps the maximum strength over its samples (atomic max; a texel
//               shared by overlapping or mirrored triangles is still one texel),
//   cs_pick   - positional strokes only (the deposit depends on the surface point: clone, blur,
//               smudge, projection, stencil): among the samples reaching that maximum, the
//               first one the dab visits (in the order of the triangles) wins the texel,
//   cs_gather - smudge only: the winner computes the texel's new value from the live layer
//               into the stroke's working data,
//   cs_apply  - once per touched texel, the stroke coverage m grows towards the brush opacity
//               (times the stencil and the projected image's alpha) and every stroke channel is
//               recomputed from its pre-stroke value: deposit*m + original*(1 - m). Smudge copies
//               the gathered value instead.
//
// Screen-space lookups (clone source, blur taps, smudge source) cast the stroke camera's ray
// through the BVH (a port of `cadmium_mesh::Bvh::intersect`) and read the layer bilinearly at
// the hit's texture coordinates.
//
// Rasters are tiled (see crates/gpu_compositor/src/tiles.rs): `pages` maps (slice, tile) to a
// tile of `tiles`. Before a dispatch, the CPU gives every tile the dabs reach a stroke slot and
// copies its pre-stroke value aside (cs_copy); `tables` maps tiles to slots and slots to those
// copies, and each slot's working data (strength, winner, coverage) lives in `work`.

struct Sample {
    position: vec3<f32>,
    texel: u32,
};

struct Dab {
    // xyz: center; w: radius.
    center: vec4<f32>,
    // Stamp axes in the view plane (see `cadmium_painting::Dab`); right.w = aspect.
    right: vec4<f32>,
    // up.w = 1 for a polygon-fill dab.
    up: vec4<f32>,
    // xyz: movement since the previous dab (smudge); w: flow.
    travel: vec4<f32>,
    // xy: movement since the previous dab in UV-space view units (2D-view strokes); z: how far
    // the stroke's opacity is reached.
    travel_view: vec4<f32>,
    // Range of this dab's entries in `dab_tris`.
    tri_begin: u32,
    tri_count: u32,
    // Samples covered by those triangles (threads to run).
    total: u32,
    // Layer of `alphas` holding the dab's stamp, or 0xffffffff for a round one.
    alpha: u32,
    // Straight value the dab deposits into each stroke channel; w = 1 where dabs differ in it
    // (the dab then covers the stroke's paint so far only as far as it is strong itself).
    values: array<vec4<f32>, STROKE_CHANNELS>,
};

// An image in the pool: (first word, width, height, channel code + 1, or 0 for none).
struct ImageRef {
    offset: u32,
    width: u32,
    height: u32,
    channel: u32,
};

struct Stroke {
    width: u32,
    height: u32,
    // 0 paint, 1 erase, 2 smudge, 3 clone, 4 blur.
    tool: u32,
    channel_count: u32,
    // Layer of `alphas` holding the grain's texture, or 0xffffffff for none.
    grain: u32,
    // Bits: 1 positional, 2 has view, 4 stencil, 8 stencil inverted, 16 stencil tiled,
    // 32 projection tiled, ..., 1024 texture mask.
    flags: u32,
    // Material slot of the Texture Set (surface lookups ignore other sets).
    material: u32,
    // Stroke channel whose projected image's alpha limits coverage, or 0xffffffff.
    projection_alpha: u32,
    hardness: f32,
    opacity: f32,
    blur_radius: f32,
    aspect: f32,
    clone_offset: vec4<f32>,
    view_proj: mat4x4<f32>,
    inverse: mat4x4<f32>,
    // Raster slice written for each stroke channel (four in each vec4).
    slices: array<vec4<u32>, 8>,
    // Projected image of each stroke channel.
    projected: array<ImageRef, STROKE_CHANNELS>,
    // (center.xy, scale, rotation in radians).
    projection: vec4<f32>,
    stencil: ImageRef,
    stencil_placement: vec4<f32>,
    // The stroke's mask over the texture (flag TEXTURE_MASK): its red channel, laid across
    // the whole texture, limits the stroke texel by texel.
    mask: ImageRef,
    // Blur kernel: (offset.xy, weight, _).
    taps: array<vec4<f32>, 16>,
    // Layer of `below` holding each stroke channel, or 0xffffffff.
    below_layers: array<vec4<u32>, 8>,
    // x: view units per world unit for 2D-view (UV-space) strokes; y: side of the grain's
    // repeat (world units); z: the grain's depth.
    misc: vec4<f32>,
    // x: tiles across the texture; y: tiles per slice; z: first word of the slot table in
    // `tables`; w: words of `work` per slot.
    tiling: vec4<u32>,
};

// A dab's triangle: corners and corner normals; a.w, b.w, c.w: direction to the viewer;
// na.w: the cosine limit of the brush's backface angle.
struct DabTri {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    na: vec4<f32>,
    nb: vec4<f32>,
    nc: vec4<f32>,
};

struct BvhNode {
    min: vec3<f32>,
    // Leaf: first primitive slot. Interior: left child (right = left + 1).
    start: u32,
    max: vec3<f32>,
    // Primitives in a leaf; 0 for interior nodes.
    count: u32,
};

struct Prim {
    // xyz: vertex; a.w: material slot (bits).
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    // Texture coordinates of the three vertices.
    uv01: vec4<f32>,
    uv2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> dab: Dab;
@group(0) @binding(1) var<storage, read> samples: array<Sample>;
// Runs of samples of one triangle: (first sample, number of samples before the run within the
// dab). In cs_copy: (from, to) tile pairs.
@group(0) @binding(2) var<storage, read> dab_tris: array<vec2<u32>>;
// Per stroke slot (stroke.tiling.w words), per texel of the slot's tile: strength bits (atomic
// max), winner as 0xffffffff - its thread, coverage bits; smudge: then the gathered value of
// each channel (two words).
@group(0) @binding(3) var<storage, read_write> work: array<atomic<u32>>;
// Paint tiles: TILE^2 texels of four half floats (premultiplied value * coverage, coverage).
@group(0) @binding(4) var<storage, read_write> tiles: array<vec2<u32>>;
// Page table: slice * tiles per slice + tile -> tile, or NONE (unpainted).
@group(0) @binding(5) var<storage, read> pages: array<u32>;
// One bit per texel on this Texture Set's surface (UV-space lookups); from word stroke.tiling.z
// the stroke slot of every tile (NONE: untouched); then per slot, STROKE_CHANNELS entries: the tile holding
// each stroke channel's pre-stroke value (NONE: it had none).
@group(0) @binding(6) var<storage, read> tables: array<u32>;
@group(0) @binding(7) var<uniform> stroke: Stroke;
// Brush alphas, ALPHA_SIZE^2 R8 each.
@group(0) @binding(8) var alphas: texture_2d_array<f32>;
@group(0) @binding(9) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(10) var<storage, read> prims: array<Prim>;
// Words 0..256: sRGB -> linear table (f32 bits). Then images, one RGBA8 word per texel.
@group(0) @binding(11) var<storage, read> pool: array<u32>;
// The stack below the raster (finished straight values), for strokes sampling all layers.
@group(0) @binding(12) var below: texture_2d_array<f32>;
// Per `dab_tris` entry: what its facing test needs (see `DabTri`).
@group(0) @binding(13) var<storage, read> dab_facing: array<DabTri>;

const WORKGROUP: u32 = 64u;
const NONE: u32 = 0xffffffffu;
const TILE: u32 = 64u;
const TILE_TEXELS: u32 = 4096u;
const POSITIONAL: u32 = 1u;
const HAS_VIEW: u32 = 2u;
const STENCIL: u32 = 4u;
const STENCIL_INVERT: u32 = 8u;
const STENCIL_TILE: u32 = 16u;
const PROJECTION_TILE: u32 = 32u;
const SAMPLE_BELOW: u32 = 64u;
const UV_SPACE: u32 = 128u;
const OCCLUSION: u32 = 256u;
const PROJECTION_BRUSH: u32 = 512u;
const TEXTURE_MASK: u32 = 1024u;

const TOOL_PAINT: u32 = 0u;
const TOOL_ERASE: u32 = 1u;
const TOOL_SMUDGE: u32 = 2u;
const TOOL_CLONE: u32 = 3u;
const TOOL_BLUR: u32 = 4u;

// Channel codes (order of `cadmium_material::Channel::ALL`).
const CH_NORMAL: u32 = 3u;
// Channels that hold colours, a bit each.
const COLORS: u32 = 0xf0292281u;

fn is_color(channel: u32) -> bool {
    return ((COLORS >> channel) & 1u) != 0u;
}

// The most channels a stroke paints: all there are.
const STROKE_CHANNELS: u32 = 32u;

// Port of cadmium_painting::brush::falloff.
fn falloff(t: f32, hardness: f32) -> f32 {
    if t >= 1.0 {
        return 0.0;
    }
    if t <= hardness {
        return 1.0;
    }
    let x = clamp((t - hardness) / (1.0 - hardness), 0.0, 1.0);
    return 1.0 - x * x * (3.0 - 2.0 * x);
}

const ALPHA_SIZE: f32 = 256.0;

// Port of cadmium_painting::AlphaImage::sample (bilinear on texel centers, 0 outside).
fn alpha_sample(layer: u32, u: f32, v: f32) -> f32 {
    if u < -1.0 || u > 1.0 || v < -1.0 || v > 1.0 {
        return 0.0;
    }
    let x = clamp((u * 0.5 + 0.5) * ALPHA_SIZE - 0.5, 0.0, ALPHA_SIZE - 1.0);
    let y = clamp((0.5 - v * 0.5) * ALPHA_SIZE - 0.5, 0.0, ALPHA_SIZE - 1.0);
    let ix = u32(x);
    let iy = u32(y);
    let tx = x - f32(ix);
    let ty = y - f32(iy);
    let n = u32(ALPHA_SIZE) - 1u;
    let a = textureLoad(alphas, vec2<i32>(i32(ix), i32(iy)), i32(layer), 0).x;
    let b = textureLoad(alphas, vec2<i32>(i32(min(ix + 1u, n)), i32(iy)), i32(layer), 0).x;
    let c = textureLoad(alphas, vec2<i32>(i32(ix), i32(min(iy + 1u, n))), i32(layer), 0).x;
    let d = textureLoad(alphas, vec2<i32>(i32(min(ix + 1u, n)), i32(min(iy + 1u, n))), i32(layer), 0).x;
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    return top + (bottom - top) * ty;
}

// Port of cadmium_painting::AlphaImage::tiled: the image repeated endlessly, one repeat to a unit.
fn alpha_tiled(layer: u32, uv: vec2<f32>) -> f32 {
    let p = (uv - floor(uv)) * ALPHA_SIZE - vec2<f32>(0.5);
    let f = floor(p);
    let t = p - f;
    let n = i32(ALPHA_SIZE);
    // -1 is the last texel.
    let i = (vec2<i32>(f) + vec2<i32>(n)) % vec2<i32>(n);
    let j = (vec2<i32>(f) + vec2<i32>(n + 1)) % vec2<i32>(n);
    let a = textureLoad(alphas, i, i32(layer), 0).x;
    let b = textureLoad(alphas, vec2<i32>(j.x, i.y), i32(layer), 0).x;
    let c = textureLoad(alphas, vec2<i32>(i.x, j.y), i32(layer), 0).x;
    let d = textureLoad(alphas, j, i32(layer), 0).x;
    let top = a + (b - a) * t.x;
    let bottom = c + (d - c) * t.x;
    return top + (bottom - top) * t.y;
}

// Port of Dab::stamp_coords.
fn stamp_coords(p: vec3<f32>) -> vec3<f32> {
    let d = p - dab.center.xyz;
    let r = dab.center.w;
    let forward = cross(dab.right.xyz, dab.up.xyz);
    return vec3<f32>(
        dot(d, dab.right.xyz) / r,
        dot(d, dab.up.xyz) / (r * dab.right.w),
        dot(d, forward) / r);
}

// Port of cadmium_painting::raster::stamp: falloff over the stamp coordinates times the alpha.
fn stamp(p: vec3<f32>) -> f32 {
    let q = stamp_coords(p);
    let f = falloff(length(q), stroke.hardness);
    if dab.alpha != NONE && f > 0.0 {
        return f * alpha_sample(dab.alpha, q.x, q.y);
    }
    return f;
}

// ---- Images (port of cadmium_painting::image) -------------------------------------------------

// Texel (x, y) of an image, decoded: sRGB colour through the table, or raw data.
fn image_texel(img: ImageRef, x: u32, y: u32, color: bool) -> vec4<f32> {
    let cx = min(x, img.width - 1u);
    let cy = min(y, img.height - 1u);
    let word = pool[img.offset + cy * img.width + cx];
    let r = word & 0xffu;
    let g = (word >> 8u) & 0xffu;
    let b = (word >> 16u) & 0xffu;
    let a = f32(word >> 24u) / 255.0;
    if color {
        return vec4<f32>(bitcast<f32>(pool[r]), bitcast<f32>(pool[g]), bitcast<f32>(pool[b]), a);
    }
    return vec4<f32>(f32(r) / 255.0, f32(g) / 255.0, f32(b) / 255.0, a);
}

// Port of RgbaImage::sample: bilinear at uv in [0, 1]^2 (v down), clamped to the edge.
fn image_sample(img: ImageRef, uv: vec2<f32>, color: bool) -> vec4<f32> {
    let w = f32(img.width);
    let h = f32(img.height);
    let x = clamp(uv.x * w - 0.5, 0.0, w - 1.0);
    let y = clamp(uv.y * h - 0.5, 0.0, h - 1.0);
    let ix = u32(x);
    let iy = u32(y);
    let tx = x - f32(ix);
    let ty = y - f32(iy);
    let a = image_texel(img, ix, iy, color);
    let b = image_texel(img, ix + 1u, iy, color);
    let c = image_texel(img, ix, iy + 1u, color);
    let d = image_texel(img, ix + 1u, iy + 1u, color);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    return top + (bottom - top) * ty;
}

// Port of Placement::image_uv. xy: image coordinates; z: 1 when inside (or tiled), else 0.
fn placement_uv(placement: vec4<f32>, tile: bool, view: vec2<f32>, aspect: f32) -> vec3<f32> {
    let s = sin(placement.w);
    let c = cos(placement.w);
    let d = view - placement.xy;
    let local = vec2<f32>(d.x * c + d.y * s, -d.x * s + d.y * c) / placement.z;
    let uv = vec2<f32>(local.x / max(aspect, 1e-6) * 0.5 + 0.5, 0.5 - local.y * 0.5);
    if tile {
        return vec3<f32>(uv - floor(uv), 1.0);
    }
    if uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 {
        return vec3<f32>(uv, 1.0);
    }
    return vec3<f32>(0.0);
}

fn image_aspect(img: ImageRef) -> f32 {
    return f32(max(img.width, 1u)) / f32(max(img.height, 1u));
}

fn luminance(v: vec3<f32>) -> f32 {
    return dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// ---- Camera (port of ViewFrame) -----------------------------------------------------------------

// xy: screen position in view units; z: 1 in front of the camera, else 0.
fn to_view(p: vec3<f32>) -> vec3<f32> {
    let c = stroke.view_proj * vec4<f32>(p, 1.0);
    if c.w <= 1e-9 {
        return vec3<f32>(0.0);
    }
    return vec3<f32>(c.x / c.w * stroke.aspect, c.y / c.w, 1.0);
}

// ---- BVH ray cast (port of cadmium_mesh::Bvh::intersect) --------------------------------------

struct Hit {
    found: bool,
    slot: u32,
    bary: vec3<f32>,
};

// Slab test: the entry distance, or -1 when the box is missed within [0, t_max].
fn ray_entry(node: BvhNode, origin: vec3<f32>, inv_dir: vec3<f32>, t_max: f32) -> f32 {
    let t0 = (node.min - origin) * inv_dir;
    let t1 = (node.max - origin) * inv_dir;
    let lo = min(t0, t1);
    let hi = max(t0, t1);
    let near = max(max(max(lo.x, lo.y), lo.z), 0.0);
    let far = min(min(min(hi.x, hi.y), hi.z), t_max);
    if near <= far {
        return near;
    }
    return -1.0;
}

// Moller-Trumbore, two-sided (port of cadmium_mesh::bvh::ray_triangle). x: t (-1 if missed),
// yzw: barycentric.
fn ray_triangle(origin: vec3<f32>, dir: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec4<f32> {
    let e1 = b - a;
    let e2 = c - a;
    let p = cross(dir, e2);
    let det = dot(e1, p);
    if abs(det) < 1e-12 {
        return vec4<f32>(-1.0);
    }
    let inv = 1.0 / det;
    let s = origin - a;
    let u = dot(s, p) * inv;
    if u < 0.0 || u > 1.0 {
        return vec4<f32>(-1.0);
    }
    let q = cross(s, e1);
    let v = dot(dir, q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return vec4<f32>(-1.0);
    }
    let t = dot(e2, q) * inv;
    if t > 1e-7 {
        return vec4<f32>(t, 1.0 - u - v, u, v);
    }
    return vec4<f32>(-1.0);
}

const STACK: u32 = 64u;

fn intersect(origin: vec3<f32>, dir: vec3<f32>, t_max: f32) -> Hit {
    var hit = Hit(false, 0u, vec3<f32>(0.0));
    if arrayLength(&nodes) == 0u || arrayLength(&prims) == 0u {
        return hit;
    }
    let inv_dir = 1.0 / dir;
    var t_best = t_max;
    var stack: array<u32, STACK>;
    var top = 1u;
    stack[0] = 0u;
    while top > 0u {
        top = top - 1u;
        let node = nodes[stack[top]];
        if ray_entry(node, origin, inv_dir, t_best) < 0.0 {
            continue;
        }
        if node.count > 0u {
            for (var slot = node.start; slot < node.start + node.count; slot = slot + 1u) {
                let prim = prims[slot];
                let r = ray_triangle(origin, dir, prim.a.xyz, prim.b.xyz, prim.c.xyz);
                if r.x > 0.0 && r.x < t_best {
                    t_best = r.x;
                    hit = Hit(true, slot, r.yzw);
                }
            }
        } else {
            // Visit the nearer child first by pushing it last.
            let l = node.start;
            let r = node.start + 1u;
            let tl = ray_entry(nodes[l], origin, inv_dir, t_best);
            let tr = ray_entry(nodes[r], origin, inv_dir, t_best);
            if tl >= 0.0 && tr >= 0.0 {
                if top + 2u <= STACK {
                    if tl <= tr {
                        stack[top] = r;
                        stack[top + 1u] = l;
                    } else {
                        stack[top] = l;
                        stack[top + 1u] = r;
                    }
                    top = top + 2u;
                }
            } else if tl >= 0.0 {
                if top < STACK {
                    stack[top] = l;
                    top = top + 1u;
                }
            } else if tr >= 0.0 {
                if top < STACK {
                    stack[top] = r;
                    top = top + 1u;
                }
            }
        }
    }
    return hit;
}

// Port of StrokeEval::surface_uv: the texture coordinates of this Texture Set's surface visible
// at a screen position. z: 1 when found.
fn surface_uv(view: vec2<f32>) -> vec3<f32> {
    if (stroke.flags & UV_SPACE) != 0u {
        let uv = vec2<f32>((view.x / stroke.aspect + 1.0) * 0.5, (1.0 - view.y) * 0.5);
        if uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0 {
            return vec3<f32>(0.0);
        }
        let t = u32(uv.y * f32(stroke.height)) * stroke.width + u32(uv.x * f32(stroke.width));
        let bit = (tables[t / 32u] >> (t % 32u)) & 1u;
        return vec3<f32>(uv, f32(bit));
    }
    let ray = view_ray(view);
    return uv_along(ray.origin, ray.dir);
}

struct Ray {
    origin: vec3<f32>,
    dir: vec3<f32>,
};

// Port of ViewFrame::ray.
fn view_ray(view: vec2<f32>) -> Ray {
    let ndc = vec2<f32>(view.x / stroke.aspect, view.y);
    let near4 = stroke.inverse * vec4<f32>(ndc, 0.0, 1.0);
    let far4 = stroke.inverse * vec4<f32>(ndc, 1.0, 1.0);
    let near = near4.xyz / near4.w;
    return Ray(near, far4.xyz / far4.w - near);
}

// Port of StrokeEval::uv_along.
fn uv_along(origin: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let hit = intersect(origin, dir, 1.0);
    if !hit.found {
        return vec3<f32>(0.0);
    }
    let prim = prims[hit.slot];
    if bitcast<u32>(prim.a.w) != stroke.material {
        return vec3<f32>(0.0);
    }
    let uv = prim.uv01.xy * hit.bary.x + prim.uv01.zw * hit.bary.y + prim.uv2.xy * hit.bary.z;
    return vec3<f32>(uv, 1.0);
}

// Port of ViewFrame::point: where a surface sample lies in the stroke's view (in UV space, its
// texel's texture coordinates). z: 1 when visible.
fn point_view(p: vec3<f32>, texel: u32) -> vec3<f32> {
    if (stroke.flags & UV_SPACE) != 0u {
        let uv = (vec2<f32>(f32(texel % stroke.width), f32(texel / stroke.width)) + vec2<f32>(0.5))
            / vec2<f32>(f32(stroke.width), f32(stroke.height));
        return vec3<f32>((uv.x * 2.0 - 1.0) * stroke.aspect, 1.0 - uv.y * 2.0, 1.0);
    }
    return to_view(p);
}

// Port of StrokeEval::surface_uv_at (for strokes of the 3D view, and those without a camera).
fn surface_uv_at(q: vec3<f32>) -> vec3<f32> {
    var ray: Ray;
    if (stroke.flags & HAS_VIEW) == 0u {
        let down = cross(dab.right.xyz, dab.up.xyz) * dab.center.w;
        ray = Ray(q - down, down * 2.0);
    } else {
        let v = to_view(q);
        if v.z == 0.0 {
            return vec3<f32>(0.0);
        }
        ray = view_ray(v.xy);
    }
    return uv_along(ray.origin, ray.dir);
}

// ---- Tiles -----------------------------------------------------------------------------------

fn tile_index(q: vec2<u32>) -> u32 {
    return (q.y / TILE) * stroke.tiling.x + q.x / TILE;
}

fn tile_local(q: vec2<u32>) -> u32 {
    return (q.y % TILE) * TILE + q.x % TILE;
}

fn tile_read(t: u32, l: u32) -> vec4<f32> {
    if t == NONE {
        return vec4<f32>(0.0);
    }
    let w = tiles[t * TILE_TEXELS + l];
    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}

fn pack(v: vec4<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}

fn slice_of(c: u32) -> u32 {
    return stroke.slices[c / 4u][c % 4u];
}

// The pool tile holding stroke channel c's tile `tile` now.
fn live_tile(c: u32, tile: u32) -> u32 {
    return pages[slice_of(c) * stroke.tiling.y + tile];
}

// The stroke slot of tile `tile` (NONE: the stroke has not reached it).
fn slot_of(tile: u32) -> u32 {
    return tables[stroke.tiling.z + tile];
}

// Stroke channel c at texel q now.
fn read_live(c: u32, q: vec2<i32>) -> vec4<f32> {
    let u = vec2<u32>(q);
    return tile_read(live_tile(c, tile_index(u)), tile_local(u));
}

// Stroke channel c at texel q before the stroke.
fn read_original(c: u32, q: vec2<i32>) -> vec4<f32> {
    let u = vec2<u32>(q);
    let tile = tile_index(u);
    let slot = slot_of(tile);
    if slot == NONE {
        return tile_read(live_tile(c, tile), tile_local(u));
    }
    return tile_read(tables[stroke.tiling.z + stroke.tiling.y + slot * STROKE_CHANNELS + c], tile_local(u));
}

fn write_live(c: u32, q: vec2<i32>, v: vec4<f32>) {
    let u = vec2<u32>(q);
    let t = live_tile(c, tile_index(u));
    if t != NONE {
        tiles[t * TILE_TEXELS + tile_local(u)] = pack(v);
    }
}

// Where texel `texel`'s working data starts: (slot * words per slot, texel within the tile), or
// x = NONE when the stroke has no slot there.
fn cell(texel: u32) -> vec2<u32> {
    let q = vec2<u32>(texel % stroke.width, texel / stroke.width);
    let slot = slot_of(tile_index(q));
    if slot == NONE {
        return vec2<u32>(NONE, 0u);
    }
    return vec2<u32>(slot * stroke.tiling.w, tile_local(q));
}

// Offsets of the working data within a slot.
const STRENGTH: u32 = 0u;
const WINNER: u32 = 4096u;
const COVERAGE: u32 = 8192u;
const GATHERED: u32 = 12288u;

// What a read of stroke channel `c` at texel q sees: the layer value v, over the stack below when
// the stroke samples all layers (port of over_below).
fn shown(c: u32, q: vec2<i32>, v: vec4<f32>) -> vec4<f32> {
    if (stroke.flags & SAMPLE_BELOW) == 0u {
        return v;
    }
    let l = stroke.below_layers[c / 4u][c % 4u];
    if l == NONE {
        return v;
    }
    let b = textureLoad(below, q, i32(l), 0);
    return v + vec4<f32>(b.xyz, 1.0) * (1.0 - v.w);
}

// Stroke channel c at texel q, now (`live`) or before the stroke.
fn read_layer(c: u32, q: vec2<i32>, live: bool) -> vec4<f32> {
    if live {
        return read_live(c, q);
    }
    return read_original(c, q);
}

// Port of raster_sample: bilinear read of stroke channel `c` (now, or before the stroke) at
// texture coordinates uv.
fn source_sample(c: u32, live: bool, uv: vec2<f32>) -> vec4<f32> {
    let w = f32(stroke.width);
    let h = f32(stroke.height);
    let x = clamp(uv.x * w - 0.5, 0.0, w - 1.0);
    let y = clamp(uv.y * h - 0.5, 0.0, h - 1.0);
    let ix = u32(x);
    let iy = u32(y);
    let tx = x - f32(ix);
    let ty = y - f32(iy);
    let jx = min(ix + 1u, stroke.width - 1u);
    let jy = min(iy + 1u, stroke.height - 1u);
    let qa = vec2<i32>(i32(ix), i32(iy));
    let qb = vec2<i32>(i32(jx), i32(iy));
    let qc = vec2<i32>(i32(ix), i32(jy));
    let qd = vec2<i32>(i32(jx), i32(jy));
    let a = shown(c, qa, read_layer(c, qa, live));
    let b = shown(c, qb, read_layer(c, qb, live));
    let e = shown(c, qc, read_layer(c, qc, live));
    let d = shown(c, qd, read_layer(c, qd, live));
    let top = a + (b - a) * tx;
    let bottom = e + (d - e) * tx;
    return top + (bottom - top) * ty;
}

// ---- Strength (port of StrokeEval::strength / limit) --------------------------------------------

// Port of StrokeEval::projected_uv: where a projected image is read for a surface point (its
// placement on screen, or across the dab's stamp). z: 1 when inside (or tiled).
fn projected_uv(img: ImageRef, p: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    if (stroke.flags & PROJECTION_BRUSH) != 0u {
        let q = stamp_coords(p);
        let uv = vec2<f32>(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
        if (stroke.flags & PROJECTION_TILE) != 0u {
            return vec3<f32>(uv - floor(uv), 1.0);
        }
        if uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 {
            return vec3<f32>(uv, 1.0);
        }
        return vec3<f32>(0.0);
    }
    if (stroke.flags & HAS_VIEW) == 0u || v.z == 0.0 {
        return vec3<f32>(0.0);
    }
    return placement_uv(stroke.projection, (stroke.flags & PROJECTION_TILE) != 0u, v.xy,
        image_aspect(img));
}

// Port of StrokeEval::visible: with occlusion on, whether the camera sees p.
fn visible(p: vec3<f32>) -> bool {
    if (stroke.flags & OCCLUSION) == 0u {
        return true;
    }
    let v = to_view(p);
    if v.z == 0.0 {
        return false;
    }
    let ndc = vec2<f32>(v.x / stroke.aspect, v.y);
    let near4 = stroke.inverse * vec4<f32>(ndc, 0.0, 1.0);
    let far4 = stroke.inverse * vec4<f32>(ndc, 1.0, 1.0);
    let near = near4.xyz / near4.w;
    let far = far4.xyz / far4.w;
    let hit = intersect(near, far - near, 1.0);
    if !hit.found {
        return true;
    }
    let prim = prims[hit.slot];
    let q = prim.a.xyz * hit.bary.x + prim.b.xyz * hit.bary.y + prim.c.xyz * hit.bary.z;
    return length(q - p) <= 0.05 * dab.center.w + 1e-4;
}

// Port of StrokeEval::grain_at: how much of the grain's paint reaches sample point p of the
// triangle of `dab_tris` entry `e`.
fn grain(p: vec3<f32>, e: u32) -> f32 {
    if stroke.grain == NONE {
        return 1.0;
    }
    let n = facing_normal(dab_facing[e], p);
    let w = (n * n) * (n * n);
    let q = p / stroke.misc.y;
    let g = (w.x * alpha_tiled(stroke.grain, q.zy) + w.y * alpha_tiled(stroke.grain, q.xz)
        + w.z * alpha_tiled(stroke.grain, q.xy)) / max(w.x + w.y + w.z, 1e-6);
    return 1.0 - stroke.misc.z * (1.0 - g);
}

fn limit(p: vec3<f32>, texel: u32, e: u32) -> f32 {
    let has_stencil = (stroke.flags & STENCIL) != 0u;
    let has_mask = (stroke.flags & TEXTURE_MASK) != 0u;
    var l = grain(p, e);
    if !has_stencil && !has_mask && stroke.projection_alpha == NONE {
        return l;
    }
    let v = point_view(p, texel);
    let has_view = (stroke.flags & HAS_VIEW) != 0u && v.z != 0.0;
    if has_mask {
        let uv = (vec2<f32>(f32(texel % stroke.width), f32(texel / stroke.width)) + vec2<f32>(0.5))
            / vec2<f32>(f32(stroke.width), f32(stroke.height));
        l = l * image_sample(stroke.mask, uv, false).x;
    }
    if has_stencil {
        if !has_view {
            return 0.0;
        }
        let st = placement_uv(stroke.stencil_placement, (stroke.flags & STENCIL_TILE) != 0u,
            v.xy, image_aspect(stroke.stencil));
        var s = 0.0;
        if st.z > 0.0 {
            let t = image_sample(stroke.stencil, st.xy, false);
            s = luminance(t.xyz) * t.w;
        }
        if (stroke.flags & STENCIL_INVERT) != 0u {
            s = 1.0 - s;
        }
        l = l * s;
    }
    if stroke.projection_alpha != NONE {
        let img = stroke.projected[stroke.projection_alpha];
        let pr = projected_uv(img, p, v);
        var a = 0.0;
        if pr.z > 0.0 {
            a = image_sample(img, pr.xy, false).w;
        }
        l = l * a;
    }
    return l;
}

fn strength(p: vec3<f32>, texel: u32, e: u32) -> f32 {
    var f = 1.0;
    if dab.up.w == 0.0 {
        f = stamp(p);
    }
    if f <= 0.0 || !visible(p) {
        return 0.0;
    }
    return f * limit(p, texel, e);
}

// ---- Dispatch helpers ---------------------------------------------------------------------------

// The `dab_tris` entry of the run whose sample thread `i` of the current dab visits.
fn dab_tri_of(i: u32) -> u32 {
    var lo = dab.tri_begin;
    var hi = dab.tri_begin + dab.tri_count - 1u;
    while lo < hi {
        let mid = (lo + hi + 1u) / 2u;
        if dab_tris[mid].y <= i {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    return lo;
}

// The place in `samples` of the one visited by thread `i` of the current dab.
fn sample_index(i: u32) -> u32 {
    let entry = dab_tris[dab_tri_of(i)];
    return entry.x + (i - entry.y);
}

// Port of cadmium_painting::facing_normal: the corner normals interpolated at p's (clamped)
// barycentric coordinates, normalized; the face normal where they cancel.
fn facing_normal(t: DabTri, p: vec3<f32>) -> vec3<f32> {
    let a = t.a.xyz;
    let v0 = t.b.xyz - a;
    let v1 = t.c.xyz - a;
    let v2 = p - a;
    let d00 = dot(v0, v0);
    let d01 = dot(v0, v1);
    let d11 = dot(v1, v1);
    let d20 = dot(v2, v0);
    let d21 = dot(v2, v1);
    let denom = d00 * d11 - d01 * d01;
    let c = cross(v0, v1);
    var face = vec3<f32>(0.0);
    if dot(c, c) > 0.0 {
        face = normalize(c);
    }
    if denom <= 0.0 {
        return face;
    }
    let v = max((d11 * d20 - d01 * d21) / denom, 0.0);
    let w = max((d00 * d21 - d01 * d20) / denom, 0.0);
    let u = max(1.0 - v - w, 0.0);
    let n = t.na.xyz * u + t.nb.xyz * v + t.nc.xyz * w;
    let s = u + v + w;
    if dot(n, n) <= 1e-12 * s * s {
        return face;
    }
    return normalize(n);
}

// Port of cadmium_painting::dab_faces: whether the dab paints sample point p of its triangle
// `e` (a dab_tris entry) as far as facing goes.
fn faces(e: u32, p: vec3<f32>) -> bool {
    if dab.up.w != 0.0 {
        return true;
    }
    let t = dab_facing[e];
    let toward = vec3<f32>(t.a.w, t.b.w, t.c.w);
    return dot(facing_normal(t, p), toward) > t.na.w;
}

fn thread_index(gid: vec3<u32>, groups: vec3<u32>) -> u32 {
    return gid.x + gid.y * groups.x * WORKGROUP;
}

// Whether the sample is within the dab's sphere (fill dabs reach every sample of their
// triangles).
fn in_reach(p: vec3<f32>) -> bool {
    if dab.up.w != 0.0 {
        return true;
    }
    let d = p - dab.center.xyz;
    let r = dab.center.w;
    return dot(d, d) < r * r;
}

@compute @workgroup_size(64, 1, 1)
fn cs_splat(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = thread_index(gid, groups);
    if i >= dab.total {
        return;
    }
    let e = dab_tri_of(i);
    let s = samples[dab_tris[e].x + (i - dab_tris[e].y)];
    if !in_reach(s.position) || !faces(e, s.position) {
        return;
    }
    let at = cell(s.texel);
    if at.x == NONE {
        return;
    }
    let f = strength(s.position, s.texel, e);
    if f > 0.0 {
        // Non-negative floats order like their bit patterns.
        atomicMax(&work[at.x + STRENGTH + at.y], bitcast<u32>(f));
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_pick(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = thread_index(gid, groups);
    if i >= dab.total {
        return;
    }
    let e = dab_tri_of(i);
    let s = samples[dab_tris[e].x + (i - dab_tris[e].y)];
    if !in_reach(s.position) || !faces(e, s.position) {
        return;
    }
    let at = cell(s.texel);
    if at.x == NONE {
        return;
    }
    let f = strength(s.position, s.texel, e);
    if f > 0.0 && bitcast<u32>(f) == atomicLoad(&work[at.x + STRENGTH + at.y]) {
        atomicMax(&work[at.x + WINNER + at.y], NONE - i);
    }
}

fn texel_coord(texel: u32) -> vec2<i32> {
    return vec2<i32>(i32(texel % stroke.width), i32(texel / stroke.width));
}

// Port of image_deposit: what a projected image texel deposits into a channel.
fn image_deposit(t: vec4<f32>, channel: u32) -> vec4<f32> {
    var v = vec3<f32>(luminance(t.xyz));
    if is_color(channel) {
        v = t.xyz;
    } else if channel == CH_NORMAL {
        let n = t.xyz * 2.0 - vec3<f32>(1.0);
        let l = length(n);
        v = vec3<f32>(0.0, 0.0, 1.0);
        if l > 0.0 {
            v = n / l;
        }
    }
    return vec4<f32>(v, 1.0);
}

// Whether thread `i` of this dab won its texel (positional strokes).
fn owns(at: vec2<u32>, i: u32) -> bool {
    return atomicLoad(&work[at.x + WINNER + at.y]) == NONE - i;
}

@compute @workgroup_size(64, 1, 1)
fn cs_gather(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = thread_index(gid, groups);
    if i >= dab.total {
        return;
    }
    let s = samples[sample_index(i)];
    let at = cell(s.texel);
    if at.x == NONE || !owns(at, i) {
        return;
    }
    let f = bitcast<f32>(atomicLoad(&work[at.x + STRENGTH + at.y]));
    let p = texel_coord(s.texel);
    var uv = vec3<f32>(0.0);
    if (stroke.flags & UV_SPACE) != 0u {
        if any(dab.travel_view.xy != vec2<f32>(0.0)) {
            uv = surface_uv(point_view(s.position, s.texel).xy - dab.travel_view.xy);
        }
    } else if any(dab.travel.xyz != vec3<f32>(0.0)) {
        uv = surface_uv_at(s.position - dab.travel.xyz);
    }
    let amount = dab.travel.w * f * stroke.opacity * dab.travel_view.z;
    for (var c = 0u; c < stroke.channel_count; c = c + 1u) {
        let cur = shown(c, p, read_live(c, p));
        var out = cur;
        if uv.z > 0.0 {
            out = cur + (source_sample(c, true, uv.xy) - cur) * amount;
        }
        let w = pack(out);
        let g = at.x + GATHERED + (c * TILE_TEXELS + at.y) * 2u;
        atomicStore(&work[g], w.x);
        atomicStore(&work[g + 1u], w.y);
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_apply(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = thread_index(gid, groups);
    if i >= dab.total {
        return;
    }
    let e = dab_tri_of(i);
    let s = samples[dab_tris[e].x + (i - dab_tris[e].y)];
    let texel = s.texel;
    let at = cell(texel);
    if at.x == NONE {
        return;
    }
    var f = 0.0;
    if (stroke.flags & POSITIONAL) != 0u {
        if !owns(at, i) {
            return;
        }
        f = bitcast<f32>(atomicLoad(&work[at.x + STRENGTH + at.y]));
        atomicStore(&work[at.x + STRENGTH + at.y], 0u);
        atomicStore(&work[at.x + WINNER + at.y], 0u);
    } else {
        let bits = atomicExchange(&work[at.x + STRENGTH + at.y], 0u);
        if bits == 0u {
            return;
        }
        f = bitcast<f32>(bits);
    }
    let p = texel_coord(texel);
    if stroke.tool == TOOL_SMUDGE {
        for (var c = 0u; c < stroke.channel_count; c = c + 1u) {
            let g = at.x + GATHERED + (c * TILE_TEXELS + at.y) * 2u;
            let w = vec2<u32>(atomicLoad(&work[g]), atomicLoad(&work[g + 1u]));
            write_live(c, p, vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)));
        }
        return;
    }
    // (A texture mask limits by texel: it needs no surface point.)
    var cap = stroke.opacity * dab.travel_view.z;
    if (stroke.flags & (POSITIONAL | TEXTURE_MASK)) != 0u {
        cap = cap * limit(s.position, texel, e);
    }
    let m_old = bitcast<f32>(atomicLoad(&work[at.x + COVERAGE + at.y]));
    let a = dab.travel.w * f;
    let m = m_old + max(cap - m_old, 0.0) * a;

    // Clone and blur sources, found once for all channels.
    var clone_uv = vec3<f32>(0.0);
    if stroke.tool == TOOL_CLONE {
        let v = point_view(s.position, texel);
        if (stroke.flags & HAS_VIEW) == 0u || v.z == 0.0 {
            return;
        }
        clone_uv = surface_uv(v.xy + stroke.clone_offset.xy);
        if clone_uv.z == 0.0 {
            return;
        }
    }
    var blur_uv: array<vec3<f32>, 16>;
    var weight = 0.0;
    if stroke.tool == TOOL_BLUR {
        let radius = stroke.blur_radius * dab.center.w;
        for (var k = 0u; k < 16u; k = k + 1u) {
            let tap = stroke.taps[k];
            if (stroke.flags & UV_SPACE) != 0u {
                let v = point_view(s.position, texel);
                blur_uv[k] = surface_uv(v.xy + tap.xy * radius * stroke.misc.x);
            } else {
                let q = s.position + (dab.right.xyz * tap.x + dab.up.xyz * tap.y) * radius;
                blur_uv[k] = surface_uv_at(q);
            }
            if blur_uv[k].z > 0.0 {
                weight = weight + tap.z;
            }
        }
        if weight <= 0.0 {
            return;
        }
    }
    atomicStore(&work[at.x + COVERAGE + at.y], bitcast<u32>(m));

    var view = vec3<f32>(0.0);
    if (stroke.flags & HAS_VIEW) != 0u {
        view = point_view(s.position, texel);
    }
    for (var c = 0u; c < stroke.channel_count; c = c + 1u) {
        let orig = read_original(c, p);
        var d = vec4<f32>(0.0);
        switch stroke.tool {
            case TOOL_PAINT: {
                d = vec4<f32>(dab.values[c].xyz, 1.0);
                if dab.values[c].w != 0.0 {
                    // Over the stroke's paint so far, as far as this dab is strong.
                    let v = read_live(c, p) * (1.0 - a) + d * (m - (1.0 - a) * m_old)
                        + orig * ((1.0 - m) - (1.0 - a) * (1.0 - m_old));
                    write_live(c, p, v);
                    continue;
                }
                let img = stroke.projected[c];
                if img.channel != 0u {
                    let pr = projected_uv(img, s.position, view);
                    if pr.z > 0.0 {
                        let ch = img.channel - 1u;
                        let color = is_color(ch);
                        d = image_deposit(image_sample(img, pr.xy, color), ch);
                    }
                }
            }
            case TOOL_CLONE: {
                d = source_sample(c, false, clone_uv.xy);
            }
            case TOOL_BLUR: {
                var sum = vec4<f32>(0.0);
                for (var k = 0u; k < 16u; k = k + 1u) {
                    if blur_uv[k].z > 0.0 {
                        sum = sum + source_sample(c, false, blur_uv[k].xy) * stroke.taps[k].z;
                    }
                }
                d = sum / weight;
            }
            default: {}
        }
        write_live(c, p, d * m + orig * (1.0 - m));
    }
}

// Copies whole tiles, one (from, to) pair of `dab_tris` per workgroup row.
@compute @workgroup_size(64, 1, 1)
fn cs_copy(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = gid.y + gid.z * groups.y;
    if i >= arrayLength(&dab_tris) || gid.x >= TILE_TEXELS {
        return;
    }
    let pair = dab_tris[i];
    tiles[pair.y * TILE_TEXELS + gid.x] = tiles[pair.x * TILE_TEXELS + gid.x];
}
