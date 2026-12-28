// Layer-stack compositor: evaluates a Texture Set's whole layer stack for every texel of a
// rectangle in one dispatch, writing the viewport material maps directly.
//
// The CPU reference is `crates/compositor` (SetEvaluator::composite_rect_channels); this shader
// must agree with it (crates/gpu_compositor/tests). The stack is compiled on the CPU into a flat
// program of ops (see `crates/gpu_compositor/src/program.rs`), so the shader holds no document
// model of its own. Lines that begin with `// GRAPHS:` count only in the variants for programs with
// procedural graphs, which have graph.wgsl after this text.
//
// Per texel and channel (straight, linear values):
//   out = below + (blend(below, src) - below) * coverage * opacity * mask
// Groups are pass-through: PUSH saves the running result, POP fades between the saved result and
// the group's output by the group's opacity and mask. Masks run their effect ops into the mask
// register `m` before the layer (or POP) that uses them. Generators are evaluated inline from the
// texel's surface attributes, so they need no cache and update instantly.

// ---- Channels (order of `cadmium_material::Channel::ALL`) ------------------------------------
const CH_BASE: u32 = 0u;
const CH_METALLIC: u32 = 1u;
const CH_ROUGHNESS: u32 = 2u;
const CH_NORMAL: u32 = 3u;
const CH_HEIGHT: u32 = 4u;
const CH_AO: u32 = 5u;
const CH_OPACITY: u32 = 6u;
const CH_EMISSIVE: u32 = 7u;
// The rest of OpenPBR's: only the shader made for Texture Sets that have some works them out.
const CH_SPECULAR: u32 = 8u;
const CH_SPECULAR_COLOR: u32 = 9u;
const CH_ANISOTROPY: u32 = 10u;
const CH_ANISOTROPY_ANGLE: u32 = 11u;
const CH_COAT: u32 = 12u;
const CH_COAT_COLOR: u32 = 13u;
const CH_COAT_ROUGHNESS: u32 = 14u;
const CH_FUZZ: u32 = 15u;
const CH_FUZZ_COLOR: u32 = 16u;
const CH_FUZZ_ROUGHNESS: u32 = 17u;
const CH_SUBSURFACE: u32 = 18u;
const CH_SUBSURFACE_COLOR: u32 = 19u;
const CH_TRANSMISSION: u32 = 20u;
const CH_TRANSMISSION_COLOR: u32 = 21u;
const CH_FILM: u32 = 22u;
const CH_FILM_THICKNESS: u32 = 23u;
// The project's own: four values, then four colours.
const CH_CUSTOM: u32 = 24u;
// How many this shader works out: the first 8 (replaced by 24 in that other one).
const CHANNELS: u32 = 8u;
// Those that hold colours, a bit each.
const COLORS: u32 = 0xf0292281u;

fn is_color(channel: u32) -> bool {
    return ((COLORS >> channel) & 1u) != 0u;
}

// ---- Op codes -----------------------------------------------------------------------------------
const OP_LAYER: u32 = 1u;          // a: has_mask; b: a guide layer; v.x: opacity
const OP_FILL: u32 = 2u;           // a: channel; b: blend mode; v: value
const OP_RASTER: u32 = 3u;         // a: channel; b: blend mode; c: raster slice
const OP_PUSH: u32 = 4u;
const OP_POP: u32 = 5u;            // a: has_mask; w, x: opacity in each channel
const OP_MASK_BEGIN: u32 = 6u;     // v.x: base value
const OP_MASK_FILL: u32 = 7u;      // b: mask blend; v.x: value; v.y: opacity
const OP_MASK_PAINT: u32 = 8u;     // b: mask blend; c: raster slice; v.y: opacity
const OP_MASK_LEVELS: u32 = 9u;    // v: (low, high, gamma, opacity)
const OP_MASK_GENERATOR: u32 = 10u;// a: generator kind; b: mask blend; c: permutation offset
const OP_MASK_END: u32 = 11u;      // a: invert
const OP_ATTRIBUTE: u32 = 12u;     // a: 0 ao, 1 curvature, 2 thickness (preview only)
const OP_MASK_CURVE: u32 = 13u;    // v, w.x: curve points; w.y: opacity
const OP_MASK_BLUR: u32 = 14u;     // v.x: radius (fraction of width); v.y: opacity
const OP_MASK_WARP: u32 = 15u;     // v: (intensity, scale, opacity, -); c: permutation offset
const OP_MASK_ANCHOR: u32 = 16u;   // a: channel; b: mask blend; c: raster slice; v.y: opacity
const OP_FILTER_DATA: u32 = 17u;   // v, w, x: a gradient map's first three stops
// a: channel; b: blend mode; c: kind | (field + 1) << 8; v, w: parameters
const OP_FILTER: u32 = 20u;
const OP_CAPTURE: u32 = 21u;       // a: channel; c: slot (the stack's result, as an anchor value)
// a: capture field + 1 (0: none); b: mask blend; c: capture slot; v.y: opacity
const OP_MASK_STACK: u32 = 22u;
// Where the pictures after it are read (PreparedPlacement): a: projection | repeat << 8; b, c:
// `extra` (floats); v: turn; w: centre, scale; x: cos, sin, offset
const OP_PLACE: u32 = 23u;
// a: channel; b: blend mode; c: first word; v: low, width; w: high, height; x: (aspect, format,
// texels across a repeat, -)
const OP_TEXTURE: u32 = 24u;
// a: format; b: mask blend; c: first word; v: (low, high, opacity, aspect); w: (width, height,
// texels across a repeat, -)
const OP_MASK_TEXTURE: u32 = 25u;

// The mask times whether the layer is on the texel's part of the model; c: where the parts it is on
// are in `perms`, a bit each (bit 0: off the surface).
const OP_MASK_PARTS: u32 = 26u;
// From here on, how far each texel is covered is counted (the accumulators' w).
const OP_COVER: u32 = 27u;
// The opacities of the next OP_POP in the channels after the first 8; a: the first of these vec4s
// (v, w, x) that it gives.
const OP_FADE: u32 = 28u;
// Ends a layer where the weights of tiled materials are worked out (cs_weights). a: the material the
// layer is + 1, or 0; b: 1: it is a group, faded between what was before it and after
const OP_WEIGH: u32 = 35u;
// 29 to 32: graphs, see graph.wgsl.
// A channel a graph gives. a: channel; b: blend mode; c: place among what the graph gave; v.x: the
// place of its mask + 1, or 0.
const OP_GRAPH_LAY: u32 = 33u;
// a: place among what the graph gave; b: mask blend; v.y: opacity
const OP_MASK_GRAPH: u32 = 34u;

const GEN_EDGE_WEAR: u32 = 0u;
const GEN_DIRT: u32 = 1u;
const GEN_DIRECTIONAL: u32 = 2u;
const GEN_GRADIENT: u32 = 3u;
const GEN_NOISE: u32 = 4u;
const GEN_COLOR_SELECTION: u32 = 5u;
const GEN_CELLULAR: u32 = 6u;
const GEN_SCRATCHES: u32 = 7u;
const GEN_MESH_MAP: u32 = 8u;

// Port of cadmium_document::BLUR_OFFSETS.
const BLUR_OFFSETS = array<vec2<f32>, 12>(
    vec2<f32>(0.2041, 0.0), vec2<f32>(-0.2607, 0.2388), vec2<f32>(0.0399, -0.4547),
    vec2<f32>(0.3286, 0.4286), vec2<f32>(-0.6030, -0.1067), vec2<f32>(0.5712, -0.3634),
    vec2<f32>(-0.1911, 0.7107), vec2<f32>(-0.3644, -0.7016), vec2<f32>(0.7906, 0.2887),
    vec2<f32>(-0.8224, 0.3395), vec2<f32>(0.3965, -0.8472), vec2<f32>(0.2930, 0.9341));

const MAX_DEPTH: u32 = 16u;
const MAX_CAPTURES: u32 = 32u;
const MAX_FIELDS: u32 = 16u;
const TAU: f32 = 6.283185307179586;

struct Params {
    origin: vec2<u32>,
    size: vec2<u32>,
    op_count: u32,
    // Previews and thumbnails: output pixel o shows texel o * stride + stride / 2.
    stride: u32,
    // cs_export: the channel to write.
    channel: u32,
    // Height scale when height shades the normal channel, else 0 (see cs_normal).
    height_scale: f32,
    // xyz: bounds min; w: model size (bounding-box diagonal).
    bounds_min: vec4<f32>,
    // 1: shaded normals are blended onto the baked normal map (binding 12).
    baked_normal: u32,
    // Paint tiles across the texture, and per raster slice (page-table row length).
    tiles_x: u32,
    tiles_per_slice: u32,
    // Texels across one UDIM tile (the texture width without UDIMs).
    tile_side: u32,
    // The box attr_a's positions are 16-bit fractions of (xyz).
    pos_lo: vec4<f32>,
    pos_hi: vec4<f32>,
    // Field passes: the field computed, and the scratch area its blur passes use.
    field: u32,
    scratch: u32,
    // 1: UV island ids are bound (binding 18): filters and mask blurs read a texel's island...
    islands_on: u32,
    // ...and, 1: with the islands' aprons bound (bindings 19 and 20), on across its seams.
    aprons_on: u32,
    // Field input and reduce passes: the lattice computed (its first vec4 in `fields`, its
    // texels per cell; its first cell and its cells along each axis)...
    lvl: vec4<u32>,
    lvl_cells: vec4<i32>,
    // ...and, for cs_field_reduce, the lattice it is averaged from, likewise.
    src: vec4<u32>,
    src_cells: vec4<i32>,
    // The kind of guide layer drawn (1: the quick mask, 2: the bake's skew map, while it is
    // painted); 0: none, as in everything but the viewport's maps.
    guides: u32,
    // 1: the surface's tangents are bound (binding 21).
    tangents_on: u32,
    // cs_export: 1: the running values as they are, with how far they cover the texel in w.
    raw: u32,
    // cs_composite: the layer of `out_extras` for each of the maps of `extra_map`, or NO_LAYER.
    extras: array<vec4<u32>, 3>,
};

struct Op {
    code: u32,
    a: u32,
    b: u32,
    c: u32,
    v: vec4<f32>,
    w: vec4<f32>,
    x: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> ops: array<Op>;
@group(0) @binding(2) var<storage, read> perms: array<u32>;
// Paint tiles (TILE^2 texels of four half floats: premultiplied value * coverage, coverage),
// found through the page table `pages` (binding 14). One slice per (raster, channel).
@group(0) @binding(3) var<storage, read> tiles: array<vec2<u32>>;
// xyz: world position; w: thickness, or -1 where the texel is not on the surface.
@group(0) @binding(4) var attr_a: texture_2d<u32>;
// xy: octahedral normal; z: ambient occlusion; w: curvature.
@group(0) @binding(5) var attr_b: texture_2d<f32>;
@group(0) @binding(6) var out_base: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(7) var out_orm: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(8) var out_normal: texture_storage_2d<rgba8unorm, write>;
// Float results for export and sampling (finished channel values).
@group(0) @binding(9) var<storage, read_write> floats: array<vec4<f32>>;
// The finished height of every texel, written by cs_composite (a persistent cache)...
@group(0) @binding(10) var out_height: texture_storage_2d<r32float, write>;
// ...and read back by the passes that shade normals with it.
@group(0) @binding(11) var heights: texture_2d<f32>;
// The baked tangent-space normal map, octahedral 16:16 (cadmium_baking::oct_encode16).
@group(0) @binding(12) var baked_normals: texture_2d<u32>;
// rgb: the baked ID colour (sRGB-encoded).
@group(0) @binding(13) var attr_c: texture_2d<f32>;
// Page table: slice * tiles_per_slice + tile -> tile in `tiles`, or NO_TILE (unpainted).
@group(0) @binding(14) var<storage, read> pages: array<u32>;
// Two per UDIM tile: its texel rectangle (x, y, width, height), and its place in UV space
// (columns right, rows up); one tile, empty, without UDIMs.
@group(0) @binding(15) var<storage, read> cells: array<vec4<u32>>;
// Field values (see program.rs and the field passes below).
@group(0) @binding(16) var<storage, read_write> fields: array<vec4<f32>>;
struct FieldTable {
    d: array<vec4<u32>, 64>,
};
// Four words per field (FieldDesc).
@group(0) @binding(17) var<uniform> ftable: FieldTable;
// UV island of every texel (0 off the surface).
@group(0) @binding(18) var islands: texture_2d<u32>;
// The islands' aprons (cadmium_compositor::seams): 1 + the seam edge whose apron a texel is in,
// or 0. A texel in an apron stands for the texel across that edge.
@group(0) @binding(19) var aprons: texture_2d<u32>;
// Three vec4s per seam edge (SeamEdge::packed): the rows of the map across; its shift, the
// island the edge borders and the island across; the edge's ends (texels).
@group(0) @binding(20) var<storage, read> seams: array<vec4<f32>>;
// The surface's tangent at every texel (cadmium_baking::encode_tangent).
@group(0) @binding(21) var tangents: texture_2d<u32>;
// The sRGB table (256 floats), then pictures, a word per texel (cadmium_painting::TexelFormat).
@group(0) @binding(22) var<storage, read> pictures: array<u32>;
// The part of the model every texel is on, counted from 1 (0 off the surface), while a layer is
// limited to some (cadmium_compositor::PartMap).
@group(0) @binding(23) var parts: texture_2d<u32>;
// The viewport's maps of what the first three do not hold, a layer each.
@group(0) @binding(24) var out_extras: texture_storage_2d_array<rgba8unorm, write>;

// The program's registers (see run_program).
var<private> acc: array<vec4<f32>, CHANNELS>;
// OP_FADE's opacities, four channels each, from the ninth on.
var<private> fades: array<vec4<f32>, 6>;
var<private> caps: array<f32, MAX_CAPTURES>;
// A gradient map's first stops (OP_FILTER_DATA).
var<private> fdata: array<vec4<f32>, 3>;
// The texel being run, and the mask register when the program ends (previews).
var<private> here: vec2<i32>;
var<private> mreg: f32;
// True while the program (or a mask) is evaluated for a texel across a seam, where there are no
// fields: filters that read around a texel are left out and stack anchors are not known (the
// "plain" stack of the CPU reference).
var<private> remote: bool;
// Ops still to be passed over: those of a graph where it does not reach.
var<private> g_skip: u32;

// Texels along the longer side of the tile texel p is in (blur and warp sizes are fractions of it).
fn tile_side_at(p: vec2<i32>) -> f32 {
    let q = vec2<u32>(max(p, vec2<i32>(0)));
    for (var i = 0u; i < arrayLength(&cells); i = i + 2u) {
        let c = cells[i];
        if q.x >= c.x && q.x < c.x + c.z && q.y >= c.y && q.y < c.y + c.w {
            return f32(max(c.z, c.w));
        }
    }
    return f32(params.tile_side);
}

// The rectangle (x, y, width, height) of the UDIM tile texel p is on, or the whole texture.
fn tile_at(p: vec2<i32>) -> vec4<i32> {
    let q = vec2<u32>(max(p, vec2<i32>(0)));
    for (var i = 0u; i < arrayLength(&cells); i = i + 2u) {
        let c = cells[i];
        if q.x >= c.x && q.x < c.x + c.z && q.y >= c.y && q.y < c.y + c.w {
            return vec4<i32>(c);
        }
    }
    return vec4<i32>(vec2<i32>(0), vec2<i32>(textureDimensions(attr_a)));
}

// The UV of texel p's centre: v up, whole numbers counting UDIM tiles.
fn uv_at(p: vec2<i32>) -> vec2<f32> {
    let q = vec2<u32>(max(p, vec2<i32>(0)));
    var cell = vec4<u32>(vec2<u32>(0u), textureDimensions(attr_a));
    var tile = vec2<u32>(0u);
    for (var i = 0u; i < arrayLength(&cells); i = i + 2u) {
        let c = cells[i];
        if q.x >= c.x && q.x < c.x + c.z && q.y >= c.y && q.y < c.y + c.w {
            cell = c;
            tile = cells[i + 1u].xy;
            break;
        }
    }
    let in_cell = (vec2<f32>(q - cell.xy) + vec2<f32>(0.5)) / vec2<f32>(cell.zw);
    return vec2<f32>(tile) + vec2<f32>(in_cell.x, 1.0 - in_cell.y);
}

const TILE: u32 = 64u;
const NO_TILE: u32 = 0xffffffffu;

// Texel p of raster slice `slice` (transparent where nothing was painted).
fn raster_load(slice: u32, p: vec2<i32>) -> vec4<f32> {
    let q = vec2<u32>(max(p, vec2<i32>(0)));
    let tx = q.x / TILE;
    let ty = q.y / TILE;
    if tx >= params.tiles_x || ty * params.tiles_x >= params.tiles_per_slice {
        return vec4<f32>(0.0);
    }
    let t = pages[slice * params.tiles_per_slice + ty * params.tiles_x + tx];
    if t == NO_TILE {
        return vec4<f32>(0.0);
    }
    let w = tiles[t * TILE * TILE + (q.y % TILE) * TILE + q.x % TILE];
    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}

// ---- Surface ------------------------------------------------------------------------------------

struct Surface {
    valid: bool,
    position: vec3<f32>,
    normal: vec3<f32>,
    ao: f32,
    curvature: f32,
    thickness: f32,
    id: vec3<f32>,
};

fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn surface_at(p: vec2<i32>) -> Surface {
    let a = textureLoad(attr_a, p, 0).xy;
    let b = textureLoad(attr_b, p, 0);
    var s: Surface;
    s.valid = (a.y >> 31u) != 0u;
    // Port of cadmium_baking::decode_position.
    let q = vec3<f32>(f32(a.x & 0xffffu), f32(a.x >> 16u), f32(a.y & 0xffffu)) / 65535.0;
    s.position = params.pos_lo.xyz + q * (params.pos_hi.xyz - params.pos_lo.xyz);
    s.normal = oct_decode(b.xy);
    s.ao = b.z;
    s.curvature = b.w;
    s.thickness = f32((a.y >> 16u) & 0x7fffu) / 32767.0;
    s.id = textureLoad(attr_c, p, 0).xyz;
    return s;
}

// ---- Pictures (port of cadmium_painting::texture) --------------------------------------------

const PROJECT_UV: u32 = 0u;
const PROJECT_TRIPLANAR: u32 = 1u;
const PROJECT_PLANAR: u32 = 2u;
const PROJECT_CYLINDRICAL: u32 = 3u;

const REPEAT_TILE: u32 = 0u;
const REPEAT_MIRROR: u32 = 1u;

const FORMAT_COLOR: u32 = 0u;
const FORMAT_SCALAR: u32 = 2u;
// Added to a format: its colours are normals.
const FORMAT_NORMALS: u32 = 4u;

// Where the pictures are read, as the last OP_PLACE found it (TextureCoords): the place on up
// to three planes, the share of each, how far the projection covers the texel, and per plane the
// picture's right (xy) and up (zw) in the surface's tangent space.
var<private> pic_at: array<vec2<f32>, 3>;
var<private> pic_share: vec3<f32>;
var<private> pic_cover: f32;
var<private> pic_axes: array<vec4<f32>, 3>;
var<private> pic_repeat: u32;
var<private> pic_offset: vec2<f32>;

fn turn(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

// The surface's tangent at texel p; w: the side the bitangent is on.
fn tangent_at(p: vec2<i32>) -> vec4<f32> {
    if params.tangents_on == 0u {
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }
    let e = textureLoad(tangents, p, 0).x;
    let x = f32(e & 0xffu) / 127.0 - 1.0;
    let y = f32((e >> 8u) & 0x7fu) / 63.0 - 1.0;
    return vec4<f32>(oct_decode(vec2<f32>(x, y)), select(1.0, -1.0, (e >> 15u) != 0u));
}

fn ramp(v: f32, edge: f32, width: f32) -> f32 {
    return clamp((v - edge) / width + 0.5, 0.0, 1.0);
}

// Plane k: `at` on it, and its right and up in tangent space, as the turned picture has them.
fn pic_plane(op: Op, k: u32, at: vec2<f32>, right: vec2<f32>, up: vec2<f32>) {
    let c = op.x.x;
    let s = op.x.y;
    pic_at[k] = vec2<f32>(c * at.x + s * at.y, c * at.y - s * at.x) * op.w.w;
    pic_axes[k] = vec4<f32>(right * c + up * s, up * c - right * s);
}

// Port of PreparedPlacement::coords for texel p, whose surface is s.
fn place(op: Op, p: vec2<i32>, s: Surface) {
    let projection = op.a & 0xffu;
    pic_repeat = op.a >> 8u;
    pic_offset = op.x.zw;
    pic_share = vec3<f32>(1.0, 0.0, 0.0);
    pic_cover = 1.0;
    if projection == PROJECT_UV {
        let at = (uv_at(p) - op.w.xy) * vec2<f32>(1.0, bitcast<f32>(op.b));
        pic_plane(op, 0u, at, vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0));
        return;
    }
    if !s.valid {
        pic_cover = 0.0;
        return;
    }
    let back = vec4<f32>(-op.v.xyz, op.v.w);
    let q = turn(back, s.position - op.w.xyz);
    let n = turn(back, s.normal);
    let given = tangent_at(p);
    var t = given.xyz - s.normal * dot(s.normal, given.xyz);
    if dot(t, t) < 1e-12 {
        t = cross(s.normal, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(s.normal.x) > 0.7));
    }
    t = normalize(t);
    let b = turn(back, cross(s.normal, t) * given.w);
    t = turn(back, t);
    let extra = vec2<f32>(bitcast<f32>(op.b), bitcast<f32>(op.c));
    switch projection {
        case PROJECT_TRIPLANAR: {
            let side = select(vec3<f32>(1.0), vec3<f32>(-1.0), n < vec3<f32>(0.0));
            // (A direction's place in tangent space is its share of t and b.)
            let x = vec2<f32>(t.x, b.x);
            let y = vec2<f32>(t.y, b.y);
            let z = vec2<f32>(t.z, b.z);
            pic_plane(op, 0u, vec2<f32>(-side.x * q.z, q.y), -z * side.x, y);
            pic_plane(op, 1u, vec2<f32>(q.x, -side.y * q.z), x, -z * side.y);
            pic_plane(op, 2u, vec2<f32>(side.z * q.x, q.y), x * side.z, y);
            var w = pow(abs(n), vec3<f32>(extra.x));
            let strongest = max(w.x, max(w.y, w.z));
            w = select(w, vec3<f32>(0.0), w < vec3<f32>(0.004 * strongest));
            pic_share = w / max(w.x + w.y + w.z, 1e-20);
        }
        case PROJECT_PLANAR: {
            pic_plane(op, 0u, q.xy, vec2<f32>(t.x, b.x), vec2<f32>(t.y, b.y));
            if extra.x > -1.5 {
                pic_cover = pic_cover * ramp(n.z, extra.x, 0.05);
            }
            if extra.y > 0.0 {
                pic_cover = pic_cover * ramp(-abs(q.z), -0.5 * extra.y, 0.05 * extra.y);
            }
        }
        default: {
            let around = atan2(q.x, q.z);
            let sn = sin(around);
            let cs = cos(around);
            let right = vec3<f32>(cs, 0.0, -sn);
            var at = vec2<f32>(around * extra.x, q.y);
            var up = vec3<f32>(0.0, 1.0, 0.0);
            if projection != PROJECT_CYLINDRICAL {
                let h = clamp(q.y / max(length(q), 1e-12), -1.0, 1.0);
                at = vec2<f32>(around, asin(h));
                up = vec3<f32>(-h * sn, sqrt(max(1.0 - h * h, 0.0)), -h * cs);
            }
            pic_plane(op, 0u, at, vec2<f32>(dot(right, t), dot(right, b)),
                vec2<f32>(dot(up, t), dot(up, b)));
        }
    }
}

struct Picture {
    first: u32,
    width: i32,
    height: i32,
    format: u32,
    aspect: f32,
    texels: f32,
};

fn pic_texel(pic: Picture, x: i32, y: i32) -> vec4<f32> {
    let w = pictures[pic.first + u32(y * pic.width + x)];
    let c = vec3<u32>(w & 0xffu, (w >> 8u) & 0xffu, (w >> 16u) & 0xffu);
    let kind = pic.format & 3u;
    if kind == FORMAT_SCALAR {
        return vec4<f32>(vec3<f32>(f32(w & 0xffffu) / 65535.0), f32(c.z) / 255.0);
    }
    let a = f32(w >> 24u) / 255.0;
    if kind == FORMAT_COLOR {
        return vec4<f32>(bitcast<f32>(pictures[c.x]), bitcast<f32>(pictures[c.y]),
            bitcast<f32>(pictures[c.z]), a);
    }
    return vec4<f32>(vec3<f32>(c) / 255.0, a);
}

fn pic_index(i: i32, n: i32) -> i32 {
    if pic_repeat == REPEAT_TILE {
        return ((i % n) + n) % n;
    }
    return clamp(i, 0, n - 1);
}

// Port of PreparedTexture::value: the value (xyz) of a picture where OP_PLACE found it, and how
// far it covers the texel (w).
fn picture_value(pic: Picture, low: vec3<f32>, high: vec3<f32>) -> vec4<f32> {
    let normals = pic.format >= FORMAT_NORMALS;
    let size = vec2<f32>(f32(pic.width), f32(pic.height));
    var sum = vec3<f32>(0.0);
    var slope = vec2<f32>(0.0);
    var total = 0.0;
    for (var k = 0u; k < 3u; k = k + 1u) {
        let share = pic_share[k];
        if share <= 0.0 {
            continue;
        }
        // In repeats, v up, from the picture's lower left corner.
        var s = vec2<f32>(pic_at[k].x, pic_at[k].y * pic.aspect) + pic_offset;
        var flip = vec2<f32>(1.0);
        var cover = share;
        if pic_repeat == REPEAT_TILE {
            s = s - floor(s);
        } else if pic_repeat == REPEAT_MIRROR {
            s = s - floor(s * 0.5) * 2.0;
            flip = select(vec2<f32>(1.0), vec2<f32>(-1.0), s > vec2<f32>(1.0));
            s = select(s, vec2<f32>(2.0) - s, s > vec2<f32>(1.0));
        } else {
            let across = vec2<f32>(pic.texels, pic.texels / pic.aspect);
            let edge = clamp(min(s, vec2<f32>(1.0) - s) * across + vec2<f32>(0.5),
                vec2<f32>(0.0), vec2<f32>(1.0));
            cover = cover * edge.x * edge.y;
            if cover <= 0.0 {
                continue;
            }
        }
        let at = vec2<f32>(s.x * size.x - 0.5, (1.0 - s.y) * size.y - 0.5);
        let f = floor(at);
        let r = at - f;
        let i = vec2<i32>(f);
        let x0 = pic_index(i.x, pic.width);
        let x1 = pic_index(i.x + 1, pic.width);
        let y0 = pic_index(i.y, pic.height);
        let y1 = pic_index(i.y + 1, pic.height);
        let top = mix(pic_texel(pic, x0, y0), pic_texel(pic, x1, y0), r.x);
        let bottom = mix(pic_texel(pic, x0, y1), pic_texel(pic, x1, y1), r.x);
        let v = mix(top, bottom, r.y);
        cover = cover * v.w;
        if normals {
            let n = (v.xyz * 2.0 - vec3<f32>(1.0)) * high;
            let steep = n.xy * flip / max(n.z, 0.05);
            slope = slope + (pic_axes[k].xy * steep.x + pic_axes[k].zw * steep.y) * cover;
        } else {
            sum = sum + (low + (high - low) * v.xyz) * cover;
        }
        total = total + cover;
    }
    if total <= 1e-6 {
        return vec4<f32>(0.0);
    }
    if normals {
        return vec4<f32>(normalize(vec3<f32>(slope / total, 1.0)), total * pic_cover);
    }
    return vec4<f32>(sum / total, total * pic_cover);
}

// The picture of an OP_TEXTURE.
fn layer_picture(op: Op) -> vec4<f32> {
    let pic = Picture(op.c, i32(op.v.w), i32(op.w.w), u32(op.x.y), op.x.x, op.x.z);
    return picture_value(pic, op.v.xyz, op.w.xyz);
}

// ---- Noise (port of cadmium_procedural::noise::Perlin) ---------------------------------------

fn perm(base: u32, i: i32) -> i32 {
    return i32(perms[base + u32(i)]);
}

fn grad(hash: i32, x: f32, y: f32, z: f32) -> f32 {
    let h = hash & 15;
    let a = select(y, x, h < 8);
    var b = z;
    if h < 4 {
        b = y;
    } else if h == 12 || h == 14 {
        b = x;
    }
    return select(-a, a, (h & 1) == 0) + select(-b, b, (h & 2) == 0);
}

fn fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn lerp1(t: f32, a: f32, b: f32) -> f32 {
    return a + t * (b - a);
}

fn noise3(base: u32, p: vec3<f32>) -> f32 {
    let fl = floor(p);
    let xi = i32(fl.x) & 255;
    let yi = i32(fl.y) & 255;
    let zi = i32(fl.z) & 255;
    let f = p - fl;
    let u = fade(f.x);
    let v = fade(f.y);
    let w = fade(f.z);
    let x = f.x;
    let y = f.y;
    let z = f.z;
    let a = perm(base, xi) + yi;
    let b = perm(base, xi + 1) + yi;
    let aa = perm(base, a) + zi;
    let ab = perm(base, a + 1) + zi;
    let ba = perm(base, b) + zi;
    let bb = perm(base, b + 1) + zi;
    return lerp1(w,
        lerp1(v,
            lerp1(u, grad(perm(base, aa), x, y, z), grad(perm(base, ba), x - 1.0, y, z)),
            lerp1(u, grad(perm(base, ab), x, y - 1.0, z), grad(perm(base, bb), x - 1.0, y - 1.0, z))),
        lerp1(v,
            lerp1(u, grad(perm(base, aa + 1), x, y, z - 1.0), grad(perm(base, ba + 1), x - 1.0, y, z - 1.0)),
            lerp1(u, grad(perm(base, ab + 1), x, y - 1.0, z - 1.0), grad(perm(base, bb + 1), x - 1.0, y - 1.0, z - 1.0))));
}

const STYLE_SMOOTH: u32 = 0u;
const STYLE_TURBULENT: u32 = 1u;
const STYLE_RIDGED: u32 = 2u;

// Ports of Perlin's fbm, turbulence and ridged: octaves of noise, as they are, without their
// sign, or as ridges. (One function: every call of noise3 in the text is a copy to compile.)
fn octave_noise(base: u32, p: vec3<f32>, octaves: u32, gain: f32, style: u32) -> f32 {
    var sum = 0.0;
    var amp = 1.0;
    var norm = 0.0;
    var freq = 1.0;
    let n = clamp(octaves, 1u, 8u);
    for (var o = 0u; o < n; o = o + 1u) {
        var v = noise3(base, p * freq + vec3<f32>(f32(o) * 17.13));
        if style == STYLE_TURBULENT {
            v = abs(v);
        } else if style == STYLE_RIDGED {
            let r = 1.0 - abs(v);
            v = r * r;
        }
        sum = sum + amp * v;
        norm = norm + amp;
        amp = amp * gain;
        freq = freq * 2.0;
    }
    var v = sum / norm;
    if style == STYLE_SMOOTH {
        v = v * 0.75 + 0.5;
    } else if style == STYLE_TURBULENT {
        v = v * 1.6;
    }
    return clamp(v, 0.0, 1.0);
}

fn fbm(base: u32, p: vec3<f32>, octaves: u32, gain: f32) -> f32 {
    return octave_noise(base, p, octaves, gain, STYLE_SMOOTH);
}

// Port of Perlin::cellular: (nearest distance, second distance, nearest cell's value).
fn cellular(base: u32, p: vec3<f32>, jitter: f32) -> vec3<f32> {
    let fl = floor(p);
    let c = vec3<i32>(i32(fl.x), i32(fl.y), i32(fl.z));
    let j = clamp(jitter, 0.0, 1.0);
    var d1 = 3.0e38;
    var d2 = 3.0e38;
    var value = 0.0;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let x = c.x + dx;
                let y = c.y + dy;
                let z = c.z + dz;
                let a = perm(base, perm(base, perm(base, x & 255) + (y & 255)) + (z & 255));
                let h = vec4<f32>(f32(a), f32(perm(base, a + 1)), f32(perm(base, a + 2)), f32(perm(base, a + 3)));
                let offset = (h.xyz / 255.0 - vec3<f32>(0.5)) * j;
                let point = vec3<f32>(f32(x), f32(y), f32(z)) + vec3<f32>(0.5) + offset;
                let d = length(point - p);
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                    value = h.w / 255.0;
                } else if d < d2 {
                    d2 = d;
                }
            }
        }
    }
    return vec3<f32>(d1, d2, value);
}

// ---- Generators (port of cadmium_procedural::Prepared::evaluate) -----------------------------

fn threshold(x: f32, level: f32, contrast: f32) -> f32 {
    let center = 1.0 - clamp(level, 0.0, 1.0);
    let half = 0.5 * (1.0 - clamp(contrast, 0.0, 1.0)) + 0.01;
    return smoothstep(center - half, center + half, x);
}

fn breakup(base: u32, amount: f32, scale: f32, p: vec3<f32>) -> f32 {
    if amount <= 0.0 {
        return 0.0;
    }
    let s = max(scale * params.bounds_min.w, 1e-6);
    return (fbm(base, p / s, 4u, 0.55) - 0.5) * 2.0 * amount;
}

fn generator(op: Op, s: Surface) -> f32 {
    if !s.valid {
        return 0.0;
    }
    let base = op.c;
    var v = 0.0;
    // (The first four break their edges up with noise: v.z, its amount, and v.w, its scale.)
    var rough = 0.0;
    if op.a <= GEN_GRADIENT {
        rough = breakup(base, op.v.z, op.v.w, s.position);
    }
    switch op.a {
        case GEN_EDGE_WEAR: { // Edge wear: v = (level, contrast, amount, scale)
            let convex = clamp((s.curvature - 0.5) * 2.0, 0.0, 1.0);
            v = threshold(convex + rough * 0.5, op.v.x, op.v.y);
        }
        case GEN_DIRT: { // Dirt: v = (level, contrast, amount, scale); w.x = cavity weight
            let concave = clamp((0.5 - s.curvature) * 2.0, 0.0, 1.0);
            let occluded = clamp((1.0 - s.ao) * 2.0, 0.0, 1.0);
            let cw = clamp(op.w.x, 0.0, 1.0);
            let d = occluded * (1.0 - cw) + concave * cw;
            v = threshold(d + rough * 0.5, op.v.x, op.v.y);
        }
        case GEN_DIRECTIONAL: { // Directional: v = (level, contrast, amount, scale); w.xyz = unit direction
            let facing = dot(s.normal, op.w.xyz) * 0.5 + 0.5;
            v = threshold(facing + rough * 0.5, op.v.x, op.v.y);
        }
        case GEN_GRADIENT: { // Gradient: v = (start, end, amount, scale); w.xyz = direction; x.xy = (lo, hi)
            let t = (dot(s.position, op.w.xyz) - op.x.x) / max(op.x.y - op.x.x, 1e-6)
                + rough * 0.25;
            let a = min(op.v.x, op.v.y - 1e-3);
            v = 1.0 - smoothstep(a, op.v.y, t);
        }
        case GEN_COLOR_SELECTION: { // v, w, x .xyz: colours; v.w: tolerance; w.w: softness; c: count
            var d = 3.0e38;
            for (var k = 0u; k < op.c; k = k + 1u) {
                var c = op.v.xyz;
                if k == 1u {
                    c = op.w.xyz;
                } else if k == 2u {
                    c = op.x.xyz;
                }
                let e = abs(s.id - c);
                d = min(d, max(max(e.x, e.y), e.z));
            }
            let tol = max(op.v.w, 0.0);
            if d <= tol {
                v = 1.0;
            } else if op.w.w <= 1e-6 {
                v = 0.0;
            } else {
                v = 1.0 - smoothstep(tol, tol + op.w.w, d);
            }
        }
        case GEN_CELLULAR: { // v = (level, contrast, scale, jitter); w.x: mode
            let sc = max(op.v.z * params.bounds_min.w, 1e-6);
            let cell = cellular(base, s.position / sc, op.v.w);
            var x = cell.z;
            if op.w.x > 1.5 {
                x = 1.0 - clamp(cell.x * 1.5, 0.0, 1.0);
            } else if op.w.x > 0.5 {
                x = 1.0 - clamp((cell.y - cell.x) * 2.0, 0.0, 1.0);
            }
            v = threshold(x, op.v.x, op.v.y);
        }
        case GEN_SCRATCHES: { // v = (density, width, scale, length); w.xyz: unit direction
            let sc = max(op.v.z * params.bounds_min.w, 1e-6);
            let p = s.position;
            let along = dot(p, op.w.xyz);
            let q = p + op.w.xyz * (along * (1.0 / max(op.v.w, 1.0) - 1.0));
            let n = abs(noise3(base, q / sc));
            let width = clamp(op.v.y, 0.0, 1.0) * 0.25 + 0.002;
            let line = 1.0 - smoothstep(0.0, width, n);
            let patches = threshold(fbm(base, p / (sc * 3.0) + vec3<f32>(17.0), 3u, 0.5), op.v.x, 0.5);
            v = line * patches;
        }
        case GEN_MESH_MAP: { // v = (level, contrast, invert, map)
            var x = s.ao;
            if op.v.w > 1.5 {
                x = s.thickness;
            } else if op.v.w > 0.5 {
                x = s.curvature;
            }
            if op.v.z > 0.5 {
                x = 1.0 - x;
            }
            v = threshold(x, op.v.x, op.v.y);
        }
        default: { // Noise: v = (level, contrast, scale, octaves); w.x: style
            let sc = max(op.v.z * params.bounds_min.w, 1e-6);
            let q = s.position / sc;
            let n = octave_noise(base, q, u32(op.v.w), 0.55, u32(op.w.x + 0.5));
            v = threshold(n, op.v.x, op.v.y);
        }
    }
    return clamp(v, 0.0, 1.0);
}

// ---- Blending -----------------------------------------------------------------------------------

fn mask_apply(mode: u32, below: f32, value: f32, alpha: f32) -> f32 {
    var blended = value;
    switch mode {
        case 1u: { blended = below * value; }
        case 2u: { blended = below + value; }
        case 3u: { blended = below - value; }
        case 4u: { blended = max(below, value); }
        case 5u: { blended = min(below, value); }
        default: {}
    }
    return clamp(below + (blended - below) * alpha, 0.0, 1.0);
}

// Port of cadmium_document::curve.
fn curve(value: f32, op: Op) -> f32 {
    var points = array<f32, 5>(op.v.x, op.v.y, op.v.z, op.v.w, op.w.x);
    let x = clamp(value, 0.0, 1.0) * 4.0;
    let k = min(u32(floor(x)), 3u);
    let t = x - f32(k);
    return clamp(points[k] + (points[k + 1u] - points[k]) * t, 0.0, 1.0);
}

// Port of cadmium_compositor::anchor_value.
fn anchor_value(px: vec4<f32>, channel: u32) -> f32 {
    let v = px / px.w;
    var a = v.x;
    if is_color(channel) {
        a = dot(v.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
    } else if channel == CH_HEIGHT {
        a = v.x + 0.5;
    }
    return clamp(a, 0.0, 1.0);
}

fn levels(value: f32, low: f32, high: f32, gamma: f32) -> f32 {
    let t = clamp((value - low) / max(high - low, 1e-4), 0.0, 1.0);
    return pow(t, 1.0 / clamp(gamma, 0.05, 10.0));
}

fn overlay1(d: f32, s: f32) -> f32 {
    if d < 0.5 {
        return 2.0 * d * s;
    }
    return 1.0 - 2.0 * (1.0 - d) * (1.0 - s);
}

fn lum(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn least(c: vec3<f32>) -> f32 {
    return min(c.x, min(c.y, c.z));
}

fn most(c: vec3<f32>) -> f32 {
    return max(c.x, max(c.y, c.z));
}

fn set_lum(from_: vec3<f32>, l: f32, top: f32) -> vec3<f32> {
    var c = from_ + vec3<f32>(l - lum(from_));
    let low = least(c);
    if low < 0.0 {
        c = vec3<f32>(l) + (c - vec3<f32>(l)) * (l / (l - low));
    }
    let high = most(c);
    if high > top {
        c = vec3<f32>(l) + (c - vec3<f32>(l)) * ((top - l) / (high - l));
    }
    return c;
}

fn set_sat(c: vec3<f32>, s: f32) -> vec3<f32> {
    let low = least(c);
    let apart = most(c) - low;
    if apart <= 1e-6 {
        return vec3<f32>(0.0);
    }
    return (c - vec3<f32>(low)) * (s / apart);
}

// Hue, saturation, colour and luminosity (9 to 12).
fn blend_colors(d: vec3<f32>, s: vec3<f32>, mode: u32, channel: u32) -> vec3<f32> {
    if !is_color(channel) {
        return select(d, s, mode == 12u);
    }
    // What gives the colour, how strong it is, and how light it is made.
    var c = s;
    var l = lum(d);
    if mode == 9u {
        c = set_sat(s, most(d) - least(d));
    } else if mode == 10u {
        c = set_sat(d, most(s) - least(s));
    } else if mode == 12u {
        c = d;
        l = lum(s);
    }
    return set_lum(c, l, max(max(most(d), most(s)), 1.0));
}

// The channels (a bit each) that are in a group put together by itself: there `acc` holds the value
// of what is in it as far as something is (w).
var<private> alone: u32;

fn is_alone(channel: u32) -> bool {
    return ((alone >> channel) & 1u) != 0u;
}

// What is seen of a channel so far (cadmium_compositor::blend::seen, in such a group).
fn acc_now(channel: u32) -> vec4<f32> {
    let v = acc[channel];
    if is_alone(channel) {
        return vec4<f32>(mix(default_value(channel).xyz, v.xyz, v.w), 1.0);
    }
    return v;
}

// Port of cadmium_compositor::blend and, in a group put together by itself, blend_alone (the codes
// of the modes are those of `blend_code`).
fn blend(below: vec4<f32>, src: vec4<f32>, mode: u32, alpha: f32, channel: u32) -> vec4<f32> {
    let d = below.xyz;
    let s = src.xyz;
    var r = s;
    switch mode {
        case 1u: { r = d * s; }
        case 2u: { r = vec3<f32>(1.0) - (vec3<f32>(1.0) - d) * (vec3<f32>(1.0) - s); }
        case 3u: { r = vec3<f32>(overlay1(d.x, s.x), overlay1(d.y, s.y), overlay1(d.z, s.z)); }
        case 4u: { r = d + s; }
        case 5u: { r = d - s; }
        case 6u: { r = max(d, s); }
        case 7u: { r = min(d, s); }
        case 8u: { r = abs(d - s); }
        case 9u, 10u, 11u, 12u: { r = blend_colors(d, s, mode, channel); }
        default: {}
    }
    // Height and normals are signed; everything else is non-negative.
    if channel != CH_HEIGHT && channel != CH_NORMAL {
        r = max(r, vec3<f32>(0.0));
    }
    let a = clamp(alpha, 0.0, 1.0);
    let cover = below.w + (1.0 - below.w) * a;
    if is_alone(channel) {
        if cover <= 1e-6 {
            return below;
        }
        let laid = s + (r - s) * below.w;
        return vec4<f32>((d * (below.w * (1.0 - a)) + laid * a) / cover, cover);
    }
    return vec4<f32>(d + (r - d) * a, cover);
}

// How a group is blended with a channel (`group_modes` in program.rs).
fn group_mode(op: Op, c: u32) -> u32 {
    if c < 8u {
        return (op.b >> (4u * c)) & 15u;
    }
    if c < 16u {
        return (op.c >> (4u * (c - 8u))) & 15u;
    }
    return (u32(op.v[(c - 16u) / 6u]) >> (4u * ((c - 16u) % 6u))) & 15u;
}

fn default_value(channel: u32) -> vec4<f32> {
    switch channel {
        case 0u: { return vec4<f32>(0.215861, 0.215861, 0.215861, 1.0); }
        case 1u: { return vec4<f32>(0.0); }
        case 2u: { return vec4<f32>(0.5); }
        case 3u: { return vec4<f32>(0.0, 0.0, 1.0, 0.0); }
        case 4u: { return vec4<f32>(0.0); }
        case 5u, 6u: { return vec4<f32>(1.0); }
        case CH_SPECULAR, CH_SPECULAR_COLOR, CH_COAT_COLOR, CH_FUZZ_COLOR, CH_TRANSMISSION_COLOR: {
            return vec4<f32>(1.0);
        }
        case CH_FUZZ_ROUGHNESS, CH_FILM_THICKNESS: { return vec4<f32>(0.5); }
        case CH_SUBSURFACE_COLOR: { return vec4<f32>(0.8, 0.8, 0.8, 1.0); }
        default: { return vec4<f32>(0.0); }
    }
}

fn normalize_or_z(v: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    if l > 0.0 && l < 3.4e38 {
        return v / l;
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

fn finish(v: vec4<f32>, channel: u32) -> vec4<f32> {
    var rgb = v.xyz;
    switch channel {
        case 3u: { rgb = normalize_or_z(rgb); }
        case 4u: { rgb = clamp(rgb, vec3<f32>(-1.0), vec3<f32>(1.0)); }
        default: {
            let top = select(1.0, 3.4e38, is_color(channel));
            rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(top));
        }
    }
    return vec4<f32>(rgb, 1.0);
}

// Rounds to the nearest 8-bit level the way the CPU does (`color::quantize_u8`, ties up), so the
// storage write's own float-to-unorm conversion (whose tie rule varies by GPU) is exact.
fn quantize(c: f32) -> f32 {
    return floor(clamp(c, 0.0, 1.0) * 255.0 + 0.5) / 255.0;
}

fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

// ---- Height -> normal (port of cadmium_compositor::height_normal) -----------------------------

const HEIGHT_NORMAL_SCALE: f32 = 0.01;

fn height_at(x: i32, y: i32) -> f32 {
    let size = vec2<i32>(textureDimensions(heights));
    let q = clamp(vec2<i32>(x, y), vec2<i32>(0), size - vec2<i32>(1));
    return textureLoad(heights, q, 0).x;
}

// Tangent-space normal of the height field at p (port of cadmium_compositor::height_normal): the
// differences of the texels beside it on its tile, +X along +u and +Y along -v (OpenGL convention).
fn height_detail(p: vec2<i32>) -> vec3<f32> {
    let tile = tile_at(p);
    let side = f32(max(tile.z, tile.w));
    let low = max(p - vec2<i32>(1), tile.xy);
    let high = min(p + vec2<i32>(1), tile.xy + tile.zw - vec2<i32>(1));
    let apart = vec2<f32>(max(high - low, vec2<i32>(1)));
    let du = (height_at(high.x, p.y) - height_at(low.x, p.y)) / apart.x * side;
    let dv = (height_at(p.x, high.y) - height_at(p.x, low.y)) / apart.y * side;
    let k = HEIGHT_NORMAL_SCALE * params.height_scale;
    return normalize(vec3<f32>(-k * du, k * dv, 1.0));
}

// Port of cadmium_material::normal::reoriented_blend.
fn reoriented_blend(base: vec3<f32>, detail: vec3<f32>) -> vec3<f32> {
    let t = base + vec3<f32>(0.0, 0.0, 1.0);
    let u = detail * vec3<f32>(-1.0, -1.0, 1.0);
    return normalize_or_z(t * dot(t, u) / t.z - u);
}

// Port of cadmium_baking::oct_decode16.
fn oct_decode16(e: u32) -> vec3<f32> {
    let x = clamp((f32(e & 0xffffu) - 32767.0) / 32767.0, -1.0, 1.0);
    let y = clamp((f32(e >> 16u) - 32767.0) / 32767.0, -1.0, 1.0);
    var n = vec3<f32>(x, y, 1.0 - abs(x) - abs(y));
    let t = max(-n.z, 0.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    return normalize(n);
}

// The finished normal at p: the normal channel with the height channel's detail on top (when
// height shades normals), blended onto the baked normal map (when there is one).
fn shaded_normal(raw: vec4<f32>, p: vec2<i32>) -> vec4<f32> {
    var n = finish(raw, CH_NORMAL);
    if params.height_scale > 0.0 {
        n = finish(vec4<f32>(reoriented_blend(n.xyz, height_detail(p)), 1.0), CH_NORMAL);
    }
    if params.baked_normal != 0u {
        let base = oct_decode16(textureLoad(baked_normals, p, 0).x);
        n = finish(vec4<f32>(reoriented_blend(base, n.xyz), 1.0), CH_NORMAL);
    }
    return n;
}

// ---- Filters (port of cadmium_compositor::filter) ------------------------------------------------

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn to_unit(v: vec3<f32>, channel: u32) -> vec3<f32> {
    if is_color(channel) {
        let e = max(v, vec3<f32>(0.0));
        return vec3<f32>(linear_to_srgb(e.x), linear_to_srgb(e.y), linear_to_srgb(e.z));
    }
    if channel == CH_HEIGHT {
        return (v + vec3<f32>(1.0)) * 0.5;
    }
    return v;
}

fn from_unit(v: vec3<f32>, channel: u32) -> vec3<f32> {
    if is_color(channel) {
        return vec3<f32>(srgb_to_linear(v.x), srgb_to_linear(v.y), srgb_to_linear(v.z));
    }
    if channel == CH_HEIGHT {
        return v * 2.0 - vec3<f32>(1.0);
    }
    return v;
}

fn levels_filter(v: vec4<f32>, channel: u32, low: f32, high: f32, gamma: f32) -> vec4<f32> {
    let u = to_unit(v.xyz, channel);
    let l = vec3<f32>(levels(u.x, low, high, gamma), levels(u.y, low, high, gamma),
        levels(u.z, low, high, gamma));
    return vec4<f32>(from_unit(l, channel), v.w);
}

// prm: (hue in turns, saturation, brightness, contrast).
fn color_correct(v: vec4<f32>, channel: u32, prm: vec4<f32>) -> vec4<f32> {
    var u = to_unit(v.xyz, channel);
    if is_color(channel) {
        let s = sin(prm.x * TAU);
        let c = cos(prm.x * TAU);
        let k = vec3<f32>(1.0 / sqrt(3.0));
        u = u * c + cross(k, u) * s + k * dot(k, u) * (1.0 - c);
        let luma = dot(u, vec3<f32>(0.2126, 0.7152, 0.0722));
        u = vec3<f32>(luma) + (u - vec3<f32>(luma)) * prm.y;
    }
    u = (u - vec3<f32>(0.5)) * prm.w + vec3<f32>(0.5 + prm.z);
    return vec4<f32>(from_unit(u, channel), v.w);
}

fn high_pass(v: vec4<f32>, blurred: vec4<f32>, channel: u32) -> vec4<f32> {
    let u = to_unit(v.xyz, channel) - to_unit(blurred.xyz, channel);
    return vec4<f32>(from_unit(u + vec3<f32>(0.5), channel), v.w);
}

fn emboss(v: vec4<f32>, ahead: vec4<f32>, behind: vec4<f32>, strength: f32, channel: u32) -> vec4<f32> {
    let d = to_unit(ahead.xyz, channel) - to_unit(behind.xyz, channel);
    return vec4<f32>(from_unit(vec3<f32>(0.5) + d * strength, channel), v.w);
}

// Texels from p towards the light of an emboss r texels long lit from `angle` (turns).
fn emboss_offset(r: f32, angle: f32) -> vec2<i32> {
    let a = angle * TAU;
    return vec2<i32>(floor(vec2<f32>(cos(a) * r, -sin(a) * r) + vec2<f32>(0.5)));
}

const BEVEL_SOFTNESS: f32 = 0.02;

fn bevel_input(v: vec4<f32>, threshold: f32) -> vec4<f32> {
    return vec4<f32>(clamp((v.x - threshold) / BEVEL_SOFTNESS + 0.5, 0.0, 1.0));
}

fn bevel(v: vec4<f32>, blurred: vec4<f32>, threshold: f32) -> vec4<f32> {
    if v.x <= threshold {
        return v;
    }
    let ramp = clamp(2.0 * blurred.x - 1.0, 0.0, 1.0);
    let h = threshold + (v.x - threshold) * ramp;
    return vec4<f32>(h, h, h, v.w);
}

fn stop_look(s: vec4<f32>) -> vec3<f32> {
    return vec3<f32>(linear_to_srgb(s.y), linear_to_srgb(s.z), linear_to_srgb(s.w));
}

// The gradient's stops are fdata[0..3] and `last`.
fn gradient_map(v: vec4<f32>, channel: u32, last: vec4<f32>, count: u32) -> vec4<f32> {
    let u = to_unit(v.xyz, channel);
    let t = clamp(dot(u, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    let stops = array<vec4<f32>, 4>(fdata[0], fdata[1], fdata[2], last);
    let n = clamp(count, 1u, 4u);
    var c = stop_look(stops[0]);
    for (var i = 0u; i + 1u < n; i = i + 1u) {
        if t > stops[i].x {
            let span = max(stops[i + 1u].x - stops[i].x, 1e-6);
            let f = clamp((t - stops[i].x) / span, 0.0, 1.0);
            c = mix(stop_look(stops[i]), stop_look(stops[i + 1u]), f);
        }
    }
    return vec4<f32>(from_unit(c, channel), v.w);
}

// s: height to the left, right, above and below.
fn height_to_normal(v: vec4<f32>, s: vec4<f32>, strength: f32, side: f32) -> vec4<f32> {
    let du = (s.y - s.x) * 0.5 * side;
    let dv = (s.w - s.z) * 0.5 * side;
    if du == 0.0 && dv == 0.0 {
        return v;
    }
    let k = HEIGHT_NORMAL_SCALE * strength;
    let detail = normalize(vec3<f32>(-k * du, k * dv, 1.0));
    return vec4<f32>(reoriented_blend(normalize_or_z(v.xyz), detail), v.w);
}

// ---- Fields (program.rs; port of cadmium_compositor::filter and SetEvaluator::blurred) ---------

struct FieldDesc {
    // First vec4 of the field in `fields`, texels per cell, vec4s per cell (channels + 1 for
    // the cell's texel count and island), channel bits.
    base: u32,
    g: u32,
    slots: u32,
    bits: u32,
    // The field's cells: first cell and count along each axis.
    origin: vec2<i32>,
    size: vec2<i32>,
    // Blur radius (a fraction of the tile width), input code, threshold, capture slot.
    radius: f32,
    input: u32,
    threshold: f32,
    slot: u32,
    // How far beyond an island's border (texels) the field takes in the island's apron.
    apron: f32,
};

// A cell of a field holds two records, each `slots / 2` vec4s: the field's channels, then
// (samples, island). A record is the cell's average for one island: over the island's texels in
// the cell and over the texels of its apron there (as the values across the seam).
fn field_desc(f: u32) -> FieldDesc {
    let a = ftable.d[f * 4u];
    let b = ftable.d[f * 4u + 1u];
    let c = ftable.d[f * 4u + 2u];
    let e = ftable.d[f * 4u + 3u];
    return FieldDesc(a.x, a.y, a.z, a.w,
        vec2<i32>(bitcast<i32>(b.x), bitcast<i32>(b.y)), vec2<i32>(b.zw),
        bitcast<f32>(c.x), c.y, bitcast<f32>(c.z), c.w, bitcast<f32>(e.x));
}

// First vec4 of cell c of field d, or -1 outside its region.
fn field_cell(d: FieldDesc, c: vec2<i32>) -> i32 {
    let l = c - d.origin;
    if any(l < vec2<i32>(0)) || any(l >= d.size) {
        return -1;
    }
    return i32(d.base + u32(l.y * d.size.x + l.x) * d.slots);
}

// Slot of channel c in a field holding the channels `bits`.
fn field_slot(bits: u32, c: u32) -> u32 {
    return countOneBits(bits & ((1u << c) - 1u));
}

// UV island of texel p (0 off the surface).
fn island_at(p: vec2<i32>) -> u32 {
    if params.islands_on == 0u {
        return 1u;
    }
    return textureLoad(islands, p, 0).x;
}

// The texel across the seam that texel p stands for (texel.x < 0: none) and the island whose
// apron p is in: for p in an apron, no further than `reach` texels from its seam edge. Port of
// cadmium_compositor::seams::Seams::source.
struct Across {
    texel: vec2<i32>,
    owner: u32,
};

fn apron_source(p: vec2<i32>, reach: f32) -> Across {
    var out = Across(vec2<i32>(-1), 0u);
    if params.aprons_on == 0u {
        return out;
    }
    let size = vec2<i32>(textureDimensions(attr_a));
    if any(p < vec2<i32>(0)) || any(p >= size) {
        return out;
    }
    let label = textureLoad(aprons, p, 0).x;
    if label == 0u {
        return out;
    }
    let k = (label - 1u) * 3u;
    let m = seams[k];
    let t = seams[k + 1u];
    let a = seams[k + 2u];
    let c = vec2<f32>(p) + vec2<f32>(0.5);
    let ab = a.zw - a.xy;
    let u = clamp(dot(c - a.xy, ab) / dot(ab, ab), 0.0, 1.0);
    if distance(c, a.xy + ab * u) > reach {
        return out;
    }
    let q = vec2<i32>(floor(vec2<f32>(
        m.x * c.x + m.y * c.y + t.x,
        m.z * c.x + m.w * c.y + t.y)));
    if any(q < vec2<i32>(0)) || any(q >= size) {
        return out;
    }
    if (textureLoad(attr_a, q, 0).y >> 31u) == 0u || island_at(q) != u32(t.w) {
        return out;
    }
    out.texel = q;
    out.owner = u32(t.z);
    return out;
}

// The first vec4 of the record of `island` in the cell starting at vec4 `k` of field d, or -1.
fn field_record(d: FieldDesc, k: u32, island: u32) -> i32 {
    let per = d.slots / 2u;
    for (var r = 0u; r < 2u; r = r + 1u) {
        let info = fields[k + r * per + per - 1u];
        if info.x > 0.0 && u32(info.y) == island {
            return i32(k + r * per);
        }
    }
    return -1;
}

// Field f's channel c at texel position q, interpolated from the cells of island `island`
// around it; the fallback where there are none. (On a one-texel lattice: the cell q itself.)
fn field_sample(f: u32, c: u32, q: vec2<i32>, island: u32, fallback: vec4<f32>) -> vec4<f32> {
    if remote {
        return fallback;
    }
    let d = field_desc(f);
    let u = (vec2<f32>(q) + vec2<f32>(0.5)) / f32(d.g) - vec2<f32>(0.5);
    let b = floor(u);
    let fr = u - b;
    let slot = field_slot(d.bits, c);
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var dy = 0; dy < 2; dy = dy + 1) {
        for (var dx = 0; dx < 2; dx = dx + 1) {
            let w = select(1.0 - fr.x, fr.x, dx == 1) * select(1.0 - fr.y, fr.y, dy == 1);
            if w <= 0.0 {
                continue;
            }
            let k = field_cell(d, vec2<i32>(b) + vec2<i32>(dx, dy));
            if k < 0 {
                continue;
            }
            let record = field_record(d, u32(k), island);
            if record < 0 {
                continue;
            }
            sum = sum + fields[u32(record) + slot] * w;
            total = total + w;
        }
    }
    if total > 0.0 {
        return sum / total;
    }
    return fallback;
}

// Field f's channel c at texel p (on the surface; else the fallback).
fn field_interp(f: u32, c: u32, p: vec2<i32>, fallback: vec4<f32>) -> vec4<f32> {
    let island = island_at(p);
    if island == 0u || (textureLoad(attr_a, p, 0).y >> 31u) == 0u {
        return fallback;
    }
    return field_sample(f, c, p, island, fallback);
}

// Field f's channel c at texel q for p's island (q on it, or in its apron), else the fallback.
fn field_around(f: u32, c: u32, q: vec2<i32>, p: vec2<i32>, fallback: vec4<f32>) -> vec4<f32> {
    let island = island_at(p);
    if island == 0u {
        return fallback;
    }
    return field_sample(f, c, q, island, fallback);
}

// Captured stack result `op.c` at texel q (-1 where it is not known): computed here, or read
// from the capture field `op.a - 1` around.
fn cap_at(op: Op, q: vec2<i32>) -> f32 {
    if remote {
        return -1.0;
    }
    if all(q == here) {
        return caps[op.c];
    }
    if op.a == 0u {
        return -1.0;
    }
    return field_sample(op.a - 1u, 0u, q, island_at(q), vec4<f32>(-1.0)).x;
}

// Texels sampled along each axis of a cell, at most (`MAX_CELL_SAMPLES` in filter.rs): the
// bound on one thread's program runs.
const MAX_CELL_SAMPLES: i32 = 4;
// Blur taps on each side, at most (`MAX_FIELD_TAPS`).
const MAX_FIELD_TAPS: i32 = 16;

// The slope, per texel, of the height that tangent-space normal n describes (`normal_slope` in
// filter.rs): what height_to_normal at strength 1 would have made n from.
fn normal_slope(n: vec3<f32>, side: f32) -> vec2<f32> {
    let z = max(n.z, 0.05) * HEIGHT_NORMAL_SCALE;
    return vec2<f32>(-n.x, n.y) / (z * side);
}

// The divergence at texel p of the slopes the normals in field f describe (central differences;
// a neighbour that is not there counts as p itself).
fn slope_divergence(f: u32, p: vec2<i32>) -> f32 {
    let flat = vec4<f32>(0.0, 0.0, 1.0, 1.0);
    let nc = field_around(f, CH_NORMAL, p, p, flat);
    let side = tile_side_at(p);
    let l = normal_slope(field_around(f, CH_NORMAL, p + vec2<i32>(-1, 0), p, nc).xyz, side);
    let r = normal_slope(field_around(f, CH_NORMAL, p + vec2<i32>(1, 0), p, nc).xyz, side);
    let u = normal_slope(field_around(f, CH_NORMAL, p + vec2<i32>(0, -1), p, nc).xyz, side);
    let d = normal_slope(field_around(f, CH_NORMAL, p + vec2<i32>(0, 1), p, nc).xyz, side);
    return 0.5 * ((r.x - l.x) + (d.y - u.y));
}

// Scales normal to height sums over (`HEIGHT_OCTAVES` in filter.rs).
const HEIGHT_OCTAVES: i32 = 8;

// A divergence field's value at the texel being sampled (field input code 4).
var<private> fdiv: f32;

// The sums a field's input pass keeps for the two records of its cell (the channels of record r
// from r * CHANNELS), with their sample counts and islands.
var<private> fsum: array<vec4<f32>, CHANNELS * 2u>;
var<private> fcount: array<u32, 2>;
var<private> fisland: array<u32, 2>;

// The record of `island` in the cell being computed: the island's, or a free one, which it
// takes; 2 when two other islands have them (a cell keeps the first two it meets).
fn field_claim(island: u32) -> u32 {
    if fisland[0] == island {
        return 0u;
    }
    if fisland[1] == island {
        return 1u;
    }
    if fisland[0] == 0u {
        fisland[0] = island;
        return 0u;
    }
    if fisland[1] == 0u {
        fisland[1] = island;
        return 1u;
    }
    return 2u;
}

// Adds the program's result (as field d takes it) to record r.
fn field_add(d: FieldDesc, r: u32) {
    var slot = 0u;
    for (var c = 0u; c < CHANNELS; c = c + 1u) {
        if ((d.bits >> c) & 1u) == 0u {
            continue;
        }
        var v = acc[c];
        switch d.input {
            case 1u: { v = bevel_input(v, d.threshold); }
            case 2u: { v = finish(v, c); }
            case 3u: { v = vec4<f32>(caps[d.slot], 0.0, 0.0, 0.0); }
            case 4u: { v = vec4<f32>(fdiv); }
            default: {}
        }
        fsum[r * CHANNELS + slot] = fsum[r * CHANNELS + slot] + v;
        slot = slot + 1u;
    }
    fcount[r] = fcount[r] + 1u;
}

// The field being computed, on the lattice of this pass (`params.lvl`): the field's own, or a
// finer one that the field's cells are averaged from (`field_levels` in filter.rs).
fn level_desc() -> FieldDesc {
    var d = field_desc(params.field);
    d.base = params.lvl.x;
    d.g = params.lvl.y;
    d.origin = params.lvl_cells.xy;
    d.size = params.lvl_cells.zw;
    return d;
}

// Writes the records summed in fsum, fcount and fisland to `cell` of lattice d.
fn field_store(d: FieldDesc, cell: vec2<i32>) {
    let base = u32(field_cell(d, cell));
    let per = d.slots / 2u;
    for (var r = 0u; r < 2u; r = r + 1u) {
        for (var s = 0u; s + 1u < per; s = s + 1u) {
            fields[base + r * per + s] =
                select(vec4<f32>(0.0), fsum[r * CHANNELS + s] / f32(fcount[r]), fcount[r] > 0u);
        }
        fields[base + r * per + per - 1u] = vec4<f32>(f32(fcount[r]), f32(fisland[r]), 0.0, 0.0);
    }
}

// A field's input: the stack at one point of the program, averaged per cell and island over
// samples: every texel of a narrow cell, else MAX_CELL_SAMPLES^2 spread evenly (`cell_samples`
// in filter.rs). A sample counts for the island it is on, and for the island whose apron it is
// in (there the program is run for the texel across the seam): at most two program runs a
// sample.
@compute @workgroup_size(8, 8, 1)
fn cs_field_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = level_desc();
    if i32(gid.x) >= d.size.x || i32(gid.y) >= d.size.y {
        return;
    }
    let cell = d.origin + vec2<i32>(gid.xy);
    let size = vec2<i32>(textureDimensions(attr_a));
    let g = i32(d.g);
    let k = min(g, MAX_CELL_SAMPLES);
    for (var sy = 0; sy < k; sy = sy + 1) {
        for (var sx = 0; sx < k; sx = sx + 1) {
            let p = cell * g + (2 * vec2<i32>(sx, sy) + vec2<i32>(1)) * g / (2 * k);
            if p.x >= size.x || p.y >= size.y {
                continue;
            }
            // The texel itself, for the island it is on; then, for the island whose apron it is
            // in, the texel across the seam. (One loop, so that the program is in the text once.)
            for (var side = 0; side < 2; side = side + 1) {
                var q = p;
                var owner = island_at(p);
                if side == 1 {
                    let far = apron_source(p, d.apron);
                    q = far.texel;
                    owner = far.owner;
                }
                if q.x < 0 || owner == 0u {
                    continue;
                }
                let s = surface_at(q);
                if !s.valid {
                    continue;
                }
                let r = field_claim(owner);
                if r >= 2u {
                    continue;
                }
                if side == 0 && d.input == 4u {
                    // A divergence comes from another field, not from the program.
                    fdiv = slope_divergence(d.slot, q);
                } else {
                    remote = side == 1;
                    run_program(q, s);
                    remote = false;
                }
                field_add(d, r);
            }
        }
    }
    field_store(d, cell);
}

// Cells of one lattice averaged into a cell of the next along each axis, at most (`MAX_REDUCE`
// in filter.rs).
const MAX_REDUCE: i32 = 4;

// A wider lattice of a field from the one before it (`params.src`): each cell the average of the
// cells it covers, island by island, weighted by their sample counts. So the cells of a wide
// blur average every texel in them, at most MAX_REDUCE^2 cells a thread.
@compute @workgroup_size(8, 8, 1)
fn cs_field_reduce(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = level_desc();
    if i32(gid.x) >= d.size.x || i32(gid.y) >= d.size.y {
        return;
    }
    let cell = d.origin + vec2<i32>(gid.xy);
    let per = d.slots / 2u;
    let n = per - 1u;
    let f = min(i32(d.g / max(params.src.y, 1u)), MAX_REDUCE);
    let finer = params.src_cells;
    for (var j = 0; j < f; j = j + 1) {
        for (var i = 0; i < f; i = i + 1) {
            let l = cell * f + vec2<i32>(i, j) - finer.xy;
            if any(l < vec2<i32>(0)) || any(l >= finer.zw) {
                continue;
            }
            let k = params.src.x + u32(l.y * finer.z + l.x) * d.slots;
            for (var part = 0u; part < 2u; part = part + 1u) {
                let info = fields[k + part * per + n];
                if info.x <= 0.0 {
                    continue;
                }
                let r = field_claim(u32(info.y));
                if r < 2u {
                    for (var s = 0u; s < n; s = s + 1u) {
                        fsum[r * CHANNELS + s] = fsum[r * CHANNELS + s]
                            + fields[k + part * per + s] * info.x;
                    }
                    fcount[r] = fcount[r] + u32(info.x);
                }
            }
        }
    }
    field_store(d, cell);
}

// One pass of a field's blur over its cells (rows into the scratch area, then columns back),
// each record of a cell over the records of its island in the cells along the row or column.
fn field_blur(gid: vec3<u32>, columns: bool) {
    let d = field_desc(params.field);
    if i32(gid.x) >= d.size.x || i32(gid.y) >= d.size.y {
        return;
    }
    let lc = vec2<i32>(gid.xy);
    let src = select(d.base, params.scratch, columns);
    let dst = select(params.scratch, d.base, columns);
    let at = u32(lc.y * d.size.x + lc.x) * d.slots;
    let per = d.slots / 2u;
    let n = per - 1u;
    let size = vec2<i32>(textureDimensions(attr_a));
    let g = i32(d.g);
    let centre = min((d.origin + lc) * g + vec2<i32>(g / 2), size - vec2<i32>(1));
    let r = d.radius * tile_side_at(centre);
    let taps = min(i32(ceil(r / f32(d.g))), MAX_FIELD_TAPS);
    for (var rec = 0u; rec < 2u; rec = rec + 1u) {
        let o = at + rec * per;
        let info = fields[src + o + n];
        fields[dst + o + n] = info;
        if info.x <= 0.0 || r < 0.5 {
            for (var s = 0u; s < n; s = s + 1u) {
                fields[dst + o + s] = fields[src + o + s];
            }
            continue;
        }
        let island = u32(info.y);
        // A divergence is spread, not averaged: every tap counts, with nothing where the
        // island has none.
        let spread = d.input == 4u;
        var sum: array<vec4<f32>, CHANNELS>;
        var total = 0.0;
        for (var j = -taps; j <= taps; j = j + 1) {
            let t = f32(j * g) / r;
            let w = exp(-2.0 * t * t);
            if spread {
                total = total + w;
            }
            let ln = lc + select(vec2<i32>(j, 0), vec2<i32>(0, j), columns);
            if any(ln < vec2<i32>(0)) || any(ln >= d.size) {
                continue;
            }
            let k = field_record(d, src + u32(ln.y * d.size.x + ln.x) * d.slots, island);
            if k < 0 {
                continue;
            }
            for (var s = 0u; s < n; s = s + 1u) {
                sum[s] = sum[s] + fields[u32(k) + s] * w;
            }
            if !spread {
                total = total + w;
            }
        }
        for (var s = 0u; s < n; s = s + 1u) {
            fields[dst + o + s] = sum[s] / total;
        }
    }
}

@compute @workgroup_size(8, 8, 1)
fn cs_field_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    field_blur(gid, false);
}

@compute @workgroup_size(8, 8, 1)
fn cs_field_columns(@builtin(global_invocation_id) gid: vec3<u32>) {
    field_blur(gid, true);
}

// ---- Program evaluation -------------------------------------------------------------------------

fn mask_step(op: Op, p: vec2<i32>, m: f32, s: Surface) -> f32 {
    switch op.code {
        case OP_MASK_BEGIN: { return op.v.x; }
        case OP_MASK_FILL: { return mask_apply(op.b, m, op.v.x, op.v.y); }
        case OP_MASK_PAINT: {
            let px = raster_load(op.c, p);
            if px.w <= 1e-6 {
                return m;
            }
            return mask_apply(op.b, m, px.x / px.w, px.w * op.v.y);
        }
        case OP_PLACE: {
            place(op, p, s);
            return m;
        }
        case OP_MASK_TEXTURE: {
            let pic = Picture(op.c, i32(op.w.x), i32(op.w.y), op.a, op.v.w, op.w.z);
            let v = picture_value(pic, vec3<f32>(op.v.x), vec3<f32>(op.v.y));
            if v.w <= 0.0 {
                return m;
            }
            return mask_apply(op.b, m, clamp(v.x, 0.0, 1.0), v.w * op.v.z);
        }
        case OP_MASK_LEVELS: { return m + (levels(m, op.v.x, op.v.y, op.v.z) - m) * op.v.w; }
        case OP_MASK_GENERATOR: { return mask_apply(op.b, m, generator(op, s), op.x.w); }
        case OP_MASK_CURVE: { return m + (curve(m, op) - m) * op.w.y; }
        case OP_MASK_ANCHOR: {
            let px = raster_load(op.c, p);
            if px.w <= 1e-6 {
                return m;
            }
            return mask_apply(op.b, m, anchor_value(px, op.a), px.w * op.v.y);
        }
        case OP_MASK_STACK: {
            let v = cap_at(op, p);
            if v < 0.0 {
                return m;
            }
            return mask_apply(op.b, m, v, op.v.y);
        }
        // GRAPHS: case 29u, 30u, 31u, 32u: { graph_op(op, p, m, s); return m; }
        // GRAPHS: case OP_MASK_GRAPH: { return mask_graph(op, m); }
        case OP_MASK_END: { return select(m, 1.0 - m, op.a != 0u); }
        case OP_ATTRIBUTE: {
            switch op.a {
                case 0u: { return s.ao; }
                case 1u: { return s.curvature; }
                default: { return s.thickness; }
            }
        }
        default: { return m; }
    }
}

// Where a sample `d` texels from texel p is taken (port of MaskEval::neighbour): at the texel
// `p + round(d)` when it is on p's island; at the texel across the seam (`across`) when it is
// in the island's apron; nowhere (texel.x < 0) otherwise.
struct Sample {
    texel: vec2<i32>,
    across: bool,
};

fn neighbour(p: vec2<i32>, d: vec2<f32>) -> Sample {
    let size = vec2<i32>(textureDimensions(attr_a));
    let q = p + vec2<i32>(floor(d + vec2<f32>(0.5)));
    if q.x < 0 || q.y < 0 || q.x >= size.x || q.y >= size.y {
        return Sample(vec2<i32>(-1), false);
    }
    let on_surface = (textureLoad(attr_a, q, 0).y >> 31u) != 0u;
    if params.islands_on == 0u {
        return Sample(select(vec2<i32>(-1), q, on_surface), false);
    }
    let island = island_at(p);
    if on_surface && island_at(q) == island {
        return Sample(q, false);
    }
    let far = apron_source(q, 1e30);
    if far.texel.x >= 0 && far.owner == island {
        return Sample(far.texel, true);
    }
    return Sample(vec2<i32>(-1), false);
}

// The mask at texel q after the ops of the current mask from `start` (its MASK_BEGIN) up to
// `end`, skipping blurs and warps (port of MaskEval::prefix). A sample taken `across` a seam
// does not know the stack there (stack anchors keep the value below).
fn mask_prefix(start: u32, end: u32, q: vec2<i32>, across: bool) -> f32 {
    let s = surface_at(q);
    let was = remote;
    remote = was || across;
    var v = 0.0;
    for (var j = start; j < end; j = j + 1u) {
        // GRAPHS: if g_skip > 0u { g_skip = g_skip - 1u; continue; }
        let op = ops[j];
        if op.code != OP_MASK_BLUR && op.code != OP_MASK_WARP {
            v = mask_step(op, q, v, s);
        }
    }
    remote = was;
    return v;
}

// A blur or a warp of the mask: the mean of the mask at texels around p (p itself and
// BLUR_OFFSETS), or the mask at the texel the noise displaces p to. One loop for both, with the one
// call of mask_prefix: compilers copy a function where it is called, and this one holds every
// generator (with a call for each case the driver took minutes over the shader's variants).
fn mask_around(op: Op, start: u32, end: u32, p: vec2<i32>, m: f32, s: Surface) -> f32 {
    if !s.valid {
        return m;
    }
    let warp = op.code == OP_MASK_WARP;
    let width = tile_side_at(p);
    var shift = vec2<f32>(0.0);
    if warp {
        let q0 = s.position / max(op.v.y * params.bounds_min.w, 1e-6);
        let amount = 2.0 * op.v.x * width;
        for (var k = 0; k < 2; k = k + 1) {
            let q = q0 + vec3<f32>(17.0, 31.0, 47.0) * f32(k);
            shift[k] = (fbm(op.c, q, 3u, 0.5) - 0.5) * amount;
        }
    }
    var offsets = BLUR_OFFSETS;
    var sum = 0.0;
    var n = 0.0;
    for (var k = 0u; k < 13u; k = k + 1u) {
        if warp && k > 0u {
            break;
        }
        var q = Sample(p, false);
        if warp || k > 0u {
            q = neighbour(p, select(offsets[max(k, 1u) - 1u] * op.v.x * width, shift, warp));
        }
        if q.texel.x >= 0 {
            sum = sum + mask_prefix(start, end, q.texel, q.across);
            n = n + 1.0;
        }
    }
    if n == 0.0 {
        return m;
    }
    return m + (sum / n - m) * select(op.v.y, op.v.z, warp);
}

// Tiled materials (cadmium_compositor::tiles): how much of the texel is each one's so far, and what
// the layer being worked out covers of the channels each gives (a bit each in params.extras).
// WEIGHTS: const TILED: u32 = 8u;
// WEIGHTS: var<private> weights: array<f32, TILED>;
// WEIGHTS: var<private> weighed: array<f32, TILED>;
// WEIGHTS: var<private> weights_below: array<array<f32, TILED>, MAX_DEPTH>;
// WEIGHTS: fn weigh(channel: u32, alpha: f32) {
// WEIGHTS:     for (var t = 0u; t < TILED; t = t + 1u) {
// WEIGHTS:         if ((params.extras[t / 4u][t % 4u] >> channel) & 1u) != 0u {
// WEIGHTS:             weighed[t] = max(weighed[t], alpha);
// WEIGHTS:         }
// WEIGHTS:     }
// WEIGHTS: }
// WEIGHTS: fn weigh_layer(op: Op, sp: u32) {
// WEIGHTS:     for (var t = 0u; t < TILED; t = t + 1u) {
// WEIGHTS:         let w = weighed[t];
// WEIGHTS:         if op.b == 1u {
// WEIGHTS:             let before = weights_below[min(sp, MAX_DEPTH - 1u)][t];
// WEIGHTS:             weights[t] = before + (weights[t] - before) * w;
// WEIGHTS:         } else {
// WEIGHTS:             weights[t] = weights[t] * (1.0 - w) + select(0.0, w, op.a == t + 1u);
// WEIGHTS:         }
// WEIGHTS:         weighed[t] = 0.0;
// WEIGHTS:     }
// WEIGHTS: }

// Runs the layer program (ops up to params.op_count) for texel `p`, leaving the unfinished
// channel accumulators in `acc` and the mask register in `mreg`.
fn run_program(p: vec2<i32>, s: Surface) {
    here = p;
    // GRAPHS: g_skip = 0u;
    for (var c = 0u; c < CHANNELS; c = c + 1u) {
        acc[c] = default_value(c);
    }
    var stack: array<array<vec4<f32>, CHANNELS>, MAX_DEPTH>;
    var alone_below: array<u32, MAX_DEPTH>;
    alone = 0u;
    var sp = 0u;
    var m = 1.0;
    var layer_opacity = 1.0;
    var layer_mask = 1.0;
    // Where the mask being evaluated begins (blurs and warps re-run it at other texels).
    var mask_start = 0u;

    for (var i = 0u; i < params.op_count; i = i + 1u) {
        // GRAPHS: if g_skip > 0u { g_skip = g_skip - 1u; continue; }
        let op = ops[i];
        // What the op lays over its channel (xyz) and how far it covers it (w), blended after the
        // switch: in one place, because compilers copy a function where it is called.
        var over = vec4<f32>(0.0);
        // A group that was put together by itself ends: all of its channels are laid.
        var group = false;
        // A filter changes what is there, and covers nothing more.
        var filtered = false;
        switch op.code {
            case OP_LAYER: {
                layer_opacity = op.v.x;
                // (op.b: the kind of guide the layer is; 0 for a layer of the textures.)
                if op.b != 0u && op.b != params.guides {
                    layer_opacity = 0.0;
                }
                layer_mask = select(1.0, m, op.a != 0u);
            }
            case OP_FILL: {
                over = vec4<f32>(op.v.xyz, 1.0);
            }
            case OP_TEXTURE: {
                over = layer_picture(op);
            }
            // GRAPHS: case OP_GRAPH_LAY: { over = graph_laid(op); }
            case OP_RASTER: {
                let px = raster_load(op.c, p);
                if px.w > 1e-6 {
                    over = vec4<f32>(px.xyz / px.w, px.w);
                }
            }
            case OP_PUSH: {
                if sp < MAX_DEPTH {
                    stack[sp] = acc;
                    alone_below[sp] = alone;
                    if op.a != 0u {
                        for (var c = 0u; c < CHANNELS; c = c + 1u) {
                            if ((op.a >> c) & 1u) != 0u {
                                acc[c] = vec4<f32>(default_value(c).xyz, 0.0);
                            }
                        }
                        alone = alone | op.a;
                    }
                    // WEIGHTS: weights_below[sp] = weights;
                }
                sp = sp + 1u;
            }
            case OP_POP: {
                sp = sp - 1u;
                let gm = select(1.0, m, op.a != 0u);
                if sp < MAX_DEPTH {
                    alone = alone_below[sp];
                    for (var c = 0u; c < CHANNELS; c = c + 1u) {
                        let below = stack[sp][c];
                        var alpha = select(op.w, op.x, c >= 4u)[c % 4u] * gm;
                        if CHANNELS > 8u && c >= 8u {
                            alpha = fades[(c - 8u) / 4u][c % 4u] * gm;
                        }
                        let with_ = acc[c];
                        if group_mode(op, c) != 0u {
                            // (Laid after the switch, from the place it was kept in.)
                            stack[sp][c] = vec4<f32>(with_.xyz, with_.w * alpha);
                            acc[c] = below;
                            group = true;
                        } else if is_alone(c) {
                            let cover = below.w + (with_.w - below.w) * alpha;
                            if cover > 1e-6 {
                                acc[c] = vec4<f32>((below.xyz * (below.w * (1.0 - alpha))
                                    + with_.xyz * (with_.w * alpha)) / cover, cover);
                            } else {
                                acc[c] = below;
                            }
                        } else {
                            acc[c] = below + (with_ - below) * alpha;
                        }
                        // WEIGHTS: weigh(c, alpha);
                    }
                }
            }
            case OP_WEIGH: {
                // WEIGHTS: weigh_layer(op, sp);
            }
            case OP_COVER: {
                for (var c = 0u; c < CHANNELS; c = c + 1u) {
                    acc[c].w = 0.0;
                }
            }
            case OP_FADE: {
                for (var k = 0u; k < 3u && op.a + k < 6u; k = k + 1u) {
                    fades[op.a + k] = array<vec4<f32>, 3>(op.v, op.w, op.x)[k];
                }
            }
            case OP_FILTER_DATA: {
                fdata = array<vec4<f32>, 3>(op.v, op.w, op.x);
            }
            case OP_FILTER: {
                let alpha = layer_opacity * layer_mask;
                // WEIGHTS: weigh(op.a, alpha);
                // Across a seam, the filters that read around a texel are left out.
                let kind = op.c & 0xffu;
                let plain = kind == 3u || kind == 4u || kind == 7u;
                if alpha > 0.0 && (plain || !remote) {
                    let c = op.a;
                    var v = acc[c];
                    if !plain {
                        v = acc_now(c);
                    }
                    let field = (op.c >> 8u) - 1u;
                    var f = v;
                    switch op.c & 0xffu {
                        case 0u: { f = field_interp(field, c, p, v); }
                        case 1u: { f = v + (v - field_interp(field, c, p, v)) * op.v.x; }
                        case 2u: { f = high_pass(v, field_interp(field, c, p, v), c); }
                        case 3u: { f = levels_filter(v, c, op.v.x, op.v.y, op.v.z); }
                        case 4u: { f = color_correct(v, c, op.v); }
                        case 5u: {
                            let o = emboss_offset(op.v.x * tile_side_at(p), op.v.y);
                            let ahead = field_around(field, c, p + o, p, v);
                            let behind = field_around(field, c, p - o, p, v);
                            f = emboss(v, ahead, behind, op.v.z, c);
                        }
                        case 6u: {
                            let blurred = field_interp(field, c, p, bevel_input(v, op.v.y));
                            f = bevel(v, blurred, op.v.y);
                        }
                        case 7u: { f = gradient_map(v, c, op.v, u32(op.w.x)); }
                        case 9u: {
                            // Normal to height: the divergence of the normals' slopes, spread
                            // over each scale (one field each), summed with the scales' weights
                            // (`height_octave_weight` in filter.rs).
                            var h = 0.0;
                            let octaves = min(i32(op.v.y), HEIGHT_OCTAVES);
                            for (var k = 0; k < octaves; k = k + 1) {
                                let scale = field + u32(k);
                                let sigma = 0.5 * field_desc(scale).radius * tile_side_at(p);
                                h = h - 0.69314718 * sigma * sigma
                                    * field_interp(scale, CH_HEIGHT, p, vec4<f32>(0.0)).x;
                            }
                            h = h * op.v.x;
                            f = vec4<f32>(h, h, h, v.w);
                        }
                        default: {
                            // Height to normal: the finished height around p.
                            let hc = field_around(field, CH_HEIGHT, p, p, vec4<f32>(0.0)).x;
                            var h = vec4<f32>(hc);
                            let around = array<vec2<i32>, 4>(
                                vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1));
                            for (var k = 0; k < 4; k = k + 1) {
                                h[k] = field_around(field, CH_HEIGHT, p + around[k], p, vec4<f32>(hc)).x;
                            }
                            f = height_to_normal(v, h, op.v.x, tile_side_at(p));
                        }
                    }
                    over = vec4<f32>(f.xyz, 1.0);
                    filtered = true;
                }
            }
            case OP_CAPTURE: {
                if op.c < MAX_CAPTURES {
                    caps[op.c] = anchor_value(finish(acc_now(op.a), op.a), op.a);
                }
            }
            case OP_MASK_BLUR, OP_MASK_WARP: {
                m = mask_around(op, mask_start, i, p, m, s);
            }
            case OP_MASK_PARTS: {
                let part = textureLoad(parts, p, 0).x;
                if ((perms[op.c + part / 32u] >> (part % 32u)) & 1u) == 0u {
                    m = 0.0;
                }
            }
            default: {
                if op.code == OP_MASK_BEGIN {
                    mask_start = i;
                }
                m = mask_step(op, p, m, s);
            }
        }
        for (var k = 0u; k < select(1u, CHANNELS, group); k = k + 1u) {
            var c = op.a;
            var mode = op.b;
            var alpha = over.w * layer_opacity * layer_mask;
            if group {
                c = k;
                mode = group_mode(op, c);
                over = stack[sp][c];
                alpha = select(0.0, over.w, mode != 0u);
            }
            if alpha > 0.0 {
                let cover = acc[c].w;
                acc[c] = blend(acc[c], over, mode, alpha, c);
                if filtered && is_alone(c) {
                    acc[c].w = cover;
                }
                // WEIGHTS: if !group { weigh(c, alpha); }
            }
        }
    }
    // (It may end in a group: what is seen of it.)
    for (var c = 0u; c < CHANNELS && alone != 0u; c = c + 1u) {
        acc[c] = acc_now(c);
    }
    mreg = m;
}

// How much of each texel is each tiled material's: four in a layer of out_extras.
// WEIGHTS: @compute @workgroup_size(8, 8, 1)
// WEIGHTS: fn cs_weights(@builtin(global_invocation_id) gid: vec3<u32>) {
// WEIGHTS:     if gid.x >= params.size.x || gid.y >= params.size.y {
// WEIGHTS:         return;
// WEIGHTS:     }
// WEIGHTS:     let p = vec2<i32>(params.origin + gid.xy);
// WEIGHTS:     run_program(p, surface_at(p));
// WEIGHTS:     for (var k = 0u; k < min(textureNumLayers(out_extras), TILED / 4u); k = k + 1u) {
// WEIGHTS:         textureStore(out_extras, p, k, vec4<f32>(
// WEIGHTS:             quantize(weights[4u * k]), quantize(weights[4u * k + 1u]),
// WEIGHTS:             quantize(weights[4u * k + 2u]), quantize(weights[4u * k + 3u])));
// WEIGHTS:     }
// WEIGHTS: }



@compute @workgroup_size(8, 8, 1)
fn cs_composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.size.x || gid.y >= params.size.y {
        return;
    }
    let texel = params.origin + gid.xy;
    let p = vec2<i32>(texel);
    run_program(p, surface_at(p));

    let base = finish(acc[CH_BASE], CH_BASE).xyz;
    textureStore(out_base, p, vec4<f32>(
        quantize(linear_to_srgb(base.x)),
        quantize(linear_to_srgb(base.y)),
        quantize(linear_to_srgb(base.z)),
        1.0));
    let ao = finish(acc[CH_AO], CH_AO).x;
    let rough = finish(acc[CH_ROUGHNESS], CH_ROUGHNESS).x;
    let metal = finish(acc[CH_METALLIC], CH_METALLIC).x;
    textureStore(out_orm, p, vec4<f32>(quantize(ao), quantize(rough), quantize(metal), 1.0));
    let n = finish(acc[CH_NORMAL], CH_NORMAL).xyz * 0.5 + vec3<f32>(0.5);
    textureStore(out_normal, p, vec4<f32>(quantize(n.x), quantize(n.y), quantize(n.z), 1.0));
    textureStore(out_height, p, vec4<f32>(finish(acc[CH_HEIGHT], CH_HEIGHT).x, 0.0, 0.0, 1.0));
    for (var k = 0u; k < 12u; k = k + 1u) {
        let layer = params.extras[k / 4u][k % 4u];
        if layer != NO_LAYER {
            textureStore(out_extras, p, layer, extra_map(k));
        }
    }
}

const NO_LAYER: u32 = 0xffffffffu;

// Channel c's finished value, or what it starts at where this shader does not work it out.
fn channel(c: u32) -> vec4<f32> {
    if c < CHANNELS {
        return finish(acc[min(c, CHANNELS - 1u)], c);
    }
    return default_value(c);
}

// A colour and a value, as 8 bits hold them.
fn packed(color: u32, value: u32) -> vec4<f32> {
    let rgb = channel(color).xyz;
    return vec4<f32>(
        quantize(linear_to_srgb(rgb.x)),
        quantize(linear_to_srgb(rgb.y)),
        quantize(linear_to_srgb(rgb.z)),
        quantize(channel(value).x));
}

// The maps after the first three (cadmium_renderer::ExtraMap).
fn extra_map(k: u32) -> vec4<f32> {
    switch k {
        case 0u: { return packed(CH_EMISSIVE, CH_OPACITY); }
        case 1u: { return packed(CH_SPECULAR_COLOR, CH_SPECULAR); }
        case 2u: { return packed(CH_COAT_COLOR, CH_COAT); }
        case 3u: { return packed(CH_FUZZ_COLOR, CH_FUZZ); }
        case 4u: { return packed(CH_SUBSURFACE_COLOR, CH_SUBSURFACE); }
        case 5u: { return packed(CH_TRANSMISSION_COLOR, CH_TRANSMISSION); }
        case 6u: {
            return vec4<f32>(
                quantize(channel(CH_ANISOTROPY).x), quantize(channel(CH_ANISOTROPY_ANGLE).x),
                quantize(channel(CH_COAT_ROUGHNESS).x), quantize(channel(CH_FUZZ_ROUGHNESS).x));
        }
        case 8u, 9u, 10u, 11u: { return packed(CH_CUSTOM + k - 4u, CH_CUSTOM + k - 8u); }
        default: {
            return vec4<f32>(quantize(channel(CH_FILM).x), quantize(channel(CH_FILM_THICKNESS).x),
                0.0, 1.0);
        }
    }
}

// The normal map where height shades it (run after cs_composite has updated the height cache,
// over the changed rectangle grown by one texel).
@compute @workgroup_size(8, 8, 1)
fn cs_normal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.size.x || gid.y >= params.size.y {
        return;
    }
    let p = vec2<i32>(params.origin + gid.xy);
    run_program(p, surface_at(p));
    let n = shaded_normal(acc[CH_NORMAL], p).xyz * 0.5 + vec3<f32>(0.5);
    textureStore(out_normal, p, vec4<f32>(quantize(n.x), quantize(n.y), quantize(n.z), 1.0));
}

// One channel's finished values over the rectangle, row-major, for export.
@compute @workgroup_size(8, 8, 1)
fn cs_export(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.size.x || gid.y >= params.size.y {
        return;
    }
    let p = vec2<i32>(params.origin + gid.xy);
    run_program(p, surface_at(p));
    var v = finish(acc[params.channel], params.channel);
    if params.channel == CH_NORMAL && (params.height_scale > 0.0 || params.baked_normal != 0u) {
        v = shaded_normal(acc[CH_NORMAL], p);
    }
    if params.raw != 0u {
        v = acc[params.channel];
    }
    floats[gid.y * params.size.x + gid.x] = v;
}

// Every channel's finished value at texel `origin` (eyedropper).
@compute @workgroup_size(1, 1, 1)
fn cs_sample() {
    let p = vec2<i32>(params.origin);
    run_program(p, surface_at(p));
    for (var c = 0u; c < CHANNELS; c = c + 1u) {
        floats[c] = finish(acc[c], c);
    }
    if params.height_scale > 0.0 || params.baked_normal != 0u {
        floats[CH_NORMAL] = shaded_normal(acc[CH_NORMAL], p);
    }
}

// The texel shown by output pixel `o` of a preview or thumbnail.
fn preview_texel(o: vec2<u32>) -> vec2<i32> {
    return vec2<i32>(o * params.stride + vec2<u32>(params.stride / 2u));
}

// Mask, effect and mesh-map previews for the 2D view and mask thumbnails: runs the program
// (mask ops, or the stack up to a mask that reads it) and writes the mask register as grey (raw
// data values, like the CPU preview). Texels off the surface are dark.
@compute @workgroup_size(8, 8, 1)
fn cs_preview(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.size.x || gid.y >= params.size.y {
        return;
    }
    let o = params.origin + gid.xy;
    let p = preview_texel(o);
    let s = surface_at(p);
    run_program(p, s);
    if s.valid {
        let g = quantize(mreg);
        textureStore(out_base, vec2<i32>(o), vec4<f32>(g, g, g, 1.0));
    } else {
        textureStore(out_base, vec2<i32>(o), vec4<f32>(24.0 / 255.0, 25.0 / 255.0, 28.0 / 255.0, 1.0));
    }
}

// A layer's own content (op 0: a FILL or RASTER of the channel to show, or a PLACE and op 1 its
// TEXTURE; or a layer whose last op lays what a graph gives) over a checkerboard, so its coverage
// is visible.
@compute @workgroup_size(8, 8, 1)
fn cs_thumbnail(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.size.x || gid.y >= params.size.y {
        return;
    }
    let o = params.origin + gid.xy;
    let p = preview_texel(o);
    let checker = select(0.24, 0.16, ((o.x / 4u) + (o.y / 4u)) % 2u == 0u);
    var rgb = vec3<f32>(0.0);
    var a = 0.0;
    if params.op_count > 0u {
        var op = ops[0];
        if op.code == OP_PLACE {
            place(op, p, surface_at(p));
            op = ops[1];
            let v = layer_picture(op);
            rgb = v.xyz;
            a = v.w;
        } else if op.code == OP_FILL {
            rgb = op.v.xyz;
            a = 1.0;
        } else if op.code == OP_RASTER {
            let px = raster_load(op.c, p);
            if px.w > 1e-4 {
                rgb = px.xyz / px.w;
                a = px.w;
            }
        }
        // GRAPHS: if op.code == OP_LAYER { op = ops[params.op_count - 1u]; run_program(p, surface_at(p)); let v = graph_laid(op); rgb = v.xyz; a = v.w; }
        if !is_color(op.a) {
            rgb = vec3<f32>(rgb.x); // Scalar channel: show its value as grey.
        }
    }
    let c = rgb * a + vec3<f32>(checker) * (1.0 - a);
    textureStore(out_base, vec2<i32>(o), vec4<f32>(
        quantize(linear_to_srgb(c.x)),
        quantize(linear_to_srgb(c.y)),
        quantize(linear_to_srgb(c.z)),
        1.0));
}
