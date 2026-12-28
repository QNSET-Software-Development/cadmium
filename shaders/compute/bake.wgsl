// Mesh-map baking on the GPU: a port of cadmium_baking::projection (the per-texel pass:
// projection of the high poly, ambient occlusion and thickness). Every function mirrors its CPU
// counterpart so the results agree to float precision (and ray hit counts to grazing hits).

struct Params {
    // Texels in this dispatch, and the first one's index in `texels`.
    count: u32,
    first: u32,
    // Anti-aliasing samples per texel side.
    k: u32,
    flags: u32,
    // Texture size (for anti-aliasing offsets).
    width: u32,
    height: u32,
    ao_rays: u32,
    th_rays: u32,
    // Model size; frontal and rear ray reach; occlusion and thickness distances (world units).
    size: f32,
    frontal: f32,
    rear: f32,
    ao_dist: f32,
    th_dist: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

const HIGH: u32 = 1u;
const CAGE: u32 = 2u;
const AVERAGED: u32 = 4u;
const FRONT_ONLY: u32 = 8u;
const AO: u32 = 16u;
const THICKNESS: u32 = 32u;
// High-poly corner colours are linear vertex colours (else sRGB constants).
const LINEAR_IDS: u32 = 64u;

struct TexelIn {
    texel: u32,
    tri: u32,
    _pad0: u32,
    _pad1: u32,
    // xyz: the texel's place in its triangle. w: how far the skew map turns its rays towards
    // the face's own normal (0: not at all).
    bary: vec4<f32>,
    // The texel's surface attributes (exact for one sample per texel).
    position: vec4<f32>,
    normal: vec4<f32>,
};

struct LowTri {
    // Vertex indices and the source object.
    idx: vec4<u32>,
    uv01: vec4<f32>,
    uv2: vec4<f32>,
    t0: vec4<f32>,
    t1: vec4<f32>,
    t2: vec4<f32>,
    // ID colour when the paint mesh is its own source (sRGB).
    id: vec4<f32>,
};

struct LowVert {
    position: vec4<f32>,
    normal: vec4<f32>,
    averaged: vec4<f32>,
    cage: vec4<f32>,
};

struct BvhNode {
    min: vec3<f32>,
    // Leaf: first primitive slot. Interior: left child (right = left + 1). Absolute indices.
    start: u32,
    max: vec3<f32>,
    count: u32,
};

struct Prim {
    // xyz: vertex; a.w: the high-poly (or paint-mesh) triangle (bits).
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
};

struct HighTri {
    // Corner normals; (n0.w, n1.w, n2.w): the face normal (where the corners have none).
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
};

struct Out {
    normal: u32,
    world_normal: u32,
    // sRGB ID colour, 8 bits per channel (r in the low byte).
    id: u32,
    // Tangent-space bent normal (oct_encode16).
    bent_normal: u32,
    // xyz: world position; w: signed height (world units).
    position: vec4<f32>,
    // x: occlusion; y: thickness; z: opacity (fraction of samples that found the high poly).
    traced: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> texels: array<TexelIn>;
@group(0) @binding(2) var<storage, read> low_tris: array<LowTri>;
@group(0) @binding(3) var<storage, read> low_verts: array<LowVert>;
@group(0) @binding(4) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(5) var<storage, read> prims: array<Prim>;
// Per BVH: (root node, primitive count, 0, 0). BVH 0 is what occlusion is traced against and
// projection rays hit when not matching by name (the high poly, or the paint mesh); BVHs 1..
// are name groups.
@group(0) @binding(6) var<storage, read> bvhs: array<vec4<u32>>;
// Per paint-mesh object: the BVH its projection rays are cast against (0xffffffff: none).
@group(0) @binding(7) var<storage, read> groups: array<u32>;
@group(0) @binding(8) var<storage, read> high_tris: array<HighTri>;
@group(0) @binding(9) var<storage, read_write> outs: array<Out>;

const NONE: u32 = 0xffffffffu;

// ---- Small ports of glam ---------------------------------------------------------------------

fn normalize_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len = length(v);
    if len > 0.0 && len < 3.0e38 {
        return v / len;
    }
    return fallback;
}

fn sign_bit(x: f32) -> f32 {
    return select(1.0, -1.0, (bitcast<u32>(x) & 0x80000000u) != 0u);
}

// glam's Vec3::any_orthonormal_pair (f32::signum is -1 for -0).
fn orthonormal_pair(n: vec3<f32>) -> array<vec3<f32>, 2> {
    let s = sign_bit(n.z);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return array<vec3<f32>, 2>(
        vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x),
        vec3<f32>(b, s + n.y * n.y * a, -n.y),
    );
}

fn any_orthonormal(n: vec3<f32>) -> vec3<f32> {
    return orthonormal_pair(n)[0];
}

// ---- Sampling (port of cadmium_baking::{hash, cosine_direction}) ---------------------------

fn hash(x0: u32) -> u32 {
    var x = x0;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    return x ^ (x >> 16u);
}

fn cosine_direction(n_dir: vec3<f32>, i: u32, n: u32, seed: u32) -> vec3<f32> {
    let rot1 = f32(hash(seed)) / 4294967295.0;
    let rot2 = f32(hash(seed ^ 0x9e3779b9u)) / 4294967295.0;
    let u1 = fract((f32(i) + 0.5) / f32(n) + rot1);
    let u2 = fract(f32(reverseBits(i)) / 4294967296.0 + rot2);
    let r = sqrt(u1);
    let phi = 6.2831855 * u2;
    let local = vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u1, 0.0)));
    let tb = orthonormal_pair(n_dir);
    return normalize_or(tb[0] * local.x + tb[1] * local.y + n_dir * local.z, n_dir);
}

// ---- Ray casting (port of cadmium_mesh::bvh) ------------------------------------------------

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

struct TriHit {
    t: f32,
    bary: vec3<f32>,
    front: bool,
};

// Moller-Trumbore, two-sided. t < 0: missed.
fn ray_triangle(origin: vec3<f32>, dir: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> TriHit {
    var miss = TriHit(-1.0, vec3<f32>(0.0), false);
    let e1 = b - a;
    let e2 = c - a;
    let p = cross(dir, e2);
    let det = dot(e1, p);
    if abs(det) < 1e-12 {
        return miss;
    }
    let inv = 1.0 / det;
    let s = origin - a;
    let u = dot(s, p) * inv;
    if u < 0.0 || u > 1.0 {
        return miss;
    }
    let q = cross(s, e1);
    let v = dot(dir, q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return miss;
    }
    let t = dot(e2, q) * inv;
    if t > 1e-7 {
        return TriHit(t, vec3<f32>(1.0 - u - v, u, v), det > 0.0);
    }
    return miss;
}

struct Hit {
    found: bool,
    // The triangle stored with the primitive.
    tri: u32,
    t: f32,
    bary: vec3<f32>,
    front: bool,
};

const STACK: u32 = 64u;

fn intersect(bvh: u32, origin: vec3<f32>, dir: vec3<f32>, t_max: f32) -> Hit {
    var hit = Hit(false, 0u, 0.0, vec3<f32>(0.0), false);
    let info = bvhs[bvh];
    if info.y == 0u {
        return hit;
    }
    let inv_dir = 1.0 / dir;
    var t_best = t_max;
    var stack: array<u32, STACK>;
    var top = 1u;
    stack[0] = info.x;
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
                if r.t > 0.0 && r.t < t_best {
                    t_best = r.t;
                    hit = Hit(true, bitcast<u32>(prim.a.w), r.t, r.bary, r.front);
                }
            }
        } else {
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

fn occluded(bvh: u32, origin: vec3<f32>, dir: vec3<f32>, t_max: f32) -> bool {
    let info = bvhs[bvh];
    if info.y == 0u {
        return false;
    }
    let inv_dir = 1.0 / dir;
    var stack: array<u32, STACK>;
    var top = 1u;
    stack[0] = info.x;
    while top > 0u {
        top = top - 1u;
        let node = nodes[stack[top]];
        if ray_entry(node, origin, inv_dir, t_max) < 0.0 {
            continue;
        }
        if node.count > 0u {
            for (var slot = node.start; slot < node.start + node.count; slot = slot + 1u) {
                let prim = prims[slot];
                let r = ray_triangle(origin, dir, prim.a.xyz, prim.b.xyz, prim.c.xyz);
                if r.t > 0.0 && r.t <= t_max {
                    return true;
                }
            }
        } else if top + 2u <= STACK {
            stack[top] = node.start;
            stack[top + 1u] = node.start + 1u;
            top = top + 2u;
        } else {
            return intersect(bvh, origin, dir, t_max).found;
        }
    }
    return false;
}

// Port of Targets::cast: the nearest (front-facing) hit within t_max.
fn cast_ray(bvh: u32, origin: vec3<f32>, dir: vec3<f32>, t_max: f32, front_only: bool) -> Hit {
    var start = 0.0;
    for (var i = 0u; i < 16u; i = i + 1u) {
        let o = origin + dir * start;
        var hit = intersect(bvh, o, dir, t_max - start);
        if !hit.found {
            return hit;
        }
        hit.t = hit.t + start;
        if hit.front || !front_only {
            return hit;
        }
        start = hit.t + max(t_max, 1e-6) * 1e-5;
        if start >= t_max {
            break;
        }
    }
    return Hit(false, 0u, 0.0, vec3<f32>(0.0), false);
}

// ---- Occlusion and thickness (ports of cadmium_baking::{occlusion, thickness}) ------------

// xyz: the sum of the unoccluded rays' directions (bent normal); w: the unoccluded fraction.
fn occlusion(p: vec3<f32>, n: vec3<f32>, first: u32, count: u32, total: u32, seed: u32) -> vec4<f32> {
    let origin = p + n * (params.size * 2e-4);
    var hits = 0u;
    var open = vec3<f32>(0.0);
    for (var i = first; i < first + count; i = i + 1u) {
        let dir = cosine_direction(n, i, total, seed);
        if occluded(0u, origin, dir, params.ao_dist) {
            hits = hits + 1u;
        } else {
            open = open + dir;
        }
    }
    return vec4<f32>(open, 1.0 - f32(hits) / f32(count));
}

fn thickness(p: vec3<f32>, n: vec3<f32>, first: u32, count: u32, total: u32, seed: u32) -> f32 {
    let origin = p - n * (params.size * 2e-4);
    var sum = 0.0;
    for (var i = first; i < first + count; i = i + 1u) {
        let dir = cosine_direction(-n, i, total, seed);
        let hit = intersect(0u, origin, dir, params.th_dist);
        sum = sum + select(params.th_dist, hit.t, hit.found);
    }
    return clamp(sum / f32(count) / params.th_dist, 0.0, 1.0);
}

// ---- The paint mesh (port of Projector::low_point) --------------------------------------------

struct LowPoint {
    tri: u32,
    p: vec3<f32>,
    n: vec3<f32>,
    geo_n: vec3<f32>,
    tangent: vec4<f32>,
    ray_n: vec3<f32>,
    cage: vec3<f32>,
    // The skew map's turn here, and the face's own normal on the shading normal's side.
    skew: f32,
    face: vec3<f32>,
};

fn face_normal(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    return normalize_or(cross(b - a, c - a), vec3<f32>(0.0));
}

fn low_point(
    tri: u32,
    w: vec3<f32>,
    exact: bool,
    ep: vec3<f32>,
    en: vec3<f32>,
    skew: f32,
) -> LowPoint {
    let lt = low_tris[tri];
    let va = low_verts[lt.idx.x];
    let vb = low_verts[lt.idx.y];
    let vc = low_verts[lt.idx.z];
    var lp: LowPoint;
    lp.tri = tri;
    lp.geo_n = va.normal.xyz * w.x + vb.normal.xyz * w.y + vc.normal.xyz * w.z;
    if exact {
        lp.p = ep;
        lp.n = en;
    } else {
        lp.n = normalize_or(
            lp.geo_n,
            face_normal(va.position.xyz, vb.position.xyz, vc.position.xyz),
        );
        lp.p = va.position.xyz * w.x + vb.position.xyz * w.y + vc.position.xyz * w.z;
    }
    if (params.flags & AVERAGED) != 0u {
        lp.ray_n = normalize_or(
            va.averaged.xyz * w.x + vb.averaged.xyz * w.y + vc.averaged.xyz * w.z,
            lp.n,
        );
    } else {
        lp.ray_n = lp.n;
    }
    // Where the skew map is painted the ray is turned towards the face's own normal.
    lp.skew = skew;
    lp.face = vec3<f32>(0.0);
    if skew > 0.0 {
        lp.face = face_normal(va.position.xyz, vb.position.xyz, vc.position.xyz);
        if dot(lp.face, lp.n) < 0.0 {
            lp.face = -lp.face;
        }
        lp.ray_n = normalize_or(mix(lp.ray_n, lp.face, skew), lp.ray_n);
    }
    lp.cage = va.cage.xyz * w.x + vb.cage.xyz * w.y + vc.cage.xyz * w.z;
    let t = lt.t0.xyz * w.x + lt.t1.xyz * w.y + lt.t2.xyz * w.z;
    lp.tangent = vec4<f32>(t, select(1.0, -1.0, lt.t0.w < 0.0));
    return lp;
}

fn perp_dot(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return a.x * b.y - a.y * b.x;
}

// Barycentric coordinates of q in a 2D triangle; w = 0 when degenerate.
fn barycentric_2d(q: vec2<f32>, t0: vec2<f32>, t1: vec2<f32>, t2: vec2<f32>) -> vec4<f32> {
    let e0 = t1 - t0;
    let e1 = t2 - t0;
    let e2 = q - t0;
    let det = perp_dot(e0, e1);
    if abs(det) < 1e-20 {
        return vec4<f32>(0.0);
    }
    let v = perp_dot(e2, e1) / det;
    let w = perp_dot(e0, e2) / det;
    return vec4<f32>(1.0 - v - w, v, w, 1.0);
}

// Port of tangent_space_normal (glam's Mat3::inverse).
fn tangent_space_normal(geo_n: vec3<f32>, tangent: vec4<f32>, world: vec3<f32>) -> vec3<f32> {
    let t = tangent.xyz;
    let b = tangent.w * cross(geo_n, t);
    let tmp0 = cross(b, geo_n);
    let tmp1 = cross(geo_n, t);
    let tmp2 = cross(t, b);
    let det = dot(geo_n, tmp2);
    if abs(det) > 1e-12 {
        let inv = 1.0 / det;
        return normalize_or(
            vec3<f32>(dot(tmp0 * inv, world), dot(tmp1 * inv, world), dot(tmp2 * inv, world)),
            vec3<f32>(0.0, 0.0, 1.0),
        );
    }
    let n = normalize_or(geo_n, vec3<f32>(0.0, 0.0, 1.0));
    let tt = normalize_or(t - n * dot(n, t), any_orthonormal(n));
    let bb = cross(n, tt) * select(1.0, -1.0, tangent.w < 0.0);
    return normalize_or(
        vec3<f32>(dot(world, tt), dot(world, bb), dot(world, n)),
        vec3<f32>(0.0, 0.0, 1.0),
    );
}

// ---- Encodings (ports of cadmium_baking::maps) ---------------------------------------------

fn oct_encode16(n0: vec3<f32>) -> u32 {
    let n = n0 / max(abs(n0.x) + abs(n0.y) + abs(n0.z), 1e-20);
    var x = n.x;
    var y = n.y;
    if n.z < 0.0 {
        x = (1.0 - abs(n.y)) * select(-1.0, 1.0, n.x >= 0.0);
        y = (1.0 - abs(n.x)) * select(-1.0, 1.0, n.y >= 0.0);
    }
    let qx = u32(i32(round(clamp(x, -1.0, 1.0) * 32767.0)) + 32767);
    let qy = u32(i32(round(clamp(y, -1.0, 1.0) * 32767.0)) + 32767);
    return qx | (qy << 16u);
}

fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

// ---- The per-texel pass (port of Projector::texel) --------------------------------------------

struct Projected {
    h: vec3<f32>,
    nh: vec3<f32>,
    d: f32,
    id: vec3<f32>,
    found: bool,
};

fn project(lp: LowPoint) -> Projected {
    var origin = lp.p + lp.ray_n * params.frontal;
    var dir = -lp.ray_n;
    var t_max = params.frontal + params.rear;
    if (params.flags & CAGE) != 0u && length(lp.p - lp.cage) > params.size * 1e-6 {
        let along = lp.p - lp.cage;
        let len = length(along);
        if lp.skew > 0.0 {
            // The cage says how far out the ray starts; the skew map turns it.
            let straight = -along / len;
            let out = normalize_or(mix(straight, lp.face, lp.skew), straight);
            origin = lp.p + out * len;
            dir = -out;
        } else {
            origin = lp.cage;
            dir = along / len;
        }
        t_max = len + params.rear;
    }
    let object = low_tris[lp.tri].idx.w;
    let bvh = groups[object];
    var hit = Hit(false, 0u, 0.0, vec3<f32>(0.0), false);
    if bvh != NONE {
        hit = cast_ray(bvh, origin, dir, t_max, (params.flags & FRONT_ONLY) != 0u);
    }
    if !hit.found {
        return Projected(lp.p, lp.n, 0.0, vec3<f32>(0.0), false);
    }
    let h = origin + dir * hit.t;
    let ht = high_tris[hit.tri];
    let w = hit.bary;
    var nh = ht.n0.xyz * w.x + ht.n1.xyz * w.y + ht.n2.xyz * w.z;
    let len = length(nh);
    if len > 0.0 && len < 3.0e38 {
        nh = nh / len;
    } else {
        nh = vec3<f32>(ht.n0.w, ht.n1.w, ht.n2.w);
    }
    if !hit.front {
        nh = -nh;
    }
    let d = dot(h - lp.p, lp.ray_n);
    var id = ht.c0.xyz * w.x + ht.c1.xyz * w.y + ht.c2.xyz * w.z;
    if (params.flags & LINEAR_IDS) != 0u {
        let c = clamp(id, vec3<f32>(0.0), vec3<f32>(1.0));
        id = vec3<f32>(linear_to_srgb(c.x), linear_to_srgb(c.y), linear_to_srgb(c.z));
    } else {
        id = ht.c0.xyz;
    }
    return Projected(h, nh, d, id, true);
}

@compute @workgroup_size(64, 1, 1)
fn cs_bake(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.count {
        return;
    }
    let tin = texels[params.first + i];
    let high = (params.flags & HIGH) != 0u;
    let k = max(params.k, 1u);
    let count = k * k;
    let ao_per = max(params.ao_rays / count, 1u);
    let th_per = max(params.th_rays / count, 1u);
    var tn = vec3<f32>(0.0);
    var wn = vec3<f32>(0.0);
    var pos = vec3<f32>(0.0);
    var height = 0.0;
    var id = vec3<f32>(0.0);
    var ao = 0.0;
    var thick = 0.0;
    var opacity = 0.0;
    var bent = vec3<f32>(0.0);
    var first_n = vec3<f32>(0.0, 0.0, 1.0);
    let lt = low_tris[tin.tri];
    let center = lt.uv01.xy * tin.bary.x + lt.uv01.zw * tin.bary.y + lt.uv2.xy * tin.bary.z;
    let texel = vec2<f32>(1.0 / f32(params.width), 1.0 / f32(params.height));
    for (var s = 0u; s < count; s = s + 1u) {
        var lp: LowPoint;
        if k == 1u {
            lp = low_point(
                tin.tri,
                tin.bary.xyz,
                true,
                tin.position.xyz,
                tin.normal.xyz,
                tin.bary.w,
            );
        } else {
            let o = vec2<f32>(
                (f32(s % k) + 0.5) / f32(k) - 0.5,
                (f32(s / k) + 0.5) / f32(k) - 0.5,
            );
            let b = barycentric_2d(center + o * texel, lt.uv01.xy, lt.uv01.zw, lt.uv2.xy);
            let w = select(tin.bary.xyz, b.xyz, b.w > 0.0);
            lp = low_point(tin.tri, w, false, vec3<f32>(0.0), vec3<f32>(0.0), tin.bary.w);
        }
        if s == 0u {
            first_n = lp.n;
        }
        var pr: Projected;
        if high {
            pr = project(lp);
            tn = tn + tangent_space_normal(lp.geo_n, lp.tangent, pr.nh);
        } else {
            pr = Projected(lp.p, lp.n, 0.0, lt.id.xyz, true);
            tn = tn + vec3<f32>(0.0, 0.0, 1.0);
        }
        wn = wn + pr.nh;
        pos = pos + pr.h;
        height = height + pr.d;
        id = id + pr.id;
        opacity = opacity + select(0.0, 1.0, pr.found);
        if (params.flags & AO) != 0u {
            let o = occlusion(pr.h, pr.nh, s * ao_per, ao_per, ao_per * count, tin.texel);
            ao = ao + o.w;
            bent = bent + tangent_space_normal(lp.geo_n, lp.tangent, normalize_or(o.xyz, pr.nh));
        }
        if (params.flags & THICKNESS) != 0u {
            thick = thick + thickness(pr.h, pr.nh, s * th_per, th_per, th_per * count, tin.texel);
        }
    }
    let c = f32(count);
    let idc = clamp(id / c, vec3<f32>(0.0), vec3<f32>(1.0));
    let q = vec3<u32>(round(idc * 255.0));
    var out: Out;
    out.normal = oct_encode16(normalize_or(tn, vec3<f32>(0.0, 0.0, 1.0)));
    out.world_normal = oct_encode16(normalize_or(wn, first_n));
    out.id = q.x | (q.y << 8u) | (q.z << 16u) | (255u << 24u);
    out.bent_normal = oct_encode16(normalize_or(bent, vec3<f32>(0.0, 0.0, 1.0)));
    out.position = vec4<f32>(pos / c, height / c);
    out.traced = vec4<f32>(ao / c, thick / c, opacity / c, 0.0);
    outs[i] = out;
}
