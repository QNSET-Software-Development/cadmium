// Painted height as shape: a port of FineMesh::moved (crates/mesh/src/tessellate.rs).
//
// The finer mesh has places, which its vertices share. First the heights of a Texture Set are read
// for the places that touch it (cs_read, whenever it was painted on); then every corner of every
// triangle is put where its place has moved to (cs_place).

struct Work {
    // How many there are to do; the Texture Set read; 1: its texture repeats; 0: it has no heights.
    count: u32,
    slot: u32,
    repeats: u32,
    there: u32,
};

struct Place {
    // w: its first height, as bits.
    at: vec4<f32>,
    // Which way a height of 1 moves it; w: how many heights it has, as bits.
    toward: vec4<f32>,
};

@group(0) @binding(0) var<uniform> work: Work;
// u, v, Texture Set (as bits), 0.
@group(0) @binding(1) var<storage, read> reads: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> found: array<f32>;
@group(0) @binding(3) var t_height: texture_2d<f32>;

// How far a height of 1 is, by Texture Set.
@group(0) @binding(4) var<storage, read> amounts: array<f32>;
@group(0) @binding(5) var<storage, read> places: array<Place>;
// The place of each corner.
@group(0) @binding(6) var<storage, read> corners: array<u32>;
@group(0) @binding(7) var<storage, read_write> vertices: array<f32>;

// `Vertex` of the renderer: position, normal, uv, tangent, sides.
const VERTEX_WORDS: u32 = 16u;
const MAX_READS: u32 = 32u;

fn index(group: vec3<u32>, groups: vec3<u32>, local: u32) -> u32 {
    return (group.y * groups.x + group.x) * 256u + local;
}

fn texel(p: vec2<i32>, size: vec2<i32>) -> f32 {
    var q = clamp(p, vec2<i32>(0), size - 1);
    if work.repeats != 0u {
        q = ((p % size) + size) % size;
    }
    return textureLoad(t_height, q, 0).r;
}

@compute @workgroup_size(256)
fn cs_read(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
           @builtin(local_invocation_index) local: u32) {
    let i = index(group, groups, local);
    if i >= work.count {
        return;
    }
    let r = reads[i];
    if bitcast<u32>(r.z) != work.slot {
        return;
    }
    if work.there == 0u {
        found[i] = 0.0;
        return;
    }
    let size = vec2<i32>(textureDimensions(t_height));
    let uv = select(clamp(r.xy, vec2<f32>(0.0), vec2<f32>(1.0)), fract(r.xy), work.repeats != 0u);
    let q = uv * vec2<f32>(size) - 0.5;
    let p = vec2<i32>(floor(q));
    let f = fract(q);
    let a = mix(texel(p, size), texel(p + vec2<i32>(1, 0), size), f.x);
    let b = mix(texel(p + vec2<i32>(0, 1), size), texel(p + vec2<i32>(1, 1), size), f.x);
    found[i] = mix(a, b, f.y);
}

@compute @workgroup_size(256)
fn cs_place(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
            @builtin(local_invocation_index) local: u32) {
    let i = index(group, groups, local);
    if i >= work.count {
        return;
    }
    let p = places[corners[i]];
    let first = bitcast<u32>(p.at.w);
    let count = min(bitcast<u32>(p.toward.w), MAX_READS);
    var sum = 0.0;
    for (var k = 0u; k < count; k = k + 1u) {
        sum += found[first + k] * amounts[bitcast<u32>(reads[first + k].z)];
    }
    let at = p.at.xyz + p.toward.xyz * (sum / f32(max(count, 1u)));
    vertices[i * VERTEX_WORDS] = at.x;
    vertices[i * VERTEX_WORDS + 1u] = at.y;
    vertices[i * VERTEX_WORDS + 2u] = at.z;
}
