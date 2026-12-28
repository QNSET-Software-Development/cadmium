// Blends paint that was laid out on the processor (ribbons, filled paths, warped pictures; see
// crates/painting/src/laid.rs) into the tiles of a paint raster, and keeps what was there before
// for undo.
//
// Each job is one tile of one channel: one row of workgroups. Every thread has one texel to do.

struct Job {
    // The tile painted, the tile its value from before is copied to (both in `tiles`), and the
    // tile of `paint` laid on it.
    live: u32,
    before: u32,
    paint: u32,
    // 1: takes paint away.
    erase: u32,
};

// Paint tiles: TILE^2 texels of four half floats (value * coverage, coverage), as in brush.wgsl.
@group(0) @binding(0) var<storage, read_write> tiles: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> paint: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> jobs: array<Job>;

const TILE_TEXELS: u32 = 4096u;

fn value(w: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}

@compute @workgroup_size(64, 1, 1)
fn cs_lay(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.y >= arrayLength(&jobs) || gid.x >= TILE_TEXELS {
        return;
    }
    let job = jobs[gid.y];
    let at = job.live * TILE_TEXELS + gid.x;
    let word = tiles[at];
    tiles[job.before * TILE_TEXELS + gid.x] = word;
    let laid = value(paint[job.paint * TILE_TEXELS + gid.x]);
    if laid.w <= 0.0 {
        return;
    }
    var v = value(word) * (1.0 - laid.w);
    if job.erase == 0u {
        v = v + laid;
    }
    tiles[at] = vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}
