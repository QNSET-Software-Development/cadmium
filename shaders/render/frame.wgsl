// What every pass over the scene is given: the camera, the light and the environment
// (crates/renderer/src/lib.rs, `FrameUniform`).
//
// Shadows: the main light's from one shadow map; the environment's from up to 32 small ones,
// which say how much of its light reaches a point.

struct Frame {
    view_proj: mat4x4<f32>,
    // Of the view with perspective (also when the view has none): what the background shows.
    inv_view_proj: mat4x4<f32>,
    // xyz = the camera; w = 1 when the view has no perspective.
    eye: vec4<f32>,
    // Towards the viewer, for a view without perspective.
    backward: vec4<f32>,
    // Brush cursors: xyz = center (world), w = radius. Entry 0 is the brush itself, the rest
    // are its symmetric copies; grid_extent.y says how many are in use.
    brushes: array<vec4<f32>, 16>,
    // x = view mode, y = exposure (linear multiplier), z = environment intensity, w = grid opacity
    params: vec4<f32>,
    // Main light. xyz = towards it.
    key_dir: vec4<f32>,
    // rgb = its light; w = the light from behind (studio), as a factor.
    key_color: vec4<f32>,
    // xyz = grid center (on the ground plane), w = cell size
    grid: vec4<f32>,
    // x = grid half extent, y = number of brush cursors
    grid_extent: vec4<f32>,
    // xy = cosine and sine of the environment's turn; z = pictures of reflections after the
    // first; w = the background's blur, as one of those pictures.
    environment: vec4<f32>,
    // rgb = colour; w: 0 = dark, 1 = the environment, 2 = the colour.
    background: vec4<f32>,
    // rgb = colour of the wireframe; w = its opacity (0: none).
    wire: vec4<f32>,
    // x = how dark shadows are; y = the blur of the main light's (texture coordinates);
    // z = lights of the environment in use; w = 1 when the main light throws a shadow.
    shadow: vec4<f32>,
    // World units: how far points are moved off the surface before they are looked up, x for the
    // main light's map, y for the environment's; z = the depth the maps hold; w = the radius of
    // the model.
    shadow_offset: vec4<f32>,
    key_view: mat4x4<f32>,
    ambient_views: array<mat4x4<f32>, 32>,
    // xyz = towards the light, w = its share.
    ambient: array<vec4<f32>, 32>,
    // x = the display transform (display.wgsl); y = 1: it is applied later, with the effects;
    // z = the length of a unit of the model in centimetres; w = the largest of a picture's sides
    // in pixels.
    display: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var t_reflections: texture_2d<f32>;
@group(0) @binding(2) var t_matt: texture_2d<f32>;
@group(0) @binding(3) var s_environment: sampler;
@group(0) @binding(4) var t_key_shadow: texture_depth_2d;
@group(0) @binding(5) var t_ambient_shadows: texture_depth_2d_array;
@group(0) @binding(6) var s_shadow: sampler_comparison;
// What highlights send back of light from everywhere (openpbr.rs, `ALBEDO`).
@group(0) @binding(7) var t_albedo: texture_2d<f32>;
@group(0) @binding(8) var s_table: sampler;
// The display transform as a table (display.wgsl).
@group(0) @binding(9) var t_display: texture_3d<f32>;

fn albedo_table(cosine: f32, roughness: f32) -> vec3<f32> {
    return textureSampleLevel(t_albedo, s_table, vec2<f32>(sqrt(clamp(cosine, 0.0, 1.0)), roughness), 0.0).xyz;
}

// ---------------------------------------------------------------------------------------------
// Environment

// Where a direction is in the environment's pictures (environment.rs `coords`), turned with it.
fn panorama(d: vec3<f32>) -> vec2<f32> {
    let c = frame.environment.x;
    let s = frame.environment.y;
    let t = vec3<f32>(c * d.x + s * d.z, d.y, c * d.z - s * d.x);
    return vec2<f32>(atan2(t.x, -t.z) / (2.0 * PI) + 0.5, 0.5 - asin(clamp(t.y, -1.0, 1.0)) / PI);
}

// The environment as a surface of the given picture's roughness reflects it.
fn reflection(d: vec3<f32>, level: f32) -> vec3<f32> {
    return textureSampleLevel(t_reflections, s_environment, panorama(d), level).rgb;
}

// The light a matt white surface facing `n` sends back.
fn matt(n: vec3<f32>) -> vec3<f32> {
    return textureSampleLevel(t_matt, s_environment, panorama(n), 0.0).rgb;
}

// ---------------------------------------------------------------------------------------------
// Shadows

// Where `p` is in a shadow map: texture coordinates and depth (what is past the far side is as
// far as can be: nothing there is in the way).
fn in_light(view: mat4x4<f32>, p: vec3<f32>) -> vec3<f32> {
    let q = view * vec4<f32>(p, 1.0);
    return vec3<f32>(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5, min(q.z, 1.0));
}

// How much of the main light reaches `p` (1: all of it).
fn key_shadow(p: vec3<f32>, n: vec3<f32>) -> f32 {
    if frame.shadow.w == 0.0 {
        return 1.0;
    }
    let q = in_light(frame.key_view, p + n * frame.shadow_offset.x);
    var lit = 0.0;
    var all = 0.0;
    for (var y = -2; y <= 2; y = y + 1) {
        for (var x = -2; x <= 2; x = x + 1) {
            let o = vec2<f32>(f32(x), f32(y));
            let w = (3.0 - abs(o.x)) * (3.0 - abs(o.y));
            lit += w * textureSampleCompareLevel(t_key_shadow, s_shadow, q.xy + o * frame.shadow.y, q.z);
            all += w;
        }
    }
    return mix(1.0, lit / all, frame.shadow.x);
}

// A number in 0 to 1 for a pixel, spread evenly among its neighbours (Jimenez's gradient noise).
fn dither(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(floor(pixel), vec2<f32>(0.06711056, 0.00583715))));
}

// How much of the environment's light reaches a surface at `p` facing `n`. Each of its lights
// stands for a part of the sky about 0.6 across, so its shadow gets softer the further what
// throws it is away: points around `p` (on the surface, no further than `widest`) are looked up,
// others for every pixel.
fn ambient_shadow(p: vec3<f32>, n: vec3<f32>, widest: f32, pixel: vec2<f32>) -> f32 {
    let count = min(u32(frame.shadow.z), 32u);
    if count == 0u {
        return 1.0;
    }
    let at = p + n * frame.shadow_offset.y;
    let u = normalize(cross(n, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.7)));
    let v = cross(n, u);
    let noise = dither(pixel);
    let size = vec2<f32>(textureDimensions(t_ambient_shadows));
    var lit = 0.0;
    var all = 0.0;
    for (var k = 0u; k < count; k = k + 1u) {
        let w = max(dot(n, frame.ambient[k].xyz), 0.0) * frame.ambient[k].w;
        let turn = 2.0 * PI * noise + 2.399963 * f32(k);
        let away = sqrt(fract(noise * 7.0 + 0.618034 * f32(k)));
        let step = (u * cos(turn) + v * sin(turn)) * away;
        // What is in the way, and how far off it is.
        let first = in_light(frame.ambient_views[k], at + step * widest);
        let texel = vec2<i32>(clamp(first.xy, vec2<f32>(0.0), vec2<f32>(0.9999)) * size);
        let gap = max(first.z - textureLoad(t_ambient_shadows, texel, i32(k), 0), 0.0) * frame.shadow_offset.z;
        let spread = step * clamp(gap * 0.3, frame.shadow_offset.y, widest);
        let a = in_light(frame.ambient_views[k], at + spread);
        let b = in_light(frame.ambient_views[k], at - spread);
        lit += w * 0.5 * (textureSampleCompareLevel(t_ambient_shadows, s_shadow, a.xy, i32(k), a.z)
            + textureSampleCompareLevel(t_ambient_shadows, s_shadow, b.xy, i32(k), b.z));
        all += w;
    }
    if all < 1e-4 {
        return 1.0;
    }
    return mix(1.0, lit / all, frame.shadow.x);
}
