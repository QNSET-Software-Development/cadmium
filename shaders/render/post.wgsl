// What happens to the scene's light between the scene and the screen, one full-screen pass after
// another (crates/renderer/src/post.rs runs those that are on):
//   resolve    the four samples of each pixel become one, bright ones weighing less
//   scatter    light under surfaces spreads (subsurface scattering)
//   over       what is drawn in front (glass) goes over what is behind it
//   blurry     how far each part of the picture is out of focus; focus: the blur itself
//   down, up   the pyramid that bloom (and rough glass) are made of; streak: glare's rays
//   develop    lens, exposure, colours, the display transform, vignette and grain
//   lay        overlays go on top
// Put after display.wgsl's functions, without frame.wgsl. Nothing is done more often than a small constant says.

struct Effects {
    // xy: the picture in pixels; zw: a pixel.
    size: vec4<f32>,
    // Of the projection: distance = (x - d y) / (d z - w) for depth d.
    depth: vec4<f32>,
    // Bloom: strength, what light it starts at, how far it reaches; w = levels of the pyramid.
    bloom: vec4<f32>,
    // Glare: strength, rays, angle, length.
    glare: vec4<f32>,
    // Focus: distance, blur (pixels, of what is far behind), the largest blur (pixels); ghosts.
    focus: vec4<f32>,
    // Vignette: strength, softness; fringes; distortion.
    lens: vec4<f32>,
    // Sharpness; grain: strength, size (pixels), seed.
    finish: vec4<f32>,
    // Colour: temperature, tint, contrast, saturation.
    grade: vec4<f32>,
    // Brightness, gamma, shadows, highlights.
    tone: vec4<f32>,
    // x = 1: the picture has no background, and keeps how far the scene covers it.
    background: vec4<f32>,
    // The display transform, the exposure; z: pixels that a length of 1 has at a distance of 1;
    // w = 1: the view has no perspective.
    show: vec4<f32>,
    // Per Texture Set (from 1): how far light gets under it.
    radius: array<vec4<f32>, 64>,
};

struct Step {
    // xy: the way (streaks); z: which level; w: how strong.
    v: vec4<f32>,
};

@group(0) @binding(0) var<uniform> fx: Effects;
@group(0) @binding(1) var<uniform> step: Step;
@group(0) @binding(2) var s_clamp: sampler;
@group(0) @binding(3) var t_a: texture_2d<f32>;
@group(0) @binding(4) var t_b: texture_2d<f32>;
@group(0) @binding(5) var t_c: texture_2d<f32>;
@group(0) @binding(6) var t_d: texture_2d<f32>;
@group(0) @binding(7) var t_light4: texture_multisampled_2d<f32>;
@group(0) @binding(8) var t_under4: texture_multisampled_2d<f32>;
@group(0) @binding(9) var t_depth4: texture_depth_multisampled_2d;
@group(0) @binding(10) var t_display: texture_3d<f32>;
@group(0) @binding(11) var s_table: sampler;

// What was traced (trace.wgsl): light with how far each pixel is covered, summed over samples.
struct Sum {
    light: vec4<f32>,
    count: f32,
    distance: f32,
    // What taking the noise out goes by (denoise.rs): squares of how bright each sample was,
    // summed; the middle of the normals met first, packed; what is painted there, summed, w: over
    // how many.
    squares: f32,
    normal: u32,
    albedo: vec4<f32>,
};
@group(0) @binding(12) var<storage, read> sums: array<Sum>;

struct V {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> V {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return V(vec4<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0), p);
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Evenly spread numbers for the pixels (Jimenez's gradient noise).
fn noise(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(floor(pixel), vec2<f32>(0.06711056, 0.00583715))));
}

// How far off what has depth d is.
fn distance_of(d: f32) -> f32 {
    return (fx.depth.x - d * fx.depth.y) / (d * fx.depth.z - fx.depth.w);
}

// ---- Resolve -----------------------------------------------------------------------------------

struct Resolved {
    @location(0) light: vec4<f32>,
    @location(1) depth: vec4<f32>,
};

struct ResolvedUnder {
    @location(0) light: vec4<f32>,
    @location(1) depth: vec4<f32>,
    // Light under surfaces; w: the Texture Set.
    @location(2) under: vec4<f32>,
};

// (A bright sample beside dark ones would make the edge as jagged as without samples.)
fn resolve_light(p: vec2<i32>) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    var all = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let c = textureLoad(t_light4, p, k);
        let w = 1.0 / (1.0 + luminance(c.rgb) * fx.show.y);
        sum += c * w;
        all += w;
    }
    return sum / all;
}

fn resolve_depth(p: vec2<i32>) -> f32 {
    var d = 1.0;
    for (var k = 0; k < 4; k = k + 1) {
        d = min(d, textureLoad(t_depth4, p, k));
    }
    return d;
}

@fragment
fn fs_resolve(i: V) -> Resolved {
    let p = vec2<i32>(i.clip.xy);
    return Resolved(resolve_light(p), vec4<f32>(resolve_depth(p), 0.0, 0.0, 1.0));
}

@fragment
fn fs_resolve_under(i: V) -> ResolvedUnder {
    let p = vec2<i32>(i.clip.xy);
    var under = vec4<f32>(0.0);
    for (var k = 0; k < 4; k = k + 1) {
        let c = textureLoad(t_under4, p, k);
        under = vec4<f32>(under.rgb + c.rgb * 0.25, max(under.w, c.w));
    }
    return ResolvedUnder(resolve_light(p), vec4<f32>(resolve_depth(p), 0.0, 0.0, 1.0), under);
}

// What was traced, as light and depth.
@fragment
fn fs_gather(i: V) -> Resolved {
    let p = vec2<u32>(i.clip.xy);
    let s = sums[p.y * u32(fx.size.x) + p.x];
    var d = 1.0;
    if s.distance > 0.0 {
        // (How far along the ray, as how far from the camera.)
        let off = (i.clip.xy - 0.5 * fx.size.xy) / fx.show.z;
        let z = s.distance * select(1.0 / sqrt(1.0 + dot(off, off)), 1.0, fx.show.w > 0.5);
        d = clamp((fx.depth.x + z * fx.depth.w) / (z * fx.depth.z + fx.depth.y), 0.0, 1.0);
    }
    return Resolved(s.light / max(s.count, 1.0), vec4<f32>(d, 0.0, 0.0, 1.0));
}

// ---- Subsurface scattering ---------------------------------------------------------------------

// Christensen and Burley's spread of light that comes out r away from where it went in, by d (for
// each colour), without a constant factor.
fn spread(r: f32, d: vec3<f32>) -> vec3<f32> {
    let e = exp(-vec3<f32>(r) / (3.0 * d));
    return (e * e * e + e) / (d * max(r, 1e-6));
}

const SCATTER_TAPS: u32 = 40u;

// t_a: light; t_b: depth; t_c: light under surfaces.
@fragment
fn fs_scatter(i: V) -> @location(0) vec4<f32> {
    let p = vec2<i32>(i.clip.xy);
    let light = textureLoad(t_a, p, 0);
    let here = textureLoad(t_c, p, 0);
    let number = u32(here.w + 0.5);
    if number == 0u {
        return light;
    }
    let radius = fx.radius[min(number, 63u)].xyz;
    let z = distance_of(textureLoad(t_b, p, 0).x);
    let scale = fx.show.z * select(1.0 / max(z, 1e-6), 1.0, fx.show.w > 0.5);
    // (The radius is how far light goes between two scatterings, as in trace.wgsl. In theory the
    // spread's d is about 1/1.3 of that; what is only seen on the screen shines too far into the
    // shadow then. This is nearest to traced pictures.)
    let d = max(radius, vec3<f32>(1e-6)) / 2.2;
    let widest = max(d.x, max(d.y, d.z));
    if widest * 3.5 * scale < 0.5 {
        return light + vec4<f32>(here.rgb, 0.0);
    }
    let size = vec2<i32>(fx.size.xy);
    var sum = vec3<f32>(0.0);
    var all = vec3<f32>(0.0);
    let turn = 6.2831853 * noise(i.clip.xy);
    let first = noise(i.clip.yx + 17.0);
    for (var k = 0u; k < SCATTER_TAPS; k = k + 1u) {
        // Places as far off as the widest colour's light gets (its spread's inverse).
        let u = 1.0 - (f32(k) + first) / f32(SCATTER_TAPS) * 0.995;
        let g = 1.0 + 4.0 * u * (2.0 * u + sqrt(1.0 + 4.0 * u * u));
        let n = pow(g, -1.0 / 3.0);
        let c = 1.0 + g * n * n + n;
        let r = 3.0 * log(c / (4.0 * u)) * widest;
        let a = turn + 2.3999632 * f32(k);
        let at = p + vec2<i32>(round(vec2<f32>(cos(a), sin(a)) * min(r * scale, 0.3 * fx.size.y)));
        if any(at < vec2<i32>(0)) || any(at >= size) {
            continue;
        }
        let there = textureLoad(t_c, at, 0);
        if u32(there.w + 0.5) != number {
            continue;
        }
        let away = distance_of(textureLoad(t_b, at, 0).x) - z;
        let far = sqrt(r * r + away * away);
        let w = spread(far, d) / max(spread(r, vec3<f32>(widest)).x, 1e-20);
        sum += there.rgb * w;
        all += w;
    }
    let spread_light = select(here.rgb, sum / max(all, vec3<f32>(1e-20)), all > vec3<f32>(1e-12));
    return light + vec4<f32>(spread_light, 0.0);
}

// t_a: what is behind; t_b: what is in front, as light with how far it covers.
@fragment
fn fs_over(i: V) -> @location(0) vec4<f32> {
    let p = vec2<i32>(i.clip.xy);
    let front = textureLoad(t_b, p, 0);
    return front + textureLoad(t_a, p, 0) * (1.0 - front.a);
}

// ---- Depth of field ----------------------------------------------------------------------------

// How large the blur of what has depth d is, in pixels: below 0 in front of the focus.
fn blur_of(d: f32) -> f32 {
    let z = select(distance_of(min(d, 0.999999)), 1e9, d >= 1.0);
    let b = fx.focus.y * (1.0 - fx.focus.x / max(z, 1e-6));
    return clamp(b, -fx.focus.z, fx.focus.z);
}

const TILE: i32 = 16;

// The largest blur of each tile of the picture... (t_b: depth)
@fragment
fn fs_blurry(i: V) -> @location(0) vec4<f32> {
    let first = vec2<i32>(i.clip.xy) * TILE;
    let last = vec2<i32>(fx.size.xy) - 1;
    var most = 0.0;
    for (var y = 0; y < 8; y = y + 1) {
        for (var x = 0; x < 8; x = x + 1) {
            let p = min(first + vec2<i32>(x, y) * 2, last);
            most = max(most, abs(blur_of(textureLoad(t_b, p, 0).x)));
        }
    }
    return vec4<f32>(most, 0.0, 0.0, 1.0);
}

const FOCUS_TAPS: u32 = 64u;

// t_a: light; t_b: depth; t_c: the largest blurs.
@fragment
fn fs_focus(i: V) -> @location(0) vec4<f32> {
    let p = vec2<i32>(i.clip.xy);
    let here = textureLoad(t_a, p, 0);
    let tiles = vec2<i32>(textureDimensions(t_c)) - 1;
    // What blurs over this pixel may be some tiles off.
    var reach = 0.0;
    let around = i32(ceil(fx.focus.z / f32(TILE)));
    let apart = max(1, (around + 1) / 2);
    for (var y = -2; y <= 2; y = y + 1) {
        for (var x = -2; x <= 2; x = x + 1) {
            let t = clamp(p / TILE + vec2<i32>(x, y) * apart, vec2<i32>(0), tiles);
            let b = textureLoad(t_c, t, 0).x;
            let off = max(f32(max(abs(x), abs(y)) * apart - 1), 0.0) * f32(TILE);
            reach = max(reach, select(0.0, b, b >= off));
        }
    }
    if reach < 0.75 {
        return here;
    }
    let own = blur_of(textureLoad(t_b, p, 0).x);
    let turn = 6.2831853 * noise(i.clip.xy);
    var sum = here;
    var all = 1.0;
    let size = vec2<i32>(fx.size.xy);
    for (var k = 0u; k < FOCUS_TAPS; k = k + 1u) {
        let r = reach * sqrt((f32(k) + 0.5) / f32(FOCUS_TAPS));
        let a = turn + 2.3999632 * f32(k);
        let at = clamp(p + vec2<i32>(round(vec2<f32>(cos(a), sin(a)) * r)), vec2<i32>(0), size - 1);
        let c = textureLoad(t_a, at, 0);
        var b = blur_of(textureLoad(t_b, at, 0).x);
        // (What is behind does not blur over what is sharp in front of it.)
        b = select(abs(b), min(abs(b), 2.0 * abs(own)), b > own);
        let m = smoothstep(r - 0.5, r + 0.5, b);
        sum += mix(sum / all, c, m);
        all += 1.0;
    }
    return sum / all;
}

// ---- Bloom, glare, and what rough glass sees ---------------------------------------------------

// Light brighter than the threshold (t_a), and never so bright that one pixel flickers.
@fragment
fn fs_bright(i: V) -> @location(0) vec4<f32> {
    var sum = vec3<f32>(0.0);
    var all = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let o = vec2<f32>(f32(k & 1), f32(k >> 1u)) - 0.5;
        let c = textureSampleLevel(t_a, s_clamp, i.uv + o * fx.size.zw * 2.0, 0.0).rgb * fx.show.y;
        let w = 1.0 / (1.0 + luminance(c));
        sum += c * w;
        all += w;
    }
    let c = sum / all;
    let l = max(c.r, max(c.g, c.b));
    let start = fx.bloom.y;
    let knee = max(0.5 * start, 1e-4);
    let soft = clamp(l - start + knee, 0.0, 2.0 * knee);
    let w = max(soft * soft / (4.0 * knee), l - start) / max(l, 1e-4);
    return vec4<f32>(min(c * w, vec3<f32>(400.0)), 1.0);
}

// Half the size: the mean of four texels.
@fragment
fn fs_half(i: V) -> @location(0) vec4<f32> {
    return textureSampleLevel(t_a, s_clamp, i.uv, 0.0);
}

// Half the size (Jimenez's 13 looks).
@fragment
fn fs_down(i: V) -> @location(0) vec4<f32> {
    let t = 1.0 / vec2<f32>(textureDimensions(t_a));
    var sum = textureSampleLevel(t_a, s_clamp, i.uv, 0.0) * 0.125;
    for (var k = 0; k < 4; k = k + 1) {
        let s = vec2<f32>(f32(k & 1), f32(k >> 1u)) * 2.0 - 1.0;
        let side = select(vec2<f32>(0.0, s.x), vec2<f32>(s.x, 0.0), k < 2);
        sum += textureSampleLevel(t_a, s_clamp, i.uv + s * t, 0.0) * 0.125;
        sum += textureSampleLevel(t_a, s_clamp, i.uv + s * 2.0 * t, 0.0) * 0.03125;
        sum += textureSampleLevel(t_a, s_clamp, i.uv + side * 2.0 * t, 0.0) * 0.0625;
    }
    return sum;
}

// Twice the size, softly, added to the level above it (t_a: the smaller one, t_b: that level).
@fragment
fn fs_up(i: V) -> @location(0) vec4<f32> {
    let t = 1.0 / vec2<f32>(textureDimensions(t_a));
    var sum = vec4<f32>(0.0);
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let w = f32((2 - abs(x)) * (2 - abs(y))) / 16.0;
            sum += textureSampleLevel(t_a, s_clamp, i.uv + vec2<f32>(f32(x), f32(y)) * t, 0.0) * w;
        }
    }
    let above = textureSampleLevel(t_b, s_clamp, i.uv, 0.0);
    return mix(above, sum, step.v.w);
}

// A ray of light along step.v.xy (pixels of t_a), one of a few passes that each reach four times
// as far as the last; z: how fast it fades.
@fragment
fn fs_streak(i: V) -> @location(0) vec4<f32> {
    let t = 1.0 / vec2<f32>(textureDimensions(t_a));
    var sum = vec3<f32>(0.0);
    var all = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let w = pow(step.v.z, f32(k));
        sum += textureSampleLevel(t_a, s_clamp, i.uv + step.v.xy * t * f32(k), 0.0).rgb * w;
        all += w;
    }
    return vec4<f32>(sum / all, 1.0);
}

// The rays added up (blended one by one).
@fragment
fn fs_add(i: V) -> @location(0) vec4<f32> {
    return vec4<f32>(textureSampleLevel(t_a, s_clamp, i.uv, 0.0).rgb * step.v.w, 1.0);
}

// ---- Develop -----------------------------------------------------------------------------------

// Where the lens sees the point uv of the picture.
fn bent(uv: vec2<f32>, k: f32) -> vec2<f32> {
    let aspect = vec2<f32>(fx.size.x / fx.size.y, 1.0);
    let q = (uv - 0.5) * aspect;
    let r2 = dot(q, q);
    // (Nothing outside the picture is asked for.)
    let corner = dot(aspect, aspect) * 0.25;
    let s = select((1.0 + k * r2) / (1.0 + k * corner), 1.0 + k * r2, k < 0.0);
    return q * s / aspect + 0.5;
}

fn light_at(uv: vec2<f32>) -> vec4<f32> {
    let k = fx.lens.w;
    let fringe = fx.lens.z;
    if fringe <= 0.0 {
        return textureSampleLevel(t_a, s_clamp, bent(uv, k), 0.0);
    }
    // Colours are bent a little differently: a few looks along the way from red to blue.
    var sum = vec4<f32>(0.0);
    var all = vec4<f32>(0.0);
    for (var j = 0; j < 8; j = j + 1) {
        let t = (f32(j) + 0.5) / 8.0;
        let w = vec4<f32>(max(1.0 - 2.0 * t, 0.0), 1.0 - abs(2.0 * t - 1.0), max(2.0 * t - 1.0, 0.0), 0.5);
        let at = bent(uv, k);
        sum += textureSampleLevel(t_a, s_clamp, 0.5 + (at - 0.5) * (1.0 - fringe * (t - 0.5)), 0.0) * w;
        all += w;
    }
    return sum / all;
}

// The factors that light of another temperature, and a tint, multiply by.
fn balance(temperature: f32, tint: f32) -> vec3<f32> {
    let warm = vec3<f32>(1.0 + 0.35 * temperature, 1.0, 1.0 - 0.45 * temperature);
    let green = vec3<f32>(1.0 + 0.15 * tint, 1.0 - 0.2 * tint, 1.0 + 0.15 * tint);
    let c = max(warm * green, vec3<f32>(0.0));
    return c / max(luminance(c), 1e-3);
}

fn graded(c: vec3<f32>) -> vec3<f32> {
    var x = c * balance(fx.grade.x, fx.grade.y) * fx.tone.x;
    // Shadows and highlights, each more or less of its own.
    let l = luminance(x);
    let dark = 1.0 / (1.0 + pow(l / 0.18, 1.5));
    x = x * mix(1.0, fx.tone.z, dark) * mix(1.0, fx.tone.w, 1.0 - 1.0 / (1.0 + pow(l / 1.0, 1.5)));
    // Contrast about middle grey, in stops.
    let g = max(x, vec3<f32>(0.0)) / 0.18;
    x = 0.18 * pow(g, vec3<f32>(fx.grade.z));
    x = max(mix(vec3<f32>(luminance(x)), x, fx.grade.w), vec3<f32>(0.0));
    return x;
}

// t_a: light; t_b: bloom; t_c: glare; t_d: the backdrop, as it is shown.
@fragment
fn fs_develop(i: V) -> @location(0) vec4<f32> {
    var c = light_at(i.uv);
    if fx.finish.x > 0.0 {
        // Sharpened against its four neighbours, and kept between the darkest and the brightest.
        var low = c.rgb;
        var high = c.rgb;
        var round = vec3<f32>(0.0);
        for (var k = 0; k < 4; k = k + 1) {
            let s = f32(k & 1) * 2.0 - 1.0;
            let o = select(vec2<f32>(0.0, s), vec2<f32>(s, 0.0), k < 2);
            let n = textureSampleLevel(t_a, s_clamp, bent(i.uv, fx.lens.w) + o * fx.size.zw, 0.0).rgb;
            low = min(low, n);
            high = max(high, n);
            round += 0.25 * n;
        }
        c = vec4<f32>(clamp(c.rgb + (c.rgb - round) * fx.finish.x * 1.5, low, high), c.a);
    }
    var light = c.rgb * fx.show.y;
    if fx.bloom.x > 0.0 {
        light = light + textureSampleLevel(t_b, s_clamp, i.uv, 0.0).rgb * fx.bloom.x;
    }
    if fx.focus.w > 0.0 {
        // Reflections between the lenses: small upside-down pictures of what is bright.
        var ghosts = vec3<f32>(0.0);
        for (var k = 1; k <= 4; k = k + 1) {
            let s = 0.35 * f32(k) - 1.0 + select(0.0, 0.25, k > 2);
            let at = 0.5 - (i.uv - 0.5) * (s * 1.6 + 0.4);
            let fade = clamp(1.0 - length(at - 0.5) * 2.0, 0.0, 1.0);
            let hue = 0.5 + 0.5 * cos(vec3<f32>(0.0, 2.1, 4.2) + f32(k) * 1.7);
            ghosts += textureSampleLevel(t_b, s_clamp, at, 0.0).rgb * fade * fade * mix(vec3<f32>(1.0), hue, 0.7);
        }
        light = light + ghosts * fx.focus.w;
    }
    if fx.glare.x > 0.0 {
        light = light + textureSampleLevel(t_c, s_clamp, i.uv, 0.0).rgb * fx.glare.x;
    }
    // (What glows beside the model covers what is behind it as far as it is seen.)
    var a = c.a;
    let seen = clamp(max(light.r, max(light.g, light.b)), 0.0, 1.0);
    let bare = select(light, light / max(a, 1e-3), a > 1e-3);
    let there = max(a, seen * (1.0 - a) + a);
    var color = display_transform(graded(select(bare, light, a <= 1e-3)), u32(fx.show.x));
    color = pow(color, vec3<f32>(1.0 / max(fx.tone.y, 0.05)));
    if fx.background.x < 0.5 {
        // (Glow over the backdrop adds to it.)
        let behind = textureSampleLevel(t_d, s_clamp, i.uv, 0.0).rgb;
        color = color * max(a, seen) + behind * (1.0 - a);
        a = 1.0;
    } else {
        a = there;
    }
    if fx.lens.x > 0.0 {
        let q = (i.uv - 0.5) * 1.41421356;
        let r = length(q);
        color = color * (1.0 - fx.lens.x * smoothstep(1.0 - fx.lens.y, 1.0 + 0.4 * fx.lens.y, r));
    }
    if fx.finish.y > 0.0 {
        let cell = floor(i.clip.xy / max(fx.finish.z, 1.0)) + fx.finish.w;
        let n = fract(sin(dot(cell, vec2<f32>(12.9898, 78.233))) * 43758.5453)
            + fract(sin(dot(cell, vec2<f32>(39.3468, 11.135))) * 24634.6345) - 1.0;
        let l = luminance(color);
        color = max(color + n * fx.finish.y * 0.25 * sqrt(max(l, 0.0)) * (1.0 - 0.5 * l), vec3<f32>(0.0));
    }
    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), a);
}

// t_a: overlays, with how far they cover.
@fragment
fn fs_lay(i: V) -> @location(0) vec4<f32> {
    return textureLoad(t_a, vec2<i32>(i.clip.xy), 0);
}
