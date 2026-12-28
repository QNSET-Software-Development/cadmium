// Viewport: background, ground (grid and shadows) and the model.
//
// The model's surface is OpenPBR (openpbr.wgsl) lit by an environment (crates/renderer/src/
// environment.rs makes its pictures: reflections for rising roughness, and the light on matt
// surfaces), a main light and, in the studio, a light from behind. It is an interactive preview;
// trace.wgsl follows the light for real.
//
// Put after frame.wgsl, display.wgsl and openpbr.wgsl. Without effects the scene is drawn as it is
// shown (fs_main); with some, as light (fs_light), and post.wgsl shows it.

// Per Texture Set maps. base: sRGB colour; orm: r = AO, g = roughness, b = metallic;
// normal: OpenGL-convention tangent-space normal, encoded.
@group(1) @binding(0) var t_base: texture_2d<f32>;
@group(1) @binding(1) var t_orm: texture_2d<f32>;
@group(1) @binding(2) var t_normal: texture_2d<f32>;
@group(1) @binding(3) var s_linear: sampler;
// The maps of the other channels (cadmium_material::ExtraMap): as colours, and as values.
@group(1) @binding(4) var t_colors: texture_2d_array<f32>;
@group(1) @binding(5) var t_values: texture_2d_array<f32>;

// What a Texture Set's surface is like all over (crates/renderer/src/maps.rs, `SurfaceUniform`).
struct SetSurface {
    // The layer of each of those maps, or -1.
    layers: array<vec4<i32>, 3>,
    // Index of refraction, diffuse roughness, index of the coat, how much the coat darkens.
    base: vec4<f32>,
    // How far the coat follows the relief; emission; opacity: 0 see-through, 1 cut out, 2 not
    // shown; where it is cut.
    more: vec4<f32>,
    // How deep light gets its colour (model units, 0: at the surface), anisotropy of what clouds
    // the inside, dispersion, Abbe number.
    inside: vec4<f32>,
    // What clouds the inside; w = 1: a sheet.
    scatter: vec4<f32>,
    // How far light gets under the surface (model units); w = its anisotropy.
    radius: vec4<f32>,
    // Index of the film; how far a height of 1 lifts the surface (model units); 1: relief is shown
    // by parallax; the Texture Set's number, from 1.
    film: vec4<f32>,
};
@group(1) @binding(6) var<uniform> surface: SetSurface;

// Tiled materials (crates/renderer/src/tiles.rs): how much of a place is each one's, four in a
// layer; one repeat of each: its colours, and its occlusion, roughness and metalness, then its
// normals.
@group(1) @binding(7) var t_weights: texture_2d_array<f32>;
@group(1) @binding(8) var t_tile_colors: texture_2d_array<f32>;
@group(1) @binding(9) var t_tile_values: texture_2d_array<f32>;
const MAX_TILES: u32 = 8u;
struct Tile {
    // The place in a repeat of the UVs is (axes.xy . uv, axes.zw . uv) + place.xy, v up.
    axes: vec4<f32>,
    // z: the level with the detail of the Texture Set's maps; w: the finest there is.
    place: vec4<f32>,
    // Its right and up along the tangent and the bitangent.
    turn: vec4<f32>,
    // Which picture is of it, or -1.
    slot: vec4<i32>,
};
struct Tiles {
    // How many; 1: the UVs repeat.
    count: vec4<u32>,
    tiles: array<Tile, 8>,
};
@group(1) @binding(10) var<uniform> tiled: Tiles;
@group(1) @binding(11) var s_tiles: sampler;

// ---------------------------------------------------------------------------------------------
// Background: full-screen triangle showing the environment, a colour, or the environment very
// dark.

struct BgOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_background(@builtin(vertex_index) i: u32) -> BgOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    var o: BgOut;
    o.clip = vec4<f32>(p, 1.0, 1.0);
    o.ndc = p;
    return o;
}

@fragment
fn fs_background(i: BgOut) -> @location(0) vec4<f32> {
    if frame.background.w > 1.5 {
        return vec4<f32>(frame.background.rgb, 1.0);
    }
    let near = frame.inv_view_proj * vec4<f32>(i.ndc, 0.0, 1.0);
    let far = frame.inv_view_proj * vec4<f32>(i.ndc, 1.0, 1.0);
    let dir = normalize(far.xyz / far.w - near.xyz / near.w);
    if frame.background.w > 0.5 {
        let c = reflection(dir, frame.environment.w) * frame.params.z;
        return vec4<f32>(shown(c * frame.params.y), 1.0);
    }
    // Darkened and desaturated so the asset stays the focus.
    let env = matt(dir) / 0.7;
    let lum = dot(env, vec3<f32>(0.3, 0.5, 0.2));
    let c = min(mix(vec3<f32>(lum), env, 0.4) * 0.075, vec3<f32>(0.12));
    // Vignette.
    let v = 1.0 - 0.35 * dot(i.ndc * 0.7, i.ndc * 0.7);
    return vec4<f32>(c * v, 1.0);
}

// ---------------------------------------------------------------------------------------------
// Ground: a large quad on the ground plane with the model's shadow, or with anti-aliased
// procedural lines.

struct GridOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
};

@vertex
fn vs_grid(@builtin(vertex_index) i: u32) -> GridOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let c = corners[i] * frame.grid_extent.x;
    let world = vec3<f32>(frame.grid.x + c.x, frame.grid.y, frame.grid.z + c.y);
    var o: GridOut;
    o.clip = frame.view_proj * vec4<f32>(world, 1.0);
    o.world = world;
    return o;
}

fn grid_lines(p: vec2<f32>, cell: f32) -> f32 {
    let g = p / cell;
    let d = fwidth(g);
    let l = abs(fract(g - 0.5) - 0.5) / max(d, vec2<f32>(1e-5));
    return 1.0 - min(min(l.x, l.y), 1.0);
}

@fragment
fn fs_grid(i: GridOut) -> @location(0) vec4<f32> {
    let cell = frame.grid.w;
    let p = i.world.xz - frame.grid.xz;
    let minor = grid_lines(p, cell) * 0.22;
    let major = grid_lines(p, cell * 5.0);
    let r = length(p) / frame.grid_extent.x;
    let fade = 1.0 - smoothstep(0.35, 1.0, r);
    let a = max(minor, major) * fade * frame.params.w;
    // Axis lines through the grid center.
    let axis_w = fwidth(p);
    let on_x = 1.0 - min(abs(p.y) / max(axis_w.y, 1e-5), 1.0);
    let on_z = 1.0 - min(abs(p.x) / max(axis_w.x, 1e-5), 1.0);
    var color = vec3<f32>(0.36);
    color = mix(color, vec3<f32>(0.85, 0.3, 0.3), on_x);
    color = mix(color, vec3<f32>(0.3, 0.45, 0.9), on_z);
    let alpha = max(a, max(on_x, on_z) * 0.6 * fade * frame.params.w);
    if alpha < 0.002 {
        discard;
    }
    return vec4<f32>(color * 0.5, alpha);
}

// The model's shadow on the ground: as dark as the light that is kept from it.
@fragment
fn fs_ground(i: GridOut) -> @location(0) vec4<f32> {
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
    let sky = dot(matt(up), lum) * frame.params.z;
    let key = dot(frame.key_color.rgb, lum) * max(frame.key_dir.y, 0.0) / PI;
    let lit = sky * ambient_shadow(i.world, up, 0.35 * frame.shadow_offset.w, i.clip.xy) + key * key_shadow(i.world, up);
    let r = length(i.world.xz - frame.grid.xz) / frame.grid_extent.x;
    let dark = (1.0 - lit / max(sky + key, 1e-5)) * (1.0 - smoothstep(0.5, 1.0, r));
    if dark < 0.003 {
        discard;
    }
    return vec4<f32>(0.0, 0.0, 0.0, dark);
}

// ---------------------------------------------------------------------------------------------
// Mesh

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    // MikkTSpace tangent; w: bitangent sign.
    @location(3) tangent: vec4<f32>,
    // Which sides of the triangle are sides of the polygon it is of (bit k: the one across from
    // corner k).
    @location(4) sides: u32,
    // The triangle's colour in the view of the UV layout; w: which of its sides have a line along
    // them (of 255: bits as in `sides`, and three more for lines that stand out).
    @location(5) layout_color: vec4<f32>,
    // The UVs as pictures are laid by them (v up, whole numbers counting UDIM tiles), and how often
    // the resolution there is halved.
    @location(6) laid: vec3<f32>,
};

struct VsOut {
    // (Drawn twice for some views: the second time over the first.)
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) corner: vec3<f32>,
    @location(5) @interpolate(flat) sides: u32,
    @location(6) @interpolate(flat) layout_color: vec4<f32>,
    @location(7) laid: vec3<f32>,
};

@vertex
fn vs_main(v: VsIn, @builtin(vertex_index) index: u32) -> VsOut {
    var o: VsOut;
    o.clip = frame.view_proj * vec4<f32>(v.position, 1.0);
    o.world = v.position;
    o.normal = v.normal;
    o.uv = v.uv;
    o.tangent = v.tangent;
    // (Every triangle has three vertices of its own.)
    let k = index % 3u;
    o.corner = vec3<f32>(f32(k == 0u), f32(k == 1u), f32(k == 2u));
    o.sides = v.sides;
    o.layout_color = v.layout_color;
    o.laid = v.laid;
    return o;
}

// How much of a line of the wireframe covers the point: `corner` are its weights of the
// triangle's corners.
fn wire(corner: vec3<f32>, sides: u32) -> f32 {
    let d = max(fwidth(corner), vec3<f32>(1e-6));
    var near = smoothstep(d * 0.15, d * 1.0, corner);
    for (var k = 0u; k < 3u; k = k + 1u) {
        if (sides & (1u << k)) == 0u {
            near[k] = 1.0;
        }
    }
    // Triangles about as small as pixels would be all lines: those fade away.
    let dense = max(max(d.x, d.y), d.z);
    return (1.0 - min(min(near.x, near.y), near.z)) * (1.0 - smoothstep(0.25, 0.7, dense) * 0.85);
}

// How much of a line along the sides `which` covers the point (some two pixels on either side of
// an edge).
fn seam(corner: vec3<f32>, which: u32) -> f32 {
    let d = max(fwidth(corner), vec3<f32>(1e-6));
    let on = (vec3<u32>(which) & vec3<u32>(1u, 2u, 4u)) != vec3<u32>(0u);
    let near = select(vec3<f32>(1.0), smoothstep(d * 1.4, d * 2.6, corner), on);
    return 1.0 - min(min(near.x, near.y), near.z);
}

// ---------------------------------------------------------------------------------------------
// The surface

// Map `k` at uv: its colour with its fourth value, or its four values.
fn color_map(k: u32, uv: vec2<f32>, none: vec4<f32>) -> vec4<f32> {
    let layer = surface.layers[k / 4u][k % 4u];
    if layer < 0 {
        return none;
    }
    return textureSampleLevel(t_colors, s_linear, uv, layer, 0.0);
}

fn value_map(k: u32, uv: vec2<f32>, none: vec4<f32>) -> vec4<f32> {
    let layer = surface.layers[k / 4u][k % 4u];
    if layer < 0 {
        return none;
    }
    return textureSampleLevel(t_values, s_linear, uv, layer, 0.0);
}

struct Shading {
    p: Point,
    // Emitted light, and how much of the surface is there.
    emission: vec3<f32>,
    opacity: f32,
    occlusion: f32,
    // The turn of the tangent.
    angle: f32,
};

// What the maps say at uv.
fn read_maps(uv: vec2<f32>) -> Shading {
    var s: Shading;
    s.p.base_color = textureSample(t_base, s_linear, uv).rgb; // sRGB texture: already linear
    let orm = textureSample(t_orm, s_linear, uv);
    s.occlusion = orm.r;
    s.p.roughness = clamp(orm.g, 0.03, 1.0);
    s.p.metalness = orm.b;
    s.p.ior = surface.base.x;
    s.p.diffuse_roughness = surface.base.y;
    s.p.coat_ior = surface.base.z;
    s.p.coat_darkening = surface.base.w;
    s.p.film_ior = surface.film.x;
    let white = vec3<f32>(1.0);
    let glow = color_map(0u, uv, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    s.emission = glow.rgb * surface.more.y;
    s.opacity = glow.a;
    let specular = color_map(1u, uv, vec4<f32>(1.0));
    s.p.specular_color = specular.rgb;
    s.p.specular_level = specular.a;
    let coat = color_map(2u, uv, vec4<f32>(white, 0.0));
    s.p.coat_color = coat.rgb;
    s.p.coat = coat.a;
    let fuzz = color_map(3u, uv, vec4<f32>(white, 0.0));
    s.p.fuzz_color = fuzz.rgb;
    s.p.fuzz = fuzz.a;
    let under = color_map(4u, uv, vec4<f32>(0.8, 0.8, 0.8, 0.0));
    s.p.subsurface_color = under.rgb;
    s.p.subsurface = under.a;
    let through = color_map(5u, uv, vec4<f32>(white, 0.0));
    s.p.transmission_color = through.rgb;
    s.p.transmission = through.a;
    let fine = value_map(6u, uv, vec4<f32>(0.0, 0.0, 0.0, 0.5));
    s.p.anisotropy = fine.r;
    s.angle = fine.g;
    s.p.coat_roughness = max(fine.b, 0.03);
    s.p.fuzz_roughness = fine.a;
    let film = value_map(7u, uv, vec4<f32>(0.0, 0.5, 0.0, 0.0));
    s.p.film = film.r;
    s.p.film_thickness = film.g;
    return s;
}

// A direction in the frame of t, b and n.
fn into(t: vec3<f32>, b: vec3<f32>, n: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(d, t), dot(d, b), dot(d, n));
}

struct Lit {
    // What comes from the surface, without:
    color: vec3<f32>,
    // light that went under it and out again nearby;
    subsurface: vec3<f32>,
    // how much of what is behind it is seen, which way, and how blurred.
    through: vec3<f32>,
    behind: vec3<f32>,
    blur: f32,
};

// The light of the environment, of the main light and of the one from behind, sent to v.
fn shade(i: VsOut, s: Shading, geo_n: vec3<f32>, n: vec3<f32>, tangent: vec3<f32>, v: vec3<f32>) -> Lit {
    var out: Lit;
    let flat_n = normalize(geo_n);
    // The frames of the base and of the coat.
    var t = tangent - n * dot(n, tangent);
    if dot(t, t) < 1e-10 {
        t = cross(n, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.7));
    }
    t = normalize(t);
    var b = cross(n, t);
    if s.angle > 0.0 {
        let a = 2.0 * PI * s.angle;
        t = t * cos(a) + b * sin(a);
        b = cross(n, t);
    }
    let coat_n = normalize(mix(flat_n, n, surface.more.x));
    var ct = t - coat_n * dot(coat_n, t);
    ct = normalize(select(ct, b, dot(ct, ct) < 1e-10));
    let cb = cross(coat_n, ct);
    var lv = into(t, b, n, v);
    lv.z = max(lv.z, 1e-3);
    var cv = into(ct, cb, coat_n, v);
    cv.z = max(cv.z, 1e-3);
    let o = lobes(s.p, lv.z, cv.z);

    // The two lights.
    let open = ambient_shadow(i.world, flat_n, 0.08 * frame.shadow_offset.w, i.clip.xy);
    let key = normalize(frame.key_dir.xyz);
    var lights = array<vec3<f32>, 2>(key, normalize(vec3<f32>(-key.x, 0.45, -key.z)));
    var colors = array<vec3<f32>, 2>(
        frame.key_color.rgb * key_shadow(i.world, flat_n),
        // Rim light from behind the subject, opposite the key.
        vec3<f32>(0.6, 0.65, 0.75) * frame.key_color.w * open);
    for (var k = 0u; k < 2u; k = k + 1u) {
        let l = into(t, b, n, lights[k]);
        let cl = into(ct, cb, coat_n, lights[k]);
        out.color += (reflected_on(o, lv, l, cv, cl) + reflected_in(o, lv, l)) * colors[k];
        out.subsurface += reflected_subsurface(o, l) * colors[k];
    }

    // The environment. (What the occlusion map hides, the shadows hide too: not twice.)
    let sky = frame.params.z * min(s.occlusion, open);
    let round = matt(n) * sky;
    out.color += round * (o.diffuse + o.fuzz);
    out.subsurface += round * o.subsurface;
    // (Stretched highlights reflect as if the normal leaned along what they are stretched along.)
    let lean = cross(cross(b, v), b);
    let turned = normalize(mix(n, normalize(lean + n * 1e-4), s.p.anisotropy * min(5.0 * o.roughness, 1.0)));
    let last = frame.environment.z;
    out.color += reflection(reflect(-v, turned), o.roughness * last) * sky * (o.metal_all + o.gloss_all);
    if o.coat.x > 0.0 {
        out.color += reflection(reflect(-v, coat_n), o.coat_roughness * last) * sky * o.coat_all;
    }
    out.color += s.emission * o.over;

    // What is seen through it.
    if o.through.x > 0.0 {
        let sheet = surface.scatter.w > 0.5;
        var tint = s.p.transmission_color;
        if surface.inside.x > 0.0 && !sheet {
            // (How thick it is there is not known: about half the model.)
            tint = pow(max(tint, vec3<f32>(1e-4)), vec3<f32>(0.5 * frame.shadow_offset.w / surface.inside.x));
        }
        out.through = o.through * tint * (vec3<f32>(1.0) - fresnel_at(o.gloss_fresnel, lv.z));
        out.behind = select(refract(-v, n, 1.0 / max(o.eta, 1.001)), -v, sheet);
        // (What bends light little spreads it little.)
        out.blur = o.roughness * clamp(2.0 * o.eta - 2.0, 0.0, 1.0);
    }
    return out;
}

// Which of the pixel's four samples a surface covers that is there to `alpha`.
fn covered(alpha: f32, pixel: vec4<f32>, front: bool) -> u32 {
    if surface.more.z > 1.5 || alpha >= 0.999 {
        return 0xfu;
    }
    var a = alpha;
    var noise = fract(dither(pixel.xy) + pixel.z * 397.0 + select(0.618, 0.0, front));
    if surface.more.z > 0.5 {
        a = (alpha - surface.more.w) / max(fwidth(alpha), 1e-3) + 0.5;
        noise = 0.5;
    }
    var mask = 0u;
    for (var k = 0u; k < 4u; k = k + 1u) {
        if (f32(k) + noise) * 0.25 < a {
            mask = mask | (1u << ((k + u32(pixel.x) + 2u * u32(pixel.y)) & 3u));
        }
    }
    return mask;
}

// A value as it is, not as light: 0.5 is the grey halfway, as image editors show it. (What is drawn
// is encoded as sRGB: this takes that back.)
fn as_is(v: vec3<f32>) -> vec3<f32> {
    let c = clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

fn grey(v: f32) -> vec3<f32> {
    return as_is(vec3<f32>(v));
}

// A channel by its number (cadmium_material::Channel), as it is looked at on its own.
fn channel_seen(s: Shading, uv: vec2<f32>, k: u32) -> vec3<f32> {
    // The project's own, four values and four colours, are in maps 8 to 11.
    if k >= 24u {
        let map = color_map(8u + (k & 3u), uv, vec4<f32>(0.0));
        return select(grey(map.a), map.rgb, k >= 28u);
    }
    switch k {
        case 5u: { return grey(s.occlusion); }
        case 6u: { return grey(s.opacity); }
        case 7u: { return s.emission / max(surface.more.y, 1e-6); }
        case 8u: { return grey(s.p.specular_level); }
        case 9u: { return s.p.specular_color; }
        case 10u: { return grey(s.p.anisotropy); }
        case 11u: { return grey(s.angle); }
        case 12u: { return grey(s.p.coat); }
        case 13u: { return s.p.coat_color; }
        case 14u: { return grey(s.p.coat_roughness); }
        case 15u: { return grey(s.p.fuzz); }
        case 16u: { return s.p.fuzz_color; }
        case 17u: { return grey(s.p.fuzz_roughness); }
        case 18u: { return grey(s.p.subsurface); }
        case 19u: { return s.p.subsurface_color; }
        case 20u: { return grey(s.p.transmission); }
        case 21u: { return s.p.transmission_color; }
        case 22u: { return grey(s.p.film); }
        default: { return grey(s.p.film_thickness); }
    }
}

// What tiled materials have beyond the detail of the Texture Set's maps: the difference between
// their tiles as finely as they are seen here, and as finely as those maps have them.
struct Detail {
    base: vec3<f32>,
    orm: vec3<f32>,
    normal: vec3<f32>,
};

fn tile_detail(uv: vec2<f32>, at_uv: vec3<f32>) -> Detail {
    var out: Detail;
    // (Derivatives are taken everywhere.)
    let dx = dpdx(at_uv.xy);
    let dy = dpdy(at_uv.xy);
    let count = min(tiled.count.x, MAX_TILES);
    if count == 0u {
        return out;
    }
    let side = f32(textureDimensions(t_tile_colors).x);
    var laid = at_uv.xy;
    if tiled.count.y == 1u {
        laid = fract(laid);
    }
    var weights = array<vec4<f32>, 2>(textureSampleLevel(t_weights, s_linear, uv, 0, 0.0), vec4<f32>(0.0));
    if count > 4u {
        weights[1] = textureSampleLevel(t_weights, s_linear, uv, 1, 0.0);
    }
    for (var k = 0u; k < count; k = k + 1u) {
        let t = tiled.tiles[k];
        let w = weights[k / 4u][k % 4u];
        if w < 0.002 || t.slot.x < 0 {
            continue;
        }
        let across = vec2<f32>(dot(t.axes.xy, dx), dot(t.axes.zw, dx)) * side;
        let down = vec2<f32>(dot(t.axes.xy, dy), dot(t.axes.zw, dy)) * side;
        let seen = 0.5 * log2(max(max(dot(across, across), dot(down, down)), 1e-12));
        let there = t.place.z + at_uv.z;
        if seen >= there {
            continue;
        }
        let s = vec2<f32>(dot(t.axes.xy, laid), dot(t.axes.zw, laid)) + t.place.xy;
        let at = vec2<f32>(s.x, 1.0 - s.y);
        let level = max(seen, t.place.w);
        let slot = t.slot.x;
        out.base += w * (textureSampleLevel(t_tile_colors, s_tiles, at, slot, level).rgb
            - textureSampleLevel(t_tile_colors, s_tiles, at, slot, there).rgb);
        out.orm += w * (textureSampleLevel(t_tile_values, s_tiles, at, 2 * slot, level).rgb
            - textureSampleLevel(t_tile_values, s_tiles, at, 2 * slot, there).rgb);
        let n = 2.0 * w * (textureSampleLevel(t_tile_values, s_tiles, at, 2 * slot + 1, level).xyz
            - textureSampleLevel(t_tile_values, s_tiles, at, 2 * slot + 1, there).xyz);
        out.normal += vec3<f32>(t.turn.xy * n.x + t.turn.zw * n.y, n.z);
    }
    return out;
}

struct Seen {
    s: Shading,
    geo_n: vec3<f32>,
    tangent: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
};

// The maps with what tiles have beyond them.
fn detailed(maps: Shading, more: Detail) -> Shading {
    var s = maps;
    s.p.base_color = clamp(s.p.base_color + more.base, vec3<f32>(0.0), vec3<f32>(1.0));
    s.occlusion = clamp(s.occlusion + more.orm.r, 0.0, 1.0);
    s.p.roughness = clamp(s.p.roughness + more.orm.g, 0.03, 1.0);
    s.p.metalness = clamp(s.p.metalness + more.orm.b, 0.0, 1.0);
    return s;
}

fn seen(i: VsOut, front: bool) -> Seen {
    var o: Seen;
    let uv = i.uv;
    let more = tile_detail(uv, i.laid);
    o.s = detailed(read_maps(uv), more);
    var tn = textureSample(t_normal, s_linear, uv).xyz * 2.0 - 1.0 + more.normal;
    tn.z = max(tn.z, 0.05);
    // MikkTSpace decoding (as in Blender, Unreal and Unity): the interpolated, unnormalized
    // normal and tangent, the bitangent rebuilt per pixel, OpenGL convention (+Y up).
    o.geo_n = i.normal;
    o.tangent = i.tangent.xyz;
    if !front {
        // Two-sided preview: light back faces as seen.
        o.geo_n = -o.geo_n;
        o.tangent = -o.tangent;
    }
    let b = i.tangent.w * cross(o.geo_n, o.tangent);
    o.n = normalize(tn.x * o.tangent + tn.y * b + tn.z * o.geo_n);
    o.v = select(normalize(frame.eye.xyz - i.world), frame.backward.xyz, frame.eye.w > 0.5);
    return o;
}

// The wireframe and the brush cursors over `color`: a ring at the brush radius plus a faint
// inner disc, on the surface; symmetric copies are drawn fainter. w: how much they cover.
fn marks(i: VsOut) -> vec4<f32> {
    var out = vec4<f32>(frame.wire.rgb, 1.0) * wire(i.corner, i.sides) * frame.wire.w;
    // Seams that are marked, and the edge pointed at (not in pictures that are saved).
    let lines = select(u32(round(i.layout_color.w * 255.0)), 0u, frame.grid_extent.z > 0.5);
    out = mix(out, vec4<f32>(1.0, 0.16, 0.05, 1.0), seam(i.corner, lines));
    out = mix(out, vec4<f32>(1.0, 0.85, 0.3, 1.0), seam(i.corner, lines >> 3u));
    let count = u32(frame.grid_extent.y);
    for (var k = 0u; k < min(count, 16u); k = k + 1u) {
        let b = frame.brushes[k];
        if b.w > 0.0 {
            let d = distance(i.world, b.xyz);
            let width = max(fwidth(d) * 1.5, b.w * 0.015);
            let ring = 1.0 - smoothstep(0.0, width, abs(d - b.w));
            let disc = select(0.0, 0.08, d < b.w);
            let a = max(ring, disc) * select(0.55, 1.0, k == 0u);
            out = mix(out, vec4<f32>(1.0, 0.85, 0.3, 1.0), a);
        }
    }
    return out;
}

struct Pixel {
    @location(0) color: vec4<f32>,
    @builtin(sample_mask) mask: u32,
};

@fragment
fn fs_main(i: VsOut, @builtin(front_facing) front: bool) -> Pixel {
    let mode = u32(frame.params.x);
    let o = seen(i, front);
    var color: vec3<f32>;
    var mask = 0xfu;
    switch mode {
        case 1u: { color = o.s.p.base_color; }
        case 2u: { color = grey(o.s.p.roughness); }
        case 3u: { color = grey(o.s.p.metalness); }
        case 4u: { color = as_is(o.n * 0.5 + 0.5); }
        case 5u: {
            let c = floor(i.uv * 16.0);
            let k = (c.x + c.y) - 2.0 * floor((c.x + c.y) * 0.5);
            color = mix(vec3<f32>(0.08), vec3<f32>(0.6), k) * vec3<f32>(fract(i.uv), 1.0);
        }
        case 6u: {
            // (Shaded a little, for the shape to be seen.)
            let facing = abs(dot(normalize(i.normal), o.v));
            color = pow(i.layout_color.rgb, vec3<f32>(2.2)) * (0.3 + 0.7 * facing);
        }
        case 0u: {
            let lit = shade(i, o.s, o.geo_n, o.n, o.tangent, o.v);
            var c = lit.color + lit.subsurface;
            if lit.through.x + lit.through.y + lit.through.z > 0.0 {
                c += lit.through * reflection(lit.behind, lit.blur * frame.environment.z) * frame.params.z;
            }
            color = shown(c * frame.params.y);
            mask = covered(o.s.opacity, i.clip, front);
        }
        // (Where there is no picture to show.)
        case 255u: { color = vec3<f32>(0.02); }
        default: { color = channel_seen(o.s, i.uv, mode - 7u); }
    }
    // (Derivatives are taken whether there is a wireframe or not.)
    let m = marks(i);
    return Pixel(vec4<f32>(color * (1.0 - m.w) + m.rgb, 1.0), mask);
}

// ---------------------------------------------------------------------------------------------
// The scene as light, for the effects

struct Light {
    // With how far the pixel is covered.
    @location(0) color: vec4<f32>,
    @builtin(sample_mask) mask: u32,
};

struct LightAndUnder {
    @location(0) color: vec4<f32>,
    // Light under the surface; w: the Texture Set.
    @location(1) under: vec4<f32>,
    @builtin(sample_mask) mask: u32,
};

@fragment
fn fs_light(i: VsOut, @builtin(front_facing) front: bool) -> Light {
    let o = seen(i, front);
    let lit = shade(i, o.s, o.geo_n, o.n, o.tangent, o.v);
    let c = lit.color + lit.subsurface
        + lit.through * reflection(lit.behind, lit.blur * frame.environment.z) * frame.params.z;
    return Light(vec4<f32>(c, 1.0), covered(o.s.opacity, i.clip, front));
}

@fragment
fn fs_light_under(i: VsOut, @builtin(front_facing) front: bool) -> LightAndUnder {
    let o = seen(i, front);
    let lit = shade(i, o.s, o.geo_n, o.n, o.tangent, o.v);
    let number = select(0.0, surface.film.w, o.s.p.subsurface > 0.0);
    return LightAndUnder(vec4<f32>(lit.color, 1.0), vec4<f32>(lit.subsurface, number),
        covered(o.s.opacity, i.clip, front));
}

// What is behind glass: the scene without it, each level of the texture blurrier than the last.
@group(2) @binding(0) var t_behind: texture_2d<f32>;
@group(2) @binding(1) var s_behind: sampler;

@fragment
fn fs_glass(i: VsOut, @builtin(front_facing) front: bool) -> Light {
    let o = seen(i, front);
    let lit = shade(i, o.s, o.geo_n, o.n, o.tangent, o.v);
    var c = lit.color + lit.subsurface;
    if lit.through.x + lit.through.y + lit.through.z > 0.0 {
        // The way light takes inside it is about a quarter of the model long; a sheet has none.
        let long = select(0.25 * frame.shadow_offset.w, 0.0, surface.scatter.w > 0.5);
        let sky = reflection(lit.behind, lit.blur * frame.environment.z) * frame.params.z;
        let levels = f32(textureNumLevels(t_behind)) - 1.0;
        var seen = vec3<f32>(0.0);
        // Colours part where the glass disperses.
        let part = surface.inside.z * (o.s.p.ior - 1.0) * 10.0 / max(surface.inside.w, 1.0);
        for (var k = 0u; k < 3u; k = k + 1u) {
            let way = normalize(lit.behind + (f32(k) - 1.0) * part * (lit.behind + o.v));
            let at = frame.view_proj * vec4<f32>(i.world + way * long, 1.0);
            let uv = vec2<f32>(0.5 + 0.5 * at.x / at.w, 0.5 - 0.5 * at.y / at.w);
            let there = textureSampleLevel(t_behind, s_behind, clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999)),
                lit.blur * levels);
            seen[k] = there[k] + sky[k] * (1.0 - there.a);
        }
        c += lit.through * seen;
    }
    return Light(vec4<f32>(c, 1.0), covered(o.s.opacity, i.clip, front));
}

// Another picture on the model, as it is (a baked map).
@fragment
fn fs_picture(i: VsOut) -> @location(0) vec4<f32> {
    let color = as_is(textureSample(t_behind, s_behind, i.uv).rgb);
    let m = marks(i);
    return vec4<f32>(color * (1.0 - m.w) + m.rgb, 1.0);
}

// The first three maps at a finer size, with the detail of the tiled materials: for those who trace.
// One square for each UDIM tile.
struct Finer {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) laid: vec3<f32>,
};

@vertex
fn vs_finer(@location(0) rect: vec4<f32>, @location(1) place: vec3<f32>, @builtin(vertex_index) k: u32) -> Finer {
    let at = vec2<f32>(f32((0x32u >> k) & 1u), f32((0x2cu >> k) & 1u));
    let uv = rect.xy + at * rect.zw;
    return Finer(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv,
        vec3<f32>(place.x + at.x, place.y + 1.0 - at.y, place.z));
}

struct FinerMaps {
    @location(0) base: vec4<f32>,
    @location(1) orm: vec4<f32>,
    @location(2) normal: vec4<f32>,
};

@fragment
fn fs_finer(i: Finer) -> FinerMaps {
    let more = tile_detail(i.uv, i.laid);
    let base = textureSampleLevel(t_base, s_linear, i.uv, 0.0).rgb + more.base;
    let orm = textureSampleLevel(t_orm, s_linear, i.uv, 0.0).rgb + more.orm;
    let n = textureSampleLevel(t_normal, s_linear, i.uv, 0.0).xyz * 2.0 - 1.0 + more.normal;
    let unit = normalize(vec3<f32>(n.xy, max(n.z, 0.05)));
    return FinerMaps(vec4<f32>(base, 1.0), vec4<f32>(orm, 1.0), vec4<f32>(unit * 0.5 + 0.5, 1.0));
}

// A Texture Set's maps lying flat, one channel at a time, as the 2D view shows them: with the detail of
// the tiled materials. One square for each UDIM tile.
@group(2) @binding(2) var t_heights: texture_2d<f32>;

struct Flat {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) laid: vec3<f32>,
    @location(2) @interpolate(flat) what: u32,
};

// `shown`: where the whole texture is in the picture (left, top, width, height, as shares of it).
@vertex
fn vs_flat(
    @location(0) rect: vec4<f32>,
    @location(1) place: vec3<f32>,
    @location(2) what: u32,
    @location(3) shown: vec4<f32>,
    @builtin(vertex_index) k: u32,
) -> Flat {
    let at = vec2<f32>(f32((0x32u >> k) & 1u), f32((0x2cu >> k) & 1u));
    let uv = rect.xy + at * rect.zw;
    let p = shown.xy + uv * shown.zw;
    return Flat(vec4<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0), uv,
        vec3<f32>(place.x + at.x, place.y + 1.0 - at.y, place.z), what);
}

@fragment
fn fs_flat(i: Flat) -> @location(0) vec4<f32> {
    let more = tile_detail(i.uv, i.laid);
    let s = detailed(read_maps(i.uv), more);
    let n = textureSample(t_normal, s_linear, i.uv).xyz * 2.0 - 1.0 + more.normal;
    var color: vec3<f32>;
    switch i.what {
        case 0u: { color = s.p.base_color; }
        case 1u: { color = grey(s.p.metalness); }
        case 2u: { color = grey(s.p.roughness); }
        case 3u: { color = as_is(normalize(vec3<f32>(n.xy, max(n.z, 0.05))) * 0.5 + 0.5); }
        case 4u: {
            // (From -1 to 1: nothing raised or sunk is the grey halfway.)
            let size = vec2<f32>(textureDimensions(t_heights));
            let at = vec2<i32>(clamp(i.uv * size, vec2<f32>(0.0), size - 1.0));
            color = grey(textureLoad(t_heights, at, 0).r * 0.5 + 0.5);
        }
        // Occlusion, roughness and metalness together, as they are packed for games.
        case 255u: { color = as_is(vec3<f32>(s.occlusion, s.p.roughness, s.p.metalness)); }
        default: { color = channel_seen(s, i.uv, i.what); }
    }
    return vec4<f32>(color, 1.0);
}

// The environment behind the scene.
@fragment
fn fs_sky(i: BgOut) -> @location(0) vec4<f32> {
    let near = frame.inv_view_proj * vec4<f32>(i.ndc, 0.0, 1.0);
    let far = frame.inv_view_proj * vec4<f32>(i.ndc, 1.0, 1.0);
    let dir = normalize(far.xyz / far.w - near.xyz / near.w);
    return vec4<f32>(reflection(dir, frame.environment.w) * frame.params.z, 1.0);
}

// The cage of a bake: seen through, but where it is seen from its side, with its polygons' sides.
@fragment
fn fs_cage(i: VsOut) -> @location(0) vec4<f32> {
    let v = select(normalize(frame.eye.xyz - i.world), frame.backward.xyz, frame.eye.w > 0.5);
    let facing = abs(dot(normalize(cross(dpdx(i.world), dpdy(i.world))), v));
    let rim = (1.0 - facing) * (1.0 - facing);
    let a = max(0.12 + 0.3 * rim, 0.6 * wire(i.corner, i.sides));
    return vec4<f32>(vec3<f32>(0.3, 0.72, 1.0) * a, a);
}

// Wireframe and brush cursors alone, to go over the finished picture.
@fragment
fn fs_marks(i: VsOut) -> @location(0) vec4<f32> {
    return marks(i);
}
