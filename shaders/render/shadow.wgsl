// The model as a light sees it: only the depth is kept.

@group(0) @binding(0) var<uniform> light: mat4x4<f32>;

@vertex
fn vs_shadow(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return light * vec4<f32>(position, 1.0);
}

// Of what is cut out, or lets light by: the parts that are there. (viewport.wgsl says what these
// are: the maps that hold emission and opacity, and the surface's settings.)
@group(1) @binding(3) var s_linear: sampler;
@group(1) @binding(4) var t_colors: texture_2d_array<f32>;

struct SetSurface {
    layers: array<vec4<i32>, 3>,
    base: vec4<f32>,
    more: vec4<f32>,
    inside: vec4<f32>,
    scatter: vec4<f32>,
    radius: vec4<f32>,
    film: vec4<f32>,
};
@group(1) @binding(6) var<uniform> surface: SetSurface;

struct Cut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_cut(@location(0) position: vec3<f32>, @location(1) uv: vec2<f32>) -> Cut {
    return Cut(light * vec4<f32>(position, 1.0), uv);
}

@fragment
fn fs_cut(i: Cut) {
    let opacity = textureSampleLevel(t_colors, s_linear, i.uv, max(surface.layers[0].x, 0), 0.0).a;
    // (What half the light goes by throws half a shadow: the map is looked at in many places.)
    let noise = fract(52.9829189 * fract(dot(floor(i.clip.xy), vec2<f32>(0.06711056, 0.00583715))));
    let edge = select(noise, surface.more.w, surface.more.z > 0.5);
    if surface.more.z < 1.5 && opacity <= edge {
        discard;
    }
}
