// Display transforms: how light is shown on a screen (port of crates/material/src/display.rs). What
// they give is linear, 0 to 1; the target encodes it as sRGB.

fn srgb_to_linear3(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

// Narkowicz's fit of ACES: contrasty, and a little brighter than the original.
fn show_film(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Hill's fit of the ACES 1.0 output for sRGB screens.
fn show_aces(x: vec3<f32>) -> vec3<f32> {
    let c = vec3<f32>(
        dot(x, vec3<f32>(0.59719, 0.35458, 0.04823)),
        dot(x, vec3<f32>(0.07600, 0.90834, 0.01566)),
        dot(x, vec3<f32>(0.02840, 0.13383, 0.83777)));
    let r = (c * (c + 0.0245786) - 0.000090537) / (c * (0.983729 * c + 0.4329510) + 0.238081);
    return clamp(vec3<f32>(
        dot(r, vec3<f32>(1.60475, -0.53108, -0.07367)),
        dot(r, vec3<f32>(-0.10208, 1.10813, -0.00605)),
        dot(r, vec3<f32>(-0.00327, -0.07276, 1.07602))), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Sobotka's AgX, by Wrensch's fit of its curve.
fn show_agx(x: vec3<f32>) -> vec3<f32> {
    let wide = vec3<f32>(
        dot(x, vec3<f32>(0.6274, 0.3293, 0.0433)),
        dot(x, vec3<f32>(0.0691, 0.9195, 0.0113)),
        dot(x, vec3<f32>(0.0164, 0.0880, 0.8956)));
    let inset = vec3<f32>(
        dot(wide, vec3<f32>(0.856627153, 0.095121241, 0.048251606)),
        dot(wide, vec3<f32>(0.137318973, 0.761241991, 0.101439036)),
        dot(wide, vec3<f32>(0.111898213, 0.076799419, 0.811302368)));
    let e = clamp((log2(max(inset, vec3<f32>(1e-10))) + 12.47393) / 16.499999, vec3<f32>(0.0), vec3<f32>(1.0));
    let e2 = e * e;
    let e4 = e2 * e2;
    let s = 15.5 * e4 * e2 - 40.14 * e4 * e + 31.96 * e4 - 6.868 * e2 * e + 0.4298 * e2 + 0.1191 * e - 0.00232;
    let outset = vec3<f32>(
        dot(s, vec3<f32>(1.127100582, -0.110606643, -0.016493939)),
        dot(s, vec3<f32>(-0.141329763, 1.157823702, -0.016493939)),
        dot(s, vec3<f32>(-0.141329763, -0.110606643, 1.251936407)));
    let l = pow(max(outset, vec3<f32>(0.0)), vec3<f32>(2.2));
    return clamp(vec3<f32>(
        dot(l, vec3<f32>(1.6605, -0.5876, -0.0728)),
        dot(l, vec3<f32>(-0.1246, 1.1329, -0.0083)),
        dot(l, vec3<f32>(-0.0182, -0.1006, 1.1187))), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Khronos' neutral: colours stay what they are painted, but for the brightest.
fn show_neutral(x: vec3<f32>) -> vec3<f32> {
    let start = 0.76;
    let low = min(x.r, min(x.g, x.b));
    let offset = select(0.04, low - 6.25 * low * low, low < 0.08);
    var c = x - offset;
    let peak = max(c.r, max(c.g, c.b));
    if peak >= start {
        let d = 1.0 - start;
        let top = 1.0 - d * d / (peak + d - start);
        c = c * (top / peak);
        c = mix(c, vec3<f32>(top), 1.0 - 1.0 / (0.15 * (peak - top) + 1.0));
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

// A table over 2^-12 to 2^8, evenly in stops (display.rs, `DisplayTable`), of encoded colours.
fn show_table(x: vec3<f32>) -> vec3<f32> {
    let side = f32(textureDimensions(t_display).x);
    let e = clamp((log2(max(x, vec3<f32>(1e-10))) + 12.0) / 20.0, vec3<f32>(0.0), vec3<f32>(1.0));
    let at = (e * (side - 1.0) + 0.5) / side;
    return srgb_to_linear3(clamp(textureSampleLevel(t_display, s_table, at, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(1.0)));
}

fn display_transform(x: vec3<f32>, which: u32) -> vec3<f32> {
    switch which {
        case 0u: { return show_film(x); }
        case 1u: { return clamp(x, vec3<f32>(0.0), vec3<f32>(1.0)); }
        case 2u: { return show_aces(x); }
        case 3u: { return show_agx(x); }
        case 4u: { return show_neutral(x); }
        default: { return show_table(x); }
    }
}

// Light as the view's transform shows it.
fn shown(x: vec3<f32>) -> vec3<f32> {
    return display_transform(x, u32(frame.display.x));
}
