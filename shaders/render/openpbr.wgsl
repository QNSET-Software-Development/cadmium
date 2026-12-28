// OpenPBR Surface 1.1: a port of crates/material/src/openpbr.rs, function by function; what they
// are and where they come from is said there.

const PI: f32 = 3.14159265;

struct Point {
    base_color: vec3<f32>,
    metalness: f32,
    specular_color: vec3<f32>,
    roughness: f32,
    coat_color: vec3<f32>,
    diffuse_roughness: f32,
    fuzz_color: vec3<f32>,
    specular_level: f32,
    subsurface_color: vec3<f32>,
    anisotropy: f32,
    transmission_color: vec3<f32>,
    ior: f32,
    coat: f32,
    coat_roughness: f32,
    coat_ior: f32,
    coat_darkening: f32,
    fuzz: f32,
    fuzz_roughness: f32,
    subsurface: f32,
    transmission: f32,
    film: f32,
    film_thickness: f32,
    film_ior: f32,
};

// ---- Reflections ------------------------------------------------------------------------------

const MIN_ALPHA: f32 = 1e-3;

fn alphas(roughness: f32, anisotropy: f32) -> vec2<f32> {
    let r2 = roughness * roughness;
    let k = 1.0 - clamp(anisotropy, 0.0, 1.0);
    let along = r2 * sqrt(2.0 / (1.0 + k * k));
    return max(vec2<f32>(along, k * along), vec2<f32>(MIN_ALPHA));
}

fn d_ggx(h: vec3<f32>, a: vec2<f32>) -> f32 {
    let q = h.xy / a;
    let e = dot(q, q) + h.z * h.z;
    return 1.0 / (PI * a.x * a.y * e * e);
}

fn smith(v: vec3<f32>, a: vec2<f32>) -> f32 {
    let q = v.xy * a;
    return 0.5 * (sqrt(1.0 + dot(q, q) / max(v.z * v.z, 1e-12)) - 1.0);
}

fn sample_facet(v: vec3<f32>, a: vec2<f32>, u: vec2<f32>) -> vec3<f32> {
    let vh = normalize(vec3<f32>(a * v.xy, v.z));
    let across = dot(vh.xy, vh.xy);
    var t1 = vec3<f32>(1.0, 0.0, 0.0);
    if across > 1e-12 {
        t1 = vec3<f32>(-vh.y, vh.x, 0.0) / sqrt(across);
    }
    let t2 = cross(vh, t1);
    let r = sqrt(u.x);
    let phi = 2.0 * PI * u.y;
    let p1 = r * cos(phi);
    let s = 0.5 * (1.0 + vh.z);
    let p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * r * sin(phi);
    let n = t1 * p1 + t2 * p2 + vh * sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0));
    return normalize(vec3<f32>(a * n.xy, max(n.z, 1e-6)));
}

fn f0_of(eta: f32) -> f32 {
    let r = (eta - 1.0) / (eta + 1.0);
    return r * r;
}

fn fresnel_exact(cosine: f32, eta: f32) -> f32 {
    let c = clamp(cosine, 0.0, 1.0);
    let t = eta * eta - 1.0 + c * c;
    if t <= 0.0 {
        return 1.0;
    }
    let g = sqrt(t);
    let s = (c - g) / (c + g);
    let p = (eta * eta * c - g) / (eta * eta * c + g);
    return 0.5 * (s * s + p * p);
}

struct Fresnel {
    f0: vec3<f32>,
    f90: vec3<f32>,
    edge: vec3<f32>,
};

const EDGE: f32 = 0.14285714;

fn fifth(x: f32) -> f32 {
    let y = clamp(x, 0.0, 1.0);
    return y * y * y * y * y;
}

fn dielectric(f0: f32) -> Fresnel {
    return Fresnel(vec3<f32>(f0), vec3<f32>(min(50.0 * f0, 1.0)), vec3<f32>(0.0));
}

fn metal(f0: vec3<f32>, f82: vec3<f32>) -> Fresnel {
    let there = f0 + (vec3<f32>(1.0) - f0) * fifth(1.0 - EDGE);
    let m = 1.0 - EDGE;
    return Fresnel(f0, vec3<f32>(1.0), there * (vec3<f32>(1.0) - f82) / (EDGE * fifth(m) * m));
}

fn fresnel_at(f: Fresnel, cosine: f32) -> vec3<f32> {
    let m = clamp(1.0 - cosine, 0.0, 1.0);
    let m5 = fifth(m);
    return max(f.f0 + (f.f90 - f.f0) * m5 - f.edge * cosine * m5 * m, vec3<f32>(0.0));
}

fn fresnel_through(f: vec3<f32>, cosine: f32) -> Fresnel {
    let m5 = min(fifth(1.0 - cosine), 0.9999);
    return Fresnel(clamp((f - vec3<f32>(m5)) / (1.0 - m5), vec3<f32>(0.0), vec3<f32>(1.0)),
        vec3<f32>(1.0), vec3<f32>(0.0));
}

struct Albedo {
    all: vec3<f32>,
    again: vec3<f32>,
};

fn albedo(f: Fresnel, cosine: f32, roughness: f32) -> Albedo {
    let t = albedo_table(cosine, roughness);
    let single = max(f.f0 * t.x + f.f90 * t.y - f.edge * t.z, vec3<f32>(0.0));
    let white = max(t.x + t.y, 1e-3);
    let again = vec3<f32>(1.0) + f.f0 * max(1.0 / white - 1.0, 0.0);
    return Albedo(min(single * again, vec3<f32>(1.0)), again);
}

// ---- Thin film --------------------------------------------------------------------------------

fn bump(p: f32, val: f32, pos: f32, spread: f32, turn: f32) -> f32 {
    return val * sqrt(2.0 * PI * spread) * cos(pos * p + turn) * exp(-p * p * spread);
}

fn film_colors(path: f32, phase: vec3<f32>) -> vec3<f32> {
    let p = 2.0 * PI * path * 1e-9;
    let xyz = vec3<f32>(
        bump(p, 5.4856e-13, 1.6810e6, 4.3278e9, phase.x) + bump(p, 9.7470e-14, 2.2399e6, 4.5282e9, phase.x),
        bump(p, 4.4201e-13, 1.7953e6, 9.3046e9, phase.y),
        bump(p, 5.2481e-13, 2.2084e6, 6.6121e9, phase.z)) / 1.0685e-7;
    return vec3<f32>(
        3.240454 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z,
        -0.969266 * xyz.x + 1.8760108 * xyz.y + 0.041556 * xyz.z,
        0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z)
        / vec3<f32>(1.204784, 0.948301, 0.908843);
}

fn film_reflection(film_ior: f32, cosine: f32, thickness: f32, f0: vec3<f32>) -> vec3<f32> {
    let one = vec3<f32>(1.0);
    let t = clamp(thickness / 0.03, 0.0, 1.0);
    let ior = 1.0 + (film_ior - 1.0) * t * t * (3.0 - 2.0 * t);
    let cos2_sq = 1.0 - (1.0 - cosine * cosine) / (ior * ior);
    if cos2_sq < 0.0 {
        return one;
    }
    let cos2 = sqrt(cos2_sq);
    let r12 = fresnel_exact(cosine, ior);
    let t121 = 1.0 - r12;
    let root = sqrt(clamp(f0, vec3<f32>(0.0), vec3<f32>(0.9999)));
    let under = (one + root) / (one - root);
    let q = (under / ior - one) / (under / ior + one);
    let low = q * q;
    let high = min(low * 50.0, one);
    let r23 = low + (high - low) * fifth(1.0 - cos2);
    let phase = select(vec3<f32>(PI), vec3<f32>(2.0 * PI), under < vec3<f32>(ior));
    let path = 2.0 * ior * thickness * cos2;
    let r123 = clamp(r23 * r12, vec3<f32>(1e-5), vec3<f32>(0.9999));
    let once = sqrt(r123);
    let rs = r23 * (t121 * t121) / (one - r123);
    let c = rs - vec3<f32>(t121);
    let sum = vec3<f32>(r12) + rs + c * once * 2.0 * film_colors(path, phase)
        + c * once * once * 2.0 * film_colors(2.0 * path, phase * 2.0);
    return clamp(sum, vec3<f32>(0.0), one);
}

// ---- Fuzz -------------------------------------------------------------------------------------

fn fuzz_albedo(cosine: f32, roughness: f32) -> f32 {
    let x = clamp(cosine, 0.0, 1.0);
    let y = clamp(roughness, 0.01, 1.0);
    let s = y * (0.0206607 + 1.58491 * y) / (0.0379424 + y * (1.32227 + y));
    let m = y * (-0.193854 + y * (-1.14885 + y * (1.7932 - 0.95943 * y * y))) / (0.046391 + y);
    let o = y * (0.000654023 + (-0.0207818 + 0.119681 * y) * y) / (1.26264 + y * (-1.92021 + y));
    let e = (x - m) / s;
    return clamp(exp(-0.5 * e * e) / (s * sqrt(2.0 * PI)) + o, 0.0, 1.0);
}

fn fuzz_transform(cosine: f32, roughness: f32) -> vec2<f32> {
    let x = clamp(cosine, 0.0, 1.0);
    let y = clamp(roughness, 0.01, 1.0);
    return vec2<f32>(
        (2.58126 * x + 0.813703 * y) * y / (1.0 + 0.310327 * x * x + 2.60994 * x * y),
        sqrt(1.0 - x) * (y - 1.0) * y * y * y
            / (0.0000254053 + 1.71228 * x - 1.71506 * x * y + 1.34174 * y * y));
}

fn fuzz_frame(v: vec3<f32>) -> vec2<f32> {
    let l = length(v.xy);
    if l > 1e-6 {
        return v.xy / l;
    }
    return vec2<f32>(1.0, 0.0);
}

fn fuzz_lobe(v: vec3<f32>, l: vec3<f32>, roughness: f32) -> f32 {
    if l.z <= 0.0 {
        return 0.0;
    }
    let m = fuzz_transform(v.z, roughness);
    let f = fuzz_frame(v);
    let w = vec3<f32>(l.x * f.x + l.y * f.y, l.y * f.x - l.x * f.y, l.z);
    let o = vec3<f32>(m.x * w.x + m.y * w.z, m.x * w.y, w.z);
    let k = m.x / dot(o, o);
    return o.z / PI * k * k;
}

fn sample_fuzz(v: vec3<f32>, roughness: f32, u: vec2<f32>) -> vec3<f32> {
    let m = fuzz_transform(v.z, roughness);
    let f = fuzz_frame(v);
    let o = sample_cosine(u);
    let w = normalize(vec3<f32>((o.x - m.y * o.z) / m.x, o.y / m.x, o.z));
    return vec3<f32>(w.x * f.x - w.y * f.y, w.x * f.y + w.y * f.x, w.z);
}

// ---- Diffuse ----------------------------------------------------------------------------------

fn sample_cosine(u: vec2<f32>) -> vec3<f32> {
    let r = sqrt(u.x);
    let phi = 2.0 * PI * u.y;
    return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u.x, 0.0)));
}

const FON_A: f32 = 0.28779341;
const FON_B: f32 = 0.07248821;

fn fon_albedo(cosine: f32, roughness: f32) -> f32 {
    let m = 1.0 - cosine;
    let g = m * (0.05710853 + m * (0.49188188 + m * (-0.33218145 + m * 0.071442995)));
    return (1.0 + roughness * g) / (1.0 + FON_A * roughness);
}

fn diffuse(rho: vec3<f32>, roughness: f32, v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    if roughness <= 0.0 {
        return rho / PI;
    }
    let cv = max(v.z, 1e-4);
    let cl = max(l.z, 1e-4);
    let d = dot(v, l) - cv * cl;
    let s = select(d, d / max(cv, cl), d > 0.0);
    let af = 1.0 / (1.0 + FON_A * roughness);
    let once = rho / PI * af * (1.0 + roughness * s);
    let average = af * (1.0 + FON_B * roughness);
    let ev = fon_albedo(cv, roughness);
    let el = fon_albedo(cl, roughness);
    let more = rho * rho * average / max(vec3<f32>(1.0) - rho * (1.0 - average), vec3<f32>(1e-4));
    return once + more / PI * max(1.0 - ev, 1e-7) * max(1.0 - el, 1e-7) / max(1.0 - average, 1e-7);
}

// ---- The surface ------------------------------------------------------------------------------

struct Lobes {
    fuzz: vec3<f32>,
    fuzz_roughness: f32,
    coat: vec3<f32>,
    coat_roughness: f32,
    coat_fresnel: Fresnel,
    coat_alpha: vec2<f32>,
    alpha: vec2<f32>,
    metal: vec3<f32>,
    roughness: f32,
    metal_fresnel: Fresnel,
    gloss: vec3<f32>,
    diffuse_roughness: f32,
    gloss_fresnel: Fresnel,
    diffuse: vec3<f32>,
    eta: f32,
    subsurface: vec3<f32>,
    // How much light goes under the surface (its colour is what comes out again).
    under: vec3<f32>,
    through: vec3<f32>,
    over: vec3<f32>,
    // What each highlight sends back of light from everywhere.
    coat_all: vec3<f32>,
    metal_all: vec3<f32>,
    gloss_all: vec3<f32>,
};

fn filmed(p: Point, f: Fresnel, cosine: f32) -> Fresnel {
    if p.film <= 0.0 {
        return f;
    }
    let film = film_reflection(p.film_ior, cosine, p.film_thickness * 1000.0, f.f0);
    return fresnel_through(mix(fresnel_at(f, cosine), film, min(p.film, 1.0)), cosine);
}

fn lobes(p: Point, cosine: f32, coat_cosine: f32) -> Lobes {
    let one = vec3<f32>(1.0);
    let c = clamp(cosine, 1e-3, 1.0);
    let cc = clamp(coat_cosine, 1e-3, 1.0);
    var o: Lobes;
    let fuzz = p.fuzz * fuzz_albedo(c, p.fuzz_roughness);
    let under_fuzz = 1.0 - fuzz;
    let coat_f0 = f0_of(p.coat_ior);
    o.coat_fresnel = dielectric(coat_f0);
    let coat = albedo(o.coat_fresnel, cc, p.coat_roughness);
    let inside = 1.0 - (1.0 - coat_f0) / (p.coat_ior * p.coat_ior);
    let base = clamp(mix(p.base_color, p.subsurface_color, p.subsurface * (1.0 - p.metalness)),
        vec3<f32>(0.0), one);
    let darker = vec3<f32>(1.0 - inside) / (one - base * inside);
    let darkening = mix(one, darker, p.coat * p.coat_darkening);
    let tint = mix(one, p.coat_color, p.coat);
    let under_coat = tint * darkening * mix(1.0, 1.0 - coat.all.x, p.coat) * under_fuzz;
    let r2 = p.roughness * p.roughness;
    let c2 = p.coat_roughness * p.coat_roughness;
    let rougher = sqrt(sqrt(min(r2 * r2 + 2.0 * c2 * c2, 1.0)));
    let roughness = mix(p.roughness, rougher, p.coat);
    let ratio = p.ior / p.coat_ior;
    let eta = mix(p.ior, max(ratio, 1.0 / ratio), p.coat);
    let f0 = clamp(p.specular_level * f0_of(eta), 0.0, 0.9999);
    o.gloss_fresnel = filmed(p, dielectric(f0), c);
    o.metal_fresnel = filmed(p, metal(clamp(p.base_color, vec3<f32>(0.0), one), p.specular_color), c);
    let gloss = albedo(o.gloss_fresnel, c, roughness);
    let metallic = albedo(o.metal_fresnel, c, roughness);
    let clear = under_coat * (1.0 - p.metalness);
    let inner = clear * (one - gloss.all) * (1.0 - p.transmission);
    o.fuzz = p.fuzz_color * fuzz;
    o.fuzz_roughness = p.fuzz_roughness;
    o.coat = coat.again * p.coat * under_fuzz;
    o.coat_alpha = alphas(p.coat_roughness, 0.0);
    o.coat_roughness = p.coat_roughness;
    o.alpha = alphas(roughness, p.anisotropy);
    o.roughness = roughness;
    let metal_share = under_coat * p.metalness * min(p.specular_level, 1.0);
    o.metal = metal_share * metallic.again;
    o.gloss = clear * gloss.again * p.specular_color;
    o.diffuse = inner * p.base_color * (1.0 - p.subsurface);
    o.diffuse_roughness = p.diffuse_roughness;
    o.under = inner * p.subsurface;
    o.subsurface = o.under * p.subsurface_color;
    o.through = clear * p.transmission;
    o.over = tint * under_fuzz;
    o.eta = p.ior;
    o.coat_all = coat.all * p.coat * under_fuzz;
    o.metal_all = metal_share * metallic.all;
    o.gloss_all = clear * gloss.all * p.specular_color;
    return o;
}

// A highlight without its Fresnel, with the cosine; y: the cosine that is taken at.
fn highlight(v: vec3<f32>, l: vec3<f32>, a: vec2<f32>) -> vec2<f32> {
    if l.z <= 0.0 || v.z <= 0.0 {
        return vec2<f32>(0.0, 1.0);
    }
    let h = normalize(v + l);
    let g = 1.0 / (1.0 + smith(v, a) + smith(l, a));
    return vec2<f32>(d_ggx(h, a) * g / (4.0 * v.z), clamp(dot(v, h), 0.0, 1.0));
}

// What lies on the surface sends light from l to v, with the cosine (in the frames of the base and
// of the coat).
fn reflected_on(o: Lobes, v: vec3<f32>, l: vec3<f32>, cv: vec3<f32>, cl: vec3<f32>) -> vec3<f32> {
    var sum = o.fuzz * fuzz_lobe(v, l, o.fuzz_roughness);
    if o.coat.x > 0.0 {
        let s = highlight(cv, cl, o.coat_alpha);
        sum += o.coat * fresnel_at(o.coat_fresnel, s.y) * s.x;
    }
    if l.z > 0.0 {
        let s = highlight(v, l, o.alpha);
        sum += (o.metal * fresnel_at(o.metal_fresnel, s.y) + o.gloss * fresnel_at(o.gloss_fresnel, s.y)) * s.x;
    }
    return sum;
}

// What goes under the surface and comes out of it where it went in, with the cosine.
fn reflected_in(o: Lobes, v: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    if l.z <= 0.0 {
        return vec3<f32>(0.0);
    }
    return diffuse(o.diffuse, o.diffuse_roughness, v, l) * l.z;
}

fn reflected_subsurface(o: Lobes, l: vec3<f32>) -> vec3<f32> {
    return o.subsurface / PI * max(l.z, 0.0);
}
