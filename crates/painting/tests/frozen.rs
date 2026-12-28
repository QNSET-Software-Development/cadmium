//! Strokes already painted keep the look they were painted with.
//!
//! A project holds strokes, not pixels: whatever the brush engine does to a stroke tomorrow, it
//! does to the strokes of every project saved before. `fixtures/frozen_strokes.json` holds
//! strokes as Cadmium saved them in November 2026 (schema 11) and what they painted then, on the
//! CPU reference. They must load and paint the same. New brush features are settings that are off
//! in a stroke that does not name them; a change that cannot be one needs a version of the
//! evaluation in the project format.
//!
//! When strokes are to be *added* here, write the file anew with
//! `cargo test -p cadmium-painting --test frozen -- --ignored` and check in git that the results
//! of the strokes that were there did not change.

use cadmium_material::Channel;
use cadmium_mesh::{Bvh, SurfaceMesh, Vec3, fixtures};
use cadmium_painting::{
    Alignment, AlphaLibrary, BrushAlpha, BrushParams, BuiltinAlpha, ChannelValues, ImageLibrary,
    LayerRaster, PaintTarget, Stroke, StrokeOptions, StrokeSample, StrokeView, Symmetry, TexelMap,
    Tool, rasterize_strokes,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

const RES: u32 = 48;

#[derive(Serialize, Deserialize)]
struct Frozen {
    name: String,
    /// The stroke as the project file has it.
    stroke: serde_json::Value,
    dabs: usize,
    /// Coverage and red of every texel, 0-255, as hex.
    coverage: String,
    red: String,
}

fn file() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/frozen_strokes.json")
}

struct Sphere {
    surface: SurfaceMesh,
    bvh: Bvh,
    map: TexelMap,
}

fn sphere() -> Sphere {
    let surface = SurfaceMesh::from_scene(&fixtures::uv_sphere(32, 16, 1.0), 0).expect("uv");
    let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
        .map(|t| surface.triangle_positions(t))
        .collect();
    let bvh = Bvh::build(&tris);
    let map = TexelMap::build(&surface, 0, RES, RES, 3.0);
    Sphere { surface, bvh, map }
}

/// A layer with a band of paint (for the tools that move paint around), then `stroke`.
fn paint(s: &Sphere, stroke: &Stroke) -> (Vec<u8>, Vec<u8>) {
    let mut raster = LayerRaster::new(RES, RES);
    let mut strokes = Vec::new();
    if stroke.tool != Tool::Paint {
        let mut under = base("under", BrushParams::default());
        under.values = red([0.9, 0.2, 0.1]);
        under.brush.radius = 0.35;
        strokes.push(under);
    }
    strokes.push(stroke.clone());
    rasterize_strokes(
        PaintTarget {
            surface: &s.surface,
            bvh: &s.bvh,
            map: &s.map,
            alphas: AlphaLibrary::builtins(),
            images: ImageLibrary::empty(),
            material: 0,
            below: None,
        },
        &strokes,
        &mut raster,
    );
    let px = raster.channel(Channel::BaseColor).expect("painted");
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    (
        px.iter().map(|v| q(v.w)).collect(),
        px.iter().map(|v| q(v.x)).collect(),
    )
}

fn red(c: [f32; 3]) -> ChannelValues {
    let mut v = ChannelValues::new();
    v.insert(Channel::BaseColor, [c[0], c[1], c[2], 1.0]);
    v.insert(Channel::Roughness, [0.4; 4]);
    v
}

/// A curve over the front of the sphere, seen from the front.
fn base(_name: &str, brush: BrushParams) -> Stroke {
    let eye = Vec3::new(0.0, 0.0, 4.0);
    let view = glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective(0.8, 1.25, 0.1, 100.0);
    Stroke {
        tool: Tool::Paint,
        brush,
        values: red([0.8, 0.3, 0.1]),
        seed: 77,
        samples: (0..=12)
            .map(|i| {
                let t = i as f32 / 12.0;
                let (x, y) = (-0.6 + 1.2 * t, 0.35 * (t * 5.0).sin());
                let p = Vec3::new(x, y, (1.0 - x * x - y * y).max(0.0).sqrt());
                StrokeSample {
                    position: p,
                    normal: p,
                    view_dir: (p - eye).normalize(),
                    pressure: 0.6 + 0.4 * t,
                    time: t,
                    surface: None,
                    opacity: None,
                    segment_start: i == 7,
                    uv: None,
                    tangent: Some([1.0, 0.0, 0.0]),
                    radius: None,
                }
            })
            .collect(),
        view: Some(StrokeView::new(proj * view, 1.25)),
        options: StrokeOptions::default(),
    }
}

fn strokes() -> Vec<(&'static str, Stroke)> {
    let d = BrushParams {
        radius: 0.25,
        ..Default::default()
    };
    let alpha = |a| BrushAlpha::Builtin(a);
    let mut out: Vec<(&'static str, Stroke)> = [
        ("round", d),
        (
            "square follows",
            BrushParams {
                alpha: alpha(BuiltinAlpha::Square),
                hardness: 1.0,
                follow_path: true,
                aspect: 0.4,
                ..d
            },
        ),
        (
            "splatter dynamics",
            BrushParams {
                alpha: alpha(BuiltinAlpha::Splatter),
                hardness: 0.9,
                spacing: 0.4,
                size_jitter: 0.6,
                angle_jitter: 1.0,
                flow_jitter: 0.5,
                scatter: 0.8,
                ..d
            },
        ),
        (
            "grunge on the surface",
            BrushParams {
                alpha: alpha(BuiltinAlpha::Grunge),
                alignment: Alignment::Normal,
                angle_deg: 30.0,
                flow: 0.6,
                opacity: 0.8,
                pressure_flow: true,
                ..d
            },
        ),
        (
            "chalk along U with fades",
            BrushParams {
                alpha: alpha(BuiltinAlpha::Chalk),
                alignment: Alignment::Uv,
                size_fade_in: 2.0,
                flow_fade_in: 3.0,
                ..d
            },
        ),
        (
            "hatch along the stroke",
            BrushParams {
                alpha: alpha(BuiltinAlpha::Hatch),
                alignment: Alignment::Path,
                occlusion: true,
                ..d
            },
        ),
        (
            "star, mirrored and radial",
            BrushParams {
                alpha: alpha(BuiltinAlpha::Star),
                radius: 0.15,
                spacing: 0.9,
                symmetry: Symmetry {
                    mirror: [false, true, false],
                    radial: 3,
                    axis: 1,
                    center: [0.0; 3],
                },
                ..d
            },
        ),
        (
            "spray",
            BrushParams {
                alpha: alpha(BuiltinAlpha::Spray),
                angle_jitter: 1.0,
                ..d
            },
        ),
        (
            "diamond",
            BrushParams {
                alpha: alpha(BuiltinAlpha::Diamond),
                ..d
            },
        ),
    ]
    .into_iter()
    .map(|(n, b)| (n, base(n, b)))
    .collect();
    for (name, tool) in [
        ("erase", Tool::Erase),
        ("smudge", Tool::Smudge),
        ("clone", Tool::Clone),
        ("blur", Tool::Blur),
    ] {
        let mut s = base(name, d);
        s.tool = tool;
        s.options.clone_offset = [0.2, -0.3];
        out.push((name, s));
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn bytes(hex: &str) -> Vec<u8> {
    (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex"))
        .collect()
}

#[test]
#[ignore = "writes the fixture; run by hand to add strokes to it"]
fn write_frozen_strokes() {
    let s = sphere();
    let frozen: Vec<Frozen> = strokes()
        .into_iter()
        .map(|(name, stroke)| {
            let (coverage, red) = paint(&s, &stroke);
            Frozen {
                name: name.into(),
                dabs: stroke.dabs().len(),
                stroke: serde_json::to_value(&stroke).expect("json"),
                coverage: hex(&coverage),
                red: hex(&red),
            }
        })
        .collect();
    std::fs::create_dir_all(file().parent().expect("folder")).expect("folder");
    let mut text = serde_json::to_string_pretty(&frozen).expect("json");
    text.push('\n');
    std::fs::write(file(), text).expect("write");
}

#[test]
fn strokes_painted_before_paint_the_same() {
    let text = std::fs::read_to_string(file()).expect("fixture");
    let frozen: Vec<Frozen> = serde_json::from_str(&text).expect("json");
    assert!(frozen.len() >= 13);
    let s = sphere();
    for f in frozen {
        let stroke: Stroke = serde_json::from_value(f.stroke).expect("an old stroke loads");
        assert_eq!(stroke.dabs().len(), f.dabs, "{}: number of dabs", f.name);
        let (coverage, red) = paint(&s, &stroke);
        for (what, now, then) in [
            ("coverage", coverage, bytes(&f.coverage)),
            ("red", red, bytes(&f.red)),
        ] {
            assert_eq!(now.len(), then.len());
            // Other machines' sines may differ in the last bit: two 8-bit levels.
            let worst = now
                .iter()
                .zip(&then)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            assert!(worst <= 2, "{}: {what} differs by {worst} levels", f.name);
            assert!(
                then.iter().any(|&v| v > 100),
                "{}: paints something",
                f.name
            );
        }
    }
}
