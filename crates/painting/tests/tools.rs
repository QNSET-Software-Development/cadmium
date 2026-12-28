//! Painting tools on the CPU reference: clone, smudge, blur, projection, stencils and polygon
//! fill. Screen-space tools work through the stroke's camera and look the layer up on the 3D
//! surface, so they stay seamless across UV seams. (The GPU brush is checked against this
//! reference in `crates/gpu_compositor/tests/brush.rs`.)

use cadmium_material::Channel;
use cadmium_mesh::{Bvh, Scene, SurfaceMesh, Vec3, fixtures};
use cadmium_painting::{
    AlphaLibrary, BrushParams, ChannelValues, ImageLibrary, LayerRaster, PaintTarget, Placement,
    Projection, ResourceId, RgbaImage, Stencil, Stroke, StrokeOptions, StrokeSample, StrokeView,
    TexelMap, TexelState, Tool, rasterize_strokes,
};
use glam::{Vec2, Vec4};

struct Fixture {
    surface: SurfaceMesh,
    bvh: Bvh,
    map: TexelMap,
    images: ImageLibrary,
    view: StrokeView,
}

/// The split-seam plane (x in [-1, 1], y in [0, 1], two UV islands meeting at x = 0) seen from
/// the front.
fn plane(res: u32) -> Fixture {
    fixture(fixtures::split_seam_plane(8), res)
}

fn fixture(scene: Scene, res: u32) -> Fixture {
    let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv");
    let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
        .map(|t| surface.triangle_positions(t))
        .collect();
    let bvh = Bvh::build(&tris);
    let map = TexelMap::build(&surface, 0, res, res, 3.0);
    let eye = Vec3::new(0.0, 0.5, 4.0);
    let view = glam::camera::rh::view::look_at_mat4(eye, Vec3::new(0.0, 0.5, 0.0), Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective(0.6, 1.5, 0.1, 100.0);
    Fixture {
        surface,
        bvh,
        map,
        images: ImageLibrary::default(),
        view: StrokeView::new(proj * view, 1.5),
    }
}

impl Fixture {
    fn target(&self) -> PaintTarget<'_> {
        PaintTarget {
            below: None,
            surface: &self.surface,
            bvh: &self.bvh,
            map: &self.map,
            alphas: AlphaLibrary::builtins(),
            images: &self.images,
            material: 0,
        }
    }

    fn paint(&self, strokes: &[Stroke]) -> LayerRaster {
        let mut raster = LayerRaster::new(self.map.width(), self.map.height());
        rasterize_strokes(self.target(), strokes, &mut raster);
        raster
    }

    /// The layer value (premultiplied) at the interior sample nearest `at`.
    fn at(&self, raster: &LayerRaster, channel: Channel, at: Vec3) -> Vec4 {
        let Some(px) = raster.channel(channel) else {
            return Vec4::ZERO;
        };
        let s = (0..self.map.triangle_count() as u32)
            .flat_map(|t| self.map.samples_of(t).iter().copied())
            .filter(|s| self.map.state(s.texel) == TexelState::Interior)
            .min_by(|a, b| {
                (a.position - at)
                    .length()
                    .total_cmp(&(b.position - at).length())
            })
            .expect("samples");
        px[s.texel as usize]
    }

    fn stroke(&self, tool: Tool, brush: BrushParams, points: &[Vec3]) -> Stroke {
        Stroke {
            tool,
            brush,
            values: red(),
            seed: 1,
            samples: points
                .iter()
                .enumerate()
                .map(|(i, &p)| StrokeSample {
                    tangent: None,
                    radius: None,
                    uv: None,
                    position: p,
                    normal: Vec3::Z,
                    view_dir: (p - Vec3::new(0.0, 0.5, 4.0)).normalize(),
                    pressure: 1.0,
                    time: i as f32 * 0.01,
                    surface: None,
                    opacity: None,
                    segment_start: false,
                })
                .collect(),
            view: Some(self.view),
            options: StrokeOptions::default(),
        }
    }

    fn screen(&self, p: Vec3) -> Vec2 {
        self.view.frame().to_view(p).expect("visible")
    }
}

fn red() -> ChannelValues {
    let mut v = ChannelValues::new();
    v.insert(Channel::BaseColor, [1.0, 0.0, 0.0, 1.0]);
    v
}

fn line(from: Vec3, to: Vec3, n: usize) -> Vec<Vec3> {
    (0..=n)
        .map(|i| from.lerp(to, i as f32 / n as f32))
        .collect()
}

fn hard(radius: f32) -> BrushParams {
    BrushParams {
        radius,
        hardness: 0.9,
        ..Default::default()
    }
}

#[test]
fn clone_copies_paint_from_the_offset_across_the_seam() {
    let f = plane(256);
    let dot = Vec3::new(-0.4, 0.5, 0.0);
    let target = Vec3::new(0.4, 0.5, 0.0);
    let paint = f.stroke(Tool::Paint, hard(0.12), &[dot]);
    let mut clone = f.stroke(
        Tool::Clone,
        hard(0.25),
        &line(target - Vec3::X * 0.05, target + Vec3::X * 0.05, 4),
    );
    // Source = where the dot is, relative to where the clone starts.
    clone.options.clone_offset = (f.screen(dot) - f.screen(target)).to_array();
    let before = f.paint(std::slice::from_ref(&paint));
    let after = f.paint(&[paint, clone]);
    assert!(f.at(&before, Channel::BaseColor, target).w < 0.01);
    // The dot (left UV island) now also appears on the right island, at full strength.
    let copied = f.at(&after, Channel::BaseColor, target);
    assert!(copied.w > 0.95 && copied.x > 0.95, "{copied}");
    // Around it, cloned transparency keeps the layer clear.
    assert!(
        f.at(
            &after,
            Channel::BaseColor,
            target + Vec3::new(0.2, 0.0, 0.0)
        )
        .w < 0.01
    );
    // The source is untouched.
    assert!(f.at(&after, Channel::BaseColor, dot).w > 0.95);
}

#[test]
fn smudge_drags_paint_along_the_stroke() {
    let f = plane(256);
    let dot = Vec3::new(-0.3, 0.5, 0.0);
    let paint = f.stroke(Tool::Paint, hard(0.1), &[dot]);
    let smudge = f.stroke(
        Tool::Smudge,
        BrushParams {
            radius: 0.12,
            hardness: 0.6,
            spacing: 0.05,
            ..Default::default()
        },
        &line(dot, Vec3::new(0.3, 0.5, 0.0), 30),
    );
    let before = f.paint(std::slice::from_ref(&paint));
    let after = f.paint(&[paint, smudge.clone()]);
    let ahead = Vec3::new(0.0, 0.5, 0.0);
    assert!(f.at(&before, Channel::BaseColor, ahead).w < 0.01);
    // Paint was carried towards the stroke's end (across the seam at x = 0)...
    let carried = f.at(&after, Channel::BaseColor, ahead).w;
    assert!(carried > 0.05, "{carried}");
    // ...and thinned where it started.
    assert!(f.at(&after, Channel::BaseColor, dot).w < 0.99);
    // A stroke is replayed identically.
    assert_eq!(
        after,
        f.paint(&[f.stroke(Tool::Paint, hard(0.1), &[dot]), smudge])
    );
}

#[test]
fn blur_softens_an_edge_without_moving_paint() {
    let f = plane(256);
    // A hard vertical edge of paint at x = -0.5.
    let fill = f.stroke(
        Tool::Paint,
        hard(0.2),
        &line(Vec3::new(-0.75, 0.0, 0.0), Vec3::new(-0.75, 1.0, 0.0), 20),
    );
    let mut blur = f.stroke(
        Tool::Blur,
        BrushParams {
            radius: 0.2,
            hardness: 1.0,
            flow: 1.0,
            ..Default::default()
        },
        &line(Vec3::new(-0.55, 0.3, 0.0), Vec3::new(-0.55, 0.7, 0.0), 10),
    );
    blur.options.blur_radius = 1.0;
    let before = f.paint(std::slice::from_ref(&fill));
    let after = f.paint(&[fill, blur]);
    let inside = Vec3::new(-0.6, 0.5, 0.0);
    let outside = Vec3::new(-0.5, 0.5, 0.0);
    let (bi, bo) = (
        f.at(&before, Channel::BaseColor, inside).w,
        f.at(&before, Channel::BaseColor, outside).w,
    );
    let (ai, ao) = (
        f.at(&after, Channel::BaseColor, inside).w,
        f.at(&after, Channel::BaseColor, outside).w,
    );
    assert!(
        bi > 0.99 && bo < 0.01,
        "a hard edge to start with: {bi} {bo}"
    );
    assert!(
        ai < bi - 0.05 && ao > bo + 0.05,
        "the edge softened: {ai} {ao}"
    );
    // Far away nothing changed.
    let far = Vec3::new(-0.75, 0.05, 0.0);
    assert_eq!(
        f.at(&before, Channel::BaseColor, far),
        f.at(&after, Channel::BaseColor, far)
    );
}

fn quadrants() -> RgbaImage {
    // 2x2: red, green / blue, transparent.
    RgbaImage {
        width: 2,
        height: 2,
        data: vec![
            255, 0, 0, 255, 0, 255, 0, 255, //
            0, 0, 255, 255, 0, 0, 0, 0,
        ],
    }
}

#[test]
fn projection_paints_the_image_where_it_lies_on_screen() {
    let mut f = plane(256);
    f.images.insert(ResourceId(7), quadrants());
    let center = Vec3::new(0.0, 0.5, 0.0);
    let mut s = f.stroke(Tool::Paint, hard(0.6), &[center]);
    s.options.projection = Some(Projection {
        space: Default::default(),
        images: [(Channel::BaseColor, ResourceId(7))].into(),
        placement: Placement {
            center: f.screen(center).to_array(),
            scale: (f.screen(Vec3::new(0.0, 0.9, 0.0)) - f.screen(center)).y,
            ..Default::default()
        },
    });
    let r = f.paint(&[s]);
    let px = |x: f32, y: f32| f.at(&r, Channel::BaseColor, Vec3::new(x, y, 0.0));
    // Image corners (with the bilinear blend away from the centre lines).
    let tl = px(-0.3, 0.8);
    let tr = px(0.3, 0.8);
    let bl = px(-0.3, 0.2);
    let br = px(0.3, 0.2);
    assert!(tl.x > 0.9 && tl.y < 0.1 && tl.w > 0.99, "red {tl}");
    assert!(tr.y > 0.9 && tr.x < 0.1, "green {tr}");
    assert!(bl.z > 0.9, "blue {bl}");
    assert!(
        br.w < 0.01,
        "transparent part of the image paints nothing: {br}"
    );
}

/// A stroke's texture mask (what a quick mask leaves on it) lies across the texture, whatever
/// the view: the stroke paints where the image is white and as far as its grey allows.
#[test]
fn a_texture_mask_limits_the_stroke_by_texel() {
    let mut f = plane(256);
    // The left half of the texture white (the plane's left island is there), the right black.
    let data = (0..8 * 8)
        .flat_map(|i| if i % 8 < 4 { [255; 4] } else { [0, 0, 0, 255] })
        .collect();
    f.images.insert(
        ResourceId(11),
        RgbaImage {
            width: 8,
            height: 8,
            data,
        },
    );
    f.images.insert(
        ResourceId(12),
        RgbaImage {
            width: 1,
            height: 1,
            data: vec![128, 128, 128, 255],
        },
    );
    let pts = line(Vec3::new(-0.6, 0.5, 0.0), Vec3::new(0.6, 0.5, 0.0), 24);
    let coverage = |f: &Fixture, mask: Option<u64>, passes: usize| {
        let mut s = f.stroke(Tool::Paint, hard(0.15), &pts.repeat(passes));
        s.options.mask = mask.map(ResourceId);
        assert_eq!(s.resources().len(), usize::from(mask.is_some()));
        let r = f.paint(&[s]);
        let at = |x: f32| f.at(&r, Channel::BaseColor, Vec3::new(x, 0.5, 0.0)).w;
        (at(-0.5), at(0.5))
    };
    let (left, right) = coverage(&f, None, 1);
    assert!(left > 0.95 && right > 0.95, "{left} {right}");
    let (left, right) = coverage(&f, Some(11), 1);
    assert!(left > 0.95 && right < 0.05, "{left} {right}");
    // Grey limits the stroke however often it passes; a mask that is gone limits nothing.
    let (left, right) = coverage(&f, Some(12), 3);
    assert!(
        (left - 0.5).abs() < 0.02 && (right - 0.5).abs() < 0.02,
        "{left} {right}"
    );
    let (left, right) = coverage(&f, Some(99), 1);
    assert!(left > 0.95 && right > 0.95, "{left} {right}");
}

#[test]
fn stencil_masks_the_brush() {
    let mut f = plane(256);
    // Left half black, right half white.
    let data = (0..64 * 64)
        .flat_map(|i| {
            if i % 64 < 32 {
                [0, 0, 0, 255]
            } else {
                [255; 4]
            }
        })
        .collect();
    f.images.insert(
        ResourceId(9),
        RgbaImage {
            width: 64,
            height: 64,
            data,
        },
    );
    let pts = line(Vec3::new(-0.6, 0.5, 0.0), Vec3::new(0.6, 0.5, 0.0), 24);
    let stencil = |invert| Stencil {
        image: ResourceId(9),
        placement: Placement {
            center: [0.0, 0.0],
            scale: 4.0,
            ..Default::default()
        },
        invert,
    };
    for invert in [false, true] {
        let mut s = f.stroke(Tool::Paint, hard(0.15), &pts);
        s.options.stencil = Some(stencil(invert));
        let r = f.paint(&[s]);
        let left = f.at(&r, Channel::BaseColor, Vec3::new(-0.5, 0.5, 0.0)).w;
        let right = f.at(&r, Channel::BaseColor, Vec3::new(0.5, 0.5, 0.0)).w;
        if invert {
            assert!(left > 0.95 && right < 0.05, "inverted: {left} {right}");
        } else {
            assert!(left < 0.05 && right > 0.95, "{left} {right}");
        }
    }
    // A grey stencil limits coverage however often the brush passes.
    f.images.insert(
        ResourceId(10),
        RgbaImage {
            width: 1,
            height: 1,
            data: vec![128, 128, 128, 255],
        },
    );
    let mut s = f.stroke(Tool::Paint, hard(0.15), &[pts.clone(), pts].concat());
    s.options.stencil = Some(Stencil {
        image: ResourceId(10),
        ..stencil(false)
    });
    let r = f.paint(&[s]);
    let w = f.at(&r, Channel::BaseColor, Vec3::new(0.0, 0.5, 0.0)).w;
    assert!((w - 128.0 / 255.0).abs() < 0.01, "{w}");
}

#[test]
fn polygon_fill_covers_exactly_the_selected_triangles() {
    let f = plane(128);
    let selected: Vec<u32> = (0..f.surface.triangles.len() as u32)
        .filter(|&t| {
            let [a, b, c] = f.surface.triangle_positions(t);
            ((a + b + c) / 3.0).x < -0.5
        })
        .collect();
    let mut s = f.stroke(Tool::Paint, hard(0.01), &[Vec3::new(-0.9, 0.5, 0.0)]);
    s.options.fill = Some(selected.clone());
    let r = f.paint(&[s.clone()]);
    let px = r.channel(Channel::BaseColor).expect("painted");
    for t in 0..f.surface.triangles.len() as u32 {
        for sample in f.map.samples_of(t) {
            if f.map.state(sample.texel) != TexelState::Interior {
                continue;
            }
            let inside = selected.contains(&t);
            let w = px[sample.texel as usize].w;
            if inside {
                assert_eq!(w, 1.0, "selected triangle {t} is fully covered");
            } else if sample.position.x > -0.45 {
                assert_eq!(w, 0.0, "unselected triangle {t} stays clear");
            }
        }
    }
    // Fill erases too, and only the selection.
    let mut erase = s.clone();
    erase.tool = Tool::Erase;
    erase.options.fill = Some(selected[..selected.len() / 2].to_vec());
    let r2 = f.paint(&[s, erase]);
    let px2 = r2.channel(Channel::BaseColor).expect("painted");
    let cleared = px2
        .iter()
        .zip(px)
        .filter(|(a, b)| a.w == 0.0 && b.w > 0.0)
        .count();
    assert!(cleared > 0);
}

#[test]
fn tools_without_a_source_leave_the_layer_alone() {
    let f = plane(128);
    let dot = Vec3::new(0.2, 0.5, 0.0);
    let paint = f.stroke(Tool::Paint, hard(0.1), &[dot]);
    // A clone source off the model copies nothing.
    let mut clone = f.stroke(Tool::Clone, hard(0.3), &[dot]);
    clone.options.clone_offset = [5.0, 0.0];
    let before = f.paint(std::slice::from_ref(&paint));
    assert_eq!(before, f.paint(&[paint.clone(), clone]));
    // Without a camera, what is read through it does nothing.
    let mut blind = f.stroke(Tool::Clone, hard(0.3), &[dot]);
    blind.view = None;
    assert_eq!(before, f.paint(&[paint, blind]));
}

#[test]
fn strokes_along_a_path_find_the_surface_under_them() {
    // Smudged and blurred without a camera (as paths are), over the seam: nearly as with one
    // that looks straight at the surface.
    let f = plane(128);
    let from = Vec3::new(-0.2, 0.5, 0.0);
    let paint = f.stroke(Tool::Paint, hard(0.12), &[from]);
    let way: Vec<Vec3> = (0..12)
        .map(|k| from + Vec3::X * (k as f32 * 0.04))
        .collect();
    for tool in [Tool::Smudge, Tool::Blur] {
        let seen = f.stroke(tool, hard(0.12), &way);
        let mut blind = seen.clone();
        blind.view = None;
        for s in &mut blind.samples {
            s.view_dir = -Vec3::Z;
        }
        let (a, b) = (
            f.paint(&[paint.clone(), seen]),
            f.paint(&[paint.clone(), blind]),
        );
        assert_ne!(a, f.paint(std::slice::from_ref(&paint)));
        for x in [-0.25, -0.05, 0.05, 0.15] {
            let at = Vec3::new(x, 0.52, 0.0);
            let (a, b) = (
                f.at(&a, Channel::BaseColor, at),
                f.at(&b, Channel::BaseColor, at),
            );
            assert!(
                (a - b).abs().max_element() < 0.08,
                "{tool:?} at {x}: {a}, {b}"
            );
        }
    }
}

#[test]
fn tool_strokes_round_trip_through_json() {
    let f = plane(32);
    let mut s = f.stroke(Tool::Clone, hard(0.1), &[Vec3::ZERO]);
    s.options.clone_offset = [0.25, -0.5];
    s.options.stencil = Some(Stencil {
        image: ResourceId(3),
        placement: Placement::default(),
        invert: true,
    });
    s.options.fill = Some(vec![1, 2, 3]);
    let json = serde_json::to_string(&s).expect("json");
    let back: Stroke = serde_json::from_str(&json).expect("parse");
    assert_eq!(back, s);
    // Plain strokes keep the old, compact form.
    let mut plain = f.stroke(Tool::Paint, hard(0.1), &[Vec3::ZERO]);
    plain.view = None;
    let json = serde_json::to_string(&plain).expect("json");
    assert!(
        !json.contains("\"options\"") && !json.contains("\"view\""),
        "{json}"
    );
}

// ---- Strokes painted in the 2D view (UV space) ------------------------------------------------

/// The split-seam plane's left island maps uv to 3D as x = -1 + (u - 0.05) / 0.4,
/// y = 1 - (v - 0.3) / 0.4.
fn left_island(uv: Vec2) -> Vec3 {
    Vec3::new(-1.0 + (uv.x - 0.05) / 0.4, 1.0 - (uv.y - 0.3) / 0.4, 0.0)
}

/// UV-space view units per world unit on the split-seam plane (0.4 uv = 0.8 view units).
const UV_SCALE: f32 = 0.8;

fn uv_stroke(tool: Tool, brush: BrushParams, uvs: &[Vec2]) -> Stroke {
    Stroke {
        tool,
        brush,
        values: red(),
        seed: 1,
        samples: uvs
            .iter()
            .enumerate()
            .map(|(i, &uv)| StrokeSample {
                tangent: None,
                radius: None,
                position: left_island(uv),
                normal: Vec3::Z,
                view_dir: -Vec3::Z,
                pressure: 1.0,
                time: i as f32 * 0.01,
                surface: None,
                opacity: None,
                segment_start: false,
                uv: Some(uv.to_array()),
            })
            .collect(),
        view: Some(StrokeView::uv(UV_SCALE, 1.0)),
        options: StrokeOptions::default(),
    }
}

fn uv_line(from: Vec2, to: Vec2, n: usize) -> Vec<Vec2> {
    (0..=n)
        .map(|i| from.lerp(to, i as f32 / n as f32))
        .collect()
}

/// The layer value at the texel holding `uv`.
fn at_uv(f: &Fixture, raster: &LayerRaster, uv: Vec2) -> Vec4 {
    let (w, h) = (f.map.width(), f.map.height());
    let t = (uv.y * h as f32) as u32 * w + (uv.x * w as f32) as u32;
    raster
        .channel(Channel::BaseColor)
        .map_or(Vec4::ZERO, |px| px[t as usize])
}

#[test]
fn projection_in_the_2d_view_follows_the_uv_layout() {
    let mut f = plane(256);
    f.images.insert(ResourceId(7), quadrants());
    let center = Vec2::new(0.25, 0.5);
    let mut s = uv_stroke(Tool::Paint, hard(0.4), &[center]);
    s.options.projection = Some(Projection {
        space: Default::default(),
        images: [(Channel::BaseColor, ResourceId(7))].into(),
        placement: Placement {
            center: cadmium_painting::uv_to_view(center, 1.0).to_array(),
            // Half height 0.2 view units = 0.1 in uv: the image covers uv 0.15..0.35, 0.4..0.6.
            scale: 0.2,
            ..Default::default()
        },
    });
    let r = f.paint(&[s]);
    let tl = at_uv(&f, &r, Vec2::new(0.17, 0.42));
    let tr = at_uv(&f, &r, Vec2::new(0.33, 0.42));
    let bl = at_uv(&f, &r, Vec2::new(0.17, 0.58));
    let br = at_uv(&f, &r, Vec2::new(0.33, 0.58));
    assert!(tl.x > 0.9 && tl.w > 0.99, "red, top-left in uv: {tl}");
    assert!(tr.y > 0.9, "green: {tr}");
    assert!(bl.z > 0.9, "blue: {bl}");
    assert!(br.w < 0.01, "transparent quadrant: {br}");
    // Outside the image nothing is painted, though the brush reaches there.
    assert!(at_uv(&f, &r, Vec2::new(0.4, 0.5)).w < 0.01);
}

#[test]
fn clone_smudge_and_blur_work_in_uv_space() {
    let f = plane(256);
    let dot = Vec2::new(0.15, 0.4);
    let paint = uv_stroke(Tool::Paint, hard(0.06), &[dot]);
    // Clone the dot to uv (0.35, 0.6), by a UV-space offset.
    let target = Vec2::new(0.35, 0.6);
    let mut clone = uv_stroke(Tool::Clone, hard(0.1), &[target]);
    clone.options.clone_offset = (cadmium_painting::uv_to_view(dot, 1.0)
        - cadmium_painting::uv_to_view(target, 1.0))
    .to_array();
    let r = f.paint(&[paint.clone(), clone]);
    let c = at_uv(&f, &r, target);
    assert!(c.w > 0.95 && c.x > 0.95, "cloned in uv: {c}");

    // Smudge drags the dot along the uv path.
    let ahead = Vec2::new(0.25, 0.4);
    let smudge = uv_stroke(
        Tool::Smudge,
        BrushParams {
            radius: 0.08,
            hardness: 0.6,
            spacing: 0.05,
            ..Default::default()
        },
        &uv_line(dot, Vec2::new(0.3, 0.4), 30),
    );
    let before = f.paint(std::slice::from_ref(&paint));
    let after = f.paint(&[paint.clone(), smudge.clone()]);
    assert!(at_uv(&f, &before, ahead).w < 0.01);
    assert!(
        at_uv(&f, &after, ahead).w > 0.05,
        "{}",
        at_uv(&f, &after, ahead)
    );
    assert_eq!(
        after,
        f.paint(&[paint.clone(), smudge]),
        "replays identically"
    );

    // Blur softens the dot's edge in uv space.
    let mut blur = uv_stroke(Tool::Blur, hard(0.15), &[dot]);
    blur.options.blur_radius = 1.0;
    let blurred = f.paint(&[paint, blur]);
    let edge = dot + Vec2::new(0.035, 0.0);
    assert!(
        (at_uv(&f, &blurred, edge).w - at_uv(&f, &before, edge).w).abs() > 0.05,
        "the edge changed"
    );
    assert!(
        at_uv(&f, &blurred, dot).w < at_uv(&f, &before, dot).w,
        "the centre softened"
    );
}

#[test]
fn uv_space_lookups_stay_on_the_texture_set() {
    let f = plane(128);
    let dot = Vec2::new(0.15, 0.4);
    let paint = uv_stroke(Tool::Paint, hard(0.06), &[dot]);
    // A source between the islands (no surface there) copies nothing.
    let mut clone = uv_stroke(Tool::Clone, hard(0.06), &[dot]);
    clone.options.clone_offset = (cadmium_painting::uv_to_view(Vec2::new(0.5, 0.1), 1.0)
        - cadmium_painting::uv_to_view(dot, 1.0))
    .to_array();
    let before = f.paint(std::slice::from_ref(&paint));
    assert_eq!(before, f.paint(&[paint, clone]));
    // UV views serialize their space; camera views keep the old form.
    let json = serde_json::to_string(&StrokeView::uv(0.8, 1.0)).expect("json");
    assert!(json.contains("\"space\":\"uv\""), "{json}");
    let back: StrokeView = serde_json::from_str(&json).expect("parse");
    assert_eq!(back, StrokeView::uv(0.8, 1.0));
}

#[test]
fn brush_space_projection_textures_each_dab() {
    let mut f = plane(256);
    // Left half red, right half blue.
    f.images.insert(
        ResourceId(5),
        RgbaImage {
            width: 2,
            height: 1,
            data: vec![255, 0, 0, 255, 0, 0, 255, 255],
        },
    );
    let at = Vec3::new(-0.5, 0.5, 0.0);
    let mut s = f.stroke(Tool::Paint, hard(0.3), &[at]);
    s.options.projection = Some(Projection {
        images: [(Channel::BaseColor, ResourceId(5))].into(),
        // Far off screen: brush space ignores the placement.
        placement: Placement {
            center: [50.0, 50.0],
            ..Default::default()
        },
        space: cadmium_painting::ProjectionSpace::Brush,
    });
    let r = f.paint(&[s]);
    let left = f.at(&r, Channel::BaseColor, at - Vec3::X * 0.15);
    let right = f.at(&r, Channel::BaseColor, at + Vec3::X * 0.15);
    assert!(left.x > 0.9 && left.z < 0.1, "{left}");
    assert!(right.z > 0.9 && right.x < 0.1, "{right}");
}
