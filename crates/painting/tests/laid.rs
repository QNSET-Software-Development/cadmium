//! Paint laid in one piece: ribbons, filled paths and warped pictures (the reference both
//! compositors take it from).

use cadmium_material::Channel;
use cadmium_mesh::{Bvh, Scene, SurfaceMesh, Vec3, fixtures};
use cadmium_painting::{
    AlphaLibrary, BrushParams, BuiltinRibbon, ChannelValues, Ground, ImageLibrary, LaidPaint,
    LayerRaster, PaintTarget, PathPoint, PathShape, Repeat, ResourceId, RgbaImage, Ribbon,
    RibbonFit, Stroke, StrokeOptions, StrokePath, StrokeSample, SurfaceTexture, Symmetry, TexelMap,
    TexelState, TexturePlacement, TextureProjection, TextureSource, Tool, WarpFit, WarpGrid,
    WarpedPicture, rasterize_strokes,
};
use glam::{Vec2, Vec4};
use std::sync::Arc;

struct Fixture {
    surface: SurfaceMesh,
    bvh: Bvh,
    map: TexelMap,
    images: ImageLibrary,
}

const PICTURE: ResourceId = ResourceId(7);

fn fixture(scene: Scene, res: u32) -> Fixture {
    let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv");
    let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
        .map(|t| surface.triangle_positions(t))
        .collect();
    let mut images = ImageLibrary::default();
    // Red on the left, blue on the right, with a clear stripe along the bottom quarter.
    let (w, h) = (64u32, 32u32);
    let data = (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            let a = if y >= h * 3 / 4 { 0 } else { 255 };
            if x < w / 2 {
                [255, 0, 0, a]
            } else {
                [0, 0, 255, a]
            }
        })
        .collect();
    images.insert(
        PICTURE,
        RgbaImage {
            width: w,
            height: h,
            data,
        },
    );
    Fixture {
        bvh: Bvh::build(&tris),
        map: TexelMap::build(&surface, 0, res, res, 3.0),
        surface,
        images,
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

    fn ground(&self) -> Ground<'_> {
        Ground::new(&self.surface, &self.bvh)
    }

    fn paint(&self, strokes: &[Stroke]) -> LayerRaster {
        let mut raster = LayerRaster::new(self.map.width(), self.map.height());
        rasterize_strokes(self.target(), strokes, &mut raster);
        raster
    }

    /// The layer's value (premultiplied) at the texel nearest `at`.
    fn at(&self, raster: &LayerRaster, channel: Channel, at: Vec3) -> Vec4 {
        let Some(px) = raster.channel(channel) else {
            return Vec4::ZERO;
        };
        let s = (0..self.map.triangle_count() as u32)
            .flat_map(|t| self.map.samples_of(t).iter().copied())
            .filter(|s| self.map.state(s.texel) == TexelState::Interior)
            .min_by(|a, b| {
                let d = |s: &cadmium_painting::TexelSample| (s.position - at).length_squared();
                d(a).total_cmp(&d(b))
            })
            .expect("samples");
        px[s.texel as usize]
    }

    /// The area painted, by the texels' share of the surface.
    fn area(&self, raster: &LayerRaster, channel: Channel) -> f32 {
        let Some(px) = raster.channel(channel) else {
            return 0.0;
        };
        (0..self.map.triangle_count() as u32)
            .map(|t| {
                let on: Vec<f32> = self
                    .map
                    .samples_of(t)
                    .iter()
                    .filter(|s| self.map.state(s.texel) == TexelState::Interior)
                    .map(|s| px[s.texel as usize].w)
                    .collect();
                let [a, b, c] = self.surface.triangle_positions(t);
                (b - a).cross(c - a).length() * 0.5 * on.iter().sum::<f32>()
                    / on.len().max(1) as f32
            })
            .sum()
    }
}

/// A stroke of `radius` along a path through `points` (each with its normal), as the application
/// makes one: a sample every half radius.
fn along(points: &[(Vec3, Vec3)], closed: bool, shape: PathShape, radius: f32) -> Stroke {
    let path = StrokePath {
        shape,
        points: points
            .iter()
            .map(|(p, n)| PathPoint {
                handle: Some(Vec3::ZERO),
                ..PathPoint::new(*p, *n, None)
            })
            .collect(),
        closed,
    };
    let samples = path
        .curve(radius * 0.5)
        .into_iter()
        .map(|p| StrokeSample {
            position: p.position,
            normal: p.normal,
            view_dir: -p.normal,
            pressure: 1.0,
            time: 0.0,
            surface: None,
            segment_start: false,
            uv: None,
            tangent: None,
            radius: None,
            opacity: None,
        })
        .collect();
    Stroke {
        tool: Tool::Paint,
        brush: BrushParams {
            radius,
            hardness: 1.0,
            ..Default::default()
        },
        values: ChannelValues::from([(Channel::Roughness, [0.5, 0.5, 0.5, 1.0])]),
        seed: 1,
        samples,
        view: None,
        options: StrokeOptions {
            path: Some(path),
            ..Default::default()
        },
    }
}

fn flat(points: &[(f32, f32)]) -> Vec<(Vec3, Vec3)> {
    points
        .iter()
        .map(|(x, y)| (Vec3::new(*x, *y, 0.0), Vec3::Z))
        .collect()
}

fn picture_ribbon(fit: RibbonFit) -> PathShape {
    PathShape::Ribbon {
        ribbon: Ribbon {
            fit,
            ..Ribbon::of(TextureSource::Image(PICTURE))
        },
    }
}

fn plane() -> Fixture {
    fixture(fixtures::split_seam_plane(8), 256)
}

#[test]
fn a_ribbon_lays_its_picture_along_the_path() {
    let f = plane();
    // From left to right over the seam, 0.2 wide.
    let mut s = along(
        &flat(&[(-0.8, 0.5), (0.8, 0.5)]),
        false,
        picture_ribbon(RibbonFit::Stretch),
        0.1,
    );
    s.values.insert(Channel::BaseColor, [0.0, 1.0, 0.0, 1.0]);
    let r = f.paint(std::slice::from_ref(&s));
    let base = |x: f32, y: f32| f.at(&r, Channel::BaseColor, Vec3::new(x, y, 0.0));
    let near = |a: Vec4, b: [f32; 4]| (a - Vec4::from(b)).abs().max_element() < 0.02;
    // Its left half is red, its right half blue; the clear stripe is at the bottom: to the
    // right of the way the path runs.
    assert!(near(base(-0.6, 0.52), [1.0, 0.0, 0.0, 1.0]));
    assert!(near(base(0.6, 0.52), [0.0, 0.0, 1.0, 1.0]));
    assert!(near(base(-0.6, 0.42), [0.0; 4]) && near(base(-0.6, 0.58), [1.0, 0.0, 0.0, 1.0]));
    // Other channels take the material's value where the picture is solid.
    let rough = f.at(&r, Channel::Roughness, Vec3::new(0.3, 0.55, 0.0));
    assert!(near(rough, [0.5, 0.5, 0.5, 1.0]));
    // It ends where the path does, and is as wide as the brush.
    for (x, y) in [(-0.85, 0.52), (0.85, 0.52), (0.0, 0.65), (0.0, 0.35)] {
        assert!(near(base(x, y), [0.0; 4]), "{x}, {y}");
    }
    let area = f.area(&r, Channel::BaseColor);
    assert!((area - 1.6 * 0.2 * 0.75).abs() < 0.01, "{area}");
    // The other way round, the picture is upside down and starts at the right.
    s.samples.reverse();
    let r = f.paint(&[s]);
    let v = f.at(&r, Channel::BaseColor, Vec3::new(0.6, 0.48, 0.0));
    assert!(near(v, [1.0, 0.0, 0.0, 1.0]));
}

#[test]
fn a_ribbon_laid_once_keeps_its_proportions() {
    let f = plane();
    let s = along(
        &flat(&[(-0.8, 0.5), (0.8, 0.5)]),
        false,
        picture_ribbon(RibbonFit::Once),
        0.1,
    );
    let r = f.paint(&[s]);
    // Twice as long as wide, in the middle, less the clear quarter.
    let area = f.area(&r, Channel::Roughness);
    assert!((area - 0.4 * 0.2 * 0.75).abs() < 0.004, "{area}");
    assert!(f.at(&r, Channel::Roughness, Vec3::new(0.15, 0.55, 0.0)).w > 0.99);
    assert!(f.at(&r, Channel::Roughness, Vec3::new(0.25, 0.55, 0.0)).w < 0.01);
}

#[test]
fn a_closed_ribbon_has_no_ends_and_corners_no_gaps() {
    let f = plane();
    let tape = PathShape::Ribbon {
        ribbon: Ribbon {
            relief: false,
            ..Ribbon::of(TextureSource::Ribbon(BuiltinRibbon::Tape))
        },
    };
    let ring = flat(&[(-0.5, 0.2), (0.5, 0.2), (0.5, 0.8), (-0.5, 0.8)]);
    let r = f.paint(&[along(&ring, true, tape, 0.08)]);
    // All along its middle, the corners and the start included.
    for k in 0..200 {
        let t = k as f32 / 50.0;
        let (a, b) = (ring[t as usize % 4].0, ring[(t as usize + 1) % 4].0);
        let p = a.lerp(b, t.fract());
        assert!(f.at(&r, Channel::Roughness, p).w > 0.97, "{p}");
    }
    assert!(f.at(&r, Channel::Roughness, Vec3::new(0.0, 0.5, 0.0)).w < 0.01);
}

#[test]
fn a_ribbon_that_crosses_itself_lies_over_itself() {
    let f = plane();
    let mut s = along(
        &flat(&[(-0.6, 0.5), (0.6, 0.5), (0.6, 0.9), (0.0, 0.9), (0.0, 0.1)]),
        false,
        picture_ribbon(RibbonFit::Stretch),
        0.06,
    );
    s.values.insert(Channel::BaseColor, [0.0, 1.0, 0.0, 1.0]);
    let r = f.paint(&[s]);
    // The end (blue) is on top of the start (red), except where its picture is clear: the
    // lower quarter is on the right of a way that leads down, which is the left here.
    let at = |x: f32, y: f32| f.at(&r, Channel::BaseColor, Vec3::new(x, y, 0.0));
    assert!(at(0.03, 0.51).z > 0.9, "{:?}", at(0.03, 0.51));
    assert!(at(-0.045, 0.51).x > 0.9, "{:?}", at(-0.045, 0.51));
}

#[test]
fn mirrored_ribbons_are_mirrored() {
    let f = plane();
    let mut s = along(
        &flat(&[(0.2, 0.5), (0.8, 0.5)]),
        false,
        picture_ribbon(RibbonFit::Stretch),
        0.1,
    );
    s.values.insert(Channel::BaseColor, [0.0, 1.0, 0.0, 1.0]);
    s.brush.symmetry = Symmetry {
        mirror: [true, false, false],
        ..Default::default()
    };
    let r = f.paint(&[s]);
    let at = |x: f32, y: f32| f.at(&r, Channel::BaseColor, Vec3::new(x, y, 0.0));
    for x in [0.3f32, 0.7] {
        assert!(
            (at(x, 0.55) - at(-x, 0.55)).abs().max_element() < 0.02,
            "{x}"
        );
    }
    assert!(at(-0.3, 0.55).x > 0.9 && at(-0.7, 0.55).z > 0.9);
    assert!(
        at(-0.3, 0.42).w < 0.02,
        "the clear stripe is at the bottom there, too"
    );
}

#[test]
fn a_closed_path_is_filled_whatever_the_triangles_are() {
    // The same loop on one large pair of triangles and on many small ones.
    for subdivisions in [1, 8, 40] {
        let f = fixture(fixtures::split_seam_plane(subdivisions), 256);
        let ring: Vec<(f32, f32)> = (0..32)
            .map(|k| {
                let a = k as f32 / 32.0 * std::f32::consts::TAU;
                (0.4 * a.cos(), 0.5 + 0.4 * a.sin())
            })
            .collect();
        for backwards in [false, true] {
            let mut ring = ring.clone();
            if backwards {
                ring.reverse();
            }
            let r = f.paint(&[along(&flat(&ring), false, PathShape::Fill, 0.02)]);
            let area = f.area(&r, Channel::Roughness);
            let whole = 16.0 * 0.16 * (std::f32::consts::TAU / 32.0).sin();
            assert!(
                (area - whole).abs() < 0.006,
                "{subdivisions}: {area}, not {whole}"
            );
            let at = |x: f32, y: f32| f.at(&r, Channel::Roughness, Vec3::new(x, y, 0.0)).w;
            assert!(at(0.0, 0.5) > 0.99 && at(0.3, 0.6) > 0.99);
            assert!(at(0.45, 0.5) < 0.01 && at(-0.9, 0.1) < 0.01);
        }
    }
}

#[test]
fn an_eight_is_filled_on_both_sides() {
    let f = plane();
    let eight = flat(&[(-0.6, 0.2), (0.6, 0.8), (0.6, 0.2), (-0.6, 0.8)]);
    let r = f.paint(&[along(&eight, false, PathShape::Fill, 0.02)]);
    let at = |x: f32, y: f32| f.at(&r, Channel::Roughness, Vec3::new(x, y, 0.0)).w;
    assert!(at(-0.45, 0.5) > 0.99 && at(0.45, 0.5) > 0.99);
    assert!(at(0.0, 0.75) < 0.01 && at(0.0, 0.25) < 0.01 && at(0.9, 0.5) < 0.01);
}

#[test]
fn a_fill_goes_round_corners_and_curves() {
    // Around the middle of a side of the cube and over its edge to the next: both parts.
    let f = fixture(fixtures::cube(6), 256);
    let (lo, hi) = f.surface.bounds();
    let h = (hi.x - lo.x) * 0.5;
    let c = (lo + hi) * 0.5;
    let front = |x: f32, y: f32| (c + Vec3::new(x * h, y * h, h), Vec3::Z);
    let right = |z: f32, y: f32| (c + Vec3::new(h, y * h, z * h), Vec3::X);
    let ring = [
        front(0.2, -0.5),
        front(0.98, -0.5),
        right(0.98, -0.5),
        right(0.2, -0.5),
        right(0.2, 0.5),
        right(0.98, 0.5),
        front(0.98, 0.5),
        front(0.2, 0.5),
    ];
    let r = f.paint(&[along(&ring, true, PathShape::Fill, 0.02 * h)]);
    let at = |p: (Vec3, Vec3)| f.at(&r, Channel::Roughness, p.0).w;
    assert!(at(front(0.6, 0.0)) > 0.99 && at(right(0.6, 0.0)) > 0.99);
    assert!(at(front(0.95, 0.3)) > 0.99 && at(right(0.95, -0.3)) > 0.99);
    assert!(at(front(-0.5, 0.0)) < 0.01 && at(right(-0.5, 0.0)) < 0.01);
    assert!(at(front(0.6, 0.8)) < 0.01 && at(right(0.6, -0.8)) < 0.01);
    let area = f.area(&r, Channel::Roughness);
    assert!((area / (h * h) - 1.6).abs() < 0.05, "{}", area / (h * h));

    // A ring round a sphere below its equator: the larger part above it, when the path runs so
    // that the pole is what it goes around.
    let f = fixture(fixtures::uv_sphere(48, 24, 1.0), 256);
    let ring: Vec<(Vec3, Vec3)> = (0..24)
        .map(|k| {
            let a = k as f32 / 24.0 * std::f32::consts::TAU;
            let p = Vec3::new(a.sin() * 0.8, 0.6, a.cos() * 0.8);
            (p, p)
        })
        .collect();
    let r = f.paint(&[along(&ring, true, PathShape::Fill, 0.03)]);
    let at = |p: Vec3| f.at(&r, Channel::Roughness, p).w;
    assert!(at(Vec3::Y) > 0.99 && at(Vec3::new(0.3, 0.9, 0.3).normalize()) > 0.99);
    assert!(at(-Vec3::Y) < 0.01 && at(Vec3::X) < 0.01);
}

#[test]
fn a_filled_path_erases_too() {
    let f = plane();
    let whole = flat(&[(-0.9, 0.1), (0.9, 0.1), (0.9, 0.9), (-0.9, 0.9)]);
    let hole = flat(&[(-0.3, 0.3), (0.3, 0.3), (0.3, 0.7), (-0.3, 0.7)]);
    let mut erase = along(&hole, true, PathShape::Fill, 0.02);
    erase.tool = Tool::Erase;
    let r = f.paint(&[along(&whole, true, PathShape::Fill, 0.02), erase]);
    let at = |x: f32, y: f32| f.at(&r, Channel::Roughness, Vec3::new(x, y, 0.0));
    assert!(at(0.0, 0.5).abs().max_element() < 0.01);
    assert!(
        (at(0.6, 0.5) - Vec4::new(0.5, 0.5, 0.5, 1.0))
            .abs()
            .max_element()
            < 0.01
    );
}

#[test]
fn a_soft_brush_fills_with_soft_edges() {
    let f = plane();
    let ring = flat(&[(-0.5, 0.2), (0.5, 0.2), (0.5, 0.8), (-0.5, 0.8)]);
    let mut s = along(&ring, true, PathShape::Fill, 0.1);
    s.brush.hardness = 0.0;
    let r = f.paint(&[s]);
    let at = |x: f32| f.at(&r, Channel::Roughness, Vec3::new(x, 0.5, 0.0)).w;
    assert!((at(0.5) - 0.5).abs() < 0.06, "{}", at(0.5));
    assert!((0.05..0.45).contains(&at(0.55)) && (0.55..0.95).contains(&at(0.45)));
    assert!(at(0.35) > 0.99 && at(0.65) < 0.01);
}

fn decal(f: &Fixture, grid: WarpGrid) -> Stroke {
    let _ = f;
    let colour = SurfaceTexture::new(TextureSource::Image(PICTURE));
    Stroke {
        tool: Tool::Paint,
        brush: BrushParams::default(),
        values: ChannelValues::from([
            (Channel::BaseColor, [0.0, 0.0, 0.0, 1.0]),
            (Channel::Roughness, [0.5, 0.5, 0.5, 1.0]),
        ]),
        seed: 0,
        samples: Vec::new(),
        view: None,
        options: StrokeOptions {
            warp: Some(Arc::new(WarpedPicture {
                grid,
                placement: TexturePlacement {
                    projection: TextureProjection::Warp,
                    repeat: Repeat::Once,
                    ..Default::default()
                },
                channels: [(Channel::BaseColor, colour)].into(),
                shape: Some(colour),
            })),
            ..Default::default()
        },
    }
}

/// A placement in the middle of `at`, looking at it from `out`.
fn before(f: &Fixture, at: Vec3, out: Vec3) -> TexturePlacement {
    let g = f.ground();
    let mut p = TexturePlacement {
        center: ((at - g.middle()) / g.size()).to_array(),
        ..Default::default()
    };
    p.set_turn(glam::Quat::from_rotation_arc(Vec3::Z, out));
    p
}

#[test]
fn a_warped_picture_lies_on_its_grid() {
    let f = plane();
    let size = f.ground().size();
    let place = before(&f, Vec3::new(0.0, 0.5, 0.0), Vec3::Z);
    for fit in WarpFit::ALL {
        let grid = WarpGrid::fit(&f.ground(), &place, [0.8 / size, 0.4 / size], [4, 2], fit);
        grid.validate().expect("sound");
        let s = decal(&f, grid);
        assert!(s.is_laid());
        let r = f.paint(&[s]);
        let at = |c, x: f32, y: f32| f.at(&r, c, Vec3::new(x, y, 0.0));
        // Over the seam at x = 0, and cut out by its clear stripe in every channel.
        assert!(at(Channel::BaseColor, -0.2, 0.55).x > 0.98, "{fit:?}");
        assert!(at(Channel::BaseColor, 0.2, 0.55).z > 0.98);
        for (x, y) in [(0.2, 0.34), (0.45, 0.5), (0.0, 0.75)] {
            assert!(at(Channel::BaseColor, x, y).w < 0.01, "{fit:?} {x} {y}");
            assert!(at(Channel::Roughness, x, y).w < 0.01);
        }
        let area = f.area(&r, Channel::Roughness);
        assert!((area - 0.8 * 0.4 * 0.75).abs() < 0.01, "{fit:?}: {area}");
    }
}

#[test]
fn moving_a_grids_point_pulls_the_picture() {
    let f = plane();
    let g = f.ground();
    let place = before(&f, Vec3::new(0.0, 0.5, 0.0), Vec3::Z);
    let mut grid = WarpGrid::fit(
        &g,
        &place,
        [0.8 / g.size(), 0.4 / g.size()],
        [1, 1],
        WarpFit::Flat,
    );
    // The upper right corner, further out.
    let k = grid.index(1, 1);
    grid.set_point(k, &g, Vec3::new(0.8, 0.9, 0.0), Vec3::Z);
    let r = f.paint(&[decal(&f, grid)]);
    let at = |x: f32, y: f32| f.at(&r, Channel::BaseColor, Vec3::new(x, y, 0.0));
    assert!(at(0.7, 0.8).z > 0.98, "{:?}", at(0.7, 0.8));
    assert!(at(-0.3, 0.6).x > 0.98 && at(-0.3, 0.85).w < 0.01);
}

#[test]
fn a_wrapped_grid_keeps_its_lengths_round_corners() {
    // Two sides of the cube, over the edge between them.
    let f = fixture(fixtures::cube(4), 256);
    let g = f.ground();
    let h = (g.hi.x - g.lo.x) * 0.5;
    let near_edge = g.middle() + Vec3::new(h * 0.8, 0.0, h);
    let size = [h / g.size(), 0.5 * h / g.size()];
    let place = before(&f, near_edge, Vec3::Z);
    let grid = WarpGrid::fit(&g, &place, size, [8, 2], WarpFit::Wrap);
    let on = |c: u32| grid.point(grid.index(c, 1), &g).expect("point");
    // Half of its width is to the right of the middle: 0.2 of it left on this side.
    let (last, normal) = on(8);
    assert!(
        normal.dot(Vec3::X) > 0.95,
        "it has turned the corner: {normal}"
    );
    let expected = g.middle() + Vec3::new(h, 0.0, h * 0.7);
    assert!(last.distance(expected) < 0.12 * h, "{last}, not {expected}");
    for c in 0..8 {
        let d = on(c).0.distance(on(c + 1).0) / h;
        assert!((0.07..0.14).contains(&d), "cell {c}: {d}");
    }
    let r = f.paint(&[decal(&f, grid)]);
    let at = |p: Vec3| f.at(&r, Channel::Roughness, g.middle() + p * h).w;
    assert!(at(Vec3::new(0.9, 0.05, 1.0)) > 0.98 && at(Vec3::new(1.0, 0.05, 0.85)) > 0.98);
    assert!(at(Vec3::new(1.0, 0.05, 0.5)) < 0.01 && at(Vec3::new(0.2, 0.05, 1.0)) < 0.01);
    // Straight on, the same grid does not reach the other side.
    let grid = WarpGrid::fit(&g, &place, size, [8, 2], WarpFit::Project);
    let r = f.paint(&[decal(&f, grid)]);
    let at = |p: Vec3| f.at(&r, Channel::Roughness, g.middle() + p * h).w;
    assert!(at(Vec3::new(0.9, 0.05, 1.0)) > 0.98 && at(Vec3::new(1.0, 0.05, 0.7)) < 0.01);
}

#[test]
fn a_wrapped_grid_follows_a_curve() {
    let f = fixture(fixtures::uv_sphere(64, 32, 1.0), 128);
    let g = f.ground();
    let place = before(&f, Vec3::Z, Vec3::Z);
    let grid = WarpGrid::fit(
        &g,
        &place,
        [1.6 / g.size(), 0.8 / g.size()],
        [8, 4],
        WarpFit::Wrap,
    );
    for (k, p) in grid.points.iter().enumerate() {
        let (at, n) = grid.point(k, &g).expect("point");
        assert!((at.length() - 1.0).abs() < 0.02, "{p:?} is on the ball");
        assert!(n.dot(at.normalize()) > 0.98);
    }
    // 0.8 along the equator to each side.
    let (right, _) = grid.point(grid.index(8, 2), &g).expect("point");
    let angle = right.x.atan2(right.z);
    assert!((angle - 0.8).abs() < 0.05, "{angle}");
    // Between its points the sheet stays near the ball.
    for k in 0..40 {
        let (p, _) = grid.sheet(&g, k as f32 / 39.0, 0.37);
        assert!((p.length() - 1.0).abs() < 0.02, "{p}");
    }
}

#[test]
fn a_grid_lies_over_holes() {
    // Two plates beside each other with a gap between them.
    let mut scene = fixtures::cube(2);
    let object = scene.objects[0].clone();
    let plate = |x: f32| {
        let mut o = object.clone();
        o.world_from_object = cadmium_mesh::Mat4::from_translation(Vec3::new(x, 0.0, 0.0))
            * cadmium_mesh::Mat4::from_scale(Vec3::new(1.0, 1.0, 0.1));
        o
    };
    scene.objects = vec![plate(-0.6), plate(0.6)];
    let f = fixture(scene, 64);
    let g = f.ground();
    let place = before(&f, Vec3::new(-0.4, 0.0, g.hi.z), Vec3::Z);
    let grid = WarpGrid::fit(
        &g,
        &place,
        [1.2 / g.size(), 0.4 / g.size()],
        [6, 2],
        WarpFit::Wrap,
    );
    for c in 0..=6 {
        let (p, n) = grid.point(grid.index(c, 1), &g).expect("point");
        assert!((p.z - g.hi.z).abs() < 0.03, "column {c} at {p}");
        assert!(n.z > 0.95);
    }
}

#[test]
fn laid_paint_is_the_same_every_time() {
    let f = fixture(fixtures::uv_sphere(48, 24, 1.0), 256);
    let ring: Vec<(Vec3, Vec3)> = (0..12)
        .map(|k| {
            let a = k as f32 / 12.0 * std::f32::consts::TAU;
            let p = Vec3::new(a.sin(), 0.4 * (3.0 * a).sin(), a.cos()).normalize();
            (p, p)
        })
        .collect();
    let chain = PathShape::Ribbon {
        ribbon: Ribbon::of(TextureSource::Ribbon(BuiltinRibbon::Chain)),
    };
    let s = along(&ring, true, chain, 0.08);
    let (a, b) = (
        LaidPaint::new(f.target(), &s),
        LaidPaint::new(f.target(), &s),
    );
    let all = |p: &LaidPaint| -> Vec<(u32, Vec4)> {
        p.texels().map(|(t, c)| (t, p.value(0, c))).collect()
    };
    assert!(!a.is_empty());
    assert_eq!(all(&a), all(&b));
}

/// How long laying takes at the resolutions people paint at.
#[test]
#[ignore = "takes measurements, for an optimized build"]
fn times_of_laid_paint() {
    for res in [2048, 4096] {
        let f = fixture(fixtures::uv_sphere(96, 48, 1.0), res);
        let at = before(&f, Vec3::Z, Vec3::Z);
        let grid = |size| WarpGrid::fit(&f.ground(), &at, [size; 2], [8, 8], WarpFit::Wrap);
        let round = |radius: f32| -> Vec<(Vec3, Vec3)> {
            (0..9)
                .map(|k| {
                    let a = k as f32 / 9.0 * std::f32::consts::TAU;
                    let p = Vec3::new(a.cos() * radius, a.sin() * radius, 0.0);
                    let p = p.with_z((1.0 - p.length_squared()).max(0.0).sqrt());
                    (p, p)
                })
                .collect()
        };
        let ribbon = PathShape::Ribbon {
            ribbon: Ribbon::of(TextureSource::Ribbon(BuiltinRibbon::Zip)),
        };
        for (what, stroke) in [
            ("a decal", decal(&f, grid(0.15))),
            ("a large decal", decal(&f, grid(0.5))),
            ("a ribbon", along(&round(0.6), true, ribbon, 0.05)),
            (
                "a filled path",
                along(&round(0.7), true, PathShape::Fill, 0.05),
            ),
        ] {
            let started = std::time::Instant::now();
            let laid = LaidPaint::new(f.target(), &stroke);
            let gathered = started.elapsed();
            let (mut texels, mut sum) = (0, Vec4::ZERO);
            for (_, cells) in laid.texels() {
                texels += 1;
                sum += laid.value(0, cells);
            }
            println!(
                "{res}: {what}: {texels} texels, gathered in {:.1} ms, read in {:.1} ms ({:.0})",
                gathered.as_secs_f32() * 1e3,
                (started.elapsed() - gathered).as_secs_f32() * 1e3,
                sum.w
            );
        }
    }
}

/// Writes a picture of every built-in ribbon laid along a wave, to look at.
#[test]
#[ignore = "writes a picture of every built-in ribbon, to look at"]
fn picture_of_all_ribbons() {
    let f = fixture(fixtures::split_seam_plane(8), 1024);
    let mut raster = LayerRaster::new(1024, 1024);
    let n = BuiltinRibbon::ALL.len();
    for (k, &b) in BuiltinRibbon::ALL.iter().enumerate() {
        let (column, row) = (k % 2, k / 2);
        let y = 0.95 - row as f32 / (n as f32 / 2.0) * 0.98;
        let x = column as f32 - 0.97;
        let wave: Vec<(f32, f32)> = (0..6)
            .map(|i| {
                (
                    x + i as f32 * 0.18,
                    y + if i % 2 == 0 { 0.012 } else { -0.012 },
                )
            })
            .collect();
        let shape = PathShape::Ribbon {
            ribbon: Ribbon::of(TextureSource::Ribbon(b)),
        };
        let mut s = along(&flat(&wave), false, shape, 0.03);
        for p in s.options.path.iter_mut().flat_map(|p| &mut p.points) {
            p.handle = None;
        }
        if let Some(path) = &s.options.path {
            let first = s.samples[0];
            s.samples = path
                .curve(0.01)
                .into_iter()
                .map(|p| StrokeSample {
                    position: p.position,
                    ..first
                })
                .collect();
        }
        s.values = ChannelValues::from([(Channel::Height, [1.0, 1.0, 1.0, 1.0])]);
        rasterize_strokes(f.target(), &[s], &mut raster);
    }
    let px = raster.channel(Channel::Height).expect("painted");
    let mut out = String::from("P3\n1024 1024\n255\n");
    let shade = |x: i32, y: i32| {
        let get = |x: i32, y: i32| px[(y.clamp(0, 1023) * 1024 + x.clamp(0, 1023)) as usize];
        let v = get(x, y);
        let slope = Vec2::new(
            get(x + 1, y).x - get(x - 1, y).x,
            get(x, y + 1).x - get(x, y - 1).x,
        );
        let light = 0.6 + 0.8 * (-slope.x - slope.y).clamp(-0.7, 0.5);
        let c = Vec3::new(0.16, 0.18, 0.22).lerp(Vec3::splat(0.75), v.w) * light;
        c.to_array().map(|c| (c.clamp(0.0, 1.0) * 255.0) as u8)
    };
    for y in 0..1024 {
        for x in 0..1024 {
            let [r, g, b] = shade(x, y);
            out.push_str(&format!("{r} {g} {b}\n"));
        }
    }
    let path = std::env::var("CADMIUM_PICTURE").unwrap_or_else(|_| "ribbons.ppm".into());
    std::fs::write(path, out).expect("written");
}

/// The mirrored copy of what is filled is its mirror image, also at corners that point inwards.
#[test]
fn mirrored_fills_are_mirrored() {
    for subdivisions in [1, 8] {
        let f = fixture(fixtures::split_seam_plane(subdivisions), 256);
        let ell = [
            (0.1, 0.1),
            (0.9, 0.1),
            (0.9, 0.4),
            (0.4, 0.4),
            (0.4, 0.9),
            (0.1, 0.9),
        ];
        let mut s = along(&flat(&ell), true, PathShape::Fill, 0.02);
        s.brush.symmetry = Symmetry {
            mirror: [true, false, false],
            ..Default::default()
        };
        let r = f.paint(&[s]);
        for x in [0.05f32, 0.15, 0.3, 0.45, 0.6, 0.85, 0.95] {
            for y in [0.05f32, 0.15, 0.3, 0.45, 0.6, 0.85, 0.95] {
                let inside =
                    (0.1..0.9).contains(&x) && (0.1..0.9).contains(&y) && (x < 0.4 || y < 0.4);
                for x in [x, -x] {
                    let w = f.at(&r, Channel::Roughness, Vec3::new(x, y, 0.0)).w;
                    let wanted = if inside { 1.0 } else { 0.0 };
                    assert!((w - wanted).abs() < 0.01, "{subdivisions}: {x}, {y}: {w}");
                }
            }
        }
        let area = f.area(&r, Channel::Roughness);
        assert!((area - 2.0 * 0.39).abs() < 0.02, "{area}");
    }
}

/// Two points go round nothing; and a loop that leaves the surface on its way is still one.
#[test]
fn only_loops_are_filled() {
    let f = plane();
    let two = along(
        &flat(&[(-0.4, 0.5), (0.4, 0.5)]),
        false,
        PathShape::Fill,
        0.02,
    );
    assert_eq!(f.area(&f.paint(&[two]), Channel::Roughness), 0.0);
    let ring = flat(&[(-0.5, 0.2), (0.5, 0.2), (0.5, 0.8), (-0.5, 0.8)]);
    let mut broken = along(&ring, true, PathShape::Fill, 0.02);
    let n = broken.samples.len();
    broken.samples.drain(n / 2..n / 2 + 4);
    broken.samples[n / 2].segment_start = true;
    let r = f.paint(&[broken]);
    let area = f.area(&r, Channel::Roughness);
    assert!((area - 0.6).abs() < 0.02, "{area}");
    assert!(f.at(&r, Channel::Roughness, Vec3::new(0.8, 0.5, 0.0)).w < 0.01);
}

/// Where a closed ribbon ends its start begins, side by side.
#[test]
fn a_closed_ribbons_end_does_not_lie_over_its_start() {
    let f = plane();
    let ring = flat(&[(0.0, 0.2), (0.6, 0.2), (0.6, 0.8), (-0.6, 0.8), (-0.6, 0.2)]);
    let mut s = along(&ring, true, picture_ribbon(RibbonFit::Stretch), 0.1);
    s.values.insert(Channel::BaseColor, [0.0, 1.0, 0.0, 1.0]);
    let r = f.paint(&[s]);
    for y in [0.17, 0.2, 0.26] {
        for x in [0.02f32, 0.05, 0.08] {
            let (after, before) = (
                f.at(&r, Channel::BaseColor, Vec3::new(x, y, 0.0)),
                f.at(&r, Channel::BaseColor, Vec3::new(-x, y, 0.0)),
            );
            assert!(after.x > 0.95 && after.z < 0.05, "{x}, {y}: {after}");
            assert!(before.z > 0.95 && before.x < 0.05, "-{x}, {y}: {before}");
        }
    }
}

/// Cells many times as long as they are wide are laid in reasonable time.
#[test]
fn very_long_cells_are_laid() {
    let f = plane();
    let at = TexturePlacement::default();
    for size in [[50.0, 0.0001], [0.0001, 50.0]] {
        let g = WarpGrid::fit(&f.ground(), &at, size, [16, 1], WarpFit::default());
        assert_eq!(g.points.len(), 17 * 2);
        assert!(
            g.points
                .iter()
                .all(|p| p.position.iter().all(|v| v.is_finite()))
        );
    }
}
