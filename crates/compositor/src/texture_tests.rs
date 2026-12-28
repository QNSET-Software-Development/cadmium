//! Pictures in fills and masks: where they land, how they are turned, and what they do when
//! there are none.

use super::*;
use cadmium_document::{FillTextures, Layer, MaskBase, MaskEffect, MeshSource, Project};
use cadmium_mesh::fixtures;
use cadmium_painting::{
    ChannelValues, Component, Repeat, ResourceId, RgbaImage, SurfaceTexture, TexelState,
    TexturePlacement, TextureProjection, TextureSource,
};
use glam::Vec2;

const PICTURE: ResourceId = ResourceId(1);

struct Scene {
    surface: SurfaceMesh,
    bvh: Bvh,
    project: Project,
    images: Arc<ImageLibrary>,
}

impl Scene {
    fn new(scene: cadmium_mesh::Scene, res: u32, picture: RgbaImage) -> Scene {
        let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv");
        let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
            .map(|t| surface.triangle_positions(t))
            .collect();
        let mut images = ImageLibrary::default();
        images.insert(PICTURE, picture);
        Scene {
            bvh: Bvh::build(&tris),
            project: Project::new(
                MeshSource {
                    path: "fixture".into(),
                    sha256: String::new(),
                    uv_set: 0,
                    embed: true,
                    fold_uvs: false,
                    cut_uvs: false,
                },
                scene.objects.iter().map(|o| o.path.clone()),
                scene.materials.iter().map(|m| m.name.clone()),
                [res, res],
            ),
            surface,
            images: Arc::new(images),
        }
    }

    /// A fill layer taking the picture for `channel`, on top of the stack.
    fn fill(&mut self, channel: Channel, texture: SurfaceTexture, placement: TexturePlacement) {
        let id = LayerId(self.project.allocate_id());
        let mut layer = Layer::fill(id, "Picture", ChannelValues::new());
        layer.content = LayerContent::Fill {
            values: ChannelValues::new(),
            textures: Some(Box::new(FillTextures {
                channels: [(channel, texture)].into(),
                placement,
                ..Default::default()
            })),
        };
        self.project.texture_sets[0].layers.push(layer);
    }

    fn evaluate(&self, channel: Channel) -> (SetEvaluator, Vec<Vec4>) {
        let set = &self.project.texture_sets[0];
        let mut ev = SetEvaluator::new(&self.surface, set, 0);
        ev.set_images(self.images.clone());
        ev.sync(&self.surface, &self.bvh, set);
        let out = ev.composite(set, channel);
        (ev, out)
    }
}

fn picture() -> SurfaceTexture {
    SurfaceTexture::new(TextureSource::Image(PICTURE))
}

/// Red grows to the right, green upwards (as values: data channels take them as they are).
fn ramps(side: u32) -> RgbaImage {
    let v = |i: u32| ((i as f32 + 0.5) / side as f32 * 255.0).round() as u8;
    RgbaImage {
        width: side,
        height: side,
        data: (0..side * side)
            .flat_map(|i| [v(i % side), v(side - 1 - i / side), 0, 255])
            .collect(),
    }
}

fn plain(rgba: [u8; 4]) -> RgbaImage {
    RgbaImage {
        width: 4,
        height: 4,
        data: rgba.repeat(16),
    }
}

/// Interior texels.
fn inside(ev: &SetEvaluator) -> Vec<usize> {
    (0..ev.map().texel_count())
        .filter(|&i| ev.map().state(i as u32) == TexelState::Interior)
        .collect()
}

fn component(c: Component) -> SurfaceTexture {
    SurfaceTexture {
        component: c,
        ..picture()
    }
}

#[test]
fn by_uvs_a_picture_covers_the_tile_as_it_is() {
    let mut s = Scene::new(fixtures::split_seam_plane(4), 64, ramps(64));
    s.fill(
        Channel::Roughness,
        component(Component::Red),
        TexturePlacement::default(),
    );
    s.fill(
        Channel::Metallic,
        component(Component::Green),
        TexturePlacement::default(),
    );
    let (_, red) = s.evaluate(Channel::Roughness);
    let (_, green) = s.evaluate(Channel::Metallic);
    for y in 0..64 {
        for x in 0..64 {
            let i = y * 64 + x;
            let want = |k: usize| ((k as f32 + 0.5) / 64.0 * 255.0).round() / 255.0;
            assert!((red[i].x - want(x)).abs() < 1e-4, "{x} {y}");
            assert!((green[i].x - want(63 - y)).abs() < 1e-4, "{x} {y}");
        }
    }
}

#[test]
fn repeats_turns_and_shifts_by_uvs() {
    let place = |f: &dyn Fn(&mut TexturePlacement)| {
        let mut p = TexturePlacement::default();
        f(&mut p);
        let mut s = Scene::new(fixtures::split_seam_plane(4), 64, ramps(64));
        s.fill(Channel::Roughness, component(Component::Red), p);
        s.evaluate(Channel::Roughness).1
    };
    let at = |v: &[Vec4], x: usize, y: usize| v[y * 64 + x].x;
    // Twice across: it starts again in the middle.
    let v = place(&|p| p.size = 0.5);
    assert!((at(&v, 8, 40) - at(&v, 40, 40)).abs() < 1e-4);
    assert!(at(&v, 28, 40) > 0.85 && at(&v, 35, 40) < 0.15);
    // Every other one mirrored: it goes back again.
    let v = place(&|p| (p.size, p.repeat) = (0.5, Repeat::Mirror));
    assert!((at(&v, 31, 40) - at(&v, 32, 40)).abs() < 0.05);
    assert!(at(&v, 60, 40) < 0.15);
    // A quarter turn counter-clockwise: what grew to the right grows upwards.
    let v = place(&|p| p.rotation_deg = 90.0);
    assert!(at(&v, 20, 4) > 0.9 && at(&v, 20, 60) < 0.1);
    assert!((at(&v, 5, 30) - at(&v, 50, 30)).abs() < 1e-3);
    // Shifted a quarter to the left.
    let v = place(&|p| p.offset = [0.25, 0.0]);
    assert!((at(&v, 0, 9) - 0.25).abs() < 0.02, "{}", at(&v, 0, 9));
    // Once, at half the size: in the middle of the tile, nothing around it.
    let v = place(&|p| (p.size, p.repeat) = (0.5, Repeat::Once));
    let bare = Channel::Roughness.default_value().x;
    assert_eq!(at(&v, 4, 32), bare);
    assert_eq!(at(&v, 32, 60), bare);
    assert!((at(&v, 32, 32) - 0.5).abs() < 0.03);
}

#[test]
fn projected_pictures_lie_in_space_not_in_uvs() {
    // The plane z = 0, x from -1 to 1, y from 0 to 1, its halves on islands of their own, one
    // of them turned.
    let placements = [
        TexturePlacement::triplanar(0.5),
        TexturePlacement {
            projection: TextureProjection::Planar,
            size: 0.5,
            ..Default::default()
        },
    ];
    for placement in placements {
        for (c, axis) in [(Component::Red, Vec3::X), (Component::Green, Vec3::Y)] {
            let mut s = Scene::new(fixtures::split_seam_plane(8), 128, ramps(64));
            s.fill(Channel::Roughness, component(c), placement);
            let (ev, v) = s.evaluate(Channel::Roughness);
            let (lo, hi) = (ev.attributes().bounds_min, ev.attributes().bounds_max);
            let width = 0.5 * (hi - lo).length();
            let mut seen = 0;
            for i in inside(&ev) {
                let p = ev.attributes().position(i) - (lo + hi) * 0.5;
                let want = (p.dot(axis) / width + 0.5).rem_euclid(1.0);
                // (Where it starts again both ends meet.)
                if (0.04..0.96).contains(&want) {
                    seen += 1;
                    assert!((v[i].x - want).abs() < 0.02, "{p}: {} not {want}", v[i].x);
                }
            }
            assert!(seen > 2000);
        }
    }
}

#[test]
fn a_planar_picture_stops_at_its_edges_angle_and_depth() {
    let mut s = Scene::new(fixtures::cube(2), 128, plain([255; 4]));
    let diagonal = 3f32.sqrt();
    s.fill(
        Channel::Metallic,
        picture(),
        TexturePlacement {
            projection: TextureProjection::Planar,
            repeat: Repeat::Once,
            size: 0.5 / diagonal,
            max_angle_deg: 60.0,
            ..Default::default()
        },
    );
    let (ev, v) = s.evaluate(Channel::Metallic);
    let (mut covered, mut bare) = (0, 0);
    for i in inside(&ev) {
        let (p, n) = (ev.attributes().position(i), ev.attributes().normal(i));
        let half = 0.25 * (ev.attributes().bounds_max - ev.attributes().bounds_min).x;
        let edge = p.x.abs().max(p.y.abs());
        if n.z > 0.9 && edge < half - 0.02 {
            assert!(v[i].x > 0.99, "{p} {n}: {}", v[i].x);
            covered += 1;
        } else if n.z < 0.1 || edge > half + 0.02 {
            assert_eq!(v[i].x, 0.0, "{p} {n}");
            bare += 1;
        }
    }
    assert!(covered > 100 && bare > 1000);
    // From the middle it reaches as deep as it is set to: not to the faces.
    if let LayerContent::Fill {
        textures: Some(t), ..
    } = &mut s.project.texture_sets[0].layers[1].content
    {
        t.placement.depth = 0.2;
    }
    let (_, v) = s.evaluate(Channel::Metallic);
    assert!(v.iter().all(|v| v.x == 0.0));
}

#[test]
fn a_turned_projection_faces_the_way_it_is_turned() {
    // Turned a quarter about y, it faces +x, its right towards -z.
    let mut s = Scene::new(fixtures::cube(2), 128, ramps(64));
    s.fill(
        Channel::Roughness,
        component(Component::Red),
        TexturePlacement {
            projection: TextureProjection::Planar,
            turn_deg: [0.0, 90.0, 0.0],
            size: 1.0,
            max_angle_deg: 45.0,
            ..Default::default()
        },
    );
    let (ev, v) = s.evaluate(Channel::Roughness);
    let size = (ev.attributes().bounds_max - ev.attributes().bounds_min).length();
    let mut seen = 0;
    for i in inside(&ev) {
        let (p, n) = (ev.attributes().position(i), ev.attributes().normal(i));
        if n.x > 0.9 {
            let want = 0.5 - p.z / size;
            assert!((v[i].x - want).abs() < 0.02, "{p}: {} not {want}", v[i].x);
            seen += 1;
        }
    }
    assert!(seen > 100);
    // Turning it by a rotation and by degrees is the same.
    let mut p = TexturePlacement {
        turn_deg: [20.0, 130.0, -40.0],
        ..Default::default()
    };
    let q = p.turn();
    p.set_turn(q);
    assert!(p.turn().dot(q).abs() > 0.99999);
}

#[test]
fn a_picture_wraps_around_an_axis_and_a_point() {
    for projection in [TextureProjection::Cylindrical, TextureProjection::Spherical] {
        let mut s = Scene::new(fixtures::uv_sphere(32, 24, 1.0), 128, ramps(64));
        let placement = TexturePlacement {
            projection,
            ..Default::default()
        };
        s.fill(Channel::Roughness, component(Component::Red), placement);
        s.fill(Channel::Metallic, component(Component::Green), placement);
        let (ev, around) = s.evaluate(Channel::Roughness);
        let (_, up) = s.evaluate(Channel::Metallic);
        let mut seen = 0;
        for i in inside(&ev) {
            let p = ev.attributes().position(i);
            // From the front (+z) to the right (+x): the picture's middle, then its right.
            let want = (p.x.atan2(p.z) / std::f32::consts::TAU + 0.5).rem_euclid(1.0);
            if !(0.04..0.96).contains(&want) || p.y.abs() > 0.9 * p.length() {
                continue;
            }
            seen += 1;
            assert!((around[i].x - want).abs() < 0.02, "{p}: {}", around[i].x);
            if projection == TextureProjection::Spherical {
                let want = (p.y / p.length()).asin() / std::f32::consts::TAU + 0.5;
                assert!((up[i].x - want).abs() < 0.02, "{p}: {}", up[i].x);
            }
        }
        assert!(seen > 2000);
    }
}

#[test]
fn projected_normal_maps_tilt_the_same_way_on_every_island() {
    // A map tilted to its right (0.6 of the way), on the plane whose two islands are turned
    // differently: seen from outside, the surface leans to the right on both.
    let tilt = Vec3::new(0.6, 0.0, 0.8);
    let map = plain([
        ((tilt.x * 0.5 + 0.5) * 255.0).round() as u8,
        128,
        ((tilt.z * 0.5 + 0.5) * 255.0).round() as u8,
        255,
    ]);
    for (projection, rotation, want) in [
        (TextureProjection::Planar, 0.0, tilt),
        (TextureProjection::Triplanar, 0.0, tilt),
        (
            TextureProjection::Planar,
            90.0,
            Vec3::new(0.0, tilt.x, tilt.z),
        ),
    ] {
        let mut s = Scene::new(fixtures::split_seam_plane(4), 64, map.clone());
        s.fill(
            Channel::Normal,
            picture(),
            TexturePlacement {
                projection,
                size: 0.25,
                rotation_deg: rotation,
                ..Default::default()
            },
        );
        let (ev, v) = s.evaluate(Channel::Normal);
        let a = ev.attributes();
        for i in inside(&ev) {
            let (n, t) = (a.normal(i), a.tangent(i));
            let b = n.cross(t.truncate()) * t.w;
            let world = t.truncate() * v[i].x + b * v[i].y + n * v[i].z;
            assert!(world.distance(want) < 0.03, "{projection:?}: {world}");
        }
    }
    // By UVs it is the map itself; its strength and the way green points can be changed.
    let mut s = Scene::new(fixtures::split_seam_plane(4), 64, map);
    s.fill(Channel::Normal, picture(), TexturePlacement::default());
    let (_, v) = s.evaluate(Channel::Normal);
    assert!(v[100].truncate().distance(tilt) < 0.01, "{}", v[100]);
    let half = SurfaceTexture {
        high: [0.5, -0.5, 1.0],
        ..picture()
    };
    s.fill(Channel::Normal, half, TexturePlacement::default());
    let (_, v) = s.evaluate(Channel::Normal);
    let want = Vec3::new(0.3, 0.0, 0.8).normalize();
    assert!(v[100].truncate().distance(want) < 0.01, "{}", v[100]);
}

#[test]
fn values_stand_for_black_and_white_and_colours_are_colours() {
    let grey = |v: u8| plain([v, v, v, 255]);
    let mut s = Scene::new(fixtures::cube(1), 32, grey(128));
    // A height map: black is low, white is high.
    s.fill(
        Channel::Height,
        SurfaceTexture {
            low: [-1.0; 3],
            high: [1.0; 3],
            ..picture()
        },
        TexturePlacement::default(),
    );
    let (_, v) = s.evaluate(Channel::Height);
    assert!(v[0].x.abs() < 0.01, "{}", v[0].x);
    // A grey picture between two colours.
    let two = SurfaceTexture {
        component: Component::Red,
        low: [1.0, 0.0, 0.0],
        high: [0.0, 0.0, 1.0],
        ..picture()
    };
    s.fill(Channel::BaseColor, two, TexturePlacement::default());
    let (_, v) = s.evaluate(Channel::BaseColor);
    let half = 128.0 / 255.0;
    assert!(v[0].truncate().distance(Vec3::new(1.0 - half, 0.0, half)) < 1e-3);
    // As a colour it is decoded from sRGB.
    s.fill(Channel::BaseColor, picture(), TexturePlacement::default());
    let (_, v) = s.evaluate(Channel::BaseColor);
    let linear = cadmium_material::color::srgb_to_linear(half);
    assert!(
        v[0].truncate().distance(Vec3::splat(linear)) < 1e-3,
        "{}",
        v[0]
    );
}

#[test]
fn see_through_and_missing_pictures_leave_what_is_below() {
    let mut s = Scene::new(fixtures::cube(1), 32, plain([255, 255, 255, 64]));
    s.fill(Channel::Metallic, picture(), TexturePlacement::default());
    let (_, v) = s.evaluate(Channel::Metallic);
    assert!((v[0].x - 64.0 / 255.0).abs() < 1e-3);
    let gone = SurfaceTexture::new(TextureSource::Image(ResourceId(99)));
    s.fill(Channel::Metallic, gone, TexturePlacement::default());
    let (_, same) = s.evaluate(Channel::Metallic);
    assert_eq!(v, same);
}

#[test]
fn a_picture_finer_than_the_texels_is_averaged_not_picked_from() {
    // Black and white columns a texel wide, 256 across, on a 32^2 set: every texel sees eight
    // of them.
    let stripes = RgbaImage {
        width: 256,
        height: 256,
        data: (0..256u32 * 256)
            .flat_map(|i| {
                let v = if i % 2 == 0 { 0 } else { 255 };
                [v, v, v, 255]
            })
            .collect(),
    };
    let mut s = Scene::new(fixtures::cube(1), 32, stripes);
    s.fill(Channel::Metallic, picture(), TexturePlacement::default());
    let (_, v) = s.evaluate(Channel::Metallic);
    assert!(v.iter().all(|v| (v.x - 0.5).abs() < 0.01));
    // As a colour the light is averaged, not the numbers it is stored as.
    s.fill(Channel::BaseColor, picture(), TexturePlacement::default());
    let (_, v) = s.evaluate(Channel::BaseColor);
    assert!(v.iter().all(|v| (v.x - 0.5).abs() < 0.01), "{}", v[0]);
}

#[test]
fn a_mask_takes_a_picture() {
    let mut s = Scene::new(fixtures::split_seam_plane(4), 64, ramps(64));
    let mut values = ChannelValues::new();
    values.insert(Channel::Metallic, [1.0; 4]);
    let mut layer = Layer::fill(LayerId(s.project.allocate_id()), "Metal", values);
    let mut effect = MaskEffect::texture(
        LayerId(s.project.allocate_id()),
        component(Component::Red),
        TexturePlacement::default(),
    );
    layer.mask = Some(Mask {
        effects: vec![effect.clone()],
        ..Mask::new(MaskBase::Black)
    });
    s.project.texture_sets[0].layers.push(layer.clone());
    let (_, v) = s.evaluate(Channel::Metallic);
    for x in 0..64usize {
        let want = ((x as f32 + 0.5) / 64.0 * 255.0).round() / 255.0;
        assert!((v[20 * 64 + x].x - want).abs() < 1e-3, "{x}");
    }
    // Taken away from white, at half its strength.
    effect.blend = MaskBlend::Subtract;
    effect.opacity = 0.5;
    layer.mask = Some(Mask {
        effects: vec![effect],
        ..Mask::new(MaskBase::White)
    });
    *s.project.texture_sets[0].layers.last_mut().expect("layer") = layer;
    let (_, v) = s.evaluate(Channel::Metallic);
    assert!(v[20 * 64].x > 0.98 && (v[20 * 64 + 63].x - 0.5).abs() < 0.02);
}

#[test]
fn udim_tiles_continue_the_picture() {
    // Three tiles side by side, one repeat over two tiles: the second tile shows its right half.
    let mut s = Scene::new(fixtures::udim_plane(8), 32, ramps(64));
    s.fill(
        Channel::Roughness,
        component(Component::Red),
        TexturePlacement {
            size: 2.0,
            ..Default::default()
        },
    );
    let (ev, v) = s.evaluate(Channel::Roughness);
    let width = ev.map().width() as usize;
    assert_eq!(ev.tile_places()[..2], [[0, 0], [1, 0]]);
    let mid = |k: usize| {
        let [x, y, w, h] = ev.tile_cells()[k].map(|v| v as usize);
        v[(y + h / 2) * width + x + w / 2].x
    };
    assert!((mid(0) - 0.25).abs() < 0.03 && (mid(1) - 0.75).abs() < 0.03);
    let p = ev.texture_point(0);
    assert!(p.uv.distance(Vec2::new(0.5 / 32.0, 1.0 - 0.5 / 32.0)) < 1e-5);
}
