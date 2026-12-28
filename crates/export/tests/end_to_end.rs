//! The whole way, end to end: author strokes through commands -> save -> reopen -> re-evaluate from
//! authored data -> export PNG -> validate pixels, including across a UV seam.

use cadmium_compositor::SetEvaluator;
use cadmium_document::{
    Command, History, Layer, LayerId, LayerProps, MeshSource, Project, StrokeTarget,
};
use cadmium_export::{ExportOptions, export_texture_set};
use cadmium_image_io::read_png;
use cadmium_material::{Channel, LinearRgb};
use cadmium_mesh::{Bvh, SurfaceMesh, Vec3, fixtures};
use cadmium_painting::{BrushParams, ChannelValues, Stroke, StrokeSample, Tool};

fn remap(t: f32, lo: f32, hi: f32) -> f32 {
    lo + t * (hi - lo)
}

/// Reads the encoded 8-bit value of component `c` at texel-space `uv`.
fn texel(img: &cadmium_image_io::Image, u: f32, v: f32, c: usize) -> u8 {
    let n = img.layout.components();
    let (x, y) = (
        (u * img.width as f32) as usize,
        (v * img.height as f32) as usize,
    );
    (img.data[(y * img.width as usize + x) * n + c] * 255.0).round() as u8
}

/// Bilinear sample of component `c` at `uv`, in encoded `[0, 1]`.
fn bilinear(img: &cadmium_image_io::Image, u: f32, v: f32, c: usize) -> f32 {
    let n = img.layout.components();
    let (w, h) = (img.width as i64, img.height as i64);
    let (x, y) = (u * w as f32 - 0.5, v * h as f32 - 0.5);
    let (x0, y0) = (x.floor() as i64, y.floor() as i64);
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let at =
        |x: i64, y: i64| img.data[((y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize) * n + c];
    let top = at(x0, y0) * (1.0 - fx) + at(x0 + 1, y0) * fx;
    let bottom = at(x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx;
    top * (1.0 - fy) + bottom * fy
}

#[test]
fn paint_save_reopen_export() {
    let scene = fixtures::split_seam_plane(8);
    let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv set");
    let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
        .map(|t| surface.triangle_positions(t))
        .collect();
    let bvh = Bvh::build(&tris);

    let mut project = Project::new(
        MeshSource {
            path: "fixture:split_seam_plane".into(),
            sha256: String::new(),
            uv_set: 0,
            embed: true,
            fold_uvs: false,
            cut_uvs: false,
        },
        scene.objects.iter().map(|o| o.path.clone()),
        scene.materials.iter().map(|m| m.name.clone()),
        [256, 256],
    );
    let mut history = History::default();
    let set_id = project.texture_sets[0].id;
    let paint_layer = project.texture_sets[0].layers[0].id;

    // A fill layer underneath providing base roughness.
    let mut fill = ChannelValues::new();
    fill.insert(Channel::Roughness, [0.8; 4]);
    let fill_id = LayerId(project.allocate_id());
    history
        .execute(
            &mut project,
            "Add fill",
            Command::InsertLayer {
                set: set_id,
                parent: None,
                index: 0,
                layer: Layer::fill(fill_id, "Base", fill),
            },
        )
        .expect("fill");

    // A red, glossy stroke crossing the seam at x = 0.
    let mut values = ChannelValues::new();
    let red = LinearRgb::from_srgb8([255, 0, 0]);
    values.insert(Channel::BaseColor, [red.0[0], red.0[1], red.0[2], 1.0]);
    values.insert(Channel::Roughness, [0.2; 4]);
    let stroke = Stroke {
        view: None,
        options: Default::default(),
        tool: Tool::Paint,
        brush: BrushParams {
            radius: 0.08,
            hardness: 0.8,
            pressure_size: false,
            ..Default::default()
        },
        values,
        seed: 7,
        samples: (0..=30)
            .map(|i| StrokeSample {
                tangent: None,
                radius: None,
                uv: None,
                position: Vec3::new(-0.3 + 0.02 * i as f32, 0.5, 0.0),
                normal: Vec3::Z,
                view_dir: -Vec3::Z,
                pressure: 1.0,
                time: i as f32 * 0.01,
                surface: None,
                opacity: None,
                segment_start: false,
            })
            .collect(),
    };
    history
        .execute(
            &mut project,
            "Stroke",
            Command::AddStroke {
                set: set_id,
                layer: paint_layer,
                target: StrokeTarget::Content,
                stroke,
            },
        )
        .expect("stroke");

    // Save, then reopen: everything below uses only the reopened document.
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("e2e.cdproj");
    cadmium_project_io::save(&project, None, &path).expect("save");
    let reopened = cadmium_project_io::load(&path).expect("load").project;
    assert_eq!(
        reopened, project,
        "save/reopen must retain every layer and stroke"
    );

    let set = &reopened.texture_sets[0];
    let mut evaluator = SetEvaluator::new(&surface, set, 0);
    evaluator.sync(&surface, &bvh, set);
    let files = export_texture_set(
        &evaluator,
        set,
        "e2e",
        &dir.path().join("out"),
        &ExportOptions::default(),
    )
    .expect("export");
    assert_eq!(files.len(), set.channels.len());

    let base = read_png(&files[0]).expect("base color");
    let rough = read_png(&files[2]).expect("roughness");
    let normal = read_png(&files[3]).expect("normal");
    assert!(files[0].ends_with("e2e_Plane_BaseColor.png"));

    // Stroke center on the left island: 3D (-0.2, 0.5) -> s = 0.8, t = 0.5.
    let (u, v) = (remap(0.8, 0.05, 0.45), remap(0.5, 0.3, 0.7));
    assert_eq!([0, 1, 2].map(|c| texel(&base, u, v, c)), [255, 0, 0]);
    assert_eq!(texel(&rough, u, v, 0), 51);
    // Unpainted area: default base colour (sRGB 128 mid-grey) and the fill's roughness.
    let (u, v) = (remap(0.2, 0.05, 0.45), remap(0.1, 0.3, 0.7));
    assert_eq!([0, 1, 2].map(|c| texel(&base, u, v, c)), [128, 128, 128]);
    assert_eq!(texel(&rough, u, v, 0), 204);
    assert_eq!([0, 1, 2].map(|c| texel(&normal, u, v, c)), [128, 128, 255]);

    // The exported texture is seam-continuous: same value on both islands along x = 0.
    for i in 0..=20 {
        let y = 0.4 + 0.01 * i as f32;
        let left = bilinear(&base, 0.45, remap(1.0 - y, 0.3, 0.7), 1);
        let right = bilinear(&base, remap(y, 0.55, 0.95), 0.3, 1);
        assert!(
            (left - right).abs() < 0.04,
            "seam mismatch at y = {y}: {left} vs {right}"
        );
    }

    // Changing layer parameters after reopening re-composites without touching strokes.
    let mut edited = reopened.clone();
    let mut props: LayerProps = set.layer(paint_layer).expect("layer").props.clone();
    props.opacity = 0.5;
    let mut h = History::default();
    h.execute(
        &mut edited,
        "Opacity",
        Command::SetLayerProps {
            set: set_id,
            layer: paint_layer,
            props,
        },
    )
    .expect("props");
    let half = evaluator.composite(&edited.texture_sets[0], Channel::Roughness);
    let i = 128 * 256 + (remap(0.8, 0.05, 0.45) * 256.0) as usize;
    assert!(
        (half[i].x - 0.5).abs() < 1e-4,
        "0.8 base, 0.2 paint at 50% \u{2192} 0.5, got {}",
        half[i].x
    );
    h.undo(&mut edited).expect("undo");
    assert_eq!(edited, reopened);
}
