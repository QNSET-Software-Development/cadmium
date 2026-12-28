//! Tiled paint storage and stroke checkpoints: undo and redo through checkpoints must leave
//! exactly what rebuilding the raster from its strokes leaves, and unpainted tiles must cost
//! nothing.

use cadmium_compositor::SetEvaluator;
use cadmium_document::{LayerId, MeshSource, Project};
use cadmium_gpu_compositor::GpuCompositor;
use cadmium_material::Channel;
use cadmium_mesh::{Bvh, Scene, SurfaceMesh, fixtures};
use cadmium_painting::{
    AlphaLibrary, BrushParams, ChannelValues, ImageLibrary, PaintTarget, Stroke, StrokeSample, Tool,
};
use glam::{Vec3, Vec4};

struct Fixture {
    surface: SurfaceMesh,
    bvh: Bvh,
    project: Project,
    ev: SetEvaluator,
}

fn fixture(scene: Scene, res: u32) -> Fixture {
    let surface = SurfaceMesh::from_scene(&scene, 0).expect("uv");
    let tris: Vec<[Vec3; 3]> = (0..surface.triangles.len() as u32)
        .map(|t| surface.triangle_positions(t))
        .collect();
    let bvh = Bvh::build(&tris);
    let project = Project::new(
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
    );
    let ev = SetEvaluator::new(&surface, &project.texture_sets[0], 0);
    Fixture {
        surface,
        bvh,
        project,
        ev,
    }
}

impl Fixture {
    fn target(&self) -> PaintTarget<'_> {
        PaintTarget {
            below: None,
            surface: &self.surface,
            bvh: &self.bvh,
            map: self.ev.map(),
            alphas: AlphaLibrary::builtins(),
            images: ImageLibrary::empty(),
            material: 0,
        }
    }

    fn compositor(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> GpuCompositor {
        let mut gpu = GpuCompositor::new(device, queue);
        gpu.sync(
            0,
            &self.project.texture_sets[0],
            &mut self.ev,
            &self.surface,
            &self.bvh,
        )
        .expect("sync");
        gpu
    }
}

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let (_, device, queue) = cadmium_gpu::test_device()?;
    Some((device, queue))
}

/// A stroke along a line across the plane (z = 0, y in [0, 1], viewed from +z).
fn stroke(tool: Tool, values: &[(Channel, [f32; 4])], radius: f32, from: Vec3, to: Vec3) -> Stroke {
    let mut v = ChannelValues::new();
    for (c, x) in values {
        v.insert(*c, *x);
    }
    let n = 30;
    Stroke {
        view: None,
        options: Default::default(),
        tool,
        brush: BrushParams {
            radius,
            hardness: 0.5,
            flow: 0.8,
            opacity: 0.9,
            ..Default::default()
        },
        values: v,
        seed: 7,
        samples: (0..=n)
            .map(|i| StrokeSample {
                tangent: None,
                radius: None,
                uv: None,
                position: from.lerp(to, i as f32 / n as f32),
                normal: Vec3::Z,
                view_dir: -Vec3::Z,
                pressure: 1.0,
                time: i as f32 * 0.01,
                surface: None,
                opacity: None,
                segment_start: false,
            })
            .collect(),
    }
}

fn strokes() -> Vec<Stroke> {
    vec![
        stroke(
            Tool::Paint,
            &[
                (Channel::BaseColor, [0.9, 0.2, 0.1, 1.0]),
                (Channel::Roughness, [0.8; 4]),
            ],
            0.12,
            Vec3::new(-0.8, 0.3, 0.0),
            Vec3::new(0.8, 0.3, 0.0),
        ),
        stroke(
            Tool::Paint,
            &[(Channel::BaseColor, [0.1, 0.3, 0.9, 1.0])],
            0.1,
            Vec3::new(0.1, 0.05, 0.0),
            Vec3::new(0.1, 0.95, 0.0),
        ),
        stroke(
            Tool::Erase,
            &[(Channel::Roughness, [0.0; 4])],
            0.08,
            Vec3::new(-0.5, 0.1, 0.0),
            Vec3::new(0.5, 0.6, 0.0),
        ),
        stroke(
            Tool::Paint,
            &[(Channel::Metallic, [1.0; 4])],
            0.1,
            Vec3::new(-0.6, 0.8, 0.0),
            Vec3::new(0.6, 0.8, 0.0),
        ),
    ]
}

const CHANNELS: [Channel; 3] = [Channel::BaseColor, Channel::Roughness, Channel::Metallic];

fn read(gpu: &GpuCompositor, raster: LayerId) -> Vec<Option<Vec<Vec4>>> {
    CHANNELS
        .iter()
        .map(|&c| gpu.read_raster(0, raster, c))
        .collect()
}

/// Rasters equal bit for bit (a missing channel equals a transparent one).
fn assert_same(what: &str, a: &[Option<Vec<Vec4>>], b: &[Option<Vec<Vec4>>]) {
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        let transparent = |v: &Option<Vec<Vec4>>| {
            v.as_ref()
                .is_none_or(|v| v.iter().all(|p| *p == Vec4::ZERO))
        };
        match (x, y) {
            (Some(x), Some(y)) => {
                let differing = x.iter().zip(y).filter(|(p, q)| p != q).count();
                assert_eq!(
                    differing, 0,
                    "{what} {:?}: {differing} texels differ",
                    CHANNELS[k]
                );
            }
            _ => assert!(
                transparent(x) && transparent(y),
                "{what} {:?}: one side has paint",
                CHANNELS[k]
            ),
        }
    }
}

/// Undo, redo and a new branch go through checkpoints and leave exactly what a rebuild leaves.
#[test]
fn undo_and_redo_from_checkpoints_match_a_rebuild() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let mut f = fixture(fixtures::split_seam_plane(4), 512);
    let mut gpu = f.compositor(&device, &queue);
    let mut reference = f.compositor(&device, &queue);
    let mut fresh = f.compositor(&device, &queue);
    let target = f.target();
    let raster = LayerId(1);
    let all = strokes();

    let full = gpu.replay(0, target, raster, &all, None);
    assert_eq!((full.x1, full.y1), (512, 512), "a first replay rebuilds");
    let painted = read(&gpu, raster);
    let memory = gpu.memory(0).expect("set");
    assert!(memory.checkpoint_tiles > 0, "strokes keep checkpoints");

    // Undo two strokes: only their tiles change.
    let changed = gpu.replay(0, target, raster, &all[..2], None);
    assert!(!changed.is_empty());
    assert!(
        (changed.x1 - changed.x0) * (changed.y1 - changed.y0) < 512 * 512,
        "an undo reports the strokes' region, not the whole texture: {changed:?}"
    );
    reference.replay(0, target, raster, &all[..2], None);
    assert_same("undo", &read(&gpu, raster), &read(&reference, raster));

    // Redo them.
    gpu.replay(0, target, raster, &all, None);
    assert_same("redo", &read(&gpu, raster), &painted);

    // Back to the first stroke, then a different second stroke (a new branch).
    let mut branch = all[..1].to_vec();
    branch.push(stroke(
        Tool::Paint,
        &[(Channel::Roughness, [0.3; 4])],
        0.2,
        Vec3::new(-0.7, 0.9, 0.0),
        Vec3::new(0.7, 0.1, 0.0),
    ));
    gpu.replay(0, target, raster, &branch, None);
    fresh.replay(0, target, raster, &branch, None);
    assert_same("branch", &read(&gpu, raster), &read(&fresh, raster));

    // Undo everything: no paint left, no tiles held but the remaining checkpoints'.
    gpu.replay(0, target, raster, &[], None);
    assert!(
        CHANNELS
            .iter()
            .all(|&c| gpu.read_raster(0, raster, c).is_none()),
        "every channel was created by an undone stroke"
    );
    let memory = gpu.memory(0).expect("set");
    assert_eq!(memory.paint_tiles, 0);
    assert_eq!(memory.checkpoint_tiles, 0);
}

/// With a tiny budget most checkpoints are dropped; undoing past them rebuilds the raster, with
/// the same result.
#[test]
fn checkpoints_beyond_the_budget_fall_back_to_rebuilding() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let mut f = fixture(fixtures::split_seam_plane(4), 256);
    let mut gpu = f.compositor(&device, &queue);
    gpu.set_checkpoint_budget(4 * 64 * 64 * 8);
    let mut reference = f.compositor(&device, &queue);
    let target = f.target();
    let raster = LayerId(3);
    let all = strokes();
    gpu.replay(0, target, raster, &all, None);
    assert!(gpu.memory(0).expect("set").checkpoint_tiles <= 4);
    let changed = gpu.replay(0, target, raster, &all[..1], None);
    assert_eq!(
        (changed.x1, changed.y1),
        (256, 256),
        "no checkpoints: a rebuild"
    );
    reference.replay(0, target, raster, &all[..1], None);
    assert_same("rebuilt", &read(&gpu, raster), &read(&reference, raster));
}

/// A small stroke on a large texture allocates only the tiles it touches.
#[test]
fn unpainted_tiles_take_no_memory() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let res = 4096;
    let mut f = fixture(fixtures::split_seam_plane(1), res);
    let mut gpu = f.compositor(&device, &queue);
    let target = f.target();
    let dot = stroke(
        Tool::Paint,
        &[(Channel::BaseColor, [1.0, 1.0, 0.0, 1.0])],
        0.03,
        Vec3::new(0.1, 0.1, 0.0),
        Vec3::new(0.15, 0.1, 0.0),
    );
    gpu.replay(0, target, LayerId(5), std::slice::from_ref(&dot), None);
    let memory = gpu.memory(0).expect("set");
    let tiles_per_slice = (res / 64) * (res / 64);
    println!("{memory:?}");
    assert!(memory.paint_tiles > 0);
    assert!(
        memory.paint_tiles * 50 < tiles_per_slice,
        "{} of {tiles_per_slice} tiles allocated for a small dot",
        memory.paint_tiles
    );
    // A dense slice would take 128 MiB at this size.
    assert!(
        memory.pool_bytes < 16 << 20,
        "pool {} bytes",
        memory.pool_bytes
    );
    let paint = gpu
        .read_raster(0, LayerId(5), Channel::BaseColor)
        .expect("painted");
    assert!(paint.iter().any(|p| p.w > 0.5));
}

/// Undo timing at 4K: taking the newest of many strokes back from its checkpoint against
/// rebuilding the layer from the rest. Run with `--ignored --nocapture`.
#[test]
#[ignore]
fn undo_timing() {
    let Some((device, queue)) = device() else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    let mut f = fixture(fixtures::split_seam_plane(8), 4096);
    let mut gpu = f.compositor(&device, &queue);
    let mut rebuild = f.compositor(&device, &queue);
    rebuild.set_checkpoint_budget(0);
    let target = f.target();
    let raster = LayerId(1);
    let many: Vec<Stroke> = (0..40)
        .map(|k| {
            let y = 0.05 + 0.9 * (k as f32 / 40.0);
            stroke(
                Tool::Paint,
                &[
                    (Channel::BaseColor, [0.2, 0.4, 0.8, 1.0]),
                    (Channel::Roughness, [0.3; 4]),
                ],
                0.05,
                Vec3::new(-0.9, y, 0.0),
                Vec3::new(0.9, 1.0 - y, 0.0),
            )
        })
        .collect();
    gpu.replay(0, target, raster, &many, None);
    rebuild.replay(0, target, raster, &many, None);
    let wait = |_: &GpuCompositor| {
        queue.submit([]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    };
    wait(&gpu);
    wait(&rebuild);
    let t = std::time::Instant::now();
    gpu.replay(0, target, raster, &many[..39], None);
    wait(&gpu);
    let fast = t.elapsed();
    let t = std::time::Instant::now();
    rebuild.replay(0, target, raster, &many[..39], None);
    wait(&rebuild);
    let slow = t.elapsed();
    println!(
        "undo of 1 of 40 strokes at 4K: {fast:?} from its checkpoint, {slow:?} rebuilding ({:?})",
        gpu.memory(0)
    );
}
