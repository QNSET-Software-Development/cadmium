//! Headless rendering: `cadmium --snapshot out.png [mesh|project|fixture:<name>]`.
//!
//! Opens the target, optionally paints a scripted demonstration stroke across the view, renders
//! one frame offscreen and writes it as PNG. Used for visual checks and as the basis of the
//! golden-image harness.

use crate::workspace::{FIXTURE_PREFIX, Workspace};
use cadmium_image_io::{BitDepth, Image, Layout, write_png};
use cadmium_material::{Channel, LinearRgb};
use cadmium_painting::{BrushParams, ChannelValues, Tool};
use cadmium_renderer::{FrameParams, OrbitCamera, Renderer, ViewMode};
use glam::Vec2;
use std::path::Path;

pub fn run(
    out: &Path,
    target: Option<&str>,
    demo_stroke: bool,
    mode: ViewMode,
) -> Result<(), String> {
    let (_, device, queue) = cadmium_gpu::headless_device().ok_or("no GPU adapter available")?;
    let target = target
        .map(str::to_owned)
        .unwrap_or_else(|| format!("{FIXTURE_PREFIX}uv_sphere"));
    let mut ws = if cadmium_project_io::is_project_path(Path::new(&target)) {
        Workspace::open_project(Path::new(&target))?.0
    } else {
        Workspace::new_project(&target, 1024)?
    };

    let (w, h) = (1280u32, 800u32);
    let aspect = w as f32 / h as f32;
    let mut camera = OrbitCamera::default();
    let (lo, hi) = ws.surface.bounds();
    camera.frame(lo, hi);

    if demo_stroke {
        // A wavy stroke across the middle of the view, then a second colour crossing it.
        let size = ws.model_size();
        for (k, rgb, y0) in [(0, [200u8, 40, 30], 0.45f32), (1, [40, 120, 220], 0.6)] {
            let mut values = ChannelValues::new();
            let c = LinearRgb::from_srgb8(rgb);
            values.insert(Channel::BaseColor, [c.0[0], c.0[1], c.0[2], 1.0]);
            values.insert(Channel::Roughness, [if k == 0 { 0.25 } else { 0.7 }; 4]);
            let brush = BrushParams {
                radius: size * 0.04,
                hardness: 0.7,
                ..Default::default()
            };
            let mut started = false;
            for i in 0..=200 {
                let x = 0.15 + 0.7 * i as f32 / 200.0;
                let y = y0 + 0.05 * (x * 18.0).sin();
                let (origin, dir) = camera.ray(Vec2::new(x, y), aspect);
                let hit = ws.pick(origin, dir);
                match (&hit, started) {
                    (Some(h), false) => {
                        ws.begin_stroke(h, Tool::Paint, brush, values.clone(), 1.0)?;
                        started = true;
                    }
                    (_, true) => ws.continue_stroke(hit.as_ref()),
                    (None, false) => {}
                }
            }
            ws.end_stroke();
        }
    }

    let mut renderer = Renderer::new(&device, &queue);
    renderer.set_mesh(&ws.surface, &ws.material_to_set);
    let mut gpu = cadmium_gpu_compositor::GpuCompositor::new(&device, &queue);
    crate::session::composite_pending(&mut ws, &mut renderer, &mut gpu)?;
    crate::tiles::finish(&mut ws, &mut renderer, &mut gpu)?;
    renderer.render(
        (w, h),
        &FrameParams {
            camera,
            mode,
            show_grid: true,
            surfaces: ws.project.texture_sets.iter().map(|t| t.surface).collect(),
            unit: ws.project.unit as f32,
            ..Default::default()
        },
    );
    let (w, h, rgba) = renderer.read_target().ok_or("GPU readback failed")?;
    let data = rgba.iter().map(|&b| b as f32 / 255.0).collect();
    write_png(
        out,
        &Image {
            width: w,
            height: h,
            layout: Layout::Rgba,
            data,
        },
        BitDepth::Eight,
    )
    .map_err(|e| e.to_string())?;

    if demo_stroke {
        // Also export the textures so the UV-space result can be inspected.
        let dir = out.with_extension("textures");
        ws.export(&dir)?;
    }
    Ok(())
}
