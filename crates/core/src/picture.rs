//! Pictures of the 3D view: drawn at any size, without what helps working (grid, brush, wireframe
//! unless it is wanted), and written to files.

use crate::session::{Session, composite_pending};
use cadmium_image_io::{BitDepth, FileFormat, Image, Layout};
use cadmium_renderer::{Background, FrameParams, Renderer};
use std::path::Path;

/// The largest picture drawn at once, along either side.
pub const MAX_SIDE: u32 = 8192;

/// File types a picture is written as.
pub const PICTURE_FILES: [&str; 3] = ["png", "jpg", "tif"];

/// A picture as it is shown: sRGB with alpha, 8 bits each.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    pub size: (u32, u32),
    pub rgba: Vec<u8>,
}

impl Picture {
    /// Writes it to `path`, as its ending says; `quality` is that of JPEG files.
    pub fn write(&self, path: &Path, quality: u8) -> Result<(), String> {
        let ending = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let format = match ending.as_str() {
            "png" => FileFormat::Png,
            "jpg" | "jpeg" => FileFormat::Jpeg(quality.clamp(1, 100)),
            "tif" | "tiff" => FileFormat::Tiff,
            "tga" => FileFormat::Tga,
            _ => {
                return Err(format!(
                    "images are saved as png, jpg, tif or tga, not \u{201c}{ending}\u{201d}"
                ));
            }
        };
        // (Files that keep no alpha show the picture over black: it is drawn over a background.)
        let clear =
            self.rgba.chunks_exact(4).any(|p| p[3] < 255) && !matches!(format, FileFormat::Jpeg(_));
        let parts = if clear { 4 } else { 3 };
        let data = self
            .rgba
            .chunks_exact(4)
            .flat_map(|p| p[..parts].iter().map(|&b| f32::from(b) / 255.0))
            .collect();
        if let Some(folder) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        }
        cadmium_image_io::write_image(
            path,
            &Image {
                width: self.size.0,
                height: self.size.1,
                layout: if clear { Layout::Rgba } else { Layout::Rgb },
                data,
            },
            BitDepth::Eight,
            format,
        )
        .map_err(|e| e.to_string())
    }
}

impl Session {
    /// A session without a window gets the means to draw the 3D view.
    pub(crate) fn make_renderer(&mut self) -> Result<(), String> {
        if self.renderer.is_some() {
            return Ok(());
        }
        let Some(gpu) = &self.gpu else {
            return Err("drawing the 3D view takes a graphics card".into());
        };
        let (device, queue) = gpu.device();
        self.renderer = Some(Renderer::new(device, queue));
        self.display.is_new_renderer();
        if let Some(ws) = &mut self.ws {
            ws.show_again();
        }
        Ok(())
    }

    /// The renderer has the model, all that is painted, and the environment.
    fn bring_view(&mut self) -> Result<(), String> {
        self.make_renderer()?;
        // (Read or made in the background: waited for.)
        loop {
            self.sync_environment();
            if !self.environments.is_loading() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let (Some(ws), Some(renderer), Some(_)) = (&mut self.ws, &mut self.renderer, &self.gpu)
        else {
            return Err("no project is open".into());
        };
        if ws.take_surface_changed() || !renderer.has_mesh() {
            renderer.set_mesh(&ws.surface, &ws.material_to_set);
            self.mesh_generation += 1;
        }
        self.wait_for_display();
        self.sync_shape(true);
        let (Some(ws), Some(renderer), Some(gpu)) =
            (&mut self.ws, &mut self.renderer, &mut self.gpu)
        else {
            return Err("no project is open".into());
        };
        composite_pending(ws, renderer, gpu)?;
        self.place_shape();
        self.sync_tiles(true);
        let Some(ws) = &mut self.ws else {
            return Err("no project is open".into());
        };
        ws.update_hidden();
        self.sync_parts();
        Ok(())
    }

    /// The view for a picture: without grid and brush, and with nothing behind the model if
    /// `bare`.
    pub fn picture_frame(&self, bare: bool) -> FrameParams {
        let mut frame = FrameParams {
            show_grid: false,
            aids: false,
            bare,
            ..self.frame()
        };
        if bare {
            // (No environment behind it either.)
            frame.lighting.background = Background::Dark;
        }
        frame
    }

    /// Draws the 3D view as a picture of `size`, with nothing behind the model if `bare`.
    pub fn draw_picture(&mut self, size: (u32, u32), bare: bool) -> Result<Picture, String> {
        check_size(size)?;
        self.bring_view()?;
        self.sync_mesh_map();
        let frame = self.picture_frame(bare);
        let renderer = self.renderer.as_mut().expect("made above");
        let device = renderer.device().clone();
        let (drawn, full) = cadmium_gpu::out_of_memory_during(&device, || {
            renderer.render(size, &frame);
            renderer.read_target()
        });
        match drawn {
            Some((w, h, rgba)) if !full => Ok(Picture { size: (w, h), rgba }),
            _ => Err(format!(
                "not enough graphics memory for {} \u{d7} {}",
                size.0, size.1
            )),
        }
    }

    /// What a traced picture of `size` is made of is as the view shows it.
    pub(crate) fn prepare_picture(&mut self, size: (u32, u32)) -> Result<(), String> {
        check_size(size)?;
        self.wait_for_display();
        if self.gpu.is_some() || self.renderer.is_some() {
            self.bring_view()?;
        } else if let Some(ws) = &mut self.ws {
            ws.update_hidden();
        }
        Ok(())
    }

    /// Traces the 3D view as a picture of `size` with `samples` paths through each pixel, and
    /// waits for it. `tell` hears how far it is, and stops it with `false`.
    pub fn trace_and_wait(
        &mut self,
        size: (u32, u32),
        bare: bool,
        samples: u32,
        tell: &mut dyn FnMut(crate::tracing::Progress) -> bool,
    ) -> Result<Picture, String> {
        self.prepare_picture(size)?;
        let frame = self.picture_frame(bare);
        let mut tracing = self.trace_picture(size, &frame, samples)?;
        loop {
            let p = tracing.progress();
            if p.done {
                break;
            }
            if !tell(p) {
                return Err("stopped".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        self.developed(&mut tracing, &frame)
    }
}

fn check_size(size: (u32, u32)) -> Result<(), String> {
    if size.0 == 0 || size.1 == 0 || size.0.max(size.1) > MAX_SIDE {
        return Err(format!("an image is 1 to {MAX_SIDE} pixels wide and high"));
    }
    Ok(())
}
