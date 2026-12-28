//! wgpu textures Cadmium renders (the 3D view, material maps, GPU previews, layer thumbnails)
//! shown by egui directly: each is registered with egui's renderer once and freed a few frames
//! after it was last shown (a texture replaced on resize is then released).

use eframe::egui_wgpu;
use std::collections::HashMap;

/// Frames a registered texture is kept after it was last shown.
const KEEP_FRAMES: u64 = 30;

pub struct GpuTextures {
    render: egui_wgpu::RenderState,
    ids: HashMap<wgpu::Texture, (egui::TextureId, u64)>,
    frame: u64,
}

impl std::fmt::Debug for GpuTextures {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTextures")
            .field("registered", &self.ids.len())
            .finish_non_exhaustive()
    }
}

impl GpuTextures {
    pub fn new(render: egui_wgpu::RenderState) -> Self {
        GpuTextures {
            render,
            ids: HashMap::new(),
            frame: 0,
        }
    }

    /// The egui texture showing `texture` (gamma-encoded RGBA8 bytes, as Cadmium's display
    /// textures hold), registered on first use.
    pub fn id(&mut self, texture: &wgpu::Texture) -> egui::TextureId {
        let frame = self.frame;
        if let Some((id, used)) = self.ids.get_mut(texture) {
            *used = frame;
            return *id;
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(texture.format().remove_srgb_suffix()),
            ..Default::default()
        });
        let id = self.render.renderer.write().register_native_texture(
            &self.render.device,
            &view,
            wgpu::FilterMode::Linear,
        );
        self.ids.insert(texture.clone(), (id, frame));
        id
    }

    /// Call once per frame: frees the textures not shown for a while.
    pub fn end_frame(&mut self) {
        self.frame += 1;
        let frame = self.frame;
        let stale: Vec<wgpu::Texture> = self
            .ids
            .iter()
            .filter(|(_, (_, used))| frame.saturating_sub(*used) > KEEP_FRAMES)
            .map(|(t, _)| t.clone())
            .collect();
        if stale.is_empty() {
            return;
        }
        let mut renderer = self.render.renderer.write();
        for t in stale {
            if let Some((id, _)) = self.ids.remove(&t) {
                renderer.free_texture(&id);
            }
        }
    }
}
