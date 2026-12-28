//! Tiled materials apart: a Texture Set's textures without them, how much of it each of them is, and
//! one repeat of each, for a game to put together (see [`cadmium_export::layered`]).

use crate::export::{ExportRequest, reduce};
use cadmium_compositor::SetEvaluator;
use cadmium_compositor::tiles::{self, MAX_TILED, Tiled};
use cadmium_document::{Layer, LayerContent, TextureSet};
use cadmium_export::ExportError;
use cadmium_export::layered::{
    LayeredMaterial, LayeredSet, Rules, WEIGHTS, paths, tile_names, unique_name, weight_maps,
};
use cadmium_export::preset::{
    self, Coding, ExportPreset, SetData, Source, WriteOptions, WrittenFile,
};
use cadmium_gpu_compositor::GpuCompositor;
use cadmium_material::Channel;
use cadmium_painting::{DirtyRect, ImageLibrary, TextureContext};
use glam::Vec4;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// The tiled materials of a Texture Set (or of a part of it) that is read for an export.
pub(crate) struct Apart {
    pub tiled: Vec<Tiled>,
    /// Of every texel that is read.
    pub weights: Vec<[u8; MAX_TILED]>,
    /// Each, with what it is drawn with.
    layers: Vec<Layer>,
    images: Arc<ImageLibrary>,
    ctx: TextureContext,
    height_scale: f32,
}

impl Apart {
    /// Of `stack`, which `ev` evaluates or the graphics card has in the slot given with it, over the
    /// part `[x, y, width, height]`. `None` where it has no tiled materials.
    pub fn of(
        stack: &TextureSet,
        ev: &SetEvaluator,
        gpu: Option<(&GpuCompositor, usize)>,
        [x, y, w, h]: [u32; 4],
    ) -> Result<Option<Apart>, String> {
        let tiled = ev.tiled(stack);
        if tiled.is_empty() {
            return Ok(None);
        }
        let rect = DirtyRect {
            x0: x,
            y0: y,
            x1: x + w,
            y1: y + h,
        };
        let weights = match gpu {
            Some((gpu, slot)) => {
                let all = gpu
                    .read_weights(slot)
                    .ok_or("Could not read back the weights of the tiled materials.")?;
                let across = ev.map().width() as usize;
                let row = |y: u32| y as usize * across + x as usize;
                (y..y + h)
                    .flat_map(|y| all[row(y)..row(y) + w as usize].iter().copied())
                    .collect()
            }
            None => {
                let byte = |w: f32| cadmium_material::color::quantize_u8(w);
                let all = ev.tile_weights(stack, &tiled, rect);
                all.into_iter().map(|w| w.map(byte)).collect()
            }
        };
        let layer = |t: &Tiled| {
            let l = stack.layer(t.layer)?;
            Some(Layer {
                mask: None,
                ..l.clone()
            })
        };
        Ok(Some(Apart {
            layers: tiled.iter().filter_map(layer).collect(),
            tiled,
            weights,
            images: ev.images().clone(),
            ctx: ev.texture_context(),
            height_scale: stack.height_scale,
        }))
    }
}

/// How files are written, and where.
pub(crate) struct Writing<'a> {
    pub preset: &'a ExportPreset,
    pub project: &'a str,
    pub dir: &'a Path,
    pub options: &'a WriteOptions,
}

impl Writing<'_> {
    /// Writes what was read of a Texture Set with tiled materials: all that is not theirs, their
    /// weights, and (where `whole` says so: once for a set that is read in parts) their tiles. Adds
    /// to what `set` says of it.
    pub fn write(
        &self,
        mut data: SetData,
        apart: &Apart,
        whole: bool,
        set: &mut Vec<LayeredSet>,
        progress: &mut dyn FnMut(&str),
    ) -> Result<Vec<WrittenFile>, ExportError> {
        let name = std::mem::take(&mut data.name);
        data.name = unique_name(&name);
        let of_rest = self.put(self.preset, &data, progress)?;

        let count = apart.tiled.len();
        let plane = |k: usize| {
            let of = apart.weights.iter().map(|w| u16::from(w[k]) * 257);
            let source = Source::Channel {
                channel: WEIGHTS[k],
                component: 0,
            };
            (source, of.collect())
        };
        let weights = SetData {
            name: name.clone(),
            channels: WEIGHTS[..count].to_vec(),
            planes: (0..count).map(plane).collect(),
            ..data
        };
        let maps = ExportPreset {
            maps: weight_maps(count),
            ..self.preset.clone()
        };
        let of_weights = self.put(&maps, &weights, progress)?;

        if whole {
            let names: Vec<&str> = apart.tiled.iter().map(|t| t.name.as_str()).collect();
            set.push(LayeredSet {
                texture_set: name.clone(),
                unique: Vec::new(),
                weights: vec![Vec::new(); maps.maps.len()],
                materials: Vec::new(),
                rules: Rules::default(),
            });
            let called = tile_names(&name, &names);
            let mut files = Vec::new();
            let mut materials = Vec::new();
            for (k, called) in called.iter().enumerate() {
                let written = self.tile(apart, k, called, progress)?;
                materials.push(self.describe(apart, k, &written));
                files.extend(written);
            }
            if let Some(set) = set.last_mut() {
                set.materials = materials;
            }
            return Ok(self.noted(set, of_rest, of_weights, files));
        }
        Ok(self.noted(set, of_rest, of_weights, Vec::new()))
    }

    fn noted(
        &self,
        set: &mut [LayeredSet],
        rest: Vec<WrittenFile>,
        weights: Vec<WrittenFile>,
        tiles: Vec<WrittenFile>,
    ) -> Vec<WrittenFile> {
        if let Some(set) = set.last_mut() {
            set.unique.extend(paths(&rest));
            // (Picture by picture, each for all UDIM tiles that were read.)
            let each = weights.len() / set.weights.len().max(1);
            for (files, new) in set.weights.iter_mut().zip(weights.chunks(each.max(1))) {
                files.extend(paths(new));
            }
        }
        [rest, weights, tiles].concat()
    }

    fn put(
        &self,
        preset: &ExportPreset,
        data: &SetData,
        progress: &mut dyn FnMut(&str),
    ) -> Result<Vec<WrittenFile>, ExportError> {
        preset::write_set(preset, data, self.project, self.dir, self.options, progress)
    }

    fn describe(&self, apart: &Apart, k: usize, files: &[WrittenFile]) -> LayeredMaterial {
        let (t, layer) = (&apart.tiled[k], &apart.layers[k]);
        let names = &self.options.channel_names;
        let name = |c: &Channel| match names.get(c) {
            Some(name) => name.clone(),
            None => c.display_name().to_owned(),
        };
        let placement = match &layer.content {
            LayerContent::Fill {
                textures: Some(t), ..
            } => t.placement,
            _ => Default::default(),
        };
        let lie = &t.lie;
        LayeredMaterial {
            name: t.name.clone(),
            weights: k / 4,
            component: ['r', 'g', 'b', 'a'][k % 4],
            channels: t.channels.iter().map(name).collect(),
            size: t.size,
            repeats: [lie.u.length(), lie.v.length()],
            rotation_deg: placement.rotation_deg,
            uv: [
                [lie.u.x, lie.u.y, lie.from.x],
                [lie.v.x, lie.v.y, lie.from.y],
            ],
            right: lie.right.to_array(),
            up: lie.up.to_array(),
            files: paths(files),
        }
    }

    /// Writes one repeat of the material `k` as `name`.
    fn tile(
        &self,
        apart: &Apart,
        k: usize,
        name: &str,
        progress: &mut dyn FnMut(&str),
    ) -> Result<Vec<WrittenFile>, ExportError> {
        let t = &apart.tiled[k];
        let coding = self.options.format.coding(self.options.space);
        let planes = tile_planes(apart, k, self.preset, coding);
        let data = SetData {
            name: name.to_owned(),
            channels: tile_channels(t, apart.height_scale),
            width: t.size,
            height: t.size,
            valid: vec![true; (t.size * t.size) as usize],
            planes,
            udims: Vec::new(),
            surface: Default::default(),
        };
        // (At its own size, whatever the others are written at, and it goes on over its edges.)
        let options = WriteOptions {
            size: None,
            padding: 0,
            ..self.options.clone()
        };
        let maps = self.preset;
        preset::write_set(maps, &data, self.project, self.dir, &options, progress)
    }
}

/// The channels the tile of `t` has: with the normals of its relief.
fn tile_channels(t: &Tiled, height_scale: f32) -> Vec<Channel> {
    let mut channels = t.channels.clone();
    let relief = height_scale > 0.0 && channels.contains(&Channel::Height);
    if relief && !channels.contains(&Channel::Normal) {
        channels.push(Channel::Normal);
    }
    channels
}

fn tile_planes(
    apart: &Apart,
    k: usize,
    preset: &ExportPreset,
    coding: Coding,
) -> HashMap<Source, preset::Plane> {
    let t = &apart.tiled[k];
    let tile = tiles::draw(&apart.layers[k], &apart.images, &apart.ctx, t.size);
    let normals = tile.normals(&t.lie, apart.height_scale);
    let n = (t.size * t.size) as usize;
    let value = |c: Channel, i: usize| match (c, &normals) {
        (Channel::Normal, Some(n)) => n[i].extend(1.0),
        _ => tile.values.get(&c).map_or(c.default_value(), |v| v.at(i)),
    };
    let bands = |c: Channel, f: &mut dyn FnMut(&[Vec4])| {
        for start in (0..n).step_by(1 << 16) {
            let end = (start + (1 << 16)).min(n);
            f(&(start..end).map(|i| value(c, i)).collect::<Vec<_>>());
        }
        Ok(())
    };
    let channels = tile_channels(t, apart.height_scale);
    // (No mesh maps: it lies on no model.)
    reduce((preset, coding), &channels, n, &bands, &|_, none, _| none).unwrap_or_default()
}

/// The files of the tiled materials `tiled` of a Texture Set, by what they are of.
pub(crate) fn planned(
    set: &str,
    tiled: &[Tiled],
    height_scale: f32,
    udims: &[Option<u32>],
    channels: &[Channel],
    (project, preset, req): (&str, &ExportPreset, &ExportRequest),
) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut add = |maps: &[preset::OutputMap], channels: &[Channel], name: &str, udims: &[_]| {
        for map in maps.iter().filter(|m| m.applies_to(channels)) {
            for udim in udims {
                let file = preset::map_file_name(map, project, name, req.options.format, *udim);
                out.push((set.to_owned(), file));
            }
        }
    };
    add(&preset.maps, channels, &unique_name(set), udims);
    let count = tiled.len().min(MAX_TILED);
    add(&weight_maps(count), &WEIGHTS[..count], set, udims);
    let names: Vec<&str> = tiled.iter().map(|t| t.name.as_str()).collect();
    for (t, name) in tiled.iter().zip(tile_names(set, &names)) {
        add(
            &preset.maps,
            &tile_channels(t, height_scale),
            &name,
            &[None],
        );
    }
    out
}
