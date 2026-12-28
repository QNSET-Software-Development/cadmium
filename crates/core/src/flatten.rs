//! Flattened copies of layers, and layers written to files by themselves.
//!
//! What layers lay over the ones below them is computed as it is for the textures
//! (`SetEvaluator::lift`, `GpuCompositor::lift`): a value for each channel, and how far it covers
//! each texel. As pictures of a fill layer, laid over the same layers, that looks as the layers
//! did, whatever they were made of.

use crate::session::Session;
use crate::workspace::{Workspace, stack_of};
use cadmium_compositor::par_bands;
use cadmium_document::{
    Command, FillTextures, Layer, LayerContent, LayerId, LayerParts, LayerProps, Resource,
    ResourceKind, TextureSet,
};
use cadmium_image_io::{RawImage, RawPixels, encode_png_raw};
use cadmium_material::color::{linear_to_srgb, quantize_u8, quantize_u16};
use cadmium_material::{Channel, Semantics};
use cadmium_painting::{Component, DirtyRect, SurfaceTexture, TextureSource};
use glam::Vec4;
use std::path::{Path, PathBuf};

/// One channel of the layers (of one UDIM tile, where there are tiles).
struct Picture {
    channel: Channel,
    tile: Option<u32>,
    image: RawImage,
    /// The values black and white stand for.
    range: (f32, f32),
}

/// What layers lay over the ones below them, as pictures.
pub struct Lifted {
    /// What the layers are called together.
    pub name: String,
    layers: Vec<LayerId>,
    pictures: Vec<Picture>,
    /// The mask of the one layer lifted, if it has one (grey, 8 bits), per tile.
    masks: Vec<(Option<u32>, RawImage)>,
}

impl std::fmt::Debug for Lifted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lifted")
            .field("name", &self.name)
            .field("pictures", &self.pictures.len())
            .finish_non_exhaustive()
    }
}

/// What the pictures are for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum For {
    /// A fill layer: whatever the values are, they fit.
    Layer,
    /// Files for other programs: encoded as exports are.
    Files,
}

impl Workspace {
    /// The layers `ids` over what lies below the topmost of them, as a stack of its own: which
    /// starts with those below, and how many of these there are.
    fn over_the_rest(&self, ids: &[LayerId]) -> Result<(TextureSet, usize, String), String> {
        fn without(layers: &mut Vec<Layer>, ids: &[LayerId]) {
            layers.retain(|l| !ids.contains(&l.id));
            for l in layers {
                if let LayerContent::Group { children } = &mut l.content {
                    without(children, ids);
                }
            }
        }
        let stack = self.stack(self.active_set);
        let top = *ids.last().ok_or("No layer is selected.")?;
        let mut layers = stack.just_below(top).ok_or("layer not found")?;
        without(&mut layers, ids);
        let below = layers.len();
        layers.extend(ids.iter().filter_map(|&l| stack.layer(l).cloned()));
        if let Some(guide) = layers[below..].iter().find(|l| l.guide) {
            return Err(format!(
                "\u{201c}{}\u{201d} is not part of the textures.",
                guide.props.name
            ));
        }
        let name = match &layers[below..] {
            [one] => one.props.name.clone(),
            all => format!("{} layers", all.len()),
        };
        let set = TextureSet {
            layers,
            ..stack.clone()
        };
        Ok((set, below, name))
    }

    /// The texture's parts that are pictures of their own: its UDIM tiles, or all of it.
    fn picture_rects(&self, set: usize) -> Vec<(Option<u32>, DirtyRect)> {
        let ev = &self.evaluators[set];
        let rect = |[x, y, w, h]: [u32; 4]| DirtyRect {
            x0: x,
            y0: y,
            x1: x + w,
            y1: y + h,
        };
        match self.udim_layout(set) {
            Some(l) => l
                .tiles
                .iter()
                .zip(ev.tile_cells())
                .map(|(&t, &cell)| (Some(t), rect(cell)))
                .collect(),
            None => vec![(None, rect([0, 0, ev.map().width(), ev.map().height()]))],
        }
    }

    /// Adds what was lifted as a layer above the layers it is of, and hides those: the textures
    /// stay as they are. (The layers themselves are kept, to be shown and changed again.)
    pub fn add_flattened(&mut self, lifted: Lifted) -> Result<LayerId, String> {
        let set = &self.project.texture_sets[self.active_set];
        let (set_id, name) = (set.id, format!("{} (flattened)", lifted.name));
        let top = *lifted.layers.last().ok_or("No layer is selected.")?;
        let (parent, index) = set.locate(top).ok_or("The layer is no longer there.")?;
        let hide: Vec<Command> = lifted
            .layers
            .iter()
            .filter_map(|&id| Some((id, &set.layer(id)?.props)))
            .filter(|(_, p)| p.visible)
            .map(|(layer, p)| Command::SetLayerProps {
                set: set_id,
                layer,
                props: LayerProps {
                    visible: false,
                    ..p.clone()
                },
            })
            .collect();
        let files = encoded(lifted.pictures.iter().map(|p| &p.image))?;
        let mut resources: Vec<Resource> = Vec::new();
        let mut tiles: Vec<(Option<u32>, FillTextures)> = Vec::new();
        for (p, data) in lifted.pictures.iter().zip(files) {
            let tile = p.tile.map(|t| format!(" {t}")).unwrap_or_default();
            let title = format!(
                "{} {}{tile}",
                lifted.name,
                self.project.channel_name(p.channel)
            );
            let resource = Resource::new(&title, ResourceKind::Image, data);
            let texture = SurfaceTexture {
                low: [p.range.0; 3],
                high: [p.range.1; 3],
                component: match p.channel.semantics() {
                    Semantics::Color => Component::Color,
                    _ if p.channel == Channel::Normal => Component::Color,
                    _ => Component::Red,
                },
                ..SurfaceTexture::new(TextureSource::Image(resource.id))
            };
            if self.project.resource(resource.id).is_none()
                && resources.iter().all(|r| r.id != resource.id)
            {
                resources.push(resource);
            }
            let k = tiles.iter().position(|(t, _)| *t == p.tile);
            let k = k.unwrap_or_else(|| {
                tiles.push((p.tile, FillTextures::default()));
                tiles.len() - 1
            });
            tiles[k].1.channels.insert(p.channel, texture);
        }
        let mut fills = Vec::new();
        for (tile, textures) in tiles {
            let title = tile.map_or(name.clone(), |t| t.to_string());
            let mut fill = Layer::fill(self.new_id(), &title, Default::default());
            fill.content = LayerContent::Fill {
                values: Default::default(),
                textures: Some(Box::new(textures)),
            };
            fill.parts = tile.map(|t| LayerParts {
                only: true,
                tiles: [t].into(),
                ..Default::default()
            });
            fills.push(fill);
        }
        let layer = match fills.len() {
            0 => return Err("Nothing to flatten: the layers show nothing here.".into()),
            1 if fills[0].parts.is_none() => fills.remove(0),
            _ => Layer::group(self.new_id(), &name, fills),
        };
        let id = layer.id;
        let mut commands: Vec<Command> = resources
            .into_iter()
            .map(|resource| Command::AddResource { resource })
            .collect();
        commands.push(Command::InsertLayer {
            set: set_id,
            parent,
            index: index + 1,
            layer,
        });
        commands.extend(hide);
        self.execute("Flattened copy", Command::Batch(commands))?;
        self.select_layers(id, []);
        self.active_effect = None;
        Ok(id)
    }
}

impl Lifted {
    /// Writes the pictures (and the mask) into `dir`, named after the project, the Texture Set and
    /// the layer.
    pub fn write(&self, dir: &Path, project: &str, set: &str) -> Result<Vec<PathBuf>, String> {
        if self.pictures.is_empty() && self.masks.is_empty() {
            return Err("Nothing to export: the layers show nothing here.".into());
        }
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("{} cannot be made: {e}", dir.display()))?;
        let maps = self
            .pictures
            .iter()
            .map(|p| (format!("{:?}", p.channel), p.tile, &p.image))
            .chain(
                self.masks
                    .iter()
                    .map(|(tile, image)| ("Mask".to_owned(), *tile, image)),
            );
        let maps: Vec<_> = maps.collect();
        let files = encoded(maps.iter().map(|(_, _, image)| *image))?;
        let mut out = Vec::new();
        for ((map, tile, _), data) in maps.iter().zip(files) {
            let stem = [project, set, &self.name, map].map(cadmium_export::file_token);
            let tile = tile.map(|t| format!(".{t}")).unwrap_or_default();
            let path = dir.join(format!("{}{tile}.png", stem.join("_")));
            std::fs::write(&path, data)
                .map_err(|e| format!("{} cannot be written: {e}", path.display()))?;
            out.push(path);
        }
        Ok(out)
    }
}

/// `images` as PNG files, a few at a time side by side.
fn encoded<'a>(images: impl Iterator<Item = &'a RawImage>) -> Result<Vec<Vec<u8>>, String> {
    let images: Vec<&RawImage> = images.collect();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(6));
    let mut out = Vec::new();
    for part in images.chunks(threads) {
        let done: Vec<_> = std::thread::scope(|scope| {
            let jobs: Vec<_> = part
                .iter()
                .map(|image| scope.spawn(|| encode_png_raw(image)))
                .collect();
            jobs.into_iter().map(|j| j.join()).collect()
        });
        for d in done {
            let d = d.map_err(|_| "An image could not be written.")?;
            out.push(d.map_err(|e| e.to_string())?);
        }
    }
    Ok(out)
}

/// `values` of `channel` (a texture `width` wide) as pictures, one for each of `rects` the layers
/// cover some of.
fn pictures(
    channel: Channel,
    values: &[Vec4],
    width: u32,
    rects: &[(Option<u32>, DirtyRect)],
    purpose: For,
) -> Vec<Picture> {
    // Coverage is kept in 8 bits: less than half a step is nothing.
    const LEAST: f32 = 0.5 / 255.0;
    let color = channel.semantics() == Semantics::Color;
    let normal = channel == Channel::Normal;
    let height = channel == Channel::Height;
    let range = match purpose {
        For::Files if height => (-0.5, 0.5),
        For::Files => (0.0, 1.0),
        For::Layer if normal => (0.0, 1.0),
        For::Layer => {
            // Whatever is outside 0 to 1 (bright light, sums, heights) fits as well.
            let start: (f32, f32) = if height { (0.0, 0.0) } else { (0.0, 1.0) };
            let parts = if color { 3 } else { 1 };
            values
                .iter()
                .filter(|v| v.w >= LEAST)
                .flat_map(|v| v.to_array().into_iter().take(parts))
                .filter(|v| v.is_finite())
                .fold(start, |(lo, hi), v| (lo.min(v), hi.max(v)))
        }
    };
    // (Flat height is a range as well.)
    let range = if range.1 - range.0 < 1e-6 {
        (range.0, range.0 + 1.0)
    } else {
        range
    };
    let fit = |v: f32| ((v - range.0) / (range.1 - range.0)).clamp(0.0, 1.0);
    let mut out = Vec::new();
    for &(tile, rect) in rects {
        let row = |y: u32| {
            let at = (y * width) as usize;
            &values[at + rect.x0 as usize..at + rect.x1 as usize]
        };
        if !(rect.y0..rect.y1).any(|y| row(y).iter().any(|v| v.w >= LEAST)) {
            continue;
        }
        let texels = |r: DirtyRect| (r.y0..r.y1).flat_map(row);
        let (components, pixels) = if color || normal {
            let texel = |v: &Vec4| {
                let c = v.truncate().to_array();
                let [r, g, b] = if color {
                    c.map(|c| quantize_u8(linear_to_srgb(fit(c))))
                } else {
                    c.map(|c| quantize_u8(c * 0.5 + 0.5))
                };
                [r, g, b, quantize_u8(v.w)]
            };
            let data = par_bands(rect, |r| texels(r).flat_map(texel).collect());
            (4, RawPixels::U8(data))
        } else if height {
            let texel = |v: &Vec4| [quantize_u16(fit(v.x)), quantize_u16(v.w)];
            let data = par_bands(rect, |r| texels(r).flat_map(texel).collect());
            (2, RawPixels::U16(data))
        } else {
            let texel = |v: &Vec4| [quantize_u8(fit(v.x)), quantize_u8(v.w)];
            let data = par_bands(rect, |r| texels(r).flat_map(texel).collect());
            (2, RawPixels::U8(data))
        };
        out.push(Picture {
            channel,
            tile,
            image: RawImage {
                width: rect.x1 - rect.x0,
                height: rect.y1 - rect.y0,
                components,
                pixels,
            },
            range,
        });
    }
    out
}

impl Session {
    /// Lifts `layers` of the active Texture Set off the ones below them.
    fn lift(&mut self, layers: &[LayerId], purpose: For) -> Result<Lifted, String> {
        if let Some(ws) = &mut self.ws {
            ws.end_stroke();
        }
        self.finish_gpu()?;
        let ws = self.ws.as_mut().ok_or("No project is open.")?;
        let set = ws.active_set;
        let layers = ws.outermost(layers);
        let (mut stack, below, name) = ws.over_the_rest(&layers)?;
        if purpose == For::Files {
            // (What is asked for by name is written, shown or not.)
            for l in &mut stack.layers[below..] {
                l.props.visible = true;
            }
        }
        let rects = ws.picture_rects(set);
        let (width, height) = {
            let map = ws.evaluators[set].map();
            (map.width(), map.height())
        };
        let mut gpu = self.gpu.as_mut().filter(|_| ws.gpu_painting());
        if let Some(gpu) = &mut gpu {
            let whole = stack_of(&ws.linked, &ws.project, set);
            gpu.sync(set, whole, &mut ws.evaluators[set], &ws.surface, &ws.bvh)
                .map_err(|e| e.to_string())?;
        }
        let mut out = Vec::new();
        for channel in stack.channels.clone() {
            let values = match &mut gpu {
                Some(gpu) => {
                    let mut values = Vec::with_capacity((width * height) as usize);
                    gpu.lift(set, &stack, below, &[channel], &mut |_, band| {
                        values.extend_from_slice(band);
                    })?;
                    values
                }
                None => ws.evaluators[set].lift(&stack, below, channel),
            };
            out.extend(pictures(channel, &values, width, &rects, purpose));
        }
        // The mask of a single layer, for files.
        let mut masks = Vec::new();
        if let ([one], For::Files) = (layers.as_slice(), purpose) {
            let whole = stack_of(&ws.linked, &ws.project, set);
            let masked = whole.layer(*one).filter(|l| l.mask.is_some());
            let grey: Option<Vec<u8>> = match (masked, &mut gpu) {
                (None, _) => None,
                (Some(l), None) => {
                    let values = ws.evaluators[set].mask_values(whole, l);
                    values.map(|v| v.into_iter().map(quantize_u8).collect())
                }
                (Some(_), Some(gpu)) => gpu.mask_values(set, whole, *one),
            };
            for (tile, r) in rects.iter().filter(|_| grey.is_some()) {
                let grey = grey.as_deref().unwrap_or_default();
                let row = |y: u32| {
                    let at = (y * width) as usize;
                    grey[at + r.x0 as usize..at + r.x1 as usize].iter().copied()
                };
                let image = RawImage {
                    width: r.x1 - r.x0,
                    height: r.y1 - r.y0,
                    components: 1,
                    pixels: RawPixels::U8((r.y0..r.y1).flat_map(row).collect()),
                };
                masks.push((*tile, image));
            }
        }
        Ok(Lifted {
            name,
            layers,
            pictures: out,
            masks,
        })
    }

    /// Adds a flattened copy of `layers` above them, and hides them (one step to undo). Waits for
    /// it; see [`Session::start_flatten`].
    pub fn flatten(&mut self, layers: &[LayerId]) -> Result<LayerId, String> {
        let lifted = self.lift(layers, For::Layer)?;
        let ws = self.ws.as_mut().ok_or("No project is open.")?;
        ws.add_flattened(lifted)
    }

    /// [`Session::flatten`] with the pictures written in the background.
    pub fn start_flatten(&mut self, layers: &[LayerId]) -> Result<(), String> {
        let lifted = self.lift(layers, For::Layer)?;
        let label = format!("Flattening {}", lifted.name);
        self.spawn_with_workspace(&label, None, move |ws| {
            let name = lifted.name.clone();
            ws.add_flattened(lifted)?;
            Ok(format!(
                "Flattened \u{201c}{name}\u{201d}. The original layers are hidden."
            ))
        });
        Ok(())
    }

    /// Writes what `layers` (shown or not) lay over the others into `dir`: a picture for each
    /// channel, their coverage as its opacity, and the mask of a single layer. Waits for it.
    pub fn export_layers(
        &mut self,
        layers: &[LayerId],
        dir: &Path,
    ) -> Result<Vec<PathBuf>, String> {
        let lifted = self.lift(layers, For::Files)?;
        let ws = self.ws.as_ref().ok_or("No project is open.")?;
        let set = &ws.project.texture_sets[ws.active_set].material;
        lifted.write(dir, &ws.export_name(), set)
    }

    /// Asks for a folder and writes `layers` there, in the background.
    pub fn export_layers_dialog(&mut self, layers: &[LayerId]) -> Result<(), String> {
        let folder = crate::dialog::FileDialog::new()
            .set_title("Export these layers")
            .pick_folder();
        let Some(dir) = folder else { return Ok(()) };
        let lifted = self.lift(layers, For::Files)?;
        let label = format!("Exporting {}", lifted.name);
        self.spawn_with_workspace(&label, None, move |ws| {
            let set = &ws.project.texture_sets[ws.active_set].material;
            let files = lifted.write(&dir, &ws.export_name(), set)?;
            Ok(format!(
                "{} files written to {}",
                files.len(),
                dir.display()
            ))
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(p: &Picture, k: usize) -> Vec<f32> {
        let c = usize::from(p.image.components);
        match &p.image.pixels {
            RawPixels::U8(d) => d[k * c..][..c].iter().map(|v| *v as f32 / 255.0).collect(),
            RawPixels::U16(d) => d[k * c..][..c]
                .iter()
                .map(|v| *v as f32 / 65535.0)
                .collect(),
        }
    }

    #[test]
    fn any_values_fit_a_picture_and_come_back() {
        let whole = [(
            None,
            DirtyRect {
                x0: 0,
                y0: 0,
                x1: 2,
                y1: 1,
            },
        )];
        let values = [
            Vec4::new(-0.3, 0.0, 0.0, 1.0),
            Vec4::new(0.7, 0.0, 0.0, 0.5),
        ];
        let p = pictures(Channel::Height, &values, 2, &whole, For::Layer);
        assert_eq!((p.len(), p[0].range), (1, (-0.3, 0.7)));
        for (k, v) in values.iter().enumerate() {
            let px = at(&p[0], k);
            let back = p[0].range.0 + px[0] * (p[0].range.1 - p[0].range.0);
            assert!((back - v.x).abs() < 1e-4 && (px[1] - v.w).abs() < 1e-4);
        }
        // Files have height around the middle, as exports do.
        let p = pictures(Channel::Height, &values, 2, &whole, For::Files);
        assert!((at(&p[0], 0)[0] - 0.2).abs() < 1e-4);
        assert_eq!(at(&p[0], 1)[0], 1.0, "as high as exports go");
        // Light brighter than white.
        let bright = [Vec4::new(4.0, 1.0, 0.0, 1.0), Vec4::ZERO];
        let p = pictures(Channel::Emissive, &bright, 2, &whole, For::Layer);
        assert_eq!(p[0].range, (0.0, 4.0));
        assert_eq!(at(&p[0], 1)[3], 0.0);
        // Nothing covered: no picture; and only of the tiles that are.
        assert!(pictures(Channel::Roughness, &[Vec4::ZERO; 2], 2, &whole, For::Layer).is_empty());
        let tiles = [
            (
                Some(1001),
                DirtyRect {
                    x0: 0,
                    y0: 0,
                    x1: 1,
                    y1: 1,
                },
            ),
            (
                Some(1002),
                DirtyRect {
                    x0: 1,
                    y0: 0,
                    x1: 2,
                    y1: 1,
                },
            ),
        ];
        let p = pictures(Channel::Roughness, &bright, 2, &tiles, For::Layer);
        assert_eq!(p.iter().map(|p| p.tile).collect::<Vec<_>>(), [Some(1001)]);
    }
}
