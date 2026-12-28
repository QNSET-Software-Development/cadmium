//! Pictures in fill layers and masks: what can be chosen, changing them, and making a whole
//! material of the image files a texture library ships it as.

use crate::files::ImageFile;
use crate::session::{Level, Session};
use crate::workspace::Workspace;
use cadmium_document::{Command, FillTextures, Layer, LayerContent, LayerId};
use cadmium_material::Channel;
use cadmium_mesh::udim;
use cadmium_painting::{
    BuiltinAlpha, ChannelValues, Component, ResourceId, SurfaceTexture, TexturePlacement,
    TextureProjection, TextureSource,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// How a fill's or mask's picture is placed when it is first given one: by three axes, a quarter
/// of the model wide, which looks right on any model.
pub fn first_placement() -> TexturePlacement {
    TexturePlacement::triplanar(0.25)
}

/// The pictures that can be chosen: the project's images, then the built-in textures that repeat.
pub fn sources(ws: &Workspace) -> Vec<(TextureSource, String)> {
    ws.image_resources()
        .map(|r| (TextureSource::Image(r.id), r.name.clone()))
        .chain(
            BuiltinAlpha::ALL
                .iter()
                .filter(|a| a.tiles())
                .map(|a| (TextureSource::Builtin(*a), a.label().to_owned())),
        )
        .collect()
}

/// `source` as `channel` first takes it: heights go both ways from the middle, and a grey texture
/// is a colour's shades.
pub fn texture_for(channel: Channel, source: TextureSource) -> SurfaceTexture {
    let mut t = SurfaceTexture::new(source);
    let grey = matches!(source, TextureSource::Builtin(_));
    match channel {
        Channel::Height => (t.low, t.high) = ([-0.5; 3], [0.5; 3]),
        Channel::BaseColor if grey => (t.low, t.high) = ([0.03; 3], [0.5; 3]),
        Channel::Roughness if grey => (t.low, t.high) = ([0.35; 3], [0.85; 3]),
        _ => {}
    }
    t
}

/// Whose picture is meant: the selected fill layer's, or its mask's (the selected effect).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PictureOf {
    Fill,
    Mask,
}

/// What an image file of a material holds, by its name.
type Found = Vec<(Channel, SurfaceTexture)>;

/// The channels the image called `stem` (a file's name without its extension) holds, by the
/// names texture libraries and Painter's exports use; empty when the name says nothing.
pub fn channels_of(stem: &str, source: TextureSource) -> Found {
    let words = words(stem);
    // Words that say what the picture is, at the end of the name but for its size.
    let last: Vec<&str> = words
        .iter()
        .map(String::as_str)
        .filter(|w| {
            let digits = w.trim_end_matches('k');
            digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit())
        })
        .collect();
    let plain = |channel| vec![(channel, texture_for(channel, source))];
    let part = |channel, component| {
        (
            channel,
            SurfaceTexture {
                component,
                ..SurfaceTexture::new(source)
            },
        )
    };
    let inverted = |mut t: (Channel, SurfaceTexture)| {
        (t.1.low, t.1.high) = ([1.0; 3], [0.0; 3]);
        t
    };
    let flipped = |mut t: SurfaceTexture| {
        t.high = [1.0, -1.0, 1.0];
        vec![(Channel::Normal, t)]
    };
    let normal = SurfaceTexture::new(source);
    use Component::{Alpha, Blue, Green, Red};
    // From the end, the longest run of words first: "Base_Color" before "Color".
    for skip in 0..last.len().min(3) {
        let end = last.len() - skip;
        for run in (1..=3.min(end)).rev() {
            let name = last[end - run..end].concat();
            let found = match name.as_str() {
                "basecolor" | "basecolour" | "albedo" | "diffuse" | "diff" | "color" | "colour"
                | "col" | "albedotransparency" | "basemap" | "bc" => plain(Channel::BaseColor),
                "roughness" | "rough" | "rgh" => plain(Channel::Roughness),
                "gloss" | "glossiness" | "smoothness" => {
                    vec![inverted(part(Channel::Roughness, Component::Color))]
                }
                "metallic" | "metalness" | "metal" | "mtl" => plain(Channel::Metallic),
                "normaldx" | "normaldirectx" | "nordx" | "nrmdx" | "directx" => flipped(normal),
                "normal" | "normals" | "normalgl" | "normalopengl" | "norgl" | "nor" | "nrm"
                | "norm" | "opengl" => vec![(Channel::Normal, normal)],
                "height" | "displacement" | "disp" | "bump" => plain(Channel::Height),
                "ao" | "ambientocclusion" | "occlusion" | "mixedao" => {
                    plain(Channel::AmbientOcclusion)
                }
                "opacity" | "alpha" | "transparency" => plain(Channel::Opacity),
                "emissive" | "emission" | "emit" => plain(Channel::Emissive),
                "orm" | "arm" | "occlusionroughnessmetallic" => vec![
                    part(Channel::AmbientOcclusion, Red),
                    part(Channel::Roughness, Green),
                    part(Channel::Metallic, Blue),
                ],
                "rma" => vec![
                    part(Channel::Roughness, Red),
                    part(Channel::Metallic, Green),
                    part(Channel::AmbientOcclusion, Blue),
                ],
                "metallicroughness" => vec![
                    part(Channel::Roughness, Green),
                    part(Channel::Metallic, Blue),
                ],
                "metallicsmoothness" => vec![
                    part(Channel::Metallic, Red),
                    inverted(part(Channel::Roughness, Alpha)),
                ],
                _ => continue,
            };
            return found;
        }
    }
    Vec::new()
}

/// A name's words, in small letters: split where it has signs and where small letters are
/// followed by a capital.
pub(crate) fn words(name: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut open = false;
    let mut small = false;
    for c in name.chars() {
        if !c.is_alphanumeric() {
            open = false;
            continue;
        }
        if !open || (small && c.is_uppercase()) {
            out.push(String::new());
            open = true;
        }
        small = c.is_lowercase();
        if let Some(w) = out.last_mut() {
            w.extend(c.to_lowercase());
        }
    }
    out
}

/// What the files of a material are called together: the start their names share.
fn shared_name(stems: &[&str]) -> String {
    let Some(first) = stems.first() else {
        return "Material".into();
    };
    let mut end = first.len();
    for s in &stems[1..] {
        end = first
            .char_indices()
            .zip(s.chars())
            .take_while(|((_, a), b)| a == b)
            .map(|((i, a), _)| i + a.len_utf8())
            .last()
            .unwrap_or(0)
            .min(end);
    }
    let name = first[..end]
        .trim_end_matches(|c: char| !c.is_alphanumeric())
        .replace('_', " ");
    if name.trim().is_empty() {
        "Material".into()
    } else {
        name.trim().to_owned()
    }
}

/// A material made of image files: what [`Workspace::add_material_of`] adds.
#[derive(Debug)]
pub struct ImportedMaterial {
    pub layer: LayerId,
    pub name: String,
    pub channels: Vec<Channel>,
    /// Files whose names say nothing about what they hold.
    pub unknown: Vec<String>,
}

/// The channels beyond the usual ones that `layer`, and what is in it, gives values; and all those
/// that the graphs in it (found by `graph`) give.
pub(crate) fn channels_beyond<'a>(
    layer: &Layer,
    graph: &dyn Fn(cadmium_graph::GraphId) -> Option<&'a cadmium_graph::Graph>,
) -> std::collections::BTreeSet<Channel> {
    let mut all = std::collections::BTreeSet::new();
    match &layer.content {
        LayerContent::Fill { values, textures } => {
            all.extend(values.keys().copied());
            all.extend(textures.iter().flat_map(|t| t.channels.keys().copied()));
        }
        LayerContent::Group { children } => {
            children
                .iter()
                .for_each(|l| all.extend(channels_beyond(l, graph)));
        }
        _ => {}
    }
    all.retain(|c| !c.is_standard());
    if let LayerContent::Fill {
        textures: Some(t), ..
    } = &layer.content
        && let Some(g) = t.graph.as_ref().and_then(|g| graph(g.graph))
    {
        all.extend(g.outputs().flatten());
    }
    all
}

impl Workspace {
    /// The pictures of fill layer `layer` of the active Texture Set.
    fn fill_of(&self, layer: LayerId) -> Option<(ChannelValues, Option<Box<FillTextures>>)> {
        match &self.project.texture_sets[self.active_set]
            .layer(layer)?
            .content
        {
            LayerContent::Fill { values, textures } => Some((values.clone(), textures.clone())),
            _ => None,
        }
    }

    /// Changes the pictures of fill layer `layer` as the undo step `label` (with `merging`, part
    /// of the one before it when that was the same kind of edit).
    pub fn edit_fill_textures(
        &mut self,
        layer: LayerId,
        label: &str,
        merging: bool,
        edit: impl FnOnce(&mut FillTextures),
    ) -> Result<(), String> {
        let (values, textures) = self.fill_of(layer).ok_or("That is not a fill layer.")?;
        let before = textures.clone();
        let mut textures = textures.unwrap_or_else(|| {
            Box::new(FillTextures {
                placement: first_placement(),
                ..Default::default()
            })
        });
        edit(&mut textures);
        let textures = (!textures.is_empty()).then_some(textures);
        if textures == before {
            return Ok(());
        }
        let command = Command::SetLayerContent {
            set: self.project.texture_sets[self.active_set].id,
            layer,
            content: LayerContent::Fill { values, textures },
        };
        if merging {
            self.execute_merging(label, command)
        } else {
            self.execute(label, command)
        }
    }

    /// Makes `channel` of fill layer `layer` take `texture` (`None`: its plain value again).
    pub fn set_fill_texture(
        &mut self,
        layer: LayerId,
        channel: Channel,
        texture: Option<SurfaceTexture>,
    ) -> Result<(), String> {
        let label = format!("Fill {} image", channel.display_name().to_lowercase());
        self.edit_fill_textures(layer, &label, false, |t| match texture {
            Some(texture) => {
                t.channels.insert(channel, texture);
            }
            None => {
                t.channels.remove(&channel);
            }
        })
    }

    /// Gives the active Texture Set the channels that `layer` needs beyond the usual ones (its
    /// graphs being the project's, or put there by `before`).
    pub(crate) fn channels_for(&self, layer: &Layer, before: &[Command]) -> Option<Command> {
        let graph = |id| {
            let new = before.iter().find_map(|c| match c {
                Command::SetGraph(g) if g.id == id => Some(&**g),
                _ => None,
            });
            new.or_else(|| self.project.graph(id))
        };
        self.channels_with(channels_beyond(layer, &graph).into_iter())
    }

    /// Gives the active Texture Set the channels `wanted` besides those it has.
    pub(crate) fn channels_with(&self, wanted: impl Iterator<Item = Channel>) -> Option<Command> {
        let set = &self.project.texture_sets[self.active_set];
        let mut channels = set.channels.clone();
        channels.extend(wanted);
        let channels: Vec<Channel> = Channel::ALL
            .into_iter()
            .filter(|c| channels.contains(c))
            .collect();
        (channels.len() != set.channels.len()).then_some(Command::SetChannels {
            set: set.id,
            channels,
        })
    }

    /// The pictures `files` are, each for the channels its name says it holds ([`channels_of`]; a
    /// file by itself that says nothing is a colour), laid by `placement`. What puts the images in
    /// the project goes into `add`.
    fn pictures_of(
        &self,
        files: Vec<ImageFile>,
        single: bool,
        placement: TexturePlacement,
        add: &mut Vec<Command>,
        names: &mut Names,
    ) -> Result<FillTextures, String> {
        let mut textures = FillTextures {
            placement,
            ..Default::default()
        };
        for file in files {
            let (stem, _) = tile_in(&file.name);
            let stem = stem.to_owned();
            // (Which image it is shows when it is known what it is for.)
            let source = TextureSource::Image(ResourceId(0));
            let mut found = channels_of(&stem, source);
            // (A picture by itself is a colour unless its name says otherwise; "metal" says what
            // it is of.)
            let says = |w: &str| words(&stem).last().is_some_and(|l| l == w);
            if single && (found.is_empty() || says("metal")) {
                found = vec![(Channel::BaseColor, SurfaceTexture::new(source))];
            }
            // (A second picture for a channel, a normal map for the other convention say, is
            // left out.)
            found.retain(|(c, _)| !textures.channels.contains_key(c));
            if found.is_empty() {
                names.unknown.push(file.name);
                continue;
            }
            let read_as = crate::files::read_as_for(found.first().map(|(c, _)| *c));
            let (id, command) = self.image_command(file, read_as, add)?;
            if let Some(command) = command.filter(|_| names.added.insert(id)) {
                add.push(command);
            }
            for (_, texture) in &mut found {
                texture.source = TextureSource::Image(id);
            }
            textures.channels.extend(found);
            names.used.push(stem);
        }
        Ok(textures)
    }

    /// Adds a fill layer whose channels take the images of `files`, each by what its name says it
    /// holds (a single file that says nothing is a colour), placed by `placement`: one undo step,
    /// with the images and with the channels the Texture Set needs for them.
    ///
    /// Files that are for a UDIM tile (`Wall_Color.1002.png`) become a fill on that tile, which they
    /// cover, together in a group.
    pub fn add_material_of(
        &mut self,
        files: impl IntoIterator<Item = impl Into<ImageFile>>,
        name: Option<&str>,
        placement: TexturePlacement,
    ) -> Result<ImportedMaterial, String> {
        let files: Vec<ImageFile> = files.into_iter().map(Into::into).collect();
        let tiles = self
            .udim_layout(self.active_set)
            .map_or_else(|| vec![udim::FIRST_TILE], |l| l.tiles.clone());
        let mut names = Names::default();
        let mut by_tile: BTreeMap<Option<u32>, Vec<ImageFile>> = BTreeMap::new();
        for file in files {
            match tile_in(&file.name).1 {
                Some(t) if !tiles.contains(&t) => names.unknown.push(file.name),
                tile => by_tile.entry(tile).or_default().push(file),
            }
        }
        let resolution = self.project.texture_sets[self.active_set].resolution;
        let mut commands = Vec::new();
        let mut parts: Vec<(Option<u32>, FillTextures)> = Vec::new();
        for (tile, files) in by_tile {
            let single = files.len() == 1;
            let placement = match tile {
                // (Over all of its tile, whatever its shape.)
                Some(_) => TexturePlacement {
                    stretch: cadmium_image_io::image_size(&files[0].bytes).map_or(1.0, |size| {
                        cadmium_painting::covering_stretch(resolution, size)
                    }),
                    ..Default::default()
                },
                None => placement,
            };
            let textures = self.pictures_of(files, single, placement, &mut commands, &mut names)?;
            if !textures.channels.is_empty() {
                parts.push((tile, textures));
            }
        }
        if parts.is_empty() {
            return Err(format!(
                "No map type (Color, Roughness, Normal\u{2026}) in the file names, or their UDIM tiles are missing: {}.",
                names.unknown.join(", ")
            ));
        }
        let channels: std::collections::BTreeSet<Channel> = parts
            .iter()
            .flat_map(|(_, t)| t.channels.keys().copied())
            .collect();
        let channels: Vec<Channel> = channels.into_iter().collect();
        let name = match name.map(str::trim).filter(|n| !n.is_empty()) {
            Some(n) => n.to_owned(),
            None => shared_name(&names.used.iter().map(String::as_str).collect::<Vec<_>>()),
        };
        commands.extend(self.channels_with(channels.iter().copied()));
        let several = parts.len() > 1;
        let on_tiles = self.udim_layout(self.active_set).is_some();
        let mut layers = Vec::new();
        for (tile, textures) in parts {
            let id = self.new_id();
            let title = match tile {
                Some(t) if several => t.to_string(),
                _ => name.clone(),
            };
            let mut layer = Layer::fill(id, &title, ChannelValues::new());
            layer.content = LayerContent::Fill {
                values: ChannelValues::new(),
                textures: Some(Box::new(textures)),
            };
            if let Some(tile) = tile.filter(|_| on_tiles) {
                layer.parts = Some(cadmium_document::LayerParts {
                    only: true,
                    tiles: [tile].into(),
                    ..Default::default()
                });
            }
            layers.push(layer);
        }
        let layer = if several {
            let id = self.new_id();
            Layer::group(id, &name, layers)
        } else {
            layers.remove(0)
        };
        let id = layer.id;
        let (parent, index) = self.place_above_active();
        commands.push(Command::InsertLayer {
            set: self.project.texture_sets[self.active_set].id,
            parent,
            index,
            layer,
        });
        self.execute(&format!("Import material {name}"), Command::Batch(commands))?;
        self.active_layer = Some(id);
        self.active_effect = None;
        Ok(ImportedMaterial {
            layer: id,
            name,
            channels,
            unknown: names.unknown,
        })
    }
}

/// What became of the files of a material.
#[derive(Debug, Default)]
struct Names {
    used: Vec<String>,
    unknown: Vec<String>,
    added: std::collections::HashSet<ResourceId>,
}

/// The name of a file without the UDIM tile it is for, and that tile: `Wall_Color.1002`.
pub(crate) fn tile_in(stem: &str) -> (&str, Option<u32>) {
    let cut = stem.len().saturating_sub(5);
    let number = stem
        .get(cut..)
        .filter(|_| cut > 0)
        .and_then(|n| n.strip_prefix(['.', '_', '-']))
        .filter(|n| n.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|n| n.parse::<u32>().ok())
        .filter(|t| (udim::FIRST_TILE..udim::FIRST_TILE + 1000).contains(t));
    match number {
        Some(t) => (&stem[..cut], Some(t)),
        None => (stem, None),
    }
}

/// The files that belong with `paths`: when one of a UDIM set was chosen, those for the other tiles
/// beside it.
pub(crate) fn with_other_tiles(paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    for path in paths {
        let name = stem(path);
        let (base, tile) = tile_in(&name);
        let mut found = vec![path.clone()];
        if tile.is_some() {
            let beside = path.parent().and_then(|p| std::fs::read_dir(p).ok());
            found.extend(
                beside
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        let other = stem(p);
                        let (b, t) = tile_in(&other);
                        t.is_some() && b == base && p.extension() == path.extension()
                    }),
            );
        }
        found.retain(|p| !out.contains(p));
        found.sort();
        found.dedup();
        out.extend(found);
    }
    out
}

impl Session {
    /// Asks for the image files of a material and adds it as a fill layer.
    pub fn import_material_dialog(&mut self) {
        if self.ws.is_none() {
            return;
        }
        let picked = crate::dialog::FileDialog::new()
            .set_title("Import a material: choose its image files")
            .add_filter("Images", &crate::session::IMAGE_EXTENSIONS)
            .pick_files();
        if let Some(files) = picked {
            self.import_material_files(&files);
        }
    }

    /// Adds the material whose image files these are (see [`Workspace::add_material_of`]).
    pub fn import_material_files(&mut self, paths: &[PathBuf]) {
        let mut files = Vec::new();
        for path in &with_other_tiles(paths) {
            match ImageFile::read(path) {
                Ok(file) => files.push(file),
                Err(e) => {
                    self.notify(Level::Error, e);
                    return;
                }
            }
        }
        let Some(ws) = &mut self.ws else { return };
        match ws.add_material_of(files, None, first_placement()) {
            Ok(m) => {
                let names: Vec<&str> = m.channels.iter().map(|c| c.display_name()).collect();
                self.notify(
                    Level::Success,
                    format!(
                        "Imported \u{201c}{}\u{201d}: {}",
                        m.name,
                        names.join(", ").to_lowercase()
                    ),
                );
                if !m.unknown.is_empty() {
                    self.notify(
                        Level::Warn,
                        format!(
                            "Skipped (not needed or not recognized): {}.",
                            m.unknown.join(", ")
                        ),
                    );
                }
            }
            Err(e) => self.notify(Level::Error, e),
        }
    }

    /// The selected layer's picture that has handles in the 3D view: the mask's, when a picture
    /// of the mask is selected, or the fill's.
    pub fn selected_picture(&self) -> Option<PictureOf> {
        let ws = self.ws.as_ref()?;
        let of = match ws.active_effect {
            Some(_) => PictureOf::Mask,
            None => PictureOf::Fill,
        };
        self.placement(of).map(|_| of)
    }

    /// Where the pictures of the selected fill layer, or the selected picture of its mask, lie.
    pub fn placement(&self, of: PictureOf) -> Option<TexturePlacement> {
        self.laid(of).map(|(placement, _)| placement)
    }

    /// Changes that placement as the undo step `label` (`merging`: while something is dragged).
    pub fn edit_placement(
        &mut self,
        of: PictureOf,
        label: &str,
        merging: bool,
        edit: impl FnOnce(&mut TexturePlacement),
    ) {
        self.edit_laid(of, label, merging, |(placement, _), _| {
            let before = *placement;
            edit(placement);
            // Sized by hand, it is as large in reality as that makes it; laid in another way, a
            // size means something else.
            if placement.projection != before.projection {
                placement.real = None;
            } else if before.size > 0.0 && placement.size != before.size && placement.real.is_some()
            {
                placement.real = before.real.map(|r| r * placement.size / before.size);
            }
        });
    }

    /// How many metres a picture with the projection `projection` and a size of one is wide on the
    /// active Texture Set (`None`: that cannot be said, or not yet).
    pub fn picture_unit(&self, projection: TextureProjection) -> Option<f64> {
        let ws = self.ws.as_ref()?;
        if projection == TextureProjection::Uv {
            // (By the layout's measures, taken once, not by every triangle each time.)
            let info = self.layout_info()?;
            let stats = info.stats.get(&ws.evaluators[ws.active_set].material())?;
            let density = f64::from(stats.density);
            return (density > 0.0).then(|| ws.project.unit / density);
        }
        ws.picture_scale(ws.active_set, projection, &ws.surface, ws.project.unit)
    }

    /// Makes a repeat of that picture `metres` wide in reality, here and on any model it comes to
    /// (`None`: it is as large as the model makes it again, starting from what it is now).
    pub fn set_real_width(&mut self, of: PictureOf, metres: Option<f64>) {
        let Some(ws) = &self.ws else { return };
        let (set, unit) = (ws.active_set, ws.project.unit);
        let surface = ws.surface.clone();
        let one =
            |s: &Self, p: TextureProjection| s.ws.as_ref()?.picture_scale(set, p, &surface, unit);
        let scales = TextureProjection::ALL.map(|p| (p, one(self, p)));
        self.edit_laid(of, "Real size", false, |(p, _), _| {
            let one = scales.iter().find(|(k, _)| *k == p.projection);
            match (metres, one.and_then(|(_, one)| *one)) {
                (Some(m), Some(one)) => {
                    let (lo, hi) = cadmium_painting::TEXTURE_SIZE;
                    let size = (m / one) as f32;
                    p.size = size.clamp(lo, hi);
                    let m = if p.size == size {
                        m
                    } else {
                        f64::from(p.size) * one
                    };
                    p.real = Some(m as f32);
                }
                _ => p.real = None,
            }
        });
    }

    /// Lays the picture flat as the 3D view sees the model now: its middle and size are
    /// the view's.
    pub fn place_picture_from_view(&mut self, of: PictureOf) {
        let Some((position, orientation, height)) = self.view_onto_model() else {
            return;
        };
        let Some(ws) = &self.ws else { return };
        let (lo, hi) = ws.surface.bounds();
        let size = (hi - lo).length().max(1e-6);
        let center = (position - (lo + hi) * 0.5) / size;
        self.edit_placement(of, "Project image from view", false, |p| {
            p.center = center.to_array();
            p.set_turn(orientation);
            if p.projection == TextureProjection::Warp {
                // (Its grid is laid anew there, as large as it is.)
                return;
            }
            p.projection = TextureProjection::Planar;
            p.size = (0.5 * height / size).clamp(
                cadmium_painting::TEXTURE_SIZE.0,
                cadmium_painting::TEXTURE_SIZE.1,
            );
            p.rotation_deg = 0.0;
            p.offset = [0.0; 2];
            if p.max_angle_deg >= 180.0 {
                p.max_angle_deg = 85.0;
            }
        });
    }
}

pub(crate) fn stem(path: &Path) -> String {
    path.file_stem()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Image".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: TextureSource = TextureSource::Image(ResourceId(1));

    #[test]
    fn file_names_say_what_a_picture_holds() {
        use Channel::*;
        for (name, want) in [
            ("Bricks076_1K_Color", vec![BaseColor]),
            ("Bricks076_1K_NormalGL", vec![Normal]),
            ("Bricks076_1K-JPG_Displacement", vec![Height]),
            ("Bricks076_1K-JPG_AmbientOcclusion", vec![AmbientOcclusion]),
            ("rusty_metal_02_diff_4k", vec![BaseColor]),
            ("rusty_metal_02_nor_gl_4k", vec![Normal]),
            (
                "rusty_metal_02_arm_4k",
                vec![AmbientOcclusion, Roughness, Metallic],
            ),
            ("crate_Body_BaseColor", vec![BaseColor]),
            ("crate_Body_Base_Color.1001", vec![BaseColor]),
            (
                "crate_Body_OcclusionRoughnessMetallic",
                vec![AmbientOcclusion, Roughness, Metallic],
            ),
            ("wood-metalness", vec![Metallic]),
            ("lamp emissive", vec![Emissive]),
            ("holiday photo", vec![]),
            ("2048", vec![]),
        ] {
            let got: Vec<Channel> = channels_of(name, SOURCE).iter().map(|(c, _)| *c).collect();
            assert_eq!(got, want, "{name}");
        }
        let one = |name: &str| channels_of(name, SOURCE)[0].1;
        assert_eq!(one("a_NormalDX").high, [1.0, -1.0, 1.0]);
        assert_eq!(one("a_nor_dx_2k").high, [1.0, -1.0, 1.0]);
        assert_eq!(one("a_normal").high, [1.0; 3]);
        assert_eq!(
            (one("a_gloss").low, one("a_gloss").high),
            ([1.0; 3], [0.0; 3])
        );
        assert_eq!(one("a_orm").component, Component::Red);
        assert_eq!(channels_of("a_orm", SOURCE)[2].1.component, Component::Blue);
        assert_eq!(one("a_height").low, [-0.5; 3]);
        assert_eq!(
            shared_name(&["Old_Bricks_Color", "Old_Bricks_Normal"]),
            "Old Bricks"
        );
        assert_eq!(shared_name(&["color", "normal"]), "Material");
        assert_eq!(shared_name(&["Tiles"]), "Tiles");
    }

    fn png(rgba: [u8; 4], deep: bool) -> Vec<u8> {
        use cadmium_image_io::{RawImage, RawPixels, encode_png_raw};
        let pixels = if deep {
            RawPixels::U16((0..16u16).map(|i| 32768 + i).collect())
        } else {
            RawPixels::U8(rgba.repeat(16))
        };
        encode_png_raw(&RawImage {
            width: 4,
            height: 4,
            components: if deep { 1 } else { 4 },
            pixels,
        })
        .expect("a PNG")
    }

    #[test]
    fn a_material_is_made_of_its_files_in_one_step() {
        let mut ws = Workspace::new_project("fixture:cube", 64).expect("workspace");
        let layers = ws.project.texture_sets[0].layers.len();
        let files = vec![
            ("Gold_Color".to_owned(), png([255, 200, 90, 255], false)),
            ("Gold_Metalness".to_owned(), png([255; 4], false)),
            ("Gold_Roughness".to_owned(), png([64, 64, 64, 255], false)),
            ("Gold_AO".to_owned(), png([200, 200, 200, 255], false)),
            ("Gold_Height".to_owned(), png([0; 4], true)),
            ("Gold_preview".to_owned(), png([1, 2, 3, 255], false)),
        ];
        let m = ws
            .add_material_of(files.clone(), None, first_placement())
            .expect("a material");
        assert_eq!((m.name.as_str(), m.unknown.len()), ("Gold", 1));
        assert_eq!(m.channels.len(), 5);
        let set = &ws.project.texture_sets[0];
        assert_eq!(set.layers.len(), layers + 1);
        assert_eq!(ws.active_layer, Some(m.layer));
        // The Texture Set got the channel it did not have, and the images are in the project.
        assert!(set.channels.contains(&Channel::AmbientOcclusion));
        assert_eq!(ws.project.resources.len(), 5);
        let at = |ws: &Workspace, c: Channel| {
            let set = &ws.project.texture_sets[0];
            ws.evaluators[0].composite(set, c)[20 * 64 + 10]
        };
        assert_eq!(at(&ws, Channel::Metallic).x, 1.0);
        assert!((at(&ws, Channel::Roughness).x - 64.0 / 255.0).abs() < 1e-3);
        // A 16-bit height keeps the steps 8 bits would lose (here 1/65535 apart).
        let h = at(&ws, Channel::Height).x;
        assert!(h.abs() < 4e-4 && h != 0.0, "{h}");
        assert!(ws.project.validate().is_ok());
        // An image in use cannot be removed; the whole import is one step.
        let used = ws.project.resources[0].id;
        assert!(ws.remove_image(used).is_err());
        assert_eq!(ws.undo().as_deref(), Some("Import material Gold"));
        assert!(ws.project.resources.is_empty());
        assert_eq!(ws.project.texture_sets[0].layers.len(), layers);
        ws.redo();
        assert_eq!(at(&ws, Channel::Metallic).x, 1.0);
        // The same files again use the same images.
        ws.add_material_of(files, None, first_placement())
            .expect("again");
        assert_eq!(ws.project.resources.len(), 5);
        // Files that say nothing are refused together, and a single one is a colour.
        let odd = |n: &str| (n.to_owned(), png([9, 9, 9, 255], false));
        assert!(
            ws.add_material_of(vec![odd("x"), odd("y")], None, first_placement())
                .is_err()
        );
        let m = ws
            .add_material_of(vec![odd("x")], None, first_placement())
            .expect("a colour");
        assert_eq!(m.channels, [Channel::BaseColor]);
    }

    #[test]
    fn a_fills_pictures_are_changed_saved_and_undone() {
        let mut ws = Workspace::new_project("fixture:cube", 64).expect("workspace");
        ws.add_layer(true).expect("a fill");
        let layer = ws.active_layer.expect("selected");
        let paper = TextureSource::Builtin(BuiltinAlpha::Canvas);
        ws.set_fill_texture(
            layer,
            Channel::Roughness,
            Some(texture_for(Channel::Roughness, paper)),
        )
        .expect("a picture");
        let shown = |ws: &Workspace| {
            ws.evaluators[0].composite(&ws.project.texture_sets[0], Channel::Roughness)
        };
        let first = shown(&ws);
        let spread = first.iter().map(|v| v.x).fold(0.0, f32::max)
            - first.iter().map(|v| v.x).fold(1.0, f32::min);
        assert!(spread > 0.05, "{spread}");
        ws.edit_fill_textures(layer, "Picture size", true, |t| t.placement.size = 0.5)
            .expect("larger");
        ws.edit_fill_textures(layer, "Picture size", true, |t| t.placement.size = 0.6)
            .expect("larger still");
        assert_ne!(shown(&ws), first);
        // Saved and opened, it is the same.
        let dir = tempfile::tempdir().expect("dir");
        let file = dir.path().join("fill.cdproj");
        ws.save(Some(&file)).expect("saves");
        let (again, _) = Workspace::open_project(&file).expect("opens");
        assert_eq!(shown(&again), shown(&ws));
        // Dragging was one step; without pictures the fill is as it was before it had any.
        ws.undo();
        assert_eq!(shown(&ws), first);
        ws.set_fill_texture(layer, Channel::Roughness, None)
            .expect("none");
        let LayerContent::Fill { textures, .. } = &ws.project.texture_sets[0]
            .layer(layer)
            .expect("there")
            .content
        else {
            panic!("a fill");
        };
        assert!(textures.is_none());
        // Values out of range are refused.
        let bad = ws.edit_fill_textures(layer, "x", false, |t| {
            t.channels
                .insert(Channel::Height, SurfaceTexture::new(SOURCE));
        });
        assert!(bad.is_err(), "its image is not in the project");
        let bad = ws.edit_fill_textures(layer, "x", false, |t| {
            t.channels
                .insert(Channel::Height, SurfaceTexture::new(paper));
            t.placement.size = -1.0;
        });
        assert!(bad.is_err());
    }
}
