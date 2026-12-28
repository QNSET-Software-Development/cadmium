//! Decals: pictures, logos (SVG files) and text put on the model as fill layers that are only where
//! their picture is; and the grid a picture can be stretched over ([`WarpGrid`]).
//!
//! Text is an image like any other to the project, an SVG file that remembers what it was made of
//! ([`TextSpec`]): changing it makes another image, which takes the place of the one before.

use crate::files::ImageFile;
use crate::pictures::PictureOf;
use crate::session::{Level, Session};
use crate::workspace::{Hit, Workspace};
use cadmium_document::ReadAs;
use cadmium_document::{
    Command, FillTextures, Layer, LayerContent, LayerId, LayerProps, MaskEffectKind, Resource,
    ResourceKind, StrokeTarget,
};
use cadmium_image_io::TextSpec;
use cadmium_image_io::vector::{is_svg, text_to_shapes};
use cadmium_material::Channel;
use cadmium_painting::{
    ChannelValues, Component, Ground, MipKey, PathShape, Repeat, ResourceId, SurfaceTexture,
    TexelFormat, TexturePlacement, TextureProjection, TextureSource, WarpFit, WarpGrid,
};
use glam::{Mat3, Quat, Vec3};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// The columns and rows a grid begins with, along its longer side.
const FIRST_CELLS: u32 = 4;

/// The bytes of an image file as the project keeps them: text in an SVG file becomes shapes, so that
/// it looks the same where its fonts are not.
pub fn whole_image(bytes: Vec<u8>) -> Result<Vec<u8>, String> {
    if is_svg(&bytes)
        && TextSpec::of(&bytes).is_none()
        && let Some(shapes) = text_to_shapes(&bytes)?
    {
        return Ok(shapes);
    }
    Ok(bytes)
}

/// What a text in the project was made of (asked for every frame: remembered).
pub fn text_of(resource: &Resource) -> Option<TextSpec> {
    static KNOWN: OnceLock<Mutex<HashMap<ResourceId, Option<TextSpec>>>> = OnceLock::new();
    let mut known = KNOWN
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if known.len() > 512 {
        known.clear();
    }
    known
        .entry(resource.id)
        .or_insert_with(|| TextSpec::of(&resource.data))
        .clone()
}

/// The image with text layer `layer` of `set` uses, and what it was made of.
pub fn text_in(
    project: &cadmium_document::Project,
    set: &cadmium_document::TextureSet,
    layer: LayerId,
) -> Option<(ResourceId, TextSpec)> {
    set.layer(layer)?
        .texture_images()
        .into_iter()
        .find_map(|id| Some((id, text_of(project.resource(id)?)?)))
}

/// Where a text is used that is being changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextIn {
    /// A layer's pictures (its fill's, and its mask's).
    Layer(LayerId),
    /// The ribbon of a path (its stroke's number in the current paint target).
    Path(usize),
}

/// The placement of a picture `width` (world units) wide that lies on the surface at `at`, which
/// faces `normal`, with its top towards `up`.
pub fn on_surface(
    ground: &Ground<'_>,
    at: Vec3,
    normal: Vec3,
    up: Vec3,
    width: f32,
) -> TexturePlacement {
    let size = (width / ground.size()).clamp(
        cadmium_painting::TEXTURE_SIZE.0,
        cadmium_painting::TEXTURE_SIZE.1,
    );
    let mut p = TexturePlacement {
        projection: TextureProjection::Planar,
        repeat: Repeat::Once,
        size,
        center: ((at - ground.middle()) / ground.size()).to_array(),
        max_angle_deg: 80.0,
        depth: size,
        ..Default::default()
    };
    p.set_turn(upright(normal, up));
    p
}

/// The turn that looks along `normal` at something with its top towards `up`.
fn upright(normal: Vec3, up: Vec3) -> Quat {
    let z = normal.normalize_or(Vec3::Z);
    let y = (up - z * up.dot(z))
        .try_normalize()
        .unwrap_or_else(|| z.any_orthonormal_vector());
    Quat::from_mat3(&Mat3::from_cols(y.cross(z), y, z)).normalize()
}

/// The picture of these a grid takes its proportions from.
pub fn main_picture(t: &FillTextures) -> Option<TextureSource> {
    t.shape
        .or_else(|| t.channels.get(&Channel::BaseColor).copied())
        .or_else(|| t.channels.values().next().copied())
        .map(|t| t.source)
}

impl Workspace {
    /// The model, for grids to be laid on.
    pub fn ground(&self) -> Ground<'_> {
        Ground::new(&self.surface, &self.bvh)
    }

    /// Which way the surface faces about `at` on average, as far as `radius` around it: what a decal
    /// that large looks along. (Over a crease or a rivet it does not take the way of one side.)
    pub(crate) fn facing(&self, at: Vec3, normal: Vec3, radius: f32) -> Vec3 {
        let (u, v) = normal.any_orthonormal_pair();
        let mut sum = normal;
        for k in 0..12 {
            let angle = k as f32 / 12.0 * std::f32::consts::TAU;
            let r = radius * if k % 2 == 0 { 0.8 } else { 0.45 };
            let from = at + (u * angle.cos() + v * angle.sin()) * r + normal * radius;
            if let Some(hit) = self.pick(from, -normal)
                && hit.position.distance(at) < 2.0 * radius
                && hit.normal.dot(normal) > 0.0
            {
                sum += hit.normal;
            }
        }
        sum.normalize_or(normal)
    }

    /// Height of the selected picture for its width (the one its frame goes by).
    pub fn picture_height(&self, of: PictureOf) -> f32 {
        let picture = || {
            let l = self.project.texture_sets[self.active_set].layer(self.active_layer?)?;
            match of {
                PictureOf::Fill => match &l.content {
                    LayerContent::Fill {
                        textures: Some(t), ..
                    } => main_picture(t),
                    _ => None,
                },
                PictureOf::Mask => match &l.mask.as_ref()?.effect(self.active_effect?)?.kind {
                    MaskEffectKind::Texture { texture, .. } => Some(texture.source),
                    _ => None,
                },
            }
        };
        self.proportion(picture())
    }

    /// Height of `picture` for its width.
    pub fn proportion(&self, picture: Option<TextureSource>) -> f32 {
        picture
            .and_then(|p| p.size(self.images()))
            .map_or(1.0, |(w, h)| h as f32 / w as f32)
    }

    /// The image `file` is in the project, or the command that puts it there, besides the commands
    /// `pending`.
    pub(crate) fn image_command(
        &self,
        file: ImageFile,
        read_as: ReadAs,
        pending: &[Command],
    ) -> Result<(ResourceId, Option<Command>), String> {
        let name = file.name.clone();
        let resource = file.resource(ResourceKind::Image, read_as)?;
        let pending = pending.iter().filter_map(|c| match c {
            Command::AddResource { resource } => Some(resource),
            _ => None,
        });
        let there = self.project.resources.iter().chain(pending);
        let resource = crate::files::of_its_own(resource, there);
        let id = resource.id;
        match self.project.resource(id) {
            // (It was there without the file it is from.)
            Some(r) if r.kind == ResourceKind::Image => Ok((
                id,
                resource
                    .source
                    .filter(|_| r.source.is_none())
                    .map(|source| Command::SetResourceSource {
                        id,
                        source: Some(source),
                    }),
            )),
            Some(_) => Err(format!(
                "\u{201c}{name}\u{201d} is already imported as a brush alpha."
            )),
            None => {
                cadmium_image_io::image_size(&resource.data)
                    .map_err(|e| format!("\u{201c}{name}\u{201d} is not a usable image: {e}"))?;
                Ok((id, Some(Command::AddResource { resource })))
            }
        }
    }

    /// Adds a fill layer that is only where the image `bytes` is (by its alpha): `values` in the
    /// channels they name, and the image's own colours with `colors`. One undo step.
    pub fn add_decal(
        &mut self,
        file: ImageFile,
        (placement, warp): Laid,
        mut values: ChannelValues,
        colors: bool,
    ) -> Result<LayerId, String> {
        let name = file.name.clone();
        let (image, add) = self.image_command(file, ReadAs::Color, &[])?;
        let picture = SurfaceTexture::new(TextureSource::Image(image));
        let mut channels = std::collections::BTreeMap::new();
        if colors {
            values.remove(&Channel::BaseColor);
            channels.insert(Channel::BaseColor, picture);
        }
        let mut commands: Vec<Command> = add.into_iter().collect();
        let wanted = values.keys().chain(channels.keys()).copied();
        commands.extend(self.channels_with(wanted));
        let id = self.new_id();
        let mut layer = Layer::fill(id, &name, ChannelValues::new());
        layer.content = LayerContent::Fill {
            values,
            textures: Some(Box::new(FillTextures {
                channels,
                placement,
                shape: Some(SurfaceTexture {
                    component: Component::Alpha,
                    ..picture
                }),
                warp,
                graph: None,
            })),
        };
        let (parent, index) = self.place_above_active();
        commands.push(Command::InsertLayer {
            set: self.project.texture_sets[self.active_set].id,
            parent,
            index,
            layer,
        });
        self.execute(&format!("Decal {name}"), Command::Batch(commands))?;
        self.active_layer = Some(id);
        self.active_effect = None;
        Ok(id)
    }

    /// The image with text a layer uses, and what it was made of.
    pub fn layer_text(&self, layer: LayerId) -> Option<(ResourceId, TextSpec)> {
        text_in(
            &self.project,
            &self.project.texture_sets[self.active_set],
            layer,
        )
    }

    /// The text of the ribbon stroke `index` of the current paint target.
    pub fn path_text(&self, index: usize) -> Option<(ResourceId, TextSpec)> {
        let (_, _, strokes) = self.target_strokes()?;
        let PathShape::Ribbon { ribbon } = strokes.get(index)?.options.path.as_ref()?.shape else {
            return None;
        };
        let TextureSource::Image(id) = ribbon.picture else {
            return None;
        };
        Some((id, text_of(self.project.resource(id)?)?))
    }

    /// Makes the text used in `place` another one. The letters keep their size: a longer text is
    /// wider. Changes that follow each other are one undo step (until [`Workspace::seal`]).
    pub fn set_text(&mut self, place: TextIn, spec: &TextSpec) -> Result<(), String> {
        const LABEL: &str = "Edit text";
        // (What can go wrong with a text does so before anything is changed.)
        let bytes = spec.to_svg()?;
        self.end_stroke();
        if self.typing != Some(place) {
            self.seal();
            self.typing = Some(place);
        }
        if let Some(affected) = self
            .history
            .take_back(&mut self.project, LABEL)
            .map_err(|e| e.to_string())?
        {
            self.refresh(affected);
        }
        let old = match place {
            TextIn::Layer(l) => self.layer_text(l),
            TextIn::Path(k) => self.path_text(k),
        };
        let (old, was) = old.ok_or("There is no text to change.")?;
        let grown = {
            let width = |b: &[u8]| TextSpec::extent(b).map(|(w, h)| [w, h]);
            let before = self.project.resource(old).and_then(|r| width(&r.data));
            match (before, width(&bytes)) {
                (Some(a), Some(b)) => [b[0] / a[0].max(1e-6), b[1] / a[1].max(1e-6)],
                _ => [1.0; 2],
            }
        };
        let (new, add) = self.image_command((spec.title(), bytes).into(), ReadAs::Color, &[])?;
        if new == old {
            return Ok(());
        }
        let mut commands: Vec<Command> = add.into_iter().collect();
        let set = self.project.texture_sets[self.active_set].id;
        match place {
            TextIn::Layer(id) => {
                let layer = self.project.texture_sets[self.active_set]
                    .layer(id)
                    .ok_or("The layer is gone.")?;
                let mut changed = layer.clone();
                let size = self.project.texture_sets[self.active_set].resolution;
                exchange(
                    &mut changed,
                    (old, new),
                    &self.ground(),
                    grown,
                    size[0] == size[1],
                );
                // A layer called what its text says goes on being called so.
                if was.title() == layer.props.name && spec.title() != layer.props.name {
                    commands.push(Command::SetLayerProps {
                        set,
                        layer: id,
                        props: LayerProps {
                            name: spec.title(),
                            ..layer.props.clone()
                        },
                    });
                }
                if changed.content != layer.content {
                    commands.push(Command::SetLayerContent {
                        set,
                        layer: id,
                        content: changed.content,
                    });
                }
                if changed.mask != layer.mask {
                    commands.push(Command::SetLayerMask {
                        set,
                        layer: id,
                        mask: changed.mask,
                    });
                }
            }
            TextIn::Path(index) => {
                let (layer, target, strokes) = self.target_strokes().ok_or("The path is gone.")?;
                let mut stroke = strokes.get(index).ok_or("The path is gone.")?.clone();
                if let Some(path) = &mut stroke.options.path
                    && let PathShape::Ribbon { ribbon } = &mut path.shape
                {
                    ribbon.picture = TextureSource::Image(new);
                }
                commands.push(Command::ReplaceStroke {
                    set,
                    layer,
                    target,
                    index,
                    stroke: Some(stroke),
                });
            }
        }
        // The text before is no longer kept once nothing uses it.
        if !self.used_besides(old, place) {
            commands.push(Command::RemoveResource { id: old });
        }
        self.execute_merging(LABEL, Command::Batch(commands))
    }

    /// The picture a decal is, in `side` * `side` pixels (RGBA) over grey squares, and a number
    /// that changes with it; `None` for other layers.
    pub fn decal_picture(&self, layer: LayerId, side: u32) -> Option<(u64, Vec<u8>)> {
        use cadmium_material::color::linear_to_srgb;
        use std::hash::{Hash, Hasher};
        let layer = self.project.texture_sets[self.active_set].layer(layer)?;
        let LayerContent::Fill {
            values,
            textures: Some(t),
        } = &layer.content
        else {
            return None;
        };
        let shape = t.shape?;
        let color = t.channels.get(&Channel::BaseColor);
        let value = values.get(&Channel::BaseColor).copied();
        let mut key = std::collections::hash_map::DefaultHasher::new();
        (shape.source, shape.component, color.map(|c| c.source)).hash(&mut key);
        value.map(|v| v.map(f32::to_bits)).hash(&mut key);
        let (w, h) = shape.source.size(self.images())?;
        let mip = |source: TextureSource, component: Component, format: TexelFormat| {
            let (w, h) = source.size(self.images())?;
            let level = (w.max(h) as f32 / side as f32).log2().floor().max(0.0) as i32;
            self.images().mip(MipKey {
                source,
                component,
                format,
                level,
            })
        };
        let cut = mip(shape.source, shape.component, TexelFormat::Scalar)?;
        let paint = color.and_then(|c| mip(c.source, Component::Color, TexelFormat::Color));
        // As large as it fits, in the middle.
        let (sx, sy) = (
            w as f32 / w.max(h) as f32 * side as f32,
            h as f32 / w.max(h) as f32 * side as f32,
        );
        let mut out = Vec::with_capacity((side * side * 4) as usize);
        for y in 0..side {
            for x in 0..side {
                let u = (x as f32 + 0.5 - side as f32 * 0.5) / sx + 0.5;
                let v = 0.5 - (y as f32 + 0.5 - side as f32 * 0.5) / sy;
                let there = (0.0..1.0).contains(&u) && (0.0..1.0).contains(&v);
                let at = glam::Vec2::new(u, v);
                let cover = if there { cut.sample(at, false).x } else { 0.0 };
                let c = match (&paint, value) {
                    (Some(p), _) if there => p.sample(at, false).truncate(),
                    (_, Some(v)) => Vec3::new(v[0], v[1], v[2]),
                    _ => Vec3::splat(0.7),
                };
                let square = if (x / 4 + y / 4) % 2 == 0 { 0.13 } else { 0.18 };
                let c = c.to_array().map(linear_to_srgb);
                out.extend(c.map(|c| ((square + (c - square) * cover) * 255.0).round() as u8));
                out.push(255);
            }
        }
        Some((key.finish(), out))
    }

    /// Whether anything but what is in `place` uses image `id`.
    fn used_besides(&self, id: ResourceId, place: TextIn) -> bool {
        let path = match (place, self.target_strokes()) {
            (TextIn::Path(k), Some((layer, target, _))) => Some((layer, target, k)),
            _ => None,
        };
        let mut used = false;
        for set in &self.project.texture_sets {
            set.walk(&mut |l, _| {
                used |= place != TextIn::Layer(l.id) && l.texture_images().contains(&id);
                let mut look = |target: StrokeTarget, strokes: &[cadmium_painting::Stroke]| {
                    used |= strokes.iter().enumerate().any(|(k, s)| {
                        Some((l.id, target, k)) != path && s.resources().contains(&id)
                    });
                };
                if let LayerContent::Paint { strokes } = &l.content {
                    look(StrokeTarget::Content, strokes);
                }
                for e in l.mask.iter().flat_map(|m| &m.effects) {
                    if let MaskEffectKind::Paint { strokes } = &e.kind {
                        look(StrokeTarget::MaskEffect(e.id), strokes);
                    }
                }
            });
        }
        used
    }

    /// Cuts fill layer `layer` out by `shape` (`None`: it is everywhere again).
    pub fn set_shape(
        &mut self,
        layer: LayerId,
        shape: Option<SurfaceTexture>,
    ) -> Result<(), String> {
        self.edit_fill_textures(layer, "Cut out", false, |t| {
            t.shape = shape;
            if shape.is_some() && t.channels.is_empty() && t.placement.repeat == Repeat::Tile {
                t.placement.repeat = Repeat::Once;
            }
        })
    }
}

/// Puts image `new` in the place of `old` in a layer's pictures, `grown` times as wide and high.
/// `square`: the textures are, where pictures laid by the UVs have the tile's proportions.
fn exchange(
    layer: &mut Layer,
    (old, new): (ResourceId, ResourceId),
    ground: &Ground<'_>,
    grown: [f32; 2],
    square: bool,
) {
    let swap = |t: &mut SurfaceTexture| {
        let is = t.source == TextureSource::Image(old);
        if is {
            t.source = TextureSource::Image(new);
        }
        is
    };
    let grow = |p: &mut TexturePlacement, warp: &mut Option<Box<WarpGrid>>| match p.projection {
        TextureProjection::Warp => {
            if let Some(g) = warp {
                change_grid(p, g, ground, |g| {
                    let size = [g.size[0] * grown[0], g.size[1] * grown[1]];
                    g.size = size.map(|s| s.clamp(1e-4, 50.0));
                });
            }
        }
        // (Of a turn or a tile the picture takes its share by its width as well.)
        _ => {
            p.depth = (p.depth * grown[0].max(1.0)).min(100.0);
            let before = p.size;
            p.size = (p.size * grown[0]).clamp(
                cadmium_painting::TEXTURE_SIZE.0,
                cadmium_painting::TEXTURE_SIZE.1,
            );
            if p.projection == TextureProjection::Uv && square {
                p.stretch = (p.stretch * grown[1] / grown[0].max(1e-6)).clamp(0.01, 100.0);
            }
            p.real = p.real.map(|r| r * p.size / before.max(1e-9));
        }
    };
    if let LayerContent::Fill {
        textures: Some(t), ..
    } = &mut layer.content
    {
        let mut any = false;
        for texture in t.channels.values_mut().chain(&mut t.shape) {
            any |= swap(texture);
        }
        if any {
            grow(&mut t.placement, &mut t.warp);
        }
    }
    for e in layer.mask.iter_mut().flat_map(|m| &mut m.effects) {
        if let MaskEffectKind::Texture {
            texture,
            placement,
            warp,
        } = &mut e.kind
            && swap(texture)
        {
            grow(placement, warp);
        }
    }
}

/// Lays a grid anew where `placement` is, as it was laid before.
pub fn lay_again(placement: &TexturePlacement, grid: &mut WarpGrid, ground: &Ground<'_>) {
    let depth = grid.depth;
    *grid = WarpGrid::fit(
        ground,
        placement,
        grid.size,
        [grid.columns, grid.rows],
        grid.fit,
    );
    grid.depth = depth;
}

/// Changes the grid of a picture that lies at `placement`. It is laid anew unless only its depth
/// changed (or its size, once points of it were put somewhere by hand).
pub fn change_grid(
    placement: &TexturePlacement,
    grid: &mut WarpGrid,
    ground: &Ground<'_>,
    edit: impl FnOnce(&mut WarpGrid),
) {
    let before = grid.clone();
    edit(grid);
    let laid = |g: &WarpGrid| (g.columns, g.rows, g.fit);
    if laid(&before) != laid(grid) || (before.size != grid.size && !grid.moved) {
        lay_again(placement, grid, ground);
    } else if before.size != grid.size {
        // Points that were put somewhere by hand spread out from the middle.
        let (center, turn) = (Vec3::from(placement.center), placement.turn());
        let grown = Vec3::new(
            grid.size[0] / before.size[0].max(1e-6),
            grid.size[1] / before.size[1].max(1e-6),
            1.0,
        );
        for p in &mut grid.points {
            let flat = turn.conjugate() * (Vec3::from(p.position) - center);
            p.position = (center + turn * (flat * grown)).to_array();
        }
    }
}

/// A picture's placement and the grid it may be stretched over.
pub type Laid = (TexturePlacement, Option<Box<WarpGrid>>);

/// What follows from a change of placement: a picture that is to be warped gets a grid, and one that
/// is moved or turned takes its grid along. `height`: the picture's height for its width.
pub fn follow(before: &Laid, after: &mut Laid, height: f32, ground: &Ground<'_>) {
    let warp = TextureProjection::Warp;
    let (from, to) = (&before.0, &mut after.0);
    if to.projection != warp {
        if from.projection == warp
            && !to.projection.counts_repeats()
            && let Some(g) = &after.1
        {
            // It keeps the size it has on the grid.
            to.size = g.size[0].clamp(0.001, 100.0);
            to.stretch = (g.size[1] / (g.size[0] * height).max(1e-6)).clamp(0.01, 100.0);
        }
        return;
    }
    if from.projection != warp {
        let flat = !from.projection.counts_repeats();
        let width = if flat { from.size } else { 0.25 };
        let size = [width, width * height * from.stretch];
        // Its own turn becomes the grid's; over the grid it lies once.
        let spin = Quat::from_rotation_z(from.rotation_deg.to_radians());
        to.set_turn(from.turn() * spin);
        (to.size, to.stretch, to.rotation_deg) = (1.0, 1.0, 0.0);
        to.offset = [0.0; 2];
        to.max_angle_deg = to.max_angle_deg.min(80.0);
        let cells = |a: f32, b: f32| {
            ((a / a.max(b) * FIRST_CELLS as f32).round() as u32).clamp(1, FIRST_CELLS)
        };
        let count = [cells(size[0], size[1]), cells(size[1], size[0])];
        after.1 = Some(Box::new(WarpGrid::fit(
            ground,
            to,
            size,
            count,
            WarpFit::Wrap,
        )));
        return;
    }
    if (from.center == to.center && from.turn_deg == to.turn_deg) || after.1.is_none() {
        return;
    }
    let Some(grid) = &mut after.1 else { return };
    if !grid.moved {
        lay_again(to, grid, ground);
        return;
    }
    // Points that were put somewhere by hand go along as they are.
    let turn = to.turn() * from.turn().conjugate();
    let (a, b) = (Vec3::from(from.center), Vec3::from(to.center));
    for p in &mut grid.points {
        p.position = (b + turn * (Vec3::from(p.position) - a)).to_array();
        p.normal = (turn * Vec3::from(p.normal)).to_array();
    }
}

impl Session {
    /// Where a decal goes that is put on the model without saying where: the middle of the view.
    fn decal_spot(&self) -> Option<TexturePlacement> {
        let ws = self.ws.as_ref()?;
        let (position, turn, height) = self.view_onto_model()?;
        let ground = ws.ground();
        let eye = self.camera.eye();
        let ahead = (position - eye).normalize_or(-Vec3::Z);
        // (Beside the model: on the nearest place of it.)
        let hit = ws
            .pick(eye, ahead)
            .or_else(|| ws.nearest_surface(position, -ahead, f32::MAX, None));
        let width = (0.35 * height).min(0.5 * ground.size());
        let (at, normal) = hit.map_or((position, -ahead), |h| (h.position, h.normal));
        let normal = ws.facing(at, normal, 0.5 * width);
        Some(on_surface(&ground, at, normal, turn * Vec3::Y, width))
    }

    /// The placement of a decal put where `hit` is.
    fn decal_at(&self, hit: &Hit) -> Option<TexturePlacement> {
        let spot = self.decal_spot()?;
        let ws = self.ws.as_ref()?;
        let ground = ws.ground();
        let up = glam::Quat::from_mat4(&self.camera.view()).conjugate() * Vec3::Y;
        let width = spot.size * ground.size();
        let normal = ws.facing(hit.position, hit.normal, 0.5 * width);
        Some(on_surface(&ground, hit.position, normal, up, width))
    }

    /// Adds a decal of `text` in the middle of the view, painted with the material in use.
    pub fn add_text_decal(&mut self, spec: &TextSpec) {
        let Some(mut placement) = self.decal_spot() else {
            return;
        };
        let made = spec.to_svg();
        if let Ok(bytes) = &made {
            // A single letter is not as large as a line of them.
            let (w, h) = TextSpec::extent(bytes).unwrap_or((1.0, 1.0));
            placement.size *= (w / h / 2.5).clamp(0.1, 1.0);
            placement.depth = placement.size;
        }
        let file = made.map(|bytes| (spec.title(), bytes).into());
        self.add_decal_of(file, Some(placement), false);
    }

    /// Asks for an image or SVG file and adds it as a decal.
    pub fn add_decal_dialog(&mut self) {
        if self.ws.is_none() {
            return;
        }
        let picked = crate::dialog::FileDialog::new()
            .set_title("Add a decal")
            .add_filter("Images", &crate::session::IMAGE_EXTENSIONS)
            .pick_file();
        if let Some(path) = picked {
            self.add_decal_file(&path, None);
        }
    }

    /// Adds the image file at `path` as a decal, where `hit` is or in the middle of the view.
    pub fn add_decal_file(&mut self, path: &std::path::Path, hit: Option<&Hit>) {
        let file = ImageFile::read(path);
        let placement = match hit {
            Some(h) => self.decal_at(h),
            None => self.decal_spot(),
        };
        self.add_decal_of(file, placement, true);
    }

    fn add_decal_of(
        &mut self,
        file: Result<ImageFile, String>,
        placement: Option<TexturePlacement>,
        colors: bool,
    ) {
        let values = self.paint_values();
        let (Some(ws), Some(placement)) = (&mut self.ws, placement) else {
            return;
        };
        let result = file.and_then(|file| ws.add_decal(file, (placement, None), values, colors));
        match result {
            Ok(_) => {
                self.settings.picture_handles = true;
                self.text_wanted = !colors;
            }
            Err(e) => self.notify(Level::Error, e),
        }
    }

    /// Where the selected picture lies, and the grid it is stretched over.
    pub fn laid(&self, of: PictureOf) -> Option<Laid> {
        let ws = self.ws.as_ref()?;
        let layer = ws.project.texture_sets[ws.active_set].layer(ws.active_layer?)?;
        match of {
            PictureOf::Mask => match &layer.mask.as_ref()?.effect(ws.active_effect?)?.kind {
                MaskEffectKind::Texture {
                    placement, warp, ..
                } => Some((*placement, warp.clone())),
                MaskEffectKind::Graph { placement, .. } => Some((*placement, None)),
                _ => None,
            },
            PictureOf::Fill => match &layer.content {
                LayerContent::Fill {
                    textures: Some(t), ..
                } => Some((t.placement, t.warp.clone())),
                _ => None,
            },
        }
    }

    /// Changes where the selected picture lies as the undo step `label` (`merging`: while something
    /// is dragged). A grid follows its placement.
    pub fn edit_laid(
        &mut self,
        of: PictureOf,
        label: &str,
        merging: bool,
        edit: impl FnOnce(&mut Laid, &Ground<'_>),
    ) {
        let Some(before) = self.laid(of) else { return };
        let Some(ws) = &mut self.ws else { return };
        let Some(layer) = ws.active_layer else { return };
        let height = ws.picture_height(of);
        let mut after = before.clone();
        let ground = ws.ground();
        edit(&mut after, &ground);
        follow(&before, &mut after, height, &ground);
        if after == before {
            return;
        }
        let (placement, warp) = after;
        let result = match of {
            PictureOf::Fill => ws.edit_fill_textures(layer, label, merging, |t| {
                t.placement = placement;
                t.warp = warp;
            }),
            PictureOf::Mask => {
                let set = &ws.project.texture_sets[ws.active_set];
                let (Some(effect), Some(mut mask)) = (
                    ws.active_effect,
                    set.layer(layer).and_then(|l| l.mask.clone()),
                ) else {
                    return;
                };
                match mask.effect_mut(effect).map(|e| &mut e.kind) {
                    Some(MaskEffectKind::Texture {
                        placement: p,
                        warp: w,
                        ..
                    }) => (*p, *w) = (placement, warp),
                    Some(MaskEffectKind::Graph { placement: p, .. }) => *p = placement,
                    _ => {}
                }
                ws.set_mask(layer, Some(mask), label, merging)
            }
        };
        if let Err(e) = result {
            self.notify(Level::Error, e);
        }
    }

    /// Changes the grid of the selected picture (its cells, how it is laid, how deep it reaches). It
    /// is laid anew unless only its depth changed.
    pub fn edit_grid(
        &mut self,
        of: PictureOf,
        label: &str,
        merging: bool,
        edit: impl FnOnce(&mut WarpGrid),
    ) {
        self.edit_laid(of, label, merging, |(placement, warp), ground| {
            if let Some(grid) = warp {
                change_grid(placement, grid, ground, edit);
            }
        });
    }

    /// Lays the grid of the selected picture over the surface anew.
    pub fn lay_grid(&mut self, of: PictureOf) {
        self.edit_laid(of, "Reset grid", false, |(placement, warp), ground| {
            if let Some(grid) = warp {
                lay_again(placement, grid, ground);
            }
        });
    }

    /// The text of the selected layer.
    pub fn selected_text(&self) -> Option<TextSpec> {
        let ws = self.ws.as_ref()?;
        ws.layer_text(ws.active_layer?).map(|(_, t)| t)
    }

    /// Changes the text of the selected layer.
    pub fn edit_selected_text(&mut self, edit: impl FnOnce(&mut TextSpec)) {
        let Some(mut spec) = self.selected_text() else {
            return;
        };
        edit(&mut spec);
        if let Some(ws) = &mut self.ws
            && let Some(layer) = ws.active_layer
            && let Err(e) = ws.set_text(TextIn::Layer(layer), &spec)
        {
            self.notify(Level::Warn, e);
        }
    }

    /// The text along the active path.
    pub fn ribbon_text(&self) -> Option<TextSpec> {
        let index = self.active_path()?;
        self.ws.as_ref()?.path_text(index).map(|(_, t)| t)
    }

    /// Changes the text along the active path.
    pub fn edit_ribbon_text(&mut self, edit: impl FnOnce(&mut TextSpec)) {
        let (Some(mut spec), Some(index)) = (self.ribbon_text(), self.active_path()) else {
            return;
        };
        edit(&mut spec);
        if let Some(ws) = &mut self.ws
            && let Err(e) = ws.set_text(TextIn::Path(index), &spec)
        {
            self.notify(Level::Warn, e);
        }
    }

    /// Lays text along the active path, and along those started from now on.
    pub fn set_ribbon_text(&mut self, spec: &TextSpec) {
        let Some(ws) = &mut self.ws else { return };
        let imported = spec
            .to_svg()
            .and_then(|bytes| ws.import_image((spec.title(), bytes).into(), ReadAs::Color));
        match imported {
            Ok(id) => {
                self.set_ribbon_picture(TextureSource::Image(id));
                self.text_wanted = true;
            }
            Err(e) => self.notify(Level::Warn, e),
        }
    }

    /// Lays `picture` along the active path, and along those started from now on, as such a picture
    /// is first laid.
    pub fn set_ribbon_picture(&mut self, picture: TextureSource) {
        let mut ribbon = cadmium_painting::Ribbon::of(picture);
        if let TextureSource::Image(id) = picture
            && let Some(r) = self.ws.as_ref().and_then(|ws| ws.project.resource(id))
            && text_of(r).is_some()
        {
            // Letters are painted with the material.
            ribbon.colors = false;
        }
        self.set_path_shape(PathShape::Ribbon { ribbon });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paths::PATH_TOOLS;
    use crate::settings::ToolKind;
    use cadmium_painting::{BuiltinRibbon, Ribbon, RibbonFit, Tool};
    use glam::Vec2;
    use std::sync::Arc;

    /// A model seen from the front, in a view of 800x600.
    fn session(mesh: &str) -> Session {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        s.ws = Some(Workspace::new_project(mesh, 128).expect("workspace"));
        s.viewport_rect = crate::geometry::Rect {
            min: Vec2::ZERO,
            max: Vec2::new(800.0, 600.0),
        };
        (s.camera.yaw, s.camera.pitch) = (0.0, 0.0);
        s.camera.target = Vec3::ZERO;
        s.settings.paint.base_color = [1.0, 0.0, 0.0];
        s
    }

    fn spec(text: &str) -> TextSpec {
        TextSpec {
            text: text.into(),
            ..Default::default()
        }
    }

    /// Decals stay where they are on the surface when the project's mesh is replaced.
    #[test]
    fn decals_go_with_the_surface_of_another_mesh() {
        use crate::workspace::tests::{wall_obj, wall_obj_at};
        let dir = tempfile::tempdir().expect("dir");
        let first = wall_obj(dir.path(), "first.obj", 1, Some("Wall"), None);
        let mut ws = Workspace::new_project(&first.display().to_string(), 64).expect("workspace");
        let svg = spec("HI").to_svg().expect("an SVG");
        let at = Vec3::new(0.4, 0.6, 0.0);
        let values = ChannelValues::from([(Channel::BaseColor, [1.0, 0.0, 0.0, 1.0])]);
        let planar = on_surface(&ws.ground(), at, Vec3::Z, Vec3::Y, 0.3);
        ws.add_decal(
            ("Planar", svg.clone()).into(),
            (planar, None),
            values.clone(),
            false,
        )
        .expect("a decal");
        let mut laid: Laid = (planar, None);
        laid.0.projection = TextureProjection::Warp;
        follow(&(planar, None), &mut laid, 0.5, &ws.ground());
        ws.add_decal(
            ("Laid", svg.clone()).into(),
            laid.clone(),
            values.clone(),
            false,
        )
        .expect("a decal");
        let grid = laid.1.as_mut().expect("a grid");
        grid.moved = true;
        let corner = grid.index(0, 0);
        grid.points[corner].position[0] -= 0.05;
        ws.add_decal(("Pulled", svg).into(), laid, values, false)
            .expect("a decal");
        let decals = |ws: &Workspace| -> Vec<FillTextures> {
            let layers = &ws.project.texture_sets[0].layers;
            layers
                .iter()
                .filter_map(|l| match &l.content {
                    LayerContent::Fill {
                        textures: Some(t), ..
                    } => Some((**t).clone()),
                    _ => None,
                })
                .collect()
        };
        // Where things are in the model's units.
        let place = |ws: &Workspace, p: [f32; 3]| {
            let g = ws.ground();
            g.middle() + Vec3::from(p) * g.size()
        };
        // The same mesh again: nothing changes.
        let same = ws.with_mesh(&first).expect("replaced");
        assert_eq!(decals(&same), decals(&ws));
        // Moved, and beside a new part that makes the model larger; its triangles others.
        let shift = Vec3::new(0.02, -0.03, 0.04);
        for (n, trim) in [(1, None), (1, Some("Trim")), (4, Some("Trim"))] {
            let mesh = wall_obj_at(dir.path(), "next.obj", n, Some("Wall"), trim, shift);
            let next = ws.with_mesh(&mesh).expect("replaced");
            let (was, now) = (decals(&ws), decals(&next));
            assert_eq!(was.len(), 3);
            let sizes = (ws.ground().size(), next.ground().size());
            assert_eq!(sizes.1 > 1.5 * sizes.0, trim.is_some());
            // (Other triangles: the nearest place is straight behind the old one.)
            let gone = if n == 1 { shift } else { Vec3::Z * shift.z };
            for (a, b) in was.iter().zip(&now) {
                let (p, q) = (
                    place(&ws, a.placement.center),
                    place(&next, b.placement.center),
                );
                assert!(q.distance(p + gone) < 1e-4, "{n}: {p} went to {q}");
                assert!((b.placement.turn() * Vec3::Z).z > 0.9999);
                match (&a.warp, &b.warp) {
                    (Some(g), Some(h)) => {
                        assert!((g.size[0] * sizes.0 - h.size[0] * sizes.1).abs() < 1e-4);
                        for (x, y) in g.points.iter().zip(&h.points) {
                            let (p, q) = (place(&ws, x.position), place(&next, y.position));
                            assert!(q.distance(p + gone) < 1e-3, "{n}: {p} went to {q}");
                        }
                    }
                    (None, None) => {
                        let wide = |t: &FillTextures, size: f32| t.placement.size * size;
                        assert!((wide(a, sizes.0) - wide(b, sizes.1)).abs() < 1e-4);
                    }
                    other => panic!("{other:?}"),
                }
            }
        }
    }

    /// An image dropped on the model is a decal there; beside it, it is only imported.
    #[test]
    fn an_image_dropped_on_the_model_is_a_decal_there() {
        let dir = tempfile::tempdir().expect("dir");
        let file = dir.path().join("Badge.svg");
        std::fs::write(
            &file,
            "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 4 4'><rect width='4' height='4' fill='red'/></svg>",
        )
        .expect("writes");
        let mut s = session("fixture:cube");
        let layers = |s: &Session| {
            s.ws.as_ref().expect("ws").project.texture_sets[0]
                .layers
                .len()
        };
        let before = layers(&s);
        s.dropped_at(std::slice::from_ref(&file), None);
        assert_eq!(layers(&s), before);
        assert_eq!(s.image_resources().len(), 1);
        let hit = s.pick_at(Vec2::new(420.0, 320.0)).expect("the cube");
        s.dropped_at(&[file], Some(&hit));
        assert_eq!(layers(&s), before + 1);
        let ground = s.ws.as_ref().expect("ws").ground();
        let at = ground.middle() + Vec3::from(fill(&s).1.placement.center) * ground.size();
        assert!(at.distance(hit.position) < 1e-4);
        assert!(red(&mut s) > 0.0005);
        assert_eq!(s.image_resources().len(), 1);
    }

    /// The path tool goes on with its last ribbon, but not with a picture of another project.
    #[test]
    fn a_ribbon_of_another_project_is_not_used() {
        let mut s = session("fixture:cube");
        assert_eq!(s.last_ribbon(), Ribbon::default());
        let zip = Ribbon::of(TextureSource::Ribbon(BuiltinRibbon::Zip));
        s.set_path_shape(PathShape::Ribbon { ribbon: zip });
        assert_eq!(s.last_ribbon(), zip);
        s.set_ribbon_text(&spec("HI"));
        let text = s.last_ribbon();
        assert!(matches!(text.picture, TextureSource::Image(_)));
        s.ws = Some(Workspace::new_project("fixture:cube", 64).expect("workspace"));
        assert_eq!(s.last_ribbon(), Ribbon::default());
        assert!(!matches!(
            s.path_shape(),
            PathShape::Ribbon { ribbon } if ribbon == text
        ));
    }

    /// How much of the surface the finished stack shows in red.
    fn red(s: &mut Session) -> f32 {
        let ws = s.ws.as_mut().expect("ws");
        ws.end_stroke();
        let set = ws.active_set;
        let out = ws.evaluators[set].composite(ws.stack(set), Channel::BaseColor);
        let (mut sum, mut n) = (0.0, 0.0);
        for (c, on) in out.iter().zip(ws.evaluators[set].map().states()) {
            if *on == cadmium_painting::TexelState::Interior {
                sum += (c.x - c.y).max(0.0);
                n += 1.0;
            }
        }
        sum / n
    }

    fn fill(s: &Session) -> (ChannelValues, FillTextures) {
        let ws = s.ws.as_ref().expect("ws");
        let layer = ws.active_layer.expect("selected");
        match &ws.project.texture_sets[ws.active_set]
            .layer(layer)
            .expect("there")
            .content
        {
            LayerContent::Fill {
                values,
                textures: Some(t),
            } => (values.clone(), (*t.clone())),
            other => panic!("a decal, not {other:?}"),
        }
    }

    #[test]
    fn text_is_put_on_the_model_and_changed() {
        let mut s = session("fixture:cube");
        let before = s.ws.as_ref().expect("ws").project.clone();
        s.add_text_decal(&spec("HI"));
        let (values, t) = fill(&s);
        assert!(values.contains_key(&Channel::BaseColor) && t.channels.is_empty());
        // In the middle of the view, on the front of the cube.
        assert!(t.placement.center[2] > 0.2 && t.placement.turn_deg == [0.0; 3]);
        assert_eq!(t.placement.repeat, Repeat::Once);
        let one = red(&mut s);
        assert!((0.0005..0.1).contains(&one), "{one}");

        // Typed letter by letter: a longer text is wider and its letters as high; one undo step,
        // and one image.
        for text in ["HIH", "HIHI"] {
            s.edit_selected_text(|t| t.text = text.into());
        }
        assert_eq!(s.selected_text(), Some(spec("HIHI")));
        let (_, longer) = fill(&s);
        let grown = longer.placement.size / t.placement.size;
        assert!((1.9..2.3).contains(&grown), "{grown}");
        let two = red(&mut s);
        assert!((1.6..2.4).contains(&(two / one)), "{one} then {two}");
        let ws = s.ws.as_mut().expect("ws");
        assert_eq!(ws.image_resources().count(), 1);
        ws.undo().expect("undone");
        assert_eq!(s.selected_text(), Some(spec("HI")));
        assert!((red(&mut s) - one).abs() < 1e-6);
        let ws = s.ws.as_mut().expect("ws");
        ws.undo().expect("undone");
        assert_eq!(ws.project.texture_sets, before.texture_sets);
        assert!(ws.project.resources.is_empty());
        ws.redo().expect("again");
        ws.redo().expect("again");
        assert!((red(&mut s) - two).abs() < 1e-6);

        // A pause ends the step; an empty text changes nothing.
        let ws = s.ws.as_mut().expect("ws");
        ws.active_layer = ws.project.texture_sets[ws.active_set]
            .layers
            .last()
            .map(|l| l.id);
        s.seal_edit();
        s.edit_selected_text(|t| t.outline = 0.12);
        assert!(red(&mut s) > 1.1 * two);
        s.edit_selected_text(|t| t.text = "  ".into());
        assert_eq!(s.selected_text().expect("still there").text, "HIHI");
        s.ws.as_mut().expect("ws").undo().expect("undone");
        assert_eq!(s.selected_text(), Some(spec("HIHI")));
    }

    #[test]
    fn a_text_used_twice_is_changed_once() {
        let mut s = session("fixture:cube");
        s.add_text_decal(&spec("One"));
        let ws = s.ws.as_mut().expect("ws");
        let layer = ws.active_layer.expect("selected");
        ws.duplicate_layer(layer).expect("copied");
        s.edit_selected_text(|t| t.text = "Two".into());
        let ws = s.ws.as_ref().expect("ws");
        assert_eq!(ws.image_resources().count(), 2);
        assert_eq!(ws.layer_text(layer).expect("there").1.text, "One");
        assert_eq!(s.selected_text().expect("there").text, "Two");
    }

    /// However it is laid, a text that becomes longer keeps its letters as they are.
    #[test]
    fn letters_keep_their_size_however_they_are_laid() {
        let mut s = session("fixture:cube");
        s.add_text_decal(&spec("HI"));
        let layer = s.ws.as_ref().and_then(|w| w.active_layer).expect("added");
        let change = |s: &mut Session, edit: &dyn Fn(&mut FillTextures)| {
            let ws = s.ws.as_mut().expect("ws");
            ws.edit_fill_textures(layer, "Lay", false, |t| edit(t))
                .expect("laid");
            ws.seal();
        };
        // By the UVs of a square texture, and as wide as something real.
        change(&mut s, &|t| {
            t.placement.projection = TextureProjection::Uv;
            t.placement.size = 0.2;
            t.placement.stretch = 0.5;
            t.placement.real = Some(0.1);
        });
        s.edit_selected_text(|t| t.text = "HIHI".into());
        let p = fill(&s).1.placement;
        let grown = p.size / 0.2;
        assert!((1.9..2.3).contains(&grown), "{grown}");
        assert!((p.size * p.stretch - 0.1).abs() < 1e-3, "as high as before");
        assert!((p.real.expect("real") - 0.1 * grown).abs() < 1e-4);
        s.ws.as_mut().expect("ws").undo().expect("undone");
        // On a grid whose points were moved by hand: they move apart with it.
        s.ws.as_mut().expect("ws").undo().expect("undone");
        let ws = s.ws.as_ref().expect("ws");
        let ground = ws.ground();
        let at = fill(&s).1.placement;
        let mut grid = WarpGrid::fit(&ground, &at, [0.3, 0.2], [2, 2], Default::default());
        grid.moved = true;
        change(&mut s, &|t| {
            t.placement.projection = TextureProjection::Warp;
            t.warp = Some(Box::new(grid.clone()));
        });
        let wide = |g: &WarpGrid| {
            let at = |k: usize| Vec3::from(g.points[k].position);
            at(0).distance(at(2))
        };
        s.edit_selected_text(|t| t.text = "HIHI".into());
        let after = fill(&s).1.warp.expect("a grid");
        assert!((after.size[0] / 0.3 - grown).abs() < 0.01 && after.moved);
        let apart = wide(&after) / wide(&grid);
        assert!((apart - grown).abs() < 0.02, "{apart}, not {grown}");
    }

    /// Typing one text back to what it was leaves the edit of another text before it alone.
    #[test]
    fn typing_a_text_back_undoes_no_other() {
        let mut s = session("fixture:cube");
        let mut add = |text: &str| {
            s.add_text_decal(&spec(text));
            s.ws.as_ref().and_then(|ws| ws.active_layer).expect("added")
        };
        let (one, two) = (add("One"), add("Two"));
        let ws = s.ws.as_mut().expect("ws");
        ws.set_text(TextIn::Layer(one), &spec("Changed"))
            .expect("changed");
        ws.seal();
        let steps = ws.history.undo_len();
        for text in ["Twos", "Two", "Twosome", "Two", "Too"] {
            ws.set_text(TextIn::Layer(two), &spec(text)).expect("typed");
            let first = ws.layer_text(one).expect("there").1.text;
            assert_eq!(first, "Changed", "after typing {text}");
        }
        assert_eq!(ws.history.undo_len(), steps + 1);
        ws.undo().expect("undone");
        assert_eq!(ws.layer_text(two).expect("there").1.text, "Two");
        assert_eq!(ws.layer_text(one).expect("there").1.text, "Changed");
    }

    #[test]
    fn a_logo_is_only_where_it_is_drawn() {
        let mut s = session("fixture:cube");
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("Logo.svg");
        let svg = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\">\
                   <circle cx=\"50\" cy=\"50\" r=\"50\" fill=\"#f00\"/></svg>";
        std::fs::write(&path, svg).expect("written");
        s.settings.paint.use_roughness = true;
        s.add_decal_file(&path, None);
        let (values, t) = fill(&s);
        assert!(t.channels.contains_key(&Channel::BaseColor));
        assert!(!values.contains_key(&Channel::BaseColor));
        // A disc of the width it was given.
        let ws = s.ws.as_ref().expect("ws");
        let side = t.placement.size * ws.ground().size();
        // (Of the four sides of a cube one unit wide.)
        let share = std::f32::consts::PI / 4.0 * side * side / 4.0;
        let got = red(&mut s);
        assert!((got / share - 1.0).abs() < 0.1, "{got}, not {share}");
        // It is drawn as fine as it is needed, not only as it was first.
        let ws = s.ws.as_ref().expect("ws");
        let id = ws.image_resources().next().expect("imported").id;
        assert_eq!(ws.images().get(id).expect("drawn").width, 2048);
    }

    #[test]
    fn a_picture_is_warped_and_its_points_moved() {
        let mut s = session("fixture:uv_sphere");
        s.add_text_decal(&spec("Around"));
        let flat = red(&mut s);
        let (_, before) = fill(&s);
        s.edit_placement(PictureOf::Fill, "Projection", false, |p| {
            p.projection = TextureProjection::Warp;
        });
        let (_, t) = fill(&s);
        let grid = t.grid().expect("a grid").clone();
        assert_eq!(grid.columns, 4);
        assert!(grid.rows < 4 && (grid.size[0] - before.placement.size).abs() < 1e-6);
        let warped = red(&mut s);
        assert!((warped / flat - 1.0).abs() < 0.3, "{flat} then {warped}");
        // Its points lie on the ball, and have handles.
        let ws = s.ws.as_ref().expect("ws");
        let ground = ws.ground();
        let radius = (ground.hi.x - ground.lo.x) * 0.5;
        for k in 0..grid.points.len() {
            let (p, _) = grid.point(k, &ground).expect("point");
            assert!((p.length() / radius - 1.0).abs() < 0.03, "{p}");
        }
        let gizmo = s.gizmo().expect("handles");
        let at = |s: &Session, k: usize| {
            let g = s.gizmo().expect("handles");
            let shape = g
                .shapes
                .iter()
                .find(|h| h.handle == crate::gizmo::Handle::Point(k));
            shape.expect("in view").points[0].0
        };
        assert_eq!(gizmo.lines.len() as u32, grid.columns + grid.rows + 2);
        // The corner is dragged up over the ball.
        let from = at(&s, 0);
        assert!(s.grab_handle(from));
        s.drag_handle(from + Vec2::new(-10.0, 20.0), false);
        s.drag_handle(from + Vec2::new(-30.0, 40.0), false);
        s.drop_handle();
        assert!(at(&s, 0).distance(from + Vec2::new(-30.0, 40.0)) < 1.0);
        let (_, t) = fill(&s);
        let moved = t.grid().expect("a grid");
        assert!(moved.moved);
        let (p, _) = moved
            .point(0, &s.ws.as_ref().expect("ws").ground())
            .expect("point");
        assert!((p.length() / radius - 1.0).abs() < 0.03);
        assert!(red(&mut s) > warped);
        // One undo step.
        s.ws.as_mut().expect("ws").undo().expect("undone");
        assert_eq!(fill(&s).1.grid(), Some(&grid));

        // Slid over the surface by its middle, it is laid anew there.
        let middle = s.gizmo().expect("handles").center;
        assert!(s.grab_handle(middle));
        s.drag_handle(middle + Vec2::new(40.0, 0.0), false);
        s.drop_handle();
        let there = s.gizmo().expect("handles").center;
        assert!((there.x - middle.x - 40.0).abs() < 1.5, "{there}");
        // And flat again, as large as it was.
        s.edit_placement(PictureOf::Fill, "Projection", false, |p| {
            p.projection = TextureProjection::Planar;
        });
        let (_, t) = fill(&s);
        assert!((t.placement.size - before.placement.size).abs() < 1e-5);
    }

    #[test]
    fn a_decal_slides_over_the_surface() {
        let mut s = session("fixture:uv_sphere");
        s.add_text_decal(&spec("Hi"));
        let middle = s.gizmo().expect("handles").center;
        assert!(s.grab_handle(middle));
        s.drag_handle(middle + Vec2::new(60.0, 0.0), false);
        s.drop_handle();
        let (_, t) = fill(&s);
        let c = Vec3::from(t.placement.center);
        let out = t.placement.turn() * Vec3::Z;
        assert!(c.normalize().dot(out) > 0.995, "it faces outwards at {c}");
        let there = s.gizmo().expect("handles").center;
        assert!((there.x - middle.x - 60.0).abs() < 1.0, "{there}");
    }

    fn hits(s: &Session, at: &[(f32, f32)]) -> Vec<Hit> {
        let ws = s.ws.as_ref().expect("ws");
        at.iter()
            .map(|(x, y)| {
                ws.pick(Vec3::new(*x, *y, 5.0), -Vec3::Z)
                    .expect("on the plane")
            })
            .collect()
    }

    #[test]
    fn paths_are_filled_and_laid_with_ribbons() {
        let mut s = session("fixture:split_seam_plane");
        s.set_tool(ToolKind::Path);
        s.settings.paint.brush.radius = 0.02;
        for h in hits(&s, &[(-0.5, 0.2), (0.5, 0.2), (0.5, 0.8), (-0.5, 0.8)]) {
            s.add_path_point(&h);
        }
        let line = red(&mut s);
        s.set_path_shape(PathShape::Fill);
        let filled = red(&mut s);
        // (The path's corners are round: it goes around more than the 0.3 between its points.)
        assert!((0.3..0.45).contains(&filled), "{filled}");
        // The same path as a ribbon, wider.
        s.set_path_shape(PathShape::Ribbon {
            ribbon: Ribbon::of(TextureSource::Ribbon(BuiltinRibbon::Tape)),
        });
        s.edit_ribbon(true, |r| r.stretch = 2.0);
        s.edit_ribbon(true, |r| r.stretch = 3.0);
        let ribbon = red(&mut s);
        assert!((0.5..1.5).contains(&(ribbon / line)), "{line}, {ribbon}");
        let (names, at) = s.path_list();
        assert_eq!((names.len(), at), (1, Some(0)));
        assert_eq!(names[0].1, "1: Tape, 4 points");
        // A copy of it, turned round; each a step.
        s.duplicate_path();
        assert_eq!(s.path_list().1, Some(1));
        s.reverse_path();
        s.set_path_shape(PathShape::Line);
        assert_eq!(s.path_list().0[0].1, "1: Tape, 4 points");
        for _ in 0..5 {
            s.undo(false);
        }
        s.select_path(0, None);
        assert_eq!(s.path_shape(), PathShape::Fill);
        assert!((red(&mut s) - filled).abs() < 1e-6);
        // Paths started from now on are what the last one was made.
        s.finish_path();
        assert_eq!(s.path_shape(), PathShape::Line);
    }

    #[test]
    fn text_runs_along_a_path() {
        let mut s = session("fixture:split_seam_plane");
        s.set_tool(ToolKind::Path);
        s.settings.paint.brush.radius = 0.06;
        for h in hits(&s, &[(-0.8, 0.3), (0.0, 0.6), (0.8, 0.3)]) {
            s.add_path_point(&h);
        }
        s.set_ribbon_text(&spec("Round we go"));
        let PathShape::Ribbon { ribbon } = s.path_shape() else {
            panic!("a ribbon");
        };
        assert_eq!((ribbon.fit, ribbon.colors), (RibbonFit::Once, false));
        let long = red(&mut s);
        assert!(long > 0.003, "{long}");
        s.seal_edit();
        s.edit_ribbon_text(|t| t.text = "Round".into());
        let short = red(&mut s);
        assert!(
            (0.25..0.75).contains(&(short / long)),
            "{long} then {short}"
        );
        assert_eq!(s.ws.as_ref().expect("ws").image_resources().count(), 1);
        s.undo(false);
        assert_eq!(s.ribbon_text().expect("there").text, "Round we go");
        assert!((red(&mut s) - long).abs() < 1e-6);
    }

    #[test]
    fn paths_smudge_what_is_under_them() {
        let mut s = session("fixture:split_seam_plane");
        let ws = s.ws.as_mut().expect("ws");
        let layer = ws.active_layer.expect("a layer");
        s.set_tool(ToolKind::Path);
        s.settings.paint.brush.radius = 0.1;
        // A blot, then a path that drags it to the right, over the seam.
        for h in hits(&s, &[(-0.3, 0.5), (-0.29, 0.5)]) {
            s.add_path_point(&h);
        }
        s.finish_path();
        let blot = red(&mut s);
        s.set_path_tool(Tool::Smudge);
        assert_eq!(s.path_shape(), PathShape::Line);
        s.settings.paint.brush.hardness = 1.0;
        for h in hits(&s, &[(-0.3, 0.5), (0.4, 0.5)]) {
            s.add_path_point(&h);
        }
        let ws = s.ws.as_mut().expect("ws");
        ws.end_stroke();
        let hit = ws.pick(Vec3::new(0.05, 0.5, 5.0), -Vec3::Z).expect("hit");
        let (set, x, y) = ws.hit_texel(&hit).expect("a texel");
        let there =
            ws.evaluators[set].composite(ws.stack(set), Channel::BaseColor)[(y * 128 + x) as usize];
        assert!(
            there.x > there.y + 0.1,
            "smeared over the seam: {there}, {blot}"
        );
        assert_eq!(ws.active_layer, Some(layer));
        // A ribbon cannot smudge: it paints.
        s.set_path_shape(PathShape::Ribbon {
            ribbon: Ribbon::default(),
        });
        assert_eq!(s.path_tool(), Tool::Paint);
        for tool in PATH_TOOLS {
            s.set_path_tool(tool);
            assert_eq!(s.path_tool(), tool);
        }
    }

    #[test]
    fn decals_are_saved_with_the_project() {
        let mut s = session("fixture:uv_sphere");
        s.add_text_decal(&spec("Kept"));
        s.edit_placement(PictureOf::Fill, "Projection", false, |p| {
            p.projection = TextureProjection::Warp;
        });
        let shown = red(&mut s);
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("decal.cdproj");
        let ws = s.ws.as_mut().expect("ws");
        ws.save(Some(&path)).expect("saved");
        let project = ws.project.clone();
        s.ws = Some(Workspace::open_project(&path).expect("opened").0);
        let ws = s.ws.as_mut().expect("ws");
        assert_eq!(ws.project.texture_sets, project.texture_sets);
        ws.active_layer = ws.project.texture_sets[ws.active_set]
            .layers
            .last()
            .map(|l| l.id);
        assert_eq!(s.selected_text(), Some(spec("Kept")));
        assert!((red(&mut s) - shown).abs() < 1e-6);
    }
}
