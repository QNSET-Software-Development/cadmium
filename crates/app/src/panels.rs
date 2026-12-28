//! The form-driven panels: brush and tool options ("brush"), layer properties with the mask
//! stack and its generators ("layer"), and the Library ("library"). `build_*` describe a panel
//! from the session; `edit`, `act`, `text` and `color` apply what the user changed.

use crate::form::{Form, Picture, gray_image};
use crate::{decal_rows, graph_rows, picture_rows, surface_rows};
use cadmium_core::brush_library::{self, BrushRef};
use cadmium_core::brushes::{alpha_choices, alpha_pixels, stamp_pixels};
use cadmium_core::material_preview::Previews;
use cadmium_core::paths::{PATH_TOOLS, PointShape};
use cadmium_core::pictures::PictureOf;
use cadmium_core::session::{Level, Session};
use cadmium_core::settings::{MATERIAL_PRESETS, REAL_SIZE, ToolKind};
use cadmium_core::shelf;
use cadmium_core::tools::FillMode;
use cadmium_core::user_library::{self, Entry};
use cadmium_document::{
    BlendMode, Command, FillTextures, FilterKind, Layer, LayerContent, LayerFilter, LayerId,
    LayerProps, Mask, MaskBase, MaskBlend, MaskEffect, MaskEffectKind, MaterialCard, TiledMaterial,
};
use cadmium_material::Channel;
use cadmium_painting::{
    Alignment, BrushAlpha, BrushParams, BuiltinAlpha, Component, PathShape, SurfaceTexture,
    TextureSource, Tool,
};
use cadmium_procedural::{Breakup, Generator};
use std::collections::HashMap;

const DIRECTIONS: [(&str, [f32; 3]); 6] = [
    ("Up", [0.0, 1.0, 0.0]),
    ("Down", [0.0, -1.0, 0.0]),
    ("+X", [1.0, 0.0, 0.0]),
    ("\u{2212}X", [-1.0, 0.0, 0.0]),
    ("+Z", [0.0, 0.0, 1.0]),
    ("\u{2212}Z", [0.0, 0.0, -1.0]),
];

/// Channels the Projection tool can paint from images.
const PROJECTED: [Channel; 7] = [
    Channel::BaseColor,
    Channel::Roughness,
    Channel::Metallic,
    Channel::Height,
    Channel::Normal,
    Channel::Emissive,
    Channel::Opacity,
];

/// Panel state the session does not keep: cached pictures and text being typed.
#[derive(Default)]
pub struct Panels {
    alpha_images: HashMap<BrushAlpha, Picture>,
    stamp: Option<(String, Picture)>,
    /// The brush being saved, while its name and group are typed.
    saving: Option<SavedBrush>,
    /// Which of the brush's shapes the alpha grid changes, and the kind of alphas it shows
    /// (`None`: the kind of the one that is chosen).
    shape_slot: usize,
    alpha_kind: Option<usize>,
    /// The brush shelf: its search text, the brushes in each group as shown, pictures of their
    /// strokes, and whether some are still to be drawn.
    brush_search: String,
    shelf: Vec<Vec<BrushRef>>,
    strokes: HashMap<String, Picture>,
    strokes_to_come: bool,
    /// The stroke of the brush as it is set now, and what it is a picture of.
    current_stroke: Option<(String, Picture)>,
    /// The fill picture whose values are shown.
    picture_channel: Option<Channel>,
    /// The channel whose opacity and blending are shown (`None`: the layer's, for them all).
    mix_channel: Option<Channel>,
    /// How a layer is to be limited to parts, while none has been named yet (true: only on them).
    parts_mode: Option<(LayerId, bool)>,
    /// The parts of a Texture Set, and which (of which mesh) they are of.
    parts: Option<PartNames>,
    /// A panel to bring to the front.
    pub show_panel: Option<cadmium_core::layout::PanelKind>,
    /// A graph to open in the graph editor.
    pub open_graph: Option<cadmium_graph::GraphId>,
    /// The channel whose projection image is being chosen.
    projection_channel: usize,
    /// Project images: small thumbnails and larger pictures for the view overlays.
    thumbs: HashMap<cadmium_painting::ResourceId, Picture>,
    pictures: HashMap<cadmium_painting::ResourceId, Picture>,
    /// A shortcut slot being recorded: (action, slot).
    pub capture: Option<(cadmium_core::keymap::Action, usize)>,
    /// The entry of a plugin whose shortcut is being recorded (`plugin/entry`).
    pub plugin_capture: Option<String>,
    /// Search text of the shortcut list, and feedback from the last change.
    key_filter: String,
    key_note: Option<String>,
    /// The interface zoom being dragged in Preferences (applied on release, so the slider does
    /// not move under the pointer).
    pending_scale: Option<f32>,
    /// The library: its search text, what is shown in each group, the thing chosen, the one
    /// being saved while its name is typed, and pictures of all.
    library_search: String,
    library_shown: Vec<Vec<Entry>>,
    library_chosen: Option<Entry>,
    library_saving: Option<MaterialCard>,
    previews: Previews,
    preview_pictures: HashMap<String, Picture>,
    /// What the user's own things are pictured by, for a state of their library.
    preview_keys: Option<(u64, HashMap<Entry, String>)>,
    /// The workspace the cached pictures are of ([`Session::mesh_generation`]). Images and
    /// alphas are numbered within a project: another project's number 7 is another picture.
    pictures_of: Option<u64>,
}

/// What is typed when a brush is saved.
#[derive(Debug, Clone, Default)]
struct SavedBrush {
    name: String,
    group: String,
    material: bool,
}

/// The kinds of alphas the brush panel's grid can show: the built-in ones, then the project's
/// imported ones.
fn alpha_kinds() -> Vec<String> {
    cadmium_painting::AlphaKind::ALL
        .iter()
        .map(|k| k.label().to_owned())
        .chain(["Imported".to_owned()])
        .collect()
}

/// What a brush's grain may be: none, the built-in textures that repeat, and imported alphas.
fn grain_textures(s: &Session) -> Vec<Option<BrushAlpha>> {
    std::iter::once(None)
        .chain(
            alpha_choices(s)
                .into_iter()
                .map(|(a, _)| a)
                .filter(|a| match a {
                    BrushAlpha::Round => false,
                    BrushAlpha::Builtin(b) => b.tiles(),
                    BrushAlpha::Image(_) => true,
                })
                .map(Some),
        )
        .collect()
}

/// Which of [`alpha_kinds`] `alpha` is of (round is a shape).
fn kind_of(alpha: BrushAlpha) -> usize {
    match alpha {
        BrushAlpha::Round => 0,
        BrushAlpha::Builtin(b) => b.kind() as usize,
        BrushAlpha::Image(_) => cadmium_painting::AlphaKind::ALL.len(),
    }
}

/// Whether a command named `label` with shortcuts `bindings` matches the search `filter`
/// (lower case): every word of it is in the name or in one of the shortcuts.
fn shortcut_matches(filter: &str, label: &str, bindings: &[String]) -> bool {
    let label = label.to_lowercase();
    filter.split_whitespace().all(|word| {
        label.contains(word) || bindings.iter().any(|b| b.to_lowercase().contains(word))
    })
}

/// A position typed as three numbers separated by commas or spaces. Anything else is no
/// position, and neither is one with a number that is not finite ("nan" and "inf" parse as
/// numbers, and would spread through everything mirrored about the point).
pub(crate) fn parse_position(text: &str) -> Option<[f32; 3]> {
    let parts: Vec<&str> = text
        .split([',', ' ', ';'])
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    let [x, y, z] = parts.as_slice() else {
        return None;
    };
    let v = [x.parse::<f32>().ok()?, y.parse().ok()?, z.parse().ok()?];
    v.iter().all(|c| c.is_finite()).then_some(v)
}

/// The resolutions of the proportions `shape` that Texture Set `set` may use (all its UDIM tiles
/// must fit together).
fn set_resolutions(
    ws: &cadmium_core::workspace::Workspace,
    set: usize,
    shape: [u32; 2],
) -> Vec<[u32; 2]> {
    SET_RESOLUTIONS
        .iter()
        .map(|&r| sized(shape, r))
        .filter(|&r| cadmium_core::workspace::shapes(r) && ws.resolution_fits(set, r))
        .collect()
}

/// Texels along the longer side of the active Texture Set's tiles: what sizes in the texture are
/// shares of.
fn tile_side(ws: &cadmium_core::workspace::Workspace) -> f32 {
    let [w, h] = ws.project.texture_sets[ws.active_set].resolution;
    w.max(h) as f32
}

/// The proportions offered for textures: width and height, one of them 1.
const SHAPES: [[u32; 2]; 7] = [[1, 1], [2, 1], [4, 1], [8, 1], [1, 2], [1, 4], [1, 8]];

/// `shape` with `side` texels along its longer side.
fn sized(shape: [u32; 2], side: u32) -> [u32; 2] {
    shape.map(|s| side * s / shape[0].max(shape[1]))
}

/// The proportions of a resolution, in the least numbers.
fn proportions([w, h]: [u32; 2]) -> [u32; 2] {
    let (mut a, mut b) = (w.max(1), h.max(1));
    while b > 0 {
        (a, b) = (b, a % b);
    }
    [w / a, h / a]
}

fn times([w, h]: [u32; 2]) -> String {
    format!("{w} \u{d7} {h}")
}

/// Resolutions offered for new projects.
pub const NEW_PROJECT_RESOLUTIONS: [u32; 5] = [512, 1024, 2048, 4096, 8192];

/// Texture Set resolutions offered for a set.
const SET_RESOLUTIONS: [u32; 6] = [256, 512, 1024, 2048, 4096, 8192];

/// An image over the 3D or 2D view: where the projection or stencil image lies.
#[derive(Debug, Clone)]
pub struct Overlay {
    pub image: Picture,
    pub center: glam::Vec2,
    pub size: glam::Vec2,
    pub angle_deg: f32,
    pub opacity: f32,
}

/// A project image scaled to fit `max` pixels.
fn picture(s: &Session, id: cadmium_painting::ResourceId, max: usize) -> Option<Picture> {
    let images = s.ws.as_ref()?.images().clone();
    let image = images.get(id)?;
    let (w, h) = (image.width as usize, image.height as usize);
    if w == 0 || h == 0 {
        return None;
    }
    let scale = (max as f32 / w.max(h) as f32).min(1.0);
    let (tw, th) = (
        ((w as f32 * scale).round() as usize).max(1),
        ((h as f32 * scale).round() as usize).max(1),
    );
    let mut rgba = Vec::with_capacity(tw * th * 4);
    for k in 0..tw * th {
        let (x, y) = (k % tw, k / tw);
        let sx = (x * w / tw).min(w - 1);
        let sy = (y * h / th).min(h - 1);
        let i = (sy * w + sx) * 4;
        rgba.extend_from_slice(&image.data[i..i + 4]);
    }
    Some(Picture::new(tw as u32, th as u32, rgba))
}

fn placement_rows(f: &mut Form, prefix: &str, p: &cadmium_painting::Placement) {
    f.slider(
        &format!("{prefix}.x"),
        "Position x",
        p.center[0],
        (-2.0, 2.0),
        format!("{:.3}", p.center[0]),
    );
    f.slider(
        &format!("{prefix}.y"),
        "Position y",
        p.center[1],
        (-2.0, 2.0),
        format!("{:.3}", p.center[1]),
    );
    f.log_slider(
        &format!("{prefix}.scale"),
        "Scale",
        p.scale,
        (0.02, 8.0),
        format!("{:.2}", p.scale),
    );
    f.slider(
        &format!("{prefix}.rot"),
        "Rotation",
        p.rotation_deg,
        (0.0, 360.0),
        format!("{:.0}\u{b0}", p.rotation_deg),
    );
    f.check(&format!("{prefix}.tile"), "Tile", "", p.tile);
}

fn placement_edit(p: &mut cadmium_painting::Placement, field: &str, v: f32) {
    match field {
        "x" => p.center[0] = v,
        "y" => p.center[1] = v,
        "scale" => p.scale = 10f32.powf(v).clamp(0.02, 8.0),
        "rot" => p.rotation_deg = v.round(),
        _ => {}
    }
}

/// What the slider for the brush's real width goes over, in metres (more can be typed).
const REAL_SIZE_SLIDER: (f32, f32) = (0.0001, 10.0);

fn enable_channel(s: &mut Session, channel: Channel) {
    let p = &mut s.settings.paint;
    match channel {
        Channel::BaseColor => p.use_base_color = true,
        Channel::Roughness => p.use_roughness = true,
        Channel::Metallic => p.use_metallic = true,
        Channel::Height => p.use_height = true,
        Channel::Normal => p.use_normal = true,
        Channel::Emissive => p.use_emissive = true,
        Channel::Opacity => p.use_opacity = true,
        c if c.is_standard() => {}
        c => change_other(s, c, |o| o.on = true),
    }
}

impl std::fmt::Debug for Panels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Panels")
            .field("saving", &self.saving)
            .finish_non_exhaustive()
    }
}

fn pct(v: f32) -> String {
    format!("{:.0}%", v * 100.0)
}

/// The names of those that are on, with commas (beside a folded section's title).
fn those(all: &[(&str, bool)]) -> String {
    let on: Vec<&str> = all.iter().filter(|(_, on)| *on).map(|(n, _)| *n).collect();
    on.join(", ")
}

/// The generators masks can add, in menu order.
fn generators() -> Vec<Generator> {
    Generator::defaults().to_vec()
}

/// Effects that are not generators, in menu order (before the generators).
const PLAIN_EFFECTS: [&str; 8] = [
    "Paint", "Fill", "Levels", "Curve", "Blur", "Warp", "Anchor", "Image",
];

/// The key that swaps what a mask is painted with, if it has one.
fn swap_hint(s: &Session, f: &mut Form) {
    let action = cadmium_core::keymap::Action::SwapMaskColor;
    if let Some(key) = s.settings.keymap.text(action) {
        f.hint(&format!("{key} swaps white and black."));
    }
}

/// What an effect is called here. (Scripts know an image by the kind's own label.)
fn effect_label(kind: &MaskEffectKind) -> &'static str {
    match kind {
        MaskEffectKind::Texture { .. } => "Image",
        kind => kind.label(),
    }
}

fn effect_choices(ws: &cadmium_core::workspace::Workspace) -> Vec<String> {
    let mut v: Vec<String> = PLAIN_EFFECTS.iter().map(|&e| e.to_owned()).collect();
    v.extend(generators().iter().map(|g| g.label().to_owned()));
    let graphs = graph_rows::choices(ws, true);
    v.extend(graphs.into_iter().map(|(_, name)| format!("Graph: {name}")));
    v
}

/// Channels an anchor can read: these, and the others the Texture Set has.
fn anchor_channels(ws: &cadmium_core::workspace::Workspace) -> Vec<Channel> {
    let set = &ws.project.texture_sets[ws.active_set];
    let others = set.channels.iter().filter(|c| !c.is_standard());
    ANCHOR_CHANNELS.iter().chain(others).copied().collect()
}

const ANCHOR_CHANNELS: [Channel; 7] = [
    Channel::Height,
    Channel::Roughness,
    Channel::Metallic,
    Channel::BaseColor,
    Channel::Opacity,
    Channel::AmbientOcclusion,
    Channel::Emissive,
];

/// Layers whose stack result an anchor in `owner`'s mask can read (composited before it), top
/// first.
fn stack_targets(s: &Session, owner: LayerId) -> Vec<(LayerId, String)> {
    let Some(ws) = &s.ws else { return Vec::new() };
    let set = &ws.project.texture_sets[ws.active_set];
    let mut out = Vec::new();
    set.walk(&mut |l, _| {
        if set.stack_anchor_valid(owner, l.id) {
            out.push((l.id, l.props.name.clone()));
        }
    });
    out.reverse();
    out
}

/// Whether the selected mask effect of `layer` is an anchor reading the stack.
fn selected_anchor_reads_stack(s: &Session, layer: &Layer) -> bool {
    s.ws.as_ref()
        .and_then(|ws| layer.mask.as_ref()?.effect(ws.active_effect?))
        .is_some_and(|e| matches!(e.kind, MaskEffectKind::Anchor { stack: true, .. }))
}

/// The row id of a fill layer's value for `channel`. (A fill has no row for normals: they are
/// vectors, not something a slider sets.)
fn fill_row(channel: Channel) -> Option<&'static str> {
    Some(match channel {
        Channel::BaseColor => "fill.base-color",
        Channel::Metallic => "fill.metallic",
        Channel::Roughness => "fill.roughness",
        Channel::Height => "fill.height",
        Channel::AmbientOcclusion => "fill.ambient-occlusion",
        Channel::Opacity => "fill.opacity",
        Channel::Emissive => "fill.emissive",
        Channel::Normal => return None,
        Channel::SpecularLevel => "fill.specular-level",
        Channel::SpecularColor => "fill.specular-color",
        Channel::Anisotropy => "fill.anisotropy",
        Channel::AnisotropyAngle => "fill.anisotropy-angle",
        Channel::Coat => "fill.coat",
        Channel::CoatColor => "fill.coat-color",
        Channel::CoatRoughness => "fill.coat-roughness",
        Channel::Fuzz => "fill.fuzz",
        Channel::FuzzColor => "fill.fuzz-color",
        Channel::FuzzRoughness => "fill.fuzz-roughness",
        Channel::Subsurface => "fill.subsurface",
        Channel::SubsurfaceColor => "fill.subsurface-color",
        Channel::Transmission => "fill.transmission",
        Channel::TransmissionColor => "fill.transmission-color",
        Channel::ThinFilm => "fill.thin-film",
        Channel::ThinFilmThickness => "fill.thin-film-thickness",
        Channel::Custom1 => "fill.custom-1",
        Channel::Custom2 => "fill.custom-2",
        Channel::Custom3 => "fill.custom-3",
        Channel::Custom4 => "fill.custom-4",
        Channel::CustomColor1 => "fill.custom-color-1",
        Channel::CustomColor2 => "fill.custom-color-2",
        Channel::CustomColor3 => "fill.custom-color-3",
        Channel::CustomColor4 => "fill.custom-color-4",
    })
}

/// Those of OpenPBR's other channels the active Texture Set has.
fn other_channels(s: &Session) -> Vec<Channel> {
    let set =
        s.ws.as_ref()
            .and_then(|ws| ws.project.texture_sets.get(ws.active_set));
    set.map_or(Vec::new(), |set| {
        let others = set.channels.iter().filter(|c| !c.is_standard());
        others.copied().collect()
    })
}

/// The channel of a row of the brush's material (`other.` and the channel).
fn other_channel(id: &str) -> Option<Channel> {
    let name = id.strip_prefix("other.")?;
    Channel::ALL.into_iter().find(|c| channel_key(*c) == name)
}

/// Changes what the brush paints into one of OpenPBR's other channels.
fn change_other(
    s: &mut Session,
    channel: Channel,
    f: impl FnOnce(&mut cadmium_core::settings::OtherValue),
) {
    let p = &mut s.settings.paint;
    let mut o = p.other(channel);
    f(&mut o);
    p.others.insert(channel, o);
}

/// The channel a fill row `id` sets (see [`fill_row`]).
fn fill_channel(id: &str) -> Option<Channel> {
    Channel::ALL.into_iter().find(|&c| fill_row(c) == Some(id))
}

/// A channel in the ids of rows.
fn channel_key(channel: Channel) -> &'static str {
    fill_row(channel).map_or("normal", |id| id.trim_start_matches("fill."))
}

/// The channel of the project's own whose key (see [`channel_key`]) ends a row's id.
fn own_channel(key: &str) -> Option<Channel> {
    Channel::CUSTOM.into_iter().find(|c| channel_key(*c) == key)
}

/// Whose placement a row is of, and which of its settings.
fn placement_row(id: &str) -> Option<(PictureOf, &str)> {
    id.strip_prefix("fill.pl.")
        .map(|id| (PictureOf::Fill, id))
        .or_else(|| id.strip_prefix("e.pl.").map(|id| (PictureOf::Mask, id)))
}

/// What a fill starts a channel at when it is ticked: mid-grey base colour and roughness, a
/// visible emissive grey, and the channel's own default otherwise.
fn fill_default(channel: Channel) -> [f32; 4] {
    match channel {
        Channel::Roughness => [0.5; 4],
        Channel::Emissive => [0.5, 0.5, 0.5, 1.0],
        c if c.is_standard() => c.default_value().to_array(),
        // (Strongly, where the channel starts at nothing.)
        c => {
            cadmium_core::settings::PaintSettings::default()
                .other(c)
                .value
        }
    }
}

/// How a channel's value from 0 to 1 is written: turns in degrees, a film in nanometres.
fn channel_text(channel: Channel, v: f32) -> String {
    match channel {
        Channel::AnisotropyAngle => format!("{:.0}\u{b0}", v * 360.0),
        Channel::ThinFilmThickness => format!("{:.0} nm", v * 1000.0),
        _ => format!("{v:.2}"),
    }
}

/// Whether two filters are of the same kind.
fn same_kind(a: &FilterKind, b: &FilterKind) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b)
}

/// Paint layers of the active Texture Set other than `except` (anchor targets), top first.
fn paint_layers(s: &Session, except: LayerId) -> Vec<(LayerId, String)> {
    let Some(ws) = &s.ws else { return Vec::new() };
    let set = &ws.project.texture_sets[ws.active_set];
    let mut out = Vec::new();
    set.walk(&mut |l, _| {
        if l.id != except && matches!(l.content, LayerContent::Paint { .. }) {
            out.push((l.id, l.props.name.clone()));
        }
    });
    out.reverse();
    out
}

// ----- Brush ---------------------------------------------------------------------------------

impl Panels {
    /// Forgets the cached pictures of a workspace that is no longer the open one.
    fn keep_pictures_current(&mut self, s: &Session) {
        if self.pictures_of != Some(s.mesh_generation) {
            self.pictures_of = Some(s.mesh_generation);
            self.alpha_images.clear();
            self.thumbs.clear();
            self.pictures.clear();
            self.stamp = None;
            self.strokes.clear();
            self.current_stroke = None;
        }
    }

    /// Whether the shelf has pictures it has not drawn yet (then it wants another frame).
    pub fn pictures_to_come(&self) -> bool {
        self.strokes_to_come
    }

    /// A picture of the stroke `brush` paints.
    fn stroke_picture(s: &Session, brush: &BrushParams, width: u32, height: u32) -> Picture {
        let library = s.ws.as_ref().map(|ws| ws.alphas().clone());
        let alphas = match &library {
            Some(l) => l,
            None => cadmium_painting::AlphaLibrary::builtins(),
        };
        // Grey paint; a colour where the brush varies it, so that it shows.
        let v = brush.variation;
        let color = if v.hue > 0.0 || v.saturation > 0.0 {
            [0.42, 0.24, 0.06]
        } else {
            [0.66; 3]
        };
        let rgba = cadmium_painting::stroke_preview(brush, alphas, color, width, height);
        Picture::new(width, height, rgba)
    }

    /// The brush shelf: every brush by the stroke it paints, in groups.
    pub fn build_brushes(&mut self, s: &Session) -> Form {
        self.keep_pictures_current(s);
        let mut f = Form::default();
        let mine = &s.settings.brush_presets;
        f.text("brush-search", "Search", &self.brush_search).live();
        let filters = brush_library::filters(mine);
        let shown = &s.settings.brush_shelf.group;
        let at = filters.iter().position(|g| g == shown).unwrap_or(0);
        f.dropdown("brush-group", "Show", filters, at);
        f.pin();
        let current = brush_library::current(&s.settings.paint, mine);
        // Drawing a stroke takes about a millisecond: a few each frame.
        let started = std::time::Instant::now();
        self.strokes_to_come = false;
        self.shelf.clear();
        let groups = brush_library::shown(&s.settings, &self.brush_search);
        if groups.is_empty() {
            f.hint(if self.brush_search.trim().is_empty() {
                "Nothing here yet. Click a brush's star to add it to favorites."
            } else {
                "No matches."
            });
        }
        for (k, (title, brushes)) in groups.into_iter().enumerate() {
            f.section(&title);
            let tiles = brushes
                .iter()
                .filter_map(|&b| {
                    let preset = b.get(mine)?;
                    let key = serde_json::to_string(&preset.brush).unwrap_or_default();
                    let picture = match self.strokes.get(&key) {
                        Some(p) => p.clone(),
                        None if started.elapsed().as_millis() < 8 => {
                            let p = Self::stroke_picture(s, &preset.brush, 240, 86);
                            self.strokes.insert(key, p.clone());
                            p
                        }
                        None => {
                            self.strokes_to_come = true;
                            Picture::default()
                        }
                    };
                    Some((picture, preset.name.clone(), s.settings.is_favourite(b)))
                })
                .collect();
            let selected = brushes.iter().position(|b| Some(*b) == current);
            f.tiles(&format!("brushes/{k}"), tiles, selected);
            self.shelf.push(brushes);
        }
        f.section("Your brushes");
        match &self.saving {
            Some(saving) => {
                f.text("save-name", "Name", &saving.name);
                f.text("save-group", "Group", &saving.group);
                f.check(
                    "save-material",
                    "Material",
                    "Include its material",
                    saving.material,
                );
                f.buttons("save", &["Save brush", "Cancel"], true);
            }
            None => {
                if matches!(current, Some(BrushRef::Mine(_))) {
                    f.buttons(
                        "save-start",
                        &["Save this brush\u{2026}", "Delete this brush"],
                        false,
                    );
                } else {
                    f.buttons("save-start", &["Save this brush\u{2026}"], false);
                }
                f.hint("Saves shape, dynamics, grain and stroke settings.");
            }
        }
        f
    }

    fn brushes_act(&mut self, s: &mut Session, id: &str, i: i32) {
        let mine = s.settings.brush_presets.clone();
        match id {
            "brush-group" => {
                let filters = brush_library::filters(&mine);
                s.settings.brush_shelf.choose(&filters, i.max(0) as usize);
            }
            "save-start" if i == 0 => {
                self.saving = Some(SavedBrush {
                    name: format!("Brush {}", mine.len() + 1),
                    ..Default::default()
                });
            }
            "save-start" => {
                if let Some(BrushRef::Mine(k)) = brush_library::current(&s.settings.paint, &mine) {
                    s.delete_brush_preset(k);
                }
            }
            "save-material" => {
                if let Some(saving) = &mut self.saving {
                    saving.material = !saving.material;
                }
            }
            "save" => {
                if i == 0
                    && let Some(saving) = &self.saving
                {
                    if saving.name.trim().is_empty() {
                        // (The fields stay, for the name.)
                        s.notify(Level::Warn, "Type a name for the brush.");
                        return;
                    }
                    s.save_brush_preset(&saving.name, &saving.group, saving.material);
                }
                self.saving = None;
            }
            _ => {
                let Some(rest) = id.strip_prefix("brushes/") else {
                    return;
                };
                let (group, star) = match rest.strip_suffix("-star") {
                    Some(g) => (g, true),
                    None => (rest, false),
                };
                let brush = group
                    .parse::<usize>()
                    .ok()
                    .and_then(|g| self.shelf.get(g)?.get(i.max(0) as usize).copied());
                match brush {
                    Some(b) if star => s.settings.toggle_favourite(b),
                    Some(b) => {
                        s.settings.use_brush(b);
                        // (A brush to paint with, whatever tool without one was in hand.)
                        if !s.settings.paint.tool.uses_brush() {
                            s.set_tool(ToolKind::Paint);
                        }
                        self.shape_slot = 0;
                        self.alpha_kind = None;
                    }
                    None => {}
                }
            }
        }
    }

    pub fn build_brush(&mut self, s: &Session) -> Form {
        self.keep_pictures_current(s);
        let mut f = Form::default();
        let p = &s.settings.paint;
        let b = &p.brush;
        let tool = p.tool;
        if s.ws.as_ref().is_some_and(|ws| ws.quick_mask_editing()) {
            f.section("Quick mask");
            f.hint("White lets strokes through, black blocks them. After Done, strokes stay inside the mask until you clear it.");
            f.buttons("quick-mask", &["Done", "Invert", "Clear"], false);
        }
        if s.ws.as_ref().is_some_and(|ws| ws.skew_editing()) {
            f.section("Bake skew map");
            f.hint("Rays leave white areas straight. Settings: Baking panel.");
            f.buttons("skew-map", &["Done", "Clear"], false);
        }
        f.section(&format!("Tool \u{b7} {}", tool.label()));
        match tool {
            ToolKind::PolygonFill => {
                let modes: Vec<String> = FillMode::ALL.iter().map(|m| m.label().into()).collect();
                let i = FillMode::ALL
                    .iter()
                    .position(|&m| m == p.tools.fill_mode)
                    .unwrap_or(0);
                f.dropdown("fill-mode", "Select", modes, i);
                f.segmented(
                    "fill-erase",
                    "Mode",
                    &["Fill", "Erase"],
                    p.tools.fill_erase as usize,
                );
                f.unit("opacity", "Opacity", b.opacity);
                f.hint("Ctrl swaps Fill and Erase.");
            }
            ToolKind::Clone => {
                f.hint(match s.clone_source {
                    Some(_) => "Source set. Ctrl+click to move it.",
                    None => "Ctrl+click to set the source.",
                });
                f.check(
                    "clone-aligned",
                    "Aligned",
                    "Keep the offset between strokes",
                    p.tools.clone_aligned,
                );
                f.check(
                    "sample-all",
                    "Sample",
                    "All layers below",
                    p.tools.sample_all,
                );
            }
            ToolKind::Smudge => {
                f.check(
                    "sample-all",
                    "Sample",
                    "All layers below",
                    p.tools.sample_all,
                );
            }
            ToolKind::Blur => {
                let r = p.tools.blur_radius;
                f.slider(
                    "blur-radius",
                    "Radius",
                    r,
                    (0.05, 2.0),
                    format!("{r:.2}\u{d7}"),
                );
                f.check(
                    "sample-all",
                    "Sample",
                    "All layers below",
                    p.tools.sample_all,
                );
            }
            ToolKind::Eyedropper => {
                f.hint("Picks base color, roughness and metallic.");
            }
            ToolKind::Particles => {
                use cadmium_core::particles::{DIRECTIONS, PRESETS};
                let pt = p.particles;
                let mut presets: Vec<String> = PRESETS.iter().map(|(n, _)| (*n).into()).collect();
                let i = PRESETS.iter().position(|(_, preset)| *preset == pt);
                if i.is_none() {
                    presets.push("Custom".into());
                }
                f.dropdown("pt-preset", "Preset", presets, i.unwrap_or(PRESETS.len()));
                f.slider(
                    "pt-count",
                    "Particles",
                    pt.count as f32,
                    (1.0, cadmium_core::particles::MAX_PARTICLES as f32),
                    format!("{}", pt.count),
                );
                f.slider(
                    "pt-size",
                    "Size",
                    pt.size,
                    (0.01, 1.0),
                    format!("{:.0}%", pt.size * 100.0),
                );
                f.slider(
                    "pt-life",
                    "Life",
                    pt.life,
                    (0.5, 60.0),
                    format!("{:.1} radii", pt.life),
                );
                let mut directions: Vec<String> =
                    DIRECTIONS.iter().map(|(n, _)| (*n).into()).collect();
                let d = DIRECTIONS.iter().position(|(_, d)| *d == pt.direction);
                if d.is_none() {
                    directions.push("Custom".into());
                }
                f.dropdown(
                    "pt-direction",
                    "Direction",
                    directions,
                    d.unwrap_or(DIRECTIONS.len()),
                );
                f.unit("pt-pull", "Pull", pt.pull);
                f.unit("pt-spread", "Spread", pt.spread);
                f.unit("pt-wander", "Wander", pt.wander);
                f.unit("pt-taper", "End size", pt.taper);
                f.unit("pt-fade", "End flow", pt.fade);
                f.hint("Particles start from the brush's area.");
            }
            ToolKind::Path => {
                let path = s.active_path().and_then(|index| {
                    let ws = s.ws.as_ref()?;
                    ws.paths().into_iter().find(|(i, _)| *i == index)
                });
                match path {
                    Some((_, path)) => {
                        let n = path.points.len();
                        f.info(
                            "Path",
                            &format!("{n} point{}", if n == 1 { "" } else { "s" }),
                        );
                        f.check("path-closed", "Shape", "Closed", path.closed)
                            .enabled_if(n > 2);
                        let (names, at) = s.path_list();
                        if names.len() > 1 {
                            let names = names.into_iter().map(|(_, n)| n).collect();
                            f.dropdown("path-list", "Edits", names, at.unwrap_or(0));
                        }
                        path_kind_rows(s, &mut f, path.is_loop());
                        if let Some((path, k)) = s.selected_path_point() {
                            let point = &path.points[k];
                            f.section(&format!("Point {} of {n}", k + 1));
                            f.log_slider(
                                "path-size",
                                "Size",
                                point.size,
                                (0.05, 5.0),
                                format!("{:.0}%", point.size * 100.0),
                            );
                            f.unit("path-opacity", "Opacity", point.opacity);
                            let shapes: Vec<&str> =
                                PointShape::ALL.iter().map(|p| p.label()).collect();
                            let shape = PointShape::of(point);
                            let at = PointShape::ALL.iter().position(|p| *p == shape);
                            f.segmented("path-shape", "Curve", &shapes, at.unwrap_or(0));
                            if shape == PointShape::Handle {
                                f.hint(
                                    "Drag either end of the handle on the model to bend the curve.",
                                );
                            }
                        }
                        f.buttons("path-edit", &["Delete point", "Finish"], false);
                        f.buttons("path-all", &["Use this brush", "Delete path"], false);
                        f.buttons("path-more", &["Duplicate", "Reverse"], false);
                        f.hint("Click to add a point after the selected one. \u{201c}Use this brush\u{201d} gives the path the brush and material below.");
                    }
                    None => {
                        let (names, _) = s.path_list();
                        if !names.is_empty() {
                            let names = std::iter::once("Edit a path\u{2026}".to_owned())
                                .chain(names.into_iter().map(|(_, n)| n))
                                .collect();
                            f.dropdown("path-pick", "Edits", names, 0);
                        }
                        path_kind_rows(s, &mut f, false);
                        f.hint("Click the model to add points, or an existing path's point to edit it.");
                    }
                }
            }
            _ => {}
        }
        if tool == ToolKind::Eyedropper {
            return f;
        }
        // (A tool without settings of its own needs no title.)
        if f.rows
            .last()
            .is_some_and(|r| r.kind == crate::form::RowKind::Section)
        {
            f.rows.pop();
        }
        if tool == ToolKind::Projection {
            self.projection_section(s, &mut f);
        }
        // What is changed all the time comes first (the brush's size, then what it paints), and
        // what is set now and then after it, folded.
        if tool.uses_brush() {
            self.brush_section(s, &mut f);
        }
        Self::deposit_section(s, &mut f);
        if tool.uses_brush() {
            self.brush_details(s, &mut f);
            self.stencil_section(s, &mut f);
        }
        f
    }

    /// What a stroke leaves: the material, or the paint of a mask.
    fn deposit_section(s: &Session, f: &mut Form) {
        let p = &s.settings.paint;
        let tool = p.tool;
        let mask_target = s.ws.as_ref().is_some_and(|w| w.active_effect.is_some());
        if mask_target {
            f.section("Mask paint");
            f.segmented(
                "mask-value",
                "Paint with",
                &["White (show)", "Black (hide)"],
                (p.mask_value < 0.5) as usize,
            );
            swap_hint(s, f);
            return;
        }
        if tool.deposits_material() {
            f.section("Material");
            f.color("base-color", "Base color", p.base_color)
                .toggled(p.use_base_color);
            f.unit("roughness", "Roughness", p.roughness)
                .toggled(p.use_roughness);
            f.unit("metallic", "Metallic", p.metallic)
                .toggled(p.use_metallic);
            f.slider(
                "height",
                "Height",
                p.height,
                (-1.0, 1.0),
                format!("{:.2}", p.height),
            )
            .toggled(p.use_height);
            f.slider(
                "normal-x",
                "Normal x",
                p.normal_tilt[0],
                (-0.95, 0.95),
                format!("{:.2}", p.normal_tilt[0]),
            )
            .toggled(p.use_normal);
            f.slider(
                "normal-y",
                "Normal y",
                p.normal_tilt[1],
                (-0.95, 0.95),
                format!("{:.2}", p.normal_tilt[1]),
            )
            .enabled_if(p.use_normal)
            .under_toggle();
            f.unit("paint-opacity", "Opacity", p.opacity)
                .toggled(p.use_opacity);
            f.color("emissive", "Emissive", p.emissive)
                .toggled(p.use_emissive);
            for c in other_channels(s) {
                let o = p.other(c);
                let id = format!("other.{}", channel_key(c));
                match c.is_color() {
                    true => f.color(&id, s.channel_name(c), [o.value[0], o.value[1], o.value[2]]),
                    false => {
                        let v = o.value[0];
                        f.slider(&id, s.channel_name(c), v, (0.0, 1.0), channel_text(c, v))
                    }
                }
                .toggled(o.on);
            }
            let presets: Vec<String> = std::iter::once("Choose\u{2026}".to_owned())
                .chain(MATERIAL_PRESETS.iter().map(|(n, ..)| (*n).to_owned()))
                .collect();
            f.dropdown("material-preset", "Presets", presets, 0);
            if p.use_height {
                f.hint("Height is mixed into the exported normal map.");
            }
        } else {
            // (These move or soften what the layer has: they need no values.)
            f.section("Channels");
            f.check("base-color", "Base color", "", p.use_base_color);
            f.check("use-roughness", "Roughness", "", p.use_roughness);
            f.check("use-metallic", "Metallic", "", p.use_metallic);
            f.check("use-height", "Height", "", p.use_height);
            f.check("use-normal", "Normal", "", p.use_normal);
            f.check("use-opacity", "Opacity", "", p.use_opacity);
            f.check("use-emissive", "Emissive", "", p.use_emissive);
            for c in other_channels(s) {
                let id = format!("other.{}", channel_key(c));
                f.check(&id, s.channel_name(c), "", p.other(c).on);
            }
        }
    }

    /// Thumbnails of "no image" plus the project's images, and the index of `selected`.
    fn image_picker(
        &mut self,
        s: &Session,
        f: &mut Form,
        id: &str,
        selected: Option<cadmium_painting::ResourceId>,
    ) {
        let mut images = vec![Picture::default()];
        let mut index = 0;
        for (k, (rid, _)) in s.image_resources().iter().enumerate() {
            if Some(*rid) == selected {
                index = k + 1;
            }
            let thumb = match self.thumbs.get(rid) {
                Some(t) => t.clone(),
                None => {
                    let t = picture(s, *rid, 64).unwrap_or_default();
                    self.thumbs.insert(*rid, t.clone());
                    t
                }
            };
            images.push(thumb);
        }
        f.images(id, images, index);
    }

    fn projection_section(&mut self, s: &Session, f: &mut Form) {
        f.section("Projection");
        f.hint(
            "Paints the images as they lie on screen. Channels without one use the material below.",
        );
        let names: Vec<String> = PROJECTED
            .iter()
            .map(|c| {
                if s.projection.images.contains_key(c) {
                    format!("{} \u{25cf}", c.display_name())
                } else {
                    c.display_name().to_owned()
                }
            })
            .collect();
        let k = self.projection_channel.min(PROJECTED.len() - 1);
        f.dropdown("proj.channel", "Channel", names, k);
        let selected = s.projection.images.get(&PROJECTED[k]).copied();
        self.image_picker(s, f, "proj.image", selected);
        f.buttons("proj.import", &["Import image\u{2026}"], false);
        f.segmented(
            "proj.space",
            "Space",
            &["Screen", "Brush"],
            (s.projection.space == cadmium_painting::ProjectionSpace::Brush) as usize,
        );
        placement_rows(f, "proj", &s.projection.placement);
        f.buttons("proj.fit", &["Fit to view", "Reset"], false);
        f.hint("Hold S: drag to move, right-drag to rotate, scroll to scale.");
    }

    fn stencil_section(&mut self, s: &Session, f: &mut Form) {
        f.seldom("Stencil", if s.stencil_enabled { "On" } else { "" });
        f.check(
            "st.enabled",
            "",
            "Mask strokes with an image",
            s.stencil_enabled,
        );
        if !s.stencil_enabled {
            return;
        }
        self.image_picker(s, f, "st.image", s.stencil_image);
        f.buttons("st.import", &["Import image\u{2026}"], false);
        if s.stencil_image.is_none() {
            f.hint("Choose an image: paint passes where it is light.");
            return;
        }
        f.check("st.invert", "Invert", "", s.stencil_invert);
        placement_rows(f, "st", &s.stencil_placement);
        f.buttons("st.fit", &["Fit to view"], false);
    }

    /// The projection and stencil images over a view; `to_screen` maps view units to screen
    /// points.
    pub fn overlays(
        &mut self,
        s: &Session,
        to_screen: &dyn Fn(glam::Vec2) -> glam::Vec2,
    ) -> Vec<Overlay> {
        self.keep_pictures_current(s);
        let tool = s.settings.paint.tool;
        let mut wanted = Vec::new();
        if tool.uses_brush()
            && let Some(st) = s.stencil()
        {
            wanted.push((st.image, st.placement, 0.4));
        }
        if tool == ToolKind::Projection
            && let Some(id) = s
                .projection
                .images
                .get(&Channel::BaseColor)
                .or_else(|| s.projection.images.values().next())
                .copied()
        {
            wanted.push((id, s.projection.placement, 0.55));
        }
        let mut out = Vec::new();
        for (id, placement, opacity) in wanted {
            let Some(aspect) =
                s.ws.as_ref()
                    .and_then(|ws| ws.images().get(id))
                    .map(|i| i.aspect())
            else {
                continue;
            };
            let image = match self.pictures.get(&id) {
                Some(i) => i.clone(),
                None => {
                    let Some(i) = picture(s, id, 1024) else {
                        continue;
                    };
                    self.pictures.insert(id, i.clone());
                    i
                }
            };
            let c = placement.corners(aspect).map(to_screen);
            let (u, v) = (c[1] - c[0], c[3] - c[0]);
            out.push(Overlay {
                image,
                center: (c[0] + c[2]) * 0.5,
                size: glam::Vec2::new(u.length(), v.length()),
                angle_deg: u.y.atan2(u.x).to_degrees(),
                opacity,
            });
        }
        out
    }

    /// A picture of `alpha` for the alpha grid.
    fn alpha_picture(&mut self, s: &Session, alpha: BrushAlpha) -> Picture {
        if let Some(i) = self.alpha_images.get(&alpha) {
            return i.clone();
        }
        // Only real thumbnails are kept: an imported alpha not loaded yet is retried.
        match alpha_pixels(s, alpha, 48) {
            Some(px) => {
                let i = gray_image(&px, 48);
                self.alpha_images.insert(alpha, i.clone());
                i
            }
            None => gray_image(&vec![0; 48 * 48], 48),
        }
    }

    /// The alphas the grid shows, for the shape slot being changed: `None` is "no shape"
    /// (offered for every shape but the first).
    fn grid_alphas(&self, s: &Session) -> Vec<Option<BrushAlpha>> {
        let b = &s.settings.paint.brush;
        let kind = self
            .alpha_kind
            .unwrap_or_else(|| kind_of(self.slot_alpha(b).unwrap_or(b.alpha)));
        let mut out = Vec::new();
        if self.shape_slot > 0 {
            out.push(None);
        }
        out.extend(
            alpha_choices(s)
                .into_iter()
                .map(|(a, _)| a)
                .filter(|a| kind_of(*a) == kind)
                .map(Some),
        );
        out
    }

    /// The alpha in the shape slot being changed.
    fn slot_alpha(&self, b: &BrushParams) -> Option<BrushAlpha> {
        match self.shape_slot {
            0 => Some(b.alpha),
            k => b.more_alphas.get(k - 1).copied().flatten(),
        }
    }

    /// Which brush it is, how large and how strong.
    fn brush_section(&mut self, s: &Session, f: &mut Form) {
        let p = &s.settings.paint;
        let b = &p.brush;
        let mine = &s.settings.brush_presets;
        f.section("Brush");
        // The stroke it paints, and which brush of the shelf it is.
        let key = serde_json::to_string(b).unwrap_or_default();
        if self.current_stroke.as_ref().is_none_or(|(k, _)| *k != key) {
            self.current_stroke = Some((key, Self::stroke_picture(s, b, 420, 110)));
        }
        if let Some((_, picture)) = &self.current_stroke {
            f.wide(picture.clone());
        }
        let name = brush_library::current(p, mine)
            .and_then(|r| r.get(mine))
            .map_or("Custom", |preset| preset.name.as_str());
        f.info("Brush", name);
        f.buttons(
            "brush-shelf",
            &["All brushes\u{2026}", "Save as\u{2026}"],
            true,
        );

        f.segmented(
            "screen-sized",
            "Size in",
            &["Model", "Real", "Screen"],
            if p.screen_sized {
                2
            } else {
                usize::from(p.real_sized)
            },
        );
        if p.screen_sized {
            f.slider(
                "screen-size",
                "Size",
                p.screen_size,
                (1.0, 400.0),
                format!("{:.0} pt", p.screen_size),
            );
        } else if p.real_sized {
            let shown = s.length_unit().write(f64::from(p.real_size));
            f.text("real-size-text", "Width", &shown);
            f.log_slider("real-size", " ", p.real_size, REAL_SIZE_SLIDER, shown);
        } else {
            f.log_slider(
                "size",
                "Size",
                p.size,
                (0.001, 0.5),
                format!("{:.1}%", p.size * 100.0),
            );
            f.info("", &format!("{} across", s.length(2.0 * s.brush_radius())));
        }
        f.unit("hardness", "Hardness", b.hardness);
        f.slider(
            "flow",
            "Flow",
            b.flow,
            (0.01, 1.0),
            format!("{:.2}", b.flow),
        );
        f.slider(
            "opacity",
            "Opacity",
            b.opacity,
            (0.01, 1.0),
            format!("{:.2}", b.opacity),
        );
    }

    /// The rest of the brush: its shapes and how it moves. Folded, each section says what is out
    /// of the ordinary in it.
    fn brush_details(&mut self, s: &Session, f: &mut Form) {
        let p = &s.settings.paint;
        let b = &p.brush;
        // Its shapes.
        let slot = self.shape_slot.min(3);
        let chosen = self.slot_alpha(b);
        let library = s.ws.as_ref().map(|ws| ws.alphas().clone());
        let stamp_key = format!(
            "{chosen:?}/{}/{}/{}",
            b.hardness.to_bits(),
            b.aspect.to_bits(),
            b.angle_deg.to_bits()
        );
        if self.stamp.as_ref().is_none_or(|(k, _)| *k != stamp_key) {
            let builtins = cadmium_painting::AlphaLibrary::builtins();
            let image = chosen.and_then(|a| library.as_deref().unwrap_or(builtins).get(a));
            let px = match chosen {
                Some(_) => stamp_pixels(b, image, 96),
                None => vec![0; 96 * 96],
            };
            self.stamp = Some((stamp_key, gray_image(&px, 96)));
        }
        let choices = alpha_choices(s);
        let alpha_name = chosen.map_or("None", |c| {
            choices
                .iter()
                .find(|(a, _)| *a == c)
                .map_or("Round", |(_, n)| n.as_str())
        });
        let shapes = 1 + b.more_alphas.iter().flatten().count();
        let now = match shapes {
            1 => alpha_name.to_owned(),
            n => format!("{n} shapes"),
        };
        f.seldom("Shape", &now);
        f.segmented("shape-slot", "Shape", &["1", "2", "3", "4"], slot);
        if let Some((_, img)) = &self.stamp {
            f.stamp(
                img.clone(),
                alpha_name,
                if slot == 0 {
                    ""
                } else {
                    "Each dab takes one shape at random."
                },
            );
        }
        let grid = self.grid_alphas(s);
        let kind = self
            .alpha_kind
            .unwrap_or_else(|| kind_of(chosen.unwrap_or(b.alpha)));
        f.dropdown("alpha-kind", "From", alpha_kinds(), kind);
        let index = grid
            .iter()
            .position(|a| *a == chosen)
            .map_or(-1, |k| k as i32);
        let images = grid
            .iter()
            .map(|a| a.map_or_else(Picture::default, |a| self.alpha_picture(s, a)))
            .collect();
        f.images("alpha", images, 0);
        if let Some(row) = f.rows.last_mut() {
            row.index = index;
        }
        let mut alpha_buttons = vec!["Import alpha\u{2026}"];
        if matches!(chosen, Some(BrushAlpha::Image(_))) {
            alpha_buttons.push("Remove this alpha");
        }
        f.buttons("alpha-actions", &alpha_buttons, false);

        f.slider(
            "angle",
            "Angle",
            b.angle_deg,
            (0.0, 360.0),
            format!("{:.0}\u{b0}", b.angle_deg),
        );
        f.check("follow-path", "", "Follow stroke direction", b.follow_path);
        f.slider(
            "aspect",
            "Aspect",
            b.aspect,
            (0.05, 1.0),
            format!("{:.2}", b.aspect),
        );
        let aligns: Vec<String> = Alignment::ALL.iter().map(|a| a.label().into()).collect();
        let ai = Alignment::ALL
            .iter()
            .position(|&a| a == b.alignment)
            .unwrap_or(0);
        f.dropdown("align", "Align to", aligns, ai);
        f.check("occlusion", "", "No paint-through", b.occlusion);

        let choices = alpha_choices(s);
        let named = |a: BrushAlpha| {
            choices
                .iter()
                .find(|(x, _)| *x == a)
                .map(|(_, n)| n.as_str())
        };
        let grain = match b.grain.texture {
            BrushAlpha::Round => "",
            a => named(a).unwrap_or("On"),
        };
        f.seldom("Grain", grain);
        // A texture under the stamp: none, or one of those that repeat.
        let textures: Vec<Option<BrushAlpha>> = grain_textures(s);
        let at = textures
            .iter()
            .position(|t| t.unwrap_or_default() == b.grain.texture)
            .map_or(-1, |k| k as i32);
        let images = textures
            .iter()
            .map(|t| t.map_or_else(Picture::default, |a| self.alpha_picture(s, a)))
            .collect();
        f.images("grain", images, 0);
        if let Some(row) = f.rows.last_mut() {
            row.index = at;
        }
        if b.grain.texture != BrushAlpha::Round {
            f.unit("grain-depth", "Depth", b.grain.depth);
            f.log_slider(
                "grain-scale",
                "Scale",
                b.grain.scale,
                (0.2, 40.0),
                format!("{:.1} radii", b.grain.scale),
            );
        }
        f.hint("Stays fixed to the surface, like paper under a crayon.");

        let jitter = b.size_jitter.max(b.angle_jitter).max(b.flow_jitter) > 0.0;
        let fades = b.size_fade_in.max(b.size_fade_out) > 0.0
            || b.flow_fade_in.max(b.opacity_fade_out) > 0.0;
        f.seldom(
            "Dynamics",
            &those(&[
                ("jitter", jitter),
                ("scatter", b.scatter > 0.0),
                ("fades", fades),
            ]),
        );
        f.unit("size-jitter", "Size jitter", b.size_jitter);
        f.unit("angle-jitter", "Angle jitter", b.angle_jitter);
        f.unit("flow-jitter", "Flow jitter", b.flow_jitter);
        f.slider(
            "scatter",
            "Scatter",
            b.scatter,
            (0.0, 4.0),
            format!("{:.2}", b.scatter),
        );
        for (id, label, v) in [
            ("size-fade", "Size fade-in", b.size_fade_in),
            ("size-fade-out", "Size fade-out", b.size_fade_out),
            ("flow-fade", "Flow fade-in", b.flow_fade_in),
            ("opacity-fade-out", "Fade out", b.opacity_fade_out),
        ] {
            f.slider(id, label, v, (0.0, 20.0), format!("{v:.1} radii"));
        }
        f.hint("Jitter varies each dab. Fades taper the stroke's ends.");

        let v = b.variation;
        f.seldom(
            "Variation",
            &those(&[
                ("hue", v.hue > 0.0),
                ("saturation", v.saturation > 0.0),
                ("lightness", v.lightness > 0.0),
                ("roughness", v.roughness > 0.0),
                ("height", v.height > 0.0),
            ]),
        );
        f.unit("vary-hue", "Hue", v.hue);
        f.unit("vary-saturation", "Saturation", v.saturation);
        f.unit("vary-lightness", "Lightness", v.lightness);
        f.unit("vary-roughness", "Roughness", v.roughness);
        f.unit("vary-height", "Height", v.height);
        f.hint("Random change per dab.");

        let sym = b.symmetry;
        let copies = format!("{} copies", sym.radial);
        f.seldom(
            "Symmetry",
            &those(&[
                ("X", sym.mirror[0]),
                ("Y", sym.mirror[1]),
                ("Z", sym.mirror[2]),
                (copies.as_str(), sym.radial > 1),
            ]),
        );
        f.check("mirror-0", "Mirror", "X", sym.mirror[0]);
        f.check("mirror-1", "", "Y", sym.mirror[1]);
        f.check("mirror-2", "", "Z", sym.mirror[2]);
        f.slider(
            "radial",
            "Radial",
            sym.radial as f32,
            (1.0, 16.0),
            if sym.radial > 1 {
                format!("{} copies", sym.radial)
            } else {
                "Off".to_owned()
            },
        );
        if sym.radial > 1 {
            f.segmented("axis", "Axis", &["X", "Y", "Z"], sym.axis.min(2) as usize);
        }
        f.segmented(
            "center-mode",
            "Center",
            &["Model", "Custom"],
            p.symmetry_center.is_some() as usize,
        );
        if let Some(c) = p.symmetry_center {
            f.text(
                "center",
                "",
                &format!("{:.3}, {:.3}, {:.3}", c[0], c[1], c[2]),
            );
            f.buttons(
                "center-pick",
                &[if s.picking_symmetry_center {
                    "Click the model\u{2026}"
                } else {
                    "Pick on model"
                }],
                true,
            );
        }

        f.seldom("Stroke", &those(&[("lazy mouse", p.lazy_mouse > 0.0)]));
        f.slider(
            "spacing",
            "Spacing",
            b.spacing,
            (0.02, 2.0),
            format!("{:.2}", b.spacing),
        );
        f.check("smooth", "", "Smooth curves", p.smooth);
        f.slider(
            "lazy",
            "Lazy mouse",
            p.lazy_mouse,
            (0.0, 200.0),
            format!("{:.0} pt", p.lazy_mouse),
        );
        f.slider(
            "backface",
            "Backface",
            b.backface_angle_deg,
            (10.0, 180.0),
            format!("{:.0}\u{b0}", b.backface_angle_deg),
        );
    }

    pub fn brush_edit(&mut self, s: &mut Session, id: &str, v: f32) {
        if let Some(channel) = other_channel(id) {
            change_other(s, channel, |o| (o.on, o.value) = (true, [v; 4]));
            return;
        }
        if let Some(field) = id.strip_prefix("proj.") {
            placement_edit(&mut s.projection.placement, field, v);
            return;
        }
        if let Some(field) = id.strip_prefix("st.") {
            placement_edit(&mut s.stencil_placement, field, v);
            return;
        }
        match id {
            _ if let Some(id) = id.strip_prefix("rb.t.") => {
                return s.edit_ribbon_text(|t| decal_rows::text_edit(t, id, v));
            }
            _ if let Some(id) = id.strip_prefix("rb.") => {
                return s.edit_ribbon(true, |r| decal_rows::ribbon_edit(r, id, v));
            }
            "path-size" => return s.set_path_point_size(10f32.powf(v)),
            "path-opacity" => return s.set_path_point_opacity(v),
            _ => {}
        }
        let p = &mut s.settings.paint;
        let b = &mut p.brush;
        match id {
            "opacity" => b.opacity = v,
            "blur-radius" => p.tools.blur_radius = v,
            "screen-size" => p.screen_size = v.round(),
            "size" => p.size = 10f32.powf(v).clamp(0.001, 0.5),
            "real-size" => p.real_size = 10f32.powf(v).clamp(REAL_SIZE.0, REAL_SIZE.1),
            "hardness" => b.hardness = v,
            "flow" => b.flow = v,
            "angle" => b.angle_deg = v.round(),
            "aspect" => b.aspect = v,
            "size-jitter" => b.size_jitter = v,
            "angle-jitter" => b.angle_jitter = v,
            "flow-jitter" => b.flow_jitter = v,
            "scatter" => b.scatter = v,
            "size-fade" => b.size_fade_in = v,
            "flow-fade" => b.flow_fade_in = v,
            "size-fade-out" => b.size_fade_out = v,
            "opacity-fade-out" => b.opacity_fade_out = v,
            "grain-depth" => b.grain.depth = v,
            "grain-scale" => b.grain.scale = 10f32.powf(v).clamp(0.2, 40.0),
            "vary-hue" => b.variation.hue = v,
            "vary-saturation" => b.variation.saturation = v,
            "vary-lightness" => b.variation.lightness = v,
            "vary-roughness" => b.variation.roughness = v,
            "vary-height" => b.variation.height = v,
            "radial" => b.symmetry.radial = v.round().clamp(1.0, 16.0) as u32,
            "spacing" => b.spacing = v,
            "lazy" => p.lazy_mouse = v.round(),
            "pt-count" => p.particles.count = v.round().max(1.0) as u32,
            "pt-size" => p.particles.size = v,
            "pt-life" => p.particles.life = v,
            "pt-pull" => p.particles.pull = v,
            "pt-spread" => p.particles.spread = v,
            "pt-wander" => p.particles.wander = v,
            "pt-taper" => p.particles.taper = v,
            "pt-fade" => p.particles.fade = v,
            "backface" => b.backface_angle_deg = v.round(),
            "roughness" => p.roughness = v,
            "metallic" => p.metallic = v,
            "height" => p.height = v,
            "normal-x" => p.normal_tilt[0] = v,
            "normal-y" => p.normal_tilt[1] = v,
            "paint-opacity" => p.opacity = v,
            _ => {}
        }
    }

    pub fn brush_act(&mut self, s: &mut Session, id: &str, i: i32) {
        let images = s.image_resources();
        let chosen = |i: i32| {
            (i > 0)
                .then(|| images.get(i as usize - 1).map(|(id, _)| *id))
                .flatten()
        };
        match id {
            "proj.channel" => {
                self.projection_channel = (i.max(0) as usize).min(PROJECTED.len() - 1);
                return;
            }
            "proj.image" => {
                let channel = PROJECTED[self.projection_channel.min(PROJECTED.len() - 1)];
                match chosen(i) {
                    Some(img) => {
                        s.projection.images.insert(channel, img);
                        enable_channel(s, channel);
                    }
                    None => {
                        s.projection.images.remove(&channel);
                    }
                }
                return;
            }
            "proj.import" => {
                let channel = PROJECTED[self.projection_channel.min(PROJECTED.len() - 1)];
                let read_as = cadmium_core::files::read_as_for(Some(channel));
                if let Some(img) = s.import_image_dialog(read_as) {
                    s.projection.images.insert(channel, img);
                    enable_channel(s, channel);
                }
                return;
            }
            "proj.space" => {
                s.projection.space = if i == 1 {
                    cadmium_painting::ProjectionSpace::Brush
                } else {
                    cadmium_painting::ProjectionSpace::Screen
                };
                return;
            }
            "proj.tile" => {
                s.projection.placement.tile = !s.projection.placement.tile;
                return;
            }
            "proj.fit" => {
                let p = &mut s.projection.placement;
                if i == 0 {
                    p.center = [0.0, 0.0];
                    p.scale = 1.0;
                    p.rotation_deg = 0.0;
                } else {
                    *p = Default::default();
                }
                return;
            }
            "st.enabled" => {
                s.stencil_enabled = !s.stencil_enabled;
                return;
            }
            "st.image" => {
                s.stencil_image = chosen(i);
                return;
            }
            "st.import" => {
                if let Some(img) = s.import_image_dialog(cadmium_document::ReadAs::Value) {
                    s.stencil_image = Some(img);
                }
                return;
            }
            "st.invert" => {
                s.stencil_invert = !s.stencil_invert;
                return;
            }
            "st.tile" => {
                s.stencil_placement.tile = !s.stencil_placement.tile;
                return;
            }
            "st.fit" => {
                let p = &mut s.stencil_placement;
                p.center = [0.0, 0.0];
                p.scale = 1.0;
                p.rotation_deg = 0.0;
                return;
            }
            "quick-mask" => {
                match i {
                    0 => s.toggle_quick_mask(),
                    1 => s.invert_quick_mask(),
                    _ => s.clear_quick_mask(),
                }
                return;
            }
            "skew-map" => {
                match i {
                    0 => s.toggle_skew(),
                    _ => s.clear_skew(),
                }
                return;
            }
            "path-closed" => {
                let closed = s.active_path().and_then(|index| {
                    let ws = s.ws.as_ref()?;
                    let (_, path) = ws.paths().into_iter().find(|(i, _)| *i == index)?;
                    Some(path.closed)
                });
                if let Some(closed) = closed {
                    s.set_path_closed(!closed);
                }
                return;
            }
            "path-mode" => {
                if let Some(&tool) = PATH_TOOLS.get(i.max(0) as usize) {
                    s.set_path_tool(tool);
                }
                return;
            }
            "path-kind" => {
                let shape = match i {
                    1 => PathShape::Fill,
                    2 => PathShape::Ribbon {
                        ribbon: s.last_ribbon(),
                    },
                    _ => PathShape::Line,
                };
                s.set_path_shape(shape);
                return;
            }
            "path-list" | "path-pick" => {
                let k = if id == "path-pick" { i - 1 } else { i };
                let (names, _) = s.path_list();
                if let Some((index, _)) = usize::try_from(k).ok().and_then(|k| names.get(k)) {
                    s.select_path(*index, None);
                }
                return;
            }
            "path-more" => {
                if i == 0 {
                    s.duplicate_path();
                } else {
                    s.reverse_path();
                }
                return;
            }
            "rb.picture" => {
                let choice =
                    s.ws.as_ref()
                        .and_then(|ws| decal_rows::ribbon_choice(ws, i));
                match choice {
                    Some(decal_rows::RibbonChoice::Picture(p)) => s.set_ribbon_picture(p),
                    Some(decal_rows::RibbonChoice::Text) => {
                        s.set_ribbon_text(&Default::default());
                    }
                    Some(decal_rows::RibbonChoice::Import) => {
                        if let Some(id) = s.import_image_dialog(Default::default()) {
                            s.set_ribbon_picture(TextureSource::Image(id));
                        }
                    }
                    None => {}
                }
                return;
            }
            _ if let Some(id) = id.strip_prefix("rb.t.") => {
                s.edit_ribbon_text(|t| decal_rows::text_act(t, id, i));
                s.seal_edit();
                return;
            }
            _ if let Some(id) = id.strip_prefix("rb.") => {
                s.edit_ribbon(false, |r| decal_rows::ribbon_act(r, id, i));
                return;
            }
            "path-shape" => {
                if let Some(&shape) = PointShape::ALL.get(i.max(0) as usize) {
                    s.set_path_point_shape(shape);
                }
                return;
            }
            "path-edit" => {
                if i == 0 {
                    s.delete_path_point();
                } else {
                    s.finish_path();
                }
                return;
            }
            "path-all" => {
                if i == 0 {
                    s.rebrush_path();
                } else {
                    s.delete_path();
                }
                return;
            }
            _ => {}
        }
        let p = &mut s.settings.paint;
        match id {
            "fill-mode" => {
                if let Some(&m) = FillMode::ALL.get(i as usize) {
                    p.tools.fill_mode = m;
                }
            }
            "fill-erase" => p.tools.fill_erase = i == 1,
            "pt-preset" => {
                if let Some((_, preset)) = cadmium_core::particles::PRESETS.get(i.max(0) as usize) {
                    p.particles = *preset;
                }
            }
            "pt-direction" => {
                if let Some((_, d)) = cadmium_core::particles::DIRECTIONS.get(i.max(0) as usize) {
                    p.particles.direction = *d;
                }
            }
            "clone-aligned" => p.tools.clone_aligned = !p.tools.clone_aligned,
            "sample-all" => p.tools.sample_all = !p.tools.sample_all,
            "brush-shelf" => {
                if i == 1 {
                    self.brushes_act(s, "save-start", 0);
                }
                self.show_panel = Some(cadmium_core::layout::PanelKind::Brushes);
            }
            "shape-slot" => {
                self.shape_slot = i.clamp(0, 3) as usize;
                self.alpha_kind = None;
            }
            "alpha-kind" => self.alpha_kind = Some(i.max(0) as usize),
            "alpha" => {
                if let Some(a) = self.grid_alphas(s).get(i.max(0) as usize) {
                    self.set_slot(s, *a);
                }
            }
            "alpha-actions" => match i {
                0 => {
                    // (The import takes the brush's first shape: it goes where it was asked for.)
                    let first = s.settings.paint.brush.alpha;
                    s.import_alpha_dialog();
                    let imported = s.settings.paint.brush.alpha;
                    if imported != first {
                        if self.shape_slot > 0 {
                            s.settings.paint.brush.alpha = first;
                        }
                        self.set_slot(s, Some(imported));
                        self.alpha_kind = None;
                    }
                    self.alpha_images.clear();
                }
                _ => {
                    if let Some(BrushAlpha::Image(id)) = self.slot_alpha(&s.settings.paint.brush) {
                        s.remove_alpha(id);
                        self.alpha_images.clear();
                    }
                }
            },
            "grain" => {
                if let Some(t) = grain_textures(s).get(i.max(0) as usize) {
                    s.settings.paint.brush.grain.texture = t.unwrap_or_default();
                }
            }
            "smooth" => p.smooth = !p.smooth,
            "screen-sized" => {
                // (As large as it was, when it starts to have a real size.)
                if i == 1 && !p.real_sized {
                    let unit = s.ws.as_ref().map_or(1.0, |w| w.project.unit);
                    let wide = (2.0 * f64::from(s.brush_radius()) * unit) as f32;
                    s.settings.paint.real_size = wide.clamp(REAL_SIZE.0, REAL_SIZE.1);
                }
                let p = &mut s.settings.paint;
                p.screen_sized = i == 2;
                if i < 2 {
                    p.real_sized = i == 1;
                }
            }
            "follow-path" => p.brush.follow_path = !p.brush.follow_path,
            "align" => {
                if let Some(&a) = Alignment::ALL.get(i as usize) {
                    p.brush.alignment = a;
                }
            }
            "occlusion" => p.brush.occlusion = !p.brush.occlusion,
            "mirror-0" | "mirror-1" | "mirror-2" => {
                let k = id.as_bytes()[7] as usize - b'0' as usize;
                p.brush.symmetry.mirror[k] = !p.brush.symmetry.mirror[k];
            }
            "axis" => p.brush.symmetry.axis = i.clamp(0, 2) as u8,
            "center-mode" => {
                let center = s.symmetry_center().map_or([0.0; 3], |c| c.to_array());
                s.settings.paint.symmetry_center = (i == 1).then_some(center);
            }
            "center-pick" => s.picking_symmetry_center = !s.picking_symmetry_center,
            "mask-value" => p.mask_value = if i == 1 { 0.0 } else { 1.0 },
            "base-color" => p.use_base_color = !p.use_base_color,
            "roughness" | "use-roughness" => p.use_roughness = !p.use_roughness,
            "metallic" | "use-metallic" => p.use_metallic = !p.use_metallic,
            "height" | "use-height" => p.use_height = !p.use_height,
            "normal-x" | "use-normal" => p.use_normal = !p.use_normal,
            "paint-opacity" | "use-opacity" => p.use_opacity = !p.use_opacity,
            "emissive" | "use-emissive" => p.use_emissive = !p.use_emissive,
            _ if other_channel(id).is_some() => {
                if let Some(channel) = other_channel(id) {
                    change_other(s, channel, |o| o.on = !o.on);
                }
            }
            "material-preset" if i > 0 => {
                if let Some((_, srgb, rough, metal)) = MATERIAL_PRESETS.get(i as usize - 1) {
                    p.base_color =
                        srgb.map(|v| cadmium_material::color::srgb_to_linear(v as f32 / 255.0));
                    p.roughness = *rough;
                    p.metallic = *metal;
                    p.use_base_color = true;
                    p.use_roughness = true;
                    p.use_metallic = true;
                }
            }
            _ => {}
        }
    }

    pub fn brush_text(&mut self, s: &mut Session, id: &str, text: &str) {
        match id {
            "rb.t.text" if text.trim().is_empty() => {}
            "rb.t.text" => s.edit_ribbon_text(|t| text.clone_into(&mut t.text)),
            _ if matches!(id, "base-color" | "emissive") || other_channel(id).is_some() => {
                match cadmium_core::colors::parse_hex(text) {
                    Some(c) => self.brush_color(s, id, c),
                    None => s.notify(Level::Warn, format!("\u{201c}{text}\u{201d} is not a #RRGGBB color.")),
                }
            }
            "real-size-text" => match s.length_unit().read(text) {
                Some(v) => {
                    s.settings.paint.real_size = (v as f32).clamp(REAL_SIZE.0, REAL_SIZE.1);
                }
                None => s.notify(Level::Warn, format!("\u{201c}{text}\u{201d} is not a length.")),
            },
            "center" => match parse_position(text) {
                Some(center) => s.settings.paint.symmetry_center = Some(center),
                None => s.notify(
                    Level::Warn,
                    format!("\u{201c}{text}\u{201d} is not a position: type three numbers, like 0, 1.5, 0."),
                ),
            },
            _ => {}
        }
    }

    /// Puts `alpha` into the shape slot being changed (`None` empties it; the first shape is
    /// never empty).
    fn set_slot(&mut self, s: &mut Session, alpha: Option<BrushAlpha>) {
        let b = &mut s.settings.paint.brush;
        match (self.shape_slot, alpha) {
            (0, Some(a)) => b.alpha = a,
            (0, None) => {}
            (k, a) => {
                if let Some(slot) = b.more_alphas.get_mut(k - 1) {
                    *slot = a;
                }
            }
        }
    }

    pub fn brush_color(&mut self, s: &mut Session, id: &str, c: [f32; 3]) {
        if let Some(channel) = other_channel(id) {
            change_other(s, channel, |o| {
                (o.on, o.value) = (true, [c[0], c[1], c[2], 1.0]);
            });
            return;
        }
        let p = &mut s.settings.paint;
        match id {
            "base-color" => {
                p.base_color = c;
                p.use_base_color = true;
            }
            "emissive" => {
                p.emissive = c;
                p.use_emissive = true;
            }
            _ => {}
        }
    }
}

// ----- Layer -----------------------------------------------------------------------------------

/// The selected layer of the active Texture Set.
fn selected_layer(s: &Session) -> Option<Layer> {
    let ws = s.ws.as_ref()?;
    let set = &ws.project.texture_sets[ws.active_set];
    ws.active_layer.and_then(|id| set.layer(id)).cloned()
}

/// Where `id` sits: its parent, its index among its siblings and their count.
fn position_of(
    layers: &[Layer],
    parent: Option<LayerId>,
    id: LayerId,
) -> Option<(Option<LayerId>, usize, usize)> {
    for (i, l) in layers.iter().enumerate() {
        if l.id == id {
            return Some((parent, i, layers.len()));
        }
        if let LayerContent::Group { children } = &l.content
            && let Some(found) = position_of(children, Some(l.id), id)
        {
            return Some(found);
        }
    }
    None
}

fn generator_rows(f: &mut Form, g: &Generator, picking: Option<usize>) {
    let breakup = |f: &mut Form, b: &Breakup| {
        f.unit("b.amount", "Breakup", b.amount);
        f.log_slider(
            "b.scale",
            "Noise scale",
            b.scale,
            (0.005, 0.5),
            format!("{:.3}", b.scale),
        );
        f.text("b.seed", "Seed", &b.seed.to_string());
    };
    let direction = |f: &mut Form, d: [f32; 3]| {
        let i = DIRECTIONS.iter().position(|(_, x)| *x == d);
        let mut options: Vec<String> = DIRECTIONS.iter().map(|(n, _)| (*n).to_owned()).collect();
        if i.is_none() {
            options.push("Custom".into());
        }
        f.dropdown(
            "g.direction",
            "Direction",
            options,
            i.unwrap_or(DIRECTIONS.len()),
        );
    };
    match g {
        Generator::EdgeWear(p) => {
            f.unit("g.level", "Level", p.level);
            f.unit("g.contrast", "Contrast", p.contrast);
            breakup(f, &p.breakup);
        }
        Generator::Dirt(p) => {
            f.unit("g.level", "Level", p.level);
            f.unit("g.contrast", "Contrast", p.contrast);
            f.unit("g.cavity", "Cavity", p.cavity_weight);
            breakup(f, &p.breakup);
        }
        Generator::Directional(p) => {
            direction(f, p.direction);
            f.unit("g.level", "Level", p.level);
            f.unit("g.contrast", "Contrast", p.contrast);
            breakup(f, &p.breakup);
        }
        Generator::Gradient(p) => {
            direction(f, p.direction);
            f.unit("g.start", "Start", p.start);
            f.unit("g.end", "End", p.end);
            breakup(f, &p.breakup);
        }
        Generator::Noise(p) => {
            f.log_slider(
                "g.scale",
                "Scale",
                p.scale,
                (0.005, 0.5),
                format!("{:.3}", p.scale),
            );
            f.slider(
                "g.octaves",
                "Detail",
                p.octaves as f32,
                (1.0, 8.0),
                p.octaves.to_string(),
            );
            f.unit("g.level", "Level", p.level);
            f.unit("g.contrast", "Contrast", p.contrast);
            f.segmented(
                "g.style",
                "Style",
                &cadmium_procedural::NoiseStyle::ALL.map(|x| x.label()),
                p.style.index() as usize,
            );
            f.text("g.seed", "Seed", &p.seed.to_string());
        }
        Generator::Cellular(p) => {
            f.segmented(
                "g.mode",
                "Pattern",
                &cadmium_procedural::CellMode::ALL.map(|x| x.label()),
                p.mode.index() as usize,
            );
            f.log_slider(
                "g.scale",
                "Cell size",
                p.scale,
                (0.005, 0.5),
                format!("{:.3}", p.scale),
            );
            f.unit("g.jitter", "Irregularity", p.jitter);
            f.unit("g.level", "Level", p.level);
            f.unit("g.contrast", "Contrast", p.contrast);
            f.text("g.seed", "Seed", &p.seed.to_string());
        }
        Generator::Scratches(p) => {
            direction(f, p.direction);
            f.slider(
                "g.length",
                "Length",
                p.length,
                (1.0, 40.0),
                format!("{:.0}\u{d7}", p.length),
            );
            f.log_slider(
                "g.scale",
                "Spacing",
                p.scale,
                (0.005, 0.5),
                format!("{:.3}", p.scale),
            );
            f.unit("g.density", "Density", p.density);
            f.unit("g.width", "Width", p.width);
            f.text("g.seed", "Seed", &p.seed.to_string());
        }
        Generator::MeshMap(p) => {
            f.dropdown(
                "g.map",
                "Map",
                cadmium_procedural::MeshMapInput::ALL
                    .iter()
                    .map(|m| m.label().to_owned())
                    .collect(),
                p.map.index() as usize,
            );
            f.check("g.invert", "", "Invert", p.invert);
            f.unit("g.level", "Level", p.level);
            f.unit("g.contrast", "Contrast", p.contrast);
        }
        Generator::ColorSelection(p) => {
            let n = (p.count as usize).min(cadmium_procedural::MAX_SELECTED_COLORS);
            for k in 0..n {
                let rgb = p.colors[k];
                f.color(
                    &format!("cs.color.{k}"),
                    &format!("Color {}", k + 1),
                    rgb.map(cadmium_material::color::srgb_to_linear),
                );
                let pick = if picking == Some(k) {
                    "Click the model\u{2026}"
                } else {
                    "Pick"
                };
                f.buttons(&format!("cs.btn.{k}"), &[pick, "Remove"], true);
            }
            if n < cadmium_procedural::MAX_SELECTED_COLORS {
                f.buttons("cs.add", &["Add color"], false);
            }
            if n == 0 {
                f.hint("Selects by color in the baked ID map (Baking, \u{201c}ID from\u{201d}).");
            }
            f.slider(
                "cs.tolerance",
                "Tolerance",
                p.tolerance,
                (0.0, 0.5),
                format!("{:.2}", p.tolerance),
            );
            f.slider(
                "cs.softness",
                "Softness",
                p.softness,
                (0.0, 0.5),
                format!("{:.2}", p.softness),
            );
        }
    }
}

fn generator_edit(g: &mut Generator, id: &str, v: f32) {
    let breakup = |b: &mut Breakup| match id {
        "b.amount" => b.amount = v,
        "b.scale" => b.scale = 10f32.powf(v),
        _ => {}
    };
    match g {
        Generator::EdgeWear(p) => match id {
            "g.level" => p.level = v,
            "g.contrast" => p.contrast = v,
            _ => breakup(&mut p.breakup),
        },
        Generator::Dirt(p) => match id {
            "g.level" => p.level = v,
            "g.contrast" => p.contrast = v,
            "g.cavity" => p.cavity_weight = v,
            _ => breakup(&mut p.breakup),
        },
        Generator::Directional(p) => match id {
            "g.level" => p.level = v,
            "g.contrast" => p.contrast = v,
            _ => breakup(&mut p.breakup),
        },
        Generator::Gradient(p) => match id {
            "g.start" => p.start = v,
            "g.end" => p.end = v,
            _ => breakup(&mut p.breakup),
        },
        Generator::Noise(p) => match id {
            "g.scale" => p.scale = 10f32.powf(v),
            "g.octaves" => p.octaves = v.round().clamp(1.0, 8.0) as u32,
            "g.level" => p.level = v,
            "g.contrast" => p.contrast = v,
            _ => {}
        },
        Generator::ColorSelection(p) => match id {
            "cs.tolerance" => p.tolerance = v,
            "cs.softness" => p.softness = v,
            _ => {}
        },
        Generator::Cellular(p) => match id {
            "g.scale" => p.scale = 10f32.powf(v),
            "g.jitter" => p.jitter = v,
            "g.level" => p.level = v,
            "g.contrast" => p.contrast = v,
            _ => {}
        },
        Generator::Scratches(p) => match id {
            "g.length" => p.length = v.clamp(1.0, 40.0),
            "g.scale" => p.scale = 10f32.powf(v),
            "g.density" => p.density = v,
            "g.width" => p.width = v,
            _ => {}
        },
        Generator::MeshMap(p) => match id {
            "g.level" => p.level = v,
            "g.contrast" => p.contrast = v,
            _ => {}
        },
    }
}

/// Dropdown, segmented and check box rows of generators.
fn generator_act(g: &mut Generator, id: &str, i: usize) {
    use cadmium_procedural::{CellMode, MeshMapInput, NoiseStyle};
    match (g, id) {
        (Generator::Noise(p), "g.style") => p.style = NoiseStyle::ALL[i.min(2)],
        (Generator::Cellular(p), "g.mode") => p.mode = CellMode::ALL[i.min(2)],
        (Generator::MeshMap(p), "g.map") => p.map = MeshMapInput::ALL[i.min(2)],
        (Generator::MeshMap(p), "g.invert") => p.invert = !p.invert,
        _ => {}
    }
}

fn set_seed(g: &mut Generator, seed: u32) {
    match g {
        Generator::EdgeWear(p) => p.breakup.seed = seed,
        Generator::Dirt(p) => p.breakup.seed = seed,
        Generator::Directional(p) => p.breakup.seed = seed,
        Generator::Gradient(p) => p.breakup.seed = seed,
        Generator::Noise(p) => p.seed = seed,
        Generator::Cellular(p) => p.seed = seed,
        Generator::Scratches(p) => p.seed = seed,
        Generator::ColorSelection(_) | Generator::MeshMap(_) => {}
    }
}

fn set_direction(g: &mut Generator, d: [f32; 3]) {
    match g {
        Generator::Directional(p) => p.direction = d,
        Generator::Gradient(p) => p.direction = d,
        Generator::Scratches(p) => p.direction = d,
        _ => {}
    }
}

/// The parts a Texture Set has.
struct PartNames {
    of: (u64, usize),
    /// Path and name of each object.
    objects: Vec<(String, String)>,
    tiles: Vec<u32>,
}

/// Most objects listed to be ticked; the others are picked in the view.
const MOST_PARTS: usize = 100;

/// How the channels a layer treats differently are mixed, in words.
fn mixes(project: &cadmium_document::Project, props: &LayerProps) -> String {
    let one = |(c, m): (&Channel, &cadmium_document::ChannelMix)| {
        let mut words = Vec::new();
        if m.opacity < 1.0 {
            words.push(pct(m.opacity));
        }
        words.extend(m.blend.map(|b| b.label().to_owned()));
        if !m.visible {
            words = vec!["off".into()];
        }
        format!("{} {}", project.channel_name(*c), words.join(", "))
    };
    let all: Vec<String> = props.channels.iter().map(one).collect();
    all.join(" \u{b7} ")
}

impl Panels {
    /// The selected layers' properties.
    pub fn build_layer(&mut self, s: &Session) -> Form {
        let Some(ws) = &s.ws else {
            return Form::default();
        };
        let several = ws.selected_layers().len();
        let mut f = if several > 1 {
            Self::several_form(s, several)
        } else {
            let mut f = self.layer_form(s);
            self.parts_rows(&mut f, s, ws);
            f
        };
        let set = &ws.project.texture_sets[ws.active_set];
        let Some((layer, lock)) = ws
            .active_layer
            .and_then(|l| Some((l, set.lock_on(l)?)))
            .filter(|_| !f.rows.is_empty())
        else {
            return f;
        };
        for row in &mut f.rows {
            row.enabled = false;
        }
        let mut top = Form::default();
        if lock.id == layer {
            top.buttons("unlock", &["Unlock"], false);
            top.hint("Layer locked.");
        } else {
            top.hint(&format!(
                "Locked by the group \u{201c}{}\u{201d}.",
                lock.props.name
            ));
        }
        f.rows.splice(1..1, top.rows);
        f
    }

    /// What can be done with several layers at once.
    fn several_form(s: &Session, count: usize) -> Form {
        let mut f = Form::default();
        let Some(layer) = selected_layer(s) else {
            return f;
        };
        f.section(&format!("{count} layers"));
        Self::blend_rows(&mut f, &layer.props, layer.is_group());
        f.buttons(
            "several",
            &["Group", "Duplicate", "Flatten", "Delete"],
            false,
        );
        f
    }

    /// A layer's opacity and blend mode.
    fn blend_rows(f: &mut Form, props: &LayerProps, group: bool) {
        f.slider(
            "opacity",
            "Opacity",
            props.opacity,
            (0.0, 1.0),
            pct(props.opacity),
        );
        let modes = BlendMode::choices(group);
        let blends = modes.iter().map(|b| b.label_for(group).to_owned());
        let bi = modes.iter().position(|&b| b == props.blend);
        f.dropdown("blend", "Blend", blends.collect(), bi.unwrap_or(0));
        match props.blend {
            BlendMode::Hue | BlendMode::Saturation | BlendMode::Color => {
                f.hint("Affects color channels only.");
            }
            BlendMode::Isolated if group => {
                f.hint("Layers blend with each other, not with what is below the group.");
            }
            _ => {}
        }
    }

    /// The opacity and blend mode of a layer, or of one channel of it.
    fn mix_rows(
        &mut self,
        f: &mut Form,
        project: &cadmium_document::Project,
        channels: &[Channel],
        props: &LayerProps,
        group: bool,
    ) {
        let shown = self.mix_channel.filter(|c| channels.contains(c));
        let names = std::iter::once("All".to_owned())
            .chain(channels.iter().map(|&c| project.channel_name(c).to_owned()))
            .collect();
        let at = shown.and_then(|s| channels.iter().position(|&c| c == s));
        f.dropdown("mix-channel", "Channels", names, at.map_or(0, |k| k + 1));
        match shown {
            None => Self::blend_rows(f, props, group),
            Some(c) => {
                let mix = props.channels.get(&c).copied().unwrap_or_default();
                f.slider(
                    "mix-opacity",
                    "Opacity",
                    mix.opacity,
                    (0.0, 1.0),
                    pct(mix.opacity),
                )
                .toggled(mix.visible);
                // (Normals only blend one way.)
                if c != Channel::Normal {
                    let modes = BlendMode::choices(group);
                    let own = props.blend.label_for(group);
                    let names = std::iter::once(format!("As the layer ({own})"))
                        .chain(modes.iter().map(|b| b.label_for(group).to_owned()))
                        .collect();
                    let at = mix.blend.and_then(|b| modes.iter().position(|&x| x == b));
                    f.dropdown("mix-blend", "Blend", names, at.map_or(0, |k| k + 1));
                }
                f.hint("Multiplied by the layer's opacity.");
            }
        }
        if !props.channels.is_empty() {
            f.hint(&format!("By channel: {}", mixes(project, props)));
        }
    }

    /// The parts of the model the layer is on.
    fn parts_rows(&mut self, f: &mut Form, s: &Session, ws: &cadmium_core::workspace::Workspace) {
        let Some(layer) = selected_layer(s).filter(|l| !l.guide) else {
            return;
        };
        let of = (s.mesh_generation, ws.active_set);
        if self.parts.as_ref().is_none_or(|p| p.of != of) {
            let (objects, tiles) = ws.parts_of_set(ws.active_set);
            let objects = objects.into_iter().map(|o| &ws.scene.objects[o]);
            self.parts = Some(PartNames {
                of,
                objects: objects.map(|o| (o.path.clone(), o.name.clone())).collect(),
                tiles,
            });
        }
        let Some(there) = &self.parts else { return };
        let choice = there.objects.len() > 1 || there.tiles.len() > 1;
        if !choice && layer.parts.is_none() {
            return;
        }
        f.section("Parts of the model");
        let asked = self.parts_mode.filter(|(l, _)| *l == layer.id);
        let mode = match (&layer.parts, asked) {
            (Some(p), _) => Some(p.only),
            (None, Some((_, only))) => Some(only),
            (None, None) => None,
        };
        f.segmented(
            "parts-mode",
            "The layer is",
            &["Everywhere", "Only on", "Not on"],
            match mode {
                None => 0,
                Some(true) => 1,
                Some(false) => 2,
            },
        );
        if mode.is_none() {
            return;
        }
        let parts = layer.parts.clone().unwrap_or_default();
        if there.objects.len() > 1 {
            for (k, (path, name)) in there.objects.iter().take(MOST_PARTS).enumerate() {
                let label = if k == 0 { "Objects" } else { "" };
                let id = format!("part.object.{k}");
                f.check(&id, label, name, parts.objects.contains(path));
            }
            if there.objects.len() > MOST_PARTS {
                f.hint(&format!(
                    "{} more: pick in the view.",
                    there.objects.len() - MOST_PARTS
                ));
            }
        }
        for (k, tile) in there.tiles.iter().enumerate() {
            let label = if k == 0 { "UDIM tiles" } else { "" };
            let id = format!("part.tile.{k}");
            f.check(&id, label, &tile.to_string(), parts.tiles.contains(tile));
        }
        let picking = s.picking_parts == Some(layer.id);
        let pick = if picking { "Done" } else { "Pick in the view" };
        f.buttons("parts-pick", &[pick], false);
        if picking {
            f.hint("Click parts to add or remove them.");
        }
        let painted = layer
            .mask
            .iter()
            .flat_map(|m| &m.effects)
            .any(|e| matches!(e.kind, MaskEffectKind::Paint { .. }));
        if painted || matches!(layer.content, LayerContent::Paint { .. }) {
            f.check(
                "parts-focus",
                "",
                "Hide others while painting",
                s.settings.paint.focus_parts,
            );
        }
    }

    fn layer_form(&mut self, s: &Session) -> Form {
        let mut f = Form::default();
        let Some(ws) = &s.ws else { return f };
        let Some(layer) = selected_layer(s) else {
            f.hint("No layer selected.");
            return f;
        };
        f.section(&format!("Layer \u{b7} {}", layer.props.name));
        f.text("name", "Name", &layer.props.name);
        let channels = &ws.project.texture_sets[ws.active_set].channels;
        self.mix_rows(
            &mut f,
            &ws.project,
            channels,
            &layer.props,
            layer.is_group(),
        );
        let mut actions = vec!["Up", "Down", "Duplicate"];
        actions.push(if layer.is_group() { "Ungroup" } else { "Group" });
        f.buttons("layer-actions", &actions, false);
        if let Some((set, of)) = layer.link() {
            f.section("Linked copy");
            let from = ws.project.texture_set(set);
            match from.and_then(|s| s.layer(of)) {
                Some(l) => {
                    f.info("Copy of", &l.props.name);
                    if from.is_some_and(|s| s.id != ws.project.texture_sets[ws.active_set].id) {
                        f.info("In", from.map_or("", |s| s.material.as_str()));
                    }
                    f.buttons("link", &["Go to the original", "Unlink"], false);
                    f.hint("Follows the original's content. Opacity, blending, parts and mask are its own.");
                }
                None => f.hint("The original is gone: this copy is empty."),
            }
        }
        if let LayerContent::Fill { values, textures } = &layer.content {
            // A text comes first: it is what the layer is about.
            if let Some((_, text)) = ws.layer_text(layer.id) {
                f.section("Text");
                decal_rows::text_rows(&mut f, "fill.t.", &text);
            }
            f.section("Fill");
            // Every channel of the Texture Set the fill can give a value: ticked ones are
            // filled, the others are left to the layers below.
            let set = &ws.project.texture_sets[ws.active_set];
            let by_graph = graph_rows::gives(ws, textures.as_deref());
            for &channel in set.channels.iter().filter(|&&c| fill_row(c).is_some()) {
                let Some(id) = fill_row(channel) else {
                    continue;
                };
                if by_graph.contains(&channel) {
                    continue;
                }
                // (A picture stands for the value.)
                if textures
                    .as_ref()
                    .is_some_and(|t| t.channels.contains_key(&channel))
                {
                    continue;
                }
                let filled = values.get(&channel).copied();
                let v = filled.unwrap_or_else(|| fill_default(channel));
                let name = ws.project.channel_name(channel);
                match channel {
                    c if c.is_color() => {
                        f.color(id, name, [v[0], v[1], v[2]])
                            .toggled(filled.is_some());
                    }
                    Channel::Height => {
                        f.slider(id, name, v[0], (-1.0, 1.0), format!("{:.2}", v[0]))
                            .toggled(filled.is_some());
                    }
                    c => {
                        f.slider(id, name, v[0], (0.0, 1.0), channel_text(c, v[0]))
                            .toggled(filled.is_some());
                    }
                }
            }
            f.section("Procedural graph");
            let graph = textures.as_ref().and_then(|t| t.graph.as_deref());
            graph_rows::rows(&mut f, "fill.g.", ws, graph, false);
            if graph.is_some() {
                let names: Vec<String> = by_graph
                    .iter()
                    .map(|&c| ws.project.channel_name(c).to_lowercase())
                    .collect();
                f.hint(&format!("Channels: {}.", graph_rows::list(&names)));
            }
            self.picture_section(&mut f, s, ws, &set.channels, textures.as_deref());
            tiled_rows(&mut f, ws, &layer);
        }
        if let LayerContent::Filter { filter } = &layer.content {
            let set = &ws.project.texture_sets[ws.active_set];
            f.section("Filter");
            let kinds = FilterKind::defaults();
            f.dropdown(
                "filter-kind",
                "Filter",
                kinds.iter().map(|k| k.label().to_owned()).collect(),
                kinds
                    .iter()
                    .position(|k| same_kind(k, &filter.kind))
                    .unwrap_or(0),
            );
            let width = set.resolution[0].max(set.resolution[1]) as f32;
            let radius = |f: &mut Form, label: &str, r: f32| {
                f.log_slider(
                    "filter-radius",
                    label,
                    r.max(0.0005),
                    (0.0005, cadmium_document::MAX_FILTER_RADIUS),
                    format!("{:.0} px", r * width),
                );
            };
            let strength = |f: &mut Form, v: f32| {
                f.slider(
                    "filter-strength",
                    "Strength",
                    v,
                    (0.0, cadmium_document::MAX_FILTER_STRENGTH),
                    format!("{v:.2}"),
                );
            };
            match filter.kind {
                FilterKind::Blur { radius: r } | FilterKind::HighPass { radius: r } => {
                    radius(&mut f, "Radius", r)
                }
                FilterKind::Sharpen { radius: r, amount } => {
                    radius(&mut f, "Radius", r);
                    f.slider(
                        "filter-amount",
                        "Amount",
                        amount,
                        (0.0, cadmium_document::MAX_SHARPEN_AMOUNT),
                        format!("{amount:.2}"),
                    );
                }
                FilterKind::Levels { low, high, gamma } => {
                    f.unit("filter-low", "Low", low);
                    f.unit("filter-high", "High", high);
                    f.log_slider(
                        "filter-gamma",
                        "Gamma",
                        gamma,
                        (0.1, 4.0),
                        format!("{gamma:.2}"),
                    );
                }
                FilterKind::ColorCorrection {
                    hue,
                    saturation,
                    brightness,
                    contrast,
                } => {
                    f.slider(
                        "filter-hue",
                        "Hue",
                        hue,
                        (-0.5, 0.5),
                        format!("{:+.0}\u{b0}", hue * 360.0),
                    );
                    f.slider(
                        "filter-saturation",
                        "Saturation",
                        saturation,
                        (0.0, 2.0),
                        pct(saturation),
                    );
                    f.slider(
                        "filter-brightness",
                        "Brightness",
                        brightness,
                        (-1.0, 1.0),
                        format!("{brightness:+.2}"),
                    );
                    f.slider(
                        "filter-contrast",
                        "Contrast",
                        contrast,
                        (0.0, 2.0),
                        pct(contrast),
                    );
                }
                FilterKind::Emboss {
                    radius: r,
                    angle,
                    strength: v,
                } => {
                    radius(&mut f, "Distance", r);
                    f.slider(
                        "filter-angle",
                        "Light from",
                        angle,
                        (0.0, 1.0),
                        format!("{:.0}\u{b0}", angle * 360.0),
                    );
                    strength(&mut f, v);
                }
                FilterKind::Bevel {
                    width: r,
                    threshold,
                } => {
                    radius(&mut f, "Width", r);
                    f.slider(
                        "filter-threshold",
                        "Above height",
                        threshold,
                        (-1.0, 1.0),
                        format!("{threshold:+.2}"),
                    );
                }
                FilterKind::GradientMap { stops, count } => {
                    for (i, stop) in stops.iter().take(count as usize).enumerate() {
                        f.color(
                            &format!("filter-stop.{i}"),
                            &format!("Stop {}", i + 1),
                            [stop[1], stop[2], stop[3]],
                        );
                        f.unit(&format!("filter-pos.{i}"), "  at", stop[0]);
                    }
                    f.buttons("filter-stops", &["Add stop", "Remove stop"], false);
                }
                FilterKind::HeightToNormal { strength: v } => strength(&mut f, v),
                FilterKind::NormalToHeight {
                    strength: v,
                    radius: r,
                } => {
                    radius(&mut f, "Largest feature", r);
                    strength(&mut f, v);
                }
            }
            let mut first = true;
            for (k, c) in set.channels.iter().enumerate() {
                if !filter.kind.supports(*c) {
                    continue;
                }
                f.check(
                    &format!("filter-ch.{k}"),
                    if first { "Channels" } else { "" },
                    ws.project.channel_name(*c),
                    filter.channels.contains(c),
                );
                first = false;
            }
            f.hint(match filter.kind {
                FilterKind::Blur { .. } | FilterKind::Sharpen { .. } => {
                    "Applies to the layers below."
                }
                FilterKind::HighPass { .. } => {
                    "Detail finer than the radius, around mid-gray. Blend with Overlay to sharpen."
                }
                FilterKind::Levels { .. } => "Applies to the layers below.",
                FilterKind::ColorCorrection { .. } => {
                    "Applies to the layers below. Hue and saturation change colors only."
                }
                FilterKind::Emboss { .. } => {
                    "Relief around mid-gray. Blend with Multiply or Overlay."
                }
                FilterKind::Bevel { .. } => {
                    "Slopes raised height down to the threshold over the width."
                }
                FilterKind::GradientMap { .. } => "Recolors by brightness, darkest first.",
                FilterKind::HeightToNormal { .. } => {
                    "Added on top of the Texture Set's height relief."
                }
                FilterKind::NormalToHeight { .. } => {
                    "Shapes larger than the largest feature stay flat."
                }
            });
        }

        // Mask.
        let Some(mask) = &layer.mask else {
            f.section("Mask");
            f.buttons("add-mask", &["White mask", "Black mask"], false);
            let smart: Vec<String> = std::iter::once("Choose\u{2026}".to_owned())
                .chain(
                    cadmium_core::library::smart_masks()
                        .iter()
                        .map(|m| m.name.to_owned()),
                )
                .collect();
            f.dropdown("smart-mask", "Smart mask", smart, 0);
            if layer.link().is_some() {
                f.hint("Without its own mask, the copy uses the original's.");
            }
            return f;
        };
        f.section("Mask");
        f.check("mask-enabled", "", "Enabled", mask.enabled);
        f.check("mask-invert", "", "Invert", mask.invert);
        f.segmented(
            "mask-base",
            "Base",
            &["White", "Black"],
            (mask.base == MaskBase::Black) as usize,
        );
        let mut add = vec!["Add an effect\u{2026}".to_owned()];
        add.extend(effect_choices(ws));
        f.dropdown("add-effect", "Effects", add, 0);
        for (k, e) in mask.effects.iter().enumerate().rev() {
            let detail = if e.blend != MaskBlend::Normal || e.opacity < 1.0 {
                format!(
                    "{} \u{b7} {} {:.0}%",
                    effect_label(&e.kind),
                    e.blend.label(),
                    e.opacity * 100.0
                )
            } else {
                effect_label(&e.kind).to_owned()
            };
            let tag = if e.enabled {
                [200, 200, 200]
            } else {
                [100, 104, 112]
            };
            f.item(
                &format!("effect.{k}"),
                &e.name,
                &detail,
                tag,
                &[
                    "\u{25b2}",
                    "\u{25bc}",
                    if e.enabled { "Off" } else { "On" },
                    "\u{d7}",
                ],
            )
            .selected(ws.active_effect == Some(e.id));
        }
        f.buttons("remove-mask", &["Remove mask"], false);

        // The selected effect.
        let Some(e) = ws
            .active_effect
            .and_then(|id| mask.effects.iter().find(|e| e.id == id))
        else {
            return f;
        };
        let kind = effect_label(&e.kind);
        f.section(&if e.name == kind {
            e.name.clone()
        } else {
            format!("{kind} \u{b7} {}", e.name)
        });
        f.slider(
            "e.opacity",
            "Opacity",
            e.opacity,
            (0.0, 1.0),
            pct(e.opacity),
        );
        if !e.kind.is_filter() {
            let blends: Vec<String> = MaskBlend::ALL.iter().map(|b| b.label().into()).collect();
            let bi = MaskBlend::ALL
                .iter()
                .position(|&b| b == e.blend)
                .unwrap_or(0);
            f.dropdown("e.blend", "Blend", blends, bi);
        }
        match &e.kind {
            MaskEffectKind::Paint { strokes } => {
                f.segmented(
                    "mask-value",
                    "Paint with",
                    &["White (show)", "Black (hide)"],
                    (s.settings.paint.mask_value < 0.5) as usize,
                );
                swap_hint(s, &mut f);
                f.info("Strokes", &strokes.len().to_string());
            }
            MaskEffectKind::Fill { value } => {
                f.unit("e.value", "Value", *value);
            }
            MaskEffectKind::Levels { low, high, gamma } => {
                f.unit("e.low", "Low", *low);
                f.unit("e.high", "High", *high);
                f.log_slider(
                    "e.gamma",
                    "Gamma",
                    *gamma,
                    (0.1, 4.0),
                    format!("{gamma:.2}"),
                );
            }
            MaskEffectKind::Curve { points } => {
                for (k, label) in ["In 0%", "In 25%", "In 50%", "In 75%", "In 100%"]
                    .iter()
                    .enumerate()
                {
                    f.unit(&format!("e.c{k}"), label, points[k]);
                }
                f.buttons("e.curve-preset", &["Reset", "Invert", "Contrast"], true);
                f.hint("Output at each input level.");
            }
            MaskEffectKind::Blur { radius } => {
                let px = radius * tile_side(ws);
                f.log_slider(
                    "e.radius",
                    "Radius",
                    *radius,
                    (0.0005, 0.05),
                    format!("{px:.0} px"),
                );
                f.hint("Samples the mask without its earlier blurs and warps.");
            }
            MaskEffectKind::Warp {
                intensity,
                scale,
                seed,
            } => {
                let px = intensity * tile_side(ws);
                f.log_slider(
                    "e.intensity",
                    "Intensity",
                    *intensity,
                    (0.0005, 0.05),
                    format!("{px:.0} px"),
                );
                f.log_slider(
                    "e.scale",
                    "Noise scale",
                    *scale,
                    (0.005, 0.5),
                    format!("{scale:.3}"),
                );
                f.text("e.seed", "Seed", &seed.to_string());
            }
            MaskEffectKind::Texture {
                texture,
                placement,
                warp,
            } => {
                picture_rows::choice(&mut f, ws, "e.picture", "Image", Some(texture.source), true);
                picture_rows::value_rows(&mut f, "e.px.", None, texture);
                f.section("Placement");
                picture_rows::placement_rows(
                    &mut f,
                    "e.pl.",
                    placement,
                    s.picture_unit(placement.projection)
                        .map(|one| (one, s.length_unit())),
                    s.settings.picture_handles,
                    false,
                );
                if let Some(grid) = warp
                    .as_deref()
                    .filter(|_| placement.projection == cadmium_painting::TextureProjection::Warp)
                {
                    decal_rows::grid_rows(&mut f, "e.pl.", grid);
                }
            }
            MaskEffectKind::Graph { graph, placement } => {
                graph_rows::rows(&mut f, "e.g.", ws, Some(graph), true);
                f.section("Placement");
                picture_rows::placement_rows(
                    &mut f,
                    "e.pl.",
                    placement,
                    s.picture_unit(placement.projection)
                        .map(|one| (one, s.length_unit())),
                    s.settings.picture_handles,
                    true,
                );
            }
            MaskEffectKind::Anchor {
                layer: target,
                channel,
                stack,
            } => {
                f.segmented(
                    "e.anchor-source",
                    "Reads",
                    &["Layer's paint", "Stack"],
                    *stack as usize,
                );
                let layers = if *stack {
                    stack_targets(s, layer.id)
                } else {
                    paint_layers(s, layer.id)
                };
                let mut names: Vec<String> = layers.iter().map(|(_, n)| n.clone()).collect();
                let i = layers.iter().position(|(id, _)| id == target);
                if i.is_none() {
                    names.push(if *stack {
                        "(not below this layer: no effect)".into()
                    } else {
                        "(missing layer)".into()
                    });
                }
                f.dropdown("e.anchor-layer", "Layer", names, i.unwrap_or(layers.len()));
                f.dropdown(
                    "e.anchor-channel",
                    "Channel",
                    anchor_channels(ws)
                        .iter()
                        .map(|&c| ws.project.channel_name(c).to_owned())
                        .collect(),
                    anchor_channels(ws)
                        .iter()
                        .position(|c| c == channel)
                        .unwrap_or(0),
                );
                f.hint(if *stack {
                    "Follows the stack up to that layer. Raised height reads as white."
                } else {
                    "Follows the paint on that layer. Raised height reads as white."
                });
            }
            MaskEffectKind::Generator { generator } => {
                if generator.needs_bake() && ws.bake_state(ws.active_set).is_none() {
                    f.hint("Needs baked mesh maps.");
                    f.buttons("bake-now", &["Bake now"], false);
                }
                let picking = s
                    .picking_id_color
                    .filter(|(l, x, _)| *l == layer.id && *x == e.id)
                    .map(|(_, _, slot)| slot);
                generator_rows(&mut f, generator, picking);
            }
        }
        f
    }

    /// Applies `change` to the selected layer's mask (`merge`: part of a continuous edit).
    fn edit_mask(s: &mut Session, merge: bool, change: impl FnOnce(&mut Mask, Option<LayerId>)) {
        let Some(layer) = selected_layer(s) else {
            return;
        };
        let Some(ws) = &mut s.ws else { return };
        let Some(mut m) = layer.mask.clone() else {
            return;
        };
        change(&mut m, ws.active_effect);
        if Some(&m) == layer.mask.as_ref() {
            return;
        }
        if let Err(e) = ws.set_mask(layer.id, Some(m), "Edit mask", merge) {
            s.notify(Level::Error, e);
        }
    }

    fn edit_effect(s: &mut Session, merge: bool, change: impl FnOnce(&mut MaskEffect)) {
        Self::edit_mask(s, merge, |m, active| {
            if let Some(e) = active.and_then(|id| m.effect_mut(id)) {
                change(e);
            }
        });
    }

    /// Changes attributes of the selected layers (`merge`: a continuous edit).
    fn edit_props(s: &mut Session, merge: bool, change: impl Fn(&mut LayerProps)) {
        let Some(ws) = &mut s.ws else { return };
        let layers = ws.selected_layers();
        if let Err(e) = ws.edit_layers("Layer properties", &layers, merge, change) {
            s.notify(Level::Error, e);
        }
    }

    /// Changes how the selected layer mixes the channel shown.
    fn edit_mix(
        &self,
        s: &mut Session,
        merge: bool,
        change: impl Fn(&mut cadmium_document::ChannelMix),
    ) {
        let Some(channel) = self.mix_channel else {
            return;
        };
        Self::edit_props(s, merge, |p| {
            let mut mix = p.channels.get(&channel).copied().unwrap_or_default();
            change(&mut mix);
            cadmium_core::layer_ops::set_channel_mix(p, channel, mix);
        });
    }

    /// Changes the parts of the model the selected layer is limited to.
    fn parts_act(
        &mut self,
        s: &mut Session,
        layer: &Layer,
        id: &str,
        i: i32,
    ) -> Result<(), String> {
        let asked = self.parts_mode.filter(|(l, _)| *l == layer.id);
        let mut parts = layer.parts.clone().unwrap_or(cadmium_document::LayerParts {
            only: asked.is_none_or(|(_, only)| only),
            ..Default::default()
        });
        match id {
            "parts-mode" => {
                self.parts_mode = (i > 0).then_some((layer.id, i == 1));
                parts.only = i == 1;
                if i <= 0 {
                    parts = Default::default();
                    s.picking_parts = None;
                }
            }
            "parts-pick" => {
                let picking = s.picking_parts == Some(layer.id);
                s.picking_parts = (!picking).then_some(layer.id);
                return Ok(());
            }
            "parts-focus" => {
                s.settings.paint.focus_parts = !s.settings.paint.focus_parts;
                return Ok(());
            }
            _ => {
                let Some(there) = &self.parts else {
                    return Ok(());
                };
                let number = |prefix| id.strip_prefix(prefix)?.parse::<usize>().ok();
                if let Some((path, _)) = number("part.object.").and_then(|k| there.objects.get(k)) {
                    if !parts.objects.remove(path) {
                        parts.objects.insert(path.clone());
                    }
                } else if let Some(tile) = number("part.tile.").and_then(|k| there.tiles.get(k))
                    && !parts.tiles.remove(tile)
                {
                    parts.tiles.insert(*tile);
                }
                // (With the last one gone the choice stays, to name others.)
                self.parts_mode = Some((layer.id, parts.only));
            }
        }
        let ws = s.ws.as_mut().ok_or("no project is open")?;
        ws.set_layer_parts(layer.id, Some(parts))
    }

    /// Applies `change` to the selected filter layer's filter (`merge`: a continuous edit).
    fn edit_filter(s: &mut Session, merge: bool, change: impl FnOnce(&mut LayerFilter)) {
        let Some(layer) = selected_layer(s) else {
            return;
        };
        let Some(ws) = &mut s.ws else { return };
        let LayerContent::Filter { filter } = &layer.content else {
            return;
        };
        let mut filter = filter.clone();
        change(&mut filter);
        if let LayerContent::Filter { filter: old } = &layer.content
            && *old == filter
        {
            return;
        }
        if let Err(e) = ws.set_filter(layer.id, filter, merge) {
            s.notify(Level::Error, e);
        }
    }

    /// The pictures of a fill layer: one for each channel that takes one, how the values of the
    /// one being adjusted are read, and where they lie.
    fn picture_section(
        &self,
        f: &mut Form,
        s: &Session,
        ws: &cadmium_core::workspace::Workspace,
        channels: &[Channel],
        textures: Option<&FillTextures>,
    ) {
        f.section("Images");
        let shape = textures.and_then(|t| t.shape);
        picture_rows::choice(
            f,
            ws,
            "fill.shape",
            "Cut out by",
            shape.map(|t| t.source),
            false,
        );
        if let Some(t) = shape
            && matches!(t.source, TextureSource::Image(_))
        {
            let labels = Component::ALL
                .map(|c| {
                    if c == Component::Color {
                        "Brightness"
                    } else {
                        c.label()
                    }
                })
                .map(str::to_owned);
            let at = Component::ALL.iter().position(|c| *c == t.component);
            f.dropdown(
                "fill.shape-reads",
                "  by its",
                labels.to_vec(),
                at.unwrap_or(0),
            );
        }
        let by_graph = graph_rows::gives(ws, textures);
        for &channel in channels.iter().filter(|c| !by_graph.contains(c)) {
            let t = textures.and_then(|t| t.channels.get(&channel));
            let id = format!("fill.picture.{}", channel_key(channel));
            let name = ws.project.channel_name(channel);
            picture_rows::choice(f, ws, &id, name, t.map(|t| t.source), false);
        }
        f.buttons("fill.import-material", &["Import material\u{2026}"], false);
        let Some(textures) = textures else {
            f.hint(
                "\u{201c}Import material\u{2026}\u{201d} takes all of a material's images at once.",
            );
            return;
        };
        let with: Vec<Channel> = textures.channels.keys().copied().collect();
        let adjusted = self.adjusted_picture(textures);
        if let Some((channel, t)) = adjusted {
            f.section(&format!("{} image", ws.project.channel_name(channel)));
            if with.len() > 1 {
                f.dropdown(
                    "fill.adjust",
                    "Adjust",
                    with.iter()
                        .map(|&c| ws.project.channel_name(c).to_owned())
                        .collect(),
                    with.iter().position(|c| *c == channel).unwrap_or(0),
                );
            }
            picture_rows::value_rows(f, "fill.px.", Some(channel), t);
        }
        f.section("Placement");
        picture_rows::placement_rows(
            f,
            "fill.pl.",
            &textures.placement,
            s.picture_unit(textures.placement.projection)
                .map(|one| (one, s.length_unit())),
            s.settings.picture_handles,
            textures.graph.is_some(),
        );
        if let Some(grid) = textures.grid() {
            decal_rows::grid_rows(f, "fill.pl.", grid);
        }
    }

    /// The fill picture whose values the panel shows: the one chosen last, else the first.
    fn adjusted_picture<'a>(
        &self,
        textures: &'a FillTextures,
    ) -> Option<(Channel, &'a SurfaceTexture)> {
        self.picture_channel
            .and_then(|c| textures.channels.get_key_value(&c))
            .or_else(|| textures.channels.iter().next())
            .map(|(c, t)| (*c, t))
    }

    /// Changes how the values of the picture being adjusted are read.
    fn edit_picture(
        &self,
        s: &mut Session,
        merge: bool,
        change: impl FnOnce(&mut SurfaceTexture) -> bool,
    ) {
        let Some(layer) = selected_layer(s) else {
            return;
        };
        let LayerContent::Fill {
            textures: Some(textures),
            ..
        } = &layer.content
        else {
            return;
        };
        let Some((channel, t)) = self.adjusted_picture(textures) else {
            return;
        };
        let mut t = *t;
        if !change(&mut t) {
            return;
        }
        let Some(ws) = &mut s.ws else { return };
        let r = ws.edit_fill_textures(layer.id, "Image values", merge, |f| {
            f.channels.insert(channel, t);
        });
        if let Err(e) = r {
            s.notify(Level::Error, e);
        }
    }

    /// Changes how the values of the selected picture of the mask are read.
    fn edit_mask_picture(
        s: &mut Session,
        merge: bool,
        change: impl FnOnce(&mut SurfaceTexture) -> bool,
    ) {
        Self::edit_effect(s, merge, |e| {
            if let MaskEffectKind::Texture { texture, .. } = &mut e.kind {
                change(texture);
            }
        });
    }

    /// A row of the pictures in the layer panel was used. Returns false for another row's id.
    fn picture_act(&mut self, s: &mut Session, layer: &Layer, id: &str, i: i32) -> bool {
        if let Some(name) = id.strip_prefix("fill.picture.") {
            let Some(channel) = Channel::ALL.into_iter().find(|c| channel_key(*c) == name) else {
                return true;
            };
            let read_as = cadmium_core::files::read_as_for(Some(channel));
            let Some(source) = Self::chosen_picture(s, i, false, read_as) else {
                return true;
            };
            self.picture_channel = Some(channel);
            let texture = source.map(|source| {
                // Another picture for a channel keeps how its values are read.
                match &layer.content {
                    LayerContent::Fill {
                        textures: Some(t), ..
                    } => match t.channels.get(&channel) {
                        Some(t)
                            if matches!(t.source, TextureSource::Image(_))
                                == matches!(source, TextureSource::Image(_)) =>
                        {
                            SurfaceTexture { source, ..*t }
                        }
                        _ => cadmium_core::pictures::texture_for(channel, source),
                    },
                    _ => cadmium_core::pictures::texture_for(channel, source),
                }
            });
            if let Some(ws) = &mut s.ws
                && let Err(e) = ws.set_fill_texture(layer.id, channel, texture)
            {
                s.notify(Level::Error, e);
            }
            return true;
        }
        if id == "fill.shape" {
            let value = cadmium_document::ReadAs::Value;
            let Some(source) = Self::chosen_picture(s, i, false, value) else {
                return true;
            };
            let before = match &layer.content {
                LayerContent::Fill {
                    textures: Some(t), ..
                } => t.shape,
                _ => None,
            };
            let shape = source.map(|source| {
                let grey = !matches!(source, TextureSource::Image(_));
                SurfaceTexture {
                    source,
                    component: match before {
                        Some(b) if !grey => b.component,
                        _ if grey => Component::Red,
                        _ => Component::Alpha,
                    },
                    ..SurfaceTexture::new(source)
                }
            });
            if let Some(ws) = &mut s.ws
                && let Err(e) = ws.set_shape(layer.id, shape)
            {
                s.notify(Level::Error, e);
            }
            return true;
        }
        if id == "fill.shape-reads" {
            if let (Some(&component), Some(ws)) = (Component::ALL.get(i.max(0) as usize), &mut s.ws)
            {
                let done = ws.edit_fill_textures(layer.id, "Cut out", false, |t| {
                    if let Some(shape) = &mut t.shape {
                        shape.component = component;
                    }
                });
                if let Err(e) = done {
                    s.notify(Level::Error, e);
                }
            }
            return true;
        }
        if let Some(id) = id.strip_prefix("fill.t.") {
            s.edit_selected_text(|t| decal_rows::text_act(t, id, i));
            s.seal_edit();
            return true;
        }
        if id == "e.picture" {
            let value = cadmium_document::ReadAs::Value;
            if let Some(Some(source)) = Self::chosen_picture(s, i, true, value) {
                Self::edit_mask_picture(s, false, |t| {
                    t.source = source;
                    true
                });
            }
            return true;
        }
        if id == "fill.import-material" {
            s.import_material_dialog();
            return true;
        }
        if id == "fill.adjust" {
            if let LayerContent::Fill {
                textures: Some(t), ..
            } = &layer.content
            {
                self.picture_channel = t.channels.keys().nth(i.max(0) as usize).copied();
            }
            return true;
        }
        if let Some(id) = id.strip_prefix("fill.px.") {
            self.edit_picture(s, false, |t| picture_rows::value_act(t, id, i));
            return true;
        }
        if let Some(id) = id.strip_prefix("e.px.") {
            Self::edit_mask_picture(s, false, |t| picture_rows::value_act(t, id, i));
            return true;
        }
        let Some((of, id)) = placement_row(id) else {
            return false;
        };
        match id {
            "grid-lay" => s.lay_grid(of),
            "grid-fit" => {
                if let Some(&fit) = cadmium_painting::WarpFit::ALL.get(i.max(0) as usize) {
                    s.edit_grid(of, "Change grid mode", false, |g| g.fit = fit);
                }
            }
            "handles" => s.settings.picture_handles = !s.settings.picture_handles,
            "place" if i == 0 => s.place_picture_from_view(of),
            "hold" => {
                let Some(at) = s.placement(of) else {
                    return true;
                };
                let wide = s
                    .picture_unit(at.projection)
                    .map(|one| f64::from(at.size) * one)
                    .filter(|_| at.real.is_none());
                s.set_real_width(of, wide);
            }
            _ => s.edit_placement(of, "Place image", false, |p| {
                picture_rows::placement_act(p, id, i)
            }),
        }
        true
    }

    /// The picture chosen in a dropdown of them (`Some(None)`: none), importing it if that was
    /// chosen; `None` when nothing was.
    fn chosen_picture(
        s: &mut Session,
        i: i32,
        needed: bool,
        read_as: cadmium_document::ReadAs,
    ) -> Option<Option<TextureSource>> {
        match picture_rows::chosen(s.ws.as_ref()?, i, needed)? {
            picture_rows::Chosen::None => Some(None),
            picture_rows::Chosen::Source(source) => Some(Some(source)),
            picture_rows::Chosen::Import => {
                Some(Some(TextureSource::Image(s.import_image_dialog(read_as)?)))
            }
        }
    }

    /// Starts or stops filling `channel` in the selected fill layer (one undo step).
    fn toggle_fill(s: &mut Session, channel: Channel) {
        let (Some(layer), Some(ws)) = (selected_layer(s), s.ws.as_mut()) else {
            return;
        };
        let LayerContent::Fill { values, textures } = &layer.content else {
            return;
        };
        let (mut values, textures) = (values.clone(), textures.clone());
        if values.remove(&channel).is_none() {
            values.insert(channel, fill_default(channel));
        }
        let cmd = Command::SetLayerContent {
            set: ws.project.texture_sets[ws.active_set].id,
            layer: layer.id,
            content: LayerContent::Fill { values, textures },
        };
        let label = format!("Fill {}", ws.project.channel_name(channel).to_lowercase());
        if let Err(e) = ws.execute(&label, cmd) {
            s.notify(Level::Error, e);
        }
    }

    fn edit_fill(s: &mut Session, channel: Channel, value: [f32; 4]) {
        let Some(layer) = selected_layer(s) else {
            return;
        };
        let Some(ws) = &mut s.ws else { return };
        let LayerContent::Fill { values, textures } = &layer.content else {
            return;
        };
        let (mut values, textures) = (values.clone(), textures.clone());
        values.insert(channel, value);
        let cmd = Command::SetLayerContent {
            set: ws.project.texture_sets[ws.active_set].id,
            layer: layer.id,
            content: LayerContent::Fill { values, textures },
        };
        if let Err(e) = ws.execute_merging("Edit fill", cmd) {
            s.notify(Level::Error, e);
        }
    }

    pub fn layer_edit(&mut self, s: &mut Session, id: &str, v: f32) {
        if graph_rows::edit(s, id, v) {
            return;
        }
        if let Some(id) = id.strip_prefix("fill.px.") {
            self.edit_picture(s, true, |t| picture_rows::value_edit(t, id, v));
            return;
        }
        if let Some(id) = id.strip_prefix("e.px.") {
            Self::edit_mask_picture(s, true, |t| picture_rows::value_edit(t, id, v));
            return;
        }
        if let Some(id) = id.strip_prefix("fill.t.") {
            s.edit_selected_text(|t| decal_rows::text_edit(t, id, v));
            return;
        }
        if let Some((of, id)) = placement_row(id) {
            if id.starts_with("grid-") {
                s.edit_grid(of, "Grid", true, |g| decal_rows::grid_edit(g, id, v));
                return;
            }
            s.edit_placement(of, "Place image", true, |p| {
                picture_rows::placement_edit(p, id, v)
            });
            return;
        }
        if let Some(channel) = fill_channel(id) {
            Self::edit_fill(s, channel, [v; 4]);
            return;
        }
        match id {
            "opacity" => Self::edit_props(s, true, |p| p.opacity = v),
            "mix-opacity" => self.edit_mix(s, true, |m| m.opacity = v),
            _ if id.starts_with("filter-") => Self::edit_filter(s, true, |f| {
                let max_r = cadmium_document::MAX_FILTER_RADIUS;
                match (&mut f.kind, id) {
                    (
                        FilterKind::Blur { radius }
                        | FilterKind::Sharpen { radius, .. }
                        | FilterKind::HighPass { radius }
                        | FilterKind::Emboss { radius, .. }
                        | FilterKind::NormalToHeight { radius, .. }
                        | FilterKind::Bevel { width: radius, .. },
                        "filter-radius",
                    ) => *radius = 10f32.powf(v).clamp(0.0, max_r),
                    (
                        FilterKind::Emboss { strength, .. }
                        | FilterKind::NormalToHeight { strength, .. }
                        | FilterKind::HeightToNormal { strength },
                        "filter-strength",
                    ) => *strength = v.clamp(0.0, cadmium_document::MAX_FILTER_STRENGTH),
                    (FilterKind::Emboss { angle, .. }, "filter-angle") => {
                        *angle = v.clamp(0.0, 1.0)
                    }
                    (FilterKind::Bevel { threshold, .. }, "filter-threshold") => {
                        *threshold = v.clamp(-1.0, 1.0)
                    }
                    (FilterKind::GradientMap { stops, count }, _)
                        if id.starts_with("filter-pos.") =>
                    {
                        // Keep the stops in order: a stop moves between its neighbours.
                        if let Ok(i) = id["filter-pos.".len()..].parse::<usize>()
                            && i < *count as usize
                        {
                            let lo = if i == 0 { 0.0 } else { stops[i - 1][0] };
                            let hi = if i + 1 < *count as usize {
                                stops[i + 1][0]
                            } else {
                                1.0
                            };
                            stops[i][0] = v.clamp(lo, hi);
                        }
                    }
                    (FilterKind::Sharpen { amount, .. }, "filter-amount") => {
                        *amount = v.clamp(0.0, cadmium_document::MAX_SHARPEN_AMOUNT)
                    }
                    (FilterKind::Levels { low, .. }, "filter-low") => *low = v.clamp(0.0, 1.0),
                    (FilterKind::Levels { high, .. }, "filter-high") => *high = v.clamp(0.0, 1.0),
                    (FilterKind::Levels { gamma, .. }, "filter-gamma") => {
                        *gamma = 10f32.powf(v).clamp(0.05, 10.0)
                    }
                    (FilterKind::ColorCorrection { hue, .. }, "filter-hue") => {
                        *hue = v.clamp(-0.5, 0.5)
                    }
                    (FilterKind::ColorCorrection { saturation, .. }, "filter-saturation") => {
                        *saturation = v.clamp(0.0, 2.0)
                    }
                    (FilterKind::ColorCorrection { brightness, .. }, "filter-brightness") => {
                        *brightness = v.clamp(-1.0, 1.0)
                    }
                    (FilterKind::ColorCorrection { contrast, .. }, "filter-contrast") => {
                        *contrast = v.clamp(0.0, 2.0)
                    }
                    _ => {}
                }
            }),
            "e.opacity" => Self::edit_effect(s, true, |e| e.opacity = v),
            "e.c0" | "e.c1" | "e.c2" | "e.c3" | "e.c4" => {
                let k = id[3..].parse::<usize>().unwrap_or(0).min(4);
                Self::edit_effect(s, true, |e| {
                    if let MaskEffectKind::Curve { points } = &mut e.kind {
                        points[k] = v.clamp(0.0, 1.0);
                    }
                })
            }
            "e.radius" | "e.intensity" | "e.scale" => {
                Self::edit_effect(s, true, |e| match (&mut e.kind, id) {
                    (MaskEffectKind::Blur { radius }, "e.radius") => *radius = 10f32.powf(v),
                    (MaskEffectKind::Warp { intensity, .. }, "e.intensity") => {
                        *intensity = 10f32.powf(v)
                    }
                    (MaskEffectKind::Warp { scale, .. }, "e.scale") => *scale = 10f32.powf(v),
                    _ => {}
                })
            }
            "e.value" | "e.low" | "e.high" | "e.gamma" => {
                Self::edit_effect(s, true, |e| match &mut e.kind {
                    MaskEffectKind::Fill { value } => *value = v,
                    MaskEffectKind::Levels { low, high, gamma } => match id {
                        "e.low" => *low = v,
                        "e.high" => *high = v,
                        _ => *gamma = 10f32.powf(v),
                    },
                    _ => {}
                })
            }
            _ => Self::edit_effect(s, true, |e| {
                if let MaskEffectKind::Generator { generator } = &mut e.kind {
                    generator_edit(generator, id, v);
                }
            }),
        }
    }

    pub fn layer_act(&mut self, s: &mut Session, id: &str, i: i32) {
        let Some(layer) = selected_layer(s) else {
            return;
        };
        if let Some(open) = graph_rows::act(s, id, i) {
            self.open_graph = open.or(self.open_graph);
            return;
        }
        if self.picture_act(s, &layer, id, i) {
            return;
        }
        let result: Result<(), String> = match id {
            _ if fill_channel(id).is_some() => {
                // The row's check box: whether the fill gives this channel a value.
                if let Some(channel) = fill_channel(id) {
                    Self::toggle_fill(s, channel);
                }
                Ok(())
            }
            "blend" => {
                if let Some(&b) = BlendMode::choices(layer.is_group()).get(i as usize) {
                    Self::edit_props(s, false, |p| p.blend = b);
                }
                Ok(())
            }
            "mix-channel" => {
                let set =
                    s.ws.as_ref()
                        .map(|ws| &ws.project.texture_sets[ws.active_set]);
                let k = usize::try_from(i - 1).ok();
                self.mix_channel = set.and_then(|set| set.channels.get(k?).copied());
                Ok(())
            }
            "mix-opacity" => {
                self.edit_mix(s, false, |m| m.visible = !m.visible);
                Ok(())
            }
            "mix-blend" => {
                let k = usize::try_from(i - 1).ok();
                let modes = BlendMode::choices(layer.is_group());
                let blend = k.and_then(|k| modes.get(k).copied());
                self.edit_mix(s, false, |m| m.blend = blend);
                Ok(())
            }
            "unlock" | "several" | "link" => {
                use cadmium_core::layers::LayerAct;
                let act = match (id, i) {
                    ("unlock", _) => LayerAct::ToggleLock(layer.id),
                    ("several", 0) => LayerAct::Group(layer.id),
                    ("several", 1) => LayerAct::Duplicate(layer.id),
                    ("several", 2) => LayerAct::Flatten(layer.id),
                    ("several", _) => LayerAct::Delete(layer.id),
                    (_, 0) => LayerAct::SelectOriginal(layer.id),
                    _ => LayerAct::Unlink(layer.id),
                };
                s.layer_act(act, &[]);
                Ok(())
            }
            _ if id.starts_with("part") => self.parts_act(s, &layer, id, i),
            "tiled" | "tile-size" => {
                let sizes = TiledMaterial::SIZES;
                let size = usize::try_from(i).ok().and_then(|k| sizes.get(k).copied());
                let tiled = match (id, size) {
                    ("tile-size", Some(size)) => Some(TiledMaterial { size }),
                    _ if layer.tiled.is_some() => None,
                    _ => Some(TiledMaterial::default()),
                };
                match &mut s.ws {
                    Some(ws) => ws.set_layer_tiled(layer.id, tiled),
                    None => Ok(()),
                }
            }
            "filter-kind" => {
                let kind = FilterKind::defaults().get(i.max(0) as usize).copied();
                match (kind, &layer.content, &mut s.ws) {
                    (Some(kind), LayerContent::Filter { filter }, Some(ws))
                        if !same_kind(&filter.kind, &kind) =>
                    {
                        // A layer still named after its filter takes the new filter's name.
                        let ts = &ws.project.texture_sets[ws.active_set];
                        let set = ts.id;
                        let mut channels = filter.channels.clone();
                        if !channels.iter().any(|&c| kind.supports(c)) {
                            // A kind for other channels (bevel: height; gradient: colour):
                            // tick the ones it works on.
                            channels.extend(ts.channels.iter().filter(|&&c| kind.supports(c)));
                        }
                        let mut commands = vec![Command::SetLayerContent {
                            set,
                            layer: layer.id,
                            content: LayerContent::Filter {
                                filter: LayerFilter { kind, channels },
                            },
                        }];
                        if layer.props.name == filter.kind.label() {
                            commands.push(Command::SetLayerProps {
                                set,
                                layer: layer.id,
                                props: LayerProps {
                                    name: kind.label().to_owned(),
                                    ..layer.props.clone()
                                },
                            });
                        }
                        ws.execute("Change filter", Command::Batch(commands))
                    }
                    _ => Ok(()),
                }
            }
            "filter-stops" => {
                Self::edit_filter(s, false, |f| {
                    if let FilterKind::GradientMap { stops, count } = &mut f.kind {
                        let n = *count as usize;
                        if i == 0 && n < cadmium_document::MAX_GRADIENT_STOPS {
                            // A new stop halfway along the last span, with its colour.
                            let (a, b) = (stops[n - 2], stops[n - 1]);
                            stops[n] = b;
                            stops[n - 1] = [
                                (a[0] + b[0]) * 0.5,
                                (a[1] + b[1]) * 0.5,
                                (a[2] + b[2]) * 0.5,
                                (a[3] + b[3]) * 0.5,
                            ];
                            *count += 1;
                        } else if i == 1 && n > 2 {
                            stops[n - 2] = [1.0, stops[n - 2][1], stops[n - 2][2], stops[n - 2][3]];
                            *count -= 1;
                        }
                    }
                });
                Ok(())
            }
            _ if id.starts_with("filter-ch.") => {
                let channel = s.ws.as_ref().and_then(|ws| {
                    let k = id["filter-ch.".len()..].parse::<usize>().ok()?;
                    ws.project.texture_sets[ws.active_set]
                        .channels
                        .get(k)
                        .copied()
                });
                if let Some(c) = channel {
                    Self::edit_filter(s, false, |f| {
                        if let Some(k) = f.channels.iter().position(|&x| x == c) {
                            f.channels.remove(k);
                        } else {
                            f.channels.push(c);
                        }
                    });
                }
                Ok(())
            }
            "layer-actions" => {
                let Some(ws) = &mut s.ws else { return };
                let set = &ws.project.texture_sets[ws.active_set];
                let set_id = set.id;
                let position = position_of(&set.layers, None, layer.id);
                match i {
                    0 | 1 => match position {
                        // The list shows the top layer first: up is a higher index.
                        Some((parent, index, count)) => {
                            let to = if i == 0 {
                                index + 1
                            } else {
                                index.wrapping_sub(1)
                            };
                            if to < count {
                                ws.execute(
                                    "Move layer",
                                    Command::MoveLayer {
                                        set: set_id,
                                        layer: layer.id,
                                        parent,
                                        to_index: to,
                                    },
                                )
                            } else {
                                Ok(())
                            }
                        }
                        None => Ok(()),
                    },
                    2 => ws.duplicate_layer(layer.id),
                    _ if layer.is_group() => ws.ungroup(layer.id),
                    _ => ws.group_layer(layer.id),
                }
            }
            "add-mask" => {
                let Some(ws) = &mut s.ws else { return };
                let effect = ws.new_id();
                let base = if i == 1 {
                    MaskBase::Black
                } else {
                    MaskBase::White
                };
                let m = Mask {
                    effects: vec![MaskEffect::paint(effect)],
                    ..Mask::new(base)
                };
                let r = ws.set_mask(layer.id, Some(m), "Add mask", false);
                if r.is_ok() {
                    ws.active_effect = Some(effect);
                }
                r
            }
            "smart-mask" if i > 0 => {
                let Some(ws) = &mut s.ws else { return };
                match cadmium_core::library::smart_masks().get(i as usize - 1) {
                    Some(m) => {
                        let built = (m.build)(&mut ws.project);
                        ws.set_mask(
                            layer.id,
                            Some(built),
                            &format!("Smart mask {}", m.name),
                            false,
                        )
                    }
                    None => Ok(()),
                }
            }
            "mask-enabled" => {
                Self::edit_mask(s, false, |m, _| m.enabled = !m.enabled);
                Ok(())
            }
            "mask-invert" => {
                Self::edit_mask(s, false, |m, _| m.invert = !m.invert);
                Ok(())
            }
            "mask-base" => {
                Self::edit_mask(s, false, |m, _| {
                    m.base = if i == 1 {
                        MaskBase::Black
                    } else {
                        MaskBase::White
                    }
                });
                Ok(())
            }
            "remove-mask" => {
                let Some(ws) = &mut s.ws else { return };
                ws.set_mask(layer.id, None, "Remove mask", false)
            }
            "add-effect" if i > 0 => {
                // Anchors read a paint layer, or else the stack below.
                let anchor_target = paint_layers(s, layer.id)
                    .first()
                    .map(|(id, _)| (*id, false))
                    .or_else(|| {
                        stack_targets(s, layer.id)
                            .first()
                            .map(|(id, _)| (*id, true))
                    });
                let Some(ws) = &mut s.ws else { return };
                let graphs = PLAIN_EFFECTS.len() + generators().len();
                if let Some(k) = (i as usize - 1).checked_sub(graphs) {
                    let Some((choice, _)) = graph_rows::choices(ws, true).into_iter().nth(k) else {
                        return;
                    };
                    match graph_rows::put_on_mask(ws, layer.id, &choice) {
                        Ok(open) => self.open_graph = open,
                        Err(e) => s.notify(Level::Error, e),
                    }
                    return;
                }
                let effect_id = ws.new_id();
                let effect = match i - 1 {
                    0 => MaskEffect::paint(effect_id),
                    1 => MaskEffect::fill(effect_id, 1.0),
                    2 => MaskEffect::levels(effect_id),
                    3 => MaskEffect::curve(effect_id),
                    4 => MaskEffect::blur(effect_id),
                    5 => MaskEffect::warp(effect_id),
                    6 => match anchor_target {
                        Some((target, false)) => {
                            MaskEffect::anchor(effect_id, target, Channel::Height)
                        }
                        Some((target, true)) => {
                            MaskEffect::stack_anchor(effect_id, target, Channel::Height)
                        }
                        None => {
                            s.notify(Level::Warn, "Anchors need a layer below this one.");
                            return;
                        }
                    },
                    7 => MaskEffect::texture(
                        effect_id,
                        SurfaceTexture::new(TextureSource::Builtin(BuiltinAlpha::Concrete)),
                        cadmium_core::pictures::first_placement(),
                    ),
                    k => match generators().get(k as usize - PLAIN_EFFECTS.len()) {
                        Some(g) => MaskEffect::generator(effect_id, *g),
                        None => return,
                    },
                };
                let Some(mut m) = layer.mask.clone() else {
                    return;
                };
                m.effects.push(effect);
                let r = ws.set_mask(layer.id, Some(m), "Edit mask", false);
                if r.is_ok() {
                    ws.active_effect = Some(effect_id);
                }
                r
            }
            "bake-now" => {
                s.bake();
                Ok(())
            }
            "mask-value" => {
                s.settings.paint.mask_value = if i == 1 { 0.0 } else { 1.0 };
                Ok(())
            }
            "e.blend" => {
                if let Some(&b) = MaskBlend::ALL.get(i as usize) {
                    Self::edit_effect(s, false, |e| e.blend = b);
                }
                Ok(())
            }
            "g.style" | "g.mode" | "g.map" | "g.invert" => {
                Self::edit_effect(s, false, |e| {
                    if let MaskEffectKind::Generator { generator } = &mut e.kind {
                        generator_act(generator, id, i.max(0) as usize);
                    }
                });
                Ok(())
            }
            "e.anchor-layer" => {
                let stack = selected_anchor_reads_stack(s, &layer);
                let targets = if stack {
                    stack_targets(s, layer.id)
                } else {
                    paint_layers(s, layer.id)
                };
                if let Some(&(target, _)) = targets.get(i.max(0) as usize) {
                    Self::edit_effect(s, false, |e| {
                        if let MaskEffectKind::Anchor { layer, .. } = &mut e.kind {
                            *layer = target;
                        }
                    });
                }
                Ok(())
            }
            "e.anchor-source" => {
                let stack = i == 1;
                let targets = if stack {
                    stack_targets(s, layer.id)
                } else {
                    paint_layers(s, layer.id)
                };
                let current = s.ws.as_ref().and_then(|ws| {
                    let e = layer.mask.as_ref()?.effect(ws.active_effect?)?;
                    match e.kind {
                        MaskEffectKind::Anchor { layer, .. } => Some(layer),
                        _ => None,
                    }
                });
                let target = current
                    .filter(|t| targets.iter().any(|(id, _)| id == t))
                    .or_else(|| targets.first().map(|(id, _)| *id));
                match target {
                    Some(target) => {
                        Self::edit_effect(s, false, |e| {
                            if let MaskEffectKind::Anchor {
                                layer,
                                stack: reads_stack,
                                ..
                            } = &mut e.kind
                            {
                                *layer = target;
                                *reads_stack = stack;
                            }
                        });
                        Ok(())
                    }
                    None => Err(if stack {
                        "No layer below for the anchor to read.".into()
                    } else {
                        "No paint layer to anchor to.".into()
                    }),
                }
            }
            "e.anchor-channel" => {
                let all = s.ws.as_ref().map(anchor_channels).unwrap_or_default();
                if let Some(&c) = all.get(i.max(0) as usize) {
                    Self::edit_effect(s, false, |e| {
                        if let MaskEffectKind::Anchor { channel, .. } = &mut e.kind {
                            *channel = c;
                        }
                    });
                }
                Ok(())
            }
            "e.curve-preset" => {
                let points = match i {
                    1 => [1.0, 0.75, 0.5, 0.25, 0.0],
                    2 => [0.0, 0.1, 0.5, 0.9, 1.0],
                    _ => cadmium_document::CURVE_IDENTITY,
                };
                Self::edit_effect(s, false, |e| {
                    if let MaskEffectKind::Curve { points: p } = &mut e.kind {
                        *p = points;
                    }
                });
                Ok(())
            }
            "g.direction" => {
                if let Some((_, d)) = DIRECTIONS.get(i as usize) {
                    Self::edit_effect(s, false, |e| {
                        if let MaskEffectKind::Generator { generator } = &mut e.kind {
                            set_direction(generator, *d);
                        }
                    });
                }
                Ok(())
            }
            "cs.add" => {
                let effect = s.ws.as_ref().and_then(|w| w.active_effect);
                let mut slot = 0;
                Self::edit_effect(s, false, |e| {
                    if let MaskEffectKind::Generator {
                        generator: Generator::ColorSelection(p),
                    } = &mut e.kind
                    {
                        let n = (p.count as usize).min(cadmium_procedural::MAX_SELECTED_COLORS);
                        if n < cadmium_procedural::MAX_SELECTED_COLORS {
                            p.colors[n] = [1.0, 1.0, 1.0];
                            p.count = n as u32 + 1;
                            slot = n;
                        }
                    }
                });
                if let Some(effect) = effect {
                    s.picking_id_color = Some((layer.id, effect, slot));
                }
                Ok(())
            }
            _ if id.starts_with("effect.") => {
                let Ok(k) = id["effect.".len()..].parse::<usize>() else {
                    return;
                };
                let Some(mask) = &layer.mask else { return };
                let Some(e) = mask.effects.get(k) else { return };
                let effect_id = e.id;
                match i {
                    -1 => {
                        if let Some(ws) = &mut s.ws {
                            ws.active_effect = Some(effect_id);
                        }
                    }
                    0 | 1 => Self::edit_mask(s, false, |m, _| {
                        // The up arrow moves toward the top of the list (applied later).
                        let to = if i == 0 { k + 1 } else { k.wrapping_sub(1) };
                        if to < m.effects.len() {
                            m.effects.swap(k, to);
                        }
                    }),
                    2 => Self::edit_mask(s, false, |m, _| {
                        m.effects[k].enabled = !m.effects[k].enabled
                    }),
                    _ => {
                        Self::edit_mask(s, false, |m, _| {
                            m.effects.remove(k);
                        });
                    }
                }
                Ok(())
            }
            _ if id.starts_with("cs.btn.") => {
                let Ok(k) = id["cs.btn.".len()..].parse::<usize>() else {
                    return;
                };
                let effect = s.ws.as_ref().and_then(|w| w.active_effect);
                if i == 0 {
                    if let Some(effect) = effect {
                        s.picking_id_color = Some((layer.id, effect, k));
                    }
                } else {
                    Self::edit_effect(s, false, |e| {
                        if let MaskEffectKind::Generator {
                            generator: Generator::ColorSelection(p),
                        } = &mut e.kind
                        {
                            let n = (p.count as usize).min(cadmium_procedural::MAX_SELECTED_COLORS);
                            if k < n {
                                for j in k..cadmium_procedural::MAX_SELECTED_COLORS - 1 {
                                    p.colors[j] = p.colors[j + 1];
                                }
                                p.count = n as u32 - 1;
                            }
                        }
                    });
                }
                Ok(())
            }
            _ => Ok(()),
        };
        if let Err(e) = result {
            s.notify(Level::Error, e);
        }
    }

    pub fn layer_text(&mut self, s: &mut Session, id: &str, text: &str) {
        if graph_rows::text(s, id, text) {
            return;
        }
        let Some(layer) = selected_layer(s) else {
            return;
        };
        match id {
            // (Nothing typed yet is no text: the one before stays until there is.)
            "fill.t.text" if text.trim().is_empty() => {}
            "fill.t.text" => s.edit_selected_text(|t| text.clone_into(&mut t.text)),
            "name" => {
                if let Some(ws) = &mut s.ws
                    && let Err(e) = ws.rename_layer(layer.id, text.trim())
                {
                    s.notify(Level::Error, e);
                }
            }
            _ if placement_row(id).is_some() => {
                let Some((of, id)) = placement_row(id) else {
                    return;
                };
                if id == "real" {
                    match s.length_unit().read(text) {
                        Some(v) => s.set_real_width(of, Some(v)),
                        None => s.notify(
                            Level::Warn,
                            format!("\u{201c}{text}\u{201d} is not a length."),
                        ),
                    }
                    return;
                }
                let mut wrong = None;
                s.edit_placement(of, "Place image", false, |p| {
                    wrong = picture_rows::placement_text(p, id, text).err();
                });
                if let Some(e) = wrong {
                    s.notify(Level::Warn, e);
                }
            }
            "fill.px.low" | "fill.px.high" => match cadmium_core::colors::parse_hex(text) {
                Some(c) => self.layer_color(s, id, c),
                None => s.notify(
                    Level::Warn,
                    format!("\u{201c}{text}\u{201d} is not a #RRGGBB color."),
                ),
            },
            "e.seed" => {
                if let Ok(seed) = text.trim().parse::<u32>() {
                    Self::edit_effect(s, false, |e| {
                        if let MaskEffectKind::Warp { seed: x, .. } = &mut e.kind {
                            *x = seed % 100_000;
                        }
                    });
                }
            }
            _ if fill_channel(id).is_some() => match cadmium_core::colors::parse_hex(text) {
                Some(c) => self.layer_color(s, id, c),
                None => s.notify(
                    Level::Warn,
                    format!("\u{201c}{text}\u{201d} is not a #RRGGBB color."),
                ),
            },
            "b.seed" | "g.seed" => match text.trim().parse::<u32>() {
                Ok(seed) => Self::edit_effect(s, false, |e| {
                    if let MaskEffectKind::Generator { generator } = &mut e.kind {
                        set_seed(generator, seed % 100_000);
                    }
                }),
                Err(_) => s.notify(
                    Level::Warn,
                    format!("\u{201c}{}\u{201d} is not a whole number.", text.trim()),
                ),
            },
            _ if id.starts_with("cs.color.") => {
                if let Some(c) = cadmium_core::colors::parse_hex(text) {
                    self.layer_color(s, id, c);
                }
            }
            _ => {}
        }
    }

    pub fn layer_color(&mut self, s: &mut Session, id: &str, linear: [f32; 3]) {
        if graph_rows::color(s, id, linear) {
        } else if let Some(id) = id.strip_prefix("fill.px.") {
            self.edit_picture(s, true, |t| picture_rows::value_color(t, id, linear));
        } else if let Some(channel) = fill_channel(id) {
            Self::edit_fill(s, channel, [linear[0], linear[1], linear[2], 1.0]);
        } else if let Some(i) = id
            .strip_prefix("filter-stop.")
            .and_then(|i| i.parse::<usize>().ok())
        {
            Self::edit_filter(s, true, |f| {
                if let FilterKind::GradientMap { stops, count } = &mut f.kind
                    && i < *count as usize
                {
                    stops[i] = [stops[i][0], linear[0], linear[1], linear[2]];
                }
            });
        } else if let Some(k) = id
            .strip_prefix("cs.color.")
            .and_then(|k| k.parse::<usize>().ok())
        {
            let srgb = linear.map(cadmium_material::color::linear_to_srgb);
            Self::edit_effect(s, true, |e| {
                if let MaskEffectKind::Generator {
                    generator: Generator::ColorSelection(p),
                } = &mut e.kind
                    && k < cadmium_procedural::MAX_SELECTED_COLORS
                {
                    p.colors[k] = srgb;
                }
            });
        }
    }

    // ----- Library -----------------------------------------------------------------------------

    /// The library: every material and mask as it looks on a ball, in groups.
    pub fn build_library(&mut self, s: &Session) -> Form {
        let mut f = Form::default();
        let mine = &s.settings.library;
        if self.preview_keys.as_ref().map(|(g, _)| *g) != Some(s.library_generation) {
            self.preview_keys = Some((s.library_generation, user_library::preview_keys(mine)));
        }
        let items = user_library::entries(mine);
        self.previews.begin();
        let shelf = &s.settings.library_shelf;
        f.text("library-search", "Search", &self.library_search)
            .live();
        let filters = shelf::filters(&items, &user_library::order());
        let at = filters.iter().position(|g| *g == shelf.group).unwrap_or(0);
        f.dropdown("library-group", "Show", filters, at);
        let about = |e: Entry| user_library::about(e, mine);
        match self.library_chosen.and_then(|e| Some((e, about(e)?))) {
            Some((e, (name, text))) => {
                let picture = self.preview(s, &items, e);
                f.stamp(picture, &name, &text);
                let mut buttons = vec![if e.is_mask() {
                    "Add to mask"
                } else {
                    "Add to layers"
                }];
                if e.is_mine() {
                    buttons.extend(["Export\u{2026}", "Delete"]);
                }
                f.buttons("library-chosen", &buttons, false);
            }
            // (As high as the above: the first click must not move the tiles under the pointer.)
            None => {
                f.stamp(
                    Picture::default(),
                    "Materials and masks",
                    "Double-click to add to the layers.",
                );
                f.buttons("library-chosen", &["Add to layers"], false)
                    .enabled = false;
            }
        }
        f.pin();
        let groups = shelf.shown(&items, &self.library_search);
        if groups.is_empty() {
            f.hint(if self.library_search.trim().is_empty() {
                "Nothing here yet. Click a material's star to add it to favorites."
            } else {
                "No matches."
            });
        }
        self.library_shown.clear();
        for (k, (title, list)) in groups.into_iter().enumerate() {
            f.section(&title);
            let tiles = list
                .iter()
                .filter_map(|&e| {
                    let item = items.iter().find(|i| i.item == e)?;
                    let starred = shelf.is_favourite(&item.key);
                    Some((self.preview(s, &items, e), about(e)?.0, starred))
                })
                .collect();
            let selected = list.iter().position(|e| Some(*e) == self.library_chosen);
            f.tiles(&format!("library/{k}"), tiles, selected).square();
            self.library_shown.push(list);
        }
        f.section("Your library");
        match &self.library_saving {
            Some(card) => {
                f.text("save-name", "Name", &card.name);
                if !card.mask {
                    f.text("save-group", "Group", &card.group);
                }
                f.text("save-tags", "Tags", &card.tags);
                f.buttons("save", &["Save", "Cancel"], true);
                f.hint("Includes its images, not painted strokes or anchors to other layers.");
            }
            None => {
                f.buttons(
                    "save-start",
                    &["Save this layer\u{2026}", "Save its mask\u{2026}"],
                    false,
                );
                f.buttons("library-import", &["Add material files\u{2026}"], false);
            }
        }
        f
    }

    /// The picture of a thing in the library; empty until it is drawn.
    fn preview(&mut self, s: &Session, items: &[shelf::Item<Entry>], e: Entry) -> Picture {
        let own = self.preview_keys.as_ref().and_then(|(_, k)| k.get(&e));
        let Some(key) = own.or_else(|| items.iter().find(|i| i.item == e).map(|i| &i.key)) else {
            return Picture::default();
        };
        if let Some(p) = self.preview_pictures.get(key) {
            return p.clone();
        }
        let drawn = self.previews.get(key, &s.waker, || {
            user_library::subject(e, &s.settings.library, &s.library_images)
        });
        match drawn {
            Some(px) if !px.is_empty() => {
                let side = cadmium_core::material_preview::SIDE;
                let p = Picture::new(side, side, px.as_ref().clone());
                self.preview_pictures.insert(key.clone(), p.clone());
                p
            }
            _ => Picture::default(),
        }
    }

    /// Adds a material to the layers, or puts a mask on the selected one.
    pub fn use_library(&mut self, s: &mut Session, e: Entry) {
        let name = user_library::about(e, &s.settings.library).map_or(String::new(), |a| a.0);
        match s.use_library(e) {
            Ok(_) if e.is_mask() => {
                s.notify(Level::Success, format!("Put on \u{201c}{name}\u{201d}"))
            }
            Ok(_) => s.notify(Level::Success, format!("Added \u{201c}{name}\u{201d}")),
            Err(e) => s.notify(Level::Warn, format!("\u{201c}{name}\u{201d}: {e}")),
        }
    }

    pub fn library_act(&mut self, s: &mut Session, id: &str, i: i32) {
        match (id, i) {
            ("library-group", _) => {
                let items = user_library::entries(&s.settings.library);
                let filters = shelf::filters(&items, &user_library::order());
                s.settings.library_shelf.choose(&filters, i.max(0) as usize);
            }
            ("library-chosen", _) => {
                let Some(e) = self.library_chosen else { return };
                match i {
                    0 => self.use_library(s, e),
                    1 => s.export_library_dialog(e),
                    2 => {
                        self.library_chosen = None;
                        if let Some(name) = s.delete_from_library(e) {
                            s.notify(Level::Success, format!("Deleted \u{201c}{name}\u{201d}"));
                        }
                    }
                    _ => {}
                }
            }
            ("library-import", _) => {
                if let Some(e) = s.import_library_dialog() {
                    self.library_chosen = Some(e);
                }
            }
            ("save-start", _) => {
                let mask = i == 1;
                match selected_layer(s) {
                    Some(l) if mask && l.mask.is_none() => {
                        let name = &l.props.name;
                        s.notify(
                            Level::Warn,
                            format!("\u{201c}{name}\u{201d} has no mask to save."),
                        );
                    }
                    Some(l) => {
                        self.library_saving = Some(MaterialCard {
                            name: l.props.name,
                            mask,
                            ..Default::default()
                        });
                    }
                    None => s.notify(Level::Warn, "Select a layer to save it."),
                }
            }
            ("save", 0) => {
                let Some(card) = self.library_saving.clone() else {
                    return;
                };
                let name = card.name.clone();
                match s.save_to_library(card) {
                    Ok(e) => {
                        self.library_saving = None;
                        self.library_chosen = Some(e);
                        s.notify(
                            Level::Success,
                            format!("Saved \u{201c}{name}\u{201d} to the library"),
                        );
                    }
                    // (The fields stay, to put it right.)
                    Err(e) => s.notify(Level::Warn, e),
                }
            }
            ("save", _) => self.library_saving = None,
            _ => {
                let Some(rest) = id.strip_prefix("library/") else {
                    return;
                };
                let (group, what) = rest.split_once('-').unwrap_or((rest, ""));
                let entry = group
                    .parse::<usize>()
                    .ok()
                    .and_then(|g| self.library_shown.get(g)?.get(i.max(0) as usize).copied());
                let Some(e) = entry else { return };
                match what {
                    "star" => {
                        let items = user_library::entries(&s.settings.library);
                        if let Some(item) = items.iter().find(|i| i.item == e) {
                            s.settings.library_shelf.toggle_favourite(&item.key);
                        }
                    }
                    "open" => self.use_library(s, e),
                    _ => self.library_chosen = Some(e),
                }
            }
        }
    }

    // ----- Preferences -------------------------------------------------------------------------

    pub fn build_prefs(&mut self, s: &Session) -> Form {
        let mut f = Form::default();
        let st = &s.settings;
        f.section("Interface");
        let scale = self.pending_scale.unwrap_or(st.ui_scale);
        f.slider(
            "ui-scale",
            "UI scale",
            scale,
            (0.75, 2.0),
            format!("{:.0}%", scale * 100.0),
        );
        f.section("Projects");
        f.check(
            "reopen",
            "On startup",
            "Reopen the last project",
            st.reopen_last,
        );
        f.check(
            "welcome",
            "",
            "Show the start window if there is none",
            st.show_welcome,
        );
        f.check("splash", "", "Show the splash screen", st.show_splash);
        let sizes = NEW_PROJECT_RESOLUTIONS;
        let i = sizes
            .iter()
            .position(|&r| r == st.new_resolution)
            .unwrap_or(2);
        f.dropdown(
            "resolution",
            "New projects",
            sizes.iter().map(|r| format!("{r} \u{d7} {r}")).collect(),
            i,
        );
        f.section("Autosave");
        f.check(
            "autosave",
            "Autosave",
            "Save unsaved work for recovery",
            st.autosave,
        );
        f.slider(
            "autosave-minutes",
            "Every",
            st.autosave_minutes as f32,
            (1.0, 60.0),
            format!("{} min", st.autosave_minutes),
        )
        .enabled_if(st.autosave);
        f.slider(
            "autosave-keep",
            "Keep",
            st.autosave_keep as f32,
            (1.0, 20.0),
            if st.autosave_keep == 1 {
                "1 copy".to_owned()
            } else {
                format!("{} copies", st.autosave_keep)
            },
        )
        .enabled_if(st.autosave);
        f.hint("Autosaves go to a recovery folder, not over your project.");
        f.section("Performance");
        f.slider(
            "undo-memory",
            "Undo memory",
            st.undo_memory_mb as f32,
            (0.0, cadmium_core::settings::MAX_UNDO_MEMORY_MB as f32),
            format!("{} MB", st.undo_memory_mb),
        );
        f.hint("GPU memory per Texture Set. Strokes beyond it undo more slowly.");
        let (least, most) = cadmium_core::settings::READY_MEMORY_MB;
        f.slider(
            "ready-memory",
            "Texture Sets",
            st.ready_memory_mb as f32,
            (least as f32, most as f32),
            format!("{} MB", st.ready_memory_mb),
        );
        f.hint("GPU memory for all Texture Sets. Beyond it, the least recently used are rebuilt when you return to them.");
        if let (Some(gpu), Some(ws)) = (&s.gpu, &s.ws)
            && let Some(m) = gpu.memory(ws.active_set)
        {
            let mb = |bytes: u64| (bytes + (1 << 19)) >> 20;
            f.hint(&format!(
                "{} on the GPU: paint {} MB, undo {} MB, surface data {} MB, brush {} MB.",
                ws.project.texture_sets[ws.active_set].material,
                mb(m.paint_tiles as u64 * m.tile_bytes),
                mb(m.checkpoint_tiles as u64 * m.tile_bytes),
                mb(m.surface_bytes),
                mb(m.brush_bytes),
            ));
        }
        f.section("Reset");
        f.buttons(
            "reset",
            &[
                "Reset brush and tools",
                "Clear recent files",
                "Clear recent colors",
            ],
            false,
        );
        f
    }

    pub fn prefs_edit(&mut self, s: &mut Session, id: &str, v: f32) {
        match id {
            "autosave-minutes" => s.settings.autosave_minutes = v.round().clamp(1.0, 60.0) as u32,
            "autosave-keep" => s.settings.autosave_keep = v.round().clamp(1.0, 20.0) as u32,
            "undo-memory" => {
                let max = cadmium_core::settings::MAX_UNDO_MEMORY_MB as f32;
                let mb = ((v / 64.0).round() * 64.0).clamp(0.0, max) as u32;
                s.settings.undo_memory_mb = mb;
                if let Some(gpu) = &mut s.gpu {
                    gpu.set_checkpoint_budget((mb as u64) << 20);
                }
            }
            "ready-memory" => {
                let (least, most) = cadmium_core::settings::READY_MEMORY_MB;
                let mb = ((v / 128.0).round() * 128.0).clamp(least as f32, most as f32) as u32;
                s.settings.ready_memory_mb = mb;
                if let Some(gpu) = &mut s.gpu {
                    gpu.set_ready_budget((mb as u64) << 20);
                }
            }
            "ui-scale" => self.pending_scale = Some((v / 0.05).round() * 0.05),
            _ => {}
        }
    }

    pub fn prefs_act(&mut self, s: &mut Session, id: &str, i: i32) {
        let st = &mut s.settings;
        match id {
            "reopen" => st.reopen_last = !st.reopen_last,
            "welcome" => st.show_welcome = !st.show_welcome,
            "splash" => st.show_splash = !st.show_splash,
            "resolution" => {
                let sizes = NEW_PROJECT_RESOLUTIONS;
                st.new_resolution = sizes[(i.max(0) as usize).min(sizes.len() - 1)]
            }
            "autosave" => st.autosave = !st.autosave,
            "reset" if i == 0 => {
                st.paint = Default::default();
                s.notify(Level::Info, "Brush and tool settings reset.");
            }
            "reset" if i == 1 => {
                st.recent.clear();
                s.notify(Level::Info, "Recent files cleared.");
            }
            "reset" => {
                st.recent_colors.clear();
                s.notify(Level::Info, "Recent colors cleared.");
            }
            _ => {}
        }
    }

    pub fn build_keys(&mut self, s: &Session) -> Form {
        use cadmium_core::keymap::Action;
        let mut f = Form::default();
        let map = &s.settings.keymap;
        f.text("filter", "Search", &self.key_filter).live();
        f.hint(match &self.key_note {
            Some(note) => note.as_str(),
            None => "Click a shortcut, then press the new one. Esc cancels, Backspace removes it.",
        });
        let filter = self.key_filter.trim().to_lowercase();
        let mut shown = 0;
        // Every group once, in the order they first come in.
        let mut groups: Vec<&str> = Vec::new();
        for action in Action::ALL {
            if !groups.contains(&action.category()) {
                groups.push(action.category());
            }
        }
        let mut actions: Vec<(usize, Action)> = Action::ALL.into_iter().enumerate().collect();
        actions.sort_by_key(|(_, a)| groups.iter().position(|g| *g == a.category()));
        let mut category = "";
        for (k, action) in actions {
            let texts: Vec<String> = map.bindings(action).iter().map(|b| b.text()).collect();
            if !shortcut_matches(&filter, action.label(), &texts) {
                continue;
            }
            shown += 1;
            if action.category() != category {
                category = action.category();
                f.section(category);
            }
            let slot = |n: usize| -> String {
                if self.capture == Some((action, n)) {
                    "Press keys\u{2026}".into()
                } else {
                    texts.get(n).cloned().unwrap_or_else(|| {
                        if n == 0 {
                            "\u{2014}".into()
                        } else {
                            "+".into()
                        }
                    })
                }
            };
            let (a, b) = (slot(0), slot(1));
            // (Only a changed one has something to reset.)
            let changed = !map.is_default(action);
            let mut buttons = vec![a.as_str(), b.as_str()];
            if changed {
                buttons.push("Reset");
            }
            let tag = if changed { [232; 3] } else { [90; 3] };
            f.item(&format!("key.{k}"), action.label(), "", tag, &buttons);
        }
        let mut section = false;
        for (k, (p, a)) in s.plugins.actions().enumerate() {
            let key = s.plugin_key(&p.id, &a.name).map(|b| b.text());
            let label = format!("{}: {}", p.name(), a.name);
            if !shortcut_matches(&filter, &label, &key.iter().cloned().collect::<Vec<_>>()) {
                continue;
            }
            shown += 1;
            if !std::mem::replace(&mut section, true) {
                f.section("Plugins");
            }
            let entry = cadmium_core::plugins::entry_key(&p.id, &a.name);
            let slot = match self.plugin_capture.as_ref() == Some(&entry) {
                true => "Press keys\u{2026}".to_owned(),
                false => key.unwrap_or_else(|| "\u{2014}".into()),
            };
            let id = format!("plugin-key.{k}");
            f.item(&id, &label, "", [200, 200, 200], &[&slot, "Reset"]);
        }
        if shown == 0 {
            f.hint("No matches.");
        }
        if filter.is_empty() {
            f.section("Mouse");
            for (label, input) in cadmium_core::keymap::MOUSE_CONTROLS {
                f.info(label, input);
            }
        }
        f.buttons("reset-all", &["Reset all shortcuts"], false);
        f
    }

    pub fn keys_act(&mut self, s: &mut Session, id: &str, i: i32) {
        use cadmium_core::keymap::Action;
        if id == "reset-all" {
            s.settings.keymap.reset_all();
            self.key_note = Some("All shortcuts reset to their defaults.".into());
            return;
        }
        let plugin = id.strip_prefix("plugin-key.").and_then(|k| k.parse().ok());
        if let Some((p, a)) = plugin.and_then(|k: usize| s.plugins.actions().nth(k)) {
            let entry = cadmium_core::plugins::entry_key(&p.id, &a.name);
            self.capture = None;
            if i == 0 {
                self.plugin_capture = Some(entry);
            } else {
                s.settings.keymap.reset_plugin(&entry);
            }
            return;
        }
        self.plugin_capture = None;
        let Some(k) = id
            .strip_prefix("key.")
            .and_then(|k| k.parse::<usize>().ok())
        else {
            return;
        };
        let Some(&action) = Action::ALL.get(k) else {
            return;
        };
        match i {
            0 | 1 => self.capture = Some((action, i as usize)),
            2 => {
                s.settings.keymap.reset(action);
                self.key_note = Some(format!(
                    "\u{201c}{}\u{201d} uses its default shortcut again.",
                    action.label()
                ));
            }
            _ => {}
        }
    }

    /// A key pressed while a shortcut is being recorded. Returns false when not recording.
    pub fn record_key(
        &mut self,
        s: &mut Session,
        key: cadmium_core::keymap::Key,
        modifiers: cadmium_core::keymap::Modifiers,
    ) -> bool {
        use cadmium_core::keymap::{Binding, Key, Modifiers};
        let plain = modifiers == Modifiers::NONE;
        if let Some(entry) = self.plugin_capture.take() {
            let name = entry
                .split_once('/')
                .map_or("", |(_, name)| name)
                .to_owned();
            if key == Key::Escape && plain {
                self.key_note = None;
            } else if matches!(key, Key::Backspace | Key::Delete) && plain {
                s.settings.keymap.assign_plugin(&entry, None);
                self.key_note = Some(format!("Removed the shortcut from \u{201c}{name}\u{201d}."));
            } else if let Some(binding) = Binding::from_event(key, modifiers) {
                let text = binding.text();
                let lost = s.settings.keymap.assign_plugin(&entry, Some(binding));
                self.key_note = Some(match lost {
                    Some(previous) => format!(
                        "{text} now runs \u{201c}{name}\u{201d} and was removed from \u{201c}{}\u{201d}.",
                        previous.label()
                    ),
                    None => format!("{text} now runs \u{201c}{name}\u{201d}."),
                });
            }
            return true;
        }
        let Some((action, slot)) = self.capture.take() else {
            return false;
        };
        if key == Key::Escape && plain {
            self.key_note = None;
        } else if matches!(key, Key::Backspace | Key::Delete) && plain {
            s.settings.keymap.clear(action, slot);
            self.key_note = Some(format!(
                "Removed a shortcut from \u{201c}{}\u{201d}.",
                action.label()
            ));
        } else if let Some(binding) = Binding::from_event(key, modifiers) {
            let text = binding.text();
            self.key_note = Some(match s.settings.keymap.assign(action, slot, binding) {
                Some(previous) => format!(
                    "{text} now runs \u{201c}{}\u{201d} and was removed from \u{201c}{}\u{201d}.",
                    action.label(),
                    previous.label()
                ),
                None => format!("{text} now runs \u{201c}{}\u{201d}.", action.label()),
            });
        }
        true
    }

    // ----- Texture Set settings ------------------------------------------------------------------

    pub fn build_set(&mut self, s: &Session) -> Form {
        let mut f = Form::default();
        let Some(ws) = &s.ws else { return f };
        let set = &ws.project.texture_sets[ws.active_set];
        f.section("Texture Set");
        let res = set.resolution;
        let shape = proportions(res);
        let sizes = set_resolutions(ws, ws.active_set, shape);
        let i = sizes.iter().position(|&r| r == res).unwrap_or(sizes.len());
        let udim = ws.udim_layout(ws.active_set);
        let per_tile = if udim.is_some() { " per tile" } else { "" };
        let mut options: Vec<String> = sizes
            .iter()
            .map(|r| format!("{}{per_tile}", times(*r)))
            .collect();
        if i == sizes.len() {
            options.push(format!("{}{per_tile}", times(res)));
        }
        f.dropdown("resolution", "Resolution", options, i);
        let k = SHAPES.iter().position(|s| *s == shape);
        let mut options: Vec<String> = SHAPES
            .iter()
            .map(|s| match *s {
                [1, 1] => "Square".to_owned(),
                [w, 1] => format!("{w} times as wide"),
                [_, h] => format!("{h} times as high"),
            })
            .collect();
        if k.is_none() {
            options.push(times(shape));
        }
        f.dropdown("shape", "Shape", options, k.unwrap_or(SHAPES.len()));
        if let Some(l) = udim {
            let tiles: Vec<String> = l.tiles.iter().map(u32::to_string).collect();
            f.hint(&format!(
                "UDIM tiles {}: exported one file per tile.",
                tiles.join(", ")
            ));
        }
        if let Some(l) = udim {
            f.section("UDIM tiles");
            for &tile in &l.tiles {
                let sizes = cadmium_core::workspace::tile_sizes(res);
                let current = ws.tile_resolution(ws.active_set, tile);
                let options: Vec<String> = sizes
                    .iter()
                    .map(|&r| {
                        if r == res {
                            format!("{} (full)", times(r))
                        } else {
                            times(r)
                        }
                    })
                    .collect();
                let i = sizes.iter().position(|&r| r == current).unwrap_or(0);
                f.dropdown(&format!("tile.{tile}"), &tile.to_string(), options, i);
            }
            f.hint("Smaller tiles use less memory and export at their own size.");
        }
        f.slider(
            "height-scale",
            "Height relief",
            set.height_scale,
            (0.0, cadmium_document::MAX_HEIGHT_SCALE),
            format!("{:.2}", set.height_scale),
        );
        f.hint("Applies to the view and to exported normal maps.");
        f.section("Channels");
        for c in Channel::ALL.into_iter().filter(|c| c.is_standard()) {
            let id = format!("channel.{}", channel_key(c));
            f.check(&id, "", c.display_name(), set.channels.contains(&c));
        }
        // OpenPBR's others, by the part of the surface they are of: a part's channels are listed
        // once it has any.
        for part in surface_rows::PARTS {
            let of: Vec<Channel> = Channel::ALL
                .into_iter()
                .filter(|c| c.group() == part)
                .collect();
            let any = of.iter().any(|c| set.channels.contains(c));
            f.check(&format!("part.{part}"), "", part, any);
            if any {
                for c in of {
                    let id = format!("channel.{}", channel_key(c));
                    f.check(&id, "", c.display_name(), set.channels.contains(&c))
                        .indented(1);
                }
            }
        }
        // The project's own, by the names it gives them.
        let own = ws.own_channels();
        f.section("Custom channels");
        for &c in &own {
            let key = channel_key(c);
            let kind = if c.is_color() { "Color" } else { "Value" };
            let name = ws.project.channel_name(c);
            f.text(&format!("channel-name.{key}"), kind, name);
            let there = set.channels.contains(&c);
            f.check(&format!("channel.{key}"), "", "In this Texture Set", there);
            f.buttons(&format!("channel-remove.{key}"), &["Remove"], true);
        }
        f.buttons("channel-add", &["Add value", "Add color"], false);
        if own.is_empty() {
            f.hint("For what your game reads, such as wetness or a team color.");
        }
        f.hint("Layers keep what they hold for an unticked channel.");
        surface_rows::rows(&mut f, set);
        f
    }

    pub fn set_edit(&mut self, s: &mut Session, id: &str, v: f32) {
        let Some(ws) = &mut s.ws else { return };
        if id == "height-scale" {
            let set = ws.project.texture_sets[ws.active_set].id;
            let scale = v.clamp(0.0, cadmium_document::MAX_HEIGHT_SCALE);
            if let Err(e) = ws.execute_merging(
                "Height relief",
                cadmium_document::Command::SetHeightScale { set, scale },
            ) {
                s.notify(Level::Error, e);
            }
        } else if let Some(id) = id.strip_prefix("surface.") {
            Self::edit_surface(s, true, |x| surface_rows::edit(x, id, v));
        }
    }

    /// Changes what the active Texture Set's surface is like. `merge`: one undo step with the
    /// changes before it.
    fn edit_surface(
        s: &mut Session,
        merge: bool,
        f: impl FnOnce(&mut cadmium_material::SurfaceSettings),
    ) {
        let Some(ws) = &mut s.ws else { return };
        let set = &ws.project.texture_sets[ws.active_set];
        let mut surface = set.surface;
        f(&mut surface);
        if surface == set.surface {
            return;
        }
        let command = Command::SetSurface {
            set: set.id,
            surface,
        };
        let done = match merge {
            true => ws.execute_merging("Change surface", command),
            false => ws.execute("Change surface", command),
        };
        if let Err(e) = done {
            s.notify(Level::Error, e);
        }
    }

    pub fn set_color(&mut self, s: &mut Session, id: &str, c: [f32; 3]) {
        if let Some(id) = id.strip_prefix("surface.") {
            Self::edit_surface(s, true, |x| surface_rows::color(x, id, c));
        }
    }

    pub fn set_text(&mut self, s: &mut Session, id: &str, text: &str) {
        let channel = id.strip_prefix("channel-name.").and_then(own_channel);
        if let (Some(channel), Some(ws)) = (channel, &mut s.ws)
            && let Err(e) = ws.name_channel(channel, text)
        {
            s.notify(Level::Error, e);
        }
    }

    pub fn set_act(&mut self, s: &mut Session, id: &str, i: i32) {
        if let Some(id) = id.strip_prefix("surface.") {
            Self::edit_surface(s, false, |x| surface_rows::act(x, id, i));
            return;
        }
        let Some(ws) = &mut s.ws else { return };
        let active = ws.active_set;
        if let Some(part) = id.strip_prefix("part.") {
            // All of the part's channels, or none.
            let set = &ws.project.texture_sets[active];
            let any = set.channels.iter().any(|c| c.group() == part);
            let channels: Vec<Channel> = Channel::ALL
                .into_iter()
                .filter(|c| match c.group() == part {
                    true => !any,
                    false => set.channels.contains(c),
                })
                .collect();
            let set = set.id;
            if channels.is_empty() {
                s.notify(Level::Warn, "A Texture Set needs a channel.");
            } else if let Err(e) =
                ws.execute("Change channels", Command::SetChannels { set, channels })
            {
                s.notify(Level::Error, e);
            }
            return;
        }
        if id == "channel-add" {
            let color = i == 1;
            // (A name to start with: one that is typed over.)
            let name = (1..)
                .map(|k| match (color, k) {
                    (false, 1) => "Value".to_owned(),
                    (true, 1) => "Color".to_owned(),
                    (false, k) => format!("Value {k}"),
                    (true, k) => format!("Color {k}"),
                })
                .find(|n| ws.project.channel_named(n).is_none())
                .unwrap_or_default();
            if let Err(e) = ws.add_channel(active, &name, color) {
                s.notify(Level::Warn, e);
            }
            return;
        }
        if let Some(channel) = id.strip_prefix("channel-remove.").and_then(own_channel) {
            if let Err(e) = ws.remove_channel(channel) {
                s.notify(Level::Error, e);
            }
            return;
        }
        if let Some(name) = id.strip_prefix("channel.") {
            let set = &ws.project.texture_sets[active];
            let channels: Vec<Channel> = Channel::ALL
                .into_iter()
                .filter(|c| set.channels.contains(c) != (channel_key(*c) == name))
                .collect();
            let set = set.id;
            if channels.is_empty() {
                s.notify(Level::Warn, "A Texture Set needs a channel.");
            } else if let Err(e) =
                ws.execute("Change channels", Command::SetChannels { set, channels })
            {
                s.notify(Level::Error, e);
            }
            return;
        }
        let now = ws.project.texture_sets[active].resolution;
        let k = i.max(0) as usize;
        let chosen = match id {
            "resolution" => set_resolutions(ws, active, proportions(now))
                .get(k)
                .copied(),
            // (As long as it was, or the nearest that shape can be.)
            "shape" => SHAPES.get(k).and_then(|&shape| {
                let long = now[0].max(now[1]);
                let sizes = set_resolutions(ws, active, shape);
                let off =
                    |r: &[u32; 2]| (r[0].max(r[1]).max(1).ilog2()).abs_diff(long.max(1).ilog2());
                sizes.into_iter().min_by_key(off)
            }),
            _ => None,
        };
        if let Some(res) = chosen.filter(|r| *r != now) {
            s.set_resolution(active, res);
        }
        if let Some(tile) = id.strip_prefix("tile.").and_then(|t| t.parse::<u32>().ok())
            && let Some(ws) = &s.ws
        {
            let sizes = cadmium_core::workspace::tile_sizes(now);
            if let Some(&res) = sizes.get(k)
                && res != ws.tile_resolution(active, tile)
            {
                s.set_tile_resolution(active, tile, res[0].max(res[1]));
            }
        }
    }

    /// A slider of `form` was released.
    pub fn released(&mut self, s: &mut Session, form: &str) {
        if form == "prefs"
            && let Some(scale) = self.pending_scale.take()
        {
            s.settings.ui_scale = scale.clamp(0.75, 2.0);
        }
        s.seal_edit();
    }

    /// Routes a form edit by form name.
    pub fn edit(&mut self, s: &mut Session, form: &str, id: &str, v: f32) {
        match form {
            "brush" => self.brush_edit(s, id, v),
            "layer" => self.layer_edit(s, id, v),
            "prefs" => self.prefs_edit(s, id, v),
            "set" => self.set_edit(s, id, v),
            _ => {}
        }
    }

    pub fn act(&mut self, s: &mut Session, form: &str, id: &str, i: i32) {
        match form {
            "brush" => self.brush_act(s, id, i),
            "brushes" => self.brushes_act(s, id, i),
            "layer" => self.layer_act(s, id, i),
            "library" => self.library_act(s, id, i),
            "prefs" => self.prefs_act(s, id, i),
            "keys" => self.keys_act(s, id, i),
            "set" => self.set_act(s, id, i),
            _ => {}
        }
    }

    pub fn text(&mut self, s: &mut Session, form: &str, id: &str, text: &str) {
        match form {
            "brush" => self.brush_text(s, id, text),
            "brushes" => match (id, &mut self.saving) {
                ("brush-search", _) => self.brush_search = text.to_owned(),
                // Only "Save brush" saves: leaving a field (to press Cancel, say) must not.
                ("save-name", Some(saving)) => saving.name = text.trim().to_owned(),
                ("save-group", Some(saving)) => saving.group = text.trim().to_owned(),
                _ => {}
            },
            "layer" => self.layer_text(s, id, text),
            "set" => self.set_text(s, id, text),
            // (As typed: trimming here would eat the space between two words.)
            "keys" if id == "filter" => self.key_filter = text.to_owned(),
            "library" => match (id, &mut self.library_saving) {
                ("library-search", _) => self.library_search = text.to_owned(),
                ("save-name", Some(card)) => card.name = text.trim().to_owned(),
                ("save-group", Some(card)) => card.group = text.trim().to_owned(),
                ("save-tags", Some(card)) => card.tags = text.trim().to_owned(),
                _ => {}
            },
            _ => {}
        }
    }

    pub fn color(&mut self, s: &mut Session, form: &str, id: &str, linear: [f32; 3]) {
        match form {
            "brush" => self.brush_color(s, id, linear),
            "layer" => self.layer_color(s, id, linear),
            "set" => self.set_color(s, id, linear),
            _ => {}
        }
    }
}

/// What the path tool makes of its path: what is done along it, and as what.
fn path_kind_rows(s: &Session, f: &mut Form, closed: bool) {
    let labels = PATH_TOOLS.map(|t| match t {
        Tool::Paint => "Paint",
        t => t.label(),
    });
    let tool = s.path_tool();
    let at = PATH_TOOLS.iter().position(|t| *t == tool).unwrap_or(0);
    f.segmented("path-mode", "Action", &labels, at);
    let shape = s.path_shape();
    let at = match shape {
        PathShape::Line => 0,
        PathShape::Fill => 1,
        PathShape::Ribbon { .. } => 2,
    };
    f.segmented("path-kind", "Type", &["Line", "Filled", "Ribbon"], at);
    if let (PathShape::Ribbon { ribbon }, Some(ws)) = (shape, &s.ws) {
        let text = s.ribbon_text();
        decal_rows::ribbon_rows(f, "rb.", ws, &ribbon, text.as_ref(), closed);
    }
}

/// Whether fill `layer` is a tiled material, how large its tile is, and why it cannot be one.
fn tiled_rows(f: &mut Form, ws: &cadmium_core::workspace::Workspace, layer: &Layer) {
    let problem = ws.tiling_problem(layer.id);
    f.section("Tiled material");
    let Some(tiled) = layer.tiled else {
        match problem {
            Some(why) if ws.laid_by_uvs(layer.id).is_none() => {
                f.hint(why);
            }
            _ => {
                f.check("tiled", "", "Enabled", false);
                f.hint("For game shaders that repeat one tile over the model, at full detail.");
                if problem.is_some() {
                    f.hint("Switches the projection to UV.");
                }
            }
        }
        return;
    };
    f.check("tiled", "", "Enabled", true);
    let sizes = TiledMaterial::SIZES;
    f.dropdown(
        "tile-size",
        "One repeat",
        sizes.iter().map(|s| format!("{s} px")).collect(),
        sizes.iter().position(|s| *s == tiled.size).unwrap_or(0),
    );
    match problem {
        Some(why) => f.hint(&format!("{why} Until then it is an ordinary layer.")),
        None => f.hint(
            "Export one repeat and its weights with \u{201c}Separate tiled materials\u{201d}.",
        ),
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_positions_are_three_finite_numbers() {
        assert_eq!(parse_position("0, 1.5, -2"), Some([0.0, 1.5, -2.0]));
        assert_eq!(parse_position(" 1 2 3 "), Some([1.0, 2.0, 3.0]));
        assert_eq!(parse_position("1;2;3"), Some([1.0, 2.0, 3.0]));
        for bad in [
            "",
            "1, 2",
            "1, 2, 3, 4",
            "1, two, 3",
            "nan, 0, 0",
            "0, inf, 0",
            "1e39, 0, 0",
        ] {
            assert_eq!(parse_position(bad), None, "{bad:?}");
        }
    }

    /// The layer panel as it is used: one channel's mix, several layers, a lock, the parts of the
    /// model and a linked copy.
    #[test]
    fn a_layers_properties_follow_what_is_selected() {
        use cadmium_core::layers::LayerAct;
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws = cadmium_core::workspace::Workspace::new_project("fixture:udim_plane", 64).ok();
        let mut p = Panels::default();
        let has = |f: &Form, id: &str| f.rows.iter().any(|r| r.id == id);
        let layer = |s: &Session| selected_layer(s).expect("a layer");
        let first = layer(&s).id;
        let f = p.build_layer(&s);
        assert!(has(&f, "opacity") && has(&f, "mix-channel") && has(&f, "parts-mode"));
        // One channel of it.
        let channels = s.ws.as_ref().expect("open").project.texture_sets[0]
            .channels
            .clone();
        let rough = channels.iter().position(|&c| c == Channel::Roughness);
        p.act(
            &mut s,
            "layer",
            "mix-channel",
            rough.expect("there") as i32 + 1,
        );
        p.edit(&mut s, "layer", "mix-opacity", 0.25);
        p.act(&mut s, "layer", "mix-blend", 2);
        let mix = layer(&s).props.channels[&Channel::Roughness];
        assert_eq!((mix.opacity, mix.blend), (0.25, Some(BlendMode::Multiply)));
        let words = |s: &Session| mixes(&s.ws.as_ref().expect("open").project, &layer(s).props);
        assert_eq!(words(&s), "Roughness 25%, Multiply");
        p.act(&mut s, "layer", "mix-opacity", -1);
        assert!(!layer(&s).props.channels[&Channel::Roughness].visible);
        let f = p.build_layer(&s);
        assert!(!has(&f, "opacity") && has(&f, "mix-opacity"));
        p.act(&mut s, "layer", "mix-channel", 0);
        assert!(has(&p.build_layer(&s), "opacity"));
        // The parts: a choice first, then their names.
        assert!(!has(&p.build_layer(&s), "part.tile.0"));
        p.act(&mut s, "layer", "parts-mode", 1);
        let f = p.build_layer(&s);
        assert!(has(&f, "part.tile.2") && !has(&f, "part.object.0"));
        assert!(layer(&s).parts.is_none(), "nothing is named yet");
        p.act(&mut s, "layer", "part.tile.1", -1);
        let parts = layer(&s).parts.expect("limited");
        assert_eq!((parts.only, parts.tiles.len()), (true, 1));
        p.act(&mut s, "layer", "parts-mode", 2);
        assert!(!layer(&s).parts.expect("limited").only);
        p.act(&mut s, "layer", "part.tile.1", -1);
        assert!(layer(&s).parts.is_none());
        assert!(has(&p.build_layer(&s), "part.tile.0"), "the choice stays");
        p.act(&mut s, "layer", "parts-pick", 0);
        assert_eq!(s.picking_parts, Some(first));
        p.act(&mut s, "layer", "parts-mode", 0);
        assert!(s.picking_parts.is_none() && !has(&p.build_layer(&s), "part.tile.0"));
        // A linked copy says what it is of; locked, nothing but its lock can be changed.
        s.layer_act(LayerAct::Link(first, None), &[]);
        let copy = layer(&s).id;
        assert!(has(&p.build_layer(&s), "link"));
        s.layer_act(LayerAct::ToggleLock(copy), &[]);
        let f = p.build_layer(&s);
        for r in f.rows.iter().filter(|r| !r.id.is_empty()) {
            assert_eq!(r.enabled, r.id == "unlock", "{}", r.id);
        }
        p.act(&mut s, "layer", "unlock", 0);
        assert!(!layer(&s).props.locked);
        // Several: what is set is set for all.
        s.layer_act(LayerAct::SelectAlso(first), &[]);
        let f = p.build_layer(&s);
        assert!(has(&f, "several") && !has(&f, "name"));
        p.edit(&mut s, "layer", "opacity", 0.5);
        let set = &s.ws.as_ref().expect("open").project.texture_sets[0];
        for id in [first, copy] {
            assert_eq!(set.layer(id).map(|l| l.props.opacity), Some(0.5));
        }
        p.act(&mut s, "layer", "several", 0);
        assert!(layer(&s).is_group());
    }

    /// The brush shelf as it is used: a brush is found, picked up and starred, changed in
    /// Properties, saved with its material and deleted.
    #[test]
    fn brushes_are_picked_starred_saved_and_deleted_on_the_shelf() {
        use cadmium_painting::BuiltinAlpha;
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        let mut p = Panels::default();
        let tiles = |f: &Form| -> Vec<(String, i32, Vec<bool>)> {
            f.rows
                .iter()
                .filter(|r| r.kind == crate::form::RowKind::Tiles)
                .map(|r| (r.options.join(","), r.index, r.marks.clone()))
                .collect()
        };
        p.text(&mut s, "brushes", "brush-search", "dry brush");
        assert_eq!(
            tiles(&p.build_brushes(&s)),
            [("Dry brush".into(), -1, vec![false])]
        );
        s.set_tool(ToolKind::Path);
        p.act(&mut s, "brushes", "brushes/0", 0);
        p.act(&mut s, "brushes", "brushes/0-star", 0);
        assert_eq!(
            tiles(&p.build_brushes(&s)),
            [("Dry brush".into(), 0, vec![true])]
        );
        assert_eq!(s.settings.paint.tool, ToolKind::Path, "a path has a brush");
        assert_eq!(
            s.settings.paint.brush.alpha,
            BrushAlpha::Builtin(BuiltinAlpha::DryBrush)
        );
        // Changed: a second shape and its grain gone.
        p.act(&mut s, "brush", "shape-slot", 1);
        assert!(
            p.grid_alphas(&s)[0].is_none(),
            "a further shape may be none"
        );
        let shape = p.grid_alphas(&s)[1];
        p.act(&mut s, "brush", "alpha", 1);
        assert_eq!(s.settings.paint.brush.more_alphas[0], shape);
        p.act(&mut s, "brush", "grain", 0);
        assert!(s.settings.paint.brush.grain.is_off());
        p.edit(&mut s, "brush", "vary-hue", 0.25);
        assert_eq!(tiles(&p.build_brushes(&s))[0].1, -1, "no longer that brush");
        // Every row of both panels can be built with it.
        assert!(p.build_brush(&s).rows.len() > 30);
        // Saved: it is the brush in use, in its own group.
        p.act(&mut s, "brush", "brush-shelf", 1);
        assert_eq!(p.show_panel, Some(cadmium_core::layout::PanelKind::Brushes));
        p.text(&mut s, "brushes", "save-name", "Weathering");
        p.text(&mut s, "brushes", "save-group", "Tanks");
        p.act(&mut s, "brushes", "save-material", -1);
        p.act(&mut s, "brushes", "save", 0);
        let saved = s.settings.brush_presets.last().expect("saved").clone();
        assert_eq!(
            (saved.name.as_str(), saved.group.as_str()),
            ("Weathering", "Tanks")
        );
        assert!(saved.material.is_some());
        p.text(&mut s, "brushes", "brush-search", "tanks");
        assert_eq!(
            tiles(&p.build_brushes(&s)),
            [("Weathering".into(), 0, vec![false])]
        );
        p.act(&mut s, "brushes", "save-start", 1);
        assert!(s.settings.brush_presets.is_empty());
        assert!(tiles(&p.build_brushes(&s)).is_empty());
        // The shelf shows one group, and the favourites.
        p.text(&mut s, "brushes", "brush-search", "");
        p.act(&mut s, "brushes", "brush-group", 1);
        assert_eq!(tiles(&p.build_brushes(&s))[0].0, "Dry brush");
        p.act(&mut s, "brushes", "brush-group", 0);
        assert_eq!(
            tiles(&p.build_brushes(&s)).len(),
            brush_library::GROUPS.len()
        );
    }

    /// Pictures in a fill and in a mask, by the rows of the layer panel.
    #[test]
    fn fills_and_masks_take_pictures_in_the_layer_panel() {
        use cadmium_painting::{Repeat, TextureProjection};
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        let mut ws =
            cadmium_core::workspace::Workspace::new_project("fixture:cube", 64).expect("workspace");
        ws.add_layer(true).expect("a fill");
        s.ws = Some(ws);
        let mut p = Panels::default();
        let rows = |p: &mut Panels, s: &Session| p.build_layer(s).rows;
        let of = |rows: &[crate::form::FormRow], id: &str| {
            rows.iter()
                .find(|r| r.id == id)
                .cloned()
                .unwrap_or_else(|| panic!("no row {id}"))
        };
        let shown = rows(&mut p, &s);
        assert!(shown.iter().all(|r| !r.id.starts_with("fill.pl.")));
        let picture = of(&shown, "fill.picture.roughness");
        assert_eq!((picture.index, picture.options[0].as_str()), (0, "None"));
        let canvas = picture.options.iter().position(|o| o == "Canvas");
        let canvas = canvas.expect("canvas") as i32;
        p.act(&mut s, "layer", "fill.picture.roughness", canvas);
        p.edit(&mut s, "layer", "fill.px.low", 0.25);
        p.act(&mut s, "layer", "fill.px.invert", 0);
        let planar = TextureProjection::ALL
            .iter()
            .position(|p| *p == TextureProjection::Planar)
            .expect("planar");
        p.act(&mut s, "layer", "fill.pl.projection", planar as i32);
        p.act(&mut s, "layer", "fill.pl.repeat", 2);
        p.text(&mut s, "layer", "fill.pl.center", "0.5, 0, 0");
        p.text(&mut s, "layer", "fill.pl.turn", "nonsense");
        let shown = rows(&mut p, &s);
        assert_eq!(of(&shown, "fill.picture.roughness").index, canvas);
        assert_eq!(of(&shown, "fill.px.high").value, 0.25);
        assert_eq!(of(&shown, "fill.pl.center").text, "0.500, 0.000, 0.000");
        let placed = s.placement(PictureOf::Fill).expect("a picture");
        assert_eq!(placed.repeat, Repeat::ALL[2]);
        assert_eq!(
            placed.turn_deg, [0.0; 3],
            "what is no position changes nothing"
        );
        // None of them any more: a plain fill again.
        p.act(&mut s, "layer", "fill.picture.roughness", 0);
        assert!(s.placement(PictureOf::Fill).is_none());

        // The mask's.
        let (layer, id) = {
            let ws = s.ws.as_mut().expect("ws");
            (ws.active_layer.expect("selected"), ws.new_id())
        };
        let texture = SurfaceTexture::new(TextureSource::Builtin(BuiltinAlpha::Bricks));
        let placement = cadmium_core::pictures::first_placement();
        let ws = s.ws.as_mut().expect("ws");
        let mut mask = Mask::new(MaskBase::Black);
        mask.effects
            .push(MaskEffect::texture(id, texture, placement));
        ws.set_mask(layer, Some(mask), "Mask", false).expect("mask");
        ws.active_effect = Some(id);
        p.edit(&mut s, "layer", "e.px.low", 0.5);
        p.edit(&mut s, "layer", "e.pl.rotation", 30.0);
        p.act(&mut s, "layer", "e.pl.handles", -1);
        let shown = rows(&mut p, &s);
        assert_eq!(of(&shown, "e.px.low").value, 0.5);
        assert_eq!(of(&shown, "e.pl.rotation").value, 30.0);
        assert!(!s.settings.picture_handles);
        p.act(&mut s, "layer", "e.pl.place", 1);
        assert_eq!(of(&rows(&mut p, &s), "e.pl.rotation").value, 0.0);
    }

    /// The library as it is used: a material is found, starred and added, and one of the user's
    /// own is saved, used and deleted.
    /// The project's own channels in the Texture Sets panel: added, named, filled and removed.
    #[test]
    fn own_channels_are_added_named_and_removed_in_the_panel() {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        let mut ws =
            cadmium_core::workspace::Workspace::new_project("fixture:cube", 64).expect("workspace");
        ws.add_layer(true).expect("a fill");
        s.ws = Some(ws);
        let mut p = Panels::default();
        let row = |f: Form, id: &str| f.rows.into_iter().find(|r| r.id == id);
        assert!(row(p.build_set(&s), "channel-name.custom-1").is_none());
        p.act(&mut s, "set", "channel-add", 0);
        p.act(&mut s, "set", "channel-add", 1);
        p.act(&mut s, "set", "channel-add", 1);
        let name = |p: &mut Panels, s: &Session, key: &str| {
            row(p.build_set(s), &format!("channel-name.{key}")).map(|r| r.text)
        };
        assert_eq!(name(&mut p, &s, "custom-1").as_deref(), Some("Value"));
        assert_eq!(
            name(&mut p, &s, "custom-color-2").as_deref(),
            Some("Color 2")
        );
        p.text(&mut s, "set", "channel-name.custom-1", "Wetness");
        assert_eq!(name(&mut p, &s, "custom-1").as_deref(), Some("Wetness"));
        // A name another has is refused, and the one it has stays.
        p.text(&mut s, "set", "channel-name.custom-1", "Roughness");
        assert_eq!(name(&mut p, &s, "custom-1").as_deref(), Some("Wetness"));
        assert_eq!(s.toasts.len(), 1);
        // The layer offers it by that name; taken out of the Texture Set it does no more.
        let fill = row(p.build_layer(&s), "fill.custom-1").expect("offered");
        assert_eq!(fill.label, "Wetness");
        p.act(&mut s, "layer", "fill.custom-1", -1);
        p.edit(&mut s, "layer", "fill.custom-1", 0.7);
        p.act(&mut s, "set", "channel.custom-1", -1);
        assert!(row(p.build_layer(&s), "fill.custom-1").is_none());
        assert!(
            name(&mut p, &s, "custom-1").is_some(),
            "the project still has it"
        );
        p.act(&mut s, "set", "channel.custom-1", -1);
        let fill = row(p.build_layer(&s), "fill.custom-1").expect("back");
        assert_eq!((fill.checked, fill.value), (true, 0.7));
        p.act(&mut s, "set", "channel-remove.custom-1", 0);
        assert!(name(&mut p, &s, "custom-1").is_none());
        assert_eq!(s.toasts.len(), 1);
    }

    #[test]
    fn materials_are_found_added_saved_and_deleted_in_the_library() {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.ws = Some(
            cadmium_core::workspace::Workspace::new_project("fixture:cube", 64).expect("workspace"),
        );
        let mut p = Panels::default();
        let shown = |f: &Form| -> Vec<(String, i32, Vec<bool>)> {
            f.rows
                .iter()
                .filter(|r| r.kind == crate::form::RowKind::Tiles)
                .map(|r| (r.options.join(","), r.index, r.marks.clone()))
                .collect()
        };
        let count = |s: &Session| {
            let ws = s.ws.as_ref().expect("ws");
            ws.project.texture_sets[ws.active_set].layers.len()
        };
        assert!(shown(&p.build_library(&s)).len() > 5, "in groups");
        p.text(&mut s, "library", "library-search", "blue ceramic");
        let f = p.build_library(&s);
        assert_eq!(shown(&f), [("Blue Tiles".into(), -1, vec![false])]);
        assert!(f.pinned >= 3 && f.pinned < f.rows.len());
        // Chosen by a click, added by a double click or the button.
        p.act(&mut s, "library", "library/0", 0);
        p.act(&mut s, "library", "library/0-star", 0);
        assert_eq!(count(&s), 1);
        let f = p.build_library(&s);
        assert_eq!(shown(&f), [("Blue Tiles".into(), 0, vec![true])]);
        assert!(f.rows.iter().any(|r| r.options == ["Add to layers"]));
        p.act(&mut s, "library", "library/0-open", 0);
        p.act(&mut s, "library", "library-chosen", 0);
        assert_eq!(count(&s), 3);

        // Saved under a name, in a group; without a name it stays open.
        p.act(&mut s, "library", "save-start", 1);
        assert!(p.library_saving.is_none(), "it has no mask");
        p.act(&mut s, "library", "save-start", 0);
        p.text(&mut s, "library", "save-name", " ");
        p.act(&mut s, "library", "save", 0);
        assert!(p.library_saving.is_some());
        p.text(&mut s, "library", "save-name", "Pool");
        p.text(&mut s, "library", "save-group", "Holiday");
        p.text(&mut s, "library", "save-tags", "water summer");
        p.act(&mut s, "library", "save", 0);
        assert!(p.library_saving.is_none());
        p.text(&mut s, "library", "library-search", "summer");
        let f = p.build_library(&s);
        assert_eq!(shown(&f), [("Pool".into(), 0, vec![false])]);
        assert!(f.rows.iter().any(|r| r.label == "HOLIDAY"));
        let mine = ["Add to layers", "Export\u{2026}", "Delete"];
        assert!(f.rows.iter().any(|r| r.options == mine));
        p.act(&mut s, "library", "library/0-open", 0);
        assert_eq!(count(&s), 4);
        p.act(&mut s, "library", "library-chosen", 2);
        assert!(s.settings.library.materials.is_empty());
        assert!(shown(&p.build_library(&s)).is_empty());
        // The favourites, by the list.
        p.text(&mut s, "library", "library-search", "");
        p.act(&mut s, "library", "library-group", 1);
        assert_eq!(shown(&p.build_library(&s))[0].0, "Blue Tiles");
    }

    #[test]
    fn shortcut_search_matches_every_word_in_the_name_or_a_shortcut() {
        let keys = ["Ctrl+Shift+N".to_owned()];
        assert!(shortcut_matches("", "New paint layer", &keys));
        assert!(shortcut_matches("new l", "New paint layer", &keys));
        assert!(shortcut_matches("layer new", "New paint layer", &keys));
        assert!(shortcut_matches("ctrl+shift", "New paint layer", &keys));
        assert!(shortcut_matches("paint shift+n", "New paint layer", &keys));
        assert!(!shortcut_matches("new fill", "New paint layer", &keys));
        assert!(!shortcut_matches("alt", "New paint layer", &keys));
    }
}
