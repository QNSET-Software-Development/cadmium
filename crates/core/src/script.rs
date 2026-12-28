//! Pipeline scripting: a headless session driven by JSON commands, one per line, as `cadmium
//! --serve` reads them on stdin. The Python package in `python/cadmium` starts that process and
//! wraps each command in a method; any language can speak the protocol.
//!
//! Request: `{"id": 1, "method": "open", "params": {"path": "crate.glb"}}`.
//! Reply: `{"id": 1, "result": ...}` or `{"id": 1, "error": "message"}`.
//!
//! Commands that run as background jobs in the app (opening, saving, baking, exporting, changing
//! a resolution) wait for the job here, and a job's error becomes the command's error.

mod graphs;
mod plugins;

use crate::by_hand::{ByHand, SeamsAlong};
use crate::export::EXPORT_SIZES;
use crate::session::{Level, PendingAction, Session};
use crate::workspace::{FIXTURE_PREFIX, NewLayer};
use cadmium_document::{
    Command, FilterKind, LayerContent, LayerId, LayerProps, MaskBase, MaskEffect, MaskEffectKind,
    TiledMaterial,
};
use cadmium_export::preset::ExportFormat;
use cadmium_material::Channel;
use cadmium_painting::{SurfaceTexture, TexturePlacement, TextureSource};
use serde_json::{Value, json};
use std::io::{BufRead, Write};
use std::path::PathBuf;

/// Protocol version: bumped when commands change incompatibly.
pub const PROTOCOL: u32 = 1;

/// The most points one `paint` stroke takes.
const MAX_STROKE_POINTS: usize = 100_000;

/// Texture Set resolutions `open` takes for a new project (the powers of two among them).
const OPEN_RESOLUTIONS: std::ops::RangeInclusive<u32> = 64..=8192;

/// The commands, with their parameters, for `help`.
pub const COMMANDS: &[(&str, &str)] = &[
    (
        "version",
        "Cadmium and protocol versions, and the GPU in use",
    ),
    (
        "open",
        "path, [resolution], [uvs: fold|udim]: open a mesh (a new project, at a power of two from 64 to 8192) or a .cdproj; uvs says how UVs outside the 0-1 square are read (default: folded into it when the layout looks tiled, UDIM tiles otherwise)",
    ),
    (
        "save",
        "[path]: save the project (to path, or where it was opened from)",
    ),
    (
        "info",
        "the open project: Texture Sets, their channels and layers",
    ),
    (
        "set_resolution",
        "set, resolution: rebuild a Texture Set at a new resolution",
    ),
    (
        "set_tile_resolution",
        "tile, resolution, [set]: paint a UDIM tile at the set's resolution or a halving of it",
    ),
    (
        "uv_layout",
        "[set]: what the UV layouts are like: islands, how much is filled, overlaps and is stretched (shares), texels per centimeter, and whether the UVs were made here; for one Texture Set or all",
    ),
    (
        "unwrap",
        "[set] (default: all), [seams: automatic|hard_surface|organic|marked (by mark_seams, alone)|keep], [crease (degrees)], [hard_edges], [stretch (0.25: lengths may be off by a quarter)], [areas (1: keep areas, 0: angles)], [facing: straight|up|any], [straighten (degrees)], [margin (texels)], [tiles (UDIM tiles, at most)], [even (the same density everywhere)], [stacked (keep what overlaps together)]: make new UVs. What is on the model stays where it is; mesh maps are baked again. Returns the layouts as uv_layout does",
    ),
    (
        "pack_uvs",
        "[set], [facing], [margin], [tiles], [even], [stacked]: pack the islands there are again, in the shapes they have",
    ),
    (
        "import_mesh_maps",
        "files: [path, ...], [map: normal|world_normal|position|height|id|ao|curvature|thickness|opacity|bent_normal] (default: what the names say), [directx (a normal map with its green the other way)], [set]: use mesh maps that were baked elsewhere, for the UVs the model has, in place of those bake makes (of a UDIM set one file is enough: those of the other tiles beside it are found). With map and files: [] the map is let go again. Returns the maps from elsewhere",
    ),
    (
        "presets",
        "[kind: light|effects|bake], [use: a name], [save: a name], [delete: a name]: the presets of the 3D view's light and effects and of the active Texture Set's bake settings; with a kind, uses one, saves the settings as they are, or deletes one of the user's own",
    ),
    (
        "mark_seams",
        "[along: sharp|borders|none], [crease (degrees, for sharp)], [rays: [[x, y, z, dx, dy, dz], ...] or uvs: [[u, v], ...] of set], [loops], [way], [clear]: mark edges of the model as seams, which unwrap cuts along whatever its seams are. along marks every sharp edge or where the UV islands end now, or takes all marks away; rays and uvs mark the edge nearest to where each hits the model: with loops all that goes on from it, with way also the shortest way from the one before. clear takes marks away instead. Returns how many edges are marked",
    ),
    (
        "move_islands",
        "moves: [{uv: [u, v] (a point on the island), [by: [du, dv]], [turn_deg], [scale]}, ...], [set]: move, turn (to the left, about its middle) and size UV islands. What is painted stays where it is on the model; an island stays within its tile. Returns the layout as uv_layout does",
    ),
    (
        "restore_uvs",
        "[set]: go back to the UVs of the mesh's file",
    ),
    (
        "match_density",
        "texels_per_cm, [set] (default: all): give Texture Sets the resolutions nearest to that texel density",
    ),
    (
        "set_model_size",
        "width, height or depth (meters: the whole model's) or unit (meters to a length of 1 in the mesh): say how large the model really is. Pictures with a real width keep it",
    ),
    (
        "bake",
        "[objects], [everything: true]: bake the mesh maps of every Texture Set that would come out different, or all of them (objects: only these objects' texels); returns the seconds it took and the maps made, by Texture Set",
    ),
    (
        "replace_mesh",
        "path: replace the project's mesh with this file (a revised model): layers, masks and paint are kept, paint is applied again where it lies, new materials get Texture Sets, baked maps are dropped. Returns the project as info does",
    ),
    (
        "set_bake",
        "[set], any bake setting by name (maps, high_poly, cage, ao_rays, ...): change a Texture Set's bake settings",
    ),
    ("smart_materials", "names of the smart materials"),
    (
        "insert_smart_material",
        "name, [set]: insert a smart material above the selected layer",
    ),
    ("smart_masks", "names of the smart masks"),
    (
        "library",
        "the materials and masks of the library, by group",
    ),
    (
        "save_material",
        "layer, path, [name], [group], [tags], [mask], [set]: write a layer (or, with mask, its mask) with its images as a material file (.cdmat), for the library or load_material",
    ),
    (
        "load_material",
        "path, [layer], [set]: insert the material of a material file above the selected layer, or put its mask on \u{201c}layer\u{201d}; returns the layer's id",
    ),
    (
        "brushes",
        "the brushes of the shelf (built-in and saved), by group: what \u{201c}brush\u{201d} of paint can be",
    ),
    (
        "apply_smart_mask",
        "layer, name, [set]: give a layer (name or id) a smart mask",
    ),
    (
        "add_layer",
        "[kind: paint|fill|group|filter|graph], [filter: blur|sharpen|high_pass|levels|color_correction|emboss|bevel|gradient_map|height_to_normal|normal_to_height], [graph: a graph of the project or a ready-made one (see graphs), for the kind graph], [name], [set]: add a layer",
    ),
    (
        "set_filter",
        "layer, [set], [kind], [channels], [radius], [amount], [low], [high], [gamma], [hue], [saturation], [brightness], [contrast], [angle], [strength], [threshold], [stops: [[position, #rrggbb], ...]]: a filter layer's settings",
    ),
    (
        "add_anchor",
        "layer, target, [channel], [stack], [blend], [opacity], [set]: add an anchor to a layer's mask (stack: read the stack's result above the target instead of its paint)",
    ),
    (
        "set_layer",
        "layer, [set], [name], [opacity], [visible], [blend], [channel], [locked], [color: red|orange|yellow|green|blue|purple|gray|none]: change a layer (blend: Normal, Multiply, Screen, Overlay, Add, Subtract, Darken, Lighten, Difference, Hue, Saturation, Color or Luminosity; of a group also Pass through, its usual one: any other puts the group together by itself first); with \u{201c}channel\u{201d}, opacity, visible and blend are for that channel alone (blend \u{201c}layer\u{201d}: as the others)",
    ),
    (
        "limit_layer",
        "layer, [set], [only: [object, ...]], [except: [object, ...]], [tiles: [1001, ...]], [except_tiles: [...]]: limit a layer to objects of the mesh and UDIM tiles, or leave it off them; with none of them it is everywhere. Rays that paint it pass through the parts it is not on",
    ),
    (
        "tile_layer",
        "layer, [set], [size: 128|256|512|1024|2048|4096 (texels of one repeat; 1024)], [tiled (false: an ordinary layer again)]: make a fill whose pictures or graph repeat by the UVs a tiled material: the 3D view shows the detail of its tile, and \u{201c}export\u{201d} can write it apart",
    ),
    (
        "copy_layers",
        "layers: [layer, ...], [set], [to], [linked]: copy layers (in \u{201c}linked\u{201d} copies, which follow the originals) to the top of Texture Set \u{201c}to\u{201d}, or above them; returns their ids",
    ),
    (
        "unlink_layer",
        "layer, [set]: make a linked copy a layer of its own",
    ),
    (
        "group_layers",
        "layers: [layer, ...], [set], [name]: put layers into a new group; returns its id",
    ),
    (
        "move_layer",
        "layer, [set], and one of: into (a group), above, below (a layer), or top: true",
    ),
    (
        "flatten",
        "layers: [layer, ...], [set]: add a layer of pictures that looks as they do together, and hide them; returns its id",
    ),
    (
        "export_layers",
        "layers: [layer, ...], folder, [set]: write what layers lay over the others as PNG files, a picture per channel with their coverage as its opacity, and the mask of a single layer; returns the files",
    ),
    (
        "import_material",
        "files: [image, ...], [set], [placement], [name]: a fill layer made of a material's image files, each by what its name says it holds (Color, Roughness, Metallic, Normal, NormalDX, Height, AO, Opacity, Emissive, ORM, ...); the Texture Set gains the channels it lacks. Returns the layer's id, its channels and the files left out",
    ),
    (
        "add_channel",
        "[name], [kind: value|color], [set]: gives a Texture Set a channel of the project's own (four of values and four of colors at most), which the surface makes nothing of: painted, filled and masked as others, and exported under its name; returns what files and scripts can call it besides (custom_1, custom_color_1, ...)",
    ),
    (
        "name_channel",
        "channel, name (or empty: none): calls one of the project's own channels something else",
    ),
    (
        "remove_channel",
        "channel: takes one of the project's own channels out of every Texture Set, and its name away",
    ),
    (
        "set_channels",
        "channels: [name, ...], [set]: the channels a Texture Set has (Base Color, Metallic, Roughness, Normal, Height, Ambient Occlusion, Opacity, Emissive; and OpenPBR's: Specular Level, Specular Color, Anisotropy, Anisotropy Angle, Coat, Coat Color, Coat Roughness, Fuzz, Fuzz Color, Fuzz Roughness, Subsurface, Subsurface Color, Transmission, Transmission Color, Thin Film, Thin Film Thickness; and the project's own: see add_channel)",
    ),
    (
        "set_surface",
        "[set], [reset: true (back to the usual surface first)], [opacity: blend|cutout|ignore], [cutoff], [emission], [ior], [diffuse_roughness], [coat_ior], [coat_darkening], [coat_relief], [thin_walled], [transmission_depth (cm)], [transmission_scatter: [r, g, b]], [transmission_scatter_anisotropy], [dispersion], [abbe_number], [subsurface_radius (cm)], [subsurface_radius_scale: [r, g, b]], [subsurface_anisotropy], [thin_film_ior], [displacement (of the model's size, for a height of 1)]: what a Texture Set's surface is like all over, beside its channels (OpenPBR 1.1); returns all of it",
    ),
    (
        "set_view",
        "[mode (as the view's toolbar names them)], [exposure], [environment (its brightness)], [light: {environment, rotation, main: environment|camera|placed, strength, angle, height, shadows, shadow_strength, shadow_softness, ground_shadow, backdrop: dark|environment|color, backdrop_blur, backdrop_color}], [wire: {on, color, opacity}], [effects: {on, bloom, glare, focus, color, vignette, fringe, distortion, sharpen, grain: each {on, ...}}], [display: {transform: film|standard|aces|agx|neutral|table, and for table: file (.ocio, .cube, .spi1d, .spi3d), display, view (of a configuration; its first ones when empty)}], [shape: {on, detail: low|medium|high|highest} (height shown as shape)], [tiles (the detail of tiled materials; true)], [reset: true]: how the 3D view is lit and shown; returns all of it",
    ),
    (
        "render",
        "path (.png, .jpg, .tif, .tga), [width: 1280], [height: 800], [camera: a camera's name, or {eye, target, fov}], [transparent], [quality (of JPEG files)], [samples: path trace it, with this many paths through each pixel], [bounces: 8], [processor: trace on the processor, not the graphics card], [denoise: take the noise out of it]: draw a picture of the 3D view",
    ),
    (
        "set_fill",
        "layer, [set], [base_color: #rrggbb], [roughness], [metallic], [height], [emissive: #rrggbb], [ambient_occlusion], [channel_opacity], [values: {channel: a number, or a color as #rrggbb} for any other channel (Coat, Fuzz, Subsurface Color, ...)], [clear: [channel, ...]], [textures: {channel: picture}], [placement]: a fill layer's values (clear: channels it no longer fills) and pictures. A picture is an imported image's name, a file, or a built-in texture (paper, canvas, wood_grain, ...), or {texture, component: color|red|green|blue|alpha, low, high (the values, or colors, black and white stand for), invert, strength and directx (a normal map's)}; null takes it away. [shape: a picture that cuts the layer out (an image by its alpha), or null]. [graph: a procedural graph (of the project, or a ready-made one: see graphs) that gives the channels it has outputs for, or null], [graph_values: {parameter: a number or #rrggbb, null for its default}], [graph_seed: a whole number]. placement: {projection: uv|triplanar|planar|cylindrical|spherical|warp, size (of a repeat: of the UV tile or a turn, or of the model) or repeats, stretch, rotation_deg, real_width (of a repeat, in meters: kept on any model), offset: [u, v], repeat: tile|mirror|once, center: [x, y, z] (from the model's middle, in model sizes), turn_deg: [x, y, z], blend, max_angle_deg, depth}. [warp]: the grid of a picture that is warped: {columns, rows, fit: wrap|project|flat, size: [width, height] (in model sizes), depth (how far from it the surface takes the picture; 0: by itself), lay: true (put it back on the surface), points: [{column, row, and ray: [...] or at: [x, y, z] (as center), [normal]}, ...]}",
    ),
    (
        "add_decal",
        "image (a file or an imported image; SVG files too) or text, ray: [ox, oy, oz, dx, dy, dz] or uv: [u, v] (where it goes), [size: its width, as a share of the model's size: 0.25], [up: [x, y, z]], [turn: degrees], [colors: false paints the values below in the image's shape], [base_color], [roughness], [metallic], [height], [emissive], [ambient_occlusion], [channel_opacity], [values], [placement], [warp] (all three as in set_fill), [name], [set]; for a text also what set_text takes: put a picture or a text on the model as a layer that is only where it is. Returns the layer's id",
    ),
    (
        "set_text",
        "layer, [path: the text of the ribbon along this path of a paint layer, by the number paint returned], [set], [text], [font (the \u{201c}fonts\u{201d} command lists them)], [weight: 100 to 950], [italic], [align: left|center|right], [letter_spacing], [line_spacing], [outline: how thick; 0 is solid] (lengths in heights of the type): change a text. Its letters keep their size",
    ),
    (
        "fonts",
        "the fonts text can be set in, each with its styles",
    ),
    ("delete_layer", "layer, [set]: delete a layer"),
    (
        "hide",
        "[sets: [name, ...]], [objects: [name, ...]]: hide parts of the model. Rays pass through what is hidden, and strokes painted meanwhile leave it alone, for good",
    ),
    (
        "show",
        "[sets], [objects], [only: true]: show parts again (all of them when none is named), or with \u{201c}only\u{201d} these and no others of their kind",
    ),
    (
        "add_camera",
        "eye: [x, y, z], target: [x, y, z], [name], [fov: degrees], [height: world units, for a view without perspective]: keep a camera in the project",
    ),
    ("delete_camera", "name: delete one of the project's cameras"),
    (
        "export_presets",
        "names of the export presets (built-in and saved)",
    ),
    (
        "export_model",
        "path (.glb, .gltf, .fbx, .obj, .usda or .usdz), [textures (default true)], [polygons (keep faces with more than three corners: FBX, OBJ and USD)], [subdivide: 0-6 (cut every triangle into four, this many times)], [relief (meters from the lowest to the highest: the painted height becomes the shape)], [size], [bake], [padding], [sets]: write the model with its UVs and textures for other programs; returns the files",
    ),
    (
        "files",
        "(none): the files the project is made of: name, what it is (mesh, bake, image), path, state (same, changed, missing) and whether the project has a copy",
    ),
    (
        "set_color_space",
        "image (by name), space: srgb|linear_srgb|aces_cg|aces2065_1|display_p3|linear_rec2020: says what the colors of an imported image are; it is read again. Returns files",
    ),
    (
        "update_files",
        "[names]: read the images that changed on disk again (default: all of them; one undo step); returns files",
    ),
    (
        "find_files",
        "folder: look for the files that are missing in a folder and below; returns files",
    ),
    (
        "set_file",
        "file (its name or path), path: where a file of the project is now; returns files",
    ),
    (
        "embed_mesh",
        "embed (true: the project keeps a copy of its mesh; false: it needs the file); returns files",
    ),
    (
        "export",
        "folder, [preset (its name, or a .cdexport file)], [format: png|tga|tiff|jpeg|exr], [size (of the longer side; Texture Sets worked on smaller are painted again at it, a UDIM tile at a time)], [bake (their mesh maps at that size; default true)], [padding], [quality (of JPEG files, 1 to 100)], [color_space (of colors): srgb|linear_srgb|aces_cg|aces2065_1|display_p3|linear_rec2020], [layered: tiled materials apart: textures without them, how much of each texel is each one's, and one repeat of each; how they go together is in the manifest], [plugins: [\"plugin/exporter\", ...]: what plugins write with them], [sets]: export",
    ),
    (
        "paint",
        "layer, rays: [[ox, oy, oz, dx, dy, dz], ...] or uvs: [[u, v], ...], [set], [mask: true or an effect], [tool: paint|erase|smudge|clone|blur], [size or radius], [hardness], [flow], [opacity], [spacing], [base_color], [roughness], [metallic], [height], [emissive], [values: as in set_fill], [value]: paint one stroke on a paint layer, or on a Paint effect of a layer's mask (value: the gray painted there). smudge, clone and blur work on [channels: names] (all of the set's when not given), reading [sample_all: the layers below too]; clone copies from [source: a ray or a UV, where the stroke's first point copies from]; blur takes [blur: the kernel as a share of the brush, 0.02 to 2]. [image: a file or an imported image's name] paints that picture on [image_channel: base_color], placed at [image_center], [image_size] high, turned [image_rotation] degrees, [image_tile: repeated], [image_space: screen|brush]. Strokes by rays are seen through [camera: {eye, target, up, fov, aspect}] (from the first ray when not given). [fill: triangle|polygon|mesh|uv_island|material] fills (or, with the erase tool, clears) what each point selects instead of painting dabs. The brush's stamp and dynamics as in the Brush panel: [alpha: round, a built-in or imported alpha's name, or a file], [angle], [aspect], [follow_path], [size_jitter], [angle_jitter], [flow_jitter], [scatter], [size_fade_in], [flow_fade_in], [size_fade_out], [opacity_fade_out], [more_alphas: up to three more shapes, one picked at random for each dab], [grain: an alpha or texture that lies still under the stroke, or none] with [grain_scale: brush radii] and [grain_depth], [vary: {hue, saturation, lightness, roughness, height}, how much dabs differ], or all of it from [brush: a brush of the shelf, by name], [backface: degrees], [occlusion: no painting through the model], [align: camera|surface|uv|stroke]; symmetry: [mirror: axes such as \"x\" or \"xz\"], [radial: copies], [radial_axis: x|y|z], [symmetry_center: [x, y, z]]; [stencil: an image] masks every dab, placed by [stencil_center], [stencil_size], [stencil_rotation], [stencil_tile], [stencil_invert]. [path: true] lays a path through the points instead (for the tools paint, erase, smudge and blur), and keeps it with the stroke: [closed], [point_sizes], [point_opacities], [corners: [point, ...]], [filled: true covers what it goes round], [ribbon: a picture laid along it: its name (a built-in ribbon such as stitches, zip, rope or chain, an image, a file) or {picture, or text: what it says or {text, and what set_text takes}, fit: repeat|stretch|once, stretch (its length), start, end (shares of the picture only the ends show), align (where along the path, for once), offset, flip: [along, across], colors, relief}]",
    ),
    (
        "mask",
        "layer, [set]: the layer's mask (base, effects with their ids and settings), or null",
    ),
    (
        "add_mask",
        "layer, [base: white|black], [set]: give a layer a mask",
    ),
    (
        "set_mask",
        "layer, [enabled], [invert], [base], [set]: change a mask",
    ),
    ("remove_mask", "layer, [set]: remove a layer's mask"),
    (
        "add_effect",
        "layer, kind: paint|fill|picture (with texture and placement, as in set_fill)|graph (with graph: a graph's name, values: {parameter: value}, seed, placement)|levels|curve|blur|warp or a generator (edge_wear, dirt, directional, gradient, noise, cellular, scratches, mesh_map, color_selection), [name], [opacity], [blend], [enabled], [set], and any setting of the kind by name: add an effect to a layer's mask (made black first if there is none)",
    ),
    (
        "graphs",
        "the project's procedural graphs, and the ready-made ones: what each gives (channels, or a mask), its parameters, and which layers use it",
    ),
    (
        "node_kinds",
        "what graphs are built of: each kind of node with its settings, inputs and outputs",
    ),
    (
        "get_graph",
        "graph (name or id): a graph's definition: {name, info, params: [{key, name, kind: value|color|position, default, min, max, whole}], nodes: [{id, kind, a kind's settings, inputs: {name: a number, [r, g, b] (linear) or {node, output}}, at: [x, y]}]}",
    ),
    (
        "set_graph",
        "[graph: name or id; a new one when not given], [definition: as get_graph gives it] or [from: a ready-made graph], [name]: put a graph in the project, or change one: everything that uses it follows. Returns its id",
    ),
    (
        "set_node",
        "graph, node (id), [inputs: {name: a number, #rrggbb, [r, g, b], {node, output}, or null for the usual}], [settings: {name: value}], [name]: change one node of a graph",
    ),
    ("remove_graph", "graph: remove a graph nothing uses"),
    (
        "set_effect",
        "layer, effect (id or name), [name], [opacity], [blend], [enabled], [set], and any setting of its kind by name: change a mask effect",
    ),
    (
        "remove_effect",
        "layer, effect, [set]: remove a mask effect",
    ),
    (
        "subscribe",
        "events: [log, progress, opened, changed, baked, saved, exported]: send {\"event\": ...} lines for these before each reply (log: what the session reports; progress: a running job's; the others: what a command did to the project)",
    ),
    (
        "quick_mask",
        "action: edit | invert | clear, set?: the Texture Set's quick mask. edit adds it when there is none (a layer named \u{201c}Quick mask\u{201d}, at the top, whose mask is painted with paint(layer=\"Quick mask\", mask=true, \u{2026})); strokes painted on other layers afterward are limited by it; invert turns it inside out; clear removes it. Returns whether the quick mask now limits strokes",
    ),
    (
        "skew_map",
        "action: edit | clear, set?: the Texture Set's skew map for baking. edit adds it when there is none (a layer named \u{201c}Bake skew\u{201d}, at the top, whose mask is painted with paint(layer=\"Bake skew\", mask=true, \u{2026})): where it is painted, the rays that project a high poly leave the paint mesh straight instead of along its smoothed normals (set_bake has skew_protect_edges, skew_edge_distance and skew_edge_contrast for its hard edges); clear removes it. Returns whether the next bake uses a skew map",
    ),
    (
        "load_plugin",
        "path (a plugin's folder), [allow: [edit, projects, files, all-files] (what it may do: everything its plugin.json asks for has to be among them)]: start a plugin; returns what it adds. In a script no plugin runs that was not loaded, and what plugins ask the user stays unanswered",
    ),
    ("unload_plugin", "plugin (its id): stop a plugin"),
    (
        "plugins",
        "the plugins that were loaded, with what each adds and the last lines of its log",
    ),
    (
        "run_plugin_action",
        "plugin, action: choose an entry of a plugin's menu, and wait for it; returns what its function gave",
    ),
    (
        "plugin_rows",
        "plugin, panel or tool: the rows a plugin shows there",
    ),
    (
        "set_plugin_row",
        "plugin, panel or tool, row (its label, or a button's), [value]: change a row, as the user would",
    ),
    (
        "use_plugin_tool",
        "plugin, tool, rays: [[ox, oy, oz, dx, dy, dz], ...]: press a plugin's tool at the first ray, drag it over the others and let go",
    ),
    (
        "import_with_plugin",
        "plugin, importer, path: have a plugin's importer read a file",
    ),
    ("undo", "undo the last change"),
    ("redo", "redo"),
    ("help", "this list"),
    ("quit", "end the session"),
];

/// A session answering script commands.
#[derive(Debug)]
pub struct ScriptServer {
    pub session: Session,
    /// `quit` was received.
    pub done: bool,
    /// The events the client asked for (see the `subscribe` command).
    events: std::collections::BTreeSet<String>,
}

/// What is left of a command once the job it started is over.
pub type Finish = Box<dyn FnOnce(&mut Commands) -> Result<Value, String>>;

/// Looks how far something is that is not the session's job: its answer, once it is over.
pub type Poll = Box<dyn FnMut(&mut Commands) -> Option<Result<Value, String>>>;

/// How far a command is.
pub enum Step {
    Done(Value),
    /// It started a job (a bake, an export, ...): its answer is ready when the session's job and
    /// save are over.
    Job(Finish),
    /// It goes on beside the session (path tracing, a plugin): it is asked now and then.
    Poll(Poll),
}

impl std::fmt::Debug for Step {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Step::Done(v) => f.debug_tuple("Done").field(v).finish(),
            Step::Job(_) => f.write_str("Job"),
            Step::Poll(_) => f.write_str("Poll"),
        }
    }
}

/// The commands, on a session: the scripting server's own, or the application's, where plugins
/// use them.
#[derive(Debug)]
pub struct Commands<'a> {
    pub session: &'a mut Session,
}

/// The events a client can subscribe to: what the session reports and a running job's
/// progress, and what happened to the project (one opened, changed, baked, saved, textures
/// exported).
const EVENTS: [&str; 7] = [
    "log", "progress", "opened", "changed", "baked", "saved", "exported",
];

/// What of the session the project events are told from, before and after a command.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Watched {
    /// Which workspace is open, and its revision.
    pub generation: u64,
    pub open: bool,
    pub revision: u64,
    /// The stored bake of each Texture Set (by identity).
    pub bakes: Vec<Option<usize>>,
    pub path: Option<PathBuf>,
    modified: bool,
}

impl Watched {
    pub fn of(s: &Session) -> Watched {
        let ws = s.ws.as_ref();
        Watched {
            generation: s.mesh_generation,
            open: ws.is_some(),
            revision: ws.map_or(0, |w| w.revision),
            bakes: ws.map_or_else(Vec::new, |w| {
                w.project
                    .texture_sets
                    .iter()
                    .map(|t| t.baked.as_ref().map(|b| std::sync::Arc::as_ptr(b) as usize))
                    .collect()
            }),
            path: ws.and_then(|w| w.project_path.clone()),
            modified: ws.is_some_and(|w| w.modified),
        }
    }
}

/// The parameters of `paint`.
const PAINT_PARAMETERS: &[&str] = &[
    "brush",
    "more_alphas",
    "grain",
    "grain_scale",
    "grain_depth",
    "vary",
    "size_fade_out",
    "opacity_fade_out",
    "point_sizes",
    "point_opacities",
    "corners",
    "layer",
    "set",
    "mask",
    "rays",
    "uvs",
    "tool",
    "fill",
    "path",
    "closed",
    "filled",
    "ribbon",
    "particles",
    "alpha",
    "angle",
    "aspect",
    "follow_path",
    "size_jitter",
    "angle_jitter",
    "flow_jitter",
    "scatter",
    "size_fade_in",
    "flow_fade_in",
    "backface",
    "occlusion",
    "align",
    "mirror",
    "radial",
    "radial_axis",
    "symmetry_center",
    "stencil",
    "stencil_center",
    "stencil_size",
    "stencil_rotation",
    "stencil_tile",
    "stencil_invert",
    "channels",
    "source",
    "blur",
    "sample_all",
    "camera",
    "image",
    "image_channel",
    "image_center",
    "image_size",
    "image_rotation",
    "image_tile",
    "image_space",
    "size",
    "radius",
    "hardness",
    "flow",
    "opacity",
    "spacing",
    "base_color",
    "roughness",
    "metallic",
    "height",
    "emissive",
    "value",
    "channel_opacity",
    "values",
];

/// What `set_surface` takes: the settings by the names of `SurfaceSettings`' fields.
const SURFACE_PARAMETERS: &[&str] = &[
    "set",
    "reset",
    "opacity",
    "cutoff",
    "emission",
    "ior",
    "diffuse_roughness",
    "coat_ior",
    "coat_darkening",
    "coat_relief",
    "thin_walled",
    "transmission_depth",
    "transmission_scatter",
    "transmission_scatter_anisotropy",
    "dispersion",
    "abbe_number",
    "subsurface_radius",
    "subsurface_radius_scale",
    "subsurface_anisotropy",
    "thin_film_ior",
    "displacement",
];

/// What every effect has, whatever its kind (the parameters `add_effect` and `set_effect` do
/// not take as settings of the kind).
const EFFECT_PARAMETERS: [&str; 8] = [
    "layer", "effect", "set", "kind", "name", "opacity", "blend", "enabled",
];

/// `name` as the settings are spelled: lower case, with `_` for spaces and dashes (and what has
/// another name now by that).
fn snake(name: &str) -> String {
    let name = crate::names::current(name);
    name.trim().to_lowercase().replace([' ', '-'], "_")
}

/// A number in `[lo, hi]` under `key`, or `default`.
fn ranged(params: &Value, key: &str, lo: f64, hi: f64, default: f32) -> Result<f32, String> {
    match number(params, key)? {
        None => Ok(default),
        Some(v) if (lo..=hi).contains(&v) => Ok(v as f32),
        Some(v) => Err(format!("\u{201c}{key}\u{201d} {v} is outside [{lo}, {hi}]")),
    }
}

/// The numbers of the list `v` (a point, a ray), all finite.
fn numbers(v: &Value, count: usize, what: &str) -> Result<Vec<f32>, String> {
    let list = v
        .as_array()
        .filter(|l| l.len() == count)
        .ok_or_else(|| format!("{what} is a list of {count} numbers, not {v}"))?;
    list.iter()
        .map(|x| {
            x.as_f64()
                .map(|x| x as f32)
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("{what} is a list of {count} numbers, not {v}"))
        })
        .collect()
}

/// A new mask effect of the kind named `kind` (an effect's, or a generator's).
fn new_effect(id: LayerId, kind: &str) -> Result<MaskEffect, String> {
    let key = snake(kind);
    Ok(match key.as_str() {
        "paint" => MaskEffect::paint(id),
        "fill" => MaskEffect::fill(id, 1.0),
        "picture" => MaskEffect::texture(
            id,
            SurfaceTexture::new(TextureSource::Builtin(
                cadmium_painting::BuiltinAlpha::Paper,
            )),
            crate::pictures::first_placement(),
        ),
        "levels" => MaskEffect::levels(id),
        "curve" => MaskEffect::curve(id),
        "blur" => MaskEffect::blur(id),
        "warp" => MaskEffect::warp(id),
        // (Which graph, `graphs::effect_settings` finds.)
        "graph" => {
            let with = cadmium_graph::GraphUse::new(Default::default());
            let mut effect = MaskEffect::graph(id, with, "Graph");
            if let MaskEffectKind::Graph { placement, .. } = &mut effect.kind {
                *placement = crate::graphs::first_placement(true);
            }
            effect
        }
        "anchor" => return Err("anchors are added with add_anchor".into()),
        _ => {
            let generator = cadmium_procedural::Generator::defaults()
                .into_iter()
                .find(|g| {
                    snake(g.label()) == key
                        || serde_json::to_value(g)
                            .ok()
                            .and_then(|v| v.get("type").and_then(Value::as_str).map(str::to_owned))
                            .is_some_and(|t| t == key)
                })
                .ok_or_else(|| {
                    format!(
                        "unknown effect \u{201c}{kind}\u{201d} (paint, fill, picture, graph, levels, curve, blur, warp, edge_wear, dirt, directional, gradient, noise, cellular, scratches, mesh_map, color_selection)"
                    )
                })?;
            MaskEffect::generator(id, generator)
        }
    })
}

/// `kind` with the settings in `params` written over its own, by field name: its own fields,
/// a generator's, and a generator's `breakup` (given whole, as an object, or field by field).
/// A name the kind does not have is an error that lists the ones it has; the result is checked
/// against the ranges the interface offers.
fn effect_with_settings(kind: &MaskEffectKind, params: &Value) -> Result<MaskEffectKind, String> {
    let mut value = serde_json::to_value(kind).map_err(|e| e.to_string())?;
    let Some(given) = params.as_object() else {
        return Ok(kind.clone());
    };
    // The names that can be set, for the error message.
    let fields = |v: &Value, skip: &[&str]| -> Vec<String> {
        v.as_object()
            .map(|o| {
                o.keys()
                    .filter(|k| !skip.contains(&k.as_str()))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    };
    const OWN_SKIP: [&str; 4] = ["kind", "generator", "strokes", "layer"];
    let mut known = fields(&value, &OWN_SKIP);
    if let Some(g) = value.get("generator") {
        known.extend(fields(g, &["type"]));
    }
    for (key, v) in given {
        if EFFECT_PARAMETERS.contains(&key.as_str()) || v.is_null() {
            continue;
        }
        let own = value
            .as_object()
            .is_some_and(|o| o.contains_key(key) && !OWN_SKIP.contains(&key.as_str()));
        let slot = if own {
            value.as_object_mut()
        } else {
            let generator = value.get_mut("generator").and_then(Value::as_object_mut);
            match generator {
                Some(g) if g.contains_key(key) && key != "type" => {
                    // (A breakup given as an object changes the fields it names.)
                    if key == "breakup"
                        && let (Some(into), Some(from)) = (
                            g.get_mut("breakup").and_then(Value::as_object_mut),
                            v.as_object(),
                        )
                    {
                        for (k, x) in from {
                            if !into.contains_key(k) {
                                return Err(format!(
                                    "a breakup has no setting \u{201c}{k}\u{201d}"
                                ));
                            }
                            into.insert(k.clone(), x.clone());
                        }
                        continue;
                    }
                    Some(g)
                }
                _ => None,
            }
        };
        match slot {
            Some(slot) => {
                // A value of the wrong type is named with its setting (the reader of the
                // whole effect would only say what it expected).
                let before = slot.insert(key.clone(), v.clone());
                if serde_json::from_value::<MaskEffectKind>(value.clone()).is_err() {
                    return Err(format!(
                        "\u{201c}{key}\u{201d} cannot be {v}{}",
                        before.map_or_else(String::new, |b| format!(" (it is {b})"))
                    ));
                }
            }
            None => {
                return Err(format!(
                    "a {} effect has no setting \u{201c}{key}\u{201d} (it has: {})",
                    kind.label().to_lowercase(),
                    known.join(", ")
                ));
            }
        }
    }
    let kind: MaskEffectKind =
        serde_json::from_value(value).map_err(|e| format!("bad effect setting: {e}"))?;
    kind.validate()?;
    Ok(kind)
}

/// A mask for a script to read: its strokes are counted, not listed.
fn mask_summary(mask: &cadmium_document::Mask) -> Value {
    let mut value = serde_json::to_value(mask).unwrap_or(Value::Null);
    if let Some(effects) = value.get_mut("effects").and_then(Value::as_array_mut) {
        for e in effects {
            // An effect's settings beside its name: flat, as `set_effect` takes them.
            if let Some(strokes) = e.pointer_mut("/kind/strokes") {
                *strokes = json!(strokes.as_array().map_or(0, Vec::len));
            }
        }
    }
    value
}

fn param<'a>(params: &'a Value, key: &str) -> Option<&'a Value> {
    params.get(key).filter(|v| !v.is_null())
}

fn string(params: &Value, key: &str) -> Result<String, String> {
    param(params, key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("missing string parameter \u{201c}{key}\u{201d}"))
}

/// The optional number `key`. Something else under that name is an error: ignoring it would
/// let a script believe it had set a value.
fn number(params: &Value, key: &str) -> Result<Option<f64>, String> {
    match param(params, key) {
        None => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("\u{201c}{key}\u{201d} must be a number, not {v}")),
    }
}

/// The project's files as scripts see them.
fn files_value(s: &mut Session) -> Value {
    use crate::files::FileUse;
    let files = s.look_at_files_now().to_vec();
    let project = s.ws.as_ref().map(|ws| &ws.project);
    let space = |f: &crate::files::ProjectFile| match f.is {
        FileUse::Image(id) => Some(project?.resource(id)?.source.as_ref()?.space),
        _ => None,
    };
    files
        .iter()
        .map(|f| {
            json!({
                "name": f.name,
                "is": match f.is {
                    FileUse::Mesh => "mesh",
                    FileUse::Bake(_) => "bake",
                    FileUse::Image(_) => "image",
                },
                "path": f.path.display().to_string(),
                "state": f.state,
                "copy": f.copy,
                "color_space": space(f),
            })
        })
        .collect()
}

/// The optional colour space `key`.
fn color_space(
    params: &Value,
    key: &str,
) -> Result<Option<cadmium_material::space::ColorSpace>, String> {
    param(params, key)
        .map(|v| {
            serde_json::from_value(v.clone()).map_err(|e| format!("bad \u{201c}{key}\u{201d}: {e}"))
        })
        .transpose()
}

/// The colour space called `name`, as `set_color_space` has them.
pub(crate) fn space_named(name: &str) -> Result<cadmium_material::space::ColorSpace, String> {
    serde_json::from_value(json!(name)).map_err(|e| format!("bad \u{201c}space\u{201d}: {e}"))
}

/// A texture's size: one number for a square, width and height otherwise.
fn size_value([w, h]: [u32; 2]) -> Value {
    if w == h { json!(w) } else { json!([w, h]) }
}

/// The optional whole number `key` (not negative).
fn whole(params: &Value, key: &str) -> Result<Option<u32>, String> {
    match number(params, key)? {
        None => Ok(None),
        Some(v) if v >= 0.0 && v <= f64::from(u32::MAX) && v.fract() == 0.0 => Ok(Some(v as u32)),
        Some(v) => Err(format!(
            "\u{201c}{key}\u{201d} must be a whole number, not {v}"
        )),
    }
}

/// The optional text `key`.
fn text<'a>(params: &'a Value, key: &str) -> Result<Option<&'a str>, String> {
    match param(params, key) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(Some)
            .ok_or_else(|| format!("\u{201c}{key}\u{201d} must be text, not {v}")),
    }
}

/// The optional switch `key`.
fn flag(params: &Value, key: &str) -> Result<Option<bool>, String> {
    match param(params, key) {
        None => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| format!("\u{201c}{key}\u{201d} must be true or false, not {v}")),
    }
}

/// The optional list `key`.
fn list<'a>(params: &'a Value, key: &str) -> Result<Option<&'a Vec<Value>>, String> {
    match param(params, key) {
        None => Ok(None),
        Some(v) => v
            .as_array()
            .map(Some)
            .ok_or_else(|| format!("\u{201c}{key}\u{201d} must be a list, not {v}")),
    }
}

/// The parameters each command takes (`None`: the command checks them itself). A misspelt
/// parameter is an error, not something to ignore silently.
pub(crate) fn parameters(method: &str) -> Option<&'static [&'static str]> {
    Some(match method {
        "open" => &["path", "resolution", "uvs"],
        "save" => &["path"],
        "replace_mesh" => &["path"],
        "quick_mask" => &["action", "set"],
        "skew_map" => &["action", "set"],
        "set_resolution" => &["set", "resolution"],
        "set_tile_resolution" => &["set", "tile", "resolution"],
        "bake" => &["objects", "everything"],
        "uv_layout" | "restore_uvs" => &["set"],
        "unwrap" => &[
            "set",
            "seams",
            "crease",
            "hard_edges",
            "stretch",
            "areas",
            "facing",
            "straighten",
            "margin",
            "tiles",
            "even",
            "stacked",
        ],
        "import_mesh_maps" => &["files", "map", "directx", "set"],
        "presets" => &["kind", "use", "save", "delete"],
        "mark_seams" => &[
            "along", "crease", "rays", "uvs", "set", "loops", "way", "clear",
        ],
        "move_islands" => &["moves", "set"],
        "pack_uvs" => &["set", "facing", "margin", "tiles", "even", "stacked"],
        "match_density" => &["set", "texels_per_cm"],
        "set_model_size" => &["width", "height", "depth", "unit"],
        "insert_smart_material" => &["name", "set"],
        "apply_smart_mask" => &["layer", "name", "set"],
        "save_material" => &["layer", "path", "name", "group", "tags", "mask", "set"],
        "load_material" => &["path", "layer", "set"],
        "add_layer" => &["kind", "filter", "graph", "name", "set"],
        "get_graph" | "remove_graph" => &["graph"],
        "set_graph" => &["graph", "definition", "from", "name"],
        "set_node" => &["graph", "node", "inputs", "settings", "name"],
        "set_layer" => &[
            "layer", "set", "name", "opacity", "visible", "blend", "channel", "locked", "color",
        ],
        "limit_layer" => &["layer", "set", "only", "except", "tiles", "except_tiles"],
        "tile_layer" => &["layer", "set", "size", "tiled"],
        "copy_layers" => &["layers", "set", "to", "linked"],
        "unlink_layer" => &["layer", "set"],
        "group_layers" => &["layers", "set", "name"],
        "move_layer" => &["layer", "set", "into", "above", "below", "top"],
        "flatten" => &["layers", "set"],
        "export_layers" => &["layers", "folder", "set"],
        "import_material" => &["files", "set", "placement", "name"],
        "set_channels" => &["channels", "set"],
        "add_channel" => &["name", "kind", "set"],
        "name_channel" => &["channel", "name"],
        "remove_channel" => &["channel"],
        "set_surface" => SURFACE_PARAMETERS,
        "set_view" => &[
            "exposure",
            "environment",
            "light",
            "wire",
            "effects",
            "display",
            "shape",
            "tiles",
            "mode",
            "reset",
        ],
        "render" => &[
            "path",
            "width",
            "height",
            "camera",
            "transparent",
            "quality",
            "samples",
            "bounces",
            "processor",
            "denoise",
        ],
        "hide" => &["sets", "objects"],
        "show" => &["sets", "objects", "only"],
        "add_camera" => &["eye", "target", "name", "fov", "height"],
        "delete_camera" => &["name"],
        "set_fill" => &[
            "layer",
            "set",
            "base_color",
            "roughness",
            "metallic",
            "height",
            "emissive",
            "ambient_occlusion",
            "channel_opacity",
            "values",
            "clear",
            "textures",
            "shape",
            "placement",
            "warp",
            "graph",
            "graph_values",
            "graph_seed",
        ],
        "add_decal" => &[
            "image",
            "text",
            "font",
            "weight",
            "italic",
            "align",
            "letter_spacing",
            "line_spacing",
            "outline",
            "ray",
            "uv",
            "size",
            "up",
            "turn",
            "colors",
            "base_color",
            "roughness",
            "metallic",
            "height",
            "emissive",
            "ambient_occlusion",
            "channel_opacity",
            "values",
            "placement",
            "warp",
            "name",
            "set",
        ],
        "set_text" => &[
            "layer",
            "path",
            "set",
            "text",
            "font",
            "weight",
            "italic",
            "align",
            "letter_spacing",
            "line_spacing",
            "outline",
        ],
        "set_filter" => &[
            "layer",
            "set",
            "kind",
            "channels",
            "radius",
            "amount",
            "low",
            "high",
            "gamma",
            "hue",
            "saturation",
            "brightness",
            "contrast",
            "angle",
            "strength",
            "threshold",
            "width",
            "stops",
        ],
        "add_anchor" => &[
            "layer", "target", "channel", "stack", "blend", "opacity", "set",
        ],
        "delete_layer" => &["layer", "set"],
        "export" => &[
            "folder",
            "preset",
            "format",
            "size",
            "padding",
            "quality",
            "sets",
            "bake",
            "color_space",
            "layered",
            "plugins",
        ],
        "files" => &[],
        "update_files" => &["names"],
        "set_color_space" => &["image", "space"],
        "find_files" => &["folder"],
        "set_file" => &["file", "path"],
        "embed_mesh" => &["embed"],
        "export_model" => &[
            "path",
            "textures",
            "polygons",
            "subdivide",
            "relief",
            "size",
            "padding",
            "sets",
            "bake",
        ],
        "subscribe" => &["events"],
        "load_plugin" => &["path", "allow"],
        "unload_plugin" => &["plugin"],
        "run_plugin_action" => &["plugin", "action"],
        "plugin_rows" => &["plugin", "panel", "tool"],
        "set_plugin_row" => &["plugin", "panel", "tool", "row", "value"],
        "use_plugin_tool" => &["plugin", "tool", "rays"],
        "import_with_plugin" => &["plugin", "importer", "path"],
        "paint" => PAINT_PARAMETERS,
        "mask" | "remove_mask" => &["layer", "set"],
        "add_mask" => &["layer", "set", "base"],
        "set_mask" => &["layer", "set", "enabled", "invert", "base"],
        "remove_effect" => &["layer", "effect", "set"],
        "version" | "help" | "quit" | "info" | "undo" | "redo" | "smart_materials"
        | "smart_masks" | "export_presets" | "brushes" | "library" | "fonts" | "graphs"
        | "node_kinds" | "plugins" => &[],
        _ => return None,
    })
}

/// Refuses parameters `method` does not take.
fn check_parameters(method: &str, params: &Value) -> Result<(), String> {
    let Some(given) = params.as_object() else {
        return if params.is_null() {
            Ok(())
        } else {
            Err(format!(
                "\u{201c}params\u{201d} must be an object, not {params}"
            ))
        };
    };
    let Some(known) = parameters(method) else {
        return Ok(());
    };
    match given.keys().find(|k| !known.contains(&k.as_str())) {
        None => Ok(()),
        Some(key) if known.is_empty() => Err(format!(
            "\u{201c}{method}\u{201d} takes no parameters (got \u{201c}{key}\u{201d})"
        )),
        Some(key) => Err(format!(
            "\u{201c}{method}\u{201d} has no parameter \u{201c}{key}\u{201d} (it takes: {})",
            known.join(", ")
        )),
    }
}

/// The settings each filter kind takes, by their script names.
fn filter_settings(kind: &FilterKind) -> &'static [&'static str] {
    match kind {
        FilterKind::Blur { .. } | FilterKind::HighPass { .. } => &["radius"],
        FilterKind::Sharpen { .. } => &["radius", "amount"],
        FilterKind::Levels { .. } => &["low", "high", "gamma"],
        FilterKind::ColorCorrection { .. } => &["hue", "saturation", "brightness", "contrast"],
        FilterKind::Emboss { .. } => &["radius", "angle", "strength"],
        FilterKind::Bevel { .. } => &["radius", "width", "threshold"],
        FilterKind::HeightToNormal { .. } => &["strength"],
        FilterKind::NormalToHeight { .. } => &["strength", "radius"],
        FilterKind::GradientMap { .. } => &["stops"],
    }
}

/// Every filter setting's script name (see [`filter_settings`]).
const FILTER_SETTINGS: [&str; 14] = [
    "radius",
    "amount",
    "low",
    "high",
    "gamma",
    "hue",
    "saturation",
    "brightness",
    "contrast",
    "angle",
    "strength",
    "threshold",
    "width",
    "stops",
];

/// A filter kind by its script name (`blur`, `sharpen`, `levels`, `color_correction`).
fn filter_kind(name: &str) -> Result<FilterKind, String> {
    let key = name.trim().to_lowercase().replace([' ', '-'], "_");
    FilterKind::defaults()
        .into_iter()
        .find(|k| k.label().to_lowercase().replace(' ', "_") == key)
        .ok_or_else(|| {
            format!(
                "unknown filter \u{201c}{name}\u{201d} (blur, sharpen, high_pass, levels, color_correction, emboss, bevel, gradient_map, height_to_normal, normal_to_height)"
            )
        })
}

/// `current` with the bake settings given in `params` (any field of
/// [`cadmium_document::BakeSettings`] by name; `maps` as a list of the maps to bake, or an
/// object of switches). Relative mesh paths are made absolute against the working directory.
fn bake_settings(
    current: &cadmium_document::BakeSettings,
    params: &Value,
) -> Result<cadmium_document::BakeSettings, String> {
    let mut value = serde_json::to_value(current).map_err(|e| e.to_string())?;
    let fields = value
        .as_object_mut()
        .ok_or("bake settings are not an object")?;
    let absolute = |v: &Value| -> Result<Value, String> {
        let p = v.as_str().ok_or("mesh paths are strings")?;
        let path = std::path::Path::new(p);
        Ok(
            if path.is_relative() && !p.starts_with(crate::workspace::FIXTURE_PREFIX) {
                json!(
                    std::env::current_dir()
                        .map_err(|e| e.to_string())?
                        .join(path)
                        .display()
                        .to_string()
                )
            } else {
                json!(p)
            },
        )
    };
    let Some(given) = params.as_object() else {
        return Err("parameters must be an object".into());
    };
    for (key, v) in given {
        match key.as_str() {
            "set" => {}
            "maps" => {
                let maps = fields
                    .get_mut("maps")
                    .and_then(Value::as_object_mut)
                    .ok_or("bake maps are not an object")?;
                match v {
                    Value::Array(names) => {
                        let known = maps.keys().cloned().collect::<Vec<_>>().join(", ");
                        for on in maps.values_mut() {
                            *on = json!(false);
                        }
                        for name in names {
                            let name = name.as_str().ok_or("map names are strings")?;
                            let key = name.trim().to_lowercase().replace([' ', '-'], "_");
                            let key = if key == "ambient_occlusion" {
                                "ao".into()
                            } else {
                                key
                            };
                            let slot = maps.get_mut(&key).ok_or_else(|| {
                                format!("unknown map \u{201c}{name}\u{201d} ({known})")
                            })?;
                            *slot = json!(true);
                        }
                    }
                    Value::Object(switches) => {
                        for (name, on) in switches {
                            let slot = maps
                                .get_mut(name)
                                .ok_or_else(|| format!("unknown map \u{201c}{name}\u{201d}"))?;
                            *slot = on.clone();
                        }
                    }
                    _ => return Err("maps is a list of map names or an object".into()),
                }
            }
            "high_poly" => {
                let files = v.as_array().ok_or("high_poly is a list of mesh paths")?;
                let files = files.iter().map(absolute).collect::<Result<Vec<_>, _>>()?;
                fields.insert(key.clone(), Value::Array(files));
            }
            "cage" if !v.is_null() => {
                fields.insert(key.clone(), absolute(v)?);
            }
            _ if fields.contains_key(key) => {
                fields.insert(key.clone(), v.clone());
            }
            _ => return Err(format!("unknown bake setting \u{201c}{key}\u{201d}")),
        }
    }
    serde_json::from_value(value).map_err(|e| format!("bad bake setting: {e}"))
}

/// A channel by name (`base_color`, `Roughness`, ...).
fn channel_named(name: &str) -> Result<Channel, String> {
    let key = name.trim().to_lowercase().replace([' ', '-'], "_");
    Channel::ALL
        .into_iter()
        .find(|c| {
            c.display_name().to_lowercase().replace(' ', "_") == key
                || format!("{c:?}").to_lowercase() == key.replace('_', "")
        })
        .ok_or_else(|| format!("unknown channel \u{201c}{name}\u{201d}"))
}

impl ScriptServer {
    /// A headless session: on the GPU when one is available, otherwise on the CPU.
    pub fn new(gpu: Option<(wgpu::Device, wgpu::Queue)>) -> ScriptServer {
        let mut session = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        session.plugins.headless = true;
        if let Some((device, queue)) = gpu {
            let mut compositor = cadmium_gpu_compositor::GpuCompositor::new(&device, &queue);
            compositor.set_checkpoint_budget((session.settings.undo_memory_mb as u64) << 20);
            compositor.set_ready_budget((session.settings.ready_memory_mb as u64) << 20);
            session.gpu = Some(compositor);
            session.gpu_label = "GPU".into();
        } else {
            session.gpu_label = "CPU".into();
        }
        ScriptServer {
            session,
            done: false,
            events: Default::default(),
        }
    }

    /// Runs one command. Errors the session reported while running it are the command's error.
    pub fn call(&mut self, method: &str, params: &Value) -> Result<Value, String> {
        self.call_with(method, params, &mut |_| {})
    }

    /// [`ScriptServer::call`], handing the events the client subscribed to to `emit` as they
    /// happen: a running job's progress while it is waited for, then what the session logged.
    pub fn call_with(
        &mut self,
        method: &str,
        params: &Value,
        emit: &mut dyn FnMut(Value),
    ) -> Result<Value, String> {
        match method {
            "subscribe" => {
                check_parameters(method, params)?;
                return self.subscribe(params);
            }
            "quit" => {
                check_parameters(method, params)?;
                self.done = true;
                return Ok(Value::Null);
            }
            _ => {}
        }
        let mark = self.session.log_mark();
        let progress = self.events.contains("progress");
        let mut last = None;
        let mut tick = |s: &Session| {
            let Some(job) = s.job.as_ref().filter(|_| progress) else {
                return;
            };
            let p = job.progress.as_ref();
            let now = (
                job.label.clone(),
                p.map(|p| p.stage()),
                p.map(|p| (p.fraction() * 100.0) as i32),
            );
            if last.as_ref() != Some(&now) {
                emit(json!({
                    "event": "progress",
                    "label": now.0,
                    "stage": now.1,
                    "fraction": p.map(|p| p.fraction()),
                }));
                last = Some(now);
            }
        };
        let before = (!self.events.is_empty()).then(|| Watched::of(&self.session));
        let started = Commands {
            session: &mut self.session,
        }
        .start(method, params);
        let result = started.and_then(|step| match step {
            Step::Done(answer) => Ok(answer),
            Step::Job(finish) => {
                self.session.wait_for_job_with(&mut tick);
                finish(&mut Commands {
                    session: &mut self.session,
                })
            }
            Step::Poll(mut poll) => loop {
                self.session.poll_job();
                self.session.poll_plugins();
                let mut commands = Commands {
                    session: &mut self.session,
                };
                if let Some(answer) = poll(&mut commands) {
                    break answer;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            },
        });
        // What the command painted goes to the graphics card now: this session has no frames
        // to do it in.
        let result = result.and_then(|answer| self.session.flush_gpu().map(|()| answer));
        self.session.wait_for_job_with(&mut tick);
        // (Plugins hear of it, and have done what they do then, before the answer.)
        self.session.wait_for_plugins();
        if let Some(before) = before {
            self.project_events(&before, method, &result, emit);
        }
        if self.events.contains("log") {
            for e in self.session.log_since(mark) {
                let level = match e.level {
                    Level::Info => "info",
                    Level::Success => "success",
                    Level::Warn => "warning",
                    Level::Error => "error",
                };
                emit(json!({ "event": "log", "level": level, "text": e.text }));
            }
        }
        let errors: Vec<String> = self
            .session
            .log_since(mark)
            .iter()
            .filter(|e| e.level == Level::Error)
            .map(|e| e.text.clone())
            .collect();
        match result {
            // What the session reported says more than what followed from it ("Could not open
            // x: unsupported file type" rather than "no project is open").
            _ if !errors.is_empty() => Err(errors.join("\n")),
            result => result,
        }
    }

    /// Sets which events the client is sent.
    fn subscribe(&mut self, params: &Value) -> Result<Value, String> {
        let wanted = list(params, "events")?.ok_or("missing parameter \u{201c}events\u{201d}")?;
        let mut events = std::collections::BTreeSet::new();
        for e in wanted {
            match e.as_str().filter(|e| EVENTS.contains(e)) {
                Some(e) => events.insert(e.to_owned()),
                None => return Err(format!("unknown event {e} ({})", EVENTS.join(", "))),
            };
        }
        self.events = events;
        Ok(json!(self.events))
    }

    /// Sends the project events a command caused (those subscribed to): told from what the
    /// session was before it and is now.
    fn project_events(
        &self,
        before: &Watched,
        method: &str,
        result: &Result<Value, String>,
        emit: &mut dyn FnMut(Value),
    ) {
        let s = &self.session;
        let now = Watched::of(s);
        let Some(ws) = &s.ws else { return };
        let wants = |e: &str| self.events.contains(e);
        let opened = now.open && (now.generation != before.generation || !before.open);
        if opened && wants("opened") {
            emit(json!({
                "event": "opened",
                "name": ws.export_name(),
                "path": now.path.as_ref().map(|p| p.display().to_string()),
                "texture_sets": ws.project.texture_sets.iter().map(|t| t.material.clone()).collect::<Vec<_>>(),
            }));
        }
        if !opened && now.revision != before.revision && wants("changed") {
            emit(json!({
                "event": "changed",
                "by": method,
                "texture_set": ws.project.texture_sets[ws.active_set].material,
            }));
        }
        if !opened && wants("baked") {
            let sets: Vec<&str> = ws
                .project
                .texture_sets
                .iter()
                .zip(now.bakes.iter().zip(&before.bakes))
                .filter(|(_, (now, before))| now != before && now.is_some())
                .map(|(t, _)| t.material.as_str())
                .collect();
            if !sets.is_empty() {
                emit(json!({ "event": "baked", "texture_sets": sets }));
            }
        }
        if method == "save" && result.is_ok() && wants("saved") {
            emit(json!({
                "event": "saved",
                "path": now.path.as_ref().map(|p| p.display().to_string()),
            }));
        }
        if method == "export"
            && wants("exported")
            && let (Ok(_), Some(Ok(report))) = (result, &s.last_export)
        {
            emit(json!({
                "event": "exported",
                "folder": report.dir.display().to_string(),
                "files": report.files.len(),
                "manifest": report.manifest.as_ref().map(|p| p.display().to_string()),
                "model": report.model.first().map(|p| p.display().to_string()),
            }));
        }
    }
}

impl Commands<'_> {
    /// Checks command `method` with `params` and starts it.
    pub fn start(&mut self, method: &str, params: &Value) -> Result<Step, String> {
        check_parameters(method, params)?;
        let sized = self.with_real_width(params)?;
        let params = sized.as_ref().unwrap_or(params);
        let named = self.with_channel_names(method, params);
        self.begin(method, named.as_ref().unwrap_or(params))
    }

    /// The parts of the model that `sets` and `objects` name.
    fn named_parts(&self, params: &Value) -> Result<Vec<crate::parts::PartRef>, String> {
        use crate::parts::PartRef;
        let ws = self.session.ws.as_ref().ok_or("no project is open")?;
        let mut out = Vec::new();
        for name in list(params, "sets")?.into_iter().flatten() {
            let name = name
                .as_str()
                .ok_or("\u{201c}sets\u{201d} is a list of names")?;
            let sets = &ws.project.texture_sets;
            let k = sets.iter().position(|s| s.material == name);
            out.push(PartRef::Set(k.ok_or_else(|| {
                format!("there is no Texture Set \u{201c}{name}\u{201d}")
            })?));
        }
        for name in list(params, "objects")?.into_iter().flatten() {
            let name = name
                .as_str()
                .ok_or("\u{201c}objects\u{201d} is a list of names")?;
            // (A name may be several objects', a path is one's.)
            let from = out.len();
            out.extend(
                ws.scene
                    .objects
                    .iter()
                    .enumerate()
                    .filter(|(_, o)| o.path == name || o.name == name)
                    .map(|(i, _)| PartRef::Object(i)),
            );
            if out.len() == from {
                return Err(format!("the model has no object \u{201c}{name}\u{201d}"));
            }
        }
        Ok(out)
    }

    pub(crate) fn set_index(&self, params: &Value) -> Result<usize, String> {
        let ws = self.session.ws.as_ref().ok_or("no project is open")?;
        match param(params, "set") {
            None => Ok(ws.active_set),
            Some(Value::Number(n)) => n
                .as_u64()
                .map(|n| n as usize)
                .filter(|&n| n < ws.project.texture_sets.len())
                .ok_or_else(|| format!("no Texture Set {n}")),
            Some(Value::String(name)) => ws
                .project
                .texture_sets
                .iter()
                .position(|t| &t.material == name)
                .ok_or_else(|| format!("no Texture Set named \u{201c}{name}\u{201d}")),
            Some(v) => Err(format!("bad Texture Set {v}")),
        }
    }

    /// Selects Texture Set `set` and returns the layer `layer` (id, or name) in it.
    pub(crate) fn layer(&mut self, params: &Value) -> Result<LayerId, String> {
        self.layer_named(params, "layer")
    }

    /// The layer (name or id) parameter `key` names in the set the parameters select.
    fn layer_named(&mut self, params: &Value, key: &str) -> Result<LayerId, String> {
        let set = self.set_index(params)?;
        let ws = self.session.ws.as_mut().ok_or("no project is open")?;
        ws.select_set(set);
        let ts = &ws.project.texture_sets[set];
        let wanted =
            param(params, key).ok_or_else(|| format!("missing parameter \u{201c}{key}\u{201d}"))?;
        let mut found = None;
        ts.walk(&mut |l, _| {
            let hit = match wanted {
                Value::Number(n) => n.as_u64() == Some(l.id.0),
                Value::String(s) => &l.props.name == s,
                _ => false,
            };
            if hit && found.is_none() {
                found = Some(l.id);
            }
        });
        found.ok_or_else(|| format!("no layer {wanted} in \u{201c}{}\u{201d}", ts.material))
    }

    /// The layers (names or ids) parameter "layers" lists, in the set the parameters select.
    fn layers(&mut self, params: &Value) -> Result<Vec<LayerId>, String> {
        let names = list(params, "layers")?.ok_or("missing parameter \u{201c}layers\u{201d}")?;
        if names.is_empty() {
            return Err("\u{201c}layers\u{201d} is empty".into());
        }
        names
            .iter()
            .map(|name| {
                let mut one = params.clone();
                one["layer"] = name.clone();
                self.layer(&one)
            })
            .collect()
    }

    fn info(&self) -> Result<Value, String> {
        let ws = self.session.ws.as_ref().ok_or("no project is open")?;
        let sets: Vec<Value> = ws
            .project
            .texture_sets
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let layers: Vec<Value> = crate::layers::rows(t, &Default::default())
                    .iter()
                    .map(|r| {
                        let mut layer = json!({
                            "id": r.id.0,
                            "name": r.name,
                            "kind": format!("{:?}", r.kind).to_lowercase(),
                            "depth": r.depth,
                            "visible": r.visible,
                            "opacity": r.opacity,
                            "mask": r.has_mask,
                        });
                        // A paint layer says how many strokes it holds.
                        if let Some(LayerContent::Paint { strokes }) =
                            t.layer(r.id).map(|l| &l.content)
                        {
                            layer["strokes"] = json!(strokes.len());
                            let paths = strokes.iter().filter(|s| s.options.path.is_some());
                            layer["paths"] = json!(paths.count());
                        }
                        if let Some(LayerContent::Fill {
                            textures: Some(f), ..
                        }) = t.layer(r.id).map(|l| &l.content)
                            && let Some(with) = &f.graph
                        {
                            layer["graph"] = graphs::use_value(ws, with);
                        }
                        if let Some((_, spec)) = crate::decals::text_in(&ws.project, t, r.id) {
                            layer["text"] = json!(spec.text);
                        }
                        // What is as usual is not said.
                        if r.locked {
                            layer["locked"] = json!(true);
                        }
                        if let Some((set, of)) = r.link {
                            let set = ws.project.texture_set(set);
                            layer["linked_to"] = json!({
                                "layer": of.0,
                                "set": set.map(|s| s.material.clone()),
                            });
                        }
                        let found = t.layer(r.id);
                        if let Some(p) = found.and_then(|l| l.parts.as_ref()) {
                            layer["limited_to"] = json!(p);
                        }
                        if let Some(t) = found.and_then(|l| l.tiled) {
                            layer["tiled"] = json!(t);
                        }
                        if let Some(l) = found.filter(|l| !l.props.channels.is_empty()) {
                            layer["channels"] = l
                                .props
                                .channels
                                .iter()
                                .map(|(c, m)| (format!("{c:?}"), json!(m)))
                                .collect::<serde_json::Map<_, _>>()
                                .into();
                        }
                        // The quick mask says what it is: it is not part of the textures.
                        if t.layer(r.id).is_some_and(crate::quick_mask::is_quick_mask) {
                            layer["quick_mask"] = json!(true);
                        }
                        // So does the bake's skew map.
                        if t.layer(r.id).is_some_and(crate::skew::is_skew_map) {
                            layer["skew_map"] = json!(true);
                        }
                        layer
                    })
                    .collect();
                json!({
                    "index": i,
                    "name": t.material,
                    "hidden": ws.is_hidden(crate::parts::PartRef::Set(i)),
                    "resolution": size_value(t.resolution),
                    "udim_tiles": ws.udim_layout(i).map(|l| l.tiles.clone()).unwrap_or_default(),
                    "tile_resolutions": ws.udim_layout(i).map(|l| {
                        l.tiles
                            .iter()
                            .map(|&t| (t.to_string(), size_value(ws.tile_resolution(i, t))))
                            .collect::<serde_json::Map<_, _>>()
                    }),
                    "channels": t.channels.iter().map(|&c| match c.is_custom() {
                        true => ws.project.channel_name(c).to_owned(),
                        false => format!("{c:?}"),
                    }).collect::<Vec<_>>(),
                    "surface": t.surface,
                    "baked": ws.bake_state(i).is_some(),
                    "layers": layers,
                })
            })
            .collect();
        Ok(json!({
            "name": ws.export_name(),
            "path": ws.project_path.as_ref().map(|p| p.display().to_string()),
            "modified": ws.modified,
            "triangles": ws.surface.triangles.len(),
            // (Across, up and deep, in metres.)
            "size": ws.real_size(),
            "unit": ws.project.unit,
            "own_channels": ws
                .own_channels()
                .into_iter()
                .map(|c| (c.key().to_owned(), json!(ws.project.channel_name(c))))
                .collect::<serde_json::Map<_, _>>(),
            "texture_sets": sets,
            "objects": ws.scene.objects.iter().enumerate().map(|(i, o)| json!({
                "name": o.name,
                "path": o.path,
                "hidden": ws.is_hidden(crate::parts::PartRef::Object(i)),
            })).collect::<Vec<_>>(),
            "cameras": ws.project.view.cameras.iter().map(camera_info).collect::<Vec<_>>(),
        }))
    }

    /// Changes how the 3D view is lit and shown; returns it.
    fn set_view(&mut self, params: &Value) -> Result<Value, String> {
        fn merged<T>(now: &T, change: Option<&Value>, what: &str) -> Result<T, String>
        where
            T: serde::Serialize + serde::de::DeserializeOwned + Clone,
        {
            let Some(change) = change else {
                return Ok(now.clone());
            };
            fn lay(into: &mut Value, from: &Value, what: &str) -> Result<(), String> {
                let (Some(slots), Some(given)) = (into.as_object_mut(), from.as_object()) else {
                    *into = from.clone();
                    return Ok(());
                };
                for (key, v) in given {
                    let Some(slot) = slots.get_mut(key) else {
                        let known: Vec<&String> = slots.keys().collect();
                        return Err(format!(
                            "{what} has no \u{201c}{key}\u{201d}: it has {known:?}"
                        ));
                    };
                    lay(slot, v, &format!("{what}.{key}"))?;
                }
                Ok(())
            }
            let mut value = serde_json::to_value(now).map_err(|e| e.to_string())?;
            lay(&mut value, change, what)?;
            serde_json::from_value(value).map_err(|e| format!("bad {what}: {e}"))
        }
        // (A baked map is a view mode, and which it is.)
        let baked = |name: &str| {
            let mut kinds = cadmium_document::MeshMapKind::ALL.into_iter();
            kinds.find(|k| format!("{} (baked)", k.label()).eq_ignore_ascii_case(name))
        };
        let wanted = text(params, "mode")?;
        if let Some(kind) = wanted.and_then(baked) {
            self.session.settings.view_mesh_map = kind;
        }
        let mode = match wanted {
            None => None,
            Some(name) => Some(
                cadmium_renderer::ViewMode::ALL
                    .iter()
                    .position(|m| self.session.view_label(*m).eq_ignore_ascii_case(name))
                    .ok_or_else(|| format!("there is no view mode \u{201c}{name}\u{201d}"))?,
            ),
        };
        let s = &mut self.session.settings;
        let mut to = match flag(params, "reset")? {
            Some(true) => crate::settings::Settings::default(),
            _ => s.clone(),
        };
        to.exposure = ranged(params, "exposure", 0.0, 100.0, to.exposure)?;
        to.environment = ranged(params, "environment", 0.0, 100.0, to.environment)?;
        to.light = merged(&to.light, param(params, "light"), "light")?;
        let known = self.session.environments.entries();
        let wanted = to.light.environment.as_str();
        let is = |e: &&crate::lighting::EnvironmentEntry| {
            [&e.id, &e.name]
                .iter()
                .any(|n| n.eq_ignore_ascii_case(wanted))
        };
        to.light.environment = match known.iter().find(is) {
            Some(e) => e.id.clone(),
            None => {
                let names: Vec<&String> = known.iter().map(|e| &e.name).collect();
                return Err(format!(
                    "there is no environment \u{201c}{wanted}\u{201d}: there are {names:?}"
                ));
            }
        };
        let s = &mut self.session.settings;
        to.wire = merged(&to.wire, param(params, "wire"), "wire")?;
        to.effects = merged(&to.effects, param(params, "effects"), "effects")?;
        to.display = merged(&to.display, param(params, "display"), "display")?;
        to.shape = merged(&to.shape, param(params, "shape"), "shape")?;
        to.show_tiles = flag(params, "tiles")?.unwrap_or(to.show_tiles);
        (s.exposure, s.environment) = (to.exposure, to.environment);
        (s.light, s.wire) = (to.light, to.wire);
        (s.effects, s.display) = (to.effects, to.display);
        (s.shape, s.show_tiles) = (to.shape, to.show_tiles);
        s.view_mode = mode.unwrap_or(to.view_mode);
        Ok(json!({
            "mode": self.session.view_label(self.session.view_mode()),
            "exposure": self.session.settings.exposure,
            "environment": self.session.settings.environment,
            "light": self.session.settings.light,
            "wire": self.session.settings.wire,
            "effects": self.session.settings.effects,
            "display": self.session.settings.display,
            "shape": self.session.settings.shape,
            "tiles": self.session.settings.show_tiles,
        }))
    }

    /// Draws a picture of the 3D view into a file.
    fn render(&mut self, params: &Value) -> Result<Step, String> {
        let path = PathBuf::from(string(params, "path")?);
        let size = (
            whole(params, "width")?.unwrap_or(1280),
            whole(params, "height")?.unwrap_or(800),
        );
        let quality = ranged(params, "quality", 1.0, 100.0, 90.0)? as u8;
        let bare = flag(params, "transparent")?.unwrap_or(false);
        match param(params, "camera") {
            None => {}
            Some(Value::String(name)) => {
                let ws = self.session.ws.as_ref().ok_or("no project is open")?;
                let index = ws
                    .project
                    .view
                    .cameras
                    .iter()
                    .position(|c| c.name == *name)
                    .ok_or_else(|| format!("there is no camera \u{201c}{name}\u{201d}"))?;
                self.session.use_camera(index);
            }
            Some(c) => {
                let point = |key: &str| {
                    let p = param(c, key)
                        .ok_or(format!("the camera needs its \u{201c}{key}\u{201d}"))?;
                    numbers(p, 3, &format!("the camera's \u{201c}{key}\u{201d}"))
                        .map(|p| glam::Vec3::new(p[0], p[1], p[2]))
                };
                let (eye, target) = (point("eye")?, point("target")?);
                let back = (eye - target)
                    .try_normalize()
                    .ok_or("the camera's eye is where it looks")?;
                let camera = &mut self.session.camera;
                camera.target = target;
                camera.distance = eye.distance(target);
                camera.look(back.x.atan2(back.z), back.y.clamp(-1.0, 1.0).asin());
                camera.fov_y = ranged(c, "fov", 5.0, 110.0, 40.0)?.to_radians();
                camera.ortho = false;
            }
        }
        let r = &mut self.session.settings.render;
        if let Some(b) = whole(params, "bounces")? {
            r.bounces = b.clamp(1, cadmium_renderer::trace::MAX_BOUNCES);
        }
        r.on_processor = flag(params, "processor")?.unwrap_or(false);
        r.denoise = flag(params, "denoise")?.unwrap_or(false);
        let made = json!({ "path": path.display().to_string(), "width": size.0, "height": size.1 });
        let Some(samples) = whole(params, "samples")?.filter(|n| *n > 0) else {
            let picture = self.session.draw_picture(size, bare)?;
            picture.write(&path, quality)?;
            return Ok(Step::Done(made));
        };
        self.session.prepare_picture(size)?;
        let frame = self.session.picture_frame(bare);
        let mut tracing = self.session.trace_picture(size, &frame, samples)?;
        Ok(Step::Poll(Box::new(move |c| {
            tracing.progress().done.then(|| {
                let picture = c.session.developed(&mut tracing, &frame)?;
                picture.write(&path, quality)?;
                Ok(made.clone())
            })
        })))
    }

    /// The active maps of Texture Set `set` that were baked elsewhere, with their pictures.
    fn maps_from_elsewhere(&self, set: usize) -> Value {
        let Some(ws) = &self.session.ws else {
            return Value::Null;
        };
        let all = ws.project.texture_sets[set].bake.imported.iter();
        let named = |m: &cadmium_document::ImportedMap| -> Vec<String> {
            let ids = m.tiles.values();
            ids.filter_map(|id| Some(ws.project.resource(*id)?.name.clone()))
                .collect()
        };
        Value::Object(
            all.map(|(k, m)| (snake(k.label()), json!(named(m))))
                .collect(),
        )
    }

    /// The Texture Sets the list "sets" names, if it is given.
    fn sets_listed(&self, params: &Value) -> Result<Option<Vec<usize>>, String> {
        let Some(sets) = list(params, "sets")? else {
            return Ok(None);
        };
        // (A set named twice, or by index and by name, is exported once.)
        let mut chosen = Vec::new();
        for v in sets {
            let i = self.set_index(&json!({ "set": v }))?;
            if !chosen.contains(&i) {
                chosen.push(i);
            }
        }
        Ok(Some(chosen))
    }

    /// The Texture Set "set" names, or all that are on the mesh.
    fn sets_named(&self, params: &Value) -> Result<Vec<usize>, String> {
        if param(params, "set").is_some() {
            return Ok(vec![self.set_index(params)?]);
        }
        let ws = self.session.ws.as_ref().ok_or("no project is open")?;
        Ok((0..ws.project.texture_sets.len())
            .filter(|&i| ws.evaluators[i].material() != u32::MAX)
            .collect())
    }

    /// What the UV layouts of `sets` are like.
    fn uv_layouts(&mut self, sets: &[usize]) -> Result<Value, String> {
        let info = self.session.measured_layout().ok_or("no project is open")?;
        let ws = self.session.ws.as_ref().ok_or("no project is open")?;
        Ok(sets
            .iter()
            .map(|&i| {
                let stats = info
                    .stats
                    .get(&ws.evaluators[i].material())
                    .copied()
                    .unwrap_or_default();
                json!({
                    "name": ws.project.texture_sets[i].material,
                    "islands": stats.islands,
                    "tiles": stats.tiles,
                    "filled": stats.filled,
                    "overlapping": stats.overlapping,
                    "stretch": stats.stretch,
                    "mean_stretch": stats.mean_stretch,
                    "texels_per_cm": ws.texel_density(i, &stats) / 100.0,
                    "resolution": size_value(ws.project.texture_sets[i].resolution),
                    "made": ws.has_made_uvs(i),
                    "file_has_uvs": ws.file_has_uvs(i),
                })
            })
            .collect::<Vec<_>>()
            .into())
    }

    /// How `sets` are to be unwrapped (or only packed) as the parameters say: what they do not
    /// say is as usual, not as the application's panel is set.
    fn unwrap_settings(
        &self,
        sets: &[usize],
        params: &Value,
        pack: bool,
    ) -> Result<cadmium_mesh::unwrap::UnwrapSettings, String> {
        use cadmium_mesh::unwrap::{Facing, MAX_TILES, Seams, UnwrapSettings};
        let ws = self.session.ws.as_ref().ok_or("no project is open")?;
        let mut u = UnwrapSettings::default();
        let one_of =
            |key: &str| -> Result<Option<String>, String> { Ok(text(params, key)?.map(snake)) };
        if pack {
            (u.seams, u.flatten) = (Seams::Keep, false);
        }
        match one_of("seams")?.as_deref() {
            None => {}
            Some("automatic") => u.seams = Seams::Automatic,
            Some("hard_surface") => u.seams = Seams::HardSurface,
            Some("organic") => u.seams = Seams::Organic,
            Some("marked") => u.seams = Seams::Marked,
            Some("keep") => u.seams = Seams::Keep,
            Some(other) => {
                return Err(format!(
                    "seams are automatic, hard_surface, organic, marked or keep, not \u{201c}{other}\u{201d}"
                ));
            }
        }
        match one_of("facing")?.as_deref() {
            None => {}
            Some("straight") => u.facing = Facing::Straight,
            Some("up") => u.facing = Facing::Up,
            Some("any") => u.facing = Facing::Any,
            Some(other) => {
                return Err(format!(
                    "islands face straight, up or any, not \u{201c}{other}\u{201d}"
                ));
            }
        }
        u.crease = ranged(params, "crease", 5.0, 180.0, u.crease)?;
        u.stretch = ranged(params, "stretch", 0.02, 2.0, u.stretch)?;
        u.areas = ranged(params, "areas", 0.0, 1.0, u.areas)?;
        u.straighten = ranged(params, "straighten", 0.0, 30.0, u.straighten)?;
        let side = sets
            .iter()
            .map(|&i| ws.project.texture_sets[i].resolution[0])
            .min()
            .unwrap_or(1024);
        u.margin = ranged(params, "margin", 0.0, 64.0, 8.0)? / side.max(1) as f32;
        u.tiles = match whole(params, "tiles")? {
            None => u.tiles,
            Some(n) if (1..=MAX_TILES).contains(&n) => n,
            Some(n) => {
                return Err(format!(
                    "\u{201c}tiles\u{201d} {n} is outside [1, {MAX_TILES}]"
                ));
            }
        };
        u.hard_edges = flag(params, "hard_edges")?.unwrap_or(u.hard_edges);
        u.even = flag(params, "even")?.unwrap_or(u.even);
        u.stacked = flag(params, "stacked")?.unwrap_or(u.stacked);
        Ok(u)
    }

    /// `params` with a "real_width" of its placement as the size that comes to on this model.
    /// `params` with the project's own channels by the names every project knows them by, wherever
    /// a channel is named by what this one calls it; `None` when there is nothing to change.
    fn with_channel_names(&self, method: &str, params: &Value) -> Option<Value> {
        let project = &self.session.ws.as_ref()?.project;
        // (A new name is just that.)
        if project.channel_names.is_empty() || matches!(method, "add_channel") {
            return None;
        }
        let known = |name: &str| {
            let channel = project.channel_named(name)?;
            (channel.is_custom()).then(|| channel.key())
        };
        fn go(v: &mut Value, inside: &str, known: &dyn Fn(&str) -> Option<&'static str>) -> bool {
            let names = matches!(inside, "channel" | "channels" | "image_channel" | "clear");
            let mut changed = false;
            match v {
                Value::String(name) if names => {
                    if let Some(key) = known(name) {
                        *v = json!(key);
                        changed = true;
                    }
                }
                Value::Array(all) => {
                    for v in all {
                        changed |= go(v, inside, known);
                    }
                }
                Value::Object(fields) => {
                    // Those that are lists of values by channel.
                    if matches!(inside, "values" | "textures" | "images") {
                        let keys: Vec<String> = fields.keys().cloned().collect();
                        for k in keys {
                            if let Some(key) = known(&k).filter(|key| *key != k)
                                && let Some(value) = fields.remove(&k)
                            {
                                fields.insert(key.to_owned(), value);
                                changed = true;
                            }
                        }
                    }
                    for (key, v) in fields {
                        changed |= go(v, key, known);
                    }
                }
                _ => {}
            }
            changed
        }
        let mut out = params.clone();
        let mut changed = false;
        for (key, v) in out.as_object_mut()? {
            // (The values of a mask's effect are its parameters.)
            if !(key == "values" && matches!(method, "add_effect" | "set_effect")) {
                changed |= go(v, key, &known);
            }
        }
        changed.then_some(out)
    }

    fn with_real_width(&mut self, params: &Value) -> Result<Option<Value>, String> {
        let Some(at) = params.get("placement") else {
            return Ok(None);
        };
        let Some(wide) = at.get("real_width") else {
            return Ok(None);
        };
        let wide = wide
            .as_f64()
            .filter(|w| *w > 0.0)
            .ok_or("\u{201c}real_width\u{201d} is a length above 0, in meters")?;
        // The projection it is given with, or has.
        let mut projection = crate::pictures::first_placement().projection;
        if let Some(p) = at.get("projection") {
            projection = serde_json::from_value(p.clone())
                .map_err(|_| format!("\u{201c}projection\u{201d} cannot be {p}"))?;
        } else if param(params, "layer").is_some() {
            let set = self.set_index(params)?;
            let layer = self.layer(params)?;
            let ws = self.session.ws.as_ref().ok_or("no project is open")?;
            let found = ws.project.texture_sets[set].layer(layer);
            let effect = match param(params, "effect") {
                Some(e) => Some(self.effect_id(layer, e)?),
                None => None,
            };
            let mask = found.and_then(|l| l.mask.as_ref());
            match (effect.and_then(|e| mask?.effect(e)), found) {
                (Some(e), _) => {
                    if let MaskEffectKind::Texture { placement, .. }
                    | MaskEffectKind::Graph { placement, .. } = &e.kind
                    {
                        projection = placement.projection;
                    }
                }
                (None, Some(l)) => {
                    if let LayerContent::Fill {
                        textures: Some(t), ..
                    } = &l.content
                    {
                        projection = t.placement.projection;
                    }
                }
                _ => {}
            }
        }
        let set = self.set_index(params)?;
        let ws = self.session.ws.as_ref().ok_or("no project is open")?;
        let one = ws
            .picture_scale(set, projection, &ws.surface, ws.project.unit)
            .ok_or("a picture laid round the model has no real width")?;
        let mut out = params.clone();
        if let Some(at) = out["placement"].as_object_mut() {
            at.remove("real_width");
            at.insert("size".into(), json!(wide / one));
            at.insert("real".into(), json!(wide));
        }
        Ok(Some(out))
    }

    /// The layer's mask effect `effect` names (its id, or its name).
    fn effect_id(&self, layer: LayerId, effect: &Value) -> Result<LayerId, String> {
        let ws = self.session.ws.as_ref().ok_or("no project is open")?;
        let set = &ws.project.texture_sets[ws.active_set];
        let l = set.layer(layer).ok_or("layer vanished")?;
        let mask = l
            .mask
            .as_ref()
            .ok_or_else(|| format!("\u{201c}{}\u{201d} has no mask", l.props.name))?;
        mask.effects
            .iter()
            .find(|e| match effect {
                Value::Number(n) => n.as_u64() == Some(e.id.0),
                Value::String(s) => &e.name == s,
                _ => false,
            })
            .map(|e| e.id)
            .ok_or_else(|| {
                format!(
                    "the mask of \u{201c}{}\u{201d} has no effect {effect}",
                    l.props.name
                )
            })
    }

    /// Paints one stroke (see the `paint` command).
    fn paint(&mut self, params: &Value) -> Result<Value, String> {
        use cadmium_painting::{BrushParams, Tool};
        let layer = self.layer(params)?;
        // On the layer's paint, or on a Paint effect of its mask.
        let effect = match param(params, "mask") {
            None | Some(Value::Bool(false)) => None,
            Some(Value::Bool(true)) => {
                let ws = self.session.ws.as_ref().ok_or("no project is open")?;
                let l = ws.project.texture_sets[ws.active_set]
                    .layer(layer)
                    .ok_or("layer vanished")?;
                Some(
                    l.mask
                        .as_ref()
                        .and_then(|m| {
                            m.effects
                                .iter()
                                .rev()
                                .find(|e| matches!(e.kind, MaskEffectKind::Paint { .. }))
                        })
                        .map(|e| e.id)
                        .ok_or_else(|| {
                            format!(
                                "the mask of \u{201c}{}\u{201d} has no Paint effect (add one with add_effect)",
                                l.props.name
                            )
                        })?,
                )
            }
            Some(which) => Some(self.effect_id(layer, which)?),
        };
        let tool = match text(params, "tool")?.unwrap_or("paint") {
            "paint" => Tool::Paint,
            "erase" => Tool::Erase,
            "smudge" => Tool::Smudge,
            "clone" => Tool::Clone,
            "blur" => Tool::Blur,
            other => {
                return Err(format!(
                    "\u{201c}tool\u{201d} is paint, erase, smudge, clone or blur, not \u{201c}{other}\u{201d}"
                ));
            }
        };
        // What only some tools take is refused with the others: given and ignored, a script
        // would believe it had been used.
        for (key, tools) in [
            ("source", "clone"),
            ("blur", "blur"),
            ("channels", "erase, smudge, clone and blur"),
            ("sample_all", "smudge, clone and blur"),
        ] {
            let fits = match key {
                "source" => tool == Tool::Clone,
                "blur" => tool == Tool::Blur,
                "channels" => tool != Tool::Paint,
                _ => tool.reads_layer(),
            };
            if param(params, key).is_some() && !fits {
                return Err(format!("\u{201c}{key}\u{201d} is for {tools} strokes"));
            }
        }
        let image = text(params, "image")?;
        if image.is_some() && tool != Tool::Paint {
            return Err("an \u{201c}image\u{201d} is painted with the paint tool".into());
        }
        // Polygon fill: what the points select is covered whole, not dabbed.
        let fill = match text(params, "fill")? {
            None => None,
            Some(name) => Some(
                crate::tools::FillMode::ALL
                    .into_iter()
                    .find(|m| snake(m.label()) == snake(name))
                    .ok_or_else(|| {
                        format!(
                            "\u{201c}fill\u{201d} is triangle, polygon, mesh, uv_island or material, not \u{201c}{name}\u{201d}"
                        )
                    })?,
            ),
        };
        if fill.is_some() && tool.reads_layer() {
            return Err(
                "\u{201c}fill\u{201d} fills with the paint tool or clears with the erase tool"
                    .into(),
            );
        }
        if fill.is_some() && image.is_some() {
            return Err(
                "\u{201c}fill\u{201d} fills with flat values, not with an \u{201c}image\u{201d}"
                    .into(),
            );
        }
        let stencil = text(params, "stencil")?;
        if stencil.is_none()
            && let Some(key) = [
                "stencil_center",
                "stencil_size",
                "stencil_rotation",
                "stencil_tile",
                "stencil_invert",
            ]
            .into_iter()
            .find(|k| param(params, k).is_some())
        {
            return Err(format!(
                "\u{201c}{key}\u{201d} needs a \u{201c}stencil\u{201d}"
            ));
        }
        if image.is_none()
            && let Some(key) = [
                "image_channel",
                "image_center",
                "image_size",
                "image_rotation",
                "image_tile",
                "image_space",
            ]
            .into_iter()
            .find(|k| param(params, k).is_some())
        {
            return Err(format!(
                "\u{201c}{key}\u{201d} needs an \u{201c}image\u{201d}"
            ));
        }
        // A brush of the shelf to start from: what else is given changes it.
        let preset = match text(params, "brush")? {
            None => None,
            Some(name) => {
                let mine = &self.session.settings.brush_presets;
                let found = crate::brush_library::find(name, mine).and_then(|b| b.get(mine));
                Some(found.cloned().ok_or_else(|| {
                    format!("there is no brush \u{201c}{name}\u{201d} (the \u{201c}brushes\u{201d} command lists them)")
                })?)
            }
        };
        let ws = self.session.ws.as_mut().ok_or("no project is open")?;
        let set = ws.active_set;
        // The brush: its radius in world units, or its size as a share of the model's.
        let mut brush = preset
            .as_ref()
            .map_or_else(BrushParams::default, |p| p.brush);
        brush.radius = match (number(params, "radius")?, number(params, "size")?) {
            (Some(_), Some(_)) => {
                return Err("give \u{201c}radius\u{201d} or \u{201c}size\u{201d}, not both".into());
            }
            (Some(r), None) if r > 0.0 && r.is_finite() => r as f32,
            (Some(r), None) => return Err(format!("\u{201c}radius\u{201d} {r} is not above 0")),
            (None, size) => {
                let size = size.unwrap_or(preset.as_ref().map_or(0.03, |p| f64::from(p.size)));
                if !(0.001..=0.5).contains(&size) {
                    return Err(format!(
                        "\u{201c}size\u{201d} {size} is outside [0.001, 0.5]"
                    ));
                }
                size as f32 * ws.model_size()
            }
        };
        brush.hardness = ranged(params, "hardness", 0.0, 1.0, brush.hardness)?;
        brush.flow = ranged(params, "flow", 0.01, 1.0, brush.flow)?;
        brush.opacity = ranged(params, "opacity", 0.0, 1.0, brush.opacity)?;
        brush.spacing = ranged(params, "spacing", 0.02, 2.0, brush.spacing)?;
        // Its stamp and dynamics, as the Brush panel has them.
        if let Some(name) = text(params, "alpha")? {
            brush.alpha = alpha_named(ws, name)?;
        }
        if let Some(names) = param(params, "more_alphas") {
            let names = names
                .as_array()
                .filter(|l| l.len() <= brush.more_alphas.len())
                .ok_or("\u{201c}more_alphas\u{201d} is a list of up to three alphas")?;
            brush.more_alphas = Default::default();
            for (slot, name) in brush.more_alphas.iter_mut().zip(names) {
                let name = name
                    .as_str()
                    .ok_or("\u{201c}more_alphas\u{201d} is a list of up to three alphas")?;
                *slot = Some(alpha_named(ws, name)?);
            }
        }
        if let Some(name) = text(params, "grain")? {
            brush.grain.texture = match snake(name).as_str() {
                "none" => cadmium_painting::BrushAlpha::Round,
                _ => alpha_named(ws, name)?,
            };
        }
        brush.grain.scale = ranged(params, "grain_scale", 0.05, 100.0, brush.grain.scale)?;
        brush.grain.depth = ranged(params, "grain_depth", 0.0, 1.0, brush.grain.depth)?;
        if let Some(vary) = param(params, "vary") {
            let given = vary.as_object().ok_or(
                "\u{201c}vary\u{201d} is an object: hue, saturation, lightness, roughness, height",
            )?;
            let v = &mut brush.variation;
            let known = [
                ("hue", &mut v.hue),
                ("saturation", &mut v.saturation),
                ("lightness", &mut v.lightness),
                ("roughness", &mut v.roughness),
                ("height", &mut v.height),
            ];
            if let Some(other) = given
                .keys()
                .find(|k| known.iter().all(|(name, _)| name != k))
            {
                return Err(format!(
                    "\u{201c}vary\u{201d} has no \u{201c}{other}\u{201d}: it takes hue, saturation, lightness, roughness and height"
                ));
            }
            for (name, amount) in known {
                *amount = ranged(vary, name, 0.0, 1.0, *amount)?;
            }
        }
        brush.size_fade_out = ranged(params, "size_fade_out", 0.0, 50.0, brush.size_fade_out)?;
        brush.opacity_fade_out = ranged(
            params,
            "opacity_fade_out",
            0.0,
            50.0,
            brush.opacity_fade_out,
        )?;
        brush.angle_deg = ranged(params, "angle", -360.0, 360.0, brush.angle_deg)?;
        brush.aspect = ranged(params, "aspect", 0.05, 1.0, brush.aspect)?;
        brush.follow_path = flag(params, "follow_path")?.unwrap_or(brush.follow_path);
        brush.size_jitter = ranged(params, "size_jitter", 0.0, 1.0, brush.size_jitter)?;
        brush.angle_jitter = ranged(params, "angle_jitter", 0.0, 1.0, brush.angle_jitter)?;
        brush.flow_jitter = ranged(params, "flow_jitter", 0.0, 1.0, brush.flow_jitter)?;
        brush.scatter = ranged(params, "scatter", 0.0, 4.0, brush.scatter)?;
        brush.size_fade_in = ranged(params, "size_fade_in", 0.0, 50.0, brush.size_fade_in)?;
        brush.flow_fade_in = ranged(params, "flow_fade_in", 0.0, 50.0, brush.flow_fade_in)?;
        brush.backface_angle_deg =
            ranged(params, "backface", 0.0, 180.0, brush.backface_angle_deg)?;
        brush.occlusion = flag(params, "occlusion")?.unwrap_or(brush.occlusion);
        if let Some(name) = text(params, "align")? {
            brush.alignment = cadmium_painting::Alignment::ALL
                .into_iter()
                .find(|a| snake(a.label()) == snake(name))
                .ok_or_else(|| format!("\u{201c}align\u{201d} is camera, surface, uv or stroke, not \u{201c}{name}\u{201d}"))?;
        }
        // Symmetry: mirrored across the planes named, and turned about an axis.
        let axis_of = |c: char, key: &str| match c.to_ascii_lowercase() {
            'x' => Ok(0usize),
            'y' => Ok(1),
            'z' => Ok(2),
            other => Err(format!(
                "\u{201c}{key}\u{201d} names the axes x, y and z, not \u{201c}{other}\u{201d}"
            )),
        };
        if let Some(axes) = text(params, "mirror")? {
            for c in axes.chars() {
                brush.symmetry.mirror[axis_of(c, "mirror")?] = true;
            }
        }
        if let Some(copies) = whole(params, "radial")? {
            let most = cadmium_painting::Symmetry::MAX_COPIES as u32;
            if !(1..=most).contains(&copies) {
                return Err(format!(
                    "\u{201c}radial\u{201d} {copies} is outside [1, {most}]"
                ));
            }
            brush.symmetry.radial = copies;
        }
        if let Some(axis) = text(params, "radial_axis")? {
            let mut letters = axis.chars();
            brush.symmetry.axis = match (letters.next(), letters.next()) {
                (Some(c), None) => axis_of(c, "radial_axis")? as u8,
                _ => {
                    return Err(format!(
                        "\u{201c}radial_axis\u{201d} is x, y or z, not \u{201c}{axis}\u{201d}"
                    ));
                }
            };
        }
        let symmetry_center = match param(params, "symmetry_center") {
            None => None,
            Some(c) => {
                let c = numbers(c, 3, "\u{201c}symmetry_center\u{201d}")?;
                Some(glam::Vec3::new(c[0], c[1], c[2]))
            }
        };
        // What it deposits.
        let mut values = cadmium_painting::ChannelValues::new();
        for (key, channel) in [
            ("base_color", Channel::BaseColor),
            ("emissive", Channel::Emissive),
        ] {
            if let Some(hex) = text(params, key)? {
                let [r, g, b] = crate::colors::parse_hex(hex)
                    .ok_or_else(|| format!("bad color \u{201c}{hex}\u{201d} (use #rrggbb)"))?;
                values.insert(channel, [r, g, b, 1.0]);
            }
        }
        for (key, channel, lo) in [
            ("roughness", Channel::Roughness, 0.0),
            ("metallic", Channel::Metallic, 0.0),
            ("height", Channel::Height, -1.0),
            ("channel_opacity", Channel::Opacity, 0.0),
        ] {
            if number(params, key)?.is_some() {
                values.insert(channel, [ranged(params, key, lo, 1.0, 0.0)?; 4]);
            }
        }
        values.extend(named_values(params)?);
        let channels = ws.project.texture_sets[set].channels.clone();
        // Erase, smudge, clone and blur work on what is there: on the channels named (the
        // values given for them say nothing), or on all the Texture Set has. (An eraser with
        // no channel erased nothing, and its stroke was recorded all the same.)
        if tool != Tool::Paint {
            match list(params, "channels")? {
                Some(names) => {
                    values.clear();
                    for name in names {
                        let name = name
                            .as_str()
                            .ok_or_else(|| format!("a channel is named by text, not {name}"))?;
                        values.insert(channel_named(name)?, [0.0; 4]);
                    }
                    if values.is_empty() {
                        return Err("\u{201c}channels\u{201d} is empty".into());
                    }
                }
                None if values.is_empty() => {
                    values.extend(channels.iter().map(|&c| (c, [0.0; 4])));
                }
                None => {}
            }
        }
        // A picture is painted on its channel, whether or not a value was given for it.
        let image_channel = match (image, text(params, "image_channel")?) {
            (None, _) => None,
            (Some(_), None) => Some(Channel::BaseColor),
            (Some(_), Some(name)) => Some(channel_named(name)?),
        };
        if let Some(c) = image_channel {
            values.entry(c).or_insert([1.0; 4]);
        }
        if let Some(missing) = values.keys().find(|c| !channels.contains(c)) {
            return Err(format!(
                "this Texture Set has no {} channel",
                missing.display_name()
            ));
        }
        if effect.is_none() && tool == Tool::Paint && values.is_empty() {
            return Err(
                "nothing to paint: give base_color, roughness, metallic, height or emissive".into(),
            );
        }
        // The picture itself: one the project has by that name, or a file to import.
        let image = image
            .map(|named| image_named(ws, named, Default::default()))
            .transpose()?;
        let stencil = stencil
            .map(|named| image_named(ws, named, cadmium_document::ReadAs::Value))
            .transpose()?;
        let mask_value = ranged(params, "value", 0.0, 1.0, 1.0)?;
        // Where: rays that hit the model as the pointer does in the 3D view, or points of the
        // Texture Set's UV space (v up from the bottom; tile numbers count as in UDIM).
        let by_uv = param(params, "uvs").is_some();
        ws.update_hidden();
        let hits: Vec<Option<crate::workspace::Hit>> =
            match (list(params, "rays")?, list(params, "uvs")?) {
                (Some(_), Some(_)) => {
                    return Err("give \u{201c}rays\u{201d} or \u{201c}uvs\u{201d}, not both".into());
                }
                (None, None) => {
                    return Err("missing \u{201c}rays\u{201d} or \u{201c}uvs\u{201d}".into());
                }
                (Some(rays), None) => {
                    let mut hits = Vec::new();
                    for ray in rays {
                        let (from, dir) = ray_of(ray)?;
                        hits.push(ws.pick(from, dir));
                    }
                    hits
                }
                (None, Some(uvs)) => {
                    let mut hits = Vec::new();
                    for uv in uvs {
                        hits.push(texel_of(ws, set, uv)?.and_then(|at| ws.pick_uv(set, at)));
                    }
                    hits
                }
            };
        if hits.len() > MAX_STROKE_POINTS {
            return Err(format!(
                "a stroke has at most {MAX_STROKE_POINTS} points (got {})",
                hits.len()
            ));
        }
        let on_set = |h: &Option<crate::workspace::Hit>| h.is_some_and(|h| h.set == Some(set));
        let Some(first) = hits.iter().position(on_set) else {
            return Err("the stroke does not touch this Texture Set".into());
        };
        let start = hits[first].ok_or("the stroke does not touch this Texture Set")?;
        let mut spec = crate::tools::StrokeSpec::new(tool, brush, values, mask_value);
        // Tools that work on what is seen (smudge, clone, blur, a picture laid over the view)
        // need the view the stroke is seen in: the UV layout for a stroke by UVs, a camera for
        // one by rays (the one given, or one at the first ray's start, looking along it).
        let seen =
            tool.reads_layer() || image.is_some() || stencil.is_some() || spec.brush.occlusion;
        if param(params, "camera").is_some() && (by_uv || !seen) {
            return Err(
                "a \u{201c}camera\u{201d} is for strokes given by rays that work on what is seen: smudge, clone, blur, an image, a stencil, occlusion".into(),
            );
        }
        spec.symmetry_center = symmetry_center;
        if by_uv {
            // Symmetry mirrors positions on the model; a stroke by UVs paints the layout
            // itself (as the 2D view does).
            if spec.brush.symmetry.is_active() {
                return Err("symmetry is for strokes given by rays".into());
            }
        }
        if seen {
            spec.view = Some(if by_uv {
                cadmium_painting::StrokeView::uv(ws.uv_scale(&start), ws.texture_aspect(set))
            } else {
                let first_ray = list(params, "rays")?
                    .and_then(|rays| rays.get(first))
                    .ok_or("missing \u{201c}rays\u{201d}")?;
                camera_view(param(params, "camera"), ray_of(first_ray)?)?
            });
        }
        let frame = spec.view.map(|v| v.frame());
        // Where a hit lies in that view.
        let in_view = |hit: &crate::workspace::Hit| -> Option<glam::Vec2> {
            let frame = frame.as_ref()?;
            frame.point(hit.position, hit.uv.unwrap_or_default())
        };
        if tool == Tool::Clone {
            let source = param(params, "source").ok_or(
                "a clone stroke needs a \u{201c}source\u{201d}: where its first point copies from (a ray, or a UV)",
            )?;
            let source = if by_uv {
                texel_of(ws, set, source)?.and_then(|at| ws.pick_uv(set, at))
            } else {
                let (from, dir) = ray_of(source)?;
                ws.pick(from, dir)
            }
            .filter(|h| h.set == Some(set))
            .ok_or("the clone \u{201c}source\u{201d} is not on this Texture Set")?;
            let (Some(from), Some(to)) = (in_view(&source), in_view(&start)) else {
                return Err("the clone \u{201c}source\u{201d} is behind the camera".into());
            };
            spec.options.clone_offset = (from - to).to_array();
        }
        if tool == Tool::Blur {
            spec.options.blur_radius = ranged(params, "blur", 0.02, 2.0, spec.options.blur_radius)?;
        }
        spec.options.sample_all =
            tool.reads_layer() && flag(params, "sample_all")?.unwrap_or(false);
        // Where a picture (the image painted, or the stencil) lies. By UVs it is placed in
        // the UV square (its centre a UV, its height in UV units); by rays in the view (the
        // centre of the view is 0, 0 and its height 2; the picture's height a share of the
        // view's).
        let placement_of = |prefix: &str| -> Result<cadmium_painting::Placement, String> {
            let key = |k: &str| format!("{prefix}_{k}");
            let center = match param(params, &key("center")) {
                None => [0.0, 0.0],
                Some(c) => {
                    let c = numbers(c, 2, &format!("\u{201c}{}\u{201d}", key("center")))?;
                    if by_uv {
                        let at = glam::Vec2::new(c[0], 1.0 - c[1]);
                        cadmium_painting::uv_to_view(at, ws.texture_aspect(set)).to_array()
                    } else {
                        [c[0], c[1]]
                    }
                }
            };
            Ok(cadmium_painting::Placement {
                center,
                scale: ranged(params, &key("size"), 0.001, 100.0, 1.0)?,
                rotation_deg: ranged(params, &key("rotation"), -360.0, 360.0, 0.0)?,
                tile: flag(params, &key("tile"))?.unwrap_or(false),
            })
        };
        if let (Some(id), Some(channel)) = (image, image_channel) {
            use cadmium_painting::{Projection, ProjectionSpace};
            let space = match text(params, "image_space")?.unwrap_or("screen") {
                "screen" => ProjectionSpace::Screen,
                "brush" => ProjectionSpace::Brush,
                other => {
                    return Err(format!(
                        "\u{201c}image_space\u{201d} is screen or brush, not \u{201c}{other}\u{201d}"
                    ));
                }
            };
            spec.options.projection = Some(Projection {
                images: std::collections::BTreeMap::from([(channel, id)]),
                placement: placement_of("image")?,
                space,
            });
        }
        if let Some(image) = stencil {
            spec.options.stencil = Some(cadmium_painting::Stencil {
                image,
                placement: placement_of("stencil")?,
                invert: flag(params, "stencil_invert")?.unwrap_or(false),
            });
        }
        ws.active_layer = Some(layer);
        ws.active_effect = effect;
        // A path: the points are its points, and the stroke runs along the curve through them.
        let closed = flag(params, "closed")?.unwrap_or(false);
        let is_path = flag(params, "path")?.unwrap_or(false);
        for key in [
            "point_sizes",
            "point_opacities",
            "corners",
            "filled",
            "ribbon",
        ] {
            if param(params, key).is_some() && !is_path {
                return Err(format!(
                    "\u{201c}{key}\u{201d} is for a \u{201c}path\u{201d}"
                ));
            }
        }
        if is_path {
            if fill.is_some() || !crate::paths::PATH_TOOLS.contains(&spec.tool) {
                return Err(
                    "along a \u{201c}path\u{201d} the tools paint, erase, smudge and blur work, and without \u{201c}fill\u{201d}"
                        .into(),
                );
            }
            for key in ["camera", "image", "stencil", "particles"] {
                if param(params, key).is_some() {
                    return Err(format!(
                        "a \u{201c}path\u{201d} takes no \u{201c}{key}\u{201d}"
                    ));
                }
            }
            use cadmium_painting::PathShape;
            let shape = match (flag(params, "filled")?, param(params, "ribbon")) {
                (Some(true), Some(_)) => {
                    return Err("a \u{201c}path\u{201d} is \u{201c}filled\u{201d} or has a \u{201c}ribbon\u{201d}, not both".into());
                }
                (Some(true), None) => PathShape::Fill,
                (_, Some(given)) => PathShape::Ribbon {
                    ribbon: ribbon_of(ws, given)?,
                },
                _ => PathShape::Line,
            };
            if shape != PathShape::Line && spec.tool.reads_layer() {
                return Err("smudge and blur work along the line of a \u{201c}path\u{201d}".into());
            }
            spec.options.path = Some(cadmium_painting::StrokePath {
                shape,
                ..Default::default()
            });
            // A number for each point.
            let each = |key: &str, lo: f64, hi: f64| -> Result<Option<Vec<f32>>, String> {
                let Some(list) = param(params, key) else {
                    return Ok(None);
                };
                let list: Vec<f64> = list
                    .as_array()
                    .filter(|l| l.len() == hits.len())
                    .and_then(|l| l.iter().map(Value::as_f64).collect())
                    .ok_or_else(|| {
                        format!("\u{201c}{key}\u{201d} is a number for each of the points")
                    })?;
                match list.iter().find(|v| !(lo..=hi).contains(*v)) {
                    Some(v) => Err(format!(
                        "\u{201c}{key}\u{201d}: {v} is outside [{lo}, {hi}]"
                    )),
                    None => Ok(Some(list.into_iter().map(|v| v as f32).collect())),
                }
            };
            let sizes = each("point_sizes", 0.01, 10.0)?;
            let opacities = each("point_opacities", 0.0, 1.0)?;
            let corners: Vec<usize> = match param(params, "corners") {
                None => Vec::new(),
                Some(list) => list
                    .as_array()
                    .and_then(|l| l.iter().map(|v| Some(v.as_u64()? as usize)).collect())
                    .filter(|l: &Vec<usize>| l.iter().all(|k| *k < hits.len()))
                    .ok_or("\u{201c}corners\u{201d} lists points by number, the first being 0")?,
            };
            // The points on the surface, each with its number among those given.
            let (numbers, on): (Vec<usize>, Vec<crate::workspace::Hit>) = hits
                .iter()
                .enumerate()
                .filter_map(|(k, h)| Some((k, (*h)?)))
                .filter(|(_, h)| h.set == Some(set))
                .unzip();
            let index = ws.add_path(&on, closed, spec, |k, point| {
                let k = numbers[k];
                if let Some(sizes) = &sizes {
                    point.size = sizes[k];
                }
                if let Some(opacities) = &opacities {
                    point.opacity = opacities[k];
                }
                if corners.contains(&k) {
                    point.handle = Some(glam::Vec3::ZERO);
                }
            })?;
            return Ok(json!({
                "points": hits.len(),
                "on_surface": on.len(),
                "path": index,
            }));
        }
        if closed {
            return Err("\u{201c}closed\u{201d} is for a \u{201c}path\u{201d}".into());
        }
        // A particle brush: at each point particles leave the brush and paint their way over
        // the surface.
        if let Some(particles) = param(params, "particles") {
            if fill.is_some() || spec.tool != Tool::Paint {
                return Err(
                    "\u{201c}particles\u{201d} are painted with the paint tool, and without \u{201c}fill\u{201d}".into(),
                );
            }
            let (settings, seed) = particles_of(particles)?;
            // The brush's size is the area the particles leave from; a particle has its share
            // of it, and fades along its life through the flow.
            let radius = spec.brush.radius;
            spec.brush.radius = radius * settings.size;
            spec.brush.pressure_flow = true;
            spec.brush.pressure_size = false;
            ws.begin_stroke_with(&start, spec)?;
            ws.emit_particles(&start, radius, &settings, seed, true);
            let mut touched = 1;
            for (k, hit) in hits[first + 1..].iter().enumerate() {
                let Some(hit) = hit.as_ref().filter(|h| h.set == Some(set)) else {
                    continue;
                };
                touched += 1;
                ws.emit_particles(
                    hit,
                    radius,
                    &settings,
                    seed.wrapping_add(k as u64 + 1),
                    false,
                );
            }
            let samples = ws.live_samples();
            ws.end_stroke();
            return Ok(json!({
                "points": hits.len(),
                "on_surface": touched,
                "particles": samples.1,
                "samples": samples.0,
            }));
        }
        if let Some(mode) = fill {
            // Everything the points on this Texture Set select, once.
            let on: Vec<&crate::workspace::Hit> = hits
                .iter()
                .flatten()
                .filter(|h| h.set == Some(set))
                .collect();
            let mut triangles: Vec<u32> = on
                .iter()
                .flat_map(|h| ws.fill_selection(h.triangle, mode))
                .collect();
            triangles.sort_unstable();
            triangles.dedup();
            let count = triangles.len();
            spec.options.fill = Some(triangles);
            spec.brush.flow = 1.0;
            let touched = on.len();
            ws.begin_stroke_with(&start, spec)?;
            ws.end_stroke();
            return Ok(json!({
                "points": hits.len(),
                "on_surface": touched,
                "triangles": count,
            }));
        }
        // Linked copies of the layer in other Texture Sets have its strokes, too: they go on there.
        let mut sets = ws.active_layer.map_or(Vec::new(), |l| ws.sets_following(l));
        sets.push(set);
        ws.begin_stroke_with(&start, spec)?;
        let mut touched = 1;
        for hit in &hits[first + 1..] {
            // (A point off the model, or on any other Texture Set, lifts the brush.)
            let hit = hit.as_ref();
            let hit = hit.filter(|h| h.set.is_some_and(|s| sets.contains(&s)));
            touched += usize::from(hit.is_some());
            ws.continue_stroke(hit);
        }
        ws.end_stroke();
        Ok(json!({ "points": hits.len(), "on_surface": touched }))
    }
}

/// How a particle brush's particles behave, as a script gives it: the name of a preset, or
/// an object with a `preset` to start from (the first when not given) and what differs from
/// it; and the `seed` of its random numbers (0 when not given).
fn particles_of(v: &Value) -> Result<(crate::particles::ParticleSettings, u64), String> {
    use crate::particles::{PRESETS, ParticleSettings};
    let named = |name: &str| {
        ParticleSettings::preset(name).ok_or_else(|| {
            let known: Vec<String> = PRESETS.iter().map(|(n, _)| n.to_lowercase()).collect();
            format!(
                "there is no particle preset \u{201c}{name}\u{201d} (there are {})",
                known.join(", ")
            )
        })
    };
    let object = match v {
        Value::String(name) => return Ok((named(name)?, 0)),
        Value::Object(o) => o,
        other => {
            return Err(format!(
                "\u{201c}particles\u{201d} is a preset's name or an object of settings, not {other}"
            ));
        }
    };
    const KEYS: [&str; 11] = [
        "preset",
        "seed",
        "count",
        "life",
        "size",
        "pull",
        "direction",
        "spread",
        "wander",
        "taper",
        "fade",
    ];
    if let Some(unknown) = object.keys().find(|k| !KEYS.contains(&k.as_str())) {
        return Err(format!(
            "\u{201c}particles\u{201d} has no \u{201c}{unknown}\u{201d} (it has {})",
            KEYS.join(", ")
        ));
    }
    let mut settings = match text(v, "preset")? {
        Some(name) => named(name)?,
        None => ParticleSettings::default(),
    };
    if let Some(count) = whole(v, "count")? {
        if !(1..=crate::particles::MAX_PARTICLES).contains(&count) {
            return Err(format!(
                "\u{201c}count\u{201d} is from 1 to {}, not {count}",
                crate::particles::MAX_PARTICLES
            ));
        }
        settings.count = count;
    }
    settings.life = ranged(v, "life", 0.5, 60.0, settings.life)?;
    settings.size = ranged(v, "size", 0.01, 1.0, settings.size)?;
    settings.pull = ranged(v, "pull", 0.0, 1.0, settings.pull)?;
    settings.spread = ranged(v, "spread", 0.0, 1.0, settings.spread)?;
    settings.wander = ranged(v, "wander", 0.0, 1.0, settings.wander)?;
    settings.taper = ranged(v, "taper", 0.0, 1.0, settings.taper)?;
    settings.fade = ranged(v, "fade", 0.0, 1.0, settings.fade)?;
    if let Some(d) = param(v, "direction") {
        let d = numbers(d, 3, "\u{201c}direction\u{201d}")?;
        let d = glam::Vec3::new(d[0], d[1], d[2]);
        if d.length_squared() < 1e-12 {
            return Err("\u{201c}direction\u{201d} has no length".into());
        }
        settings.direction = d.normalize().to_array();
    }
    let seed = match param(v, "seed") {
        None => 0,
        Some(s) => s
            .as_u64()
            .ok_or_else(|| format!("\u{201c}seed\u{201d} is a whole number from 0, not {s}"))?,
    };
    Ok((settings.sanitized(), seed))
}

/// The picture `named`: an image the project has by that name, or a file to import (embedded
/// in the project, an undo step of its own, as importing one in the application is).
fn image_named(
    ws: &mut crate::workspace::Workspace,
    named: &str,
    read_as: cadmium_document::ReadAs,
) -> Result<cadmium_painting::ResourceId, String> {
    if let Some(id) = ws.image_resources().find(|r| r.name == named).map(|r| r.id) {
        return Ok(id);
    }
    let file = crate::files::ImageFile::read(std::path::Path::new(named)).map_err(|e| {
        format!(
            "\u{201c}{named}\u{201d} is neither an imported image nor a file that can be read: {e}"
        )
    })?;
    ws.import_image(file, read_as)
}

/// A picture: its name (or a file, or a built-in texture), or an object with its settings.
fn surface_texture(
    ws: &mut crate::workspace::Workspace,
    channel: Option<Channel>,
    given: &Value,
) -> Result<SurfaceTexture, String> {
    let named = match given {
        Value::String(name) => name.as_str(),
        Value::Object(o) => {
            const KNOWN: [&str; 7] = [
                "texture",
                "component",
                "low",
                "high",
                "invert",
                "strength",
                "directx",
            ];
            if let Some(k) = o.keys().find(|k| !KNOWN.contains(&k.as_str())) {
                return Err(format!(
                    "a picture has no \u{201c}{k}\u{201d} (it has: {})",
                    KNOWN.join(", ")
                ));
            }
            text(given, "texture")?.ok_or("a picture needs its \u{201c}texture\u{201d}")?
        }
        other => return Err(format!("a picture is a name or an object, not {other}")),
    };
    let key = snake(named);
    let builtin = cadmium_painting::BuiltinAlpha::ALL
        .iter()
        .find(|b| snake(b.label()) == key);
    let source = match builtin {
        // (An image of the project goes before a built-in texture of the same name.)
        Some(b) if !ws.image_resources().any(|r| r.name == named) => TextureSource::Builtin(*b),
        _ => TextureSource::Image(image_named(ws, named, crate::files::read_as_for(channel))?),
    };
    let mut t = match channel {
        Some(c) => crate::pictures::texture_for(c, source),
        None => SurfaceTexture::new(source),
    };
    if !given.is_object() {
        return Ok(t);
    }
    if let Some(name) = text(given, "component")? {
        t.component = cadmium_painting::Component::ALL
            .into_iter()
            .find(|c| snake(c.label()) == snake(name))
            .ok_or_else(|| {
                format!("\u{201c}component\u{201d} is color, red, green, blue or alpha, not \u{201c}{name}\u{201d}")
            })?;
    }
    let value = |key: &str, usual: [f32; 3]| -> Result<[f32; 3], String> {
        match param(given, key) {
            None => Ok(usual),
            Some(Value::String(hex)) => crate::colors::parse_hex(hex)
                .ok_or_else(|| format!("bad color \u{201c}{hex}\u{201d} (use #rrggbb)")),
            Some(v @ Value::Array(_)) => {
                let v = numbers(v, 3, &format!("\u{201c}{key}\u{201d}"))?;
                Ok([v[0], v[1], v[2]])
            }
            Some(v) => v
                .as_f64()
                .map(|v| [v as f32; 3])
                .ok_or_else(|| format!("\u{201c}{key}\u{201d} is a number or a color, not {v}")),
        }
    };
    t.low = value("low", t.low)?;
    t.high = value("high", t.high)?;
    if flag(given, "invert")?.unwrap_or(false) {
        std::mem::swap(&mut t.low, &mut t.high);
    }
    let (strength, directx) = (number(given, "strength")?, flag(given, "directx")?);
    if (strength.is_some() || directx.is_some()) && channel != Some(Channel::Normal) {
        return Err(
            "\u{201c}strength\u{201d} and \u{201c}directx\u{201d} are for normal maps".into(),
        );
    }
    if let Some(k) = strength {
        t.high = [k as f32, k as f32, 1.0];
    }
    if directx.unwrap_or(false) {
        t.high[1] = -t.high[1];
    }
    t.validate()?;
    Ok(t)
}

/// `placement` with the settings `given` (an object) written over its own.
fn placement_with(placement: TexturePlacement, given: &Value) -> Result<TexturePlacement, String> {
    let given = given
        .as_object()
        .ok_or("\u{201c}placement\u{201d} is an object of settings")?;
    let mut value = serde_json::to_value(placement).map_err(|e| e.to_string())?;
    for (key, v) in given {
        let (key, v) = match (key.as_str(), v.as_f64()) {
            ("repeats", Some(n)) if n > 0.0 => ("size", json!(1.0 / n)),
            ("repeats", _) => {
                return Err(format!(
                    "\u{201c}repeats\u{201d} is a number above 0, not {v}"
                ));
            }
            // (Said only where there is one.)
            ("real", Some(_)) => {
                value["real"] = v.clone();
                continue;
            }
            (k, _) => (k, v.clone()),
        };
        let slot = value
            .as_object_mut()
            .filter(|o| o.contains_key(key))
            .ok_or_else(|| {
                let known = serde_json::to_value(placement)
                    .ok()
                    .and_then(|v| Some(v.as_object()?.keys().cloned().collect::<Vec<_>>()))
                    .unwrap_or_default();
                format!(
                    "a placement has no \u{201c}{key}\u{201d} (it has: {})",
                    known.join(", ")
                )
            })?;
        slot.insert(key.to_owned(), v.clone());
        if serde_json::from_value::<TexturePlacement>(value.clone()).is_err() {
            return Err(format!("\u{201c}{key}\u{201d} cannot be {v}"));
        }
    }
    let placement: TexturePlacement = serde_json::from_value(value).map_err(|e| e.to_string())?;
    placement.validate()?;
    Ok(placement)
}

/// `params` with the picture and the placement of a mask's picture effect written out in full, and
/// the effect with its grid.
fn picture_settings(
    ws: &mut crate::workspace::Workspace,
    kind: &MaskEffectKind,
    params: &Value,
) -> Result<(MaskEffectKind, Value), String> {
    let mut params = params.clone();
    let mut kind = kind.clone();
    graphs::effect_settings(ws, &mut kind, &mut params)?;
    if let MaskEffectKind::Texture {
        texture,
        placement,
        warp,
    } = &mut kind
    {
        let mut source = texture.source;
        if let Some(given) = param(&params, "texture").cloned() {
            let t = surface_texture(ws, None, &given)?;
            source = t.source;
            params["texture"] = serde_json::to_value(t).map_err(|e| e.to_string())?;
        }
        if param(&params, "placement").is_some() || param(&params, "warp").is_some() {
            let height = ws.proportion(Some(source));
            let laid = laid_with(ws, (*placement, warp.clone()), height, &params)?;
            params["placement"] = serde_json::to_value(laid.0).map_err(|e| e.to_string())?;
            params["warp"] = Value::Null;
            *warp = laid.1;
        }
    }
    Ok((kind, params))
}

/// Where a picture lies (and the grid it is stretched over) with the settings "placement" and
/// "warp" of `params` written over its own. `height`: the picture's height for its width.
fn laid_with(
    ws: &crate::workspace::Workspace,
    before: crate::decals::Laid,
    height: f32,
    params: &Value,
) -> Result<crate::decals::Laid, String> {
    use cadmium_painting::{TextureProjection, WarpFit};
    let mut laid = before.clone();
    if let Some(given) = param(params, "placement") {
        laid.0 = placement_with(laid.0, given)?;
    }
    let warp = param(params, "warp");
    if warp.is_some() && laid.0.projection != TextureProjection::Warp {
        let named = param(params, "placement").and_then(|p| param(p, "projection"));
        if named.is_some() {
            return Err("\u{201c}warp\u{201d} is for the projection \u{201c}warp\u{201d}".into());
        }
        laid.0.projection = TextureProjection::Warp;
    }
    let ground = ws.ground();
    crate::decals::follow(&before, &mut laid, height, &ground);
    let Some(warp) = warp else {
        return Ok(laid);
    };
    let given = warp
        .as_object()
        .ok_or("\u{201c}warp\u{201d} is an object of settings")?;
    const KNOWN: [&str; 7] = ["columns", "rows", "fit", "size", "depth", "lay", "points"];
    if let Some(k) = given.keys().find(|k| !KNOWN.contains(&k.as_str())) {
        return Err(format!(
            "a warp has no \u{201c}{k}\u{201d} (it has: {})",
            KNOWN.join(", ")
        ));
    }
    let (placement, Some(grid)) = &mut laid else {
        return Err("the picture has no grid".into());
    };
    let cells = |key: &str, usual: u32| -> Result<u32, String> {
        let most = cadmium_painting::MAX_WARP;
        match whole(warp, key)? {
            None => Ok(usual),
            Some(n) if (1..=most).contains(&n) => Ok(n),
            Some(n) => Err(format!("\u{201c}{key}\u{201d} {n} is outside [1, {most}]")),
        }
    };
    let (columns, rows) = (cells("columns", grid.columns)?, cells("rows", grid.rows)?);
    let fit = match text(warp, "fit")? {
        None => grid.fit,
        Some(name) => WarpFit::ALL
            .into_iter()
            .find(|f| snake(f.label()) == snake(name))
            .ok_or_else(|| {
                format!("\u{201c}fit\u{201d} is wrap, project or flat, not \u{201c}{name}\u{201d}")
            })?,
    };
    let size = match param(warp, "size") {
        None => grid.size,
        Some(v) => {
            let v = numbers(v, 2, "\u{201c}size\u{201d}")?;
            if !v.iter().all(|s| (1e-4..=50.0).contains(s)) {
                return Err("a warp's \u{201c}size\u{201d} is outside [0.0001, 50]".into());
            }
            [v[0], v[1]]
        }
    };
    let depth = ranged(warp, "depth", 0.0, 10.0, grid.depth)?;
    crate::decals::change_grid(placement, grid, &ground, |g| {
        (g.columns, g.rows, g.fit, g.size, g.depth) = (columns, rows, fit, size, depth);
    });
    if flag(warp, "lay")?.unwrap_or(false) {
        crate::decals::lay_again(placement, grid, &ground);
    }
    // Points put somewhere: where a ray hits the model, or at a place given as the centre is.
    for p in list(warp, "points")?.into_iter().flatten() {
        const POINT: [&str; 5] = ["column", "row", "ray", "at", "normal"];
        if let Some(k) = p
            .as_object()
            .ok_or("\u{201c}points\u{201d} is a list of objects")?
            .keys()
            .find(|k| !POINT.contains(&k.as_str()))
        {
            return Err(format!(
                "a point of a warp has no \u{201c}{k}\u{201d} (it has: {})",
                POINT.join(", ")
            ));
        }
        let of = |key: &str, most: u32| -> Result<u32, String> {
            match whole(p, key)? {
                Some(n) if n <= most => Ok(n),
                Some(n) => Err(format!("\u{201c}{key}\u{201d} {n} is outside [0, {most}]")),
                None => Err(format!("a point of a warp needs its \u{201c}{key}\u{201d}")),
            }
        };
        let (column, row) = (of("column", grid.columns)?, of("row", grid.rows)?);
        let (position, normal) = match (param(p, "ray"), param(p, "at")) {
            (Some(ray), None) => {
                let (from, dir) = ray_of(ray)?;
                let hit = ws.pick(from, dir).ok_or("the ray misses the model")?;
                let at = (hit.position - ground.middle()) / ground.size();
                (at, Some(hit.normal))
            }
            (None, Some(at)) => {
                let v = numbers(at, 3, "\u{201c}at\u{201d}")?;
                (glam::Vec3::new(v[0], v[1], v[2]), None)
            }
            _ => {
                return Err(
                    "a point of a warp needs a \u{201c}ray\u{201d} or \u{201c}at\u{201d}".into(),
                );
            }
        };
        let normal = match param(p, "normal") {
            None => normal,
            Some(v) => {
                let v = numbers(v, 3, "\u{201c}normal\u{201d}")?;
                let n = glam::Vec3::new(v[0], v[1], v[2]).try_normalize();
                Some(n.ok_or("a \u{201c}normal\u{201d} has a direction")?)
            }
        };
        let k = grid.index(column, row);
        let point = &mut grid.points[k];
        point.position = position.to_array();
        if let Some(n) = normal {
            point.normal = n.to_array();
        }
        grid.moved = true;
    }
    grid.validate()?;
    Ok(laid)
}

/// A ray as it is given: where from, and which way.
pub(crate) fn ray_of(ray: &Value) -> Result<(glam::Vec3, glam::Vec3), String> {
    let r = numbers(ray, 6, "a ray")?;
    let dir = glam::Vec3::new(r[3], r[4], r[5]);
    if dir.length_squared() < 1e-12 {
        return Err(format!("the ray {ray} has no direction"));
    }
    Ok((glam::Vec3::new(r[0], r[1], r[2]), dir.normalize()))
}

/// A UV as it is given, where the texture of Texture Set `set` has it (top-left origin; a UDIM
/// tile's place in the atlas), or `None` in a tile the set does not have.
/// The mesh map called `name`.
fn mesh_map_named(name: &str) -> Result<cadmium_document::MeshMapKind, String> {
    let wanted = snake(name);
    let all = cadmium_document::MeshMapKind::ALL;
    let is = |k: &cadmium_document::MeshMapKind| {
        let own = serde_json::to_value(k).ok();
        own.as_ref().and_then(Value::as_str) == Some(&wanted) || snake(k.label()) == wanted
    };
    let short = (wanted == "ao").then_some(cadmium_document::MeshMapKind::AmbientOcclusion);
    all.into_iter().find(is).or(short).ok_or_else(|| {
        let names: Vec<String> = all.iter().map(|k| snake(k.label())).collect();
        format!(
            "there is no map \u{201c}{name}\u{201d}: they are {}",
            names.join(", ")
        )
    })
}

/// Lists presets, or does what `params` say with them.
fn presets(s: &mut Session, params: &Value) -> Result<Value, String> {
    use crate::presets::PresetKind;
    let kind = match text(params, "kind")? {
        None => None,
        Some(name) => Some(
            PresetKind::ALL
                .into_iter()
                .find(|k| k.name() == name)
                .ok_or(format!(
                    "presets are of light, effects or bake, not \u{201c}{name}\u{201d}"
                ))?,
        ),
    };
    let asked = ["use", "save", "delete"]
        .into_iter()
        .filter_map(|what| Some((what, param(params, what)?)));
    for (what, name) in asked {
        let kind = kind.ok_or("say the \u{201c}kind\u{201d} of preset")?;
        let name = name
            .as_str()
            .ok_or(format!("\u{201c}{what}\u{201d} is a preset's name"))?;
        if kind == PresetKind::Bake && s.ws.is_none() {
            return Err("no project is open".into());
        }
        let listed = s.presets(kind);
        let at = listed.names.iter().position(|n| n == name);
        match what {
            "save" => {
                if at.is_some_and(|k| k < listed.built_in) {
                    return Err(format!("\u{201c}{name}\u{201d} comes with the application"));
                }
                s.save_preset(kind, Some(name));
            }
            _ => {
                let k = at.ok_or(format!(
                    "there is no preset \u{201c}{name}\u{201d} (there are {})",
                    listed.names.join(", ")
                ))?;
                if what == "use" {
                    s.use_preset(kind, k);
                } else if s.delete_preset(kind, k).is_none() {
                    return Err(format!("\u{201c}{name}\u{201d} comes with the application"));
                }
            }
        }
    }
    let all = PresetKind::ALL
        .into_iter()
        .filter(|k| kind.is_none_or(|w| w == *k));
    let out = all.map(|k| {
        let l = s.presets(k);
        let current = l.current.map(|c| l.names[c].clone());
        (
            k.name().to_owned(),
            json!({ "names": l.names, "current": current }),
        )
    });
    Ok(Value::Object(out.collect()))
}

/// Marks seams as a script's `params` say.
fn mark_seams(s: &mut Session, set: usize, params: &Value) -> Result<(), String> {
    let (loops, way) = (
        flag(params, "loops")?.unwrap_or(false),
        flag(params, "way")?.unwrap_or(false),
    );
    let to = Some(!flag(params, "clear")?.unwrap_or(false));
    let crease = ranged(params, "crease", 1.0, 180.0, s.settings.uv.unwrap.crease)?;
    let along = match text(params, "along")? {
        None => None,
        Some("sharp") => Some(SeamsAlong::Sharp),
        Some("borders") => Some(SeamsAlong::Borders),
        Some("none") => Some(SeamsAlong::None),
        Some(other) => {
            return Err(format!(
                "\u{201c}along\u{201d} is sharp, borders or none, not \u{201c}{other}\u{201d}"
            ));
        }
    };
    let ws = s.ws.as_ref().ok_or("no project is open")?;
    let mut hits = Vec::new();
    for ray in list(params, "rays")?.into_iter().flatten() {
        let (from, dir) = ray_of(ray)?;
        hits.push(
            ws.pick(from, dir)
                .ok_or(format!("the ray {ray} misses the model"))?,
        );
    }
    for uv in list(params, "uvs")?.into_iter().flatten() {
        let hit = texel_of(ws, set, uv)?.and_then(|at| ws.pick_uv(set, at));
        hits.push(hit.ok_or(format!("nothing has the UV {uv}"))?);
    }
    if along.is_none() && hits.is_empty() {
        return Err(
            "give \u{201c}along\u{201d}, \u{201c}rays\u{201d} or \u{201c}uvs\u{201d}".into(),
        );
    }
    if let Some(along) = along {
        let before = std::mem::replace(&mut s.settings.uv.unwrap.crease, crease);
        s.mark_seams_along(along);
        s.settings.uv.unwrap.crease = before;
    }
    for (k, hit) in hits.into_iter().enumerate() {
        s.mark_seam_at(hit, way && k > 0, loops, to);
    }
    Ok(())
}

/// Moves the islands being arranged as a script says.
fn move_islands(s: &mut Session, set: usize, moves: &[Value]) -> Result<(), String> {
    for each in moves {
        let ws = s.ws.as_ref().ok_or("no project is open")?;
        if let Some(other) = each.as_object().and_then(|m| {
            m.keys()
                .find(|k| !["uv", "by", "turn_deg", "scale"].contains(&k.as_str()))
        }) {
            return Err(format!(
                "a move has uv, by, turn_deg and scale, not \u{201c}{other}\u{201d}"
            ));
        }
        let uv =
            param(each, "uv").ok_or("a move needs \u{201c}uv\u{201d}: a point on the island")?;
        let from = numbers(uv, 2, "a UV")?;
        let at = texel_of(ws, set, uv)?.ok_or(format!("nothing has the UV {uv}"))?;
        let by = match param(each, "by") {
            None => glam::Vec2::ZERO,
            Some(by) => {
                let by = numbers(by, 2, "\u{201c}by\u{201d}")?;
                let to = json!([from[0] + by[0], from[1] + by[1]]);
                let to = texel_of(ws, set, &to)?;
                to.ok_or(format!("there is no tile at {uv} moved by {by:?}"))? - at
            }
        };
        let turn = number(each, "turn_deg")?.unwrap_or(0.0) as f32;
        let scale = ranged(each, "scale", 0.02, 50.0, 1.0)?;
        let Some(ByHand::Islands(a)) = &mut s.by_hand else {
            return Err("the islands cannot be moved now".into());
        };
        if !a.move_at(ws, at, by, turn, scale) {
            return Err(format!("no island is at {uv}"));
        }
    }
    let changed = s.arranging().is_some_and(|a| a.changed());
    changed.then_some(()).ok_or("nothing would move".into())
}

fn texel_of(
    ws: &crate::workspace::Workspace,
    set: usize,
    uv: &Value,
) -> Result<Option<glam::Vec2>, String> {
    let p = numbers(uv, 2, "a UV")?;
    let canonical = glam::Vec2::new(p[0], 1.0 - p[1]);
    Ok(match ws.udim_layout(set) {
        Some(layout) => {
            let (tile, _) = cadmium_mesh::udim::tile_of(canonical);
            layout.index(tile).map(|_| layout.to_atlas(tile, canonical))
        }
        None => Some(canonical),
    })
}

/// What a script says of a text besides what it says.
const TEXT_SETTINGS: [&str; 7] = [
    "font",
    "weight",
    "italic",
    "align",
    "letter_spacing",
    "line_spacing",
    "outline",
];

/// The font of this computer called `name`, whichever way it is written.
fn font_named(name: &str) -> Result<String, String> {
    let fonts = cadmium_image_io::vector::font_families();
    if fonts.contains_key(name) {
        return Ok(name.to_owned());
    }
    fonts
        .keys()
        .find(|f| f.eq_ignore_ascii_case(name) || snake(f) == snake(name))
        .cloned()
        .ok_or_else(|| format!("there is no font \u{201c}{name}\u{201d} (the \u{201c}fonts\u{201d} command lists them)"))
}

/// `spec` with what `params` says of a text written over its own.
fn text_with(
    mut spec: cadmium_image_io::TextSpec,
    params: &Value,
) -> Result<cadmium_image_io::TextSpec, String> {
    if let Some(t) = text(params, "text")? {
        if t.trim().is_empty() {
            return Err("\u{201c}text\u{201d} is empty".into());
        }
        if t.chars().count() > cadmium_image_io::vector::MAX_TEXT {
            return Err(format!(
                "a text has at most {} letters",
                cadmium_image_io::vector::MAX_TEXT
            ));
        }
        spec.text = t.to_owned();
    }
    if let Some(name) = text(params, "font")? {
        spec.font = font_named(name)?;
    }
    if let Some(w) = whole(params, "weight")? {
        if !(100..=950).contains(&w) {
            return Err(format!("\u{201c}weight\u{201d} {w} is outside [100, 950]"));
        }
        spec.weight = w as u16;
    }
    spec.italic = flag(params, "italic")?.unwrap_or(spec.italic);
    if let Some(name) = text(params, "align")? {
        use cadmium_image_io::TextAlign;
        spec.align = match snake(name).as_str() {
            "left" => TextAlign::Left,
            "center" => TextAlign::Center,
            "right" => TextAlign::Right,
            _ => {
                return Err(format!(
                    "\u{201c}align\u{201d} is left, center or right, not \u{201c}{name}\u{201d}"
                ));
            }
        };
    }
    spec.spacing = ranged(params, "letter_spacing", -0.2, 2.0, spec.spacing)?;
    spec.line = ranged(params, "line_spacing", 0.5, 4.0, spec.line)?;
    spec.outline = ranged(params, "outline", 0.0, 0.2, spec.outline)?;
    Ok(spec)
}

/// The ribbon `given`: a picture by its name, or an object with its settings.
fn ribbon_of(
    ws: &mut crate::workspace::Workspace,
    given: &Value,
) -> Result<cadmium_painting::Ribbon, String> {
    use cadmium_painting::{BuiltinRibbon, Ribbon};
    let picture_named = |ws: &mut crate::workspace::Workspace, name: &str| {
        let key = snake(name);
        let builtin = BuiltinRibbon::ALL.iter().find(|r| snake(r.label()) == key);
        match builtin {
            Some(r) if !ws.image_resources().any(|i| i.name == name) => {
                Ok(TextureSource::Ribbon(*r))
            }
            _ => surface_texture(ws, None, &json!(name)).map(|t| t.source),
        }
    };
    let given = match given {
        Value::String(name) => return picture_named(ws, name).map(Ribbon::of),
        Value::Object(o) => o,
        other => return Err(format!("a ribbon is a name or an object, not {other}")),
    };
    let picture =
        match (given.get("picture"), given.get("text")) {
            (Some(Value::String(name)), None) => picture_named(ws, name)?,
            (None, Some(said)) => {
                // A text: what it says, or an object with how it is set as well.
                let said = match said {
                    Value::String(t) => json!({ "text": t }),
                    other => other.clone(),
                };
                let o = said
                    .as_object()
                    .ok_or("\u{201c}text\u{201d} is a text or an object")?;
                let known = |k: &str| k == "text" || TEXT_SETTINGS.contains(&k);
                if let Some(k) = o.keys().find(|k| !known(k)) {
                    return Err(format!(
                        "a text has no \u{201c}{k}\u{201d} (it has: text, {})",
                        TEXT_SETTINGS.join(", ")
                    ));
                }
                let spec = text_with(Default::default(), &said)?;
                TextureSource::Image(
                    ws.import_image((spec.title(), spec.to_svg()?).into(), Default::default())?,
                )
            }
            _ => return Err(
                "a ribbon needs its \u{201c}picture\u{201d}, by name, or its \u{201c}text\u{201d}"
                    .into(),
            ),
        };
    let mut ribbon = Ribbon::of(picture);
    if given.contains_key("text") {
        // (Letters are painted with the material, and read once.)
        ribbon.fit = cadmium_painting::RibbonFit::Once;
        ribbon.colors = false;
    }
    let mut value = serde_json::to_value(ribbon).map_err(|e| e.to_string())?;
    for (key, v) in given {
        if key == "picture" || key == "text" {
            continue;
        }
        let known = || {
            let names = value.as_object().map(|o| o.keys().cloned());
            names
                .into_iter()
                .flatten()
                .chain(["text".to_owned()])
                .collect::<Vec<_>>()
        };
        if value.get(key).is_none() {
            return Err(format!(
                "a ribbon has no \u{201c}{key}\u{201d} (it has: {})",
                known().join(", ")
            ));
        }
        value[key] = v.clone();
        let sound =
            serde_json::from_value::<Ribbon>(value.clone()).is_ok_and(|r| r.sanitized() == r);
        if !sound {
            return Err(format!("a ribbon's \u{201c}{key}\u{201d} cannot be {v}"));
        }
    }
    serde_json::from_value(value).map_err(|e| e.to_string())
}

/// What a fill layer is given a plain value of, by the names scripts use.
fn fill_values(
    params: &Value,
    channels: &[Channel],
    values: &mut cadmium_painting::ChannelValues,
) -> Result<(), String> {
    for (key, channel) in [
        ("base_color", Channel::BaseColor),
        ("emissive", Channel::Emissive),
    ] {
        if let Some(hex) = text(params, key)? {
            has_channel(channels, channel)?;
            let [r, g, b] = crate::colors::parse_hex(hex)
                .ok_or_else(|| format!("bad color \u{201c}{hex}\u{201d} (use #rrggbb)"))?;
            values.insert(channel, [r, g, b, 1.0]);
        }
    }
    for (key, channel, lo) in [
        ("roughness", Channel::Roughness, 0.0),
        ("metallic", Channel::Metallic, 0.0),
        ("height", Channel::Height, -1.0),
        ("ambient_occlusion", Channel::AmbientOcclusion, 0.0),
        ("channel_opacity", Channel::Opacity, 0.0),
    ] {
        if let Some(v) = number(params, key)? {
            has_channel(channels, channel)?;
            values.insert(channel, [(v as f32).clamp(lo, 1.0); 4]);
        }
    }
    for (channel, v) in named_values(params)? {
        has_channel(channels, channel)?;
        values.insert(channel, v);
    }
    Ok(())
}

/// The parameter `values`: any channels by name, each with a number or, for colours, `#rrggbb`.
fn named_values(params: &Value) -> Result<Vec<(Channel, [f32; 4])>, String> {
    let Some(given) = param(params, "values") else {
        return Ok(Vec::new());
    };
    let given = given
        .as_object()
        .ok_or("\u{201c}values\u{201d} is an object: {channel: a number or #rrggbb, ...}")?;
    given
        .iter()
        .map(|(name, v)| {
            let channel = channel_named(name)?;
            let value = if channel.is_color() {
                let [r, g, b] = v
                    .as_str()
                    .and_then(crate::colors::parse_hex)
                    .ok_or_else(|| format!("{name} is a color, #rrggbb, not {v}"))?;
                [r, g, b, 1.0]
            } else if channel == Channel::Normal {
                return Err("normals are painted with pictures and stencils, not a value".into());
            } else {
                let lo = if channel == Channel::Height {
                    -1.0
                } else {
                    0.0
                };
                let x = v
                    .as_f64()
                    .filter(|x| (lo..=1.0).contains(x))
                    .ok_or_else(|| format!("{name} is a number from {lo} to 1, not {v}"))?;
                [x as f32; 4]
            };
            Ok((channel, value))
        })
        .collect()
}

fn has_channel(channels: &[Channel], channel: Channel) -> Result<(), String> {
    if channels.contains(&channel) {
        Ok(())
    } else {
        Err(format!(
            "this Texture Set has no {} channel",
            channel.display_name()
        ))
    }
}

/// The stamp `named`: `round`, a built-in alpha, one the project has by that name, or a file
/// to import.
fn alpha_named(
    ws: &mut crate::workspace::Workspace,
    named: &str,
) -> Result<cadmium_painting::BrushAlpha, String> {
    use cadmium_painting::{BrushAlpha, BuiltinAlpha};
    let key = snake(named);
    if key == "round" {
        return Ok(BrushAlpha::Round);
    }
    if let Some(b) = BuiltinAlpha::ALL.iter().find(|b| snake(b.label()) == key) {
        return Ok(BrushAlpha::Builtin(*b));
    }
    let known = ws
        .project
        .resources
        .iter()
        .find(|r| r.kind == cadmium_document::ResourceKind::BrushAlpha && r.name == named)
        .map(|r| r.id);
    if let Some(id) = known {
        return Ok(BrushAlpha::Image(id));
    }
    let path = std::path::Path::new(named);
    let file = crate::files::ImageFile::read(path).map_err(|e| {
        format!(
            "\u{201c}{named}\u{201d} is neither a built-in alpha (round, {}), an imported one, nor a file that can be read: {e}",
            BuiltinAlpha::ALL
                .iter()
                .map(|b| snake(b.label()))
                .collect::<Vec<_>>()
                .join(", ")
        )
    })?;
    Ok(BrushAlpha::Image(ws.import_alpha(file)?))
}

/// A camera of the project as scripts see it.
fn camera_info(c: &cadmium_document::SavedCamera) -> Value {
    let mut view = cadmium_renderer::OrbitCamera::default();
    crate::cameras::restore(&mut view, c);
    json!({
        "name": c.name,
        "eye": view.eye().to_array(),
        "target": c.target,
        "fov": c.fov_y.to_degrees(),
        "height": c.ortho.then(|| view.view_height(1.0)),
    })
}

/// The view a stroke by rays is seen in: the `camera` given (`eye` and `target`, with `up`,
/// `fov` in degrees and `aspect` when they are not the usual), or one at the first ray's start
/// looking along it.
fn camera_view(
    camera: Option<&Value>,
    (from, dir): (glam::Vec3, glam::Vec3),
) -> Result<cadmium_painting::StrokeView, String> {
    let point = |v: &Value, key: &str| -> Result<Option<glam::Vec3>, String> {
        match param(v, key) {
            None => Ok(None),
            Some(p) => {
                let p = numbers(p, 3, &format!("the camera's \u{201c}{key}\u{201d}"))?;
                Ok(Some(glam::Vec3::new(p[0], p[1], p[2])))
            }
        }
    };
    let (eye, target, up, fov, aspect) = match camera {
        None => (from, from + dir, None, 40.0, 1.0),
        Some(c) => {
            let given = c.as_object().ok_or_else(|| {
                format!(
                    "\u{201c}camera\u{201d} is an object (eye, target, up, fov, aspect), not {c}"
                )
            })?;
            if let Some(key) = given
                .keys()
                .find(|k| !["eye", "target", "up", "fov", "aspect"].contains(&k.as_str()))
            {
                return Err(format!(
                    "a camera has no \u{201c}{key}\u{201d} (it has: eye, target, up, fov, aspect)"
                ));
            }
            (
                point(c, "eye")?.ok_or("the camera needs an \u{201c}eye\u{201d}")?,
                point(c, "target")?.ok_or("the camera needs a \u{201c}target\u{201d}")?,
                point(c, "up")?,
                ranged(c, "fov", 1.0, 170.0, 40.0)?,
                ranged(c, "aspect", 0.1, 10.0, 1.0)?,
            )
        }
    };
    let forward = target - eye;
    if forward.length_squared() < 1e-12 {
        return Err(
            "the camera's \u{201c}eye\u{201d} and \u{201c}target\u{201d} are the same point".into(),
        );
    }
    let forward = forward.normalize();
    // Up, or whichever axis the camera does not look along.
    let up = up
        .filter(|u| u.cross(forward).length_squared() > 1e-8)
        .unwrap_or(if forward.y.abs() > 0.99 {
            glam::Vec3::Z
        } else {
            glam::Vec3::Y
        });
    let view = glam::camera::rh::view::look_at_mat4(eye, eye + forward, up);
    let reach = (target - eye).length().max(1.0);
    // (WebGPU clip space, as the application's own camera.)
    let projection = glam::camera::rh::proj::directx::perspective(
        fov.to_radians(),
        aspect,
        reach * 1e-3,
        reach * 1e3,
    );
    Ok(cadmium_painting::StrokeView::new(projection * view, aspect))
}

impl Commands<'_> {
    /// The mask commands other than painting (see `COMMANDS`).
    fn mask_command(&mut self, method: &str, params: &Value) -> Result<Value, String> {
        use cadmium_document::{Mask, MaskBlend};
        let layer = self.layer(params)?;
        let base = match text(params, "base")? {
            None => None,
            Some("white") => Some(MaskBase::White),
            Some("black") => Some(MaskBase::Black),
            Some(other) => {
                return Err(format!(
                    "\u{201c}base\u{201d} is \u{201c}white\u{201d} or \u{201c}black\u{201d}, not \u{201c}{other}\u{201d}"
                ));
            }
        };
        let current = {
            let ws = self.session.ws.as_ref().ok_or("no project is open")?;
            let l = ws.project.texture_sets[ws.active_set]
                .layer(layer)
                .ok_or("layer vanished")?;
            (l.mask.clone(), l.props.name.clone())
        };
        let (mask, name) = current;
        let no_mask = || format!("\u{201c}{name}\u{201d} has no mask");
        // What every effect has beside its kind's settings.
        let common = |effect: &mut MaskEffect| -> Result<(), String> {
            if let Some(n) = text(params, "name")? {
                if n.trim().is_empty() {
                    return Err("an effect's name cannot be empty".into());
                }
                effect.name = n.trim().to_owned();
            }
            if let Some(on) = flag(params, "enabled")? {
                effect.enabled = on;
            }
            effect.opacity = ranged(params, "opacity", 0.0, 1.0, effect.opacity)?;
            if let Some(b) = text(params, "blend")? {
                effect.blend = MaskBlend::ALL
                    .into_iter()
                    .find(|m| m.label().eq_ignore_ascii_case(b))
                    .ok_or_else(|| format!("unknown mask blend \u{201c}{b}\u{201d}"))?;
            }
            Ok(())
        };
        let (new_mask, label, answer): (Option<Mask>, &str, Value) = match method {
            "mask" => return Ok(mask.as_ref().map_or(Value::Null, mask_summary)),
            "add_mask" => {
                if mask.is_some() {
                    return Err(format!("\u{201c}{name}\u{201d} already has a mask"));
                }
                (
                    Some(Mask::new(base.unwrap_or(MaskBase::White))),
                    "Add mask",
                    Value::Null,
                )
            }
            "remove_mask" => {
                mask.ok_or_else(no_mask)?;
                (None, "Remove mask", Value::Null)
            }
            "set_mask" => {
                let mut mask = mask.ok_or_else(no_mask)?;
                if let Some(on) = flag(params, "enabled")? {
                    mask.enabled = on;
                }
                if let Some(invert) = flag(params, "invert")? {
                    mask.invert = invert;
                }
                mask.base = base.unwrap_or(mask.base);
                (Some(mask), "Change mask", Value::Null)
            }
            "add_effect" => {
                let kind = string(params, "kind")?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let id = LayerId(ws.project.allocate_id());
                let mut effect = new_effect(id, &kind)?;
                if snake(&kind) == "picture" && param(params, "texture").is_none() {
                    return Err("missing parameter \u{201c}texture\u{201d}".into());
                }
                let (kind, params) = picture_settings(ws, &effect.kind, params)?;
                effect.kind = effect_with_settings(&kind, &params)?;
                if let MaskEffectKind::Graph { graph, .. } = &effect.kind
                    && let Some(g) = ws.project.graph(graph.graph)
                {
                    effect.name.clone_from(&g.name);
                }
                common(&mut effect)?;
                let mut mask = mask.unwrap_or_else(|| Mask::new(base.unwrap_or(MaskBase::Black)));
                mask.effects.push(effect);
                (Some(mask), "Add mask effect", json!(id.0))
            }
            "set_effect" | "remove_effect" => {
                let which =
                    param(params, "effect").ok_or("missing parameter \u{201c}effect\u{201d}")?;
                let id = self.effect_id(layer, which)?;
                let mut mask = mask.ok_or_else(no_mask)?;
                if method == "remove_effect" {
                    mask.effects.retain(|e| e.id != id);
                    (Some(mask), "Remove mask effect", Value::Null)
                } else {
                    let effect = mask.effect_mut(id).ok_or("effect vanished")?;
                    let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                    let (kind, params) = picture_settings(ws, &effect.kind, params)?;
                    effect.kind = effect_with_settings(&kind, &params)?;
                    common(effect)?;
                    (Some(mask), "Change mask effect", Value::Null)
                }
            }
            other => return Err(format!("unknown command \u{201c}{other}\u{201d}")),
        };
        let ws = self.session.ws.as_mut().ok_or("no project is open")?;
        ws.set_mask(layer, new_mask, label, false)?;
        Ok(answer)
    }

    /// Puts a picture or a text on the model as a layer of its own.
    fn add_decal(&mut self, params: &Value) -> Result<Value, String> {
        let set = self.set_index(params)?;
        let ws = self.session.ws.as_mut().ok_or("no project is open")?;
        ws.select_set(set);
        ws.update_hidden();
        let (mut file, colors) = match (text(params, "image")?, param(params, "text")) {
            (Some(named), None) => {
                if let Some(k) = TEXT_SETTINGS.iter().find(|k| param(params, k).is_some()) {
                    return Err(format!("\u{201c}{k}\u{201d} is for a \u{201c}text\u{201d}"));
                }
                match ws.image_resources().find(|r| r.name == named) {
                    Some(r) => ((r.name.clone(), r.data.to_vec()).into(), true),
                    None => {
                        let path = std::path::Path::new(named);
                        let file = crate::files::ImageFile::read(path).map_err(|e| {
                            format!("\u{201c}{named}\u{201d} is neither an imported image nor a file that can be read: {e}")
                        })?;
                        (file, true)
                    }
                }
            }
            (None, Some(_)) => {
                let spec = text_with(Default::default(), params)?;
                ((spec.title(), spec.to_svg()?).into(), false)
            }
            _ => return Err("give an \u{201c}image\u{201d} or a \u{201c}text\u{201d}".into()),
        };
        let colors = flag(params, "colors")?.unwrap_or(colors);
        match text(params, "name")? {
            Some(n) if n.trim().is_empty() => return Err("\u{201c}name\u{201d} is empty".into()),
            Some(n) => n.clone_into(&mut file.name),
            None => {}
        }
        let channels = ws.project.texture_sets[set].channels.clone();
        let mut values = cadmium_painting::ChannelValues::new();
        fill_values(params, &channels, &mut values)?;
        if colors && values.contains_key(&Channel::BaseColor) {
            return Err("\u{201c}base_color\u{201d} is for a decal without \u{201c}colors\u{201d} of its own".into());
        }
        if !colors && values.is_empty() {
            return Err(
                "nothing to paint: give base_color, roughness, metallic, height or emissive".into(),
            );
        }
        // Where: on the surface, looking along it, with its top towards "up".
        let hit = match (param(params, "ray"), param(params, "uv")) {
            (Some(ray), None) => {
                let (from, dir) = ray_of(ray)?;
                ws.pick(from, dir)
            }
            (None, Some(uv)) => texel_of(ws, set, uv)?.and_then(|at| ws.pick_uv(set, at)),
            _ => {
                return Err(
                    "give a \u{201c}ray\u{201d} or a \u{201c}uv\u{201d} to say where it goes"
                        .into(),
                );
            }
        }
        .ok_or("that is not on the model")?;
        let up = match param(params, "up") {
            None => glam::Vec3::Y,
            Some(v) => {
                let v = numbers(v, 3, "\u{201c}up\u{201d}")?;
                glam::Vec3::new(v[0], v[1], v[2])
                    .try_normalize()
                    .ok_or("\u{201c}up\u{201d} has a direction")?
            }
        };
        let width = ranged(params, "size", 0.001, 100.0, 0.25)? * ws.ground().size();
        let normal = ws.facing(hit.position, hit.normal, 0.5 * width);
        // (On a floor or a ceiling, up is away from the viewer.)
        let up = if normal.dot(up).abs() > 0.99 {
            -glam::Vec3::Z
        } else {
            up
        };
        let turn = ranged(params, "turn", -360.0, 360.0, 0.0)?;
        let up = glam::Quat::from_axis_angle(normal, turn.to_radians()) * up;
        let placement = crate::decals::on_surface(&ws.ground(), hit.position, normal, up, width);
        let image = file.clone().resource(
            cadmium_document::ResourceKind::Image,
            cadmium_document::ReadAs::Color,
        )?;
        let (w, h) = cadmium_image_io::image_size(&image.data)
            .map_err(|e| format!("\u{201c}{}\u{201d} is not a usable image: {e}", file.name))?;
        let laid = laid_with(ws, (placement, None), h as f32 / w as f32, params)?;
        Ok(json!(ws.add_decal(file, laid, values, colors)?.0))
    }

    /// Starts one command with checked parameters. Most are done at once; one that takes a job of
    /// the session's has its answer when that is over ([`Step::Job`]).
    fn begin(&mut self, method: &str, params: &Value) -> Result<Step, String> {
        fn then(
            f: impl FnOnce(&mut Commands) -> Result<Value, String> + 'static,
        ) -> Result<Step, String> {
            Ok(Step::Job(Box::new(f)))
        }
        let s = &mut *self.session;
        match method {
            "open" => {
                let path = string(params, "path")?;
                if path.trim().is_empty() {
                    return Err("\u{201c}path\u{201d} is empty".into());
                }
                let resolution = match whole(params, "resolution")? {
                    Some(r) if r.is_power_of_two() && OPEN_RESOLUTIONS.contains(&r) => Some(r),
                    Some(r) => {
                        return Err(format!(
                            "resolution must be a power of two from {} to {} (got {r})",
                            OPEN_RESOLUTIONS.start(),
                            OPEN_RESOLUTIONS.end()
                        ));
                    }
                    None => None,
                };
                let uvs = match text(params, "uvs")? {
                    None => crate::workspace::UvTiles::FoldIfTiled,
                    Some("fold") => crate::workspace::UvTiles::Fold,
                    Some("udim") => crate::workspace::UvTiles::Udim,
                    Some(other) => {
                        return Err(format!(
                            "\u{201c}uvs\u{201d} is \u{201c}fold\u{201d} or \u{201c}udim\u{201d}, not \u{201c}{other}\u{201d}"
                        ));
                    }
                };
                let fixture = path.starts_with(FIXTURE_PREFIX);
                if !fixture && !PathBuf::from(&path).exists() {
                    return Err(format!("{path} does not exist"));
                }
                // The resolution and the UV choice are this command's, not the session's from
                // now on.
                let usual = (s.settings.new_resolution, s.uv_tiles);
                s.settings.new_resolution = resolution.unwrap_or(usual.0);
                s.uv_tiles = uvs;
                s.perform(PendingAction::Open(path));
                then(move |c| {
                    (c.session.settings.new_resolution, c.session.uv_tiles) = usual;
                    c.info()
                })
            }
            "save" => {
                let ws = s.ws.as_ref().ok_or("no project is open")?;
                let path = match text(params, "path")? {
                    Some(p) if p.trim().is_empty() => {
                        return Err("\u{201c}path\u{201d} is empty".into());
                    }
                    Some(p) => {
                        let mut p = PathBuf::from(p);
                        if p.extension().is_none() {
                            p.set_extension(cadmium_project_io::FILE_EXTENSION);
                        }
                        p
                    }
                    None => ws
                        .project_path
                        .clone()
                        .ok_or("the project has no file yet: give a path")?,
                };
                s.save_to(path.clone(), None);
                then(move |_| Ok(json!(path.display().to_string())))
            }
            "replace_mesh" => {
                s.ws.as_ref().ok_or("no project is open")?;
                let path = string(params, "path")?;
                if path.trim().is_empty() {
                    return Err("\u{201c}path\u{201d} is empty".into());
                }
                // It is done, or it is not: the reason is the last error the session logged.
                let mark = s.log_mark();
                s.replace_mesh(PathBuf::from(path));
                then(move |c| {
                    let said = c.session.log_since(mark).iter().rev();
                    if let Some(e) = said.into_iter().find(|e| e.level == Level::Error) {
                        return Err(e.text.clone());
                    }
                    c.info()
                })
            }
            "set_resolution" => {
                let set = self.set_index(params)?;
                let r = match param(params, "resolution") {
                    Some(Value::Array(two)) => match two.as_slice() {
                        [w, h] => [w, h].map(|v| v.as_u64().and_then(|v| u32::try_from(v).ok())),
                        _ => [None; 2],
                    },
                    _ => {
                        [Some(
                            whole(params, "resolution")?
                                .ok_or("missing \u{201c}resolution\u{201d}")?,
                        ); 2]
                    }
                };
                let [Some(w), Some(h)] = r else {
                    return Err(
                        "\u{201c}resolution\u{201d} is a number, or a width and a height".into(),
                    );
                };
                let r = [w, h];
                if !EXPORT_SIZES[1..].contains(&w.max(h)) || !crate::workspace::shapes(r) {
                    return Err(format!(
                        "resolution must be one of 256, 512, 1024, 2048, 4096, 8192, or two powers of two of which the longer is one of these and the shorter at least 64 (got {})",
                        if w == h {
                            w.to_string()
                        } else {
                            format!("{w} \u{d7} {h}")
                        }
                    ));
                }
                let ws = self.session.ws.as_ref().ok_or("no project is open")?;
                if !ws.resolution_fits(set, r) {
                    let [w, h] = ws.texture_size(set, r);
                    return Err(format!(
                        "{} per tile is too large: the UDIM tiles together would be {w} \u{d7} {h}",
                        crate::workspace::size_text(r)
                    ));
                }
                self.session.set_resolution(set, r);
                then(|c| c.info())
            }
            "set_tile_resolution" => {
                let set = self.set_index(params)?;
                let tile = whole(params, "tile")?.ok_or("missing \u{201c}tile\u{201d}")?;
                let r = whole(params, "resolution")?.ok_or("missing \u{201c}resolution\u{201d}")?;
                let ws = self.session.ws.as_ref().ok_or("no project is open")?;
                if ws.udim_layout(set).is_none_or(|l| l.index(tile).is_none()) {
                    return Err(format!("the Texture Set has no UDIM tile {tile}"));
                }
                let full = ws.project.texture_sets[set].resolution;
                let sizes = crate::workspace::tile_sizes(full);
                if !sizes.iter().any(|s| s[0].max(s[1]) == r) {
                    return Err(format!(
                        "tile resolution (along the longer side) must be {} or a halving of it (at least {} along the shorter), got {r}",
                        full[0].max(full[1]),
                        crate::workspace::MIN_TILE_RESOLUTION
                    ));
                }
                self.session.set_tile_resolution(set, tile, r);
                then(|c| c.info())
            }
            "unwrap" | "pack_uvs" => {
                let sets = self.sets_named(params)?;
                let settings = self.unwrap_settings(&sets, params, method == "pack_uvs")?;
                self.session.unwrap(sets.clone(), settings);
                then(move |c| c.uv_layouts(&sets))
            }
            "import_mesh_maps" => {
                let set = self.set_index(params)?;
                let kind = match text(params, "map")? {
                    None => None,
                    Some(name) => Some(mesh_map_named(name)?),
                };
                let files = list(params, "files")?.ok_or("missing \u{201c}files\u{201d}")?;
                let files: Vec<std::path::PathBuf> = files
                    .iter()
                    .map(|f| {
                        f.as_str()
                            .map(Into::into)
                            .ok_or(format!("{f} is not a file"))
                    })
                    .collect::<Result<_, _>>()?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                ws.select_set(set);
                if files.is_empty() {
                    let kind = kind.ok_or("say which \u{201c}map\u{201d} is to be let go")?;
                    ws.drop_mesh_map(set, kind)?;
                    return Ok(Step::Done(self.maps_from_elsewhere(set)));
                }
                let directx = flag(params, "directx")?;
                self.session.import_mesh_maps(&files, kind, directx);
                then(move |c| Ok(c.maps_from_elsewhere(set)))
            }
            "move_islands" => {
                let set = self.set_index(params)?;
                let moves = list(params, "moves")?.ok_or("missing \u{201c}moves\u{201d}")?;
                let before = self.session.by_hand.take();
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                ws.select_set(set);
                self.session.arrange_islands(true);
                let done = move_islands(self.session, set, moves);
                if done.is_ok() {
                    self.session.apply_islands();
                }
                self.session.by_hand = before.filter(|b| !matches!(b, ByHand::Islands(_)));
                done?;
                then(move |c| c.uv_layouts(&[set]))
            }
            "restore_uvs" => {
                let sets = self.sets_named(params)?;
                self.session.restore_file_uvs(sets.clone());
                then(move |c| c.uv_layouts(&sets))
            }
            "match_density" => {
                let sets = self.sets_named(params)?;
                let aim = number(params, "texels_per_cm")?
                    .ok_or("missing \u{201c}texels_per_cm\u{201d}")?;
                let (lo, hi) = crate::uv_layout::DENSITY;
                if !(f64::from(lo)..=f64::from(hi)).contains(&aim) {
                    return Err(format!(
                        "\u{201c}texels_per_cm\u{201d} {aim} is outside [{lo}, {hi}]"
                    ));
                }
                let before = std::mem::replace(&mut self.session.settings.uv.density, aim as f32);
                self.session.match_density(sets.clone());
                self.session.settings.uv.density = before;
                then(move |c| c.uv_layouts(&sets))
            }
            "bake" => {
                s.ws.as_ref().ok_or("no project is open")?;
                let started = std::time::Instant::now();
                let objects = match list(params, "objects")? {
                    Some(names) => Some(
                        names
                            .iter()
                            .map(|n| {
                                n.as_str()
                                    .map(str::to_owned)
                                    .ok_or("object names are strings")
                            })
                            .collect::<Result<Vec<_>, _>>()?,
                    ),
                    None => None,
                };
                s.last_bake.clear();
                match flag(params, "everything")? {
                    Some(true) => s.bake_everything(objects),
                    _ => s.bake_objects(objects),
                }
                then(move |c| {
                    let s = &*c.session;
                    let ws = s.ws.as_ref().ok_or("no project is open")?;
                    let made: serde_json::Map<String, Value> = s
                        .last_bake
                        .iter()
                        .filter_map(|(id, kinds)| {
                            let set = ws.project.texture_sets.iter().find(|t| t.id == *id)?;
                            Some((set.material.clone(), json!(kinds)))
                        })
                        .collect();
                    Ok(json!({ "seconds": started.elapsed().as_secs_f64(), "maps": made }))
                })
            }
            "export_model" => {
                let ws = s.ws.as_ref().ok_or("no project is open")?;
                let (unit, size) = (ws.project.unit, f64::from(ws.model_size()));
                let path = PathBuf::from(string(params, "path")?);
                use cadmium_export::model::{MAX_SUBDIVISIONS, ModelFormat};
                let format = path
                    .extension()
                    .and_then(|e| ModelFormat::from_extension(&e.to_string_lossy()))
                    .ok_or(
                        "\u{201c}path\u{201d} ends in .glb, .gltf, .fbx, .obj, .usda or .usdz",
                    )?;
                let mut settings = s.settings.export.clone();
                let usual = crate::export::ModelSettings::default();
                settings.model = crate::export::ModelSettings {
                    format,
                    textures: flag(params, "textures")?.unwrap_or(usual.textures),
                    polygons: flag(params, "polygons")?.unwrap_or(usual.polygons),
                    subdivide: match whole(params, "subdivide")? {
                        Some(n) if n > MAX_SUBDIVISIONS => {
                            return Err(format!(
                                "\u{201c}subdivide\u{201d} {n} is outside [0, {MAX_SUBDIVISIONS}]"
                            ));
                        }
                        n => n.unwrap_or(0),
                    },
                    ..usual
                };
                // (In metres; kept as a share of the model's size.)
                if let Some(depth) = number(params, "relief")? {
                    if depth <= 0.0 {
                        return Err("\u{201c}relief\u{201d} is a depth above 0, in meters".into());
                    }
                    settings.model.relief = true;
                    settings.model.relief_depth = (depth / unit / size) as f32;
                }
                if let Some(size) = whole(params, "size")? {
                    settings.size = size;
                }
                if let Some(p) = whole(params, "padding")? {
                    settings.padding = p.min(256);
                }
                if let Some(bake) = flag(params, "bake")? {
                    settings.bake = bake;
                }
                let chosen = self.sets_listed(params)?;
                let usual = std::mem::replace(&mut self.session.settings.export, settings);
                let mut req = self.session.model_request(path);
                self.session.settings.export = usual;
                if let Some(chosen) = chosen.filter(|_| !req.sets.is_empty()) {
                    req.sets = chosen;
                }
                let mark = self.session.begin_export(req);
                then(move |c| {
                    let report = c.session.exported(mark)?;
                    let shown = |p: &PathBuf| p.display().to_string();
                    Ok(json!({
                        "model": report.model.iter().map(shown).collect::<Vec<_>>(),
                        "textures": report.files.iter().map(|f| shown(&f.path)).collect::<Vec<_>>(),
                    }))
                })
            }
            "export" => {
                s.ws.as_ref().ok_or("no project is open")?;
                let folder = string(params, "folder")?;
                if folder.trim().is_empty() {
                    // (An empty path would be the working directory.)
                    return Err("\u{201c}folder\u{201d} is empty".into());
                }
                // Everything is checked before anything is changed: a refused export leaves
                // the session's export settings as they were.
                let mut settings = s.settings.export.clone();
                let named = text(params, "preset")?;
                let file = named
                    .map(std::path::Path::new)
                    .filter(|p| crate::export::is_preset_file(p));
                if let Some(file) = file {
                    settings.add_preset(crate::export::read_preset(file)?);
                } else if let Some(p) = named {
                    if !settings.all_presets().iter().any(|x| x.name == p) {
                        return Err(format!("no export preset \u{201c}{p}\u{201d}"));
                    }
                    settings.preset = p.to_owned();
                }
                if let Some(f) = text(params, "format")? {
                    settings.format = ExportFormat::ALL
                        .into_iter()
                        .find(|x| x.extension() == f || format!("{x:?}").eq_ignore_ascii_case(f))
                        .ok_or_else(|| {
                            format!(
                                "unknown format \u{201c}{f}\u{201d} (png, tga, tiff, jpeg, exr)"
                            )
                        })?;
                }
                if let Some(q) = whole(params, "quality")? {
                    if !(1..=100).contains(&q) {
                        return Err(format!("\u{201c}quality\u{201d} is from 1 to 100, not {q}"));
                    }
                    settings.quality = q as u8;
                }
                if let Some(c) = color_space(params, "color_space")? {
                    settings.color_space = c;
                }
                if let Some(size) = whole(params, "size")? {
                    settings.size = size;
                }
                if let Some(p) = whole(params, "padding")? {
                    settings.padding = p.min(256);
                }
                if let Some(bake) = flag(params, "bake")? {
                    settings.bake = bake;
                }
                if let Some(layered) = flag(params, "layered")? {
                    settings.layered = layered;
                }
                settings.plugins = plugins::exporters(s, params)?;
                let chosen = self.sets_listed(params)?;
                // What a command asks for is for that export only: the next one without a
                // size is at the Texture Sets' own again, not at the last one's (as an
                // `open` with a resolution does not change what later ones start at).
                let usual = std::mem::replace(&mut self.session.settings.export, settings);
                let mut req = self.session.export_request(PathBuf::from(folder));
                self.session.settings.export = usual;
                if let Some(chosen) = chosen {
                    req.sets = chosen;
                }
                let mark = self.session.begin_export(req);
                then(move |c| {
                    let report = c.session.exported(mark)?;
                    Ok(json!({
                        "manifest": report.manifest.as_ref().map(|p| p.display().to_string()),
                        "files": report.files.iter().map(|f| json!({
                            "texture_set": f.texture_set,
                            "path": f.path.display().to_string(),
                            "width": f.width,
                            "height": f.height,
                            "bits": f.bits,
                            "components": f.components,
                        })).collect::<Vec<_>>(),
                    }))
                })
            }
            "render" => self.render(params),
            "load_plugin" | "unload_plugin" | "plugins" | "run_plugin_action" | "plugin_rows"
            | "set_plugin_row" | "use_plugin_tool" | "import_with_plugin" => {
                plugins::begin(self.session, method, params)
            }
            _ => self.dispatch(method, params).map(Step::Done),
        }
    }

    fn dispatch(&mut self, method: &str, params: &Value) -> Result<Value, String> {
        let s = &mut *self.session;
        match method {
            "paint" => self.paint(params),
            "mask" | "add_mask" | "set_mask" | "remove_mask" | "add_effect" | "set_effect"
            | "remove_effect" => self.mask_command(method, params),
            "version" => Ok(json!({
                "cadmium": env!("CARGO_PKG_VERSION"),
                "protocol": PROTOCOL,
                "gpu": s.gpu_label,
            })),
            "help" => Ok(COMMANDS
                .iter()
                .map(|(name, doc)| json!({ "command": name, "params": doc }))
                .collect()),
            "info" => self.info(),
            "uv_layout" => {
                let sets = self.sets_named(params)?;
                self.uv_layouts(&sets)
            }
            "presets" => presets(self.session, params),
            "mark_seams" => {
                s.ws.as_ref().ok_or("no project is open")?;
                let set = self.set_index(params)?;
                let before = self.session.by_hand.take();
                self.session.mark_seams(true);
                let done = mark_seams(self.session, set, params);
                self.session.by_hand = before;
                done?;
                Ok(json!({ "marked": self.session.seam_count() }))
            }
            "set_model_size" => {
                let ws = s.ws.as_ref().ok_or("no project is open")?;
                let (now, unit) = (ws.real_size(), ws.project.unit);
                let mut given = Vec::new();
                for (k, name) in ["width", "height", "depth", "unit"].into_iter().enumerate() {
                    match number(params, name)? {
                        Some(v) if v <= 0.0 => {
                            return Err(format!("\u{201c}{name}\u{201d} is a length above 0"));
                        }
                        Some(v) => given.push((k, v)),
                        None => {}
                    }
                }
                let &[(k, v)] = given.as_slice() else {
                    return Err("give one of \u{201c}width\u{201d}, \u{201c}height\u{201d}, \u{201c}depth\u{201d} and \u{201c}unit\u{201d}".into());
                };
                let unit = match now.get(k) {
                    None => v,
                    Some(size) if *size > 0.0 => unit * v / size,
                    Some(_) => return Err("the model is flat that way".into()),
                };
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                ws.set_unit(unit)?;
                self.info()
            }
            "set_bake" => {
                let set = self.set_index(params)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                ws.select_set(set);
                let settings = bake_settings(&ws.project.texture_sets[set].bake, params)?;
                settings.validate()?;
                self.session.edit_bake(true, |b| *b = settings);
                let ws = self.session.ws.as_ref().ok_or("no project is open")?;
                serde_json::to_value(&ws.project.texture_sets[set].bake).map_err(|e| e.to_string())
            }
            "smart_materials" => Ok(crate::library::smart_materials()
                .iter()
                .map(|m| json!(m.name))
                .collect()),
            "brushes" => {
                let mine = &s.settings.brush_presets;
                let mut groups = serde_json::Map::new();
                for b in crate::brush_library::all(mine) {
                    let Some(p) = b.get(mine) else { continue };
                    let group = if p.group.is_empty() {
                        crate::brush_library::MINE
                    } else {
                        &p.group
                    };
                    if let Value::Array(list) =
                        groups.entry(group.to_owned()).or_insert_with(|| json!([]))
                    {
                        list.push(json!(p.name));
                    }
                }
                Ok(Value::Object(groups))
            }
            "library" => {
                let mine = &s.settings.library;
                let all =
                    crate::shelf::Shelf::default().shown(&crate::user_library::entries(mine), "");
                Ok(Value::Object(
                    all.into_iter()
                        .map(|(group, list)| {
                            let names = list
                                .into_iter()
                                .filter_map(|e| Some(crate::user_library::about(e, mine)?.0));
                            (group, names.map(Value::from).collect())
                        })
                        .collect(),
                ))
            }
            "save_material" => {
                let path = string(params, "path")?;
                let layer = self.layer(params)?;
                let given =
                    |key| Ok::<_, String>(text(params, key)?.unwrap_or("").trim().to_owned());
                let mut card = cadmium_document::MaterialCard {
                    name: given("name")?,
                    group: given("group")?,
                    tags: given("tags")?,
                    mask: flag(params, "mask")?.unwrap_or(false),
                };
                if card.name.is_empty() {
                    let ws = self.session.ws.as_ref().ok_or("no project is open")?;
                    let found = ws.project.texture_sets[ws.active_set].layer(layer);
                    card.name = found.map_or(String::new(), |l| l.props.name.clone());
                }
                let t = self.session.travelling(layer, card)?;
                t.save(std::path::Path::new(&path))?;
                Ok(Value::Null)
            }
            "load_material" => {
                let path = string(params, "path")?;
                let t = crate::user_library::Travelling::load(std::path::Path::new(&path))?;
                if t.card.mask && param(params, "layer").is_none() {
                    return Err(
                        "the file holds a mask: say which \u{201c}layer\u{201d} gets it".into(),
                    );
                }
                if param(params, "layer").is_some() {
                    let layer = self.layer(params)?;
                    let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                    ws.active_layer = Some(layer);
                } else {
                    let set = self.set_index(params)?;
                    let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                    ws.select_set(set);
                }
                Ok(json!(self.session.insert_travelling(&t)?.0))
            }
            "smart_masks" => Ok(crate::library::smart_masks()
                .iter()
                .map(|m| json!(m.name))
                .collect()),
            "insert_smart_material" => {
                let name = string(params, "name")?;
                let set = self.set_index(params)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                ws.select_set(set);
                let now = crate::names::current(&name);
                let m = crate::library::smart_materials()
                    .into_iter()
                    .find(|m| m.name.eq_ignore_ascii_case(now))
                    .ok_or_else(|| format!("no smart material \u{201c}{name}\u{201d}"))?;
                let layer = m.build(&mut ws.project);
                let id = layer.id.0;
                ws.insert_layer(&format!("Insert {}", m.name), layer)?;
                Ok(json!(id))
            }
            "apply_smart_mask" => {
                let name = string(params, "name")?;
                let layer = self.layer(params)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let m = crate::library::smart_masks()
                    .into_iter()
                    .find(|m| m.name.eq_ignore_ascii_case(&name))
                    .ok_or_else(|| format!("no smart mask \u{201c}{name}\u{201d}"))?;
                let mask = (m.build)(&mut ws.project);
                ws.set_mask(layer, Some(mask), &format!("Smart mask {}", m.name), false)?;
                Ok(Value::Null)
            }
            "add_layer" => {
                let set = self.set_index(params)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                ws.select_set(set);
                let kind = text(params, "kind")?.unwrap_or("paint");
                let name = text(params, "name")?;
                let filter = text(params, "filter")?;
                if kind == "graph" {
                    return graphs::add_layer(ws, params);
                }
                if param(params, "graph").is_some() {
                    return Err(format!(
                        "\u{201c}graph\u{201d} is for graph layers, not a {kind} layer"
                    ));
                }
                if filter.is_some() && kind != "filter" {
                    return Err(format!(
                        "\u{201c}filter\u{201d} is for filter layers, not a {kind} layer"
                    ));
                }
                let kind = match kind {
                    "paint" => NewLayer::Paint,
                    "fill" => NewLayer::Fill,
                    "group" => NewLayer::Group,
                    "filter" => NewLayer::Filter(filter_kind(filter.unwrap_or("blur"))?),
                    other => {
                        return Err(format!(
                            "unknown layer kind \u{201c}{other}\u{201d} (paint, fill, group, filter, graph)"
                        ));
                    }
                };
                // One undo step, name and all (a blank name keeps the usual one).
                let id = ws.add_new_layer(kind, name)?;
                Ok(json!(id.0))
            }
            "set_layer" => {
                let layer = self.layer(params)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let set = &ws.project.texture_sets[ws.active_set];
                let set_id = set.id;
                let current = set.layer(layer).ok_or("layer vanished")?;
                let mut props: LayerProps = current.props.clone();
                if let Some(name) = text(params, "name")? {
                    if name.trim().is_empty() {
                        return Err("a layer's name cannot be empty".into());
                    }
                    props.name = name.trim().to_owned();
                }
                let opacity = number(params, "opacity")?.map(|o| (o as f32).clamp(0.0, 1.0));
                let visible = flag(params, "visible")?;
                let blend = text(params, "blend")?;
                let group = current.is_group();
                let modes = cadmium_document::BlendMode::choices(group);
                let mode = |b: &str| {
                    let mut modes = modes.iter().copied();
                    modes
                        .find(|m| m.label_for(group).eq_ignore_ascii_case(b))
                        .ok_or_else(|| format!("unknown blend mode \u{201c}{b}\u{201d}"))
                };
                if let Some(name) = text(params, "channel")? {
                    let channel = channel_named(name)?;
                    let mut mix = props.channels.get(&channel).copied().unwrap_or_default();
                    mix.opacity = opacity.unwrap_or(mix.opacity);
                    mix.visible = visible.unwrap_or(mix.visible);
                    mix.blend = match blend {
                        None => mix.blend,
                        Some(b) if b.eq_ignore_ascii_case("layer") => None,
                        Some(b) => Some(mode(b)?),
                    };
                    crate::layer_ops::set_channel_mix(&mut props, channel, mix);
                } else {
                    props.opacity = opacity.unwrap_or(props.opacity);
                    props.visible = visible.unwrap_or(props.visible);
                    if let Some(b) = blend {
                        props.blend = mode(b)?;
                    }
                }
                if let Some(lock) = flag(params, "locked")? {
                    props.locked = lock;
                }
                if let Some(c) = text(params, "color")? {
                    props.color = if c.eq_ignore_ascii_case("none") {
                        None
                    } else {
                        let all = cadmium_document::LabelColor::ALL;
                        let known = || all.map(|c| c.label().to_lowercase()).join(", ");
                        let now = crate::names::current(c);
                        let found = all
                            .into_iter()
                            .find(|l| l.label().eq_ignore_ascii_case(now));
                        Some(found.ok_or_else(|| {
                            format!("unknown color \u{201c}{c}\u{201d} ({}, none)", known())
                        })?)
                    };
                }
                ws.execute(
                    "Change layer",
                    Command::SetLayerProps {
                        set: set_id,
                        layer,
                        props,
                    },
                )?;
                Ok(Value::Null)
            }
            "limit_layer" => {
                let layer = self.layer(params)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let (here, tiles_here) = ws.parts_of_set(ws.active_set);
                let objects = |key: &str| -> Result<Vec<String>, String> {
                    let mut out = Vec::new();
                    for name in list(params, key)?.into_iter().flatten() {
                        let name = name.as_str();
                        let name = name
                            .ok_or_else(|| format!("\u{201c}{key}\u{201d} is a list of names"))?;
                        let named = here.iter().map(|&o| &ws.scene.objects[o]);
                        let before = out.len();
                        out.extend(
                            named
                                .filter(|o| o.path == name || o.name == name)
                                .map(|o| o.path.clone()),
                        );
                        if out.len() == before {
                            return Err(format!(
                                "this Texture Set has no object \u{201c}{name}\u{201d}"
                            ));
                        }
                    }
                    Ok(out)
                };
                let tiles = |key: &str| -> Result<Vec<u32>, String> {
                    let mut out = Vec::new();
                    for tile in list(params, key)?.into_iter().flatten() {
                        let found = tile.as_u64().and_then(|t| u32::try_from(t).ok());
                        let found = found.filter(|t| tiles_here.contains(t));
                        out.push(
                            found.ok_or_else(|| format!("this Texture Set has no tile {tile}"))?,
                        );
                    }
                    Ok(out)
                };
                let (only, except) = (objects("only")?, objects("except")?);
                let (on, off) = (tiles("tiles")?, tiles("except_tiles")?);
                let within = !only.is_empty() || !on.is_empty();
                if within && (!except.is_empty() || !off.is_empty()) {
                    return Err(
                        "name the parts a layer is on, or those it is left off, not both".into(),
                    );
                }
                let parts = cadmium_document::LayerParts {
                    only: within,
                    objects: only.into_iter().chain(except).collect(),
                    tiles: on.into_iter().chain(off).collect(),
                };
                ws.set_layer_parts(layer, Some(parts))?;
                Ok(Value::Null)
            }
            "tile_layer" => {
                let layer = self.layer(params)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let mut tiled = TiledMaterial::default();
                if let Some(size) = whole(params, "size")? {
                    tiled.size = size;
                    tiled.validate()?;
                }
                let on = flag(params, "tiled")?.unwrap_or(true);
                ws.set_layer_tiled(layer, on.then_some(tiled))?;
                Ok(Value::Null)
            }
            "copy_layers" => {
                let layers = self.layers(params)?;
                let linked = flag(params, "linked")?.unwrap_or(false);
                let to = match param(params, "to") {
                    None => None,
                    Some(to) => Some(self.set_index(&json!({ "set": to }))?),
                };
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let from = ws.project.texture_sets[ws.active_set].id;
                let clip = ws.copy_layers(&layers)?;
                match to {
                    Some(to) if to != ws.active_set => ws.select_set(to),
                    _ => ws.active_layer = ws.outermost(&layers).last().copied(),
                }
                let ids = if linked {
                    ws.link_layers(from, &layers)?
                } else {
                    ws.paste_layers(&clip)?.0
                };
                Ok(ids.iter().map(|id| json!(id.0)).collect())
            }
            "unlink_layer" => {
                let layer = self.layer(params)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                ws.unlink(layer)?;
                Ok(Value::Null)
            }
            "group_layers" => {
                let layers = self.layers(params)?;
                let name = text(params, "name")?.map(str::trim);
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let id = ws.group_layers(&layers)?;
                if let Some(name) = name.filter(|n| !n.is_empty()) {
                    ws.rename_layer(id, name)?;
                }
                Ok(json!(id.0))
            }
            "move_layer" => {
                let layer = self.layer(params)?;
                let ways = ["into", "above", "below", "top"];
                let given: Vec<&str> = ways
                    .into_iter()
                    .filter(|k| param(params, k).is_some())
                    .collect();
                let [way] = given.as_slice() else {
                    return Err("say where to: one of \u{201c}into\u{201d}, \u{201c}above\u{201d}, \u{201c}below\u{201d} and \u{201c}top\u{201d}".into());
                };
                let to = if *way == "top" {
                    None
                } else {
                    Some(self.layer_named(params, way)?)
                };
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let set = &ws.project.texture_sets[ws.active_set];
                let (parent, index) = match (to, *way) {
                    (Some(to), "into") => {
                        let inside = set
                            .children(Some(to))
                            .ok_or("\u{201c}into\u{201d} is not a group")?;
                        (Some(to), inside.len())
                    }
                    (Some(to), way) => {
                        let (parent, index) = set.locate(to).ok_or("layer vanished")?;
                        (parent, index + usize::from(way == "above"))
                    }
                    (None, _) => (None, set.layers.len()),
                };
                ws.move_layers(&[layer], parent, index)?;
                Ok(Value::Null)
            }
            "flatten" => {
                let layers = self.layers(params)?;
                Ok(json!(self.session.flatten(&layers)?.0))
            }
            "export_layers" => {
                let layers = self.layers(params)?;
                let folder = string(params, "folder")?;
                let files = self
                    .session
                    .export_layers(&layers, std::path::Path::new(&folder))?;
                Ok(files
                    .iter()
                    .map(|f| json!(f.display().to_string()))
                    .collect())
            }
            "import_material" => {
                let set = self.set_index(params)?;
                let paths =
                    list(params, "files")?.ok_or("missing parameter \u{201c}files\u{201d}")?;
                let mut files = Vec::new();
                for p in paths {
                    let path = p
                        .as_str()
                        .ok_or("\u{201c}files\u{201d} is a list of image files")?;
                    files.push(crate::files::ImageFile::read(std::path::Path::new(path))?);
                }
                let mut placement = crate::pictures::first_placement();
                if let Some(given) = param(params, "placement") {
                    placement = placement_with(placement, given)?;
                }
                let name = text(params, "name")?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                ws.select_set(set);
                let m = ws.add_material_of(files, name, placement)?;
                Ok(json!({
                    "layer": m.layer.0,
                    "name": m.name,
                    "channels": m.channels.iter().map(|c| c.display_name()).collect::<Vec<_>>(),
                    "left_out": m.unknown,
                }))
            }
            "hide" | "show" => {
                let only = flag(params, "only")?.unwrap_or(false);
                let parts = self.named_parts(params)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                match (method, parts.is_empty()) {
                    ("hide", true) => {
                        return Err(
                            "name \u{201c}sets\u{201d} or \u{201c}objects\u{201d} to hide".into(),
                        );
                    }
                    ("hide", false) => ws.set_hidden(&parts, true)?,
                    (_, true) if only => {
                        return Err(
                            "name \u{201c}sets\u{201d} or \u{201c}objects\u{201d} to show".into(),
                        );
                    }
                    (_, true) => ws.show_all()?,
                    (_, false) if only => ws.show_only(&parts)?,
                    (_, false) => ws.set_hidden(&parts, false)?,
                };
                Ok(Value::Null)
            }
            "add_camera" => {
                let point = |key: &str| {
                    let p = param(params, key)
                        .ok_or(format!("missing parameter \u{201c}{key}\u{201d}"))?;
                    let p = numbers(p, 3, &format!("the camera's \u{201c}{key}\u{201d}"))?;
                    Ok::<_, String>(glam::Vec3::new(p[0], p[1], p[2]))
                };
                let (eye, target) = (point("eye")?, point("target")?);
                let back = eye - target;
                if back.length() < 1e-6 {
                    return Err("the camera's \u{201c}eye\u{201d} and \u{201c}target\u{201d} are the same point".into());
                }
                let fov = number(params, "fov")?.unwrap_or(40.0);
                if !(5.0..=110.0).contains(&fov) {
                    return Err(format!(
                        "\u{201c}fov\u{201d} is 5 to 110 degrees, not {fov}"
                    ));
                }
                let height = number(params, "height")?.map(|h| h as f32);
                if height.is_some_and(|h| h <= 0.0) {
                    return Err("\u{201c}height\u{201d} must be more than 0".into());
                }
                let name = text(params, "name")?.unwrap_or("Camera").trim().to_owned();
                let fov_y = (fov as f32).to_radians();
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let camera = cadmium_document::SavedCamera {
                    name: ws.project.view.free_name(&name),
                    target: target.to_array(),
                    distance: height.map_or(back.length(), |h| h / 2.0 / (fov_y / 2.0).tan()),
                    yaw: back.x.atan2(back.z),
                    pitch: (back.y / back.length()).clamp(-1.0, 1.0).asin(),
                    fov_y,
                    ortho: height.is_some(),
                };
                let name = camera.name.clone();
                ws.edit_view("Save camera", |v| v.cameras.push(camera))?;
                Ok(json!(name))
            }
            "delete_camera" => {
                let name = string(params, "name")?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let at = ws.project.view.cameras.iter().position(|c| c.name == name);
                let at =
                    at.ok_or_else(|| format!("the project has no camera \u{201c}{name}\u{201d}"))?;
                ws.edit_view("Delete camera", |v| {
                    v.cameras.remove(at);
                })?;
                Ok(Value::Null)
            }
            "add_channel" => {
                let set = self.set_index(params)?;
                let color = match text(params, "kind")? {
                    None | Some("value") => false,
                    Some("color" | "colour") => true,
                    Some(k) => return Err(format!("a channel is of a value or a color, not {k}")),
                };
                let name = text(params, "name")?.unwrap_or("");
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                Ok(json!(ws.add_channel(set, name, color)?.key()))
            }
            "name_channel" | "remove_channel" => {
                let channel = channel_named(&string(params, "channel")?)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                match method {
                    "remove_channel" => ws.remove_channel(channel)?,
                    _ => ws.name_channel(channel, text(params, "name")?.unwrap_or(""))?,
                }
                Ok(Value::Null)
            }
            "set_channels" => {
                let set = self.set_index(params)?;
                let names = list(params, "channels")?
                    .ok_or("missing parameter \u{201c}channels\u{201d}")?;
                let mut wanted = Vec::new();
                for n in names {
                    wanted.push(channel_named(n.as_str().ok_or("channel names are text")?)?);
                }
                let channels: Vec<Channel> = Channel::ALL
                    .into_iter()
                    .filter(|c| wanted.contains(c))
                    .collect();
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let set = ws.project.texture_sets[set].id;
                ws.execute("Change channels", Command::SetChannels { set, channels })?;
                Ok(Value::Null)
            }
            "set_view" => self.set_view(params),
            "set_surface" => {
                let set = self.set_index(params)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let before = &ws.project.texture_sets[set];
                let start = match flag(params, "reset")? {
                    Some(true) => cadmium_material::SurfaceSettings::default(),
                    _ => before.surface,
                };
                let mut value = serde_json::to_value(start).map_err(|e| e.to_string())?;
                for (key, v) in params.as_object().into_iter().flatten() {
                    if !matches!(key.as_str(), "set" | "reset") && !v.is_null() {
                        value[key] = v.clone();
                    }
                }
                let surface: cadmium_material::SurfaceSettings =
                    serde_json::from_value(value).map_err(|e| format!("bad setting: {e}"))?;
                if surface != before.surface {
                    let set = before.id;
                    ws.execute("Change surface", Command::SetSurface { set, surface })?;
                }
                serde_json::to_value(surface).map_err(|e| e.to_string())
            }
            "fonts" => {
                let fonts = cadmium_image_io::vector::font_families();
                Ok(Value::Object(
                    fonts
                        .iter()
                        .map(|(name, styles)| {
                            let styles: Vec<String> = styles.iter().map(|s| s.label()).collect();
                            (name.clone(), json!(styles))
                        })
                        .collect(),
                ))
            }
            "add_decal" => self.add_decal(params),
            "set_text" => {
                let layer = self.layer(params)?;
                let path = whole(params, "path")?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let place = match path {
                    None => crate::decals::TextIn::Layer(layer),
                    Some(k) => {
                        (ws.active_layer, ws.active_effect) = (Some(layer), None);
                        crate::decals::TextIn::Path(k as usize)
                    }
                };
                let spec = match place {
                    crate::decals::TextIn::Layer(l) => ws.layer_text(l),
                    crate::decals::TextIn::Path(k) => ws.path_text(k),
                };
                let (_, spec) = spec.ok_or(if path.is_some() {
                    "that path has no text along it"
                } else {
                    "the layer has no text (with \u{201c}path\u{201d}: the text along one of its paths)"
                })?;
                let spec = text_with(spec, params)?;
                // (Each command is a step of its own.)
                ws.seal();
                ws.set_text(place, &spec)?;
                ws.seal();
                Ok(Value::Null)
            }
            "set_fill" => {
                let layer = self.layer(params)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let set = &ws.project.texture_sets[ws.active_set];
                let set_id = set.id;
                let LayerContent::Fill { values, textures } =
                    &set.layer(layer).ok_or("layer vanished")?.content
                else {
                    return Err("not a fill layer".into());
                };
                let mut values = values.clone();
                let mut textures = textures.as_deref().cloned().unwrap_or_else(|| {
                    cadmium_document::FillTextures {
                        placement: crate::pictures::first_placement(),
                        ..Default::default()
                    }
                });
                let channels = set.channels.clone();
                let has = |channel: Channel| has_channel(&channels, channel);
                // Channels the fill no longer gives a value (the layers below show there).
                if let Some(names) = list(params, "clear")? {
                    for name in names {
                        let name = name
                            .as_str()
                            .ok_or_else(|| format!("channel names are text, not {name}"))?;
                        let channel = channel_named(name)?;
                        values.remove(&channel);
                        textures.channels.remove(&channel);
                    }
                }
                fill_values(params, &channels, &mut values)?;
                // Pictures: a channel's, or none again.
                if let Some(given) = param(params, "textures") {
                    let given = given
                        .as_object()
                        .ok_or("\u{201c}textures\u{201d} is an object: a picture by channel")?;
                    for (name, value) in given {
                        let channel = channel_named(name)?;
                        has(channel)?;
                        if value.is_null() {
                            textures.channels.remove(&channel);
                        } else {
                            let t = surface_texture(ws, Some(channel), value)?;
                            textures.channels.insert(channel, t);
                        }
                    }
                }
                // A graph that gives channels, or none again.
                graphs::fill_settings(ws, &mut textures, params)?;
                // The picture that cuts the layer out, or none again.
                if let Some(given) = params.get("shape") {
                    textures.shape = if given.is_null() {
                        None
                    } else {
                        let mut t = surface_texture(ws, None, given)?;
                        if matches!(t.source, TextureSource::Image(_))
                            && param(given, "component").is_none()
                        {
                            t.component = cadmium_painting::Component::Alpha;
                        }
                        Some(t)
                    };
                }
                if param(params, "placement").is_some() || param(params, "warp").is_some() {
                    if textures.is_empty() {
                        return Err(
                            "\u{201c}placement\u{201d} and \u{201c}warp\u{201d} are for the fill\u{2019}s \u{201c}textures\u{201d}, its \u{201c}graph\u{201d} and its \u{201c}shape\u{201d}, and it has none".into()
                        );
                    }
                    let height = ws.proportion(crate::decals::main_picture(&textures));
                    let before = (textures.placement, textures.warp.take());
                    (textures.placement, textures.warp) = laid_with(ws, before, height, params)?;
                }
                let textures = (!textures.is_empty()).then(|| Box::new(textures));
                ws.execute(
                    "Fill values",
                    Command::SetLayerContent {
                        set: set_id,
                        layer,
                        content: LayerContent::Fill { values, textures },
                    },
                )?;
                Ok(Value::Null)
            }
            "graphs" => {
                let ws = self.session.ws.as_ref().ok_or("no project is open")?;
                Ok(graphs::graphs(ws))
            }
            "node_kinds" => Ok(graphs::node_kinds()),
            "get_graph" => {
                let ws = self.session.ws.as_ref().ok_or("no project is open")?;
                graphs::get_graph(ws, params)
            }
            "set_graph" | "set_node" | "remove_graph" => {
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                match method {
                    "set_graph" => graphs::set_graph(ws, params),
                    "set_node" => graphs::set_node(ws, params),
                    _ => graphs::remove_graph(ws, params),
                }
            }
            "set_filter" => {
                let layer = self.layer(params)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let set = &ws.project.texture_sets[ws.active_set];
                let LayerContent::Filter { filter } =
                    &set.layer(layer).ok_or("layer vanished")?.content
                else {
                    return Err("not a filter layer".into());
                };
                let mut filter = filter.clone();
                if let Some(name) = text(params, "kind")? {
                    let kind = filter_kind(name)?;
                    if std::mem::discriminant(&kind) != std::mem::discriminant(&filter.kind) {
                        filter.kind = kind;
                    }
                }
                if let Some(names) = list(params, "channels")? {
                    filter.channels = names
                        .iter()
                        .map(|c| match c.as_str() {
                            Some(name) => channel_named(name),
                            None => Err(format!("channel names are text, not {c}")),
                        })
                        .collect::<Result<_, _>>()?;
                }
                // A setting of another kind of filter would otherwise be ignored silently.
                let takes = filter_settings(&filter.kind);
                if let Some(stray) = FILTER_SETTINGS
                    .iter()
                    .find(|&&k| param(params, k).is_some() && !takes.contains(&k))
                {
                    return Err(format!(
                        "a {} filter has no setting \u{201c}{stray}\u{201d} (it takes: {})",
                        filter.kind.label().to_lowercase(),
                        takes.join(", ")
                    ));
                }
                let get = |key: &str, value: &mut f32| -> Result<(), String> {
                    if let Some(v) = number(params, key)? {
                        *value = v as f32;
                    }
                    Ok(())
                };
                match &mut filter.kind {
                    FilterKind::Blur { radius } | FilterKind::HighPass { radius } => {
                        get("radius", radius)?;
                    }
                    FilterKind::Sharpen { radius, amount } => {
                        get("radius", radius)?;
                        get("amount", amount)?;
                    }
                    FilterKind::Levels { low, high, gamma } => {
                        get("low", low)?;
                        get("high", high)?;
                        get("gamma", gamma)?;
                    }
                    FilterKind::ColorCorrection {
                        hue,
                        saturation,
                        brightness,
                        contrast,
                    } => {
                        get("hue", hue)?;
                        get("saturation", saturation)?;
                        get("brightness", brightness)?;
                        get("contrast", contrast)?;
                    }
                    FilterKind::Emboss {
                        radius,
                        angle,
                        strength,
                    } => {
                        get("radius", radius)?;
                        get("angle", angle)?;
                        get("strength", strength)?;
                    }
                    FilterKind::Bevel { width, threshold } => {
                        get("width", width)?;
                        get("radius", width)?;
                        get("threshold", threshold)?;
                    }
                    FilterKind::HeightToNormal { strength } => {
                        get("strength", strength)?;
                    }
                    FilterKind::NormalToHeight { strength, radius } => {
                        get("strength", strength)?;
                        get("radius", radius)?;
                    }
                    FilterKind::GradientMap { stops, count } => {
                        // stops: [[position, "#rrggbb"], ...]
                        if let Some(list) = list(params, "stops")? {
                            if !(2..=cadmium_document::MAX_GRADIENT_STOPS).contains(&list.len()) {
                                return Err(format!(
                                    "a gradient map has 2 to {} stops",
                                    cadmium_document::MAX_GRADIENT_STOPS
                                ));
                            }
                            for (i, stop) in list.iter().enumerate() {
                                let pos = stop.get(0).and_then(Value::as_f64);
                                let hex = stop.get(1).and_then(Value::as_str);
                                let (Some(pos), Some(hex)) = (pos, hex) else {
                                    return Err("a stop is [position, \"#rrggbb\"]".into());
                                };
                                let [r, g, b] = crate::colors::parse_hex(hex).ok_or_else(|| {
                                    format!("bad color \u{201c}{hex}\u{201d} (use #rrggbb)")
                                })?;
                                stops[i] = [pos as f32, r, g, b];
                            }
                            *count = list.len() as u32;
                        }
                    }
                }
                // A kind for other channels (bevel: height; gradient: colour) ticks those.
                if !filter.channels.iter().any(|&c| filter.kind.supports(c)) {
                    let set = &ws.project.texture_sets[ws.active_set];
                    let kind = filter.kind;
                    filter
                        .channels
                        .extend(set.channels.iter().filter(|&&c| kind.supports(c)));
                }
                ws.set_filter(layer, filter, false)?;
                Ok(Value::Null)
            }
            "add_anchor" => {
                let layer = self.layer(params)?;
                let target = self.layer_named(params, "target")?;
                let channel = match text(params, "channel")? {
                    Some(name) => channel_named(name)?,
                    None => Channel::Height,
                };
                let stack = flag(params, "stack")?.unwrap_or(false);
                let opacity = number(params, "opacity")?;
                let blend = match text(params, "blend")? {
                    Some(b) => Some(
                        cadmium_document::MaskBlend::ALL
                            .into_iter()
                            .find(|m| m.label().eq_ignore_ascii_case(b))
                            .ok_or_else(|| format!("unknown mask blend \u{201c}{b}\u{201d}"))?,
                    ),
                    None => None,
                };
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                let set = &ws.project.texture_sets[ws.active_set];
                let owner = set.layer(layer).ok_or("layer vanished")?;
                if stack && !set.stack_anchor_valid(layer, target) {
                    return Err("a stack anchor must read a layer below the masked one".into());
                }
                if !stack
                    && !matches!(
                        set.layer(target).map(|l| &l.content),
                        Some(LayerContent::Paint { .. })
                    )
                {
                    return Err("an anchor reads a paint layer (or set stack: true)".into());
                }
                let mut mask = owner
                    .mask
                    .clone()
                    .unwrap_or_else(|| cadmium_document::Mask::new(MaskBase::Black));
                let id = LayerId(ws.project.allocate_id());
                let mut effect = if stack {
                    MaskEffect::stack_anchor(id, target, channel)
                } else {
                    MaskEffect::anchor(id, target, channel)
                };
                if let Some(o) = opacity {
                    effect.opacity = (o as f32).clamp(0.0, 1.0);
                }
                if let Some(b) = blend {
                    effect.blend = b;
                }
                mask.effects.push(effect);
                ws.set_mask(layer, Some(mask), "Add anchor", false)?;
                Ok(json!(id.0))
            }
            "delete_layer" => {
                let layer = self.layer(params)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                ws.delete_layers(&[layer])?;
                Ok(Value::Null)
            }
            "undo" | "redo" => {
                s.undo(method == "redo");
                Ok(Value::Null)
            }
            "quick_mask" => {
                let action = string(params, "action")?;
                let ws = s.ws.as_mut().ok_or("no project is open")?;
                let before = (ws.active_layer, ws.active_effect);
                match action.as_str() {
                    "edit" => {
                        ws.begin_quick_mask()?;
                        // Scripts name the layer they paint: nothing stays selected for them.
                        (ws.active_layer, ws.active_effect) = before;
                    }
                    "invert" => ws.invert_quick_mask()?,
                    "clear" => ws.clear_quick_mask()?,
                    other => {
                        return Err(format!(
                            "\u{201c}action\u{201d} is edit, invert or clear, not \u{201c}{other}\u{201d}"
                        ));
                    }
                }
                Ok(json!(ws.quick_mask_active(ws.active_set)))
            }
            "skew_map" => {
                let action = string(params, "action")?;
                let set = self.set_index(params)?;
                let ws = self.session.ws.as_mut().ok_or("no project is open")?;
                ws.select_set(set);
                let before = (ws.active_layer, ws.active_effect);
                match action.as_str() {
                    "edit" => {
                        ws.begin_skew()?;
                        // Scripts name the layer they paint: nothing stays selected for them.
                        (ws.active_layer, ws.active_effect) = before;
                    }
                    "clear" => ws.clear_skew()?,
                    other => {
                        return Err(format!(
                            "\u{201c}action\u{201d} is edit or clear, not \u{201c}{other}\u{201d}"
                        ));
                    }
                }
                Ok(json!(ws.skew_fingerprint(set) != 0))
            }
            "export_presets" => Ok(s
                .settings
                .export
                .all_presets()
                .iter()
                .map(|p| json!(p.name))
                .collect()),
            "files" => {
                s.ws.as_ref().ok_or("no project is open")?;
                Ok(files_value(s))
            }
            "update_files" => {
                let mut wanted: Option<Vec<&str>> = match list(params, "names")? {
                    None => None,
                    Some(names) => Some(
                        names
                            .iter()
                            .map(|n| n.as_str().ok_or("\u{201c}names\u{201d} is a list of names"))
                            .collect::<Result<_, _>>()?,
                    ),
                };
                let files = s.look_at_files_now().to_vec();
                let mut ids = Vec::new();
                for f in &files {
                    let crate::files::FileUse::Image(id) = f.is else {
                        continue;
                    };
                    let named = wanted.as_mut().is_none_or(|w| {
                        let before = w.len();
                        w.retain(|n| *n != f.name);
                        w.len() < before
                    });
                    if named && f.state == Some(crate::files::FileState::Changed) {
                        ids.push(id);
                    }
                }
                if let Some(n) = wanted.and_then(|w| w.first().copied()) {
                    return Err(format!(
                        "no image \u{201c}{n}\u{201d} of the project is from a file"
                    ));
                }
                let ws = s.ws.as_mut().ok_or("no project is open")?;
                let became = ws.update_images(&ids)?;
                s.use_updated(&became);
                Ok(files_value(s))
            }
            "set_color_space" => {
                let (name, space) = (string(params, "image")?, color_space(params, "space")?);
                let space = space.ok_or("missing parameter \u{201c}space\u{201d}")?;
                let ws = s.ws.as_mut().ok_or("no project is open")?;
                let images = ws.project.resources.iter();
                let of = |r: &&cadmium_document::Resource| r.name == name && r.source.is_some();
                let id = images.rev().find(of).map(|r| r.id);
                let id = id.ok_or_else(|| {
                    format!("no image \u{201c}{name}\u{201d} of the project is from a file")
                })?;
                let new = ws.set_image_space(id, space)?;
                s.use_updated(&[(id, new)].into());
                Ok(files_value(s))
            }
            "find_files" => {
                s.ws.as_ref().ok_or("no project is open")?;
                s.find_files_in(std::path::Path::new(&string(params, "folder")?))?;
                Ok(files_value(s))
            }
            "set_file" => {
                let (named, path) = (string(params, "file")?, string(params, "path")?);
                let path = std::path::Path::new(&path);
                if !path.is_file() {
                    return Err(format!("{} is not a file", path.display()));
                }
                let ws = s.ws.as_mut().ok_or("no project is open")?;
                let files = ws.files();
                let is = files
                    .iter()
                    .find(|f| f.name == named || f.path == std::path::Path::new(&named))
                    .ok_or_else(|| format!("the project has no file \u{201c}{named}\u{201d}"))?;
                ws.point_to(&[(is.is.clone(), path.to_owned())])?;
                Ok(files_value(s))
            }
            "embed_mesh" => {
                let embed = flag(params, "embed")?.ok_or("missing \u{201c}embed\u{201d}")?;
                let ws = s.ws.as_mut().ok_or("no project is open")?;
                ws.embed_mesh(embed)?;
                Ok(files_value(s))
            }
            other => Err(format!(
                "unknown command \u{201c}{other}\u{201d} (try \u{201c}help\u{201d})"
            )),
        }
    }
}

impl ScriptServer {
    /// Answers one request line.
    pub fn handle_line(&mut self, line: &str) -> Value {
        self.handle_line_with(line, &mut |_| {})
    }

    /// [`ScriptServer::handle_line`], handing subscribed events to `emit` as they happen.
    pub fn handle_line_with(&mut self, line: &str, emit: &mut dyn FnMut(Value)) -> Value {
        let request: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => return json!({ "id": Value::Null, "error": format!("bad request: {e}") }),
        };
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        let Some(method) = request.get("method").and_then(Value::as_str) else {
            return json!({ "id": id, "error": "missing \u{201c}method\u{201d}" });
        };
        let params = request.get("params").cloned().unwrap_or(json!({}));
        match self.call_with(method, &params, emit) {
            Ok(result) => json!({ "id": id, "result": result }),
            Err(e) => json!({ "id": id, "error": e }),
        }
    }

    /// Serves requests from `input` until it ends or `quit` arrives.
    pub fn serve(&mut self, input: impl BufRead, mut output: impl Write) -> std::io::Result<()> {
        for line in input.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            // Events go out as they happen (each a line of its own, before the reply).
            let mut failed = None;
            let reply = self.handle_line_with(&line, &mut |event| {
                let sent = writeln!(output, "{event}").and_then(|()| output.flush());
                if let Err(e) = sent {
                    failed.get_or_insert(e);
                }
            });
            if let Some(e) = failed {
                return Err(e);
            }
            writeln!(output, "{reply}")?;
            output.flush()?;
            if self.done {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(server: &mut ScriptServer, method: &str, params: Value) -> Result<Value, String> {
        server.call(method, &params)
    }

    #[test]
    fn scripts_unwrap_measure_and_size_the_model() {
        let mut server = ScriptServer::new(None);
        let open = json!({"path": "fixture:cube", "resolution": 256});
        let info = call(&mut server, "open", open).expect("open");
        assert_eq!(info["size"], json!([1.0, 1.0, 1.0]));
        let first = call(&mut server, "uv_layout", json!({})).expect("measured");
        assert_eq!(
            (first[0]["islands"].clone(), first[1]["islands"].clone()),
            (json!(4), json!(2))
        );
        assert_eq!(first[0]["made"], false);
        let made = call(
            &mut server,
            "unwrap",
            json!({"set": "Side", "seams": "hard surface", "facing": "up", "margin": 4}),
        )
        .expect("unwrapped");
        assert_eq!(made.as_array().map(Vec::len), Some(1));
        assert!(made[0]["made"] == true && made[0]["stretch"].as_f64() < Some(0.01));
        let packed = call(&mut server, "pack_uvs", json!({"tiles": 4})).expect("packed");
        assert_eq!(packed[0]["tiles"], 4);
        // By hand: every sharp edge marked is every edge of the cube, in one Texture Set or the other.
        let marked = call(&mut server, "mark_seams", json!({"along": "sharp"})).expect("marked");
        assert!(marked["marked"].as_u64() >= Some(12));
        let ray =
            json!({"rays": [[1.96, 0.1, 2.0, -1.96, -0.1, -2.0]], "loops": true, "clear": true});
        let fewer = call(&mut server, "mark_seams", ray).expect("cleared");
        assert!(fewer["marked"].as_u64() < marked["marked"].as_u64());
        let made = call(
            &mut server,
            "unwrap",
            json!({"set": "Side", "seams": "marked", "stretch": 2}),
        );
        assert_eq!(made.expect("unwrapped")[0]["islands"], 3);
        call(&mut server, "mark_seams", json!({"along": "none"})).expect("cleared");
        let moved = call(
            &mut server,
            "move_islands",
            json!({"set": "Side", "moves": [{"uv": [0.1, 0.9], "scale": 0.5, "turn_deg": 90, "by": [0.1, 0]}]}),
        );
        assert_eq!(moved.expect("moved")[0]["islands"], 3);
        let back = call(&mut server, "restore_uvs", json!({})).expect("restored");
        assert_eq!(back[0], first[0]);
        assert!(call(&mut server, "restore_uvs", json!({})).is_err());
        // Refused as a whole, with what would do.
        for (method, params, said) in [
            ("unwrap", json!({"seams": "everywhere"}), "hard_surface"),
            ("unwrap", json!({"tiles": 0}), "tiles"),
            ("unwrap", json!({"stretch": 9}), "stretch"),
            ("pack_uvs", json!({"seams": "keep"}), "seams"),
            ("mark_seams", json!({}), "along"),
            (
                "mark_seams",
                json!({"rays": [[9, 9, 9, 1, 0, 0]]}),
                "misses",
            ),
            (
                "move_islands",
                json!({"moves": [{"uv": [0.5, 0.5], "up": 1}]}),
                "turn_deg",
            ),
            ("move_islands", json!({"moves": []}), "nothing"),
            ("set_model_size", json!({}), "width"),
            ("set_model_size", json!({"height": 0}), "height"),
            ("match_density", json!({}), "texels_per_cm"),
        ] {
            let e = call(&mut server, method, params).expect_err(method);
            assert!(e.contains(said), "{method}: {e}");
        }
        // The model is 20 cm high; a picture 5 cm wide on it is a quarter of that.
        let info = call(&mut server, "set_model_size", json!({"height": 0.2})).expect("sized");
        assert!((info["unit"].as_f64().expect("a unit") - 0.2).abs() < 1e-9);
        let fill = call(&mut server, "add_layer", json!({"kind": "fill"})).expect("added");
        let set = json!({"layer": fill, "textures": {"height": "bricks"},
            "placement": {"projection": "triplanar", "real_width": 0.05}});
        call(&mut server, "set_fill", set).expect("laid");
        let placement = |server: &ScriptServer| {
            let ws = server.session.ws.as_ref().expect("open");
            let id = LayerId(fill.as_u64().expect("an id"));
            match &ws.project.texture_sets[0].layer(id).expect("there").content {
                LayerContent::Fill {
                    textures: Some(t), ..
                } => t.placement,
                _ => panic!("a fill with pictures"),
            }
        };
        let first = placement(&server);
        assert!((first.size - 0.25 / 3f32.sqrt()).abs() < 1e-5, "{first:?}");
        call(&mut server, "set_model_size", json!({"width": 0.1})).expect("smaller");
        assert!((placement(&server).size / first.size - 2.0).abs() < 1e-4);
        // In the projection it has.
        let set = json!({"layer": fill, "placement": {"real_width": 0.1}});
        call(&mut server, "set_fill", set).expect("laid");
        assert!((placement(&server).size - 1.0 / 3f32.sqrt()).abs() < 1e-5);
        let dense = call(
            &mut server,
            "match_density",
            json!({"texels_per_cm": 100, "set": 0}),
        );
        let dense = dense.expect("matched");
        let has = dense[0]["texels_per_cm"].as_f64().expect("a density");
        assert!((66.0..150.0).contains(&has), "{dense}");
    }

    #[test]
    fn the_model_is_exported_with_what_is_painted_on_it() {
        let mut server = ScriptServer::new(None);
        let open = json!({"path": "fixture:cube", "resolution": 64});
        call(&mut server, "open", open).expect("open");
        for set in ["Side", "Cap"] {
            let fill = json!({"kind": "fill", "set": set});
            let fill = call(&mut server, "add_layer", fill).expect("added");
            let values = json!({"layer": fill, "set": set, "base_color": "#ff0000", "height": 0.5});
            call(&mut server, "set_fill", values).expect("filled");
        }
        call(&mut server, "set_model_size", json!({"height": 0.5})).expect("sized");
        let dir = tempfile::tempdir().expect("dir");
        let file = |name: &str| dir.path().join(name);
        let mut go = |name: &str, more: Value| {
            let mut params = json!({"path": file(name).display().to_string()});
            for (k, v) in more.as_object().expect("an object") {
                params[k] = v.clone();
            }
            call(&mut server, "export_model", params)
        };
        let count = |v: &Value, key: &str| v[key].as_array().map_or(0, Vec::len);
        // In one file: nothing else is left lying about.
        for name in ["cube.glb", "cube.usdz"] {
            let said = go(name, json!({})).expect(name);
            assert_eq!((count(&said, "model"), count(&said, "textures")), (1, 0));
        }
        assert_eq!(std::fs::read_dir(dir.path()).expect("read").count(), 2);
        let glb = std::fs::read(file("cube.glb")).expect("read");
        let glb = gltf::Gltf::from_slice(&glb).expect("sound");
        assert_eq!((glb.materials().count(), glb.images().count()), (2, 6));
        // Beside it, and none at all.
        let said = go("cube.obj", json!({"sets": ["Side"]})).expect("obj");
        assert_eq!((count(&said, "model"), count(&said, "textures")), (2, 4));
        assert!(file("cube_textures").join("Side_BaseColor.png").is_file());
        let library = std::fs::read_to_string(file("cube.mtl")).expect("read");
        assert!(library.contains("map_Kd cube_textures/Side_BaseColor.png"));
        assert!(library.contains("newmtl Cap") && !library.contains("Cap_"));
        let said = go("bare.usda", json!({"textures": false})).expect("usd");
        assert_eq!((count(&said, "model"), count(&said, "textures")), (1, 0));
        // As high as can be painted everywhere: a tenth of a metre from the lowest to that is
        // half of it out from where the surface was, of half a metre to a length of one.
        let relief = json!({"textures": false, "subdivide": 1, "relief": 0.1});
        go("relief.obj", relief).expect("relief");
        let back = cadmium_mesh::import::import(&file("relief.obj")).expect("read back");
        let s = cadmium_mesh::SurfaceMesh::from_scene(&back, 0).expect("uv");
        let hi = s.bounds().1;
        assert!(
            (hi - glam::Vec3::splat(0.6)).abs().max_element() < 0.01,
            "{hi}"
        );
        for (name, more, said) in [
            ("cube.stl", json!({}), ".glb"),
            ("cube.glb", json!({"subdivide": 9}), "subdivide"),
            ("cube.glb", json!({"relief": -1}), "relief"),
        ] {
            assert!(go(name, more).expect_err(name).contains(said));
        }
    }

    #[test]
    fn material_files_are_written_and_read_by_scripts() {
        let mut server = ScriptServer::new(None);
        let dir = tempfile::tempdir().expect("dir");
        let file = |name: &str| dir.path().join(name).display().to_string();
        let open = json!({"path": "fixture:cube", "resolution": 64});
        call(&mut server, "open", open.clone()).expect("open");
        let listed = call(&mut server, "library", json!({})).expect("the library");
        assert!(
            listed["Metal"]
                .as_array()
                .is_some_and(|m| m.contains(&json!("Gold")))
        );
        assert!(listed["Masks"].as_array().is_some_and(|m| m.len() > 5));
        let iron = json!({"name": "Rusty Iron"});
        let layer = call(&mut server, "insert_smart_material", iron).expect("inserted");
        let mask = json!({"layer": layer, "name": "Edge wear"});
        call(&mut server, "apply_smart_mask", mask).expect("masked");
        call(
            &mut server,
            "save_material",
            json!({"layer": layer, "path": file("a.cdmat"), "name": "Hull", "tags": "ship"}),
        )
        .expect("saved");
        call(
            &mut server,
            "save_material",
            json!({"layer": layer, "path": file("m.cdmat"), "mask": true}),
        )
        .expect("saved");
        call(&mut server, "open", open).expect("open");
        let added = json!({"path": file("a.cdmat"), "set": "Cap"});
        let added = call(&mut server, "load_material", added).expect("loaded");
        let info = call(&mut server, "info", json!({})).expect("info");
        let layers = info["texture_sets"][1]["layers"]
            .as_array()
            .expect("layers");
        assert!(
            layers
                .iter()
                .any(|l| l["name"] == "Hull" && l["id"] == added)
        );
        let only = json!({"path": file("m.cdmat")});
        let e = call(&mut server, "load_material", only).expect_err("no layer");
        assert!(e.contains("mask"), "{e}");
        let on = json!({"path": file("m.cdmat"), "layer": "Layer 1", "set": "Side"});
        call(&mut server, "load_material", on.clone()).expect("masked");
        let e = call(
            &mut server,
            "save_material",
            json!({"layer": added, "set": "Side", "path": file("x.cdmat")}),
        );
        assert!(e.is_err(), "it is in the other Texture Set");
    }

    #[test]
    fn a_pipeline_runs_through_the_protocol() {
        let mut server = ScriptServer::new(None);
        let dir = tempfile::tempdir().expect("dir");
        let info = call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        assert_eq!(info["texture_sets"].as_array().map(Vec::len), Some(2));
        let id = call(
            &mut server,
            "insert_smart_material",
            json!({"name": "rusty iron", "set": "Side"}),
        )
        .expect("insert");
        assert!(id.as_u64().is_some());
        let fill = call(
            &mut server,
            "add_layer",
            json!({"kind": "fill", "name": "Tint"}),
        )
        .expect("add");
        call(
            &mut server,
            "set_fill",
            json!({"layer": "Tint", "base_color": "#ff0000", "roughness": 0.2}),
        )
        .expect("fill");
        call(
            &mut server,
            "set_layer",
            json!({"layer": fill, "opacity": 0.5, "blend": "Multiply"}),
        )
        .expect("layer");
        let info = call(&mut server, "info", json!({})).expect("info");
        let layers = &info["texture_sets"][0]["layers"];
        assert_eq!(layers[0]["name"], "Tint");
        assert_eq!(layers[0]["opacity"], 0.5);
        let project = dir.path().join("crate");
        let saved = call(
            &mut server,
            "save",
            json!({"path": project.display().to_string()}),
        )
        .expect("save");
        assert!(saved.as_str().is_some_and(|p| p.ends_with(".cdproj")));
        let out = dir.path().join("tex");
        let report = call(
            &mut server,
            "export",
            json!({"folder": out.display().to_string(), "preset": "glTF PBR metal/roughness", "sets": ["Side"]}),
        )
        .expect("export");
        let files = report["files"].as_array().expect("files");
        assert_eq!(files.len(), 3, "base colour, ORM and normal: {files:?}");
        assert!(std::path::Path::new(report["manifest"].as_str().expect("manifest")).exists());
        // Errors come back as errors.
        assert!(
            call(
                &mut server,
                "export",
                json!({"folder": "x", "preset": "Nope"})
            )
            .is_err()
        );
        assert!(call(&mut server, "set_layer", json!({"layer": "Missing"})).is_err());
        assert!(call(&mut server, "frobnicate", json!({})).is_err());
        assert!(call(&mut server, "open", json!({"path": "C:/no/such/file.glb"})).is_err());
    }

    #[test]
    fn layers_are_linked_limited_locked_and_flattened() {
        let mut server = ScriptServer::new(None);
        let open = json!({"path": "fixture:udim_plane", "resolution": 64});
        call(&mut server, "open", open.clone()).expect("open");
        let fill = |server: &mut ScriptServer, name: &str, rough: f32| {
            let id = call(server, "add_layer", json!({"kind": "fill", "name": name}));
            let set =
                json!({"layer": name, "roughness": rough, "clear": ["Base Color", "Metallic"]});
            call(server, "set_fill", set).expect("set");
            id.expect("added")
        };
        fill(&mut server, "A", 0.2);
        fill(&mut server, "B", 0.8);
        // A channel of its own opacity and blending.
        let own =
            json!({"layer": "B", "channel": "Roughness", "opacity": 0.5, "blend": "Multiply"});
        call(&mut server, "set_layer", own).expect("set");
        let layer = |server: &mut ScriptServer, name: &str| {
            let info = call(server, "info", json!({})).expect("info");
            let layers = info["texture_sets"][0]["layers"].clone();
            let layers = layers.as_array().cloned().unwrap_or_default();
            layers.into_iter().find(|l| l["name"] == name)
        };
        let b = layer(&mut server, "B").expect("there");
        assert_eq!(b["channels"]["Roughness"]["blend"], "multiply");
        assert_eq!(b["opacity"], 1.0);
        let back = json!({"layer": "B", "channel": "Roughness", "opacity": 1.0, "blend": "layer"});
        call(&mut server, "set_layer", back).expect("set");
        assert!(layer(&mut server, "B").expect("there")["channels"].is_null());
        // Limited to a tile.
        let limit = json!({"layer": "B", "tiles": [1002]});
        call(&mut server, "limit_layer", limit).expect("limited");
        let b = layer(&mut server, "B").expect("there");
        assert_eq!(b["limited_to"]["tiles"], json!([1002]));
        for wrong in [
            json!({"layer": "B", "tiles": [1050]}),
            json!({"layer": "B", "only": ["Nothing"]}),
            json!({"layer": "B", "tiles": [1001], "except_tiles": [1002]}),
        ] {
            assert!(call(&mut server, "limit_layer", wrong).is_err());
        }
        // Locked.
        let lock = json!({"layer": "A", "locked": true, "color": "blue"});
        call(&mut server, "set_layer", lock).expect("locked");
        let e = call(&mut server, "delete_layer", json!({"layer": "A"})).expect_err("locked");
        assert!(e.contains("locked"), "{e}");
        assert_eq!(layer(&mut server, "A").expect("there")["locked"], true);
        call(
            &mut server,
            "set_layer",
            json!({"layer": "A", "locked": false}),
        )
        .expect("unlocked");
        // A stroke goes on where a linked copy of its layer is.
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        let front_and_top = json!({
            "layer": "Layer 1", "set": "Side", "base_color": "#ff0000", "radius": 0.2,
            "rays": [[0.0, 0.0, 5.0, 0.0, 0.0, -1.0], [0.0, 5.0, 0.0, 0.0, -1.0, 0.0]],
        });
        let done = call(&mut server, "paint", front_and_top.clone()).expect("painted");
        assert_eq!(done["on_surface"], 1);
        let link = json!({"layers": ["Layer 1"], "set": "Side", "to": "Cap", "linked": true});
        call(&mut server, "copy_layers", link).expect("linked");
        let done = call(&mut server, "paint", front_and_top).expect("painted");
        assert_eq!(done["on_surface"], 2);
        call(&mut server, "open", open).expect("open");
        fill(&mut server, "A", 0.2);
        fill(&mut server, "B", 0.8);
        // Copied, linked and not.
        let ids = call(
            &mut server,
            "copy_layers",
            json!({"layers": ["A"], "linked": true}),
        );
        let id = ids.expect("linked")[0].clone();
        call(
            &mut server,
            "set_layer",
            json!({"layer": id, "name": "Link"}),
        )
        .expect("renamed");
        let link = layer(&mut server, "Link").expect("there");
        assert_eq!(link["linked_to"]["set"], "Tiles");
        assert_eq!(link["kind"], "linked");
        call(&mut server, "unlink_layer", json!({"layer": "Link"})).expect("unlinked");
        assert_eq!(layer(&mut server, "Link").expect("there")["kind"], "fill");
        // Grouped, moved, flattened.
        let both = json!({"layers": ["A", "B"], "name": "Both"});
        call(&mut server, "group_layers", both).expect("grouped");
        assert_eq!(layer(&mut server, "B").expect("there")["depth"], 1);
        let out = json!({"layer": "B", "below": "Both"});
        call(&mut server, "move_layer", out).expect("moved");
        assert_eq!(layer(&mut server, "B").expect("there")["depth"], 0);
        assert!(call(&mut server, "move_layer", json!({"layer": "B"})).is_err());
        assert!(
            call(
                &mut server,
                "move_layer",
                json!({"layer": "Both", "into": "Both"})
            )
            .is_err()
        );
        let flat = call(&mut server, "flatten", json!({"layers": ["Both", "B"]})).expect("flat");
        assert!(flat.as_u64().is_some());
        assert_eq!(layer(&mut server, "Both").expect("kept")["visible"], false);
        let dir = tempfile::tempdir().expect("dir");
        let out = json!({"layers": ["Link"], "folder": dir.path().display().to_string()});
        let files = call(&mut server, "export_layers", out).expect("written");
        assert_eq!(files.as_array().map(Vec::len), Some(3), "a file per tile");
        assert!(call(&mut server, "flatten", json!({"layers": []})).is_err());
    }

    #[test]
    fn filter_layers_and_stack_anchors_are_scriptable() {
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        let base = call(
            &mut server,
            "add_layer",
            json!({"kind": "fill", "name": "Base"}),
        )
        .expect("fill");
        let blur = call(
            &mut server,
            "add_layer",
            json!({"kind": "filter", "filter": "blur", "name": "Soften"}),
        )
        .expect("filter");
        call(
            &mut server,
            "set_filter",
            json!({"layer": "Soften", "radius": 0.02, "channels": ["roughness", "Base Color"]}),
        )
        .expect("set filter");
        call(
            &mut server,
            "set_filter",
            json!({"layer": blur, "kind": "color_correction", "hue": 0.25}),
        )
        .expect("change kind");
        assert!(
            call(
                &mut server,
                "set_filter",
                json!({"layer": "Soften", "saturation": 9.0})
            )
            .is_err(),
            "out-of-range values are refused"
        );
        assert!(call(&mut server, "set_filter", json!({"layer": base})).is_err());
        call(
            &mut server,
            "add_layer",
            json!({"kind": "fill", "name": "Top"}),
        )
        .expect("top");
        let anchor = call(
            &mut server,
            "add_anchor",
            json!({"layer": "Top", "target": "Soften", "channel": "roughness", "stack": true, "blend": "Multiply"}),
        )
        .expect("anchor");
        assert!(anchor.as_u64().is_some());
        // A stack anchor must read a layer below; a paint anchor a paint layer.
        assert!(
            call(
                &mut server,
                "add_anchor",
                json!({"layer": "Base", "target": "Top", "stack": true})
            )
            .is_err()
        );
        assert!(
            call(
                &mut server,
                "add_anchor",
                json!({"layer": "Top", "target": "Base"})
            )
            .is_err()
        );
        let info = call(&mut server, "info", json!({})).expect("info");
        let layers = info["texture_sets"][0]["layers"]
            .as_array()
            .expect("layers");
        assert_eq!(layers[0]["name"], "Top");
        assert_eq!(layers[0]["mask"], true);
        assert_eq!(layers[1]["kind"], "filter");
        let ws = server.session.ws.as_ref().expect("workspace");
        let set = &ws.project.texture_sets[0];
        let Some(LayerContent::Filter { filter }) = set
            .layer(LayerId(blur.as_u64().expect("id")))
            .map(|l| &l.content)
        else {
            panic!("a filter layer");
        };
        assert!(matches!(filter.kind, FilterKind::ColorCorrection { hue, .. } if hue == 0.25));
        assert_eq!(
            filter.channels,
            vec![Channel::Roughness, Channel::BaseColor]
        );
        // The result is composited (on the CPU here) and the anchor is undoable.
        call(&mut server, "undo", json!({})).expect("undo");
        let ws = server.session.ws.as_ref().expect("workspace");
        let top = ws.project.texture_sets[0].layers.last().expect("top");
        assert!(top.mask.is_none(), "the anchor's mask was undone");
        call(&mut server, "redo", json!({})).expect("redo");
        // Saved and reopened, the filter and the stack anchor are as they were.
        let ws = server.session.ws.as_ref().expect("workspace");
        let before = ws.project.texture_sets[0].layers.clone();
        assert!(before.last().is_some_and(|l| l.mask.is_some()));
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("filters");
        call(
            &mut server,
            "save",
            json!({"path": path.display().to_string()}),
        )
        .expect("save");
        call(
            &mut server,
            "open",
            json!({"path": path.with_extension("cdproj").display().to_string()}),
        )
        .expect("reopen");
        let ws = server.session.ws.as_ref().expect("workspace");
        assert_eq!(ws.project.texture_sets[0].layers, before);
    }

    #[test]
    fn every_filter_kind_is_scriptable() {
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        call(&mut server, "add_layer", json!({"kind": "fill"})).expect("fill");
        let id = call(
            &mut server,
            "add_layer",
            json!({"kind": "filter", "filter": "high pass", "name": "F"}),
        )
        .expect("filter");
        let filter = |server: &ScriptServer| {
            let ws = server.session.ws.as_ref().expect("workspace");
            match ws.project.texture_sets[0]
                .layer(LayerId(id.as_u64().expect("id")))
                .map(|l| &l.content)
            {
                Some(LayerContent::Filter { filter }) => filter.clone(),
                _ => panic!("a filter layer"),
            }
        };
        assert!(matches!(filter(&server).kind, FilterKind::HighPass { .. }));
        call(
            &mut server,
            "set_filter",
            json!({"layer": "F", "kind": "emboss", "radius": 0.01, "angle": 0.25, "strength": 3.0}),
        )
        .expect("emboss");
        assert_eq!(
            filter(&server).kind,
            FilterKind::Emboss {
                radius: 0.01,
                angle: 0.25,
                strength: 3.0
            }
        );
        // Bevel works on height: switching to it ticks height.
        call(
            &mut server,
            "set_filter",
            json!({"layer": "F", "kind": "bevel", "channels": ["roughness"]}),
        )
        .expect("bevel kind");
        assert!(filter(&server).channels.contains(&Channel::Height));
        call(
            &mut server,
            "set_filter",
            json!({"layer": "F", "width": 0.02, "threshold": 0.25}),
        )
        .expect("bevel");
        assert_eq!(
            filter(&server).kind,
            FilterKind::Bevel {
                width: 0.02,
                threshold: 0.25
            }
        );
        call(
            &mut server,
            "set_filter",
            json!({"layer": "F", "kind": "gradient_map", "stops": [[0.0, "#000000"], [0.5, "#ff0000"], [1.0, "#ffffff"]]}),
        )
        .expect("gradient map");
        match filter(&server).kind {
            FilterKind::GradientMap { stops, count } => {
                assert_eq!(count, 3);
                assert_eq!(stops[1], [0.5, 1.0, 0.0, 0.0]);
                assert_eq!(stops[2][0], 1.0);
            }
            other => panic!("{other:?}"),
        }
        for bad in [
            json!([[0.0, "#000000"]]),
            json!([[0.0, "black"], [1.0, "#ffffff"]]),
            json!([[0.0, "#000000"], [1.0]]),
        ] {
            assert!(
                call(
                    &mut server,
                    "set_filter",
                    json!({"layer": "F", "stops": bad})
                )
                .is_err(),
                "{bad} is refused"
            );
        }
        call(
            &mut server,
            "set_filter",
            json!({"layer": "F", "kind": "height_to_normal", "strength": 2.0}),
        )
        .expect("height to normal");
        assert_eq!(
            filter(&server).kind,
            FilterKind::HeightToNormal { strength: 2.0 }
        );
        assert!(filter(&server).channels.contains(&Channel::Normal));
        // Undoable, and saved and reopened as it is.
        call(&mut server, "undo", json!({})).expect("undo");
        assert!(matches!(
            filter(&server).kind,
            FilterKind::GradientMap { .. }
        ));
        call(&mut server, "redo", json!({})).expect("redo");
        let before = filter(&server);
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("kinds");
        call(
            &mut server,
            "save",
            json!({"path": path.display().to_string()}),
        )
        .expect("save");
        call(
            &mut server,
            "open",
            json!({"path": path.with_extension("cdproj").display().to_string()}),
        )
        .expect("reopen");
        assert_eq!(filter(&server), before);
    }

    #[test]
    fn bake_settings_are_scriptable() {
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:step_block", "resolution": 64}),
        )
        .expect("open");
        let settings = call(
            &mut server,
            "set_bake",
            json!({"maps": ["ao", "opacity", "Bent Normal"], "ao_rays": 8, "auto_cage": true}),
        )
        .expect("set bake");
        assert_eq!(settings["ao_rays"], 8);
        assert_eq!(settings["auto_cage"], true);
        assert_eq!(settings["maps"]["bent_normal"], true);
        assert_eq!(settings["maps"]["normal"], false);
        for bad in [
            json!({"maps": ["sheen"]}),
            json!({"ao_rays": "many"}),
            json!({"frontal_distance": -1.0}),
            json!({"wobble": 1}),
        ] {
            assert!(
                call(&mut server, "set_bake", bad.clone()).is_err(),
                "{bad} is refused"
            );
        }
        // One undo step, and the bake follows the settings (on the CPU here).
        call(&mut server, "undo", json!({})).expect("undo");
        let ws = server.session.ws.as_ref().expect("workspace");
        assert_eq!(ws.project.texture_sets[0].bake.ao_rays, 48);
        call(&mut server, "redo", json!({})).expect("redo");
        call(&mut server, "bake", json!({})).expect("bake");
        let ws = server.session.ws.as_ref().expect("workspace");
        let baked = ws.project.texture_sets[0].baked.as_ref().expect("baked");
        assert!(
            baked
                .maps
                .iter()
                .any(|m| m.kind == cadmium_document::MeshMapKind::BentNormal)
        );
        assert!(baked.settings.maps.opacity && !baked.settings.maps.normal);
        // Re-baking one object by name; unknown names are refused.
        assert!(call(&mut server, "bake", json!({"objects": ["nope"]})).is_err());
        call(&mut server, "bake", json!({"objects": ["step_block"]})).expect("object bake");
    }

    #[test]
    fn a_failed_open_says_why_and_keeps_the_open_project() {
        let mut server = ScriptServer::new(None);
        let dir = tempfile::tempdir().expect("dir");
        let text = dir.path().join("notes.md");
        std::fs::write(&text, "not a mesh").expect("write");
        // With nothing open, the reason is the answer (not "no project is open").
        let e = call(&mut server, "open", json!({"path": "fixture:nothing"})).expect_err("demo");
        assert!(e.contains("nothing"), "{e}");
        let e = call(
            &mut server,
            "open",
            json!({"path": text.display().to_string()}),
        )
        .expect_err("type");
        assert!(e.contains("unsupported file type"), "{e}");
        assert!(call(&mut server, "open", json!({"path": ""})).is_err());
        assert!(call(&mut server, "open", json!({"path": "  "})).is_err());
        // With a project open, a failed open is still an error and the project stays.
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        assert!(call(&mut server, "open", json!({"path": "fixture:nothing"})).is_err());
        let info = call(&mut server, "info", json!({})).expect("info");
        assert_eq!(info["name"], "cube");
    }

    #[test]
    fn an_open_resolution_is_checked_and_is_only_that_commands() {
        let mut server = ScriptServer::new(None);
        for bad in [
            json!(100),
            json!(32),
            json!(-64),
            json!(16384),
            json!("big"),
            json!(64.5),
        ] {
            let e = call(
                &mut server,
                "open",
                json!({"path": "fixture:cube", "resolution": bad}),
            )
            .expect_err("refused");
            assert!(e.contains("resolution"), "{bad}: {e}");
        }
        assert!(server.session.ws.is_none(), "nothing was opened");
        let usual = server.session.settings.new_resolution;
        let info = call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        assert_eq!(info["texture_sets"][0]["resolution"], 64);
        assert_eq!(
            server.session.settings.new_resolution, usual,
            "the next open without a resolution uses the usual one"
        );
    }

    #[test]
    fn misspelt_and_mistyped_parameters_are_refused() {
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        call(
            &mut server,
            "add_layer",
            json!({"kind": "fill", "name": "Tint"}),
        )
        .expect("fill");
        let before = server.session.ws.as_ref().expect("ws").project.clone();
        for (method, params) in [
            ("set_layer", json!({"layer": "Tint", "opactiy": 0.5})),
            ("set_layer", json!({"layer": "Tint", "opacity": "0.5"})),
            ("set_layer", json!({"layer": "Tint", "visible": "no"})),
            ("set_layer", json!({"layer": "Tint", "name": ""})),
            ("set_layer", json!({"layer": "Tint", "name": 5})),
            ("set_fill", json!({"layer": "Tint", "roughness": "rough"})),
            ("set_fill", json!({"layer": "Tint", "colour": "#ff0000"})),
            ("add_layer", json!({"kind": "paint", "filter": "blur"})),
            ("add_layer", json!({"kind": 3})),
            ("info", json!({"verbose": true})),
            ("undo", json!([1])),
            ("export", json!({"folder": ""})),
            ("export", json!({"folder": "x", "size": -1})),
            ("export", json!({"folder": "x", "sets": "Side"})),
            ("save", json!({"path": ""})),
        ] {
            assert!(
                call(&mut server, method, params.clone()).is_err(),
                "{method} {params} is refused"
            );
        }
        // A setting of another kind of filter is refused, not dropped.
        call(
            &mut server,
            "add_layer",
            json!({"kind": "filter", "filter": "blur", "name": "Soften"}),
        )
        .expect("filter");
        let e = call(
            &mut server,
            "set_filter",
            json!({"layer": "Soften", "amount": 1.0}),
        )
        .expect_err("stray setting");
        assert!(e.contains("amount") && e.contains("radius"), "{e}");
        // Adding a named layer is one undo step.
        call(&mut server, "undo", json!({})).expect("undo the filter layer");
        let ws = server.session.ws.as_ref().expect("ws");
        assert_eq!(
            ws.project.texture_sets, before.texture_sets,
            "nothing a refused command asked for was done"
        );
        assert_eq!(
            server.session.settings.export,
            Default::default(),
            "refused exports leave the export settings alone"
        );
    }

    #[test]
    fn an_export_that_does_not_start_is_an_error_not_the_last_exports_report() {
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        let dir = tempfile::tempdir().expect("dir");
        let first = dir.path().join("first");
        let report = call(
            &mut server,
            "export",
            json!({"folder": first.display().to_string(), "sets": ["Side", 0, "Side"]}),
        )
        .expect("export");
        // A set named three times is exported once.
        let files = report["files"].as_array().expect("files").len();
        let one_set = crate::export::planned_files(&server.session, &{
            let mut req = server.session.export_request(first.clone());
            req.sets = vec![0];
            req
        })
        .len();
        assert_eq!(files, one_set);
        let second = dir.path().join("second");
        let e = call(
            &mut server,
            "export",
            json!({"folder": second.display().to_string(), "sets": []}),
        )
        .expect_err("no sets");
        assert!(e.contains("Texture Set"), "{e}");
        assert!(!second.exists(), "nothing was written");
        // What an export asks for is for that export: the next one, asking for nothing, is
        // at the Texture Sets' own size and in PNG again.
        let usual = server.session.settings.export.clone();
        let small = call(
            &mut server,
            "export",
            json!({"folder": second.display().to_string(), "size": 16, "format": "tga", "padding": 2}),
        )
        .expect("a small export");
        assert_eq!(small["files"][0]["width"], 16);
        assert!(
            small["files"][0]["path"]
                .as_str()
                .expect("path")
                .ends_with(".tga")
        );
        assert_eq!(server.session.settings.export, usual);
        let third = dir.path().join("third");
        let full = call(
            &mut server,
            "export",
            json!({"folder": third.display().to_string()}),
        )
        .expect("export");
        assert_eq!(full["files"][0]["width"], 64);
        assert!(
            full["files"][0]["path"]
                .as_str()
                .expect("path")
                .ends_with(".png")
        );
    }

    #[test]
    fn errors_are_still_errors_once_the_log_is_full() {
        let mut server = ScriptServer::new(None);
        for _ in 0..crate::session::MAX_LOG_ENTRIES + 20 {
            server.session.log_only(Level::Info, "routine");
        }
        assert_eq!(server.session.log.len(), crate::session::MAX_LOG_ENTRIES);
        // (The failure is reported through the log: an index into the full log saw nothing new.)
        let e = call(&mut server, "open", json!({"path": "fixture:nothing"})).expect_err("fails");
        assert!(e.contains("nothing"), "{e}");
        let mark = server.session.log_mark();
        server.session.log_only(Level::Warn, "one");
        server.session.log_only(Level::Error, "two");
        let since: Vec<&str> = server
            .session
            .log_since(mark)
            .iter()
            .map(|e| e.text.as_str())
            .collect();
        assert_eq!(since, ["one", "two"]);
    }

    /// What is saved is what comes back: a project with strokes, a smart material (a group with
    /// masks and generators), a filter layer, a stack anchor, fill edits and baked maps is the
    /// same project after it is saved and reopened, and exports the same files byte for byte.
    #[test]
    fn a_saved_project_reopens_and_exports_identically() {
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        // A stroke across the front face.
        {
            let ws = server.session.ws.as_mut().expect("ws");
            let hits: Vec<_> = (0..6)
                .filter_map(|i| {
                    let x = -0.3 + 0.1 * i as f32;
                    ws.pick(glam::Vec3::new(x, 0.1, 5.0), -glam::Vec3::Z)
                })
                .collect();
            assert!(hits.len() >= 4, "the front face is hit");
            let mut red = cadmium_painting::ChannelValues::new();
            red.insert(Channel::BaseColor, [1.0, 0.0, 0.0, 1.0]);
            red.insert(Channel::Height, [0.5; 4]);
            ws.begin_stroke(
                &hits[0],
                cadmium_painting::Tool::Paint,
                cadmium_painting::BrushParams {
                    radius: 0.2,
                    ..Default::default()
                },
                red,
                1.0,
            )
            .expect("begin");
            for h in &hits[1..] {
                ws.continue_stroke(Some(h));
            }
            ws.end_stroke();
        }
        call(
            &mut server,
            "insert_smart_material",
            json!({"name": "Rusty Iron"}),
        )
        .expect("material");
        call(
            &mut server,
            "add_layer",
            json!({"kind": "filter", "filter": "blur", "name": "Soften"}),
        )
        .expect("filter");
        call(
            &mut server,
            "set_filter",
            json!({"layer": "Soften", "radius": 0.02}),
        )
        .expect("radius");
        call(
            &mut server,
            "add_layer",
            json!({"kind": "fill", "name": "Top"}),
        )
        .expect("fill");
        call(
            &mut server,
            "set_fill",
            json!({"layer": "Top", "base_color": "#336699", "roughness": 0.8}),
        )
        .expect("values");
        call(
            &mut server,
            "add_anchor",
            json!({"layer": "Top", "target": "Soften", "channel": "roughness", "stack": true}),
        )
        .expect("anchor");
        call(
            &mut server,
            "apply_smart_mask",
            json!({"layer": "Layer 1", "name": "Edge wear"}),
        )
        .expect("mask");
        call(&mut server, "bake", json!({})).expect("bake");

        let dir = tempfile::tempdir().expect("dir");
        let export = |server: &mut ScriptServer, folder: &str| -> Vec<(String, Vec<u8>)> {
            let out = dir.path().join(folder);
            let report = call(
                server,
                "export",
                json!({"folder": out.display().to_string(), "preset": "Unreal Engine (packed)"}),
            )
            .expect("export");
            let mut files: Vec<(String, Vec<u8>)> = report["files"]
                .as_array()
                .expect("files")
                .iter()
                .map(|f| {
                    let path = std::path::PathBuf::from(f["path"].as_str().expect("path"));
                    (
                        path.file_name()
                            .expect("name")
                            .to_string_lossy()
                            .into_owned(),
                        std::fs::read(&path).expect("read"),
                    )
                })
                .collect();
            files.sort();
            files
        };
        let before_files = export(&mut server, "before");
        let before = server.session.ws.as_ref().expect("ws").project.clone();
        let path = dir.path().join("round");
        call(
            &mut server,
            "save",
            json!({"path": path.display().to_string()}),
        )
        .expect("save");
        call(
            &mut server,
            "open",
            json!({"path": path.with_extension("cdproj").display().to_string()}),
        )
        .expect("reopen");
        let after = server.session.ws.as_ref().expect("ws").project.clone();
        assert_eq!(after.texture_sets, before.texture_sets);
        assert_eq!(after.resources, before.resources);
        assert_eq!(after.next_id, before.next_id);
        let after_files = export(&mut server, "after");
        assert_eq!(after_files.len(), before_files.len());
        assert!(
            before_files.len() >= 6,
            "both Texture Sets, several maps each"
        );
        for ((name, a), (_, b)) in before_files.iter().zip(&after_files) {
            assert!(a == b, "{name} differs after the project was reopened");
        }
        // And the stroke did reach the export (it is not a comparison of two blank sets).
        let base = before_files
            .iter()
            .find(|(n, _)| n.contains("BaseColor"))
            .expect("base colour");
        assert!(base.1.len() > 200, "a painted map, not a flat one");
    }

    /// UVs outside the 0-1 square: a layout that looks tiled is folded into it unless UDIM
    /// tiles are asked for, the project remembers which, and the application's session asks.
    #[test]
    fn tiled_uvs_are_folded_or_read_as_udim_tiles() {
        // Two squares side by side: the second lies across the edge of the first tile.
        let dir = tempfile::tempdir().expect("dir");
        let obj = dir.path().join("wall.obj");
        std::fs::write(
            &obj,
            "v 0 0 0\nv 1 0 0\nv 2 0 0\nv 0 1 0\nv 1 1 0\nv 2 1 0\n\
             vt 0.1 0.1\nvt 0.9 0.1\nvt 1.9 0.1\nvt 0.1 0.9\nvt 0.9 0.9\nvt 1.9 0.9\n\
             vn 0 0 1\nusemtl Wall\nf 1/1/1 2/2/1 5/5/1 4/4/1\nf 2/2/1 3/3/1 6/6/1 5/5/1\n",
        )
        .expect("obj");
        let path = obj.display().to_string();
        let mut server = ScriptServer::new(None);
        let tiles = |info: &Value| {
            info["texture_sets"][0]["udim_tiles"]
                .as_array()
                .map(Vec::len)
        };

        // By default it is folded: one texture, no UDIM tiles, and the project says so.
        let info =
            call(&mut server, "open", json!({"path": path, "resolution": 64})).expect("open");
        assert_eq!(tiles(&info), Some(0));
        let ws = server.session.ws.as_ref().expect("ws");
        assert!(ws.project.mesh.fold_uvs);
        assert!(ws.notices.is_empty(), "the notice was shown");
        assert!(
            server.session.log.iter().any(|e| e.text.contains("folded")),
            "the user is told"
        );
        // Saved and reopened, it is folded again (its Texture Set is of the folded layout).
        let project = dir.path().join("wall.cdproj");
        call(
            &mut server,
            "save",
            json!({"path": project.display().to_string()}),
        )
        .expect("save");
        let info = call(
            &mut server,
            "open",
            json!({"path": project.display().to_string()}),
        )
        .expect("reopen");
        assert_eq!(tiles(&info), Some(0));

        // As UDIM tiles when asked: two tiles.
        let info = call(
            &mut server,
            "open",
            json!({"path": path, "resolution": 64, "uvs": "udim"}),
        )
        .expect("udim");
        assert_eq!(tiles(&info), Some(2));
        assert!(
            !server
                .session
                .ws
                .as_ref()
                .expect("ws")
                .project
                .mesh
                .fold_uvs
        );
        assert!(call(&mut server, "open", json!({"path": path, "uvs": "wrap"})).is_err());
        // A real UDIM layout is not folded unless that is asked for.
        let info = call(
            &mut server,
            "open",
            json!({"path": "fixture:udim_plane", "resolution": 64}),
        )
        .expect("udim plane");
        assert!(tiles(&info).is_some_and(|n| n > 1));
        let info = call(
            &mut server,
            "open",
            json!({"path": "fixture:udim_plane", "resolution": 64, "uvs": "fold"}),
        )
        .expect("folded plane");
        assert_eq!(tiles(&info), Some(0));

        // The application's session asks instead, and opens with the answer.
        let s = &mut server.session;
        s.uv_tiles = crate::workspace::UvTiles::Ask;
        s.perform(PendingAction::Open(path.clone()));
        s.wait_for_job();
        let q = s.uv_question.clone().expect("asked");
        assert_eq!(q.target, path);
        assert!(q.stats.looks_tiled() && q.stats.tiles == 2);
        assert_eq!(
            s.ws.as_ref().expect("ws").export_name(),
            "udim_plane",
            "the open project stays until the question is answered"
        );
        s.answer_uvs(None);
        assert!(
            s.uv_question.is_none() && !s.busy(),
            "cancelled: nothing opens"
        );
        s.perform(PendingAction::Open(path.clone()));
        s.wait_for_job();
        s.answer_uvs(Some(false));
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("ws");
        assert!(s.uv_question.is_none() && !ws.project.mesh.fold_uvs);
        assert!(ws.udim_layout(0).is_some_and(|l| l.tiles.len() == 2));
        s.perform(PendingAction::Open(path));
        s.wait_for_job();
        s.answer_uvs(Some(true));
        s.wait_for_job();
        assert!(s.ws.as_ref().expect("ws").project.mesh.fold_uvs);
    }

    /// The specular/glossiness preset: diffuse and specular made of base colour and metallic.
    #[test]
    fn the_specular_glossiness_preset_writes_diffuse_and_specular() {
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        call(
            &mut server,
            "add_layer",
            json!({"kind": "fill", "name": "Paint", "set": "Side"}),
        )
        .expect("fill");
        let dir = tempfile::tempdir().expect("dir");
        // A texel inside the Side set's first island, of each map written.
        let export = |server: &mut ScriptServer, folder: &str, metallic: f32| {
            call(
                server,
                "set_fill",
                json!({"layer": "Paint", "set": "Side", "base_color": "#ff8000",
                       "metallic": metallic, "roughness": 0.25}),
            )
            .expect("set_fill");
            let report = call(
                server,
                "export",
                json!({"folder": dir.path().join(folder).display().to_string(),
                       "preset": "Specular / glossiness", "sets": ["Side"]}),
            )
            .expect("export");
            let texel = |name: &str| -> Vec<u8> {
                let file = report["files"]
                    .as_array()
                    .expect("files")
                    .iter()
                    .find(|f| f["path"].as_str().is_some_and(|p| p.contains(name)))
                    .unwrap_or_else(|| panic!("a {name} map"));
                let image = cadmium_image_io::read_png(std::path::Path::new(
                    file["path"].as_str().expect("path"),
                ))
                .expect("read");
                let comps = image.layout.components();
                let (x, y) = (image.width * 15 / 100, image.height * 20 / 100);
                let at = (y * image.width + x) as usize * comps;
                image.data[at..at + comps]
                    .iter()
                    .map(|v| (v * 255.0).round() as u8)
                    .collect()
            };
            (texel("Diffuse"), texel("Specular"), texel("Glossiness"))
        };
        // Metal: nothing diffuse, the base colour reflected.
        let (diffuse, specular, gloss) = export(&mut server, "metal", 1.0);
        assert_eq!(diffuse, [0, 0, 0]);
        assert_eq!(specular, [255, 128, 0]);
        assert_eq!(gloss, [191], "1 \u{2212} 0.25 of roughness");
        // Not metal: the base colour diffuse, 4 % reflected (sRGB 56).
        let (diffuse, specular, _) = export(&mut server, "plastic", 0.0);
        assert_eq!(diffuse, [255, 128, 0]);
        assert_eq!(specular, [56, 56, 56]);
        // Half metal: between the two.
        let (diffuse, specular, _) = export(&mut server, "half", 0.5);
        assert!(
            diffuse[0] > 150 && diffuse[0] < 230 && diffuse[2] == 0,
            "{diffuse:?}"
        );
        assert!(
            specular[0] > 150 && specular[2] > 20 && specular[2] < 56,
            "{specular:?}"
        );
    }

    /// `quick_mask`: strokes painted after it stay inside it, and it is never exported.
    #[test]
    fn quick_masks_limit_strokes_from_scripts() {
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:split_seam_plane", "resolution": 64}),
        )
        .expect("open");
        let rays = |x0: f64, x1: f64| -> Value {
            (0..=8)
                .map(|k| json!([x0 + (x1 - x0) * k as f64 / 8.0, 0.5, 5.0, 0.0, 0.0, -1.0]))
                .collect()
        };
        // Nothing to invert yet; an unknown action.
        assert!(call(&mut server, "quick_mask", json!({"action": "invert"})).is_err());
        let e = call(&mut server, "quick_mask", json!({"action": "show"})).expect_err("refused");
        assert!(e.contains("edit, invert or clear"), "{e}");
        // Added (empty: it limits nothing yet), then painted over the left half.
        let on = call(&mut server, "quick_mask", json!({"action": "edit"})).expect("edit");
        assert_eq!(on, json!(false));
        call(
            &mut server,
            "paint",
            json!({"layer": "Quick mask", "mask": true, "value": 1.0, "radius": 0.45,
                   "hardness": 1.0, "rays": rays(-0.9, -0.3)}),
        )
        .expect("paint the quick mask");
        let info = call(&mut server, "info", json!({})).expect("info");
        let layers = info["texture_sets"][0]["layers"]
            .as_array()
            .expect("layers");
        assert_eq!(layers.len(), 2);
        let quick = layers
            .iter()
            .find(|l| l["name"] == "Quick mask")
            .expect("the quick mask");
        assert_eq!(quick["quick_mask"], true);
        // A stroke across the plane on the layer: green on the left only.
        call(
            &mut server,
            "paint",
            json!({"layer": "Layer 1", "radius": 0.2, "hardness": 1.0, "base_color": "#00ff00",
                   "rays": rays(-0.9, 0.9)}),
        )
        .expect("paint");
        let texel = |server: &ScriptServer, x: f32| -> glam::Vec4 {
            let ws = server.session.ws.as_ref().expect("ws");
            let hit = ws
                .pick(glam::Vec3::new(x, 0.5, 5.0), -glam::Vec3::Z)
                .expect("the plane");
            let (set, tx, ty) = ws.hit_texel(&hit).expect("a texel");
            let out =
                ws.evaluators[set].composite(&ws.project.texture_sets[set], Channel::BaseColor);
            out[(ty * 64 + tx) as usize]
        };
        let (left, right) = (texel(&server, -0.5), texel(&server, 0.5));
        assert!(left.y > 0.99 && left.x < 0.01, "{left}");
        assert!(
            (right.x - right.y).abs() < 1e-6,
            "untouched, and not red: {right}"
        );
        // Inverted, the next stroke takes the other side; cleared, the layer is all there is.
        assert_eq!(
            call(&mut server, "quick_mask", json!({"action": "invert"})).expect("invert"),
            json!(true)
        );
        call(
            &mut server,
            "paint",
            json!({"layer": "Layer 1", "radius": 0.1, "hardness": 1.0, "base_color": "#0000ff",
                   "rays": rays(-0.9, 0.9)}),
        )
        .expect("paint");
        let (left, right) = (texel(&server, -0.5), texel(&server, 0.5));
        assert!(left.y > 0.99 && left.z < 0.01, "{left}");
        assert!(right.z > 0.99 && right.y < 0.01, "{right}");
        assert_eq!(
            call(&mut server, "quick_mask", json!({"action": "clear"})).expect("clear"),
            json!(false)
        );
        let info = call(&mut server, "info", json!({})).expect("info");
        assert_eq!(
            info["texture_sets"][0]["layers"]
                .as_array()
                .expect("layers")
                .len(),
            1
        );
        let (left, right) = (texel(&server, -0.5), texel(&server, 0.5));
        assert!(left.y > 0.99 && right.z > 0.99, "{left} {right}");
    }

    /// `paint` with `path`: the points are a path's, and the stroke runs along the curve.
    #[test]
    fn paths_are_laid_from_scripts() {
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:split_seam_plane", "resolution": 64}),
        )
        .expect("open");
        let ray = |x: f64, y: f64| json!([x, y, 5.0, 0.0, 0.0, -1.0]);
        let reply = call(
            &mut server,
            "paint",
            json!({"layer": "Layer 1", "path": true, "closed": true, "radius": 0.05,
                   "base_color": "#ff0000",
                   "rays": [ray(-0.6, 0.3), ray(-0.1, 0.7), ray(9.0, 9.0), ray(0.5, 0.4)]}),
        )
        .expect("a path");
        assert_eq!(reply, json!({"points": 4, "on_surface": 3, "path": 0}));
        let info = call(&mut server, "info", json!({})).expect("info");
        let layer = &info["texture_sets"][0]["layers"][0];
        assert_eq!((&layer["strokes"], &layer["paths"]), (&json!(1), &json!(1)));
        {
            let ws = server.session.ws.as_ref().expect("ws");
            let (_, path) = ws.paths()[0];
            assert!(path.closed && path.points.len() == 3);
            let LayerContent::Paint { strokes } = &ws.project.texture_sets[0].layers[0].content
            else {
                panic!("a paint layer");
            };
            // The stroke as it was painted is the stroke made again from its path.
            let again = ws.path_samples(0, path, strokes[0].brush.radius);
            assert_eq!(strokes[0].samples.len(), again.len());
            for (a, b) in strokes[0].samples.iter().zip(&again) {
                assert!(a.position.distance(b.position) < 1e-5);
            }
            assert!(strokes[0].samples.len() > 20);
        }
        // One undo step takes it away.
        call(&mut server, "undo", json!({})).expect("undo");
        let info = call(&mut server, "info", json!({})).expect("info");
        assert_eq!(info["texture_sets"][0]["layers"][0]["strokes"], 0);
        // Points with sizes, opacities and a corner, numbered as they were given (one of them
        // beside the model); a path that erases.
        call(
            &mut server,
            "paint",
            json!({"layer": "Layer 1", "path": true, "radius": 0.05, "base_color": "#ff0000",
                   "point_sizes": [1, 9, 2, 0.5], "point_opacities": [1, 1, 1, 0.25],
                   "corners": [2],
                   "rays": [ray(-0.6, 0.3), ray(9.0, 9.0), ray(-0.1, 0.7), ray(0.5, 0.4)]}),
        )
        .expect("a path");
        call(
            &mut server,
            "paint",
            json!({"layer": "Layer 1", "path": true, "radius": 0.05, "tool": "erase",
                   "rays": [ray(-0.6, 0.3), ray(-0.1, 0.7)]}),
        )
        .expect("a path that erases");
        {
            let ws = server.session.ws.as_ref().expect("ws");
            let points = &ws.paths()[0].1.points;
            let of = |f: fn(&cadmium_painting::PathPoint) -> f32| -> Vec<f32> {
                points.iter().map(f).collect()
            };
            assert_eq!(of(|p| p.size), [1.0, 2.0, 0.5]);
            assert_eq!(of(|p| p.opacity), [1.0, 1.0, 0.25]);
            assert_eq!(points[1].handle, Some(glam::Vec3::ZERO));
            assert!(points[0].handle.is_none() && points[2].handle.is_none());
            let strokes = ws.target_strokes().expect("a paint layer").2;
            assert_eq!(strokes[1].tool, cadmium_painting::Tool::Erase);
            assert!(strokes[1].options.path.is_some());
        }
        // What is not a path.
        for (bad, why) in [
            (
                json!({"layer": "Layer 1", "closed": true, "base_color": "#ff0000",
                       "rays": [ray(0.0, 0.5)]}),
                "path",
            ),
            (
                json!({"layer": "Layer 1", "path": true, "tool": "clone", "source": ray(0.0, 0.5),
                       "rays": [ray(0.0, 0.5)]}),
                "smudge and blur",
            ),
            (
                json!({"layer": "Layer 1", "path": true, "tool": "smudge", "filled": true,
                       "rays": [ray(0.0, 0.5)]}),
                "line of a \u{201c}path\u{201d}",
            ),
            (
                json!({"layer": "Layer 1", "ribbon": "zip", "base_color": "#ff0000",
                       "rays": [ray(0.0, 0.5)]}),
                "for a \u{201c}path\u{201d}",
            ),
            (
                json!({"layer": "Layer 1", "path": true, "ribbon": "zip", "filled": true,
                       "base_color": "#ff0000", "rays": [ray(0.0, 0.5)]}),
                "not both",
            ),
            (
                json!({"layer": "Layer 1", "path": true, "ribbon": {"picture": "zip", "wide": 1},
                       "base_color": "#ff0000", "rays": [ray(0.0, 0.5)]}),
                "wide",
            ),
            (
                json!({"layer": "Layer 1", "path": true, "ribbon": {"picture": "zip", "start": 3},
                       "base_color": "#ff0000", "rays": [ray(0.0, 0.5)]}),
                "\u{201c}start\u{201d} cannot be 3",
            ),
            (
                json!({"layer": "Layer 1", "path": true, "ribbon": "no such thing",
                       "base_color": "#ff0000", "rays": [ray(0.0, 0.5)]}),
                "no such thing",
            ),
            (
                json!({"layer": "Layer 1", "path": true, "image": "x.png",
                       "base_color": "#ff0000", "rays": [ray(0.0, 0.5)]}),
                "",
            ),
            (
                json!({"layer": "Layer 1", "point_sizes": [2], "base_color": "#ff0000",
                       "rays": [ray(0.0, 0.5)]}),
                "for a \u{201c}path\u{201d}",
            ),
            (
                json!({"layer": "Layer 1", "path": true, "point_sizes": [2, 1],
                       "base_color": "#ff0000", "rays": [ray(0.0, 0.5)]}),
                "each of the points",
            ),
            (
                json!({"layer": "Layer 1", "path": true, "point_opacities": [2],
                       "base_color": "#ff0000", "rays": [ray(0.0, 0.5)]}),
                "outside [0, 1]",
            ),
            (
                json!({"layer": "Layer 1", "path": true, "corners": [1],
                       "base_color": "#ff0000", "rays": [ray(0.0, 0.5)]}),
                "corners",
            ),
            (
                json!({"layer": "Layer 1", "path": true, "fill": "triangle",
                       "base_color": "#ff0000", "rays": [ray(0.0, 0.5)]}),
                "fill",
            ),
            (
                json!({"layer": "Layer 1", "path": 1, "base_color": "#ff0000",
                       "rays": [ray(0.0, 0.5)]}),
                "path",
            ),
        ] {
            let e = call(&mut server, "paint", bad.clone()).expect_err("refused");
            assert!(e.contains(why), "{bad}: {e}");
        }
    }

    /// Decals, texts, grids and what is laid along paths.
    #[test]
    fn decals_and_ribbons_are_scriptable() {
        use cadmium_painting::{Component, PathShape, RibbonFit, TextureProjection, Tool, WarpFit};
        let dir = tempfile::tempdir().expect("dir");
        let svg = dir.path().join("badge.svg");
        std::fs::write(
            &svg,
            "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 40 20'><circle cx='10' cy='10' r='9' fill='#e02020'/></svg>",
        )
        .expect("writes");
        let mut server = ScriptServer::new(None);
        let open = json!({"path": "fixture:uv_sphere", "resolution": 128});
        call(&mut server, "open", open).expect("open");
        let front = json!([0, 0, 5, 0, 0, -1]);
        let fill_of = |server: &ScriptServer, layer: &Value| {
            let ws = server.session.ws.as_ref().expect("ws");
            let id = LayerId(layer.as_u64().expect("an id"));
            match &ws.project.texture_sets[0].layer(id).expect("there").content {
                LayerContent::Fill { textures, .. } => textures.clone().expect("pictures"),
                other => panic!("{other:?}"),
            }
        };
        let steps = |server: &ScriptServer| {
            let ws = server.session.ws.as_ref().expect("ws");
            ws.history.undo_len()
        };
        // A picture with colours of its own, looking out of the ball where it was put.
        let before = steps(&server);
        let badge = call(
            &mut server,
            "add_decal",
            json!({"image": svg.display().to_string(), "ray": front, "size": 0.2, "roughness": 0.1}),
        )
        .expect("a decal");
        assert_eq!(steps(&server), before + 1);
        let t = fill_of(&server, &badge);
        assert_eq!(t.shape.expect("a shape").component, Component::Alpha);
        assert!(t.channels.contains_key(&Channel::BaseColor));
        assert_eq!(t.placement.projection, TextureProjection::Planar);
        assert!((t.placement.size - 0.2).abs() < 1e-5);
        assert!((t.placement.turn() * glam::Vec3::Z).z > 0.99);
        // A text over a grid, with a point of it pulled aside.
        let text = call(
            &mut server,
            "add_decal",
            json!({"text": "Hull 7", "ray": front, "size": 0.4, "base_color": "#ffffff",
                   "letter_spacing": 0.1, "turn": 20,
                   "warp": {"columns": 6, "rows": 2, "fit": "wrap",
                            "points": [{"column": 0, "row": 2, "ray": [-0.5, 0.4, 5, 0, 0, -1]}]}}),
        )
        .expect("a text");
        assert_eq!(steps(&server), before + 2);
        let t = fill_of(&server, &text);
        let grid = t.grid().expect("a grid");
        assert_eq!((grid.columns, grid.rows, grid.fit), (6, 2, WarpFit::Wrap));
        assert!(grid.moved);
        // (In model sizes: the ball is 2 wide, so its size is its bounds' diagonal.)
        let at = grid.points[grid.index(0, 2)].position;
        assert!((at[0] / at[1] + 0.5 / 0.4).abs() < 0.02, "{at:?}");
        let info = call(&mut server, "info", json!({})).expect("info");
        let layers = &info["texture_sets"][0]["layers"];
        assert_eq!(layers[0]["text"], "Hull 7");
        assert_eq!(layers[0]["name"], "Hull 7");
        assert_eq!(layers[0]["kind"], "decal");
        // Each change of the text is a step of its own.
        let wide = grid.size[0];
        let more = json!({"layer": text, "text": "Hull 7 of 12", "italic": false});
        call(&mut server, "set_text", more).expect("changed");
        call(
            &mut server,
            "set_text",
            json!({"layer": text, "outline": 0.05}),
        )
        .expect("changed");
        assert_eq!(steps(&server), before + 4);
        let t = fill_of(&server, &text);
        assert!(t.grid().expect("a grid").size[0] > 1.5 * wide);
        // The grid of a fill: laid anew, sized, and gone with another projection.
        call(
            &mut server,
            "set_fill",
            json!({"layer": text, "warp": {"fit": "project", "size": [0.3, 0.1], "lay": true}}),
        )
        .expect("laid");
        let t = fill_of(&server, &text);
        let grid = t.grid().expect("a grid");
        assert!(!grid.moved && grid.fit == WarpFit::Project && grid.size == [0.3, 0.1]);
        let flat = json!({"layer": text, "placement": {"projection": "planar"}});
        call(&mut server, "set_fill", flat).expect("flat");
        let t = fill_of(&server, &text);
        assert!(t.grid().is_none());
        assert!((t.placement.size - 0.3).abs() < 1e-5);
        // The shape by itself, and in a mask.
        let plain = json!({"layer": text, "shape": null});
        call(&mut server, "set_fill", plain).expect("everywhere");
        call(
            &mut server,
            "set_fill",
            json!({"layer": badge, "shape": "star"}),
        )
        .expect("a star");
        assert_eq!(
            fill_of(&server, &badge).shape.expect("a shape").component,
            Component::Color
        );
        let mask = call(
            &mut server,
            "add_effect",
            json!({"layer": badge, "kind": "picture", "texture": "canvas",
                   "warp": {"columns": 2, "rows": 2, "size": [0.5, 0.5]}}),
        )
        .expect("a warped picture in the mask");
        call(
            &mut server,
            "set_effect",
            json!({"layer": badge, "effect": mask, "warp": {"depth": 0.2}}),
        )
        .expect("deeper");
        {
            // Pasted on another layer it is the picture it was, and can be saved.
            let ws = server.session.ws.as_mut().expect("ws");
            let from = LayerId(badge.as_u64().expect("an id"));
            let to = ws.new_id();
            let layer = cadmium_document::Layer::paint(to, "Other");
            ws.insert_layer("Insert", layer).expect("another layer");
            let copied = ws.copy_mask(from).expect("copied");
            ws.paste_mask(&copied, &[to]).expect("pasted");
            let set = &ws.project.texture_sets[ws.active_set];
            let mask = set.layer(to).and_then(|l| l.mask.as_ref()).expect("a mask");
            assert!(matches!(
                mask.effects[0].kind,
                MaskEffectKind::Texture { .. }
            ));
            let (project, mesh, sources) = ws.snapshot();
            cadmium_project_io::to_bytes_with(&project, mesh.as_deref(), &sources)
                .expect("it can be saved");
            ws.undo().expect("undone");
            ws.undo().expect("undone");
        }
        {
            let ws = server.session.ws.as_ref().expect("ws");
            let id = LayerId(badge.as_u64().expect("an id"));
            let layer = ws.project.texture_sets[0].layer(id).expect("there");
            let effect = &layer.mask.as_ref().expect("a mask").effects[0];
            let MaskEffectKind::Texture { warp: Some(g), .. } = &effect.kind else {
                panic!("{effect:?}");
            };
            assert_eq!((g.columns, g.depth, g.size), (2, 0.2, [0.5, 0.5]));
        }
        // Along a path: a ribbon, a text, what it goes round, and tools that move paint.
        let ray = |x: f64, y: f64| json!([x, y, 5, 0, 0, -1]);
        let way = json!([ray(-0.5, 0.0), ray(0.0, 0.3), ray(0.5, 0.0)]);
        let mut paint = |more: Value| {
            let mut p = json!({"layer": "Layer 1", "path": true, "radius": 0.1, "rays": way});
            for (k, v) in more.as_object().expect("an object") {
                p[k] = v.clone();
            }
            call(&mut server, "paint", p.clone()).unwrap_or_else(|e| panic!("{p}: {e}"))["path"]
                .clone()
        };
        paint(json!({"base_color": "#ff0000", "filled": true}));
        paint(json!({"base_color": "#ff0000", "height": 0.5,
                     "ribbon": {"picture": "zip", "stretch": 2, "flip": [true, false]}}));
        let said = paint(json!({"base_color": "#ffffff", "ribbon": {"text": "Danger"}}));
        paint(json!({"tool": "smudge"}));
        paint(json!({"tool": "blur"}));
        call(
            &mut server,
            "set_text",
            json!({"layer": "Layer 1", "path": said, "text": "Danger!"}),
        )
        .expect("changed");
        let e = call(
            &mut server,
            "set_text",
            json!({"layer": "Layer 1", "path": 0, "text": "Danger!"}),
        )
        .expect_err("it is filled");
        assert!(e.contains("no text along it"), "{e}");
        let ws = server.session.ws.as_ref().expect("ws");
        let set = &ws.project.texture_sets[0];
        let LayerContent::Paint { strokes } = &set.layers[0].content else {
            panic!("a paint layer");
        };
        let shapes: Vec<PathShape> = strokes
            .iter()
            .map(|s| s.options.path.as_ref().expect("a path").shape)
            .collect();
        assert_eq!(shapes[0], PathShape::Fill);
        let PathShape::Ribbon { ribbon } = shapes[1] else {
            panic!("{shapes:?}");
        };
        assert_eq!((ribbon.stretch, ribbon.flip), (2.0, [true, false]));
        let PathShape::Ribbon { ribbon } = shapes[2] else {
            panic!("{shapes:?}");
        };
        assert_eq!((ribbon.fit, ribbon.colors), (RibbonFit::Once, false));
        assert_eq!(
            ws.path_text(2).map(|t| t.1.text).as_deref(),
            Some("Danger!")
        );
        assert_eq!(
            (strokes[3].tool, strokes[4].tool),
            (Tool::Smudge, Tool::Blur)
        );
        ws.project.validate().expect("sound");
        // A decal goes along in a material file, with its picture: into another project, and there
        // its text can still be changed.
        let file = dir.path().join("sign.cdmat").display().to_string();
        let sign = json!({"text": "Sign", "ray": front, "base_color": "#ffffff", "warp": {}});
        let sign = call(&mut server, "add_decal", sign).expect("a sign");
        call(
            &mut server,
            "save_material",
            json!({"layer": sign, "path": file}),
        )
        .expect("saved");
        let mut other = ScriptServer::new(None);
        call(
            &mut other,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        let there = call(&mut other, "load_material", json!({"path": file})).expect("loaded");
        assert!(fill_of(&other, &there).grid().is_some());
        let changed = json!({"layer": there, "text": "Signs"});
        call(&mut other, "set_text", changed).expect("changed");
        assert!(
            call(&mut server, "fonts", json!({}))
                .expect("fonts")
                .get("Ubuntu")
                .is_some()
        );
        // What is wrong is said, and changes nothing.
        let before = steps(&server);
        for (method, bad, why) in [
            (
                "add_decal",
                json!({"ray": front}),
                "\u{201c}image\u{201d} or a \u{201c}text\u{201d}",
            ),
            (
                "add_decal",
                json!({"text": "A", "base_color": "#ffffff"}),
                "\u{201c}ray\u{201d} or a \u{201c}uv\u{201d}",
            ),
            (
                "add_decal",
                json!({"text": "A", "ray": front}),
                "nothing to paint",
            ),
            (
                "add_decal",
                json!({"text": " ", "ray": front, "base_color": "#ffffff"}),
                "empty",
            ),
            (
                "add_decal",
                json!({"text": "A", "ray": [9, 9, 9, 0, 0, 1], "base_color": "#ffffff"}),
                "not on the model",
            ),
            (
                "add_decal",
                json!({"text": "A", "ray": front, "base_color": "#ffffff", "font": "No Such Font"}),
                "fonts",
            ),
            (
                "add_decal",
                json!({"image": "nowhere.svg", "ray": front}),
                "nowhere.svg",
            ),
            (
                "add_decal",
                json!({"image": svg.display().to_string(), "ray": front, "outline": 0.1}),
                "for a \u{201c}text\u{201d}",
            ),
            ("set_text", json!({"layer": badge, "text": "A"}), "no text"),
            (
                "set_fill",
                json!({"layer": badge, "warp": {"columns": 99}}),
                "outside [1, 16]",
            ),
            (
                "set_fill",
                json!({"layer": badge, "warp": {"colums": 3}}),
                "colums",
            ),
            (
                "set_fill",
                json!({"layer": badge, "warp": {"columns": 3},
                       "placement": {"projection": "uv"}}),
                "projection \u{201c}warp\u{201d}",
            ),
            (
                "set_fill",
                json!({"layer": badge, "warp": {"points": [{"column": 0}]}}),
                "\u{201c}row\u{201d}",
            ),
        ] {
            let e = call(&mut server, method, bad.clone()).expect_err("refused");
            assert!(e.contains(why), "{method} {bad}: {e}");
        }
        assert_eq!(steps(&server), before);
    }

    /// The channels beyond the usual ones, what a surface is like, the view, and pictures of it.
    #[test]
    fn surfaces_and_the_view_are_scriptable() {
        let dir = tempfile::tempdir().expect("dir");
        let mut server = ScriptServer::new(None);
        let open = json!({"path": "fixture:uv_sphere", "resolution": 64});
        call(&mut server, "open", open).expect("open");
        let channels = [
            "Base Color",
            "Roughness",
            "Metallic",
            "Normal",
            "Height",
            "Coat",
            "Coat Color",
            "Subsurface",
        ];
        call(&mut server, "set_channels", json!({"channels": channels})).expect("channels");
        let layer = call(
            &mut server,
            "add_layer",
            json!({"kind": "fill", "name": "Lacquer"}),
        );
        let layer = layer.expect("a fill");
        let fill =
            |values: Value| json!({"layer": layer, "base_color": "#204080", "values": values});
        let good = fill(json!({"Coat": 0.75, "coat_color": "#ff8000"}));
        call(&mut server, "set_fill", good).expect("filled");
        let composite = |server: &ScriptServer, c: Channel| {
            let ws = server.session.ws.as_ref().expect("ws");
            ws.evaluators[0].composite(ws.stack(0), c)[64 * 32 + 32]
        };
        assert!((composite(&server, Channel::Coat).x - 0.75).abs() < 1e-3);
        let color = composite(&server, Channel::CoatColor);
        assert!(
            (color.x - 1.0).abs() < 1e-3 && (0.2..0.23).contains(&color.y),
            "{color}"
        );
        for (bad, why) in [
            (json!({"Lacquer": 1.0}), "Lacquer"),
            (json!({"Coat": "#ff0000"}), "Coat"),
            (json!({"Coat Color": 0.5}), "Coat Color"),
        ] {
            let e = call(&mut server, "set_fill", fill(bad.clone())).expect_err("refused");
            assert!(e.contains(why), "{bad}: {e}");
        }
        // A stroke of them.
        let stroke = json!({"layer": "Layer 1", "rays": [[0, 0, 5, 0, 0, -1]], "radius": 0.5,
            "values": {"Subsurface": 1.0}});
        call(&mut server, "paint", stroke).expect("painted");
        let ws = server.session.ws.as_ref().expect("ws");
        let painted = ws.evaluators[0].composite(ws.stack(0), Channel::Subsurface);
        assert!(painted.iter().any(|v| v.x > 0.9) && painted.iter().any(|v| v.x < 0.01));

        // What the surface is like: undone as one step, and said by `info`.
        let surface = |server: &ScriptServer| {
            server.session.ws.as_ref().expect("ws").project.texture_sets[0].surface
        };
        let plain = surface(&server);
        let set = json!({"ior": 1.33, "thin_walled": true, "opacity": "cutout"});
        call(&mut server, "set_surface", set).expect("set");
        assert_eq!(
            (surface(&server).ior, surface(&server).thin_walled),
            (1.33, true)
        );
        let info = call(&mut server, "info", json!({})).expect("info");
        assert!(
            (info["texture_sets"][0]["surface"]["ior"]
                .as_f64()
                .expect("said")
                - 1.33)
                .abs()
                < 1e-5
        );
        call(&mut server, "undo", json!({})).expect("undone");
        assert_eq!(surface(&server), plain);
        for bad in [json!({"ior": "glass"}), json!({"shine": 1.0})] {
            assert!(
                call(&mut server, "set_surface", bad.clone()).is_err(),
                "{bad}"
            );
            assert_eq!(surface(&server), plain);
        }

        // The view.
        let view = json!({"exposure": 1.5, "mode": "Coat",
            "effects": {"on": true, "bloom": {"on": true, "strength": 0.7}},
            "display": {"transform": "agx"}});
        let now = call(&mut server, "set_view", view).expect("set");
        assert_eq!(
            (&now["mode"], &now["exposure"]),
            (&json!("Coat"), &json!(1.5))
        );
        assert!((now["effects"]["bloom"]["strength"].as_f64().expect("said") - 0.7).abs() < 1e-5);
        let baked = json!({"mode": "curvature (baked)"});
        let now = call(&mut server, "set_view", baked).expect("a baked map");
        assert_eq!(now["mode"], "Curvature (baked)");
        for bad in [
            json!({"effects": {"blom": {}}}),
            json!({"mode": "Coats"}),
            json!({"display": {"transform": "pretty"}}),
        ] {
            assert!(call(&mut server, "set_view", bad.clone()).is_err(), "{bad}");
        }
        call(&mut server, "set_view", json!({"reset": true})).expect("as ever");
        assert!(!server.session.settings.effects.on);

        // A picture of it, traced without a graphics card.
        let path = dir.path().join("lacquer.png");
        let render = json!({"path": path, "width": 48, "height": 40, "samples": 8, "bounces": 3,
            "transparent": true, "camera": {"eye": [0, 0, 4], "target": [0, 0, 0]}});
        call(&mut server, "render", render).expect("a picture");
        let bytes = std::fs::read(&path).expect("written");
        let (w, h, rgba) = cadmium_image_io::decode_rgba8(&bytes).expect("a picture");
        assert_eq!((w, h), (48, 40));
        let at = |x: usize, y: usize| &rgba[(y * 48 + x) * 4..][..4];
        let (middle, corner) = (at(24, 20), at(0, 0));
        assert!(
            middle[3] > 252 && middle[2] > 25,
            "the ball is there: {middle:?}"
        );
        assert_eq!(corner[3], 0, "nothing is behind it");
        // Without samples it is drawn, which takes a graphics card.
        let drawn = json!({"path": path, "width": 48, "height": 40});
        let e = call(&mut server, "render", drawn).expect_err("no card");
        assert!(e.contains("graphics card"), "{e}");
    }

    /// Pictures in fills and masks, and a material made of image files.
    #[test]
    fn pictures_and_materials_are_scriptable() {
        use cadmium_image_io::{RawImage, RawPixels, encode_png_raw};
        use cadmium_painting::{Component, TextureProjection};
        let dir = tempfile::tempdir().expect("dir");
        let image = |name: &str, rgb: [u8; 3]| {
            let bytes = encode_png_raw(&RawImage {
                width: 8,
                height: 8,
                components: 3,
                pixels: RawPixels::U8(rgb.repeat(64)),
            })
            .expect("a PNG");
            let path = dir.path().join(format!("{name}.png"));
            std::fs::write(&path, bytes).expect("writes");
            path.display().to_string()
        };
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        let layer = call(
            &mut server,
            "add_layer",
            json!({"kind": "fill", "name": "Wood"}),
        )
        .expect("a fill");
        let set_fill = |server: &mut ScriptServer, params: Value| {
            let mut p = json!({"layer": layer});
            for (k, v) in params.as_object().expect("an object") {
                p[k] = v.clone();
            }
            call(server, "set_fill", p)
        };
        let content = |server: &ScriptServer| {
            let ws = server.session.ws.as_ref().expect("ws");
            let set = &ws.project.texture_sets[0];
            match &set.layers.last().expect("a layer").content {
                LayerContent::Fill { textures, .. } => textures.clone(),
                _ => panic!("a fill"),
            }
        };
        let red = image("red", [255, 0, 0]);
        set_fill(
            &mut server,
            json!({"textures": {
                       "base_color": {"texture": "wood grain", "low": "#201000", "high": "#a06030"},
                       "roughness": {"texture": red, "component": "red", "low": 0.2, "high": 0.9},
                       "normal": {"texture": red, "strength": 0.5, "directx": true}},
                   "placement": {"projection": "planar", "size": 0.5, "turn_deg": [0, 90, 0],
                                 "repeat": "mirror"}}),
        )
        .expect("pictures");
        let t = content(&server).expect("pictures");
        assert_eq!(t.channels.len(), 3);
        assert_eq!(t.channels[&Channel::Roughness].component, Component::Red);
        assert_eq!(t.channels[&Channel::Normal].high, [0.5, -0.5, 1.0]);
        assert_eq!(t.placement.projection, TextureProjection::Planar);
        assert_eq!(t.placement.turn_deg, [0.0, 90.0, 0.0]);
        // The image is in the project, and named from there on.
        set_fill(
            &mut server,
            json!({"textures": {"normal": null, "metallic": "red"},
                   "placement": {"projection": "uv", "repeats": 4}, "clear": ["roughness"]}),
        )
        .expect("changed");
        let t = content(&server).expect("pictures");
        let left: Vec<Channel> = t.channels.keys().copied().collect();
        assert_eq!(left, [Channel::BaseColor, Channel::Metallic]);
        assert!((t.placement.size - 0.25).abs() < 1e-6);
        for (bad, why) in [
            (
                json!({"textures": {"roughness": "no such file"}}),
                "no such file",
            ),
            (json!({"textures": {"smell": "red"}}), "smell"),
            (
                json!({"textures": {"roughness": {"component": "red"}}}),
                "needs its",
            ),
            (
                json!({"textures": {"roughness": {"texture": "red", "strength": 1}}}),
                "normal maps",
            ),
            (
                json!({"textures": {"roughness": {"texture": "red", "colour": 1}}}),
                "no \u{201c}colour\u{201d}",
            ),
            (json!({"placement": {"size": -1}}), "size"),
            (json!({"placement": {"sise": 1}}), "no \u{201c}sise\u{201d}"),
            (json!({"placement": {"projection": "spiral"}}), "projection"),
            (json!({"placement": {"repeats": 0}}), "above 0"),
        ] {
            let e = set_fill(&mut server, bad.clone()).expect_err("refused");
            assert!(e.contains(why), "{bad}: {e}");
        }
        // In a mask.
        let effect = call(
            &mut server,
            "add_effect",
            json!({"layer": layer, "kind": "picture", "blend": "Multiply",
                   "texture": {"texture": "concrete", "invert": true},
                   "placement": {"size": 0.3}}),
        )
        .expect("a picture");
        call(
            &mut server,
            "set_effect",
            json!({"layer": layer, "effect": effect, "placement": {"blend": 0.9}}),
        )
        .expect("changed");
        let mask = call(&mut server, "mask", json!({"layer": layer})).expect("the mask");
        let kind = &mask["effects"][0]["kind"];
        let kind = kind.get("texture").unwrap_or(kind);
        assert!(kind.to_string().contains("concrete"), "{mask}");
        for (bad, why) in [
            (json!({"layer": layer, "kind": "picture"}), "texture"),
            (
                json!({"layer": layer, "kind": "picture", "texture": "concrete",
                       "placement": {"blend": 3}}),
                "blend",
            ),
        ] {
            let e = call(&mut server, "add_effect", bad.clone()).expect_err("refused");
            assert!(e.contains(why), "{bad}: {e}");
        }
        // A material of its files.
        let files = [
            image("Brick_Color", [120, 60, 40]),
            image("Brick_ORM", [250, 128, 0]),
            image("Brick_Preview", [0, 0, 1]),
        ];
        let m = call(
            &mut server,
            "import_material",
            json!({"files": files, "placement": {"projection": "uv", "size": 1}}),
        )
        .expect("a material");
        assert_eq!(m["name"], "Brick");
        assert_eq!(m["left_out"], json!(["Brick_Preview"]));
        assert_eq!(m["channels"].as_array().map(Vec::len), Some(4));
        let ws = server.session.ws.as_ref().expect("ws");
        let set = &ws.project.texture_sets[0];
        let v = ws.evaluators[0].composite(set, Channel::Roughness)[0].x;
        assert!((v - 128.0 / 255.0).abs() < 1e-3);
        assert!(set.channels.contains(&Channel::AmbientOcclusion));
        call(
            &mut server,
            "set_channels",
            json!({"channels": ["Base Color", "roughness"]}),
        )
        .expect("channels");
        let info = call(&mut server, "info", json!({})).expect("info");
        assert_eq!(
            info["texture_sets"][0]["channels"],
            json!(["BaseColor", "Roughness"])
        );
        assert!(call(&mut server, "set_channels", json!({"channels": []})).is_err());
    }

    #[test]
    fn channels_of_the_projects_own_from_scripts() {
        let mut server = ScriptServer::new(None);
        let s = &mut server;
        call(s, "open", json!({"path": "fixture:cube", "resolution": 64})).expect("open");
        let add = |s: &mut ScriptServer, p: Value| call(s, "add_channel", p);
        let wet = add(s, json!({"name": "Wetness"})).expect("added");
        let team = add(s, json!({"name": "Team Colour", "kind": "color"})).expect("added");
        assert_eq!((wet, team), (json!("custom_1"), json!("custom_color_1")));
        assert!(add(s, json!({"name": "wetness"})).is_err(), "there is one");
        assert!(add(s, json!({"kind": "vector"})).is_err());
        let info = call(s, "info", json!({})).expect("info");
        assert_eq!(info["own_channels"]["custom_1"], "Wetness");
        let channels = info["texture_sets"][0]["channels"]
            .as_array()
            .expect("list");
        assert!(channels.contains(&json!("Team Colour")), "{channels:?}");

        // Filled, painted, mixed, filtered and masked by, under its name.
        let fill = call(s, "add_layer", json!({"kind": "fill", "name": "Rain"})).expect("fill");
        let values = json!({"layer": fill, "values": {"Wetness": 0.4, "team colour": "#ff0000"}});
        call(s, "set_fill", values).expect("filled");
        let paint =
            call(s, "add_layer", json!({"kind": "paint", "name": "Puddle"})).expect("paint");
        let stroke = json!({"layer": paint, "rays": [[0, 0, 5, 0, 0, -1]], "size": 0.2,
                            "hardness": 1.0, "values": {"wetness": 1.0}});
        call(s, "paint", stroke).expect("painted");
        let blur = json!({"kind": "filter", "filter": "blur", "name": "Soak"});
        let soak = call(s, "add_layer", blur).expect("filter");
        let blur = json!({"layer": soak, "channels": ["Wetness"], "radius": 0.02});
        call(s, "set_filter", blur).expect("set");
        let mix = json!({"layer": fill, "channel": "Team Colour", "opacity": 0.5});
        call(s, "set_layer", mix).expect("mixed");
        let dark = call(s, "add_layer", json!({"kind": "fill", "name": "Dark"})).expect("fill");
        call(s, "set_fill", json!({"layer": dark, "roughness": 0.1})).expect("filled");
        let anchor = json!({"layer": dark, "target": soak, "stack": true, "channel": "Wetness"});
        call(s, "add_anchor", anchor).expect("anchored");
        let at = |s: &ScriptServer, c: Channel| -> Vec<glam::Vec4> {
            let ws = s.session.ws.as_ref().expect("open");
            ws.evaluators[0].composite(ws.stack(0), c)
        };
        let wetness: Vec<f32> = at(s, Channel::Custom1).iter().map(|v| v.x).collect();
        let most = wetness.iter().copied().fold(0.0, f32::max);
        assert!(
            (wetness[5] - 0.4).abs() < 1e-3 && most > 0.8,
            "{} {most}",
            wetness[5]
        );
        assert!((at(s, Channel::CustomColor1)[5].x - 0.5).abs() < 1e-3);
        let rough: Vec<f32> = at(s, Channel::Roughness).iter().map(|v| v.x).collect();
        let k = wetness.iter().position(|w| *w == most).expect("there");
        assert!(
            rough[k] < rough[5] - 0.1,
            "drier is rougher: {} {}",
            rough[k],
            rough[5]
        );
        // A graph that reads and gives it; the channel comes by itself where it is laid.
        let graph = json!({"name": "Dry", "nodes": [
            {"id": 1, "kind": "below", "channel": "Wetness"},
            {"id": 2, "kind": "math", "op": "invert", "inputs": {"a": {"node": 1}}},
            {"id": 3, "kind": "output", "channel": "Wetness", "inputs": {"value": {"node": 2}}},
        ]});
        call(s, "set_graph", json!({"definition": graph})).expect("made");
        let dry = json!({"kind": "graph", "graph": "Dry"});
        let dry = call(s, "add_layer", dry).expect("laid");
        let now = at(s, Channel::Custom1);
        assert!((now[5].x - 0.6).abs() < 1e-3, "{}", now[5].x);
        call(s, "delete_layer", json!({"layer": dry})).expect("gone");

        // Files are called after it, and the list beside them names it.
        let dir = tempfile::tempdir().expect("dir");
        let folder = dir.path().join("out").display().to_string();
        let export = json!({"folder": folder, "preset": "Separate maps", "sets": ["Side"]});
        let report = call(s, "export", export.clone()).expect("exported");
        let files = report["files"].as_array().expect("files");
        let file = |name: &str| {
            let is = |f: &&Value| f["path"].as_str().is_some_and(|p| p.contains(name));
            files
                .iter()
                .find(is)
                .cloned()
                .unwrap_or_else(|| panic!("no {name}: {files:?}"))
        };
        assert_eq!(file("_Wetness")["components"], json!(["Wetness"]));
        assert_eq!(file("_TeamColour")["components"][0], "Team Colour R");
        call(s, "set_view", json!({"mode": "Wetness"})).expect("seen");
        // Another name, and none; the files' own names always work.
        call(
            s,
            "name_channel",
            json!({"channel": "Wetness", "name": "Damp"}),
        )
        .expect("named");
        call(
            s,
            "set_fill",
            json!({"layer": fill, "values": {"Damp": 0.2}}),
        )
        .expect("filled");
        call(
            s,
            "set_fill",
            json!({"layer": fill, "values": {"custom_1": 0.3}}),
        )
        .expect("filled");
        let old = json!({"layer": fill, "values": {"Wetness": 0.2}});
        assert!(
            call(s, "set_fill", old).is_err(),
            "it is not called that any more"
        );
        call(s, "remove_channel", json!({"channel": "Damp"})).expect("removed");
        call(s, "remove_channel", json!({"channel": "custom_color_1"})).expect("removed");
        let info = call(s, "info", json!({})).expect("info");
        assert_eq!(info["own_channels"], json!({}));
        for _ in 0..40 {
            call(s, "undo", json!({})).expect("undo");
        }
        let ws = s.session.ws.as_ref().expect("open");
        assert!(ws.project.channel_names.is_empty() && ws.project.graphs.is_empty());
    }

    #[test]
    fn graphs_are_made_changed_and_used_from_scripts() {
        let mut server = ScriptServer::new(None);
        let s = &mut server;
        call(s, "open", json!({"path": "fixture:cube", "resolution": 64})).expect("open");
        let all = call(s, "graphs", json!({})).expect("graphs");
        assert_eq!(all["project"], json!([]));
        let ready = all["built_in"].as_array().expect("list");
        assert!(ready.len() >= 30);
        let wall = ready.iter().find(|g| g["name"] == "Brick Wall");
        let wall = wall.expect("there");
        assert!(
            wall["gives"]
                .as_array()
                .expect("list")
                .contains(&json!("base_color"))
        );
        // Every kind of node says what it takes, so that a graph can be written by hand.
        let kinds = call(s, "node_kinds", json!({})).expect("kinds");
        let kind = |name: &str| {
            let all = kinds.as_array().expect("list");
            all.iter().find(|k| k["kind"] == name).cloned().expect(name)
        };
        assert_eq!(kind("noise")["outputs"][0]["kind"], "value");
        assert!(kind("blend")["settings"].get("mode").is_some());

        // A ready-made one as a layer, its parameters set by key or by name.
        let layer = call(
            s,
            "add_layer",
            json!({"kind": "graph", "graph": "Brick Wall"}),
        );
        let layer = layer.expect("added");
        let set = |s: &mut ScriptServer, more: Value| {
            let mut p = json!({"layer": layer});
            for (k, v) in more.as_object().expect("object") {
                p[k] = v.clone();
            }
            call(s, "set_fill", p)
        };
        let color = |s: &ScriptServer| {
            let ws = s.session.ws.as_ref().expect("open");
            ws.evaluators[0].composite(ws.stack(0), Channel::BaseColor)
        };
        let before = color(s);
        set(
            s,
            json!({"graph_values": {"columns": 9, "mortar": "#00ff00"}, "graph_seed": 3}),
        )
        .expect("set");
        let after = color(s);
        assert_ne!(before, after);
        assert!(after.iter().any(|c| c.y > 0.9 && c.x < 0.1), "green mortar");
        let e = set(s, json!({"graph_values": {"colums": 9}})).expect_err("no such one");
        assert!(e.contains("colums") && e.contains("columns"), "{e}");
        let info = call(s, "graphs", json!({})).expect("graphs");
        let used = &info["project"][0]["used_by"][0];
        assert_eq!((&used["set"], &used["layer"]), (&json!("Side"), &layer));

        // One written by hand: nodes without places are laid out; its wires are checked.
        let dots = json!({
            "name": "Dots",
            "params": [{"key": "size", "name": "Size", "kind": "value", "default": [0.5, 0.5, 0.5],
                        "min": 0.0, "max": 1.0}],
            "nodes": [
                {"id": 1, "kind": "parameter", "key": "size"},
                {"id": 2, "kind": "shapes", "shape": "circle",
                 "inputs": {"count": 4, "size": {"node": 1}}},
                {"id": 3, "kind": "output", "channel": null, "inputs": {"value": {"node": 2}}},
            ],
        });
        let id = call(s, "set_graph", json!({"definition": dots})).expect("made");
        let made = call(s, "get_graph", json!({"graph": "dots"})).expect("there");
        assert_eq!(made["id"], id);
        assert_ne!(made["nodes"][0]["at"], made["nodes"][2]["at"]);
        let mut round = dots.clone();
        round["nodes"][1]["inputs"]["size"] = json!({"node": 3});
        assert!(call(s, "set_graph", json!({"graph": id, "definition": round})).is_err());
        let node = json!({"graph": id, "node": 2, "settings": {"shape": "square"},
                          "inputs": {"count": 8}});
        call(s, "set_node", node).expect("changed");
        let made = call(s, "get_graph", json!({"graph": id})).expect("there");
        assert_eq!(made["nodes"][1]["shape"], "square");
        assert_eq!(made["nodes"][1]["inputs"]["count"], 8.0);
        assert!(
            made["nodes"][1]["inputs"]["size"].is_object(),
            "the rest stays"
        );
        for bad in [
            json!({"graph": id, "node": 2, "inputs": {"wors": 8}}),
            json!({"graph": id, "node": 2, "settings": {"shape": "potato"}}),
            json!({"graph": id, "node": 7}),
            json!({"graph": "nothing", "node": 2}),
        ] {
            assert!(call(s, "set_node", bad.clone()).is_err(), "{bad}");
        }

        // As a mask, laid by the UVs; then neither can be removed while it is used.
        call(s, "add_mask", json!({"layer": layer, "base": "black"})).expect("mask");
        let effect = json!({"layer": layer, "kind": "graph", "graph": "Dots",
                            "values": {"size": 0.8}, "seed": 2,
                            "placement": {"projection": "uv", "size": 0.5}});
        call(s, "add_effect", effect).expect("effect");
        assert_ne!(color(s), after);
        let e = call(s, "remove_graph", json!({"graph": "Dots"})).expect_err("used");
        assert!(e.contains("Brick Wall"), "it says by what: {e}");
        call(s, "remove_mask", json!({"layer": layer})).expect("gone");
        call(s, "remove_graph", json!({"graph": "Dots"})).expect("removed");
        set(s, json!({"graph": null})).expect("without");
        call(s, "remove_graph", json!({"graph": "Brick Wall"})).expect("removed");
        let info = call(s, "graphs", json!({})).expect("graphs");
        assert_eq!(info["project"], json!([]));
    }

    #[test]
    fn parts_and_cameras_from_scripts() {
        let mut server = ScriptServer::new(None);
        call(&mut server, "open", json!({"path": "fixture:cube"})).expect("open");
        let info = |s: &mut ScriptServer| call(s, "info", json!({})).expect("info");
        let before = info(&mut server);
        let set = before["texture_sets"][0]["name"].clone();
        let object = before["objects"][0]["path"].clone();
        assert_eq!(before["texture_sets"][0]["hidden"], json!(false));
        assert_eq!(before["cameras"], json!([]));
        call(&mut server, "hide", json!({"sets": [set]})).expect("hidden");
        call(&mut server, "hide", json!({"objects": [object]})).expect("hidden");
        let now = info(&mut server);
        assert_eq!(now["texture_sets"][0]["hidden"], json!(true));
        assert_eq!(now["objects"][0]["hidden"], json!(true));
        call(&mut server, "show", json!({"objects": [object]})).expect("shown");
        assert_eq!(info(&mut server)["objects"][0]["hidden"], json!(false));
        call(&mut server, "show", json!({"sets": [set], "only": true})).expect("alone");
        let now = info(&mut server);
        assert_eq!(now["texture_sets"][0]["hidden"], json!(false));
        assert_eq!(now["texture_sets"][1]["hidden"], json!(true));
        call(&mut server, "show", json!({})).expect("all");
        assert_eq!(info(&mut server)["texture_sets"][1]["hidden"], json!(false));
        for bad in [
            json!({}),
            json!({"sets": ["Nope"]}),
            json!({"objects": ["Nope"]}),
        ] {
            assert!(call(&mut server, "hide", bad).is_err());
        }
        // Cameras.
        let at = json!({"eye": [0, 0, 5], "target": [0, 0, 1], "fov": 30, "name": "Close"});
        assert_eq!(
            call(&mut server, "add_camera", at.clone()),
            Ok(json!("Close"))
        );
        assert_eq!(call(&mut server, "add_camera", at), Ok(json!("Close 2")));
        let plan = json!({"eye": [0, 9, 0], "target": [0, 0, 0], "height": 3});
        call(&mut server, "add_camera", plan).expect("camera");
        let cameras = info(&mut server)["cameras"].clone();
        let near = |v: &Value, want: f64| (v.as_f64().expect("number") - want).abs() < 1e-3;
        assert!(near(&cameras[0]["eye"][2], 5.0) && near(&cameras[0]["fov"], 30.0));
        assert_eq!(cameras[0]["height"], Value::Null);
        assert!(near(&cameras[2]["height"], 3.0), "{}", cameras[2]);
        call(&mut server, "delete_camera", json!({"name": "Close"})).expect("deleted");
        assert_eq!(
            info(&mut server)["cameras"].as_array().map(Vec::len),
            Some(2)
        );
        for (method, bad) in [
            ("delete_camera", json!({"name": "Close"})),
            ("add_camera", json!({"eye": [0, 0, 1], "target": [0, 0, 1]})),
            (
                "add_camera",
                json!({"eye": [0, 0, 1], "target": [0, 0, 0], "fov": 200}),
            ),
            (
                "add_camera",
                json!({"eye": [0, 0, 1], "target": [0, 0, 0], "height": 0}),
            ),
        ] {
            assert!(call(&mut server, method, bad).is_err(), "{method}");
        }
    }

    /// `paint` with a brush of the shelf, and with the parts of one given by themselves.
    #[test]
    fn brushes_of_the_shelf_paint_from_scripts() {
        use cadmium_painting::{BrushAlpha, BuiltinAlpha};
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:split_seam_plane", "resolution": 64}),
        )
        .expect("open");
        let listed = call(&mut server, "brushes", json!({})).expect("the brushes");
        let names: Vec<&str> = listed
            .as_object()
            .expect("groups")
            .values()
            .flat_map(|g| g.as_array().expect("names"))
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(
            names.len(),
            crate::brush_library::builtin_brush_presets().len()
        );
        assert!(
            listed["Damage"]
                .as_array()
                .is_some_and(|l| l.contains(&json!("Cracks")))
        );
        let rays = json!([[-0.6, 0.5, 5, 0, 0, -1], [0.6, 0.5, 5, 0, 0, -1]]);
        let mut paint = |params: Value| -> Result<cadmium_painting::Stroke, String> {
            let mut p = json!({"layer": "Layer 1", "rays": rays, "roughness": 0.1});
            for (k, v) in params.as_object().expect("an object") {
                p[k] = v.clone();
            }
            call(&mut server, "paint", p)?;
            let ws = server.session.ws.as_ref().expect("ws");
            Ok(ws
                .target_strokes()
                .expect("strokes")
                .2
                .last()
                .expect("a stroke")
                .clone())
        };
        // Every brush paints; what else is given changes it.
        let dry = paint(json!({"brush": "dry BRUSH"})).expect("a dry brush");
        assert_eq!(dry.brush.alpha, BrushAlpha::Builtin(BuiltinAlpha::DryBrush));
        assert_eq!(
            dry.brush.grain.texture,
            BrushAlpha::Builtin(BuiltinAlpha::Canvas)
        );
        assert!(dry.brush.tapers_out());
        let own = paint(json!({"brush": "Dry brush", "radius": 0.2, "grain": "none",
                               "opacity_fade_out": 0, "vary": {"roughness": 0.5}}))
        .expect("changed");
        assert_eq!(own.brush.radius, 0.2);
        assert!(own.brush.grain.is_off() && !own.brush.tapers_out());
        assert_eq!(own.brush.variation.roughness, 0.5);
        let parts = paint(json!({"alpha": "star", "more_alphas": ["ring", "round"],
                                 "grain": "paper", "grain_scale": 2, "grain_depth": 0.5,
                                 "size_fade_out": 3}))
        .expect("parts");
        assert_eq!(parts.brush.shapes().1, 3);
        assert_eq!(
            (parts.brush.grain.scale, parts.brush.grain.depth),
            (2.0, 0.5)
        );
        assert_eq!(parts.brush.size_fade_out, 3.0);
        for (bad, why) in [
            (json!({"brush": "Excalibur"}), "no brush"),
            (json!({"more_alphas": "star"}), "list"),
            (
                json!({"more_alphas": ["star", "star", "star", "star"]}),
                "up to three",
            ),
            (json!({"grain": "no such thing"}), "no such thing"),
            (json!({"vary": {"smell": 1}}), "no \u{201c}smell\u{201d}"),
            (json!({"vary": {"hue": 2}}), "hue"),
        ] {
            let e = paint(bad.clone()).expect_err("refused");
            assert!(e.contains(why), "{bad}: {e}");
        }
    }

    /// `paint` with `particles`: one stroke of particles let go at each point.
    #[test]
    fn particles_are_painted_from_scripts() {
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:split_seam_plane", "resolution": 64}),
        )
        .expect("open");
        let ray = |x: f64, y: f64| json!([x, y, 5.0, 0.0, 0.0, -1.0]);
        let samples = |server: &ScriptServer| -> Vec<glam::Vec3> {
            let ws = server.session.ws.as_ref().expect("ws");
            let LayerContent::Paint { strokes } = &ws.project.texture_sets[0].layers[0].content
            else {
                panic!("a paint layer");
            };
            strokes
                .last()
                .map(|s| s.samples.iter().map(|x| x.position).collect())
                .unwrap_or_default()
        };
        let leaks = json!({"layer": "Layer 1", "particles": "leaks", "radius": 0.05,
                           "base_color": "#ff0000",
                           "rays": [ray(0.3, 0.9), ray(9.0, 9.0), ray(-0.4, 0.8)]});
        let reply = call(&mut server, "paint", leaks.clone()).expect("leaks");
        assert_eq!(
            (&reply["points"], &reply["on_surface"], &reply["particles"]),
            (&json!(3), &json!(2), &json!(12))
        );
        let first = samples(&server);
        assert_eq!(reply["samples"], first.len());
        // They ran down from both points.
        assert!(first.iter().any(|p| p.y < 0.2 && p.x > 0.0));
        assert!(first.iter().any(|p| p.y < 0.2 && p.x < 0.0));
        let info = call(&mut server, "info", json!({})).expect("info");
        assert_eq!(info["texture_sets"][0]["layers"][0]["strokes"], 1);
        // One undo step; the same again is the same stroke, with another seed another.
        call(&mut server, "undo", json!({})).expect("undo");
        let info = call(&mut server, "info", json!({})).expect("info");
        assert_eq!(info["texture_sets"][0]["layers"][0]["strokes"], 0);
        call(&mut server, "paint", leaks.clone()).expect("again");
        assert_eq!(samples(&server), first);
        let mut seeded = leaks.clone();
        seeded["particles"] = json!({"preset": "Leaks", "seed": 7});
        call(&mut server, "paint", seeded).expect("seeded");
        assert_ne!(samples(&server), first);
        // Settings of its own: three particles sent every way, a short way.
        let mut own = leaks.clone();
        own["particles"] = json!({"preset": "spread", "count": 3, "life": 2.0, "size": 0.5,
                                  "direction": [0, 0, -2], "wander": 0});
        own["rays"] = json!([ray(0.0, 0.5)]);
        let reply = call(&mut server, "paint", own).expect("own");
        assert_eq!(reply["particles"], 3);
        let reach = samples(&server)
            .iter()
            .map(|p| p.distance(glam::Vec3::new(0.0, 0.5, 0.0)))
            .fold(0.0, f32::max);
        assert!((0.05..=0.16).contains(&reach), "{reach}");
        // What is not a particle brush.
        let with = |key: &str, value: Value| {
            let mut bad = leaks.clone();
            bad[key] = value;
            bad
        };
        for (bad, why) in [
            (
                with("particles", json!("lava")),
                "no particle preset \u{201c}lava\u{201d}",
            ),
            (with("particles", json!(3)), "preset's name"),
            (with("particles", json!({"count": 0})), "count"),
            (with("particles", json!({"count": 33})), "count"),
            (
                with("particles", json!({"speed": 1})),
                "has no \u{201c}speed\u{201d}",
            ),
            (with("particles", json!({"life": 100})), "life"),
            (
                with("particles", json!({"direction": [0, 0, 0]})),
                "no length",
            ),
            (with("particles", json!({"seed": -1})), "seed"),
            (with("fill", json!("triangle")), "fill"),
            (with("tool", json!("erase")), "paint tool"),
        ] {
            let e = call(&mut server, "paint", bad.clone()).expect_err("refused");
            assert!(e.contains(why), "{bad}: {e}");
        }
        let info = call(&mut server, "info", json!({})).expect("info");
        assert_eq!(info["texture_sets"][0]["layers"][0]["strokes"], 3);
    }

    /// `skew_map`: painted like a mask, it straightens the rays of the next bake.
    #[test]
    fn a_skew_map_is_painted_and_baked_with_from_a_script() {
        let dir = tempfile::tempdir().expect("dir");
        // A plane a little above the cube's +Z face (which is at z = 0.5), facing it.
        let high = dir.path().join("plane.obj");
        std::fs::write(
            &high,
            "v -2 -2 0.55
v 2 -2 0.55
v 2 2 0.55
v -2 2 0.55
vn 0 0 1
f 1//1 2//1 3//1 4//1
",
        )
        .expect("write");
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        call(
            &mut server,
            "set_bake",
            json!({"set": "Side", "high_poly": [high.display().to_string()],
                   "frontal_distance": 0.1, "maps": ["position", "normal"],
                   "skew_protect_edges": false}),
        )
        .expect("settings");
        let side = |ws: &crate::workspace::Workspace| {
            let sets = &ws.project.texture_sets;
            sets.iter()
                .position(|s| s.material == "Side")
                .expect("the set")
        };
        // How far from straight above its texel the plane was met, at worst, on the face.
        let lean = |server: &ScriptServer| -> f32 {
            let ws = server.session.ws.as_ref().expect("ws");
            let set = side(ws);
            let ev = &ws.evaluators[set];
            let (attrs, baked) = (ev.attributes(), ev.baked().expect("baked"));
            (0..attrs.texel_count())
                .filter(|&t| attrs.valid[t])
                .map(|t| (attrs.position(t), baked.position_at(t)))
                .filter(|(p, _)| p.z > 0.4999 && p.x.abs() < 0.45 && p.y.abs() < 0.45)
                .map(|(p, h)| (h - glam::Vec3::new(p.x, p.y, 0.55)).length())
                .fold(0.0, f32::max)
        };
        let state = |server: &ScriptServer| {
            let ws = server.session.ws.as_ref().expect("ws");
            ws.bake_state(side(ws))
        };
        call(&mut server, "bake", json!({})).expect("bake");
        let leaning = lean(&server);
        assert!(leaning > 0.02, "{leaning}");
        assert_eq!(state(&server), Some(true));

        // The skew map: added, painted over the whole face.
        assert!(call(&mut server, "skew_map", json!({"action": "show"})).is_err());
        let used = call(
            &mut server,
            "skew_map",
            json!({"action": "edit", "set": "Side"}),
        );
        assert_eq!(used.expect("edit"), json!(false));
        let rays: Vec<Value> = (0..=10)
            .map(|k| json!([-0.5 + 0.1 * k as f64, 0.0, 5.0, 0.0, 0.0, -1.0]))
            .collect();
        call(
            &mut server,
            "paint",
            json!({"layer": "Bake skew", "set": "Side", "mask": true, "value": 1.0,
                   "radius": 0.8, "hardness": 1.0, "rays": rays}),
        )
        .expect("painted");
        let info = call(&mut server, "info", json!({})).expect("info");
        let layers = info["texture_sets"]
            .as_array()
            .and_then(|sets| sets.iter().find(|s| s["name"] == "Side"))
            .map(|s| s["layers"].clone())
            .expect("the set");
        let skew = layers
            .as_array()
            .and_then(|l| l.iter().find(|l| l["name"] == "Bake skew"))
            .expect("the skew map's layer");
        assert_eq!(skew["skew_map"], true);
        assert!(skew.get("quick_mask").is_none());
        // The bake is of another map now; baked again, its rays are straight.
        assert_eq!(state(&server), Some(false));
        call(&mut server, "bake", json!({})).expect("bake");
        assert_eq!(state(&server), Some(true));
        let straight = lean(&server);
        assert!(straight < 5e-4, "{straight} (was {leaning})");
        // Cleared: the bake is stale again, and bakes as at first.
        let used = call(
            &mut server,
            "skew_map",
            json!({"action": "clear", "set": "Side"}),
        );
        assert_eq!(used.expect("clear"), json!(false));
        assert_eq!(state(&server), Some(false));
        call(&mut server, "bake", json!({})).expect("bake");
        assert!((lean(&server) - leaning).abs() < 1e-5);
        // Settings out of range are refused.
        for bad in [
            json!({"set": "Side", "skew_edge_contrast": 1.5}),
            json!({"set": "Side", "skew_edge_distance": -0.1}),
        ] {
            assert!(call(&mut server, "set_bake", bad).is_err());
        }
    }

    /// `replace_mesh`: the project on a revised mesh, or an error and the project as it was.
    #[test]
    fn a_projects_mesh_is_replaced_from_a_script() {
        let dir = tempfile::tempdir().expect("dir");
        let wall = |name: &str, n: u32, wall: Option<&str>, trim: Option<&str>| {
            crate::workspace::tests::wall_obj(dir.path(), name, n, wall, trim)
                .display()
                .to_string()
        };
        let mut server = ScriptServer::new(None);
        assert!(call(&mut server, "replace_mesh", json!({"path": "x.obj"})).is_err());
        call(
            &mut server,
            "open",
            json!({"path": wall("wall.obj", 1, Some("Wall"), None), "resolution": 64}),
        )
        .expect("open");
        call(
            &mut server,
            "paint",
            json!({"layer": "Layer 1", "rays": [[0.5, 0.5, 5, 0, 0, -1]], "radius": 0.15,
                   "base_color": "#ff0000"}),
        )
        .expect("paint");
        // What is not a mesh of this project leaves it as it is.
        for bad in [
            json!({"path": ""}),
            json!({"path": dir.path().join("missing.obj").display().to_string()}),
            json!({"path": wall("glass.obj", 1, Some("Glass"), None)}),
            json!({"file": "wall.obj"}),
        ] {
            let e = call(&mut server, "replace_mesh", bad.clone()).expect_err("refused");
            assert!(!e.is_empty(), "{bad}");
            let info = call(&mut server, "info", json!({})).expect("info");
            assert_eq!(info["triangles"], 2, "after {bad}");
        }
        let info = call(
            &mut server,
            "replace_mesh",
            json!({"path": wall("wall2.obj", 3, Some("Wall"), Some("Trim"))}),
        )
        .expect("replaced");
        assert_eq!(info["triangles"], 3 * 3 * 2 + 2);
        assert_eq!(info["modified"], true);
        let sets = info["texture_sets"].as_array().expect("sets");
        assert_eq!(sets.len(), 2);
        assert_eq!(
            sets[0]["layers"][0]["strokes"], 1,
            "the stroke is kept: {info}"
        );
        // Undo has nothing of before; the project can be painted, saved and reopened.
        call(&mut server, "undo", json!({})).expect("undo");
        let after = call(&mut server, "info", json!({})).expect("info");
        assert_eq!(after["texture_sets"][0]["layers"][0]["strokes"], 1);
        let file = dir.path().join("wall.cdproj");
        call(
            &mut server,
            "save",
            json!({"path": file.display().to_string()}),
        )
        .expect("save");
        call(
            &mut server,
            "open",
            json!({"path": file.display().to_string()}),
        )
        .expect("reopen");
        let reopened = call(&mut server, "info", json!({})).expect("info");
        assert_eq!(reopened["triangles"], 3 * 3 * 2 + 2);
        assert_eq!(reopened["texture_sets"].as_array().expect("sets").len(), 2);
    }

    /// The brush's stamp, dynamics and symmetry, and a stencil, as a script gives them: they
    /// are what the stroke records, and symmetry and the stencil decide where paint lands.
    #[test]
    fn brush_stamps_dynamics_symmetry_and_stencils_from_scripts() {
        use cadmium_painting::{Alignment, BrushAlpha, BuiltinAlpha};
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 128}),
        )
        .expect("open");
        let ray = |x: f32, y: f32| json!([x, y, 5.0, 0.0, 0.0, -1.0]);
        let colour = |server: &ScriptServer, x: f32, y: f32| {
            let ws = server.session.ws.as_ref().expect("ws");
            let hit = ws
                .pick(glam::Vec3::new(x, y, 5.0), -glam::Vec3::Z)
                .expect("the front face");
            ws.sample_material(&hit).expect("a colour").base_color
        };
        let red = |c: [f32; 3]| c[0] - c[1];
        let last_stroke = |server: &ScriptServer| {
            let ws = server.session.ws.as_ref().expect("ws");
            match &ws.project.texture_sets[0].layers[0].content {
                LayerContent::Paint { strokes } => strokes.last().cloned().expect("a stroke"),
                _ => panic!("a paint layer"),
            }
        };
        let paint = |server: &mut ScriptServer, mut params: Value| {
            params["layer"] = json!("Layer 1");
            params["set"] = json!("Side");
            call(server, "paint", params)
        };

        // Mirrored across x: painted on the right, it is on the left as well.
        paint(
            &mut server,
            json!({"rays": [ray(0.3, 0.3)], "radius": 0.05, "hardness": 1.0,
                   "base_color": "#ff0000", "mirror": "X"}),
        )
        .expect("mirrored");
        assert!(red(colour(&server, 0.3, 0.3)) > 0.8);
        assert!(red(colour(&server, -0.3, 0.3)) > 0.8, "the mirrored copy");
        assert!(
            red(colour(&server, 0.0, 0.3)).abs() < 0.05,
            "nothing between them"
        );
        assert_eq!(
            last_stroke(&server).brush.symmetry.mirror,
            [true, false, false]
        );

        // The stamp and the dynamics are the stroke's.
        paint(
            &mut server,
            json!({"rays": [ray(0.0, -0.3), ray(0.1, -0.3)], "radius": 0.05,
                   "base_color": "#00ff00", "alpha": "Star", "angle": 30, "aspect": 0.5,
                   "follow_path": true, "size_jitter": 0.2, "angle_jitter": 0.3,
                   "flow_jitter": 0.4, "scatter": 1.5, "size_fade_in": 2, "flow_fade_in": 3,
                   "backface": 60, "occlusion": true, "align": "surface",
                   "radial": 4, "radial_axis": "z", "symmetry_center": [0.1, 0.2, 0.3]}),
        )
        .expect("a star");
        let s = last_stroke(&server);
        let b = s.brush;
        assert_eq!(b.alpha, BrushAlpha::Builtin(BuiltinAlpha::Star));
        assert_eq!((b.angle_deg, b.aspect, b.follow_path), (30.0, 0.5, true));
        assert_eq!(
            (b.size_jitter, b.angle_jitter, b.flow_jitter, b.scatter),
            (0.2, 0.3, 0.4, 1.5)
        );
        assert_eq!((b.size_fade_in, b.flow_fade_in), (2.0, 3.0));
        assert_eq!((b.backface_angle_deg, b.occlusion), (60.0, true));
        assert_eq!(b.alignment, Alignment::Normal);
        assert_eq!((b.symmetry.radial, b.symmetry.axis), (4, 2));
        assert_eq!(b.symmetry.center, [0.1, 0.2, 0.3]);
        assert!(s.view.is_some(), "occlusion is by what the camera sees");

        // An alpha from a file is imported once, and found by its name afterwards.
        let dir = tempfile::tempdir().expect("dir");
        let file = dir.path().join("dots.png");
        cadmium_image_io::write_rgba8_png(
            &file,
            2,
            2,
            &[
                255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255,
            ],
        )
        .expect("png");
        for name in [file.display().to_string(), "dots".to_owned()] {
            paint(
                &mut server,
                json!({"rays": [ray(0.0, 0.0)], "radius": 0.05, "roughness": 0.9, "alpha": name}),
            )
            .expect("an alpha of the user's");
            assert!(matches!(
                last_stroke(&server).brush.alpha,
                BrushAlpha::Image(_)
            ));
        }
        let alphas = server
            .session
            .ws
            .as_ref()
            .expect("ws")
            .project
            .resources
            .iter()
            .filter(|r| r.kind == cadmium_document::ResourceKind::BrushAlpha)
            .count();
        assert_eq!(alphas, 1);

        // A stencil: white on the left half of the view, black on the right. A stroke across
        // the face paints the left only; inverted, the right only.
        let half = dir.path().join("half.png");
        let pixels: Vec<u8> = (0..64 * 64)
            .flat_map(|i| {
                let v = if i % 64 < 32 { 255 } else { 0 };
                [v, v, v, 255]
            })
            .collect();
        cadmium_image_io::write_rgba8_png(&half, 64, 64, &pixels).expect("png");
        let across: Vec<Value> = (0..9).map(|i| ray(-0.4 + 0.1 * i as f32, -0.05)).collect();
        let camera = json!({"eye": [0, 0, 5], "target": [0, 0, 0]});
        paint(
            &mut server,
            json!({"rays": across, "radius": 0.04, "hardness": 1.0, "base_color": "#ff0000",
                   "stencil": half.display().to_string(), "camera": camera}),
        )
        .expect("through a stencil");
        assert!(
            red(colour(&server, -0.3, -0.05)) > 0.8,
            "painted where it is white"
        );
        assert!(
            red(colour(&server, 0.3, -0.05)).abs() < 0.05,
            "not where it is black"
        );
        let across: Vec<Value> = (0..9).map(|i| ray(-0.4 + 0.1 * i as f32, -0.15)).collect();
        paint(
            &mut server,
            json!({"rays": across, "radius": 0.04, "hardness": 1.0, "base_color": "#ff0000",
                   "stencil": "half", "stencil_invert": true, "stencil_size": 2,
                   "camera": camera}),
        )
        .expect("through the stencil inverted");
        assert!(red(colour(&server, -0.3, -0.15)).abs() < 0.05);
        assert!(red(colour(&server, 0.3, -0.15)) > 0.8);
        let stencil = last_stroke(&server).options.stencil.expect("a stencil");
        assert!(stencil.invert && stencil.placement.scale == 2.0);

        // What is not a stamp, an axis or a plane is refused.
        let at = ray(0.0, 0.4);
        for (bad, why) in [
            (
                json!({"alpha": "no-such-alpha"}),
                "neither a built-in alpha",
            ),
            (
                json!({"align": "sideways"}),
                "camera, surface, uv or stroke",
            ),
            (json!({"mirror": "xq"}), "names the axes"),
            (json!({"radial": 0}), "outside [1, 64]"),
            (json!({"radial": 900}), "outside [1, 64]"),
            (json!({"radial_axis": "xy"}), "is x, y or z"),
            (json!({"symmetry_center": [0, 0]}), "a list of 3 numbers"),
            (json!({"aspect": 0}), "outside"),
            (json!({"scatter": 9}), "outside"),
            (
                json!({"stencil_size": 2}),
                "needs a \u{201c}stencil\u{201d}",
            ),
            (
                json!({"stencil": "no-such-image"}),
                "neither an imported image",
            ),
        ] {
            let mut params = bad.clone();
            params["rays"] = json!([at]);
            params["roughness"] = json!(0.5);
            let e = paint(&mut server, params).expect_err(&format!("{bad} is refused"));
            assert!(e.contains(why), "{bad}: {e}");
        }
        // Symmetry mirrors the model: a stroke by UVs has none.
        let e = paint(
            &mut server,
            json!({"uvs": [[0.2, 0.8]], "roughness": 0.5, "mirror": "x"}),
        )
        .expect_err("symmetry by UVs");
        assert!(e.contains("given by rays"), "{e}");
    }

    /// Smudge, clone and blur strokes and a projected picture, by rays and by UVs: they do to
    /// the paint what the tools do in the views, and what does not fit a tool is refused.
    #[test]
    fn smudge_clone_blur_and_images_are_painted_from_scripts() {
        use cadmium_painting::{Tool, ViewSpace};
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 128}),
        )
        .expect("open");
        // The front face, seen from in front: a point of it as a ray, as a UV, and its colour.
        let ray = |x: f32, y: f32| json!([x, y, 5.0, 0.0, 0.0, -1.0]);
        let front = |server: &ScriptServer, x: f32, y: f32| {
            let ws = server.session.ws.as_ref().expect("ws");
            ws.pick(glam::Vec3::new(x, y, 5.0), -glam::Vec3::Z)
                .expect("the front face")
        };
        let uv = |server: &ScriptServer, x: f32, y: f32| {
            let ws = server.session.ws.as_ref().expect("ws");
            let hit = front(server, x, y);
            let uv = ws.surface.interpolate_uv(hit.triangle, hit.barycentric);
            json!([uv.x, 1.0 - uv.y])
        };
        let colour = |server: &ScriptServer, x: f32, y: f32| {
            let ws = server.session.ws.as_ref().expect("ws");
            ws.sample_material(&front(server, x, y))
                .expect("a colour")
                .base_color
        };
        let red = |c: [f32; 3]| c[0] - c[1];
        let last_stroke = |server: &ScriptServer| {
            let ws = server.session.ws.as_ref().expect("ws");
            match &ws.project.texture_sets[0].layers[0].content {
                LayerContent::Paint { strokes } => strokes.last().cloned().expect("a stroke"),
                _ => panic!("a paint layer"),
            }
        };
        let paint = |server: &mut ScriptServer, mut params: Value| {
            params["layer"] = json!("Layer 1");
            params["set"] = json!("Side");
            call(server, "paint", params)
        };

        // A red bar down the left of the face.
        let bar: Vec<Value> = (0..7).map(|i| ray(-0.2, -0.3 + 0.1 * i as f32)).collect();
        paint(
            &mut server,
            json!({"rays": bar, "radius": 0.06, "hardness": 1.0, "base_color": "#ff0000"}),
        )
        .expect("the bar");
        assert!(red(colour(&server, -0.2, 0.0)) > 0.8, "the bar is red");
        assert!(
            red(colour(&server, 0.2, 0.0)).abs() < 0.05,
            "the rest is not"
        );

        // Clone by UVs: what is at the bar, painted on the right.
        let (to, source) = (uv(&server, 0.2, -0.1), uv(&server, -0.2, -0.1));
        let request = json!({"tool": "clone", "uvs": [to, uv(&server, 0.2, 0.1)],
                             "source": source, "radius": 0.05, "hardness": 1.0});
        paint(&mut server, request).expect("clone by UVs");
        assert!(red(colour(&server, 0.2, 0.0)) > 0.6, "the bar was copied");
        let s = last_stroke(&server);
        assert_eq!(s.tool, Tool::Clone);
        assert_eq!(s.view.map(|v| v.space), Some(ViewSpace::Uv));
        {
            let view = |v: &Value| {
                let p = glam::Vec2::new(
                    v[0].as_f64().expect("u") as f32,
                    1.0 - v[1].as_f64().expect("v") as f32,
                );
                cadmium_painting::uv_to_view(p, 1.0)
            };
            let offset = view(&source) - view(&to);
            assert!(
                (glam::Vec2::from(s.options.clone_offset) - offset).length() < 1e-4,
                "the offset is from the first point to the source: {:?} for {offset}",
                s.options.clone_offset
            );
        }
        // Every channel the set has, when none is named.
        let channels = server.session.ws.as_ref().expect("ws").project.texture_sets[0]
            .channels
            .len();
        assert_eq!(s.values.len(), channels);

        // Clone by rays, seen from the first ray: the bar's top copied to the middle.
        assert!(red(colour(&server, 0.0, 0.27)).abs() < 0.05);
        paint(
            &mut server,
            json!({"tool": "clone", "rays": [ray(0.0, 0.25), ray(0.0, 0.3)],
                   "source": ray(-0.2, 0.25), "radius": 0.04, "hardness": 1.0,
                   "channels": ["base_color"]}),
        )
        .expect("clone by rays");
        assert!(red(colour(&server, 0.0, 0.27)) > 0.6, "copied by rays");
        let s = last_stroke(&server);
        assert_eq!(s.view.map(|v| v.space), Some(ViewSpace::Camera));
        assert_eq!(
            s.values.keys().copied().collect::<Vec<_>>(),
            [Channel::BaseColor]
        );

        // Smudge: the bar's red dragged to the right, below.
        let before = red(colour(&server, -0.06, -0.25));
        let drag: Vec<Value> = (0..8)
            .map(|i| uv(&server, -0.2 + 0.02 * i as f32, -0.25))
            .collect();
        paint(
            &mut server,
            json!({"tool": "smudge", "uvs": drag, "radius": 0.05, "channels": ["Base Color"]}),
        )
        .expect("smudge");
        assert_eq!(last_stroke(&server).tool, Tool::Smudge);
        assert!(
            red(colour(&server, -0.06, -0.25)) > before + 0.1,
            "red was dragged along: {before} before, {} after",
            red(colour(&server, -0.06, -0.25))
        );

        // Blur, through a camera that is given: across the bar's edge.
        let edge = colour(&server, -0.14, 0.05);
        paint(
            &mut server,
            json!({"tool": "blur", "rays": [ray(-0.14, 0.0), ray(-0.14, 0.05), ray(-0.14, 0.1)],
                   "blur": 1.0, "radius": 0.06, "sample_all": true,
                   "camera": {"eye": [0, 0, 5], "target": [0, 0, 0], "fov": 30}}),
        )
        .expect("blur");
        let s = last_stroke(&server);
        assert_eq!((s.tool, s.options.blur_radius), (Tool::Blur, 1.0));
        assert!(s.options.sample_all);
        assert_ne!(colour(&server, -0.14, 0.05), edge, "the edge changed");

        // A picture: green, laid over the top right of the face by UVs.
        let dir = tempfile::tempdir().expect("dir");
        let file = dir.path().join("green.png");
        cadmium_image_io::write_rgba8_png(&file, 2, 2, &[0, 255, 0, 255].repeat(4)).expect("png");
        let images = |server: &ScriptServer| {
            let ws = server.session.ws.as_ref().expect("ws");
            ws.image_resources().count()
        };
        let request = json!({"uvs": [uv(&server, 0.3, 0.3), uv(&server, 0.35, 0.35)],
                             "radius": 0.05, "hardness": 1.0,
                             "image": file.display().to_string(),
                             "image_center": uv(&server, 0.3, 0.3), "image_size": 0.5});
        paint(&mut server, request).expect("an image by UVs");
        let c = colour(&server, 0.32, 0.32);
        assert!(c[1] > 0.8 && c[0] < 0.2, "green was painted: {c:?}");
        assert_eq!(images(&server), 1);
        // By its name now (the file is not read again), on another channel, by rays.
        std::fs::remove_file(&file).expect("remove");
        paint(
            &mut server,
            json!({"rays": [ray(0.3, -0.3)], "radius": 0.05, "image": "green",
                   "image_channel": "roughness", "image_space": "brush", "image_tile": true}),
        )
        .expect("an image by rays");
        assert_eq!(images(&server), 1);
        let s = last_stroke(&server);
        let projection = s.options.projection.expect("a projection");
        assert_eq!(
            projection.images.keys().copied().collect::<Vec<_>>(),
            [Channel::Roughness]
        );
        assert!(projection.placement.tile);
        assert_eq!(projection.space, cadmium_painting::ProjectionSpace::Brush);

        // Polygon fill: the face's polygon under a point, then the whole island, cleared again
        // with the eraser.
        let before = colour(&server, 0.4, -0.4);
        let filled = paint(
            &mut server,
            json!({"rays": [ray(0.4, -0.4)], "fill": "polygon", "base_color": "#0000ff"}),
        )
        .expect("fill a polygon");
        assert_eq!(filled["on_surface"], 1);
        assert_eq!(filled["triangles"], 2, "a quad of the face: {filled}");
        let c = colour(&server, 0.4, -0.4);
        assert!(
            c[2] > 0.9 && c[0] < 0.1,
            "blue where it was {before:?}: {c:?}"
        );
        assert!(colour(&server, 0.0, -0.45)[2] < 0.9, "not the whole face");
        let island = paint(
            &mut server,
            json!({"rays": [ray(0.4, -0.4), ray(0.3, -0.4)], "fill": "uv_island",
                   "base_color": "#0000ff"}),
        )
        .expect("fill the island");
        assert!(island["triangles"].as_u64().expect("count") > 2);
        assert!(colour(&server, 0.0, -0.45)[2] > 0.9, "the whole face now");
        assert_eq!(last_stroke(&server).brush.flow, 1.0);
        paint(
            &mut server,
            json!({"rays": [ray(0.4, -0.4)], "fill": "UV island", "tool": "erase"}),
        )
        .expect("clear the island");
        assert!(colour(&server, 0.0, -0.45)[2] < 0.9, "cleared");
        for _ in 0..3 {
            call(&mut server, "undo", json!({})).expect("undo");
        }
        assert_eq!(colour(&server, 0.4, -0.4), before);

        // What does not fit the tool is refused, and paints nothing.
        let strokes = |server: &ScriptServer| {
            let ws = server.session.ws.as_ref().expect("ws");
            match &ws.project.texture_sets[0].layers[0].content {
                LayerContent::Paint { strokes } => strokes.len(),
                _ => 0,
            }
        };
        let count = strokes(&server);
        let at = ray(0.0, 0.0);
        for (bad, why) in [
            (
                json!({"tool": "clone", "rays": [at]}),
                "needs a \u{201c}source\u{201d}",
            ),
            (
                json!({"tool": "clone", "rays": [at], "source": [9, 9, 5, 0, 0, -1]}),
                "not on this Texture Set",
            ),
            (
                json!({"tool": "clone", "rays": [at], "source": [0.5, 0.5]}),
                "a ray is a list of 6",
            ),
            (
                json!({"rays": [at], "base_color": "#ffffff", "source": at}),
                "is for clone strokes",
            ),
            (
                json!({"rays": [at], "base_color": "#ffffff", "blur": 0.5}),
                "is for blur strokes",
            ),
            (json!({"tool": "blur", "rays": [at], "blur": 5}), "outside"),
            (
                json!({"rays": [at], "base_color": "#ffffff", "channels": ["roughness"]}),
                "smudge, clone and blur",
            ),
            (
                json!({"tool": "smudge", "rays": [at], "channels": []}),
                "is empty",
            ),
            (
                json!({"tool": "smudge", "rays": [at], "channels": ["shininess"]}),
                "unknown channel",
            ),
            (
                json!({"tool": "smudge", "rays": [at], "channels": ["emissive"]}),
                "no Emissive channel",
            ),
            (
                json!({"tool": "erase", "rays": [at], "image": "green"}),
                "with the paint tool",
            ),
            (
                json!({"rays": [at], "base_color": "#ffffff", "fill": "face"}),
                "triangle, polygon, mesh",
            ),
            (
                json!({"tool": "smudge", "rays": [at], "fill": "polygon"}),
                "fills with the paint tool",
            ),
            (
                json!({"rays": [at], "image": "green", "fill": "polygon"}),
                "not with an \u{201c}image\u{201d}",
            ),
            (
                json!({"rays": [at], "base_color": "#ffffff", "image_size": 2}),
                "needs an \u{201c}image\u{201d}",
            ),
            (
                json!({"rays": [at], "image": "nothing-of-that-name.png"}),
                "neither an imported image nor a file",
            ),
            (
                json!({"rays": [at], "image": "green", "image_space": "world"}),
                "screen or brush",
            ),
            (
                json!({"rays": [at], "image": "green", "image_channel": "emissive"}),
                "no Emissive channel",
            ),
            (
                json!({"rays": [at], "base_color": "#ffffff", "camera": {"eye": [0, 0, 5], "target": [0, 0, 0]}}),
                "work on what is seen",
            ),
            (
                json!({"tool": "blur", "uvs": [[0.2, 0.8]], "camera": {"eye": [0, 0, 5], "target": [0, 0, 0]}}),
                "given by rays",
            ),
            (
                json!({"tool": "blur", "rays": [at], "camera": {"eye": [0, 0, 5]}}),
                "needs a \u{201c}target\u{201d}",
            ),
            (
                json!({"tool": "blur", "rays": [at], "camera": {"eye": [0, 0, 5], "target": [0, 0, 5]}}),
                "the same point",
            ),
            (
                json!({"tool": "blur", "rays": [at], "camera": {"eye": [0, 0, 5], "target": [0, 0, 0], "zoom": 2}}),
                "has no \u{201c}zoom\u{201d}",
            ),
        ] {
            let e = paint(&mut server, bad.clone()).expect_err(&format!("{bad} is refused"));
            assert!(e.contains(why), "{bad}: {e}");
        }
        assert_eq!(strokes(&server), count);
    }

    /// A stroke by rays (as the pointer paints in the 3D view) and one by UVs land on the
    /// layer, are one undo step each, and refuse what cannot be painted.
    #[test]
    fn strokes_are_painted_from_scripts() {
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        let strokes = |server: &ScriptServer, set: usize| -> usize {
            let ws = server.session.ws.as_ref().expect("ws");
            match &ws.project.texture_sets[set].layers[0].content {
                LayerContent::Paint { strokes } => strokes.len(),
                _ => 0,
            }
        };
        // Across the front face, from in front of it; the last ray misses the model.
        let rays: Vec<Value> = (0..5)
            .map(|i| json!([-0.3 + 0.15 * i as f32, 0.1, 5.0, 0.0, 0.0, -1.0]))
            .chain([json!([40.0, 0.0, 5.0, 0.0, 0.0, -1.0])])
            .collect();
        let r = call(
            &mut server,
            "paint",
            json!({"layer": "Layer 1", "set": "Side", "rays": rays, "size": 0.1,
                   "base_color": "#ff0000", "roughness": 0.2, "height": 0.5}),
        )
        .expect("paint");
        assert_eq!(r, json!({"points": 6, "on_surface": 5}));
        assert_eq!(strokes(&server, 0), 1);
        {
            let ws = server.session.ws.as_ref().expect("ws");
            let LayerContent::Paint { strokes } = &ws.project.texture_sets[0].layers[0].content
            else {
                panic!("a paint layer");
            };
            let s = &strokes[0];
            assert_eq!(s.samples.len(), 5);
            assert!((s.brush.radius - 0.1 * ws.model_size()).abs() < 1e-6);
            assert_eq!(
                s.values.get(&Channel::BaseColor),
                Some(&[1.0, 0.0, 0.0, 1.0])
            );
            assert_eq!(s.values.get(&Channel::Height), Some(&[0.5; 4]));
        }
        // By UVs, erasing: the middle of the Side set's first island.
        let hit_uv = {
            let ws = server.session.ws.as_ref().expect("ws");
            let hit = ws
                .pick(glam::Vec3::new(0.0, 0.0, 5.0), -glam::Vec3::Z)
                .expect("front");
            let t = ws.surface.triangles[hit.triangle as usize];
            let uv = t
                .iter()
                .map(|&i| ws.surface.uvs[i as usize])
                .sum::<glam::Vec2>()
                / 3.0;
            json!([uv.x, 1.0 - uv.y])
        };
        let r = call(
            &mut server,
            "paint",
            json!({"layer": "Layer 1", "set": "Side", "uvs": [hit_uv, [7.5, 0.5]],
                   "tool": "erase", "radius": 0.2}),
        )
        .expect("erase");
        assert_eq!(r, json!({"points": 2, "on_surface": 1}));
        assert_eq!(strokes(&server, 0), 2);
        // One undo step each.
        call(&mut server, "undo", json!({})).expect("undo");
        assert_eq!(strokes(&server, 0), 1);
        call(&mut server, "undo", json!({})).expect("undo");
        assert_eq!(strokes(&server, 0), 0);
        // What cannot be painted is refused, and paints nothing.
        for bad in [
            json!({"layer": "Layer 1", "rays": [[0, 0, 5, 0, 0, -1]]}),
            json!({"layer": "Layer 1", "base_color": "#ff0000"}),
            json!({"layer": "Layer 1", "rays": [[0, 0, 5, 0, 0, 0]], "base_color": "#ff0000"}),
            json!({"layer": "Layer 1", "rays": [[0, 0, 5]], "base_color": "#ff0000"}),
            json!({"layer": "Layer 1", "rays": [[90, 0, 5, 0, 0, -1]], "base_color": "#ff0000"}),
            json!({"layer": "Layer 1", "rays": [[0, 0, 5, 0, 0, -1]], "base_color": "red"}),
            json!({"layer": "Layer 1", "rays": [[0, 0, 5, 0, 0, -1]], "emissive": "#ffffff"}),
            json!({"layer": "Layer 1", "rays": [[0, 0, 5, 0, 0, -1]], "roughness": 2}),
            json!({"layer": "Layer 1", "rays": [[0, 0, 5, 0, 0, -1]], "roughness": 0.5, "size": 9}),
            json!({"layer": "Layer 1", "rays": [[0, 0, 5, 0, 0, -1]], "roughness": 0.5, "size": 0.1, "radius": 1}),
            json!({"layer": "Layer 1", "rays": [[0, 0, 5, 0, 0, -1]], "roughness": 0.5, "pressure": 0.5}),
            json!({"layer": "Layer 1", "rays": [[0, 0, 5, 0, 0, -1]], "uvs": [[0.5, 0.5]], "roughness": 0.5}),
            json!({"layer": "Layer 1", "rays": [[0, 0, 5, 0, 0, -1]], "roughness": 0.5, "mask": true}),
            json!({"layer": "Layer 1", "rays": [[0, 0, 5, 0, 0, -1]], "roughness": 0.5, "tool": "smear"}),
        ] {
            assert!(
                call(&mut server, "paint", bad.clone()).is_err(),
                "{bad} is refused"
            );
        }
        assert_eq!(strokes(&server, 0), 0);
        // A fill layer's values, channel by channel; clearing one leaves it to the layers below.
        call(
            &mut server,
            "add_layer",
            json!({"kind": "fill", "name": "Base", "set": "Side"}),
        )
        .expect("fill");
        call(
            &mut server,
            "set_fill",
            json!({"layer": "Base", "height": -0.5, "roughness": 0.9, "clear": ["metallic", "Base Color"]}),
        )
        .expect("fill values");
        {
            let ws = server.session.ws.as_ref().expect("ws");
            let LayerContent::Fill { values, .. } = &ws.project.texture_sets[0]
                .layers
                .last()
                .expect("fill")
                .content
            else {
                panic!("a fill layer");
            };
            let mut filled: Vec<Channel> = values.keys().copied().collect();
            filled.sort();
            assert_eq!(filled, [Channel::Roughness, Channel::Height]);
            assert_eq!(values[&Channel::Height], [-0.5; 4]);
        }
        assert!(
            call(
                &mut server,
                "set_fill",
                json!({"layer": "Base", "emissive": "#ffffff"})
            )
            .is_err(),
            "the Texture Set has no emissive channel"
        );
        // A fill layer is not painted on (its mask can be).
        call(
            &mut server,
            "add_layer",
            json!({"kind": "fill", "name": "Tint"}),
        )
        .expect("fill");
        let e = call(
            &mut server,
            "paint",
            json!({"layer": "Tint", "rays": [[0, 0, 5, 0, 0, -1]], "roughness": 0.5}),
        )
        .expect_err("fill layer");
        assert!(e.contains("fill layer"), "{e}");
    }

    /// Masks and their effects from scripts: added, read, changed by setting name, painted,
    /// refused out of range, undone one step at a time.
    #[test]
    fn masks_and_effects_are_scriptable() {
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        call(
            &mut server,
            "add_layer",
            json!({"kind": "fill", "name": "Rust"}),
        )
        .expect("fill");
        assert_eq!(
            call(&mut server, "mask", json!({"layer": "Rust"})).expect("none"),
            Value::Null
        );
        call(
            &mut server,
            "add_mask",
            json!({"layer": "Rust", "base": "black"}),
        )
        .expect("mask");
        assert!(
            call(&mut server, "add_mask", json!({"layer": "Rust"})).is_err(),
            "it has one"
        );
        // A generator by its name, with settings of its own and of its breakup.
        let wear = call(
            &mut server,
            "add_effect",
            json!({"layer": "Rust", "kind": "Edge wear", "level": 0.7, "breakup": {"amount": 0.1},
                   "opacity": 0.8, "name": "Edges"}),
        )
        .expect("edge wear");
        let noise = call(
            &mut server,
            "add_effect",
            json!({"layer": "Rust", "kind": "noise", "octaves": 3, "scale": 0.2, "blend": "Multiply"}),
        )
        .expect("noise");
        let paint = call(
            &mut server,
            "add_effect",
            json!({"layer": "Rust", "kind": "paint"}),
        )
        .expect("paint effect");
        call(
            &mut server,
            "set_effect",
            json!({"layer": "Rust", "effect": "Edges", "contrast": 0.9, "enabled": false}),
        )
        .expect("by name");
        call(
            &mut server,
            "set_effect",
            json!({"layer": "Rust", "effect": noise, "style": "ridged", "seed": 99}),
        )
        .expect("by id");
        let mask = call(&mut server, "mask", json!({"layer": "Rust"})).expect("mask");
        assert_eq!(mask["base"], "black");
        let effects = mask["effects"].as_array().expect("effects");
        assert_eq!(effects.len(), 3);
        assert_eq!(effects[0]["id"], wear);
        assert_eq!(effects[0]["name"], "Edges");
        assert_eq!(effects[0]["enabled"], false);
        assert_eq!(effects[0]["kind"]["generator"]["type"], "edge_wear");
        assert!(
            (effects[0]["kind"]["generator"]["level"]
                .as_f64()
                .expect("level")
                - 0.7)
                .abs()
                < 1e-6
        );
        assert!(
            (effects[0]["kind"]["generator"]["breakup"]["amount"]
                .as_f64()
                .expect("amount")
                - 0.1)
                .abs()
                < 1e-6
        );
        assert!(
            (effects[0]["kind"]["generator"]["contrast"]
                .as_f64()
                .expect("c")
                - 0.9)
                .abs()
                < 1e-6
        );
        assert_eq!(effects[1]["kind"]["generator"]["octaves"], 3);
        assert_eq!(effects[1]["kind"]["generator"]["style"], "ridged");
        assert_eq!(effects[1]["kind"]["generator"]["seed"], 99);
        assert_eq!(effects[1]["blend"], "multiply");
        assert_eq!(effects[2]["kind"], json!({"kind": "paint", "strokes": 0}));

        // Painting the mask: white on its Paint effect (the last one), or a named one.
        let rays = json!([
            [0.0, 0.0, 5.0, 0.0, 0.0, -1.0],
            [0.2, 0.1, 5.0, 0.0, 0.0, -1.0]
        ]);
        call(
            &mut server,
            "paint",
            json!({"layer": "Rust", "set": "Side", "mask": true, "rays": rays, "value": 1.0}),
        )
        .expect("mask stroke");
        call(
            &mut server,
            "paint",
            json!({"layer": "Rust", "set": "Side", "mask": paint, "rays": rays, "value": 0.0}),
        )
        .expect("mask stroke by effect");
        let mask = call(&mut server, "mask", json!({"layer": "Rust"})).expect("mask");
        assert_eq!(mask["effects"][2]["kind"]["strokes"], 2);
        assert!(
            call(
                &mut server,
                "paint",
                json!({"layer": "Rust", "set": "Side", "mask": "Edges", "rays": rays}),
            )
            .is_err(),
            "a generator is not painted"
        );

        // Out of range, of another kind, or unknown: refused by name, changing nothing.
        let before = server
            .session
            .ws
            .as_ref()
            .expect("ws")
            .project
            .texture_sets
            .clone();
        for (params, word) in [
            (
                json!({"layer": "Rust", "effect": noise, "octaves": 40}),
                "octaves",
            ),
            (
                json!({"layer": "Rust", "effect": noise, "scale": 0.0}),
                "scale",
            ),
            (
                json!({"layer": "Rust", "effect": noise, "level": "high"}),
                "level",
            ),
            (
                json!({"layer": "Rust", "effect": noise, "radius": 0.01}),
                "radius",
            ),
            (
                json!({"layer": "Rust", "effect": "Edges", "breakup": {"sharpness": 1}}),
                "sharpness",
            ),
            (
                json!({"layer": "Rust", "effect": "Edges", "opacity": 3}),
                "opacity",
            ),
            (
                json!({"layer": "Rust", "effect": "Edges", "blend": "Sideways"}),
                "Sideways",
            ),
            (
                json!({"layer": "Rust", "effect": "Nope", "level": 0.5}),
                "Nope",
            ),
            (
                json!({"layer": "Rust", "effect": paint, "strokes": []}),
                "strokes",
            ),
        ] {
            let e = call(&mut server, "set_effect", params.clone()).expect_err("refused");
            assert!(e.contains(word), "{params}: {e}");
        }
        assert!(
            call(
                &mut server,
                "add_effect",
                json!({"layer": "Rust", "kind": "glitter"})
            )
            .is_err()
        );
        assert!(
            call(
                &mut server,
                "add_effect",
                json!({"layer": "Rust", "kind": "anchor"})
            )
            .is_err()
        );
        assert!(
            call(
                &mut server,
                "add_effect",
                json!({"layer": "Rust", "kind": "blur", "radius": 4})
            )
            .is_err()
        );
        assert_eq!(
            server.session.ws.as_ref().expect("ws").project.texture_sets,
            before
        );

        // The mask's own switches; removing an effect and the mask; each one undo step.
        call(
            &mut server,
            "set_mask",
            json!({"layer": "Rust", "invert": true, "base": "white"}),
        )
        .expect("set mask");
        call(
            &mut server,
            "remove_effect",
            json!({"layer": "Rust", "effect": noise}),
        )
        .expect("remove");
        let mask = call(&mut server, "mask", json!({"layer": "Rust"})).expect("mask");
        assert_eq!(
            (&mask["invert"], &mask["base"]),
            (&json!(true), &json!("white"))
        );
        assert_eq!(mask["effects"].as_array().map(Vec::len), Some(2));
        call(&mut server, "remove_mask", json!({"layer": "Rust"})).expect("remove mask");
        assert_eq!(
            call(&mut server, "mask", json!({"layer": "Rust"})).expect("gone"),
            Value::Null
        );
        assert!(call(&mut server, "remove_mask", json!({"layer": "Rust"})).is_err());
        for _ in 0..3 {
            call(&mut server, "undo", json!({})).expect("undo");
        }
        assert_eq!(
            server.session.ws.as_ref().expect("ws").project.texture_sets,
            before,
            "remove mask, remove effect and set mask undone"
        );
        // An effect added to a layer without a mask gives it a black one.
        let id = call(
            &mut server,
            "add_effect",
            json!({"layer": "Layer 1", "kind": "fill", "value": 0.25}),
        )
        .expect("fill effect");
        let mask = call(&mut server, "mask", json!({"layer": "Layer 1"})).expect("mask");
        assert_eq!(mask["base"], "black");
        assert_eq!(mask["effects"][0]["id"], id);
        assert_eq!(mask["effects"][0]["kind"]["value"], 0.25);
    }

    /// Events: what the session reports and a running job's progress reach a client that
    /// subscribed, as lines of their own before the reply; nobody else gets them.
    #[test]
    fn subscribed_clients_get_log_and_progress_events() {
        let mut server = ScriptServer::new(None);
        let input = concat!(
            "{\"id\": 1, \"method\": \"open\", \"params\": {\"path\": \"fixture:cube\", \"resolution\": 64}}\n",
            "{\"id\": 2, \"method\": \"subscribe\", \"params\": {\"events\": [\"log\", \"progress\"]}}\n",
            "{\"id\": 3, \"method\": \"bake\"}\n",
            "{\"id\": 4, \"method\": \"open\", \"params\": {\"path\": \"fixture:nothing\"}}\n",
            "{\"id\": 5, \"method\": \"subscribe\", \"params\": {\"events\": [\"gossip\"]}}\n",
            "{\"id\": 6, \"method\": \"subscribe\", \"params\": {\"events\": []}}\n",
            "{\"id\": 7, \"method\": \"bake\"}\n",
        );
        let mut out = Vec::new();
        server.serve(input.as_bytes(), &mut out).expect("serve");
        let lines: Vec<Value> = String::from_utf8(out)
            .expect("utf8")
            .lines()
            .map(|l| serde_json::from_str(l).expect("json"))
            .collect();
        let position = |id: u64| {
            lines
                .iter()
                .position(|l| l["id"] == id)
                .unwrap_or_else(|| panic!("reply {id}"))
        };
        // Before subscribing: the reply alone.
        assert_eq!(position(1), 0);
        assert_eq!(position(2), 1);
        assert_eq!(lines[1]["result"], json!(["log", "progress"]));
        // The bake: its progress (at least that it runs), then what was logged, then the reply.
        let bake = &lines[position(2) + 1..position(3)];
        assert!(
            bake.iter()
                .all(|l| l.get("id").is_none() && l["event"].is_string())
        );
        let progress: Vec<&Value> = bake.iter().filter(|l| l["event"] == "progress").collect();
        assert!(!progress.is_empty());
        assert_eq!(progress[0]["label"], "Baking mesh maps");
        assert!(bake.iter().any(|l| {
            l["event"] == "log"
                && l["level"] == "success"
                && l["text"]
                    .as_str()
                    .is_some_and(|t| t.starts_with("Baked mesh maps"))
        }));
        // An error is an event as well as the command's error.
        let failed = &lines[position(3) + 1..position(4)];
        assert!(
            failed
                .iter()
                .any(|l| l["event"] == "log" && l["level"] == "error")
        );
        assert!(lines[position(4)]["error"].is_string());
        // What happened to the project, for those who ask: opened, changed, baked, saved,
        // exported, each with what it concerns.
        let dir = tempfile::tempdir().expect("dir");
        let project = dir
            .path()
            .join("p.cdproj")
            .display()
            .to_string()
            .replace('\\', "/");
        let folder = dir
            .path()
            .join("tex")
            .display()
            .to_string()
            .replace('\\', "/");
        let mut events: Vec<Value> = Vec::new();
        let mut run = |server: &mut ScriptServer, method: &str, params: Value| {
            let line = json!({"id": 1, "method": method, "params": params}).to_string();
            let reply = server.handle_line_with(&line, &mut |e| events.push(e));
            assert!(reply.get("error").is_none(), "{method}: {reply}");
        };
        run(
            &mut server,
            "subscribe",
            json!({"events": ["opened", "changed", "baked", "saved", "exported"]}),
        );
        run(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        );
        run(
            &mut server,
            "add_layer",
            json!({"kind": "fill", "name": "Tint"}),
        );
        run(&mut server, "info", json!({}));
        run(&mut server, "bake", json!({}));
        run(&mut server, "save", json!({"path": project}));
        run(
            &mut server,
            "export",
            json!({"folder": folder, "sets": [0]}),
        );
        run(&mut server, "undo", json!({}));
        let kinds: Vec<&str> = events.iter().filter_map(|e| e["event"].as_str()).collect();
        // (A bake is stored in the project: a change as well as a bake.)
        assert_eq!(
            kinds,
            [
                "opened", "changed", "changed", "baked", "saved", "exported", "changed"
            ]
        );
        assert_eq!(events[0]["name"], "cube");
        assert_eq!(events[0]["texture_sets"], json!(["Side", "Cap"]));
        assert_eq!(events[1]["by"], "add_layer");
        assert_eq!(events[3]["texture_sets"], json!(["Side", "Cap"]));
        assert!(
            events[4]["path"]
                .as_str()
                .is_some_and(|p| p.ends_with("p.cdproj"))
        );
        assert_eq!(events[5]["files"], 5);
        assert_eq!(events[6]["by"], "undo");

        // An unknown event is refused and changes nothing; unsubscribed, the reply alone again.
        assert!(
            lines[position(5)]["error"]
                .as_str()
                .is_some_and(|e| e.contains("gossip"))
        );
        assert_eq!(position(7), position(6) + 1);
        assert_eq!(position(7), lines.len() - 1);
    }

    /// A small deterministic random-number source for the stress test.
    struct Dice(u64);

    impl Dice {
        fn next(&mut self) -> u64 {
            // (A linear congruential generator; its high bits are the random ones.)
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n.max(1) as u64) as usize
        }
        fn unit(&mut self) -> f32 {
            (self.next() % 10_001) as f32 / 10_000.0
        }
        fn between(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.unit()
        }
        fn pick<'a, T>(&mut self, of: &'a [T]) -> &'a T {
            &of[self.below(of.len())]
        }
    }

    /// Hundreds of random commands, each valid in form but in any order and on anything:
    /// layers of every kind, strokes by rays and UVs on layers and masks, effects and
    /// generators with random settings, filters, anchors, smart materials and masks, bakes,
    /// deletions, undo and redo. Whatever a command answers, the session carries on, the
    /// project stays valid, every composited value stays a number in its range, undoing
    /// everything gives exactly the project that was opened, and a saved project reopens to
    /// export the same bytes.
    #[test]
    fn random_commands_never_break_the_project() {
        for seed in [1u64, 2, 3] {
            random_session(seed, 220);
        }
    }

    /// The same at length (run by hand: `cargo test random_commands_at_length -- --ignored`).
    #[test]
    #[ignore = "minutes long; run by hand after changes to the document or the compositor"]
    fn random_commands_at_length() {
        for seed in 100..140u64 {
            random_session(seed, 400);
        }
    }

    /// One seed alone, the picture checked after every command (the others check it every
    /// sixth): to find the command that broke it. `CADMIUM_STRESS_SEED=132 cargo test
    /// random_commands_of_one_seed -- --ignored --nocapture`.
    #[test]
    #[ignore = "a debugging aid: needs CADMIUM_STRESS_SEED"]
    fn random_commands_of_one_seed() {
        let number = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse().ok());
        let seed: u64 = number("CADMIUM_STRESS_SEED").expect("CADMIUM_STRESS_SEED");
        let steps = number("CADMIUM_STRESS_STEPS").unwrap_or(400) as usize;
        random_session_checked(seed, steps, 1);
    }

    fn random_session(seed: u64, steps: usize) {
        random_session_checked(seed, steps, 6);
    }

    /// [`random_session`], looking at the whole picture after every `every`th command.
    fn random_session_checked(seed: u64, steps: usize, every: usize) {
        let mut dice = Dice(seed.wrapping_mul(0x9E3779B97F4A7C15));
        let mut server = ScriptServer::new(None);
        call(
            &mut server,
            "open",
            json!({"path": "fixture:cube", "resolution": 64}),
        )
        .expect("open");
        let start = server
            .session
            .ws
            .as_ref()
            .expect("ws")
            .project
            .texture_sets
            .clone();
        let sets = ["Side", "Cap"];
        let kinds = [
            "paint",
            "fill",
            "levels",
            "curve",
            "blur",
            "warp",
            "edge_wear",
            "dirt",
            "directional",
            "gradient",
            "noise",
            "cellular",
            "scratches",
            "mesh_map",
            "color_selection",
        ];
        let filters = [
            "blur",
            "sharpen",
            "high_pass",
            "levels",
            "color_correction",
            "emboss",
            "bevel",
            "gradient_map",
            "height_to_normal",
            "normal_to_height",
        ];
        let blends: Vec<&str> = cadmium_document::BlendMode::ALL
            .iter()
            .map(|b| b.label())
            .collect();
        let (mut answered, mut refused) = (0usize, 0usize);
        for step in 0..steps {
            let set = *dice.pick(&sets);
            // The layers of the set, to act on one of them (or on one that is not there).
            let info = call(&mut server, "info", json!({})).expect("info");
            let index = sets.iter().position(|s| *s == set).expect("set");
            let layers: Vec<(u64, String)> = info["texture_sets"][index]["layers"]
                .as_array()
                .expect("layers")
                .iter()
                .map(|l| {
                    (
                        l["id"].as_u64().expect("id"),
                        l["kind"].as_str().expect("kind").to_owned(),
                    )
                })
                .collect();
            let layer = if layers.is_empty() || dice.below(25) == 0 {
                json!(999_999)
            } else {
                json!(dice.pick(&layers).0)
            };
            let other = if layers.is_empty() {
                json!(999_999)
            } else {
                json!(dice.pick(&layers).0)
            };
            let hex = format!("#{:06x}", dice.below(0x100_0000));
            let rays: Vec<Value> = (0..1 + dice.below(6))
                .map(|_| {
                    // Towards the cube from a random side (now and then past it).
                    let p = [dice.between(-0.7, 0.7), dice.between(-0.7, 0.7)];
                    match dice.below(6) {
                        0 => json!([p[0], p[1], 5, 0, 0, -1]),
                        1 => json!([p[0], p[1], -5, 0, 0, 1]),
                        2 => json!([5, p[0], p[1], -1, 0, 0]),
                        3 => json!([-5, p[0], p[1], 1, 0, 0]),
                        4 => json!([p[0], 5, p[1], 0, -1, 0]),
                        _ => json!([p[0], -5, p[1], 0, 1, 0]),
                    }
                })
                .collect();
            let uvs: Vec<Value> = (0..1 + dice.below(6))
                .map(|_| json!([dice.between(-0.1, 1.1), dice.between(-0.1, 1.1)]))
                .collect();
            let (method, params): (&str, Value) = match dice.below(32) {
                31 => (
                    "tile_layer",
                    json!({"layer": layer, "set": set, "tiled": dice.below(4) != 0,
                           "size": *dice.pick(&[128, 1024, 300])}),
                ),
                0 => ("add_layer", json!({"kind": "paint", "set": set})),
                1 => (
                    "add_layer",
                    json!({"kind": "fill", "set": set, "name": format!("Fill {step}")}),
                ),
                2 => ("add_layer", json!({"kind": "group", "set": set})),
                3 => (
                    "add_layer",
                    json!({"kind": "filter", "filter": dice.pick(&filters), "set": set}),
                ),
                4 => (
                    "set_layer",
                    json!({"layer": layer, "set": set, "opacity": dice.unit(),
                           "visible": dice.below(4) != 0, "blend": dice.pick(&blends)}),
                ),
                5 => (
                    "set_fill",
                    if dice.below(2) == 0 {
                        json!({"layer": layer, "set": set, "base_color": hex,
                               "roughness": dice.unit(), "height": dice.between(-1.0, 1.0)})
                    } else {
                        json!({"layer": layer, "set": set,
                               "textures": {"roughness": dice.pick(&["paper", "stone", "star"]),
                                            "base_color": dice.pick(&["denim", "wood_grain"]),
                                            "normal": "leather"},
                               "placement": {
                                   "projection": dice.pick(&["uv", "triplanar", "planar", "warp",
                                                             "cylindrical", "spherical"]),
                                   "repeat": dice.pick(&["tile", "mirror", "once"]),
                                   "size": dice.between(0.01, 3.0),
                                   "rotation_deg": dice.between(-180.0, 180.0),
                                   "turn_deg": [dice.between(-180.0, 180.0),
                                                dice.between(-180.0, 180.0), 0],
                                   "center": [dice.between(-0.5, 0.5), 0, 0],
                                   "blend": dice.unit(), "stretch": dice.between(0.2, 4.0),
                                   "max_angle_deg": dice.between(0.0, 180.0),
                                   "depth": dice.unit()}})
                    },
                ),
                6 => (
                    "paint",
                    json!({"layer": layer, "set": set, "rays": rays, "size": dice.between(0.01, 0.3),
                           "hardness": dice.unit(), "flow": dice.between(0.05, 1.0),
                           "base_color": hex, "roughness": dice.unit(),
                           "height": dice.between(-1.0, 1.0)}),
                ),
                7 | 8 => {
                    // Any tool, by rays or by UVs, with what the tool takes.
                    let tool = *dice.pick(&["paint", "erase", "smudge", "clone", "blur"]);
                    let by_uv = dice.below(2) == 0;
                    let mut p = json!({"layer": layer, "set": set, "tool": tool,
                                       "size": dice.between(0.01, 0.2)});
                    if by_uv {
                        p["uvs"] = json!(uvs);
                    } else {
                        p["rays"] = json!(rays);
                    }
                    match tool {
                        "paint" | "erase" => p["metallic"] = json!(dice.unit()),
                        "clone" if by_uv => {
                            p["source"] = json!([dice.unit(), dice.unit()]);
                        }
                        "clone" => {
                            p["source"] = json!([
                                dice.between(-0.4, 0.4),
                                dice.between(-0.4, 0.4),
                                5,
                                0,
                                0,
                                -1
                            ]);
                        }
                        "blur" => p["blur"] = json!(dice.between(0.02, 2.0)),
                        _ => {}
                    }
                    if !matches!(tool, "paint" | "erase") {
                        p["sample_all"] = json!(dice.below(2) == 0);
                        if dice.below(3) == 0 {
                            p["channels"] = json!(["base_color", "roughness"]);
                        }
                    }
                    // Now and then another stamp, dynamics, symmetry, a filled polygon.
                    if dice.below(3) == 0 {
                        p["alpha"] = json!(dice.pick(&["round", "square", "star", "grunge"]));
                        p["angle"] = json!(dice.between(-180.0, 180.0));
                        p["aspect"] = json!(dice.between(0.1, 1.0));
                        p["scatter"] = json!(dice.between(0.0, 2.0));
                        p["size_jitter"] = json!(dice.unit());
                        p["align"] = json!(dice.pick(&["camera", "surface", "uv", "stroke"]));
                        p["occlusion"] = json!(dice.below(2) == 0);
                    }
                    // A brush of the shelf, or its parts by themselves.
                    match dice.below(6) {
                        0 => {
                            let all = crate::brush_library::builtin_brush_presets();
                            p["brush"] = json!(all[dice.below(all.len())].name);
                        }
                        1 => {
                            p["grain"] = json!(dice.pick(&["paper", "canvas", "star", "none"]));
                            p["grain_scale"] = json!(dice.between(0.1, 20.0));
                            p["grain_depth"] = json!(dice.unit());
                            p["more_alphas"] = json!(["square", "round"]);
                            p["vary"] = json!({"hue": dice.unit(), "lightness": dice.unit(),
                                               "roughness": dice.unit(), "height": dice.unit()});
                            p["size_fade_out"] = json!(dice.between(0.0, 10.0));
                            p["opacity_fade_out"] = json!(dice.between(0.0, 10.0));
                        }
                        2 if !by_uv && tool != "clone" => {
                            let n = rays.len();
                            p["path"] = json!(true);
                            if matches!(tool, "paint" | "erase") {
                                match dice.below(3) {
                                    0 => p["filled"] = json!(true),
                                    1 => {
                                        p["ribbon"] = json!({
                                            "picture": dice.pick(&["zip", "stitches", "star"]),
                                            "fit": dice.pick(&["repeat", "stretch", "once"]),
                                            "stretch": dice.between(0.1, 5.0),
                                            "start": dice.between(0.0, 0.4),
                                            "offset": dice.between(-2.0, 2.0),
                                            "relief": dice.below(2) == 0});
                                    }
                                    _ => {}
                                }
                            }
                            p["closed"] = json!(dice.below(2) == 0);
                            p["point_sizes"] =
                                json!((0..n).map(|_| dice.between(0.1, 3.0)).collect::<Vec<_>>());
                            p["corners"] = json!([dice.below(n)]);
                        }
                        _ => {}
                    }
                    if !by_uv && dice.below(4) == 0 {
                        p["mirror"] = json!(dice.pick(&["x", "y", "xz", "xyz"]));
                        p["radial"] = json!(1 + dice.below(5));
                    }
                    if matches!(tool, "paint" | "erase") && dice.below(5) == 0 {
                        p["fill"] = json!(dice.pick(&["triangle", "polygon", "uv_island"]));
                    }
                    ("paint", p)
                }
                9 => (
                    "paint",
                    json!({"layer": layer, "set": set, "rays": rays, "mask": true,
                           "value": dice.unit(), "size": dice.between(0.02, 0.3)}),
                ),
                10 | 11 => (
                    "add_effect",
                    json!({"layer": layer, "set": set, "kind": dice.pick(&kinds),
                           "opacity": dice.unit()}),
                ),
                12 => (
                    "set_mask",
                    json!({"layer": layer, "set": set, "invert": dice.below(2) == 0,
                           "enabled": dice.below(5) != 0,
                           "base": if dice.below(2) == 0 { "white" } else { "black" }}),
                ),
                13 => ("remove_mask", json!({"layer": layer, "set": set})),
                14 => (
                    "add_anchor",
                    json!({"layer": layer, "target": other, "set": set,
                           "stack": dice.below(2) == 0,
                           "channel": dice.pick(&["height", "roughness", "base_color"])}),
                ),
                15 => (
                    "insert_smart_material",
                    json!({"name": dice.pick(&["Rusty Iron", "Painted Steel", "Worn Gold"]), "set": set}),
                ),
                16 => (
                    "apply_smart_mask",
                    json!({"layer": layer, "set": set, "name": dice.pick(&["Edge wear", "Cavity dirt", "Scratches"])}),
                ),
                17 => ("delete_layer", json!({"layer": layer, "set": set})),
                18 => ("bake", json!({})),
                19 => ("undo", json!({})),
                20 => ("redo", json!({})),
                21 => (
                    "add_decal",
                    json!({"text": dice.pick(&["Cadmium", "4", "two\nlines"]), "set": set,
                           "ray": rays[0], "size": dice.between(0.02, 0.8), "base_color": hex,
                           "height": dice.between(-1.0, 1.0), "turn": dice.between(-180.0, 180.0),
                           "outline": if dice.below(2) == 0 { 0.0 } else { 0.05 }}),
                ),
                22 => (
                    "set_text",
                    json!({"layer": layer, "set": set, "text": format!("Step {step}"),
                           "letter_spacing": dice.between(-0.1, 1.0)}),
                ),
                23 => (
                    "set_fill",
                    json!({"layer": layer, "set": set, "warp": {
                        "columns": 1 + dice.below(8), "rows": 1 + dice.below(8),
                        "fit": dice.pick(&["wrap", "project", "flat"]),
                        "size": [dice.between(0.01, 2.0), dice.between(0.01, 2.0)],
                        "depth": dice.between(0.0, 0.5),
                        "points": [{"column": 0, "row": 1, "ray": rays[0]}]}}),
                ),
                24 => {
                    let ready = crate::graphs::presets();
                    let g = &ready[dice.below(ready.len())].graph;
                    if crate::graphs::is_mask(g) {
                        (
                            "add_effect",
                            json!({"layer": layer, "set": set, "kind": "graph", "graph": g.name,
                                   "seed": dice.below(100), "opacity": dice.unit(),
                                   "placement": {
                                       "projection": dice.pick(&["uv", "triplanar", "planar"]),
                                       "size": dice.between(0.05, 2.0)}}),
                        )
                    } else {
                        (
                            "set_fill",
                            json!({"layer": layer, "set": set, "graph": g.name,
                                   "graph_seed": dice.below(100),
                                   "placement": {
                                       "projection": dice.pick(&["uv", "triplanar", "cylindrical"]),
                                       "size": dice.between(0.05, 2.0)}}),
                        )
                    }
                }
                25 | 26 => {
                    // Some node of some graph: an input of it given a value or a wire (which may
                    // lead in a circle, or to nothing), or another seed.
                    let graphs = &server.session.ws.as_ref().expect("ws").project.graphs;
                    if graphs.is_empty() {
                        (
                            "add_layer",
                            json!({"kind": "graph", "graph": "Marble", "set": set}),
                        )
                    } else {
                        let g = &graphs[dice.below(graphs.len())];
                        let n = &g.nodes[dice.below(g.nodes.len())];
                        let inputs = n.kind.inputs(graphs);
                        let mut p = json!({"graph": g.id.0, "node": n.id.0});
                        if inputs.is_empty() || dice.below(4) == 0 {
                            p["settings"] = json!({"seed": dice.below(1000)});
                        } else {
                            let to = inputs[dice.below(inputs.len())].name.to_string();
                            let from = g.nodes[dice.below(g.nodes.len())].id.0;
                            p["inputs"][&to] = match dice.below(3) {
                                0 => json!({"node": from}),
                                1 => json!(hex),
                                _ => json!(dice.between(-1.0, 8.0)),
                            };
                        }
                        ("set_node", p)
                    }
                }
                28 => (
                    "add_channel",
                    json!({"set": set, "kind": dice.pick(&["value", "color"]),
                           "name": dice.pick(&["", "Wetness", "Team", "Wear"])}),
                ),
                29 => {
                    let key = dice.pick(&["custom_1", "custom_2", "custom_color_1", "Wetness"]);
                    match dice.below(3) {
                        0 => ("remove_channel", json!({"channel": key})),
                        1 => (
                            "set_fill",
                            json!({"layer": layer, "set": set, "values": {
                                *key: if key.contains("color") { json!(hex) } else { json!(0.7) }}}),
                        ),
                        _ => (
                            "set_layer",
                            json!({"layer": layer, "set": set, "channel": key,
                                   "opacity": dice.unit(), "blend": dice.pick(&blends)}),
                        ),
                    }
                }
                27 => (
                    "remove_graph",
                    json!({"graph": dice.pick(&["Marble", "Concrete", "Grunge", "Stripes"])}),
                ),
                _ => (
                    "set_filter",
                    json!({"layer": layer, "set": set, "kind": dice.pick(&filters)}),
                ),
            };
            match call(&mut server, method, params.clone()) {
                Ok(_) => answered += 1,
                Err(_) => refused += 1,
            }
            // Whatever it answered: a valid project, and a picture made of numbers.
            let ws = server.session.ws.as_ref().expect("the project stays open");
            ws.project
                .validate()
                .unwrap_or_else(|e| panic!("seed {seed}, step {step}, {method} {params}: {e}"));
            if step % every == 0 || step + 1 == steps {
                for (i, set) in ws.project.texture_sets.iter().enumerate() {
                    for &channel in &set.channels {
                        // Height and normals are signed; data channels lie in 0-1. Colours
                        // are composited in an open-ended linear space (a layer blended with
                        // Add may take them above 1): they are limited where they are shown
                        // and written, not here.
                        let (lo, hi) = match channel {
                            Channel::Height | Channel::Normal => (-1.001, 1.001),
                            c if c.is_color() => (-0.001, f32::MAX),
                            _ => (-0.001, 1.001),
                        };
                        for v in ws.evaluators[i].composite(set, channel) {
                            let bad = v
                                .to_array()
                                .iter()
                                .any(|c| !c.is_finite() || *c < lo || *c > hi);
                            assert!(
                                !bad,
                                "seed {seed}, step {step}, after {method} {params}: {channel:?} of {} is {v}",
                                set.material
                            );
                        }
                    }
                }
            }
        }
        assert!(
            answered > steps / 3,
            "seed {seed}: only {answered} of {steps} did anything"
        );
        assert!(refused > 0, "seed {seed}: nothing was refused");

        // Saved and reopened: the same project, exporting the same bytes.
        let dir = tempfile::tempdir().expect("dir");
        let export = |server: &mut ScriptServer, folder: &str| -> Vec<(String, Vec<u8>)> {
            let out = dir.path().join(folder);
            let report = call(
                server,
                "export",
                json!({"folder": out.display().to_string()}),
            )
            .unwrap_or_else(|e| panic!("seed {seed}: export: {e}"));
            let mut files: Vec<(String, Vec<u8>)> = report["files"]
                .as_array()
                .expect("files")
                .iter()
                .map(|f| {
                    let path = PathBuf::from(f["path"].as_str().expect("path"));
                    (
                        path.file_name()
                            .expect("name")
                            .to_string_lossy()
                            .into_owned(),
                        std::fs::read(&path).expect("read"),
                    )
                })
                .collect();
            files.sort();
            files
        };
        let before_files = export(&mut server, "before");
        let before = server
            .session
            .ws
            .as_ref()
            .expect("ws")
            .project
            .texture_sets
            .clone();
        let path = dir.path().join("monkey");
        call(
            &mut server,
            "save",
            json!({"path": path.display().to_string()}),
        )
        .expect("save");
        let mut reopened = ScriptServer::new(None);
        call(
            &mut reopened,
            "open",
            json!({"path": path.with_extension("cdproj").display().to_string()}),
        )
        .unwrap_or_else(|e| panic!("seed {seed}: reopen: {e}"));
        assert_eq!(
            reopened
                .session
                .ws
                .as_ref()
                .expect("ws")
                .project
                .texture_sets,
            before,
            "seed {seed}: reopened"
        );
        let after_files = export(&mut reopened, "after");
        assert_eq!(after_files.len(), before_files.len());
        for ((name, a), (_, b)) in before_files.iter().zip(&after_files) {
            assert!(
                a == b,
                "seed {seed}: {name} differs after the project was reopened"
            );
        }

        // Undone all the way, it is the project that was opened. (A command that brings a
        // ready-made graph with it is two steps.)
        for _ in 0..2 * steps + 10 {
            call(&mut server, "undo", json!({})).expect("undo");
        }
        let ws = server.session.ws.as_ref().expect("ws");
        let undone: Vec<_> = ws
            .project
            .texture_sets
            .iter()
            .map(|t| (t.layers.clone(), t.bake.clone(), t.resolution))
            .collect();
        let opened: Vec<_> = start
            .iter()
            .map(|t| (t.layers.clone(), t.bake.clone(), t.resolution))
            .collect();
        assert_eq!(undone, opened, "seed {seed}: everything undone");
        assert!(ws.project.graphs.is_empty(), "seed {seed}: no graph left");
    }

    #[test]
    fn help_lists_every_command() {
        let mut server = ScriptServer::new(None);
        for (name, _) in COMMANDS {
            // Every listed command is known: its error, if any, is not "unknown command".
            if *name == "quit" {
                continue;
            }
            if let Err(e) = call(&mut server, name, json!({})) {
                assert!(!e.contains("unknown command"), "{name}: {e}");
            }
            // (These three check their parameters themselves: they take a kind's settings.)
            assert!(
                ["set_bake", "add_effect", "set_effect"].contains(name)
                    || parameters(name).is_some(),
                "{name} has its parameters listed"
            );
        }
    }

    #[test]
    fn the_line_protocol_answers_by_id_and_quits() {
        let mut server = ScriptServer::new(None);
        let input = b"{\"id\": 7, \"method\": \"version\"}\nnot json\n{\"id\": 8, \"method\": \"quit\"}\n{\"id\": 9, \"method\": \"version\"}\n";
        let mut out = Vec::new();
        server.serve(&input[..], &mut out).expect("serve");
        let lines: Vec<Value> = String::from_utf8(out)
            .expect("utf8")
            .lines()
            .map(|l| serde_json::from_str(l).expect("json"))
            .collect();
        assert_eq!(lines.len(), 3, "stops after quit");
        assert_eq!(lines[0]["id"], 7);
        assert_eq!(lines[0]["result"]["protocol"], PROTOCOL);
        assert!(
            lines[1]["error"]
                .as_str()
                .is_some_and(|e| e.starts_with("bad request"))
        );
        assert_eq!(lines[2]["id"], 8);
    }
}
