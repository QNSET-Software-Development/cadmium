# Plugin API reference

Version 1 of the API. This file is made from Cadmium's own list (`cadmium-cli --plugin reference`): do not edit it. The [guide](README.md) explains how plugins work.

Every function gives its result, and an error as a second result when it failed: put `?` after a call to pass the error on. Arguments are given in the order shown. `options` is a dict of settings, or `null`; settings in `[brackets]` may be left out. Layers are named by their id or their name; `set` is a Texture Set's name or number, and the selected one when it is left out.

## What a plugin adds

### `action(name, options, run)`

Adds an entry to the Plugins menu. `run()` is called when it is chosen; everything it changes is one undo step. A `/` in the name makes a submenu. Options: `shortcut` (such as `"Ctrl+Alt+W"`; the user can change it, and it is left out when another command has it), `info` (shown when the pointer rests on it), `project` (`false`: it can be chosen without a project).

### `panel(name, options, rows)`

Adds a section to the Plugins panel. `rows()` gives a list of rows (see "Rows"); it is called again after anything the plugin does and when the project or what is selected changes, while the panel is shown. Options: `info`, `open` (`false`: it starts folded).

### `tool(name, options)`

Adds a tool beside Cadmium's own. Options: `press(at)`, `drag(at)`, `release(stroke)` (each may be left out), `rows()` (its settings, shown in Properties), `info`, `symbol` (one or two characters for its button), `cursor` (`"brush"`: the brush's circle, `"point"`: a dot). `at` is a dict: `position`, `normal`, `uv`, `set`, `object`, `triangle` (all `null` beside the model), `ray` (six numbers, as `paint` takes them), `screen`, `shift`, `ctrl`, `alt`. `stroke` has the same of the last place and `rays`: those of all the places. From press to release is one undo step.

### `importer(name, extensions, run)`

Adds a kind of file to File, Import with a plugin; files of the kind can be dropped on the window too. `run(file)` gets a dict: `path`, `name`, `folder`. The plugin may read what is in that folder while it runs.

### `exporter(name, options, run)`

Adds a tick to the Export window: something to be written with the textures. After an export `run(done)` gets a dict: `folder`, `name` (the project's), `preset`, `manifest`, `files` (a list of dicts: `path`, `texture_set`, `udim`, `width`, `height`, `bits`, `components`: what each component holds). The plugin may write into that folder while it runs. Options: `info`.

### `add_graph(definition, options)`

Adds a pattern, a mask or a filter to the ready-made ones: it is offered wherever they are, and drawn on the graphics card like them. The definition is as `get_graph` gives it. A project that uses it keeps a copy, so it opens without the plugin. Options: `group`.

### `on(event, run)`

Calls `run(event)` when something happened: `opened`, `changed`, `selected`, `baked`, `saved`, `exported`, `files_changed` (a file of the project changed on disk), `closed`. The event is a dict: `event`, and what there is to say of it (`name`, `path`, `texture_set`, `texture_sets`, `layer`, `folder`, `by`: the plugin that did it). A plugin is not told of what it did itself.

### `refresh()`

Has the rows of the plugin's panels made again.

## Talking with the user

### `notify(text, options)`

Shows a message in the corner of the view. Options: `level` (`info`, `success`, `warning`, `error`).

### `ask(text, options)`

Asks a question and waits for the answer: the number of the button that was pressed, from 0, or `null` when the window was closed. Options: `buttons` (`["OK"]`), `title`.

### `choose_file(options)`

Lets the user choose a file; gives its path, or `null`. The plugin may use that file from then on. Options: `title`, `extensions`, `save` (`true`: a file to be written), `name` (of a file to be written).

### `choose_folder(options)`

Lets the user choose a folder; gives its path, or `null`. The plugin may read and write in it until Cadmium is closed. Options: `title`.

## The project and the model

### `info()`

The open project: Texture Sets, their channels and layers

### `selection()`

What is selected: a dict with `set` (the Texture Set's name), `layer` (its id, or `null`), `layers` (every selected layer's id), `effect`, `tool`.

### `select(options)`

Selects a Texture Set or a layer. Options: `set`, `layer`. (Commands leave the user's selection as it is, whatever layer they are given.)

### `pick(rays)`

Where rays (six numbers each: from where, and which way) meet the model: a list with a dict for each (`position`, `normal`, `uv` (v up from the bottom, as `paint` takes it), `set`, `object`, `triangle`), or `null`.

### `mesh(options)`

The model's triangles as lists of numbers: a dict with `positions`, `normals` (three to a corner), `uvs` (two) and `triangles` (three corners each). Options: `set`, `object`: only theirs.

## Projects

### `open(path, options)`

Needs the permission `projects`.

Takes path, [resolution], [uvs: fold|udim]: open a mesh (a new project, at a power of two from 64 to 8192) or a .cdproj; uvs says how UVs outside the 0-1 square are read (default: folded into it when the layout looks tiled, UDIM tiles otherwise)

### `save(options)`

Needs the permission `projects`.

Takes [path]: save the project (to path, or where it was opened from)

### `replace_mesh(path)`

Needs the permission `projects`.

Takes path: replace the project's mesh with this file (a revised model): layers, masks and paint are kept, paint is applied again where it lies, new materials get Texture Sets, baked maps are dropped. Returns the project as info does

### `open_mesh(mesh, options)`

Needs the permission `projects`.

Makes a new project of a model: a dict with `positions`, `triangles` (or `polygons`: lists of corners), and, if there are any, `normals`, `uvs`, `materials` (names) and `material_of` (a number to each triangle or polygon), `objects` and `object_of`. The project keeps the model. Options: `name`, `resolution`, `uvs` (as `open` has them). For importers.

## Layers

### `add_layer(options)`

Needs the permission `edit`.

Takes [kind: paint|fill|group|filter|graph], [filter: blur|sharpen|high_pass|levels|color_correction|emboss|bevel|gradient_map|height_to_normal|normal_to_height], [graph: a graph of the project or a ready-made one (see graphs), for the kind graph], [name], [set]: add a layer

### `set_layer(layer, options)`

Needs the permission `edit`.

Takes layer, [set], [name], [opacity], [visible], [blend], [channel], [locked], [color: red|orange|yellow|green|blue|purple|gray|none]: change a layer (blend: Normal, Multiply, Screen, Overlay, Add, Subtract, Darken, Lighten, Difference, Hue, Saturation, Color or Luminosity; of a group also Pass through, its usual one: any other puts the group together by itself first); with "channel", opacity, visible and blend are for that channel alone (blend "layer": as the others)

### `delete_layer(layer, options)`

Needs the permission `edit`.

Takes layer, [set]: delete a layer

### `move_layer(layer, options)`

Needs the permission `edit`.

Takes layer, [set], and one of: into (a group), above, below (a layer), or top: true

### `copy_layers(layers, options)`

Needs the permission `edit`.

Takes layers: [layer, ...], [set], [to], [linked]: copy layers (in "linked" copies, which follow the originals) to the top of Texture Set "to", or above them; returns their ids

### `unlink_layer(layer, options)`

Needs the permission `edit`.

Takes layer, [set]: make a linked copy a layer of its own

### `group_layers(layers, options)`

Needs the permission `edit`.

Takes layers: [layer, ...], [set], [name]: put layers into a new group; returns its id

### `flatten(layers, options)`

Needs the permission `edit`.

Takes layers: [layer, ...], [set]: add a layer of pictures that looks as they do together, and hide them; returns its id

### `limit_layer(layer, options)`

Needs the permission `edit`.

Takes layer, [set], [only: [object, ...]], [except: [object, ...]], [tiles: [1001, ...]], [except_tiles: [...]]: limit a layer to objects of the mesh and UDIM tiles, or leave it off them; with none of them it is everywhere. Rays that paint it pass through the parts it is not on

### `set_filter(layer, options)`

Needs the permission `edit`.

Takes layer, [set], [kind], [channels], [radius], [amount], [low], [high], [gamma], [hue], [saturation], [brightness], [contrast], [angle], [strength], [threshold], [stops: [[position, #rrggbb], ...]]: a filter layer's settings

### `smart_materials()`

Names of the smart materials

### `insert_smart_material(name, options)`

Needs the permission `edit`.

Takes name, [set]: insert a smart material above the selected layer

### `library()`

The materials and masks of the library, by group

### `load_material(path, options)`

Needs the permission `edit`.

Takes path, [layer], [set]: insert the material of a material file above the selected layer, or put its mask on "layer"; returns the layer's id

### `save_material(layer, path, options)`

The plugin must be allowed to write there.

Takes layer, path, [name], [group], [tags], [mask], [set]: write a layer (or, with mask, its mask) with its images as a material file (.cdmat), for the library or load_material

### `import_material(files, options)`

Needs the permission `edit`.

Takes files: [image, ...], [set], [placement], [name]: a fill layer made of a material's image files, each by what its name says it holds (Color, Roughness, Metallic, Normal, NormalDX, Height, AO, Opacity, Emissive, ORM, ...); the Texture Set gains the channels it lacks. Returns the layer's id, its channels and the files left out

## Fills, decals and painting

### `set_fill(layer, options)`

Needs the permission `edit`.

Takes layer, [set], [base_color: #rrggbb], [roughness], [metallic], [height], [emissive: #rrggbb], [ambient_occlusion], [channel_opacity], [values: {channel: a number, or a color as #rrggbb} for any other channel (Coat, Fuzz, Subsurface Color, ...)], [clear: [channel, ...]], [textures: {channel: picture}], [placement]: a fill layer's values (clear: channels it no longer fills) and pictures. A picture is an imported image's name, a file, or a built-in texture (paper, canvas, wood_grain, ...), or {texture, component: color|red|green|blue|alpha, low, high (the values, or colors, black and white stand for), invert, strength and directx (a normal map's)}; null takes it away. [shape: a picture that cuts the layer out (an image by its alpha), or null]. [graph: a procedural graph (of the project, or a ready-made one: see graphs) that gives the channels it has outputs for, or null], [graph_values: {parameter: a number or #rrggbb, null for its default}], [graph_seed: a whole number]. placement: {projection: uv|triplanar|planar|cylindrical|spherical|warp, size (of a repeat: of the UV tile or a turn, or of the model) or repeats, stretch, rotation_deg, real_width (of a repeat, in meters: kept on any model), offset: [u, v], repeat: tile|mirror|once, center: [x, y, z] (from the model's middle, in model sizes), turn_deg: [x, y, z], blend, max_angle_deg, depth}. [warp]: the grid of a picture that is warped: {columns, rows, fit: wrap|project|flat, size: [width, height] (in model sizes), depth (how far from it the surface takes the picture; 0: by itself), lay: true (put it back on the surface), points: [{column, row, and ray: [...] or at: [x, y, z] (as center), [normal]}, ...]}

### `tile_layer(layer, options)`

Needs the permission `edit`.

Takes layer, [set], [size: 128|256|512|1024|2048|4096 (texels of one repeat; 1024)], [tiled (false: an ordinary layer again)]: make a fill whose pictures or graph repeat by the UVs a tiled material: the 3D view shows the detail of its tile, and "export" can write it apart

### `add_image(name, image, options)`

Needs the permission `edit`.

Puts an image into the project, to be used by the name this gives: a dict with `width`, `height`, `channels` (1 to 4) and `data` (numbers from 0 to 1, row by row from the top), or `path`. Options: `space` (as `set_color_space` has them).

### `add_decal(options)`

Needs the permission `edit`.

Takes image (a file or an imported image; SVG files too) or text, ray: [ox, oy, oz, dx, dy, dz] or uv: [u, v] (where it goes), [size: its width, as a share of the model's size: 0.25], [up: [x, y, z]], [turn: degrees], [colors: false paints the values below in the image's shape], [base_color], [roughness], [metallic], [height], [emissive], [ambient_occlusion], [channel_opacity], [values], [placement], [warp] (all three as in set_fill), [name], [set]; for a text also what set_text takes: put a picture or a text on the model as a layer that is only where it is. Returns the layer's id

### `set_text(layer, options)`

Needs the permission `edit`.

Takes layer, [path: the text of the ribbon along this path of a paint layer, by the number paint returned], [set], [text], [font (the "fonts" command lists them)], [weight: 100 to 950], [italic], [align: left|center|right], [letter_spacing], [line_spacing], [outline: how thick; 0 is solid] (lengths in heights of the type): change a text. Its letters keep their size

### `fonts()`

The fonts text can be set in, each with its styles

### `paint(layer, options)`

Needs the permission `edit`.

Takes layer, rays: [[ox, oy, oz, dx, dy, dz], ...] or uvs: [[u, v], ...], [set], [mask: true or an effect], [tool: paint|erase|smudge|clone|blur], [size or radius], [hardness], [flow], [opacity], [spacing], [base_color], [roughness], [metallic], [height], [emissive], [values: as in set_fill], [value]: paint one stroke on a paint layer, or on a Paint effect of a layer's mask (value: the gray painted there). smudge, clone and blur work on [channels: names] (all of the set's when not given), reading [sample_all: the layers below too]; clone copies from [source: a ray or a UV, where the stroke's first point copies from]; blur takes [blur: the kernel as a share of the brush, 0.02 to 2]. [image: a file or an imported image's name] paints that picture on [image_channel: base_color], placed at [image_center], [image_size] high, turned [image_rotation] degrees, [image_tile: repeated], [image_space: screen|brush]. Strokes by rays are seen through [camera: {eye, target, up, fov, aspect}] (from the first ray when not given). [fill: triangle|polygon|mesh|uv_island|material] fills (or, with the erase tool, clears) what each point selects instead of painting dabs. The brush's stamp and dynamics as in the Brush panel: [alpha: round, a built-in or imported alpha's name, or a file], [angle], [aspect], [follow_path], [size_jitter], [angle_jitter], [flow_jitter], [scatter], [size_fade_in], [flow_fade_in], [size_fade_out], [opacity_fade_out], [more_alphas: up to three more shapes, one picked at random for each dab], [grain: an alpha or texture that lies still under the stroke, or none] with [grain_scale: brush radii] and [grain_depth], [vary: {hue, saturation, lightness, roughness, height}, how much dabs differ], or all of it from [brush: a brush of the shelf, by name], [backface: degrees], [occlusion: no painting through the model], [align: camera|surface|uv|stroke]; symmetry: [mirror: axes such as "x" or "xz"], [radial: copies], [radial_axis: x|y|z], [symmetry_center: [x, y, z]]; [stencil: an image] masks every dab, placed by [stencil_center], [stencil_size], [stencil_rotation], [stencil_tile], [stencil_invert]. [path: true] lays a path through the points instead (for the tools paint, erase, smudge and blur), and keeps it with the stroke: [closed], [point_sizes], [point_opacities], [corners: [point, ...]], [filled: true covers what it goes round], [ribbon: a picture laid along it: its name (a built-in ribbon such as stitches, zip, rope or chain, an image, a file) or {picture, or text: what it says or {text, and what set_text takes}, fit: repeat|stretch|once, stretch (its length), start, end (shares of the picture only the ends show), align (where along the path, for once), offset, flip: [along, across], colors, relief}]

### `brushes()`

The brushes of the shelf (built-in and saved), by group: what "brush" of paint can be

### `quick_mask(action, options)`

Needs the permission `edit`.

Takes action: edit | invert | clear, set?: the Texture Set's quick mask. edit adds it when there is none (a layer named "Quick mask", at the top, whose mask is painted with paint(layer="Quick mask", mask=true, ...)); strokes painted on other layers afterward are limited by it; invert turns it inside out; clear removes it. Returns whether the quick mask now limits strokes

## Masks

### `mask(layer, options)`

Takes layer, [set]: the layer's mask (base, effects with their ids and settings), or null

### `add_mask(layer, options)`

Needs the permission `edit`.

Takes layer, [base: white|black], [set]: give a layer a mask

### `set_mask(layer, options)`

Needs the permission `edit`.

Takes layer, [enabled], [invert], [base], [set]: change a mask

### `remove_mask(layer, options)`

Needs the permission `edit`.

Takes layer, [set]: remove a layer's mask

### `add_effect(layer, kind, options)`

Needs the permission `edit`.

Takes layer, kind: paint|fill|picture (with texture and placement, as in set_fill)|graph (with graph: a graph's name, values: {parameter: value}, seed, placement)|levels|curve|blur|warp or a generator (edge_wear, dirt, directional, gradient, noise, cellular, scratches, mesh_map, color_selection), [name], [opacity], [blend], [enabled], [set], and any setting of the kind by name: add an effect to a layer's mask (made black first if there is none)

### `set_effect(layer, effect, options)`

Needs the permission `edit`.

Takes layer, effect (id or name), [name], [opacity], [blend], [enabled], [set], and any setting of its kind by name: change a mask effect

### `remove_effect(layer, effect, options)`

Needs the permission `edit`.

Takes layer, effect, [set]: remove a mask effect

### `add_anchor(layer, target, options)`

Needs the permission `edit`.

Takes layer, target, [channel], [stack], [blend], [opacity], [set]: add an anchor to a layer's mask (stack: read the stack's result above the target instead of its paint)

### `smart_masks()`

Names of the smart masks

### `apply_smart_mask(layer, name, options)`

Needs the permission `edit`.

Takes layer, name, [set]: give a layer (name or id) a smart mask

## Graphs

### `graphs()`

The project's procedural graphs, and the ready-made ones: what each gives (channels, or a mask), its parameters, and which layers use it

### `node_kinds()`

What graphs are built of: each kind of node with its settings, inputs and outputs

### `get_graph(graph)`

Takes graph (name or id): a graph's definition: {name, info, params: [{key, name, kind: value|color|position, default, min, max, whole}], nodes: [{id, kind, a kind's settings, inputs: {name: a number, [r, g, b] (linear) or {node, output}}, at: [x, y]}]}

### `set_graph(options)`

Needs the permission `edit`.

Takes [graph: name or id; a new one when not given], [definition: as get_graph gives it] or [from: a ready-made graph], [name]: put a graph in the project, or change one: everything that uses it follows. Returns its id

### `set_node(graph, node, options)`

Needs the permission `edit`.

Takes graph, node (id), [inputs: {name: a number, #rrggbb, [r, g, b], {node, output}, or null for the usual}], [settings: {name: value}], [name]: change one node of a graph

### `remove_graph(graph)`

Needs the permission `edit`.

Takes graph: remove a graph nothing uses

## Channels and surface

### `set_channels(channels, options)`

Needs the permission `edit`.

Takes channels: [name, ...], [set]: the channels a Texture Set has (Base Color, Metallic, Roughness, Normal, Height, Ambient Occlusion, Opacity, Emissive; and OpenPBR's: Specular Level, Specular Color, Anisotropy, Anisotropy Angle, Coat, Coat Color, Coat Roughness, Fuzz, Fuzz Color, Fuzz Roughness, Subsurface, Subsurface Color, Transmission, Transmission Color, Thin Film, Thin Film Thickness; and the project's own: see add_channel)

### `add_channel(options)`

Needs the permission `edit`.

Takes [name], [kind: value|color], [set]: gives a Texture Set a channel of the project's own (four of values and four of colors at most), which the surface makes nothing of: painted, filled and masked as others, and exported under its name; returns what files and scripts can call it besides (custom_1, custom_color_1, ...)

### `name_channel(channel, name)`

Needs the permission `edit`.

Takes channel, name (or empty: none): calls one of the project's own channels something else

### `remove_channel(channel)`

Needs the permission `edit`.

Takes channel: takes one of the project's own channels out of every Texture Set, and its name away

### `set_surface(options)`

Needs the permission `edit`.

Takes [set], [reset: true (back to the usual surface first)], [opacity: blend|cutout|ignore], [cutoff], [emission], [ior], [diffuse_roughness], [coat_ior], [coat_darkening], [coat_relief], [thin_walled], [transmission_depth (cm)], [transmission_scatter: [r, g, b]], [transmission_scatter_anisotropy], [dispersion], [abbe_number], [subsurface_radius (cm)], [subsurface_radius_scale: [r, g, b]], [subsurface_anisotropy], [thin_film_ior], [displacement (of the model's size, for a height of 1)]: what a Texture Set's surface is like all over, beside its channels (OpenPBR 1.1); returns all of it

## Texture Sets, UVs and baking

### `set_resolution(resolution, options)`

Needs the permission `edit`.

Takes set, resolution: rebuild a Texture Set at a new resolution

### `set_tile_resolution(tile, resolution, options)`

Needs the permission `edit`.

Takes tile, resolution, [set]: paint a UDIM tile at the set's resolution or a halving of it

### `uv_layout(options)`

Takes [set]: what the UV layouts are like: islands, how much is filled, overlaps and is stretched (shares), texels per centimeter, and whether the UVs were made here; for one Texture Set or all

### `unwrap(options)`

Needs the permission `edit`.

Takes [set] (default: all), [seams: automatic|hard_surface|organic|marked (by mark_seams, alone)|keep], [crease (degrees)], [hard_edges], [stretch (0.25: lengths may be off by a quarter)], [areas (1: keep areas, 0: angles)], [facing: straight|up|any], [straighten (degrees)], [margin (texels)], [tiles (UDIM tiles, at most)], [even (the same density everywhere)], [stacked (keep what overlaps together)]: make new UVs. What is on the model stays where it is; mesh maps are baked again. Returns the layouts as uv_layout does

### `pack_uvs(options)`

Needs the permission `edit`.

Takes [set], [facing], [margin], [tiles], [even], [stacked]: pack the islands there are again, in the shapes they have

### `mark_seams(options)`

Needs the permission `edit`.

Takes [along: sharp|borders|none], [crease (degrees, for sharp)], [rays: [[x, y, z, dx, dy, dz], ...] or uvs: [[u, v], ...] of set], [loops], [way], [clear]: mark edges of the model as seams, which unwrap cuts along whatever its seams are. along marks every sharp edge or where the UV islands end now, or takes all marks away; rays and uvs mark the edge nearest to where each hits the model: with loops all that goes on from it, with way also the shortest way from the one before. clear takes marks away instead. Returns how many edges are marked

### `import_mesh_maps(files, options)`

Needs the permission `edit`.

Takes files: [path, ...], [map: normal|world_normal|position|height|id|ao|curvature|thickness|opacity|bent_normal] (default: what the names say), [directx (a normal map with its green the other way)], [set]: use mesh maps that were baked elsewhere, for the UVs the model has, in place of those bake makes (of a UDIM set one file is enough: those of the other tiles beside it are found). With map and files: [] the map is let go again. Returns the maps from elsewhere

### `move_islands(moves, options)`

Needs the permission `edit`.

Takes moves: [{uv: [u, v] (a point on the island), [by: [du, dv]], [turn_deg], [scale]}, ...], [set]: move, turn (to the left, about its middle) and size UV islands. What is painted stays where it is on the model; an island stays within its tile. Returns the layout as uv_layout does

### `restore_uvs(options)`

Needs the permission `edit`.

Takes [set]: go back to the UVs of the mesh's file

### `match_density(texels_per_cm, options)`

Needs the permission `edit`.

Takes texels_per_cm, [set] (default: all): give Texture Sets the resolutions nearest to that texel density

### `set_model_size(options)`

Needs the permission `edit`.

Takes width, height or depth (meters: the whole model's) or unit (meters to a length of 1 in the mesh): say how large the model really is. Pictures with a real width keep it

### `bake(options)`

Needs the permission `edit`.

Takes [objects], [everything: true]: bake the mesh maps of every Texture Set that would come out different, or all of them (objects: only these objects' texels); returns the seconds it took and the maps made, by Texture Set

### `set_bake(options)`

Needs the permission `edit`.

Takes [set], any bake setting by name (maps, high_poly, cage, ao_rays, ...): change a Texture Set's bake settings

### `skew_map(action, options)`

Needs the permission `edit`.

Takes action: edit | clear, set?: the Texture Set's skew map for baking. edit adds it when there is none (a layer named "Bake skew", at the top, whose mask is painted with paint(layer="Bake skew", mask=true, ...)): where it is painted, the rays that project a high poly leave the paint mesh straight instead of along its smoothed normals (set_bake has skew_protect_edges, skew_edge_distance and skew_edge_contrast for its hard edges); clear removes it. Returns whether the next bake uses a skew map

## The 3D view

### `hide(options)`

Needs the permission `edit`.

Takes [sets: [name, ...]], [objects: [name, ...]]: hide parts of the model. Rays pass through what is hidden, and strokes painted meanwhile leave it alone, for good

### `show(options)`

Needs the permission `edit`.

Takes [sets], [objects], [only: true]: show parts again (all of them when none is named), or with "only" these and no others of their kind

### `add_camera(eye, target, options)`

Needs the permission `edit`.

Takes eye: [x, y, z], target: [x, y, z], [name], [fov: degrees], [height: world units, for a view without perspective]: keep a camera in the project

### `delete_camera(name)`

Needs the permission `edit`.

Takes name: delete one of the project's cameras

### `set_view(options)`

Needs the permission `edit`.

Takes [mode (as the view's toolbar names them)], [exposure], [environment (its brightness)], [light: {environment, rotation, main: environment|camera|placed, strength, angle, height, shadows, shadow_strength, shadow_softness, ground_shadow, backdrop: dark|environment|color, backdrop_blur, backdrop_color}], [wire: {on, color, opacity}], [effects: {on, bloom, glare, focus, color, vignette, fringe, distortion, sharpen, grain: each {on, ...}}], [display: {transform: film|standard|aces|agx|neutral|table, and for table: file (.ocio, .cube, .spi1d, .spi3d), display, view (of a configuration; its first ones when empty)}], [shape: {on, detail: low|medium|high|highest} (height shown as shape)], [tiles (the detail of tiled materials; true)], [reset: true]: how the 3D view is lit and shown; returns all of it

### `render(path, options)`

The plugin must be allowed to write there.

Takes path (.png, .jpg, .tif, .tga), [width: 1280], [height: 800], [camera: a camera's name, or {eye, target, fov}], [transparent], [quality (of JPEG files)], [samples: path trace it, with this many paths through each pixel], [bounces: 8], [processor: trace on the processor, not the graphics card], [denoise: take the noise out of it]: draw a picture of the 3D view

## Exports

### `export_textures(folder, options)`

The plugin must be allowed to write there.

Takes folder, [preset (its name, or a .cdexport file)], [format: png|tga|tiff|jpeg|exr], [size (of the longer side; Texture Sets worked on smaller are painted again at it, a UDIM tile at a time)], [bake (their mesh maps at that size; default true)], [padding], [quality (of JPEG files, 1 to 100)], [color_space (of colors): srgb|linear_srgb|aces_cg|aces2065_1|display_p3|linear_rec2020], [layered: tiled materials apart: textures without them, how much of each texel is each one's, and one repeat of each; how they go together is in the manifest], [plugins: ["plugin/exporter", ...]: what plugins write with them], [sets]: export

### `export_presets()`

Names of the export presets (built-in and saved)

### `export_model(path, options)`

The plugin must be allowed to write there.

Takes path (.glb, .gltf, .fbx, .obj, .usda or .usdz), [textures (default true)], [polygons (keep faces with more than three corners: FBX, OBJ and USD)], [subdivide: 0-6 (cut every triangle into four, this many times)], [relief (meters from the lowest to the highest: the painted height becomes the shape)], [size], [bake], [padding], [sets]: write the model with its UVs and textures for other programs; returns the files

### `export_layers(layers, folder, options)`

The plugin must be allowed to write there.

Takes layers: [layer, ...], folder, [set]: write what layers lay over the others as PNG files, a picture per channel with their coverage as its opacity, and the mask of a single layer; returns the files

## The project's files

### `files()`

(none): the files the project is made of: name, what it is (mesh, bake, image), path, state (same, changed, missing) and whether the project has a copy

### `update_files(options)`

Needs the permission `edit`.

Takes [names]: read the images that changed on disk again (default: all of them; one undo step); returns files

### `find_files(folder)`

Needs the permission `edit`.

Takes folder: look for the files that are missing in a folder and below; returns files

### `set_file(file, path)`

Needs the permission `edit`.

Takes file (its name or path), path: where a file of the project is now; returns files

### `embed_mesh(embed)`

Needs the permission `edit`.

Takes embed (true: the project keeps a copy of its mesh; false: it needs the file); returns files

### `set_color_space(image, space)`

Needs the permission `edit`.

Takes image (by name), space: srgb|linear_srgb|aces_cg|aces2065_1|display_p3|linear_rec2020: says what the colors of an imported image are; it is read again. Returns files

## Files, texts and settings

### `read_text(path)`

The text (UTF-8) in a file. A path without a drive or a `/` before it is in the plugin's own folder.

### `write_text(path, text, options)`

Writes a text into a file, in the place of what it held. Options: `append`.

### `read_data(path, options)`

Numbers from a binary file. Options: `type` (`u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `f32`, `f64`; `u8`), `offset` (bytes from the start), `count` (all there are), `big_endian`; of records: `group` (how many numbers are together) and `stride` (bytes from one group to the next).

### `write_data(path, numbers, options)`

Writes numbers into a binary file. Options: `type`, `big_endian`, `append`.

### `list_folder(path)`

What is in a folder: a list of dicts with `name`, `path`, `folder` (whether it is one) and `size`.

### `file_size(path)`

How many bytes a file has.

### `data_folder()`

A folder of the plugin's own to write to. It stays when the plugin is updated.

### `get_setting(name, default)`

A setting the plugin kept, or `default`.

### `set_setting(name, value)`

Keeps a setting, also when Cadmium is closed. `null` takes it away.

### `parse_json(text)`

The value a JSON text stands for.

### `to_json(value, options)`

A value as JSON. Options: `pretty`.

## Rows

What a panel or a tool shows: each function gives one row for the list. They change nothing by themselves.

### `section(text)`

A heading.

### `text(text)`

A paragraph.

### `value(label, text)`

A name and a text beside it.

### `slider(label, value, options, change)`

A number to slide. Options: `min` (0), `max` (1), `whole`, `log`, `unit` (a text after the number), `info`. Calls `change(number)`.

### `toggle(label, on, change)`

Something that is on or off. Calls `change(bool)`.

### `choice(label, choices, chosen, change)`

One of a list of texts, by its number from 0. Calls `change(number)`.

### `field(label, text, change)`

A text to type. Calls `change(string)`.

### `color(label, color, change)`

A color, as `"#rrggbb"`. Calls `change(string)`.

### `button(label, run)`

A button. Calls `run()`.

### `buttons(buttons)`

Buttons side by side: a list of dicts with `label` and `run`.

## In tests only

The modules in a plugin's `tests` folder have four functions more, which do what the user does.

### `run_action(name)`

Chooses one of the plugin's entries of the menu, and waits for it.

### `set_row(panel, label, value)`

Changes the row called `label` of a panel (or of a tool), as the user would; of a button, `value` is `null`.

### `use_tool(name, rays)`

Presses the tool at the first ray, drags it over the others and lets go.

### `import_file(name, path)`

Has the plugin's importer `name` read a file.

## Commands of the scripting that plugins do not have

- `version`: `versions()` gives the versions of the API and of Cadmium
- `help`: there is the reference
- `quit`: only the user closes Cadmium
- `presets`: the user's presets are the user's
- `subscribe`: plugins have `on`
- `undo`: what a plugin does is one undo step, and the user's
- `redo`: what a plugin does is one undo step, and the user's
