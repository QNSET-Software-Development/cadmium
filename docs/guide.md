# Using Cadmium

- [Start](#start)
- [Views and mouse](#views-and-mouse)
- [Shortcuts](#shortcuts)
- [Paint](#paint)
- [Layers](#layers)
- [Materials and images](#materials-and-images)
- [Baking](#baking)
- [UVs and real size](#uvs-and-real-size)
- [Light, cameras and renders](#light-cameras-and-renders)
- [Export](#export)
- [Projects and files](#projects-and-files)

## Start

`Ctrl+N` makes a project from `.glb`, `.gltf`, `.fbx`, `.usd`, `.usda`, `.usdc`, `.usdz`, `.obj` or `.abc`. `Ctrl+O` opens a `.cdproj`. You can also drop files on the window.

**Help > First steps** leads from a model to exported textures. `Ctrl+K` finds any command, panel, material, mask or brush by name.

## Views and mouse

| Action | Input |
|---|---|
| Paint | Left drag |
| Orbit | Right drag, or Alt + left drag |
| Pan | Middle drag, or Shift + right drag |
| Zoom | Wheel |
| Brush size | `[` `]`, or Ctrl + wheel |
| Rotate the light | Ctrl + right drag |

The tabs above the view switch between 3D, 2D UV and both. The channel buttons above the 3D view, and **More**, show one channel, the UVs or a baked map.

Drag a panel's tab to move it to another area, or onto the views to float it in its own window. **View > Reset panel layout** restores the default.

## Shortcuts

`F1` lists them all; change them there or in **File > Preferences > Keyboard**.

| Keys | |
|---|---|
| `B` `E` `I` | Paint, erase, eyedropper |
| `A` `K` | Path, particles |
| `X` | Swap white and black on a mask |
| `Y`, `Shift+Y`, `Ctrl+Shift+Y` | Paint, invert, clear the quick mask |
| `F` `G` `W` `L` | Frame model, grid, wireframe, shadows |
| `F5`, `Ctrl+1`-`Ctrl+6` | Perspective or orthographic, views along the axes |
| `Shift+L` | Path tracing |
| `Shift+G` | Graph editor |
| `H`, `Shift+H`, `Alt+Q`, `Alt+H` | Hide part, show only it, only the active Texture Set, everything |
| `Ctrl+Z`, `Ctrl+Shift+Z` | Undo, redo |
| `Ctrl+S`, `Ctrl+E`, `Ctrl+Shift+E` | Save, export textures, export model |

## Paint

- **Brushes** panel: brushes in groups, with search. The star makes a favorite. **Save this brush...** keeps the current one.
- **Quick mask** (`Y`): paint a mask in red on the model. Strokes then stay inside it until you clear it. It is never exported.
- **Path** (`A`): click to lay points. Drag moves one, Backspace deletes it, Enter finishes. A path paints, erases, smudges or blurs along its line, fills its inside, or carries a ribbon: stitches, zips, rope, chain, welds, an image or text.
- **Particles** (`K`): hold and move. Particles leave the brush and paint their way over the surface: leaks, rain, spread, veins, wind.
- Hidden parts are not painted and are not in the way. The eyes in **Texture Sets** hide Texture Sets and parts; Alt + click shows one alone.

## Layers

- Double-click renames, drag reorders or moves into a group, right-click has the rest. Groups nest up to 15 deep.
- Ctrl + click and Shift + click select several.
- `Ctrl+C`, `X` and `V` work across Texture Sets and projects. `Ctrl+Shift+V` pastes linked copies, which follow their original.
- **Channels** above the opacity gives one channel its own opacity and blending.
- **Parts of the model** limits a layer to objects or UDIM tiles.
- **Flattened copy** merges the selected layers into one layer of images and hides the originals.
- **Filter layers** change the layers below: blur, sharpen, high pass, levels, color correction, emboss, bevel, gradient map, height to normal, normal to height. Blurs and other filters that read neighbors continue across UV seams.
- **Masks**: click the mask thumbnail to edit it. Stack paint, fills, images, levels, curves, blurs, warps and generators. An **Anchor** reads another layer's paint, or the stack's result up to a layer.

## Materials and images

- **Library** panel: double-click a material to add it above the selected layer, or a mask to put it on that layer. **Save this layer...** keeps your own; **Export...** writes it as a `.cdmat` file.
- **Images** in a fill layer: one per channel, with **Placement**. Drag the handles in the 3D view to move, rotate and scale. **File > Import material...** takes all images of a material at once.
- **Decals and text** (the sticker button above the layers, or `Ctrl+T`): text, an image or an SVG file. Drag the middle handle to slide it over the surface. The **Warp** projection lays it over corners and holes like a sticker; drag its grid points.
- **Graphs** (`Shift+G`): ready-made patterns, masks and filters with their own settings. Change one or wire your own.
- **Channels**: tick more in the **Texture Set** panel, such as coat, fuzz, anisotropy, subsurface, transmission and thin film (OpenPBR 1.1). **Custom channels** adds up to four values and four colors with names of your own.
- **Tiled material** in a fill's settings: the 3D view shows the material at full detail up close, finer than the Texture Set has room for.
- **Displacement** in the Display window: painted height moves the surface. Set the amount under **Surface** in the Texture Set panel.

## Baking

The **Baking** panel bakes normals, world space normals, position, height, ID, ambient occlusion, curvature, thickness, opacity and bent normals from a high poly or the model itself. A generator that needs maps bakes them automatically.

- **Match: By mesh name** bakes parts named `..._low` from `..._high`.
- **Show cage** shows where rays start. **Skew correction** lets you paint where rays leave the surface straight.
- **Import mesh maps...** takes maps baked in another program.

## UVs and real size

A mesh without UVs gets some when it opens. The **UV Layout** panel shows how good a layout is and makes new ones:

- **Unwrap** finds the seams, flattens the islands within the stretch you allow, and packs them.
- **Repack** keeps the islands and only places them again, over up to 50 UDIM tiles.
- **Mark seams**: click edges on the model. Shift + click marks the path from the last one, Ctrl + click the whole edge.
- **Edit islands**: move, scale and rotate them in the 2D view. Enter applies.
- **Restore original UVs** goes back to the mesh's own.

Paint keeps its place on the model. The mesh file is never changed; export the model to use the new UVs elsewhere.

**Real size** in the same panel sets how large the model is. Brushes can then be sized in real units, images can have a real width, and **Set resolutions** matches a texel density.

When UVs reach outside the 0-1 square, Cadmium asks: **Fold into 0-1** paints one texture that repeats, **Paint as UDIM tiles** reads every square as a tile. UDIM meshes are painted as one Texture Set per material, across tile borders, and exported one file per tile. **UDIM tiles** in the Texture Set panel lowers the resolution of single tiles.

Texture Sets go up to 8192 x 8192 and need not be square.

## Light, cameras and renders

The buttons above the 3D view:

- **Light**: seven environments or your own HDRI (`.hdr`, `.exr`), the main light, shadows, background and wireframe.
- **Cameras**: lens, field of view and saved cameras. Cameras of a glTF, FBX or USD file are imported.
- **Display**: tone mapping (film, sRGB, ACES, AgX, neutral, or an OpenColorIO configuration or LUT), displacement, and lens effects such as bloom, depth of field and color correction. Exported textures are not affected.
- **Render**: path tracing in the view, with denoising. **Save image...** writes up to 8192 pixels a side, with a transparent background if you like.

## Export

**File > Export textures...** (`Ctrl+E`) exports the ticked Texture Sets with a preset:

- Separate maps, glTF, Unreal Engine (packed), Unity Built-in / URP, Unity HDRP, specular/glossiness or OpenPBR. Duplicate a preset to edit it: each output file takes any channel, baked map or constant per component. **Save as a file...** shares it (`.cdexport`).
- PNG, TGA, TIFF, JPEG or EXR, 8 or 16 bits. **Size** can be larger than the Texture Sets: everything is then painted again at that size.
- **Colors in** sets the color space.
- **Separate tiled materials** writes the textures without them (`_Unique`), their weights (`_Weights1`, `_Weights2`) and one repeat of each. The manifest's `layered` entry has the formulas for a shader.

**File > Export model...** (`Ctrl+Shift+E`) writes glTF, FBX, USD or OBJ with textures and the current UVs. It can subdivide the mesh and turn painted height into real shape.

## Projects and files

- A project is one `.cdproj` file. `.ffproj` and `.dfproj` projects from Firefly and Dragonfly, Cadmium's earlier names, still open.
- **File > Project files...** lists the mesh, high polys and images. Images changed in another program are updated from there, and moved files are found again by name.
- **File > Replace mesh...** moves the project to a revised model. Paint follows the surface.
- Unsaved work is autosaved to a recovery folder and offered after a crash.
- **Help > Show log folder** opens the logs and crash reports (`%APPDATA%\Cadmium\data\logs`).
- **Preferences > Performance** limits the graphics memory for undo and for Texture Sets.
