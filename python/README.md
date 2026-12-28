# Cadmium for Python

Drives a headless Cadmium from scripts and builds. Needs Python 3.9 or newer.

```bash
cargo build --release -p cadmium-app
pip install -e python
```

```python
import cadmium

with cadmium.Cadmium() as cad:
    cad.open("crate.glb", resolution=2048)
    cad.insert_smart_material("Rusty Iron")
    cad.bake()
    cad.export("out/textures", preset="Unreal Engine (packed)")
    cad.save("crate.cdproj")
```

The package starts `cadmium --serve`. It finds `cadmium` on `PATH` or built in this repository; otherwise set `CADMIUM_EXE`. `CADMIUM_NO_GPU=1` keeps it on the CPU. Commands refuse unknown parameters and values of the wrong type, and a failed command raises an error that says why. `cad.help()` lists the commands of the session.

[`examples/batch_export.py`](examples/batch_export.py) textures a folder of meshes.

## Layers

Filter layers and anchors:

```python
cad.add_layer("filter", filter="blur")
cad.set_filter("Blur", radius=0.01, channels=["roughness"])
cad.set_filter("Blur", kind="gradient_map", stops=[(0, "#202040"), (1, "#f0c060")])
cad.add_anchor("Gloss", "Blur", channel="roughness", stack=True)
```

Links, parts and flattening:

```python
cad.copy_layers(["Rust"], set="Body", to="Door", linked=True)   # follows "Rust" in Body
cad.limit_layer("Rust", set="Body", objects=["Bumper"])         # only on that object
cad.set_layer("Rust", set="Body", channel="roughness", opacity=0.5)
cad.flatten(["Rust", "Dirt"], set="Body")
```

Images and materials:

```python
wall = cad.import_material(["Bricks_Color.png", "Bricks_Roughness.png", "Bricks_Normal.png"])
cad.set_fill(wall["layer"], placement={"projection": "triplanar", "size": 0.3})
cad.set_fill("Cloth", textures={"roughness": "canvas"})   # a built-in texture
cad.save_material(wall["layer"], "bricks.cdmat", group="Walls", tags="old red")
cad.load_material("bricks.cdmat")                          # cad.library() lists the built-in ones
```

Graphs, custom channels and tiled materials:

```python
wall = cad.add_layer("graph", graph="Brick Wall", name="Wall")        # cad.graphs() lists the ready-made ones
cad.set_fill(wall, graph_values={"rows": 20, "wear": 0.8}, graph_seed=7)
stripes = cad.set_graph({"name": "Stripes", "nodes": [
    {"id": 1, "kind": "waves", "inputs": {"across": 12}},               # cad.node_kinds() says what there is
    {"id": 2, "kind": "output", "channel": "roughness", "inputs": {"value": {"node": 1}}}]})
cad.add_channel("Wetness"); cad.set_fill("Puddles", values={"Wetness": 1.0})
cad.tile_layer(wall, size=2048)                                       # shown up close at that detail
cad.export("out/game", layered=True)                                  # textures, weights and tiles apart
```

## Painting

A stroke goes through points given as rays (painted where each meets the model) or as UVs.

```python
rays = [(-0.3 + 0.1 * i, 0.2, 5, 0, 0, -1) for i in range(7)]   # origin and direction
cad.paint("Layer 1", rays=rays, size=0.05, base_color="#c03020", roughness=0.4)
rust = cad.add_layer("fill", name="Rust")
cad.set_fill(rust, base_color="#804020", height=-0.2)
cad.add_effect(rust, "edge_wear", level=0.6, breakup={"amount": 0.3})
cad.add_effect(rust, "paint")
cad.paint(rust, uvs=[(0.2, 0.5), (0.4, 0.5)], mask=True, value=1.0)
print(cad.mask(rust))
```

Other tools:

```python
cad.paint("Layer 1", rays=rays, tool="smudge", size=0.05)
cad.paint("Layer 1", uvs=[(0.6, 0.5), (0.7, 0.5)], tool="clone", source=(0.2, 0.5))
cad.paint("Layer 1", rays=rays, tool="blur", blur=0.8, channels=["base_color"])
cad.paint("Layer 1", uvs=[(0.5, 0.5)], size=0.2, image="decal.png", image_size=0.4,
         image_center=(0.5, 0.5))
cad.paint("Layer 1", rays=rays[:1], fill="uv_island", base_color="#203040")
cad.paint("Layer 1", rays=rays, alpha="star", scatter=1.0, mirror="x", base_color="#ffd040")
cad.paint("Layer 1", rays=rays, brush="Dry brush", base_color="#804020")   # cad.brushes() lists them
```

## UVs, baking and export

```python
cad.unwrap(seams="hard_surface", crease=40, margin=8)      # what is painted stays on the model
cad.pack_uvs(tiles=2, facing="up")                         # the same islands, over two UDIM tiles
cad.mark_seams(along="sharp"); cad.unwrap(seams="marked")  # cut where you say, and nowhere else
cad.move_islands([{"uv": [0.2, 0.7], "by": [0.3, 0], "turn_deg": 90}])
cad.import_mesh_maps(["crate_ao.png", "crate_id.png"])     # baked in another program
print(cad.uv_layout()[0]["texels_per_cm"], cad.uv_layout()[0]["filled"])
cad.set_model_size(height=1.8)                             # meters
cad.set_fill("Bricks", textures={"base_color": "bricks"}, placement={"real_width": 0.5})
cad.bake()                                                 # only what would come out different
cad.export("out/4k", size=4096, format="exr")              # larger than it is worked on
cad.find_files("D:/library"); cad.update_files()           # images that moved or changed
cad.export_model("out/crate.glb")                          # or .gltf, .fbx, .usda, .usdz, .obj
```

`cad.replace_mesh("crate_v2.glb")` moves the project to a revised model. Texture Sets stay with their materials, paint follows the surface, and new materials get Texture Sets.

## View and renders

```python
cad.insert_smart_material("Lacquered Car Paint")           # brings the channels it needs
cad.set_surface(coat_ior=1.6, subsurface_radius=0.8)       # what is the same all over (OpenPBR 1.1)
cad.set_view(light={"environment": "Sunset"}, shape={"on": True}, effects={"on": True, "bloom": {"on": True}})
cad.render("out/ball.png", 1920, 1080, samples=64, denoise=True)  # path traced; without samples, as the view draws it
cad.set_color_space("Wall_Color", "aces_cg")               # what an imported image is in
cad.export("out/aces", format="exr", color_space="aces_cg")
```

Hidden parts and cameras:

```python
cad.hide(objects=["Helmet"])          # or sets=["Metal"]
cad.show()                            # everything; cad.show(objects=["Head"], only=True)
cad.add_camera(eye=(0, 1.6, 3), target=(0, 1.5, 0), name="Portrait", fov=30)
```

## Events

`Cadmium(on_event=...)` with `cad.subscribe("log", "progress", "opened", "changed", "baked", "saved", "exported")` reports what happens while commands run.

The protocol is one JSON command per line on stdin; see [`script.rs`](../crates/core/src/script.rs).
