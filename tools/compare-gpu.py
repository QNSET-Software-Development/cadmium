"""Paints with every built-in brush, lays pictures in every way and stacks every smart material,
mask and filter, on the graphics card and on the processor, and compares the exported maps.

What a texture looks like is defined by the processor's code; the graphics card has to give the
same. This is the small check of that with a real card: one short stroke per brush, one export
per way to lay a picture. It never runs two sessions at a time.

    python -X utf8 tools/compare-gpu.py [--exe target/release/cadmium-cli.exe] [--keep folder]
        [--resolution 512]
        [--only brushes|pictures|stacks|hidden|layers|decals|uvs|shapes|openpbr|graphs]
        [--brush "Dry brush"]

Ends with 1 when the maps differ by more than rounding explains.
"""

import argparse
import json
import os
import random
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
import cadmium  # noqa: E402

COLUMNS, ROWS = 8, 12
# A texel may differ by this much (of 255) without counting, and this share of texels may differ
# by more: a stamp's edge falls on one side of a texel or the other.
CLOSE = 3
MAY_DIFFER = 0.002


def png(path):
    """A PNG's (width, height, channels, samples as numbers from 0 to 255)."""
    data = Path(path).read_bytes()
    at, idat, head = 8, b"", None
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at : at + 8])
        body = data[at + 8 : at + 8 + size]
        if kind == b"IHDR":
            head = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        at += size + 12
    width, height, depth, color = head[:4]
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color]
    step = channels * depth // 8
    stride = width * step
    raw, out, last = zlib.decompress(idat), bytearray(), bytearray(stride)
    for y in range(height):
        start = y * (stride + 1)
        how, line = raw[start], bytearray(raw[start + 1 : start + 1 + stride])
        if how == 1:
            for i in range(step, stride):
                line[i] = (line[i] + line[i - step]) & 255
        elif how == 2:
            for i in range(stride):
                line[i] = (line[i] + last[i]) & 255
        elif how == 3:
            for i in range(stride):
                left = line[i - step] if i >= step else 0
                line[i] = (line[i] + (left + last[i]) // 2) & 255
        elif how == 4:
            for i in range(stride):
                a = line[i - step] if i >= step else 0
                b, c = last[i], last[i - step] if i >= step else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                near = a if pa <= pb and pa <= pc else b if pb <= pc else c
                line[i] = (line[i] + near) & 255
        out += line
        last = line
    if depth == 16:
        wide = struct.unpack(f">{len(out) // 2}H", bytes(out))
        return width, height, channels, [v / 257 for v in wide]
    return width, height, channels, out


def write_png(path, width, height, rgba):
    def chunk(kind, body):
        crc = zlib.crc32(kind + body)
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    rows = b"".join(
        b"\0" + bytes(rgba[y * width * 4 : (y + 1) * width * 4]) for y in range(height)
    )
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def brushes(cad, folder, args):
    """One stroke with each brush, side by side on a flat model."""
    cad.open("fixture:split_seam_plane", resolution=args.resolution)
    names = [n for group in cad.brushes().values() for n in group]
    if args.brush:
        names = [n for n in names if n.lower() == args.brush.lower()]
    for k, name in enumerate(names[: COLUMNS * ROWS]):
        x = -1 + 2 * (k % COLUMNS + 0.5) / COLUMNS
        y = (k // COLUMNS + 0.5) / ROWS
        points = [(-0.07, -0.01), (-0.03, 0.015), (0.02, 0.0), (0.07, 0.01)]
        cad.paint(
            "Layer 1",
            rays=[(x + dx, y + dy, 5, 0, 0, -1) for dx, dy in points],
            brush=name,
            radius=0.022,
            base_color="#c08040",
            roughness=0.2,
            metallic=0.8,
            height=0.5,
        )
    yield f"{len(names)} brushes", cad.export(folder / "brushes", format="png")


def pictures(cad, folder, args):
    """A colour, a value and a normal map laid in every way, on layers and in a mask."""
    side = min(args.resolution, 256)
    image, normal = folder / "image.png", folder / "normal.png"
    rng = random.Random(7)
    w, h = 48, 32
    write_png(
        image, w, h,
        [v for _ in range(w * h) for v in (*(rng.randrange(256) for _ in range(3)), rng.choice((255, 255, 128, 0)))],
    )
    write_png(
        normal, w, h,
        [v for _ in range(w * h) for v in (rng.randrange(80, 176), rng.randrange(80, 176), 230, 255)],
    )
    ways = [
        ("uv", {"projection": "uv", "size": 1}),
        ("uv turned", {"projection": "uv", "size": 0.3, "rotation_deg": 25, "offset": [0.2, -0.1]}),
        ("uv mirrored", {"projection": "uv", "size": 0.4, "repeat": "mirror", "stretch": 1.5}),
        ("uv once", {"projection": "uv", "size": 0.6, "repeat": "once", "rotation_deg": 10}),
        ("triplanar", {"projection": "triplanar", "size": 0.3}),
        ("triplanar turned", {"projection": "triplanar", "size": 0.2, "turn_deg": [20, 40, 10], "blend": 0.8}),
        ("planar", {"projection": "planar", "size": 0.4, "turn_deg": [10, 30, 0], "max_angle_deg": 70, "depth": 0.6}),
        ("planar once", {"projection": "planar", "size": 0.3, "repeat": "once", "center": [0.05, 0.1, 0]}),
        ("cylindrical", {"projection": "cylindrical", "size": 0.25, "turn_deg": [0, 0, 15]}),
        ("spherical", {"projection": "spherical", "size": 0.2, "repeat": "mirror", "rotation_deg": 30}),
    ]
    for model in ("uv_sphere", "cube", "udim_plane"):
        cad.open(f"fixture:{model}", resolution=side)
        fill = cad.add_layer("fill")
        cad.set_fill(
            fill,
            clear=["base_color", "metallic"],
            textures={
                "base_color": str(image),
                "roughness": {"texture": str(image), "component": "green", "low": 0.1, "high": 0.9},
                "metallic": "concrete",
                "normal": {"texture": str(normal), "strength": 1.5},
                "height": {"texture": "leather", "low": -0.2, "high": 0.3},
            },
        )
        mask = cad.add_effect(fill, "picture", texture="canvas", placement={"size": 0.5})
        cad.add_effect(fill, "blur", radius=0.004)
        # (Every way on the ball; the others for what they are: hard edges, tiles.)
        for name, placement in ways if model == "uv_sphere" else ways[1:8:3]:
            cad.set_fill(fill, placement=placement)
            cad.set_effect(fill, mask, placement=placement)
            yield f"{name} on {model}", cad.export(folder / f"{model} {name}", format="png")


def stacks(cad, folder, args):
    """Every smart material, smart mask, generator and filter, over baked maps."""
    side = min(args.resolution, 256)

    def fresh():
        cad.open("fixture:step_block", resolution=side)
        cad.bake()

    fresh()
    for name in cad.smart_materials():
        layer = cad.insert_smart_material(name)
        yield f"material {name}", cad.export(folder / f"m {name}", format="png")
        cad.delete_layer(layer)
    rust = cad.add_layer("fill")
    cad.set_fill(rust, base_color="#a04010", roughness=0.9, metallic=0.2, height=0.3)
    for name in cad.smart_masks():
        cad.apply_smart_mask(rust, name)
        yield f"mask {name}", cad.export(folder / f"k {name}", format="png")
    for style in ("Smooth", "Turbulent", "Ridged"):
        cad.remove_mask(rust)
        cad.add_effect(rust, "noise", style=style.lower(), scale=0.08)
        cad.add_effect(rust, "warp", intensity=0.02)
        cad.add_effect(rust, "blur", radius=0.01)
        yield f"noise {style}", cad.export(folder / f"n {style}", format="png")
    for kind in ("blur", "sharpen", "high_pass", "emboss", "bevel", "height_to_normal", "normal_to_height"):
        layer = cad.add_layer("filter", filter=kind)
        yield f"filter {kind}", cad.export(folder / f"f {kind}", format="png")
        cad.delete_layer(layer)


def hidden(cad, folder, args):
    """Strokes painted while parts of the model are hidden: through a camera, past what is in
    the way."""
    # Three squares behind each other, smaller towards the viewer, each an object. The front two
    # share a material.
    lines = ["vt 0 0", "vt 1 0", "vt 1 1", "vt 0 1", "vt 0.4 0", "vt 0.6 0", "vt 0.6 1", "vt 0.4 1"]
    for k, (name, material, size, z) in enumerate(
        [("Front", "Glass", 0.4, 1.0), ("Middle", "Glass", 0.7, 0.0), ("Rear", "Body", 1.0, -1.0)]
    ):
        lines += [f"o {name}", f"usemtl {material}"]
        lines += [f"v {x * size} {y * size} {z}" for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        # (Beside each other in the texture they share.)
        uv = {"Front": (1, 5, 8, 4), "Middle": (6, 2, 3, 7), "Rear": (1, 2, 3, 4)}[name]
        lines.append("f " + " ".join(f"{4 * k + 1 + i}/{uv[i]}" for i in range(4)))
    model = folder / "squares.obj"
    model.write_text("\n".join(lines) + "\n")
    side = min(args.resolution, 256)
    camera = {"eye": [0.6, 0.4, 6], "target": [0, 0, 0], "fov": 40}
    across = [(x / 10, 0.15 * (-1) ** x, 5, 0, 0, -1) for x in range(-6, 7)]
    ways = [
        ("nothing", {}),
        ("the front", {"objects": ["Front"]}),
        ("front and middle", {"objects": ["Front", "Middle"]}),
        ("the material in front", {"sets": ["Glass"]}),
        ("one of each", {"objects": ["Front"], "sets": ["Body"]}),
    ]
    for name, parts in ways:
        cad.open(model, resolution=side)
        for material in ("Glass", "Body"):
            under = cad.add_layer("fill", set=material)
            cad.set_fill(under, set=material, base_color="#406080", roughness=0.7,
                         textures={"base_color": "concrete"})
        if parts:
            cad.hide(**parts)
        seen = [s["name"] for s in cad.info()["texture_sets"] if not s["hidden"]]
        for material in seen:
            top = cad.add_layer("paint", set=material)
            same = {"set": material, "rays": across, "camera": camera, "radius": 0.12}
            # A stroke that begins on another set's surface is that set's.
            try:
                cad.paint(top, base_color="#e02010", roughness=0.2, occlusion=True, **same)
                cad.paint(top, tool="smudge", sample_all=True, **same)
                cad.paint(top, tool="clone", source=(0.05, 0.3, 5, 0, 0, -1), sample_all=True, **same)
                cad.paint(top, tool="blur", blur=0.8, **same)
            except cadmium.CadmiumError as e:
                print(f"  ({name}, {material}: {e})")
        cad.show()
        yield f"hidden: {name}", cad.export(folder / f"h {name}", format="png")


def layers(cad, folder, args):
    """What layers do beside their content: opacity and blending per channel, limits to parts of the
    model, linked copies, and flattened copies, which have to look as what they are copies of."""
    # A strip of four squares: two objects, on two UDIM tiles each, and a second material above.
    lines, count = [], 0
    for name, material, squares in [
        ("Left", "Strip", [(0, 0, 0.0, 0.0), (1, 0, 1.0, 0.0)]),
        ("Right", "Strip", [(2, 0, 0.0, 0.5), (3, 0, 1.0, 0.5)]),
        ("Top", "Lid", [(0, 1, 0.0, 0.0), (1, 1, 0.5, 0.0), (2, 1, 0.0, 0.5), (3, 1, 0.5, 0.5)]),
    ]:
        lines += [f"o {name}", f"usemtl {material}"]
        for x, y, u, v in squares:
            for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1)):
                lines.append(f"v {x + dx - 2} {y + dy - 1} 0")
                lines.append(f"vt {u + 0.04 + dx * 0.42} {v + 0.04 + dy * 0.42}")
            lines.append("f " + " ".join(f"{count + i}/{count + i}" for i in range(1, 5)))
            count += 4
    model = folder / "strip.obj"
    model.write_text("\n".join(lines) + "\n")
    cad.open(model, resolution=min(args.resolution, 256))

    def look(name):
        return f"layers: {name}", cad.export(folder / f"l {name}", format="png")

    base = cad.add_layer("fill", set="Strip")
    cad.set_fill(base, base_color="#607080", roughness=0.7, metallic=0.1, height=0.1,
                 textures={"base_color": "concrete", "normal": {"texture": "leather"}})
    paint = cad.add_layer("paint", set="Strip", name="Paint")
    for y, color in ((-0.7, "#e03020"), (-0.1, "#20a0e0")):
        cad.paint(paint, rays=[(x / 5, y + 0.1 * (x % 2), 5, 0, 0, -1) for x in range(-9, 10)],
                  radius=0.16, hardness=0.3, base_color=color, roughness=0.15, metallic=0.9, height=0.4)
    cad.set_layer(paint, opacity=0.8)
    cad.set_layer(paint, channel="Roughness", opacity=0.5, blend="Multiply")
    cad.set_layer(paint, channel="Metallic", visible=False)
    cad.set_layer(paint, channel="Height", blend="Add")
    yield look("channels")
    cad.limit_layer(paint, only=["Left"])
    yield look("one object")
    cad.limit_layer(paint, exclude_tiles=[1002])
    yield look("all but a tile")
    tint = cad.add_layer("fill", set="Strip", name="Tint")
    cad.set_fill(tint, base_color="#ffc040", roughness=0.9, metallic=0.5, height=-0.2)
    cad.set_layer(tint, blend="Multiply", opacity=0.9)
    cad.add_effect(tint, "noise", scale=0.1)
    cad.add_effect(tint, "blur", radius=0.01)
    cad.limit_layer(tint, only=["Right"], tiles=[1001])
    soft = cad.add_layer("filter", set="Strip", filter="blur", name="Soft")
    cad.set_filter(soft, radius=0.02)
    cad.limit_layer(soft, tiles=[1002])
    group = cad.group_layers([tint, soft], name="Group")
    cad.set_layer(group, opacity=0.7)
    cad.set_layer(group, channel="Base Color", opacity=0.6)
    cad.set_layer(group, channel="Height", visible=False)
    yield look("a group")
    # The strokes painted here reach the other material, and the copy there has them.
    cad.copy_layers([paint], to="Lid", linked=True)
    (again,) = cad.copy_layers([group], set="Strip", linked=True)
    cad.set_layer(again, set="Strip", blend="Screen", opacity=0.5)
    cad.paint(paint, set="Strip", radius=0.3, base_color="#f0f0f0", roughness=0.4, height=0.2,
              rays=[(x / 4, -0.12, 5, 0, 0, -1) for x in range(-7, 8)])
    yield look("linked copies")
    files = cad.export_layers([paint], folder / "l alone", set="Strip")
    files += cad.export_layers([paint, group], folder / "l together", set="Strip")
    yield "layers: alone", {"files": [{"path": f} for f in files]}
    cad.flatten([paint, group, again], set="Strip")
    yield look("flattened")


MODES = ["Normal", "Multiply", "Screen", "Overlay", "Add", "Subtract", "Darken", "Lighten", "Difference",
         "Hue", "Saturation", "Color", "Luminosity"]


def blends(cad, folder, args):
    """Every blend mode, of layers and of groups that are put together by themselves: with half
    covered places, groups in groups, filters, and what reads the stack inside of them."""
    cad.open("fixture:cube", resolution=min(args.resolution, 256))
    base = cad.add_layer("fill", set="Side")
    cad.set_fill(base, base_color="#a06030", roughness=0.6, metallic=0.3, height=0.2,
                 textures={"base_color": "concrete"})
    colors = cad.add_layer("paint", set="Side", name="Colours")
    for k, color in enumerate(("#f02010", "#10c040", "#2040f0", "#808080", "#f0e020")):
        cad.paint(colors, uvs=[(0.02 + 0.04 * i, 0.1 + 0.19 * k + 0.002 * i) for i in range(25)], size=0.1, hardness=0.2,
                  flow=0.6, base_color=color, roughness=0.2 * k, metallic=1 - 0.2 * k, height=0.3 - 0.1 * k)
    tint = cad.add_layer("fill", set="Side", name="Tint")
    cad.set_fill(tint, base_color="#4080c0", roughness=0.4, metallic=0.8, height=-0.1)
    cad.add_effect(tint, "noise", scale=0.15)
    for mode in MODES:
        cad.set_layer(tint, blend=mode, opacity=0.8)
        yield f"blends: layer {mode}", cad.export(folder / f"b l {mode}", format="png")
    cad.set_layer(tint, blend="Multiply")
    group = cad.group_layers([colors, tint], set="Side", name="Group")
    cad.add_effect(group, "gradient")
    for mode in ["Pass through", *MODES]:
        cad.set_layer(group, blend=mode, opacity=0.9)
        yield f"blends: group {mode}", cad.export(folder / f"b g {mode}", format="png")
    cad.set_layer(group, blend="Overlay")
    cad.set_layer(group, channel="Roughness", blend="Pass through", opacity=0.6)
    cad.set_layer(group, channel="Height", blend="Add")
    # In the group: one that passes through and one that does not, filters, an anchor to the stack.
    more = cad.add_layer("fill", set="Side", name="More")
    cad.move_layer(more, set="Side", into=group)
    cad.set_fill(more, graph="Checker") if "Checker" in str(cad.graphs()) else cad.set_fill(more, base_color="#d0d020")
    cad.set_layer(more, blend="Difference", opacity=0.5)
    cad.add_effect(more, "cellular")
    for kind in ("Pass through", "Hue"):
        inner = cad.group_layers([more], set="Side", name=f"Inner {kind}")
        cad.set_layer(inner, blend=kind, opacity=0.7)
        yield f"blends: in a group {kind}", cad.export(folder / f"b i {kind}", format="png")
    for kind in ("levels", "color_correction", "blur", "sharpen", "emboss", "height_to_normal"):
        soft = cad.add_layer("filter", set="Side", filter=kind)
        cad.move_layer(soft, set="Side", into=group)
        yield f"blends: {kind} in a group", cad.export(folder / f"b f {kind}", format="png")
        cad.delete_layer(soft)
    top = cad.add_layer("fill", set="Side", name="Top")
    cad.move_layer(top, set="Side", into=group)
    cad.set_fill(top, base_color="#ffffff", height=0.4)
    cad.add_anchor(top, colors, channel="base_color", stack=True)
    yield "blends: an anchor in a group", cad.export(folder / "b anchor", format="png")
    cad.set_channels(["Base Color", "Roughness", "Metallic", "Normal", "Height", "Coat", "Fuzz Color"], set="Side")
    cad.set_fill(tint, values={"Coat": 0.7, "Fuzz Color": "#c04080"})
    cad.set_layer(group, channel="Fuzz Color", blend="Color")
    cad.set_layer(group, channel="Coat", blend="Add")
    yield "blends: more channels", cad.export(folder / "b more", format="png")


def decals(cad, folder, args):
    """Pictures and texts that cut a layer out, warped ones, and what is laid along paths."""
    side = min(args.resolution, 256)
    image = folder / "decal.svg"
    image.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 60 40">'
        '<defs><linearGradient id="g"><stop stop-color="#f04010"/><stop offset="1" stop-color="#1060f0" stop-opacity="0.2"/>'
        '</linearGradient></defs><path d="M5 5 L55 12 L48 36 L12 30 Z" fill="url(#g)"/>'
        '<circle cx="30" cy="20" r="8" fill="#ffffff"/></svg>'
    )
    ray = lambda x, y: (x, y, 5, 0, 0, -1)
    look = lambda name: (f"decals: {name}", cad.export(folder / f"d {name}", format="png"))
    for model in ("uv_sphere", "cube"):
        cad.open(f"fixture:{model}", resolution=side)
        base = cad.add_layer("fill")
        cad.set_fill(base, base_color="#405060", roughness=0.8, metallic=0.2, height=0)
        cad.add_decal(image, ray=ray(0.05, 0.05), size=0.35, turn=20, roughness=0.1, height=0.3)
        yield look(f"planar on {model}")
        decal = cad.add_decal(image, ray=ray(-0.1, 0.1), size=0.5, metallic=0.9, warp={})
        cad.add_effect(decal, "noise", scale=0.1)
        yield look(f"warped on {model}")
        text = cad.add_decal(
            text="Cadmium\n48", ray=ray(0, 0), size=0.45, base_color="#ffe020", height=-0.4,
            warp={"columns": 5, "rows": 3, "points": [{"column": 0, "row": 3, "ray": ray(-0.3, 0.45)}]},
        )
        cad.set_layer(text, opacity=0.8, blend="Screen")
        yield look(f"text on {model}")
        cad.set_text(text, "Hull 7", outline=0.04)
        cad.set_fill(text, warp={"fit": "project", "size": [0.4, 0.15], "depth": 0.1, "lay": True})
        cad.add_effect(
            base, "picture", texture=str(image),
            warp={"columns": 3, "rows": 3, "size": [0.6, 0.4], "fit": "flat"},
            placement={"projection": "warp", "center": [0, 0, 0.2]},
        )
        yield look(f"warped mask on {model}")
        # Linked copies in their place, and pictures of them, look the same.
        copies = [*cad.copy_layers([decal], linked=True), *cad.copy_layers([text], linked=True)]
        for layer in (decal, text):
            cad.set_layer(layer, visible=False)
        yield look(f"linked on {model}")
        cad.flatten(copies)
        yield look(f"flattened on {model}")
    # Along paths, over paint that is there.
    cad.open("fixture:uv_sphere", resolution=side)
    cad.paint("Layer 1", rays=[ray(x / 5, 0.1 * (x % 2)) for x in range(-4, 5)], radius=0.3,
              base_color="#3060a0", roughness=0.6, height=0.1)
    way = [ray(-0.6, -0.1), ray(-0.2, 0.4), ray(0.2, -0.3), ray(0.6, 0.2)]
    along = lambda k, **p: cad.paint(
        "Layer 1", rays=[(x, y + k, *rest) for x, y, *rest in way], path=True, **p)
    paint = {"base_color": "#e0c040", "roughness": 0.2, "height": 0.6}
    along(0, radius=0.08, ribbon="zip", **paint)
    along(0.25, radius=0.06, ribbon={"picture": "stitches", "stretch": 1.5}, opacity=0.7, **paint)
    along(-0.25, radius=0.1, ribbon={"text": "Danger"}, **paint)
    yield look("ribbons")
    along(0.1, radius=0.1, hardness=0.4, filled=True, base_color="#20a040", metallic=1)
    along(-0.1, radius=0.05, ribbon={"picture": str(image), "fit": "repeat"}, roughness=0.5)
    along(0.15, radius=0.05, tool="erase", ribbon="chain")
    yield look("filled")
    along(0.05, radius=0.08, tool="smudge")
    along(-0.2, radius=0.12, tool="blur")
    yield look("smudged")
    # On a mask, and mirrored.
    fill = cad.add_layer("fill")
    cad.set_fill(fill, base_color="#c02080", roughness=0.3)
    cad.add_mask(fill, base="black")
    cad.add_effect(fill, "paint")
    cad.paint(fill, rays=way, path=True, mask=True, radius=0.1, ribbon="rope", mirror="xy", value=0.9)
    cad.paint(fill, rays=way[:3], path=True, mask=True, radius=0.05, filled=True, radial=3, value=0.5)
    yield look("on a mask")


def uvs(cad, folder, args):
    """What is painted before the UVs are made anew, and after: strokes, pictures that lie by the
    UVs, mesh maps, UDIM tiles that come and go."""
    side = min(args.resolution, 256)
    ray = lambda x, y: (x, y, 5, 0, 0, -1)
    look = lambda name: (f"uvs: {name}", cad.export(folder / f"u {name}", format="png"))
    for model in ("step_block", "uv_sphere"):
        cad.open(f"fixture:{model}", resolution=side)
        cad.bake()
        base = cad.add_layer("fill")
        cad.set_fill(base, base_color="#406080", roughness=0.7, metallic=0.2,
                     textures={"base_color": "concrete", "normal": {"texture": "leather"}})
        rust = cad.add_layer("fill")
        cad.set_fill(rust, base_color="#a04010", roughness=0.9, height=0.2,
                     textures={"metallic": "canvas"}, placement={"projection": "triplanar"})
        cad.apply_smart_mask(rust, cad.smart_masks()[0])
        paint = cad.add_layer("paint")
        stroke = lambda y, **p: cad.paint(
            paint, rays=[ray(x / 6, y + 0.1 * (x % 2)) for x in range(-4, 5)], **p)
        stroke(0.0, radius=0.14, hardness=0.3, base_color="#e0c040", roughness=0.2, height=0.4)
        stroke(0.2, radius=0.08, tool="smudge")
        for name, way in (
            ("hard", {"seams": "hard_surface", "crease": 40}),
            ("tiles", {"seams": "automatic", "tiles": 3, "facing": "up"}),
            ("organic", {"seams": "organic", "stretch": 0.5}),
        ):
            cad.unwrap(**way)
            stroke({"hard": -0.2, "tiles": 0.3, "organic": -0.35}[name], radius=0.07,
                   base_color="#20c0a0", metallic=0.9)
            yield look(f"{name} {model}")
        cad.pack_uvs(facing="any", margin=6)
        yield look(f"packed {model}")
        cad.restore_uvs()
        yield look(f"restored {model}")


def shapes(cad, folder, args):
    """Textures that are not square, and tiles beside each other: strokes in the model and in the
    texture, stencils, pictures, relief, and filters whose sizes are shares of the texture."""
    side = min(args.resolution, 256)
    image = folder / "shape.png"
    rng = random.Random(11)
    write_png(image, 40, 24, [v for _ in range(40 * 24) for v in (*(rng.randrange(256) for _ in range(3)), 255)])
    ray = lambda x, y: (x, y, 5, 0, 0, -1)
    look = lambda name: (f"shapes: {name}", cad.export(folder / f"s {name}", format="png"))
    for model, size in (
        ("split_seam_plane", [side, side // 2]), ("uv_sphere", [side // 4, side]), ("udim_plane", [side, side // 2]),
    ):
        cad.open(f"fixture:{model}", resolution=side)
        cad.set_resolution(size)
        for way in ("uv", "triplanar"):
            fill = cad.add_layer("fill")
            cad.set_fill(fill, textures={"base_color": str(image), "height": "bricks"}, roughness=0.6,
                         placement={"projection": way, "size": 0.5})
            cad.set_layer(fill, opacity=0.7)
        top = cad.add_layer("paint", name="Top")
        cad.paint(top, rays=[ray(x / 6, 0.1 * (x % 2)) for x in range(-5, 6)], radius=0.12, hardness=0.4,
                  base_color="#e0c040", height=0.5, metallic=0.8)
        try:
            points = [(0.2 + 0.05 * x, 0.4 + 0.02 * x) for x in range(8)]
            cad.paint(top, uvs=points, radius=0.15, image=image, image_size=0.3, image_center=(0.4, 0.5))
            cad.paint(top, uvs=points, radius=0.1, tool="clone", source=(0.6, 0.6))
            cad.paint(top, uvs=points, radius=0.1, tool="smudge")
            cad.paint(top, uvs=points, radius=0.1, tool="blur", blur=0.8)
        except cadmium.CadmiumError as e:
            print(f"  ({model}: {e})")
        yield look(f"painted {model}")
        for kind in ("blur", "emboss", "height_to_normal", "normal_to_height"):
            layer = cad.add_layer("filter", filter=kind)
            yield look(f"{kind} {model}")
            cad.delete_layer(layer)
        mask = cad.add_effect(fill, "noise", scale=0.1)
        cad.add_effect(fill, "blur", radius=0.02)
        cad.add_effect(fill, "warp", intensity=0.03)
        yield look(f"mask {model}")
        cad.flatten(["Top"])
        yield look(f"flattened {model}")


# Maps that have to be the same but for rounding, on either side.
ALIKE = [("layers: linked copies", "layers: flattened")] + [
    (f"decals: warped mask on {model}", f"decals: {other} on {model}")
    for model in ("uv_sphere", "cube")
    for other in ("linked", "flattened")
]


def openpbr(cad, folder, args):
    """All of OpenPBR's channels at once: fills, strokes with more channels than the usual eight,
    groups with opacities of their own, filters over many channels, and masks that read them."""
    cad.open("fixture:cube", resolution=min(args.resolution, 256))
    cad.set_channels(CHANNELS)

    def look(name):
        return f"openpbr: {name}", cad.export(folder / f"o {name}", preset="Separate maps", format="png")

    values = {
        "Specular Level": 0.6, "Specular Color": "#ffd0a0", "Anisotropy": 0.7, "Anisotropy Angle": 0.3,
        "Coat": 0.8, "Coat Color": "#a0c0ff", "Coat Roughness": 0.25, "Fuzz": 0.4,
        "Fuzz Color": "#ff60c0", "Fuzz Roughness": 0.35, "Subsurface": 0.5,
        "Subsurface Color": "#e08060", "Transmission": 0.45, "Transmission Color": "#60ffa0",
        "Thin Film": 0.9, "Thin Film Thickness": 0.55,
    }
    base = cad.add_layer("fill", set="Side", name="Base")
    cad.set_fill(base, set="Side", base_color="#607080", roughness=0.7, metallic=0.1, height=0.1,
                 emissive="#102030", ambient_occlusion=0.9, channel_opacity=0.8, values=values,
                 textures={"coat": "concrete", "fuzz_color": {"texture": "leather"}})
    yield look("fills")
    paint = cad.add_layer("paint", set="Side", name="Strokes")
    other = {k: ("#40d0f0" if isinstance(v, str) else round(1.0 - v, 3)) for k, v in values.items()}
    cad.paint(paint, set="Side", rays=[(x / 10 - 0.45, 0.1 * (x % 3), 5, 0, 0, -1) for x in range(10)],
              radius=0.12, hardness=0.3, flow=0.6, base_color="#e03020", roughness=0.2, metallic=0.9,
              height=0.4, emissive="#f0a000", channel_opacity=0.3, values=other,
              vary={"hue": 0.3, "lightness": 0.2, "roughness": 0.3})
    cad.set_layer(paint, set="Side", channel="Coat", opacity=0.4, blend="Multiply")
    cad.set_layer(paint, set="Side", channel="Fuzz Color", blend="Screen")
    yield look("strokes")
    tint = cad.add_layer("fill", set="Side", name="Tint")
    cad.set_fill(tint, set="Side", base_color="#ffc040", values={"Coat": 0.1, "Transmission Color": "#4020ff",
                                                                 "Thin Film": 0.2, "Subsurface": 0.9})
    cad.add_effect(tint, "noise", set="Side", scale=0.1)
    group = cad.group_layers([tint], set="Side", name="Group")
    cad.set_layer(group, set="Side", opacity=0.7)
    cad.set_layer(group, set="Side", channel="Subsurface", opacity=0.3)
    cad.set_layer(group, set="Side", channel="Thin Film", visible=False)
    yield look("a group")
    soft = cad.add_layer("filter", set="Side", filter="blur", name="Soft")
    cad.set_filter(soft, set="Side", radius=0.03, channels=[c for c in CHANNELS if c != "Normal"])
    cad.set_layer(soft, set="Side", opacity=0.8)
    yield look("a blur of all")
    worn = cad.add_layer("fill", set="Side", name="By the coat")
    cad.set_fill(worn, set="Side", roughness=1.0, values={"Fuzz": 1.0})
    cad.add_anchor(worn, paint, set="Side", channel="Coat", stack=True)
    yield look("by an anchor")
    # A set without them pays nothing for what layers keep of them, and gets them back.
    cad.set_channels(["Base Color", "Roughness", "Metallic", "Height"], set="Side")
    yield look("without")
    cad.set_channels(CHANNELS, set="Side")
    yield look("back")


def own(cad, folder, args):
    """The project's own channels beside all the others: every tool, groups, filters, masks and graphs."""
    cad.open("fixture:cube", resolution=min(args.resolution, 256))
    # (All that OpenPBR has, and four values and four colours: the most a stroke can paint.)
    cad.set_channels(CHANNELS, set="Side")
    names = {f"Value {k}": f"{0.2 * k:.1f}" for k in range(1, 5)}
    colors = {f"Colour {k}": f"#{40 * k:02x}{250 - 50 * k:02x}{(90 * k) % 256:02x}" for k in range(1, 5)}
    for name in names:
        cad.add_channel(name, set="Side")
    for name in colors:
        cad.add_channel(name, color=True, set="Side")
    some = {**{n: float(v) for n, v in names.items()}, **colors}
    base = cad.add_layer("fill", set="Side", name="Base")
    cad.set_fill(base, set="Side", values=some)
    paint = cad.add_layer("paint", set="Side", name="Strokes")
    every = {**{n: 1.0 - v if isinstance(v, float) else "#e0a010" for n, v in some.items()},
             **{c: "#30a0d0" if "Color" in c else 0.6 for c in CHANNELS if c not in ("Normal", "Emissive")},
             "Emissive": "#402010"}

    def across(y):
        return [(-0.6 + 0.1 * i, y + 0.03 * (i % 3), 5, 0, 0, -1) for i in range(13)]

    cad.paint(paint, set="Side", rays=across(0.2), size=0.12, hardness=0.5, values=every)
    cad.paint(paint, set="Side", rays=across(0.1), size=0.1, tool="smudge")
    cad.paint(paint, set="Side", rays=across(-0.1), size=0.1, tool="clone", source=(0.0, 0.2, 5, 0, 0, -1), sample_all=True)
    cad.paint(paint, set="Side", rays=across(0.25), size=0.1, tool="blur", blur=0.5)
    cad.paint(paint, set="Side", rays=across(0.0), size=0.05, tool="erase", channels=["Value 2", "Colour 3"])
    cad.set_layer(paint, set="Side", channel="Value 1", opacity=0.4, blend="Multiply")
    cad.set_layer(paint, set="Side", channel="Colour 4", blend="Screen")
    # A group with opacities of its own.
    inner = cad.add_layer("fill", set="Side", name="Inner")
    cad.set_fill(inner, set="Side", values={"Value 3": 0.9, "Colour 1": "#ffffff", "Coat": 0.3})
    group = cad.group_layers([inner], set="Side", name="Group")
    for name, opacity in [("Value 3", 0.25), ("Colour 1", 0.5), ("Coat", 0.75)]:
        cad.set_layer(group, set="Side", channel=name, opacity=opacity)
    soft = cad.add_layer("filter", set="Side", filter="blur")
    cad.set_filter(soft, set="Side", radius=0.02, channels=["Value 1", "Colour 2", "Colour 3"])
    turn = cad.add_layer("filter", set="Side", filter="color_correction")
    cad.set_filter(turn, set="Side", hue=0.2, contrast=1.3, channels=["Value 4", "Colour 4"])
    # A mask that reads one, and a graph that reads some and gives others.
    dark = cad.add_layer("fill", set="Side", name="Where it is")
    cad.set_fill(dark, set="Side", roughness=0.1, values={"Colour 2": "#101010"})
    cad.add_anchor(dark, soft, set="Side", channel="Value 1", stack=True)
    cad.set_graph({"name": "Own", "nodes": [
        {"id": 1, "kind": "below", "channel": "Colour 3", "blur": 0.01},
        {"id": 2, "kind": "below", "channel": "Value 2"},
        {"id": 3, "kind": "blend", "mode": "multiply",
         "inputs": {"below": {"node": 1}, "above": {"node": 5}, "amount": {"node": 2}}},
        {"id": 5, "kind": "noise"},
        {"id": 6, "kind": "output", "channel": "Colour 1", "inputs": {"value": {"node": 3}}},
        {"id": 7, "kind": "output", "channel": "Value 4", "inputs": {"value": {"node": 5}}},
    ]})
    cad.add_layer("graph", set="Side", graph="Own")
    yield "own: all", cad.export(folder / "own", preset="Separate maps", sets=["Side"], format="png")


CHANNELS = [
    "Base Color", "Metallic", "Roughness", "Normal", "Height", "Ambient Occlusion", "Opacity",
    "Emissive", "Specular Level", "Specular Color", "Anisotropy", "Anisotropy Angle", "Coat",
    "Coat Color", "Coat Roughness", "Fuzz", "Fuzz Color", "Fuzz Roughness", "Subsurface",
    "Subsurface Color", "Transmission", "Transmission Color", "Thin Film", "Thin Film Thickness",
]


def tiled(cad, folder, args):
    """Tiled materials apart: how much of each texel is whose, under strokes, groups, masks and filters."""
    side = min(args.resolution, 256)
    cad.open("fixture:cube", resolution=side)
    cad.set_channels(["Base Color", "Roughness", "Metallic", "Normal", "Height", "Ambient Occlusion"], set="Side")

    def look(name):
        folder_of = folder / f"t {name}"
        return f"tiled: {name}", cad.export(folder_of, preset="Separate maps", sets=["Side"], layered=True, format="png")

    base = cad.add_layer("fill", set="Side", name="Base")
    cad.set_fill(base, set="Side", base_color="#607080", roughness=0.7, ambient_occlusion=0.8)
    laid = {"projection": "uv", "size": 0.5}
    walls = cad.add_layer("fill", set="Side", name="Walls")
    cad.set_fill(walls, set="Side", graph="Brick Wall", placement=laid)
    metal = cad.add_layer("fill", set="Side", name="Metal")
    cad.set_fill(metal, set="Side", metallic=1.0, textures={"base_color": "hammered", "roughness": "stone"},
                 placement={**laid, "rotation_deg": 30.0})
    red = cad.add_layer("fill", set="Side", name="Red")
    cad.set_fill(red, set="Side", base_color="#c02010")
    for layer in (walls, metal, red):
        cad.tile_layer(layer, set="Side", size=128)
    cad.add_effect(metal, "noise", set="Side", scale=0.2)
    cad.add_effect(red, "cellular", set="Side", scale=0.1)
    cad.set_layer(walls, set="Side", opacity=0.85)
    yield look("masks")
    paint = cad.add_layer("paint", set="Side", name="Strokes")
    cad.paint(paint, set="Side", rays=[(x / 10 - 0.45, 0.1 * (x % 3), 5, 0, 0, -1) for x in range(10)],
              radius=0.12, hardness=0.3, flow=0.6, roughness=0.2, metallic=0.9)
    yield look("strokes")
    group = cad.group_layers([metal, red], set="Side", name="Group")
    cad.set_layer(group, set="Side", opacity=0.6)
    cad.set_layer(group, set="Side", channel="Roughness", opacity=0.3)
    cad.add_effect(group, "edge_wear", set="Side")
    yield look("a group")
    soft = cad.add_layer("filter", set="Side", filter="blur", name="Soft")
    cad.set_filter(soft, set="Side", radius=0.02, channels=["Roughness", "Base Color"])
    cad.set_layer(soft, set="Side", opacity=0.5)
    cad.add_effect(soft, "paint", set="Side")
    cad.add_effect(soft, "blur", set="Side", radius=0.02)
    dark = cad.add_layer("fill", set="Side", name="Dark")
    cad.set_fill(dark, set="Side", base_color="#404040")
    cad.set_layer(dark, set="Side", blend="Multiply", opacity=0.5)
    yield look("a filter")


def graphs(cad, folder, args):
    """Procedural graphs: every kind of node, every ready-made graph, and every way to lay them."""
    cad.open("fixture:cube", resolution=min(args.resolution, 256))
    # (Baked once, by the processor's own code or the card's: both read the same maps after.)
    cad.set_bake(maps=["ao", "curvature", "thickness", "id"], set="Side")
    cad.set_channels([c for c in CHANNELS if c != "Ambient Occlusion"][:8])

    def look(name, maps="Separate maps"):
        return f"graphs: {name}", cad.export(folder / f"g {name}", preset=maps, sets=["Side"], format="png")

    under = cad.add_layer("fill", set="Side", name="Under")
    cad.set_fill(under, set="Side", graph="Hex Tiles", placement={"projection": "uv", "size": 0.5})
    top = cad.add_layer("fill", set="Side", name="Top")
    cad.set_fill(top, set="Side", clear=["Roughness", "Metallic"])

    # Every output of every kind of node, four to a graph.
    ends = []
    for kind in cad.node_kinds():
        if kind["group"] == "Graph":
            continue
        for out in kind["outputs"]:
            ends.append((kind, out))
    for k in range(0, len(ends), 4):
        nodes, wires = [], []
        for j, (kind, out) in enumerate(ends[k : k + 4]):
            node = {"id": j + 1, "kind": kind["kind"], **kind["settings"], "inputs": {}}
            for i in kind["inputs"]:
                # (Something to work on: noise for values and colours.)
                if i["name"] in ("value", "color", "a", "below", "x"):
                    node["inputs"][i["name"]] = {"node": 9}
                elif i["name"] in ("b", "above", "y"):
                    node["inputs"][i["name"]] = {"node": 10, "output": "random"}
            if kind["kind"] in ("position", "warp", "push", "transform"):
                nodes.append({"id": 20 + j, "kind": "bricks", "inputs": {
                    "position": {"node": j + 1}, "columns": 3, "rows": 5}})
                wire = {"node": 20 + j}
            else:
                wire = {"node": j + 1, "output": out["name"]}
            nodes.append(node)
            wires.append(wire)
        nodes += [
            {"id": 9, "kind": "noise", "inputs": {"scale": 5}},
            {"id": 10, "kind": "cells", "seed": 4, "inputs": {"scale": 6}},
        ]
        for channel, wire in zip(["base_color", "roughness", "metallic", "height"], wires):
            nodes.append({"id": len(nodes) + 40, "kind": "output", "channel": channel, "inputs": {"value": wire}})
        g = cad.set_graph({"name": f"Nodes {k}", "nodes": nodes})
        way = [{"projection": "uv", "size": 1.0}, {"projection": "triplanar", "size": 0.5}][(k // 4) % 2]
        cad.set_fill(top, set="Side", graph=g, placement=way)
        yield look(f"nodes {k:02}")

    # Each choice a node has.
    choices = {
        "noise": ("style", ["smooth", "turbulent", "ridged"]),
        "shapes": ("shape", ["circle", "square", "diamond", "triangle", "hexagon", "ring", "cross"]),
        "waves": ("wave", ["sine", "triangle", "square", "saw"]),
        "ramp": ("shape", ["linear", "mirrored", "radial", "square", "angular"]),
        "blend": ("mode", ["normal", "multiply", "screen", "overlay", "add", "subtract", "lighten", "darken", "difference"]),
        "math": ("op", ["add", "subtract", "multiply", "divide", "minimum", "maximum", "difference", "power", "remainder",
                        "greater", "invert", "absolute", "fraction", "round", "sine", "root"]),
    }
    every = [(kind, key, v) for kind, (key, all) in choices.items() for v in all]
    for k in range(0, len(every), 3):
        nodes = [{"id": 9, "kind": "noise", "inputs": {"scale": 5}}, {"id": 10, "kind": "cells", "inputs": {"scale": 6}}]
        for j, (kind, key, v) in enumerate(every[k : k + 3]):
            inputs = {
                "noise": {}, "waves": {"across": 5, "up": 2}, "ramp": {},
                "shapes": {"count": 5, "scatter": 0.6, "softness": 0.2, "density": 0.8},
                "blend": {"below": {"node": 9}, "above": {"node": 10}, "amount": 0.7},
                "math": {"a": {"node": 9}, "b": {"node": 10}} if v not in
                        ("invert", "absolute", "fraction", "round", "sine", "root") else {"a": {"node": 9}},
            }[kind]
            nodes.append({"id": 11 + j, "kind": kind, key: v, "inputs": inputs})
            channel = ["base_color", "roughness", "metallic"][j]
            nodes.append({"id": 21 + j, "kind": "output", "channel": channel, "inputs": {"value": {"node": 11 + j}}})
        cad.set_fill(top, set="Side", graph=cad.set_graph({"name": f"Choices {k}", "nodes": nodes}),
                     placement={"projection": "uv", "size": 0.7})
        yield look(f"choices {k:02}")

    # The ready-made ones, as they are laid first.
    built = cad.graphs()["built_in"]
    for g in built:
        if g["gives"] == ["mask"]:
            continue
        cad.set_fill(top, set="Side", graph=g["name"], placement={"projection": "triplanar", "size": 0.5})
        yield look(g["name"])

    # Ways to lay one, and a normal it gives.
    bumpy = cad.set_graph({"name": "Bumpy", "nodes": [
        {"id": 1, "kind": "bricks", "inputs": {"columns": 3, "rows": 4}},
        {"id": 2, "kind": "combine", "inputs": {"x": {"node": 3}, "y": -0.3, "z": 0.8}},
        {"id": 3, "kind": "levels", "inputs": {"value": {"node": 1, "output": "x"}, "from": -0.6, "to": 0.6}},
        {"id": 4, "kind": "output", "channel": "normal", "inputs": {"value": {"node": 2}}},
        {"id": 5, "kind": "output", "channel": "base_color", "inputs": {"value": {"node": 1, "output": "random"}}},
        {"id": 6, "kind": "output", "inputs": {"value": {"node": 1}}}]})
    for name, way in {
        "uv": {"projection": "uv", "size": 0.4, "rotation_deg": 90},
        "uv turned": {"projection": "uv", "size": 0.4, "rotation_deg": 20, "stretch": 1.5},
        "uv mirrored": {"projection": "uv", "size": 0.4, "repeat": "mirror"},
        "uv once": {"projection": "uv", "size": 0.6, "repeat": "once"},
        "triplanar": {"projection": "triplanar", "size": 0.3, "turn_deg": [20, 30, 0], "blend": 0.8},
        "planar": {"projection": "planar", "size": 0.3, "repeat": "tile", "max_angle_deg": 60, "depth": 0.6},
        "cylindrical": {"projection": "cylindrical", "size": 0.25},
        "spherical": {"projection": "spherical", "size": 0.25},
    }.items():
        cad.set_fill(top, set="Side", graph=bumpy, placement=way)
        yield look(f"laid {name}")

    # In masks: the ready-made ones, one that reads the mask below, and blurs over them.
    cad.set_fill(top, set="Side", graph=None, base_color="#ffffff", roughness=1.0)
    for g in built:
        if g["gives"] != ["mask"]:
            continue
        e = cad.add_effect(top, "graph", set="Side", graph=g["name"])
        yield look(g["name"])
        cad.remove_effect(top, e, set="Side")
    cad.add_effect(top, "graph", set="Side", graph="Grunge", values={"amount": 0.6}, seed=3)
    steps = cad.set_graph({"name": "Steps", "nodes": [
        {"id": 1, "kind": "below", "channel": "roughness"},
        {"id": 2, "kind": "posterize", "inputs": {"value": {"node": 1}, "steps": 3}},
        {"id": 3, "kind": "output", "inputs": {"value": {"node": 2}}}]})
    cad.add_effect(top, "graph", set="Side", graph=steps, blend="Multiply", opacity=0.8)
    yield look("mask reads itself")
    cad.add_effect(top, "blur", set="Side", radius=0.01)
    cad.add_effect(top, "warp", set="Side", intensity=0.02)
    yield look("mask blurred")

    # In a group, over blurred layers, with an image, and one graph in another.
    photo = folder / "photo.png"
    write_png(photo, 32, 32, [v for i in range(1024) for v in ((i * 7) % 256, (i * 3) % 256, i % 256, 255 - (i % 5) * 40)])
    image = cad.set_graph({"name": "Photo", "params": [{"key": "tint", "name": "Tint", "kind": "color", "default": [1, 0.5, 0.2]}],
        "nodes": [
            {"id": 1, "kind": "image", "texture": str(photo), "repeats": 2},
            {"id": 2, "kind": "parameter", "key": "tint"},
            {"id": 3, "kind": "blend", "mode": "multiply", "inputs": {"below": {"node": 1}, "above": {"node": 2}}},
            {"id": 5, "kind": "image", "texture": {"texture": str(photo), "strength": 1.5}, "normal": True},
            {"id": 4, "kind": "output", "channel": "base_color", "inputs": {"value": {"node": 3}}},
            {"id": 6, "kind": "output", "channel": "normal", "inputs": {"value": {"node": 5}}}]})
    shown = cad.add_layer("graph", set="Side", graph=image, name="Photo")
    cad.set_fill(shown, set="Side", graph_values={"tint": "#80c0ff"})
    cad.add_effect(shown, "graph", set="Side", graph="Splatter")
    yield look("an image")
    outer = cad.set_graph({"name": "Outer", "nodes": [
        {"id": 1, "kind": "graph", "graph": cad.set_graph("Marble"), "inputs": {"scale": 5}},
        {"id": 2, "kind": "below", "channel": "base_color", "blur": 0.03},
        {"id": 3, "kind": "blend", "mode": "overlay", "inputs": {
            "below": {"node": 2}, "above": {"node": 1, "output": "base_color"}, "amount": 0.6}},
        {"id": 4, "kind": "output", "channel": "base_color", "inputs": {"value": {"node": 3}}},
        {"id": 5, "kind": "output", "channel": "roughness", "inputs": {"value": {"node": 1, "output": "roughness"}}}]})
    inner = cad.add_layer("graph", set="Side", graph=outer, name="Inner")
    group = cad.group_layers([inner], set="Side", name="Group")
    cad.set_layer(group, set="Side", opacity=0.8)
    yield look("a group")
    soft = cad.add_layer("filter", set="Side", filter="blur", name="Soft")
    cad.set_filter(soft, set="Side", radius=0.01)
    yield look("a blur over it")


# What is seen of the maps that lie under tiled materials, by their names: the weights and the
# components that cover them. (Where next to nothing shows, a rounded weight makes much of nothing.)
UNDER = {}


def seen(name):
    """How much of each texel of a map shows, or None: all of it."""
    if name not in UNDER:
        return None
    path, over = UNDER[name]
    _, _, n, weights = png(path)
    return [1.0 - min(sum(weights[i + k] for k in over) / 255.0, 1.0) for i in range(0, len(weights), n)]


def run(exe, folder, gpu, args):
    """Makes and exports everything; returns the maps by name."""
    if gpu:
        os.environ.pop("CADMIUM_NO_GPU", None)
    else:
        os.environ["CADMIUM_NO_GPU"] = "1"
    known = {
        "brushes": brushes,
        "pictures": pictures,
        "stacks": stacks,
        "hidden": hidden,
        "layers": layers,
        "blends": blends,
        "decals": decals,
        "uvs": uvs,
        "shapes": shapes,
        "openpbr": openpbr,
        "own": own,
        "tiled": tiled,
        "graphs": graphs,
    }
    parts = [known[args.only]] if args.only else list(known.values())
    started, files = time.time(), {}
    UNDER.clear()
    with cadmium.Cadmium(exe, log=folder / "log.txt") as cad:
        card = cad.version().get("gpu")
        for part in parts:
            for what, report in part(cad, folder, args):
                for f in report["files"]:
                    files[f"{what}: {Path(f['path']).stem}"] = Path(f["path"])
                # (Some scenes put files of several exports together: those have no list.)
                listed = report.get("manifest")
                for s in json.loads(Path(listed).read_text(encoding="utf-8")).get("layered", []) if listed else []:
                    for path in s["unique"]:
                        channel = Path(path).stem.rsplit("_", 1)[-1]
                        over = ["rgba".index(m["component"]) for m in s["materials"]
                                if m["weights"] == 0 and channel in [c.replace(" ", "") for c in m["channels"]]]
                        if channel not in ("Normal", "AmbientOcclusion"):
                            UNDER[f"{what}: {Path(path).stem}"] = (Path(s["weights"][0][0]), over)
    print(f"{card if gpu else 'processor'}: {len(files)} maps, {time.time() - started:.1f} s")
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--exe", default=str(ROOT / "target" / "release" / "cadmium-cli.exe"))
    ap.add_argument("--keep", help="a folder to leave the maps in")
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--only", choices=["brushes", "pictures", "stacks", "hidden", "layers", "blends", "decals", "uvs", "shapes", "openpbr", "own", "tiled", "graphs"])
    ap.add_argument("--brush", help="only this brush")
    args = ap.parse_args()
    if args.brush:
        args.only = "brushes"
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(args.keep or tmp)
        for side in ("cpu", "gpu"):
            (base / side).mkdir(parents=True, exist_ok=True)
        cpu = run(args.exe, base / "cpu", False, args)
        gpu = run(args.exe, base / "gpu", True, args)
        if cpu.keys() != gpu.keys():
            sys.exit(f"different maps: {sorted(cpu)} and {sorted(gpu)}")
        bad, worst = 0, 0.0
        pairs = [(name, cpu[name], gpu[name]) for name in cpu]
        for one, other in ALIKE:
            for name in [n for n in cpu if n.startswith(f"{one}: ")]:
                like = other + name[len(one) :]
                for where, maps in (("processor", cpu), ("card", gpu)):
                    pairs.append((f"{like} ({where}: as {one})", maps[name], maps[like]))
        for name, first, second in pairs:
            w, h, n, a = png(first)
            w2, h2, n2, b = png(second)
            if (w, h, n) != (w2, h2, n2):
                sys.exit(f"{name}: different sizes")
            most, where, over = 0, (0, 0), set()
            if a != b:
                shows = seen(name)
                for i, (p, q) in enumerate(zip(a, b)):
                    d = abs(p - q)
                    if shows and d > 1:
                        d *= shows[i // n]
                    if d > most:
                        most, where = d, (i // n % w, i // n // w)
                    if d > CLOSE:
                        over.add(i // n)
            worst = max(worst, most)
            share = len(over) / (w * h)
            if share > MAY_DIFFER or most > CLOSE:
                bad += share > MAY_DIFFER
                print(
                    f"  {name}: largest difference {most:.1f}/255 at {where}, "
                    f"{share:.3%} of texels over {CLOSE}"
                    f"{'   TOO MANY' if share > MAY_DIFFER else ''}"
                )
        print(f"{len(pairs)} pairs of maps compared, largest difference {worst:.1f}/255, {bad} too different")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
