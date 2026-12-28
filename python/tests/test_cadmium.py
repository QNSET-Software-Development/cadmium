"""End-to-end tests of the Python API against a built Cadmium (skipped when none is built).

    python -m unittest discover -s python/tests
"""

import json
import re
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cadmium  # noqa: E402

try:
    EXE = cadmium.find_executable()
except cadmium.CadmiumError:
    EXE = None


def write_png(path, width, height, rgb):
    """An 8-bit picture of one colour."""

    def chunk(kind, body):
        crc = zlib.crc32(kind + body)
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    rows = (b"\0" + bytes(rgb) * width) * height
    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head)
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def middle_pixel(path):
    """The colour in the middle of an 8-bit PNG file."""
    data, at, packed = path.read_bytes(), 8, b""
    width, height, depth, kind = struct.unpack(">IIBB", data[16:26])
    assert depth == 8, "8 bits a value"
    while at < len(data):
        size = struct.unpack(">I", data[at:at + 4])[0]
        if data[at + 4:at + 8] == b"IDAT":
            packed += data[at + 8:at + 8 + size]
        at += size + 12
    raw, n = zlib.decompress(packed), {0: 1, 2: 3, 4: 2, 6: 4}[kind]
    stride, above = width * n, bytearray(width * n)
    for y in range(height // 2 + 1):
        start = y * (stride + 1)
        way, row = raw[start], bytearray(raw[start + 1:start + 1 + stride])
        for i in range(stride):
            left = row[i - n] if i >= n else 0
            corner = above[i - n] if i >= n else 0
            guess = left + above[i] - corner
            nearest = min((left, above[i], corner), key=lambda v: abs(guess - v))
            row[i] = (row[i] + (0, left, above[i], (left + above[i]) // 2, nearest)[way]) & 255
        above = row
    return tuple(above[width // 2 * n:width // 2 * n + 3])


@unittest.skipIf(EXE is None, "no Cadmium build")
class PipelineTest(unittest.TestCase):
    def test_open_texture_export_and_save(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            self.assertEqual(cad.version()["protocol"], cadmium.PROTOCOL)
            info = cad.open("fixture:cube", resolution=128)
            self.assertEqual([t["name"] for t in info["texture_sets"]], ["Side", "Cap"])
            self.assertIn("Rusty Iron", cad.smart_materials())

            group = cad.insert_smart_material("rusty iron", set="Side")
            tint = cad.add_layer("fill", name="Tint", set="Cap")
            cad.set_fill(tint, set="Cap", base_color="#3366cc", roughness=0.3, metallic=1)
            cad.set_layer("Tint", set="Cap", opacity=0.75, blend="Multiply")
            cad.apply_smart_mask("Tint", "Edge wear", set="Cap")
            layers = cad.info()["texture_sets"][1]["layers"]
            self.assertEqual(layers[0]["name"], "Tint")
            self.assertTrue(layers[0]["mask"])
            self.assertIsInstance(group, int)

            cad.bake()
            self.assertTrue(all(t["baked"] for t in cad.info()["texture_sets"]))

            out = Path(tmp) / "tex"
            report = cad.export(out, preset="Unity HDRP", format="tga", size=64)
            names = sorted(Path(f["path"]).name for f in report["files"])
            self.assertIn("Side_MaskMap.tga", names)
            self.assertTrue(all(f["width"] == 64 for f in report["files"]))
            manifest = json.loads(Path(report["manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(manifest["preset"], "Unity HDRP")
            for f in report["files"]:
                self.assertTrue(Path(f["path"]).is_file(), f["path"])

            saved = cad.save(Path(tmp) / "cube")
            self.assertTrue(Path(saved).is_file())
            reopened = cad.open(saved)
            self.assertEqual(reopened["texture_sets"][1]["layers"][0]["name"], "Tint")

    def test_unwrap_and_real_size(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            # A mesh without UVs is unwrapped when it is opened.
            mesh = Path(tmp) / "bare.obj"
            mesh.write_text(
                "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n"
                "f 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n"
            )
            cad.open(mesh, resolution=256)
            (layout,) = cad.uv_layout()
            self.assertEqual((layout["islands"], layout["made"]), (6, True))
            self.assertFalse(layout["file_has_uvs"])
            with self.assertRaises(cadmium.CadmiumError):
                cad.restore_uvs()
            (soft,) = cad.unwrap(seams="organic", stretch=1.0, margin=4)
            self.assertLess(soft["islands"], 6)
            (hard,) = cad.unwrap(seams="hard_surface", facing="up", tiles=3)
            self.assertEqual((hard["islands"], hard["tiles"]), (6, 2))
            (packed,) = cad.pack_uvs(facing="any")
            self.assertEqual((packed["islands"], packed["tiles"]), (6, 1))
            self.assertEqual(cad.set_model_size(height=0.3)["size"], [0.3, 0.3, 0.3])
            fill = cad.add_layer("fill")
            cad.set_fill(fill, textures={"height": "bricks"}, placement={"real_width": 0.1})
            (dense,) = cad.match_density(20)
            self.assertTrue(13 < dense["texels_per_cm"] < 30, dense)

    def test_baking_what_changed_and_exporting_larger(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:udim_plane", resolution=64)
            cad.set_bake(ao_rays=4, thickness_rays=4)
            (made,) = cad.bake()["maps"].values()
            self.assertEqual(len(made), 10)
            self.assertEqual(cad.bake()["maps"], {})
            cad.set_bake(curvature_width=0.05)
            self.assertEqual(list(cad.bake()["maps"].values()), [["curvature"]])
            (made,) = cad.bake(everything=True)["maps"].values()
            self.assertEqual(len(made), 10)
            for size in (0, 256):
                files = cad.export(Path(tmp) / str(size), preset="Separate maps", size=size)["files"]
                self.assertEqual({(f["width"], f["height"]) for f in files}, {(size or 64,) * 2})
            with self.assertRaises(cadmium.CadmiumError):
                cad.export(tmp, size=1 << 20)

    def test_files_that_move_and_change(self):
        def picture(path, color):
            rows = b"".join(b"\0" + bytes(color) * 4 for _ in range(4))
            chunk = lambda kind, body: (
                struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
            )
            head = struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)
            path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head)
                             + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))

        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            wall, moved = Path(tmp) / "wall.png", Path(tmp) / "moved" / "wall.png"
            moved.parent.mkdir()
            picture(wall, (200, 30, 30))
            cad.open("fixture:cube", resolution=64)
            cad.import_material([wall])
            self.assertEqual([(f["name"], f["is"], f["state"]) for f in cad.files()],
                             [("wall", "image", "same")])
            picture(wall, (30, 200, 30))
            self.assertEqual(cad.files()[0]["state"], "changed")
            self.assertEqual(cad.update_files(["wall"])[0]["state"], "same")
            wall.rename(moved)
            self.assertEqual(cad.files()[0]["state"], "missing")
            (found,) = cad.find_files(tmp)
            self.assertEqual((found["state"], Path(found["path"])), ("same", moved))
            with self.assertRaises(cadmium.CadmiumError):
                cad.update_files(["floor"])

    def test_textures_that_are_not_square(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:uv_sphere", resolution=64)
            (sphere,) = cad.set_resolution((512, 128))["texture_sets"]
            self.assertEqual(sphere["resolution"], [512, 128])
            cad.paint("Layer 1", uvs=[(0.3, 0.5), (0.6, 0.5)], radius=0.2, base_color="#ff0000")
            files = cad.export(tmp)["files"]
            self.assertEqual({(f["width"], f["height"]) for f in files}, {(512, 128)})
            with self.assertRaises(cadmium.CadmiumError):
                cad.set_resolution((512, 100))
            self.assertEqual(cad.set_resolution(256)["texture_sets"][0]["resolution"], 256)

    def test_file_types(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:cube", resolution=64)
            for kind, ending in (("jpeg", ".jpg"), ("exr", ".exr"), ("jpg", ".jpg")):
                said = cad.export(tmp, format=kind, sets=[0], quality=80)
                self.assertTrue(said["files"])
                for f in said["files"]:
                    self.assertEqual(Path(f["path"]).suffix, ending)
                    self.assertGreater(Path(f["path"]).stat().st_size, 100)
            with self.assertRaises(cadmium.CadmiumError):
                cad.export(tmp, format="jpeg", quality=0)

    def test_model_export(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:cube", resolution=64)
            fill = cad.add_layer("fill", set="Side")
            cad.set_fill(fill, set="Side", base_color="#3366cc", metallic=1)
            said = cad.export_model(Path(tmp) / "cube.glb")
            self.assertEqual((len(said["model"]), said["textures"]), (1, []))
            said = cad.export_model(Path(tmp) / "cube.usda", polygons=False, size=64)
            self.assertTrue(all(Path(f).is_file() for f in said["textures"]))
            # It comes back as the model it was, with the UVs it is painted by.
            before = cad.uv_layout()
            cad.open(said["model"][0], resolution=64)
            after = cad.uv_layout()
            self.assertEqual([s["islands"] for s in after], [s["islands"] for s in before])

    def test_errors_raise(self):
        with cadmium.Cadmium(EXE) as cad:
            with self.assertRaises(cadmium.CadmiumError):
                cad.info()  # nothing open
            cad.open("fixture:cube", resolution=64)
            with self.assertRaisesRegex(cadmium.CadmiumError, "no smart material"):
                cad.insert_smart_material("Unobtainium")
            with self.assertRaisesRegex(cadmium.CadmiumError, "unknown command"):
                cad.call("frobnicate")
            # The session survives errors.
            self.assertEqual(len(cad.info()["texture_sets"]), 2)

    def test_strokes_masks_generators_and_events(self):
        events = []
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(
            EXE, on_event=events.append
        ) as cad:
            cad.open("fixture:cube", resolution=64)
            self.assertEqual(events, [], "nothing is sent before subscribing")
            self.assertEqual(cad.subscribe("log", "progress"), ["log", "progress"])
            # A red stroke across the front face, by rays; then the same place by UVs is erased.
            rays = [(-0.3 + 0.15 * i, 0.1, 5.0, 0.0, 0.0, -1.0) for i in range(5)]
            done = cad.paint("Layer 1", rays=rays, set="Side", size=0.1, base_color="#ff0000")
            self.assertEqual(done, {"points": 5, "on_surface": 5})
            with self.assertRaisesRegex(cadmium.CadmiumError, "does not touch"):
                cad.paint("Layer 1", rays=[(50, 0, 5, 0, 0, -1)], set="Side", roughness=0.5)
            # A fill limited by a mask: a generator, changed by setting name, and a painted
            # patch.
            rust = cad.add_layer("fill", name="Rust", set="Side")
            cad.set_fill(rust, base_color="#804020")
            noise = cad.add_effect(rust, "noise", scale=0.2, octaves=3)
            cad.set_effect(rust, noise, level=0.6, name="Patches")
            cad.add_effect(rust, "paint")
            cad.paint(rust, rays=rays[:2], set="Side", mask=True, value=1.0)
            mask = cad.mask(rust)
            self.assertEqual(mask["base"], "black")
            self.assertEqual([e["name"] for e in mask["effects"]], ["Patches", "Paint"])
            self.assertEqual(mask["effects"][0]["kind"]["generator"]["octaves"], 3)
            self.assertEqual(mask["effects"][1]["kind"]["strokes"], 1)
            with self.assertRaisesRegex(cadmium.CadmiumError, "octaves"):
                cad.set_effect(rust, "Patches", octaves=99)
            # The stroke and the masked fill are in the export; undoing takes them out again.
            report = cad.export(Path(tmp) / "painted", sets=["Side"])
            base = next(f for f in report["files"] if "BaseColor" in f["path"])
            painted = Path(base["path"]).read_bytes()
            for _ in range(7):
                cad.undo()
            self.assertIsNone(cad.mask("Layer 1"))
            report = cad.export(Path(tmp) / "blank", sets=["Side"])
            base = next(f for f in report["files"] if "BaseColor" in f["path"])
            self.assertNotEqual(painted, Path(base["path"]).read_bytes())
            # Events: the exports were reported as they ran and when they were done.
            kinds = {e["event"] for e in events}
            self.assertEqual(kinds, {"log", "progress"})
            self.assertTrue(
                any(e["event"] == "progress" and e["label"].startswith("Exporting") for e in events)
            )
            self.assertTrue(
                any(e["event"] == "log" and e["text"].startswith("Exported") for e in events)
            )
            cad.subscribe()
            before = len(events)
            cad.bake()
            self.assertEqual(len(events), before)

    def test_a_path_follows_its_points(self):
        with cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:split_seam_plane", resolution=64)
            rays = [(x, y, 5, 0, 0, -1) for x, y in [(-0.6, 0.3), (-0.1, 0.7), (0.5, 0.4)]]
            done = cad.paint("Layer 1", rays=rays, path=True, radius=0.05, base_color="#ff0000")
            self.assertEqual(done, {"points": 3, "on_surface": 3, "path": 0})
            layer = cad.info()["texture_sets"][0]["layers"][0]
            self.assertEqual((layer["strokes"], layer["paths"]), (1, 1))
            # A closed path is another stroke; "closed" alone is refused.
            ring = cad.paint(
                "Layer 1", rays=rays, path=True, closed=True, radius=0.03, roughness=0.2
            )
            self.assertEqual(ring["path"], 1)
            with self.assertRaisesRegex(cadmium.CadmiumError, "path"):
                cad.paint("Layer 1", rays=rays, closed=True, base_color="#ff0000")
            cad.undo()
            layer = cad.info()["texture_sets"][0]["layers"][0]
            self.assertEqual((layer["strokes"], layer["paths"]), (1, 1))

            # Its points have sizes and opacities, and corners; a path can erase.
            cad.paint(
                "Layer 1", rays=rays, path=True, radius=0.05, base_color="#00ff00",
                point_sizes=[1, 3, 0.5], point_opacities=[1, 0.5, 0], corners=[1],
            )
            cad.paint("Layer 1", rays=rays, path=True, radius=0.02, tool="erase")
            layer = cad.info()["texture_sets"][0]["layers"][0]
            self.assertEqual((layer["strokes"], layer["paths"]), (3, 3))

    def test_fills_take_pictures(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:cube", resolution=64)
            fill = cad.add_layer("fill", name="Cloth")
            cad.set_fill(
                fill,
                textures={"roughness": "canvas", "base_color": {"texture": "denim", "low": "#101830"}},
                placement={"projection": "triplanar", "size": 0.2},
            )
            cad.add_effect(fill, "picture", texture="concrete", placement={"size": 0.5})
            first = cad.export(Path(tmp) / "a", sets=["Side"])
            cad.set_fill(fill, textures={"roughness": None}, placement={"size": 0.4})
            second = cad.export(Path(tmp) / "b", sets=["Side"])
            read = lambda report, name: Path(
                next(f for f in report["files"] if name in f["path"])["path"]
            ).read_bytes()
            self.assertNotEqual(read(first, "BaseColor"), read(second, "BaseColor"))
            # An exported map is a material's image.
            files = [f["path"] for f in first["files"]]
            m = cad.import_material(files, name="Copy", placement={"projection": "uv", "size": 1})
            self.assertEqual(m["name"], "Copy")
            self.assertIn("Roughness", m["channels"])
            with self.assertRaisesRegex(cadmium.CadmiumError, "sise"):
                cad.set_fill(fill, placement={"sise": 1})

    def test_decals_texts_and_ribbons(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:uv_sphere", resolution=128)
            badge = Path(tmp) / "badge.svg"
            badge.write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
                '<rect x="1" y="1" width="8" height="8" fill="#e02020"/></svg>'
            )
            layers = lambda: cad.info()["texture_sets"][0]["layers"]
            front = (0, 0, 5, 0, 0, -1)
            decal = cad.add_decal(badge, ray=front, size=0.2, roughness=0.2)
            text = cad.add_decal(
                text="Hull 7", ray=front, size=0.4, base_color="#ffffff", warp={"columns": 6}
            )
            self.assertEqual([l["name"] for l in layers()[:2]], ["Hull 7", "badge"])
            self.assertEqual(layers()[0]["text"], "Hull 7")
            color = lambda name: next(
                Path(f["path"]).read_bytes()
                for f in cad.export(Path(tmp) / name)["files"]
                if "BaseColor" in f["path"]
            )
            first = color("a")
            cad.set_text(text, "Hull 8", outline=0.05)
            self.assertEqual(layers()[0]["name"], "Hull 8")
            second = color("b")
            self.assertNotEqual(first, second)
            cad.undo()
            self.assertEqual(color("c"), first)
            # The shape of a decal can be taken away, and be another picture.
            cad.set_fill(decal, shape=None)
            self.assertEqual(layers()[1]["kind"], "fill")
            cad.set_fill(decal, shape="star", placement={"projection": "planar"})
            self.assertEqual(layers()[1]["kind"], "decal")
            self.assertIn("Ubuntu", cad.fonts())
            # Along paths.
            way = [(x, y, 5, 0, 0, -1) for x, y in [(-0.5, 0), (0, 0.4), (0.5, 0)]]
            on = dict(rays=way, path=True, radius=0.1)
            cad.paint("Layer 1", **on, base_color="#ff0000", filled=True)
            cad.paint("Layer 1", **on, height=0.5, ribbon="zip")
            said = cad.paint("Layer 1", **on, base_color="#00ff00", ribbon={"text": "Danger"})
            cad.paint("Layer 1", **on, tool="smudge")
            cad.set_text("Layer 1", "Keep out", path=said["path"])
            self.assertEqual(layers()[-1]["paths"], 4)
            with self.assertRaisesRegex(cadmium.CadmiumError, "ribbon"):
                cad.paint("Layer 1", rays=way, base_color="#ff0000", ribbon="zip")

    def test_material_files_travel(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:cube", resolution=64)
            self.assertIn("Red Bricks", cad.library()["Stone"])
            layer = cad.insert_smart_material("Tree Bark")
            cad.apply_smart_mask(layer, "Top dust")
            file, mask = Path(tmp) / "bark.cdmat", Path(tmp) / "dust.cdmat"
            cad.save_material(layer, file, group="Forest", tags="old")
            cad.save_material(layer, mask, mask=True)
            cad.open("fixture:uv_sphere", resolution=64)
            added = cad.load_material(file)
            layers = cad.info()["texture_sets"][0]["layers"]
            self.assertIn((added, "Tree Bark"), [(l["id"], l["name"]) for l in layers])
            self.assertEqual(cad.load_material(mask, layer=added), added)
            with self.assertRaisesRegex(cadmium.CadmiumError, "layer"):
                cad.load_material(mask)

    def test_brushes_of_the_shelf_paint(self):
        with cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:split_seam_plane", resolution=64)
            shelf = cad.brushes()
            self.assertIn("Dry brush", shelf["Paint"])
            rays = [(-0.6, 0.5, 5, 0, 0, -1), (0.6, 0.5, 5, 0, 0, -1)]
            cad.paint("Layer 1", rays=rays, brush="Dry brush", base_color="#ff0000")
            cad.paint(
                "Layer 1", rays=rays, base_color="#ff0000", alpha="leaf", more_alphas=["star"],
                grain="paper", grain_scale=2, grain_depth=0.5, vary={"hue": 0.2},
                size_fade_out=2, opacity_fade_out=3,
            )
            self.assertEqual(cad.info()["texture_sets"][0]["layers"][0]["strokes"], 2)
            with self.assertRaisesRegex(cadmium.CadmiumError, "no brush"):
                cad.paint("Layer 1", rays=rays, brush="Excalibur")

    def test_particles_leave_the_brush_and_paint_their_way(self):
        with cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:split_seam_plane", resolution=64)
            rays = [(0.3, 0.9, 5, 0, 0, -1)]
            done = cad.paint(
                "Layer 1", rays=rays, particles="leaks", radius=0.05, base_color="#ff0000"
            )
            self.assertEqual((done["points"], done["on_surface"], done["particles"]), (1, 1, 6))
            self.assertGreater(done["samples"], 6)
            veins = cad.paint(
                "Layer 1",
                rays=rays,
                particles={"preset": "veins", "count": 2, "seed": 4},
                radius=0.05,
                roughness=0.1,
            )
            self.assertEqual(veins["particles"], 2)
            with self.assertRaisesRegex(cadmium.CadmiumError, "particle preset"):
                cad.paint("Layer 1", rays=rays, particles="lava", base_color="#ff0000")
            self.assertEqual(cad.info()["texture_sets"][0]["layers"][0]["strokes"], 2)

    def test_a_skew_map_straightens_bake_rays(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            plane = Path(tmp) / "plane.obj"
            plane.write_text(
                "v -2 -2 0.55\nv 2 -2 0.55\nv 2 2 0.55\nv -2 2 0.55\nvn 0 0 1\n"
                "f 1//1 2//1 3//1 4//1\n"
            )
            cad.open("fixture:cube", resolution=64)
            cad.set_bake(set="Side", high_poly=[str(plane)], maps=["normal", "position"])
            self.assertFalse(cad.skew_map("edit", set="Side"))
            rays = [(-0.5 + 0.1 * k, 0.0, 5, 0, 0, -1) for k in range(11)]
            cad.paint("Bake skew", set="Side", mask=True, value=1.0, radius=0.8, rays=rays)
            side = next(s for s in cad.info()["texture_sets"] if s["name"] == "Side")
            skew = next(l for l in side["layers"] if l["name"] == "Bake skew")
            self.assertTrue(skew["skew_map"])
            self.assertTrue(cad.skew_map("edit", set="Side"))
            cad.bake()
            settings = cad.set_bake(set="Side", skew_edge_distance=0.02)
            self.assertAlmostEqual(settings["skew_edge_distance"], 0.02, places=6)
            with self.assertRaisesRegex(cadmium.CadmiumError, "edit or clear"):
                cad.skew_map("invert", set="Side")
            self.assertFalse(cad.skew_map("clear", set="Side"))
            side = next(s for s in cad.info()["texture_sets"] if s["name"] == "Side")
            self.assertNotIn("Bake skew", [l["name"] for l in side["layers"]])

    def test_a_quick_mask_limits_strokes_and_is_not_exported(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:split_seam_plane", resolution=64)

            def base_colour(folder):
                report = cad.export(Path(tmp) / folder)
                file = next(f for f in report["files"] if "BaseColor" in f["path"])
                return Path(file["path"]).read_bytes()

            def line(x0, x1):
                return [(x0 + (x1 - x0) * k / 8, 0.5, 5, 0, 0, -1) for k in range(9)]

            plain = base_colour("plain")
            self.assertFalse(cad.quick_mask("edit"))
            cad.paint("Quick mask", rays=line(-0.9, -0.3), mask=True, value=1.0, radius=0.45)
            # The quick mask is not part of the textures.
            self.assertEqual(base_colour("quick"), plain)
            # A stroke across the plane through it, and the same stroke without it, differ.
            cad.paint("Layer 1", rays=line(-0.9, 0.9), radius=0.2, base_color="#00ff00")
            masked = base_colour("masked")
            self.assertNotEqual(masked, plain)
            cad.undo()
            self.assertFalse(cad.quick_mask("clear"))
            cad.paint("Layer 1", rays=line(-0.9, 0.9), radius=0.2, base_color="#00ff00")
            self.assertNotEqual(base_colour("free"), masked)
            self.assertEqual(len(cad.info()["texture_sets"][0]["layers"]), 1)

    def test_smudge_clone_blur_and_images(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:cube", resolution=64)

            def base_colour(folder):
                report = cad.export(Path(tmp) / folder, sets=["Side"])
                file = next(f for f in report["files"] if "BaseColor" in f["path"])
                return Path(file["path"]).read_bytes()

            def ray(x, y):
                return (x, y, 5.0, 0.0, 0.0, -1.0)

            # A red bar; cloned beside itself; smudged; blurred.
            bar = [ray(-0.2, -0.3 + 0.1 * i) for i in range(7)]
            cad.paint("Layer 1", rays=bar, set="Side", radius=0.06, base_color="#ff0000")
            painted = base_colour("bar")
            done = cad.paint(
                "Layer 1", rays=[ray(0.2, -0.1), ray(0.2, 0.1)], set="Side",
                tool="clone", source=ray(-0.2, -0.1), radius=0.05, channels=["base_color"],
            )
            self.assertEqual(done, {"points": 2, "on_surface": 2})
            cloned = base_colour("cloned")
            self.assertNotEqual(painted, cloned)
            cad.paint(
                "Layer 1", rays=[ray(-0.2 + 0.03 * i, -0.25) for i in range(6)], set="Side",
                tool="smudge", radius=0.05,
            )
            smudged = base_colour("smudged")
            self.assertNotEqual(cloned, smudged)
            cad.paint(
                "Layer 1", rays=[ray(-0.14, 0.0), ray(-0.14, 0.1)], set="Side", tool="blur",
                blur=1.0, radius=0.06, sample_all=True,
                camera={"eye": (0, 0, 5), "target": (0, 0, 0), "fov": 30},
            )
            blurred = base_colour("blurred")
            self.assertNotEqual(smudged, blurred)
            # A picture, from a file (one of the maps just exported), then by its name.
            picture = next((Path(tmp) / "bar").glob("*BaseColor.png"))
            cad.paint(
                "Layer 1", uvs=[(0.2, 0.8), (0.25, 0.75)], set="Side", radius=0.05,
                image=picture, image_center=(0.2, 0.8), image_size=0.5,
            )
            self.assertNotEqual(blurred, base_colour("picture"))
            cad.paint(
                "Layer 1", uvs=[(0.2, 0.8)], set="Side", radius=0.05, image=picture.stem,
                image_channel="roughness", image_space="brush",
            )
            # A star-shaped brush, mirrored and turned about the model; a polygon filled; the
            # eraser clearing an island; a stencil over a stroke.
            before = base_colour("before-shapes")
            cad.paint(
                "Layer 1", rays=[ray(0.3, 0.3)], set="Side", radius=0.08, base_color="#00ff00",
                alpha="star", angle=20, scatter=0.5, mirror="x", radial=3, radial_axis="z",
            )
            filled = cad.paint(
                "Layer 1", rays=[ray(0.4, -0.4)], set="Side", fill="polygon",
                base_color="#0000ff",
            )
            self.assertEqual(filled["triangles"], 2)
            cad.paint(
                "Layer 1", rays=[ray(-0.3, 0.3), ray(-0.2, 0.3)], set="Side", radius=0.05,
                base_color="#ffffff", stencil=picture, stencil_size=2,
            )
            self.assertNotEqual(before, base_colour("shapes"))
            cad.paint("Layer 1", rays=[ray(0.0, 0.0)], set="Side", tool="erase", fill="uv_island")
            self.assertNotEqual(before, base_colour("erased"))
            # Undone one by one: the strokes, and the picture's import.
            for _ in range(11):
                cad.undo()
            self.assertNotEqual(painted, base_colour("undone"))
            # What a tool does not take is refused.
            with self.assertRaisesRegex(cadmium.CadmiumError, "source"):
                cad.paint("Layer 1", rays=[ray(0, 0)], set="Side", tool="clone")
            with self.assertRaisesRegex(cadmium.CadmiumError, "blur strokes"):
                cad.paint("Layer 1", rays=[ray(0, 0)], set="Side", roughness=0.5, blur=0.5)
            with self.assertRaisesRegex(cadmium.CadmiumError, "neither an imported image"):
                cad.paint("Layer 1", rays=[ray(0, 0)], set="Side", image="no-such-picture")
            with self.assertRaisesRegex(cadmium.CadmiumError, "given by rays"):
                cad.paint("Layer 1", uvs=[(0.2, 0.8)], set="Side", roughness=0.5, mirror="x")

    def test_a_revised_mesh_replaces_the_projects(self):
        def wall(path, n, shift=0.0, trim=False):
            lines = []
            for j in range(n + 1):
                for i in range(n + 1):
                    lines.append(f"v {i / n} {j / n} {shift}")
            for j in range(n + 1):
                for i in range(n + 1):
                    lines.append(f"vt {0.1 + 0.8 * i / n} {0.1 + 0.8 * j / n}")
            lines.append("usemtl Wall")
            w = n + 1
            for j in range(n):
                for i in range(n):
                    a, b = j * w + i + 1, j * w + i + 2
                    c, d = (j + 1) * w + i + 2, (j + 1) * w + i + 1
                    lines.append(f"f {a}/{a} {b}/{b} {c}/{c} {d}/{d}")
            if trim:
                v = (n + 1) * (n + 1)
                lines += ["v 2 0 0", "v 3 0 0", "v 3 1 0", "v 2 1 0"]
                lines += ["vt 0.1 0.1", "vt 0.9 0.1", "vt 0.9 0.9", "vt 0.1 0.9"]
                lines.append("usemtl Trim")
                lines.append(f"f {v + 1}/{v + 1} {v + 2}/{v + 2} {v + 3}/{v + 3} {v + 4}/{v + 4}")
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return path

        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            tmp = Path(tmp)
            cad.open(wall(tmp / "wall.obj", 1), resolution=64)
            cad.paint("Layer 1", rays=[(0.5, 0.5, 5, 0, 0, -1)], radius=0.2, base_color="#ff0000")

            def base_colour(folder):
                report = cad.export(tmp / folder, sets=["Wall"])
                file = next(f for f in report["files"] if "BaseColor" in f["path"])
                return Path(file["path"]).read_bytes()

            painted = base_colour("first")
            # Revised: cut finer, moved a little, with a trim beside it.
            info = cad.replace_mesh(wall(tmp / "wall2.obj", 4, shift=0.1, trim=True))
            self.assertEqual([s["name"] for s in info["texture_sets"]], ["Wall", "Trim"])
            self.assertEqual(info["texture_sets"][0]["layers"][0]["strokes"], 1)
            self.assertEqual(info["triangles"], 4 * 4 * 2 + 2)
            # The same UVs, the same paint, on the new surface: the same map.
            self.assertEqual(painted, base_colour("second"))
            # Another model altogether is refused, and the project stays.
            other = tmp / "other.obj"
            other.write_text(
                "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl Glass\nf 1/1 2/2 3/3\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(cadmium.CadmiumError, "none of this project's materials"):
                cad.replace_mesh(other)
            self.assertEqual(cad.info()["triangles"], 4 * 4 * 2 + 2)

    def test_mistakes_are_errors_not_ignored(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            # A failed open says why, with or without a project open.
            with self.assertRaisesRegex(cadmium.CadmiumError, "nothing"):
                cad.open("fixture:nothing")
            with self.assertRaisesRegex(cadmium.CadmiumError, "power of two"):
                cad.open("fixture:cube", resolution=100)
            cad.open("fixture:cube", resolution=64)
            tint = cad.add_layer("fill", name="Tint")
            # A misspelt parameter, a value of the wrong type and a setting of another kind of
            # filter are refused rather than dropped.
            with self.assertRaisesRegex(cadmium.CadmiumError, "opactiy"):
                cad.call("set_layer", layer=tint, opactiy=0.5)
            with self.assertRaisesRegex(cadmium.CadmiumError, "must be a number"):
                cad.set_layer(tint, opacity="0.5")
            blur = cad.add_layer("filter", filter="blur")
            with self.assertRaisesRegex(cadmium.CadmiumError, "amount"):
                cad.set_filter(blur, amount=1.0)
            # Adding a named layer is one undo step.
            cad.undo()
            self.assertEqual(len(cad.info()["texture_sets"][0]["layers"]), 2)
            # An export of nothing is an error, and does not answer with the one before it.
            cad.export(Path(tmp) / "a", sets=[0])
            with self.assertRaisesRegex(cadmium.CadmiumError, "Texture Set"):
                cad.export(Path(tmp) / "b", sets=[])
            self.assertFalse((Path(tmp) / "b").exists())
            # A cage can be set and removed.
            self.assertTrue(cad.set_bake(cage="fixture:cube")["cage"])
            self.assertIsNone(cad.set_bake(cage=None)["cage"])


    def test_filter_layers_and_stack_anchors(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:cube", resolution=64)
            cad.add_layer("fill", name="Base", set="Side")
            cad.set_fill("Base", set="Side", roughness=0.8)
            soften = cad.add_layer("filter", name="Soften", set="Side", filter="sharpen")
            cad.set_filter(soften, set="Side", channels=["roughness"], radius=0.01, amount=2)
            cad.add_layer("fill", name="Gloss", set="Side")
            cad.set_fill("Gloss", set="Side", roughness=0.1)
            cad.add_anchor("Gloss", "Soften", channel="roughness", stack=True, set="Side")
            layers = cad.info()["texture_sets"][0]["layers"]
            self.assertEqual([l["kind"] for l in layers[:2]], ["fill", "filter"])
            self.assertTrue(layers[0]["mask"])
            with self.assertRaisesRegex(cadmium.CadmiumError, "below"):
                cad.add_anchor("Base", "Gloss", stack=True, set="Side")
            with self.assertRaisesRegex(cadmium.CadmiumError, "outside"):
                cad.set_filter("Soften", set="Side", amount=99)
            report = cad.export(Path(tmp) / "tex", preset="Separate maps", sets=["Side"])
            self.assertTrue(any("Roughness" in Path(f["path"]).name for f in report["files"]))

    def test_hidden_parts_and_cameras(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:cube", resolution=256)
            down = {"rays": [(0.1, 5, 0.1, 0, -1, 0)], "radius": 0.1, "base_color": "#ff0000"}
            cad.hide(sets=["Cap"])
            # The ray goes through the hidden top; what is left to paint is not the top.
            with self.assertRaises(cadmium.CadmiumError):
                cad.paint("Layer 1", set="Cap", **down)
            cad.show()
            cad.paint("Layer 1", set="Cap", **down)
            self.assertEqual(cad.add_camera((0, 0, 5), (0, 0, 0), name="Front"), "Front")
            self.assertEqual(cad.add_camera((0, 9, 0), (0, 0, 0), height=2), "Camera")
            path = Path(tmp) / "cube.cdproj"
            cad.show(sets=["Side"], only=True)
            cad.save(path)
            info = cad.open(path)
            self.assertEqual([c["name"] for c in info["cameras"]], ["Front", "Camera"])
            self.assertEqual(
                {s["name"]: s["hidden"] for s in info["texture_sets"]}, {"Side": False, "Cap": True}
            )
            cad.delete_camera("Front")
            self.assertEqual(len(cad.info()["cameras"]), 1)
            with self.assertRaisesRegex(cadmium.CadmiumError, "no object"):
                cad.hide(objects=["Nothing"])

    def test_graphs_make_layers_and_masks(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:cube", resolution=64)
            ready = {g["name"]: g for g in cad.graphs()["built_in"]}
            self.assertIn("base_color", ready["Brick Wall"]["gives"])
            wall = cad.add_layer("graph", graph="Brick Wall")
            colors = {k: "#ff0000" for k in ("brick", "darker_brick", "mortar")}
            cad.set_fill(wall, graph_values=colors, graph_seed=4)
            # One of one's own: a value for the mask, and a node changed after.
            graph = cad.set_graph({
                "name": "Half",
                "nodes": [
                    {"id": 1, "kind": "value", "inputs": {"value": 0.0}},
                    {"id": 2, "kind": "output", "channel": None, "inputs": {"value": {"node": 1}}},
                ],
            })
            red = cad.add_layer("fill", name="Red")
            cad.set_fill(red, base_color="#00ff00")
            cad.add_mask(red, "black")
            cad.add_effect(red, "graph", graph="Half")

            def middle(folder):
                files = cad.export(Path(tmp) / folder, preset="Separate maps", sets=["Side"])["files"]
                color = next(f for f in files if "BaseColor" in f["path"] or "base_color" in f["path"].lower())
                return middle_pixel(Path(color["path"]))

            before = middle("a")
            self.assertGreater(before[0], before[1])
            cad.set_node(graph, 1, inputs={"value": 1.0})
            self.assertEqual(middle("b"), (0, 255, 0))
            self.assertEqual(cad.get_graph("Half")["id"], graph)
            with self.assertRaises(cadmium.CadmiumError):
                cad.remove_graph("Half")
            cad.delete_layer(red)
            cad.remove_graph("Half")
            self.assertEqual([g["name"] for g in cad.graphs()["project"]], ["Brick Wall"])

    def test_channels_of_the_projects_own(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:cube", resolution=64)
            self.assertEqual(cad.add_channel("Wetness"), "custom_1")
            self.assertEqual(cad.add_channel("Team", color=True), "custom_color_1")
            fill = cad.add_layer("fill")
            cad.set_fill(fill, values={"Wetness": 1.0, "Team": "#00ff00"})
            files = cad.export(tmp, preset="Separate maps", sets=["Side"])["files"]
            by = {Path(f["path"]).stem.split("_")[-1]: f["path"] for f in files}
            self.assertEqual(middle_pixel(Path(by["Team"])), (0, 255, 0))
            self.assertEqual(middle_pixel(Path(by["Wetness"]))[0], 255)
            cad.name_channel("Wetness", "Damp")
            self.assertEqual(cad.info()["own_channels"]["custom_1"], "Damp")
            cad.remove_channel("Damp")
            with self.assertRaises(cadmium.CadmiumError):
                cad.set_fill(fill, values={"Damp": 1.0})

    def test_tiled_materials_are_exported_apart(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:cube", resolution=64)
            fill = cad.add_layer("fill", name="Bricks", set="Side")
            with self.assertRaises(cadmium.CadmiumError):
                cad.tile_layer(cad.add_layer("paint", set="Side"), set="Side")
            cad.set_fill(fill, set="Side", graph="Brick Wall", placement={"projection": "uv", "size": 0.5})
            cad.tile_layer(fill, set="Side", size=128)
            cad.set_layer(fill, set="Side", opacity=0.5)
            layers = {l["id"]: l for l in cad.info()["texture_sets"][0]["layers"]}
            self.assertEqual(layers[fill]["tiled"], {"size": 128})
            out = cad.export(tmp, preset="Separate maps", sets=["Side"], layered=True)
            names = [Path(f["path"]).name for f in out["files"]]
            for part in ("Side_Unique_BaseColor", "Side_Bricks_BaseColor", "Side_Weights1"):
                self.assertTrue(any(part in n for n in names), part)
            weights = next(f["path"] for f in out["files"] if "Weights1" in f["path"])
            self.assertAlmostEqual(middle_pixel(Path(weights))[0], 128, delta=1)
            (layered,) = json.loads(Path(out["manifest"]).read_text(encoding="utf-8"))["layered"]
            (bricks,) = layered["materials"]
            self.assertEqual((bricks["name"], bricks["size"], bricks["component"]), ("Bricks", 128, "r"))
            self.assertEqual([round(r, 4) for r in bricks["repeats"]], [2.0, 2.0])
            cad.tile_layer(fill, tiled=False, set="Side")
            plain = cad.export(tmp, preset="Separate maps", sets=["Side"], layered=True)
            self.assertFalse(any("Unique" in f["path"] for f in plain["files"]))

    def test_layers_are_linked_limited_and_flattened(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            info = cad.open("fixture:udim_plane", resolution=256)
            name = info["texture_sets"][0]["name"]
            base = cad.add_layer("fill", name="Base")
            cad.set_fill(base, roughness=0.4, base_color="#808080")
            top = cad.add_layer("fill", name="Top")
            cad.set_fill(top, roughness=0.9, base_color="#ff0000")
            cad.set_layer(top, blend="Multiply", opacity=0.7)
            cad.set_layer(top, channel="Roughness", opacity=0.5, blend="Normal")
            cad.limit_layer(top, exclude_tiles=[1011])
            before = cad.export(Path(tmp) / "before", preset="Separate maps")
            flat = cad.flatten([base, top])
            after = cad.export(Path(tmp) / "after", preset="Separate maps")
            layers = {l["id"]: l for l in cad.info()["texture_sets"][0]["layers"]}
            self.assertFalse(layers[base]["visible"] or layers[top]["visible"])
            self.assertTrue(layers[flat]["visible"])
            for a, b in zip(before["files"], after["files"]):
                self.assertEqual(Path(a["path"]).name, Path(b["path"]).name)
                self.assertEqual(
                    Path(a["path"]).stat().st_size > 0, Path(b["path"]).stat().st_size > 0
                )
            (linked,) = cad.copy_layers([top], linked=True)
            layers = {l["id"]: l for l in cad.info()["texture_sets"][0]["layers"]}
            self.assertEqual(layers[linked]["linked_to"], {"layer": top, "set": name})
            cad.unlink_layer(linked)
            group = cad.group_layers([base, top], name="Sources")
            cad.move_layer(linked, into=group)
            cad.set_layer(group, locked=True, color="green")
            with self.assertRaisesRegex(cadmium.CadmiumError, "locked"):
                cad.delete_layer(linked)
            files = cad.export_layers([linked], Path(tmp) / "one")
            self.assertTrue(all(Path(f).exists() for f in files) and files)

    def test_surfaces_the_view_and_traced_pictures(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:uv_sphere", resolution=256)
            cad.set_channels(["Base Color", "Roughness", "Metallic", "Coat", "Coat Roughness"])
            paint = cad.add_layer("fill", name="Car paint")
            cad.set_fill(paint, base_color="#801020", values={"Coat": 1.0, "Coat Roughness": 0.1})
            cad.set_surface(coat_ior=1.7)
            surface = cad.info()["texture_sets"][0]["surface"]
            self.assertAlmostEqual(surface["coat_ior"], 1.7, places=5)
            with self.assertRaises(cadmium.CadmiumError):
                cad.set_surface(shininess=3)
            view = cad.set_view(effects={"on": True, "vignette": {"on": True}})
            self.assertTrue(view["effects"]["vignette"]["on"])
            path = Path(tmp) / "ball.png"
            made = cad.render(path, 64, 48, samples=4, transparent=True, processor=True)
            self.assertEqual((made["width"], made["height"]), (64, 48))
            self.assertGreater(path.stat().st_size, 500)
            with self.assertRaisesRegex(cadmium.CadmiumError, "8192"):
                cad.render(path, 9000, 100, samples=1)
            view = cad.set_view(light={"environment": "sunset"})
            self.assertEqual(view["light"]["environment"], "Sunset")
            with self.assertRaisesRegex(cadmium.CadmiumError, "Overcast"):
                cad.set_view(light={"environment": "sunrise"})
            self.assertEqual(cad.set_view()["light"]["environment"], "Sunset")

    def test_colours_come_and_go_in_other_spaces(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            cad.open("fixture:cube", resolution=64)
            image = Path(tmp) / "Wall_Color.png"
            write_png(image, 8, 8, (200, 90, 40))
            cad.import_material([str(image)])
            first = cad.export(Path(tmp) / "srgb", preset="Separate maps")
            files = cad.set_color_space("Wall_Color", "display_p3")
            spaces = [f["color_space"] for f in files if f["name"] == "Wall_Color"]
            self.assertEqual(spaces, ["display_p3"])
            # Read as Display P3 and written as it, the colour is the file's own again.
            wide = cad.export(Path(tmp) / "p3", preset="Separate maps", color_space="display_p3")
            manifest = next((Path(tmp) / "p3").glob("*_export.json"))
            self.assertEqual(json.loads(manifest.read_text("utf-8"))["color_space"], "display_p3")
            narrow = cad.export(Path(tmp) / "again", preset="Separate maps", color_space="srgb")
            colors = [
                middle_pixel(next(Path(f["path"]) for f in r["files"] if "BaseColor" in f["path"]))
                for r in (first, wide, narrow)
            ]
            for a, b in zip(colors[0], colors[1]):
                self.assertAlmostEqual(a, b, delta=1)
            self.assertGreater(max(abs(a - b) for a, b in zip(colors[0], colors[2])), 5)
            with self.assertRaisesRegex(cadmium.CadmiumError, "space"):
                cad.set_color_space("Wall_Color", "prophoto")
            with self.assertRaisesRegex(cadmium.CadmiumError, "no image"):
                cad.set_color_space("Floor", "srgb")

    def test_plugins_are_loaded_and_used(self):
        examples = Path(__file__).resolve().parents[2] / "plugins"
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as c:
            with self.assertRaisesRegex(cadmium.CadmiumError, "add edit"):
                c.load_plugin(examples / "weathering")
            c.open("fixture:cube", resolution=256)
            about = c.load_plugin(examples / "weathering", allow=["edit"])
            self.assertEqual(about["panels"], ["Weathering"])
            before = len(c.info()["texture_sets"][0]["layers"])
            c.set_plugin_row("Weathering", "Worn edges", 0.7, panel="Weathering")
            c.run_plugin_action("Weathering", "Weather this Texture Set")
            layers = c.info()["texture_sets"][0]["layers"]
            self.assertEqual(len(layers), before + 2)
            edges = c.mask("Worn edges")["effects"][0]["kind"]["generator"]
            self.assertAlmostEqual(edges["level"], 0.7, places=5)
            # Its graph is one of the ready-made ones, and the project has a copy.
            self.assertIn("Paint Chips", [g["name"] for g in c.graphs()["built_in"]])
            self.assertIn("Paint Chips", [g["name"] for g in c.graphs()["project"]])
            c.undo()
            self.assertEqual(len(c.info()["texture_sets"][0]["layers"]), before)
            c.unload_plugin("Weathering")
            self.assertEqual(c.plugins(), [])
            self.assertNotIn("Paint Chips", [g["name"] for g in c.graphs()["built_in"]])
            # A format and a file Cadmium knows nothing of.
            c.load_plugin(examples / "exchange", allow=["edit", "projects"])
            c.import_with_plugin("Exchange", "STL model", examples / "exchange/tests/tetra.stl")
            info = c.info()
            self.assertEqual(info["triangles"], 4)
            self.assertAlmostEqual(info["size"][0], 0.01, places=5)
            c.set_resolution(256)
            out = Path(tmp) / "godot"
            c.export(out, preset="glTF PBR metal/roughness", bake=False)
            self.assertFalse(list(out.glob("*.tres")))
            with self.assertRaisesRegex(cadmium.CadmiumError, "no exporter"):
                c.export(out, plugins=["Exchange/Nothing"])
            c.export(out, preset="glTF PBR metal/roughness", bake=False,
                     plugins=["Exchange/Godot materials"])
            text = (out / "Model.tres").read_text(encoding="utf-8")
            for wanted in ["StandardMaterial3D", "albedo_texture", "roughness_texture_channel = 1",
                           "metallic_texture_channel = 2", "normal_enabled = true"]:
                self.assertIn(wanted, text)
            for path in re.findall('path="([^"]+)"', text):
                self.assertTrue((out / path).is_file(), path)
            c.unload_plugin("example.exchange")

    def test_udim_tiles_at_their_own_resolution(self):
        with tempfile.TemporaryDirectory() as tmp, cadmium.Cadmium(EXE) as cad:
            info = cad.open("fixture:udim_plane", resolution=256)
            tiles = info["texture_sets"][0]
            self.assertEqual(tiles["udim_tiles"], [1001, 1002, 1011])
            info = cad.set_tile_resolution(1011, 64)
            self.assertEqual(info["texture_sets"][0]["tile_resolutions"]["1011"], 64)
            with self.assertRaisesRegex(cadmium.CadmiumError, "halving"):
                cad.set_tile_resolution(1002, 100)
            with self.assertRaisesRegex(cadmium.CadmiumError, "no UDIM tile"):
                cad.set_tile_resolution(1099, 128)
            report = cad.export(Path(tmp) / "tex", preset="Separate maps")
            sizes = {
                Path(f["path"]).name: f["width"]
                for f in report["files"]
                if "BaseColor" in f["path"]
            }
            self.assertEqual(sizes["udim_plane_Tiles_BaseColor.1011.png"], 64)
            self.assertEqual(sizes["udim_plane_Tiles_BaseColor.1001.png"], 256)


if __name__ == "__main__":
    unittest.main()
