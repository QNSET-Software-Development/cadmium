"""Batch texturing: every mesh in a folder gets a smart material, baked mesh maps, exported
textures for a game engine and a saved Cadmium project.

    python python/examples/batch_export.py meshes/ out/ --material "Rusty Iron" \
        --preset "Unreal Engine (packed)" --resolution 2048
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cadmium  # noqa: E402

MESH_SUFFIXES = {".glb", ".gltf", ".obj"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("meshes", type=Path, help="folder of .glb/.gltf/.obj files")
    ap.add_argument("out", type=Path, help="output folder")
    ap.add_argument("--material", default="Rusty Iron")
    ap.add_argument("--preset", default="Unreal Engine (packed)")
    ap.add_argument("--resolution", type=int, default=2048)
    ap.add_argument("--format", default="png", choices=["png", "tga", "tiff"])
    args = ap.parse_args()

    meshes = sorted(p for p in args.meshes.iterdir() if p.suffix.lower() in MESH_SUFFIXES)
    if not meshes:
        print(f"no meshes in {args.meshes}", file=sys.stderr)
        return 1
    with cadmium.Cadmium() as cad:
        print(f"Cadmium {cad.version()['cadmium']} ({cad.version()['gpu']})")
        for mesh in meshes:
            info = cad.open(mesh, resolution=args.resolution)
            for ts in info["texture_sets"]:
                cad.insert_smart_material(args.material, set=ts["index"])
            cad.bake()
            folder = args.out / mesh.stem
            report = cad.export(folder, preset=args.preset, format=args.format)
            cad.save(folder / f"{mesh.stem}.cdproj")
            print(f"{mesh.name}: {len(report['files'])} textures -> {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
