"""Writes the licence notices of the third-party crates compiled into the Cadmium app.

Usage: python -X utf8 tools/third_party_notices.py OUT.txt

The crates are the ones `cargo tree` lists for the app's normal (shipped) dependencies on
Windows x64; each one's licence expression and its licence/notice files are copied in.
"""

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TARGET = "x86_64-pc-windows-msvc"
# What was written after the code of others: name, licence, source, what of it, licence text.
PORTED = [
    ("OpenColorIO (constants and formulas)", "BSD-3-Clause",
     "https://github.com/AcademySoftwareFoundation/OpenColorIO",
     "Cadmium's reader of OpenColorIO configurations is its own; the constants of the transforms\n"
     "that have names, and the ACES 2 output transform, follow OpenColorIO's.",
     "OpenColorIO-BSD-3-Clause.txt"),
    ("MaterialX (the fit of the fuzz) and ACES (output transforms)", "Apache-2.0",
     "https://github.com/AcademySoftwareFoundation/MaterialX, https://github.com/ampas/aces-core",
     "Rewritten in Rust and WGSL for Cadmium: how much light fuzz sends back is MaterialX's fit,\n"
     "and the curves and matrices of the ACES output transforms are the Academy's.",
     "Apache-2.0.txt"),
]
NOTICE_NAMES = ("license", "licence", "copying", "notice", "unlicense", "copyright")


def shipped_packages():
    out = subprocess.run(
        ["cargo", "tree", "-p", "cadmium-app", "-e", "normal", "--target", TARGET,
         "--prefix", "none", "-f", "{p}"],
        cwd=ROOT, check=True, capture_output=True, text=True).stdout
    names = set()
    for line in out.splitlines():
        parts = line.replace(" (*)", "").split()
        if len(parts) >= 2:
            names.add((parts[0], parts[1].lstrip("v")))
    return names


def main():
    out_path = pathlib.Path(sys.argv[1])
    meta = json.loads(subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--locked"],
        cwd=ROOT, check=True, capture_output=True, text=True).stdout)
    wanted = shipped_packages()
    packages = sorted(
        (p for p in meta["packages"]
         if (p["name"], p["version"]) in wanted and p["source"] is not None),
        key=lambda p: (p["name"], p["version"]))
    sections = [
        "Third-party software in Cadmium\n"
        "===============================\n\n"
        "Cadmium includes the following open-source components. Each is listed with its\n"
        "license and the license and notice files it ships with.\n"]
    font = ROOT / "crates" / "app" / "assets" / "Phosphor-LICENSE-MIT.txt"
    sections.append(
        "Phosphor Icons (font)\n---------------------\nLicense: MIT\n\n"
        + font.read_text(encoding="utf-8").strip() + "\n")
    texts = ROOT / "crates" / "material" / "licenses"
    for name, licence, source, what, file in PORTED:
        sections.append(
            f"{name}\n{'-' * len(name)}\nLicense: {licence}\nSource: {source}\n{what}\n\n"
            + (texts / file).read_text(encoding="utf-8").strip() + "\n")
    for p in packages:
        head = f"{p['name']} {p['version']}"
        lines = [head, "-" * len(head), f"License: {p.get('license') or 'see files below'}"]
        if p.get("repository"):
            lines.append(f"Source: {p['repository']}")
        folder = pathlib.Path(p["manifest_path"]).parent
        files = sorted(f for f in folder.iterdir()
                       if f.is_file() and f.name.lower().startswith(NOTICE_NAMES))
        # Licences of code a crate vendors (e.g. openusd's `third-party/`).
        for sub in ("third-party", "third_party", "licenses", "LICENSES"):
            if (folder / sub).is_dir():
                files += sorted(f for f in (folder / sub).rglob("*") if f.is_file())
        if p.get("license_file"):
            extra = folder / p["license_file"]
            if extra.is_file() and extra not in files:
                files.append(extra)
        # A crate that is part of a repository (Magnesium): its licence is at the top of that.
        if not files and (p["source"] or "").startswith("git+"):
            for above in folder.parents:
                files = sorted(f for f in above.iterdir()
                               if f.is_file() and f.name.lower().startswith(NOTICE_NAMES))
                if files or (above / ".git").exists() or above.name == "checkouts":
                    break
            lines[2] = "License: MIT" if any(
                "MIT License" in f.read_text(encoding="utf-8", errors="replace") for f in files
            ) else lines[2]
            lines.append(f"Source: {p['source'].removeprefix('git+')}")
        for f in files:
            text = f.read_text(encoding="utf-8", errors="replace").strip()
            lines += ["", f"--- {f.name} ---", text]
        sections.append("\n".join(lines) + "\n")
    out_path.write_text("\n\n".join(sections), encoding="utf-8", newline="\n")
    print(f"{len(packages)} crates -> {out_path}")


if __name__ == "__main__":
    main()
