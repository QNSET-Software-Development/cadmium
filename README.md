# Cadmium

Open-source 3D texture painter for Windows. Open a model, paint its materials, export the textures.

![Cadmium with a painted material ball](docs/images/cadmium.png)

**Pre-release.** Keep copies of work that matters.

## Download

Get `Cadmium.exe` from [Releases](../../releases) and run it.

- Windows 10 or 11, 64-bit, and a graphics card with DirectX 12 or Vulkan.
- The program is not signed. If Windows shows "Windows protected your PC", click **More info**, then **Run anyway**.

## Features

- **Paint** all PBR channels at once, across UV seams and UDIM tiles: 88 brushes, paths, particles, projection, clone, smudge, blur, symmetry.
- **Non-destructive layers**: groups, masks, filters, generators, anchors, linked copies, blend modes per channel.
- **68 materials**, 10 smart masks and 32 procedural graphs, with a node editor for your own.
- **Decals and text** that wrap around corners.
- **Baking** from a high poly: normals, ambient occlusion, curvature, thickness, position, ID and more.
- **UVs**: automatic unwrapping and packing, or seams and islands by hand. Paint keeps its place on the model.
- **Path tracing** in the view, with denoising. OpenPBR surfaces: coat, fuzz, subsurface, glass, thin film.
- **Import** glTF, FBX, USD, OBJ and Alembic.
- **Export** textures up to 8K for Unreal, Unity and glTF, or the textured model as glTF, FBX, USD or OBJ.
- **Automation** with [Python](python/README.md) and [plugins](docs/plugins/README.md).

## First steps

1. `Ctrl+N` opens a model. Models without UVs are unwrapped.
2. **Baking** panel > **Bake mesh maps**.
3. **Library** panel: double-click a material.
4. Drag on the model to paint. Right-drag orbits, middle-drag pans, the wheel zooms, `[` and `]` size the brush.
5. `Ctrl+E` exports the textures.

`Ctrl+K` finds any command. **Help > First steps** shows these steps in the app.

## Build

Needs [Rust](https://rustup.rs) and a C compiler. On Windows that is the Visual Studio build tools plus LLVM:

```bash
winget install LLVM.LLVM
cargo run --release -p cadmium-app
```

If LLVM is not in `C:\Program Files\LLVM`, set `CC_x86_64_pc_windows_msvc` to its `clang-cl.exe`. Linux and macOS have not been tested.

`cargo test --workspace` runs the tests. Those that need the graphics card run only with `CADMIUM_GPU_TESTS=1`.

## Documentation

- [Using Cadmium](docs/guide.md)
- [Python](python/README.md)
- [Plugins](docs/plugins/README.md) and their [API](docs/plugins/api.md)

## License

[MIT](LICENSE). Substance 3D Painter is a trademark of Adobe. Cadmium is not affiliated with Adobe.
