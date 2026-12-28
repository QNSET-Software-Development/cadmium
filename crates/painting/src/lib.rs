//! Painting: authored stroke records and their rasterization into UV-space layer textures.
//!
//! # Model
//!
//! A [`Stroke`] is *authored data*: world-space samples plus the brush settings and channel
//! values in effect. It is the canonical record; rasters are derived from it and can be
//! regenerated at any resolution or after a mesh change.
//!
//! # Seam correctness
//!
//! Brush dabs are evaluated in 3D, not in UV space. A [`TexelMap`] records, for every texel of a
//! Texture Set, the world-space surface point it represents (including a small gutter beyond
//! each UV island edge, extrapolated from the island's edge triangles). A dab paints a texel
//! according to the 3D distance between that point and the dab center. Texels on either side of
//! a UV seam represent the same 3D points, so they receive the same paint by construction.

pub mod alpha;
pub mod brush;
pub mod builtin;
pub mod dilate;
pub mod image;
pub mod laid;
pub mod preview;
pub mod raster;
pub mod ribbon;
pub mod stroke;
pub mod texel_map;
pub mod texture;
pub mod warp;

pub use alpha::{ALPHA_SIZE, AlphaImage, AlphaLibrary, BrushAlpha, ResourceId};
pub use brush::{Alignment, BrushParams, Grain, MAX_SHAPES, Symmetry, Tool, Variation};
pub use builtin::{AlphaKind, BuiltinAlpha, draw_builtin_alphas};
pub use image::{
    Decode, Drawing, ImageLibrary, Placement, Projection, ProjectionSpace, RgbaImage, Stencil,
    StrokeView, ViewFrame, ViewSpace, image_deposit, luminance, srgb_lut, uv_to_view, view_to_uv,
};
pub use laid::{LaidPaint, WarpedPicture};
pub use preview::stroke_preview;
pub use raster::{
    BLUR_TAPS, BelowMaps, DabQueue, DirtyRect, LayerRaster, PaintTarget, StrokeEval, StrokeSession,
    StrokeSetup, blur_tap, dab_faces, dab_triangles, facing_normal, occlusion_tolerance,
    over_below, raster_sample, rasterize_strokes, stamp,
};
pub use ribbon::{BuiltinRibbon, RIBBON_CAP, RIBBON_STRETCH, Ribbon, RibbonFit};
pub use stroke::{
    ChannelValues, CurvePoint, Dab, DabWalker, HiddenParts, MAX_PATH_SAMPLES, PathPoint, PathShape,
    Stroke, StrokeOptions, StrokePath, StrokeSample, SurfaceRef, catmull_rom_2d, view_frame,
};
pub use texel_map::{TexelMap, TexelSample, TexelState};
pub use texture::covering_stretch;
pub use texture::{
    Component, MipKey, PreparedPlacement, PreparedTexture, Repeat, SurfaceTexture, TEXTURE_SIZE,
    TEXTURE_STRETCH, TexelFormat, TextureContext, TextureCoords, TextureMip, TexturePlacement,
    TexturePoint, TextureProjection, TextureSource,
};
pub use warp::{Ground, MAX_WARP, WarpFit, WarpGrid, WarpPoint};
