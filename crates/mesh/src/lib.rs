//! Geometry foundation: scene representation, import, validation, UV rasterization and
//! ray/volume queries.
//!
//! # Conventions
//!
//! * **UV origin** is the top-left corner of a texture image and `+v` points down (the glTF
//!   convention). Importers for formats with a bottom-left origin (OBJ) flip `v` on import, so
//!   every other crate can rely on `uv * texture_size` being an image-space texel coordinate.
//! * **UDIM**: a material whose UVs use tiles other than 1001 is painted through an atlas of its
//!   tiles; [`SurfaceMesh`] holds the remapped UVs and the layout (see [`udim`]).
//! * **Handedness**: right-handed, `+Y` up, matching glTF.
//! * **Identity**: every [`MeshObject`] carries a stable `path` built from the source hierarchy
//!   (`"Node/Child#primitive"`). It is the primary key used to re-associate authored data after a
//!   reimport; array indices are *not* stable identities.

pub mod alembic;
pub mod bvh;
pub mod fixtures;
pub mod import;
pub mod islands;
pub mod polygon;
pub mod scene;
pub mod surface;
pub mod tangents;
pub mod tessellate;
pub mod udim;
pub mod unwrap;
pub mod usd;
pub mod uv_raster;
pub mod validate;
pub mod words;

pub use bvh::{Bvh, RayHit};
pub use islands::{LayoutStats, UvIslands};
pub use scene::{MaterialSlot, MeshObject, Scene, SourceInfo};
pub use surface::SurfaceMesh;
pub use udim::UdimLayout;
pub use validate::{Diagnostic, Severity, validate};

pub use glam::{Mat4, Vec2, Vec3};
