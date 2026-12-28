//! Plugins: what they are (folders and packages with a manifest), what they may do (permissions,
//! and which files), what they are given (one versioned API) and how they run (each on a thread of
//! its own, scripts in a sandboxed Magnesium VM).
//!
//! Nothing here knows the application: it starts plugins, answers what they ask and calls the
//! functions they add (`cadmium_core::plugins`). Extensions written in Rust use the same
//! [`Extension`] and [`Api`].

pub mod access;
pub mod api;
pub mod here;
pub mod manifest;
pub mod package;
pub mod rows;
pub mod runtime;
pub mod script;
pub mod sdk;

pub use access::Access;
pub use here::Here;
pub use manifest::{Manifest, Permission};
pub use package::Package;
pub use runtime::{Api, Extension, Failure, Message, Next, Running, Waker, handler_in};
pub use script::Script;
pub use semver::{Version, VersionReq};
