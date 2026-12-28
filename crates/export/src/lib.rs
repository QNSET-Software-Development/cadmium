//! Texture export.
//!
//! [`preset`] is the output template system: presets pack channels
//! and baked maps into files for game engines. The functions here write the plain one-file-per-
//! channel layout used by the headless tools and tests.

pub mod layered;
pub mod model;
pub mod preset;

use cadmium_compositor::SetEvaluator;
use cadmium_document::TextureSet;
use cadmium_image_io::{BitDepth, Image, ImageIoError, Layout, write_png};
use cadmium_material::normal::{self, NormalConvention};
use cadmium_material::{Channel, Semantics, color};
use cadmium_painting::TexelMap;
use cadmium_painting::dilate::dilate;
use glam::Vec4;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ExportError {
    #[error(transparent)]
    Image(#[from] ImageIoError),
    #[error("could not create output folder {path}: {source}")]
    CreateDir {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("could not write the export manifest {path}: {message}")]
    Manifest { path: PathBuf, message: String },
}

#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub normal_convention: NormalConvention,
    /// Gutter padding passes, in texels, beyond the seam-correct gutter already painted.
    pub padding: u32,
    /// Filename template. Tokens: `$project`, `$textureSet`, `$channel`.
    pub file_name: String,
}

impl Default for ExportOptions {
    fn default() -> Self {
        ExportOptions {
            normal_convention: NormalConvention::OpenGl,
            padding: 16,
            file_name: "$project_$textureSet_$channel".into(),
        }
    }
}

/// How a channel is written in the separate-maps preset.
pub fn output_format(channel: Channel) -> (Layout, BitDepth) {
    match channel {
        // Height needs more than 256 levels to avoid terracing in displacement.
        Channel::Height => (Layout::Gray, BitDepth::Sixteen),
        c if c.components() == 3 => (Layout::Rgb, BitDepth::Eight),
        _ => (Layout::Gray, BitDepth::Eight),
    }
}

/// Converts a linear working value to encoded `[0, 1]` file components.
pub fn encode(channel: Channel, v: Vec4, convention: NormalConvention, layout: Layout) -> [f32; 4] {
    let rgb = match channel {
        Channel::Normal => normal::encode(v.truncate(), convention),
        // Signed height in [-0.5, 0.5] maps to [0, 1] with 0 at mid-grey.
        Channel::Height => glam::Vec3::splat(v.x + 0.5),
        _ if channel.semantics() == Semantics::Color => {
            v.truncate().to_array().map(color::linear_to_srgb).into()
        }
        _ => v.truncate(),
    };
    match layout {
        Layout::Gray => [rgb.x, 0.0, 0.0, 0.0],
        Layout::Rgb | Layout::Rgba => [rgb.x, rgb.y, rgb.z, 1.0],
    }
}

/// `s` as part of a file name: anything but letters, digits, "-" and "_" becomes "_".
pub fn file_token(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

pub fn file_name(
    options: &ExportOptions,
    project: &str,
    set: &TextureSet,
    channel: Channel,
) -> String {
    let channel_token = format!("{channel:?}");
    options
        .file_name
        .replace("$project", &file_token(project))
        .replace("$textureSet", &file_token(&set.material))
        .replace("$channel", &channel_token)
        + ".png"
}

/// Exports every channel of `set`. Returns the written files in channel order.
pub fn export_texture_set(
    evaluator: &SetEvaluator,
    set: &TextureSet,
    project_name: &str,
    out_dir: &Path,
    options: &ExportOptions,
) -> Result<Vec<PathBuf>, ExportError> {
    export_channels(
        evaluator.map(),
        &mut |c| Some(evaluator.composite(set, c)),
        set,
        project_name,
        out_dir,
        options,
    )
}

/// Exports channel images produced by `composite` (for example read back from the GPU
/// compositor) for `set`, whose texel layout is `map`. `composite` returns straight, linear
/// values for every texel, or `None` to skip a channel.
pub fn export_channels(
    map: &TexelMap,
    composite: &mut dyn FnMut(Channel) -> Option<Vec<Vec4>>,
    set: &TextureSet,
    project_name: &str,
    out_dir: &Path,
    options: &ExportOptions,
) -> Result<Vec<PathBuf>, ExportError> {
    std::fs::create_dir_all(out_dir).map_err(|source| ExportError::CreateDir {
        path: out_dir.to_owned(),
        source,
    })?;
    let (w, h) = (map.width(), map.height());
    let mut written = Vec::new();
    for &channel in &set.channels {
        let Some(mut pixels) = composite(channel) else {
            continue;
        };
        let mut valid = map.valid_mask();
        dilate(&mut pixels, &mut valid, w, h, options.padding);
        let (layout, depth) = output_format(channel);
        let n = layout.components();
        let mut data = Vec::with_capacity(pixels.len() * n);
        for &p in &pixels {
            data.extend_from_slice(&encode(channel, p, options.normal_convention, layout)[..n]);
        }
        let path = out_dir.join(file_name(options, project_name, set, channel));
        write_png(
            &path,
            &Image {
                width: w,
                height: h,
                layout,
                data,
            },
            depth,
        )?;
        written.push(path);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_channels_are_not_gamma_encoded() {
        let v = Vec4::splat(0.5);
        assert_eq!(
            encode(
                Channel::Roughness,
                v,
                NormalConvention::OpenGl,
                Layout::Gray
            )[0],
            0.5
        );
        assert!(
            (encode(Channel::BaseColor, v, NormalConvention::OpenGl, Layout::Rgb)[0] - 0.735_357)
                .abs()
                < 1e-4
        );
    }

    #[test]
    fn flat_normal_encodes_to_standard_blue() {
        let e = encode(
            Channel::Normal,
            Vec4::new(0.0, 0.0, 1.0, 1.0),
            NormalConvention::DirectX,
            Layout::Rgb,
        );
        assert_eq!(&e[..3], &[0.5, 0.5, 1.0]);
    }
}
