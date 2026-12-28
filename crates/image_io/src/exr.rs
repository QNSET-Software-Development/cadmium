//! OpenEXR files, written a band of rows at a time: one part of scan lines, each 16 of them
//! compressed together (ZIP), in half or full floating point.
//!
//! What a program reads from an EXR file is taken as linear light, so components that are
//! sRGB-encoded colour are decoded on their way; everything else is written as it is.

use crate::{BitDepth, ImageIoError, Layout};
use cadmium_material::color::srgb_to_linear;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

/// Rows compressed together.
const BLOCK_ROWS: usize = 16;

/// The components in the order a file has them (channels are sorted by name), with their names.
fn channels(layout: Layout) -> &'static [(usize, &'static str)] {
    match layout {
        Layout::Gray => &[(0, "Y")],
        Layout::Rgb => &[(2, "B"), (1, "G"), (0, "R")],
        Layout::Rgba => &[(3, "A"), (2, "B"), (1, "G"), (0, "R")],
    }
}

/// Reads a file without red, green and blue channels, which `image` does not: grey, from its
/// channel `Y`, or the only one it has.
pub(crate) fn read_gray(bytes: &[u8]) -> Option<image::Rgb32FImage> {
    use exr::prelude::{FlatSamples, ReadChannels, ReadLayers};
    let file = exr::prelude::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .from_buffered(std::io::Cursor::new(bytes))
        .ok()?;
    let layer = file.layer_data;
    let list = &layer.channel_data.list;
    let one = list
        .iter()
        .find(|c| c.name.eq_case_insensitive("Y"))
        .or(list.first())?;
    let values: Vec<f32> = match &one.sample_data {
        FlatSamples::F16(v) => v.iter().map(|v| v.to_f32()).collect(),
        FlatSamples::F32(v) => v.clone(),
        FlatSamples::U32(v) => v.iter().map(|&v| v as f32).collect(),
    };
    let (w, h) = (layer.size.width() as u32, layer.size.height() as u32);
    let data = values.into_iter().flat_map(|v| [v; 3]).collect();
    image::Rgb32FImage::from_raw(w, h, data)
}

fn header(width: u32, height: u32, layout: Layout, depth: BitDepth) -> Vec<u8> {
    let mut out = vec![0x76, 0x2f, 0x31, 0x01, 2, 0, 0, 0];
    let mut attribute = |name: &str, kind: &str, value: &[u8]| {
        out.extend(name.bytes());
        out.push(0);
        out.extend(kind.bytes());
        out.push(0);
        out.extend((value.len() as i32).to_le_bytes());
        out.extend(value);
    };
    let mut list = Vec::new();
    for (_, name) in channels(layout) {
        list.extend(name.bytes());
        list.push(0);
        let kind = match depth {
            BitDepth::Eight => 1i32,
            BitDepth::Sixteen => 2,
        };
        // Type, "perceptually linear" (nothing here uses it) and padding, sampling.
        for v in [kind, 0, 1, 1] {
            list.extend(v.to_le_bytes());
        }
    }
    list.push(0);
    let window: Vec<u8> = [0, 0, width as i32 - 1, height as i32 - 1]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    attribute("channels", "chlist", &list);
    attribute("compression", "compression", &[3]);
    attribute("dataWindow", "box2i", &window);
    attribute("displayWindow", "box2i", &window);
    attribute("lineOrder", "lineOrder", &[0]);
    attribute("pixelAspectRatio", "float", &1f32.to_le_bytes());
    attribute("screenWindowCenter", "v2f", &[0; 8]);
    attribute("screenWindowWidth", "float", &1f32.to_le_bytes());
    out.push(0);
    out
}

/// One block's bytes as they are compressed: the low bytes of all numbers before the high ones,
/// each as the difference to the one before.
fn squeezed(raw: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut parted: Vec<u8> = raw.iter().step_by(2).copied().collect();
    parted.extend(raw.iter().skip(1).step_by(2));
    let mut before = parted.first().copied().unwrap_or(0);
    for b in parted.iter_mut().skip(1) {
        let own = *b;
        *b = own.wrapping_sub(before).wrapping_add(128);
        before = own;
    }
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(4));
    z.write_all(&parted)?;
    z.finish()
}

/// The rows `rows` (interleaved 16-bit components) as a block of the file.
fn block(rows: &[u16], row: usize, layout: Layout, depth: BitDepth, color: [bool; 4]) -> Vec<u8> {
    let n = layout.components();
    let mut raw = Vec::with_capacity(rows.len() * 4);
    for line in rows.chunks(row) {
        for &(k, _) in channels(layout) {
            for px in line.chunks(n) {
                let v = f32::from(px[k]) / 65535.0;
                let v = if color[k] { srgb_to_linear(v) } else { v };
                match depth {
                    BitDepth::Eight => raw.extend(half::f16::from_f32(v).to_le_bytes()),
                    BitDepth::Sixteen => raw.extend(v.to_le_bytes()),
                }
            }
        }
    }
    raw
}

pub(crate) fn exr_bands(
    out: &mut std::io::BufWriter<std::fs::File>,
    path: &Path,
    layout: Layout,
    depth: BitDepth,
    color: [bool; 4],
    bands: &mut crate::Bands<'_, '_>,
) -> Result<(), ImageIoError> {
    let io = |source| ImageIoError::Io {
        path: path.to_owned(),
        source,
    };
    let head = header(bands.width, bands.height, layout, depth);
    let blocks = (bands.height as usize).div_ceil(BLOCK_ROWS);
    out.write_all(&head).map_err(io)?;
    // (Where each block begins comes before them all: filled in at the end.)
    out.write_all(&vec![0; blocks * 8]).map_err(io)?;
    let mut at = (head.len() + blocks * 8) as u64;
    let mut begins: Vec<u64> = Vec::with_capacity(blocks);
    let row = bands.row;
    let (mut band, mut pending) = (Vec::new(), Vec::new());
    while bands.more() {
        bands.pull(&mut band)?;
        pending.extend_from_slice(&band);
        let whole = if bands.more() {
            pending.len() / (row * BLOCK_ROWS) * row * BLOCK_ROWS
        } else {
            pending.len()
        };
        let parts: Vec<&[u16]> = pending[..whole].chunks(row * BLOCK_ROWS).collect();
        for part in crate::in_parallel(&parts, |rows| {
            let raw = block(rows, row, layout, depth, color);
            // (What does not become smaller is kept as it is; readers tell by the size.)
            squeezed(&raw).map(|z| if z.len() < raw.len() { z } else { raw })
        }) {
            let data = part.map_err(io)?;
            let y = (begins.len() * BLOCK_ROWS) as i32;
            begins.push(at);
            out.write_all(&y.to_le_bytes()).map_err(io)?;
            out.write_all(&(data.len() as i32).to_le_bytes())
                .map_err(io)?;
            out.write_all(&data).map_err(io)?;
            at += 8 + data.len() as u64;
        }
        pending.drain(..whole);
    }
    out.seek(SeekFrom::Start(head.len() as u64)).map_err(io)?;
    for b in begins {
        out.write_all(&b.to_le_bytes()).map_err(io)?;
    }
    Ok(())
}
