//! Image encoding and decoding.
//!
//! This crate moves *already encoded* `[0, 1]` component values to and from files. It never
//! applies colour transforms itself: callers decide (from channel semantics) whether a value is
//! sRGB-encoded colour or raw data. That keeps colour decisions in one place.

mod exr;
pub mod vector;

pub use vector::{TextAlign, TextSpec, VectorImage};

use cadmium_material::color::{quantize_u8, quantize_u16};
use cadmium_material::space::ColorSpace;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Gray,
    Rgb,
    Rgba,
}

impl Layout {
    pub fn components(self) -> usize {
        match self {
            Layout::Gray => 1,
            Layout::Rgb => 3,
            Layout::Rgba => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitDepth {
    /// (In an EXR file: half floating point, finer than 8 bits are.)
    Eight,
    /// (In an EXR file: full floating point, for a half has 11 bits.)
    Sixteen,
}

/// Interleaved image with components in `[0, 1]` as stored in the file (encoded).
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub layout: Layout,
    pub data: Vec<f32>,
}

#[derive(Debug, Error)]
pub enum ImageIoError {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{path}: {source}")]
    Codec {
        path: PathBuf,
        source: image::ImageError,
    },
    #[error("{path}: unsupported pixel format {format:?}")]
    Unsupported {
        path: PathBuf,
        format: image::ColorType,
    },
    #[error("{path}: {message}")]
    Encode { path: PathBuf, message: String },
    #[error("image data has {got} values; {width}\u{d7}{height}\u{d7}{components} expected")]
    SizeMismatch {
        got: usize,
        width: u32,
        height: u32,
        components: usize,
    },
}

/// File type for [`write_image`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileFormat {
    Png,
    /// 8 bits per component only (16-bit images are written at 8 bits).
    Tga,
    Tiff,
    /// 8 bits per component and no alpha, with a quality from 1 to 100.
    Jpeg(u8),
    /// Floating point. The components that are `true` are sRGB-encoded colour: they are written
    /// as linear light, which is what an EXR file holds.
    Exr([bool; 4]),
}

impl FileFormat {
    /// The bits a component has in this format when `asked` for.
    fn depth(self, asked: BitDepth) -> BitDepth {
        match self {
            FileFormat::Tga | FileFormat::Jpeg(_) => BitDepth::Eight,
            _ => asked,
        }
    }
}

/// Writes a PNG atomically (temporary file, then rename).
pub fn write_png(path: &Path, image: &Image, depth: BitDepth) -> Result<(), ImageIoError> {
    write_image(path, image, depth, FileFormat::Png)
}

/// Writes an image atomically (temporary file, then rename) in `format`.
pub fn write_image(
    path: &Path,
    image: &Image,
    depth: BitDepth,
    format: FileFormat,
) -> Result<(), ImageIoError> {
    let depth = format.depth(depth);
    let expected = (image.width * image.height) as usize * image.layout.components();
    if image.data.len() != expected {
        return Err(ImageIoError::SizeMismatch {
            got: image.data.len(),
            width: image.width,
            height: image.height,
            components: image.layout.components(),
        });
    }
    let (w, h) = (image.width, image.height);
    if matches!(format, FileFormat::Jpeg(_) | FileFormat::Exr(_)) {
        let data: Vec<u16> = image.data.iter().map(|&v| quantize_u16(v)).collect();
        let mut all = |out: &mut Vec<u16>| out.extend_from_slice(&data);
        return write_image_bands(path, w, h, image.layout, depth, format, &mut all);
    }
    let dynamic = match (image.layout, depth) {
        (Layout::Gray, BitDepth::Eight) => image::DynamicImage::ImageLuma8(
            image::ImageBuffer::from_raw(
                w,
                h,
                image.data.iter().map(|&v| quantize_u8(v)).collect(),
            )
            .expect("size checked"),
        ),
        (Layout::Rgb, BitDepth::Eight) => image::DynamicImage::ImageRgb8(
            image::ImageBuffer::from_raw(
                w,
                h,
                image.data.iter().map(|&v| quantize_u8(v)).collect(),
            )
            .expect("size checked"),
        ),
        (Layout::Rgba, BitDepth::Eight) => image::DynamicImage::ImageRgba8(
            image::ImageBuffer::from_raw(
                w,
                h,
                image.data.iter().map(|&v| quantize_u8(v)).collect(),
            )
            .expect("size checked"),
        ),
        (Layout::Gray, BitDepth::Sixteen) => image::DynamicImage::ImageLuma16(
            image::ImageBuffer::from_raw(
                w,
                h,
                image.data.iter().map(|&v| quantize_u16(v)).collect(),
            )
            .expect("size checked"),
        ),
        (Layout::Rgb, BitDepth::Sixteen) => image::DynamicImage::ImageRgb16(
            image::ImageBuffer::from_raw(
                w,
                h,
                image.data.iter().map(|&v| quantize_u16(v)).collect(),
            )
            .expect("size checked"),
        ),
        (Layout::Rgba, BitDepth::Sixteen) => image::DynamicImage::ImageRgba16(
            image::ImageBuffer::from_raw(
                w,
                h,
                image.data.iter().map(|&v| quantize_u16(v)).collect(),
            )
            .expect("size checked"),
        ),
    };
    save(path, dynamic, format)
}

/// [`write_image`] for 16-bit unorm components (`data` interleaved as in [`Image::data`]; 0
/// is 0.0 and 65535 is 1.0), without a floating-point copy: written as they are at 16 bits, and
/// at 8 bits rounded exactly as [`write_image`] rounds the same values. Exports of large maps
/// use it to keep memory down.
pub fn write_image_u16(
    path: &Path,
    width: u32,
    height: u32,
    layout: Layout,
    data: Vec<u16>,
    depth: BitDepth,
    format: FileFormat,
) -> Result<(), ImageIoError> {
    let depth = format.depth(depth);
    let expected = (width * height) as usize * layout.components();
    if data.len() != expected {
        return Err(ImageIoError::SizeMismatch {
            got: data.len(),
            width,
            height,
            components: layout.components(),
        });
    }
    let (w, h) = (width, height);
    if matches!(format, FileFormat::Jpeg(_) | FileFormat::Exr(_)) {
        let mut all = |out: &mut Vec<u16>| out.extend_from_slice(&data);
        return write_image_bands(path, w, h, layout, depth, format, &mut all);
    }
    let eight = |data: Vec<u16>| -> Vec<u8> {
        data.into_iter()
            .map(|v| quantize_u8(f32::from(v) / 65535.0))
            .collect()
    };
    let raw = "size checked";
    let dynamic = match (layout, depth) {
        (Layout::Gray, BitDepth::Eight) => image::DynamicImage::ImageLuma8(
            image::ImageBuffer::from_raw(w, h, eight(data)).expect(raw),
        ),
        (Layout::Rgb, BitDepth::Eight) => image::DynamicImage::ImageRgb8(
            image::ImageBuffer::from_raw(w, h, eight(data)).expect(raw),
        ),
        (Layout::Rgba, BitDepth::Eight) => image::DynamicImage::ImageRgba8(
            image::ImageBuffer::from_raw(w, h, eight(data)).expect(raw),
        ),
        (Layout::Gray, BitDepth::Sixteen) => {
            image::DynamicImage::ImageLuma16(image::ImageBuffer::from_raw(w, h, data).expect(raw))
        }
        (Layout::Rgb, BitDepth::Sixteen) => {
            image::DynamicImage::ImageRgb16(image::ImageBuffer::from_raw(w, h, data).expect(raw))
        }
        (Layout::Rgba, BitDepth::Sixteen) => {
            image::DynamicImage::ImageRgba16(image::ImageBuffer::from_raw(w, h, data).expect(raw))
        }
    };
    save(path, dynamic, format)
}

/// The rows of an image as they come, for [`write_image_bands`]: each call appends the next
/// whole rows (as many as the caller likes, at least one) to the empty vector it is given,
/// as interleaved 16-bit unorm components.
pub type BandSource<'a> = dyn FnMut(&mut Vec<u16>) + 'a;

/// [`write_image_u16`] for an image that is produced a band of rows at a time, top to bottom:
/// no more than a band is ever held, so a map of any size is written in the memory of a few
/// megabytes. (Whole, an 8192^2 RGBA map at 16 bits is half a gigabyte before it is encoded,
/// and half as much again while it is.) The file is the same picture as [`write_image_u16`]
/// writes, in the same format: a PNG as a stream of rows, a TIFF in strips, a TGA with every
/// row run-length encoded on its own. Atomic like the other writers: a temporary file that
/// replaces `path` only once complete.
pub fn write_image_bands(
    path: &Path,
    width: u32,
    height: u32,
    layout: Layout,
    depth: BitDepth,
    format: FileFormat,
    next_band: &mut BandSource<'_>,
) -> Result<(), ImageIoError> {
    let depth = format.depth(depth);
    let mut tmp_name = path.file_name().unwrap_or_default().to_os_string();
    tmp_name.push(".tmp");
    let tmp = path.with_file_name(tmp_name);
    let io = |source| ImageIoError::Io {
        path: path.to_owned(),
        source,
    };
    let mut bands = Bands {
        next: next_band,
        row: width as usize * layout.components(),
        width,
        height,
        components: layout.components(),
        done: 0,
    };
    let written = std::fs::File::create(&tmp).map_err(io).and_then(|file| {
        let mut out = std::io::BufWriter::new(file);
        match format {
            FileFormat::Png => png_bands(&mut out, path, layout, depth, &mut bands),
            FileFormat::Tga => tga_bands(&mut out, path, layout, &mut bands),
            FileFormat::Tiff => tiff_bands(&mut out, path, layout, depth, &mut bands),
            FileFormat::Jpeg(quality) => jpeg_bands(&mut out, path, layout, quality, bands),
            FileFormat::Exr(color) => {
                exr::exr_bands(&mut out, path, layout, depth, color, &mut bands)
            }
        }?;
        std::io::Write::flush(&mut out).map_err(io)
    });
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    std::fs::rename(&tmp, path).map_err(io)
}

/// The bands of one image as they are asked for, checked: whole rows, and `height` of them.
struct Bands<'a, 'b> {
    next: &'a mut BandSource<'b>,
    /// Components in a row.
    row: usize,
    width: u32,
    height: u32,
    components: usize,
    /// Rows that have come.
    done: u32,
}

impl Bands<'_, '_> {
    fn more(&self) -> bool {
        self.done < self.height
    }

    /// The next band into `band` (emptied first).
    fn pull(&mut self, band: &mut Vec<u16>) -> Result<(), ImageIoError> {
        band.clear();
        (self.next)(band);
        let rows = band.len().checked_div(self.row).unwrap_or(0);
        if rows == 0
            || rows * self.row != band.len()
            || rows as u64 > u64::from(self.height - self.done)
        {
            return Err(ImageIoError::SizeMismatch {
                got: self.done as usize * self.row + band.len(),
                width: self.width,
                height: self.height,
                components: self.components,
            });
        }
        self.done += rows as u32;
        Ok(())
    }
}

/// A 16-bit component at 8 bits, rounded as every writer here rounds.
fn eight(v: u16) -> u8 {
    quantize_u8(f32::from(v) / 65535.0)
}

fn png_bands(
    out: &mut std::io::BufWriter<std::fs::File>,
    path: &Path,
    layout: Layout,
    depth: BitDepth,
    bands: &mut Bands<'_, '_>,
) -> Result<(), ImageIoError> {
    use std::io::Write;
    let encode = |e: png::EncodingError| ImageIoError::Encode {
        path: path.to_owned(),
        message: e.to_string(),
    };
    let io = |source| ImageIoError::Io {
        path: path.to_owned(),
        source,
    };
    let mut encoder = png::Encoder::new(out, bands.width, bands.height);
    encoder.set_color(match layout {
        Layout::Gray => png::ColorType::Grayscale,
        Layout::Rgb => png::ColorType::Rgb,
        Layout::Rgba => png::ColorType::Rgba,
    });
    encoder.set_depth(match depth {
        BitDepth::Eight => png::BitDepth::Eight,
        BitDepth::Sixteen => png::BitDepth::Sixteen,
    });
    // As `image` encodes a PNG by default (what the other writers here use): fast, with a
    // filter chosen row by row.
    encoder.set_compression(png::Compression::Fast);
    encoder.set_filter(png::Filter::Adaptive);
    let mut writer = encoder.write_header().map_err(encode)?;
    let mut stream = writer.stream_writer().map_err(encode)?;
    let (mut band, mut bytes) = (Vec::new(), Vec::new());
    while bands.more() {
        bands.pull(&mut band)?;
        bytes.clear();
        match depth {
            BitDepth::Eight => bytes.extend(band.iter().map(|&v| eight(v))),
            // PNG is big-endian.
            BitDepth::Sixteen => bytes.extend(band.iter().flat_map(|v| v.to_be_bytes())),
        }
        stream.write_all(&bytes).map_err(io)?;
    }
    // (The stream ends the image data, the writer the file.)
    stream.finish().map_err(encode)?;
    writer.finish().map_err(encode)
}

/// `f` of every item, on as many threads as there are, in the order of the items.
pub(crate) fn in_parallel<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let each = items.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let parts: Vec<_> = items
            .chunks(each)
            .map(|part| scope.spawn(|| part.iter().map(&f).collect::<Vec<R>>()))
            .collect();
        parts
            .into_iter()
            .flat_map(|p| p.join().expect("a worker panicked"))
            .collect()
    })
}

/// The rows of an image that is still coming, as the JPEG encoder asks for them: eight at a
/// time, from the top. Those above are let go.
struct ComingRows<'a, 'b, P> {
    width: u32,
    height: u32,
    state: std::cell::RefCell<ComingState<'a, 'b>>,
    pixel: std::marker::PhantomData<P>,
}

struct ComingState<'a, 'b> {
    bands: Bands<'a, 'b>,
    band: Vec<u16>,
    /// 8-bit rows, the first of them row `first`.
    rows: Vec<u8>,
    first: u32,
    error: Option<ImageIoError>,
}

impl<P: image::Pixel<Subpixel = u8>> image::GenericImageView for ComingRows<'_, '_, P> {
    type Pixel = P;

    fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn get_pixel(&self, x: u32, y: u32) -> P {
        let n = usize::from(P::CHANNEL_COUNT);
        let row = self.width as usize * n;
        let s = &mut *self.state.borrow_mut();
        while (y - s.first) as usize * row >= s.rows.len() {
            let gone = (y & !7) - s.first;
            s.rows.drain(..(gone as usize * row).min(s.rows.len()));
            s.first += gone;
            if s.error.is_none()
                && let Err(e) = s.bands.pull(&mut s.band)
            {
                s.error = Some(e);
            }
            if s.error.is_some() {
                // (The encoder cannot be told: it gets black, and the error is looked at after.)
                s.rows.resize(((y - s.first) as usize + 8) * row, 0);
            } else {
                s.rows.extend(s.band.iter().map(|&v| eight(v)));
            }
        }
        let i = (y - s.first) as usize * row + x as usize * n;
        *P::from_slice(&s.rows[i..i + n])
    }
}

fn jpeg_bands(
    out: &mut std::io::BufWriter<std::fs::File>,
    path: &Path,
    layout: Layout,
    quality: u8,
    bands: Bands<'_, '_>,
) -> Result<(), ImageIoError> {
    fn encode<P>(
        out: &mut std::io::BufWriter<std::fs::File>,
        path: &Path,
        quality: u8,
        bands: Bands<'_, '_>,
    ) -> Result<(), ImageIoError>
    where
        P: image::Pixel<Subpixel = u8> + image::PixelWithColorType,
    {
        let view = ComingRows::<P> {
            width: bands.width,
            height: bands.height,
            state: std::cell::RefCell::new(ComingState {
                bands,
                band: Vec::new(),
                rows: Vec::new(),
                first: 0,
                error: None,
            }),
            pixel: std::marker::PhantomData,
        };
        let done = image::codecs::jpeg::JpegEncoder::new_with_quality(out, quality.clamp(1, 100))
            .encode_image(&view);
        match view.state.into_inner().error {
            Some(e) => Err(e),
            None => done.map_err(|source| ImageIoError::Codec {
                path: path.to_owned(),
                source,
            }),
        }
    }
    match layout {
        Layout::Gray => encode::<image::Luma<u8>>(out, path, quality, bands),
        Layout::Rgb => encode::<image::Rgb<u8>>(out, path, quality, bands),
        Layout::Rgba => Err(ImageIoError::Encode {
            path: path.to_owned(),
            message: "a JPEG file has no alpha".into(),
        }),
    }
}

/// The most pixels in one packet of a run-length encoded TGA.
const TGA_PACKET: usize = 128;

/// One row of `bpp`-byte pixels, run-length encoded as TGA packets: a run of equal pixels
/// (two or more) as its count and the pixel, the pixels between runs as they are.
fn tga_rle_row(row: &[u8], bpp: usize, out: &mut Vec<u8>) {
    let n = row.len() / bpp;
    let px = |i: usize| &row[i * bpp..(i + 1) * bpp];
    let mut i = 0;
    while i < n {
        let mut run = 1;
        while i + run < n && run < TGA_PACKET && px(i + run) == px(i) {
            run += 1;
        }
        if run >= 2 {
            out.push(0x80 | (run as u8 - 1));
            out.extend_from_slice(px(i));
            i += run;
            continue;
        }
        // Until a run begins (or the packet is full).
        let start = i;
        i += 1;
        while i < n && i - start < TGA_PACKET && !(i + 1 < n && px(i) == px(i + 1)) {
            i += 1;
        }
        out.push((i - start) as u8 - 1);
        out.extend_from_slice(&row[start * bpp..i * bpp]);
    }
}

fn tga_bands(
    out: &mut std::io::BufWriter<std::fs::File>,
    path: &Path,
    layout: Layout,
    bands: &mut Bands<'_, '_>,
) -> Result<(), ImageIoError> {
    use std::io::Write;
    let io = |source| ImageIoError::Io {
        path: path.to_owned(),
        source,
    };
    let (Ok(w), Ok(h)) = (u16::try_from(bands.width), u16::try_from(bands.height)) else {
        return Err(ImageIoError::Encode {
            path: path.to_owned(),
            message: format!(
                "a TGA file is at most 65535 pixels wide and high ({}\u{d7}{} asked for)",
                bands.width, bands.height
            ),
        });
    };
    let bpp = layout.components();
    let mut header = [0u8; 18];
    // Run-length encoded: grey (11) or true colour (10).
    header[2] = if layout == Layout::Gray { 11 } else { 10 };
    header[12..14].copy_from_slice(&w.to_le_bytes());
    header[14..16].copy_from_slice(&h.to_le_bytes());
    header[16] = 8 * bpp as u8;
    // Rows from the top; eight bits of alpha when there is one.
    header[17] = 0x20 | if layout == Layout::Rgba { 8 } else { 0 };
    out.write_all(&header).map_err(io)?;
    let (mut band, mut row, mut packets) = (Vec::new(), Vec::new(), Vec::new());
    while bands.more() {
        bands.pull(&mut band)?;
        for pixels in band.chunks(bands.row) {
            row.clear();
            for p in pixels.chunks(bpp) {
                match *p {
                    // TGA stores blue first.
                    [r, g, b] => row.extend([eight(b), eight(g), eight(r)]),
                    [r, g, b, a] => row.extend([eight(b), eight(g), eight(r), eight(a)]),
                    _ => row.extend(p.iter().map(|&v| eight(v))),
                }
            }
            packets.clear();
            tga_rle_row(&row, bpp, &mut packets);
            out.write_all(&packets).map_err(io)?;
        }
    }
    Ok(())
}

fn tiff_bands(
    out: &mut std::io::BufWriter<std::fs::File>,
    path: &Path,
    layout: Layout,
    depth: BitDepth,
    bands: &mut Bands<'_, '_>,
) -> Result<(), ImageIoError> {
    use tiff::encoder::colortype::{Gray8, Gray16, RGB8, RGB16, RGBA8, RGBA16};
    match (layout, depth) {
        (Layout::Gray, BitDepth::Eight) => tiff_strips::<Gray8>(out, path, bands, eight),
        (Layout::Rgb, BitDepth::Eight) => tiff_strips::<RGB8>(out, path, bands, eight),
        (Layout::Rgba, BitDepth::Eight) => tiff_strips::<RGBA8>(out, path, bands, eight),
        (Layout::Gray, BitDepth::Sixteen) => tiff_strips::<Gray16>(out, path, bands, |v| v),
        (Layout::Rgb, BitDepth::Sixteen) => tiff_strips::<RGB16>(out, path, bands, |v| v),
        (Layout::Rgba, BitDepth::Sixteen) => tiff_strips::<RGBA16>(out, path, bands, |v| v),
    }
}

/// The samples in one strip of a TIFF written in bands, about.
const TIFF_STRIP_SAMPLES: usize = 1 << 20;

/// Writes the bands as the strips of a TIFF of colour type `C` (uncompressed, as `image`
/// writes one), `sample` making a 16-bit component the type's.
fn tiff_strips<C>(
    out: &mut std::io::BufWriter<std::fs::File>,
    path: &Path,
    bands: &mut Bands<'_, '_>,
    sample: fn(u16) -> C::Inner,
) -> Result<(), ImageIoError>
where
    C: tiff::encoder::colortype::ColorType,
    C::Inner: Copy,
    [C::Inner]: tiff::encoder::TiffValue,
{
    let encode = |e: tiff::TiffError| ImageIoError::Encode {
        path: path.to_owned(),
        message: e.to_string(),
    };
    let mut encoder = tiff::encoder::TiffEncoder::new(out).map_err(encode)?;
    let mut image = encoder
        .new_image::<C>(bands.width, bands.height)
        .map_err(encode)?;
    let rows = (TIFF_STRIP_SAMPLES / bands.row.max(1)).clamp(1, bands.height.max(1) as usize);
    image.rows_per_strip(rows as u32).map_err(encode)?;
    let mut band = Vec::new();
    // Samples that have come and are not in a strip yet (bands and strips are not of a size).
    let mut pending: Vec<C::Inner> = Vec::new();
    while bands.more() {
        bands.pull(&mut band)?;
        pending.extend(band.iter().map(|&v| sample(v)));
        loop {
            let strip = image.next_strip_sample_count() as usize;
            if strip == 0 || pending.len() < strip {
                break;
            }
            image.write_strip(&pending[..strip]).map_err(encode)?;
            pending.drain(..strip);
        }
    }
    image.finish().map_err(encode)
}

/// Encodes `dynamic` to `path` through a temporary file that replaces it only once complete.
fn save(path: &Path, dynamic: image::DynamicImage, format: FileFormat) -> Result<(), ImageIoError> {
    let mut tmp_name = path.file_name().unwrap_or_default().to_os_string();
    tmp_name.push(".tmp");
    let tmp = path.with_file_name(tmp_name);
    let format = match format {
        FileFormat::Png => image::ImageFormat::Png,
        FileFormat::Tga => image::ImageFormat::Tga,
        FileFormat::Tiff => image::ImageFormat::Tiff,
        FileFormat::Jpeg(_) => image::ImageFormat::Jpeg,
        FileFormat::Exr(_) => image::ImageFormat::OpenExr,
    };
    if let Err(source) = dynamic.save_with_format(&tmp, format) {
        let _ = std::fs::remove_file(&tmp);
        return Err(ImageIoError::Codec {
            path: path.to_owned(),
            source,
        });
    }
    std::fs::rename(&tmp, path).map_err(|source| ImageIoError::Io {
        path: path.to_owned(),
        source,
    })
}

/// Reads a PNG as encoded `[0, 1]` components.
/// Decodes an image file held in memory, detecting its format from its contents. TGA has no
/// signature, so data no other codec recognizes is tried as TGA.
fn load_memory(bytes: &[u8]) -> Result<image::DynamicImage, ImageIoError> {
    if vector::is_svg(bytes) {
        let failed = |message: String| ImageIoError::Encode {
            path: PathBuf::from("<memory>"),
            message,
        };
        let v = VectorImage::read(bytes).map_err(failed)?;
        let (w, h) = v.pixels(vector::VECTOR_SIDE);
        return v
            .draw(w, h)
            .and_then(|px| image::RgbaImage::from_raw(w, h, px))
            .map(image::DynamicImage::ImageRgba8)
            .ok_or_else(|| failed("this SVG file cannot be drawn".into()));
    }
    let codec = |source| ImageIoError::Codec {
        path: PathBuf::from("<memory>"),
        source,
    };
    match image::load_from_memory(bytes) {
        Ok(img) => Ok(img),
        Err(image::ImageError::Unsupported(_)) => {
            image::load_from_memory_with_format(bytes, image::ImageFormat::Tga).map_err(codec)
        }
        Err(e) => match image::guess_format(bytes) {
            Ok(image::ImageFormat::OpenExr) => exr::read_gray(bytes)
                .map(image::DynamicImage::ImageRgb32F)
                .ok_or_else(|| codec(e)),
            _ => Err(codec(e)),
        },
    }
}

/// Decodes an image file held in memory (PNG, or another format the codec supports) into a
/// single 8-bit channel for use as a brush alpha: the alpha channel when the image has one that
/// is not fully opaque, otherwise the Rec. 709 luminance of its (sRGB-encoded) values.
pub fn decode_alpha(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), ImageIoError> {
    let mut img = load_memory(bytes)?;
    // A stamp is never drawn larger than this; a photograph picked by mistake would otherwise
    // be a hundred megabytes of brush (and wider than a graphics card's largest texture).
    if img.width().max(img.height()) > MAX_ALPHA_SIDE {
        img = img.resize(
            MAX_ALPHA_SIDE,
            MAX_ALPHA_SIDE,
            image::imageops::FilterType::Triangle,
        );
    }
    let rgba = img.to_rgba8();
    let (w, h) = (rgba.width(), rgba.height());
    let has_alpha = img.color().has_alpha() && rgba.pixels().any(|p| p[3] < 255);
    let data = rgba
        .pixels()
        .map(|p| {
            if has_alpha {
                p[3]
            } else {
                let l = 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32;
                l.round().clamp(0.0, 255.0) as u8
            }
        })
        .collect();
    Ok((w, h, data))
}

/// Longest side a decoded brush alpha keeps; larger images are downsampled.
pub const MAX_ALPHA_SIDE: u32 = 2048;

/// Longest side a decoded projection or stencil image keeps; larger images are downsampled
/// (Lanczos) so the GPU image pool stays bounded.
pub const MAX_IMAGE_SIDE: u32 = 4096;

/// Decodes an image file held in memory into 8-bit RGBA (sRGB-encoded colour, straight
/// alpha), row-major with the top row first, for projection and stencil images. Images larger
/// than [`MAX_IMAGE_SIDE`] are downsampled.
pub fn decode_rgba8(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), ImageIoError> {
    decode_image(bytes).map(|i| (i.width, i.height, i.rgba))
}

/// An image as fills, masks and projections use it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    /// 8-bit RGBA.
    pub rgba: Vec<u8>,
    /// 16-bit RGBA, for files with more than 8 bits a channel.
    pub deep: Option<Vec<u16>>,
}

/// The width and height of an image file, read from its head alone.
pub fn image_size(bytes: &[u8]) -> Result<(u32, u32), ImageIoError> {
    if vector::is_svg(bytes) {
        return VectorImage::read(bytes)
            .map(|v| v.pixels(vector::VECTOR_SIDE))
            .map_err(|message| ImageIoError::Encode {
                path: PathBuf::from("<memory>"),
                message,
            });
    }
    let read = |format: Option<image::ImageFormat>| {
        let mut r = image::ImageReader::new(std::io::Cursor::new(bytes));
        match format {
            Some(f) => r.set_format(f),
            None => {
                r = r
                    .with_guessed_format()
                    .map_err(image::ImageError::IoError)?;
            }
        }
        r.into_dimensions()
    };
    match read(None) {
        Err(image::ImageError::Unsupported(_)) => read(Some(image::ImageFormat::Tga)),
        other => other,
    }
    .map_err(|source| ImageIoError::Codec {
        path: PathBuf::from("<memory>"),
        source,
    })
}

/// Decodes an image file, keeping 16 bits a channel where it has them. Larger images than
/// [`MAX_IMAGE_SIDE`] are downsampled.
pub fn decode_image(bytes: &[u8]) -> Result<DecodedImage, ImageIoError> {
    let mut img = load_memory(bytes)?;
    if img.width().max(img.height()) > MAX_IMAGE_SIDE {
        img = img.resize(
            MAX_IMAGE_SIDE,
            MAX_IMAGE_SIDE,
            image::imageops::FilterType::Lanczos3,
        );
    }
    Ok(decoded(img))
}

/// [`decode_image`], at whatever size the image is.
pub fn decode_image_whole(bytes: &[u8]) -> Result<DecodedImage, ImageIoError> {
    load_memory(bytes).map(decoded)
}

fn decoded(img: image::DynamicImage) -> DecodedImage {
    let color = img.color();
    let deep =
        (color.bytes_per_pixel() / color.channel_count() > 1).then(|| img.to_rgba16().into_raw());
    let rgba = img.to_rgba8();
    DecodedImage {
        width: rgba.width(),
        height: rgba.height(),
        rgba: rgba.into_raw(),
        deep,
    }
}

/// What the numbers in a picture are for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Meaning {
    Color,
    Value,
    Normal,
}

/// A picture file with floating-point numbers (EXR, Radiance HDR, such TIFF files) as a 16-bit
/// PNG that says the same where pictures of `meaning` are used: colours, which such files hold as
/// linear light, sRGB-encoded; normals from -1 to 1 made to lie within 0 and 1. What is
/// brighter than white becomes white. `None` for other files: they are used as they are.
///
/// Colours of another `space` become those of sRGB, whatever the file: what sRGB cannot show
/// becomes the nearest it can.
pub fn flattened(
    bytes: &[u8],
    meaning: Meaning,
    space: ColorSpace,
) -> Result<Option<Vec<u8>>, ImageIoError> {
    use image::ImageFormat::{Hdr, OpenExr, Tiff};
    let foreign = meaning == Meaning::Color && space != ColorSpace::Srgb;
    if !foreign && !matches!(image::guess_format(bytes), Ok(OpenExr | Hdr | Tiff)) {
        return Ok(None);
    }
    if vector::is_svg(bytes) {
        // (Drawings are in sRGB.)
        return Ok(None);
    }
    let img = load_memory(bytes)?;
    let light = matches!(
        img,
        image::DynamicImage::ImageRgb32F(_) | image::DynamicImage::ImageRgba32F(_)
    );
    if !light && !foreign {
        return Ok(None);
    }
    let alpha = img.color().has_alpha();
    let img = img.into_rgba32f();
    let signed =
        meaning == Meaning::Normal && img.pixels().any(|p| p.0[..3].iter().any(|v| *v < -1e-3));
    let encoded = |v: f32| match meaning {
        Meaning::Color => cadmium_material::color::linear_to_srgb(v.clamp(0.0, 1.0)),
        Meaning::Normal if signed => 0.5 * v + 0.5,
        _ => v,
    };
    let components = if alpha { 4 } else { 3 };
    let pixels = img
        .pixels()
        .flat_map(|p| {
            let [mut r, mut g, mut b, a] = p.0;
            if foreign {
                let c = glam::Vec3::new(r, g, b);
                // (Files with floating-point numbers have light, in any space.)
                let c = match light {
                    true => space.light_to_working(c),
                    false => space.to_working(c),
                };
                [r, g, b] = c.to_array();
            }
            [encoded(r), encoded(g), encoded(b), a]
                .into_iter()
                .take(components)
        })
        .map(|v| quantize_u16(if v.is_finite() { v } else { 0.0 }))
        .collect();
    encode_png_raw(&RawImage {
        width: img.width(),
        height: img.height(),
        components: components as u8,
        pixels: RawPixels::U16(pixels),
    })
    .map(Some)
}

/// A picture of light: linear RGB of any brightness, row-major, top row first.
#[derive(Debug, Clone, PartialEq)]
pub struct LightImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<[f32; 3]>,
}

/// Decodes a picture of light held in memory: Radiance HDR and OpenEXR as they are, any other
/// image through sRGB.
pub fn decode_light(bytes: &[u8]) -> Result<LightImage, ImageIoError> {
    let img = load_memory(bytes)?;
    let linear = matches!(
        img,
        image::DynamicImage::ImageRgb32F(_) | image::DynamicImage::ImageRgba32F(_)
    );
    let rgb = img.into_rgb32f();
    let (width, height) = rgb.dimensions();
    let data = rgb
        .pixels()
        .map(|p| {
            if linear {
                p.0
            } else {
                p.0.map(cadmium_material::color::srgb_to_linear)
            }
        })
        .collect();
    Ok(LightImage {
        width,
        height,
        data,
    })
}

/// Writes 8-bit RGBA pixels (row-major, top row first) as a PNG.
pub fn write_rgba8_png(
    path: &Path,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), ImageIoError> {
    image::save_buffer(path, rgba, width, height, image::ExtendedColorType::Rgba8).map_err(
        |source| ImageIoError::Codec {
            path: path.to_owned(),
            source,
        },
    )
}

pub fn read_png(path: &Path) -> Result<Image, ImageIoError> {
    let img = image::open(path).map_err(|source| ImageIoError::Codec {
        path: path.to_owned(),
        source,
    })?;
    let (width, height) = (img.width(), img.height());
    let (layout, data): (Layout, Vec<f32>) = match img {
        image::DynamicImage::ImageLuma8(b) => (
            Layout::Gray,
            b.into_raw().into_iter().map(|v| v as f32 / 255.0).collect(),
        ),
        image::DynamicImage::ImageRgb8(b) => (
            Layout::Rgb,
            b.into_raw().into_iter().map(|v| v as f32 / 255.0).collect(),
        ),
        image::DynamicImage::ImageRgba8(b) => (
            Layout::Rgba,
            b.into_raw().into_iter().map(|v| v as f32 / 255.0).collect(),
        ),
        image::DynamicImage::ImageLuma16(b) => (
            Layout::Gray,
            b.into_raw()
                .into_iter()
                .map(|v| v as f32 / 65535.0)
                .collect(),
        ),
        image::DynamicImage::ImageRgb16(b) => (
            Layout::Rgb,
            b.into_raw()
                .into_iter()
                .map(|v| v as f32 / 65535.0)
                .collect(),
        ),
        image::DynamicImage::ImageRgba16(b) => (
            Layout::Rgba,
            b.into_raw()
                .into_iter()
                .map(|v| v as f32 / 65535.0)
                .collect(),
        ),
        other => {
            return Err(ImageIoError::Unsupported {
                path: path.to_owned(),
                format: other.color(),
            });
        }
    };
    Ok(Image {
        width,
        height,
        layout,
        data,
    })
}

/// Integer pixel data for lossless in-memory PNG encoding (1 to 4 interleaved components).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawPixels {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

/// A losslessly encodable image: `components` values per pixel, row-major, top row first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawImage {
    pub width: u32,
    pub height: u32,
    pub components: u8,
    pub pixels: RawPixels,
}

fn memory_codec(source: image::ImageError) -> ImageIoError {
    ImageIoError::Codec {
        path: PathBuf::from("<memory>"),
        source,
    }
}

/// Encodes `image` as a PNG in memory, bit-exactly.
pub fn encode_png_raw(image: &RawImage) -> Result<Vec<u8>, ImageIoError> {
    use image::ExtendedColorType as C;
    let c = image.components as usize;
    let expected = (image.width * image.height) as usize * c;
    let (bytes, color): (std::borrow::Cow<[u8]>, C) = match &image.pixels {
        RawPixels::U8(d) => (
            d.as_slice().into(),
            [C::L8, C::La8, C::Rgb8, C::Rgba8][c.clamp(1, 4) - 1],
        ),
        RawPixels::U16(d) => (
            // The PNG encoder takes 16-bit samples in native byte order.
            d.iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>()
                .into(),
            [C::L16, C::La16, C::Rgb16, C::Rgba16][c.clamp(1, 4) - 1],
        ),
    };
    let got = match &image.pixels {
        RawPixels::U8(d) => d.len(),
        RawPixels::U16(d) => d.len(),
    };
    if !(1..=4).contains(&c) || got != expected {
        return Err(ImageIoError::SizeMismatch {
            got,
            width: image.width,
            height: image.height,
            components: c,
        });
    }
    let mut out = Vec::new();
    image::ImageEncoder::write_image(
        image::codecs::png::PngEncoder::new_with_quality(
            &mut out,
            image::codecs::png::CompressionType::Default,
            image::codecs::png::FilterType::Adaptive,
        ),
        &bytes,
        image.width,
        image.height,
        color,
    )
    .map_err(memory_codec)?;
    Ok(out)
}

/// Decodes a PNG written by [`encode_png_raw`] (any 8- or 16-bit gray, gray-alpha, RGB or
/// RGBA PNG), bit-exactly.
pub fn decode_png_raw(bytes: &[u8]) -> Result<RawImage, ImageIoError> {
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
        .map_err(memory_codec)?;
    let (width, height) = (img.width(), img.height());
    let (components, pixels) = match img {
        image::DynamicImage::ImageLuma8(b) => (1, RawPixels::U8(b.into_raw())),
        image::DynamicImage::ImageLumaA8(b) => (2, RawPixels::U8(b.into_raw())),
        image::DynamicImage::ImageRgb8(b) => (3, RawPixels::U8(b.into_raw())),
        image::DynamicImage::ImageRgba8(b) => (4, RawPixels::U8(b.into_raw())),
        image::DynamicImage::ImageLuma16(b) => (1, RawPixels::U16(b.into_raw())),
        image::DynamicImage::ImageLumaA16(b) => (2, RawPixels::U16(b.into_raw())),
        image::DynamicImage::ImageRgb16(b) => (3, RawPixels::U16(b.into_raw())),
        image::DynamicImage::ImageRgba16(b) => (4, RawPixels::U16(b.into_raw())),
        other => {
            return Err(ImageIoError::Unsupported {
                path: PathBuf::from("<memory>"),
                format: other.color(),
            });
        }
    };
    Ok(RawImage {
        width,
        height,
        components,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_is_read_as_it_is_and_pictures_through_srgb() {
        use image::ImageEncoder;
        // More than white, and what a screen's white is not: kept.
        let light: Vec<f32> = vec![0.5, 1.0, 1.5, 300.0, 200.0, 250.0];
        let mut exr = std::io::Cursor::new(Vec::new());
        image::codecs::openexr::OpenExrEncoder::new(&mut exr)
            .write_image(
                &light
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect::<Vec<u8>>(),
                2,
                1,
                image::ExtendedColorType::Rgb32F,
            )
            .expect("exr");
        let pixels = [
            image::Rgb([0.5, 1.0, 1.5]),
            image::Rgb([300.0, 200.0, 250.0]),
        ];
        let mut hdr = Vec::new();
        image::codecs::hdr::HdrEncoder::new(&mut hdr)
            .encode(&pixels, 2, 1)
            .expect("hdr");
        for (bytes, close) in [(exr.into_inner(), 1e-6), (hdr, 0.02)] {
            let read = decode_light(&bytes).expect("reads");
            assert_eq!((read.width, read.height), (2, 1));
            for (a, b) in read.data.iter().flatten().zip(&light) {
                assert!((a / b - 1.0).abs() <= close, "{a} {b}");
            }
        }
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_raw(1, 1, vec![255, 188, 0])
            .expect("size")
            .write_to(&mut png, image::ImageFormat::Png)
            .expect("png");
        let read = decode_light(png.get_ref()).expect("reads").data[0];
        assert!((read[0] - 1.0).abs() < 1e-5 && (read[1] - 0.503).abs() < 0.003);
        assert!(decode_light(b"nothing").is_err());
    }

    #[test]
    fn u16_writes_match_float_writes() {
        let dir = tempfile::tempdir().expect("dir");
        let ints: Vec<u16> = (0..4 * 3 * 5).map(|i| (i * 1093 % 65536) as u16).collect();
        let floats: Vec<f32> = ints.iter().map(|&v| f32::from(v) / 65535.0).collect();
        for (depth, format, ext) in [
            (BitDepth::Sixteen, FileFormat::Png, "png"),
            (BitDepth::Eight, FileFormat::Png, "png"),
            (BitDepth::Sixteen, FileFormat::Tiff, "tif"),
            (BitDepth::Eight, FileFormat::Tga, "tga"),
        ] {
            let (a, b) = (
                dir.path().join(format!("f{depth:?}.{ext}")),
                dir.path().join(format!("i{depth:?}.{ext}")),
            );
            let image = Image {
                width: 4,
                height: 5,
                layout: Layout::Rgb,
                data: floats.clone(),
            };
            write_image(&a, &image, depth, format).expect("float");
            write_image_u16(&b, 4, 5, Layout::Rgb, ints.clone(), depth, format).expect("u16");
            assert_eq!(
                std::fs::read(&a).expect("a"),
                std::fs::read(&b).expect("b"),
                "{depth:?} {ext}"
            );
        }
        assert!(
            write_image_u16(
                &dir.path().join("x.png"),
                4,
                5,
                Layout::Rgb,
                vec![0; 3],
                BitDepth::Eight,
                FileFormat::Png
            )
            .is_err()
        );
    }

    #[test]
    fn exr_files_hold_linear_colours_and_plain_values() {
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("a.exr");
        let (w, h) = (37u32, 41u32);
        let data: Vec<u16> = (0..w * h * 4).map(|i| (i * 7919 % 65536) as u16).collect();
        let one = |v: u16| f32::from(v) / 65535.0;
        for (depth, off) in [(BitDepth::Eight, 1e-3), (BitDepth::Sixteen, 1e-6)] {
            let color = [true, true, false, false];
            let format = FileFormat::Exr(color);
            write_image_u16(&path, w, h, Layout::Rgba, data.clone(), depth, format).expect("rgba");
            let read = image::open(&path).expect("opens").into_rgba32f();
            assert_eq!(read.dimensions(), (w, h));
            for (px, want) in read.pixels().zip(data.chunks(4)) {
                for k in 0..4 {
                    let v = one(want[k]);
                    let v = if color[k] {
                        cadmium_material::color::srgb_to_linear(v)
                    } else {
                        v
                    };
                    assert!((px.0[k] - v).abs() < off, "{} is not {v}", px.0[k]);
                }
            }
            // Grey, which `image` cannot read.
            let gray = data[..(w * h) as usize].to_vec();
            let format = FileFormat::Exr([false; 4]);
            write_image_u16(&path, w, h, Layout::Gray, gray.clone(), depth, format).expect("grey");
            let bytes = std::fs::read(&path).expect("written");
            let read = load_memory(&bytes).expect("grey is read").into_rgb32f();
            for (px, want) in read.pixels().zip(&gray) {
                assert!(px.0.iter().all(|v| (v - one(*want)).abs() < off));
            }
        }
    }

    #[test]
    fn floating_point_pictures_become_what_they_are_used_for() {
        let write = |values: [f32; 6]| {
            let mut out = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgb32F(
                image::Rgb32FImage::from_raw(2, 1, values.to_vec()).expect("size"),
            )
            .write_to(&mut out, image::ImageFormat::OpenExr)
            .expect("writes");
            out.into_inner()
        };
        let read = |bytes: &[u8], meaning: Meaning| {
            let png = flattened(bytes, meaning, ColorSpace::Srgb)
                .expect("reads")
                .expect("a new file");
            match decode_png_raw(&png).expect("a PNG").pixels {
                RawPixels::U16(v) => v
                    .iter()
                    .map(|v| f32::from(*v) / 65535.0)
                    .collect::<Vec<_>>(),
                other => panic!("{other:?}"),
            }
        };
        let near = |a: Vec<f32>, b: [f32; 6]| {
            assert!(
                a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3),
                "{a:?} is not {b:?}"
            );
        };
        // Middle grey is 0.5 on a screen; what shines is as bright as white.
        let light = write([0.214, 0.0, 1.0, 5.0, -1.0, 0.0]);
        near(read(&light, Meaning::Color), [0.5, 0.0, 1.0, 1.0, 0.0, 0.0]);
        near(
            read(&light, Meaning::Value),
            [0.214, 0.0, 1.0, 1.0, 0.0, 0.0],
        );
        let normals = write([0.0, 0.0, 1.0, -1.0, 0.0, 0.0]);
        near(
            read(&normals, Meaning::Normal),
            [0.5, 0.5, 1.0, 0.0, 0.5, 0.5],
        );
        let normals = write([0.5, 0.5, 1.0, 0.0, 0.5, 0.5]);
        near(
            read(&normals, Meaning::Normal),
            [0.5, 0.5, 1.0, 0.0, 0.5, 0.5],
        );
        // Other files are used as they are.
        let png = encode_png_raw(&RawImage {
            width: 1,
            height: 1,
            components: 1,
            pixels: RawPixels::U8(vec![7]),
        });
        assert!(
            flattened(&png.expect("png"), Meaning::Color, ColorSpace::Srgb)
                .expect("reads")
                .is_none()
        );
    }

    #[test]
    fn images_written_in_bands_are_the_images_written_whole() {
        let dir = tempfile::tempdir().expect("dir");
        // Wider than a TGA packet, with runs (some longer than a packet), single pixels and
        // rows that are all one value: what run-length encoding has to get right.
        let (w, h) = (300u32, 23u32);
        for layout in [Layout::Gray, Layout::Rgb, Layout::Rgba] {
            let comps = layout.components();
            let data: Vec<u16> = (0..(w * h) as usize)
                .flat_map(|i| {
                    let (x, y) = (i as u32 % w, i as u32 / w);
                    let v = match y % 4 {
                        0 => 40_000,
                        1 => (x / 150) * 30_000,
                        2 => x * 211 % 65_536,
                        _ => (x / 3) * 997 % 65_536,
                    } as u16;
                    (0..comps).map(move |k| v.wrapping_add(k as u16 * 9_001))
                })
                .collect();
            for (depth, format, ext) in [
                (BitDepth::Sixteen, FileFormat::Png, "png"),
                (BitDepth::Eight, FileFormat::Png, "png"),
                (BitDepth::Sixteen, FileFormat::Tiff, "tif"),
                (BitDepth::Eight, FileFormat::Tiff, "tif"),
                (BitDepth::Eight, FileFormat::Tga, "tga"),
                (BitDepth::Eight, FileFormat::Jpeg(90), "jpg"),
                (BitDepth::Eight, FileFormat::Exr([true; 4]), "exr"),
                (BitDepth::Sixteen, FileFormat::Exr([false; 4]), "exr"),
            ] {
                // (`image` reads neither, and a JPEG cannot hold the other.)
                let gray = matches!(format, FileFormat::Exr(_)) && layout == Layout::Gray;
                if gray || matches!(format, FileFormat::Jpeg(_)) && layout == Layout::Rgba {
                    continue;
                }
                let whole = dir.path().join(format!("whole.{ext}"));
                let banded = dir.path().join(format!("banded.{ext}"));
                write_image_u16(&whole, w, h, layout, data.clone(), depth, format).expect("whole");
                // Bands of one row, then three, then five... of whatever is left.
                let (mut row, mut rows) = (0usize, 1usize);
                let stride = w as usize * comps;
                write_image_bands(&banded, w, h, layout, depth, format, &mut |band| {
                    let end = (row + rows).min(h as usize);
                    band.extend_from_slice(&data[row * stride..end * stride]);
                    row = end;
                    rows += 2;
                })
                .expect("banded");
                let pixels = |p: &Path| {
                    let image = image::open(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
                    (
                        image.color(),
                        image.width(),
                        image.height(),
                        image.into_bytes(),
                    )
                };
                assert!(
                    pixels(&whole) == pixels(&banded),
                    "{layout:?} {depth:?} {ext}: the pixels differ"
                );
                assert!(!dir.path().join(format!("banded.{ext}.tmp")).exists());
                // The same encoders with the same settings: a file of about the same size
                // (a TGA's runs end with their rows here, so it may be a little larger).
                let size = |p: &Path| std::fs::metadata(p).expect("written").len();
                assert!(
                    size(&banded) <= size(&whole) * 5 / 4 + 256,
                    "{layout:?} {depth:?} {ext}: {} bytes in bands, {} whole",
                    size(&banded),
                    size(&whole)
                );
            }
        }
        // Rows that do not come, half a row, and more rows than the image has: errors, and no
        // file (nor a temporary one) is left.
        let path = dir.path().join("short.png");
        for band in [vec![], vec![0u16; 5], vec![0u16; 4 * 3]] {
            let mut calls = 0;
            let e = write_image_bands(
                &path,
                4,
                2,
                Layout::Gray,
                BitDepth::Eight,
                FileFormat::Png,
                &mut |out| {
                    calls += 1;
                    assert!(calls < 4, "asked again after an error");
                    out.extend_from_slice(&band);
                },
            );
            assert!(matches!(e, Err(ImageIoError::SizeMismatch { .. })), "{e:?}");
            assert!(!path.exists() && !dir.path().join("short.png.tmp").exists());
        }
        // A TGA cannot be wider than its header can say.
        let e = write_image_bands(
            &dir.path().join("wide.tga"),
            70_000,
            1,
            Layout::Gray,
            BitDepth::Eight,
            FileFormat::Tga,
            &mut |out| out.resize(70_000, 0),
        );
        assert!(matches!(e, Err(ImageIoError::Encode { .. })), "{e:?}");
    }

    #[test]
    fn tga_rows_are_run_length_encoded() {
        let encode = |row: &[u8], bpp: usize| {
            let mut out = Vec::new();
            tga_rle_row(row, bpp, &mut out);
            out
        };
        // A run, single pixels, a run at the end.
        assert_eq!(
            encode(&[7, 7, 7, 1, 2, 3, 3], 1),
            [0x82, 7, 0x01, 1, 2, 0x81, 3]
        );
        // One pixel; two different ones; pixels of three bytes.
        assert_eq!(encode(&[9], 1), [0x00, 9]);
        assert_eq!(encode(&[1, 2], 1), [0x01, 1, 2]);
        assert_eq!(
            encode(&[1, 2, 3, 1, 2, 3, 4, 5, 6], 3),
            [0x81, 1, 2, 3, 0x00, 4, 5, 6]
        );
        // A run longer than a packet holds, and as many different pixels.
        assert_eq!(encode(&[5; 130], 1), [0xFF, 5, 0x81, 5]);
        let ramp: Vec<u8> = (0..130).map(|i| i as u8).collect();
        let packets = encode(&ramp, 1);
        assert_eq!((packets[0], packets[129], packets.len()), (127, 1, 132));
    }

    #[test]
    fn raw_png_round_trips_exactly() {
        for c in 1..=4u8 {
            let n = 5 * 3 * c as usize;
            let wide = RawImage {
                width: 5,
                height: 3,
                components: c,
                pixels: RawPixels::U16((0..n).map(|i| (i * 4099 % 65536) as u16).collect()),
            };
            let back = decode_png_raw(&encode_png_raw(&wide).expect("encode")).expect("decode");
            assert_eq!(back, wide);
            let narrow = RawImage {
                pixels: RawPixels::U8((0..n).map(|i| (i * 37 % 256) as u8).collect()),
                ..wide.clone()
            };
            let back = decode_png_raw(&encode_png_raw(&narrow).expect("encode")).expect("decode");
            assert_eq!(back, narrow);
        }
        let bad = RawImage {
            width: 2,
            height: 2,
            components: 3,
            pixels: RawPixels::U8(vec![0; 5]),
        };
        assert!(encode_png_raw(&bad).is_err());
    }

    #[test]
    fn round_trip_all_layouts_and_depths() {
        let dir = tempfile::tempdir().expect("tempdir");
        for layout in [Layout::Gray, Layout::Rgb, Layout::Rgba] {
            for (depth, step) in [(BitDepth::Eight, 255.0), (BitDepth::Sixteen, 65535.0)] {
                let n = 3 * 2 * layout.components();
                let data: Vec<f32> = (0..n)
                    .map(|i| ((i * 37) % 256) as f32 / 255.0)
                    .map(|v| (v * step).round() / step)
                    .collect();
                let img = Image {
                    width: 3,
                    height: 2,
                    layout,
                    data,
                };
                let path = dir.path().join(format!("{layout:?}{depth:?}.png"));
                write_png(&path, &img, depth).expect("write");
                let back = read_png(&path).expect("read");
                assert_eq!(back.layout, layout);
                for (a, b) in img.data.iter().zip(&back.data) {
                    assert!((a - b).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn size_mismatch_is_an_error() {
        let img = Image {
            width: 4,
            height: 4,
            layout: Layout::Rgb,
            data: vec![0.0; 5],
        };
        assert!(matches!(
            write_png(Path::new("unused.png"), &img, BitDepth::Eight),
            Err(ImageIoError::SizeMismatch { .. })
        ));
    }

    #[test]
    fn alpha_decoding_prefers_transparency_then_luminance() {
        let encode = |img: image::DynamicImage| {
            let mut bytes = Vec::new();
            img.write_to(
                &mut std::io::Cursor::new(&mut bytes),
                image::ImageFormat::Png,
            )
            .expect("encode");
            bytes
        };
        let gray = image::GrayImage::from_raw(2, 1, vec![10, 200]).expect("gray");
        let (w, h, a) =
            decode_alpha(&encode(image::DynamicImage::ImageLuma8(gray))).expect("decode");
        assert_eq!((w, h, a), (2, 1, vec![10, 200]));
        let rgba =
            image::RgbaImage::from_raw(2, 1, vec![255, 255, 255, 0, 0, 0, 0, 128]).expect("rgba");
        let (_, _, a) =
            decode_alpha(&encode(image::DynamicImage::ImageRgba8(rgba))).expect("decode");
        assert_eq!(a, vec![0, 128], "transparency wins over colour");
        assert!(decode_alpha(b"not an image").is_err());
        // An alpha larger than a stamp is ever drawn is scaled down, keeping its shape; one
        // at the limit is kept as it is.
        let wide = image::GrayImage::from_fn(MAX_ALPHA_SIDE * 2, MAX_ALPHA_SIDE / 2, |x, _| {
            image::Luma([if x < MAX_ALPHA_SIDE { 0 } else { 255 }])
        });
        let (w, h, data) =
            decode_alpha(&encode(image::DynamicImage::ImageLuma8(wide))).expect("decode");
        assert_eq!((w, h), (MAX_ALPHA_SIDE, MAX_ALPHA_SIDE / 4));
        assert_eq!((data[0], data[(w - 1) as usize]), (0, 255));
        let exact = image::GrayImage::from_pixel(MAX_ALPHA_SIDE, 3, image::Luma([7]));
        let (w, h, data) =
            decode_alpha(&encode(image::DynamicImage::ImageLuma8(exact))).expect("decode");
        assert_eq!((w, h), (MAX_ALPHA_SIDE, 3));
        assert!(data.iter().all(|&v| v == 7));
    }

    #[test]
    fn rgba_decoding_keeps_colour_and_alpha_and_bounds_size() {
        let encode = |img: image::DynamicImage| {
            let mut bytes = Vec::new();
            img.write_to(
                &mut std::io::Cursor::new(&mut bytes),
                image::ImageFormat::Png,
            )
            .expect("encode");
            bytes
        };
        let rgba =
            image::RgbaImage::from_raw(2, 1, vec![255, 10, 20, 0, 1, 2, 3, 128]).expect("rgba");
        let (w, h, px) =
            decode_rgba8(&encode(image::DynamicImage::ImageRgba8(rgba))).expect("decode");
        assert_eq!((w, h), (2, 1));
        assert_eq!(px, vec![255, 10, 20, 0, 1, 2, 3, 128]);
        let gray = image::GrayImage::from_raw(1, 1, vec![77]).expect("gray");
        let (_, _, px) =
            decode_rgba8(&encode(image::DynamicImage::ImageLuma8(gray))).expect("decode");
        assert_eq!(px, vec![77, 77, 77, 255], "grey expands to opaque RGB");
        let big = image::GrayImage::new(MAX_IMAGE_SIDE * 2, 4);
        let (w, h, _) =
            decode_rgba8(&encode(image::DynamicImage::ImageLuma8(big))).expect("decode");
        assert_eq!((w, h), (MAX_IMAGE_SIDE, 2));
        assert!(decode_rgba8(b"not an image").is_err());
    }

    /// Every format the import dialogs offer decodes (the codecs are compiled in).
    #[test]
    fn offered_formats_decode() {
        let rgb = image::RgbImage::from_raw(
            2,
            2,
            vec![200, 10, 10, 10, 200, 10, 10, 10, 200, 90, 90, 90],
        )
        .expect("rgb");
        for format in [
            image::ImageFormat::Png,
            image::ImageFormat::Jpeg,
            image::ImageFormat::Bmp,
            image::ImageFormat::Tga,
            image::ImageFormat::Tiff,
        ] {
            let mut bytes = Vec::new();
            image::DynamicImage::ImageRgb8(rgb.clone())
                .write_to(&mut std::io::Cursor::new(&mut bytes), format)
                .unwrap_or_else(|e| panic!("{format:?} encode: {e}"));
            let (w, h, px) =
                decode_rgba8(&bytes).unwrap_or_else(|e| panic!("{format:?} decode: {e}"));
            assert_eq!((w, h), (2, 2), "{format:?}");
            assert_eq!(px.len(), 16);
            decode_alpha(&bytes).unwrap_or_else(|e| panic!("{format:?} alpha: {e}"));
        }
    }
}
