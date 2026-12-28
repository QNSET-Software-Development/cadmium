//! Project resources: files embedded in the project (imported brush alphas, projection and
//! stencil images, the pictures of fills and masks), identified by a hash of their bytes so strokes can reference them stably.

use cadmium_material::space::ColorSpace;
use cadmium_painting::ResourceId;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceKind {
    /// A grayscale (or alpha-channel) image used as a brush stamp.
    BrushAlpha,
    /// An image projected onto the surface, used as a stencil or laid over a fill or a mask.
    Image,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Resource {
    /// `ResourceId::of(&data)`.
    pub id: ResourceId,
    /// Display name (usually the imported file's stem).
    pub name: String,
    pub kind: ResourceKind,
    /// The original file bytes, base64-encoded in the project file.
    #[serde(with = "base64_bytes")]
    pub data: Vec<u8>,
    /// The file it was read from, to see whether that changed and to read it again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<FileSource>,
}

/// Where a resource was read from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileSource {
    pub path: std::path::PathBuf,
    /// Of the file's bytes when it was read. (Files with floating-point numbers are not kept as
    /// they are, so this may not be the resource's own identifier.)
    pub hash: ResourceId,
    /// What a file with floating-point numbers was read as.
    #[serde(default, skip_serializing_if = "ReadAs::is_color")]
    pub read_as: ReadAs,
    /// The space its colours are in: they were made sRGB's when it was read.
    #[serde(default, skip_serializing_if = "is_srgb")]
    pub space: ColorSpace,
}

fn is_srgb(space: &ColorSpace) -> bool {
    *space == ColorSpace::Srgb
}

/// What the numbers of a picture are for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadAs {
    #[default]
    Color,
    Value,
    Normal,
}

impl ReadAs {
    fn is_color(&self) -> bool {
        *self == ReadAs::Color
    }
}

impl Resource {
    pub fn new(name: &str, kind: ResourceKind, data: Vec<u8>) -> Resource {
        Resource {
            id: ResourceId::of(&data),
            name: name.to_owned(),
            kind,
            data,
            source: None,
        }
    }
}

/// Standard base64 (RFC 4648, with padding) for embedding bytes in JSON.
pub mod base64_bytes {
    use serde::{Deserialize, Deserializer, Serializer};

    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    pub fn encode(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
        for chunk in bytes.chunks(3) {
            let b = [
                chunk[0],
                chunk.get(1).copied().unwrap_or(0),
                chunk.get(2).copied().unwrap_or(0),
            ];
            let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
            for k in 0..4 {
                if k <= chunk.len() {
                    out.push(ALPHABET[(n >> (18 - 6 * k) & 63) as usize] as char);
                } else {
                    out.push('=');
                }
            }
        }
        out
    }

    pub fn decode(text: &str) -> Result<Vec<u8>, String> {
        const INVALID: u8 = 0xff;
        const TABLE: [u8; 256] = {
            let mut t = [INVALID; 256];
            let mut i = 0;
            while i < 64 {
                t[ALPHABET[i] as usize] = i as u8;
                i += 1;
            }
            t
        };
        let text = text.trim_end_matches('=');
        let value = |c: u8| -> Result<u32, String> {
            match TABLE[c as usize] {
                INVALID => Err(format!("invalid base64 character {:?}", c as char)),
                v => Ok(v as u32),
            }
        };
        let mut out = Vec::with_capacity(text.len() * 3 / 4);
        for chunk in text.as_bytes().chunks(4) {
            if chunk.len() == 1 {
                return Err("truncated base64".into());
            }
            let mut n = 0u32;
            for (k, &c) in chunk.iter().enumerate() {
                n |= value(c)? << (18 - 6 * k);
            }
            out.push((n >> 16) as u8);
            if chunk.len() > 2 {
                out.push((n >> 8) as u8);
            }
            if chunk.len() > 3 {
                out.push(n as u8);
            }
        }
        Ok(out)
    }

    pub fn serialize<S: Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        let text = String::deserialize(d)?;
        decode(&text).map_err(serde::de::Error::custom)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn round_trips_all_lengths() {
            let data: Vec<u8> = (0..=255u8).collect();
            for n in 0..40 {
                let bytes = &data[..n];
                assert_eq!(decode(&encode(bytes)).expect("decode"), bytes);
            }
            assert_eq!(encode(b"Man"), "TWFu");
            assert_eq!(encode(b"Ma"), "TWE=");
            assert!(decode("TW!u").is_err());
        }
    }
}
