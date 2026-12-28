//! Baked mesh maps in memory and their lossless encoding in the project.
//!
//! Vector maps are compact so 4K bakes stay affordable: unit normals are octahedral-encoded in
//! 16 bits per component (packed in a `u32`; [`oct_decode16`] is mirrored by the GPU
//! compositor), positions are 16-bit fractions of the bounding box, ID colours are 8-bit sRGB.

use crate::SurfaceAttributes;
use cadmium_document::{BakeSettings, MadeFrom, MeshMapKind, StoredBake, StoredImage, StoredMap};
use cadmium_image_io::{RawImage, RawPixels, decode_png_raw, encode_png_raw};
use glam::Vec3;
use std::collections::BTreeMap;

/// Baked mesh maps, one value per texel. Scalar maps are 16-bit unorm (the precision they are
/// saved with), read through [`BakedMaps::ao_at`] and its siblings.
#[derive(Debug, Clone, PartialEq)]
pub struct BakedMaps {
    pub width: u32,
    pub height: u32,
    /// 1 = unoccluded.
    pub ao: Vec<u16>,
    /// 0.5 = flat, above = convex, below = concave.
    pub curvature: Vec<u16>,
    /// 1 = thick (or open behind), 0 = thin.
    pub thickness: Vec<u16>,
    /// Tangent-space normal (MikkTSpace, OpenGL convention), [`oct_encode16`].
    pub normal: Vec<u32>,
    /// World-space normal, [`oct_encode16`].
    pub world_normal: Vec<u32>,
    /// World position as 16-bit fractions of `bounds`.
    pub position: Vec<[u16; 3]>,
    /// 0.5 = on the paint mesh; 0 and 1 = the rear and frontal distances.
    pub heights: Vec<u16>,
    /// sRGB-encoded ID colour (alpha 255 where baked).
    pub id: Vec<[u8; 4]>,
    /// 1 = the high poly is there, 0 = missed.
    pub opacity: Vec<u16>,
    /// Tangent-space bent normal (like `normal`), [`oct_encode16`].
    pub bent_normal: Vec<u32>,
    /// The bounding box `position` is normalized to.
    pub bounds: (Vec3, Vec3),
    /// The settings these maps were baked with.
    pub settings: BakeSettings,
    /// What identifies the skew map they were baked with ([`crate::Skew::fingerprint`]; 0:
    /// none).
    pub skew: u64,
    /// How far that skew map turned each texel's rays; empty when it turned none.
    pub turned: Vec<u16>,
    /// What each map was made from (see [`crate::again`]).
    pub made: BTreeMap<MeshMapKind, MadeFrom>,
}

/// Octahedral encoding of a unit vector in two 16-bit components (`x | y << 16`), each
/// `32767 + round(32767 v)` so that 0 (and so the flat normal) is exact.
pub fn oct_encode16(n: Vec3) -> u32 {
    let n = n / (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-20);
    let sign = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
    let (x, y) = if n.z < 0.0 {
        ((1.0 - n.y.abs()) * sign(n.x), (1.0 - n.x.abs()) * sign(n.y))
    } else {
        (n.x, n.y)
    };
    let q = |v: f32| ((v.clamp(-1.0, 1.0) * 32767.0).round() as i32 + 32767) as u32;
    q(x) | (q(y) << 16)
}

/// Inverse of [`oct_encode16`] (same arithmetic as `oct_decode16` in `composite.wgsl`).
pub fn oct_decode16(e: u32) -> Vec3 {
    let x = (((e & 0xffff) as f32 - 32767.0) / 32767.0).clamp(-1.0, 1.0);
    let y = (((e >> 16) as f32 - 32767.0) / 32767.0).clamp(-1.0, 1.0);
    let mut n = Vec3::new(x, y, 1.0 - x.abs() - y.abs());
    let t = (-n.z).max(0.0);
    n.x += if n.x >= 0.0 { -t } else { t };
    n.y += if n.y >= 0.0 { -t } else { t };
    n.normalize()
}

/// A tangent (`w`: which side the bitangent is on) in 16 bits: octahedral, 8 bits and 7, and the
/// side in the last. Good to about a degree, which is what turning a projected normal map into
/// the surface's own directions needs.
pub fn encode_tangent(t: glam::Vec4) -> u16 {
    let e = oct_encode16(t.truncate());
    let q = |v: u32, steps: f32| (v as f32 / 65534.0 * steps).round() as u16;
    q(e & 0xffff, 254.0) | q(e >> 16, 126.0) << 8 | u16::from(t.w < 0.0) << 15
}

/// Inverse of [`encode_tangent`] (same arithmetic as `tangent_at` in `composite.wgsl`).
pub fn decode_tangent(e: u16) -> glam::Vec4 {
    let x = f32::from(e & 0xff) / 127.0 - 1.0;
    let y = f32::from(e >> 8 & 0x7f) / 63.0 - 1.0;
    let mut n = Vec3::new(x, y, 1.0 - x.abs() - y.abs());
    let t = (-n.z).max(0.0);
    n.x += if n.x >= 0.0 { -t } else { t };
    n.y += if n.y >= 0.0 { -t } else { t };
    n.normalize_or(Vec3::X)
        .extend(if e >> 15 != 0 { -1.0 } else { 1.0 })
}

/// `v` in `[0, 1]` as 16-bit unorm.
pub fn unorm16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0).round() as u16
}

/// Inverse of [`unorm16`].
pub fn unit16(v: u16) -> f32 {
    v as f32 / 65535.0
}

/// Encoded flat tangent-space normal (0, 0, 1).
pub fn flat_normal() -> u32 {
    oct_encode16(Vec3::Z)
}

impl BakedMaps {
    /// Maps that read as "nothing baked": the paint mesh's own normals and positions, flat
    /// tangent normals, mid height, black ID, open AO, flat curvature, thick, opaque, bent
    /// normals along the surface normal.
    pub fn neutral(attrs: &SurfaceAttributes, settings: &BakeSettings) -> BakedMaps {
        let n = attrs.texel_count();
        let bounds = (attrs.bounds_min, attrs.bounds_max);
        BakedMaps {
            width: attrs.width,
            height: attrs.height,
            ao: vec![unorm16(1.0); n],
            curvature: vec![unorm16(0.5); n],
            thickness: vec![unorm16(1.0); n],
            normal: vec![flat_normal(); n],
            world_normal: (0..n).map(|t| attrs.normal_bits(t)).collect(),
            position: (0..n)
                .map(|t| encode_position(attrs.position(t), bounds))
                .collect(),
            heights: vec![unorm16(0.5); n],
            id: vec![[0, 0, 0, 255]; n],
            opacity: vec![unorm16(1.0); n],
            bent_normal: vec![flat_normal(); n],
            bounds,
            settings: settings.clone(),
            skew: 0,
            turned: Vec::new(),
            made: BTreeMap::new(),
        }
    }

    pub fn texel_count(&self) -> usize {
        self.ao.len()
    }

    pub fn normal_at(&self, i: usize) -> Vec3 {
        oct_decode16(self.normal[i])
    }

    pub fn world_normal_at(&self, i: usize) -> Vec3 {
        oct_decode16(self.world_normal[i])
    }

    pub fn position_at(&self, i: usize) -> Vec3 {
        decode_position(self.position[i], self.bounds)
    }

    pub fn ao_at(&self, i: usize) -> f32 {
        unit16(self.ao[i])
    }

    pub fn curvature_at(&self, i: usize) -> f32 {
        unit16(self.curvature[i])
    }

    pub fn thickness_at(&self, i: usize) -> f32 {
        unit16(self.thickness[i])
    }

    pub fn height_at(&self, i: usize) -> f32 {
        unit16(self.heights[i])
    }

    pub fn opacity_at(&self, i: usize) -> f32 {
        unit16(self.opacity[i])
    }

    pub fn bent_normal_at(&self, i: usize) -> Vec3 {
        oct_decode16(self.bent_normal[i])
    }

    /// The sRGB-encoded ID colour in `[0, 1]`.
    pub fn id_at(&self, i: usize) -> Vec3 {
        let [r, g, b, _] = self.id[i];
        Vec3::new(r as f32, g as f32, b as f32) / 255.0
    }

    /// Whether the tangent-space normal map has any detail (is not flat everywhere), so it is
    /// worth blending under the layer stack.
    pub fn has_normal_detail(&self) -> bool {
        let flat = flat_normal();
        self.normal.iter().any(|&n| n != flat)
    }

    /// A map's values for display or export, as `[0, 1]` RGB (normals encoded `n * 0.5 + 0.5`).
    pub fn display(&self, kind: MeshMapKind, i: usize) -> Vec3 {
        match kind {
            MeshMapKind::Normal => self.normal_at(i) * 0.5 + 0.5,
            MeshMapKind::WorldNormal => self.world_normal_at(i) * 0.5 + 0.5,
            MeshMapKind::Position => Vec3::from(self.position[i].map(|v| v as f32 / 65535.0)),
            MeshMapKind::Height => Vec3::splat(self.height_at(i)),
            MeshMapKind::Id => self.id_at(i),
            MeshMapKind::AmbientOcclusion => Vec3::splat(self.ao_at(i)),
            MeshMapKind::Curvature => Vec3::splat(self.curvature_at(i)),
            MeshMapKind::Thickness => Vec3::splat(self.thickness_at(i)),
            MeshMapKind::Opacity => Vec3::splat(self.opacity_at(i)),
            MeshMapKind::BentNormal => self.bent_normal_at(i) * 0.5 + 0.5,
        }
    }

    /// What map `kind` was made from, as far as it is known.
    pub fn made_from(&self, kind: MeshMapKind) -> MadeFrom {
        self.made.get(&kind).copied().unwrap_or_default()
    }

    /// Copies map `kind` from `other` (same resolution).
    pub fn copy_map(&mut self, kind: MeshMapKind, other: &BakedMaps) {
        match kind {
            MeshMapKind::Normal => self.normal.clone_from(&other.normal),
            MeshMapKind::WorldNormal => self.world_normal.clone_from(&other.world_normal),
            MeshMapKind::Position if self.bounds == other.bounds => {
                self.position.clone_from(&other.position);
            }
            MeshMapKind::Position => {
                self.position = (0..other.texel_count())
                    .map(|i| encode_position(other.position_at(i), self.bounds))
                    .collect()
            }
            MeshMapKind::Height => self.heights.clone_from(&other.heights),
            MeshMapKind::Id => self.id.clone_from(&other.id),
            MeshMapKind::AmbientOcclusion => self.ao.clone_from(&other.ao),
            MeshMapKind::Curvature => self.curvature.clone_from(&other.curvature),
            MeshMapKind::Thickness => self.thickness.clone_from(&other.thickness),
            MeshMapKind::Opacity => self.opacity.clone_from(&other.opacity),
            MeshMapKind::BentNormal => self.bent_normal.clone_from(&other.bent_normal),
        }
    }

    /// Losslessly encodes the maps for saving in the project (a reloaded bake equals the fresh
    /// one).
    pub fn store(&self) -> Result<StoredBake, String> {
        self.store_over(None)
    }

    /// Like [`BakedMaps::store`], where the maps that are not listed are as in the bake given: they
    /// are not encoded again.
    pub fn store_over(
        &self,
        before: Option<(&StoredBake, &[MeshMapKind])>,
    ) -> Result<StoredBake, String> {
        let (lo, hi) = self.bounds;
        let bounds = [lo.x, lo.y, lo.z, hi.x, hi.y, hi.z];
        let (w, h) = (self.width, self.height);
        let raw = |components: u8, pixels: RawPixels| {
            encode_png_raw(&RawImage {
                width: w,
                height: h,
                components,
                pixels,
            })
            .map_err(|e| e.to_string())
        };
        let gray = |v: &[u16]| raw(1, RawPixels::U16(v.to_vec()));
        let oct = |v: &[u32]| {
            raw(
                2,
                RawPixels::U16(
                    v.iter()
                        .flat_map(|&e| [(e & 0xffff) as u16, (e >> 16) as u16])
                        .collect(),
                ),
            )
        };
        let mut maps = Vec::new();
        for kind in MeshMapKind::ALL {
            let kept = before
                .filter(|(_, changed)| !changed.contains(&kind))
                .filter(|(b, _)| kind != MeshMapKind::Position || b.bounds == bounds)
                .and_then(|(b, _)| b.maps.iter().find(|m| m.kind == kind));
            if let Some(kept) = kept {
                maps.push(kept.clone());
                continue;
            }
            let png = match kind {
                MeshMapKind::Normal => oct(&self.normal)?,
                MeshMapKind::WorldNormal => oct(&self.world_normal)?,
                MeshMapKind::Position => raw(
                    3,
                    RawPixels::U16(self.position.iter().flatten().copied().collect()),
                )?,
                MeshMapKind::Height => gray(&self.heights)?,
                MeshMapKind::Id => raw(
                    3,
                    RawPixels::U8(self.id.iter().flat_map(|c| [c[0], c[1], c[2]]).collect()),
                )?,
                MeshMapKind::AmbientOcclusion => gray(&self.ao)?,
                MeshMapKind::Curvature => gray(&self.curvature)?,
                MeshMapKind::Thickness => gray(&self.thickness)?,
                MeshMapKind::Opacity => gray(&self.opacity)?,
                MeshMapKind::BentNormal => oct(&self.bent_normal)?,
            };
            maps.push(StoredMap { kind, png });
        }
        let turned = match self.turned.is_empty() {
            true => None,
            false => Some(StoredImage {
                png: gray(&self.turned)?,
            }),
        };
        Ok(StoredBake {
            settings: self.settings.clone(),
            resolution: [w, h],
            bounds,
            maps,
            tile_scales: Default::default(),
            skew: self.skew,
            made: self.made.clone(),
            turned,
        })
    }

    /// Decodes stored maps. Maps missing from the store read as neutral (see
    /// [`BakedMaps::neutral`]).
    pub fn load(stored: &StoredBake, attrs: &SurfaceAttributes) -> Result<BakedMaps, String> {
        let [w, h] = stored.resolution;
        if (w, h) != (attrs.width, attrs.height) {
            return Err(format!(
                "the stored bake is {w}\u{d7}{h} but the Texture Set is {}\u{d7}{}",
                attrs.width, attrs.height
            ));
        }
        let b = stored.bounds;
        let mut out = BakedMaps::neutral(attrs, &stored.settings);
        out.bounds = (Vec3::new(b[0], b[1], b[2]), Vec3::new(b[3], b[4], b[5]));
        out.skew = stored.skew;
        out.made = MeshMapKind::ALL
            .into_iter()
            .map(|k| (k, stored.made_from(k)))
            .collect();
        let n = (w * h) as usize;
        if let Some(turned) = &stored.turned {
            let img = decode_png_raw(&turned.png).map_err(|e| e.to_string())?;
            out.turned = match img.pixels {
                RawPixels::U16(v) if img.components == 1 && v.len() == n => v,
                _ => return Err("the stored skew map is damaged".into()),
            };
        }
        for map in &stored.maps {
            let img = decode_png_raw(&map.png).map_err(|e| e.to_string())?;
            let bad = || format!("stored {} map is damaged", map.kind.label());
            if (img.width, img.height) != (w, h) {
                return Err(bad());
            }
            if map.kind == MeshMapKind::Id {
                let RawPixels::U8(d) = &img.pixels else {
                    return Err(bad());
                };
                if img.components != 3 {
                    return Err(bad());
                }
                out.id = d.chunks_exact(3).map(|p| [p[0], p[1], p[2], 255]).collect();
                continue;
            }
            let RawPixels::U16(wide) = &img.pixels else {
                return Err(bad());
            };
            let c = img.components;
            let scalar = |d: &Vec<u16>| -> Vec<u16> { d.clone() };
            match map.kind {
                MeshMapKind::Normal | MeshMapKind::WorldNormal | MeshMapKind::BentNormal
                    if c == 2 =>
                {
                    let v: Vec<u32> = wide
                        .chunks_exact(2)
                        .map(|p| p[0] as u32 | (p[1] as u32) << 16)
                        .collect();
                    match map.kind {
                        MeshMapKind::Normal => out.normal = v,
                        MeshMapKind::WorldNormal => out.world_normal = v,
                        _ => out.bent_normal = v,
                    }
                }
                MeshMapKind::Position if c == 3 => {
                    out.position = wide.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
                }
                MeshMapKind::Height if c == 1 => out.heights = scalar(wide),
                MeshMapKind::AmbientOcclusion if c == 1 => out.ao = scalar(wide),
                MeshMapKind::Curvature if c == 1 => out.curvature = scalar(wide),
                MeshMapKind::Thickness if c == 1 => out.thickness = scalar(wide),
                MeshMapKind::Opacity if c == 1 => out.opacity = scalar(wide),
                _ => return Err(bad()),
            }
        }
        let lens = [
            out.normal.len(),
            out.world_normal.len(),
            out.position.len(),
            out.heights.len(),
            out.id.len(),
            out.ao.len(),
            out.curvature.len(),
            out.thickness.len(),
            out.opacity.len(),
            out.bent_normal.len(),
        ];
        if lens.iter().any(|&l| l != n) {
            return Err("stored bake is damaged".into());
        }
        Ok(out)
    }
}

pub fn encode_position(p: Vec3, (lo, hi): (Vec3, Vec3)) -> [u16; 3] {
    let extent = (hi - lo).max(Vec3::splat(1e-20));
    ((p - lo) / extent).to_array().map(unorm16)
}

pub fn decode_position(e: [u16; 3], (lo, hi): (Vec3, Vec3)) -> Vec3 {
    lo + Vec3::from(e.map(|v| v as f32 / 65535.0)) * (hi - lo)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn octahedral_normals_round_trip_closely() {
        let mut worst = 0.0f32;
        for i in 0..2000 {
            let a = i as f32 * 2.399_963;
            let z = 1.0 - 2.0 * (i as f32 + 0.5) / 2000.0;
            let r = (1.0 - z * z).sqrt();
            let n = Vec3::new(r * a.cos(), r * a.sin(), z);
            worst = worst.max(oct_decode16(oct_encode16(n)).cross(n).length());
        }
        assert!(worst < 1e-4, "worst angle {worst}");
        assert_eq!(oct_decode16(flat_normal()), Vec3::Z);
    }
}
