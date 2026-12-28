//! Baking again only what differs from the bake there is.
//!
//! Every map remembers what it was made from ([`MadeFrom`]): the settings it depends on, the
//! meshes, and the skew map. A bake makes the maps for which that is not what it is now, and keeps
//! the others. Where only the skew map was painted since, a map is made again just at the texels
//! whose rays it turns another way.

use crate::projection::texel_samples;
use crate::{BakeInput, BakedMaps};
use cadmium_document::{BakeMaps, BakeSettings, MadeFrom, MeshMapKind};

/// What a bake has to make for every map to be as its settings, meshes and skew map say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    /// Maps to make everywhere.
    pub whole: BakeMaps,
    /// Maps to make where the skew map changed.
    pub part: BakeMaps,
    /// The world-space normals are made for the curvature, which reads them, and not kept: the
    /// settings leave that map out.
    borrowed: bool,
    /// Curvature is made with the maps of `part`, but not because of the skew map.
    late: bool,
    sources: u64,
    skew: u64,
}

impl Plan {
    /// What of `settings.maps` has to be made, where `previous` is the bake there is. `sources`
    /// identifies the meshes, `skew` the skew map with its settings (0: none). `everything` makes
    /// all of them again.
    pub fn new(
        settings: &BakeSettings,
        previous: Option<&BakedMaps>,
        sources: u64,
        skew: u64,
        everything: bool,
    ) -> Plan {
        #[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy)]
        enum Need {
            Nothing,
            Part,
            Whole,
        }
        let need = |kind: MeshMapKind| {
            let Some(previous) = previous.filter(|_| !everything) else {
                return Need::Whole;
            };
            let made = previous.made_from(kind);
            if made.settings != settings.fingerprint(kind) || made.sources != sources {
                Need::Whole
            } else if made.skew == skew {
                Need::Nothing
            } else if made.skew == previous.skew {
                Need::Part
            } else {
                Need::Whole
            }
        };
        let mut plan = Plan {
            whole: BakeMaps::NONE,
            part: BakeMaps::NONE,
            borrowed: false,
            late: false,
            sources,
            skew,
        };
        let mut put = |kind: MeshMapKind, need: Need| match need {
            Need::Nothing => {}
            Need::Part => *plan.part.get_mut(kind) = true,
            Need::Whole => *plan.whole.get_mut(kind) = true,
        };
        for kind in MeshMapKind::ALL {
            if settings.maps.get(kind) && kind != MeshMapKind::Curvature {
                put(kind, need(kind));
            }
        }
        let curvature = need(MeshMapKind::Curvature);
        if settings.maps.curvature && curvature != Need::Nothing {
            // It is made of the high poly's normals, and so with them (it is always made
            // everywhere: it looks at what is around a texel).
            let normals = if settings.has_high_poly() {
                need(MeshMapKind::WorldNormal)
            } else {
                Need::Nothing
            };
            let with = match normals {
                Need::Nothing => curvature,
                n => n,
            };
            put(MeshMapKind::Curvature, with);
            if normals != Need::Nothing && !settings.maps.world_normal {
                put(MeshMapKind::WorldNormal, normals);
                plan.borrowed = true;
            }
            plan.late = curvature == Need::Whole && with == Need::Part;
        }
        plan
    }

    /// Whether the bake there is stays as it is.
    pub fn is_empty(&self) -> bool {
        self.whole == BakeMaps::NONE && self.part == BakeMaps::NONE
    }

    /// Whether the high poly has to be read.
    pub fn projects(&self) -> bool {
        [self.whole, self.part].iter().any(|m| m.needs_projection())
    }

    /// The maps that are made again.
    pub fn maps(&self) -> Vec<MeshMapKind> {
        MeshMapKind::ALL
            .into_iter()
            .filter(|k| self.whole.get(*k) || self.part.get(*k))
            .filter(|k| !(self.borrowed && *k == MeshMapKind::WorldNormal))
            .collect()
    }
}

/// Bakes what `plan` says with `bake` (on the CPU or the GPU), the rest being kept from
/// `input.previous`.
pub fn bake_changes<E>(
    input: &BakeInput,
    plan: &Plan,
    mut bake: impl FnMut(&BakeInput) -> Result<BakedMaps, E>,
) -> Result<BakedMaps, E> {
    let before = input.previous;
    let weight = |t: usize| {
        input
            .skew
            .and_then(|s| s.weights.get(t).copied())
            .map_or(0, crate::maps::unorm16)
    };
    let turned_before = |t: usize| {
        before
            .and_then(|b| b.turned.get(t).copied())
            .unwrap_or_default()
    };
    let count = input.attrs.texel_count();
    // (The rays of a texel that is turned as it was go where they went.)
    let changed: Vec<bool> = if plan.part == BakeMaps::NONE {
        Vec::new()
    } else {
        (0..count)
            .map(|t| input.bakes_texel(t) && weight(t) != turned_before(t))
            .collect()
    };
    let mut out: Option<BakedMaps> = None;
    for (maps, texels) in [
        (plan.whole, input.texels),
        (plan.part, Some(changed.as_slice())),
    ] {
        if maps == BakeMaps::NONE {
            continue;
        }
        let settings = BakeSettings {
            maps,
            ..input.settings.clone()
        };
        let made = bake(&BakeInput {
            settings: &settings,
            previous: out.as_ref().or(before),
            texels,
            ..*input
        })?;
        out = Some(made);
    }
    let mut out = out.unwrap_or_else(|| {
        let settings = BakeSettings {
            maps: BakeMaps::NONE,
            ..input.settings.clone()
        };
        crate::begin(&BakeInput {
            settings: &settings,
            ..*input
        })
    });
    out.settings = input.settings.clone();
    if plan.borrowed {
        match before {
            Some(b) => out.copy_map(MeshMapKind::WorldNormal, b),
            None => {
                out.world_normal = (0..count).map(|t| input.attrs.normal_bits(t)).collect();
            }
        }
    }

    // What each map is made from now.
    out.made = MeshMapKind::ALL
        .into_iter()
        .map(|k| (k, before.map_or_else(MadeFrom::default, |b| b.made_from(k))))
        .collect();
    let some = input.objects.is_some();
    // (Some objects of a map that was made from something else: it stays that for the others.)
    let skew = match some {
        false => plan.skew,
        true => mixed(before.map_or(0, |b| b.skew), plan.skew, input.objects),
    };
    let now = |kind, skew| MadeFrom {
        settings: input.settings.fingerprint(kind),
        sources: plan.sources,
        skew,
    };
    for kind in plan.maps() {
        let part = plan.part.get(kind) && !(plan.late && kind == MeshMapKind::Curvature);
        if part || !some {
            out.made.insert(kind, now(kind, skew));
        }
    }
    if !some || plan.part != BakeMaps::NONE {
        out.skew = skew;
        out.turned = if some {
            let samples = texel_samples(input.surface, input.map);
            (0..count)
                .map(|t| {
                    if input.bakes_triangle(samples[t].0) {
                        weight(t)
                    } else {
                        turned_before(t)
                    }
                })
                .collect()
        } else if input.skew.is_some() {
            (0..count).map(weight).collect()
        } else {
            Vec::new()
        };
        if out.turned.iter().all(|w| *w == 0) {
            out.turned = Vec::new();
        }
    } else {
        out.skew = before.map_or(0, |b| b.skew);
        out.turned = before.map_or_else(Vec::new, |b| b.turned.clone());
    }
    Ok(out)
}

/// What identifies a skew map that is `now` on the `objects` and `before` elsewhere.
fn mixed(before: u64, now: u64, objects: Option<&[bool]>) -> u64 {
    let mut bytes = Vec::new();
    bytes.extend(before.to_le_bytes());
    bytes.extend(now.to_le_bytes());
    bytes.extend(objects.unwrap_or_default().iter().map(|o| u8::from(*o)));
    cadmium_document::ResourceId::of(&bytes).0.max(1)
}
