//! Settings the user keeps by a name: the light, the effects, how mesh maps are baked. Some come
//! with the application.

use crate::lighting::{Backdrop, LightSettings, MainLight, WireSettings};
use crate::session::{Level, Session};
use cadmium_document::BakeSettings;
use cadmium_renderer::Effects;
use serde::{Deserialize, Serialize};

/// Settings with a name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Preset<T> {
    pub name: String,
    pub settings: T,
}

/// The user's own presets of one kind.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Presets<T> {
    pub own: Vec<Preset<T>>,
    /// The one chosen or saved last: what is changed since can be kept in it.
    #[serde(skip)]
    pub last: Option<String>,
}

impl<T> Default for Presets<T> {
    fn default() -> Self {
        Presets {
            own: Vec::new(),
            last: None,
        }
    }
}

/// The light of the 3D view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LightPreset {
    pub light: LightSettings,
    /// How bright the environment is, and the exposure.
    pub environment: f32,
    pub exposure: f32,
    pub wire: WireSettings,
}

impl Default for LightPreset {
    fn default() -> Self {
        LightPreset {
            light: Default::default(),
            environment: 1.0,
            exposure: 1.0,
            wire: Default::default(),
        }
    }
}

/// What there are presets of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresetKind {
    Light,
    Effects,
    Bake,
}

impl PresetKind {
    pub const ALL: [PresetKind; 3] = [PresetKind::Light, PresetKind::Effects, PresetKind::Bake];

    /// As scripts call it.
    pub fn name(self) -> &'static str {
        match self {
            PresetKind::Light => "light",
            PresetKind::Effects => "effects",
            PresetKind::Bake => "bake",
        }
    }
}

/// What a list of presets shows.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Listed {
    /// Those that come with the application first.
    pub names: Vec<String>,
    pub built_in: usize,
    /// The one everything is set as.
    pub current: Option<usize>,
    /// One of the user's own that was changed since it was chosen.
    pub changed: Option<String>,
}

impl<T: Clone + PartialEq> Presets<T> {
    fn listed(&self, built_in: &[Preset<T>], now: Option<&T>) -> Listed {
        let all = || built_in.iter().chain(&self.own);
        // (Two may be the same: the one chosen last is meant.)
        let last = self.last.as_ref();
        let is = |p: &Preset<T>| Some(&p.settings) == now;
        let current = all()
            .position(|p| is(p) && Some(&p.name) == last)
            .or_else(|| all().position(is));
        let changed = match current {
            Some(_) => None,
            None => last.filter(|n| self.own.iter().any(|p| p.name == **n)),
        };
        Listed {
            names: all().map(|p| p.name.clone()).collect(),
            built_in: built_in.len(),
            current,
            changed: changed.cloned(),
        }
    }

    fn choose(&mut self, built_in: &[Preset<T>], k: usize) -> Option<T> {
        let p = built_in.iter().chain(&self.own).nth(k)?;
        self.last = Some(p.name.clone());
        Some(p.settings.clone())
    }

    /// `name`, or with a number behind it if there is one called that.
    fn free(&self, built_in: &[Preset<T>], name: &str) -> String {
        let taken = |n: &str| {
            let all = built_in.iter().chain(&self.own);
            all.into_iter().any(|p| p.name.eq_ignore_ascii_case(n))
        };
        let name = match name.trim() {
            "" => "Preset",
            n => n,
        };
        if !taken(name) {
            return name.to_owned();
        }
        let numbered = (2..).map(|k| format!("{name} {k}"));
        numbered.into_iter().find(|n| !taken(n)).unwrap_or_default()
    }

    fn save(&mut self, built_in: &[Preset<T>], name: Option<&str>, settings: T) -> String {
        // By the name of one that is there it takes its place.
        if let Some(name) = name
            && let Some(p) = self.own.iter_mut().find(|p| p.name == name)
        {
            p.settings = settings;
            self.last = Some(p.name.clone());
            return p.name.clone();
        }
        let name = self.free(built_in, name.unwrap_or("Preset"));
        self.own.push(Preset {
            name: name.clone(),
            settings,
        });
        self.last = Some(name.clone());
        name
    }

    fn rename(&mut self, built_in: &[Preset<T>], k: usize, name: &str) {
        let Some(k) = k.checked_sub(built_in.len()) else {
            return;
        };
        let Some(old) = self.own.get(k).map(|p| p.name.clone()) else {
            return;
        };
        let name = name.trim();
        if name.is_empty() || name == old {
            return;
        }
        // (Its own name is free for it.)
        self.own[k].name = String::new();
        let new = self.free(built_in, name);
        self.own[k].name = new.clone();
        if self.last.as_ref() == Some(&old) {
            self.last = Some(new);
        }
    }

    fn delete(&mut self, built_in: usize, k: usize) -> Option<String> {
        let k = k.checked_sub(built_in)?;
        (k < self.own.len()).then(|| self.own.remove(k).name)
    }
}

fn lights() -> Vec<Preset<LightPreset>> {
    let named = |name: &str, light: LightSettings| Preset {
        name: name.to_owned(),
        settings: LightPreset {
            light,
            ..Default::default()
        },
    };
    let usual = LightSettings::default;
    vec![
        named("Studio", usual()),
        named(
            "Studio, with shadows",
            LightSettings {
                shadows: true,
                ..usual()
            },
        ),
        named(
            "Low sun",
            LightSettings {
                environment: "Sunset".into(),
                shadows: true,
                shadow_softness: 0.15,
                backdrop: Backdrop::Environment,
                ..usual()
            },
        ),
        named(
            "Raking light",
            LightSettings {
                main: MainLight::Placed,
                strength: 1.6,
                angle: 75.0,
                height: 12.0,
                shadows: true,
                shadow_softness: 0.1,
                ..usual()
            },
        ),
    ]
}

fn effects() -> Vec<Preset<Effects>> {
    let named = |name: &str, change: &dyn Fn(&mut Effects)| {
        let mut effects = Effects::default();
        change(&mut effects);
        Preset {
            name: name.to_owned(),
            settings: effects,
        }
    };
    vec![
        named("None", &|_| {}),
        named("Product shot", &|e| {
            e.on = true;
            e.bloom.on = true;
            e.bloom.strength *= 0.5;
            e.sharpen.on = true;
            e.sharpen.strength *= 0.6;
            e.vignette.on = true;
            e.vignette.strength *= 0.5;
        }),
        named("Film", &|e| {
            e.on = true;
            e.bloom.on = true;
            e.color.on = true;
            e.color.contrast = 1.12;
            e.color.saturation = 0.9;
            e.color.temperature = 0.08;
            e.vignette.on = true;
            e.grain.on = true;
            e.fringe.on = true;
            e.fringe.strength *= 0.5;
        }),
    ]
}

fn bakes() -> Vec<Preset<BakeSettings>> {
    let named = |name: &str, rays: u32, thickness: u32, antialiasing: u32| Preset {
        name: name.to_owned(),
        settings: BakeSettings {
            ao_rays: rays,
            thickness_rays: thickness,
            antialiasing,
            ..Default::default()
        },
    };
    vec![
        named("Draft", 16, 8, 1),
        named("Default", 48, 16, 1),
        named("Fine", 128, 32, 2),
        named("Finest", 256, 64, 4),
    ]
}

/// `b` as a preset keeps it: without the files, which are one model's.
fn without_files(b: &BakeSettings) -> BakeSettings {
    let usual = BakeSettings::default();
    BakeSettings {
        high_poly: Vec::new(),
        cage: None,
        embed_sources: usual.embed_sources,
        imported: Default::default(),
        ..b.clone()
    }
}

impl Session {
    fn light_now(&self) -> LightPreset {
        let s = &self.settings;
        LightPreset {
            light: s.light.clone(),
            environment: s.environment,
            exposure: s.exposure,
            wire: s.wire,
        }
    }

    pub fn presets(&self, kind: PresetKind) -> Listed {
        let s = &self.settings;
        match kind {
            PresetKind::Light => s.light_presets.listed(&lights(), Some(&self.light_now())),
            PresetKind::Effects => s.effect_presets.listed(&effects(), Some(&s.effects)),
            PresetKind::Bake => {
                let now = self.bake_settings().map(|b| without_files(&b));
                s.bake_presets.listed(&bakes(), now.as_ref())
            }
        }
    }

    /// Sets everything as preset `k` of the list says.
    pub fn use_preset(&mut self, kind: PresetKind, k: usize) {
        match kind {
            PresetKind::Light => {
                let Some(p) = self.settings.light_presets.choose(&lights(), k) else {
                    return;
                };
                (self.settings.environment, self.settings.exposure) = (p.environment, p.exposure);
                self.settings.wire = p.wire;
                let there = &p.light.environment;
                let known = self.environments.entries().iter().any(|e| e.id == *there);
                let environment = match known {
                    true => there.clone(),
                    // (An HDRI that was deleted since.)
                    false => self.settings.light.environment.clone(),
                };
                if !known {
                    let text = format!("Environment \u{201c}{there}\u{201d} not found.");
                    self.notify(Level::Warn, text);
                }
                self.settings.light = LightSettings {
                    environment: self.settings.light.environment.clone(),
                    ..p.light
                };
                self.choose_environment(&environment);
            }
            PresetKind::Effects => {
                if let Some(p) = self.settings.effect_presets.choose(&effects(), k) {
                    self.settings.effects = p;
                }
            }
            PresetKind::Bake => {
                let chosen = self.settings.bake_presets.choose(&bakes(), k);
                if let Some(p) = chosen {
                    self.edit_bake(true, |b| {
                        let now = b.clone();
                        *b = BakeSettings {
                            high_poly: now.high_poly,
                            cage: now.cage,
                            embed_sources: now.embed_sources,
                            imported: now.imported,
                            ..p
                        };
                    });
                }
            }
        }
    }

    /// Keeps the settings as they are, under `name` (if there is one of the user's called that it
    /// becomes this) or one of its own. Returns the name.
    pub fn save_preset(&mut self, kind: PresetKind, name: Option<&str>) -> Option<String> {
        Some(match kind {
            PresetKind::Light => {
                let now = self.light_now();
                self.settings.light_presets.save(&lights(), name, now)
            }
            PresetKind::Effects => {
                let now = self.settings.effects;
                self.settings.effect_presets.save(&effects(), name, now)
            }
            PresetKind::Bake => {
                let now = without_files(&self.bake_settings()?);
                self.settings.bake_presets.save(&bakes(), name, now)
            }
        })
    }

    pub fn rename_preset(&mut self, kind: PresetKind, k: usize, name: &str) {
        let s = &mut self.settings;
        match kind {
            PresetKind::Light => s.light_presets.rename(&lights(), k, name),
            PresetKind::Effects => s.effect_presets.rename(&effects(), k, name),
            PresetKind::Bake => s.bake_presets.rename(&bakes(), k, name),
        }
    }

    /// Deletes preset `k` of the list, if it is the user's own.
    pub fn delete_preset(&mut self, kind: PresetKind, k: usize) -> Option<String> {
        let s = &mut self.settings;
        match kind {
            PresetKind::Light => s.light_presets.delete(lights().len(), k),
            PresetKind::Effects => s.effect_presets.delete(effects().len(), k),
            PresetKind::Bake => s.bake_presets.delete(bakes().len(), k),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn session() -> Session {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        s.ws = crate::workspace::Workspace::new_project("fixture:cube", 64).ok();
        s
    }

    #[test]
    fn settings_are_kept_changed_renamed_and_deleted() {
        let mut s = session();
        for kind in PresetKind::ALL {
            let first = s.presets(kind);
            assert_eq!(first.names.len(), first.built_in, "{kind:?}");
            // As things are at first is one of those there are.
            assert!(
                first.current.is_some_and(|k| k < first.built_in),
                "{kind:?}"
            );
            // Each can be chosen, and then is the one.
            for k in 0..first.built_in {
                s.use_preset(kind, k);
                assert_eq!(s.presets(kind).current, Some(k), "{kind:?} {k}");
            }
            assert_eq!(s.save_preset(kind, None).as_deref(), Some("Preset"));
            assert_eq!(s.presets(kind).current, Some(first.built_in), "{kind:?}");
            assert_eq!(s.save_preset(kind, None).as_deref(), Some("Preset 2"));
            s.rename_preset(kind, first.built_in + 1, "  Mine ");
            // (Those that come with the application stay, and no two are called the same.)
            s.rename_preset(kind, 0, "Mine");
            s.rename_preset(kind, first.built_in, "mine");
            let names = s.presets(kind).names;
            assert_eq!(names[0], first.names[0]);
            assert_eq!(names[first.built_in..], ["mine 2", "Mine"]);
            assert_eq!(s.delete_preset(kind, 0), None);
            assert_eq!(
                s.delete_preset(kind, first.built_in).as_deref(),
                Some("mine 2")
            );
        }
        // What is changed since can be kept in the one it was.
        let own = s.presets(PresetKind::Effects).built_in;
        s.use_preset(PresetKind::Effects, own);
        s.settings.effects.grain.on = !s.settings.effects.grain.on;
        let listed = s.presets(PresetKind::Effects);
        assert_eq!(
            (listed.current, listed.changed.as_deref()),
            (None, Some("Mine"))
        );
        s.save_preset(PresetKind::Effects, Some("Mine"));
        let listed = s.presets(PresetKind::Effects);
        assert_eq!((listed.current, listed.changed), (Some(own), None));
        assert_eq!(listed.names.len(), own + 1);
        // They are kept with the settings.
        let text = serde_json::to_string(&s.settings).expect("written");
        let back: crate::settings::Settings = serde_json::from_str(&text).expect("read");
        assert_eq!(back.effect_presets.own, s.settings.effect_presets.own);
        assert_eq!(back.bake_presets.own.len(), 1);
    }

    #[test]
    fn a_bakes_files_stay_the_models() {
        let mut s = session();
        s.edit_bake(true, |b| {
            b.high_poly = vec!["fixture:cube".into()];
            b.ao_rays = 77;
        });
        s.save_preset(PresetKind::Bake, Some("Mine"));
        assert!(s.settings.bake_presets.own[0].settings.high_poly.is_empty());
        s.use_preset(PresetKind::Bake, 0);
        let b = s.bake_settings().expect("settings");
        assert_eq!((b.ao_rays, b.high_poly.len()), (16, 1));
        s.use_preset(PresetKind::Bake, bakes().len());
        let b = s.bake_settings().expect("settings");
        assert_eq!((b.ao_rays, b.high_poly.len()), (77, 1));
    }
}
