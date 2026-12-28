//! The window of the view's camera: how its light is shown, and what the lens and the film do to the
//! picture. What an effect is set to shows while it is on.

use crate::form::{Form, FormEvent};
use cadmium_core::display;
use cadmium_core::presets::PresetKind;
use cadmium_core::session::Session;
use cadmium_core::shape::Detail;
use cadmium_material::display::DisplayTransform;
use cadmium_renderer::Effects;
use cadmium_renderer::effects::{
    Bloom, Distortion, Focus, Fringe, Glare, Grade, Grain, Sharpen, Vignette,
};

/// A number of an effect: its id, its name, the least and the most it is.
type Number = (&'static str, &'static str, f32, f32);

const NUMBERS: [(&str, &str, &[Number]); 9] = [
    (
        "bloom",
        "Bloom",
        &[
            ("bloom.strength", "Strength", 0.0, 2.0),
            ("bloom.threshold", "Threshold", 0.0, 4.0),
            ("bloom.radius", "Radius", 0.0, 1.0),
        ],
    ),
    (
        "glare",
        "Glare",
        &[
            ("glare.strength", "Strength", 0.0, 3.0),
            ("glare.rays", "Rays", 1.0, 12.0),
            ("glare.angle", "Rotation", 0.0, 180.0),
            ("glare.length", "Length", 0.0, 1.0),
            ("glare.ghosts", "Lens ghosts", 0.0, 1.0),
        ],
    ),
    (
        "focus",
        "Depth of field",
        &[
            ("focus.distance", "Focus distance", 0.2, 2.5),
            ("focus.blur", "Blur", 0.0, 1.0),
        ],
    ),
    (
        "color",
        "Color correction",
        &[
            ("color.temperature", "Temperature", -1.0, 1.0),
            ("color.tint", "Tint", -1.0, 1.0),
            ("color.brightness", "Brightness", 0.0, 3.0),
            ("color.contrast", "Contrast", 0.2, 2.5),
            ("color.saturation", "Saturation", 0.0, 2.5),
            ("color.shadows", "Shadows", 0.0, 3.0),
            ("color.highlights", "Highlights", 0.0, 3.0),
            ("color.gamma", "Gamma", 0.3, 3.0),
        ],
    ),
    (
        "vignette",
        "Vignette",
        &[
            ("vignette.strength", "Strength", 0.0, 1.0),
            ("vignette.softness", "Softness", 0.02, 1.0),
        ],
    ),
    (
        "fringe",
        "Chromatic aberration",
        &[("fringe.strength", "Strength", 0.0, 2.0)],
    ),
    (
        "distortion",
        "Lens distortion",
        &[("distortion.amount", "Amount", -1.0, 1.0)],
    ),
    (
        "sharpen",
        "Sharpen",
        &[("sharpen.strength", "Strength", 0.0, 2.0)],
    ),
    (
        "grain",
        "Film grain",
        &[
            ("grain.strength", "Strength", 0.0, 1.0),
            ("grain.size", "Size", 1.0, 6.0),
        ],
    ),
];

/// The number `id` of the effects.
fn number<'a>(e: &'a mut Effects, id: &str) -> Option<&'a mut f32> {
    Some(match id {
        "bloom.strength" => &mut e.bloom.strength,
        "bloom.threshold" => &mut e.bloom.threshold,
        "bloom.radius" => &mut e.bloom.radius,
        "glare.strength" => &mut e.glare.strength,
        "glare.angle" => &mut e.glare.angle,
        "glare.length" => &mut e.glare.length,
        "glare.ghosts" => &mut e.glare.ghosts,
        "focus.distance" => &mut e.focus.distance,
        "focus.blur" => &mut e.focus.blur,
        "color.temperature" => &mut e.color.temperature,
        "color.tint" => &mut e.color.tint,
        "color.brightness" => &mut e.color.brightness,
        "color.contrast" => &mut e.color.contrast,
        "color.saturation" => &mut e.color.saturation,
        "color.shadows" => &mut e.color.shadows,
        "color.highlights" => &mut e.color.highlights,
        "color.gamma" => &mut e.color.gamma,
        "vignette.strength" => &mut e.vignette.strength,
        "vignette.softness" => &mut e.vignette.softness,
        "fringe.strength" => &mut e.fringe.strength,
        "distortion.amount" => &mut e.distortion.amount,
        "sharpen.strength" => &mut e.sharpen.strength,
        "grain.strength" => &mut e.grain.strength,
        "grain.size" => &mut e.grain.size,
        _ => return None,
    })
}

/// Whether the effect `id` is on.
fn switch<'a>(e: &'a mut Effects, id: &str) -> Option<&'a mut bool> {
    Some(match id {
        "bloom" => &mut e.bloom.on,
        "glare" => &mut e.glare.on,
        "focus" => &mut e.focus.on,
        "color" => &mut e.color.on,
        "vignette" => &mut e.vignette.on,
        "fringe" => &mut e.fringe.on,
        "distortion" => &mut e.distortion.on,
        "sharpen" => &mut e.sharpen.on,
        "grain" => &mut e.grain.on,
        _ => return None,
    })
}

/// Puts the effect `id` back to what it is when it is first turned on.
fn usual(e: &mut Effects, id: &str) {
    match id {
        "bloom" => {
            e.bloom = Bloom {
                on: true,
                ..Default::default()
            }
        }
        "glare" => {
            e.glare = Glare {
                on: true,
                ..Default::default()
            }
        }
        "focus" => {
            e.focus = Focus {
                on: true,
                ..Default::default()
            }
        }
        "color" => {
            e.color = Grade {
                on: true,
                ..Default::default()
            }
        }
        "vignette" => {
            e.vignette = Vignette {
                on: true,
                ..Default::default()
            }
        }
        "fringe" => {
            e.fringe = Fringe {
                on: true,
                ..Default::default()
            }
        }
        "distortion" => {
            e.distortion = Distortion {
                on: true,
                ..Default::default()
            }
        }
        "sharpen" => {
            e.sharpen = Sharpen {
                on: true,
                ..Default::default()
            }
        }
        "grain" => {
            e.grain = Grain {
                on: true,
                ..Default::default()
            }
        }
        _ => {}
    }
}

/// The file light is shown by, and what there is to choose in it.
fn file_rows(f: &mut Form, s: &Session) {
    let name = s
        .display_file()
        .and_then(|p| Some(p.file_name()?.to_string_lossy().into_owned()));
    f.info("File", name.as_deref().unwrap_or("none chosen"));
    f.buttons("display-file", &["Choose a file\u{2026}"], true);
    if name.is_none() {
        f.hint("OpenColorIO (.ocio), or a LUT made for sRGB (.cube, .spi3d).");
        return;
    }
    if s.reading_display() {
        f.hint("Loading\u{2026}");
    }
    let Some(loaded) = &s.display.loaded else {
        return;
    };
    let d = &s.settings.display;
    let displays = &loaded.displays;
    let Some((display, view)) = display::chosen(displays, &d.display, &d.view) else {
        return;
    };
    let names: Vec<String> = displays.iter().map(|(d, _)| d.clone()).collect();
    let k = names.iter().position(|n| *n == display).unwrap_or(0);
    f.dropdown("display", "Display", names, k);
    let all = &displays[k].1;
    let names = shown_views(all);
    let at = names.iter().position(|n| *n == view).unwrap_or(0);
    let left_out = all.len() - names.len();
    f.dropdown("view", "View", names, at);
    if left_out > 0 {
        let first = all.iter().find_map(|(v, why)| Some((v, why.as_ref()?)));
        if let Some((v, why)) = first {
            f.hint(&format!("{left_out} more not supported. {v}: {why}."));
        }
    }
}

/// The views of a display that can be shown.
fn shown_views(all: &[(String, Option<String>)]) -> Vec<String> {
    let can = all.iter().filter(|(_, why)| why.is_none());
    can.map(|(v, _)| v.clone()).collect()
}

pub fn build(s: &Session) -> Form {
    let mut f = Form::default();
    f.section("Display");
    let all = DisplayTransform::ALL;
    let chosen = s.settings.display.transform;
    f.dropdown(
        "transform",
        "Tone mapping",
        all.iter().map(|t| t.label().to_owned()).collect(),
        all.iter().position(|t| *t == chosen).unwrap_or(0),
    );
    if chosen == DisplayTransform::Table {
        file_rows(&mut f, s);
    }
    let shape = s.settings.shape;
    f.section("Displacement");
    f.check("shape", "", "Displace by painted height", shape.on);
    if shape.on {
        let names = Detail::ALL.map(|d| d.label().to_owned()).to_vec();
        let k = Detail::ALL.iter().position(|d| *d == shape.detail);
        f.dropdown("detail", "Detail", names, k.unwrap_or(0));
        f.hint("Amount: \u{201c}Displacement\u{201d} in each Texture Set's Surface settings.");
    }
    f.section("Tiled materials");
    f.check("tiles", "", "Show full detail", s.settings.show_tiles);
    f.section("Effects");
    crate::preset_rows::build(&mut f, s, PresetKind::Effects);
    let mut e = s.settings.effects;
    f.check("effects", "", "Lens and film effects", e.on);
    if !e.on {
        f.hint("Not applied to exported textures.");
        return f;
    }
    for (id, name, numbers) in NUMBERS {
        let on = switch(&mut e, id).is_some_and(|on| *on);
        f.check(id, "", name, on);
        if !on {
            continue;
        }
        for &(id, name, low, high) in numbers {
            if id == "glare.rays" {
                let v = e.glare.rays;
                f.slider(id, name, v as f32, (low, high), v.to_string())
                    .indented(1);
            } else if let Some(v) = number(&mut e, id) {
                let v = *v;
                let text = match id {
                    "glare.angle" => format!("{v:.0}\u{b0}"),
                    "grain.size" => format!("{v:.1} px"),
                    _ => format!("{v:.2}"),
                };
                f.slider(id, name, v, (low, high), text).indented(1);
            }
        }
        f.buttons(&format!("usual.{id}"), &["Reset"], true);
    }
    f
}

pub fn event(s: &mut Session, event: FormEvent) {
    let kind = PresetKind::Effects;
    let done = match &event {
        FormEvent::Act(id, i) => crate::preset_rows::act(s, kind, id, *i),
        FormEvent::Text(id, text) => crate::preset_rows::text(s, kind, id, text),
        _ => false,
    };
    if done {
        return;
    }
    let e = &mut s.settings.effects;
    match event {
        FormEvent::Edit(id, v) => {
            let range = NUMBERS
                .iter()
                .flat_map(|(_, _, numbers)| numbers.iter())
                .find(|n| n.0 == id);
            let Some(&(_, _, low, high)) = range else {
                return;
            };
            let v = v.clamp(low, high);
            if id == "glare.rays" {
                e.glare.rays = v.round() as u32;
            } else if let Some(n) = number(e, &id) {
                *n = v;
            }
        }
        FormEvent::Act(id, i) => match id.as_str() {
            "transform" => {
                let k = usize::try_from(i).unwrap_or(0);
                let t = DisplayTransform::ALL.get(k).copied().unwrap_or_default();
                if t == DisplayTransform::Table && s.display_file().is_none() {
                    // (It is a file's: which?)
                    s.display_file_dialog();
                } else {
                    s.settings.display.transform = t;
                }
            }
            "display-file" => s.display_file_dialog(),
            "display" | "view" => {
                let k = usize::try_from(i).unwrap_or(0);
                let Some(displays) = s.display.loaded.as_ref().map(|l| l.displays.clone()) else {
                    return;
                };
                let d = &mut s.settings.display;
                let now = display::chosen(&displays, &d.display, &d.view);
                if id == "display" {
                    d.display = displays.get(k).map(|(n, _)| n.clone()).unwrap_or_default();
                } else if let Some((name, _)) = now {
                    let views = displays.iter().find(|(n, _)| *n == name);
                    let views = views.map(|(_, v)| shown_views(v)).unwrap_or_default();
                    d.view = views.get(k).cloned().unwrap_or_default();
                }
            }
            "shape" => s.settings.shape.on = !s.settings.shape.on,
            "tiles" => s.settings.show_tiles = !s.settings.show_tiles,
            "detail" => {
                let k = usize::try_from(i).unwrap_or(0);
                s.settings.shape.detail = Detail::ALL.get(k).copied().unwrap_or_default();
            }
            "effects" => {
                e.on = !e.on;
                if e.on && !e.any() {
                    // (Something is to be seen of what was turned on.)
                    e.bloom.on = true;
                }
            }
            _ => {
                if let Some(id) = id.strip_prefix("usual.") {
                    usual(e, id);
                } else if let Some(on) = switch(e, &id) {
                    *on = !*on;
                }
            }
        },
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn effects_are_turned_on_changed_and_put_back() {
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        let ids =
            |s: &Session| -> Vec<String> { build(s).rows.iter().map(|r| r.id.clone()).collect() };
        assert!(!ids(&s).contains(&"bloom".to_owned()));
        event(&mut s, FormEvent::Act("effects".into(), 0));
        assert!(s.settings.effects.any() && s.settings.effects.bloom.on);
        for (id, _, numbers) in NUMBERS {
            if !switch(&mut s.settings.effects, id).is_some_and(|on| *on) {
                event(&mut s, FormEvent::Act(id.into(), 0));
            }
            assert!(
                switch(&mut s.settings.effects, id).is_some_and(|on| *on),
                "{id}"
            );
            let before = s.settings.effects;
            for &(id, _, low, high) in numbers {
                assert!(ids(&s).contains(&id.to_owned()), "{id} has no row");
                let was = s.settings.effects;
                event(&mut s, FormEvent::Edit(id.into(), 0.25 * low + 0.75 * high));
                assert_ne!(s.settings.effects, was, "{id} does nothing");
                event(&mut s, FormEvent::Edit(id.into(), 1e9));
                assert!(ids(&s).contains(&id.to_owned()));
            }
            event(&mut s, FormEvent::Act(format!("usual.{id}"), 0));
            assert_eq!(s.settings.effects, before, "{id} is not put back");
        }
        assert!(!ids(&s).contains(&"detail".to_owned()));
        event(&mut s, FormEvent::Act("shape".into(), 0));
        assert!(ids(&s).contains(&"detail".to_owned()));
        event(&mut s, FormEvent::Act("detail".into(), 2));
        assert!(s.settings.shape.on && s.settings.shape.detail == Detail::High);
        event(&mut s, FormEvent::Act("transform".into(), 3));
        assert_eq!(s.settings.display.transform, DisplayTransform::Agx);
        // What was chosen is kept with the settings.
        let text = serde_json::to_string(&s.settings).expect("written");
        let read: cadmium_core::settings::Settings = serde_json::from_str(&text).expect("read");
        assert_eq!(read.effects, s.settings.effects);
        assert_eq!(read.display, s.settings.display);
    }
}
