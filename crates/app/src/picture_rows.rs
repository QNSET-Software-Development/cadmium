//! The rows for pictures of fill layers and masks: which picture, how its values are read, and
//! where it lies. The same rows serve both; `layer_*` in `panels.rs` route their changes here.

use crate::form::Form;
use cadmium_core::pictures;
use cadmium_core::units::LengthUnit;
use cadmium_core::workspace::Workspace;
use cadmium_material::{Channel, Semantics};
use cadmium_painting::{
    Component, Repeat, SurfaceTexture, TEXTURE_SIZE, TEXTURE_STRETCH, TexturePlacement,
    TextureProjection, TextureSource,
};

/// The dropdown of pictures: none (unless `needed`), the project's images, the built-in textures,
/// and importing one.
pub fn choice(
    f: &mut Form,
    ws: &Workspace,
    id: &str,
    label: &str,
    chosen: Option<TextureSource>,
    needed: bool,
) {
    let sources = pictures::sources(ws);
    let mut names: Vec<String> = Vec::new();
    if !needed {
        names.push("None".into());
    }
    let at = chosen.and_then(|c| sources.iter().position(|(s, _)| *s == c));
    names.extend(sources.into_iter().map(|(_, n)| n));
    names.push("Import image\u{2026}".into());
    let index = match (chosen, at) {
        (_, Some(k)) => k + usize::from(!needed),
        (None, None) => 0,
        // An image that is no longer there.
        (Some(_), None) => {
            names.push("(missing)".into());
            names.len() - 1
        }
    };
    f.dropdown(id, label, names, index);
}

/// What was chosen in [`choice`].
pub enum Chosen {
    None,
    Source(TextureSource),
    Import,
}

pub fn chosen(ws: &Workspace, index: i32, needed: bool) -> Option<Chosen> {
    let sources = pictures::sources(ws);
    let k = usize::try_from(index).ok()?;
    let k = match (needed, k) {
        (false, 0) => return Some(Chosen::None),
        (false, k) => k - 1,
        (true, k) => k,
    };
    match sources.get(k) {
        Some((s, _)) => Some(Chosen::Source(*s)),
        None if k == sources.len() => Some(Chosen::Import),
        None => None,
    }
}

/// Whether the picture gives a channel a colour of its own (rather than shades between two).
fn coloured(channel: Option<Channel>, t: &SurfaceTexture) -> bool {
    channel.is_some_and(|c| c.semantics() == Semantics::Color)
        && t.component == Component::Color
        && matches!(t.source, TextureSource::Image(_))
}

/// How the values of `t` are read for `channel` (`None`: for a mask). `p` starts the rows' ids.
pub fn value_rows(f: &mut Form, p: &str, channel: Option<Channel>, t: &SurfaceTexture) {
    if channel == Some(Channel::Normal) {
        let strength = t.high[0];
        f.slider(
            &format!("{p}strength"),
            "Strength",
            strength,
            (0.0, 4.0),
            format!("{strength:.2}"),
        );
        f.check(
            &format!("{p}directx"),
            "",
            "Green points down (DirectX)",
            t.high[1] < 0.0,
        );
        return;
    }
    if matches!(t.source, TextureSource::Image(_)) {
        let labels: Vec<String> = Component::ALL
            .iter()
            .map(|c| match c {
                Component::Color if channel.is_none_or(|c| c.semantics() != Semantics::Color) => {
                    "Brightness".to_owned()
                }
                c => c.label().to_owned(),
            })
            .collect();
        let at = Component::ALL.iter().position(|c| *c == t.component);
        f.dropdown(&format!("{p}component"), "Reads", labels, at.unwrap_or(0));
    }
    if coloured(channel, t) {
        return;
    }
    if channel.is_some_and(|c| c.semantics() == Semantics::Color) {
        f.color(&format!("{p}low"), "Dark parts", t.low);
        f.color(&format!("{p}high"), "Light parts", t.high);
    } else {
        let range = if channel == Some(Channel::Height) {
            (-1.0, 1.0)
        } else {
            (0.0, 1.0)
        };
        for (id, label, v) in [("low", "Black", t.low[0]), ("high", "White", t.high[0])] {
            f.slider(&format!("{p}{id}"), label, v, range, format!("{v:.2}"));
        }
    }
    f.buttons(&format!("{p}invert"), &["Invert"], false);
}

/// Applies a slider of [`value_rows`]; returns whether it is one.
pub fn value_edit(t: &mut SurfaceTexture, id: &str, v: f32) -> bool {
    match id {
        "strength" => {
            let down = t.high[1] < 0.0;
            t.high = [v, if down { -v.max(1e-3) } else { v }, 1.0];
        }
        "low" => t.low = [v; 3],
        "high" => t.high = [v; 3],
        _ => return false,
    }
    true
}

pub fn value_act(t: &mut SurfaceTexture, id: &str, i: i32) -> bool {
    match id {
        "component" => {
            if let Some(&c) = Component::ALL.get(i.max(0) as usize) {
                t.component = c;
            }
        }
        // (A map of no strength still remembers which way green points.)
        "directx" => t.high[1] = if t.high[1] < 0.0 { 1.0 } else { -1.0 } * t.high[0].max(1e-3),
        "invert" => std::mem::swap(&mut t.low, &mut t.high),
        _ => return false,
    }
    true
}

pub fn value_color(t: &mut SurfaceTexture, id: &str, c: [f32; 3]) -> bool {
    match id {
        "low" => t.low = c,
        "high" => t.high = c,
        _ => return false,
    }
    true
}

fn triple(v: [f32; 3], digits: usize) -> String {
    v.map(|v| {
        let v = if v.abs() < 0.5 * 10f32.powi(-(digits as i32)) {
            0.0
        } else {
            v
        };
        format!("{v:.digits$}")
    })
    .join(", ")
}

/// How wide a repeat is in reality, `one` metres being a size of 1, and whether it stays so.
fn real_rows(f: &mut Form, p: &str, at: &TexturePlacement, one: f64, unit: LengthUnit) {
    let shown = unit.write(f64::from(at.size) * one);
    f.text(&format!("{p}real"), "Real width", &shown);
    f.check(
        &format!("{p}hold"),
        "",
        "Keep on any model",
        at.real.is_some(),
    );
}

/// Where the picture lies. `real` is what a size of 1 is in metres, where that can be told, and the
/// unit lengths are shown in.
pub fn placement_rows(
    f: &mut Form,
    p: &str,
    at: &TexturePlacement,
    real: Option<(f64, LengthUnit)>,
    handles: bool,
    graph: bool,
) {
    let id = |name: &str| format!("{p}{name}");
    // (A graph cannot be stretched over a grid: the last of them.)
    let labels = TextureProjection::ALL
        .iter()
        .filter(|p| !graph || **p != TextureProjection::Warp)
        .map(|p| p.label().to_owned())
        .collect();
    let k = TextureProjection::ALL
        .iter()
        .position(|p| *p == at.projection);
    f.dropdown(&id("projection"), "Projection", labels, k.unwrap_or(0));
    if at.projection.counts_repeats() {
        let n = 1.0 / at.size;
        f.log_slider(
            &id("repeats"),
            "Repeats",
            n,
            (0.1, 100.0),
            format!("{n:.2}"),
        );
    } else {
        let shown = format!("{:.0}%", at.size * 100.0);
        f.log_slider(&id("size"), "Size", at.size, (0.01, 4.0), shown);
    }
    if let Some((one, unit)) = real {
        real_rows(f, p, at, one, unit);
    }
    f.segmented(
        &id("repeat"),
        "Outside",
        &Repeat::ALL.map(Repeat::label),
        Repeat::ALL
            .iter()
            .position(|r| *r == at.repeat)
            .unwrap_or(0),
    );
    f.slider(
        &id("rotation"),
        "Rotation",
        at.rotation_deg,
        (-180.0, 180.0),
        format!("{:.0}\u{b0}", at.rotation_deg),
    );
    for (name, label, v) in [
        ("offset-u", "Shift right", at.offset[0]),
        ("offset-v", "Shift up", at.offset[1]),
    ] {
        f.slider(&id(name), label, v, (-1.0, 1.0), format!("{v:.2}"));
    }
    f.log_slider(
        &id("stretch"),
        "Stretch",
        at.stretch,
        (0.1, 10.0),
        format!("{:.2}", at.stretch),
    );
    match at.projection {
        TextureProjection::Triplanar => {
            f.unit(&id("blend"), "Blend", at.blend);
        }
        TextureProjection::Planar => {
            let angle = at.max_angle_deg;
            let shown = if angle >= 180.0 {
                "all".to_owned()
            } else {
                format!("{angle:.0}\u{b0}")
            };
            f.slider(&id("angle"), "Max angle", angle, (5.0, 180.0), shown);
            let shown = if at.depth > 0.0 {
                format!("{:.0}%", at.depth * 100.0)
            } else {
                "through".to_owned()
            };
            f.slider(&id("depth"), "Depth", at.depth, (0.0, 2.0), shown);
        }
        _ => {}
    }
    if at.projection != TextureProjection::Uv {
        f.text(&id("center"), "Center", &triple(at.center, 3));
        f.text(&id("turn"), "Rotation", &triple(at.turn_deg, 1));
        f.check(&id("handles"), "", "Show handles", handles);
        f.buttons(&id("place"), &["Project from view", "Reset"], false);
    }
}

/// Applies a slider of [`placement_rows`].
pub fn placement_edit(at: &mut TexturePlacement, id: &str, v: f32) {
    let within = |v: f32, (lo, hi): (f32, f32)| v.clamp(lo, hi);
    match id {
        "repeats" => at.size = within(1.0 / 10f32.powf(v), TEXTURE_SIZE),
        "size" => at.size = within(10f32.powf(v), TEXTURE_SIZE),
        "rotation" => at.rotation_deg = v.round(),
        "offset-u" => at.offset[0] = v,
        "offset-v" => at.offset[1] = v,
        "stretch" => at.stretch = within(10f32.powf(v), TEXTURE_STRETCH),
        "blend" => at.blend = v,
        "angle" => at.max_angle_deg = v.round(),
        "depth" => at.depth = v,
        _ => {}
    }
}

pub fn placement_act(at: &mut TexturePlacement, id: &str, i: i32) {
    let i = i.max(0) as usize;
    match id {
        "projection" => {
            if let Some(&p) = TextureProjection::ALL.get(i) {
                // A size means another thing by repeats than by the model: each starts at one
                // that suits it.
                if p.counts_repeats() != at.projection.counts_repeats() {
                    at.size = if p.counts_repeats() {
                        1.0
                    } else {
                        pictures::first_placement().size
                    };
                }
                at.projection = p;
            }
        }
        "repeat" => {
            if let Some(&r) = Repeat::ALL.get(i) {
                at.repeat = r;
            }
        }
        // (The other button is the session's: it needs the view.)
        "place" if i == 1 => {
            *at = TexturePlacement {
                projection: at.projection,
                repeat: at.repeat,
                ..pictures::first_placement()
            };
            if at.projection.counts_repeats() {
                at.size = 1.0;
            }
        }
        _ => {}
    }
}

/// Applies a typed middle or turn; an error says what was expected.
pub fn placement_text(at: &mut TexturePlacement, id: &str, text: &str) -> Result<(), String> {
    let v = crate::panels::parse_position(text)
        .ok_or_else(|| format!("\u{201c}{text}\u{201d} is not three numbers, like 0, 0.5, 0."))?;
    match id {
        "center" => at.center = v.map(|v| v.clamp(-100.0, 100.0)),
        "turn" => at.turn_deg = v.map(|v| (v + 180.0).rem_euclid(360.0) - 180.0),
        _ => {}
    }
    Ok(())
}
