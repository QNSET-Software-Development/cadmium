//! The rows of a Texture Set's surface: what OpenPBR's parameters without a channel are. Only those
//! are shown that the set's channels give something to do.

use crate::form::Form;
use cadmium_document::TextureSet;
use cadmium_material::openpbr::{MAX_DEPTH_CM, MAX_EMISSION, OpacityMode};
use cadmium_material::{Channel, SurfaceSettings};

/// The parts of a surface that have channels of their own, as they are listed.
pub const PARTS: [&str; 6] = [
    "Reflections",
    "Coat",
    "Fuzz",
    "Subsurface",
    "Transmission",
    "Thin film",
];

/// The channels of the radius scale, one slider each.
const COLORS: [(&str, &str); 3] = [("r", "Red"), ("g", "Green"), ("b", "Blue")];

pub fn rows(f: &mut Form, set: &TextureSet) {
    let s = &set.surface;
    let has = |c: Channel| set.channels.contains(&c);
    let part = |name: &str| set.channels.iter().any(|c| c.group() == name);
    f.section("Surface");
    let ior = |f: &mut Form, id: &str, label: &str, v: f32| {
        f.slider(id, label, v, (1.0, 3.0), format!("{v:.2}"));
    };
    ior(f, "surface.ior", "IOR", s.ior);
    f.unit(
        "surface.diffuse-roughness",
        "Diffuse roughness",
        s.diffuse_roughness,
    );
    if has(Channel::Emissive) {
        f.log_slider(
            "surface.emission",
            "Emission",
            s.emission.max(0.01),
            (0.01, MAX_EMISSION),
            format!("{:.2}", s.emission),
        );
    }
    if has(Channel::Opacity) {
        let k = OpacityMode::ALL.iter().position(|m| *m == s.opacity);
        let labels = OpacityMode::ALL.map(OpacityMode::label);
        f.segmented("surface.opacity", "Opacity", &labels, k.unwrap_or(0));
        if s.opacity == OpacityMode::Cutout {
            f.unit("surface.cutoff", "Cutoff", s.cutoff);
        }
    }
    if has(Channel::Height) {
        // (Even steps for small distances: a relief is seldom deeper than a twentieth.)
        f.slider(
            "surface.displacement",
            "Displacement",
            s.displacement.max(0.0).sqrt(),
            (0.0, 0.5),
            format!("{:.1} %", s.displacement * 100.0),
        );
    }
    if part("Coat") {
        ior(f, "surface.coat-ior", "Coat IOR", s.coat_ior);
        f.unit("surface.coat-darkening", "Coat darkening", s.coat_darkening);
        f.unit("surface.coat-relief", "Coat relief", s.coat_relief);
    }
    if part("Subsurface") {
        f.log_slider(
            "surface.radius",
            "Radius",
            s.subsurface_radius.max(0.001),
            (0.001, MAX_DEPTH_CM),
            centimetres(s.subsurface_radius),
        );
        for ((id, name), v) in COLORS.iter().zip(s.subsurface_radius_scale) {
            f.unit(&format!("surface.radius.{id}"), name, v).indented(1);
        }
    }
    if part("Transmission") {
        f.check("surface.thin-walled", "", "Thin-walled", s.thin_walled);
        f.log_slider(
            "surface.depth",
            "Depth",
            s.transmission_depth.max(0.001),
            (0.001, MAX_DEPTH_CM),
            match s.transmission_depth > 0.0 {
                true => centimetres(s.transmission_depth),
                false => "at the surface".into(),
            },
        );
        let [r, g, b] = s.transmission_scatter;
        f.color("surface.scatter", "Scatter", [r, g, b]);
        f.unit("surface.dispersion", "Dispersion", s.dispersion);
    }
    if part("Thin film") {
        ior(f, "surface.film-ior", "Film IOR", s.thin_film_ior);
    }
    f.buttons("surface.reset", &["Reset"], false);
    f.hint(
        "More settings appear with coat, fuzz, subsurface, transmission and thin film channels.",
    );
}

fn centimetres(v: f32) -> String {
    match v {
        v if v < 0.1 => format!("{:.2} mm", v * 10.0),
        v if v < 1.0 => format!("{:.1} mm", v * 10.0),
        v if v < 100.0 => format!("{v:.1} cm"),
        v => format!("{:.1} m", v * 0.01),
    }
}

pub fn edit(s: &mut SurfaceSettings, id: &str, v: f32) {
    let unit = v.clamp(0.0, 1.0);
    let index = v.clamp(1.0, 3.0);
    // (Of the logarithmic sliders.)
    let large = 10f32.powf(v);
    match id {
        "ior" => s.ior = index,
        "diffuse-roughness" => s.diffuse_roughness = unit,
        // (A logarithmic slider has no nothing: its end is.)
        "emission" => {
            s.emission = if large <= 0.0101 {
                0.0
            } else {
                large.min(MAX_EMISSION)
            }
        }
        "cutoff" => s.cutoff = unit,
        "coat-ior" => s.coat_ior = index,
        "coat-darkening" => s.coat_darkening = unit,
        "coat-relief" => s.coat_relief = unit,
        "radius" => s.subsurface_radius = large.min(MAX_DEPTH_CM),
        "radius.r" => s.subsurface_radius_scale[0] = unit,
        "radius.g" => s.subsurface_radius_scale[1] = unit,
        "radius.b" => s.subsurface_radius_scale[2] = unit,
        "depth" => {
            s.transmission_depth = if large <= 0.001_01 {
                0.0
            } else {
                large.min(MAX_DEPTH_CM)
            };
        }
        "displacement" => s.displacement = unit * unit,
        "dispersion" => s.dispersion = unit,
        "film-ior" => s.thin_film_ior = index,
        _ => {}
    }
}

pub fn act(s: &mut SurfaceSettings, id: &str, i: i32) {
    match id {
        "opacity" => {
            if let Some(&m) = usize::try_from(i)
                .ok()
                .and_then(|i| OpacityMode::ALL.get(i))
            {
                s.opacity = m;
            }
        }
        "thin-walled" => s.thin_walled = !s.thin_walled,
        "reset" => *s = SurfaceSettings::default(),
        _ => {}
    }
}

pub fn color(s: &mut SurfaceSettings, id: &str, c: [f32; 3]) {
    if id == "scatter" {
        s.transmission_scatter = c.map(|v| v.clamp(0.0, 1.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slider is afterwards where it was dragged to.
    #[test]
    fn sliders_stay_where_they_are_dragged() {
        use crate::form::RowKind;
        let mut set = cadmium_core::workspace::Workspace::new_project("fixture:cube", 16)
            .expect("open")
            .project
            .texture_sets
            .remove(0);
        set.channels = Channel::ALL.to_vec();
        let form = |set: &TextureSet| {
            let mut f = Form::default();
            rows(&mut f, set);
            f
        };
        let sliders: Vec<_> = form(&set)
            .rows
            .into_iter()
            .filter(|r| r.kind == RowKind::Slider)
            .collect();
        assert!(sliders.len() > 10);
        for row in sliders {
            for part in [0.3, 0.8] {
                let to = row.minimum + (row.maximum - row.minimum) * part;
                let id = row.id.strip_prefix("surface.").expect("ours");
                edit(&mut set.surface, id, to);
                let rows = form(&set).rows;
                let now = rows.iter().find(|r| r.id == row.id).expect("still there");
                assert!(
                    (now.value - to).abs() < 1e-3,
                    "{}: {} is not {to}",
                    row.id,
                    now.value
                );
            }
        }
    }

    /// Every row's edit keeps the settings within what files may hold, and none is without effect.
    #[test]
    fn rows_change_the_surface_and_keep_it_sound() {
        let start = SurfaceSettings::default();
        for id in [
            "ior",
            "diffuse-roughness",
            "emission",
            "cutoff",
            "coat-ior",
            "coat-darkening",
            "coat-relief",
            "radius",
            "radius.r",
            "radius.g",
            "radius.b",
            "depth",
            "dispersion",
            "film-ior",
        ] {
            let mut changed = false;
            for v in [-5.0, 0.0, 0.3, 2.0, 1e9] {
                let mut s = start;
                edit(&mut s, id, v);
                assert_eq!(s.validate(), Ok(()), "{id} at {v}");
                changed |= s != start;
            }
            assert!(changed, "{id}");
        }
        let mut s = start;
        act(&mut s, "opacity", 1);
        act(&mut s, "thin-walled", 0);
        color(&mut s, "scatter", [0.2, 3.0, 0.1]);
        assert_eq!((s.opacity, s.thin_walled), (OpacityMode::Cutout, true));
        assert_eq!(s.validate(), Ok(()));
        act(&mut s, "reset", 0);
        assert!(s.is_default());
    }
}
