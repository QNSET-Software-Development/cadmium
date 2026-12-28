//! The UV layout panel: how the model is unwrapped and packed, how good its layout is, its texel
//! density and its real size.

use crate::form::Form;
use cadmium_core::by_hand::SeamsAlong;
use cadmium_core::session::Session;
use cadmium_core::units::{LengthUnit, number};
use cadmium_core::uv_layout::{DENSITY, LayoutView};
use cadmium_core::uv_view::UvSource;
use cadmium_core::workspace::Workspace;
use cadmium_mesh::unwrap::{Facing, MAX_TILES, Seams, UnwrapSettings};
use cadmium_renderer::ViewMode;

/// Most tiles the slider offers.
const TILES: u32 = 16;

fn percent(v: f32) -> String {
    let v = v * 100.0;
    // (A texel or two on a border is not worth a word.)
    if (0.05..0.95).contains(&v) {
        "under 1 %".into()
    } else {
        format!("{v:.0} %")
    }
}

/// The view mode of the UV layout, as the settings number it.
fn layout_mode() -> usize {
    let is = |m: &ViewMode| *m == ViewMode::UvLayout;
    ViewMode::ALL.iter().position(is).unwrap_or(0)
}

/// What the panel's settings come to for `sets`: the margin is told in texels.
fn settings_for(s: &Session, sets: &[usize]) -> UnwrapSettings {
    let side = |ws: &Workspace| {
        let sides = sets
            .iter()
            .map(|&i| ws.project.texture_sets[i].resolution[0]);
        sides.min().unwrap_or(1024)
    };
    let side = s.ws.as_ref().map_or(1024, side);
    UnwrapSettings {
        margin: s.settings.uv.margin / side.max(1) as f32,
        ..s.settings.uv.unwrap
    }
}

pub fn build(s: &Session) -> Form {
    let mut f = Form::default();
    let Some(ws) = &s.ws else {
        f.hint("Open a project first.");
        return f;
    };
    let uv = &s.settings.uv;
    let u = &uv.unwrap;
    let sets = s.uv_sets();
    let several = ws.project.texture_sets.len() > 1;
    if several {
        f.segmented(
            "scope",
            "For",
            &["Active set", "All"],
            usize::from(uv.all_sets),
        );
    }

    f.section("Layout");
    match s.layout_info() {
        None => f.info("Measuring\u{2026}", ""),
        Some(info) => {
            let stats: Vec<_> = sets
                .iter()
                .filter_map(|&i| Some((i, info.stats.get(&ws.evaluators[i].material())?)))
                .collect();
            let islands: u32 = stats.iter().map(|(_, s)| s.islands).sum();
            let tiles: u32 = stats.iter().map(|(_, s)| s.tiles).sum();
            let filled: f32 = stats.iter().map(|(_, s)| s.filled * s.tiles as f32).sum();
            let most = |of: &dyn Fn(&cadmium_mesh::LayoutStats) -> f32| {
                stats.iter().map(|(_, s)| of(s)).fold(0.0, f32::max)
            };
            f.info("Islands", &islands.to_string());
            let tiles_text = if tiles > 1 {
                format!(" of {tiles} tiles")
            } else {
                String::new()
            };
            f.info(
                "Coverage",
                &format!("{}{tiles_text}", percent(filled / tiles.max(1) as f32)),
            );
            f.info("Overlap", &percent(most(&|s| s.overlapping)));
            f.info(
                "Stretch",
                &format!(
                    "{} max \u{b7} {} average",
                    percent(most(&|s| s.stretch)),
                    percent(most(&|s| s.mean_stretch))
                ),
            );
        }
    }
    let shown = LayoutView::ALL
        .iter()
        .position(|v| *v == uv.shown)
        .unwrap_or(0);
    f.dropdown(
        "shown",
        "Colors",
        LayoutView::ALL.map(|v| v.label().to_owned()).to_vec(),
        shown,
    );
    if uv.shown != LayoutView::Islands {
        f.hint(uv.shown.hint());
    }
    f.check(
        "in-3d",
        "",
        "Show on the model",
        s.settings.view_mode == layout_mode(),
    );
    f.check(
        "in-2d",
        "",
        "Show in the 2D view",
        s.uv.source == UvSource::Layout,
    );

    f.section("Unwrap");
    let seams = Seams::ALL.iter().position(|v| *v == u.seams).unwrap_or(0);
    f.dropdown(
        "seams",
        "Seams",
        Seams::ALL.map(|s| s.label().to_owned()).to_vec(),
        seams,
    );
    f.hint(match u.seams {
        Seams::Automatic => "Along hard edges if there are any, else as few as the stretch allows.",
        Seams::HardSurface => "Along every sharp edge. For machines and buildings.",
        Seams::Organic => "As few as the stretch allows. For figures and soft shapes.",
        Seams::Marked => "Along marked edges; elsewhere only if the stretch requires it.",
        Seams::Keep => "Keeps the islands and flattens them again.",
    });
    if matches!(u.seams, Seams::Automatic | Seams::HardSurface) {
        f.slider(
            "crease",
            "Sharp angle",
            u.crease,
            (5.0, 120.0),
            format!("{:.0}\u{b0}", u.crease),
        );
        f.check("hard-edges", "", "Also at hard shading edges", u.hard_edges);
    }
    f.slider(
        "stretch",
        "Max stretch",
        u.stretch,
        (0.05, 1.0),
        percent(u.stretch),
    );
    f.slider(
        "areas",
        "Preserve area",
        u.areas,
        (0.0, 1.0),
        format!("{:.2}", u.areas),
    );
    let facing = Facing::ALL.iter().position(|v| *v == u.facing).unwrap_or(0);
    f.segmented("facing", "Islands", &Facing::ALL.map(Facing::label), facing);
    if u.facing == Facing::Straight {
        f.slider(
            "straighten",
            "Straighten",
            u.straighten,
            (0.0, 30.0),
            if u.straighten > 0.0 {
                format!("{:.0}\u{b0}", u.straighten)
            } else {
                "Off".into()
            },
        );
    }
    let busy = s.busy();
    f.buttons("unwrap", &["Unwrap"], false).enabled_if(!busy);

    f.section("Mark seams");
    f.check("mark-seams", "", "Mark edges on the model", s.marks_seams());
    f.info(
        "Marked",
        &cadmium_core::words::counted(s.seam_count(), "edge"),
    );
    f.buttons(
        "seams-along",
        &["Sharp edges", "Island borders", "Clear"],
        false,
    );
    f.hint("Unwrap always cuts along marked edges.");

    f.section("Edit islands");
    match s.arranging() {
        None => {
            f.buttons("arrange", &["Move islands in the 2D view"], false)
                .enabled_if(!busy);
        }
        Some(a) => {
            f.info("Selected", &a.selected.len().to_string());
            f.buttons("islands", &["Rotate left", "Rotate right", "All"], false);
            f.buttons("arranged", &["Apply", "Cancel"], false);
        }
    }

    f.section("Pack");
    f.slider(
        "margin",
        "Margin",
        uv.margin,
        (0.0, 32.0),
        format!("{:.0} texels", uv.margin),
    );
    f.slider(
        "tiles",
        "Max tiles",
        u.tiles as f32,
        (1.0, TILES.min(MAX_TILES) as f32),
        u.tiles.to_string(),
    );
    f.check("even", "", "Uniform density", u.even);
    f.check("stacked", "", "Keep overlaps together", u.stacked);
    let made = sets.iter().any(|&i| ws.has_made_uvs(i));
    let file = made
        && sets
            .iter()
            .any(|&i| ws.has_made_uvs(i) && ws.file_has_uvs(i));
    let mut buttons = vec!["Repack"];
    if file {
        buttons.push("Restore original UVs");
    }
    f.buttons("pack", &buttons, false).enabled_if(!busy);
    f.hint("Paint keeps its place on the model. Mesh maps are rebaked.");

    f.section("Texel density");
    if let Some(info) = s.layout_info() {
        let density = |i: usize| {
            let stats = info.stats.get(&ws.evaluators[i].material())?;
            Some(ws.texel_density(i, stats) / 100.0)
        };
        let all: Vec<f64> = sets.iter().filter_map(|&i| density(i)).collect();
        let (lo, hi) = all
            .iter()
            .fold((f64::MAX, 0.0), |(lo, hi), d| (lo.min(*d), d.max(hi)));
        if hi > 0.0 {
            let text = if hi - lo > 0.01 * hi {
                format!("{} to {} texels/cm", number(lo), number(hi))
            } else {
                format!("{} texels/cm", number(hi))
            };
            f.info("Current", &text);
        }
    }
    f.text("density-text", "Target", &number(f64::from(uv.density)));
    f.log_slider(
        "density",
        " ",
        uv.density,
        (0.1, 200.0),
        format!("{} texels/cm", number(f64::from(uv.density))),
    );
    f.buttons("density-ops", &["Set resolutions", "Use current"], false)
        .enabled_if(!busy);

    f.section("Real size");
    let unit = s.length_unit();
    let size = ws.real_size();
    for (k, label) in ["Width", "Height", "Depth"].into_iter().enumerate() {
        f.text(&format!("size.{k}"), label, &unit.write(size[k]));
    }
    let units = LengthUnit::ALL.iter().position(|l| *l == unit).unwrap_or(0);
    f.dropdown(
        "length-unit",
        "Unit",
        LengthUnit::ALL.map(|l| l.label().to_owned()).to_vec(),
        units,
    );
    f.hint(&format!(
        "Setting one scales the others. One mesh unit is {} now.",
        unit.write(ws.project.unit)
    ));
    f
}

pub fn edit(s: &mut Session, id: &str, v: f32) {
    let uv = &mut s.settings.uv;
    let u = &mut uv.unwrap;
    match id {
        "crease" => u.crease = v.round(),
        "stretch" => u.stretch = (v * 100.0).round() / 100.0,
        "areas" => u.areas = v,
        "straighten" => u.straighten = v.round(),
        "margin" => uv.margin = v.round(),
        "tiles" => u.tiles = v.round().max(1.0) as u32,
        "density" => uv.density = 10f32.powf(v).clamp(DENSITY.0, DENSITY.1),
        _ => {}
    }
}

pub fn text(s: &mut Session, id: &str, text: &str) {
    if id == "density-text" {
        let digits = text.trim().replace(',', ".");
        let digits = digits.split_whitespace().next().unwrap_or("");
        if let Ok(v) = digits.parse::<f32>()
            && v.is_finite()
            && v > 0.0
        {
            s.settings.uv.density = v.clamp(DENSITY.0, DENSITY.1);
        }
        return;
    }
    let Some(axis) = id
        .strip_prefix("size.")
        .and_then(|k| k.parse::<usize>().ok())
    else {
        return;
    };
    match s.length_unit().read(text) {
        Some(metres) if axis < 3 => {
            // (What is shown is rounded: confirming it unchanged changes nothing.)
            let now =
                s.ws.as_ref()
                    .map(|w| s.length_unit().write(w.real_size()[axis]));
            if now.as_deref() != Some(text.trim()) {
                s.set_real_size(axis, metres);
            }
        }
        _ => s.notify(
            cadmium_core::session::Level::Warn,
            format!("\u{201c}{text}\u{201d} is not a length, such as 1.8 m."),
        ),
    }
}

pub fn act(s: &mut Session, id: &str, i: i32) {
    let k = i.max(0) as usize;
    let sets = s.uv_sets();
    let u = &mut s.settings.uv.unwrap;
    match id {
        "scope" => s.settings.uv.all_sets = k == 1,
        "shown" => s.settings.uv.shown = LayoutView::ALL.get(k).copied().unwrap_or_default(),
        "in-3d" => {
            let mode = layout_mode();
            s.settings.view_mode = if s.settings.view_mode == mode {
                0
            } else {
                mode
            };
        }
        "in-2d" => {
            s.uv.source = if s.uv.source == UvSource::Layout {
                UvSource::Channel(cadmium_material::Channel::BaseColor)
            } else {
                UvSource::Layout
            }
        }
        "seams" => u.seams = Seams::ALL.get(k).copied().unwrap_or_default(),
        "hard-edges" => u.hard_edges = !u.hard_edges,
        "facing" => u.facing = Facing::ALL.get(k).copied().unwrap_or_default(),
        "even" => u.even = !u.even,
        "stacked" => u.stacked = !u.stacked,
        "mark-seams" => s.mark_seams(!s.marks_seams()),
        "seams-along" => {
            s.mark_seams_along(match k {
                0 => SeamsAlong::Sharp,
                1 => SeamsAlong::Borders,
                _ => SeamsAlong::None,
            });
        }
        "arrange" => s.arrange_islands(true),
        "islands" if k < 2 => s.turn_islands(if k == 0 { 1 } else { -1 }),
        "islands" => s.select_islands(),
        "arranged" if k == 0 => s.apply_islands(),
        "arranged" => s.arrange_islands(false),
        "unwrap" => {
            let settings = UnwrapSettings {
                flatten: true,
                ..settings_for(s, &sets)
            };
            s.unwrap(sets, settings);
        }
        "pack" if k == 0 => {
            let settings = UnwrapSettings {
                seams: Seams::Keep,
                flatten: false,
                ..settings_for(s, &sets)
            };
            s.unwrap(sets, settings);
        }
        "pack" => s.restore_file_uvs(sets),
        "density-ops" if k == 0 => s.match_density(sets),
        "density-ops" => {
            let now = s.layout_info().and_then(|info| {
                let ws = s.ws.as_ref()?;
                let i = ws.active_set;
                let stats = info.stats.get(&ws.evaluators[i].material())?;
                Some(ws.texel_density(i, stats) / 100.0)
            });
            if let Some(v) = now.filter(|v| *v > 0.0) {
                s.settings.uv.density = (v as f32).clamp(DENSITY.0, DENSITY.1);
            }
        }
        "length-unit" => {
            s.settings.length_unit = LengthUnit::ALL.get(k).copied().unwrap_or_default();
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> Session {
        let mut s = Session::new(
            None,
            String::new(),
            Default::default(),
            std::sync::Arc::new(|| {}),
        );
        s.perform(cadmium_core::session::PendingAction::Open(
            "fixture:cube".into(),
        ));
        s.wait_for_job();
        s
    }

    fn info(f: &Form, label: &str) -> String {
        let row = f.rows.iter().find(|r| r.label == label);
        row.map(|r| r.text.clone()).unwrap_or_default()
    }

    #[test]
    fn the_panel_unwraps_measures_and_sizes() {
        let mut s = session();
        assert_eq!(info(&build(&s), "Islands"), "", "not measured yet");
        s.measured_layout().expect("measured");
        let f = build(&s);
        assert_eq!(info(&f, "Islands"), "4");
        assert_eq!(info(&f, "Overlap"), "0 %");
        // The cube is a metre large until it is said to be less.
        assert_eq!(info(&f, "Height"), "100 cm");
        text(&mut s, "size.1", "20");
        assert_eq!(info(&build(&s), "Height"), "20 cm");
        assert_eq!(info(&build(&s), "Width"), "20 cm");
        text(&mut s, "size.1", "tall");
        assert_eq!(info(&build(&s), "Height"), "20 cm");
        let ws = s.ws.as_mut().expect("open");
        ws.undo();
        assert_eq!(ws.project.unit, 1.0);

        act(&mut s, "scope", 1);
        act(&mut s, "unwrap", 0);
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("open");
        assert!((0..2).all(|i| ws.has_made_uvs(i)));
        s.measured_layout().expect("measured");
        let f = build(&s);
        assert_eq!(info(&f, "Islands"), "6");
        let file = |f: &Form| {
            let row = f.rows.iter().find(|r| r.id == "pack").expect("there");
            row.options.len() == 2
        };
        assert!(file(&f));
        // As dense as asked for, by the resolution.
        text(&mut s, "density-text", "5,12");
        assert_eq!(s.settings.uv.density, 5.12);
        act(&mut s, "density-ops", 0);
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("open");
        let info = s.layout_info().expect("the UVs are the same");
        for i in 0..2 {
            let stats = &info.stats[&ws.evaluators[i].material()];
            let has = ws.texel_density(i, stats) / 100.0;
            assert!((5.12 / 1.5..5.12 * 1.5).contains(&has), "{has}");
        }
        act(&mut s, "pack", 1);
        s.wait_for_job();
        let ws = s.ws.as_ref().expect("open");
        assert!(ws.project.uvs.is_none() && !file(&build(&s)));
        // Shown on the model, and not.
        act(&mut s, "in-3d", -1);
        assert_eq!(s.view_mode(), ViewMode::UvLayout);
        act(&mut s, "in-3d", -1);
        assert_eq!(s.view_mode(), ViewMode::Lit);
    }
}
