//! The window for path tracing: the 3D view while it rests, and pictures of it for files.

use crate::form::{Form, FormEvent};
use cadmium_core::picture::MAX_SIDE;
use cadmium_core::session::Session;
use cadmium_core::tracing::Progress;
use cadmium_renderer::trace::MAX_BOUNCES;

/// Paths through each pixel there are to choose.
const SAMPLES: [u32; 11] = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384];

/// Sizes there are to choose; the first is as large as the view.
const SIZES: [(u32, u32); 8] = [
    (0, 0),
    (1280, 720),
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
    (1024, 1024),
    (2048, 2048),
    (4096, 4096),
];

fn samples(f: &mut Form, id: &str, label: &str, now: u32) {
    let near = SAMPLES.iter().position(|&n| n >= now);
    let options = SAMPLES.iter().map(u32::to_string).collect();
    f.dropdown(id, label, options, near.unwrap_or(SAMPLES.len() - 1));
}

/// How far a picture is, in words.
pub fn said(p: Progress) -> String {
    let time = p.time.as_secs_f32();
    let time = match time {
        t if t < 10.0 => format!("{t:.1} s"),
        t if t < 100.0 => format!("{t:.0} s"),
        t => format!("{:.0} min", t / 60.0),
    };
    if p.done {
        format!("{} samples, {time}", p.of)
    } else {
        format!("{:.0} of {} samples, {time}", p.samples, p.of)
    }
}

pub fn build(s: &mut Session) -> Form {
    let mut f = Form::default();
    let picture = s.picture_progress();
    let r = s.settings.render.clone();
    f.section("3D view");
    f.check("live", "", "Path trace the view", r.live);
    if r.live {
        samples(&mut f, "view-samples", "Samples", r.view_samples);
    }

    f.section("Image");
    f.segmented(
        "how",
        "Render with",
        &["Path tracing", "Viewport"],
        usize::from(!r.traced),
    );
    if r.traced {
        samples(&mut f, "samples", "Samples", r.samples);
    }
    let own = SIZES.iter().position(|&z| z == (r.width, r.height));
    let mut sizes: Vec<String> = SIZES
        .iter()
        .map(|&(w, h)| match w {
            0 => "Viewport size".to_owned(),
            _ => format!("{w} \u{d7} {h}"),
        })
        .collect();
    if own.is_none() {
        sizes.push("Custom".to_owned());
    }
    f.dropdown("size", "Size", sizes, own.unwrap_or(SIZES.len()));
    let (w, h) = s.picture_size();
    f.text("width", "Width", &w.to_string());
    f.text("height", "Height", &h.to_string());
    f.check("transparent", "", "Transparent background", r.transparent);
    match picture {
        Some(p) => {
            f.info("Progress", &said(p));
            f.buttons("picture", &["Save now", "Cancel"], false);
        }
        None => {
            f.buttons("save", &["Save image\u{2026}"], false)
                .enabled_if(s.ws.is_some() && !s.making_picture());
        }
    }

    f.section("Path tracing");
    let bounces = r.bounces.clamp(1, MAX_BOUNCES);
    f.slider(
        "bounces",
        "Bounces",
        bounces as f32,
        (1.0, MAX_BOUNCES as f32),
        bounces.to_string(),
    );
    f.check("no-specks", "", "Reduce fireflies", r.no_specks);
    f.check("denoise", "", "Denoise", r.denoise);
    f.check("processor", "", "Use CPU", r.on_processor);
    f
}

pub fn event(s: &mut Session, event: FormEvent) {
    let r = &mut s.settings.render;
    match event {
        FormEvent::Edit(id, v) if id == "bounces" => {
            r.bounces = (v.round() as u32).clamp(1, MAX_BOUNCES);
        }
        FormEvent::Act(id, i) => {
            let k = usize::try_from(i).unwrap_or(0);
            match id.as_str() {
                "live" => r.live = !r.live,
                "view-samples" => r.view_samples = SAMPLES[k.min(SAMPLES.len() - 1)],
                "samples" => r.samples = SAMPLES[k.min(SAMPLES.len() - 1)],
                "how" => r.traced = i == 0,
                "size" => {
                    if let Some(&(w, h)) = SIZES.get(k) {
                        (r.width, r.height) = (w, h);
                    }
                }
                "transparent" => r.transparent = !r.transparent,
                "no-specks" => r.no_specks = !r.no_specks,
                "denoise" => r.denoise = !r.denoise,
                "processor" => r.on_processor = !r.on_processor,
                "save" => s.save_picture_dialog(),
                "picture" => s.end_picture(i == 0),
                _ => {}
            }
        }
        FormEvent::Text(id, text) => {
            let Ok(n) = text.trim().parse::<u32>() else {
                return;
            };
            let n = n.clamp(1, MAX_SIDE);
            let (w, h) = s.picture_size();
            let r = &mut s.settings.render;
            match id.as_str() {
                "width" => (r.width, r.height) = (n, h),
                "height" => (r.width, r.height) = (w, n),
                _ => {}
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    fn session() -> Session {
        Session::new(None, String::new(), Default::default(), Arc::new(|| {}))
    }

    #[test]
    fn every_row_does_something_and_is_kept() {
        let mut s = session();
        s.traces.view_size = (800, 600);
        let act = |s: &mut Session, id: &str, i: i32| {
            assert!(build(s).rows.iter().any(|r| r.id == id), "{id} has no row");
            let before = s.settings.render.clone();
            event(s, FormEvent::Act(id.into(), i));
            assert_ne!(s.settings.render, before, "{id} does nothing");
        };
        act(&mut s, "live", 0);
        act(&mut s, "view-samples", 6);
        act(&mut s, "samples", 0);
        act(&mut s, "transparent", 0);
        act(&mut s, "no-specks", 0);
        act(&mut s, "processor", 0);
        act(&mut s, "size", 0);
        act(&mut s, "how", 1);
        assert_eq!(s.settings.render.view_samples, 1024);
        // As large as the view, until it is given a size of its own.
        assert_eq!(s.picture_size(), (800, 600));
        event(&mut s, FormEvent::Text("width".into(), " 999 ".into()));
        assert_eq!(s.picture_size(), (999, 600));
        event(&mut s, FormEvent::Text("height".into(), "99999".into()));
        assert_eq!(s.picture_size(), (999, MAX_SIDE));
        event(&mut s, FormEvent::Text("height".into(), "tall".into()));
        assert_eq!(s.picture_size(), (999, MAX_SIDE));
        let rows = build(&mut s).rows;
        let size = rows.iter().find(|r| r.id == "size").expect("a row");
        assert_eq!(size.options.last().map(String::as_str), Some("Custom"));
        event(&mut s, FormEvent::Edit("bounces".into(), 99.0));
        assert_eq!(s.settings.render.bounces, MAX_BOUNCES);
        let text = serde_json::to_string(&s.settings).expect("written");
        let read: cadmium_core::settings::Settings = serde_json::from_str(&text).expect("read");
        assert_eq!(read.render, s.settings.render);
    }

    #[test]
    fn progress_is_said_in_words() {
        let p = |samples, secs, done| Progress {
            samples,
            of: 512,
            time: Duration::from_secs_f32(secs),
            done,
        };
        assert_eq!(said(p(12.4, 3.21, false)), "12 of 512 samples, 3.2 s");
        assert_eq!(said(p(512.0, 61.0, true)), "512 samples, 61 s");
        assert_eq!(said(p(9.0, 600.0, false)), "9 of 512 samples, 10 min");
    }
}
