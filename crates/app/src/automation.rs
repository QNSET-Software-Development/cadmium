//! Scripted UI automation for testing the real shell without touching the operating system's
//! input or screen: each step becomes an egui input event injected before a frame, and
//! screenshots are the window's own rendered frames. Coordinates are logical points in the
//! window:
//!
//! ```text
//! wait 30                 # frames
//! wait_ms 500
//! move 400 300
//! click 400 300 [right|middle]
//! press 400 300 [right|middle] / release 400 300 [right|middle]
//! drag 100 100 300 200 [steps] [right|middle]
//! scroll 400 300 -120 [ctrl] [shift] [alt]   # positive scrolls content down
//! key S [ctrl] [shift] [alt]
//! keydown S / keyup S
//! type some text
//! answer C:\a.obj         # the next file dialog's answer (`answer none` cancels it)
//! drop C:\image.png       # a file dropped on the window
//! shot C:\out\frame.png   # the window's own frame
//! embed_panels            # floating panels as windows inside the main one (so a script
//!                         # can use them: its input and its shots are the main window's)
//! crash                   # panics on purpose (to check crash reports)
//! crash abort             # ends the program the way the system ends a crashing one (no
//!                         # panic: the watcher's report comes from the log)
//! quit
//! ```

use cadmium_core::keymap::Key;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// A key or modifier a script holds.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Held {
    Ctrl,
    Shift,
    Alt,
    Key(egui::Key),
}

#[derive(Debug, Clone, PartialEq)]
enum Step {
    Wait(u32),
    WaitMs(u64),
    Move(f32, f32),
    Press(f32, f32, egui::PointerButton),
    Release(f32, f32, egui::PointerButton),
    Scroll(f32, f32, f32),
    KeyDown(Held),
    KeyUp(Held),
    Type(String),
    Answer(String),
    Drop(String),
    Shot(String),
    EmbedPanels,
    Crash,
    Abort,
    Quit,
}

/// A running script.
#[derive(Debug)]
pub struct Automation {
    steps: VecDeque<Step>,
    wait_frames: u32,
    wait_until: Option<Instant>,
    modifiers: egui::Modifiers,
    pub finished: bool,
    /// Files the script dropped on the window, for the shell to open or import.
    pub dropped: Vec<std::path::PathBuf>,
}

fn button(word: Option<&str>) -> egui::PointerButton {
    match word {
        Some("right") => egui::PointerButton::Secondary,
        Some("middle") => egui::PointerButton::Middle,
        _ => egui::PointerButton::Primary,
    }
}

fn key_of(name: &str) -> Result<Held, String> {
    let key = Key::from_name(name)
        .or_else(|| Key::ALL.iter().copied().find(|k| k.symbol() == name))
        .ok_or_else(|| format!("unknown key `{name}`"))?;
    crate::keys::egui_key(key)
        .map(Held::Key)
        .ok_or_else(|| format!("key `{name}` cannot be sent"))
}

fn modifier(name: &str) -> Option<Held> {
    match name {
        "ctrl" => Some(Held::Ctrl),
        "shift" => Some(Held::Shift),
        "alt" => Some(Held::Alt),
        _ => None,
    }
}

impl Automation {
    pub fn from_script(text: &str) -> Result<Self, String> {
        let mut steps = VecDeque::new();
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
            let args: Vec<&str> = rest.split_whitespace().collect();
            let num = |i: usize| -> Result<f32, String> {
                args.get(i)
                    .and_then(|a| a.parse().ok())
                    .ok_or_else(|| format!("line {}: `{word}` needs a number", n + 1))
            };
            match word {
                "wait" => steps.push_back(Step::Wait(num(0)? as u32)),
                "wait_ms" => steps.push_back(Step::WaitMs(num(0)? as u64)),
                "move" => steps.push_back(Step::Move(num(0)?, num(1)?)),
                "click" => {
                    let b = button(args.get(2).copied());
                    steps.push_back(Step::Move(num(0)?, num(1)?));
                    steps.push_back(Step::Wait(1));
                    steps.push_back(Step::Press(num(0)?, num(1)?, b));
                    steps.push_back(Step::Wait(1));
                    steps.push_back(Step::Release(num(0)?, num(1)?, b));
                    steps.push_back(Step::Wait(1));
                }
                "press" => {
                    steps.push_back(Step::Press(num(0)?, num(1)?, button(args.get(2).copied())))
                }
                "release" => steps.push_back(Step::Release(
                    num(0)?,
                    num(1)?,
                    button(args.get(2).copied()),
                )),
                "drag" => {
                    let (x0, y0, x1, y1) = (num(0)?, num(1)?, num(2)?, num(3)?);
                    let count = args
                        .get(4)
                        .and_then(|a| a.parse::<u32>().ok())
                        .unwrap_or(10)
                        .max(1);
                    let b = button(
                        args.iter()
                            .skip(4)
                            .copied()
                            .find(|a| a.parse::<u32>().is_err()),
                    );
                    steps.push_back(Step::Move(x0, y0));
                    steps.push_back(Step::Wait(1));
                    steps.push_back(Step::Press(x0, y0, b));
                    steps.push_back(Step::Wait(1));
                    for k in 1..=count {
                        let t = k as f32 / count as f32;
                        steps.push_back(Step::Move(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t));
                        steps.push_back(Step::Wait(1));
                    }
                    steps.push_back(Step::Release(x1, y1, b));
                    steps.push_back(Step::Wait(1));
                }
                "scroll" => {
                    let mods: Vec<Held> = args.iter().skip(3).filter_map(|m| modifier(m)).collect();
                    for &m in &mods {
                        steps.push_back(Step::KeyDown(m));
                    }
                    steps.push_back(Step::Scroll(num(0)?, num(1)?, num(2)?));
                    steps.push_back(Step::Wait(1));
                    for &m in mods.iter().rev() {
                        steps.push_back(Step::KeyUp(m));
                    }
                }
                "key" => {
                    let k = key_of(args.first().copied().unwrap_or(""))
                        .map_err(|e| format!("line {}: {e}", n + 1))?;
                    let mods: Vec<Held> = args.iter().skip(1).filter_map(|m| modifier(m)).collect();
                    for &m in &mods {
                        steps.push_back(Step::KeyDown(m));
                    }
                    steps.push_back(Step::KeyDown(k));
                    steps.push_back(Step::Wait(1));
                    steps.push_back(Step::KeyUp(k));
                    for &m in mods.iter().rev() {
                        steps.push_back(Step::KeyUp(m));
                    }
                    steps.push_back(Step::Wait(1));
                }
                "keydown" | "keyup" => {
                    let name = args.first().copied().unwrap_or("");
                    let k = match modifier(&name.to_lowercase()) {
                        Some(m) => m,
                        None => key_of(name).map_err(|e| format!("line {}: {e}", n + 1))?,
                    };
                    steps.push_back(if word == "keydown" {
                        Step::KeyDown(k)
                    } else {
                        Step::KeyUp(k)
                    });
                }
                "type" => steps.push_back(Step::Type(rest.to_owned())),
                "answer" => steps.push_back(Step::Answer(rest.trim().to_owned())),
                "drop" => steps.push_back(Step::Drop(rest.trim().to_owned())),
                "shot" => {
                    steps.push_back(Step::Shot(rest.trim().to_owned()));
                    // The frame is captured when rendered: give it time before what follows.
                    steps.push_back(Step::Wait(3));
                }
                "embed_panels" => steps.push_back(Step::EmbedPanels),
                "crash" if rest.trim() == "abort" => steps.push_back(Step::Abort),
                "crash" => steps.push_back(Step::Crash),
                "quit" => steps.push_back(Step::Quit),
                other => return Err(format!("line {}: unknown step `{other}`", n + 1)),
            }
        }
        Ok(Automation {
            steps,
            wait_frames: 0,
            wait_until: None,
            modifiers: egui::Modifiers::NONE,
            finished: false,
            dropped: Vec::new(),
        })
    }

    /// Runs steps until the next wait, adding their events to this frame's input. Returns true
    /// when the script asks to quit.
    pub fn drive(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) -> bool {
        if self.finished {
            return false;
        }
        // The scripted window is never activated, and egui gives text fields the keyboard only
        // in a focused window: without this, a script could not type into them.
        raw.focused = true;
        // The script is the only input: the real mouse and keyboard over the window (it is on
        // a monitor the user may be using) must neither disturb a run nor paint.
        raw.events
            .retain(|e| matches!(e, egui::Event::Screenshot { .. }));
        raw.hovered_files.clear();
        raw.dropped_files.clear();
        ctx.request_repaint();
        if self.wait_frames > 0 {
            self.wait_frames -= 1;
            return false;
        }
        if let Some(t) = self.wait_until {
            if Instant::now() < t {
                return false;
            }
            self.wait_until = None;
        }
        let pos = |x: f32, y: f32| egui::pos2(x, y);
        while let Some(step) = self.steps.pop_front() {
            let modifiers = self.modifiers;
            match step {
                Step::Wait(n) => {
                    self.wait_frames = n;
                    return false;
                }
                Step::WaitMs(ms) => {
                    self.wait_until = Some(Instant::now() + Duration::from_millis(ms));
                    return false;
                }
                Step::Move(x, y) => raw.events.push(egui::Event::PointerMoved(pos(x, y))),
                Step::Press(x, y, button) | Step::Release(x, y, button) => {
                    let pressed = matches!(step, Step::Press(..));
                    raw.events.push(egui::Event::PointerButton {
                        pos: pos(x, y),
                        button,
                        pressed,
                        modifiers,
                    });
                }
                Step::Scroll(x, y, dy) => {
                    raw.events.push(egui::Event::PointerMoved(pos(x, y)));
                    raw.events.push(egui::Event::MouseWheel {
                        unit: egui::MouseWheelUnit::Point,
                        // Positive scrolls content down (wheel away from the user).
                        delta: egui::vec2(0.0, dy),
                        phase: egui::TouchPhase::Move,
                        modifiers,
                    });
                }
                Step::KeyDown(held) | Step::KeyUp(held) => {
                    let pressed = matches!(step, Step::KeyDown(_));
                    match held {
                        Held::Ctrl => {
                            self.modifiers.ctrl = pressed;
                            self.modifiers.command = pressed;
                        }
                        Held::Shift => self.modifiers.shift = pressed,
                        Held::Alt => self.modifiers.alt = pressed,
                        Held::Key(key) => raw.events.push(egui::Event::Key {
                            key,
                            physical_key: None,
                            pressed,
                            repeat: false,
                            modifiers,
                        }),
                    }
                    if self.modifiers != modifiers {
                        raw.events
                            .push(egui::Event::ModifiersChanged(self.modifiers));
                    }
                }
                Step::Type(text) => raw.events.push(egui::Event::Text(text)),
                Step::Answer(answer) => cadmium_core::dialog::queue_answer(
                    (answer != "none")
                        .then(|| answer.split('|').map(std::path::PathBuf::from).collect()),
                ),
                Step::Drop(path) => self.dropped.push(path.into()),
                Step::Shot(path) => {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::new(
                        path,
                    )));
                }
                Step::EmbedPanels => ctx.set_embed_viewports(true),
                Step::Crash => panic!("the UI script's `crash` step (a deliberate crash)"),
                Step::Abort => {
                    log::error!("ui-script: `crash abort`: ending the program as the system would");
                    std::process::abort();
                }
                Step::Quit => {
                    self.finished = true;
                    return true;
                }
            }
        }
        self.finished = true;
        log::info!("ui-script: finished");
        false
    }
}

/// Saves the screenshots a UI script asked for as they arrive (the window's own frames).
pub fn save_screenshots(ctx: &egui::Context) {
    let shots: Vec<(egui::UserData, std::sync::Arc<egui::ColorImage>)> = ctx.input(|i| {
        i.events
            .iter()
            .filter_map(|e| match e {
                egui::Event::Screenshot {
                    user_data, image, ..
                } => Some((user_data.clone(), image.clone())),
                _ => None,
            })
            .collect()
    });
    for (data, image) in shots {
        let Some(path) = data
            .data
            .as_ref()
            .and_then(|d| d.downcast_ref::<String>())
            .cloned()
        else {
            continue;
        };
        match save_png(&image, &path) {
            Ok(()) => log::info!("ui-script: saved {path}"),
            Err(e) => log::error!("ui-script: screenshot {path} failed: {e}"),
        }
    }
}

/// Writes a captured frame to `path` as PNG.
pub fn save_png(image: &egui::ColorImage, path: &str) -> Result<(), String> {
    let pixels: Vec<u8> = image
        .pixels
        .iter()
        .flat_map(|c| c.to_srgba_unmultiplied())
        .collect();
    let raw = cadmium_image_io::RawImage {
        width: image.size[0] as u32,
        height: image.size[1] as u32,
        components: 4,
        pixels: cadmium_image_io::RawPixels::U8(pixels),
    };
    let png = cadmium_image_io::encode_png_raw(&raw).map_err(|e| e.to_string())?;
    std::fs::write(path, png).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripts_parse() {
        let a = Automation::from_script(
            "wait 3\nclick 10 20 right\ndrag 0 0 10 10 2\nkey S ctrl\nkeydown S\nshot x.png\nquit",
        )
        .expect("parses");
        assert_eq!(a.steps[0], Step::Wait(3));
        assert!(
            a.steps
                .contains(&Step::Press(10.0, 20.0, egui::PointerButton::Secondary))
        );
        assert!(a.steps.contains(&Step::KeyDown(Held::Ctrl)));
        assert!(a.steps.contains(&Step::KeyDown(Held::Key(egui::Key::S))));
        assert!(a.steps.contains(&Step::Quit));
        let crash = Automation::from_script("wait 1\ncrash").expect("parses");
        assert_eq!(crash.steps.back(), Some(&Step::Crash));
        let abort = Automation::from_script("crash abort").expect("parses");
        assert_eq!(abort.steps.back(), Some(&Step::Abort));
        let embedded = Automation::from_script(
            "embed_panels
quit",
        )
        .expect("parses");
        assert_eq!(embedded.steps[0], Step::EmbedPanels);
        assert!(Automation::from_script("bogus 1").is_err());
        assert!(Automation::from_script("key NoSuchKey").is_err());
    }
}
