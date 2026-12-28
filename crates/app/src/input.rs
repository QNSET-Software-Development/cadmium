//! Collects a view's pointer events between frames into a [`PointerFrame`]: presses that start
//! over the view grab their button until it is released (a stroke may leave the view), moves
//! are kept in order (strokes follow every one), and the wheel counts in points.

use cadmium_core::viewport::{Button, PointerFrame};
use glam::Vec2;

/// Points one wheel notch ("line") scrolls.
const POINTS_PER_LINE: f32 = 50.0;

/// Pointer state carried between frames plus this frame's events.
#[derive(Debug, Default)]
pub struct PointerInput {
    frame: PointerFrame,
    /// Buttons pressed inside the view and still held: they drag.
    grabbed: [bool; 3],
    last: Option<Vec2>,
    events: bool,
}

fn button_of(b: egui::PointerButton) -> Option<Button> {
    match b {
        egui::PointerButton::Primary => Some(Button::Primary),
        egui::PointerButton::Secondary => Some(Button::Secondary),
        egui::PointerButton::Middle => Some(Button::Middle),
        _ => None,
    }
}

impl PointerInput {
    /// Takes this frame's pointer events for a view covering `rect`. `over` tells whether the
    /// pointer is over the view itself (not over a widget drawn on top of it); presses only
    /// start there.
    pub fn feed(&mut self, ctx: &egui::Context, rect: egui::Rect, over: bool) {
        let local = |p: egui::Pos2| Vec2::new(p.x - rect.min.x, p.y - rect.min.y);
        ctx.input(|i| {
            self.frame.modifiers = crate::keys::modifiers_of(i.modifiers);
            for event in &i.events {
                match event {
                    egui::Event::PointerMoved(p) => {
                        let pos = local(*p);
                        let grabbed = self.grabbed.iter().any(|&g| g);
                        if over || grabbed {
                            self.events = true;
                            if let Some(last) = self.last
                                && grabbed
                            {
                                self.frame.drag_delta += pos - last;
                            }
                            self.frame.moves.push(pos);
                            self.last = Some(pos);
                        } else if self.frame.hover.is_some() {
                            // The pointer left the view: the core must hear of it, or the brush
                            // cursor and the position readout stay where they were.
                            self.events = true;
                        }
                        self.frame.hover = over.then_some(pos);
                    }
                    egui::Event::PointerButton {
                        pos,
                        button,
                        pressed,
                        ..
                    } => {
                        let Some(b) = button_of(*button) else {
                            continue;
                        };
                        let k = b as usize;
                        let p = local(*pos);
                        if *pressed && over && rect.contains(*pos) {
                            self.events = true;
                            self.frame.pressed[k] = true;
                            self.frame.down[k] = true;
                            self.frame.press_origin = Some(p);
                            self.grabbed[k] = true;
                            self.last = Some(p);
                        } else if !*pressed && self.grabbed[k] {
                            self.events = true;
                            self.frame.released[k] = true;
                            self.frame.down[k] = false;
                            self.grabbed[k] = false;
                        }
                    }
                    egui::Event::MouseWheel { unit, delta, .. } if over => {
                        self.events = true;
                        let points = match unit {
                            egui::MouseWheelUnit::Point => delta.y,
                            egui::MouseWheelUnit::Line => delta.y * POINTS_PER_LINE,
                            egui::MouseWheelUnit::Page => delta.y * rect.height(),
                        };
                        self.frame.scroll += points;
                    }
                    egui::Event::PointerGone => self.exited(),
                    _ => {}
                }
            }
            // The pointer may rest over the view without moving.
            if over && let Some(p) = i.pointer.hover_pos() {
                self.frame.hover = Some(local(p));
            } else if !over && self.frame.hover.is_some() && !self.grabbed.iter().any(|&g| g) {
                self.events = true;
                self.frame.hover = None;
            }
        });
    }

    /// The pointer left the view.
    pub fn exited(&mut self) {
        self.events = true;
        if !self.grabbed.iter().any(|&g| g) {
            self.frame.hover = None;
            self.last = None;
        }
    }

    pub fn has_events(&self) -> bool {
        self.events
    }

    /// This frame's input; held buttons and the pointer position carry over to the next.
    pub fn take_frame(&mut self) -> PointerFrame {
        self.events = false;
        let mut f = self.frame.clone();
        f.dragging = self.grabbed;
        let next = &mut self.frame;
        next.moves.clear();
        next.pressed = [false; 3];
        next.released = [false; 3];
        next.drag_delta = Vec2::ZERO;
        next.scroll = 0.0;
        if !self.grabbed.iter().any(|&g| g) {
            next.press_origin = None;
        }
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs one egui frame with `events`, feeding a 100 x 100 view at the origin.
    fn frame(ctx: &egui::Context, p: &mut PointerInput, events: Vec<egui::Event>, over: bool) {
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(100.0, 100.0));
        let raw = egui::RawInput {
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |ui| p.feed(ui.ctx(), rect, over));
        // Nothing is drawn: egui panics in debug builds when texture changes are just dropped.
        out.textures_delta.clear();
    }

    #[test]
    fn the_pointer_leaving_the_view_is_an_event() {
        let ctx = egui::Context::default();
        let mut p = PointerInput::default();
        let moved = |x: f32| vec![egui::Event::PointerMoved(egui::pos2(x, 50.0))];
        frame(&ctx, &mut p, moved(50.0), true);
        assert!(p.has_events());
        assert_eq!(p.take_frame().hover, Some(Vec2::new(50.0, 50.0)));
        // Resting there is no news.
        frame(&ctx, &mut p, Vec::new(), true);
        assert!(!p.has_events());
        // Onto a panel beside the view: the core must hear of it (it clears the brush cursor).
        frame(&ctx, &mut p, moved(150.0), false);
        assert!(p.has_events());
        assert_eq!(p.take_frame().hover, None);
        frame(&ctx, &mut p, moved(160.0), false);
        assert!(!p.has_events());
    }

    #[test]
    fn a_press_over_the_view_drags_until_released_anywhere() {
        let ctx = egui::Context::default();
        let mut p = PointerInput::default();
        let button = |x: f32, pressed: bool| egui::Event::PointerButton {
            pos: egui::pos2(x, 50.0),
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        // A press that is not over the view (a toolbar on it, a panel) is not the view's.
        frame(&ctx, &mut p, vec![button(50.0, true)], false);
        let f = p.take_frame();
        assert!(!f.pressed[0] && !f.dragging[0]);
        frame(&ctx, &mut p, vec![button(50.0, false)], false);
        assert!(!p.take_frame().released[0]);
        // One over the view grabs the button; moves outside still count, and so does the
        // release.
        frame(&ctx, &mut p, vec![button(50.0, true)], true);
        assert!(p.take_frame().pressed[0]);
        frame(
            &ctx,
            &mut p,
            vec![egui::Event::PointerMoved(egui::pos2(150.0, 50.0))],
            false,
        );
        let f = p.take_frame();
        assert!(f.dragging[0]);
        assert_eq!(f.drag_delta, Vec2::new(100.0, 0.0));
        frame(&ctx, &mut p, vec![button(150.0, false)], false);
        let f = p.take_frame();
        assert!(f.released[0] && !f.dragging[0]);
    }
}
