//! The arrangement of the dockable panels: four dock areas (left top, left bottom, right top,
//! right bottom) around the 3D/2D views, each holding tabs, and the panels that float in
//! windows of their own. Shells draw it; this module keeps it valid (every panel exactly once)
//! and persists it with the settings.

use serde::{Deserialize, Serialize};

/// A dockable panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PanelKind {
    TextureSets,
    Layers,
    Properties,
    Baking,
    Library,
    Log,
    Brushes,
    UvLayout,
    /// What plugins show.
    Plugins,
    History,
}

impl PanelKind {
    pub const ALL: [PanelKind; 10] = [
        PanelKind::TextureSets,
        PanelKind::Layers,
        PanelKind::Properties,
        PanelKind::Baking,
        PanelKind::Library,
        PanelKind::Log,
        PanelKind::Brushes,
        PanelKind::UvLayout,
        PanelKind::Plugins,
        PanelKind::History,
    ];

    pub fn title(self) -> &'static str {
        match self {
            PanelKind::TextureSets => "Texture Sets",
            PanelKind::Layers => "Layers",
            PanelKind::Properties => "Properties",
            PanelKind::Baking => "Baking",
            PanelKind::Library => "Library",
            PanelKind::Log => "Log",
            PanelKind::Brushes => "Brushes",
            PanelKind::UvLayout => "UV Layout",
            PanelKind::Plugins => "Plugins",
            PanelKind::History => "History",
        }
    }

    /// Position in [`PanelKind::ALL`] (the shells' panel number).
    pub fn index(self) -> usize {
        PanelKind::ALL
            .iter()
            .position(|&p| p == self)
            .unwrap_or_default()
    }
}

/// Number of dock areas: 0 left top, 1 left bottom, 2 right top, 3 right bottom.
pub const AREAS: usize = 4;

/// What the dock areas are called (in menus).
pub const AREA_NAMES: [&str; AREAS] = ["Left, top", "Left, bottom", "Right, top", "Right, bottom"];

/// The size a panel's own window starts at, and the least it can be (logical points).
pub const FLOATING_SIZE: [f32; 2] = [360.0, 560.0];
pub const FLOATING_MIN_SIZE: [f32; 2] = [260.0, 220.0];

/// A panel in a window of its own.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FloatingPanel {
    pub panel: PanelKind,
    /// The dock area it came from, and goes back to when its window is closed.
    pub home: usize,
    /// Where its window is on the desktop (logical points); `None` until it has been shown.
    pub position: Option<[f32; 2]>,
    /// The size of its window's contents (logical points).
    pub size: [f32; 2],
    /// Its window stays above other windows (so clicking the views does not bury it).
    pub on_top: bool,
}

impl Default for FloatingPanel {
    fn default() -> Self {
        FloatingPanel {
            panel: PanelKind::Log,
            home: 2,
            position: None,
            size: FLOATING_SIZE,
            on_top: true,
        }
    }
}

/// The panels in each dock area, the shown tab of each, and the sizes of the columns and splits
/// (logical points).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DockLayout {
    pub areas: [Vec<PanelKind>; AREAS],
    pub current: [usize; AREAS],
    pub left_width: f32,
    pub right_width: f32,
    /// Height of the top area of the left and right columns.
    pub left_split: f32,
    pub right_split: f32,
    /// The panels in windows of their own (in no dock area).
    pub floating: Vec<FloatingPanel>,
}

impl Default for DockLayout {
    fn default() -> Self {
        DockLayout {
            areas: [
                vec![
                    PanelKind::TextureSets,
                    PanelKind::Plugins,
                    PanelKind::History,
                ],
                vec![PanelKind::Layers],
                vec![
                    PanelKind::Properties,
                    PanelKind::Brushes,
                    PanelKind::Baking,
                    PanelKind::UvLayout,
                    PanelKind::Library,
                    PanelKind::Log,
                ],
                Vec::new(),
            ],
            current: [0; AREAS],
            left_width: 330.0,
            right_width: 340.0,
            left_split: 250.0,
            right_split: 420.0,
            floating: Vec::new(),
        }
    }
}

impl DockLayout {
    /// Repairs a layout read from disk: every panel exactly once (missing ones join the right
    /// column), valid tab indices and sensible sizes.
    pub fn normalize(&mut self) {
        let mut seen = Vec::new();
        for area in &mut self.areas {
            area.retain(|p| {
                let new = !seen.contains(p);
                seen.push(*p);
                new
            });
        }
        // A panel floats or is docked, never both (docked wins); its window has a sensible
        // size and a place that is a place.
        self.floating.retain(|f| {
            let new = !seen.contains(&f.panel);
            seen.push(f.panel);
            new
        });
        for f in &mut self.floating {
            f.home = f.home.min(AREAS - 1);
            for (v, (least, first)) in f
                .size
                .iter_mut()
                .zip(FLOATING_MIN_SIZE.into_iter().zip(FLOATING_SIZE))
            {
                *v = if v.is_finite() {
                    v.clamp(least, 8000.0)
                } else {
                    first
                };
            }
            if f.position
                .is_some_and(|p| p.iter().any(|v| !v.is_finite() || v.abs() > 100_000.0))
            {
                f.position = None;
            }
        }
        // (Before panels are added: a new one is not to come to the front.)
        for (current, area) in self.current.iter_mut().zip(&self.areas) {
            *current = (*current).min(area.len().saturating_sub(1));
        }
        for p in PanelKind::ALL {
            if !seen.contains(&p) {
                // (The right column's tabs would no longer fit it with one more.)
                let left = matches!(p, PanelKind::Plugins | PanelKind::History);
                let area = if left { 0 } else { 2 };
                self.areas[area].push(p);
            }
        }
        let size = |v: f32, lo: f32, hi: f32, default: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                default
            }
        };
        let d = DockLayout::default();
        self.left_width = size(self.left_width, 180.0, 900.0, d.left_width);
        self.right_width = size(self.right_width, 180.0, 900.0, d.right_width);
        self.left_split = size(self.left_split, 60.0, 4000.0, d.left_split);
        self.right_split = size(self.right_split, 60.0, 4000.0, d.right_split);
    }

    /// The area holding `panel` and its tab index there.
    pub fn locate(&self, panel: PanelKind) -> Option<(usize, usize)> {
        self.areas
            .iter()
            .enumerate()
            .find_map(|(a, area)| area.iter().position(|&p| p == panel).map(|i| (a, i)))
    }

    /// Whether `panel` is the shown tab of its area, or in a window of its own.
    pub fn is_visible(&self, panel: PanelKind) -> bool {
        self.is_floating(panel)
            || self
                .locate(panel)
                .is_some_and(|(a, i)| self.current[a] == i)
    }

    /// Whether `panel` is in a window of its own.
    pub fn is_floating(&self, panel: PanelKind) -> bool {
        self.floating.iter().any(|f| f.panel == panel)
    }

    /// The window `panel` floats in, to note where it is and how large.
    pub fn floating_mut(&mut self, panel: PanelKind) -> Option<&mut FloatingPanel> {
        self.floating.iter_mut().find(|f| f.panel == panel)
    }

    /// Takes `panel` out of the dock into a window of its own, at `position` on the desktop
    /// (`None`: where the shell puts new windows). Closing the window docks it where it was.
    pub fn float_panel(&mut self, panel: PanelKind, position: Option<[f32; 2]>) {
        let Some(home) = self.undock(panel) else {
            return;
        };
        self.floating.push(FloatingPanel {
            panel,
            home,
            position,
            ..Default::default()
        });
    }

    /// Docks a floating `panel` where it was before it floated.
    pub fn dock_panel(&mut self, panel: PanelKind) {
        if let Some(f) = self.floating.iter().find(|f| f.panel == panel) {
            self.move_panel(panel, f.home);
        }
    }

    /// Docks every floating panel where it was.
    pub fn dock_all(&mut self) {
        for f in self.floating.clone() {
            self.move_panel(f.panel, f.home);
        }
    }

    /// Removes `panel` from its dock area (showing its neighbour there); the area it was in.
    fn undock(&mut self, panel: PanelKind) -> Option<usize> {
        let (from, i) = self.locate(panel)?;
        self.areas[from].remove(i);
        let shown = self.current[from];
        if shown > i || shown >= self.areas[from].len() {
            self.current[from] = shown.saturating_sub(1);
        }
        Some(from)
    }

    /// Shows tab `index` of `area`.
    pub fn select(&mut self, area: usize, index: usize) {
        if let Some(list) = self.areas.get(area)
            && index < list.len()
        {
            self.current[area] = index;
        }
    }

    /// Brings `panel` to the front of its area.
    pub fn show(&mut self, panel: PanelKind) {
        if let Some((a, i)) = self.locate(panel) {
            self.current[a] = i;
        }
    }

    /// Moves `panel` (docked or floating) into `area` as its last tab and shows it there.
    pub fn move_panel(&mut self, panel: PanelKind, area: usize) {
        if area >= AREAS {
            return;
        }
        if let Some(k) = self.floating.iter().position(|f| f.panel == panel) {
            self.floating.remove(k);
        } else {
            let Some((from, i)) = self.locate(panel) else {
                return;
            };
            if from == area {
                self.current[area] = i;
                return;
            }
            self.undock(panel);
        }
        self.areas[area].push(panel);
        self.current[area] = self.areas[area].len() - 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moving_panels_keeps_each_once() {
        let mut l = DockLayout::default();
        assert!(l.is_visible(PanelKind::Properties));
        assert!(!l.is_visible(PanelKind::Log));
        l.select(2, 5);
        assert!(l.is_visible(PanelKind::Log));
        // Moving the shown tab away shows its neighbour.
        l.move_panel(PanelKind::Log, 3);
        assert_eq!(l.locate(PanelKind::Log), Some((3, 0)));
        assert!(l.is_visible(PanelKind::Log));
        assert!(l.is_visible(PanelKind::Library));
        // Moving a tab before the shown one keeps the same panel shown.
        l.move_panel(PanelKind::Properties, 0);
        assert!(l.is_visible(PanelKind::Library));
        assert!(l.is_visible(PanelKind::Properties));
        assert_eq!(
            l.areas.iter().map(Vec::len).sum::<usize>(),
            PanelKind::ALL.len()
        );
        // Emptying an area.
        l.move_panel(PanelKind::Layers, 0);
        assert!(l.areas[1].is_empty());
        assert_eq!(l.current[1], 0);
    }

    #[test]
    fn panels_float_and_dock_again_where_they_were() {
        let mut l = DockLayout::default();
        // The shown tab of the right column floats: its neighbour shows there.
        l.float_panel(PanelKind::Properties, Some([40.0, 60.0]));
        assert!(l.is_floating(PanelKind::Properties) && l.is_visible(PanelKind::Properties));
        assert_eq!(l.locate(PanelKind::Properties), None);
        assert_eq!(l.areas[2].len(), 5);
        assert!(l.is_visible(PanelKind::Brushes));
        let f = l.floating[0];
        assert_eq!(
            (f.home, f.position, f.size),
            (2, Some([40.0, 60.0]), FLOATING_SIZE)
        );
        assert!(f.on_top);
        // Floating it again changes nothing.
        l.float_panel(PanelKind::Properties, None);
        assert_eq!(l.floating.len(), 1);
        // The only panel of an area floats: the area is empty.
        l.float_panel(PanelKind::Layers, None);
        assert!(l.areas[1].is_empty() && l.floating.len() == 2);
        // Where its window is and how large is noted.
        let w = l.floating_mut(PanelKind::Layers).expect("floating");
        (w.position, w.size) = (Some([900.0, 80.0]), [400.0, 700.0]);
        // Its window closed: back where it was. Docked elsewhere: there.
        l.dock_panel(PanelKind::Layers);
        assert_eq!(l.locate(PanelKind::Layers), Some((1, 0)));
        l.move_panel(PanelKind::Properties, 0);
        assert_eq!(l.locate(PanelKind::Properties), Some((0, 3)));
        assert!(l.floating.is_empty() && l.is_visible(PanelKind::Properties));
        // Docking what is docked does nothing; everything is still there once.
        l.dock_panel(PanelKind::Log);
        l.float_panel(PanelKind::Log, None);
        l.float_panel(PanelKind::Baking, None);
        l.dock_all();
        assert!(l.floating.is_empty());
        let mut all: Vec<PanelKind> = l.areas.iter().flatten().copied().collect();
        all.sort_by_key(|p| p.index());
        assert_eq!(all, PanelKind::ALL);
        assert_eq!(l.locate(PanelKind::Log).map(|(a, _)| a), Some(2));
    }

    #[test]
    fn normalize_repairs_saved_floating_panels() {
        let floating = |panel, home, position, size| FloatingPanel {
            panel,
            home,
            position,
            size,
            on_top: false,
        };
        let mut l = DockLayout {
            floating: vec![
                // Docked as well (in the default layout): docked wins.
                floating(PanelKind::Layers, 1, None, FLOATING_SIZE),
                floating(
                    PanelKind::Log,
                    9,
                    Some([f32::NAN, 5.0]),
                    [10.0, f32::INFINITY],
                ),
                // Twice: once.
                floating(PanelKind::Log, 0, None, FLOATING_SIZE),
            ],
            ..Default::default()
        };
        l.areas[2].retain(|p| *p != PanelKind::Log);
        l.normalize();
        assert_eq!(l.floating.len(), 1);
        let f = l.floating[0];
        assert_eq!((f.panel, f.home, f.position), (PanelKind::Log, 3, None));
        assert_eq!(f.size, [FLOATING_MIN_SIZE[0], FLOATING_SIZE[1]]);
        assert!(!f.on_top);
        for p in PanelKind::ALL {
            assert!(l.locate(p).is_some() != l.is_floating(p), "{p:?}");
        }
        // Settings from before panels could float have none floating; a floating panel
        // written without some of its fields gets the rest.
        let old: DockLayout = serde_json::from_str(r#"{"left_width": 300.0}"#).expect("parse");
        assert!(old.floating.is_empty());
        let part: FloatingPanel = serde_json::from_str(r#"{"panel": "Layers"}"#).expect("parse");
        assert_eq!(
            (part.panel, part.size, part.on_top),
            (PanelKind::Layers, FLOATING_SIZE, true)
        );
        let json = serde_json::to_string(&l).expect("serialize");
        assert_eq!(serde_json::from_str::<DockLayout>(&json).expect("parse"), l);
    }

    #[test]
    fn normalize_repairs_saved_layouts() {
        let mut l = DockLayout {
            areas: [
                vec![PanelKind::Layers, PanelKind::Layers],
                Vec::new(),
                vec![PanelKind::Log],
                Vec::new(),
            ],
            current: [5, 2, 0, 9],
            left_width: f32::NAN,
            right_width: 5.0,
            ..Default::default()
        };
        l.normalize();
        assert_eq!(
            l.areas[0],
            vec![PanelKind::Layers, PanelKind::Plugins, PanelKind::History]
        );
        for p in PanelKind::ALL {
            assert!(l.locate(p).is_some(), "{p:?}");
        }
        assert_eq!(l.current, [0, 0, 0, 0]);
        assert_eq!(l.left_width, DockLayout::default().left_width);
        assert_eq!(l.right_width, 180.0);
        let json = serde_json::to_string(&l).expect("serialize");
        assert_eq!(serde_json::from_str::<DockLayout>(&json).expect("parse"), l);
    }

    /// Settings of a version without the Plugins panel: it is a tab at the left, behind the one
    /// that was shown.
    #[test]
    fn a_new_panel_does_not_come_to_the_front() {
        let mut l = DockLayout::default();
        l.areas[0] = vec![PanelKind::TextureSets, PanelKind::Log];
        l.areas[2].retain(|p| *p != PanelKind::Log);
        l.current[0] = 1;
        l.normalize();
        assert_eq!(l.locate(PanelKind::Plugins), Some((0, 2)));
        assert!(l.is_visible(PanelKind::Log) && !l.is_visible(PanelKind::Plugins));
    }
}
