//! Screen geometry in the shell's logical units (points), independent of the UI toolkit.

use glam::Vec2;

/// An axis-aligned rectangle, `min` at the top left (+y down, as on screen).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect {
    pub min: Vec2,
    pub max: Vec2,
}

impl Rect {
    /// An empty rectangle that contains nothing.
    pub const NOTHING: Rect = Rect {
        min: Vec2::splat(f32::INFINITY),
        max: Vec2::splat(f32::NEG_INFINITY),
    };

    pub fn from_min_max(min: Vec2, max: Vec2) -> Self {
        Rect { min, max }
    }

    pub fn from_min_size(min: Vec2, size: Vec2) -> Self {
        Rect {
            min,
            max: min + size,
        }
    }

    /// The rectangle spanned by two corners in any order.
    pub fn from_two_pos(a: Vec2, b: Vec2) -> Self {
        Rect {
            min: a.min(b),
            max: a.max(b),
        }
    }

    pub fn width(&self) -> f32 {
        self.max.x - self.min.x
    }

    pub fn height(&self) -> f32 {
        self.max.y - self.min.y
    }

    pub fn size(&self) -> Vec2 {
        self.max - self.min
    }

    pub fn center(&self) -> Vec2 {
        (self.min + self.max) * 0.5
    }

    /// Whether the rectangle has a positive area.
    pub fn is_positive(&self) -> bool {
        self.width() > 0.0 && self.height() > 0.0
    }

    pub fn contains(&self, p: Vec2) -> bool {
        p.cmpge(self.min).all() && p.cmple(self.max).all()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basics() {
        let r = Rect::from_two_pos(Vec2::new(10.0, 40.0), Vec2::new(30.0, 20.0));
        assert_eq!(r.min, Vec2::new(10.0, 20.0));
        assert_eq!(r.size(), Vec2::new(20.0, 20.0));
        assert_eq!(r.center(), Vec2::new(20.0, 30.0));
        assert!(r.contains(Vec2::new(10.0, 20.0)));
        assert!(!r.contains(Vec2::new(31.0, 25.0)));
        assert!(!Rect::NOTHING.is_positive());
        assert!(!Rect::NOTHING.contains(Vec2::ZERO));
    }
}
