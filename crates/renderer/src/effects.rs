//! What a camera's lens and film do to a picture, and the grading of its colours: settings of the
//! view, which [`crate::post`] carries out.

use serde::{Deserialize, Serialize};

/// The effects over the 3D view. Each is off until it is turned on, and `on` turns all of them.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Effects {
    pub on: bool,
    pub bloom: Bloom,
    pub glare: Glare,
    pub focus: Focus,
    pub color: Grade,
    pub vignette: Vignette,
    pub fringe: Fringe,
    pub distortion: Distortion,
    pub sharpen: Sharpen,
    pub grain: Grain,
}

/// Light spills over what is beside it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Bloom {
    pub on: bool,
    pub strength: f32,
    /// What light it starts at (1: white).
    pub threshold: f32,
    /// How far it reaches, 0 to 1.
    pub radius: f32,
}

/// Rays from what is brightest, and the pictures it makes between the lenses.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Glare {
    pub on: bool,
    pub strength: f32,
    pub rays: u32,
    /// Degrees.
    pub angle: f32,
    /// How long they are, 0 to 1.
    pub length: f32,
    /// How bright the pictures between the lenses are.
    pub ghosts: f32,
}

/// Depth of field.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Focus {
    pub on: bool,
    /// How far from the camera it is sharp, as a share of how far the point is that the camera
    /// turns about.
    pub distance: f32,
    /// How much is blurred what is not: 0 to 1.
    pub blur: f32,
}

/// Colour correction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Grade {
    pub on: bool,
    /// Cold (-1) to warm (1), and green to magenta.
    pub temperature: f32,
    pub tint: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub brightness: f32,
    pub gamma: f32,
    /// What the dark and the bright parts are multiplied by.
    pub shadows: f32,
    pub highlights: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Vignette {
    pub on: bool,
    pub strength: f32,
    pub softness: f32,
}

/// Chromatic aberration: colours part towards the picture's edges.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Fringe {
    pub on: bool,
    pub strength: f32,
}

/// The lens bends straight lines: outwards (above 0) or inwards.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Distortion {
    pub on: bool,
    pub amount: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Sharpen {
    pub on: bool,
    pub strength: f32,
}

/// Film grain.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Grain {
    pub on: bool,
    pub strength: f32,
    /// In pixels.
    pub size: f32,
}

impl Default for Bloom {
    fn default() -> Self {
        Bloom {
            on: false,
            strength: 0.35,
            threshold: 1.0,
            radius: 0.6,
        }
    }
}

impl Default for Glare {
    fn default() -> Self {
        Glare {
            on: false,
            strength: 0.4,
            rays: 6,
            angle: 15.0,
            length: 0.5,
            ghosts: 0.0,
        }
    }
}

impl Default for Focus {
    fn default() -> Self {
        Focus {
            on: false,
            distance: 1.0,
            blur: 0.35,
        }
    }
}

impl Default for Grade {
    fn default() -> Self {
        Grade {
            on: false,
            temperature: 0.0,
            tint: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            brightness: 1.0,
            gamma: 1.0,
            shadows: 1.0,
            highlights: 1.0,
        }
    }
}

impl Default for Vignette {
    fn default() -> Self {
        Vignette {
            on: false,
            strength: 0.5,
            softness: 0.6,
        }
    }
}

impl Default for Fringe {
    fn default() -> Self {
        Fringe {
            on: false,
            strength: 0.3,
        }
    }
}

impl Default for Distortion {
    fn default() -> Self {
        Distortion {
            on: false,
            amount: 0.2,
        }
    }
}

impl Default for Sharpen {
    fn default() -> Self {
        Sharpen {
            on: false,
            strength: 0.4,
        }
    }
}

impl Default for Grain {
    fn default() -> Self {
        Grain {
            on: false,
            strength: 0.25,
            size: 1.5,
        }
    }
}

impl Effects {
    /// Whether any of them changes the picture.
    pub fn any(&self) -> bool {
        self.on
            && (self.bloom.on
                || self.glare.on
                || self.focus.on
                || self.color.on
                || self.vignette.on
                || self.fringe.on
                || self.distortion.on
                || self.sharpen.on
                || self.grain.on)
    }
}
