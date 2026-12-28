//! The materials that ship with Cadmium beyond the hand-built ones of [`crate::library`]: each
//! is described by a few numbers, and built of a fill (with one of the built-in textures laid
//! along three axes, so that it has no seams on any model) and, where it says so, worn edges,
//! dirt in the hollows and something lying on top, by generators that follow the baked maps.
//!
//! Every value is our own estimate of the real thing; nothing is taken from another library.

use crate::library::{SmartMaterial, dirt, edge_wear, generator_mask, id, material, with_mask};
use cadmium_document::{FillTextures, Layer, LayerContent, MaskBase, MaskBlend, Project};
use cadmium_material::{Channel, LinearRgb};
use cadmium_painting::{
    BuiltinAlpha as A, ChannelValues, SurfaceTexture, TexturePlacement, TextureSource,
};
use cadmium_procedural::{Breakup, Directional, Generator};

/// What a material is made of.
#[derive(Debug, Clone, Copy)]
pub struct Surface {
    /// The texture and the width of a repeat (a share of the model's size); `None`: even.
    texture: Option<(A, f32)>,
    /// Colours (sRGB) of the texture's dark and light parts; without one, the light is it.
    dark: [u8; 3],
    light: [u8; 3],
    /// Roughness of the dark and the light parts.
    rough: (f32, f32),
    metal: f32,
    /// How far the light parts stand out.
    height: f32,
    /// Worn edges: colour, roughness, metal, how much.
    worn: Option<([u8; 3], f32, f32, f32)>,
    /// Dirt in the hollows: colour, how much.
    dirt: Option<([u8; 3], f32)>,
    /// Lying on what faces up: colour, roughness, how much.
    top: Option<([u8; 3], f32, f32)>,
    /// What else it is like: channels beyond the usual ones.
    more: &'static [(Channel, Is)],
}

/// A value of a channel: a number, or a colour (sRGB).
#[derive(Debug, Clone, Copy)]
pub enum Is {
    Number(f32),
    Color([u8; 3]),
}

use Is::{Color as C, Number as N};

const fn even(color: [u8; 3], rough: f32, metal: f32) -> Surface {
    Surface {
        texture: None,
        dark: color,
        light: color,
        rough: (rough, rough),
        metal,
        height: 0.0,
        worn: None,
        dirt: None,
        top: None,
        more: &[],
    }
}

const fn of(
    texture: A,
    size: f32,
    dark: [u8; 3],
    light: [u8; 3],
    rough: (f32, f32),
    metal: f32,
    height: f32,
) -> Surface {
    Surface {
        texture: Some((texture, size)),
        dark,
        light,
        rough,
        metal,
        height,
        worn: None,
        dirt: None,
        top: None,
        more: &[],
    }
}

impl Surface {
    const fn worn(mut self, color: [u8; 3], rough: f32, metal: f32, level: f32) -> Self {
        self.worn = Some((color, rough, metal, level));
        self
    }

    const fn dirt(mut self, color: [u8; 3], level: f32) -> Self {
        self.dirt = Some((color, level));
        self
    }

    const fn top(mut self, color: [u8; 3], rough: f32, level: f32) -> Self {
        self.top = Some((color, rough, level));
        self
    }

    const fn with(mut self, more: &'static [(Channel, Is)]) -> Self {
        self.more = more;
        self
    }

    fn base(&self, p: &mut Project, name: &str) -> Layer {
        let mut layer = self.usual(p, name);
        if let LayerContent::Fill { values, .. } = &mut layer.content {
            for &(channel, value) in self.more {
                let v = match value {
                    N(v) => [v; 4],
                    C(c) => {
                        let [r, g, b] = LinearRgb::from_srgb8(c).0;
                        [r, g, b, 1.0]
                    }
                };
                values.insert(channel, v);
            }
        }
        layer
    }

    /// The base's usual channels.
    fn usual(&self, p: &mut Project, name: &str) -> Layer {
        let Some((texture, size)) = self.texture else {
            return material(p, name, self.light, self.rough.0, self.metal);
        };
        let source = TextureSource::Builtin(texture);
        let between = |low: [f32; 3], high: [f32; 3]| SurfaceTexture {
            low,
            high,
            ..SurfaceTexture::new(source)
        };
        let mut channels = std::collections::BTreeMap::new();
        channels.insert(
            Channel::BaseColor,
            between(
                LinearRgb::from_srgb8(self.dark).0,
                LinearRgb::from_srgb8(self.light).0,
            ),
        );
        channels.insert(
            Channel::Roughness,
            between([self.rough.0; 3], [self.rough.1; 3]),
        );
        if self.height != 0.0 {
            let half = 0.5 * self.height;
            channels.insert(Channel::Height, between([-half; 3], [half; 3]));
        }
        let mut values = ChannelValues::new();
        values.insert(Channel::Metallic, [self.metal; 4]);
        let mut layer = Layer::fill(id(p), name, ChannelValues::new());
        layer.content = LayerContent::Fill {
            values,
            textures: Some(Box::new(FillTextures {
                channels,
                placement: TexturePlacement::triplanar(size),
                ..Default::default()
            })),
        };
        layer
    }

    /// The material as layers: a fill by itself, or a group with what lies over it.
    pub fn build(&self, p: &mut Project, name: &str) -> Layer {
        let mut layers = vec![self.base(p, name)];
        // (Seeds by the name: each material wears its own way.)
        let seed = name.bytes().fold(7u32, |h, b| {
            h.wrapping_mul(31).wrapping_add(u32::from(b)) % 90_000
        });
        if let Some((color, rough, metal, level)) = self.worn {
            let wear = [(edge_wear(level, 0.65, seed), MaskBlend::Normal, 1.0)];
            let mask = generator_mask(p, MaskBase::Black, &wear);
            layers.push(with_mask(
                material(p, "Worn edges", color, rough, metal),
                mask,
            ));
        }
        if let Some((color, level)) = self.dirt {
            let grime = [(dirt(level, seed + 1), MaskBlend::Normal, 0.85)];
            let mask = generator_mask(p, MaskBase::Black, &grime);
            layers.push(with_mask(material(p, "Dirt", color, 0.92, 0.0), mask));
        }
        if let Some((color, rough, level)) = self.top {
            let up = Generator::Directional(Directional {
                direction: [0.0, 1.0, 0.0],
                level,
                contrast: 0.75,
                breakup: Breakup {
                    amount: 0.8,
                    scale: 0.06,
                    seed: seed + 2,
                },
            });
            let mask = generator_mask(p, MaskBase::Black, &[(up, MaskBlend::Normal, 1.0)]);
            let mut on_top = material(p, "On top", color, rough, 0.0);
            if let LayerContent::Fill { values, .. } = &mut on_top.content {
                values.insert(Channel::Height, [0.25; 4]);
            }
            layers.push(with_mask(on_top, mask));
        }
        if layers.len() == 1 {
            return layers.remove(0);
        }
        layers[0].props.name = "Base".into();
        Layer::group(id(p), name, layers)
    }
}

const METAL: &str = "Metal";
const PAINT: &str = "Paint and plastic";
const WOOD: &str = "Wood";
const STONE: &str = "Stone";
const CLOTH: &str = "Cloth and leather";
const GROUND: &str = "Ground";
const LAYERED: &str = "Coats, glass and skin";

/// The groups of the materials, in the order they are shown.
pub const GROUPS: [&str; 7] = [METAL, PAINT, WOOD, STONE, CLOTH, GROUND, LAYERED];

/// Name, group, tags, description, what it is made of.
type Entry = (
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    Surface,
);

#[rustfmt::skip]
const SURFACES: &[Entry] = &[
    ("Brushed Steel", METAL, "steel clean machined", "Steel with the fine lines of a brush.",
        of(A::BrushedMetal, 0.35, [146, 148, 151], [206, 208, 210], (0.44, 0.27), 1.0, 0.02)),
    ("Polished Chrome", METAL, "chrome mirror clean car", "A mirror, nearly.",
        even([226, 227, 229], 0.06, 1.0)),
    ("Aluminum", METAL, "aluminium satin clean machined", "Satin aluminum.",
        of(A::Noise, 0.08, [204, 206, 208], [220, 222, 224], (0.42, 0.32), 1.0, 0.0)),
    ("Cast Iron", METAL, "iron rough dark", "Dark, grainy iron as it leaves the mold.",
        of(A::Concrete, 0.25, [50, 48, 48], [86, 84, 82], (0.76, 0.54), 1.0, 0.10)),
    ("Gunmetal", METAL, "steel dark weapon worn", "Blued steel, bright where hands and holsters rub it.",
        of(A::BrushedMetal, 0.3, [46, 49, 54], [74, 78, 85], (0.5, 0.34), 1.0, 0.01)
            .worn([172, 175, 179], 0.3, 1.0, 0.36)),
    ("Galvanized Steel", METAL, "zinc steel spangle industrial", "Zinc in large, flat crystals.",
        of(A::Stone, 0.18, [146, 152, 156], [198, 204, 207], (0.5, 0.32), 1.0, 0.0)),
    ("Tread Plate", METAL, "floor steel industrial diamond", "Steel plate with raised bars to stand on.",
        of(A::TreadPlate, 0.22, [112, 114, 117], [198, 200, 202], (0.55, 0.28), 1.0, 0.35)
            .dirt([48, 42, 36], 0.42)),
    ("Corrugated Sheet", METAL, "roof steel rust industrial", "Ribbed roofing, rust creeping into the hollows.",
        of(A::Corrugated, 0.3, [138, 142, 146], [196, 200, 203], (0.5, 0.36), 1.0, 0.6)
            .dirt([112, 62, 34], 0.5)),
    ("Hammered Copper", METAL, "copper beaten", "Copper beaten by hand, dark in the dents.",
        of(A::Hammered, 0.3, [158, 82, 54], [236, 156, 122], (0.4, 0.22), 1.0, 0.22)
            .dirt([66, 40, 30], 0.35)),
    ("Brass", METAL, "yellow tarnished", "Yellow brass with a little tarnish.",
        even([214, 178, 100], 0.24, 1.0).dirt([88, 66, 32], 0.42)),
    ("Statue Bronze", METAL, "bronze patina old", "Brown bronze, green where the rain runs.",
        of(A::Concrete, 0.3, [88, 58, 34], [142, 100, 58], (0.56, 0.36), 1.0, 0.05)
            .dirt([84, 134, 114], 0.55)),
    ("Gold", METAL, "yellow jewel clean", "Clean gold.",
        even([255, 218, 142], 0.16, 1.0)),

    ("Glossy Plastic", PAINT, "red toy clean", "Bright molded plastic.",
        even([198, 34, 30], 0.16, 0.0)),
    ("Matte Plastic", PAINT, "gray grey device case clean", "The fine grain of a device's case.",
        of(A::Noise, 0.05, [50, 54, 60], [62, 66, 74], (0.7, 0.55), 0.0, 0.03)),
    ("Black Rubber", PAINT, "tire tyre grip dark", "Dull, slightly dusty rubber.",
        of(A::Concrete, 0.25, [21, 21, 22], [35, 35, 36], (0.94, 0.8), 0.0, 0.04)),
    ("Metallic Car Paint", PAINT, "blue car flakes clean", "Flakes under a clear coat.",
        of(A::Noise, 0.04, [12, 38, 98], [30, 78, 160], (0.12, 0.2), 0.6, 0.0)),
    ("Chipped Enamel", PAINT, "white enamel worn household", "White enamel, chipped to dark iron at the edges.",
        even([228, 226, 216], 0.18, 0.0).worn([58, 50, 46], 0.62, 1.0, 0.34)),
    ("Carbon Fiber", PAINT, "carbon fibre composite dark car", "Woven carbon under resin.",
        of(A::CarbonFibre, 0.18, [12, 12, 14], [66, 68, 73], (0.3, 0.17), 0.25, 0.02)),
    ("Halftone Print", PAINT, "comic dots red", "Printed dots, seen from too near.",
        of(A::Halftone, 0.45, [246, 238, 220], [222, 52, 58], (0.62, 0.55), 0.0, 0.0)),

    ("Oak", WOOD, "wood brown clean", "Oiled oak.",
        of(A::WoodGrain, 0.4, [126, 84, 46], [194, 146, 94], (0.72, 0.5), 0.0, 0.08)),
    ("Walnut", WOOD, "wood dark clean", "Dark walnut.",
        of(A::WoodGrain, 0.35, [52, 32, 20], [108, 70, 45], (0.66, 0.45), 0.0, 0.07)),
    ("Varnished Cherry", WOOD, "wood red glossy furniture", "Red wood under a glossy varnish.",
        of(A::WoodGrain, 0.4, [92, 34, 18], [160, 74, 40], (0.18, 0.11), 0.0, 0.0)),
    ("Floor Boards", WOOD, "wood planks floor", "Boards laid side by side, dark in the joints.",
        of(A::Planks, 0.55, [58, 38, 24], [184, 136, 88], (0.85, 0.42), 0.0, 0.22)),
    ("Weathered Planks", WOOD, "wood planks old gray grey fence", "Boards left outside for years.",
        of(A::Planks, 0.5, [52, 48, 44], [158, 152, 142], (0.96, 0.82), 0.0, 0.34)
            .dirt([58, 66, 40], 0.42)),
    ("Painted Planks", WOOD, "wood planks blue worn paint", "Blue paint worn off the edges of old boards.",
        of(A::Planks, 0.5, [30, 48, 56], [98, 140, 148], (0.7, 0.45), 0.0, 0.26)
            .worn([152, 112, 74], 0.82, 0.0, 0.42)),
    ("Tree Bark", WOOD, "wood bark nature rough", "Cracked bark.",
        of(A::Bark, 0.4, [36, 27, 21], [124, 100, 78], (0.97, 0.85), 0.0, 0.8)),

    ("Concrete", STONE, "gray grey wall rough building", "Cast concrete, pitted.",
        of(A::Concrete, 0.35, [102, 100, 96], [166, 164, 158], (0.95, 0.76), 0.0, 0.14)),
    ("Plaster", STONE, "white wall building", "Rough white plaster.",
        of(A::Concrete, 0.45, [204, 198, 186], [238, 234, 225], (0.95, 0.86), 0.0, 0.07)),
    ("Red Bricks", STONE, "brick wall building", "A brick wall with pale joints.",
        of(A::Bricks, 0.35, [168, 158, 146], [158, 62, 42], (0.95, 0.74), 0.0, 0.45)),
    ("White Bricks", STONE, "brick wall building painted", "Painted bricks.",
        of(A::Bricks, 0.35, [150, 145, 137], [240, 237, 230], (0.9, 0.6), 0.0, 0.4)),
    ("Cobblestones", STONE, "street floor rough", "Rounded stones set close.",
        of(A::Cobbles, 0.35, [40, 37, 34], [156, 151, 143], (0.96, 0.68), 0.0, 0.8)),
    ("Rough Stone", STONE, "rock wall", "Broken gray rock.",
        of(A::Stone, 0.4, [58, 56, 54], [152, 148, 141], (0.95, 0.8), 0.0, 0.5)),
    ("Slate", STONE, "dark roof", "Dark, flat slate.",
        of(A::Stone, 0.5, [32, 36, 40], [84, 90, 95], (0.8, 0.5), 0.0, 0.16)),
    ("Sandstone", STONE, "yellow rock rough", "Warm, grainy sandstone.",
        of(A::Concrete, 0.4, [166, 130, 86], [226, 192, 142], (0.97, 0.86), 0.0, 0.14)),
    ("White Marble", STONE, "polished clean veins", "Polished marble with gray veins.",
        of(A::Marble, 0.6, [92, 95, 101], [244, 242, 238], (0.2, 0.11), 0.0, 0.0)),
    ("Black Marble", STONE, "polished dark veins", "Black marble with pale veins.",
        of(A::Marble, 0.6, [222, 212, 194], [16, 16, 18], (0.2, 0.1), 0.0, 0.0)),
    ("White Tiles", STONE, "ceramic bathroom clean", "Glazed tiles and gray grout.",
        of(A::Tiles, 0.35, [138, 134, 126], [240, 241, 239], (0.9, 0.1), 0.0, 0.16)),
    ("Blue Tiles", STONE, "ceramic bathroom pool", "Deep blue glaze, white grout.",
        of(A::Tiles, 0.3, [208, 206, 200], [26, 84, 138], (0.9, 0.09), 0.0, 0.16)),

    ("Canvas", CLOTH, "fabric cotton sail", "Unbleached canvas.",
        of(A::Canvas, 0.16, [112, 100, 78], [208, 197, 168], (0.98, 0.86), 0.0, 0.14)),
    ("Denim", CLOTH, "fabric jeans blue", "Blue jeans.",
        of(A::Denim, 0.16, [20, 31, 58], [98, 124, 166], (0.98, 0.84), 0.0, 0.12)),
    ("Wool Knit", CLOTH, "fabric sweater red", "A knitted red sweater.",
        of(A::Knit, 0.24, [84, 18, 22], [204, 66, 66], (1.0, 0.9), 0.0, 0.45)),
    ("Brown Leather", CLOTH, "hide saddle worn", "Creased leather, light where it is worn.",
        of(A::Leather, 0.2, [44, 24, 15], [128, 77, 48], (0.7, 0.42), 0.0, 0.2)
            .worn([174, 124, 84], 0.6, 0.0, 0.32)),
    ("Black Leather", CLOTH, "hide jacket seat dark", "Soft black leather.",
        of(A::Leather, 0.18, [10, 10, 11], [42, 41, 42], (0.55, 0.34), 0.0, 0.18)),

    ("Sand", GROUND, "beach desert dry", "Dry sand.",
        of(A::Noise, 0.10, [172, 140, 94], [226, 198, 152], (1.0, 0.94), 0.0, 0.05)),
    ("Mud", GROUND, "wet dirt brown", "Wet earth, shining where it is deepest.",
        of(A::Concrete, 0.4, [40, 28, 19], [96, 71, 50], (0.3, 0.85), 0.0, 0.35)),
    ("Mossy Cobbles", GROUND, "stone moss green old", "Old stones with moss on top.",
        of(A::Cobbles, 0.35, [38, 35, 31], [140, 135, 126], (0.96, 0.74), 0.0, 0.8)
            .top([72, 94, 36], 0.96, 0.42)),
    ("Snowy Rock", GROUND, "stone snow winter", "Rock with snow lying on it.",
        of(A::Stone, 0.4, [50, 50, 52], [128, 127, 126], (0.94, 0.78), 0.0, 0.5)
            .top([240, 244, 250], 0.62, 0.52)),
    ("Ice", GROUND, "frozen blue winter clean", "Clear ice with white cracks.",
        of(A::Marble, 0.5, [236, 246, 250], [142, 190, 214], (0.22, 0.07), 0.0, 0.0)),

    ("Lacquered Car Paint", LAYERED, "red car clear coat flakes clean", "Metal flakes deep under a clear, glossy lacquer.",
        of(A::Noise, 0.03, [96, 6, 16], [196, 22, 34], (0.5, 0.38), 0.75, 0.0)
            .with(&[(Channel::Coat, N(1.0)), (Channel::CoatRoughness, N(0.04))])),
    ("Candy Apple", LAYERED, "red gold car lacquer clear coat clean", "Gold seen through a red lacquer.",
        even([255, 190, 96], 0.24, 1.0)
            .with(&[(Channel::Coat, N(1.0)), (Channel::CoatColor, C([226, 38, 30])), (Channel::CoatRoughness, N(0.03))])),
    ("Varnished Wood", LAYERED, "furniture instrument lacquer clear coat brown", "Warm wood under a thick varnish.",
        of(A::WoodGrain, 0.45, [84, 40, 16], [176, 96, 44], (0.62, 0.44), 0.0, 0.02)
            .with(&[(Channel::Coat, N(1.0)), (Channel::CoatColor, C([255, 226, 186])), (Channel::CoatRoughness, N(0.08))])),
    ("Velvet", LAYERED, "fabric cloth red theater", "Deep red pile that lights up at its edges.",
        even([74, 6, 18], 0.95, 0.0)
            .with(&[(Channel::Fuzz, N(1.0)), (Channel::FuzzColor, C([255, 96, 116])), (Channel::FuzzRoughness, N(0.35))])),
    ("Satin", LAYERED, "fabric cloth silk blue shiny", "Smooth cloth whose shine runs along its threads.",
        of(A::Canvas, 0.05, [34, 58, 120], [66, 98, 176], (0.42, 0.34), 0.0, 0.01)
            .with(&[(Channel::Anisotropy, N(0.7)), (Channel::Fuzz, N(0.4)), (Channel::FuzzColor, C([190, 210, 255])), (Channel::FuzzRoughness, N(0.5))])),
    ("Spun Aluminum", LAYERED, "aluminium metal lathe turned clean", "Metal turned on a lathe: its shine is drawn out.",
        even([214, 216, 219], 0.34, 1.0)
            .with(&[(Channel::Anisotropy, N(0.85))])),
    ("Heated Titanium", LAYERED, "metal rainbow exhaust anodized blue", "Titanium with the colors heat leaves on it.",
        of(A::BrushedMetal, 0.3, [150, 146, 142], [190, 186, 181], (0.36, 0.24), 1.0, 0.0)
            .with(&[(Channel::ThinFilm, N(1.0)), (Channel::ThinFilmThickness, N(0.16))])),
    ("Oil Slick", LAYERED, "rainbow black wet iridescent", "A film of oil on black: every color, and none.",
        of(A::Noise, 0.5, [8, 8, 10], [18, 18, 22], (0.16, 0.08), 0.0, 0.0)
            .with(&[(Channel::ThinFilm, N(1.0)), (Channel::ThinFilmThickness, N(0.42))])),
    ("Skin", LAYERED, "human face body pink", "Fair skin: light goes in and comes out red.",
        of(A::Noise, 0.04, [206, 146, 122], [228, 172, 148], (0.52, 0.4), 0.0, 0.03)
            .with(&[(Channel::Subsurface, N(1.0)), (Channel::SubsurfaceColor, C([236, 178, 152]))])),
    ("Candle Wax", LAYERED, "paraffin white yellow soft", "Soft wax that glows where light is behind it.",
        even([240, 224, 188], 0.42, 0.0)
            .with(&[(Channel::Subsurface, N(1.0)), (Channel::SubsurfaceColor, C([250, 232, 190]))])),
    ("Jade", LAYERED, "green stone gem polished", "Polished green stone with depth to it.",
        of(A::Marble, 0.55, [28, 92, 58], [120, 182, 134], (0.2, 0.12), 0.0, 0.0)
            .with(&[(Channel::Subsurface, N(0.8)), (Channel::SubsurfaceColor, C([96, 176, 122]))])),
    ("Clear Glass", LAYERED, "transparent window bottle clean", "Clear glass.",
        even([255, 255, 255], 0.03, 0.0)
            .with(&[(Channel::Transmission, N(1.0))])),
    ("Frosted Glass", LAYERED, "transparent window satin blasted", "Glass with a sandblasted skin.",
        of(A::Noise, 0.05, [250, 252, 253], [255, 255, 255], (0.5, 0.4), 0.0, 0.01)
            .with(&[(Channel::Transmission, N(1.0))])),
    ("Bottle Glass", LAYERED, "transparent green wine", "The green of a wine bottle.",
        even([255, 255, 255], 0.05, 0.0)
            .with(&[(Channel::Transmission, N(1.0)), (Channel::TransmissionColor, C([92, 152, 82]))])),
    ("Amber", LAYERED, "transparent resin yellow gem", "Old resin, clear and golden.",
        of(A::Marble, 0.7, [255, 255, 255], [255, 250, 240], (0.08, 0.05), 0.0, 0.0)
            .with(&[(Channel::Transmission, N(0.9)), (Channel::TransmissionColor, C([236, 146, 36])), (Channel::Subsurface, N(0.4)), (Channel::SubsurfaceColor, C([226, 132, 32]))])),
];

/// The described materials.
pub fn surfaces() -> Vec<SmartMaterial> {
    SURFACES
        .iter()
        .map(|&(name, group, tags, description, surface)| SmartMaterial {
            name,
            group,
            tags,
            description,
            make: crate::library::Make::Surface(surface),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::Workspace;

    /// A material brings the channels it needs, and takes them with it when it is undone.
    #[test]
    fn layered_materials_bring_their_channels() {
        let mut ws = Workspace::new_project("fixture:cube", 32).expect("cube");
        let before = ws.project.texture_sets[ws.active_set].channels.clone();
        let layered: Vec<&Entry> = SURFACES.iter().filter(|e| e.1 == LAYERED).collect();
        assert!(layered.len() >= 12);
        for (name, .., surface) in SURFACES {
            let layer = surface.build(&mut ws.project, name);
            let steps = ws.history.undo_len();
            ws.insert_layer(name, layer).expect("laid");
            let channels = &ws.project.texture_sets[ws.active_set].channels;
            for (c, _) in surface.more {
                assert!(!c.is_standard() && channels.contains(c), "{name}: {c:?}");
            }
            if surface.more.is_empty() {
                assert_eq!(channels, &before, "{name}");
            } else {
                let c = surface.more[0].0;
                let all = ws.evaluators[ws.active_set].composite(ws.stack(ws.active_set), c);
                let usual = c.default_value().x;
                assert!(
                    all.iter().any(|v| (v.x - usual).abs() > 0.1),
                    "{name}: {c:?}"
                );
            }
            ws.undo();
            assert_eq!(
                ws.project.texture_sets[ws.active_set].channels, before,
                "{name}"
            );
            assert_eq!(ws.history.undo_len(), steps, "{name}");
        }
    }
}
