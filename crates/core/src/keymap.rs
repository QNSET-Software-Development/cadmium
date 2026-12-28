//! User-configurable keyboard shortcuts.
//!
//! Every command the keyboard can trigger is an [`Action`]. A [`Keymap`] maps actions to up to
//! [`MAX_BINDINGS`] key bindings and is persisted with the settings. Matching is *exact* (Ctrl+S
//! does not fire on Ctrl+Shift+S), so the order actions are checked in never matters.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MAX_BINDINGS: usize = 2;

/// Mouse controls are not rebindable; shells list them alongside the keymap for reference.
pub const MOUSE_CONTROLS: [(&str, &str); 6] = [
    ("Paint", "Left drag"),
    ("Orbit", "Right drag \u{b7} Alt+Left drag"),
    ("Pan", "Middle drag \u{b7} Shift+Right drag"),
    ("Zoom", "Mouse wheel"),
    ("Rotate the light", "Ctrl+Right drag"),
    ("Brush size", "Ctrl+Mouse wheel"),
];

/// A key that shortcuts can use, independent of the UI toolkit. Its name (stored in settings)
/// matches the names earlier versions stored.
macro_rules! keys {
    ($($v:ident => $name:literal, $symbol:literal;)*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum Key {
            $($v,)*
        }

        impl Key {
            pub const ALL: &'static [Key] = &[$(Key::$v,)*];

            /// The stored name, e.g. `OpenBracket`.
            pub fn name(self) -> &'static str {
                match self {
                    $(Key::$v => $name,)*
                }
            }

            /// What a menu shows for the key, e.g. `[`.
            pub fn symbol(self) -> &'static str {
                match self {
                    $(Key::$v => $symbol,)*
                }
            }

            pub fn from_name(name: &str) -> Option<Key> {
                match name {
                    $($name => Some(Key::$v),)*
                    _ => None,
                }
            }
        }
    };
}

keys! {
    ArrowDown => "Down", "Down"; ArrowLeft => "Left", "Left"; ArrowRight => "Right", "Right";
    ArrowUp => "Up", "Up"; Escape => "Escape", "Esc"; Tab => "Tab", "Tab";
    Backspace => "Backspace", "Backspace"; Enter => "Enter", "Enter"; Insert => "Insert", "Insert";
    Delete => "Delete", "Del"; Home => "Home", "Home"; End => "End", "End";
    PageUp => "PageUp", "PgUp"; PageDown => "PageDown", "PgDn"; Space => "Space", "Space";
    Comma => "Comma", ","; Minus => "Minus", "-"; Period => "Period", ".";
    Plus => "Plus", "+"; Equals => "Equals", "="; Semicolon => "Semicolon", ";";
    Backslash => "Backslash", "\\"; Slash => "Slash", "/"; OpenBracket => "OpenBracket", "[";
    CloseBracket => "CloseBracket", "]"; Backtick => "Backtick", "`"; Quote => "Quote", "'";
    Num0 => "0", "0"; Num1 => "1", "1"; Num2 => "2", "2"; Num3 => "3", "3"; Num4 => "4", "4";
    Num5 => "5", "5"; Num6 => "6", "6"; Num7 => "7", "7"; Num8 => "8", "8"; Num9 => "9", "9";
    A => "A", "A"; B => "B", "B"; C => "C", "C"; D => "D", "D"; E => "E", "E"; F => "F", "F";
    G => "G", "G"; H => "H", "H"; I => "I", "I"; J => "J", "J"; K => "K", "K"; L => "L", "L";
    M => "M", "M"; N => "N", "N"; O => "O", "O"; P => "P", "P"; Q => "Q", "Q"; R => "R", "R";
    S => "S", "S"; T => "T", "T"; U => "U", "U"; V => "V", "V"; W => "W", "W"; X => "X", "X";
    Y => "Y", "Y"; Z => "Z", "Z"; F1 => "F1", "F1"; F2 => "F2", "F2"; F3 => "F3", "F3";
    F4 => "F4", "F4"; F5 => "F5", "F5"; F6 => "F6", "F6"; F7 => "F7", "F7"; F8 => "F8", "F8";
    F9 => "F9", "F9"; F10 => "F10", "F10"; F11 => "F11", "F11"; F12 => "F12", "F12";
}

/// Modifier keys held with a key. `command` is the platform command key (Ctrl, or Cmd on
/// macOS).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Modifiers {
    pub command: bool,
    pub shift: bool,
    pub alt: bool,
}

impl Modifiers {
    pub const NONE: Modifiers = Modifiers {
        command: false,
        shift: false,
        alt: false,
    };
}

/// A key press, as the UI reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyPress {
    pub key: Key,
    pub modifiers: Modifiers,
    /// Auto-repeat while held.
    pub repeat: bool,
}

/// A command that can be bound to keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Action {
    NewFromMesh,
    ReplaceMesh,
    ImportMaterial,
    OpenProject,
    Save,
    SaveAs,
    ExportTextures,
    ExportModel,
    ProjectFiles,
    GraphEditor,
    Preferences,
    Undo,
    Redo,
    AddPaintLayer,
    AddFillLayer,
    AddTextDecal,
    AddDecal,
    AddGroup,
    CopyLayers,
    CutLayers,
    PasteLayers,
    /// Pastes copies that follow the copied layers.
    PasteLinked,
    DuplicateLayers,
    DeleteLayers,
    GroupLayers,
    /// The selected layers alone, or everything again.
    SoloLayers,
    LockLayers,
    FlattenLayers,
    ToolPaint,
    ToolErase,
    ToolProjection,
    ToolPolygonFill,
    ToolSmudge,
    ToolClone,
    ToolBlur,
    ToolPath,
    ToolParticles,
    /// Path tool: ends the path being made, so the next click starts another.
    PathFinish,
    /// Path tool: removes the selected point of the path.
    PathDeletePoint,
    ToolEyedropper,
    PreviousTool,
    NextTool,
    /// Held: drag to move the projection or stencil image, right-drag to rotate it, scroll to
    /// scale it.
    TransformImage,
    BrushSmaller,
    BrushLarger,
    SwapMaskColor,
    /// Paints the quick mask, or goes back to the layer with the mask left on.
    QuickMask,
    QuickMaskInvert,
    QuickMaskClear,
    FrameModel,
    ToggleGrid,
    ToggleWireframe,
    ToggleShadows,
    /// The 3D view follows the light while nothing changes.
    TogglePathTracing,
    SavePicture,
    TogglePerspective,
    ViewFront,
    ViewBack,
    ViewLeft,
    ViewRight,
    ViewTop,
    ViewBottom,
    SaveCamera,
    /// The object of the mesh under the pointer.
    HidePart,
    IsolatePart,
    /// The active Texture Set alone, or all of them again.
    IsolateSet,
    ShowAllParts,
    ViewMaterial,
    ViewBaseColor,
    ViewRoughness,
    ViewMetallic,
    ViewNormal,
    ViewUvChecker,
    ViewUvLayout,
    ZoomIn,
    ZoomOut,
    ZoomReset,
    ShowShortcuts,
    FindCommand,
}

impl Action {
    pub const ALL: [Action; 79] = [
        Action::NewFromMesh,
        Action::ReplaceMesh,
        Action::ImportMaterial,
        Action::OpenProject,
        Action::Save,
        Action::SaveAs,
        Action::ExportTextures,
        Action::ExportModel,
        Action::ProjectFiles,
        Action::GraphEditor,
        Action::Preferences,
        Action::Undo,
        Action::Redo,
        Action::AddPaintLayer,
        Action::AddFillLayer,
        Action::AddTextDecal,
        Action::AddDecal,
        Action::AddGroup,
        Action::CopyLayers,
        Action::CutLayers,
        Action::PasteLayers,
        Action::PasteLinked,
        Action::DuplicateLayers,
        Action::DeleteLayers,
        Action::GroupLayers,
        Action::SoloLayers,
        Action::LockLayers,
        Action::FlattenLayers,
        Action::ToolPaint,
        Action::ToolErase,
        Action::ToolProjection,
        Action::ToolPolygonFill,
        Action::ToolSmudge,
        Action::ToolClone,
        Action::ToolBlur,
        Action::ToolPath,
        Action::ToolParticles,
        Action::PathFinish,
        Action::PathDeletePoint,
        Action::ToolEyedropper,
        Action::PreviousTool,
        Action::NextTool,
        Action::TransformImage,
        Action::BrushSmaller,
        Action::BrushLarger,
        Action::SwapMaskColor,
        Action::QuickMask,
        Action::QuickMaskInvert,
        Action::QuickMaskClear,
        Action::FrameModel,
        Action::ToggleGrid,
        Action::ToggleWireframe,
        Action::ToggleShadows,
        Action::TogglePathTracing,
        Action::SavePicture,
        Action::TogglePerspective,
        Action::ViewFront,
        Action::ViewBack,
        Action::ViewLeft,
        Action::ViewRight,
        Action::ViewTop,
        Action::ViewBottom,
        Action::SaveCamera,
        Action::HidePart,
        Action::IsolatePart,
        Action::IsolateSet,
        Action::ShowAllParts,
        Action::ViewMaterial,
        Action::ViewBaseColor,
        Action::ViewRoughness,
        Action::ViewMetallic,
        Action::ViewNormal,
        Action::ViewUvChecker,
        Action::ViewUvLayout,
        Action::ZoomIn,
        Action::ZoomOut,
        Action::ZoomReset,
        Action::ShowShortcuts,
        Action::FindCommand,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Action::NewFromMesh => "New project from mesh",
            Action::ReplaceMesh => "Replace the project's mesh",
            Action::ImportMaterial => "Import material",
            Action::OpenProject => "Open project",
            Action::Save => "Save",
            Action::SaveAs => "Save as",
            Action::ExportTextures => "Export textures",
            Action::ExportModel => "Export the model",
            Action::ProjectFiles => "Project files",
            Action::GraphEditor => "Show or hide the graph editor",
            Action::Preferences => "Preferences",
            Action::Undo => "Undo",
            Action::Redo => "Redo",
            Action::AddPaintLayer => "New paint layer",
            Action::AddFillLayer => "New fill layer",
            Action::AddTextDecal => "New text",
            Action::AddDecal => "New decal from an image or SVG file",
            Action::AddGroup => "New group",
            Action::CopyLayers => "Copy layers",
            Action::CutLayers => "Cut layers",
            Action::PasteLayers => "Paste layers",
            Action::PasteLinked => "Paste as linked copies",
            Action::DuplicateLayers => "Duplicate layers",
            Action::DeleteLayers => "Delete layers",
            Action::GroupLayers => "Group selected layers",
            Action::SoloLayers => "Show only the selected layers",
            Action::LockLayers => "Lock or unlock layers",
            Action::FlattenLayers => "Flattened copy",
            Action::ToolPaint => "Paint tool",
            Action::ToolErase => "Erase tool",
            Action::ToolProjection => "Projection tool",
            Action::ToolPolygonFill => "Polygon fill tool",
            Action::ToolSmudge => "Smudge tool",
            Action::ToolClone => "Clone tool",
            Action::ToolBlur => "Blur tool",
            Action::ToolPath => "Path tool",
            Action::ToolParticles => "Particle brush",
            Action::PathFinish => "Finish the path",
            Action::PathDeletePoint => "Delete the path's selected point",
            Action::ToolEyedropper => "Eyedropper tool",
            Action::PreviousTool => "Previous tool",
            Action::NextTool => "Next tool",
            Action::TransformImage => "Move/rotate/scale projection or stencil (hold)",
            Action::BrushSmaller => "Smaller brush",
            Action::BrushLarger => "Larger brush",
            Action::SwapMaskColor => "Swap mask paint (white/black)",
            Action::QuickMask => "Paint quick mask / done",
            Action::QuickMaskInvert => "Invert the quick mask",
            Action::QuickMaskClear => "Clear the quick mask",
            Action::FrameModel => "Frame model",
            Action::ToggleGrid => "Toggle ground grid",
            Action::ToggleWireframe => "Toggle wireframe",
            Action::ToggleShadows => "Toggle shadows",
            Action::TogglePathTracing => "Toggle path tracing",
            Action::SavePicture => "Save image of the view",
            Action::TogglePerspective => "Perspective / orthographic",
            Action::ViewFront => "Look from the front",
            Action::ViewBack => "Look from the back",
            Action::ViewLeft => "Look from the left",
            Action::ViewRight => "Look from the right",
            Action::ViewTop => "Look from above",
            Action::ViewBottom => "Look from below",
            Action::SaveCamera => "Save the view as a camera",
            Action::HidePart => "Hide the part under the pointer",
            Action::IsolatePart => "Show only the part under the pointer",
            Action::IsolateSet => "Show only the active Texture Set",
            Action::ShowAllParts => "Show all parts",
            Action::ViewMaterial => "View: Material",
            Action::ViewBaseColor => "View: Base Color",
            Action::ViewRoughness => "View: Roughness",
            Action::ViewMetallic => "View: Metallic",
            Action::ViewNormal => "View: Normal",
            Action::ViewUvChecker => "View: UV Checker",
            Action::ViewUvLayout => "View: UV Layout",
            Action::ZoomIn => "Interface: zoom in",
            Action::ZoomOut => "Interface: zoom out",
            Action::ZoomReset => "Interface: actual size",
            Action::ShowShortcuts => "Shortcut reference",
            Action::FindCommand => "Find a command",
        }
    }

    pub fn category(self) -> &'static str {
        use Action::*;
        match self {
            NewFromMesh | ReplaceMesh | ImportMaterial | OpenProject | Save | SaveAs
            | ExportTextures | ExportModel | ProjectFiles | Preferences => "File",
            Undo | Redo | AddPaintLayer | AddFillLayer | AddTextDecal | AddDecal | AddGroup
            | CopyLayers | CutLayers | PasteLayers | PasteLinked | DuplicateLayers
            | DeleteLayers | GroupLayers | SoloLayers | LockLayers | FlattenLayers => "Edit",
            ToolPaint | ToolErase | ToolProjection | ToolPolygonFill | ToolSmudge | ToolClone
            | ToolBlur | ToolPath | ToolParticles | PathFinish | PathDeletePoint
            | ToolEyedropper | PreviousTool | NextTool | TransformImage | BrushSmaller
            | BrushLarger | SwapMaskColor | QuickMask | QuickMaskInvert | QuickMaskClear => "Tools",
            FrameModel | ToggleGrid | ToggleWireframe | ToggleShadows | TogglePerspective
            | ViewFront | ViewBack | ViewLeft | ViewRight | ViewTop | ViewBottom | SaveCamera
            | HidePart | IsolatePart | IsolateSet | ShowAllParts | ViewMaterial | ViewBaseColor
            | ViewRoughness | ViewMetallic | ViewNormal | ViewUvChecker | ViewUvLayout
            | GraphEditor | TogglePathTracing | SavePicture => "Viewport",
            ZoomIn | ZoomOut | ZoomReset => "Interface",
            ShowShortcuts | FindCommand => "Help",
        }
    }

    /// Actions that repeat while the key is held.
    pub fn repeats(self) -> bool {
        matches!(
            self,
            Action::BrushSmaller | Action::BrushLarger | Action::Undo | Action::Redo
        )
    }

    /// Shortcuts that edit text themselves must not be stolen from a focused text field.
    pub fn yields_to_text_input(self, binding: &Binding) -> bool {
        // Plain keys type characters; Ctrl+Z/Y are the text field's own undo/redo, and
        // (Ctrl+)arrows, Home and End move its cursor.
        let navigation = matches!(
            binding.key,
            Key::ArrowLeft | Key::ArrowRight | Key::ArrowUp | Key::ArrowDown | Key::Home | Key::End
        );
        let editing = matches!(
            self,
            Action::Undo
                | Action::Redo
                | Action::CopyLayers
                | Action::CutLayers
                | Action::PasteLayers
                | Action::PasteLinked
        );
        !binding.ctrl && !binding.alt || navigation || editing
    }

    pub fn defaults(self) -> Vec<Binding> {
        use Action::*;
        let c = |k| Binding::new(true, false, false, k);
        let cs = |k| Binding::new(true, true, false, k);
        let p = |k| Binding::new(false, false, false, k);
        match self {
            NewFromMesh => vec![c(Key::N)],
            // (Rare, and not to be done by a slip of the hand: from the menu, unless bound.)
            ReplaceMesh | ImportMaterial => vec![],
            OpenProject => vec![c(Key::O)],
            Save => vec![c(Key::S)],
            SaveAs => vec![cs(Key::S)],
            ExportTextures => vec![c(Key::E)],
            ExportModel => vec![cs(Key::E)],
            ProjectFiles => vec![],
            GraphEditor => vec![Binding::new(false, true, false, Key::G)],
            Preferences => vec![c(Key::Comma)],
            Undo => vec![c(Key::Z)],
            Redo => vec![cs(Key::Z), c(Key::Y)],
            AddPaintLayer => vec![cs(Key::N)],
            AddFillLayer => vec![cs(Key::F)],
            AddTextDecal => vec![c(Key::T)],
            AddGroup => vec![c(Key::G)],
            CopyLayers => vec![c(Key::C)],
            CutLayers => vec![c(Key::X)],
            PasteLayers => vec![c(Key::V)],
            PasteLinked => vec![cs(Key::V)],
            DuplicateLayers => vec![c(Key::D)],
            DeleteLayers => vec![p(Key::Delete)],
            GroupLayers => vec![cs(Key::G)],
            SoloLayers => vec![Binding::new(false, false, true, Key::S)],
            AddDecal | LockLayers | FlattenLayers => vec![],
            ToolPaint => vec![p(Key::B)],
            ToolErase => vec![p(Key::E)],
            ToolProjection => vec![p(Key::P)],
            ToolPolygonFill => vec![p(Key::Q)],
            ToolSmudge => vec![p(Key::M)],
            ToolClone => vec![p(Key::C)],
            ToolBlur => vec![p(Key::R)],
            ToolPath => vec![p(Key::A)],
            ToolParticles => vec![p(Key::K)],
            PathFinish => vec![p(Key::Enter), p(Key::Escape)],
            PathDeletePoint => vec![p(Key::Backspace)],
            ToolEyedropper => vec![p(Key::I)],
            PreviousTool => vec![c(Key::ArrowLeft)],
            NextTool => vec![c(Key::ArrowRight)],
            TransformImage => vec![p(Key::S)],
            BrushSmaller => vec![p(Key::OpenBracket)],
            BrushLarger => vec![p(Key::CloseBracket)],
            SwapMaskColor => vec![p(Key::X)],
            QuickMask => vec![p(Key::Y)],
            QuickMaskInvert => vec![Binding::new(false, true, false, Key::Y)],
            QuickMaskClear => vec![cs(Key::Y)],
            FrameModel => vec![p(Key::F)],
            ToggleGrid => vec![p(Key::G)],
            ToggleWireframe => vec![p(Key::W)],
            ToggleShadows => vec![p(Key::L)],
            TogglePathTracing => vec![Binding::new(false, true, false, Key::L)],
            SavePicture => vec![],
            TogglePerspective => vec![p(Key::F5)],
            ViewFront => vec![c(Key::Num1)],
            ViewBack => vec![c(Key::Num2)],
            ViewLeft => vec![c(Key::Num3)],
            ViewRight => vec![c(Key::Num4)],
            ViewTop => vec![c(Key::Num5)],
            ViewBottom => vec![c(Key::Num6)],
            SaveCamera => vec![],
            HidePart => vec![p(Key::H)],
            IsolatePart => vec![Binding::new(false, true, false, Key::H)],
            IsolateSet => vec![Binding::new(false, false, true, Key::Q)],
            ShowAllParts => vec![Binding::new(false, false, true, Key::H)],
            ViewMaterial => vec![p(Key::Num1)],
            ViewBaseColor => vec![p(Key::Num2)],
            ViewRoughness => vec![p(Key::Num3)],
            ViewMetallic => vec![p(Key::Num4)],
            ViewNormal => vec![p(Key::Num5)],
            ViewUvChecker => vec![p(Key::Num6)],
            ViewUvLayout => vec![p(Key::Num7)],
            ZoomIn => vec![c(Key::Equals), c(Key::Plus)],
            ZoomOut => vec![c(Key::Minus)],
            ZoomReset => vec![c(Key::Num0)],
            ShowShortcuts => vec![p(Key::F1)],
            FindCommand => vec![c(Key::K)],
        }
    }
}

/// One key combination. `ctrl` means the platform command key (Ctrl, or Cmd on macOS).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Binding {
    pub ctrl: bool,
    pub shift: bool,
    pub alt: bool,
    /// Stored by name so the file stays readable.
    #[serde(with = "key_name")]
    pub key: Key,
}

impl Binding {
    pub fn new(ctrl: bool, shift: bool, alt: bool, key: Key) -> Self {
        Binding {
            ctrl,
            shift,
            alt,
            key,
        }
    }

    pub fn modifiers(&self) -> Modifiers {
        Modifiers {
            command: self.ctrl,
            shift: self.shift,
            alt: self.alt,
        }
    }

    /// Builds a binding from a key event. Returns `None` for keys that cannot be bound.
    pub fn from_event(key: Key, modifiers: Modifiers) -> Option<Self> {
        Some(Binding::new(
            modifiers.command,
            modifiers.shift,
            modifiers.alt,
            key,
        ))
    }

    /// Exact match: Ctrl+S does not match Ctrl+Shift+S.
    pub fn matches(&self, key: Key, modifiers: Modifiers) -> bool {
        self.key == key && modifiers == self.modifiers()
    }

    /// Human-readable text, e.g. "Ctrl+Shift+S".
    pub fn text(&self) -> String {
        let mut t = String::new();
        if self.ctrl {
            t.push_str(if cfg!(target_os = "macos") {
                "Cmd+"
            } else {
                "Ctrl+"
            });
        }
        if self.alt {
            t.push_str("Alt+");
        }
        if self.shift {
            t.push_str("Shift+");
        }
        t.push_str(self.key.symbol());
        t
    }
}

mod key_name {
    use super::Key;
    use serde::{Deserialize, Deserializer, Serializer, de::Error};

    pub fn serialize<S: Serializer>(key: &Key, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(key.name())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Key, D::Error> {
        let name = String::deserialize(d)?;
        Key::from_name(&name).ok_or_else(|| D::Error::custom(format!("unknown key `{name}`")))
    }
}

/// The user's shortcut configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "StoredKeymap", into = "StoredKeymap")]
pub struct Keymap {
    bindings: BTreeMap<Action, Vec<Binding>>,
    /// The shortcuts the user gave entries of plugins (`plugin/entry`), or took from them.
    plugins: BTreeMap<String, Option<Binding>>,
}

/// How entries of plugins stand among the stored actions.
const PLUGIN: &str = "plugin:";

/// Persisted form: tolerates unknown actions and malformed entries from other versions.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct StoredKeymap(BTreeMap<String, Vec<serde_json::Value>>);

impl From<StoredKeymap> for Keymap {
    fn from(stored: StoredKeymap) -> Self {
        let mut map = Keymap::default();
        for action in Action::ALL {
            let name = format!("{action:?}");
            // Actions absent from the stored map keep their defaults (e.g. added in a newer
            // version); present ones use exactly what was stored, even if empty.
            if let Some(values) = stored.0.get(&name) {
                let parsed = values
                    .iter()
                    .filter_map(|v| serde_json::from_value::<Binding>(v.clone()).ok())
                    .take(MAX_BINDINGS)
                    .collect();
                map.bindings.insert(action, parsed);
            }
        }
        for (name, values) in stored.0 {
            if let Some(entry) = name.strip_prefix(PLUGIN) {
                let binding = values.into_iter().next();
                let binding = binding.and_then(|v| serde_json::from_value(v).ok());
                map.plugins.insert(entry.to_owned(), binding);
            }
        }
        map
    }
}

impl From<Keymap> for StoredKeymap {
    fn from(map: Keymap) -> Self {
        let stored = |b: &[Binding]| {
            b.iter()
                .filter_map(|x| serde_json::to_value(x).ok())
                .collect()
        };
        let own = map
            .bindings
            .iter()
            .map(|(a, b)| (format!("{a:?}"), stored(b)));
        let plugins = map
            .plugins
            .iter()
            .map(|(entry, b)| (format!("{PLUGIN}{entry}"), stored(b.as_slice())));
        StoredKeymap(own.chain(plugins).collect())
    }
}

impl Default for Keymap {
    fn default() -> Self {
        Keymap {
            bindings: Action::ALL.iter().map(|&a| (a, a.defaults())).collect(),
            plugins: BTreeMap::new(),
        }
    }
}

impl Keymap {
    pub fn bindings(&self, action: Action) -> &[Binding] {
        self.bindings.get(&action).map_or(&[], Vec::as_slice)
    }

    pub fn is_default(&self, action: Action) -> bool {
        self.bindings(action) == action.defaults().as_slice()
    }

    /// The other action already using `binding`, if any.
    pub fn conflict(&self, binding: &Binding, except: Action) -> Option<Action> {
        Action::ALL
            .into_iter()
            .find(|&a| a != except && self.bindings(a).contains(binding))
    }

    /// Sets binding `slot` of `action`, removing the same combination from any other action
    /// (each combination triggers exactly one action). Returns the action it was taken from.
    pub fn assign(&mut self, action: Action, slot: usize, binding: Binding) -> Option<Action> {
        let taken_from = self.conflict(&binding, action);
        if let Some(other) = taken_from
            && let Some(list) = self.bindings.get_mut(&other)
        {
            list.retain(|b| *b != binding);
        }
        // (An entry of a plugin loses it too.)
        for b in self.plugins.values_mut() {
            *b = b.filter(|b| *b != binding);
        }
        let list = self.bindings.entry(action).or_default();
        list.retain(|b| *b != binding);
        if slot < list.len() {
            list[slot] = binding;
        } else if list.len() < MAX_BINDINGS {
            list.push(binding);
        }
        taken_from
    }

    /// The shortcut of entry `entry` (`plugin/name`) of a plugin that asks for `wanted`: what the
    /// user chose, or what it asks for when no command of Cadmium's has it.
    pub fn plugin_binding(&self, entry: &str, wanted: Option<Binding>) -> Option<Binding> {
        let binding = match self.plugins.get(entry) {
            Some(chosen) => *chosen,
            None => wanted,
        };
        binding.filter(|b| !Action::ALL.iter().any(|&a| self.bindings(a).contains(b)))
    }

    /// Gives entry `entry` of a plugin a shortcut, or none; it is taken from whatever had it.
    /// Returns the action that lost it.
    pub fn assign_plugin(&mut self, entry: &str, binding: Option<Binding>) -> Option<Action> {
        let mut lost = None;
        if let Some(binding) = binding {
            for action in Action::ALL {
                if let Some(list) = self.bindings.get_mut(&action)
                    && list.contains(&binding)
                {
                    list.retain(|b| *b != binding);
                    lost = lost.or(Some(action));
                }
            }
            for b in self.plugins.values_mut() {
                *b = b.filter(|b| *b != binding);
            }
        }
        self.plugins.insert(entry.to_owned(), binding);
        lost
    }

    /// Entry `entry` of a plugin has the shortcut it asks for again.
    pub fn reset_plugin(&mut self, entry: &str) {
        self.plugins.remove(entry);
    }

    pub fn clear(&mut self, action: Action, slot: usize) {
        if let Some(list) = self.bindings.get_mut(&action)
            && slot < list.len()
        {
            list.remove(slot);
        }
    }

    pub fn reset(&mut self, action: Action) {
        self.bindings.insert(action, action.defaults());
    }

    pub fn reset_all(&mut self) {
        *self = Keymap::default();
    }

    /// Display text of the first binding, for menus and tooltips.
    pub fn text(&self, action: Action) -> Option<String> {
        self.bindings(action).first().map(Binding::text)
    }

    /// The action a key press triggers, if any. `text_focus` is true while a text field has
    /// keyboard focus; plain-key shortcuts are then left for typing. Held keys repeat only
    /// actions that repeat.
    pub fn triggered(&self, press: KeyPress, text_focus: bool) -> Option<Action> {
        for action in Action::ALL {
            for binding in self.bindings(action) {
                if binding.matches(press.key, press.modifiers) {
                    if (text_focus && action.yields_to_text_input(binding))
                        || (press.repeat && !action.repeats())
                    {
                        return None;
                    }
                    return Some(action);
                }
            }
        }
        None
    }

    /// Whether a binding of `action` is held, given the keys held down and the modifiers.
    pub fn held(&self, action: Action, down: impl Fn(Key) -> bool, modifiers: Modifiers) -> bool {
        self.bindings(action)
            .iter()
            .any(|b| down(b.key) && b.matches(b.key, modifiers))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_have_no_conflicts() {
        let map = Keymap::default();
        for a in Action::ALL {
            for b in map.bindings(a) {
                assert_eq!(map.conflict(b, a), None, "{a:?} {b:?}");
            }
        }
    }

    #[test]
    fn matching_is_exact() {
        let save = Binding::new(true, false, false, Key::S);
        let command = Modifiers {
            command: true,
            ..Modifiers::NONE
        };
        assert!(save.matches(Key::S, command));
        assert!(!save.matches(
            Key::S,
            Modifiers {
                shift: true,
                ..command
            }
        ));
        assert!(!save.matches(Key::S, Modifiers::NONE));
        let named = if cfg!(target_os = "macos") {
            "Cmd+S"
        } else {
            "Ctrl+S"
        };
        assert_eq!(save.text(), named);
        assert_eq!(
            Binding::new(false, false, false, Key::OpenBracket).text(),
            "["
        );
    }

    #[test]
    fn entries_of_plugins_have_shortcuts() {
        let mut map = Keymap::default();
        let free = Binding::new(true, true, true, Key::F9);
        let save = map.bindings(Action::Save)[0];
        // What a plugin asks for, unless one of Cadmium's commands has it.
        assert_eq!(map.plugin_binding("a.b/Go", Some(free)), Some(free));
        assert_eq!(map.plugin_binding("a.b/Go", Some(save)), None);
        assert_eq!(map.plugin_binding("a.b/Go", None), None);
        // The user's choice goes before it, and takes the keys from whatever had them.
        assert_eq!(map.assign_plugin("a.b/Go", Some(save)), Some(Action::Save));
        assert!(!map.bindings(Action::Save).contains(&save));
        assert_eq!(map.plugin_binding("a.b/Go", Some(free)), Some(save));
        assert_eq!(map.assign_plugin("a.b/Other", Some(save)), None);
        assert_eq!(map.plugin_binding("a.b/Go", Some(free)), None);
        // Kept with the settings, the one that has none too.
        let text = serde_json::to_string(&map).expect("json");
        let mut read: Keymap = serde_json::from_str(&text).expect("read");
        assert_eq!(read, map);
        // A command takes them back, and an entry can have what it asks for again.
        read.assign(Action::Save, 0, save);
        assert_eq!(read.plugin_binding("a.b/Other", None), None);
        read.reset_plugin("a.b/Go");
        assert_eq!(read.plugin_binding("a.b/Go", Some(free)), Some(free));
    }

    #[test]
    fn key_names_round_trip() {
        for &k in Key::ALL {
            assert_eq!(Key::from_name(k.name()), Some(k));
        }
    }

    #[test]
    fn repeats_and_text_focus() {
        let map = Keymap::default();
        let press = |key, repeat| KeyPress {
            key,
            modifiers: Modifiers::NONE,
            repeat,
        };
        assert_eq!(
            map.triggered(press(Key::B, false), false),
            Some(Action::ToolPaint)
        );
        assert_eq!(map.triggered(press(Key::B, true), false), None);
        assert_eq!(map.triggered(press(Key::B, false), true), None);
        assert_eq!(
            map.triggered(press(Key::OpenBracket, true), false),
            Some(Action::BrushSmaller)
        );
    }

    #[test]
    fn ctrl_arrows_switch_tools_except_in_text_fields() {
        let map = Keymap::default();
        let ctrl = |key| KeyPress {
            key,
            modifiers: Modifiers {
                command: true,
                ..Modifiers::NONE
            },
            repeat: false,
        };
        assert_eq!(
            map.triggered(ctrl(Key::ArrowLeft), false),
            Some(Action::PreviousTool)
        );
        assert_eq!(
            map.triggered(ctrl(Key::ArrowRight), false),
            Some(Action::NextTool)
        );
        // In a text field Ctrl+arrows move the cursor by words.
        assert_eq!(map.triggered(ctrl(Key::ArrowRight), true), None);
        // Other Ctrl shortcuts still work there.
        assert_eq!(map.triggered(ctrl(Key::S), true), Some(Action::Save));
    }

    #[test]
    fn assigning_a_used_combination_moves_it() {
        let mut map = Keymap::default();
        let b = Binding::new(false, false, false, Key::B);
        let taken = map.assign(Action::ToggleGrid, 0, b);
        assert_eq!(taken, Some(Action::ToolPaint));
        assert!(map.bindings(Action::ToolPaint).is_empty());
        assert_eq!(map.bindings(Action::ToggleGrid), &[b]);
        map.reset(Action::ToolPaint);
        assert_eq!(map.bindings(Action::ToolPaint), &[b]);
    }

    #[test]
    fn second_slot_and_clear() {
        let mut map = Keymap::default();
        let extra = Binding::new(false, true, false, Key::P);
        map.assign(Action::ToolPaint, 1, extra);
        assert_eq!(map.bindings(Action::ToolPaint).len(), 2);
        map.clear(Action::ToolPaint, 0);
        assert_eq!(map.bindings(Action::ToolPaint), &[extra]);
        assert!(!map.is_default(Action::ToolPaint));
    }

    #[test]
    fn persists_and_tolerates_bad_entries() {
        let mut map = Keymap::default();
        map.assign(Action::Save, 0, Binding::new(true, false, true, Key::S));
        map.clear(Action::ToggleGrid, 0);
        let json = serde_json::to_string(&map).expect("serialize");
        assert!(json.contains("\"key\":\"S\""), "{json}");
        let back: Keymap = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, map);

        // Unknown actions and keys are ignored; missing actions fall back to defaults.
        let odd: Keymap = serde_json::from_str(r#"{"FutureAction":[{"ctrl":true,"shift":false,"alt":false,"key":"Q"}],"Save":[{"ctrl":true,"shift":false,"alt":false,"key":"NoSuchKey"}]}"#).expect("deserialize");
        assert!(odd.bindings(Action::Save).is_empty());
        assert!(odd.is_default(Action::Undo));
    }
}
