//! How light is shown on the screen, where a file says it: a view of an OpenColorIO configuration,
//! or a look-up table. Files are read in the background.

use crate::session::{Level, Session};
use cadmium_material::display::{DisplayTable, DisplayTransform};
use cadmium_material::ocio::{Config, table_of_lut};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

/// Kinds of files light can be shown by.
pub const DISPLAY_FILES: [&str; 4] = ["ocio", "cube", "spi3d", "spi1d"];

/// How the view's light is shown on the screen: the user's settings.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DisplaySettings {
    pub transform: DisplayTransform,
    /// The file [`DisplayTransform::Table`] shows light by; a configuration's display and view
    /// (empty: its first).
    pub file: Option<PathBuf>,
    pub display: String,
    pub view: String,
}

/// One display of a configuration, with its views; those that cannot be shown say why.
pub type Displays = Vec<(String, Vec<(String, Option<String>)>)>;

/// A configuration that was read.
#[derive(Debug, Clone)]
pub struct Loaded {
    pub path: PathBuf,
    /// None: the file is a table itself.
    config: Option<Arc<Config>>,
    pub displays: Arc<Displays>,
}

/// What a table is of: file, display and view.
type Key = (PathBuf, String, String);
type Made = (Key, Result<(Option<Loaded>, Arc<DisplayTable>), String>);

/// The file light is shown by, and the table made of it.
#[derive(Debug, Default)]
pub struct DisplayStore {
    pub loaded: Option<Loaded>,
    table: Option<(Key, Arc<DisplayTable>)>,
    making: Option<Receiver<Made>>,
    /// What could not be shown: it is not tried again.
    refused: Option<Key>,
    /// Counts the tables: the renderer has this one.
    given: Option<Key>,
}

fn load(path: &Path) -> Result<Loaded, String> {
    let is_config = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("ocio"));
    if !is_config {
        return Ok(Loaded {
            path: path.to_owned(),
            config: None,
            displays: Arc::default(),
        });
    }
    let config = Config::read(path)?;
    let displays = config
        .displays
        .iter()
        .map(|(d, views)| {
            let views = views
                .iter()
                .map(|v| (v.name.clone(), config.view(d, &v.name).err()));
            (d.clone(), views.collect())
        })
        .collect();
    Ok(Loaded {
        path: path.to_owned(),
        config: Some(Arc::new(config)),
        displays: Arc::new(displays),
    })
}

/// The display and view meant by the settings' names: the first there is where there is none of
/// that name.
pub fn chosen(displays: &Displays, display: &str, view: &str) -> Option<(String, String)> {
    let can = |v: &&(String, Option<String>)| v.1.is_none();
    let named = displays.iter().find(|(d, _)| d == display);
    let (d, views) = named.or_else(|| displays.first())?;
    let named = views.iter().filter(can).find(|(v, _)| v == view);
    let (v, _) = named.or_else(|| views.iter().find(can))?;
    Some((d.clone(), v.clone()))
}

fn make(loaded: Option<Loaded>, key: &Key) -> Result<(Option<Loaded>, Arc<DisplayTable>), String> {
    let loaded = match loaded {
        Some(l) => l,
        None => load(&key.0)?,
    };
    let table = match &loaded.config {
        None => table_of_lut(&key.0)?,
        Some(c) => {
            let (d, v) =
                chosen(&loaded.displays, &key.1, &key.2).ok_or("none of its views can be shown")?;
            c.table(&d, &v)?
        }
    };
    Ok((Some(loaded), Arc::new(table)))
}

impl DisplayStore {
    /// The renderer is another: it has no table yet.
    pub(crate) fn is_new_renderer(&mut self) {
        self.given = None;
    }
}

impl Session {
    /// The file light is shown by, if it is by one: that of the settings, or the one other
    /// programs are told of by the variable `OCIO`.
    pub fn display_file(&self) -> Option<PathBuf> {
        let d = &self.settings.display;
        d.file.clone().or_else(|| {
            let path = PathBuf::from(std::env::var_os("OCIO")?);
            path.is_file().then_some(path)
        })
    }

    fn display_key(&self) -> Option<Key> {
        let d = &self.settings.display;
        if d.transform != DisplayTransform::Table {
            return None;
        }
        Some((self.display_file()?, d.display.clone(), d.view.clone()))
    }

    /// The table light is shown by, where the display is one and it is made.
    pub fn display_table(&self) -> Option<Arc<DisplayTable>> {
        let key = self.display_key()?;
        let (k, table) = self.display.table.as_ref()?;
        (*k == key).then(|| table.clone())
    }

    /// Whether a file is being read for the display.
    pub fn reading_display(&self) -> bool {
        self.display.making.is_some()
    }

    /// Reads what light is shown by, if that changed, and gives it to the renderer: called every
    /// frame.
    pub fn sync_display(&mut self) {
        let wanted = self.display_key();
        if let Some(rx) = &self.display.making {
            match rx.try_recv() {
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => self.display.making = None,
                Ok((key, made)) => {
                    self.display.making = None;
                    match made {
                        Ok((loaded, table)) => {
                            self.display.loaded = loaded;
                            self.display.table = Some((key, table));
                        }
                        Err(e) => {
                            let name = key.0.display().to_string();
                            // (Shown as it was before a file was chosen.)
                            if wanted.as_ref() == Some(&key) {
                                self.settings.display.transform = DisplayTransform::Film;
                                self.notify(Level::Error, format!("{name}: {e}."));
                            }
                            self.display.refused = Some(key);
                        }
                    }
                }
            }
        }
        let Some(key) = self.display_key() else {
            // (The next time it is chosen it may be another file.)
            self.display.refused = None;
            return;
        };
        let store = &mut self.display;
        let current = store.table.as_ref().is_some_and(|(k, _)| *k == key);
        if !current && store.making.is_none() && store.refused.as_ref() != Some(&key) {
            let (tx, rx) = channel();
            store.making = Some(rx);
            let loaded = store.loaded.clone().filter(|l| l.path == key.0);
            let waker = self.waker.clone();
            std::thread::spawn(move || {
                let made = make(loaded, &key);
                let _ = tx.send((key, made));
                waker();
            });
            return;
        }
        if current
            && store.given.as_ref() != Some(&key)
            && let (Some((_, table)), Some(renderer)) = (&store.table, &mut self.renderer)
        {
            renderer.set_display_table(table);
            store.given = Some(key);
        }
    }

    /// The display's table is ready, or cannot be made: waited for by who draws a picture.
    pub(crate) fn wait_for_display(&mut self) {
        loop {
            self.sync_display();
            if !self.reading_display() {
                self.sync_display();
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// Asks for a file to show light by.
    pub fn display_file_dialog(&mut self) {
        let mut dialog = crate::dialog::FileDialog::new()
            .set_title("Show light by a file")
            .add_filter("OpenColorIO configurations and LUTs", &DISPLAY_FILES);
        if let Some(folder) = self.display_file().as_deref().and_then(Path::parent) {
            dialog = dialog.set_directory(folder);
        }
        if let Some(path) = dialog.pick_file() {
            let d = &mut self.settings.display;
            d.file = Some(path);
            d.transform = DisplayTransform::Table;
            self.display.refused = None;
            self.display.loaded = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    const CONFIG: &str = "ocio_profile_version: 2\ndisplays:\n  Screen:\n    \
        - !<View> {name: Odd, colorspace: Odd}\n    - !<View> {name: Half, colorspace: Half}\n    \
        - !<View> {name: Raw, colorspace: Raw}\n\
        colorspaces:\n  - !<ColorSpace>\n    name: lin_rec709\n  - !<ColorSpace>\n    name: Half\n    \
        from_reference: !<MatrixTransform> {matrix: [0.5,0,0,0, 0,0.5,0,0, 0,0,0.5,0, 0,0,0,1]}\n  \
        - !<ColorSpace>\n    name: Odd\n    from_reference: !<OddTransform> {}\n  \
        - !<ColorSpace>\n    name: Raw\n    isdata: true\n";

    #[test]
    fn light_is_shown_by_a_file() {
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("config.ocio");
        std::fs::write(&path, CONFIG).expect("write");
        let mut s = Session::new(None, String::new(), Default::default(), Arc::new(|| {}));
        s.settings.display = DisplaySettings {
            transform: DisplayTransform::Table,
            file: Some(path.clone()),
            ..Default::default()
        };
        assert!(s.display_table().is_none());
        s.wait_for_display();
        // The first view that can be shown.
        let table = s.display_table().expect("made");
        let light = cadmium_material::color::srgb_to_linear(0.25);
        assert!((table.show(Vec3::splat(0.5)).x - light).abs() < 0.01);
        let loaded = s.display.loaded.clone().expect("read");
        let (name, views) = &loaded.displays[0];
        assert_eq!((name.as_str(), views.len()), ("Screen", 3));
        assert!(
            views[0]
                .1
                .as_ref()
                .is_some_and(|why| why.contains("OddTransform"))
        );
        // Another view is another table.
        s.settings.display.view = "Raw".into();
        assert!(s.display_table().is_none());
        s.wait_for_display();
        let light = cadmium_material::color::srgb_to_linear(0.5);
        let shown = s.display_table().expect("made").show(Vec3::splat(0.5)).x;
        assert!((shown - light).abs() < 0.02, "{shown} {light}");
        // A file that is none is said once, and light is shown as before.
        s.settings.display.file = Some(dir.path().join("missing.cube"));
        s.wait_for_display();
        assert_eq!(s.settings.display.transform, DisplayTransform::Film);
        assert_eq!(s.log.last().expect("said").level, Level::Error);
        // A table of its own.
        let cube = dir.path().join("invert.cube");
        std::fs::write(&cube, "LUT_1D_SIZE 2\n1 1 1\n0 0 0\n").expect("write");
        s.settings.display.file = Some(cube);
        s.settings.display.transform = DisplayTransform::Table;
        s.wait_for_display();
        let table = s.display_table().expect("made");
        assert!(table.show(Vec3::ZERO).x > 0.99 && table.show(Vec3::ONE).x < 0.01);
    }
}
