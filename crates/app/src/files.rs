//! The window with the project's files: where each is, which moved or changed, finding them again
//! and taking changes over.

use crate::form::Form;
use cadmium_core::files::{FileState, FileUse, ProjectFile, WhenChanged};
use cadmium_core::session::Session;
use cadmium_material::space::ColorSpace;

#[derive(Debug, Default)]
pub struct FilesDialog {
    pub open: bool,
}

/// What can be done with a file that is in this state: the buttons of its row.
fn buttons(f: &ProjectFile) -> Vec<&'static str> {
    let takes_over = !matches!(f.is, FileUse::Bake(_));
    match f.state {
        Some(FileState::Changed) if takes_over => vec!["Update", "Find\u{2026}"],
        _ => vec!["Find\u{2026}"],
    }
}

impl FilesDialog {
    pub fn show(&mut self, s: &mut Session) {
        self.open = true;
        s.look_at_files();
    }

    pub fn build(&self, s: &Session) -> Form {
        let mut f = Form::default();
        let Some(ws) = &s.ws else {
            f.hint("Open a project first.");
            return f;
        };
        f.hint("The project keeps copies of its images. These files are only needed to take over changes.");
        let files = &s.files.list;
        let count = |state| files.iter().filter(|f| f.state == Some(state)).count();
        let (changed, missing) = (count(FileState::Changed), count(FileState::Missing));
        let state = if s.looking_at_files() {
            "Looking\u{2026}".to_owned()
        } else if changed + missing == 0 {
            format!("{}, unchanged", files.len())
        } else {
            format!("{}, {changed} changed, {missing} not found", files.len())
        };
        f.info("Files", &state);
        f.buttons(
            "all",
            &["Refresh", "Update images", "Find missing files\u{2026}"],
            false,
        );
        f.dropdown(
            "when",
            "On a change",
            WhenChanged::ALL.map(|w| w.label().to_owned()).to_vec(),
            WhenChanged::ALL
                .iter()
                .position(|w| *w == s.settings.when_files_change)
                .unwrap_or(0),
        );
        for (title, which) in [("Mesh", 0), ("High polys and cages", 1), ("Images", 2)] {
            let of = |f: &ProjectFile| match f.is {
                FileUse::Mesh => 0,
                FileUse::Bake(_) => 1,
                FileUse::Image(_) => 2,
            };
            let mut some = files
                .iter()
                .enumerate()
                .filter(|(_, f)| of(f) == which)
                .peekable();
            if some.peek().is_none() {
                continue;
            }
            f.section(title);
            for (i, file) in some {
                let state = file.state.map_or("", FileState::label);
                f.info(&file.name, state);
                f.hint(&file.path.display().to_string());
                f.buttons(&format!("file.{i}"), &buttons(file), true);
                let image = match file.is {
                    FileUse::Image(id) => ws.project.resource(id),
                    _ => None,
                };
                if let Some(source) = image.and_then(|r| r.source.as_ref()) {
                    let k = ColorSpace::ALL.iter().position(|c| *c == source.space);
                    let names = ColorSpace::ALL.map(|c| c.label().to_owned()).to_vec();
                    f.dropdown(&format!("space.{i}"), "Colors in", names, k.unwrap_or(0));
                }
            }
            if which == 0 {
                f.check(
                    "embed",
                    "",
                    "Store the mesh in the project",
                    ws.project.mesh.embed,
                );
                f.hint(if ws.project.mesh.embed {
                    "Off: a smaller project that needs the mesh file to open."
                } else {
                    "The project needs this file to open."
                });
            }
        }
        f
    }

    pub fn act(&mut self, s: &mut Session, id: &str, i: i32) {
        let k = i.max(0) as usize;
        match id {
            "all" if i == 0 => s.look_at_files(),
            "all" if i == 1 => {
                let images: Vec<_> = s
                    .files
                    .list
                    .iter()
                    .filter(|f| f.state == Some(FileState::Changed))
                    .filter_map(|f| match f.is {
                        FileUse::Image(id) => Some(id),
                        _ => None,
                    })
                    .collect();
                if images.is_empty() {
                    s.notify(cadmium_core::session::Level::Info, "No image has changed.");
                } else {
                    s.update_images(&images);
                }
            }
            "all" => s.find_files_dialog(),
            "when" => {
                s.settings.when_files_change = WhenChanged::ALL.get(k).copied().unwrap_or_default();
            }
            "embed" => {
                if let Some(ws) = &mut s.ws {
                    let embed = !ws.project.mesh.embed;
                    if let Err(e) = ws.embed_mesh(embed) {
                        s.notify(cadmium_core::session::Level::Error, e);
                    }
                }
            }
            _ if id.starts_with("space.") => {
                let file = id
                    .strip_prefix("space.")
                    .and_then(|n| n.parse::<usize>().ok())
                    .and_then(|n| s.files.list.get(n).cloned());
                let space = ColorSpace::ALL.get(k).copied().unwrap_or_default();
                if let Some(FileUse::Image(image)) = file.map(|f| f.is) {
                    s.set_image_space(image, space);
                }
            }
            _ => {
                let file = id
                    .strip_prefix("file.")
                    .and_then(|n| n.parse::<usize>().ok())
                    .and_then(|n| s.files.list.get(n).cloned());
                let Some(file) = file else { return };
                match buttons(&file).get(k) {
                    Some(&"Update") => s.update_file(&file),
                    Some(_) => s.find_file_dialog(&file),
                    None => {}
                }
            }
        }
    }
}
