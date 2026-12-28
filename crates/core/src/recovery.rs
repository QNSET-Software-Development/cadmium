//! Autosave and crash recovery.
//!
//! Each running Cadmium holds a *session marker* in the recovery folder: a file locked for the
//! life of the process, which the operating system unlocks when the process ends, cleanly or
//! not. A marker that can be locked at startup belongs to a session that died without closing:
//! its autosaves are offered for recovery.
//!
//! Autosaves are full project packages written with the project's atomic writer to rotating
//! slots (`<session>-<project>-<slot>.cdproj`), each with a small JSON note naming the project's
//! real location. The project file itself is only written when the artist saves. A clean exit
//! removes the session's marker and autosaves.

use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// What an autosave records about the project it saved.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutosaveNote {
    /// Where the project lives (`None`: never saved).
    pub project_path: Option<PathBuf>,
    /// The project's display name.
    pub name: String,
}

/// An autosave left by a session that did not close cleanly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Recoverable {
    pub file: PathBuf,
    pub note: AutosaveNote,
    pub saved: SystemTime,
    /// The project's own file was written after it: it may well hold more.
    pub saved_since: bool,
    /// The file-name prefix shared by this project's autosaves in its session.
    group: String,
}

/// This process's recovery session.
#[derive(Debug)]
pub struct Recovery {
    dir: PathBuf,
    id: String,
    /// Held locked for the life of the session.
    marker: Option<File>,
    /// Next autosave slot per project (its name and place).
    slots: std::collections::HashMap<String, usize>,
}

const MARKER_PREFIX: &str = "session-";
const MARKER_EXT: &str = "lock";
const NOTE_EXT: &str = "json";

/// File-name-safe form of a project name.
fn sanitize(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(40)
        .collect();
    if s.is_empty() { "untitled".into() } else { s }
}

/// What the autosaves of a project are called in their session: two of one name, or whose names
/// begin alike, are told apart by where they are.
fn slot_name(name: &str, path: Option<&Path>) -> String {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (name, path).hash(&mut hasher);
    format!("{}-{:08x}", sanitize(name), hasher.finish() as u32)
}

/// Whether `path` is an autosave: a project file, under the current name or a former one
/// (autosaves carried over from Firefly are `.ffproj`).
fn is_autosave(path: &Path) -> bool {
    cadmium_project_io::is_project_path(path)
}

/// Removes the autosaves in `dir`, and their notes, whose file names are `meant`.
fn remove_autosaves(dir: &Path, meant: impl Fn(&str) -> bool) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let ours =
            is_autosave(&path) || path.extension().and_then(|e| e.to_str()) == Some(NOTE_EXT);
        let name = path.file_name().and_then(|n| n.to_str());
        if ours && name.is_some_and(&meant) {
            let _ = std::fs::remove_file(&path);
        }
    }
}

impl Recovery {
    /// The recovery folder in the application's data directory.
    pub fn default_dir() -> Option<PathBuf> {
        crate::storage_dir(crate::APP_NAME).map(|d| d.join("recovery"))
    }

    /// Starts a session in `dir`: returns it with the autosaves of sessions that ended without
    /// closing (newest first, one per project). They stay on disk, and are offered again at the
    /// next start, until recovered or discarded.
    pub fn start(dir: &Path) -> std::io::Result<(Recovery, Vec<Recoverable>)> {
        std::fs::create_dir_all(dir)?;
        let mut crashed = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            let Some(id) = path
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| s.strip_prefix(MARKER_PREFIX))
                .map(str::to_owned)
            else {
                continue;
            };
            if path.extension().and_then(|e| e.to_str()) != Some(MARKER_EXT) {
                continue;
            }
            // Locked: that session is alive. Lockable: it died.
            let Ok(file) = File::options().read(true).write(true).open(&path) else {
                continue;
            };
            if file.try_lock().is_ok() {
                crashed.push(id);
            }
        }
        let mut found = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if !is_autosave(&path) {
                continue;
            }
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            if !crashed.iter().any(|id| name.starts_with(&format!("{id}-"))) {
                continue;
            }
            let note = std::fs::read(path.with_extension(NOTE_EXT))
                .ok()
                .and_then(|b| serde_json::from_slice::<AutosaveNote>(&b).ok());
            let saved = std::fs::metadata(&path)
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            // `<session>-<name>-<slot>.cdproj`: the group is everything up to the slot.
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            let group = stem.rsplit_once('-').map_or(stem, |(g, _)| g).to_owned() + "-";
            if let Some(note) = note {
                let file = note.project_path.as_ref();
                let written = file.and_then(|p| std::fs::metadata(p).ok()?.modified().ok());
                found.push(Recoverable {
                    file: path,
                    saved_since: written.is_some_and(|w| w > saved),
                    note,
                    saved,
                    group,
                });
            }
        }
        // Crashed sessions that left nothing to recover are forgotten.
        for id in &crashed {
            if !found.iter().any(|r| r.group.starts_with(&format!("{id}-"))) {
                let _ = std::fs::remove_file(dir.join(format!("{MARKER_PREFIX}{id}.{MARKER_EXT}")));
            }
        }
        // Newest first, one entry per project.
        found.sort_by_key(|r| std::cmp::Reverse(r.saved));
        let mut seen = std::collections::HashSet::new();
        found.retain(|r| seen.insert((r.note.project_path.clone(), r.note.name.clone())));

        let id = format!(
            "{}{:x}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as u64 & 0xffff_ffff)
        );
        let marker_path = dir.join(format!("{MARKER_PREFIX}{id}.{MARKER_EXT}"));
        let marker = File::create(&marker_path)?;
        marker.lock()?;
        Ok((
            Recovery {
                dir: dir.to_owned(),
                id,
                marker: Some(marker),
                slots: Default::default(),
            },
            found,
        ))
    }

    /// The file the next autosave of the project called `name` in `path` goes to (rotating through
    /// `keep` slots), and its note's path.
    pub fn next_slot(
        &mut self,
        name: &str,
        path: Option<&Path>,
        keep: usize,
    ) -> (PathBuf, PathBuf) {
        let name = slot_name(name, path);
        let slot = self.slots.entry(name.clone()).or_insert(0);
        let file = self
            .dir
            .join(format!("{}-{name}-{}.cdproj", self.id, *slot));
        *slot = (*slot + 1) % keep.max(1);
        let note = file.with_extension(NOTE_EXT);
        (file, note)
    }

    /// Writes an autosave: the package bytes, then its note.
    pub fn write(
        file: &Path,
        note_path: &Path,
        bytes: &[u8],
        note: &AutosaveNote,
    ) -> Result<(), String> {
        cadmium_project_io::write_atomic(bytes, file).map_err(|e| e.to_string())?;
        let json = serde_json::to_vec_pretty(note).map_err(|e| e.to_string())?;
        cadmium_project_io::write_atomic(&json, note_path).map_err(|e| e.to_string())
    }

    /// Removes this session's autosaves of the project called `name` in `path`: it was saved.
    pub fn saved(&mut self, name: &str, path: Option<&Path>) {
        let name = slot_name(name, path);
        if self.slots.remove(&name).is_some() {
            let group = format!("{}-{name}-", self.id);
            remove_autosaves(&self.dir, |file| file.starts_with(&group));
        }
    }

    /// Removes a recovered or discarded project's autosaves (every slot, with their notes), and
    /// its crashed session's marker once that session has nothing left to recover.
    pub fn discard(r: &Recoverable) {
        let Some(dir) = r.file.parent() else { return };
        let session = r.group.split('-').next().unwrap_or_default().to_owned();
        let mut session_left = false;
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or_default();
                let ext = path.extension().and_then(|e| e.to_str());
                if name.starts_with(&r.group) && (is_autosave(&path) || ext == Some(NOTE_EXT)) {
                    let _ = std::fs::remove_file(&path);
                } else if is_autosave(&path) && name.starts_with(&format!("{session}-")) {
                    session_left = true;
                }
            }
        }
        if !session_left {
            let _ =
                std::fs::remove_file(dir.join(format!("{MARKER_PREFIX}{session}.{MARKER_EXT}")));
        }
    }

    /// Ends the session cleanly: its autosaves and marker are removed.
    pub fn finish(&mut self) {
        let prefix = format!("{}-", self.id);
        remove_autosaves(&self.dir, |file| file.starts_with(&prefix));
        if let Some(marker) = self.marker.take() {
            drop(marker);
            let _ = std::fs::remove_file(
                self.dir
                    .join(format!("{MARKER_PREFIX}{}.{MARKER_EXT}", self.id)),
            );
        }
    }
}

impl Drop for Recovery {
    fn drop(&mut self) {
        // Dropping without `finish` (a panic unwinding, for example) keeps the autosaves: only
        // the lock is released, so the next start offers them.
        self.marker.take();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(name: &str) -> AutosaveNote {
        AutosaveNote {
            project_path: Some(PathBuf::from(format!("C:/art/{name}.cdproj"))),
            name: name.into(),
        }
    }

    #[test]
    fn crashed_sessions_offer_their_newest_autosaves() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (mut crashed, found) = Recovery::start(dir.path()).expect("start");
        assert!(found.is_empty());
        // Three autosaves of one project rotate through two slots; another project once.
        for k in 0..3 {
            let (file, note_path) = crashed.next_slot("Robot arm", None, 2);
            Recovery::write(
                &file,
                &note_path,
                format!("v{k}").as_bytes(),
                &note("Robot arm"),
            )
            .expect("autosave");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let (file, note_path) = crashed.next_slot("Crate", None, 2);
        Recovery::write(&file, &note_path, b"crate", &note("Crate")).expect("autosave");
        let files = std::fs::read_dir(dir.path())
            .expect("dir")
            .filter(|e| {
                e.as_ref()
                    .is_ok_and(|e| e.path().extension().is_some_and(|x| x == "cdproj"))
            })
            .count();
        assert_eq!(files, 3, "two slots for one project, one for the other");

        // A live session is not offered to a second instance.
        let (mut other, found) = Recovery::start(dir.path()).expect("second instance");
        assert!(found.is_empty(), "the first session is still running");
        other.finish();

        // The first session dies (its lock goes away without `finish`).
        drop(crashed);
        let (mut next, found) = Recovery::start(dir.path()).expect("restart");
        assert_eq!(found.len(), 2, "one entry per project");
        assert_eq!(found[0].note.name, "Crate", "newest first");
        assert_eq!(std::fs::read(&found[1].file).expect("read"), b"v2");
        // Not dealt with yet: offered again at the next start.
        next.finish();
        let (mut later, again) = Recovery::start(dir.path()).expect("start again");
        assert_eq!(again, found);
        for r in &again {
            Recovery::discard(r);
        }
        later.finish();
        assert_eq!(
            std::fs::read_dir(dir.path()).expect("dir").count(),
            0,
            "discarded autosaves and the closed session leave nothing behind"
        );
    }

    /// An autosave of unsaved work survives a crash and reopens as the unsaved project at its
    /// real location, with the work intact.
    #[test]
    fn autosaved_work_is_recovered_after_a_crash() {
        use crate::workspace::Workspace;
        let art = tempfile::tempdir().expect("art dir");
        let src = art.path().join("quad.obj");
        std::fs::write(
            &src,
            "o Quad
v -1 -1 0
v 1 -1 0
v 1 1 0
v -1 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4
",
        )
        .expect("obj");
        let mut ws = Workspace::new_project(&src.to_string_lossy(), 32).expect("workspace");
        let project_path = art.path().join("quad.cdproj");
        ws.save(Some(&project_path)).expect("save");
        // Unsaved work: a new layer.
        let id = ws.new_id();
        ws.insert_layer("Insert", cadmium_document::Layer::paint(id, "Unsaved"))
            .expect("layer");
        assert!(ws.modified);

        let recovery_dir = tempfile::tempdir().expect("recovery dir");
        let (mut session, _) = Recovery::start(recovery_dir.path()).expect("start");
        let (file, note_path) = session.next_slot(&ws.display_name(), Some(&project_path), 3);
        let (project, mesh, _) = ws.snapshot();
        let bytes = cadmium_project_io::to_bytes(&project, mesh.as_deref()).expect("bytes");
        let note = AutosaveNote {
            project_path: ws.project_path.clone(),
            name: ws.display_name(),
        };
        Recovery::write(&file, &note_path, &bytes, &note).expect("autosave");
        // The project file itself still has the saved state.
        let saved = cadmium_project_io::load(&project_path).expect("saved file");
        assert!(saved.project.texture_sets[0].layer(id).is_none());

        // Crash, then the source mesh is moved away before recovering.
        drop(session);
        std::fs::rename(&src, art.path().join("moved.obj")).expect("move");
        let (mut next, found) = Recovery::start(recovery_dir.path()).expect("restart");
        assert_eq!(found.len(), 1);
        let r = &found[0];
        assert_eq!(r.note.project_path.as_deref(), Some(project_path.as_path()));
        let home = r.note.project_path.clone().expect("home");
        let (back, warnings) = Workspace::open_package(&r.file, &home, false).expect("recover");
        assert!(
            warnings[0].contains("the copy stored in the project"),
            "{warnings:?}"
        );
        assert!(
            back.project.texture_sets[0].layer(id).is_some(),
            "the unsaved layer is back"
        );
        assert_eq!(back.project, ws.project);
        Recovery::discard(r);
        next.finish();
    }

    /// Two projects of one name in one session: dealing with one leaves the other's work.
    #[test]
    fn projects_of_one_name_have_autosaves_of_their_own() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (mut session, _) = Recovery::start(dir.path()).expect("start");
        let places = [
            dir.path().join("a/robot.cdproj"),
            dir.path().join("b/robot.cdproj"),
        ];
        for path in &places {
            let (file, note_path) = session.next_slot("robot", Some(path), 2);
            let note = AutosaveNote {
                project_path: Some(path.clone()),
                name: "robot".into(),
            };
            Recovery::write(&file, &note_path, b"work", &note).expect("autosave");
        }
        drop(session);
        let (mut next, found) = Recovery::start(dir.path()).expect("restart");
        assert_eq!(found.len(), 2);
        Recovery::discard(&found[0]);
        assert!(!found[0].file.exists() && found[1].file.exists());
        // One that was saved in this session has nothing to recover.
        let (file, note_path) = next.next_slot("robot", Some(&places[0]), 2);
        Recovery::write(&file, &note_path, b"work", &found[0].note).expect("autosave");
        next.saved("robot", Some(&places[1]));
        assert!(file.exists());
        next.saved("robot", Some(&places[0]));
        assert!(!file.exists() && !note_path.exists() && found[1].file.exists());
        next.finish();
    }

    #[test]
    fn autosaves_carried_over_from_firefly_are_offered() {
        // Autosaves copied from Firefly's folder keep their `.ffproj` names.
        let dir = tempfile::tempdir().expect("tempdir");
        let (mut session, _) = Recovery::start(dir.path()).expect("start");
        let (file, note_path) = session.next_slot("Crate", None, 2);
        Recovery::write(&file, &note_path, b"old", &note("Crate")).expect("autosave");
        let old = file.with_extension("ffproj");
        std::fs::rename(&file, &old).expect("rename");
        // The session ends without finishing: a crash.
        drop(session);
        let (mut next, found) = Recovery::start(dir.path()).expect("restart");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].file, old);
        // Discarded, it goes like any other.
        Recovery::discard(&found[0]);
        assert!(!old.exists());
        next.finish();
    }

    /// The system closed the window: nobody was asked, so work that was not saved is there next time.
    #[test]
    fn autosaves_stay_when_the_system_closes_the_window_over_unsaved_work() {
        use crate::session::Session;
        let ended = |modified: Option<bool>| {
            let dir = tempfile::tempdir().expect("tempdir");
            let waker = std::sync::Arc::new(|| {});
            let mut s = Session::new(None, String::new(), Default::default(), waker);
            let (mut r, _) = Recovery::start(dir.path()).expect("start");
            let (file, note_path) = r.next_slot("Untitled", None, 3);
            Recovery::write(&file, &note_path, b"data", &note("Untitled")).expect("autosave");
            s.recovery = Some(r);
            if let Some(modified) = modified {
                let ws = crate::workspace::Workspace::new_project("fixture:cube", 64);
                s.ws = ws.ok();
                s.ws.as_mut().expect("open").modified = modified;
            }
            s.ended_by_the_system();
            // (The program is gone, and its lock with it.)
            drop(s);
            let (mut next, found) = Recovery::start(dir.path()).expect("restart");
            next.finish();
            found.len()
        };
        assert_eq!(ended(Some(true)), 1, "not saved: it is offered");
        assert_eq!(ended(Some(false)), 0, "saved: there is nothing to offer");
        assert_eq!(ended(None), 1, "taken away by a job: nobody knows");
    }

    #[test]
    fn clean_exits_leave_nothing_to_recover() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (mut session, _) = Recovery::start(dir.path()).expect("start");
        let (file, note_path) = session.next_slot("Untitled", None, 3);
        Recovery::write(&file, &note_path, b"data", &note("Untitled")).expect("autosave");
        session.finish();
        let (mut next, found) = Recovery::start(dir.path()).expect("restart");
        assert!(found.is_empty());
        next.finish();
        assert_eq!(sanitize("a/b: c"), "a_b__c");
        assert_eq!(sanitize(""), "untitled");
    }
}
