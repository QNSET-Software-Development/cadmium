//! Which files a plugin may touch. Scripts run in a sandbox without files of their own: every path
//! they name comes here first.

use crate::manifest::Permission;
use std::path::{Component, Path, PathBuf};

/// A file or folder a plugin may use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grant {
    pub path: PathBuf,
    /// It may be written too.
    pub write: bool,
}

/// What one plugin may read and write.
#[derive(Debug, Clone, Default)]
pub struct Access {
    /// Its own folder: read only. Relative paths are in it.
    pub own: PathBuf,
    /// Where it keeps files of its own.
    pub data: Option<PathBuf>,
    /// The folders the user allows it, now and later.
    pub folders: Vec<PathBuf>,
    /// Files and folders the user chose in a dialog, or that a call is about (the folder that was
    /// exported to): until Cadmium is closed, or the call is over.
    pub chosen: Vec<Grant>,
    pub during_call: Vec<Grant>,
    /// It may use every file (but `never`).
    pub all: bool,
    /// Cadmium's own: its settings, the plugins and what they are allowed. No plugin writes here
    /// but in its own folder for data.
    pub never: Vec<PathBuf>,
}

/// Names Windows opens a device for, in every folder and with every extension.
pub fn is_device_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or_default().trim_end();
    let numbered = |p: &str| {
        stem.len() == 4
            && stem.is_char_boundary(3)
            && stem[..3].eq_ignore_ascii_case(p)
            && stem.ends_with(|c: char| c.is_ascii_digit())
    };
    ["con", "prn", "aux", "nul", "conin$", "conout$"]
        .iter()
        .any(|d| stem.eq_ignore_ascii_case(d))
        || numbered("com")
        || numbered("lpt")
}

/// `path` with its links followed as far as it exists, and the rest as written. What is not a
/// plain path (one with `..` past what exists, a device, a stream of a file) is refused.
fn resolved(path: &Path) -> Result<PathBuf, String> {
    let refuse = || {
        format!(
            "\u{201c}{}\u{201d} is not a path a plugin can use",
            path.display()
        )
    };
    if !path.is_absolute() {
        return Err(refuse());
    }
    for c in path.components() {
        match c {
            Component::Normal(name) => {
                let name = name.to_string_lossy();
                // (`file:stream`; and names Windows would read without their last characters.)
                if cfg!(windows)
                    && (name.contains([':', '*', '?', '"', '<', '>', '|'])
                        || name.ends_with(['.', ' '])
                        || is_device_name(&name))
                {
                    return Err(refuse());
                }
            }
            Component::Prefix(p) => {
                use std::path::Prefix;
                if matches!(p.kind(), Prefix::DeviceNS(_) | Prefix::Verbatim(_)) {
                    return Err(refuse());
                }
            }
            Component::ParentDir => return Err(refuse()),
            Component::RootDir | Component::CurDir => {}
        }
    }
    let mut there = path.to_owned();
    let mut rest = Vec::new();
    loop {
        match there.canonicalize() {
            Ok(found) => {
                let mut out = found;
                out.extend(rest.iter().rev());
                return Ok(out);
            }
            Err(_) => {
                // (A link to nowhere is there, and does not resolve.)
                if there.symlink_metadata().is_ok() {
                    return Err(refuse());
                }
                rest.push(there.file_name().ok_or_else(refuse)?.to_owned());
                there.pop();
            }
        }
    }
}

/// `path` as people write it: without the `\\?\` that following links puts before it.
fn shown(path: PathBuf) -> PathBuf {
    let text = path.to_string_lossy();
    match text.strip_prefix(r"\\?\UNC\") {
        Some(rest) => PathBuf::from(format!(r"\\{rest}")),
        None => match text.strip_prefix(r"\\?\") {
            Some(rest) => PathBuf::from(rest),
            None => path,
        },
    }
}

impl Access {
    /// The path a plugin named, if it may read (or `write`) it, with its links followed.
    pub fn check(&self, path: &str, write: bool) -> Result<PathBuf, String> {
        if path.trim().is_empty() {
            return Err("the path is empty".into());
        }
        let named = Path::new(path);
        let path = if named.is_absolute() {
            named.to_owned()
        } else {
            self.own.join(crate::package::inner_path(path)?)
        };
        // On another computer nothing is even looked for (that computer would know), unless the
        // user chose a folder or a file there.
        if cadmium_paths::is_on_network(&path) {
            let own = std::iter::once(&self.own).chain(&self.data);
            let given = self.chosen.iter().chain(&self.during_call).map(|g| &g.path);
            let near = |home: &PathBuf| !cadmium_paths::leads_elsewhere(&path, home);
            if !own.chain(&self.folders).chain(given).any(near) {
                return Err(format!(
                    "the plugin may not use \u{201c}{}\u{201d}: it is on another computer, where you chose no folder for it",
                    path.display()
                ));
            }
        }
        let real = resolved(&path)?;
        // (What it is allowed to write may not be there yet.)
        let within = |folder: &Path| resolved(folder).is_ok_and(|folder| real.starts_with(folder));
        let refuse = |why: &str| {
            Err(format!(
                "the plugin may not {} \u{201c}{}\u{201d}{why}",
                if write { "write" } else { "read" },
                path.display()
            ))
        };
        if self.data.as_deref().is_some_and(within) || (!write && within(&self.own)) {
            return Ok(shown(real));
        }
        if write && (within(&self.own) || self.never.iter().any(|n| within(n))) {
            return refuse(": it is Cadmium's own");
        }
        let granted = |g: &Grant| (g.write || !write) && within(&g.path);
        if self.all
            || self.folders.iter().any(|f| within(f))
            || self.chosen.iter().chain(&self.during_call).any(granted)
        {
            return Ok(shown(real));
        }
        refuse(if self.folders.is_empty() {
            " (allow it a folder in the Plugins window, or let it ask for one with choose_folder)"
        } else {
            ": it is in none of the folders you allow it"
        })
    }

    /// Lets it use what the user chose until Cadmium is closed.
    pub fn choose(&mut self, path: PathBuf, write: bool) {
        self.chosen.retain(|g| g.path != path);
        self.chosen.push(Grant { path, write });
    }

    /// Takes over what `permissions` say of files.
    pub fn from_permissions(&mut self, permissions: impl IntoIterator<Item = Permission>) {
        let all: Vec<_> = permissions.into_iter().collect();
        self.all = all.contains(&Permission::AllFiles);
        if !self.all && !all.contains(&Permission::Files) {
            self.folders.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(p: &Path) -> String {
        p.to_string_lossy().into_owned()
    }

    #[test]
    fn a_plugin_reads_its_own_folder_and_writes_its_data() {
        let root = tempfile::tempdir().expect("dir");
        let (own, data, other) = (
            root.path().join("own"),
            root.path().join("data"),
            root.path().join("other"),
        );
        for d in [&own, &data, &other] {
            std::fs::create_dir_all(d).expect("dir");
        }
        std::fs::write(own.join("shapes.json"), "{}").expect("file");
        let mut a = Access {
            own: own.clone(),
            data: Some(data.clone()),
            never: vec![root.path().to_owned()],
            ..Default::default()
        };
        assert!(
            a.check("shapes.json", false)
                .expect("own")
                .ends_with("shapes.json")
        );
        assert!(a.check("shapes.json", true).is_err());
        assert!(a.check("../data/x", false).is_err());
        assert!(a.check(&text(&data.join("new/x.txt")), true).is_ok());
        assert!(a.check(&text(&other.join("x.txt")), false).is_err());
        // Nor by a way round.
        let round = format!("{}/../other/x.txt", text(&data));
        assert!(a.check(&round, false).is_err());
        // A folder the user allows, and what is beside it with a longer name.
        a.folders.push(other.clone());
        a.never.clear();
        assert!(a.check(&text(&other.join("x.txt")), true).is_ok());
        assert!(a.check(&format!("{}2/x.txt", text(&other)), false).is_err());
        // A file chosen to be read is not to be written.
        a.folders.clear();
        std::fs::write(other.join("in.txt"), "x").expect("file");
        a.choose(other.join("in.txt"), false);
        assert!(a.check(&text(&other.join("in.txt")), false).is_ok());
        assert!(a.check(&text(&other.join("in.txt")), true).is_err());
        assert!(a.check(&text(&other.join("in2.txt")), false).is_err());
        // Every file, but not what is Cadmium's.
        a.all = true;
        a.never.push(own.clone());
        assert!(a.check(&text(&other.join("in2.txt")), true).is_ok());
        assert!(a.check(&text(&own.join("plugin.json")), true).is_err());
        assert!(a.check("", false).is_err());
    }

    #[test]
    fn a_file_to_be_written_is_allowed_before_it_is_there() {
        let root = tempfile::tempdir().expect("dir");
        let mut a = Access {
            own: root.path().join("own"),
            ..Default::default()
        };
        let file = root.path().join("out.txt");
        a.choose(file.clone(), true);
        assert!(a.check(&text(&file), true).is_ok());
        std::fs::write(&file, "x").expect("write");
        assert!(a.check(&text(&file), true).is_ok());
        assert!(a.check(&text(&root.path().join("out2.txt")), true).is_err());
    }

    /// Not even asked for: the other computer would see it.
    #[cfg(windows)]
    #[test]
    fn other_computers_are_not_reached() {
        let root = tempfile::tempdir().expect("dir");
        for all in [false, true] {
            let a = Access {
                own: root.path().to_owned(),
                all,
                ..Default::default()
            };
            for path in [
                r"\\127.0.0.1\none\a.png",
                "//127.0.0.1/none/a.png",
                r"\\?\UNC\127.0.0.1\none\a.png",
                r"\\.\UNC\127.0.0.1\none\a.png",
            ] {
                for write in [false, true] {
                    let e = a.check(path, write).expect_err("refused");
                    assert!(e.contains("another computer"), "{path}: {e}");
                }
            }
        }
    }

    #[test]
    fn devices_are_no_files() {
        for name in ["con", "NUL", "com1", "Lpt9.txt", "aux.json", "conin$"] {
            assert!(is_device_name(name), "{name}");
        }
        for name in ["console", "com", "comet", "nulls", "lpt10x"] {
            assert!(!is_device_name(name), "{name}");
        }
        #[cfg(windows)]
        {
            let a = Access {
                all: true,
                ..Default::default()
            };
            for path in [
                r"C:\Temp\nul",
                r"C:\Temp\a.txt:hidden",
                r"\\.\pipe\x",
                r"C:\Temp\a. ",
            ] {
                assert!(a.check(path, false).is_err(), "{path}");
            }
        }
    }
}
