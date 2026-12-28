//! Which computer a file is on.
//!
//! Files name other files: a model its materials, a project its pictures, a configuration its
//! tables. On Windows a name can be on another computer (`\\server\share\file`), and only looking
//! whether it is there tells that computer who is asking. So a file that came from somewhere must
//! not be able to have that done, and neither must a plugin.

use std::ffi::OsString;
use std::path::{Component, Path, Prefix};

/// The computer `path` names (empty: a device, or something else that is no plain file), or `None`
/// for a path of this one. Nothing is looked for.
fn computer(path: &Path) -> Option<OsString> {
    let Some(Component::Prefix(prefix)) = path.components().next() else {
        return None;
    };
    match prefix.kind() {
        Prefix::UNC(server, _) | Prefix::VerbatimUNC(server, _) => {
            Some(server.to_ascii_lowercase())
        }
        Prefix::Verbatim(_) | Prefix::DeviceNS(_) => Some(OsString::new()),
        Prefix::Disk(_) | Prefix::VerbatimDisk(_) => None,
    }
}

/// Whether `path` is on a computer of the network, or no plain file.
pub fn is_on_network(path: &Path) -> bool {
    computer(path).is_some()
}

/// Whether `path` is on another computer than `home`, the file (or folder) that names it.
pub fn leads_elsewhere(path: &Path, home: &Path) -> bool {
    computer(path).is_some_and(|there| there.is_empty() || Some(there) != computer(home))
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn other_computers_are_told_from_this_one() {
        let elsewhere = |path: &str, home: &str| leads_elsewhere(Path::new(path), Path::new(home));
        for path in [
            r"\\server\share\a.png",
            "//server/share/a.png",
            r"\/server\share\a.png",
            r"\\?\UNC\server\share\a.png",
            r"\\.\UNC\server\share\a.png",
            r"\\.\pipe\x",
            r"\\?\GLOBALROOT\Device\Mup\server\share",
        ] {
            assert!(elsewhere(path, r"C:\models"), "{path}");
            assert!(elsewhere(path, "models"), "{path}");
            assert!(is_on_network(Path::new(path)), "{path}");
        }
        for path in [
            r"C:\a.png",
            r"\\?\C:\a.png",
            "a.png",
            r"..\a.png",
            r"\a.png",
        ] {
            assert!(!elsewhere(path, r"C:\models"), "{path}");
        }
        // What is on a server may name what is there too, however it is written.
        assert!(!elsewhere(r"\\Server\tex\a.png", r"\\?\UNC\server\models"));
        assert!(elsewhere(r"\\other\tex\a.png", r"\\server\models"));
        assert!(elsewhere(r"\\.\pipe\x", r"\\.\pipe"));
        // Joined to a folder, such a name replaces it.
        assert!(elsewhere(
            &Path::new(r"C:\models")
                .join(Path::new("//server/x"))
                .display()
                .to_string(),
            r"C:\models"
        ));
    }
}
