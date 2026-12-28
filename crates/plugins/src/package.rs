//! Plugins as folders and as packages (`.cdplugin`: a ZIP file of such a folder), and putting them
//! in and out of the folder Cadmium keeps them in.

use crate::manifest::{FILE_NAME, Manifest};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::SystemTime;

/// The extension of packages.
pub const EXTENSION: &str = "cdplugin";

/// The most files a package holds, and the most they take unpacked: a package is somebody else's
/// file, and must not fill the disk.
pub const MAX_FILES: usize = 5_000;
pub const MAX_BYTES: u64 = 2 << 30;

/// What a plugin's folder may hold that Cadmium reads by itself, by folder: data that is used
/// without running anything.
pub const DATA_FOLDERS: [(&str, &str); 3] = [
    ("materials", "materials and masks (.cdmat)"),
    ("graphs", "patterns, masks and filters (.json)"),
    ("environments", "environments (.hdr, .exr)"),
];

/// `path`, as a manifest or script names a file of the plugin, in the system's own form: only
/// names, with `/` between them.
pub fn inner_path(path: &str) -> Result<PathBuf, String> {
    let bad = || {
        format!(
            "\u{201c}{path}\u{201d} is not a file in the plugin (write it like \u{201c}lib/shapes.mg\u{201d})"
        )
    };
    if path.is_empty() || path.contains(['\\', ':', '\0']) || path.starts_with('/') {
        return Err(bad());
    }
    let mut out = PathBuf::new();
    for part in path.split('/') {
        if part.is_empty() || part == "." || part == ".." || part.ends_with(['.', ' ']) {
            return Err(bad());
        }
        if cfg!(windows) && crate::access::is_device_name(part) {
            return Err(bad());
        }
        out.push(part);
    }
    Ok(out)
}

/// A plugin's folder that was read.
#[derive(Debug, Clone, PartialEq)]
pub struct Package {
    pub folder: PathBuf,
    pub manifest: Manifest,
}

impl Package {
    /// Reads the manifest in `folder`.
    pub fn read(folder: &Path) -> Result<Package, String> {
        let file = folder.join(FILE_NAME);
        let text = std::fs::read_to_string(&file).map_err(|e| {
            format!(
                "there is no plugin in {}: {FILE_NAME}: {e}",
                folder.display()
            )
        })?;
        Ok(Package {
            folder: folder.to_owned(),
            manifest: Manifest::parse(&text)?,
        })
    }

    /// The plugin's source file `path` (`lib/shapes`, with or without `.mg`).
    pub fn source(&self, path: &str) -> Option<(String, String)> {
        let named = [path.to_owned(), format!("{path}.mg")];
        named.into_iter().find_map(|name| {
            if !name.ends_with(".mg") {
                return None;
            }
            let file = self.folder.join(inner_path(&name).ok()?);
            // (Not by a link out of the folder.)
            let inside = file.canonicalize().ok()?;
            if !inside.starts_with(self.folder.canonicalize().ok()?) {
                return None;
            }
            let text = std::fs::read_to_string(inside).ok()?;
            Some((name, text.trim_start_matches('\u{feff}').to_owned()))
        })
    }

    /// The data files in its folder `kind` (see [`DATA_FOLDERS`]) with one of `extensions`.
    pub fn data_files(&self, kind: &str, extensions: &[&str]) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = files_in(&self.folder.join(kind))
            .into_iter()
            .map(|(name, _)| self.folder.join(kind).join(name))
            .filter(|p| {
                p.extension()
                    .is_some_and(|e| extensions.iter().any(|x| e.eq_ignore_ascii_case(x)))
            })
            .collect();
        out.sort();
        out
    }

    /// The files whose change starts the plugin anew, with when they were changed.
    pub fn stamps(&self) -> BTreeMap<PathBuf, Option<SystemTime>> {
        files_in(&self.folder)
            .into_iter()
            .filter(|(name, _)| {
                name.extension().is_some_and(|e| e == "mg" || e == "json")
                    || name.starts_with("materials")
                    || name.starts_with("environments")
            })
            .collect()
    }
}

/// The files under `folder` (by their paths in it), but hidden ones and links; at most
/// [`MAX_FILES`].
fn files_in(folder: &Path) -> Vec<(PathBuf, Option<SystemTime>)> {
    let mut out = Vec::new();
    let mut open = vec![PathBuf::new()];
    while let Some(inner) = open.pop() {
        let Ok(entries) = std::fs::read_dir(folder.join(&inner)) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            if name.to_string_lossy().starts_with('.') {
                continue;
            }
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            let path = inner.join(name);
            if kind.is_dir() && path.components().count() < 16 {
                open.push(path);
            } else if kind.is_file() {
                if out.len() >= MAX_FILES {
                    return out;
                }
                out.push((path, entry.metadata().and_then(|m| m.modified()).ok()));
            }
        }
    }
    out
}

/// Writes the plugin in `folder` as a package at `to`.
pub fn pack(folder: &Path, to: &Path) -> Result<Manifest, String> {
    let package = Package::read(folder)?;
    if let Some(main) = &package.manifest.main
        && package.source(main).is_none()
    {
        return Err(format!("the plugin has no file \u{201c}{main}\u{201d}"));
    }
    let said = |e: &dyn std::fmt::Display| format!("could not write {}: {e}", to.display());
    let mut files = files_in(folder);
    files.sort();
    let out = to.canonicalize().ok();
    // (Written beside it first: half a package is never left under its name.)
    let part = to.with_extension(format!("{EXTENSION}.part"));
    let write = || -> Result<(), String> {
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&part).map_err(|e| said(&e))?);
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated)
            // (The same folder makes the same package.)
            .last_modified_time(zip::DateTime::default());
        for (name, _) in &files {
            let path = folder.join(name);
            let of_ours = name.extension().is_some_and(|e| {
                e.eq_ignore_ascii_case(EXTENSION) || e.eq_ignore_ascii_case("part")
            });
            if of_ours
                || out
                    .as_deref()
                    .is_some_and(|o| path.canonicalize().is_ok_and(|p| p == o))
            {
                continue;
            }
            let inside: Vec<_> = name
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect();
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("could not read {}: {e}", path.display()))?;
            zip.start_file(inside.join("/"), options)
                .map_err(|e| said(&e))?;
            zip.write_all(&bytes).map_err(|e| said(&e))?;
        }
        zip.finish().map_err(|e| said(&e))?;
        std::fs::rename(&part, to).map_err(|e| said(&e))
    };
    write().inspect_err(|_| {
        let _ = std::fs::remove_file(&part);
    })?;
    Ok(package.manifest)
}

type Archive = zip::ZipArchive<std::fs::File>;

/// The files of the package at `path`, with where each is in the plugin; checked, not unpacked.
/// A package may hold the plugin's files directly, or in one folder.
fn look_into(path: &Path) -> Result<(Archive, Vec<(usize, PathBuf)>), String> {
    let said = |e: &dyn std::fmt::Display| format!("{} is not a plugin: {e}", path.display());
    let file = std::fs::File::open(path).map_err(|e| said(&e))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| said(&e))?;
    if zip.len() > MAX_FILES {
        return Err(said(&format!("it holds {} files", zip.len())));
    }
    let mut files = Vec::new();
    let mut size = 0u64;
    for i in 0..zip.len() {
        let entry = zip.by_index(i).map_err(|e| said(&e))?;
        if entry.is_dir() {
            continue;
        }
        if entry.is_symlink() {
            return Err(said(&"it holds a link"));
        }
        let name = entry.name().map_err(|e| said(&e))?.replace('\\', "/");
        let inside =
            inner_path(&name).map_err(|_| said(&format!("it holds \u{201c}{name}\u{201d}")))?;
        size = size.saturating_add(entry.size());
        if size > MAX_BYTES {
            return Err(said(&"what it holds is too large"));
        }
        files.push((i, inside));
    }
    let root = files
        .iter()
        .filter(|(_, p)| p.file_name().is_some_and(|n| n == FILE_NAME))
        .map(|(_, p)| p.parent().unwrap_or(Path::new("")).to_owned())
        .min_by_key(|p| p.components().count())
        .ok_or_else(|| said(&format!("it has no {FILE_NAME}")))?;
    let files = files
        .into_iter()
        .filter_map(|(i, p)| Some((i, p.strip_prefix(&root).ok()?.to_owned())))
        .filter(|(_, p)| {
            // Nothing hidden comes along.
            !p.components()
                .any(|c| matches!(c, Component::Normal(n) if n.to_string_lossy().starts_with('.')))
        })
        .collect();
    Ok((zip, files))
}

/// The manifest of the package or folder at `path`, before it is installed.
pub fn peek(path: &Path) -> Result<Manifest, String> {
    if path.is_dir() {
        return Ok(Package::read(path)?.manifest);
    }
    let (mut zip, files) = look_into(path)?;
    let (i, _) = files
        .iter()
        .find(|(_, p)| p == Path::new(FILE_NAME))
        .ok_or("the package has no manifest")?;
    let mut text = String::new();
    zip.by_index(*i)
        .map_err(|e| e.to_string())?
        .take(1 << 20)
        .read_to_string(&mut text)
        .map_err(|e| format!("{FILE_NAME}: {e}"))?;
    Manifest::parse(&text)
}

/// Installs the package or folder at `from` into `plugins` (as the folder of its id), in the place
/// of the version that is there. All of it, or nothing.
pub fn install(from: &Path, plugins: &Path) -> Result<Package, String> {
    let manifest = peek(from)?;
    let to = plugins.join(&manifest.id);
    if from
        .canonicalize()
        .is_ok_and(|f| to.canonicalize().is_ok_and(|t| f.starts_with(t)))
    {
        return Err(format!("{} is installed already", manifest.name));
    }
    let said = |what: &Path, e: &dyn std::fmt::Display| format!("{}: {e}", what.display());
    let coming = plugins.join(format!(".{}.coming", manifest.id));
    let going = plugins.join(format!(".{}.going", manifest.id));
    for left in [&coming, &going] {
        if left.exists() {
            std::fs::remove_dir_all(left).map_err(|e| said(left, &e))?;
        }
    }
    let unpack = || -> Result<(), String> {
        let put = |inside: &Path, read: &mut dyn Read, most: u64| -> Result<u64, String> {
            let file = coming.join(inside);
            if let Some(dir) = file.parent() {
                std::fs::create_dir_all(dir).map_err(|e| said(dir, &e))?;
            }
            let mut out = std::fs::File::create(&file).map_err(|e| said(&file, &e))?;
            // (What a package says of a file's size need not be true.)
            let n =
                std::io::copy(&mut read.take(most + 1), &mut out).map_err(|e| said(&file, &e))?;
            if n > most {
                return Err("what it holds is too large".into());
            }
            Ok(n)
        };
        let mut left = MAX_BYTES;
        if from.is_dir() {
            for (inside, _) in files_in(from) {
                let path = from.join(&inside);
                let mut file = std::fs::File::open(&path).map_err(|e| said(&path, &e))?;
                left -= put(&inside, &mut file, left)?;
            }
        } else {
            let (mut zip, files) = look_into(from)?;
            for (i, inside) in files {
                let mut entry = zip.by_index(i).map_err(|e| said(from, &e))?;
                left -= put(&inside, &mut entry, left)?;
            }
        }
        Package::read(&coming).map(|_| ())
    };
    let swap = || -> Result<(), String> {
        if to.exists() {
            std::fs::rename(&to, &going).map_err(|e| said(&to, &e))?;
        }
        std::fs::rename(&coming, &to).map_err(|e| {
            // The version that was there stays.
            let _ = std::fs::rename(&going, &to);
            said(&to, &e)
        })
    };
    let done = unpack().and_then(|()| swap());
    for left in [&coming, &going] {
        let _ = std::fs::remove_dir_all(left);
    }
    done.map_err(|e| format!("could not install {}: {e}", manifest.name))?;
    Package::read(&to)
}

/// The plugins in `folder`, by folder: those that could be read, and why the others could not.
pub fn installed(folder: &Path) -> Vec<(PathBuf, Result<Package, String>)> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut out: Vec<_> = entries
        .flatten()
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .map(|p| (p.clone(), Package::read(&p)))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(folder: &Path, files: &[(&str, &str)]) {
        for (name, text) in files {
            let path = folder.join(name);
            std::fs::create_dir_all(path.parent().expect("parent")).expect("dir");
            std::fs::write(path, text).expect("file");
        }
    }

    fn manifest(version: &str) -> String {
        format!(
            r#"{{"id": "studio.wear", "name": "Wear", "version": "{version}", "api": 1, "main": "main.mg"}}"#
        )
    }

    #[test]
    fn a_plugin_is_packed_installed_and_replaced() {
        let root = tempfile::tempdir().expect("dir");
        let (from, plugins) = (root.path().join("from"), root.path().join("plugins"));
        write(
            &from,
            &[
                (FILE_NAME, &manifest("1.0.0")),
                ("main.mg", "print(1)"),
                ("lib/old.mg", "// old"),
                (".git/config", "secret"),
            ],
        );
        let file = from.join("wear.cdplugin");
        assert_eq!(pack(&from, &file).expect("packed").name, "Wear");
        assert_eq!(peek(&file).expect("peek").version.to_string(), "1.0.0");
        std::fs::create_dir_all(&plugins).expect("dir");
        let p = install(&file, &plugins).expect("installed");
        assert_eq!(p.folder, plugins.join("studio.wear"));
        assert_eq!(p.source("lib/old").expect("source").0, "lib/old.mg");
        assert!(!p.folder.join(".git").exists() && !p.folder.join("wear.cdplugin").exists());
        assert!(p.source("../studio.wear/main").is_none());
        // The next version takes its place: a file it no longer has is gone.
        std::fs::remove_file(from.join("lib/old.mg")).expect("removed");
        write(&from, &[(FILE_NAME, &manifest("1.1.0"))]);
        let p = install(&from, &plugins).expect("from its folder");
        assert_eq!(p.manifest.version.to_string(), "1.1.0");
        assert!(p.source("lib/old").is_none());
        // One that cannot be installed leaves it alone.
        write(&from, &[(FILE_NAME, "{")]);
        assert!(install(&from, &plugins).is_err());
        let all = installed(&plugins);
        assert_eq!(all.len(), 1, "{all:?}");
        assert!(all[0].1.is_ok());
    }

    #[test]
    fn a_package_cannot_write_outside_its_folder() {
        let root = tempfile::tempdir().expect("dir");
        let plugins = root.path().join("plugins");
        std::fs::create_dir_all(&plugins).expect("dir");
        for name in ["../evil.mg", "/evil.mg", "C:/evil.mg", "a/../../evil.mg"] {
            let file = root.path().join("bad.cdplugin");
            let mut zip = zip::ZipWriter::new(std::fs::File::create(&file).expect("file"));
            let options = zip::write::SimpleFileOptions::default();
            zip.start_file(FILE_NAME, options).expect("start");
            zip.write_all(manifest("1.0.0").as_bytes()).expect("write");
            zip.start_file(name, options).expect("start");
            zip.write_all(b"evil").expect("write");
            zip.finish().expect("finish");
            assert!(install(&file, &plugins).is_err(), "{name}");
        }
        assert!(!root.path().join("evil.mg").exists());
        assert_eq!(std::fs::read_dir(&plugins).expect("dir").count(), 0);
        // Packed as a folder in the package, as archivers do.
        let file = root.path().join("nested.zip");
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&file).expect("file"));
        let options = zip::write::SimpleFileOptions::default();
        for (name, text) in [
            ("wear/plugin.json", manifest("1.0.0")),
            ("wear/main.mg", "".into()),
        ] {
            zip.start_file(name, options).expect("start");
            zip.write_all(text.as_bytes()).expect("write");
        }
        zip.finish().expect("finish");
        assert!(
            install(&file, &plugins)
                .expect("installed")
                .folder
                .join("main.mg")
                .is_file()
        );
    }

    #[test]
    fn inner_paths_stay_inside() {
        assert_eq!(
            inner_path("a/b.mg").expect("ok"),
            Path::new("a").join("b.mg")
        );
        for bad in ["", "/a", "a//b", "./a", "a/..", "a\\b", "c:a", "a. "] {
            assert!(inner_path(bad).is_err(), "{bad}");
        }
    }
}
