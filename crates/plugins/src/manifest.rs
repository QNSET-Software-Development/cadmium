//! What a plugin says of itself: `plugin.json` in its folder or package.

use semver::{Version, VersionReq};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The manifest's file name.
pub const FILE_NAME: &str = "plugin.json";

/// What a plugin may do beyond the usual (reading the open project, its own files and its own
/// settings, and showing panels). The user agrees to them when the plugin is turned on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Permission {
    /// Changes the open project.
    #[serde(rename = "edit")]
    Edit,
    /// Opens, saves and replaces projects.
    #[serde(rename = "projects")]
    Projects,
    /// Reads and writes in folders the user allows.
    #[serde(rename = "files")]
    Files,
    /// Reads and writes any file.
    #[serde(rename = "all-files")]
    AllFiles,
}

impl Permission {
    pub const ALL: [Permission; 4] = [
        Permission::Edit,
        Permission::Projects,
        Permission::Files,
        Permission::AllFiles,
    ];

    /// The name manifests use.
    pub fn key(self) -> &'static str {
        match self {
            Permission::Edit => "edit",
            Permission::Projects => "projects",
            Permission::Files => "files",
            Permission::AllFiles => "all-files",
        }
    }

    pub fn from_key(key: &str) -> Option<Permission> {
        Permission::ALL.into_iter().find(|p| p.key() == key)
    }

    /// What the user agrees to.
    pub fn text(self) -> &'static str {
        match self {
            Permission::Edit => "Change the open project (you can undo every change)",
            Permission::Projects => "Open and save projects",
            Permission::Files => "Read and write files in folders you allow",
            Permission::AllFiles => "Read and write any file on this computer",
        }
    }
}

/// A plugin's manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// What the plugin is known by, everywhere and for good: `author.plugin-name`.
    pub id: String,
    pub name: String,
    pub version: Version,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub author: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub license: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub homepage: String,
    /// The version of the plugin API it is written for ([`crate::api::VERSION`]).
    pub api: u32,
    /// The versions of Cadmium it runs in (`>=1.2`, `1.4`, ...).
    #[serde(default, skip_serializing_if = "is_any")]
    pub cadmium: VersionReq,
    /// The script that is run when the plugin starts. A plugin without one holds no code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub main: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub permissions: BTreeSet<Permission>,
    /// The plugins whose modules it imports, with the versions that will do.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub requires: BTreeMap<String, VersionReq>,
}

fn is_any(v: &VersionReq) -> bool {
    v.comparators.is_empty()
}

/// Whether `id` can be a plugin's: small letters, digits, `-` and `_`, in two or more parts
/// between dots. (It is the name of a folder too, so names Windows keeps for devices are out.)
pub fn valid_id(id: &str) -> bool {
    let parts: Vec<&str> = id.split('.').collect();
    let good = |p: &&str| {
        !p.is_empty()
            && !p.starts_with(['-', '_'])
            && p.chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
    };
    id.len() <= 100
        && parts.len() >= 2
        && parts.iter().all(good)
        && !crate::access::is_device_name(parts[0])
}

impl Manifest {
    /// Reads and checks a manifest.
    pub fn parse(text: &str) -> Result<Manifest, String> {
        // (Said better than the parser would: the list of what there is.)
        let value: serde_json::Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
            .map_err(|e| format!("{FILE_NAME} is not JSON: {e}"))?;
        if let Some(all) = value.get("permissions").and_then(|p| p.as_array())
            && let Some(odd) = all
                .iter()
                .find(|p| p.as_str().and_then(Permission::from_key).is_none())
        {
            let known: Vec<_> = Permission::ALL.iter().map(|p| p.key()).collect();
            return Err(format!(
                "{FILE_NAME}: there is no permission {odd} (there are: {})",
                known.join(", ")
            ));
        }
        let m: Manifest = serde_json::from_value(value).map_err(|e| format!("{FILE_NAME}: {e}"))?;
        m.check()?;
        Ok(m)
    }

    fn check(&self) -> Result<(), String> {
        let bad = |what: String| Err(format!("{FILE_NAME}: {what}"));
        if !valid_id(&self.id) {
            return bad(format!(
                "\u{201c}{}\u{201d} cannot be an id: use small letters, digits and \u{201c}-\u{201d}, as in \u{201c}author.plugin-name\u{201d}",
                self.id
            ));
        }
        if self.name.trim().is_empty() {
            return bad("\u{201c}name\u{201d} is empty".into());
        }
        if self.api == 0 {
            return bad("\u{201c}api\u{201d} is the number of the plugin API, from 1".into());
        }
        if let Some(main) = &self.main
            && (crate::package::inner_path(main).is_err() || !main.ends_with(".mg"))
        {
            return bad(format!(
                "\u{201c}main\u{201d} must be a .mg file of the plugin, not \u{201c}{main}\u{201d}"
            ));
        }
        if self.main.is_none() && !self.permissions.is_empty() {
            return bad(
                "a plugin without \u{201c}main\u{201d} holds no code, so it needs no permissions"
                    .into(),
            );
        }
        if let Some(id) = self.requires.keys().find(|id| !valid_id(id)) {
            return bad(format!(
                "\u{201c}requires\u{201d} names \u{201c}{id}\u{201d}, which cannot be a plugin's id"
            ));
        }
        if self.requires.contains_key(&self.id) {
            return bad("the plugin requires itself".into());
        }
        Ok(())
    }

    /// Whether it holds code. One that does not is only data (materials, graphs, environments...)
    /// and can do nothing by itself.
    pub fn has_code(&self) -> bool {
        self.main.is_some()
    }

    /// Why it cannot run in this Cadmium, `cadmium`; `None` when it can.
    pub fn unfit(&self, cadmium: &Version) -> Option<String> {
        use crate::api::{OLDEST, VERSION};
        if self.api > VERSION {
            return Some(format!(
                "It needs a newer Cadmium: it is written for version {} of the plugin API, and this Cadmium has version {VERSION}.",
                self.api
            ));
        }
        if self.api < OLDEST {
            return Some(format!(
                "It is written for version {} of the plugin API, which this Cadmium no longer has (its oldest is {OLDEST}). Look for a newer version of the plugin.",
                self.api
            ));
        }
        // (A build before a release counts as the release: semver would refuse it.)
        let mut plain = cadmium.clone();
        plain.pre = semver::Prerelease::EMPTY;
        (!self.cadmium.matches(&plain)).then(|| {
            format!(
                "It is for Cadmium {}, and this is Cadmium {cadmium}.",
                self.cadmium
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with(change: &str) -> Result<Manifest, String> {
        Manifest::parse(&format!(
            "{{\"id\": \"studio.wear\", \"name\": \"Wear\", \"version\": \"1.2.0\", \"api\": 1, \"main\": \"main.mg\" {change}}}"
        ))
    }

    #[test]
    fn a_manifest_is_read_and_written() {
        let m = with(
            r#", "permissions": ["edit", "files"], "cadmium": ">=0.0.1", "requires": {"studio.common": "1.0"}"#,
        )
        .expect("manifest");
        assert!(m.has_code());
        assert_eq!(
            m.permissions.iter().map(|p| p.key()).collect::<Vec<_>>(),
            ["edit", "files"]
        );
        let again = Manifest::parse(&serde_json::to_string(&m).expect("text")).expect("again");
        assert_eq!(again, m);
        // What there is not yet does not stop it.
        assert!(with(r#", "colour": "red""#).is_ok());
    }

    #[test]
    fn what_cannot_be_is_said() {
        let said = |change: &str| with(change).expect_err("refused");
        assert!(said(r#", "permissions": ["network"]"#).contains("no permission \"network\""));
        assert!(said(r#", "main": "../main.mg""#).contains("\u{201c}main\u{201d} must be"));
        assert!(said(r#", "requires": {"studio.wear": "1"}"#).contains("requires itself"));
        assert!(Manifest::parse("{").expect_err("bad").contains("not JSON"));
        let no_code =
            r#"{"id": "a.b", "name": "B", "version": "1.0.0", "api": 1, "permissions": ["edit"]}"#;
        assert!(
            Manifest::parse(no_code)
                .expect_err("bad")
                .contains("no code")
        );
        for id in [
            "wear",
            "Studio.wear",
            "studio..wear",
            "studio.we ar",
            "con.x",
            "../x.y",
            "a.-b",
        ] {
            assert!(!valid_id(id), "{id}");
        }
        assert!(valid_id("studio.edge-wear_2"));
    }

    #[test]
    fn versions_are_compared() {
        let here = Version::new(0, 4, 2);
        assert_eq!(with("").expect("m").unfit(&here), None);
        assert_eq!(
            with(r#", "cadmium": ">=0.4""#).expect("m").unfit(&here),
            None
        );
        let said = with(r#", "cadmium": ">=1.0""#).expect("m").unfit(&here);
        assert!(said.expect("unfit").contains("this is Cadmium 0.4.2"));
        let mut newer = with("").expect("m");
        newer.api = crate::api::VERSION + 1;
        assert!(newer.unfit(&here).expect("unfit").contains("newer Cadmium"));
        // A build before a release takes the plugins of the release.
        let early = Version::parse("1.0.0-beta.2").expect("version");
        assert_eq!(
            with(r#", "cadmium": ">=1.0""#).expect("m").unfit(&early),
            None
        );
    }
}
