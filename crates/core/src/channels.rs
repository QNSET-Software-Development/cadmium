//! The project's own channels: adding, naming and removing them, and finding them again where
//! layers come into another project.

use crate::workspace::Workspace;
use cadmium_document::{Command, Layer, Project};
use cadmium_graph::Graph;
use cadmium_material::Channel;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

/// What a project calls its own channels.
pub type ChannelNames = BTreeMap<Channel, String>;

/// The project's own channels that layers and graphs hold something for.
fn used(layers: &[Layer], graphs: &[Graph]) -> BTreeSet<Channel> {
    let found = RefCell::new(BTreeSet::new());
    let note = |c: Channel| {
        if c.is_custom() {
            found.borrow_mut().insert(c);
        }
        c
    };
    layers.iter().for_each(|l| l.clone().map_channels(&note));
    graphs.iter().for_each(|g| g.clone().map_channels(&note));
    found.into_inner()
}

/// The names `project` has for those channels: they travel with the layers.
pub(crate) fn names_for(project: &Project, layers: &[Layer], graphs: &[Graph]) -> ChannelNames {
    if project.channel_names.is_empty() {
        return ChannelNames::new();
    }
    let used = used(layers, graphs);
    let names = project.channel_names.iter();
    names
        .filter(|(c, _)| used.contains(c))
        .map(|(c, n)| (*c, n.clone()))
        .collect()
}

/// Puts what `layers` and `graphs`, from a project that called its own channels `names`, hold for
/// them on the channels `project` calls the same; or on ones it has no use for, which then get the
/// names. Returns what gives them those.
pub(crate) fn settle(
    project: &Project,
    names: &ChannelNames,
    layers: &mut [Layer],
    graphs: &mut [Graph],
) -> Vec<Command> {
    if names.is_empty() {
        return Vec::new();
    }
    let mut taken = used(layers, graphs);
    taken.retain(|c| !names.contains_key(c));
    let mut became = BTreeMap::new();
    let mut commands = Vec::new();
    for (&channel, name) in names {
        let alike = || {
            let all = std::iter::once(channel).chain(Channel::CUSTOM);
            all.filter(|c| c.is_color() == channel.is_color())
        };
        if let Some(there) = project
            .channel_named(name)
            .filter(|c| alike().any(|a| a == *c))
        {
            became.insert(channel, there);
            continue;
        }
        let free = alike().find(|c| {
            !taken.contains(c)
                && !project.channel_names.contains_key(c)
                && !project.texture_sets.iter().any(|s| s.channels.contains(c))
        });
        // (With none left it shares the one it was on.)
        let Some(free) = free else { continue };
        taken.insert(free);
        became.insert(channel, free);
        if project.check_channel_name(free, name).is_ok() {
            commands.push(Command::SetChannelName {
                channel: free,
                name: Some(name.clone()),
            });
        }
    }
    let map = |c: Channel| became.get(&c).copied().unwrap_or(c);
    if became.iter().any(|(a, b)| a != b) {
        layers.iter_mut().for_each(|l| l.map_channels(&map));
        graphs.iter_mut().for_each(|g| g.map_channels(&map));
    }
    commands
}

impl Workspace {
    /// The project's own channels it has any use for: those with a name or in a Texture Set.
    pub fn own_channels(&self) -> Vec<Channel> {
        let there = |c: &Channel| {
            self.project.channel_names.contains_key(c)
                || self
                    .project
                    .texture_sets
                    .iter()
                    .any(|s| s.channels.contains(c))
        };
        Channel::CUSTOM.into_iter().filter(there).collect()
    }

    /// The channels to choose from: those of a surface, and the project's own.
    pub fn known_channels(&self) -> Vec<Channel> {
        let own = self.own_channels();
        let all = Channel::ALL.into_iter();
        all.filter(|c| !c.is_custom() || own.contains(c)).collect()
    }

    /// Adds a channel of the project's own called `name` (or nothing in particular) to Texture Set
    /// `set`: of colours, or of one value.
    pub fn add_channel(&mut self, set: usize, name: &str, color: bool) -> Result<Channel, String> {
        let own = self.own_channels();
        let free = Channel::CUSTOM
            .into_iter()
            .find(|c| c.is_color() == color && !own.contains(c));
        let channel = free.ok_or_else(|| {
            format!(
                "A project has at most four channels of its own with {}.",
                if color { "colors" } else { "values" }
            )
        })?;
        let ts = self
            .project
            .texture_sets
            .get(set)
            .ok_or("no such Texture Set")?;
        let mut channels = ts.channels.clone();
        channels.push(channel);
        channels.sort();
        let mut commands = vec![Command::SetChannels {
            set: ts.id,
            channels,
        }];
        let name = name.trim();
        if !name.is_empty() {
            commands.push(Command::SetChannelName {
                channel,
                name: Some(name.to_owned()),
            });
        }
        self.execute("Add channel", Command::Batch(commands))?;
        Ok(channel)
    }

    /// Calls one of the project's own channels `name`; without one it is called what it is
    /// otherwise.
    pub fn name_channel(&mut self, channel: Channel, name: &str) -> Result<(), String> {
        let name =
            Some(name.trim().to_owned()).filter(|n| !n.is_empty() && *n != channel.display_name());
        if self.project.channel_names.get(&channel) == name.as_ref() {
            return Ok(());
        }
        self.execute("Name channel", Command::SetChannelName { channel, name })
    }

    /// Takes one of the project's own channels out of every Texture Set, and its name away. (What
    /// layers hold for it stays with them, as for every channel.)
    pub fn remove_channel(&mut self, channel: Channel) -> Result<(), String> {
        if !channel.is_custom() {
            return Err(format!(
                "{} is no channel of the project\u{2019}s own.",
                channel.display_name()
            ));
        }
        let mut commands = Vec::new();
        for s in &self.project.texture_sets {
            if s.channels.contains(&channel) {
                let mut channels = s.channels.clone();
                channels.retain(|c| *c != channel);
                if channels.is_empty() {
                    return Err(format!(
                        "\u{201c}{}\u{201d} has no other channel.",
                        s.material
                    ));
                }
                commands.push(Command::SetChannels {
                    set: s.id,
                    channels,
                });
            }
        }
        if self.project.channel_names.contains_key(&channel) {
            commands.push(Command::SetChannelName {
                channel,
                name: None,
            });
        }
        if commands.is_empty() {
            return Ok(());
        }
        self.execute("Remove channel", Command::Batch(commands))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadmium_document::{LayerContent, LayerId};
    use cadmium_painting::ChannelValues;

    fn ws() -> Workspace {
        Workspace::new_project("fixture:cube", 64).expect("workspace")
    }

    #[test]
    fn channels_are_added_named_and_removed() {
        let mut w = ws();
        let before = w.project.clone();
        let wet = w.add_channel(0, " Wetness ", false).expect("added");
        let team = w.add_channel(1, "Team colour", true).expect("added");
        assert_eq!((wet, team), (Channel::Custom1, Channel::CustomColor1));
        assert_eq!(w.project.channel_name(wet), "Wetness");
        for name in ["wetness", "Wetness", "custom_1", "Custom 1"] {
            assert_eq!(w.project.channel_named(name), Some(wet), "{name}");
        }
        assert_eq!(w.project.channel_named("teamColour"), Some(team));
        assert_eq!(w.own_channels(), [wet, team]);
        assert_eq!(w.known_channels().len(), Channel::SURFACE + 2);
        assert!(w.project.texture_sets[0].channels.contains(&wet));
        assert!(!w.project.texture_sets[1].channels.contains(&wet));
        // No two are called the same, and those of a surface keep their names.
        for taken in ["Roughness", "base color", "team-colour", "Custom 2", "  !"] {
            assert!(w.name_channel(wet, taken).is_err(), "{taken}");
        }
        w.name_channel(wet, "Damp").expect("renamed");
        assert_eq!(w.project.channel_name(wet), "Damp");
        w.name_channel(wet, "").expect("unnamed");
        assert_eq!(w.project.channel_name(wet), "Custom 1");
        for k in 2..=4 {
            let c = w.add_channel(0, "", false).expect("added");
            assert_eq!(c.key(), format!("custom_{k}"));
        }
        assert!(w.add_channel(0, "One more", false).is_err());
        w.remove_channel(team).expect("removed");
        assert!(!w.own_channels().contains(&team));
        assert!(w.remove_channel(Channel::Normal).is_err());
        w.project.validate().expect("valid");
        while w.undo().is_some() {}
        assert_eq!(w.project.texture_sets, before.texture_sets);
        assert!(w.project.channel_names.is_empty());
    }

    #[test]
    fn what_channels_mean_is_found_again_in_another_project() {
        let mut from = ws();
        let wet = from.add_channel(0, "Wetness", false).expect("added");
        let snow = from.add_channel(0, "Snow", false).expect("added");
        let values = ChannelValues::from([(wet, [0.3; 4]), (snow, [0.8; 4])]);
        let mut layers = [Layer::fill(LayerId(900), "Weather", values)];
        let names = names_for(&from.project, &layers, &[]);
        assert_eq!(names.len(), 2);

        // Here the first is something else, and the third is the snow.
        let mut to = ws();
        to.add_channel(0, "Rust", false).expect("added");
        to.add_channel(0, "", false).expect("added");
        to.add_channel(0, "Snow", false).expect("added");
        let commands = settle(&to.project, &names, &mut layers, &mut []);
        let LayerContent::Fill { values, .. } = &layers[0].content else {
            panic!("a fill");
        };
        let expected =
            ChannelValues::from([(Channel::Custom3, [0.8; 4]), (Channel::Custom4, [0.3; 4])]);
        assert_eq!(*values, expected);
        assert_eq!(commands.len(), 1, "the last one is called Wetness now");
        for c in commands {
            to.project.apply(c).expect("fits");
        }
        assert_eq!(to.project.channel_name(Channel::Custom4), "Wetness");
        // A project without any takes them as they are.
        let names = names_for(&to.project, &layers, &[]);
        let commands = settle(&ws().project, &names, &mut layers, &mut []);
        assert_eq!(commands.len(), 2);
    }
}
