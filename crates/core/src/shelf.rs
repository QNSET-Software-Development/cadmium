//! What a shelf of things to pick from shows (the brushes, the library): those of one group, the
//! favourites, those used last, or those a search finds.

use serde::{Deserialize, Serialize};

/// Things remembered as used last.
const RECENT: usize = 12;

const ALL: &str = "All";
const FAVOURITES: &str = "Favorites";
const USED_LAST: &str = "Used last";

/// What a shelf shows, kept with the settings.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Shelf {
    /// The group shown (see [`filters`]); empty: everything.
    #[serde(deserialize_with = "crate::names::read")]
    pub group: String,
    /// Things marked as favourites, by [`Item::key`].
    #[serde(deserialize_with = "crate::names::read_all")]
    pub favourites: Vec<String>,
    /// Things used last, newest first, by key.
    #[serde(deserialize_with = "crate::names::read_all")]
    pub recent: Vec<String>,
}

/// A thing on a shelf.
#[derive(Debug, Clone)]
pub struct Item<T> {
    pub item: T,
    /// What favourites and the things used last are kept by.
    pub key: String,
    pub group: String,
    /// What a search looks in, besides the group.
    pub text: String,
}

/// What a shelf of `items` can show: everything, favourites, those used last, and each group:
/// first those not in `order`, then those.
pub fn filters<T>(items: &[Item<T>], order: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = [ALL, FAVOURITES, USED_LAST].map(String::from).into();
    for i in items {
        if !order.contains(&i.group.as_str()) && !out.contains(&i.group) {
            out.push(i.group.clone());
        }
    }
    out.extend(order.iter().map(|g| (*g).to_owned()));
    out
}

impl Shelf {
    /// The `items` to show for the shelf's group and a search text, in titled groups: every word
    /// of the text is in an item's text or its group.
    pub fn shown<T: Copy>(&self, items: &[Item<T>], search: &str) -> Vec<(String, Vec<T>)> {
        let words: Vec<String> = search.split_whitespace().map(str::to_lowercase).collect();
        let matches = |i: &&Item<T>| {
            let text = format!("{} {}", i.text, i.group).to_lowercase();
            words.iter().all(|w| text.contains(w))
        };
        let keyed = |title: &str, keys: &[String]| {
            let found = keys
                .iter()
                .filter_map(|k| items.iter().find(|i| i.key == *k))
                .filter(matches)
                .map(|i| i.item)
                .collect();
            vec![(title.to_owned(), found)]
        };
        let mut groups: Vec<(String, Vec<T>)> = match self.group.as_str() {
            FAVOURITES => keyed(FAVOURITES, &self.favourites),
            USED_LAST => keyed(USED_LAST, &self.recent),
            only => {
                let everything = only.is_empty() || only == ALL;
                let mut groups: Vec<(String, Vec<T>)> = Vec::new();
                for i in items.iter().filter(matches) {
                    if !everything && i.group != only {
                        continue;
                    }
                    match groups.iter_mut().find(|(g, _)| *g == i.group) {
                        Some((_, list)) => list.push(i.item),
                        None => groups.push((i.group.clone(), vec![i.item])),
                    }
                }
                groups
            }
        };
        groups.retain(|(_, list)| !list.is_empty());
        groups
    }

    /// Shows the filter at `index` of `filters`.
    pub fn choose(&mut self, filters: &[String], index: usize) {
        self.group = match filters.get(index) {
            Some(f) if f != ALL => f.clone(),
            _ => String::new(),
        };
    }

    /// Notes that the thing kept by `key` was used.
    pub fn used(&mut self, key: String) {
        self.recent.retain(|k| *k != key);
        self.recent.insert(0, key);
        self.recent.truncate(RECENT);
    }

    pub fn is_favourite(&self, key: &str) -> bool {
        self.favourites.iter().any(|k| k == key)
    }

    pub fn toggle_favourite(&mut self, key: &str) {
        match self.favourites.iter().position(|k| k == key) {
            Some(k) => {
                self.favourites.remove(k);
            }
            None => self.favourites.push(key.to_owned()),
        }
    }
}
